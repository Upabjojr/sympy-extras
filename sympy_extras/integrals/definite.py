"""Definite integration: the driver.

:func:`definite_integral` computes ``Integral(f, (x, a, b))`` with
assumptions on the parameters. It does not compute antiderivatives: the
value of a definite integral with a singular integrand, an infinite
range or parameters is obtained from the structure of the integrand,
the way Mathematica's ``Integrate`` and the DEFINT package of REDUCE
work, and the conditions on the parameters under which the integral
converges come out of the computation. The steps are

1. **Splitting.** The range is cut at the points where the integrand is
   not analytic: the zeros of the arguments of ``Abs``, ``sign``,
   ``Heaviside`` and ``Max``/``Min``, the conditions of a ``Piecewise``,
   the zeros of the factors of a radicand or of the argument of a
   logarithm, and the singularities of the integrand inside the range
   (poles, branch points), found with :func:`sympy_extras.assumptions.solve.solve`
   and :func:`sympy_extras.integrals.antiderivative.singularities`. On each piece
   the integrand is replaced by its analytic branch, and a power or a
   logarithm of a product is split over the factors whose sign on the
   piece is known (``(u*v)**r`` is ``u**r * v**r`` for ``u > 0``):
   ``sqrt(x**2 + 2*x + 1)`` is ``x + 1`` or ``-x - 1``, ``(1 - cos(x))**(3/2)``
   is ``2*sqrt(2)*sin(x/2)**3`` on ``(0, 2*pi)``, ``log(sin(x)/x)`` is
   ``log(sin(x)) - log(x)`` on ``(0, pi/2)``. The integral over a piece
   with a singular endpoint is an improper integral, whose convergence is
   part of the conditions.

2. **The Marichev–Adamchik method** (:mod:`.marichev`): the range is
   mapped onto `(0, \\infty)`, `(0, 1)` or `(1, \\infty)` by a linear change
   of variable, and the integral of a power of ``x`` times at most two
   functions of the Mellin table is a Meijer G-function, written as
   hypergeometric functions by Slater's theorem. This is the method for
   integrals with singularities: the strips of the Mellin transforms
   are the convergence conditions, so ``Integral(x**k/(x + 3), (x, 0,
   oo))`` is ``-3**k*pi/sin(pi*k)`` for ``-1 < k < 0`` and nothing else.

3. **Changes of variable** on the way there: ``x = log(u)`` for
   integrands in ``exp(x)`` over the real line; ``x = 1/u`` between
   `(0, 1)` and `(1, \\infty)`; ``x = asin(sqrt(u))`` for trigonometric
   integrands over `(0, \\pi/2)`, which turns powers of ``sin`` and
   ``cos`` into a Beta integral, after cutting a range with endpoints
   at multiples of `\\pi/2` into such pieces.

4. **Residues** (:mod:`.residues`) for rational functions times
   powers, exponentials or trigonometric functions over `(0, \\infty)`
   and over the real line, and for rational functions of ``sin`` and
   ``cos`` over a period.

5. **SymPy's** ``integrate`` as the last resort, under the time limit
   of the settings, and only when its result passes a numerical check
   (``settings.numerical_checks``; an answer the quadrature cannot
   confirm is dropped): ``integrate`` evaluates an antiderivative at
   the endpoints and sometimes misses a singularity in between, a
   condition on the parameters, or a branch cut.

The conditions are decided against the assumptions
(:func:`sympy_extras.assumptions.ask.ask`); what stays undecided is
returned in a ``Piecewise`` with the unevaluated integral
(:class:`~sympy_extras.integrals.integral.Integral`) as the other
branch, as ``integrate`` does.

With one real parameter in an integrand built from polynomials by
rational powers and logarithms, over a range with rational or infinite
ends, the cases are complete on the line of the parameter
(:mod:`.parameterline`, ``_ParameterCases``): the line is cut where a
singularity of the integrand enters or leaves the range, each cell is
classified at a sample (the divergence of a cell is that of any of its
samples), integrated under its own condition and checked against the
quadrature at its samples; a cut gets the value of a neighbouring cell
or a case of its own, and a cell in which the integral diverges gets
none (``1/(t**2 - a)`` over ``(0, 1)``: a value for ``a < 0``, another
for ``a > 1``, nothing for ``0 <= a <= 1``).

The module works on the objects of :mod:`sympy_extras.core` and imports
no SymPy: every method is native (the Mellin table, the residues, the
tables, the antiderivatives and the other modules of the package, the
native ``solve``, ``ask``, SAT solver, limits, factorisation and
simplification, the verified antiderivatives of the native
:mod:`.indefinite`, the native cases of the special values of the
parameters), and the numerical checks evaluate the integrands by the
numerical rules of the nodes. The last of the methods, where SymPy's
``integrate`` and ``meijerint`` were, is the native Meijer G-function
integration (:mod:`.meijerint`) with an antiderivative at the endpoints
(the delta functions by :mod:`.deltafunctions`). The functions on SymPy
objects are in :mod:`.definite_sympy`.

Examples
========

>>> from sympy_extras.core import symbols, oo, pi, sqrt
>>> from sympy_extras.functions import exp, sin, log, abs_
>>> from sympy_extras.integrals.definite import definite_integral
>>> x, k = symbols('x k')
>>> a, s = symbols('a s', positive=True)
>>> definite_integral(x**k/(x + 3), (x, 0, oo))
Piecewise((-3**k*pi/sin(pi*k), (k > -1) & (k < 0)), (Integral(x**k/(x + 3), (x, 0, oo)), True))
>>> definite_integral(x**k/(x + 3), (x, 0, oo), (k > -1) & (k < 0))
-3**k*pi/sin(pi*k)
>>> definite_integral(exp(-s*x)*sin(a*x)/x, (x, 0, oo))
atan(a/s)
>>> definite_integral(abs_(x - 1)/sqrt(x), (x, 0, 2))
2*(4 - sqrt(2))/3
>>> definite_integral(log(x)**2/(1 + x**2), (x, 0, oo))
pi**3/8
>>> definite_integral(sqrt(sin(x)), (x, 0, pi/2))
2*sqrt(pi)*gamma(3/4)/gamma(1/4)
"""
from __future__ import annotations

import cmath
import itertools
import math
import random
from fractions import Fraction
from itertools import product
from math import gcd, lcm
from typing import Callable, Final, Iterator, Mapping, Optional, Sequence, TypeVar

import mpmath

from sympy_extras.core.parameters import evaluating
from sympy_extras.core._precision import ambient_precision, working_digits

from sympy_extras._numeric import reliable_value
from sympy_extras._special_values import (Point, condition_point, defined_problem, equality_points,
                                          point_assumptions, point_condition, replaced_at_point, undefined_at,
                                          with_kernel_values, with_special_values)
from sympy_extras._timeout import attempt, clock, remaining_time
from sympy_extras.assumptions.ask import Assumptions, ask
from sympy_extras.assumptions.facts import element
from sympy_extras.assumptions.sat import satisfiable
from sympy_extras.assumptions.solve import solve
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic, NonRealComparison, preorder_traversal
from sympy_extras.core.coreerrors import PoleError
from sympy_extras.core.evalf import numeric_value, to_float
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.exprtools import factor_terms
from sympy_extras.core.function import (AppliedUndef, Application, DefinedFunction, Derivative, Subs, count_ops, diff, expand,
                                        expand_func, expand_log,
                                        expand_power_base, expand_trig)
from sympy_extras.core.limits import Limit, limit
from sympy_extras.core.logic import (And, Boolean, BooleanFalse, BooleanTrue, Not, Or, and_, false, not_, or_,
                                     to_boolean, true)
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.intfunc import integer_nthroot
from sympy_extras.core.numbers import (EulerGamma, Exp1, Float, I, Integer, Rational, nan, number_from_fraction, oo, pi,
                                      prec_to_dps, zoo)
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.relational import Eq, Ge, Gt, Le, Lt, Ne, Relational, eq, ge, gt, le, lt, ne
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.combinatorial.factorials import factorial
from sympy_extras.functions.elementary.complexes import Abs, Arg, Im, PolarLift, Re, Sign, abs_, im, re, sign
from sympy_extras.functions.elementary.exponential import Exp, ExpPolar, Log, exp, log
from sympy_extras.functions.elementary.hyperbolic import (Acosh, Acoth, Acsch, Asech, Asinh, Atanh, Cosh, Coth, Csch,
                                                          Sech, Sinh, Tanh)
from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac, floor
from sympy_extras.functions.elementary.miscellaneous import Max, Min
from sympy_extras.functions.elementary.piecewise import ExprCondPair, Piecewise, piecewise, piecewise_fold
from sympy_extras.functions.elementary.trigonometric import (Asin, Atan, Cos, Cot, Csc, Sec, Sin, Tan, asin, atan,
                                                             cos, sin, tan)
from sympy_extras.functions.special.delta_functions import DiracDelta, Heaviside
from sympy_extras.functions.special.elliptic_integrals import EllipticE, EllipticF, EllipticK, EllipticPi
from sympy_extras.functions.special.error_functions import ChiNode, CiNode
from sympy_extras.functions.special.gamma_functions import gamma
from sympy_extras.functions.special.hyper import Hyper, hyper
from sympy_extras.functions.special.polynomials import Hermite, Laguerre, OrthogonalPolynomial
from sympy_extras.functions.special.zeta_functions import PolyLog, Zeta, lerchphi, stieltjes
from sympy_extras.polys.cad.indexedroot import IndexedRoot, real_root
from sympy_extras.polys.cad.samplepoints import real_roots_of
from sympy_extras.polys.complexrootof import CRootOf, real_roots
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polyroots import roots_linear, roots_quadratic
from sympy_extras.polys.polytools import Poly, cancel, factor, factor_list
from sympy_extras.polys.rationaltools import together
from sympy_extras.polys.roots import radical_form
from sympy_extras.sets import (ConditionSet, EmptySet, EmptySetClass, FiniteSet, Integers, Intersection, Interval,
                               Reals, Set, Union)
from sympy_extras.settings import configure, settings
from sympy_extras.simplify.fu import TR8, TR9
from sympy_extras.simplify.powsimp import powdenest
from sympy_extras.simplify.simplify import nsimplify, simplify
from sympy_extras.simplify.trigsimp import trigsimp

from .antiderivative import at_fixed_parameters, real_candidates, singularities
from .conditions import (ConditionalValue, _conjuncts, _items, decide, lower_parameters_defined, plain_symbols,
                         sample_values, satisfiable_region, with_symbol_facts, without_reciprocals)
from .integral import Integral, is_unevaluated
from .marichev import SharedTime, checked_tidy, mellin_integrate, takes_time, tidy
from .mellin import mellin_transform, monomial
from .parameterline import (Cell, ParameterLine, merged_condition, parameter_line, removable_polynomials,
                            singular_polynomials)
from .parameterspace import ParameterSpace, Region, parameter_space
from .parametric import ParametricIntegrator

__all__ = ['definite_integral', 'conditional_integral', 'verify_numerically', 'Limits', 'DefiniteIntegrator',
           'definite_integrator']

#: ``(x, a, b)``
Limits = tuple[Symbol, ExprLike, ExprLike]

#: the depth of the recursive splitting
_MAX_DEPTH: Final = 6
#: the most terms a sum is integrated term by term
_TERMWISE_LIMIT: Final = 8
#: the most points whose position against the endpoints the assumptions
#: do not settle for which the cases of the parameters are enumerated
#: (four positions each when the order of the endpoints is unknown)
_MAX_CASE_POINTS: Final = 2

#: the points of a range which lie strictly inside it, sorted, and those
#: whose position against an endpoint the assumptions do not settle
_Placement = tuple[list[Expr], list[Expr]]

#: the trigonometric functions (SymPy's ``TrigonometricFunction``)
_TRIGONOMETRIC: Final[tuple[type[Expr], ...]] = (Sin, Cos, Tan, Cot, Sec, Csc)
#: the hyperbolic functions (SymPy's ``HyperbolicFunction``)
_HYPERBOLIC: Final[tuple[type[Expr], ...]] = (Sinh, Cosh, Tanh, Coth, Sech, Csch)
#: the inverse hyperbolic functions (SymPy's ``InverseHyperbolicFunction``)
_INVERSE_HYPERBOLIC: Final[tuple[type[Expr], ...]] = (Asinh, Acosh, Atanh, Acoth, Asech, Acsch)
#: the nodes with kinks: their branches change at the zeros of arguments
_KINKS: Final[tuple[type[Expr], ...]] = (Abs, Sign, Heaviside, Max, Min, Piecewise)
#: the most integer values of the argument of a floor, ceiling or frac
#: at which a range is cut
_MAX_LEVELS: Final = 64

_COUNTER: Final = itertools.count()


def _fresh(name: str, **assumptions: bool) -> Dummy:
    """A dummy with a name of its own: the typed polynomials map their
    symbols by name, so the variable ``t`` of a substitution and the
    ``t`` of a substitution made inside it (or a parameter ``t``) would be
    taken for one symbol."""
    return Dummy('%s%d' % (name, next(_COUNTER)), **assumptions)


def _rule(rule: Mapping[Symbol, Expr]) -> dict[Basic, Basic]:
    replacement: dict[Basic, Basic] = {}
    for key, value in rule.items():
        replacement[key] = value
    return replacement


def _xr(e: Expr, rule: Mapping[Symbol, Expr]) -> Expr:
    """``e`` with the symbols replaced by values, the rebuilt nodes
    evaluated (SymPy's ``xreplace``)."""
    return as_expr(e._xreplace_evaluated(_rule(rule)))


def _xr_boolean(b: Boolean, rule: Mapping[Symbol, Expr]) -> Boolean:
    return to_boolean(b._xreplace_evaluated(_rule(rule)))


def _replaced(e: Expr, old: Expr, new: Expr) -> Expr:
    """``e`` with the subtree ``old`` replaced by ``new``, the rebuilt
    nodes evaluated."""
    rule: dict[Basic, Basic] = {old: new}
    return as_expr(e._xreplace_evaluated(rule))


def _subs(e: Expr, old: Expr, new: ExprLike) -> Expr:
    return as_expr(e.subs(old, to_expr(new)))


def _sorted_symbols(symbols: set[Symbol]) -> list[Symbol]:
    """Symbols sorted by name."""
    return sorted(symbols, key=lambda s: s.name)


def _rational(p: int, q: int) -> Rational:
    """``p/q`` as an exact number (an ``Integer`` when ``q`` divides ``p``)."""
    return number_from_fraction(Fraction(p, q))


def _ops(e: Basic) -> int:
    """The number of operations of ``e`` (SymPy's ``count_ops``)."""
    return int(as_expr(count_ops(e)))


def _is(b: Boolean) -> bool:
    """Whether a relation evaluated to ``true``."""
    return isinstance(b, BooleanTrue)


def _whole_periods(a: Expr, b: Expr) -> bool:
    """Whether ``b - a`` is a positive integer multiple of ``2*pi``."""
    from .residues import _periods
    return a.is_number and b.is_number and _periods(a, b) is not None


def _has_trigonometric(f: Expr) -> bool:
    return f.has(*_TRIGONOMETRIC)


@evaluating
def definite_integral(f: ExprLike, limits: Limits, assumptions: Assumptions = None,
                      conds: str = 'piecewise', recognize: bool = False,
                      principal_value: bool = False, finite_part: bool = False,
                      numeric: bool = False, digits: int = 15, regularize: bool = False,
                      summability: Optional[str] = None, special_values: bool = True,
                      series: bool = False) -> Expr:
    """``Integral(f, (x, a, b))`` under assumptions on the parameters.

    Parameters
    ==========

    f : Expr
        The integrand.
    limits : (Symbol, Expr, Expr)
        The variable and the bounds, ``-oo`` and ``oo`` allowed.
    assumptions : Boolean or list of Booleans, optional
        Assumptions on the parameters as statements (``a > 0``), see
        :mod:`sympy_extras.assumptions`.
    conds : ``'piecewise'`` or ``'none'``
        What to do with the conditions the assumptions do not settle:
        return a ``Piecewise`` with the unevaluated integral as the
        other branch (the default), or assume that they hold.
    recognize : bool
        When every method fails and the integral has no parameters,
        guess a closed form from a high-precision numerical value with
        PSLQ (:mod:`.recognize`): the result is a conjecture checked to
        forty-five digits, not a proof, hence off by default.
    principal_value : bool
        Cauchy's principal value when the integrand has a singularity
        inside the range at which the integral diverges
        (:func:`~sympy_extras.integrals.antiderivative.principal_value_integral`).
        Off by default, and never taken without being asked for: the
        principal value is a regularisation (it depends on the symmetric
        holes), and a divergent integral does not get a finite value
        silently (a decision of 2027-01-01, ``docs/conventions.md``).
    finite_part : bool
        Hadamard's finite part of a divergent integral, the divergent
        terms of the excision at each singularity dropped
        (:func:`~sympy_extras.integrals.antiderivative.finite_part_integral`).
    numeric : bool
        When every symbolic method fails and the integral has no
        parameters, a ``Float`` with ``digits`` correct digits, proved by
        validated integration in interval arithmetic
        (:func:`~sympy_extras.integrals.validated.validated_integral`);
        ``None`` there leaves the integral unevaluated.
    regularize : bool
        Analytic (Riesz) regularisation of the Mellin method: the value
        of the formula, analytic in the exponents, beyond the strips of
        convergence, where the integral itself diverges
        (``Integral(x**(-3/2)*exp(-x), (x, 0, oo))`` gives ``gamma(-1/2)``).
    summability : str or None
        ``'abel'``, ``'cesaro'`` or ``'gaussian'``: the integral taken in
        the sense of that summability method (:mod:`.summability`),
        ``Integral(sin(x), (x, 0, oo))`` being 1 in each; a convergent
        integral keeps its value.
    special_values : bool
        Whether the isolated values of the parameters at which the value
        found is undefined (``0/0``, a division by zero, ``log(0)``) get
        cases of their own, the integral computed again at each
        (:mod:`sympy_extras._special_values`): ``y**x`` over ``(0, 2)``
        is ``(y**2 - 1)/log(y)`` except at ``y = 1``, where it is ``2``;
        a point where the integrand is not defined (``a**(b*x)`` at ``a =
        0``, ``DiracDelta(a*x)`` at ``a = 0``) gets no case. A parameter
        not known to be real gets, with
        ``settings.complex_special_values``, cases at the exact complex
        roots of the linear and quadratic factors and at the singular
        points of ``atan`` and ``acot`` too: ``atan(a*x)`` over ``(0,
        1)`` is ``I*log(2)`` at ``a = I`` (docs/conventions.md, *Complex
        isolated values of the parameters*).
        On by default; the methods which integrate over the parameters
        afterwards (the regions) turn it off, the values on a set of
        measure zero being of no use there.
    series : bool
        When every method fails, the value as a convergent infinite series
        whose terms are in closed form
        (:func:`~sympy_extras.integrals.series_values.series_value`:
        ``x**x`` over ``(0, 1)`` is ``Sum((-1)**(n + 1)/n**n, (n, 1,
        oo))``), given only where the interchange of the sum and the
        integral is proved. Off by default, so that the value is a closed
        form or the unevaluated integral (a decision of 2027-01-01,
        ``docs/conventions.md``); a series which a summation algorithm
        closes is returned in closed form either way.

    Returns
    =======

    The value, a decimal number for an integral without parameters
    with decimals in it (computed with the decimals as the rationals they
    are written as, then evaluated: see ``docs/conventions.md``), a
    ``Piecewise`` on the conditions (the isolated special
    values of the parameters first, as ``Eq(p, v)``), ``oo`` or ``-oo`` when
    the integral diverges to a signed infinity (an infinite one-sided
    limit of an antiderivative at an endpoint or a singularity, as for
    ``1/x`` over ``(0, 1)``; an oscillatory divergence, ``cos(x)`` over
    ``(0, oo)``, and infinities of both signs, ``1/x`` over ``(-1, 1)``,
    are left unevaluated, no divergence result being returned: whether
    such an integral diverges is told by
    :func:`~sympy_extras.integrals.divergence.integral_divergence`, a
    decision of 2027-01-01), or the unevaluated
    :class:`~sympy_extras.integrals.integral.Integral` when no method
    applies. An odd rational integrand over ``(-c, c)`` or the real line is
    ``0`` under the exact condition that both halves converge (no
    principal value: ``x/(x**2 + 1)`` over the line stays unevaluated), and
    Legendre's normal forms over ``(0, 1)`` with a modulus ``m`` in the
    parameters are ``elliptic_k(m)``, ``elliptic_e(m)``, ``elliptic_pi(n,
    m)`` with no condition on ``m``; see ``docs/conventions.md``. Half of
    a ``DiracDelta`` at an end of the range counts (``DiracDelta(x)`` over
    ``(0, oo)`` is ``1/2``); the derivatives of known functions are
    evaluated first (``Derivative(Heaviside(x - 1), x)`` is its delta), and
    a value which keeps a delta function at an end, as the derivative
    ``DiracDelta(x, 1)`` at ``x = 0`` does, is refused ("A delta at an end
    of the range" in ``docs/conventions.md``).

    Examples
    ========

    >>> from sympy_extras.core import symbols, oo, Integer
    >>> from sympy_extras.functions import exp, cos, log
    >>> from sympy_extras.assumptions.facts import element
    >>> from sympy_extras.sets import Reals
    >>> from sympy_extras.integrals.definite import definite_integral
    >>> x, a, b = symbols('x a b')
    >>> definite_integral(exp(-a*x)*cos(b*x), (x, 0, oo), (a > 0) & element(b, Reals))
    a/(a**2 + b**2)
    >>> definite_integral(x**a*log(x), (x, 0, 1), a > -1)
    -1/(a + 1)**2
    >>> definite_integral(1/x, (x, 0, 1))
    oo
    >>> definite_integral(x**x, (x, 0, 1))
    Integral(x**x, (x, 0, 1))
    >>> definite_integral(x**x, (x, 0, 1), series=True)
    -Sum((-1)**n/n**n, (n, 1, oo))
    """
    x, a, b = limits[0], to_expr(limits[1]), to_expr(limits[2])
    if a.has(x) or b.has(x):
        # an end with the variable itself, Integral(1/z, (z, 1, z)): the
        # bound variable renamed, the z of the end being free (integration
        # round 32, task CP2; it gave log(Abs(z)) for every z before the
        # segment convention of task DP)
        from .realparts import bound_variable_renamed
        renamed = bound_variable_renamed(f, x, a, b)
        if renamed is not None:
            return definite_integral(renamed[0], (renamed[1], a, b), assumptions, conds, recognize, principal_value,
                                     finite_part, numeric, digits, regularize, summability, special_values, series=series)
    f_ = _null_conditions_dropped(_finite_sums_written_out(_derivatives_evaluated(to_expr(f)), x), x)
    f_ = _cosine_integrals_as_series(f_, x, to_expr(limits[1]), to_expr(limits[2]))
    if isinstance(f_, Piecewise) and not a.has(x) and not b.has(x) \
            and not any(isinstance(pair, ExprCondPair) and pair.cond.has(x) for pair in f_.args):
        # cases on the parameters alone: the integral of each branch under its case (the y-integral of
        # Piecewise((0, Eq(z, 0)), ((1 - cos(pi*y*z))/(y*z), True)), sympy/sympy#5741, was left unevaluated)
        branches: list[tuple[Expr, Boolean]] = []
        for pair in f_.args:
            if not isinstance(pair, ExprCondPair):
                return Integral(f_, x, a, b)
            branches.append((definite_integral(pair.expr, (x, a, b), assumptions, conds, recognize, principal_value,
                                               finite_part, numeric, digits, regularize, summability, special_values, series=series),
                             pair.cond))
        if all(is_unevaluated(value) for value, _ in branches):
            return Integral(f_, x, a, b)
        return piecewise(*branches)
    exact = _with_exact_floats(f_, x, a, b, lambda g, lower, upper: definite_integral(
        g, (x, lower, upper), assumptions, conds, recognize, principal_value, finite_part, numeric, digits,
        regularize, summability, special_values, series=series))
    if exact is not None:
        return exact
    assumptions = _listed_assumptions(assumptions)
    plain = not (principal_value or finite_part or regularize) and summability is None and conds == 'piecewise'
    if plain:
        pole = _even_pole(f_, x, a, b, assumptions)
        if pole is not None:
            return pole
        oriented = _divergent_by_orientation(f_, x, a, b, assumptions, lambda statements: definite_integral(
            f, limits, statements, conds, recognize, principal_value, finite_part, numeric, digits, regularize,
            summability, special_values, series=series))
        if oriented is not None:
            return oriented
    started = clock()
    open_cells: list[Boolean] = []
    settled: list[Boolean] = []
    if conds not in ('piecewise', 'none'):
        raise ValueError("conds must be 'piecewise' or 'none', got %r" % (conds,))
    found: Optional[ConditionalValue]
    if summability is not None:
        from .summability import summable_integral
        found = summable_integral(f_, x, a, b, summability, assumptions)
    else:
        found = conditional_integral(f_, x, a, b, assumptions, principal_value, finite_part, regularize,
                                     open_cells, settled)
    if (found is None or found.value.has(nan)) and series and summability is None:
        # the value as a convergent series, asked for (a decision of
        # 2027-01-01: an unevaluated Sum is an answer only on request),
        # before the guesses and the decimals, an exact value being better
        from .series_values import series_value
        found = attempt(lambda: series_value(f_, x, a, b, assumptions), settings.timeout, native=True)
    if (found is None or found.value.has(nan)) and recognize:
        from .recognize import recognize_integral
        guessed = recognize_integral(f_, (x, a, b), assumptions)
        if guessed is not None:
            return guessed
    if (found is None or found.value.has(nan)) and numeric:
        from .validated import validated_integral
        enclosed = validated_integral(f_, x, a, b, digits, assumptions)
        if enclosed is not None:
            return enclosed[0]
    if found is None or found.value.has(nan):
        if plain and not assumptions:
            abstract = _with_abstract_exponent(f_, x, a, b, lambda g, statements: definite_integral(
                g, (x, a, b), statements, conds, recognize, principal_value, finite_part, numeric, digits,
                regularize, summability, special_values, series=series))
            if abstract is not None:
                return abstract
        return Integral(f_, x, a, b)
    # the last step, checked like the ones before it: the simplification
    # is kept unless it is found to change the value (case by case for
    # the cases of the parameters)
    # (within what the time limit has left, shared by the cases, a tenth
    # of it at least and a tenth of it kept for the checks of the tidied
    # forms and for the isolated values: the rewritings which a value
    # needs to be read take no time, the simplifications of a case took
    # seconds each)
    shared: Optional[SharedTime] = None
    if settings.timeout is not None:
        cases = found.cases()
        values = [found.value] if cases is None else [value for value, _ in cases]
        spent = (clock() - started) / settings.time_scale
        shared = SharedTime(max(settings.timeout * 9 / 10 - spent, settings.timeout / 10),
                            sum(1 for value in values if takes_time(value)))

    def tidied(value: Expr, condition: Boolean) -> Expr:
        if shared is not None and takes_time(value):
            shared.next_case()
        return checked_tidy(value, assumptions, condition, shared)

    found = found.mapped(tidied)
    if conds != 'none':
        found = found.restricted(lambda value, condition: _hypergeometric_condition(value, condition, assumptions))
    result = found.value if conds == 'none' \
        else without_reciprocals(found.as_piecewise(Integral(f_, x, a, b)), assumptions)
    if not special_values:
        return _with_open_cases(result, open_cells)
    parameters = _sorted_symbols((f_.free_symbols | a.free_symbols | b.free_symbols) - {x})

    def at_point(point: Point, at: Assumptions) -> Optional[Expr]:
        g, lower, upper = replaced_at_point(f_, point), replaced_at_point(a, point), replaced_at_point(b, point)
        # half of what is left of the budget of the cases for the integral
        # at the point, the limit of the value checked by quadrature when it
        # takes longer, and the other points their share (the bug: the
        # integral of atan(a*x)/(x*(1 + b**2*x**2)) at a = b took the whole
        # budget, unevaluated in the end, and b = 0, where it is oo, was not
        # reached)
        left = remaining_time()
        share = None if left is None else left / 2
        computed = attempt(lambda: definite_integral(g, (x, lower, upper), at, conds, recognize, principal_value,
                                                     finite_part, numeric, digits, regularize, summability, series=series),
                           share, native=True)
        if computed is None:
            return _checked_limit(result, point, g, x, lower, upper, at)
        value = computed
        if not is_unevaluated(value):
            return value
        if isinstance(value, Piecewise) and any(_gives_a_value(e) for e, _ in _pairs(value)):
            # a value with cases at the point, the integral left
            # unevaluated in the others: the value, without the limit of
            # the generic one (the bug: the limit of the value of
            # sin(x)*x**(a - 1)*exp(-b*x) over (0, oo) at a = 0, whose
            # integral there is atan(1/b) for b > 0, took the budget of the
            # case, which was left out)
            return value
        # the limit of the generic value, when the integral at the point
        # is not found: accepted when the quadrature confirms it (the
        # value may differ from the limit)
        return _checked_limit(result, point, g, x, lower, upper, at) or value

    # (a value of the exact rule of plainparameters converges exactly
    # where its condition holds: the candidate points where the integral
    # is proved to diverge are skipped, their integrals taking seconds
    # each to come back unevaluated (exp(-u*v)*cosh(7*u) at v = 7 and v =
    # -7, 13 s each by the G-functions))
    from .plainparameters import divergent_exponential_polynomial, exponential_polynomial_integral
    exact_rule = a == 0 and b == oo and not assumptions and found.condition is not true \
        and exponential_polynomial_integral(f_, x, a, b) is not None

    def defined(point: Point) -> bool:
        g = replaced_at_point(f_, point)
        return (defined_problem(g, [x])
                and not any(replaced_at_point(e, point).has(nan, zoo) for e in (a, b))
                and not (exact_rule and divergent_exponential_polynomial(g, x, a, b)))

    def at_kernel(at: Sequence[Expr], statements: Assumptions) -> Optional[Expr]:
        return definite_integral(at[0], (x, at[1], at[2]), statements, conds, recognize, principal_value, finite_part,
                                 numeric, digits, regularize, summability, series=series)

    result = with_special_values(result, parameters, assumptions, at_point, defined, condition_points=True,
                                 settled=settled, algebraic_points=True)
    # (and at the zeros of functions of the parameters: exp(x*sin(a)) over (0, 1) at sin(a) = 0)
    result = with_kernel_values(result, [f_, a, b], parameters, assumptions, at_kernel,
                                lambda at: defined_problem(at[0], [x]) and not any(e.has(nan, zoo) for e in at[1:]))
    return _with_open_cases(_exhausted_by_points(result, assumptions), open_cells)


def set_integral(f: ExprLike, x: Symbol, domain: Set, assumptions: Assumptions = None) -> Expr:
    """The integral of ``f`` in ``x`` over a set of real numbers: an
    ``Interval``, a finite ``Union`` of them, a finite set or ``Reals``,
    with :func:`definite_integral` on each interval (sympy/sympy#9189,
    where ``integrate(1, (x, Union(Interval(1, 2), Interval(3, 5))))``
    raised an error).

    The integral is Lebesgue's: points have measure zero, so a finite set
    contributes ``0`` and the open or closed ends of the intervals do not
    matter (a ``DiracDelta`` at an end is taken as by
    :func:`definite_integral` over that interval). The parts of a union
    are integrated separately when they overlap in a set of measure zero
    at most, which the evaluated ``union`` gives for numerical ends;
    ``NotImplementedError`` is raised for any other set (a union of
    intervals with symbolic ends whose overlap is not known, a
    ``ConditionSet``).

    >>> from sympy_extras.core import Symbol, Integer
    >>> from sympy_extras.sets import Interval, Union
    >>> from sympy_extras.integrals.definite import set_integral
    >>> x = Symbol('x')
    >>> set_integral(Integer(1), x, Union(Interval(1, 2), Interval(3, 5)))
    3
    >>> set_integral(x, x, Union(Interval(0, 2), Interval(1, 3)))
    9/2
    """
    from sympy_extras.sets import RealsClass, intersection, union
    integrand = to_expr(f)
    whole = union(domain) if isinstance(domain, Union) else domain
    parts: list[Set] = [part for part in whole.args if isinstance(part, Set)] if isinstance(whole, Union) \
        else [whole]
    for i, first in enumerate(parts):
        for second in parts[i + 1:]:
            if not isinstance(intersection(first, second), (EmptySetClass, FiniteSet)):
                raise NotImplementedError("the overlap of %s and %s is not known" % (first, second))
    terms: list[Expr] = []
    for part in parts:
        if isinstance(part, (EmptySetClass, FiniteSet)):
            continue
        if isinstance(part, RealsClass):
            terms.append(definite_integral(integrand, (x, -oo, oo), assumptions))
        elif isinstance(part, Interval):
            terms.append(definite_integral(integrand, (x, part.start, part.end), assumptions))
        else:
            raise NotImplementedError("integration over %s" % (part,))
    return add(*terms)


#: the most terms of a finite sum in the integrand written out
_WRITTEN_OUT_SUM: Final = 64


def _finite_sums_written_out(f: Expr, x: Symbol) -> Expr:
    """``f`` with each finite ``Sum`` over the integers whose summand
    depends on ``x`` written out term by term (at most
    ``_WRITTEN_OUT_SUM`` terms): ``Sum(DiracDelta(x - y), (y, 1, 3))/2``
    was left unevaluated over ``(0, 5)``, where it is ``3/2``
    (sympy/sympy#31320; SymPy gave ``0``, its shift of ``x`` by the
    summation index). A finite sum and the integral commute."""
    from sympy_extras.concrete.expr_with_limits import Sum

    def written_out(node: Basic) -> Optional[Basic]:
        if not isinstance(node, Sum) or x not in node.function.free_symbols:
            return None
        terms = [node.function]
        for k, lower, upper in reversed(node.limits):
            if not (isinstance(lower, Integer) and isinstance(upper, Integer)) or k in (lower.free_symbols
                                                                                       | upper.free_symbols):
                return None
            low, high = int(lower), int(upper)
            if high - low + 1 > _WRITTEN_OUT_SUM or len(terms) * max(high - low + 1, 0) > _WRITTEN_OUT_SUM:
                return None
            terms = [as_expr(term.xreplace({k: Integer(i)})) for term in terms for i in range(low, high + 1)]
        return add(*terms)

    rule: dict[Basic, Basic] = {}
    for node in preorder_traversal(f):
        if node not in rule:
            found = written_out(node)
            if found is not None:
                rule[node] = found
    return as_expr(f.xreplace(rule)) if rule else f


def _derivatives_evaluated(f: Expr) -> Expr:
    """``f`` with its unevaluated derivatives of known functions evaluated
    (``Derivative(Heaviside(t - 1), t)`` is ``DiracDelta(t - 1)``); those
    of undefined functions, and those of a symbolic order, stay. The
    methods read the kinks of an integrand as branches, which inside a
    derivative lose its delta functions (known bugs, batch 39: the
    integral of ``Derivative(Heaviside(t - 1), t)`` over ``(0, 2)`` was
    ``0``, its ``Heaviside`` replaced by the branches ``0`` and ``1``)."""
    if not f.has(Derivative):
        return f
    rule: dict[Basic, Basic] = {}
    for node in preorder_traversal(f):
        if isinstance(node, Derivative) and node not in rule and not node.has_symbolic_order \
                and not any(isinstance(g, AppliedUndef) for g in preorder_traversal(node.expr)):
            rule[node] = node.doit()
    return as_expr(f._xreplace_evaluated(rule)) if rule else f


def _null_conditions_dropped(f: Expr, x: Symbol) -> Expr:
    """``f`` with the equations ``Eq(p, q)`` in the conditions of its
    ``Piecewise``, ``p - q`` a polynomial of positive degree in ``x``,
    false (and ``Ne`` true): they hold at finitely many points of the
    range, a set of measure zero (``Piecewise((0, Eq(y, 0) | Eq(z, 0)),
    ((1 - cos(pi*y*z))/(y*z), True))``, the inner integral of
    sympy/sympy#5741, came back unevaluated in ``y``). Not with a
    ``DiracDelta``, whose value at those points matters."""
    if not f.has(Piecewise) or f.has(DiracDelta):
        return f
    rule: dict[Basic, Basic] = {}
    for node in f.atoms(Piecewise):
        if not isinstance(node, Piecewise):
            continue
        for pair in node.args:
            if not isinstance(pair, ExprCondPair):
                continue
            for relation in pair.cond.atoms(Eq, Ne):
                if not isinstance(relation, (Eq, Ne)):
                    continue
                difference = expand(relation.lhs - relation.rhs)
                if difference.has(x) and difference.is_polynomial(x):
                    rule[relation] = false if isinstance(relation, Eq) else true
    return as_expr(f._xreplace_evaluated(rule)) if rule else f


def _cosine_integrals_as_series(f: Expr, x: Symbol, a: Expr, b: Expr) -> Expr:
    """``f`` with ``Ci(u)`` written ``EulerGamma + log(u) - Cin(u)`` and
    ``Chi(u)`` written ``EulerGamma + log(u) + Cinh(u)`` (principal
    logarithms, both identities hold on the whole plane), the entire
    functions ``Cin(u) = u**2/4*hyper((1, 1), (3/2, 2, 2), -u**2/4)`` and
    ``Cinh(u)`` (the same at ``u**2/4``) as series, when the logarithms of
    ``x`` then cancel and the range is finite: the integrand is a
    hypergeometric series which integrates term by term (``(EulerGamma +
    log(pi**2*z) - Ci(pi**2*z))/z`` over ``(0, pi)``, the last integral of
    sympy/sympy#5741, was left unevaluated); ``f`` itself otherwise."""
    if a.has(oo, -oo) or b.has(oo, -oo) or not any(
            isinstance(node, (CiNode, ChiNode)) and node.has(x) for node in preorder_traversal(f)):
        return f
    rule: dict[Basic, Basic] = {}
    for node in preorder_traversal(f):
        if isinstance(node, (CiNode, ChiNode)) and node.has(x):
            u = as_expr(node.args[0])
            sign = -1 if isinstance(node, CiNode) else 1
            rule[node] = EulerGamma + log(u) + sign * u**2 / 4 * hyper([1, 1], [Rational(3, 2), 2, 2], sign * u**2 / 4)
    rewritten = expand(expand_log(as_expr(f.xreplace(rule))))
    if any(isinstance(node, Log) and node.has(x) for node in preorder_traversal(rewritten)):
        return f
    return rewritten


def _atoms_outside_integrals(e: Basic, *types: type[Basic]) -> set[Basic]:
    """The nodes of ``e`` of the ``types`` which are not inside an
    unevaluated ``Integral``: the kinks of an integrand in the inner
    variable of such an integral are no kinks in the outer one (the
    Heaviside(z - x) of the inner integral in x made the integral over z
    of the second step of sympy/sympy#6427 a case on the bound x)."""
    found: set[Basic] = set()
    stack: list[Basic] = [e]
    while stack:
        node = stack.pop()
        if isinstance(node, Integral):
            continue
        if isinstance(node, types):
            found.add(node)
        stack.extend(node.args)
    return found


def _moving_conditions(f: Expr, x: Symbol) -> bool:
    """Whether a condition of a ``Piecewise`` of ``f`` (outside the
    unevaluated integrals) has ``x`` and another symbol. (The kinks of
    ``Abs``, ``sign`` and the others keep the methods on the whole range,
    where the periodic ones, ``Abs(sin(k*t))``, are handled.)"""
    for node in _atoms_outside_integrals(f, Piecewise):
        for pair in node.args:
            if isinstance(pair, ExprCondPair) and x in pair.cond.free_symbols and pair.cond.free_symbols - {x}:
                return True
    return False


def _with_abstract_exponent(f: Expr, x: Symbol, a: Expr, b: Expr,
                            integral: Callable[[Expr, Assumptions], Expr]) -> Optional[Expr]:
    """``K*exp(A*x**2 + B*x + C)`` (``K`` free of ``x``) with compound
    coefficients ``A``, ``B`` of the parameters: the integral of
    ``exp(alpha*x**2 + beta*x)`` with new symbols, its cases included,
    and ``A``, ``B`` put back. The integral is an identity in ``alpha``
    and ``beta``, so it holds at every value of the parameters, and its
    cases become cases of the parameters (``Eq(alpha, 0)`` is ``Eq(2*c*d,
    0)``). ``exp(-2*c*d*x*(1 - x) - 2*c*x)`` over ``(0, p)``,
    sympy/sympy#6524, was left unevaluated: the methods took the
    products of the parameters for unknown signs. ``None`` when ``f`` is
    not of that form or the coefficients are plain symbols already."""
    constant, dependent = f.as_independent(x, as_Add=False)
    if not isinstance(dependent, Exp) or a.has(x) or b.has(x):
        return None
    exponent = expand(as_expr(dependent.args[0]))
    if not exponent.is_polynomial(x):
        return None
    try:
        coefficients = Poly(exponent, x).all_coeffs()
    except BasePolynomialError:
        return None
    if len(coefficients) != 3:
        return None
    A, B, C = coefficients
    if all(isinstance(e, (Symbol, Integer, Rational)) for e in (A, B)) or not (A.free_symbols | B.free_symbols):
        return None
    alpha, beta = Dummy('alpha'), Dummy('beta')
    value = integral(exp(alpha * x**2 + beta * x), None)
    if is_unevaluated(value):
        return None
    return constant * exp(C) * as_expr(value._xreplace_evaluated({alpha: A, beta: B}))


def _with_exact_floats(f: Expr, x: Symbol, a: Expr, b: Expr,
                       integrate: Callable[[Expr, Expr, Expr], Expr]) -> Optional[Expr]:
    """The integral of ``f`` over ``(a, b)`` without parameters and with
    decimal numbers (``Float``): computed with each decimal replaced by
    the rational number it is written as (``0.5`` by ``1/2``, as SymPy's
    ``nsimplify(rational=True)``), and the exact value evaluated at the
    precision of the decimals; ``None`` when there is no decimal, when
    there are parameters, or when the exact integral is not found (the
    decimals are kept then). A closed form with decimals in it loses its
    digits when its terms cancel: ``v**2*exp(-1.0*v**2)`` over ``(10,
    oo)`` was ``1.86e-43 - 2.16e-14*sqrt(pi)``, about ``-3.8e-14``, where
    the integral is ``1.87e-43`` (sympy/sympy#14637), and ``(1 -
    x**2)**0.5/(4*x)`` over ``(1/sqrt(2), 1)`` was left unevaluated, which
    with ``1/2`` is ``-sqrt(2)/8 + log(1 + sqrt(2))/4`` (sympy/sympy#23494,
    where SymPy's value has the wrong sign)."""
    if not any(isinstance(node, Float) for e in (f, a, b) for node in preorder_traversal(e)):
        return None
    if (f.free_symbols - {x}) or a.free_symbols or b.free_symbols:
        return None
    precision = 0
    rule: dict[Basic, Basic] = {}
    for e in (f, a, b):
        for node in preorder_traversal(e):
            if isinstance(node, Float) and node not in rule:
                rule[node] = number_from_fraction(Fraction(str(node)))
                precision = max(precision, node.precision)
    value = _with_symbolic_floats(f, x, a, b, rule, integrate)
    if value is None:
        value = integrate(as_expr(f.xreplace(rule)), as_expr(a.xreplace(rule)), as_expr(b.xreplace(rule)))
    if is_unevaluated(value) or value.free_symbols:
        return None
    # (evaluated exactly to the precision of the decimals: their terms
    # cancel, (1 - erf(15.6...))*exp(243.29...) is of size 1e-107)
    return value.evalf(max(prec_to_dps(precision), 1))


def _with_symbolic_floats(f: Expr, x: Symbol, a: Expr, b: Expr, rule: Mapping[Basic, Basic],
                          integrate: Callable[[Expr, Expr, Expr], Expr]) -> Optional[Expr]:
    """The integral of :func:`_with_exact_floats` with each decimal which
    is not an exponent nor an integer replaced by a positive symbol times
    its sign, and the rational numbers put in the closed form afterwards:
    the integral with rationals of twenty digits spent 30 to 80 s in the
    factorisations of their numerators (``9.06603243541811e-6*v**2*exp(
    -2.26650810885453e-6*v**2)`` over ``(10360.5809078537, oo)``,
    sympy/sympy#14637), the one with symbols takes two seconds. ``None``
    when that integral has no value, or a case or an integral is left
    once the numbers are in, under a fifth of the time limit."""
    exponents = {node.exp for e in (f, a, b) for node in preorder_traversal(e) if isinstance(node, Pow)}
    symbols: dict[Basic, Basic] = {}
    values: dict[Symbol, Expr] = {}
    for key, exact in rule.items():
        if key in exponents or not isinstance(exact, Rational) or isinstance(exact, Integer) or exact == 0:
            continue
        magnitude = abs(exact)
        found = [s for s, v in values.items() if v == magnitude]
        if found:
            symbol = found[0]
        else:
            symbol = _fresh('c%d' % len(values), positive=True)
            values[symbol] = magnitude
        symbols[key] = symbol if exact > 0 else -symbol
    if not symbols:
        return None
    for key, exact in rule.items():
        if key not in symbols:
            symbols[key] = exact
    budget = None if settings.timeout is None else settings.timeout / 5
    value = attempt(lambda: integrate(as_expr(f.xreplace(symbols)), as_expr(a.xreplace(symbols)),
                                      as_expr(b.xreplace(symbols))), budget, native=True)
    if value is None or is_unevaluated(value):
        return None
    numeric = as_expr(value.subs(list(values.items())))
    if numeric.free_symbols or numeric.has(Piecewise, nan, zoo) or is_unevaluated(numeric):
        return None
    return numeric


def _even_pole(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions) -> Optional[Expr]:
    """The integral of ``k*(x - c)**(-2*m)`` over ``(a, b)`` with symbols
    in ``a``, ``b`` or ``c``, with all its cases: the antiderivative where
    the pole is outside, ``oo`` (for ``k > 0``) where it is in the range,
    the opposite over a reversed range (the bug: ``1/x**2`` over ``(a, b)``
    was unevaluated for ``a < 0 < b``, and ``oo`` over ``(0, b)`` for ``b <
    0`` too). ``None`` for another integrand, a ``k`` whose sign is not
    that of a number, or symbols which are not real."""
    k, power = f.as_independent(x, as_Add=False)
    if not isinstance(power, Pow) or not isinstance(power.exp, Integer) or power.exp.p >= 0 or power.exp.p % 2 \
            or not k.is_number or k.is_real is not True or k == S.Zero:
        return None
    slope = power.base.diff(x)
    if not slope.is_number or slope.is_real is not True or slope == S.Zero:
        return None
    if a in (oo, -oo) or b in (oo, -oo):
        return None
    c = expand(-_subs(power.base, x, S.Zero) / slope)
    if not (a.free_symbols | b.free_symbols | c.free_symbols) or any(e.has(I, nan, zoo) for e in (a, b, c)):
        return None
    symbols = sorted(a.free_symbols | b.free_symbols | c.free_symbols, key=lambda s: s.name)
    if any(isinstance(s, Symbol) and s.is_extended_real is False for s in symbols):
        return None
    value = f * (x - c) / (power.exp + 1)
    outside = _subs(value, x, b) - _subs(value, x, a)
    infinity = oo if _is(k > 0) else -oo
    cases = [(S.Zero, eq(a, b)),
             (together(outside), or_(and_(lt(c, a), lt(c, b)), and_(gt(c, a), gt(c, b)))),
             (infinity, and_(lt(a, b), le(a, c), le(c, b))),
             (-infinity, and_(lt(b, a), le(b, c), le(c, a)))]
    kept: list[tuple[Expr, Boolean]] = []
    for value_, condition in cases:
        if condition is false:
            continue
        statement = condition
        verdict = attempt(lambda: ask(statement, assumptions), 2.0, native=True)
        if verdict is True:
            kept.append((value_, true))
            break
        if verdict is None:
            kept.append((value_, condition))
    if not kept:
        return None
    if kept[-1][1] is not true:
        real = [element(s, Reals) for s in symbols]
        if all(ask(statement, assumptions) is True for statement in real):
            # (the cases are all there are for real symbols)
            kept[-1] = (kept[-1][0], true)
        else:
            kept.append((Integral(f, x, a, b), true))
    return piecewise(*kept)


def _divergent_by_orientation(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions,
                              compute: Callable[[Assumptions], Expr]) -> Optional[Expr]:
    """The integral which diverges at a finite end which is a number, the
    other end ``p`` having symbols which may be on either side of it: the
    infinity for each side, and 0 for the range of length 0 (the bug:
    ``exp(x)/x**2`` over ``(0, b)`` was ``oo`` for every real ``b``, and it
    is ``-oo`` for ``b < 0``). ``None`` when nothing diverges there or the
    order of the ends is known."""
    if a.is_number == b.is_number or a in (oo, -oo) or b in (oo, -oo):
        return None
    end = a if a.is_number else b
    if _finite_at(f, x, end) or any(_ask_quickly(statement, assumptions) is not None for statement in (a < b, b < a)):
        return None
    integrator = _Integrator(assumptions)
    if not any(integrator._divergence_at(f, x, end, side) is not None for side in ('+', '-')):
        return None
    before, after = compute(_with(assumptions, [a < b])), compute(_with(assumptions, [b < a]))
    if before not in (oo, -oo) or after not in (oo, -oo):
        return None
    if before == after:
        return piecewise((S.Zero, eq(a, b)), (before, true))
    return piecewise((S.Zero, eq(a, b)), (before, lt(a, b)), (after, true))


def _ask_quickly(statement: Boolean, assumptions: Assumptions) -> Optional[bool]:
    return attempt(lambda: ask(statement, assumptions), 2.0, native=True)


def _hypergeometric_condition(value: Expr, condition: Boolean, assumptions: Assumptions) -> Boolean:
    """The statements of :func:`.conditions.lower_parameters_defined` for
    ``value`` which the ``condition`` and the assumptions leave open."""
    conditions: list[Boolean] = []
    for statement in lower_parameters_defined(value):
        open_statement = statement
        verdict = attempt(lambda: ask(open_statement, _with(assumptions, [condition])), 2.0, native=True)
        if verdict is not True:
            conditions.append(statement)
    return and_(*conditions)


def _listed_assumptions(assumptions: Assumptions) -> Assumptions:
    """A conjunction of assumptions as the list of its terms, the form
    the methods read (the bug: ``1/((x + a)*(x + b))`` over ``(0, 1)``
    under ``element(a, Reals) & element(b, Reals)`` had no case ``a = b``
    and other values than under the list of the two statements)."""
    if isinstance(assumptions, And):
        return [to_boolean(term) for term in assumptions.args]
    return assumptions


def _with_open_cases(value: Expr, open_cells: Sequence[Boolean]) -> Expr:
    """The cases of ``value`` with those of the cells in which the
    integral converges and no value was found (``open_cells``, as
    conditions on the parameters), each with the unevaluated integral of
    the last case, before that case: ``Piecewise((v, a < 0),
    (Integral(...), a > 1), (Integral(...), True))`` says that the case
    ``a > 1`` is one of the integral and has no value yet, which the
    last case alone does not (it holds where the integral diverges
    too). A value whose last case is not the unevaluated integral
    without a condition is left as it is, as is a cell whose condition
    has a case already. (The class, not the function ``piecewise``,
    which gives the cases of one value one case.)

    The bug: a cell whose computation ran out of its time was left out
    without a trace, so that the same integral had more or fewer cases
    as the machine was loaded, and nothing in the value told a cell
    which was not finished from one where the integral diverges.
    """
    if not open_cells or not isinstance(value, Piecewise):
        return value
    pairs = _pairs(value)
    otherwise, last = pairs[-1]
    if last is not true or not isinstance(otherwise, Integral):
        return value
    named = [condition for _, condition in pairs]
    added: list[tuple[Expr, Boolean]] = []
    for condition in open_cells:
        if condition not in named:
            named.append(condition)
            added.append((otherwise, condition))
    if not added:
        return value
    return Piecewise(*(pairs[:-1] + added + [pairs[-1]]))


#: the cases beside the isolated values which may exhaust the others together
_EXHAUSTING_CASES: Final = 4


def _covers_the_line(conditions: Sequence[Boolean], assumptions: Assumptions) -> Optional[bool]:
    """Whether one of the ``conditions``, built from relations of one
    real parameter with real numbers, holds at every value of the
    parameter which the assumptions (relations of this kind too) admit:
    each is constant between two neighbouring bounds, so that the bounds
    and a rational number between each two of them decide. ``None`` for
    other conditions. (The general ``ask`` took two seconds for each of
    the cases of ``sqrt(t**3 - a)/(t + 2)**3`` over ``(1, oo)``.)"""
    statements = _items(assumptions)
    symbols = {q for e in list(conditions) + statements for q in e.free_symbols}
    if len(symbols) != 1:
        return None
    (p,) = symbols
    if not isinstance(p, Symbol):
        return None
    within = [statement for statement in statements if statement != element(p, Reals)]
    if p.is_extended_real is not True and len(within) == len(statements):
        return None
    bounds: list[tuple[mpmath.mpf, Expr]] = []
    with working_digits(40):
        for condition in list(conditions) + within:
            atoms = [atom for atom in condition.atoms(Relational) if isinstance(atom, Relational)]
            rest = condition.replace(lambda node: isinstance(node, Relational), lambda node: true)
            if rest.free_symbols or not atoms:
                return None
            for atom in atoms:
                bound = atom.rhs if atom.lhs == p else atom.lhs
                if p not in (atom.lhs, atom.rhs) or bound.free_symbols:
                    return None
                if bound in (oo, -oo):
                    continue
                number = numeric_value(bound, mpmath.mp.prec)
                if number is None or bound.is_real is not True:
                    return None
                if all(bound != other for _, other in bounds):
                    bounds.append((mpmath.re(number), bound))
        bounds.sort(key=lambda item: item[0])
        # (bounds which are not told apart decide nothing)
        if any(above - below < mpmath.mpf('1e-20') * (1 + abs(above))
               for (below, _), (above, _) in zip(bounds[:-1], bounds[1:])):
            return None
        points: list[Expr] = [bound for _, bound in bounds]
        if not bounds:
            points.append(S.Zero)
        else:
            points.append(Integer(int(mpmath.floor(bounds[0][0])) - 1))
            points.append(Integer(int(mpmath.ceil(bounds[-1][0])) + 1))
            for (below, _), (above, _) in zip(bounds[:-1], bounds[1:]):
                middle = (below + above) / 2
                points.append(Rational(int(mpmath.floor(middle * 2**100)), 2**100))
    for point in points:
        rule: dict[Symbol, Expr] = {p: point}
        admitted = [_xr_boolean(statement, rule) for statement in within]
        if any(truth is S.false for truth in admitted):
            continue
        truths = [_xr_boolean(condition, rule) for condition in conditions]
        if any(truth is true for truth in truths):
            continue
        if any(truth is not S.false for truth in truths) or any(truth is not true for truth in admitted):
            return None
        return False
    return True


def _exhausted_by_points(value: Expr, assumptions: Assumptions) -> Expr:
    """A value whose cases are isolated values of the parameters
    (``Eq(p, v)``) and a case whose condition holds everywhere else
    under the assumptions (or a few cases whose conditions do together),
    with the case which completes them as the last one, without a
    condition, and the cases after it (the unevaluated integral) left
    out: ``Piecewise((0, Eq(a, 0)), (v, a**(-2) > 0), (Integral(...),
    True))`` for a real ``a`` is ``Piecewise((0, Eq(a, 0)), (v,
    True))``. The isolated values come first or among the others (the
    bug: the cases ``a <= 0``, ``a < 2``, ``Eq(a, 2)`` and ``a > 2`` of
    ``1/(sqrt((t + 1)*(t + a))*(t + 2))`` over ``(0, oo)`` for a real
    ``a`` were followed by the unevaluated integral)."""
    if not isinstance(value, Piecewise):
        return value
    pairs = _pairs(value)
    points: list[Boolean] = []
    others: list[Boolean] = []
    for i, (e, condition) in enumerate(pairs):
        if condition is true or (not _gives_a_value(e) and (others or not condition_point(condition))):
            return value
        if condition_point(condition):
            points.append(condition)
        else:
            others.append(condition)
        if not others:
            continue
        on_the_line = _covers_the_line(points + others, assumptions)
        if on_the_line is True:
            if condition_point(condition) and not condition_point(pairs[i - 1][1]):
                # (the isolated value, at which no case before it holds,
                # first: (0, Eq(a, 0)), (v, True))
                return Piecewise(*(pairs[:i - 1] + [pairs[i], (pairs[i - 1][0], true)]))
            return Piecewise(*(pairs[:i] + [(e, true)]))
        if on_the_line is False or not points:
            continue
        if len(others) > _EXHAUSTING_CASES:
            return value
        # (the cases together: b < 0 and b > 0 after Eq(b, 0))
        together = or_(*others)
        try:
            verdict = attempt(lambda: ask(together, _with(assumptions, [not_(c) for c in points])), 2.0,
                              native=True)
        except TypeError:
            verdict = None
        if verdict is True:
            return Piecewise(*(pairs[:i] + [(e, true)]))
    return value


def _checked_limit(value: Expr, point: Point, g: Expr, x: Symbol, a: Expr, b: Expr,
                   assumptions: Assumptions) -> Optional[Expr]:
    """The limit of the branch of ``value`` taken at the point (one
    parameter), when it is finite and agrees with the quadrature of
    ``Integral(g, (x, a, b))``, ``g`` the integrand at the point;
    ``None`` otherwise. The condition of the branch which is left on the
    other parameters at the point stays that of the value (the bug:
    ``(a - 1)/((t - a)*(t - b))`` over ``(0, 1)`` was 0 at ``b = 0`` for
    every ``a``, where it diverges, the limit of the branch of ``a = b =
    1`` or ``a = 1`` checked at the one sample ``a = 1``)."""
    if len(point) != 1 or not settings.numerical_checks:
        return None
    ((p, v),) = point.items()
    for e, condition in (_pairs(value) if isinstance(value, Piecewise) else [(value, true)]):
        holds = _xr_boolean(condition, point)
        if is_unevaluated(e) or isinstance(holds, BooleanFalse):
            continue
        found = attempt(lambda: limit(e, p, v, '+-'), None if settings.timeout is None else settings.timeout / 4,
                        native=True)
        if found is None or found.is_finite is not True or found.has(Limit):
            return None
        if holds is true:
            return found if verify_numerically(found, g, x, a, b, assumptions) is True else None
        if verify_numerically(found, g, x, a, b, _with(assumptions, [holds])) is not True:
            return None
        return Piecewise((found, holds), (Integral(g, x, a, b), true))
    return None


def _smooth_in(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` is built from ``x``, terms free of ``x``, sums,
    products, powers with a nonnegative integer exponent and undefined
    functions (with their derivatives and substitutions) of such
    arguments: an entire function of ``x``, the undefined functions being
    taken as smooth (``docs/conventions.md``)."""
    if not e.has(x) or e == x:
        return True
    if isinstance(e, (Add, Mul)):
        return all(_smooth_in(as_expr(t), x) for t in e.args)
    if isinstance(e, Pow):
        return isinstance(e.exp, Integer) and e.exp.p >= 0 and _smooth_in(e.base, x)
    if isinstance(e, AppliedUndef):
        return all(_smooth_in(as_expr(t), x) for t in e.args)
    if isinstance(e, Derivative):
        return not e.has_symbolic_order and _smooth_in(e.expr, x)
    if isinstance(e, Subs):
        return (not any(s == x for s in e.variables) and _smooth_in(e.expr, x)
                and all(_smooth_in(u, x) for u in e.point))
    return False


def _of_undefined_functions(f: Expr, x: Symbol, a: Expr, b: Expr,
                            assumptions: Assumptions) -> Optional[ConditionalValue]:
    """``F(b) - F(a)`` for an integrand with undefined functions of ``x``
    whose antiderivative ``F`` is smooth in the sense of
    :func:`_smooth_in` and finite ends (the fundamental theorem of
    calculus: ``Integral(f(t).diff(t), (t, 0, x))`` is ``f(x) - f(0)``,
    sympy/sympy#6407); ``None`` otherwise. The undefined functions are
    taken as smooth, as SymPy does (``docs/conventions.md``)."""
    if not f.has(x) or not any(isinstance(node, AppliedUndef) for node in preorder_traversal(f)):
        return None
    if a.has(oo, -oo, zoo, nan) or b.has(oo, -oo, zoo, nan) or not _smooth_in(f, x):
        return None
    from .indefinite import verified_antiderivative
    found = verified_antiderivative(f, x, assumptions)
    if found is None or not _smooth_in(found[0], x):
        return None
    F = found[0]
    return ConditionalValue(as_expr(F.subs(x, b)) - as_expr(F.subs(x, a)))


def conditional_integral(f: Expr, x: Symbol, a: Expr, b: Expr,
                         assumptions: Assumptions = None,
                         principal_value: bool = False,
                         finite_part: bool = False,
                         regularize: bool = False,
                         open_cells: Optional[list[Boolean]] = None,
                         settled: Optional[list[Boolean]] = None) -> Optional[ConditionalValue]:
    """The value of ``Integral(f, (x, a, b))`` with the condition on the
    parameters under which it holds, or ``None``.

    ``open_cells``, when a list is given, receives the cells of the
    case analysis on the real parameters in which the integral
    converges and no value was found, as conditions on the parameters
    (:func:`definite_integral` names them in its cases); ``settled`` the
    conditions of the cases which leave out every isolated value of the
    parameter at which their value is not defined.

    The methods of this package run under half of the time limit of the
    settings, so that the last method (the Meijer G-function theorems and
    an antiderivative at the endpoints) gets the other half when they
    fail; a value they find under a condition the assumptions do not
    settle is kept unless the last method finds an unconditional one.

    A plain (complex) parameter in the exponents of the integrand is
    taken first by :mod:`.plainparameters`: the value under the exact
    condition of absolute convergence, an open region written with ``re``
    and ``im`` (its boundary and the isolated zeros of the coefficients
    outside it are left to the other methods and to the cases of the
    isolated values; see ``docs/conventions.md``, "Plain parameters in the
    conditions of definite integrals"). An end not known to be real makes
    the integral the one along the straight segment (:mod:`.segments`,
    "Ends not known to be real" there).

    >>> from sympy_extras.core import symbols, oo
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.definite import conditional_integral
    >>> x, a = symbols('x a')
    >>> conditional_integral(exp(-a*x), x, 0, oo)
    ConditionalValue(1/a, re(a) > 0)
    """
    assumptions = _listed_assumptions(assumptions)
    f, a, b = _with_equalities(_derivatives_evaluated(to_expr(f)), to_expr(a), to_expr(b), x, assumptions)
    if principal_value and not (finite_part or regularize):
        # the principal value, asked for: the limits of the symmetric
        # excisions at the poles inside the range and at the infinite ends
        # (integration round 32, task CR2)
        from .principalvalues import cauchy_principal_value
        value = attempt(lambda: cauchy_principal_value(f, x, a, b, assumptions), settings.timeout, native=True)
        if value is not None:
            return value
    if not (principal_value or finite_part or regularize):
        smooth = _of_undefined_functions(f, x, a, b, assumptions)
        if smooth is not None:
            return smooth
        # plain (complex) parameters in the exponents: the value under the
        # exact condition of absolute convergence, a half-plane re(v) > 7
        # rather than Abs(arg(v - 7)) < pi/2 (the bugs: t**(I*v)*exp(-s*t)
        # over (0, oo) had the condition I*v > -1, which holds for no real
        # v; exp(-a*exp(u) - u*v) was unevaluated after 90 s)
        from .plainparameters import plain_parameter_integral
        plain = plain_parameter_integral(f, x, a, b, assumptions)
        if plain is not None:
            return plain
        # Fourier integrals whose poles cross the real line as the plain
        # parameters vary: one case per half plane of the poles (gaps round,
        # task IC; x*sin(a*x)/(x**2 - b**2) over (0, oo) stopped at the
        # parametric poles after 90-210 s before any method ran)
        from .residues import crossing_oscillatory_integral
        crossing = attempt(lambda: crossing_oscillatory_integral(f, x, a, b, assumptions), settings.timeout,
                           native=True)
        if crossing is not None:
            return crossing
        # an end not known to be real: the integral along the segment (the
        # bug: 1/x over (1, b) was log(Abs(b)) for every b, the
        # antiderivative of the real line)
        from .segments import segment_rational_integral
        along = segment_rational_integral(f, x, a, b, assumptions)
        if along is not None:
            return along
        rooted = _by_the_real_root(f, x, a, b, assumptions, open_cells, settled)
        if rooted is not None:
            return rooted
    found = _conditional_integral(f, x, a, b, assumptions, principal_value, finite_part, regularize, open_cells,
                                  settled)
    if (found is None or found.value.has(nan)) and not (principal_value or finite_part or regularize):
        # no value for a plain parameter alone in an exponent: the value for
        # positive parameters continued analytically (the bug:
        # exp(-t*cosh(x)) over (0, oo) was besselk(0, t) for a positive t
        # and unevaluated after 12 s for a plain one)
        from .plainparameters import continued_plain_integral
        continued = continued_plain_integral(f, x, a, b, assumptions,
                                             lambda g, y, lower, upper, statements: conditional_integral(
                                                 g, y, lower, upper, statements))
        if continued is not None:
            found = continued
    if (found is None or found.condition is not true) and (a.free_symbols or b.free_symbols) \
            and not (principal_value or finite_part or regularize) \
            and settings.numerical_checks and _real_bounds(a, b) and not _nested_complex_powers(f):
        # ends with parameters, where the methods have no value: the
        # regions of the space of the parameters of the integrand and of
        # the ends (the bug: 1/(t**2 - a) over (0, b) came back
        # unevaluated; the pole sqrt(a) lies in the range, where the
        # integral diverges, for b**2 >= a > 0 only); or have one under a
        # condition, which leaves out the walls where a singularity is at
        # an end: the cases of the regions come first, and the value of
        # the methods where they claim nothing (the bug: 1/sqrt(t - a)
        # over (0, b) had its value for Ne(a, 0) & Ne(a, b) alone, and the
        # unevaluated integral at a = 0 and a = b, where the singularity
        # is integrable and the same formula holds)
        regions = _parameter_regions(f, x, a, b, assumptions, True)
        if regions is not None:
            found = _cases_before(regions.complete(lambda: None), found)
    elif found is not None and found.cases() is None and (a.free_symbols or b.free_symbols) \
            and not (principal_value or finite_part or regularize) \
            and settings.numerical_checks and _real_bounds(a, b) and not _nested_complex_powers(f):
        # a value of the methods for every value of the parameters of the
        # ends: checked in each region of their space, the samples of the
        # other checks falling in some of them only, and replaced by the
        # cases of the regions when one refutes it (the bug: log(t) over
        # (0, b) with a real b was b*log(Abs(b)) - b, the integral of
        # log(Abs(t)), which lacks I*pi*b for b < 0; log(b - t) over (0,
        # b) was b*(log(-b) - 1 - I*pi), right for b > 0 alone)
        regions = _parameter_regions(f, x, a, b, assumptions, True)
        if regions is not None and regions.refutes(found.value):
            kept = found
            found = regions.complete(lambda: kept)
    if not (principal_value or finite_part or regularize):
        found = _with_removable_singularities(found, f, x, a, b, assumptions)
        found = _with_zero_integrand(found, f, x, a, b, assumptions)
    if found is not None and found.condition is not true and found.cases() is None and found.condition.has(Arg):
        # a condition on an argument which the last method leaves as it
        # is, in its real form under the assumptions (Abs(arg(a**(-2)))
        # <= 0 for a real a is a**(-2) > 0)
        condition = found.condition
        real_condition = attempt(lambda: decide(condition, assumptions), 2.0, native=True)
        if real_condition is not None:
            found = ConditionalValue(found.value, real_condition)
    if not (principal_value or finite_part or regularize):
        # the methods read the range as real: for an end not known to be
        # real, a value along the segment which avoids the singular points
        # (the bug: log(x)/x over (1, b) was log(b)**2/2 for every b, the
        # segment passing through the pole 0 for a negative b)
        from .segments import checked_on_segment
        found = checked_on_segment(found, f, x, a, b, assumptions)
    return found


#: how many calls of :func:`_real_parts_value` are running
_REAL_PARTS_DEPTH: list[int] = [0]


def _real_parts_value(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions,
                      negative_bases: bool) -> Optional[ConditionalValue]:
    """:func:`.realparts.real_parts_integral` under half the time limit,
    when :func:`.realparts.needs_real_parts` says it applies, and not
    inside another call: the method integrates its pieces by
    :func:`definite_integral`, which came back to it on every piece (20
    levels, each with half the time left: the complete elliptic integral
    of 1/sqrt((1 - x**2)*(1 - t**2*x**2)) went from 3 s to 38 s, and to
    its time limit under load)."""
    from .realparts import needs_real_parts, real_parts_integral
    if _REAL_PARTS_DEPTH[0] > 0 or not needs_real_parts(f, x, a, b, negative_bases):
        return None
    budget = None if settings.timeout is None else settings.timeout / 2
    _REAL_PARTS_DEPTH[0] += 1
    try:
        return attempt(lambda: real_parts_integral(f, x, a, b, assumptions), budget, native=True)
    finally:
        _REAL_PARTS_DEPTH[0] -= 1


def _complex_rational(f: Expr, x: Symbol, a: Expr, b: Expr) -> bool:
    """Whether ``f`` is a rational function of ``x`` with numbers for
    coefficients, ``I`` among them, over a finite range with numerical
    ends: the integrals which :func:`.residues.finite_rational_integral`
    computes when the poles can be had, and nothing else does when they
    cannot."""
    if not (f.has(I) and f.free_symbols == {x} and a.is_number and b.is_number and a.is_finite is True
            and b.is_finite is True and f.is_rational_function(x) is True):
        return False
    from .residues import rational_function
    fraction = rational_function(f, x)
    # I in a factor whose product is real, 1/((x - I)**2*(x + I)**2), is
    # not one (the other methods have its real forms)
    return fraction is not None and any(c.is_extended_real is not True for c in
                                        fraction.numerator.all_coeffs() + fraction.denominator.all_coeffs())


def _parametric_complex_rational(f: Expr, x: Symbol, a: Expr, b: Expr) -> bool:
    """Whether ``f`` is a rational function of ``x`` with parameters and
    ``I`` in its coefficients over a finite range with numerical ends:
    the integrals which :func:`.residues.finite_rational_integral` tries
    first, the other methods following when it has no value."""
    if not (f.has(I) and len(f.free_symbols) > 1 and x in f.free_symbols and a.is_number and b.is_number
            and a.is_finite is True and b.is_finite is True and f.is_rational_function(x) is True):
        return False
    from .residues import rational_function
    fraction = rational_function(f, x)
    return fraction is not None and any(c.has(I) for c in
                                        fraction.numerator.all_coeffs() + fraction.denominator.all_coeffs())


def _conditional_integral(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions,
                          principal_value: bool, finite_part: bool, regularize: bool,
                          open_cells: Optional[list[Boolean]] = None,
                          settled: Optional[list[Boolean]] = None) -> Optional[ConditionalValue]:
    """:func:`conditional_integral` by the methods on the range as it
    is given, the equalities of the assumptions applied.

    Integrands with ``re``, ``im``, ``conjugate``, ``Abs``, ``sign`` or
    ``arg`` of complex functions of ``x``, on a real range or a segment, go
    first through the pieces where they are analytic (integration round 32,
    task CP2). An answer of that method under a condition waits for the
    other methods, which may hold everywhere, and is given only when they
    find none: the complete elliptic integral of ``1/sqrt((1 - x**2)*(1 -
    t**2*x**2))`` is ``elliptic_k(t**2)`` for every ``t``, and the real
    parts gave it for a real ``t`` only."""
    conditional_parts: Optional[ConditionalValue] = None
    if not (principal_value or finite_part or regularize):
        parts = _real_parts_value(f, x, a, b, assumptions, False)
        if parts is not None and parts.condition is true:
            return parts
        conditional_parts = parts
    found = _conditional_integral_by_methods(f, x, a, b, assumptions, principal_value, finite_part, regularize,
                                             open_cells, settled)
    return conditional_parts if found is None else found


def _conditional_integral_by_methods(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions,
                                     principal_value: bool, finite_part: bool, regularize: bool,
                                     open_cells: Optional[list[Boolean]] = None,
                                     settled: Optional[list[Boolean]] = None) -> Optional[ConditionalValue]:
    integrator = _Integrator(assumptions, principal_value=principal_value, finite_part=finite_part,
                             regularize=regularize)
    if _real_bounds(a, b) and _nested_complex_powers(f) and not (principal_value or finite_part or regularize):
        unwrapped = _branchwise(integrator, f, x, a, b)
        if unwrapped is not None:
            return unwrapped
    if not _real_bounds(a, b) or _nested_complex_powers(f):
        return integrator._last(f, x, a, b)
    if a == b:
        return ConditionalValue(S.Zero)
    if not (principal_value or finite_part or regularize):
        # an odd rational integrand over a symmetric range: 0 where it
        # converges, under the exact condition (known bugs, batch 37: the
        # integral of -2*x*sin(a)/((x**2 - 2*x*sin(a) + 1)*(x**2 + 2*x*sin(a)
        # + 1)) over the real line spent two minutes on the cases of the
        # parameter and stayed unevaluated)
        from .oddintegrands import odd_rational_integral
        odd = odd_rational_integral(f, x, a, b, assumptions)
        if odd is not None:
            return odd
    # a singularity or a kink whose position against the endpoints the
    # assumptions do not settle: the cases of the parameters get the whole
    # time limit, and SymPy's integrate is not asked on the whole range
    # (the bug: 1/x over (a, b) came out as -log(a) + log(b) for plain a
    # and b, integrate's answer checked at positive samples only, where
    # the integral diverges for a < 0 < b)
    computed: list[Optional[ConditionalValue]] = []

    def generic() -> Optional[ConditionalValue]:
        if not computed:
            parametric = integrator._parametric_points(f, x, a, b)
            budget = None if settings.timeout is None else settings.timeout / (1 if parametric else 2)
            computed.append(attempt(lambda: integrator.integrate(f, x, a, b, 0, False), budget, native=True))
        return computed[0]

    # one real parameter in an integrand built from polynomials by powers
    # and logarithms: the integral case by case on the line of the
    # parameter, cut where a singularity enters or leaves the range (the
    # bug: 1/(t**2 - a) over (0, 1) had the value for a < 0 only, and was
    # left unevaluated for a > 1, where it converges)
    if not (principal_value or finite_part or regularize):
        mapped = _absolute_value_orders(f, x, a, b, assumptions)
        if mapped is not None:
            return mapped
        mapped = _linear_denominator_cases(f, x, a, b, assumptions)
        if mapped is not None:
            return mapped
        mapped = _cosine_cases(f, x, a, b, assumptions)
        if mapped is not None:
            return mapped
        mapped = _exponential_cases(f, x, a, b, assumptions, open_cells)
        if mapped is not None:
            return mapped
    line = None if principal_value or finite_part or regularize else _parameter_cases(f, x, a, b, assumptions)
    if line is not None:
        integrator.without_antiderivative = line.searched_in_vain
    if line is not None and len(line.admissible) > 1:
        completed = line.complete(generic)
        if completed is not None:
            if open_cells is not None:
                open_cells.extend(line.open_cells)
            if settled is not None:
                settled.extend(line.settled)
            return completed
        if line.diverges_everywhere():
            # the integral diverges in every cell of the line and at
            # every cut: the methods on the whole line have no value,
            # and what they found was left out by the guard of the cells
            # (the bug: log(t**2 + a)/t**2 over (0, oo), the wall b = 0 of
            # log(t**2 + a)/(t**2 + b), spent an eighth of the time limit
            # in them and a second in the last method before its one
            # value, at the isolated a = 1 where the singularity is
            # removable, which the caller finds)
            return None
    # several real parameters: the integral region by region of their
    # space, cut by the same polynomials (the bug: 1/(a*t + b) over (0, 1)
    # was log((a + b)/b)/a for every real a and b, a finite complex value
    # where the pole -b/a lies in the range and the integral diverges); a
    # value of the methods on the whole space which no region confirms is
    # not returned
    regions = None if line is not None or principal_value or finite_part or regularize \
        else _parameter_regions(f, x, a, b, assumptions)
    if regions is not None and settings.numerical_checks:
        integrator.without_antiderivative = regions.searched_in_vain
        in_regions = regions.complete(generic)
        if in_regions is not None and open_cells is not None:
            open_cells.extend(regions.open_cells)
        return in_regions
    found = generic()
    parametric = integrator._parametric_points(f, x, a, b)
    guard = _pole_guard(integrator, f, x, a, b, assumptions, line)
    found = _guarded(found, guard, assumptions)
    if found is not None and _refuted(found, f, x, a, b, assumptions, integrator.continued):
        # (a refuted value of the whole line: the cells of the line of the
        # parameter by the antiderivative, when there is a line)
        if line is not None and len(line.admissible) == 1 and found.condition is true:
            completed = line.complete(lambda: None)
            if completed is not None:
                return completed
        found = None
    if found is not None and found.condition is true:
        return found
    if parametric or (found is not None and integrator.cases_found):
        return found
    if found is None and _complex_rational(f, x, a, b):
        # the partial fractions at the poles are the whole method there
        # (:meth:`_Integrator.integrate`); the last one spent 8 s on the
        # antiderivative of 1/(x**13 + x + I) in RootSum
        return None
    if found is not None and _parametric_complex_rational(f, x, a, b):
        # the condition is that of the values of the parameters at which a
        # pole lies on the range and the integral has no value (Ne(a, 0)
        # for 1/(x - 1/2 - a*I) over (0, 1)): the last method's value there
        # cannot be checked, and it was I*pi at a = 0
        return found
    if found is None and not (principal_value or finite_part or regularize):
        # powers of bases which are negative on the range, on their
        # principal branches: (sin(z)/(cos(z) - 1))**(1/3) over (0, pi)
        # (integration round 32, task CP2)
        parts = _real_parts_value(f, x, a, b, assumptions, True)
        if parts is not None:
            return parts
    fallback = _guarded(integrator._last(f, x, a, b), guard, assumptions)
    if fallback is not None and found is not None and fallback.condition is true and settings.numerical_checks \
            and not _holds_outside(fallback.value, found.condition, f, x, a, b, assumptions):
        # an unconditional answer of SymPy against a condition of the
        # methods of the package: checked where that condition fails, the
        # samples of the other check falling where both hold (the bug:
        # integrate(x**n, (x, 0, 1), meijerg=True) is gamma(n + 1)/gamma(n + 2)
        # with no condition, which the samples n > 0 confirmed, and it
        # replaced 1/(n + 1) for n > -1: a finite value where the integral
        # diverges)
        return found
    if fallback is not None and found is not None and fallback.condition is true and settings.numerical_checks \
            and not _holds_outside(fallback.value, not_(found.condition), f, x, a, b, assumptions):
        # an unconditional answer of the last method which is wrong where the
        # condition of the methods of the package holds: it holds where that
        # condition fails (checked above), the value of the package where it
        # holds (the bug: exp(-(x - x0)**2)/sqrt(x) over (0, oo) was the
        # value for x0 > 0 alone, complex for x0 < 0, where the methods had
        # found the other one, sympy/sympy#12626)
        return ConditionalValue(piecewise((found.value, found.condition), (fallback.value, true)))
    if fallback is not None and (found is None or fallback.condition is true):
        return fallback
    return found


#: the most kinks of an absolute value whose orders are enumerated
_ORDERED_KINKS: Final = 3


def _absolute_value_orders(f: Expr, x: Symbol, a: Expr, b: Expr,
                           assumptions: Assumptions) -> Optional[ConditionalValue]:
    """A piecewise polynomial over a finite range with numerical ends: a
    polynomial in ``x`` times absolute values of products of linear
    factors in ``x`` (or a ``Piecewise`` of such with conditions linear
    in ``x``), whose kinks ``r`` depend on the parameters (at most
    ``_ORDERED_KINKS`` of them). In each order of the kinks and the ends
    the sign of every ``x - r`` is fixed on each piece of the range
    between them, so the integral is a polynomial: a case of its own
    (non-strict inequalities, the value being continuous; the absolute
    value of a factor free of ``x`` is resolved by the order where it can
    be). The orders which the assumptions refute are left out (the bug:
    ``Abs((t1 - t2)*(t1 - t3)*(t2 - t3))`` over ``(0, 1)`` was left
    unevaluated, and so the iterated integral over the unit cube, ``1/30``,
    Selberg's integral at ``beta = 0``, sympy/sympy#6416)."""
    if not (a.is_number and b.is_number and a.is_finite is True and b.is_finite is True
            and _is(lt(a, b))) or not f.has(Abs, Piecewise):
        return None
    points: list[Expr] = []

    def zero_of(linear: Expr) -> Optional[Expr]:
        try:
            line = Poly(linear, x)
        except (BasePolynomialError, ValueError, TypeError):
            return None
        if line.degree() != 1:
            return None
        slope, offset = line.all_coeffs()
        if not slope.is_number or slope.is_extended_real is not True:
            return None
        return -offset / slope

    # the kinks: the zeros of the factors of the absolute values and of the
    # relations of the conditions (not inside an unevaluated integral, the
    # branch of an earlier integration which holds for no real value)
    for node in _outside_integrals(f):
        if isinstance(node, Abs) and node.has(x):
            argument = as_expr(node.args[0])
            if argument.is_polynomial(x) is not True:
                return None
            try:
                _, factors = factor_list(argument, x)
            except (BasePolynomialError, ValueError, TypeError):
                return None
            for linear, _ in factors:
                if linear.has(x):
                    zero = zero_of(linear)
                    if zero is None:
                        return None
                    points.append(zero)
        elif isinstance(node, Relational) and node.has(x):
            zero = zero_of(node.lhs - node.rhs)
            if zero is None:
                return None
            points.append(zero)
        elif isinstance(node, (Application, Pow)) and node.has(x) and not isinstance(node, (Abs, Piecewise)) \
                and not (isinstance(node, Pow) and isinstance(node.exp, Integer) and node.exp >= 0):
            return None
    kinks = [p for p in dict.fromkeys(points) if p.free_symbols]
    if len(kinks) > _ORDERED_KINKS or any(p.is_extended_real is False for p in kinks):
        return None
    fixed = sorted((p for p in dict.fromkeys(points) if not p.free_symbols and _is(lt(a, p)) and _is(lt(p, b))),
                   key=lambda p: float(to_float(p)))
    facts = _items(assumptions)
    pairs: list[tuple[Expr, Boolean]] = []
    for order in itertools.permutations(kinks):
        for below in range(len(order) + 1):
            for above in range(len(order) - below + 1):
                relations: list[Boolean] = [le(p, q) for p, q in zip(order[:-1], order[1:])]
                relations += [le(order[below - 1], a)] if below else []
                relations += [ge(order[below], a)] if below < len(order) else []
                relations += [ge(order[len(order) - above], b)] if above else []
                relations += [le(order[len(order) - above - 1], b)] if len(order) - above > 0 else []
                inside = list(order[below:len(order) - above])
                # the numbers inside the range among the kinks inside: each
                # between two of them, a case of its own
                arrangements: list[tuple[list[Expr], list[Boolean]]] = [([], [])]
                for p in fixed:
                    grown: list[tuple[list[Expr], list[Boolean]]] = []
                    for placed, extra in arrangements:
                        for slot in range(len(inside) + 1):
                            more = [ge(p, inside[slot - 1])] if slot else []
                            more += [le(p, inside[slot])] if slot < len(inside) else []
                            grown.append((placed + [p], extra + more + [Eq(Integer(slot), Integer(slot))]))
                    arrangements = grown
                for placed, extra in arrangements:
                    condition = and_(*relations, *[e for e in extra if not isinstance(e, Eq)])
                    if condition is false or attempt(lambda: satisfiable(and_(condition, *facts)), 2.0,
                                                     native=True) is False:
                        continue
                    # (decided inside the case, where the inequalities
                    # are strict: the value is continuous up to its walls)
                    strict = [lt(r.lhs, r.rhs) if isinstance(r, Le) else gt(r.lhs, r.rhs) if isinstance(r, Ge) else r
                              for r in _conjuncts(condition)]
                    if attempt(lambda: satisfiable(and_(*strict, *facts)), 2.0, native=True) is False:
                        continue
                    known = facts + strict
                    ends = sorted(set([a, b, *inside, *placed]), key=lambda p: _rank(p, a, inside, placed, known))
                    if ends[0] != a or ends[-1] != b:
                        return None
                    total: Expr = S.Zero
                    for left, right in zip(ends[:-1], ends[1:]):
                        piece = _on_piece(f, x, left, right, known + [ge(left, a), le(right, b)])
                        if piece is None:
                            return None
                        try:
                            coefficients = Poly(expand(piece), x).all_coeffs()
                        except (BasePolynomialError, ValueError, TypeError):
                            # (a coefficient whose domain is not ported, a float or I:
                            # CoercionFailed; pi is in ZZ[pi], sqrt(2) in EX)
                            return None
                        degree = len(coefficients) - 1
                        primitive = add(*[c * x**(degree - i + 1) / (degree - i + 1)
                                          for i, c in enumerate(coefficients)])
                        total = total + _subs(primitive, x, right) - _subs(primitive, x, left)
                    pairs.append((factor(expand(total)), condition))
    if not pairs:
        return None
    merged: dict[Expr, Boolean] = {}
    for value, condition in pairs:
        merged[value] = or_(merged[value], condition) if value in merged else condition
    real = all(p.is_extended_real is True or ask(element(p, Reals), assumptions) is True
               for p in f.free_symbols - {x})
    if not real:
        # (the orders hold for real parameters only: the unevaluated
        # integral for the others)
        return ConditionalValue(Piecewise(*merged.items()), or_(*merged.values()))
    if len(merged) == 1:
        return ConditionalValue(next(iter(merged)))
    # (the orders cover every real value of the parameters: the last case
    # is the rest)
    cases = list(merged.items())
    return ConditionalValue(Piecewise(*cases[:-1], (cases[-1][0], true)))


def _relations_in(condition: Boolean, x: Symbol) -> bool:
    """Whether every part of ``condition`` with ``x`` is a relation or a
    connective of such (``Contains(x, Interval(0, 1))`` is not: the
    branch it gives changes where no relation says)."""
    if isinstance(condition, Relational) or x not in condition.free_symbols:
        return True
    if isinstance(condition, (And, Or, Not)):
        return all(isinstance(a, Boolean) and _relations_in(a, x) for a in condition.args)
    return False


def _decided(condition: Boolean, known: Sequence[Boolean]) -> Optional[bool]:
    """Whether ``condition`` holds under ``known``, relation by relation
    (``ask`` leaves a conjunction undecided whose one relation is
    false)."""
    if condition is true:
        return True
    if condition is false:
        return False
    rule: dict[Basic, Basic] = {}
    for relation in condition.atoms(Relational):
        holds = ask(to_boolean(relation), list(known))
        if holds is not None:
            rule[relation] = true if holds else false
    decided = condition._xreplace_evaluated(rule) if rule else condition
    if decided is true:
        return True
    if decided is false:
        return False
    return ask(to_boolean(decided), list(known))


def _outside_integrals(e: Basic) -> Iterator[Basic]:
    """The nodes of ``e``, parents first, without those inside an
    unevaluated ``Integral``."""
    if isinstance(e, Integral):
        return
    yield e
    for argument in e.args:
        yield from _outside_integrals(argument)


def _rank(p: Expr, a: Expr, inside: Sequence[Expr], placed: Sequence[Expr], known: Sequence[Boolean]) -> int:
    """The number of the points ``a``, ``inside`` and ``placed`` below
    ``p`` under the relations ``known`` (the order of a case of
    :func:`_absolute_value_orders`)."""
    return sum(1 for q in [a, *inside, *placed] if q != p and ask(q <= p, list(known)) is True)


def _on_piece(f: Expr, x: Symbol, left: Expr, right: Expr, known: Sequence[Boolean]) -> Optional[Expr]:
    """``f`` on the piece ``(left, right)`` of the range: each absolute
    value with its sign there and each ``Piecewise`` by the branch which
    holds there, decided by the relations ``known`` (``x`` taken strictly
    between the ends); ``None`` when one is not decided."""
    middle = _fresh('m', real=True)
    inner = list(known) + [gt(middle, left), lt(middle, right)]
    # (the bounds of the ends carried to the point, which ask does not
    # chain: s <= left gives s < middle, right <= s gives middle < s)
    for fact in known:
        if isinstance(fact, (Le, Lt)):
            small, big = fact.lhs, fact.rhs
        elif isinstance(fact, (Ge, Gt)):
            small, big = fact.rhs, fact.lhs
        else:
            continue
        if big == left and small != right:
            inner.append(lt(small, middle))
        if small == right and big != left:
            inner.append(lt(middle, big))
    g = _subs(f, x, middle)
    for _ in range(_MAX_DEPTH * 4):
        innermost = [node for node in _outside_integrals(g) if isinstance(node, (Abs, Piecewise))
                     and not any(isinstance(n, (Abs, Piecewise)) for n in _outside_integrals(node) if n is not node)]
        if not innermost:
            return None if g.has(Integral) else _subs(g, middle, x)
        rule: dict[Basic, Basic] = {}
        for node in innermost:
            if isinstance(node, Abs):
                argument = as_expr(node.args[0])
                if ask(argument >= 0, inner) is True:
                    rule[node] = argument
                elif ask(argument <= 0, inner) is True:
                    rule[node] = -argument
                elif argument.has(middle):
                    return None
            else:
                chosen: Optional[Expr] = None
                for pair in node.args:
                    if not isinstance(pair, ExprCondPair):
                        return None
                    holds = _decided(pair.cond, inner)
                    if holds is None:
                        return None
                    if holds is True:
                        chosen = pair.expr
                        break
                if chosen is None:
                    return None
                rule[node] = chosen
        if not rule:
            # absolute values of the parameters alone, kept
            return _subs(g, middle, x) if not any(isinstance(n, Piecewise) for n in preorder_traversal(g)) \
                else None
        g = as_expr(g._xreplace_evaluated(rule))
    return None


def _frequencies(numerator: Expr, x: Symbol) -> Optional[list[tuple[Expr, Expr]]]:
    """``numerator``, a polynomial in sines, cosines and exponentials of
    real multiples of ``I*x``, as the terms ``(k, w)`` of ``k*exp(I*w*x)``
    (``k`` free of ``x``, ``w`` a real number); ``None`` for anything
    else."""
    expanded = expand(as_expr(numerator.rewrite(Exp)))
    terms: dict[Expr, Expr] = {}
    for term in Add.make_args(expanded):
        coefficient, dependent = term.as_independent(x, as_Add=False)
        if dependent == 1:
            w: Expr = S.Zero
        else:
            argument: Expr = S.Zero
            for piece in Mul.make_args(dependent):
                if isinstance(piece, Exp):
                    argument = argument + as_expr(piece.args[0])
                elif isinstance(piece, Pow) and isinstance(piece.base, Exp) and isinstance(piece.exp, Integer):
                    argument = argument + piece.exp * as_expr(piece.base.args[0])
                else:
                    return None
            w = expand(argument / (I * x))
            if w.has(x) or not w.is_number or w.is_extended_real is not True:
                return None
        terms[w] = terms.get(w, S.Zero) + coefficient
    return [(k, w) for w, k in terms.items() if k != 0]


def _linear_denominator_cases(f: Expr, x: Symbol, a: Expr, b: Expr,
                              assumptions: Assumptions) -> Optional[ConditionalValue]:
    """``N(x)/(alpha + beta*x)`` over a finite range ``(p, q)`` with
    numerical ends, ``N`` a combination of sines, cosines and
    exponentials of real multiples of ``I*x`` free of the parameters,
    ``alpha`` and ``beta`` with parameters: with ``c = alpha/beta`` and
    ``u = x + c``, each term ``exp(I*w*x)/(beta*u)`` integrates to
    ``exp(-I*w*c)*(Ci(|w|*u) + I*sign(w)*Si(|w|*u))/beta`` (``log(u)``
    for ``w = 0``), whose path ``(p + c, q + c)`` is horizontal and meets
    the cut of the logarithm only when ``c`` is real, where it lies on it
    (a constant ``I*pi``, which cancels) unless ``-c`` falls in ``[p,
    q]``. There the integral diverges, except at the zeros ``x0`` of
    ``N`` in the range, removable singularities, which are cases of their
    own, ``Eq(alpha + beta*x0, 0)``; ``beta = 0`` is a case too. The
    bug: ``(exp(I*x) + exp(-I*x) + 1)/(a + b*x)`` over ``(0, 2*pi)`` was
    left unevaluated (sympy/sympy#30448; SymPy's value was 0 at ``a = 1,
    b = 0``, where the integral is ``2*pi``)."""
    if not (a.is_number and b.is_number and a.is_finite is True and b.is_finite is True
            and a.is_extended_real is True and b.is_extended_real is True) or not (f.free_symbols - {x}):
        return None
    linear = [factor for factor in Mul.make_args(f) if isinstance(factor, Pow) and factor.exp == -1
              and factor.base.has(x) and factor.base.is_polynomial(x) is True]
    if len(linear) != 1:
        return None
    denominator = linear[0].base
    numerator = mul(*[factor for factor in Mul.make_args(f) if factor is not linear[0]])
    if numerator.free_symbols - {x} or not numerator.has(x):
        return None
    try:
        line = Poly(denominator, x)
    except (BasePolynomialError, ValueError, TypeError):
        return None
    if line.degree() != 1:
        return None
    beta, alpha = line.all_coeffs()
    terms = _frequencies(numerator, x)
    if terms is None or all(w == 0 for _, w in terms):
        return None
    from sympy_extras.functions.elementary.complexes import re
    from sympy_extras.functions.special.error_functions import Ci, Si
    ordered = a.is_number and _is(lt(a, b))
    lower, upper = (a, b) if ordered else (b, a)
    c = alpha / beta
    value: Expr = S.Zero
    for k, w in terms:
        if w == 0:
            value = value + k * (log(upper + c) - log(lower + c))
            continue
        sign_ = 1 if w.is_positive is True else -1
        size = abs_(w)
        value = value + k * exp(-I * w * c) * (Ci(size * (upper + c)) - Ci(size * (lower + c))
                                               + sign_ * I * (Si(size * (upper + c)) - Si(size * (lower + c))))
    value = value / beta
    if not ordered:
        value = -value
    real_c = and_(eq(im(c), 0), ge(re(c), -upper), le(re(c), -lower))
    generic = and_(ne(beta, 0), not_(real_c))
    pairs: list[tuple[Expr, Boolean]] = []
    if beta.free_symbols:
        at_zero = attempt(lambda: definite_integral(numerator, (x, a, b)), settings.timeout, native=True)
        if at_zero is None or is_unevaluated(at_zero):
            return None
        pairs.append((at_zero / alpha, eq(beta, 0)))
    # (in sines and cosines: the solver found no real zero of exp(I*x) + 1 +
    # exp(-I*x))
    trigonometric = add(*[k * (cos(w * x) + I * sin(w * x)) for k, w in terms])
    zeros = attempt(lambda: solve(trigonometric, x, [x >= lower, x <= upper], domain=Reals), settings.timeout,
                    native=True)
    if not isinstance(zeros, (FiniteSet, EmptySetClass)):
        return None
    for x0 in (zeros.args if isinstance(zeros, FiniteSet) else ()):
        # a removable singularity at x0, c = -x0: the logarithms of the
        # terms cancel, N(x0) being 0, and Ci(z) - log(z) is
        # EulerGamma + log|w| - Cin(z), Cin entire and even
        point = as_expr(x0)
        removed: Expr = S.Zero
        for k, w in terms:
            if w == 0:
                continue
            size = abs_(w)
            sign_ = 1 if w.is_positive is True else -1

            def regular(u: Expr) -> Expr:
                if u == 0:
                    return EulerGamma + log(size)
                return Ci(size * abs_(u)) - log(abs_(u)) + sign_ * I * Si(size * u)
            removed = removed + k * exp(I * w * point) * (regular(upper - point) - regular(lower - point))
        removed = removed / beta if ordered else -removed / beta
        if settings.numerical_checks and isinstance(alpha, Symbol):
            at_point = {alpha: -beta * point}
            if verify_numerically(_xr(removed, at_point), _xr(f, at_point), x, a, b, assumptions,
                                  inside=[point]) is False:
                return None
        pairs.append((removed, and_(ne(beta, 0), eq(alpha + beta * point, 0))))
    if settings.numerical_checks and verify_numerically(value, f, x, a, b, _with(assumptions, [generic])) is False:
        return None
    pairs.append((value, generic))
    return ConditionalValue(Piecewise(*pairs), or_(*[condition for _, condition in pairs]))


def _cosine_cases(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions) -> Optional[ConditionalValue]:
    """A function of ``cos(x)`` alone with parameters under a square
    root, over a range within ``[0, pi]`` at whose ends the cosine is
    rational, as the algebraic integral in ``u = cos(x)``
    (:func:`.elliptic.cosine_substitution`), whose cases on the line of
    the parameter are those of the position of the zeros of the radicand
    against the range (the bug: ``1/sqrt(a - cos(t))`` over ``(0, pi)``
    had the value for ``a > 1`` alone, where the radicand is positive;
    for ``-1 < a < 1`` it changes its sign at ``acos(a)`` and the
    integral is complex, for ``a < -1`` it is negative). ``None`` when
    the integrand is of another kind or the algebraic integral has no
    value."""
    from .elliptic import cosine_substitution
    if not f.has(Cos) or not (f.free_symbols - {x}) \
            or not any(isinstance(node, Pow) and isinstance(node.exp, Rational) and node.exp.q == 2
                       and node.has(x) for node in f.atoms(Pow)):
        return None
    algebraic = cosine_substitution(f, x, a, b, assumptions)
    if algebraic is None:
        return None
    h, u, lower, upper = algebraic
    if not isinstance(lower, Rational) or not isinstance(upper, Rational):
        return None
    line = _parameter_cases(h, u, lower, upper, assumptions)
    if line is None or len(line.admissible) < 2:
        return None
    value = line.complete(lambda: None)
    if value is None or value.value.has(u) or value.condition.has(u) or is_unevaluated(value.value):
        return None
    return value


def _in_the_exponential(f: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[tuple[Expr, Symbol, Expr, Expr]]:
    """A rational function of ``exp(c*x)``, its powers and ``x``
    (a polynomial of degree three at most in ``x``), with an exponential
    in a denominator, as ``(g, u, lower, upper)`` with ``u = exp(c*x)``
    and ``x = log(u)/c``, ``lower < upper`` for ``a < b``; ``None`` for
    another integrand, or ends which are not rational or infinite."""
    if not all(isinstance(end, Rational) or end in (oo, -oo) for end in (a, b)) or not f.has(Exp, *_HYPERBOLIC):
        return None
    g = as_expr(f.replace(lambda node: isinstance(node, _HYPERBOLIC) and node.has(x), lambda node: node.rewrite(Exp)))
    exponents: list[Expr] = []
    if singular_polynomials(g, x, exponents) is not None:
        return None
    coefficients: dict[Basic, Rational] = {}
    for node in g.atoms(Exp):
        if not node.has(x):
            continue
        c = as_expr(node.args[0]) / x
        if not isinstance(c, Rational):
            return None
        coefficients[node] = c
    if not coefficients:
        return None
    numerator, denominator = 0, 1
    for c in coefficients.values():
        numerator, denominator = gcd(numerator, int(c.p)), lcm(denominator, int(c.q))
    generator = _rational(numerator, denominator)
    u, ell = _fresh('u', positive=True), _fresh('l')
    rule: dict[Basic, Basic] = {x: ell / generator}
    for node, c in coefficients.items():
        rule[node] = u**(c / generator)
    try:
        h = cancel(as_expr(g._xreplace_evaluated(rule)) / (generator * u))
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError, ZeroDivisionError):
        return None
    top, bottom = h.as_numer_denom()
    if h.has(x) or bottom.has(ell) or not h.is_rational_function(u, ell) or not top.is_polynomial(ell):
        return None
    powers = _coefficients(top, ell)
    if powers is None or len(powers) > 4:
        return None
    total: Expr = S.Zero
    for n, c_ in enumerate(powers):
        if c_ != 0:
            total = total + log(u)**n * factor(cancel(c_ / bottom))
    ends = [S.Zero if end == -oo else oo if end == oo else exp(generator * end) for end in (a, b)]
    return total, u, ends[0], ends[1]


def _exponential_cases(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions,
                       open_cells: Optional[list[Boolean]]) -> Optional[ConditionalValue]:
    """A rational function of exponentials of ``x`` with a real
    parameter in its denominator, case by case on the line of the
    parameter after the change of variable ``u = exp(c*x)``
    (:func:`_in_the_exponential`): the poles of ``1/(a + exp(t))`` enter
    the range ``(0, 1)`` at ``a = -1`` and leave it at ``a = -E`` (the
    bug: the integral, ``(log(a + 1) - log(a + E) + 1)/a`` outside
    ``[-E, -1]``, came back unevaluated for every ``a``)."""
    if len((f.free_symbols | a.free_symbols | b.free_symbols) - {x}) == 0:
        return None
    mapped = _in_the_exponential(f, x, a, b)
    if mapped is None:
        return _parametric_exponential(f, x, a, b, assumptions, open_cells)
    g, u, lower, upper = mapped
    line = _parameter_cases(g, u, lower, upper, assumptions)
    regions = _parameter_regions(g, u, lower, upper, assumptions) if line is None else None
    if line is not None:
        value, left = line.complete(lambda: None), line.open_cells
    elif regions is not None:
        value, left = regions.complete(lambda: None), regions.open_cells
    else:
        return None
    if value is None or value.value.has(u) or value.condition.has(u) or is_unevaluated(value.value):
        return None
    if open_cells is not None:
        open_cells.extend(left)
    return value


def _parametric_exponential(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions,
                            open_cells: Optional[list[Boolean]]) -> Optional[ConditionalValue]:
    """``K*exp(alpha*x)/(beta + gamma*exp(kappa*x))**n`` with a real
    parameter in ``alpha``, a rational ``kappa``, a positive integer
    ``n`` and one of ``beta`` and ``gamma`` a number, over a range with a
    finite end. With ``u = exp(kappa*x)`` and ``m = alpha/kappa`` it is
    ``K/kappa*u**(m - 1)/(beta + gamma*u)**n``, whose primitives

    .. math::

        \\frac{u^m}{m \\beta^n}\\,{}_2F_1(n, m; m + 1; -\\gamma u/\\beta), \\qquad
        -\\frac{u^{m-n}}{(n - m) \\gamma^n}\\,{}_2F_1(n, n - m; n - m + 1; -\\beta/(\\gamma u))

    (term by term in the binomial series, and continued: [DLMF]_ 15.6.1
    with one integration; Lerch's transcendent ``lerchphi(z, 1, c)`` is
    the hypergeometric function over ``c`` for ``n = 1``) are analytic where their arguments are below 1:
    with no pole in the range, the first where ``beta/gamma`` is positive
    or the pole is above the range, the second where the pole is below
    it. They vanish at ``u = 0`` for ``m > 0`` and at ``u = oo`` for ``m <
    n``, which are the conditions of convergence there. The first is used
    for ``m > 0`` and the second for ``m < n``, so that no lower
    parameter is an integer below 1 (the bug: ``exp(a*t)/(b + exp(t))``
    over ``(1, oo)`` came back unevaluated for every ``a`` and ``b``).

    For ``m >= n`` and a pole ``c = -beta/gamma`` with ``0 < c < u`` the
    second form has no value at the integers ``m``. With ``v = 1 - c/u``
    the integrand is ``c**(m - n)/gamma**n * (1 - v)**(n - 1 - m)/v**n``,
    and its primitive, term by term in the binomial series,

    .. math::

        \\frac{c^{m-n}}{\\gamma^n}\\left(\\sum_{j=0}^{n-2} \\frac{(m-n+1)_j}{j!}
        \\frac{v^{j-n+1}}{j-n+1} + \\frac{(m-n+1)_{n-1}}{(n-1)!} \\log v
        + \\frac{(m-n+1)_n}{n!}\\, v\\, {}_3F_2(m+1, 1, 1; n+1, 2; v)\\right),

    is entire in ``m`` (the bug: ``exp(-a*t)/(a + exp(t))`` over ``(1,
    2)`` came back unevaluated for ``-E < a <= -1``). With ``1/u`` for
    ``u`` it is the form for ``m <= 0`` and a pole above the range.

    .. [DLMF] NIST Digital Library of Mathematical Functions, 15.6.1.
    """
    if not all(isinstance(end, Rational) or end in (oo, -oo) for end in (a, b)) or (a == -oo and b == oo):
        return None
    if not isinstance(a, Rational) and not isinstance(b, Rational):
        return None
    if a == oo or b == -oo or (isinstance(a, Rational) and isinstance(b, Rational) and not (b - a).is_positive):
        return None
    constant: Expr = S.One
    alpha: Expr = S.Zero
    base: Optional[Expr] = None
    n = 0
    for node in Mul.make_args(f):
        if not node.has(x):
            constant = constant * node
        elif isinstance(node, Exp):
            argument = expand(as_expr(node.args[0]))
            slope = argument.coeff(x, 1)
            rest = expand(argument - slope * x)
            if slope.has(x) or rest.has(x):
                return None
            alpha = alpha + slope
            constant = constant * exp(rest)
        elif base is None and isinstance(node, Pow) and isinstance(node.exp, Integer) and node.exp.p < 0:
            base, n = node.base, -int(node.exp.p)
        else:
            return None
    if base is None:
        return None
    beta, moving = expand(base).as_independent(x, as_Add=True)
    gamma_, exponential = moving.as_independent(x, as_Add=False)
    if not isinstance(exponential, Exp) or gamma_ == 0:
        return None
    kappa = as_expr(exponential.args[0]) / x
    parameters = _sorted_symbols(f.free_symbols - {x})
    if not isinstance(kappa, Rational) or not alpha.free_symbols or not settings.numerical_checks:
        return None
    if any(p.is_extended_real is not True and ask(element(p, Reals), assumptions) is not True for p in parameters):
        return None
    if not isinstance(gamma_, Rational):
        if not isinstance(beta, Rational) or beta == 0:
            return None
        # (over exp(kappa*x)**n: the two coefficients change places)
        alpha, kappa, beta, gamma_ = alpha - n * kappa, _rational(-kappa.p, kappa.q), gamma_, beta
    m = expand(alpha / kappa)
    ratio = beta / gamma_
    # the ends of u, the lower one first
    ends = (a, b) if kappa.is_positive else (b, a)
    orientation = S.One if kappa.is_positive else S.NegativeOne

    def low_form(end: Expr) -> Expr:
        if end in (oo, -oo):
            return S.Zero
        if n == 1:
            return exp(alpha * end) / beta * lerchphi(-exp(kappa * end) / ratio, S.One, m)
        return exp(alpha * end) / (m * beta**n) * hyper((n, m), (m + 1,), -exp(kappa * end) / ratio)

    def high_form(end: Expr) -> Expr:
        if end in (oo, -oo):
            return S.Zero
        if n == 1:
            return -exp((alpha - kappa) * end) / gamma_ * lerchphi(-ratio * exp(-kappa * end), S.One, 1 - m)
        return -exp((alpha - n * kappa) * end) / ((n - m) * gamma_**n) \
            * hyper((n, n - m), (n - m + 1,), -ratio * exp(-kappa * end))

    def entire_form(end: Expr, over: Expr, power: Expr, sign_: int, c: Expr) -> Expr:
        """The primitive in ``v = 1 - c/u`` for ``u = exp(sign_*kappa*
        end)``, ``over`` in place of ``gamma`` and ``power`` of ``m``."""
        v = 1 - c * exp(-sign_ * kappa * end)
        total: Expr = S.Zero
        coefficient: Expr = S.One
        for j in range(n - 1):
            total = total + coefficient * v**(j - n + 1) / (j - n + 1)
            coefficient = coefficient * (power - n + 1 + j) / (j + 1)
        total = total + coefficient * log(v)
        return c**(power - n) / over**n * (total + coefficient * power / n * v
                                           * hyper((S.One, S.One, power + 1), (Integer(2), Integer(n + 1)), v))

    at_zero, at_infinity = ends[0] in (oo, -oo), ends[1] in (oo, -oo)
    scale = constant / kappa * orientation
    below = true if at_zero else gt(ratio, -exp(kappa * ends[0]))
    above = S.false if at_infinity else lt(ratio, -exp(kappa * ends[1]))
    candidates: list[tuple[Expr, Boolean]] = []
    left: list[Boolean] = []
    if not at_zero:
        candidates.append((scale * (high_form(ends[1]) - high_form(ends[0])), and_(below, lt(m, n))))
    if not at_infinity:
        candidates.append((scale * (low_form(ends[1]) - low_form(ends[0])), and_(or_(gt(ratio, 0), above), gt(m, 0))))
        if at_zero:
            candidates.append((scale * exp((alpha - n * kappa) * ends[1]) / (gamma_**n * (m - n)),
                               and_(eq(ratio, 0), gt(m, n))))
        else:
            candidates.append((scale * (entire_form(ends[1], gamma_, m, 1, -ratio)
                                        - entire_form(ends[0], gamma_, m, 1, -ratio)),
                               and_(below, lt(ratio, 0), ge(m, n))))
            candidates.append((scale * (entire_form(ends[0], beta, n - m, -1, -1 / ratio)
                                        - entire_form(ends[1], beta, n - m, -1, -1 / ratio)),
                               and_(above, le(m, 0))))
            candidates.append((scale * (exp((alpha - n * kappa) * ends[1]) - exp((alpha - n * kappa) * ends[0]))
                               / (gamma_**n * (m - n)), and_(eq(ratio, 0), gt(m, n))))
            candidates.append((constant * (b - a) / gamma_**n, and_(eq(ratio, 0), eq(m, n))))
    pairs: list[tuple[Expr, Boolean]] = []
    for value, holds in candidates:
        condition = decide(holds, assumptions)
        if condition is None or value.has(nan, zoo):
            continue
        condition = _tightest(condition)
        if condition is S.false:
            continue
        under = _with(assumptions, [condition])
        budget = None if settings.timeout is None else settings.timeout / 4
        points = _threshold_samples(parameters, condition, [-exp(kappa * end) for end in ends if isinstance(end, Rational)])
        if attempt(lambda: _holds_at_samples(value, f, x, a, b, points) if points
                   else verify_numerically(value, f, x, a, b, under, 3), budget, native=True) is not True:
            # (the integral converges there: named)
            left.append(condition)
            continue
        pairs.append((value, condition))
        if condition is true:
            return ConditionalValue(value)
    if not pairs:
        return None
    if open_cells is not None:
        open_cells.extend(left)
    if len(pairs) == 1:
        return ConditionalValue(pairs[0][0], pairs[0][1])
    return ConditionalValue(Piecewise(*pairs), or_(*[condition for _, condition in pairs]))


def _threshold_samples(parameters: Sequence[Symbol], condition: Boolean,
                       thresholds: Sequence[Expr]) -> list[dict[Symbol, Expr]]:
    """Rational values of one or two parameters at which the condition
    holds, four at most, spread over a grid of small numbers and of
    numbers beside and between the ``thresholds`` (the random samples
    fell in no narrow cell, ``-exp(-1) < b < 0`` with ``a <= -1``)."""
    if len(parameters) > 2:
        return []
    values: list[Expr] = [_rational(q, 2) for q in (0, 1, -1, 2, -2, 3, -3, 4, -4, 6, -6)]
    numbers = [number for number in (_mpf(threshold) for threshold in thresholds) if number is not None]
    if len(numbers) == 2:
        numbers.append((numbers[0] + numbers[1]) / 2)
    for number in numbers:
        for scale in (mpmath.mpf(1) / 2, mpmath.mpf(1), mpmath.mpf(5) / 4):
            found = _rational(int(mpmath.nint(number * scale * 16)), 16)
            if found not in values:
                values.append(found)
    admitted: list[dict[Symbol, Expr]] = []
    for point in itertools.product(values, repeat=len(parameters)):
        at = dict(zip(parameters, point))
        if _xr_boolean(condition, at) is true:
            admitted.append(at)
    if len(admitted) <= 4:
        return admitted
    return [admitted[i * (len(admitted) - 1) // 3] for i in range(4)]


def _holds_at_samples(value: Expr, f: Expr, x: Symbol, a: Expr, b: Expr,
                      points: Sequence[Mapping[Symbol, Expr]]) -> bool:
    """Whether ``value`` agrees with the quadrature at every one of the
    values of the parameters."""
    for at in points:
        expected = _quadrature(_xr(f, at), x, a, b)
        if expected is None or _agrees(value, expected, dict(at)) is not True:
            return False
    return bool(points)


def _on_the_line(condition: Boolean) -> Optional[Boolean]:
    """A condition on one real parameter made of relations which are
    linear in it, as the union of the intervals and points where it
    holds: ``a < -exp(2)`` for ``(-a > 0) & ((a > 0) | (a <
    -exp(2)))``; ``None`` for another one."""
    symbols = _sorted_symbols(condition.free_symbols)
    if len(symbols) != 1 or not isinstance(condition, (And, Or)):
        return None
    p = symbols[0]
    cuts: list[tuple[mpmath.mpf, Expr]] = []
    for atom in condition.atoms(Relational):
        if not isinstance(atom, Relational):
            return None
        difference = expand(atom.lhs - atom.rhs)
        slope = difference.coeff(p, 1)
        rest = expand(difference - slope * p)
        if not isinstance(slope, Rational) or slope == 0 or rest.has(p):
            return None
        cut = -rest / slope
        number = _mpf(cut)
        if number is None:
            return None
        if all(cut != other for _, other in cuts):
            if any(abs(number - other) < mpmath.mpf(10)**-9 for other, _ in cuts):
                return None
            cuts.append((number, cut))
    cuts.sort(key=lambda item: item[0])
    samples: list[Expr] = []
    for i in range(len(cuts) + 1):
        if 0 < i < len(cuts):
            q = _fraction((cuts[i - 1][0] + cuts[i][0]) / 2)
            samples.append(_rational(q.numerator, q.denominator))
        else:
            end = cuts[0][0] - 1 if i == 0 else cuts[-1][0] + 1
            samples.append(Integer(int(mpmath.floor(end) if i == 0 else mpmath.ceil(end))))
        if i < len(cuts):
            samples.append(cuts[i][1])
    holds: list[bool] = []
    for sample in samples:
        verdict = _xr_boolean(condition, {p: sample})
        if verdict is not true and verdict is not S.false:
            return None
        holds.append(verdict is true)
    parts: list[Boolean] = []
    i = 0
    while i < len(samples):
        if not holds[i]:
            i += 1
            continue
        first = i
        while i + 1 < len(samples) and holds[i + 1]:
            i += 1
        if first == i and i % 2:
            parts.append(eq(p, samples[i]))
        else:
            bounds: list[Boolean] = []
            if first > 0:
                bounds.append(ge(p, samples[first]) if first % 2 else gt(p, samples[first - 1]))
            if i < len(samples) - 1:
                bounds.append(le(p, samples[i]) if i % 2 else lt(p, samples[i + 1]))
            parts.append(and_(*bounds))
        i += 1
    return or_(*parts) if parts else S.false


def _tightest(condition: Boolean) -> Boolean:
    """A conjunction with one lower and one upper bound by a number for
    each parameter: ``a > -1`` for ``(a > -1) & (a > -E)``."""
    on_line = _on_the_line(condition)
    if on_line is not None:
        return on_line
    if not isinstance(condition, And):
        return condition
    kept: list[Boolean] = []
    bounds: dict[tuple[Symbol, int], tuple[mpmath.mpf, Boolean]] = {}
    for part in condition.args:
        relation = to_boolean(part)
        if not isinstance(relation, (Gt, Lt)) or not isinstance(relation.lhs, Symbol) \
                or relation.rhs.is_number is not True:
            kept.append(relation)
            continue
        number = _mpf(relation.rhs)
        if number is None:
            kept.append(relation)
            continue
        side = 1 if isinstance(relation, Gt) else -1
        key = (relation.lhs, side)
        if key not in bounds or side * (number - bounds[key][0]) > 0:
            bounds[key] = (number, relation)
    return and_(*kept, *[relation for _, relation in bounds.values()])


def _pole_guard(integrator: _Integrator, f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions,
                line: Optional[_ParameterCases] = None) -> Boolean:
    """The condition on the parameters which keeps out of ``[a, b]`` the
    singularities of ``f`` which could not be placed against the range,
    not being real for all real parameters (the zeros ``a/2 +-
    sqrt(a**2 - 4)/2`` of ``x**2 - a*x + 1``): such a point is neither
    placed nor a case of the parameters, the methods run on the whole
    range, and their values are checked at samples which need not fall
    where the point is inside (the bug: ``Integral(1/(x**2 - a*x + 1),
    (x, 0, 1))`` was ``(-log(a + sqrt(a**2 - 4)) + log(2) + I*pi)
    /sqrt(a**2 - 4)`` for every real ``a``, a finite complex value for
    ``a > 2``, where a pole lies in the range and the integral diverges).
    For each point a sample of the parameters is looked for at which it
    is real and in the range; when the integrand grows like a pole there,
    the values of the parameters which put the point in the range are
    excluded. ``true`` when there is nothing to exclude.

    With one real parameter and singularities which are zeros of
    polynomials (the ``line`` of the parameter, computed here when it is
    not given) the condition is exact and written on the parameter: the
    cells of the line in which the integral does not diverge, each
    decided at a sample (``a < 2`` for the example, where the raw
    condition is ``(re(a/2 - sqrt(a**2 - 4)/2) > 1) | ... | Ne(im(...),
    0)`` and rested on one sample)."""
    if not settings.numerical_checks or not ((f.free_symbols | a.free_symbols | b.free_symbols) - {x}):
        return true
    if integrator._singular_placement(f, x, a, b) is not None:
        return true
    points = integrator._singular_points.get((f, a, b))
    if points is None:
        return true
    if line is None:
        line = _parameter_cases(f, x, a, b, assumptions)
    exact = None if line is None else line.guard()
    if exact is not None:
        return exact
    parameters = _sorted_symbols((f.free_symbols | a.free_symbols | b.free_symbols) - {x})
    rng = random.Random(str((f, a, b, 'poles')))
    excluded: list[Boolean] = []
    for point in points:
        if not point.free_symbols or point.has(x) or point.is_extended_real is True or point.is_real is False:
            continue
        # (the nodes, not their values: im of a root of a parameter is
        # written with atan2)
        inside: list[Boolean] = [eq(Im(point), 0)]
        outside: list[Boolean] = [ne(Im(point), 0)]
        if a != -oo:
            inside.append(Re(point) >= a)
            outside.append(Re(point) < a)
        if b != oo:
            inside.append(Re(point) <= b)
            outside.append(Re(point) > b)
        values = _sample_values(parameters, _with(assumptions, inside), rng)
        if values is None:
            continue
        g, at = _xr(f, values), _xr(point, values)
        if g.has(nan, zoo) or at.free_symbols or at.is_real is not True:
            continue
        if _grows_like_a_pole(g, x, at, '+') or _grows_like_a_pole(g, x, at, '-'):
            excluded.append(or_(*outside))
    return and_(*excluded)


def _guarded(found: Optional[ConditionalValue], guard: Boolean, assumptions: Assumptions) -> Optional[ConditionalValue]:
    """A finite value under the condition of :func:`_pole_guard` as well;
    ``None`` when the assumptions refute it."""
    if found is None or guard is true or found.value.has(oo, zoo, nan):
        return found
    condition = decide(and_(found.condition, guard), assumptions)
    return None if condition is None else ConditionalValue(found.value, condition)


def _refuted(found: ConditionalValue, f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions,
             continued: bool = False) -> bool:
    """Whether a value of the methods of the package which holds under a
    condition, or has cases in the parameters, disagrees with the
    quadrature at samples of the parameters under its condition, each
    case in its own region (:func:`verify_numerically`, under a quarter
    of the time limit; a case which no sample is found for counts). The
    methods are proofs and their plain values are not checked, but the
    conditions and the cases come from analytic continuations in which a
    branch is easily lost (the bug: ``-(acot(1/sqrt(-a)) + pi/2)/sqrt(-a)``
    for ``Integral(1/(t**2 - a), (t, 0, 1))`` with ``-1 < a < 0``, a
    negative value of a positive integral, was returned unchecked).

    A plain value is checked as well when it was ``continued`` in the
    parameters (the Marichev–Adamchik method, Slater's theorem, a Mellin
    transform at a point: the continuation which loses a branch under a
    condition loses it without one too), at samples of the parameters
    under the assumptions and under an eighth of the time limit; a value
    which cannot be checked there is kept."""
    if not settings.numerical_checks or f.has(DiracDelta):
        return False
    plain = found.condition is true and not found.value.has(Piecewise)
    if plain and (not continued or found.value.has(oo, -oo, zoo, nan)):
        return False
    if not ((f.free_symbols | a.free_symbols | b.free_symbols) - {x}):
        return False
    under = _with(assumptions, [found.condition])
    budget = None if settings.timeout is None else settings.timeout / (8 if plain else 4)
    verdict = attempt(lambda: verify_numerically(found.value, f, x, a, b, under), budget, native=True)
    return verdict is False


# ---------------------------------------------------------------------------
# The cases of one real parameter

_T = TypeVar('_T')

#: the samples of a cell of the line of a parameter at which a value must
#: agree with the quadrature (every sample of a cell with fewer)
_CELL_AGREEMENTS: Final = 3


class _CellState:
    """What is known of the integral in one cell of the line of a
    parameter: whether it diverges there (``None`` when that is not
    known), the singular points strictly inside the range, whether there
    are any in the closed range and the quadrature at each sample, and
    the value found. What the time cut short is kept to be taken up
    again: whether a step of the cell ran out of its time (``cut``), the
    candidates whose check did (``pending``), and the verdicts of the
    samples a check reached (``verdicts``, by candidate)."""

    __slots__ = ('index', 'cell', 'divergent', 'inside', 'singular', 'expected', 'value', 'cut', 'pending',
                 'verdicts')

    def __init__(self, index: int, cell: Cell) -> None:
        self.index: Final[int] = index
        self.cell: Final[Cell] = cell
        self.divergent: Optional[bool] = None
        self.inside: Final[dict[Expr, list[Expr]]] = {}
        self.singular: Final[dict[Expr, bool]] = {}
        self.expected: Final[dict[Expr, Optional[complex]]] = {}
        self.value: Optional[Expr] = None
        self.cut: bool = False
        self.pending: Final[list[Expr]] = []
        self.verdicts: Final[list[tuple[Expr, dict[Expr, Optional[bool]]]]] = []

    def checked(self, value: Expr) -> dict[Expr, Optional[bool]]:
        """The verdicts of the samples at which ``value`` (this very
        object) was compared with the quadrature."""
        for candidate, verdicts in self.verdicts:
            if candidate is value:
                return verdicts
        fresh: dict[Expr, Optional[bool]] = {}
        self.verdicts.append((value, fresh))
        return fresh

    def progress(self) -> int:
        """The most samples at which a candidate whose check was cut is
        confirmed."""
        return max((sum(1 for verdict in self.checked(value).values() if verdict) for value in self.pending),
                   default=0)

    def points(self) -> list[Expr]:
        """The values of the parameter at which the cell is checked."""
        point = self.cell.point
        if point is not None:
            return [point]
        found: list[Expr] = []
        found.extend(self.cell.samples)
        return found


class _Timed:
    """The time of a case analysis on the parameters: a ``part`` of the
    time limit of the settings, the time of the methods run on the whole
    space (``_elsewhere``) not counted."""

    def __init__(self, part: float) -> None:
        self._part: Final[float] = part
        self._start: Final[float] = clock()
        #: the time of the methods on the whole line, which is not that of the cases
        self._elsewhere: float = 0.0
        #: the steps which ran out of their time, or were not begun for want of it
        self._cuts: int = 0
        #: the time taken beyond that of the cases to finish the checks which were cut short
        self._overdraft: float = 0.0
        #: the cells or regions in which the integral converges and no
        #: value was found, as conditions on the parameters (:meth:`complete`)
        self.open_cells: Final[list[Boolean]] = []

    def _budget(self, share: int) -> Optional[float]:
        """A share of the time limit for one step, within what is left of
        the part of it which the cases may take; ``0`` when it is spent."""
        if settings.timeout is None:
            return None
        return max(min(settings.timeout / share, self._left(settings.timeout)), 0.0)

    def _left(self, timeout: float) -> float:
        return timeout * self._part - (clock() - self._start - self._elsewhere) / settings.time_scale

    def _spent(self) -> bool:
        budget = self._budget(1)
        return budget is not None and budget <= 0

    def _grant(self, share: int) -> None:
        """The time limit divided by ``share`` at least for the next
        step, whatever the steps before it took."""
        timeout = settings.timeout
        if timeout is not None and self._left(timeout) < timeout / share:
            self._elsewhere += (timeout / share - self._left(timeout)) * settings.time_scale

    def _grant_seconds(self, seconds: float) -> None:
        """``seconds`` at least (of the settings) for the next step."""
        timeout = settings.timeout
        if timeout is not None and self._left(timeout) < seconds:
            self._elsewhere += (seconds - self._left(timeout)) * settings.time_scale

    def _cut(self) -> None:
        self._cuts += 1

    def _attempt(self, compute: Callable[[], _T], share: int = 8) -> Optional[_T]:
        """One step under an eighth of the time limit (the limit divided
        by ``share``), within the time of the cases; ``None`` when that
        is spent. A step which the time cut short, or which was not
        begun for want of it, is counted (``_cuts``): its ``None`` is
        not that of a method which has nothing."""
        budget = self._budget(share)
        if budget is not None and budget <= 0:
            self._cuts += 1
            return None
        return attempt(compute, budget, native=True, on_expiry=self._cut)

    def _allowance(self, timeout: float) -> float:
        """What is left of the time beyond that of the cases: an eighth
        of the time limit in all, for the checks which were cut short."""
        return max(timeout / 8 - self._overdraft, 0.0)

    def _overdrawn(self, timeout: float, step: Callable[[], bool]) -> bool:
        """``step`` with the allowance at least (:meth:`_allowance`),
        beyond the time of the cases when that is spent; the time of the
        cases which the step takes is not taken from the allowance."""
        left = max(self._left(timeout), 0.0)
        self._grant_seconds(self._allowance(timeout))
        started = clock()
        verdict = step()
        self._overdraft += max((clock() - started) / settings.time_scale - left, 0.0)
        return verdict


def _with_cleared_logarithms(F: Expr, x: Symbol) -> Expr:
    """``log(r*x - 1)`` in place of ``log(x - 1/r)`` in an antiderivative:
    the two differ by a constant on each side of the singular point. (The
    bug: ``1/(r*x - 1)`` over ``(0, 1)`` had the value ``(log((r - 1)/r) -
    log(-1/r))/r``, which goes through complex logarithms for ``0 < r <
    1``, in place of ``log(1 - r)/r``.)"""
    rule: dict[Basic, Basic] = {}
    for node in F.atoms(Log):
        argument = node.args[0]
        if isinstance(argument, Expr) and argument.is_polynomial(x):
            numerator, denominator = together(argument).as_numer_denom()
            if denominator.free_symbols and not denominator.has(x) and denominator.is_polynomial():
                rule[node] = log(numerator)
    return as_expr(F.xreplace(rule)) if rule else F


class _ParameterCases(_Timed):
    """``Integral(f, (x, a, b))`` on the line of its one real parameter
    ``p`` (:mod:`.parameterline`; the line is that of ``q``, the plain
    symbol the statements on a flagged ``p`` are written on): the cells
    which the assumptions admit, each classified at a sample (the
    divergence of a cell is that of any of its samples), integrated
    under its own condition and checked against the quadrature at its
    samples."""

    def __init__(self, f: Expr, x: Symbol, a: Expr, b: Expr, p: Symbol, q: Symbol, line: ParameterLine,
                 admissible: list[int], assumptions: Assumptions) -> None:
        self.f: Final[Expr] = f
        self.x: Final[Symbol] = x
        self.a: Final[Expr] = a
        self.b: Final[Expr] = b
        self.p: Final[Symbol] = p
        self.q: Final[Symbol] = q
        self.line: Final[ParameterLine] = line
        self.admissible: Final[list[int]] = admissible
        self.assumptions: Final[Assumptions] = assumptions
        self.states: Final[list[_CellState]] = [_CellState(i, line.cells[i]) for i in admissible]
        self._classified: bool = False
        # (the cases take at most half of the time limit)
        _Timed.__init__(self, 0.5)
        #: the antiderivative of the integrand, once it was looked for
        self._shared: Final[list[Optional[Expr]]] = []
        #: the integrand, once no antiderivative of it was found (the
        #: methods on the whole line do not look for it again)
        self.searched_in_vain: Final[set[Expr]] = set()
        #: whether an antiderivative was not found within the time of a step
        self._slow: bool = False
        #: the candidates of Legendre's reduction which were given for a cell
        self._legendre: Final[list[Expr]] = []
        #: the values of the reduction whose condition leaves out every
        #: point at which they are not defined, and the conditions of
        #: the cases which have them (:meth:`complete`)
        self._settled_values: Final[list[Expr]] = []
        self.settled: Final[list[Boolean]] = []
        #: the positive symbols of the real cube roots, by the cube they
        #: are the root of (one for the cells of the same sign: their
        #: reductions are the same computation under other relations)
        self._cube_roots: Final[dict[Expr, Dummy]] = {}
        #: the candidates of Legendre's reduction which were computed, by
        #: cell and reduction (``None``: the reduction has nothing)
        self._reductions: Final[dict[tuple[int, int], Optional[Expr]]] = {}

    def _reduction(self, key: tuple[int, int], compute: Callable[[], Optional[Expr]]) -> Optional[Expr]:
        """The candidate of a Legendre reduction of a cell, computed
        once under a quarter of the time limit; one which the time cut
        short is computed again when the cell is taken up again."""
        if key not in self._reductions:
            cuts = self._cuts
            found = self._attempt(compute, 4)
            if found is None and self._cuts > cuts:
                return None
            self._reductions[key] = found
        return self._reductions[key]

    # -- the singularities at a value of the parameter -------------------------

    def _at(self, e: Expr, v: Expr) -> Expr:
        return _xr(e, {self.p: v})

    def _singular_at(self, v: Expr) -> Optional[tuple[list[Expr], list[Expr]]]:
        """The real singular points of the integrand at ``p = v`` in the
        closed range and strictly inside it; ``None`` when they are not
        found, or the integrand is defined nowhere."""
        points: list[Expr] = []
        if isinstance(v, Rational):
            for polynomial in self.line.polynomials:
                u = _xr(polynomial, {self.q: v})
                if not u.has(self.x):
                    if u == 0:
                        return None
                    continue
                try:
                    roots = real_roots(u, self.x)
                except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
                    return None
                points.extend(r for r in roots if r not in points)
        elif v.atoms(Exp, Exp1):
            # a cut at an exponential of a number, where a zero is at an
            # end: the zeros by the formulas, the end itself where they
            # are equal
            for polynomial in self.line.polynomials:
                zeros = _formula_zeros([_xr(polynomial, {self.q: v})], self.x)
                if zeros is None:
                    return None
                for zero in zeros:
                    if numeric_value(im(zero), 60) != 0:
                        continue
                    at_end = [end for end in (self.a, self.b) if end not in (oo, -oo) and cancel(zero - end) == 0]
                    points.append(at_end[0] if at_end else zero)
        else:
            g = self._at(self.f, v)
            found = self._attempt(lambda: _singular_points(g, self.x, self.a, self.b))
            if found is None:
                return None
            points = found
        return _points_in_range(points, self.a, self.b)

    def _inside(self, state: _CellState, v: Expr) -> Optional[list[Expr]]:
        if v not in state.inside:
            located = self._singular_at(v)
            if located is None:
                return None
            state.inside[v] = located[1]
            state.singular[v] = bool(located[0])
        return state.inside[v]

    def classify(self) -> None:
        """Whether the integral diverges in each cell, at its sample: a
        singular point of the closed range at which the integrand grows
        like a pole from inside the range, or an infinite end at which it
        decays no faster than ``1/x``."""
        if self._classified:
            return
        self._classified = True
        for state in self.states:
            v = state.cell.value()
            located = self._singular_at(v)
            g = self._at(self.f, v)
            if located is None or g.has(nan, zoo):
                continue
            state.inside[v] = located[1]
            state.singular[v] = bool(located[0])
            divergent = False
            for r in located[0]:
                if (r != self.b and _grows_like_a_pole(g, self.x, r, '+', True)) \
                        or (r != self.a and _grows_like_a_pole(g, self.x, r, '-', True)):
                    divergent = True
            for end, direction in ((self.a, -1), (self.b, 1)):
                if end in (oo, -oo) and _decays_slowly(g, self.x, direction):
                    divergent = True
            state.divergent = divergent

    def diverges_everywhere(self) -> bool:
        """Whether the integral diverges in every cell of the line which
        the assumptions admit, the cuts among them."""
        self.classify()
        return all(state.divergent is True for state in self.states)

    def _only_on_cuts(self) -> bool:
        """Whether the integral diverges in every interval of the line
        and converges at a cut: ``a/(t**2 + a*t)**2`` over ``(-1, 1)`` at
        ``a = 0`` alone."""
        return (all(state.divergent is True for state in self.states if state.cell.point is None)
                and any(state.divergent is False for state in self.states))

    def guard(self) -> Optional[Boolean]:
        """The cells in which the integral does not diverge, as a
        condition on the parameter; ``None`` when a cell is not
        classified."""
        self.classify()
        if any(state.divergent is None for state in self.states):
            return None
        kept = [state.index for state in self.states if state.divergent is False]
        if len(kept) == len(self.states):
            return true
        return self._condition(kept)

    def _condition(self, indices: Sequence[int]) -> Boolean:
        """The union of the cells as a condition on the parameter, within
        the assumptions: the bounds of the cells which the assumptions do
        not admit are those of the assumptions, and are left out."""
        admissible = set(self.admissible)
        extended = set(indices)
        for i in sorted(indices):
            for step in (-1, 1):
                j = i + step
                while 0 <= j < len(self.line.cells) and j not in admissible:
                    extended.add(j)
                    j += step
        return merged_condition(self.line, sorted(extended), self.p)

    # -- the check of a value in a cell ------------------------------------------

    def agrees(self, state: _CellState, value: Expr) -> bool:
        """Whether ``value`` agrees with the quadrature at the samples of
        the cell: at none it differs, and at ``_CELL_AGREEMENTS`` of them
        (at the point of a cut) it is confirmed; under a quarter of the
        time limit (the quadratures of a cell are computed once)."""
        if value.free_symbols - {self.p} or value.has(Integral, nan, zoo, oo):
            return False
        cuts = self._cuts
        verdict = self._attempt(lambda: self._confirmed(state, value), 4)
        waiting = any(value is other for other in state.pending)
        if verdict is None and self._cuts > cuts:
            # (cut short: the samples it reached are kept, and the check
            # is taken up again when the cells have had their time)
            if not waiting:
                state.pending.append(value)
        elif waiting:
            state.pending[:] = [other for other in state.pending if other is not value]
        return verdict is True

    def _check_points(self, state: _CellState) -> list[Expr]:
        """The values of the parameter at which a value is compared with
        the quadrature in a cell: its samples, moved next to them to
        values at which the real root of the binomial cubic under the
        root is a rational number, when there is one (a value in that
        root is then a small number of a quadratic field: the numbers of
        ``sqrt(t**3 - a)/(t + 2)**3`` over ``(1, oo)`` in the radicals of
        ``7**(1/3)`` took more than its quadratures)."""
        if state.cell.point is not None:
            return state.points()
        cubics = self._binomial_cubics()
        if len(cubics) != 1:
            return state.points()
        ((lead, _, alpha, beta),) = cubics
        bounds = [None if bound is None else _mpf(bound) for bound in (state.cell.lower, state.cell.upper)]
        found: list[Expr] = []
        for sample in state.cell.samples:
            cube = -(alpha * sample + beta) / lead
            moved: Expr = sample
            if isinstance(cube, Rational):
                size = float(Fraction(abs(cube.p), cube.q))**(1 / 3)
                for denominator in (1, 2, 3, 4, 6, 8, 12, 16, 24):
                    numerator = round(size * denominator)
                    if numerator == 0:
                        continue
                    root = _rational(numerator if cube.p > 0 else -numerator, denominator)
                    candidate = (-lead * root**3 - beta) / alpha
                    at = _mpf(candidate)
                    if at is not None and candidate not in found and candidate not in state.cell.samples \
                            and abs(at - _mpf(sample)) <= (1 + abs(at)) / 4 \
                            and (bounds[0] is None or at > bounds[0]) and (bounds[1] is None or at < bounds[1]):
                        moved = candidate
                        break
            found.append(moved)
        return found

    def _confirmed(self, state: _CellState, value: Expr) -> bool:
        points = self._check_points(state)
        known = state.checked(value)
        confirmed = 0
        for v in points:
            if v not in known:
                if v not in state.expected:
                    inside = self._inside(state, v)
                    state.expected[v] = None if inside is None else _quadrature(
                        self._at(self.f, v), self.x, self.a, self.b, inside, state.singular.get(v, False))
                expected = state.expected[v]
                verdict: Optional[bool] = None
                if expected is not None:
                    try:
                        verdict = _agrees(value, expected, {self.p: v})
                    except (TypeError, ValueError, ZeroDivisionError, OverflowError, RecursionError):
                        verdict = None
                # (kept: a check which the time cuts short goes on from
                # the sample it had reached)
                known[v] = verdict
            if known[v] is False:
                return False
            if known[v]:
                confirmed += 1
        return confirmed >= min(_CELL_AGREEMENTS, len(points))

    # -- the value in a cell --------------------------------------------------------

    def _substitution(self, cell: Cell) -> Optional[tuple[Symbol, Expr, Expr]]:
        """A positive symbol ``s`` for a half-line cell, with the parameter
        in it and ``s`` in the parameter: the flags of a symbol are
        decided at once, where the relations of the cell go through the
        solvers, and the values come out in real forms (``atan(1/sqrt(s))
        /sqrt(s)`` for ``1/(t**2 + s)`` over ``(0, 1)``)."""
        s = _fresh('s', positive=True)
        if cell.lower is None and cell.upper is not None:
            return s, cell.upper - s, cell.upper - self.p
        if cell.upper is None and cell.lower is not None:
            return s, cell.lower + s, self.p - cell.lower
        return None

    def _symbolic_inside(self, g: Expr, under: Assumptions, symbol: Symbol, sample: Expr,
                         expected: int) -> Optional[list[tuple[Expr, int]]]:
        """The singular points of ``g`` strictly inside the range as
        expressions in ``symbol``, in their order, placed by their values
        at the ``sample`` (the position of a singularity against the range
        is the same in the whole cell), each with its sign there; ``None``
        when they are not found, or are not the ``expected`` number of
        them."""
        if expected == 0:
            return []
        found = self._attempt(lambda: singularities(g, self.x, under))
        lo, hi = _mpf(self.a), _mpf(self.b)
        if found is None or lo is None or hi is None:
            return None
        # the zeros of the radicands above the line, where the line is
        # cut too (singularities() lists the poles: the bug: sqrt(t +
        # a)*exp(-a**2*t) over (0, oo) had no candidate for a < 0)
        radicands = [node.base for node in g.atoms(Pow)
                     if isinstance(node, Pow) and isinstance(node.exp, Rational) and node.exp.q != 1
                     and node.exp.p > 0 and node.base.has(self.x) and node.base.is_polynomial(self.x)]
        found = found + [point for point in _formula_zeros(radicands, self.x) or [] if point not in found]
        placed: list[tuple[mpmath.mpf, Expr]] = []
        for point in found:
            with working_digits(20):
                number = numeric_value(_xr(point, {symbol: sample}), mpmath.mp.prec)
            if number is None:
                return None
            if abs(mpmath.im(number)) > mpmath.mpf('1e-12'):
                continue
            real = mpmath.mpf(mpmath.re(number))
            if lo < real < hi and all(abs(real - other) > mpmath.mpf('1e-12') for other, _ in placed):
                placed.append((real, point))
        if len(placed) != expected:
            return None
        return [(point, int(mpmath.sign(real))) for real, point in sorted(placed, key=lambda item: item[0])]

    def _own_antiderivative(self, g: Expr) -> Optional[Expr]:
        """An antiderivative of the integrand ``g`` in the positive symbol
        of a half-line, within the time of a step; none once one was not
        found in that time (those of the other cells take as long: three
        cells of ``log(t**2 - a**2)/(t + 1)**2`` spent the time of the
        cases on theirs, and the antiderivative in the parameter serves
        them all)."""
        from .antiderivative import antiderivative
        if self._slow:
            return None
        budget = self._budget(8)
        start = clock()
        F = self._attempt(lambda: antiderivative(g, self.x, None))
        if F is None and budget is not None and (clock() - start) / settings.time_scale > 0.8 * budget:
            self._slow = True
        return _usable_antiderivative(F, g)

    def _shared_antiderivative(self) -> Optional[Expr]:
        """The antiderivative of the integrand in the parameter, found
        once for the cells of the line, under a quarter of the time
        limit."""
        from .antiderivative import antiderivative
        if not self._shared:
            budget = self._budget(4)
            F = self._attempt(lambda: antiderivative(self.f, self.x, self.assumptions), 4)
            if F is None and (budget is None or settings.timeout is None or budget >= settings.timeout / 8):
                # (the search had the eighth of the time limit which it takes)
                self.searched_in_vain.add(self.f)
            self._shared.append(_usable_antiderivative(F, self.f))
        return self._shared[0]

    def _has_half_powers(self) -> bool:
        return any(isinstance(node, Pow) and isinstance(node.exp, Rational) and node.exp.q == 2
                   for node in self.f.atoms(Pow))

    def _has_essential_singularity(self) -> bool:
        """Whether an exponential in the integrand has an exponent with a
        pole in ``x`` (``exp(a/x)``)."""
        return any(isinstance(node, Exp) and node.has(self.x) and not as_expr(node.args[0]).is_polynomial(self.x)
                   for node in self.f.atoms(Exp))

    def _exponential_infinity(self, state: _CellState) -> Optional[Expr]:
        """``oo`` or ``-oo`` where the integrand of a cell grows like an
        exponential of a pole and keeps one sign
        (:meth:`_Integrator._exponential_divergence`), ``None`` otherwise."""
        integrator = _Integrator(_with(self.assumptions, [state.cell.condition(self.p)]))
        found = integrator._exponential_divergence(self.f, self.x, self.a, self.b)
        if found is None or found.condition is not true or found.value not in (oo, -oo):
            return None
        return found.value

    def _methods_in_cell(self, state: _CellState) -> Optional[Expr]:
        """The value of the methods on the integral under the condition of
        the cell, in the positive symbol of a half-line (the forms of
        Mellin's method and of the incomplete gamma functions need the
        sign of the coefficient of the pole of the exponent)."""
        substitution = self._substitution(state.cell)
        if substitution is not None:
            s, forward, backward = substitution
            g = _xr(self.f, {self.p: forward})
            found = conditional_integral(g, self.x, self.a, self.b, self.assumptions)
            if found is None or found.condition is not true or found.value.has(Integral, ExpPolar):
                return None
            return _xr(found.value, {s: backward})
        under = _with(self.assumptions, [state.cell.condition(self.p)])
        found = conditional_integral(self.f, self.x, self.a, self.b, under)
        if found is None or found.condition is not true or found.value.has(Integral, ExpPolar):
            return None
        return found.value

    def _sampled_antiderivative(self, sample: Expr) -> Optional[Expr]:
        """The antiderivative of ``log(P)*R`` by parts
        (:func:`.logarithmic.logarithm_times_rational`), or of a rational
        function (:func:`.logarithmic.rational_antiderivative`), in the forms of
        the cell of the ``sample``: the signs of the discriminants, which
        are constant in a cell, are read there."""
        from .logarithmic import logarithm_times_rational, rational_antiderivative
        if self.f.is_rational_function(self.x):
            # (at once and in a real form, where the general methods need
            # a second, or have none in their time: the bug: 1/((t +
            # 1)**2*(t**2 + b*t + b)) over (0, oo), a wall of 1/((t**2 -
            # a*t + 1)*(t**2 + b*t + b)), had no value there)
            F = rational_antiderivative(self.f, self.x, sample={self.p: sample})
            return None if F is None else _with_cleared_logarithms(F, self.x)
        return logarithm_times_rational(self.f, self.x, {self.p: sample})

    def _over_poles(self, g: Expr, sample: Mapping[Symbol, Expr]) -> Optional[Expr]:
        """The integral of the integrand ``g`` with logarithms over
        simple poles in the cell of the ``sample``
        (:func:`.dilogarithms.logarithm_over_poles`); ``None`` for a
        linear logarithm over linear factors, whose antiderivative in
        polylogarithms gives one value for several cells."""
        from .dilogarithms import logarithm_over_poles
        from .logarithmic import logarithm_power_times_rational
        if not g.has(Log) or logarithm_power_times_rational(g, self.x) is not None:
            return None
        return logarithm_over_poles(g, self.x, self.a, self.b, sample)

    def _limit_values(self, F: Optional[Expr], under: Assumptions,
                      inside: Optional[list[tuple[Expr, int]]],
                      sample: Optional[Mapping[Symbol, Expr]] = None) -> Iterator[Expr]:
        """The candidates of the antiderivative ``F`` under the
        assumptions of a cell: its one-sided limits at the ends and at
        the singular points ``inside`` the range, with real logarithms
        and as it is. (The discontinuities of the antiderivative itself
        are not looked for, which takes the solvers seconds in every
        cell: a jump inside the range gives a candidate which the
        quadrature refuses at the samples of the cell.)"""
        from .antiderivative import real_logarithms
        if inside is None or F is None:
            return
        forms = [real_logarithms(F, self.x)]
        if F not in forms:
            forms.append(F)
        bounds = [(self.a, 0)] + inside + [(self.b, 0)]
        for form in forms:
            total = self._attempt(lambda: _between(form, self.x, bounds, under, sample))
            if total is not None:
                moduli = None if sample is None else _with_moduli(total, sample)
                if moduli is not None:
                    yield moduli
                yield total

    def _legendre_first(self) -> bool:
        """Whether the integrand is ``R(x)*P(x)**(n/2)`` with one cubic
        or quartic ``P`` under the half powers and a rational ``R``
        which is not a monomial ``c*x**k``: Legendre's reduction is then
        the method of the cells, tried before the others, and where it
        has the value of a cell the others are not tried in the cells it
        leaves (the bug: ``sqrt(t**3 - a)/(t + 2)**3`` over ``(1, oo)``
        had its cells or not as the antiderivatives and the methods on
        the whole line, which have nothing for such an integrand and
        took three quarters of the time limit before the reduction,
        left time for them). With a monomial ``R`` the methods on the
        whole line have the short hypergeometric forms, and the order is
        theirs first."""
        radicands: set[Expr] = set()
        rule: dict[Basic, Basic] = {}
        for node in self.f.atoms(Pow):
            if isinstance(node, Pow) and isinstance(node.exp, Rational) and node.exp.q == 2 and node.base.has(self.x):
                radicands.add(node.base)
                rule[node] = S.One
        if len(radicands) != 1:
            return False
        (radicand,) = radicands
        rest = as_expr(self.f.xreplace(rule))
        try:
            if Poly(radicand, self.x).degree() not in (3, 4):
                return False
            numerator, denominator = cancel(rest).as_numer_denom()
            return len(Poly(numerator, self.x).monoms()) > 1 or len(Poly(denominator, self.x).monoms()) > 1
        except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
            return False

    def _reduced(self) -> bool:
        """Whether a cell has a value of Legendre's reduction."""
        return any(state.value is candidate for state in self.states for candidate in self._legendre)

    def _legendre_step(self) -> None:
        """A quarter of the time limit for the next step of Legendre's
        reduction in a cell (the reduction, the check of its value),
        whatever the cells before it took, while the cells together are
        within the whole time limit: the reductions are the method of
        such an integrand, the methods on the whole line (whose half of
        the limit this is) are not run where they have a value, and a
        cell does not lose its value to the time of the cells before it
        (the bug: which of the cells of ``sqrt(t**3 - a)/(t + 2)**3``
        over ``(1, oo)`` had their values changed with the load of the
        machine, each step running under what the half of the limit of
        the cells had left)."""
        timeout = settings.timeout
        if timeout is None:
            return
        left = self._left(timeout)
        allowed = min(timeout / 4, timeout - (clock() - self._start) / settings.time_scale)
        if allowed > left:
            self._elsewhere += (allowed - left) * settings.time_scale

    def _as_settled(self, reduced: ConditionalValue, value: Expr) -> Expr:
        """``value``, noted when the points at which it is not defined are
        those of the condition of ``reduced``."""
        from .elliptic import SettledValue
        if isinstance(reduced, SettledValue):
            self._settled_values.append(value)
        return value

    def _legendre_candidates(self, state: _CellState, cube_roots: bool) -> Iterator[Expr]:
        """The candidates of Legendre's reduction in a cell: of the
        integrand under the relations of the cell, and (``cube_roots``)
        of a binomial cubic at its real cube root."""
        # a square root of a cubic or a quartic whose roots the
        # relations of the cell order: Legendre's elliptic integrals
        # (the bug: 1/sqrt((1 - t**2)*(1 - a*t**2)) over (0, 1), which
        # is elliptic_k(a) for 0 < a < 1, came back unevaluated, the
        # roots having no order on the whole line of the parameter)
        from .elliptic import elliptic_integral
        within = _with(self.assumptions, [state.cell.condition(self.p)])
        if cube_roots:
            self._legendre_step()

        def plain() -> Optional[Expr]:
            reduced = elliptic_integral(self.f, self.x, self.a, self.b, within)
            if reduced is not None and reduced.condition is true:
                return self._as_settled(reduced, reduced.value)
            if reduced is not None and all(isinstance(part, Ne) for part in And.make_args(reduced.condition)):
                # a value which holds off isolated points of the cell (a
                # pole of the integrand sent to infinity by the
                # substitution of the reduction): no value at them
                return self._as_settled(reduced, Piecewise((reduced.value, reduced.condition)))
            return None

        value = self._reduction((state.index, 0), plain)
        if value is not None:
            if not any(value is other for other in self._legendre):
                self._legendre.append(value)
            if cube_roots:
                self._legendre_step()
            yield value
        if cube_roots:
            for value in self._cube_root_candidates(state, True):
                if not any(value is other for other in self._legendre):
                    self._legendre.append(value)
                self._legendre_step()
                yield value

    def _interval_candidates(self, state: _CellState, part: int = 0) -> Iterator[Expr]:
        """The candidates for the value in an interval of the line, in
        the parameter. On a half-line, in a positive symbol: by the
        antiderivative of the integrand in that symbol, then by the
        antiderivative in the parameter written in it. Then the values
        of the other cells, and the antiderivative in the parameter under
        the condition of the cell. With ``part`` 1 the candidates of
        Legendre's reduction alone (:meth:`_legendre_first`), with 2 the
        others."""
        sample = state.cell.samples[0]
        located = self._inside(state, sample)
        expected = None if located is None else len(located)
        if part == 1:
            if expected is not None:
                yield from self._legendre_candidates(state, True)
            return
        if expected is not None:
            # a logarithm of a polynomial times a rational function, by
            # parts in the forms of this cell, the singular points inside
            # the range by the formulas (the bug: the bounded cells of
            # log(t**2 - a*t + 1)/(t + 1)**2 over (0, oo), which have no
            # positive symbol, were left without a value)
            here: dict[Symbol, Expr] = {self.p: sample}
            sampled = self._attempt(lambda: self._sampled_antiderivative(sample))
            zeros = None if sampled is None or expected == 0 else _formula_zeros(
                [_xr(polynomial, {self.q: self.p}) for polynomial in self.line.polynomials], self.x)
            # (no zero to place: those of t**4 + a, which have no formula
            # here, are not asked for)
            quick = [] if sampled is not None and expected == 0 else None if zeros is None else _placed_inside(zeros, here, self.a, self.b, expected)
            if quick is not None:
                yield from self._limit_values(sampled, _with(self.assumptions, [state.cell.condition(self.p)]),
                                              quick, here)
            # a logarithm of a rational function over simple poles, in real
            # dilogarithms between the ends (the bug: log(t**2 + a)/(t + 2)
            # over (0, 1) had no value for any a, after a minute)
            over_poles = self._attempt(lambda: self._over_poles(self.f, here))
            if over_poles is not None:
                yield over_poles
        if self._has_half_powers():
            # the square root of a quadratic between the ends, in the
            # forms of the cell
            from .quadraticradicals import quadratic_radical_integral
            at_sample: dict[Symbol, Expr] = {self.p: sample}
            with_root = self._attempt(lambda: quadratic_radical_integral(self.f, self.x, self.a, self.b, at_sample))
            if with_root is not None:
                yield with_root
        if expected is not None and self._has_half_powers() and part == 0:
            yield from self._legendre_candidates(state, False)
        substitution = self._substitution(state.cell)
        if substitution is not None:
            s, forward, backward = substitution
            g = _xr(self.f, {self.p: forward})
            at = _xr(backward, {self.p: sample})
            inside = None if expected is None else self._symbolic_inside(g, None, s, at, expected)
            if inside is not None:
                for value in self._limit_values(self._own_antiderivative(g), None, inside):
                    yield _xr(value, {s: backward})
                shared = self._shared_antiderivative()
                if shared is not None:
                    for value in self._limit_values(_xr(shared, {self.p: forward}), None, inside):
                        yield _xr(value, {s: backward})
        # the values of the other cells, the nearest first, before the
        # relations of the cell are given to the solvers
        yield from self._known_values(state)
        under = _with(self.assumptions, [state.cell.condition(self.p)])
        inside = None if expected is None else self._symbolic_inside(self.f, under, self.p, sample, expected)
        if inside is not None:
            yield from self._limit_values(self._shared_antiderivative(), under, inside)
        if self._has_essential_singularity():
            # an exponential whose exponent has a pole: the integral by the
            # methods in the cell, where the sign of the coefficient of the
            # pole is known (the bug: x*exp(2*a/x**3) over (0, 2) had no
            # value for a < 0, which the methods give under a < 0 at once,
            # the antiderivative having no limit at 0 in its forms)
            in_cell = self._attempt(lambda: self._methods_in_cell(state), 4)
            if in_cell is not None:
                yield in_cell

    def _binomial_cubics(self) -> list[tuple[Rational, Expr, Rational, Rational]]:
        """The binomial cubics ``c*x**3 + alpha*p + beta`` among the
        polynomials of the line, with rational ``c``, ``alpha`` and
        ``beta``: ``(c, alpha*p + beta, alpha, beta)`` for each."""
        found: list[tuple[Rational, Expr, Rational, Rational]] = []
        for polynomial in self.line.polynomials:
            try:
                poly = Poly(_xr(polynomial, {self.q: self.p}), self.x)
            except (BasePolynomialError, ValueError, TypeError):
                continue
            if poly.degree() != 3 or poly.nth(2) != 0 or poly.nth(1) != 0:
                continue
            lead, constant = poly.nth(3), poly.nth(0)
            try:
                inner = Poly(constant, self.p)
            except (BasePolynomialError, ValueError, TypeError):
                continue
            alpha, beta = inner.nth(1), inner.nth(0)
            if inner.degree() != 1 or not isinstance(lead, Rational) or not isinstance(alpha, Rational) \
                    or not isinstance(beta, Rational):
                continue
            found.append((lead, constant, alpha, beta))
        return found

    def _cube_root_candidates(self, state: _CellState, granted: bool = False) -> Iterator[Expr]:
        """The candidates of Legendre's reduction for a binomial cubic
        ``c*x**3 + alpha*p + beta`` under a square root (``c``, ``alpha``
        and ``beta`` rational), which has no factor over the rational
        functions of the parameter: in a cell of the line its constant
        term keeps its sign ``sigma``, the real root is ``sigma*r`` with
        the positive ``r = (sigma*(-(alpha*p + beta)/c))**(1/3)``, and in
        the symbol ``r`` the cubic is ``c*(x - sigma*r)*(x**2 +
        sigma*r*x + r**2)``, one real root and a complex pair, whose
        position against the range the relations of the cell decide
        (Byrd–Friedman 240, 241; the bug: ``1/sqrt(t**3 - a)`` over ``(2,
        3)`` came back unevaluated for ``a < 27``, the cubic having no
        root :func:`.elliptic.elliptic_integral` could order)."""
        from .elliptic import elliptic_integral
        sample = state.cell.samples[0]
        for number, (lead, constant, alpha, beta) in enumerate(self._binomial_cubics()):
            cube = -constant / lead
            at = _xr(cube, {self.p: sample})
            if not isinstance(at, Rational) or at == 0:
                continue
            sigma = Integer(1) if at.p > 0 else Integer(-1)
            r = self._cube_roots.setdefault(sigma * cube, _fresh('r', positive=True))
            forward = (-lead * sigma * r**3 - beta) / alpha
            # the cell in r: sigma*r**3 = cube is linear in the parameter
            # (the bounds at the cubes of rational numbers are linear in r)
            slope = sigma * (-alpha / lead)
            bounds: list[Boolean] = []
            for bound, above in ((state.cell.lower, True), (state.cell.upper, False)):
                if bound is None:
                    continue
                increasing = (slope > 0) == above
                limit_ = sigma * _xr(cube, {self.p: bound})
                root = _rational_cube_root(limit_)
                if root is not None:
                    bounds.append(gt(r, root) if increasing else lt(r, root))
                elif limit_.is_positive:
                    bounds.append(gt(r**3, limit_) if increasing else lt(r**3, limit_))
            g = _xr(self.f, {self.p: forward})
            if granted:
                self._legendre_step()
            back: dict[Symbol, Expr] = {r: (sigma * cube)**_rational(1, 3)}

            def at_the_root() -> Optional[Expr]:
                reduced = elliptic_integral(g, self.x, self.a, self.b, bounds)
                if reduced is not None and reduced.condition is true:
                    return self._as_settled(reduced, _xr(reduced.value, back))
                if reduced is not None and all(isinstance(part, Ne) for part in And.make_args(reduced.condition)):
                    # (off isolated points of the cell, as above)
                    # (the points as values of the parameter: Ne(a, 10 - 6*sqrt(3)) for Ne((-a)**(1/3), -1 + sqrt(3)))
                    from sympy_extras.solvers.transcendental import parameter_condition
                    off = and_(*[parameter_condition(_xr_boolean(to_boolean(part), back))
                                 for part in And.make_args(reduced.condition)])
                    return self._as_settled(reduced, Piecewise((_xr(reduced.value, back), off)))
                return None

            value = self._reduction((state.index, number + 1), at_the_root)
            if value is not None:
                yield value

    def _cut_candidates(self, state: _CellState, cut: Expr) -> Iterator[Expr]:
        """The candidates for the value at a cut at which no value of a
        neighbouring cell is defined: the antiderivative of ``log(P)*R``
        by parts at the cut (:func:`.logarithmic.logarithm_times_rational`)
        between the ends and the singular points inside the range, then
        the limits at the cut of the values of the neighbouring cells
        (the bug: ``log(t**2 - a*t + 1)/(t + 1)**2`` over ``(0, oo)`` at
        ``a = 2``, where the values of both neighbours divide by zero,
        had ``2*Subs(Derivative(hyper((1, 2), (_beta + 1,), -1), _beta),
        _beta, 1) - 1 + log(2)``, the value of the methods on the integral
        at the cut, which has no number and was not checked: it is 0)."""
        from .logarithmic import logarithm_times_rational
        g = self._at(self.f, cut)
        if not g.has(nan, zoo):
            nowhere: dict[Symbol, Expr] = {}
            over_poles = self._attempt(lambda: self._over_poles(g, nowhere))
            if over_poles is not None:
                yield over_poles
            if self._has_half_powers():
                from .quadraticradicals import quadratic_radical_integral
                with_root = self._attempt(lambda: quadratic_radical_integral(g, self.x, self.a, self.b, nowhere))
                if with_root is not None:
                    yield with_root
        inside = state.inside.get(cut)
        if inside is not None and not g.has(nan, zoo):
            numbers = [(r, _mpf(r)) for r in inside]
            placed: list[tuple[Expr, mpmath.mpf]] = [(r, number) for r, number in numbers if number is not None]
            if len(placed) == len(numbers):
                ordered: list[tuple[Expr, int]] = [(r, 0) for r, _ in sorted(placed, key=lambda item: item[1])]
                nothing: dict[Symbol, Expr] = {}
                F = self._attempt(lambda: logarithm_times_rational(g, self.x))
                yield from self._limit_values(F, None, ordered, nothing)
        for other in sorted(self.states, key=lambda other: abs(other.index - state.index)):
            value = other.value
            if other is state or value is None or abs(other.index - state.index) != 1:
                continue
            if value.has(EllipticF, EllipticPi):
                # (a value of Legendre's reduction with incomplete
                # integrals: its limit at a cut is not found, and took
                # the time of two steps at every cut)
                continue
            direction = '-' if other.index < state.index else '+'
            found = self._attempt(lambda: limit(value, self.p, cut, direction))
            if found is not None and found.is_finite is True and not found.has(Limit, nan, zoo, oo, -oo):
                yield found

    def _signed_divergence(self, cut: Rational) -> Optional[Expr]:
        """The infinity to which the integral diverges at a cut of the
        line at which the integrand keeps one sign, ``oo`` or ``-oo``,
        or one imaginary direction, ``oo*I`` or ``-oo*I`` (the principal
        root of a negative radicand): every polynomial the integrand at
        the cut is built from has its real zeros of the range among the
        nodes, and between them (at the middle of each piece) the
        integrand has that direction; ``None`` otherwise (``1/x`` over
        ``(-1, 1)``)."""
        g = self._at(self.f, cut)
        lo, hi = _mpf(self.a), _mpf(self.b)
        if g.has(nan, zoo) or lo is None or hi is None:
            return None
        parts = singular_polynomials(g, self.x)
        if parts is None:
            return None
        zeros: list[mpmath.mpf] = []
        try:
            for u in parts[0] + parts[1]:
                if not u.has(self.x):
                    continue
                for r in real_roots(u, self.x):
                    number = _mpf(r)
                    if number is None:
                        return None
                    if lo < number < hi:
                        zeros.append(number)
        except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
            return None
        nodes = [lo] + sorted(zeros) + [hi]
        signs: set[int] = set()
        for lower, upper in zip(nodes[:-1], nodes[1:]):
            if upper - lower < mpmath.mpf('1e-12'):
                continue
            if mpmath.isinf(lower) and mpmath.isinf(upper):
                middle = mpmath.mpf(0)
            elif mpmath.isinf(upper):
                middle = lower + 1
            elif mpmath.isinf(lower):
                middle = upper - 1
            else:
                middle = (lower + upper) / 2
            try:
                with working_digits(30):
                    at = _fraction(middle)
                    value = numeric_value(_subs(g, self.x, _rational(at.numerator, at.denominator)), mpmath.mp.prec)
            except (TypeError, ValueError, ZeroDivisionError, OverflowError):
                return None
            if value is None or not mpmath.isfinite(value):
                return None
            real, imaginary = mpmath.re(value), mpmath.im(value)
            if imaginary == 0 and real != 0:
                signs.add(0 if real > 0 else 2)
            elif real == 0 and imaginary != 0:
                signs.add(1 if imaginary > 0 else 3)
            else:
                return None
        if len(signs) != 1:
            return None
        directions: tuple[Expr, Expr, Expr, Expr] = (oo, oo * I, -oo, -oo * I)
        return directions[signs.pop()]

    def _defined_at(self, value: Expr, cut: Expr) -> bool:
        try:
            at = self._at(value, cut)
        except (ZeroDivisionError, ValueError, TypeError, RecursionError):
            return False
        if at.is_number is not True or at.has(nan, zoo, oo, -oo):
            return False
        if at.is_finite is True:
            return True
        # (an elliptic integral at numbers does not say that it is finite:
        # its number does)
        try:
            with working_digits(20):
                number = numeric_value(at, mpmath.mp.prec)
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            return False
        return number is not None and bool(mpmath.isfinite(number))

    def _settle(self, state: _CellState, candidates: Iterator[Expr]) -> bool:
        cuts = self._cuts
        for candidate in candidates:
            if self.agrees(state, candidate):
                state.value = candidate
                return True
            if self._spent():
                break
        if self._cuts > cuts or self._spent():
            # (a step of the cell did not have its time, or the cell its turn)
            state.cut = True
        return False

    def _resume(self, intervals: Sequence[_CellState], first: bool) -> None:
        """The cells which the time cut short, taken up again where they
        stopped before they are left without a value: the cells nearest
        to their value first (a candidate confirmed at the most samples),
        the checks which were cut go on from the sample they had reached,
        with an eighth of the time limit in all beyond the time of the
        cells when that is spent; then (``first``: the cells of Legendre's
        reduction) the candidates again, those found being kept, within
        the time of the cells (the bug: the cell ``a > 1`` of
        ``sqrt(t**3 - a)/(t + 2)**3`` over ``(1, oo)`` was lost on a
        loaded machine with its value found and confirmed at two samples,
        the third running out of the time of the cells)."""
        timeout = settings.timeout
        unfinished = [state for state in intervals if state.value is None and state.cut]
        if timeout is None or not unfinished:
            return
        unfinished.sort(key=lambda state: -state.progress())
        for state in unfinished:
            for candidate in list(state.pending):
                if self._allowance(timeout) <= 0 and self._spent():
                    break
                if self._overdrawn(timeout, lambda: self.agrees(state, candidate)):
                    state.value = candidate
                    break
            if state.value is None and first and not state.pending:
                self._settle(state, self._interval_candidates(state, 1))

    def _known_values(self, but: _CellState) -> list[Expr]:
        found: list[Expr] = []
        for state in sorted(self.states, key=lambda other: abs(other.index - but.index)):
            if state is not but and state.value is not None and state.value not in found:
                if _off_isolated_points(state.value):
                    # the points off which it holds are known in its own
                    # cell only: in another one the samples would confirm
                    # it with no case at the points where it has no value
                    continue
                found.append(state.value)
        return found

    def _whole_line(self, generic: Callable[[], Optional[ConditionalValue]], share: Optional[int]) -> list[Expr]:
        """The values of the methods on the whole line (``generic``) as
        candidates for the cells, with their principal forms; under the
        time limit divided by ``share`` when one is given (the limit of
        ``generic`` itself otherwise). Their time is not that of the
        cells, which keep a quarter of the limit for the checks of these
        values and for the cuts."""
        before = clock()
        timeout = settings.timeout
        if share is None or timeout is None:
            found = generic()
        else:
            found = attempt(generic, timeout / share, native=True)
        self._elsewhere += clock() - before
        if timeout is not None and self._left(timeout) < timeout / 4:
            self._elsewhere += (timeout / 4 - self._left(timeout)) * settings.time_scale
        return [] if found is None else _with_principal_forms(_value_branches(found.value))

    def complete(self, generic: Callable[[], Optional[ConditionalValue]]) -> Optional[ConditionalValue]:
        """The cases of the parameter: a value in every cell where one is
        found and confirmed, none where the integral diverges; ``None``
        when no interval of the line has a value. The values of the
        methods on the whole line (``generic``, run only when a cell is
        left without a value) are candidates in every cell, as are the
        values of the other cells; the value at a cut is that of a
        neighbouring cell when it holds there, or the integral at the
        cut."""
        if not settings.numerical_checks:
            return None
        self.classify()
        intervals = [state for state in self.states if state.cell.point is None and state.divergent is False]
        points = [state for state in self.states if state.cell.point is not None and state.divergent is False]
        if not intervals and not (points and self._only_on_cuts()):
            return None
        first = self._legendre_first()
        for state in intervals:
            if self._spent():
                # (not begun: taken up again like the cells which were cut short)
                state.cut = True
                continue
            self._settle(state, self._interval_candidates(state, 1 if first else 0))
        # (before the reduction is taken to have nothing for a cell, and
        # before the values of the other cells and of the methods on the
        # whole line are offered to a cell whose own candidate waits for
        # the end of its check: the form of a case is that of a free machine)
        self._resume(intervals, first)
        if first and not self._reduced():
            # (no cell has a value of Legendre's reduction: the other candidates)
            for state in intervals:
                if self._spent():
                    break
                if state.value is None:
                    self._settle(state, self._interval_candidates(state, 2))
        # the square root of a binomial cubic, which has no rational
        # factor, beside a monomial: the methods on the whole line have
        # their short forms in a moment or not at all (gamma functions
        # for 1/sqrt(t**3 + a) over (0, oo) in half a second, nothing
        # for 1/sqrt(t**3 - a) over (1, oo) in forty), and the reduction
        # at the real cube root has the cells they leave: an eighth of
        # the limit for them, not the half which the cells without
        # another method wait for (the bug: 1/sqrt(t**3 - a) over (1, oo)
        # and t/sqrt(t**3 - a) over (2, 3) took forty seconds of a limit
        # of thirty, fifteen of them in the methods on the whole line,
        # which gave nothing)
        cubic = not first and self._has_half_powers() and bool(self._binomial_cubics())
        if any(state.value is None for state in intervals) and not (first and self._reduced()):
            branches = self._whole_line(generic, 8 if cubic else None)
            for state in intervals:
                if state.value is None:
                    self._settle(state, iter(branches + self._known_values(state)))
        if any(state.value is None for state in intervals) and self._has_half_powers() and not first:
            # at the real cube root of the constant term of the cubic
            # (an eighth of the limit for each cell, whatever the methods
            # on the whole line took: the reduction takes a second)
            for state in intervals:
                if state.value is None:
                    self._grant(8)
                    self._settle(state, self._cube_root_candidates(state))
        self._resume(intervals, False)
        for state in points:
            cut = state.cell.point
            if cut is None:
                continue
            # (the value of a neighbour at a cut is checked in a moment:
            # the cuts are not left out because the cells took long)
            self._grant(16)
            if first:
                # (the integral at the cut is the method there, a
                # Legendre reduction at numbers: its step whole)
                self._grant(8)
            # (a value of a neighbouring cell which is defined at the cut as
            # it is written: 2*sqrt(-a)*atan(1/sqrt(-a)) has the limit 0 at
            # a = 0 and no value there)
            # (nor a value of Legendre's reduction where it is the method
            # of the cells: at a cut a pole or an end meets a root of the
            # radicand, the value written for the cell divides by zero or
            # takes the logarithm of zero there behind hidden zeros, and
            # the substitution, which resolves them, does not end; the
            # integral at the cut is computed)
            defined = [value for value in self._known_values(state)
                       if not (first and any(value is candidate for candidate in self._legendre))
                       and self._defined_at(value, cut)]
            if self._settle(state, iter(defined)) or self._spent():
                continue
            if self._settle(state, self._cut_candidates(state, cut)) or self._spent():
                continue
            g = self._at(self.f, cut)
            if first and self._settle(state, self._reduction_at_number(g)):
                continue
            direct = self._attempt(lambda: conditional_integral(g, self.x, self.a, self.b))
            if direct is not None and direct.condition is true:
                if first:
                    self._grant(16)
                self._settle(state, iter([direct.value]))
        for state in self.states:
            # a cut at which the integral of a root diverges to a signed
            # infinity (a rational integrand keeps its unevaluated
            # integral there, as before: 1/(t**2 - a) over (0, 1) at a = 1)
            cut = state.cell.point
            if (cut is not None and state.divergent is True and isinstance(cut, Rational)
                    and self._has_half_powers()):
                state.value = self._signed_divergence(cut)
            if cut is None and state.divergent is True and state.value is None and self._has_essential_singularity():
                # an interval in which an exponential grows faster than
                # every power at a pole of its exponent: the signed
                # infinity, as the methods give it under the condition of
                # the cell (the bug: exp(-a**2/t) over (-1, 1) lost its
                # value oo off a = 0 when the line took the exponentials
                # of rational functions)
                state.value = self._exponential_infinity(state)
        if not first:
            self._unify_lengths(intervals)
        self._unify_signs(intervals)
        self._unify_moduli(intervals)
        groups: list[tuple[Expr, list[int]]] = []
        for state in self.states:
            if state.value is None:
                continue
            for value, indices in groups:
                if value == state.value:
                    indices.append(state.index)
                    break
            else:
                groups.append((state.value, [state.index]))
        if not groups or (intervals and all(state.value is None for state in intervals)):
            # (nothing, or the cuts alone: the methods on the whole line
            # have the value under their own condition, or nothing has)
            return None
        if len(groups) == 1 and len(groups[0][1]) == len(self.states):
            return ConditionalValue(groups[0][0])
        # the cells in which the integral converges and which are left
        # without a value: named, each with the unevaluated integral,
        # by the caller which gives the cases (which cells have their
        # value may change with the time the machine leaves them: the
        # cases which are given do not)
        self.open_cells.extend(self._condition([state.index]) for state in self.states
                               if state.value is None and state.divergent is False)
        pairs: list[tuple[Expr, Boolean]] = []
        for value, indices in groups:
            condition = self._condition(indices)
            exceptional = self._exceptional_points(value)
            known = any(value is other for other in self._settled_values)
            if exceptional:
                # a value which holds off isolated points of its cells:
                # the points leave the condition of the case and are
                # cases of their own, before it, with the integral at
                # the point (the unevaluated one when it is not found)
                branch = value.args[0]
                if isinstance(branch, ExprCondPair):
                    value = branch.expr
                condition = and_(condition, *[ne(self.p, point) for point in exceptional])
                for point in exceptional:
                    at_point = self._at_exceptional_point(point)
                    if at_point is None:
                        self.open_cells.append(eq(self.p, point))
                    else:
                        pairs.append((at_point, eq(self.p, point)))
            if known:
                # (as it is, and as piecewise() writes it behind the
                # cases of the points)
                self.settled.extend([condition, self._condition(indices)])
            pairs.append((value, condition))
        if len(pairs) == 1:
            return ConditionalValue(pairs[0][0], pairs[0][1])
        return ConditionalValue(Piecewise(*[(value, condition) for value, condition in pairs]),
                                or_(*[condition for _, condition in pairs]))

    def _unify_lengths(self, intervals: Sequence[_CellState]) -> None:
        """The value of another cell in place of one which is at least
        five times as long (not of one which is a little longer: the real
        logarithms of ``1/(t**2 - a)`` for ``a > 1`` stay beside the
        shorter ``atan(1/sqrt(-a))/sqrt(-a)`` of ``a < 0``), when it agrees with the quadrature in the cell
        too (the quadratures are kept): which of its candidates a cell
        takes depends on the time it has (the bug: ``(t + 1)/(sqrt(a -
        t**2)*(t**2 + 1))`` over ``(0, 3)`` had one value for ``a > 0``
        with a time limit of 30 seconds, and with 90 a second one for
        ``a > 9`` in fourth roots, ten times as long)."""
        for state in intervals:
            if state.value is None:
                continue
            length = _ops(state.value)
            for value in sorted(self._known_values(state), key=_ops):
                if 5 * _ops(value) > length:
                    break
                here: dict[Symbol, Expr] = {self.p: state.cell.samples[0]}
                if _real_form(state.value, here) and not _real_form(value, here):
                    # (real logarithms are not given up for an arctangent
                    # at imaginary numbers)
                    continue
                if self.agrees(state, value):
                    state.value = value
                    break

    def _unify_moduli(self, intervals: Sequence[_CellState]) -> None:
        """One value with ``log(Abs(u))`` for the cells whose real values
        differ by the signs of the arguments of their logarithms: one
        case for ``log(2 - sqrt(a))`` and ``log(sqrt(a) - 2)``."""
        groups: dict[Expr, list[_CellState]] = {}
        for state in intervals:
            if state.value is not None and _real_form(state.value, {self.p: state.cell.samples[0]}):
                groups.setdefault(_in_moduli(state.value), []).append(state)
        for value, states in groups.items():
            if len({state.value for state in states}) > 1:
                for state in states:
                    state.value = value

    def _unify_signs(self, intervals: Sequence[_CellState]) -> None:
        """One value for the cells of an integrand with an exponential
        whose values differ by the sign in a logarithm of the parameter,
        with ``log(Abs(a))``, when it agrees with the quadrature in each
        of them: ``Ei(a) - log(Abs(a)) - EulerGamma`` for ``(exp(a*t) -
        1)/t`` over ``(0, 1)`` is the value for ``a < 0`` and for ``a >
        0`` (the bug: it came in two cases, with ``log(-a)`` and
        ``log(a)``)."""
        if not self.f.has(Exp):
            return
        valued = [state for state in intervals if state.value is not None]
        if len({state.value for state in valued}) < 2:
            return

        def absolute(node: Basic) -> Basic:
            return log(abs_(as_expr(node.args[0])))

        def of_the_parameter(node: Basic) -> bool:
            return isinstance(node, Log) and node.args[0] in (self.p, -self.p)

        for state in valued:
            if state.value is None or not state.value.has(Log):
                continue
            value = as_expr(state.value.replace(of_the_parameter, absolute))
            if value != state.value and all(self.agrees(other, value) for other in valued):
                for other in valued:
                    other.value = value
                return

    def _reduction_at_number(self, g: Expr) -> Iterator[Expr]:
        """Legendre's reduction of the integrand ``g`` at a number of the
        parameter: where it is the method of the cells, the others are
        not tried before it (they spent most of the time of ``sqrt(t**3
        - a)/(t + 2)**3`` over ``(1, oo)`` at the cuts ``-8`` and ``1``
        and the two exceptional points, and found nothing)."""
        from .elliptic import elliptic_integral
        found = self._attempt(lambda: elliptic_integral(g, self.x, self.a, self.b))
        if found is not None and found.condition is true:
            yield found.value

    def _exceptional_points(self, value: Expr) -> list[Expr]:
        """The numbers ``c`` of a value which is the one branch of a
        ``Piecewise`` under conditions ``Ne(p, c)`` alone (a value of
        Legendre's reduction which holds off isolated points of its
        cell); none for any other value."""
        if not _off_isolated_points(value):
            return []
        branch = value.args[0]
        if not isinstance(branch, ExprCondPair):
            return []
        points: list[Expr] = []
        for part in And.make_args(branch.cond):
            if not isinstance(part, Ne):
                return []
            point = part.rhs if part.lhs == self.p else part.lhs
            if (part.lhs != self.p and part.rhs != self.p) or point.free_symbols:
                return []
            points.append(point)
        return points

    def _singular_numbers(self, point: Expr) -> Optional[tuple[list[Expr], list[Expr]]]:
        """The real zeros of the polynomials of the line at the number
        ``point`` of the parameter (not a rational one: their
        coefficients are algebraic numbers) in the closed range and
        strictly inside it, as numbers of thirty digits for the nodes
        of a quadrature; ``None`` when they are not found, a polynomial
        vanishes, or a zero is not told from an end of the range."""
        lo, hi = _mpf(self.a), _mpf(self.b)
        if lo is None or hi is None:
            return None
        points: list[Expr] = []
        with working_digits(40):
            for polynomial in self.line.polynomials:
                u = _xr(polynomial, {self.q: point})
                if not u.has(self.x):
                    if u == 0:
                        return None
                    continue
                by_power = _coefficients(u, self.x)
                if by_power is None:
                    return None
                # (the leading coefficient first)
                coefficients = [numeric_value(c, mpmath.mp.prec) for c in reversed(by_power)]
                numbers: list[mpmath.mpc] = [c for c in coefficients if c is not None]
                if len(numbers) != len(coefficients) or not numbers or numbers[0] == 0:
                    return None
                try:
                    zeros = mpmath.polyroots(numbers, maxsteps=200, extraprec=200)
                except (mpmath.libmp.NoConvergence, ValueError, ZeroDivisionError):
                    return None
                for zero in zeros:
                    if abs(mpmath.im(zero)) > mpmath.mpf('1e-25') * (1 + abs(zero)):
                        continue
                    real = mpmath.mpf(mpmath.re(zero))
                    near = [end for end, number in ((self.a, lo), (self.b, hi)) if mpmath.isfinite(number)
                            and abs(real - number) < mpmath.mpf('1e-20') * (1 + abs(real))]
                    if near:
                        # (a zero at the end for every value of the
                        # parameter: the bug: sqrt((t - 1)*(t**2 + a*t +
                        # 1))/(t + 2)**2 over (0, 1) had no value at the
                        # exceptional points 1 and -1)
                        if expand(_subs(u, self.x, near[0])) != 0:
                            return None
                        points.append(near[0])
                        continue
                    points.append(_number_of(mpmath.mpc(real)))
        return _points_in_range(points, self.a, self.b)

    def _at_exceptional_point(self, point: Expr) -> Optional[Expr]:
        """The integral at an isolated value ``point`` of the parameter
        at which the value of its cell is not defined, by the methods on
        the integral at that number (an eighth of the time limit,
        whatever the cells took), confirmed by the quadrature there;
        ``None`` when it is not found (the bug: ``sqrt(t**3 - a)/(t +
        2)**3`` over ``(1, oo)`` had no value at ``a = 10 - 6*sqrt(3)``
        and ``a = 10 + 6*sqrt(3)``, which the conditions of two cases
        left out inside their values)."""
        g = self._at(self.f, point)
        if g.has(nan, zoo):
            return None
        located = self._singular_numbers(point)
        if located is None:
            return None
        closed, inside = located
        nothing: dict[Symbol, Expr] = {}

        def confirmed(value: Expr) -> bool:
            expected = _quadrature(g, self.x, self.a, self.b, inside, bool(closed))
            return expected is not None and _agrees(value, expected, nothing) is True

        def candidates() -> Iterator[Expr]:
            if self._legendre_first():
                self._grant(8)
                yield from self._reduction_at_number(g)
            self._grant(8)
            direct = self._attempt(lambda: conditional_integral(g, self.x, self.a, self.b))
            if direct is not None and direct.condition is true and not is_unevaluated(direct.value):
                yield direct.value

        for value in candidates():
            self._grant(16)
            if self._attempt(lambda: confirmed(value)) is True:
                return value
        return None


def _rational_cube_root(q: Expr) -> Optional[Rational]:
    """The rational cube root of a positive rational number which is a cube."""
    if not isinstance(q, Rational) or q.p <= 0:
        return None
    numerator, exact = integer_nthroot(q.p, 3)
    denominator, exact_ = integer_nthroot(q.q, 3)
    return _rational(numerator, denominator) if exact and exact_ else None


def _formula_zeros(polynomials: Sequence[Expr], x: Symbol) -> Optional[list[Expr]]:
    """The zeros in ``x`` of polynomials of degree at most two with
    parameters in their coefficients, by the formulas; ``None`` when one
    has a higher degree."""
    points: list[Expr] = []
    for u in polynomials:
        if not u.has(x):
            continue
        try:
            poly = Poly(u, x)
            if poly.degree() == 1:
                points.extend(roots_linear(poly))
            elif poly.degree() == 2:
                points.extend(roots_quadratic(poly))
            else:
                return None
        except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
            return None
    return points


def _placed_inside(found: Sequence[Expr], values: Mapping[Symbol, Expr], a: Expr, b: Expr,
                   expected: int) -> Optional[list[tuple[Expr, int]]]:
    """Those of the points (expressions in the parameters) which are
    real and strictly inside the range at the sample ``values`` of the
    parameters, in their order there, each with its sign; ``None`` when
    a point has no number, or they are not the ``expected`` number of
    them."""
    lo, hi = _mpf(a), _mpf(b)
    if lo is None or hi is None:
        return None
    placed: list[tuple[mpmath.mpf, Expr]] = []
    for point in found:
        with working_digits(20):
            number = numeric_value(_xr(point, values), mpmath.mp.prec)
        if number is None:
            return None
        if abs(mpmath.im(number)) > mpmath.mpf('1e-12'):
            continue
        real = mpmath.mpf(mpmath.re(number))
        if lo < real < hi and all(abs(real - other) > mpmath.mpf('1e-12') for other, _ in placed):
            placed.append((real, point))
    if len(placed) != expected:
        return None
    return [(point, int(mpmath.sign(real))) for real, point in sorted(placed, key=lambda item: item[0])]


def _with_principal_forms(branches: Sequence[Expr]) -> list[Expr]:
    """The candidates with, before each which is written on the Riemann
    surface of the logarithm, its projection to the principal sheet
    (``exp_polar(z)`` as ``exp(z)``, ``polar_lift(z)`` as ``z``): a
    value of the continuation methods such as ``2*hyper((1/6, 1/2),
    (7/6,), a*exp_polar(2*I*pi))`` for ``Integral(1/sqrt(t**3 - a), (t,
    1, oo))`` agrees with the quadrature for ``0 < a < 1`` only, on the
    sheet its number is taken on, and its projection ``2*hyper((1/6,
    1/2), (7/6,), a)`` in every cell (the quadrature of the cell
    decides)."""
    found: list[Expr] = []
    for branch in branches:
        if branch.has(ExpPolar, PolarLift):
            rule: dict[Basic, Basic] = {}
            for node in branch.atoms(ExpPolar, PolarLift):
                argument = node.args[0]
                if isinstance(argument, Expr):
                    rule[node] = exp(argument) if isinstance(node, ExpPolar) else argument
            try:
                principal: Optional[Expr] = as_expr(branch._xreplace_evaluated(rule))
            except (ValueError, TypeError, NotImplementedError, ZeroDivisionError):
                principal = None
            if principal is not None and principal not in found \
                    and not principal.has(ExpPolar, PolarLift, nan, zoo):
                found.append(principal)
        if branch not in found:
            found.append(branch)
    return found


def _points_in_range(points: Sequence[Expr], a: Expr, b: Expr) -> Optional[tuple[list[Expr], list[Expr]]]:
    """Those of the points (numbers) which are real and lie in the
    closed range ``[a, b]``, and those strictly inside it; ``None`` when
    a point cannot be placed."""
    lo, hi = _mpf(a), _mpf(b)
    if lo is None or hi is None:
        return None
    closed: list[Expr] = []
    inside: list[Expr] = []
    for r in points:
        if r.free_symbols or r.is_real is not True:
            if r.free_symbols or r.is_real is None:
                return None
            continue
        if r == a or r == b:
            closed.append(r)
            continue
        number = _mpf(r)
        if number is None:
            return None
        if lo < number < hi:
            closed.append(r)
            inside.append(r)
    return closed, inside


def _parameter_cases(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions) -> Optional[_ParameterCases]:
    """The line of the one real parameter of ``Integral(f, (x, a, b))``
    with the cells which the assumptions (and the flags of the symbol)
    admit; ``None`` when there is not exactly one parameter, it is not
    known real, or the line cannot be built
    (:func:`.parameterline.parameter_line`)."""
    parameters = (f.free_symbols | a.free_symbols | b.free_symbols) - {x}
    if len(parameters) != 1 or not f.has(x):
        return None
    (p,) = parameters
    if p.is_extended_real is not True and ask(element(p, Reals), assumptions) is not True:
        return None
    plain = plain_symbols([p])
    q = plain.get(p, p)
    real = element(q, Reals)
    # (the statements of other symbols say nothing of the line: with
    # element(b, Reals) among the assumptions, no cell was admissible, and
    # the cases of Abs(x - a) over (0, 1) were left to the methods on the
    # whole line)
    statements = [part for statement in with_symbol_facts(assumptions, [p], plain)
                  for part in _conjuncts(statement)
                  if part != real and (q in part.free_symbols or not part.free_symbols)]
    try:
        line = parameter_line(_xr(f, {p: q}), x, a, b, q, statements)
    except (BasePolynomialError, ValueError, TypeError, ZeroDivisionError, NotImplementedError):
        return None
    if line is None:
        return None
    admissible: list[int] = []
    for i, cell in enumerate(line.cells):
        verdicts = [_xr_boolean(statement, {q: cell.value()}) for statement in statements]
        if all(verdict is true for verdict in verdicts):
            admissible.append(i)
        elif not all(verdict is true or verdict is false for verdict in verdicts):
            return None
    if not admissible:
        return None
    return _ParameterCases(f, x, a, b, p, q, line, admissible, assumptions)


# ---------------------------------------------------------------------------
# The cases of several real parameters

#: the walls between two regions with a value on which the integral is
#: computed (as many as the factors of the space may be), and the others
_MAX_WALLS: int = 9
_MAX_OUTER_WALLS: Final = 4

#: the isolated points of the space of the parameters which are computed
_MAX_POINTS: Final = 4

#: the most real parameters whose space is decomposed
_MAX_PARAMETERS: Final = 3


class _RegionState:
    """What is known of the integral in one region of the space of the
    parameters: whether it diverges there (``None`` when the samples do
    not agree, or that is not known), and at each sample of the region
    the singular points strictly inside the range, whether there are any
    in the closed range and the quadrature; the value found."""

    __slots__ = ('index', 'region', 'divergent', 'inside', 'singular', 'expected', 'value', 'pending', 'verdicts')

    def __init__(self, index: int, region: Region) -> None:
        self.index: Final[int] = index
        self.region: Final[Region] = region
        self.divergent: Optional[bool] = None
        self.inside: Final[dict[int, list[Expr]]] = {}
        self.singular: Final[dict[int, bool]] = {}
        self.expected: Final[dict[int, Optional[complex]]] = {}
        self.value: Optional[Expr] = None
        #: the candidates whose check the time cut short, and the
        #: verdicts of the samples a check reached, by candidate
        self.pending: Final[list[Expr]] = []
        self.verdicts: Final[list[tuple[Expr, dict[int, Optional[bool]]]]] = []

    def checked(self, value: Expr) -> dict[int, Optional[bool]]:
        """The verdicts of the samples (by their index) at which
        ``value`` (this very object) was compared with the quadrature."""
        for candidate, verdicts in self.verdicts:
            if candidate is value:
                return verdicts
        fresh: dict[int, Optional[bool]] = {}
        self.verdicts.append((value, fresh))
        return fresh

    def progress(self) -> int:
        """The most samples at which a candidate whose check was cut is
        confirmed."""
        return max((sum(1 for verdict in self.checked(value).values() if verdict) for value in self.pending),
                   default=0)


class _ParameterRegions(_Timed):
    """``Integral(f, (x, a, b))`` on the space of its several real
    parameters (:mod:`.parameterspace`; the space is that of the plain
    symbols which the statements on the flagged parameters are written
    on, ``back`` maps them to the parameters): the regions which the
    assumptions admit, each classified at the samples of its cells (a
    region whose samples disagree is left out), integrated in the forms
    of its samples and checked against the quadrature at every sample.
    The walls on which a parameter is a polynomial in the others are
    integrals with one parameter less."""

    def __init__(self, f: Expr, x: Symbol, a: Expr, b: Expr, back: dict[Symbol, Symbol], space: ParameterSpace,
                 assumptions: Assumptions) -> None:
        _Timed.__init__(self, 1.0)
        self.f: Final[Expr] = f
        self.x: Final[Symbol] = x
        self.a: Final[Expr] = a
        self.b: Final[Expr] = b
        self.back: Final[dict[Symbol, Symbol]] = back
        self.space: Final[ParameterSpace] = space
        self.assumptions: Final[Assumptions] = assumptions
        self.parameters: Final[list[Symbol]] = [back.get(q, q) for q in space.parameters]
        self.states: Final[list[_RegionState]] = [_RegionState(i, region) for i, region in enumerate(space.regions)]
        self._classified: bool = False
        #: the antiderivative by the general methods, once it was looked for
        self._shared: Final[list[Optional[Expr]]] = []
        #: the integrand, once no antiderivative of it was found (the
        #: methods on the whole space do not look for it again)
        self.searched_in_vain: Final[set[Expr]] = set()

    def _values(self, sample: Mapping[Symbol, Expr]) -> dict[Symbol, Expr]:
        """The sample on the parameters of the integrand."""
        return {self.back.get(q, q): v for q, v in sample.items()}

    def _on_parameters(self, condition: Boolean) -> Boolean:
        rule: dict[Symbol, Expr] = {}
        for q, p in self.back.items():
            rule[q] = p
        return _xr_boolean(condition, rule) if rule else condition

    def _ends(self, values: Mapping[Symbol, Expr]) -> Optional[tuple[Expr, Expr, int]]:
        """The ends of the range at a sample of the parameters, the
        lower one first, and the orientation of the range there (``-1``
        when the ends with parameters are the other way round); ``None``
        when they are equal or are not numbers."""
        lower, upper = _xr(self.a, values), _xr(self.b, values)
        if lower == -oo or upper == oo:
            if lower == oo or upper == -oo or not all(isinstance(end, Rational) or end in (oo, -oo)
                                                      for end in (lower, upper)):
                return None
            return lower, upper, 1
        if not isinstance(lower, Rational) or not isinstance(upper, Rational) or lower == upper:
            return None
        if (lower - upper).is_positive:
            return upper, lower, -1
        return lower, upper, 1

    def _locate(self, state: _RegionState, i: int) -> bool:
        """The singular points of the integrand at the ``i``-th sample
        of the region; whether they are found."""
        if i in state.inside:
            return True
        points: list[Expr] = []
        for polynomial in self.space.polynomials:
            u = _xr(polynomial, state.region.samples[i])
            if not u.has(self.x):
                if u == 0:
                    return False
                continue
            try:
                roots = real_roots(u, self.x)
            except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
                return False
            points.extend(r for r in roots if r not in points)
        ends = self._ends(self._values(state.region.samples[i]))
        located = None if ends is None else _points_in_range(points, ends[0], ends[1])
        if located is None:
            return False
        state.inside[i] = located[1]
        state.singular[i] = bool(located[0])
        return True

    def _diverges_at(self, state: _RegionState, i: int) -> Optional[bool]:
        """Whether the integral diverges at the ``i``-th sample of the
        region (as on the line of one parameter: a singular point of the
        closed range at which the integrand grows like a pole, an
        infinite end at which it decays no faster than ``1/x``)."""
        g = _xr(self.f, self._values(state.region.samples[i]))
        ends = self._ends(self._values(state.region.samples[i]))
        if g.has(nan, zoo) or ends is None or not self._locate(state, i):
            return None
        lower, upper, _ = ends
        closed = list(state.inside[i])
        if state.singular[i]:
            for end in (lower, upper):
                if end not in (oo, -oo) and end not in closed:
                    closed.append(end)
        for r in closed:
            if (r != upper and _grows_like_a_pole(g, self.x, r, '+', True)) \
                    or (r != lower and _grows_like_a_pole(g, self.x, r, '-', True)):
                return True
        for end, direction in ((lower, -1), (upper, 1)):
            if end in (oo, -oo) and _decays_slowly(g, self.x, direction):
                return True
        return False

    def classify(self) -> None:
        """Whether the integral diverges in each region: at the samples
        of all its cells, which must agree."""
        if self._classified:
            return
        self._classified = True
        for state in self.states:
            verdicts = [self._diverges_at(state, i) for i in range(len(state.region.samples))]
            if all(verdict is False for verdict in verdicts):
                state.divergent = False
            elif all(verdict is True for verdict in verdicts):
                state.divergent = True

    # -- the check of a value in a region ---------------------------------------

    def agrees(self, state: _RegionState, value: Expr) -> bool:
        """Whether ``value`` agrees with the quadrature at the samples of
        the region: at the sample of every cell of the region, and at
        none of the others it differs; under half of the time limit (the
        quadratures of a region are computed once)."""
        if value.free_symbols - set(self.parameters) or value.has(Integral, nan, zoo, oo):
            return False
        cuts = self._cuts
        verdict = self._attempt(lambda: self._confirmed(state, value), 2)
        waiting = any(value is other for other in state.pending)
        if verdict is None and self._cuts > cuts:
            # (cut short: taken up again from the sample it had reached)
            if not waiting:
                state.pending.append(value)
        elif waiting:
            state.pending[:] = [other for other in state.pending if other is not value]
        return verdict is True

    def refutes(self, value: Expr) -> bool:
        """Whether a value given for the whole space is wrong in one of
        its regions: finite where the integral diverges at every sample
        of a region, or different from the quadrature at a sample of a
        region where it converges. A region which cannot be checked (no
        quadrature, the time) refutes nothing."""
        if value.free_symbols - set(self.parameters) or value.has(Integral, nan, zoo, oo):
            return False
        self.classify()

        def differs(state: _RegionState) -> bool:
            for i, sample in enumerate(state.region.samples):
                values = self._values(sample)
                self._expect(state, i, values)
                expected = state.expected[i]
                if expected is None:
                    continue
                try:
                    verdict = _agrees(value, expected, values)
                except (TypeError, ValueError, ZeroDivisionError, OverflowError, RecursionError):
                    verdict = None
                if verdict is False:
                    return True
            return False

        for state in self.states:
            if state.divergent is True:
                return True
            if state.divergent is False and self._attempt(lambda: differs(state), 2) is True:
                return True
        return False

    def _expect(self, state: _RegionState, i: int, values: dict[Symbol, Expr]) -> None:
        """The quadrature at the sample ``i`` of the region, computed
        once."""
        if i in state.expected:
            return
        ends = self._ends(values)
        found: Optional[complex] = None
        if ends is not None and self._locate(state, i):
            oriented = _quadrature(_xr(self.f, values), self.x, ends[0], ends[1], state.inside[i],
                                   state.singular[i])
            found = None if oriented is None else ends[2] * oriented
        # (once it is computed: a quadrature which the time cuts short
        # is not one which has no value)
        state.expected[i] = found

    def _confirmed(self, state: _RegionState, value: Expr) -> bool:
        confirmed = 0
        known = state.checked(value)
        for i, sample in enumerate(state.region.samples):
            values = self._values(sample)
            if i not in known:
                self._expect(state, i, values)
                expected = state.expected[i]
                reached: Optional[bool] = None
                if expected is not None:
                    try:
                        reached = _agrees(value, expected, values)
                    except (TypeError, ValueError, ZeroDivisionError, OverflowError, RecursionError):
                        reached = None
                # (kept: a check which the time cuts short goes on from
                # the sample it had reached)
                known[i] = reached
            verdict = known[i]
            if verdict is False or (verdict is None and i < state.region.cells):
                return False
            if verdict:
                confirmed += 1
        return confirmed >= min(_CELL_AGREEMENTS, len(state.region.samples))

    # -- the value in a region ---------------------------------------------------

    def _antiderivative(self, values: Mapping[Symbol, Expr]) -> Optional[Expr]:
        """An antiderivative of the integrand in the forms of the region
        of the sample ``values`` (:mod:`.logarithmic`: the signs of the
        discriminants, constant in a region, are read at the sample), or
        the antiderivative of the general methods."""
        from .antiderivative import antiderivative
        from .logarithmic import logarithm_times_rational, rational_antiderivative
        if self.f.is_rational_function(self.x):
            F = rational_antiderivative(self.f, self.x, sample=values)
            F = None if F is None else _with_cleared_logarithms(F, self.x)
        else:
            F = logarithm_times_rational(self.f, self.x, values)
        if F is None:
            if not self._shared:
                self._shared.append(antiderivative(self.f, self.x, self.assumptions))
                if self._shared[0] is None:
                    self.searched_in_vain.add(self.f)
            F = self._shared[0]
        return _usable_antiderivative(F, self.f)

    def _symbolic_inside(self, under: Assumptions, values: Mapping[Symbol, Expr],
                         expected: int) -> Optional[list[tuple[Expr, int]]]:
        """The singular points of the integrand strictly inside the range
        as expressions in the parameters, in their order, placed by
        their values at the sample (their position is the same in the
        whole region), each with its sign there; ``None`` when they are
        not found, or are not the ``expected`` number of them."""
        ends = self._ends(values)
        if ends is None:
            return None
        if expected == 0:
            return []
        rule: dict[Symbol, Expr] = {}
        for q, p in self.back.items():
            rule[q] = p
        zeros = _formula_zeros([_xr(polynomial, rule) for polynomial in self.space.polynomials], self.x)
        if zeros is not None:
            quick = _placed_inside(zeros, values, ends[0], ends[1], expected)
            if quick is not None:
                return quick
        found = self._attempt(lambda: singularities(self.f, self.x, under))
        if found is None:
            return None
        return _placed_inside(found, values, ends[0], ends[1], expected)

    def _candidates(self, state: _RegionState) -> Iterator[Expr]:
        """The candidates for the value in a region: the antiderivative
        in the forms of the region between the ends and the singular
        points inside the range, with real logarithms and as it is; then
        the values of the other regions."""
        from .antiderivative import real_logarithms
        from .dilogarithms import logarithm_over_poles
        from .logarithmic import logarithm_power_times_rational
        values = self._values(state.region.samples[0])
        ends = self._ends(values)
        if self.f.has(Log) and ends is not None and logarithm_power_times_rational(self.f, self.x) is None:
            # (the ends in their order in the region)
            orientation = ends[2]
            lower, upper = (self.a, self.b) if orientation > 0 else (self.b, self.a)
            over_poles = self._attempt(lambda: logarithm_over_poles(self.f, self.x, lower, upper, values), 4)
            if over_poles is not None:
                yield orientation * over_poles
        half_powers = [node for node in self.f.atoms(Pow) if isinstance(node, Pow) and node.has(self.x)
                       and isinstance(node.exp, Rational) and node.exp.q == 2]
        if ends is not None and half_powers and not self._algebraic_antiderivative(half_powers):
            # the square root of a quadratic between the ends, in the
            # forms of the region (the bug: t*sqrt((a + t)*(t + 1))/(b +
            # t) over (1, 2) had no value in any region)
            from .quadraticradicals import quadratic_radical_integral
            orientation = ends[2]
            lower, upper = (self.a, self.b) if orientation > 0 else (self.b, self.a)
            with_root = self._attempt(lambda: quadratic_radical_integral(self.f, self.x, lower, upper, values), 4)
            if with_root is not None:
                yield orientation * with_root
        F = self._attempt(lambda: self._antiderivative(values), 4)
        if F is not None:
            under = _with(self.assumptions, [self._on_parameters(self.space.condition([state.index]))])
            inside = self._symbolic_inside(under, values, len(state.inside[0]))
            ends = self._ends(values)
            if inside is not None and ends is not None:
                forms = [real_logarithms(F, self.x)]
                if F not in forms:
                    forms.append(F)
                # (ends with parameters which are the other way round in
                # the region: minus the integral from the upper one)
                orientation = ends[2]
                first, last = (self.a, self.b) if orientation > 0 else (self.b, self.a)
                bounds = [(first, 0)] + inside + [(last, 0)]
                for form in forms:
                    total = self._attempt(lambda: _between(form, self.x, bounds, under, values))
                    if total is not None:
                        moduli = _with_moduli(total, values)
                        if moduli is not None:
                            yield orientation * moduli
                        yield orientation * total
        yield from self._known_values(state)

    def _algebraic_antiderivative(self, half_powers: Sequence[Pow]) -> bool:
        """Whether the integrand is a polynomial times one half-integer
        power of a linear polynomial: its antiderivative is another, one
        formula for every region (``2*(sqrt(b - a) - sqrt(-a))`` for
        ``1/sqrt(t - a)`` over ``(0, b)``), where the forms of the single
        regions would be as many cases."""
        if len(half_powers) != 1:
            return False
        node = half_powers[0]
        slope = diff(node.base, self.x)
        return not slope.has(self.x) and (self.f / node).is_polynomial(self.x) is True

    def _known_values(self, but: _RegionState) -> list[Expr]:
        found: list[Expr] = []
        for state in self.states:
            if state is not but and state.value is not None and state.value not in found:
                found.append(state.value)
        return found

    def _settle(self, state: _RegionState, candidates: Iterator[Expr]) -> bool:
        for candidate in candidates:
            if self.agrees(state, candidate):
                state.value = candidate
                return True
            if self._spent():
                break
        return False

    def _continued(self) -> tuple[list[tuple[int, ...]], list[tuple[Symbol, Expr]]]:
        """The cells of the walls onto which the value of the two
        regions they separate continues: the value is the same on both
        sides, and at points of the wall cell (the samples of the two
        regions moved onto the wall, two at least) it is defined and
        agrees with the quadrature. Their sign vectors, and the walls
        all of whose cells are of this kind (the integral on them needs
        no computation of its own). ``pi/(2*a*b*(a + b))`` for
        ``1/((t**2 + a**2)*(t**2 + b**2))`` over ``(0, oo)`` holds on
        ``a = b`` too; ``log((a + b)/b)/a`` for ``1/(a*t + b)`` has no
        value on ``a = 0``."""
        by_signs = {state.region.signs: state for state in self.states}
        verified: list[tuple[int, ...]] = []
        covered: list[tuple[Symbol, Expr]] = []
        for wall in self.space.linear_walls():
            position = self.space.wall_position(wall)
            if position is None:
                continue
            cells = [signs for signs in self.space.realised
                     if signs[position] == 0 and all(sign != 0 for i, sign in enumerate(signs) if i != position)]
            every = bool(cells)
            for signs in cells:
                sides = [by_signs.get(signs[:position] + (side,) + signs[position + 1:]) for side in (1, -1)]
                above, below = sides
                if above is None or below is None or above.value is None or above.value != below.value:
                    # a cell of the wall on which the integral diverges
                    # (at the samples of its two sides moved onto it):
                    # there is nothing to compute there (the bug: the
                    # wall a = b of log(t**2 + a)/(t**2 + b) over (0, oo),
                    # on which the value of the regions b > 0 holds, was
                    # integrated for a quarter of the time limit for its
                    # half a = b < 0, where the pole of the range is not
                    # removable, and nothing came of it)
                    beside = [sample for side in sides if side is not None for sample in side.region.samples]
                    if not self._diverges_on(wall, signs, beside):
                        every = False
                    continue
                value, samples = above.value, above.region.samples + below.region.samples
                # (an eighth of the time limit for each cell of a wall,
                # whatever is left of the time of the regions)
                if attempt(lambda: self._holds_on(wall, signs, value, samples),
                           None if settings.timeout is None else settings.timeout / 8, native=True) is not True:
                    every = False
                    continue
                verified.append(signs)
            if every:
                covered.append(wall)
        # the points where the walls meet (the cells of dimension zero):
        # the one value of the regions and of the verified cells of the
        # walls round a point holds at it when it is defined there and
        # agrees with the integral at the point (where the ends of the
        # range meet it is zero)
        timeout = settings.timeout
        for signs, sample in self.space.points:
            if sample is None or signs in verified:
                continue
            around = [other for other in self.space.realised
                      if other != signs and all(u == v or u == 0 for u, v in zip(signs, other))]
            values = {by_signs[other].value for other in around if other in by_signs}
            if len(values) != 1 or any(other not in by_signs and other not in verified for other in around):
                continue
            (only,) = values
            if only is None:
                continue
            at_point = only
            if attempt(lambda: self._holds_at(at_point, sample), None if timeout is None else timeout / 16,
                       native=True) is True:
                verified.append(signs)
        return verified, covered

    def _diverges_on(self, wall: tuple[Symbol, Expr], signs: tuple[int, ...],
                     samples: Sequence[Mapping[Symbol, Expr]]) -> bool:
        """Whether the integral diverges on the cell ``signs`` of the
        ``wall``: at every one of the ``samples`` moved onto the wall
        which falls in the cell, two of them at least (the singularities
        keep their positions in a cell, as in a region)."""
        q, g = wall
        divergent = 0
        seen: list[dict[Symbol, Expr]] = []
        for sample in samples:
            moved: dict[Symbol, Expr] = dict(sample)
            moved[q] = _xr(g, sample)
            if moved in seen or any(not isinstance(v, Rational) for v in moved.values()):
                continue
            seen.append(moved)
            at = tuple((v.p > 0) - (v.p < 0) for v in (_xr(factor_, moved) for factor_ in self.space.factors)
                       if isinstance(v, Rational))
            if at != signs:
                continue
            if self._diverges_where(moved) is not True:
                return False
            divergent += 1
        return divergent >= 2

    def _diverges_where(self, sample: Mapping[Symbol, Expr]) -> Optional[bool]:
        """Whether the integral diverges at a point of the space of the
        parameters (as :meth:`_diverges_at` at a sample of a region)."""
        values = self._values(sample)
        g = _xr(self.f, values)
        ends = self._ends(values)
        if g.has(nan, zoo) or ends is None:
            return None
        points: list[Expr] = []
        try:
            for polynomial in self.space.polynomials:
                u = _xr(polynomial, sample)
                if u.has(self.x):
                    points.extend(r for r in real_roots(u, self.x) if r not in points)
                elif u == 0:
                    return None
        except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
            return None
        lower, upper, _ = ends
        located = _points_in_range(points, lower, upper)
        if located is None:
            return None
        closed = list(located[1])
        if located[0]:
            for end in (lower, upper):
                if end not in (oo, -oo) and end not in closed:
                    closed.append(end)
        for r in closed:
            if (r != upper and _grows_like_a_pole(g, self.x, r, '+', True)) \
                    or (r != lower and _grows_like_a_pole(g, self.x, r, '-', True)):
                return True
        for end, direction in ((lower, -1), (upper, 1)):
            if end in (oo, -oo) and _decays_slowly(g, self.x, direction):
                return True
        return False

    def _holds_at(self, value: Expr, moved: Mapping[Symbol, Expr]) -> bool:
        """Whether ``value`` is the integral at the point ``moved`` of
        the space of the parameters: it agrees with the quadrature
        there, or is zero where the ends of the range meet."""
        values = self._values(moved)
        points: list[Expr] = []
        lower, upper = _xr(self.a, values), _xr(self.b, values)
        meet = isinstance(lower, Rational) and lower == upper
        g_at = nan if meet else _xr(self.f, values)
        expected = complex(0.0)
        if not meet:
            if g_at.has(nan, zoo):
                return False
            try:
                for polynomial in self.space.polynomials:
                    u = _xr(polynomial, moved)
                    if u.has(self.x):
                        points.extend(r for r in real_roots(u, self.x) if r not in points)
                    elif u == 0:
                        return False
            except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
                return False
            ends = self._ends(values)
            located = None if ends is None else _points_in_range(points, ends[0], ends[1])
            if located is None or ends is None:
                return False
            oriented = _quadrature(g_at, self.x, ends[0], ends[1], located[1], bool(located[0]))
            if oriented is None:
                return False
            expected = ends[2] * oriented
        try:
            verdict = _agrees(value, expected, values)
        except (TypeError, ValueError, ZeroDivisionError, OverflowError, RecursionError):
            verdict = None
        return verdict is True

    def _holds_on(self, wall: tuple[Symbol, Expr], signs: tuple[int, ...], value: Expr,
                  samples: Sequence[Mapping[Symbol, Expr]]) -> bool:
        q, g = wall
        confirmed = 0
        seen: list[dict[Symbol, Expr]] = []
        for sample in samples:
            moved: dict[Symbol, Expr] = dict(sample)
            moved[q] = _xr(g, sample)
            if moved in seen or any(not isinstance(v, Rational) for v in moved.values()):
                continue
            seen.append(moved)
            at = tuple((v.p > 0) - (v.p < 0) for v in (_xr(factor_, moved) for factor_ in self.space.factors)
                       if isinstance(v, Rational))
            if at != signs:
                continue
            if not self._holds_at(value, moved):
                return False
            confirmed += 1
            if confirmed >= _CELL_AGREEMENTS:
                break
        return confirmed >= 2

    def _unify(self, states: Sequence[_RegionState]) -> None:
        """One value for the regions in which the value of another
        region holds as well, the value of the most regions first (the
        quadratures are known): the antiderivative with real logarithms
        is found first where the integrand is real, and the one with
        the logarithms as they are, which holds there too, where it is
        complex; the cases of one value are one case."""
        moduli: dict[Expr, list[_RegionState]] = {}
        for state in states:
            if state.value is not None and _real_form(state.value, self._values(state.region.samples[0])):
                moduli.setdefault(_in_moduli(state.value), []).append(state)
        for common, members in moduli.items():
            # (real values which differ by the signs in their logarithms)
            if len({state.value for state in members}) > 1:
                for state in members:
                    state.value = common
        values: list[Expr] = []
        for state in states:
            if state.value is not None and state.value not in values:
                values.append(state.value)
        if len(values) < 2:
            return
        values.sort(key=lambda value: -sum(1 for state in states if state.value == value))
        for value in values:
            for state in states:
                if state.value is None or state.value == value or self._spent() \
                        or not any(other.value == value for other in states):
                    continue
                at = self._values(state.region.samples[0])
                if _real_form(state.value, at) and not _real_form(value, at):
                    # (an arctangent is not given up for logarithms at
                    # complex numbers which hold as well)
                    continue
                if self.agrees(state, value):
                    state.value = value

    def _wall_equation(self, wall: tuple[Symbol, Expr]) -> Boolean:
        return eq(self.back.get(wall[0], wall[0]),
                  _xr(wall[1], {other: self.back.get(other, other) for other in self.space.parameters}))

    def _walls(self, valued: set[tuple[int, ...]],
               covered: Sequence[tuple[Symbol, Expr]]) -> list[tuple[Expr, Boolean]]:
        """The integral on the walls on which a parameter is a
        polynomial in the others, each with its condition: the integral
        with that parameter replaced, which has one parameter less,
        under a quarter of the time limit each. The walls between two
        regions with a value (the sign vectors ``valued``) come first,
        and all of them are computed, ``_MAX_WALLS`` at most (the bug:
        with four walls in all, ``t*sqrt((a + t)*(t + 1))/(b + t)`` over
        ``(1, 2)`` had no value on its fifth wall ``a = b``, at ``a = b
        = 2`` say): those beyond the first ``_MAX_OUTER_WALLS`` while the
        walls have taken less than half of the time limit, and those
        which are left are named. The other walls only among the first
        ``_MAX_OUTER_WALLS``: on a wall of a region in which the integral
        diverges it mostly diverges too."""
        found: list[tuple[Expr, Boolean]] = []
        timeout = settings.timeout

        def between_values(wall: tuple[Symbol, Expr]) -> int:
            position = self.space.wall_position(wall)
            if position is not None:
                for signs in valued:
                    if signs[:position] + (-signs[position],) + signs[position + 1:] in valued:
                        return 0
            return 1

        def excluded(wall: tuple[Symbol, Expr]) -> bool:
            # a wall which the assumptions leave out has no case (the
            # bug: 1/(x**2 - 1) over (p, q) under p < q had the case
            # (0, Eq(p, q)) once its wall p = q was among those which
            # are computed: the assumption on the wall, q < q, is not
            # written false for symbols which are not declared real)
            return ask(self._wall_equation(wall), self.assumptions) is False

        walls = [wall for wall in self.space.linear_walls() if wall not in covered and not excluded(wall)]
        # (the curved walls between two regions with a value: computed
        # with a parameter which is a rational function of the others on
        # them, and named when there is none (the bug: the condition
        # Ne(a*b**2, 1) of 1/((t**2 + b**2)*(a*t**2 + 1)) over (0, oo)
        # left out a = 1/b**2, where the integral is pi/(4*b) for b > 0,
        # and no case said so)
        straight = {self.space.wall_position(wall) for wall in self.space.linear_walls()}
        for position, factor_ in enumerate(self.space.factors):
            if position in straight or not any(signs[:position] + (-signs[position],) + signs[position + 1:] in valued
                                               for signs in valued):
                continue
            curved = self.space.rational_wall(position)
            if curved is None:
                self.open_cells.append(self._on_parameters(eq(factor_, 0)))
            elif not excluded(curved):
                walls.append(curved)
        started = clock()
        for i, (q, g) in enumerate(sorted(walls, key=between_values)):
            between = between_values((q, g)) == 0
            spent = timeout is not None and clock() - started > timeout / 2 * settings.time_scale
            if i >= (_MAX_WALLS if between else min(_MAX_WALLS, _MAX_OUTER_WALLS)) \
                    or (i >= _MAX_OUTER_WALLS and spent):
                # (the walls between two regions with a value which are
                # not computed, named: the conditions of the cases leave
                # them out)
                if between:
                    self.open_cells.append(self._wall_equation((q, g)))
                continue
            p = self.back.get(q, q)
            at = _xr(g, {other: self.back.get(other, other) for other in self.space.parameters})
            rule: dict[Symbol, Expr] = {p: at}
            try:
                h = _xr(self.f, rule)
                lower, upper = _xr(self.a, rule), _xr(self.b, rule)
                under: list[Boolean] = [_xr_boolean(statement, rule) for statement in _items(self.assumptions)]
                # (off the poles of the equation of a curved wall)
                poles = at.as_numer_denom()[1]
                if poles.free_symbols:
                    off_poles = ne(poles, 0)
                    under.append(off_poles)
                    if h.is_rational_function(self.x, *sorted(h.free_symbols - {self.x}, key=str)):
                        h = cancel(h)
                else:
                    off_poles = true
            except (BasePolynomialError, ZeroDivisionError, ValueError, TypeError):
                continue
            if h.has(nan, zoo, oo, -oo) or any(statement is false for statement in under) \
                    or lower.has(nan, zoo) or upper.has(nan, zoo):
                continue
            value = attempt(lambda: _on_the_wall(h, self.x, lower, upper,
                                                 [statement for statement in under if statement is not true]),
                            None if timeout is None else timeout / 2, native=True)
            if value is None or value.condition is false:
                if value is None and between:
                    self.open_cells.append(self._wall_equation((q, g)))
                continue
            # the cases of the wall are cases of the space, in their order
            # (a branch which gives no value keeps the points of its
            # condition from the branches after it)
            blocked: list[Boolean] = []
            if not isinstance(value.value, Piecewise):
                if _gives_a_value(value.value) and not value.value.has(-oo):
                    found.append((value.value, _with_equation(eq(p, at), and_(value.condition, off_poles))))
                continue
            whole = value.condition
            disjuncts = list(whole.args) if isinstance(whole, Or) else [whole]
            for branch, condition in _pairs(value.value):
                if not _gives_a_value(branch) or branch.has(-oo, Piecewise):
                    blocked.append(condition)
                    continue
                parts: list[Boolean] = [eq(p, at), condition]
                if condition not in disjuncts and attempt(lambda: ask(whole, condition), 1.0, native=True) is not True:
                    # (the condition of the whole value, unless the branch
                    # is one of its cases, or lies in them)
                    parts.append(whole)
                parts.extend(not_(c) for c in blocked)
                rest = and_(*parts[1:], off_poles)
                if rest is not false:
                    found.append((branch, _with_equation(parts[0], rest)))
        return found

    def _meeting_points(self, pairs: Sequence[tuple[Expr, Boolean]],
                        verified: Sequence[tuple[int, ...]],
                        covered: Sequence[tuple[Symbol, Expr]]) -> list[tuple[Expr, Boolean]]:
        """The integral at the rational isolated points of the space at
        which no case of ``pairs`` gives a value and the integral
        converges, each under its equations: the isolated real points
        of one wall and the points where curved walls meet (the bug: ``1/((t**2 + a)*(t**2
        - b*t + 1))`` over ``(-1, 1)`` had no case at ``a = 1, b = 0``,
        the one real point of ``a**2 + a*b**2 - 2*a + 1 = 0`` in its
        region, where the two quadratics are equal), ``_MAX_POINTS`` of
        them, named without a value when none is found."""
        regions = [state.region.signs for state in self.states if state.value is not None]
        # (a point of a wall which is computed on its own is one of its
        # special values; not one of a wall on which the value of the
        # regions holds, which is not computed)
        positions = [self.space.wall_position(wall) for wall in self.space.linear_walls() if wall not in covered]
        known = ConditionalValue(Piecewise(*pairs), or_(*[condition for _, condition in pairs]))
        timeout = settings.timeout
        found: list[tuple[Expr, Boolean]] = []
        computed = 0
        for signs, sample in self.space.points:
            if sample is None or signs in verified or any(i is not None and signs[i] == 0 for i in positions) \
                    or not any(all(u == v or u == 0 for u, v in zip(signs, other)) for other in regions):
                continue
            values = self._values(sample)
            if _covered(known, values) or self._diverges_where(sample) is not False:
                continue
            ends = self._ends(values)
            if ends is None:
                continue
            lower, upper, orientation = ends
            at = and_(*[eq(p, v) for p, v in values.items()])
            value: Optional[Expr] = None
            computed += 1
            if computed <= _MAX_POINTS:
                g = _xr(self.f, values)
                reduced = attempt(lambda: conditional_integral(g, self.x, lower, upper),
                                  None if timeout is None else timeout / 8, native=True)
                if reduced is not None and reduced.condition is true and not is_unevaluated(reduced.value):
                    value = orientation * reduced.value
                    if attempt(lambda: self._holds_at(value, sample) if value is not None else False,
                               None if timeout is None else timeout / 16, native=True) is not True:
                        value = None
            if value is None:
                self.open_cells.append(at)
            else:
                found.append((value, at))
        return found

    def complete(self, generic: Callable[[], Optional[ConditionalValue]]) -> Optional[ConditionalValue]:
        """The cases of the parameters: a value in every region where
        one is found and confirmed, none where the integral diverges or
        the samples of a region disagree, and the values on the walls;
        ``None`` when no region has a value. The values of the methods
        on the whole space (``generic``, run only when a region is left
        without a value) are candidates in every region."""
        if not settings.numerical_checks:
            return None
        self.classify()
        convergent = [state for state in self.states if state.divergent is False]
        if not convergent:
            return None
        for state in convergent:
            if self._spent():
                break
            self._settle(state, self._candidates(state))
        if any(state.value is None for state in convergent):
            before = clock()
            found = generic()
            self._elsewhere += clock() - before
            if settings.timeout is not None and self._left(settings.timeout) < settings.timeout / 4:
                # (a quarter of the limit to check its values in the regions)
                self._elsewhere += (settings.timeout / 4 - self._left(settings.timeout)) * settings.time_scale
            branches = [] if found is None else _with_principal_forms(_value_branches(found.value))
            for state in convergent:
                if state.value is None:
                    self._settle(state, iter(branches + self._known_values(state)))
        # the checks which the time cut short, taken up again from the
        # sample they had reached, the nearest to their end first, with
        # an eighth of the time limit in all beyond the time of the
        # regions (as the cells of one parameter, _ParameterCases._resume)
        timeout = settings.timeout
        if timeout is not None:
            for state in sorted(convergent, key=lambda state: -state.progress()):
                for candidate in list(state.pending):
                    if state.value is not None or (self._allowance(timeout) <= 0 and self._spent()):
                        break
                    if self._overdrawn(timeout, lambda: self.agrees(state, candidate)):
                        state.value = candidate
        self._unify(convergent)
        groups: list[tuple[Expr, list[int]]] = []
        for state in convergent:
            if state.value is None:
                continue
            for value, indices in groups:
                if value == state.value:
                    indices.append(state.index)
                    break
            else:
                groups.append((state.value, [state.index]))
        if not groups:
            return None
        # (the regions in which the integral converges and which are left
        # without a value, named by the caller which gives the cases)
        self.open_cells.extend(self._on_parameters(self.space.condition([state.index])) for state in convergent
                               if state.value is None)
        verified, covered = self._continued()
        pairs = self._walls({self.states[i].region.signs for _, indices in groups for i in indices}, covered)
        for value, indices in groups:
            chosen = {self.states[i].region.signs for i in indices}
            # (the cells of the walls between two regions of this value)
            between = [signs for signs in verified
                       if any(all(u == v or u == 0 for u, v in zip(signs, other)) for other in chosen)]
            pairs.append((value, self._on_parameters(self.space.condition(indices, between))))
        pairs = self._meeting_points(pairs, verified, covered) + pairs
        if len(pairs) == 1:
            return ConditionalValue(pairs[0][0], pairs[0][1])
        return ConditionalValue(Piecewise(*[(value, condition) for value, condition in pairs]),
                                or_(*[condition for _, condition in pairs]))


def _with_equation(equation: Boolean, condition: Boolean) -> Boolean:
    """``equation & condition`` without the conjuncts of the condition
    which are disjunctions with the equation itself (``Eq(a, b) & (Eq(a,
    b) | (b > 0))``, which the canonical form of a union makes)."""
    return and_(equation, *[to_boolean(part) for part in And.make_args(condition)
                            if not (isinstance(part, Or) and equation in part.args)])


def _real_form(value: Expr, values: Mapping[Symbol, Expr]) -> bool:
    """Whether every root and every logarithm of the value is taken at
    a positive number at the sample ``values`` of the parameters."""
    for node in value.atoms(Pow, Log):
        if isinstance(node, Pow):
            if not isinstance(node.exp, Rational) or node.exp.q == 1:
                continue
            inner = node.base
        else:
            inner = as_expr(node.args[0])
        with working_digits(20):
            number = numeric_value(_xr(inner, values), mpmath.mp.prec)
        if number is None or abs(mpmath.im(number)) > mpmath.mpf('1e-12') or mpmath.re(number) <= 0:
            return False
    return True


def _in_moduli(value: Expr) -> Expr:
    """``value`` with ``log(Abs(u))`` for every ``log(u)`` of the
    parameters."""
    return as_expr(value.replace(lambda node: isinstance(node, Log) and bool(node.free_symbols),
                                 lambda node: log(abs_(as_expr(node.args[0])))))


def _with_moduli(value: Expr, values: Mapping[Symbol, Expr]) -> Optional[Expr]:
    """``value`` with ``log(Abs(u))`` for the logarithms of real numbers
    ``u`` whose sign the assumptions do not tell, when one of them is
    negative at the sample ``values`` of the parameters; ``None`` when
    none is. The terms ``I*pi`` of an antiderivative in logarithms
    cancel between the ends where the integral is real, and one form
    holds in several cells (the bug: ``1/(t**2 + a*t + b)`` over ``(0,
    1)`` had ``atan(a/sqrt(4*b - a**2))`` at imaginary numbers where the
    denominator has real zeros). The caller checks the value."""
    rule: dict[Basic, Basic] = {}
    negative = False
    for node in value.atoms(Log):
        u = as_expr(node.args[0])
        if not u.free_symbols or isinstance(u, Abs) or u.is_positive is True:
            continue
        with working_digits(20):
            number = numeric_value(_xr(u, values), mpmath.mp.prec)
        if number is None or abs(mpmath.im(number)) > mpmath.mpf('1e-12') * (1 + abs(number)):
            continue
        negative = negative or mpmath.re(number) < 0
        rule[node] = log(abs_(u))
    if not negative:
        return None
    return as_expr(value._xreplace_evaluated(rule))


def _on_the_wall(h: Expr, x: Symbol, a: Expr, b: Expr, assumptions: list[Boolean]) -> Optional[ConditionalValue]:
    """The integral on a wall of the space of the parameters, under a
    quarter of the time limit of the settings."""
    if settings.timeout is None:
        return conditional_integral(h, x, a, b, assumptions)
    with configure(timeout=settings.timeout / 4):
        return conditional_integral(h, x, a, b, assumptions)


def _parameter_regions(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions,
                       symbolic_ends: bool = False) -> Optional[_ParameterRegions]:
    """The space of the several real parameters of ``Integral(f, (x, a,
    b))`` with the regions which the assumptions (and the flags of the
    symbols) admit; ``None`` when there are not two or three parameters,
    one is not known real, or the space cannot be decomposed
    (:func:`.parameterspace.parameter_space`), within an eighth of the
    time limit. With ``symbolic_ends`` the ends may be polynomials in
    the parameters (which are then one to three)."""
    parameters = _sorted_symbols((f.free_symbols | a.free_symbols | b.free_symbols) - {x})
    symbolic = bool(a.free_symbols or b.free_symbols)
    if not (1 if symbolic else 2) <= len(parameters) <= _MAX_PARAMETERS or not f.has(x) \
            or (symbolic and not symbolic_ends):
        return None
    for p in parameters:
        if p.is_extended_real is not True and ask(element(p, Reals), assumptions) is not True:
            return None
    plain = plain_symbols(parameters)
    forward: dict[Symbol, Expr] = {}
    back: dict[Symbol, Symbol] = {}
    for p in parameters:
        if p in plain:
            forward[p] = plain[p]
            back[plain[p]] = p
    real = [element(plain.get(p, p), Reals) for p in parameters]
    statements = [statement for statement in with_symbol_facts(assumptions, parameters, plain)
                  if statement not in real]
    on_plain = [plain.get(p, p) for p in parameters]
    g = _xr(f, forward) if forward else f
    lower = _xr(a, forward) if forward else a
    upper = _xr(b, forward) if forward else b

    def decomposed(refine: bool) -> Optional[ParameterSpace]:
        try:
            return parameter_space(g, x, lower, upper, on_plain, statements, refine)
        except (BasePolynomialError, ValueError, TypeError, ZeroDivisionError, NotImplementedError):
            return None

    budget = None if settings.timeout is None else settings.timeout / 8
    space = attempt(lambda: decomposed(False), budget, native=True)
    if space is None or len(space.regions) < 2:
        # (one region: the assumptions settle the position of every
        # singularity, and the methods on the whole space hold in it)
        return None
    regions = _ParameterRegions(f, x, a, b, back, space, assumptions)
    if not settings.numerical_checks:
        return regions
    regions.classify()
    if any(state.divergent is None for state in regions.states):
        # the samples of a region disagree: the singularities lie on
        # different sides of the range in its parts, which the signs of
        # the derivatives at the ends separate (1/(t**2 + a*t + b) over
        # (0, oo) with b > 0 and a**2 > 4*b converges for a > 0 only)
        refined = attempt(lambda: decomposed(True), budget, native=True)
        if refined is not None:
            regions = _ParameterRegions(f, x, a, b, back, refined, assumptions)
            regions.classify()
    return regions


# ---------------------------------------------------------------------------
# A cubic under a square root whose one real root is the parameter

def _monotone_cubic(P: Expr, x: Symbol, p: Symbol) -> Optional[tuple[Poly, Rational]]:
    """``(A, B)`` for ``P = A(x) + B*p`` with ``A`` a cubic in ``x`` with
    rational coefficients whose derivative has no real root and ``B`` a
    rational number, not zero: ``P`` has then exactly one real root for
    every real ``p``, a strictly monotone function of ``p``; ``None`` for
    anything else."""
    try:
        both = Poly(P, x, p)
        in_x = Poly(P, x)
    except (BasePolynomialError, ValueError, TypeError):
        return None
    if in_x.degree() != 3 or both.degree(p) != 1:
        return None
    B = expand(P.subs(p, 1) - P.subs(p, 0))
    A = expand(P - B * p)
    if not isinstance(B, Rational) or B == 0 or A.has(p):
        return None
    try:
        cubic = Poly(A, x)
    except (BasePolynomialError, ValueError, TypeError):
        return None
    coefficients = cubic.all_coeffs()
    if len(coefficients) != 4 or not all(isinstance(c, Rational) for c in coefficients):
        return None
    c3, c2, c1 = coefficients[0], coefficients[1], coefficients[2]
    # the discriminant of the derivative 3 c3 x**2 + 2 c2 x + c1
    discriminant = 4 * c2**2 - 12 * c3 * c1
    if not isinstance(discriminant, Rational) or discriminant.p >= 0:
        return None
    return cubic, B


def _by_the_real_root(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions,
                      open_cells: Optional[list[Boolean]] = None,
                      settled: Optional[list[Boolean]] = None) -> Optional[ConditionalValue]:
    """``Integral(f, (x, a, b))`` for an ``f`` with the square root of a
    cubic ``P = A(x) + B*p`` in ``x`` which has one real root for every
    value of the one real parameter ``p`` (``A`` strictly monotone:
    ``x**3 + x + p``), by the change of the parameter to that root ``r``:
    ``p = -A(r)/B`` is a bijection of the real line, ``P = (x - r) Q(x,
    r)`` with a quadratic ``Q`` without real roots, and the integral
    with the parameter ``r`` has its cases on the line of ``r`` (the
    position of ``r`` against the ends), which are intervals of ``p``.
    The value is written with the root as
    :class:`~sympy_extras.polys.cad.indexedroot.IndexedRoot`, which is
    exact and has its numerical value at every number ``p``; an end of
    the range may be that root. (The bug: ``1/sqrt(t**3 + t + a)`` over
    ``(0, oo)`` came back unevaluated: the root is not a rational
    function of ``a``, and the cubic has no factor to order the range
    against.) The cases are checked against the quadrature at samples of
    ``p``; ``None`` when there is no such cubic, the parameter has other
    assumptions than being real, or there is no value. ``open_cells``
    receives the cells of the line of the root in which the integral
    converges and no value was found, as conditions on ``p``, and ``settled`` the
    conditions of the cases which leave out every point at which their
    value is not defined."""
    from sympy_extras.polys.cad.indexedroot import indexed_root
    parameters = (f.free_symbols | a.free_symbols | b.free_symbols) - {x}
    if len(parameters) != 1 or not settings.numerical_checks:
        return None
    (p,) = parameters
    if p.is_extended_real is not True and ask(element(p, Reals), assumptions) is not True:
        return None
    plain = plain_symbols([p])
    q = plain.get(p, p)
    if [statement for statement in with_symbol_facts(assumptions, [p], plain) if statement != element(q, Reals)]:
        return None
    radicands = {node.base for node in f.atoms(Pow)
                 if isinstance(node, Pow) and isinstance(node.exp, Rational) and node.exp.q == 2
                 and node.base.has(x)}
    if len(radicands) != 1:
        return None
    (P,) = radicands
    found = _monotone_cubic(P, x, p)
    if found is None:
        return None
    cubic, B = found
    root = indexed_root(P, x, 0)
    r = _fresh('r', real=True)
    A_r = cubic.as_expr().subs(x, r)
    try:
        quotient, remainder = Poly(cubic.as_expr() - A_r, x).div(Poly(x - r, x))
    except (BasePolynomialError, ValueError, TypeError, ZeroDivisionError):
        return None
    if not remainder.is_zero:
        return None
    factored = (x - r) * quotient.as_expr()
    rule: dict[Basic, Basic] = {P: factored}
    g = as_expr(f.xreplace(rule))
    ends: list[Expr] = []
    for end in (a, b):
        if end == root:
            ends.append(r)
        elif end.has(p):
            return None
        else:
            ends.append(end)
    if g.has(p):
        g = g.subs(p, -A_r / B)
    inner_open: list[Boolean] = []
    inner_settled: list[Boolean] = []
    inner = conditional_integral(g, x, ends[0], ends[1], open_cells=inner_open, settled=inner_settled)
    if inner is None:
        return None
    # r rel c for a rational c is a relation of p: A is monotone
    lead = cubic.LC()
    if not isinstance(lead, Rational):
        return None
    reverses = (lead.p > 0) == (B.p > 0)
    back: dict[Basic, Basic] = {r: root}

    def on_parameter(condition: Boolean) -> Boolean:
        relations: dict[Basic, Basic] = {}
        for atom in condition.atoms(Relational):
            if not isinstance(atom, Relational) or not atom.has(r):
                continue
            lhs, rhs = atom.lhs, atom.rhs
            mirrored = False
            if rhs == r and lhs.is_number:
                lhs, rhs, mirrored = rhs, lhs, True
            if lhs != r or not (isinstance(rhs, Rational) or (rhs.is_number and rhs.is_real is True)):
                relations[atom] = atom.xreplace(back)
                continue
            bound = expand(-cubic.as_expr().subs(x, rhs) / B)
            # r > c iff A(r) > A(c) (lead > 0) iff -B p > A(c)
            greater = isinstance(atom, (Gt, Ge)) != mirrored
            strict = isinstance(atom, (Gt, Lt))
            if isinstance(atom, Eq):
                relations[atom] = eq(p, bound)
            elif isinstance(atom, Ne):
                relations[atom] = ne(p, bound)
            elif greater != reverses:
                relations[atom] = gt(p, bound) if strict else ge(p, bound)
            else:
                relations[atom] = lt(p, bound) if strict else le(p, bound)
        return to_boolean(condition.xreplace(relations))

    found_pairs = inner.cases()
    if found_pairs is None:
        found_pairs = [(inner.value, inner.condition)]
    # a value which holds off isolated points of its case (the one branch
    # of a Piecewise under conditions Ne(r, c)): the points leave the
    # condition of the case, and are bounds of the cases as the others
    pairs: list[tuple[Expr, Boolean]] = []
    for value, condition in found_pairs:
        if isinstance(value, Piecewise) and len(value.args) == 1:
            branch = value.args[0]
            if isinstance(branch, ExprCondPair) and all(isinstance(part, Ne) for part in And.make_args(branch.cond)):
                value, condition = branch.expr, and_(condition, branch.cond)
        pairs.append((value, condition))
    cases: list[tuple[Expr, Boolean]] = []
    for value, condition in pairs:
        if value.has(Integral):
            continue
        cases.append((as_expr(value.xreplace(back)), on_parameter(condition)))
    if not cases:
        return None
    # the cases at values of p at which the root is a rational number:
    # on both sides of every bound of the cases on the line of r
    bounds = sorted({atom.rhs if atom.lhs == r else atom.lhs
                     for _, condition in pairs for atom in condition.atoms(Relational)
                     if isinstance(atom, Relational) and isinstance(atom.rhs if atom.lhs == r else atom.lhs, Rational)},
                    key=_rational_key)
    marks: list[Rational] = [bound for bound in bounds if isinstance(bound, Rational)]
    samples: list[Rational] = []
    if not marks:
        samples = [Rational(-5, 3), Rational(-1, 4), Rational(2, 5), Rational(7, 3)]
    else:
        samples.append(Rational(marks[0].p - 2 * marks[0].q, marks[0].q))
        samples.append(Rational(3 * marks[0].p - marks[0].q, 3 * marks[0].q))
        for low, high in zip(marks[:-1], marks[1:]):
            samples.append(Rational(low.p * high.q + high.p * low.q, 2 * low.q * high.q))
        samples.append(Rational(3 * marks[-1].p + marks[-1].q, 3 * marks[-1].q))
        samples.append(Rational(marks[-1].p + 2 * marks[-1].q, marks[-1].q))
        # and the bounds themselves, for the cases which hold at one of
        # them alone (the bug: with a case Eq(r, 0) among those on the
        # line of the root, which no sample between the bounds confirms,
        # t/sqrt(t**3 + t + a) over (0, 1) had no value at all)
        samples.extend(marks)
    # (and the isolated points which are not rational: the bug: the case
    # at r = -1 - sqrt(10)/2 of t/sqrt(t**3 + t + a) over (0, 2) was not
    # confirmed by any sample, and the integral had no value at all)
    points: list[Expr] = list(samples)
    for _, condition in pairs:
        if isinstance(condition, Eq) and condition.lhs == r and condition.rhs.is_number \
                and not isinstance(condition.rhs, Rational) and condition.rhs.is_real is True:
            points.append(condition.rhs)
    confirmed = [0] * len(cases)
    for sample in points:
        at_p = expand(-cubic.as_expr().subs(x, sample) / B)
        values: dict[Symbol, Expr] = {p: at_p}
        lower, upper = _xr(a, values), _xr(b, values)
        if lower.free_symbols or upper.free_symbols or lower.has(IndexedRoot) or upper.has(IndexedRoot):
            return None
        which = [i for i, (_, condition) in enumerate(cases) if _xr_boolean(condition, values) is true]
        # (once for each case: the cells on the line of the root were
        # checked at their samples, and what is checked here is the way
        # back to the parameter)
        if not which or confirmed[which[0]]:
            continue
        expected = _quadrature(_xr(f, values), x, lower, upper, [sample], True)
        if expected is None:
            continue
        if _agrees(cases[which[0]][0], expected, values) is not True:
            return None
        confirmed[which[0]] += 1
    if not all(confirmed):
        return None
    # the values of p at the bounds of the cases at which none of them
    # holds: the integral at that number, a case of its own when it has
    # a value which the quadrature confirms (the bug: t/sqrt(t**3 + t +
    # a) over (0, 1) had no value at a = 0 and at a = -2, where the root
    # of the cubic is an end of the range)
    for mark in marks:
        at_p = as_expr(-cubic.as_expr().subs(x, mark) / B)
        values = {p: at_p}
        if any(_xr_boolean(condition, values) is true for _, condition in cases):
            continue
        lower, upper = _xr(a, values), _xr(b, values)
        if lower.free_symbols or upper.free_symbols or lower.has(IndexedRoot) or upper.has(IndexedRoot):
            continue
        g_at = _xr(f, values)
        isolated = conditional_integral(g_at, x, lower, upper)
        if isolated is None or isolated.condition is not true or isolated.value.has(Integral):
            continue
        expected = _quadrature(g_at, x, lower, upper, [mark], True)
        if expected is None or _agrees(isolated.value, expected, {}) is not True:
            continue
        cases.append((isolated.value, eq(p, at_p)))
    if open_cells is not None:
        open_cells.extend(on_parameter(condition) for condition in inner_open)
    if settled is not None:
        settled.extend(on_parameter(condition) for condition in inner_settled)
    if len(cases) == 1:
        return ConditionalValue(cases[0][0], cases[0][1])
    return ConditionalValue(Piecewise(*cases), or_(*[condition for _, condition in cases]))


def _off_isolated_points(value: Expr) -> bool:
    """Whether ``value`` is the one branch of a ``Piecewise`` under
    conditions ``Ne(parameter, point)``: a value which holds off isolated
    points of the cell it was found in."""
    if not isinstance(value, Piecewise) or len(value.args) != 1:
        return False
    branch = value.args[0]
    return isinstance(branch, ExprCondPair) and all(isinstance(part, Ne) for part in And.make_args(branch.cond))


def _rational_key(e: Expr) -> Fraction:
    return Fraction(e.p, e.q) if isinstance(e, Rational) else Fraction(0)


# ---------------------------------------------------------------------------
# Poles which are removable on a curve of the space of the parameters

def _cases_before(first: Optional[ConditionalValue], second: Optional[ConditionalValue]) -> Optional[ConditionalValue]:
    """The cases of ``first``, then those of ``second`` where the first
    claim nothing; the first alone when it has no condition."""
    if first is None or second is None:
        return second if first is None else first
    if first.condition is true:
        return first
    pairs = _claimed_cases(first)
    for value, condition in _claimed_cases(second):
        # (a case of the second which a case of the first with its value
        # contains says nothing new)
        if not any(value == earlier and attempt(lambda: satisfiable(and_(condition, not_(holds))), 2.0,
                                                 native=True) is False
                   for earlier, holds in pairs):
            pairs.append((value, condition))
    return ConditionalValue(Piecewise(*[(value, condition) for value, condition in pairs]),
                            or_(*[condition for _, condition in pairs]))


def _claimed_cases(found: Optional[ConditionalValue]) -> list[tuple[Expr, Boolean]]:
    """The cases of a value, each with its condition."""
    if found is None:
        return []
    cases = found.cases()
    return [(found.value, found.condition)] if cases is None else cases


def _covered(found: Optional[ConditionalValue], values: Mapping[Symbol, Expr]) -> bool:
    """Whether a case of the value found claims a value at the point
    ``values`` of the parameters."""
    for value, condition in _claimed_cases(found):
        try:
            holds = _xr_boolean(condition, values)
            at = _xr(value, values) if holds is true else nan
        except (ZeroDivisionError, ValueError, TypeError, RecursionError):
            continue
        if holds is true and not at.has(Integral, nan, zoo, oo, -oo):
            return True
    return False


def _continuation_candidates(found: Optional[ConditionalValue]) -> list[Expr]:
    """The cases of the value found as candidates for the integral where
    a pole is removable: as they are (on the principal sheet,
    :func:`_with_principal_forms`), and in the forms of positive
    parameters, the powers of products and the logarithms of products
    and powers expanded (``log(1/b)/sqrt(1/b)`` as ``-log(b)*sqrt(b)``),
    which continue differently to the other values of the parameters
    (the quadrature of each cell decides)."""
    candidates = _with_principal_forms([value for value, _ in _claimed_cases(found)
                                        if _gives_a_value(value) and not value.has(Piecewise)])
    for value in list(candidates):
        try:
            forced = powdenest(expand_log(expand_power_base(value, force=True), force=True), force=True)
        except (ValueError, TypeError, NotImplementedError, ZeroDivisionError, RecursionError):
            continue
        if forced not in candidates and not forced.has(nan, zoo):
            candidates.append(forced)
    return candidates


def _integral_at_point(f: Expr, x: Symbol, a: Expr, b: Expr, p: Symbol, v: Expr,
                       candidates: Sequence[Expr], whole: bool = False) -> Optional[Expr]:
    """The value of ``Integral(f, (x, a, b))`` at the value ``v`` of its
    one parameter ``p``, when the integral converges there: a candidate
    which is defined at the point, or the integral without the
    parameter by the methods (under a quarter of the time limit, or the
    ``whole`` of it), in agreement with the quadrature between the
    singular points; ``None`` when it diverges, or has no value which
    the quadrature confirms."""
    g = _xr(f, {p: v})
    if g.has(nan, zoo, oo, -oo) or g.free_symbols - {x}:
        return None
    points = _singular_points(g, x, a, b)
    located = None if points is None else _points_in_range(points, a, b)
    if located is None:
        return None
    for r in located[0]:
        if (r != b and _grows_like_a_pole(g, x, r, '+', True)) or (r != a and _grows_like_a_pole(g, x, r, '-', True)):
            return None
    for end, direction in ((a, -1), (b, 1)):
        if end in (oo, -oo) and _decays_slowly(g, x, direction):
            return None
    expected = _quadrature(g, x, a, b, located[1], bool(located[0]))
    if expected is None:
        return None
    nothing: dict[Symbol, Expr] = {}

    def confirmed(value: Expr) -> bool:
        if value.free_symbols or value.has(Integral, Piecewise, nan, zoo, oo, -oo):
            return False
        try:
            return _agrees(value, expected, nothing) is True
        except (TypeError, ValueError, ZeroDivisionError, OverflowError, RecursionError):
            return False

    for candidate in candidates:
        try:
            at = _xr(candidate, {p: v})
        except (ZeroDivisionError, ValueError, TypeError, RecursionError):
            continue
        if confirmed(at):
            return at
    direct = conditional_integral(g, x, a, b, []) if whole else _on_the_wall(g, x, a, b, [])
    if direct is not None and direct.condition is true and confirmed(direct.value):
        return direct.value
    return None


def _removable_points(found: Optional[ConditionalValue], f: Expr, x: Symbol, a: Expr, b: Expr, p: Symbol,
                      loci: Sequence[Expr], assumptions: Assumptions, pairs: list[tuple[Expr, Boolean]]) -> None:
    """The cases of the isolated values of the one parameter at which a
    logarithm vanishes at a pole (the real roots of the ``loci``),
    appended to ``pairs``: the values at which the integral has no
    value yet and converges."""
    candidates = _continuation_candidates(found)
    seen: list[Expr] = []
    for locus in loci:
        try:
            roots = real_roots(locus, p)
        except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
            continue
        for v in roots:
            if v in seen:
                continue
            seen.append(v)
            if _covered(found, {p: v}) or ask(eq(p, v), assumptions) is False:
                continue
            value = _integral_at_point(f, x, a, b, p, v, candidates, True)
            if value is not None:
                pairs.append((value, eq(p, v)))


def _removable_walls(found: Optional[ConditionalValue], f: Expr, x: Symbol, a: Expr, b: Expr,
                     parameters: Sequence[Symbol], loci: Sequence[Expr], assumptions: Assumptions,
                     pairs: list[tuple[Expr, Boolean]]) -> None:
    """The cases of the curves ``p = g(r)`` of the plane of two
    parameters on which a logarithm vanishes at a pole (the ``loci``
    which are linear in a parameter with a rational coefficient),
    appended to ``pairs``: the integral on the curve has the one
    parameter ``r``, and in each cell of its line in which it converges
    and the value found claims nothing, the cases of the value found are
    the candidates (the analytic continuations of the integral from the
    regions in which it converges: where the residue of the pole
    vanishes, the continuations round it agree), each compared with the
    quadrature at the samples of the cell; the cuts of the line by the
    values of their neighbours, or the integral at the cut."""
    candidates = _continuation_candidates(found)
    for locus in loci:
        wall: Optional[tuple[Symbol, Expr]] = None
        for p in parameters:
            if not locus.has(p):
                continue
            poly = Poly(locus, p)
            if poly.degree() == 1 and isinstance(poly.nth(1), Rational):
                wall = (p, -poly.nth(0) / poly.nth(1))
                break
        if wall is None:
            continue
        p, g = wall
        rest = [r for r in parameters if r != p]
        if len(rest) != 1:
            continue
        r = rest[0]
        rule: dict[Symbol, Expr] = {p: g}
        try:
            h = _xr(f, rule)
            under: list[Boolean] = [_xr_boolean(statement, rule) for statement in _items(assumptions)]
        except (ZeroDivisionError, ValueError, TypeError):
            continue
        if h.has(nan, zoo, oo, -oo) or any(statement is false for statement in under):
            continue
        line = _parameter_cases(h, x, a, b, [statement for statement in under if statement is not true])
        if line is None:
            continue
        line.classify()
        on_wall = [_xr(candidate, rule) for candidate in candidates]
        open_states: list[_CellState] = []
        claimed: list[_CellState] = []
        for state in line.states:
            if state.divergent is not False:
                continue
            at = state.points()
            if at and all(_covered(found, {p: _xr(g, {r: v}), r: v}) for v in at):
                if state.cell.point is None:
                    continue
                # (a cut with a case of its own: the value of its
                # neighbours on the curve, when it holds there, joins
                # their cells)
                claimed.append(state)
            open_states.append(state)
        # the candidate which holds in the most cells first: one case for
        # the cells of one value
        intervals = [state for state in open_states if state.cell.point is None]
        holds: list[list[_CellState]] = [[state for state in intervals if line.agrees(state, candidate)]
                                         for candidate in on_wall]
        for i in sorted(range(len(on_wall)), key=lambda i: -len(holds[i])):
            for state in holds[i]:
                if state.value is None:
                    state.value = on_wall[i]
        for state in open_states:
            cut = state.cell.point
            if cut is None:
                continue
            line._grant(16)
            defined = [value for value in line._known_values(state) + on_wall if line._defined_at(value, cut)]
            if line._settle(state, iter(defined)) or line._spent() or state in claimed:
                continue
            if line._settle(state, line._cut_candidates(state, cut)) or line._spent():
                continue
            value = _integral_at_point(h, x, a, b, r, cut, [])
            if value is not None:
                state.value = value
        groups: list[tuple[Expr, list[int]]] = []
        for state in open_states:
            if state.value is None:
                continue
            for value, indices in groups:
                if value == state.value:
                    indices.append(state.index)
                    break
            else:
                groups.append((state.value, [state.index]))
        for value, indices in groups:
            # (the case of the value found which continues onto the curve
            # is written as it is, in both parameters)
            written = value
            for candidate, restricted in zip(candidates, on_wall):
                if restricted == value:
                    written = candidate
                    break
            pairs.append((written, and_(eq(p, g), line._condition(indices))))


def _with_removable_singularities(found: Optional[ConditionalValue], f: Expr, x: Symbol, a: Expr, b: Expr,
                                  assumptions: Assumptions) -> Optional[ConditionalValue]:
    """The value found for ``Integral(f, (x, a, b))`` with the cases in
    which a pole of the integrand ``log(P)**k * ...`` is removable, the
    logarithm vanishing at it, on a curve of the plane of two real
    parameters or at isolated values of one
    (:func:`.parameterline.removable_polynomials`): the integral
    diverges in the region round the curve, where the pole lies in the
    range, and converges on it (the bug: ``log(t**2 + a)/(t**2 + b)``
    over ``(0, oo)`` had the cases of ``b > 0`` alone; for ``b < 0`` it
    converges on the line ``a = b + 1``, where ``log(t**2 + a)`` is zero
    at the pole ``sqrt(-b)``). The cases come first, under a quarter of
    the time limit; each value agrees with the quadrature at the samples
    of its cell, and the value at an isolated value of one parameter,
    the integral without the parameter, with the quadrature there."""
    if not settings.numerical_checks or not f.has(Log) or a.free_symbols or b.free_symbols \
            or not all(end in (oo, -oo) or isinstance(end, Rational) for end in (a, b)):
        return found
    parameters = _sorted_symbols(f.free_symbols - {x})
    if not 1 <= len(parameters) <= 2:
        return found
    loci = removable_polynomials(f, x)
    if not loci:
        return found
    for p in parameters:
        if p.is_extended_real is not True and ask(element(p, Reals), assumptions) is not True:
            return found
    pairs: list[tuple[Expr, Boolean]] = []
    budget = None if settings.timeout is None else settings.timeout / 4
    if len(parameters) == 1:
        # (the integral at a point has no parameter, and the methods take
        # their time on it: half of the limit)
        attempt(lambda: _removable_points(found, f, x, a, b, parameters[0], loci, assumptions, pairs),
                None if budget is None else 2 * budget, native=True)
    else:
        attempt(lambda: _removable_walls(found, f, x, a, b, parameters, loci, assumptions, pairs), budget,
                native=True)
    if not pairs:
        return found
    first = len(pairs)
    for value, condition in _claimed_cases(found):
        # (a case at a point of a curve which has its case now is left out)
        point = condition_point(condition)
        if point and set(point) == set(parameters) \
                and any(_xr_boolean(earlier, point) is true for _, earlier in pairs[:first]):
            continue
        pairs.append((value, condition))
    return ConditionalValue(Piecewise(*[(value, condition) for value, condition in pairs]),
                            or_(*[condition for _, condition in pairs]))


def _vanishing_values(f: Expr, x: Symbol) -> list[tuple[Symbol, Expr]]:
    """The values ``v`` of a parameter ``p`` at which a factor of ``f``
    without ``x`` is zero and the rest, in which ``p`` occurs too, is
    defined for every value of the other parameters, so that ``f`` is 0
    for almost every ``x``: ``(b, 0)`` for ``b/((x**2 - a**2)*(x**2 -
    b))``. (A parameter which is a factor and nothing else gives no
    value: the integral is its multiple.)"""
    parts: list[tuple[Expr, Expr]] = []
    try:
        if f.is_rational_function(x) and f.is_rational_function(*f.free_symbols):
            numerator, denominator = cancel(f).as_numer_denom()
            content: Expr = S.One
            rest: Expr = S.One / denominator
            for factor_, m in factor_list(numerator)[1]:
                if factor_.has(x):
                    rest = rest * factor_**m
                else:
                    content = content * factor_
            parts.append((content, rest))
        else:
            parts.append(factor_terms(f).as_independent(x, as_Add=False))
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError, ZeroDivisionError):
        return []
    found: list[tuple[Symbol, Expr]] = []
    for content, rest in parts:
        for node in Mul.make_args(content):
            base = node.base if isinstance(node, Pow) and isinstance(node.exp, Rational) and node.exp.p > 0 else node
            for p in _sorted_symbols(base.free_symbols):
                if not rest.has(p) or not base.is_polynomial(p):
                    continue
                coefficients = _coefficients(base, p)
                if coefficients is None or len(coefficients) != 2 or coefficients[1].free_symbols:
                    continue
                v = -coefficients[0] / coefficients[1]
                at = _xr(rest, {p: v})
                if at.has(nan, zoo, oo) or (p, v) in found:
                    continue
                # (a denominator which is not zero for any value of the other parameters)
                bases = [inner.base for inner in at.atoms(Pow) if isinstance(inner, Pow)
                         and not (isinstance(inner.exp, Integer) and inner.exp.p > 0) and inner.base.free_symbols]
                bases += [as_expr(inner.args[0]) for inner in at.atoms(Log) if inner.free_symbols]
                if all(_never_identically_zero(u, x) for u in bases):
                    found.append((p, v))
    return found


def _never_identically_zero(u: Expr, x: Symbol) -> bool:
    """Whether a polynomial in ``x``, or each factor of a product of
    them, has a coefficient which is a number other than 0."""
    for factor_ in Mul.make_args(u):
        base = factor_.base if isinstance(factor_, Pow) and isinstance(factor_.exp, Integer) and factor_.exp.p > 0 \
            else factor_
        coefficients = _coefficients(base, x)
        if coefficients is None or not any(c.is_number is True and c != 0 for c in coefficients):
            return False
    return True


def _with_zero_integrand(found: Optional[ConditionalValue], f: Expr, x: Symbol, a: Expr, b: Expr,
                         assumptions: Assumptions) -> Optional[ConditionalValue]:
    """The value found with the case 0 where a factor of the integrand
    in the real parameters vanishes and the integrand is identically 0
    (:func:`_vanishing_values`), first, when the cases found do not cover
    it (the bug: ``b/((t**2 - a**2)*(t**2 - b))`` over ``(0, oo)``, which
    diverges for almost all parameters, came back unevaluated, with
    nothing on ``b = 0``)."""
    parameters = _sorted_symbols((f.free_symbols | a.free_symbols | b.free_symbols) - {x})
    if not parameters or (found is not None and found.condition is true) or f.has(DiracDelta):
        return found
    values = [(p, v) for p, v in _vanishing_values(f, x) if p.is_integer is not True]
    if not values:
        return found
    if any(p.is_extended_real is not True and ask(element(p, Reals), assumptions) is not True for p in parameters):
        return found
    pairs: list[tuple[Expr, Boolean]] = []
    for p, v in values:
        point = eq(p, v)
        if point is false or attempt(lambda: ask(point, assumptions), 2.0, native=True) is False:
            continue
        if found is not None:
            # (covered when the conditions hold for every value of the other parameters)
            covering = _xr_boolean(or_(*[condition for value, condition in _claimed_cases(found)
                                         if _gives_a_value(value)]), {p: v})
            if covering is true or (covering is not false
                                    and attempt(lambda: satisfiable(not_(covering)), 2.0, native=True) is False):
                continue
        pairs.append((S.Zero, point))
    if not pairs:
        return found
    condition = or_(*[point for _, point in pairs])
    if found is None:
        return ConditionalValue(S.Zero, condition)
    cases = [(S.Zero, condition)] + _claimed_cases(found)
    return ConditionalValue(Piecewise(*cases), or_(*[holds for _, holds in cases]))


def _usable_antiderivative(F: Optional[Expr], g: Expr) -> Optional[Expr]:
    """``F`` when it is an antiderivative in closed form, without cases
    of its own."""
    if F is None or F.has(Integral) or (F.has(Piecewise) and not g.has(Piecewise)):
        return None
    return F


def _between(F: Expr, x: Symbol, bounds: Sequence[tuple[Expr, int]], assumptions: Assumptions,
             sample: Optional[Mapping[Symbol, Expr]] = None) -> Optional[Expr]:
    """The sum of the differences of the one-sided limits of ``F`` over
    the pieces between the ``bounds`` (each with its sign, for a point
    which is not a number); ``None`` when a limit is infinite or not
    found."""
    total: Expr = S.Zero
    for (lower, below), (upper, above) in zip(bounds[:-1], bounds[1:]):
        right = _limit_at(F, x, upper, above, '-', assumptions, sample)
        left = _limit_at(F, x, lower, below, '+', assumptions, sample)
        if right is None or left is None or right.has(oo, -oo) or left.has(oo, -oo):
            return None
        total = total + (right - left)
    return None if total.has(nan, zoo, oo, -oo) else total


def _limit_at(F: Expr, x: Symbol, point: Expr, sign_: int, direction: str, assumptions: Assumptions,
              sample: Optional[Mapping[Symbol, Expr]] = None) -> Optional[Expr]:
    """The one-sided limit of ``F`` at ``point``
    (:func:`.antiderivative.one_sided_limit`); at a symbolic point of
    the sign ``sign_`` where that gives nothing, the limit along ``x =
    point*(1 + h)``, a number being the point of the expansion then
    (``t*log(t**2 - a) - sqrt(a)*log(t - sqrt(a))`` at ``sqrt(a)``, whose
    logarithms cancel, has no limit at the symbolic point)."""
    from sympy_extras.assumptions.limits import limit as limit_under

    from .antiderivative import one_sided_limit
    if point not in (oo, -oo) and point.is_number:
        # the value at a number where it is finite: the limit under the
        # assumptions of a cell takes the solvers a second at each end,
        # and a value on the wrong side of a cut which ends there gives
        # a candidate which the quadrature refuses
        try:
            at = _subs(F, x, point)
        except (ZeroDivisionError, ValueError, TypeError):
            at = nan
        if not at.has(nan, zoo, oo, -oo):
            return at
    if sample is not None and sign_ == 0 and point.free_symbols and point not in (oo, -oo):
        # an end of the range with parameters: the value there, when it
        # has a finite number at the sample of the region (the candidate
        # is compared with the quadrature at every sample)
        try:
            at = _subs(F, x, point)
            with working_digits(20):
                number = None if at.has(nan, zoo, oo, -oo) else numeric_value(_xr(at, sample), mpmath.mp.prec)
        except (ZeroDivisionError, ValueError, TypeError, OverflowError):
            number = None
        if number is not None and mpmath.isfinite(number):
            return at
    if point.free_symbols and _radicand_vanishes(F, x, point):
        # a zero of a radicand inside the range, where the square root is
        # continuous: the value there, a candidate as the one above (the
        # bug: the limit at a of the antiderivative of 1/(sqrt(t*(t -
        # a))*(t + 1)**3) was not found in the time of a step, three times
        # over, and the integral over (0, oo) came back unevaluated)
        try:
            at = _subs(F, x, point)
        except (ZeroDivisionError, ValueError, TypeError):
            at = nan
        if not at.has(nan, zoo, oo, -oo):
            return at
    if point == oo or point == -oo:
        # a sum of logarithms and arctangents with rational coefficients,
        # as the antiderivative of a rational function or of log(P)*R: the
        # coefficients of log(x) cancel and the constants are left, with
        # the parameters as they are (the limit under the assumptions of a
        # cell did not find them: log(a*t**2 + 1)/(t + 1)**2 over (0, oo)
        # had no value for a > 0); the signs it depends on are read at
        # the sample of the cell
        from .logarithmic import limit_at_infinity
        # (at -oo in -x: the bug: 1/((t**2 - a*t + 1)*(t**2 - b*t + 1))
        # over the whole line had no value)
        structural = limit_at_infinity(F if point == oo else _subs(F, x, -x), x, sample)
        if structural is not None and not structural.has(nan, zoo, oo, -oo):
            return structural
    if (sample is not None or F.has(PolyLog)) and point not in (oo, -oo):
        # logarithms which cancel at a zero of their polynomials: at a
        # singular point inside the range (sqrt(a) for log(t**2 - a)*R);
        # and the antiderivatives in polylogarithms, at a point where an
        # argument reaches the branch point 1 or a logarithm beside a
        # vanishing factor its zero (the bug: the limits of log(s +
        # 2)*log(t + 1) - polylog(2, (s + 1)*(t + 1)/(s + 2)) at t = 1/(s
        # + 1) were not found in the time of a step, four times over,
        # the cell a < -1 of log(a*t + 1)/(t + 1) over (0, 1) took the
        # time of all the cells, and the integral came back unevaluated)
        from .logarithmic import limit_at_point
        structural = limit_at_point(F, x, point, direction, sample)
        if structural is not None and not structural.has(nan, zoo, oo, -oo):
            return structural
    value = one_sided_limit(F, x, point, direction, assumptions)
    if value is not None or point.is_number or sign_ == 0:
        return value
    h = _fresh('h', positive=True)
    step = h if (direction == '+') == (sign_ > 0) else -h
    shifted = _subs(F, x, point * (1 + step))
    try:
        found = attempt(lambda: limit_under(shifted, h, 0, '+', assumptions), settings.timeout, native=True)
    except (ValueError, TypeError, NotImplementedError, PoleError):
        return None
    if found is None or found.has(Limit, nan, zoo, oo, -oo, h, Piecewise):
        return None
    return found


def _radicand_vanishes(F: Expr, x: Symbol, point: Expr) -> bool:
    """Whether a polynomial in ``x`` under a positive half-integer power
    in ``F`` is zero at ``point``."""
    for node in F.atoms(Pow):
        if isinstance(node, Pow) and isinstance(node.exp, Rational) and node.exp.q == 2 and node.exp.p > 0 \
                and node.base.has(x) and node.base.is_polynomial(x) is True and expand(node.base.subs(x, point)) == 0:
            return True
    return False


def _decays_slowly(g: Expr, x: Symbol, direction: int) -> bool:
    """Whether ``|g(x)| * |x|`` does not shrink as ``x`` grows in the
    ``direction`` (``g`` free of parameters, algebraic, logarithmic or
    exponential at infinity): ``g`` decays no faster than ``1/x``, and is
    not integrable there."""
    sizes: list[mpmath.mpf] = []
    for k in (3, 5, 7):
        try:
            with working_digits(30):
                value = numeric_value(_subs(g, x, Integer(direction * 10**k)), mpmath.mp.prec)
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            return False
        if value is None or not mpmath.isfinite(value):
            return False
        # (not a float: an exponential is beyond them)
        sizes.append(abs(value) * 10**k)
    return bool(sizes[0] > 0 and sizes[1] >= 0.9 * sizes[0] and sizes[2] >= 0.9 * sizes[1])


def _value_branches(value: Expr) -> list[Expr]:
    """The values of the branches of a value with cases (the value itself
    without them), those which claim something."""
    if not value.has(Piecewise):
        return [value] if _gives_a_value(value) else []
    folded = piecewise_fold(value)
    if not isinstance(folded, Piecewise):
        return []
    found: list[Expr] = []
    for branch, _ in _pairs(folded):
        if _gives_a_value(branch) and not branch.has(Piecewise) and branch not in found:
            found.append(branch)
    return found


def _assumption_items(assumptions: Assumptions) -> list[Boolean]:
    """The assumptions as a list of statements."""
    return _items(assumptions)


def _with_equalities(f: Expr, a: Expr, b: Expr, x: Symbol, assumptions: Assumptions) -> tuple[Expr, Expr, Expr]:
    """The integrand and bounds with the equalities among the assumptions
    (``Eq(n, m)``, a symbol equal to an expression) substituted: a
    formula valid for generic parameters may fail on the equality (the
    bug: ``sin(m x) sin(n x)`` over a period came out as ``-pi m/(2 n)``
    under ``Eq(n, m)``, from the generic antiderivative ``sin((m - n) x)
    /(m - n)``; the value is ``pi``)."""
    replacement: dict[Symbol, Expr] = {}
    for item in _assumption_items(assumptions):
        atoms: list[Basic] = [item] if isinstance(item, Eq) else list(item.atoms(Eq)) if isinstance(item, And) else []
        for atom in atoms:
            if not isinstance(atom, Eq):
                continue
            lhs, rhs = atom.lhs, atom.rhs
            if isinstance(lhs, Symbol) and lhs != x and not rhs.has(lhs, x):
                replacement[lhs] = rhs
            elif isinstance(rhs, Symbol) and rhs != x and not lhs.has(rhs, x):
                replacement[rhs] = lhs
    if not replacement:
        return f, a, b
    return _xr(f, replacement), _xr(a, replacement), _xr(b, replacement)


def _nested_complex_powers(f: Expr) -> bool:
    """Whether ``f`` has a power of a power with a non-real exponent,
    ``(x**(I/2))**I``: the exponents of a positive base combine
    (``x**(-1/2)``), which the principal branches do not allow when the
    inner argument leaves ``(-pi, pi]``, so the methods which substitute
    a positive variable are not used (the bug: the integral of
    ``(z**(I/2))**I`` over ``(0, 1)`` came out as 2, the value of
    ``z**(-1/2)``; Mathematica's NIntegrate disagrees)."""
    for node in f.atoms(Pow):
        if not isinstance(node, Pow):
            continue
        base, exponent = node.base, node.exp
        if exponent.is_extended_real is False and isinstance(base, Pow) and base.exp.is_extended_real is False:
            return True
        if exponent.is_integer is not True and _wrapping(base):
            return True
    return any(_wrapping(as_expr(node.args[0])) for node in f.atoms(Log))


def _wrapped_exponent(base: Expr) -> Expr:
    """The ``w`` of a wrapping base (:func:`_wrapping`) written as
    ``exp(w)``: the argument of an exponential, ``c*log(z)`` for
    ``z**c``."""
    if isinstance(base, Exp):
        return as_expr(base.args[0])
    assert isinstance(base, Pow)
    return base.exp * log(base.base)


def _unwrapped(f: Expr, x: Symbol, sample: Expr) -> Optional[Expr]:
    """``f`` with each logarithm ``log(exp(w))`` and each power
    ``exp(w)**d`` of a wrapping base (:func:`_wrapping`) written as
    ``w + 2*pi*I*k`` and ``exp(d*(w + 2*pi*I*k))``, the integer ``k`` read
    numerically at ``x = sample``: the form of ``f`` on a piece of the
    real line between two crossings of the cut, where ``k`` is constant
    (``None`` when a ``k`` cannot be read)."""
    rule: dict[Basic, Basic] = {}
    for node in preorder_traversal(f):
        if isinstance(node, Pow) and node.exp.is_integer is not True and _wrapping(node.base):
            base = node.base
        elif isinstance(node, Log) and _wrapping(as_expr(node.args[0])):
            base = as_expr(node.args[0])
        else:
            continue
        w = _wrapped_exponent(base)
        jump = reliable_value(log(base) - w, 30, {x: sample})
        number = None if jump is None else numeric_value(jump, 30)
        if number is None:
            return None
        turns = complex(number).imag / (2 * math.pi)
        k = round(turns)
        if abs(turns - k) > 1e-8 or abs(complex(number).real) > 1e-8:
            return None
        branch = w + 2 * pi * I * k
        rule[node] = branch if isinstance(node, Log) else exp(node.exp * branch)
    if not rule:
        return None
    return as_expr(f.xreplace(rule))


def _branchwise(integrator: _Integrator, f: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[ConditionalValue]:
    """The integral of an integrand with powers or logarithms of wrapping
    bases (:func:`_wrapping`), which jump where the base crosses the cut
    of the principal branch: over a finite range with numerical ends,
    piece by piece between the crossings, each piece in the form
    :func:`_unwrapped` gives it there (``log(exp(I*x))**2`` over ``(0,
    4*pi)``); over ``(0, 1)`` and ``(1, oo)``, where ``x = exp(-t)`` and
    ``x = exp(t)`` make the integrand a periodic function of ``t`` times
    an exponential ``exp(c*t)``, by the sum of the geometric series of the
    periods, ``Integral(h*exp(c*t), (t, 0, T))/(1 - exp(c*T))`` (the
    integrals of ``(z**(I/2))**I`` and ``log(z**I)**2`` over ``(0, 1)``,
    left unevaluated, whose integrands jump at every ``exp(-2*pi*k)``)."""
    if f.free_symbols - {x}:
        return None
    jumps: Optional[list[Expr]] = None
    if a.is_number and b.is_number and a.is_finite is True and b.is_finite is True:
        from .antiderivative import discontinuities
        lower, upper = (a, b) if integrator.ask(a < b) is True else (b, a)
        if integrator.ask(a < b) is not True and integrator.ask(b < a) is not True:
            return None
        # (None for infinitely many crossings, those of (z**(I/2))**I at
        # exp(-2*pi*k) in (0, 1))
        jumps = attempt(lambda: discontinuities(f, x, lower, upper, integrator.assumptions), settings.timeout,
                        native=True)
    if jumps is not None:
        ends = [lower, *jumps, upper]
        total: Expr = S.Zero
        for p, q in zip(ends[:-1], ends[1:]):
            piece = _unwrapped(f, x, (p + q) / 2)
            if piece is None:
                return None
            found = integrator.integrate(piece, x, p, q, 1)
            if found is None or found.condition is not true or found.value.has(oo, -oo, zoo, nan):
                return None
            total = total + found.value
        if lower != a:
            total = -total
        if settings.numerical_checks and verify_numerically(total, f, x, a, b, integrator.assumptions,
                                                            inside=jumps) is False:
            return None
        return ConditionalValue(total)
    t = _fresh('t', positive=True)
    if a == 0 and b == 1:
        g = _subs(f, x, exp(-t)) * exp(-t)
    elif a == 1 and b == oo:
        g = _subs(f, x, exp(t)) * exp(t)
    else:
        return None
    from sympy_extras.calculus.util import periodicity
    c: Expr = S.Zero
    periodic: list[Expr] = []
    for part in Mul.make_args(g):
        if isinstance(part, Exp) and not _wrapping(part) and part.args[0].is_polynomial(t) is True \
                and Poly(as_expr(part.args[0]), t).degree() <= 1:
            c = c + diff(as_expr(part.args[0]), t)
        else:
            periodic.append(part)
    if c.is_extended_real is not True or integrator.ask(c < 0) is not True:
        return None
    h = mul(*periodic)
    period = attempt(lambda: periodicity(h, t), settings.timeout, native=True)
    if period is None or not isinstance(period, Expr) or not period.is_number or period.is_positive is not True:
        return None
    one_period = _branchwise(integrator, h * exp(c * t), t, S.Zero, period)
    if one_period is None:
        return None
    total = one_period.value / (1 - exp(c * period))
    if settings.numerical_checks and verify_numerically(total, f, x, a, b, integrator.assumptions) is False:
        return None
    return ConditionalValue(total)


def _wrapping(base: Expr) -> bool:
    """Whether ``base``, a base of a power or the argument of a
    logarithm, is an exponential whose argument is not real for real
    variables, or a power with a non-real exponent: its argument may leave
    ``(-pi, pi]``, where the principal branch of the outer function jumps
    (the symbols taken real), so that ``exp(I*x)**I`` is not ``exp(-x)`` (the bug: the integral of
    ``exp(I*x)**I`` over ``(0, 4*pi)`` was ``1 - exp(-4*pi)``)."""
    if isinstance(base, Exp):
        argument = as_expr(base.args[0])
        real = {s: Dummy(s.name, real=True) for s in argument.free_symbols if isinstance(s, Symbol)}
        return bool(real) and as_expr(argument.xreplace(_rule(real))).is_extended_real is not True
    return isinstance(base, Pow) and base.exp.is_extended_real is False and bool(base.base.free_symbols)


def _real_bounds(a: Expr, b: Expr) -> bool:
    """Whether both bounds are real (or infinite), so that the range is a
    real interval; a complex bound means a segment in the complex plane,
    which only SymPy's antiderivatives handle."""
    for bound in (a, b):
        if bound in (oo, -oo):
            continue
        if bound.is_extended_real is False:
            return False
        if bound.is_extended_real is None and not bound.free_symbols:
            return False
    return True


# ---------------------------------------------------------------------------
# Numerical verification

#: a function of one complex variable evaluated by mpmath
_Numeric = Callable[[mpmath.mpc], mpmath.mpc]
#: a condition of a ``Piecewise`` decided at a value of the variable
_Condition = Callable[[mpmath.mpc], bool]


def _constant(value: mpmath.mpc) -> _Numeric:
    return lambda z: value


def _sum(parts: list[_Numeric]) -> _Numeric:
    def evaluate(z: mpmath.mpc) -> mpmath.mpc:
        total = mpmath.mpc(0)
        for part in parts:
            total = total + part(z)
        return total
    return evaluate


def _product(parts: list[_Numeric]) -> _Numeric:
    def evaluate(z: mpmath.mpc) -> mpmath.mpc:
        total = mpmath.mpc(1)
        for part in parts:
            total = total * part(z)
        return total
    return evaluate


def _power(base: _Numeric, exponent: _Numeric) -> _Numeric:
    def evaluate(z: mpmath.mpc) -> mpmath.mpc:
        u, v = base(z), exponent(z)
        if mpmath.im(u) == 0 and mpmath.im(v) == 0:
            # real arguments as lambdify's: mpmath.power of mpf values
            return mpmath.mpc(mpmath.power(mpmath.re(u), mpmath.re(v)))
        return mpmath.mpc(mpmath.power(u, v))
    return evaluate


def _function(node: DefinedFunction, parts: list[_Numeric]) -> _Numeric:
    def evaluate(z: mpmath.mpc) -> mpmath.mpc:
        value = node.numeric([part(z) for part in parts])
        if value is None:
            # no finite value there (log(0), a pole), as mpmath's -inf
            # through lambdify: the quadrature notes the node
            return mpmath.mpc(mpmath.nan)
        return mpmath.mpc(value)
    return evaluate


def _numeric_integral(integrand: Expr, u: Symbol, lower: Expr, upper: Expr, x: Symbol) -> _Numeric:
    """A definite integral in ``u`` inside an integrand of ``x`` (an
    unevaluated ``Integral``, native or SymPy's), at each value of ``x``
    by the quadrature of ``Integral.evalf``
    (:func:`sympy_extras.integrals._evalf.evalf_integral`: its kinks and
    jumps as nodes, its accuracy estimated; its confirmation at a higher
    precision is that of the outer quadrature), ``ValueError`` where it
    has no value. lambdify's plain ``mpmath.quad`` of the inner integral, with no
    check, made ``Integral(Integral(sqrt(Abs(y - x)), (y, 0, 1)), (x, 0,
    1)).evalf()`` ``0.533288722365201`` for ``8/15`` (sympy/sympy#32168
    EB12)."""
    from sympy_extras.integrals._evalf import evalf_integral
    lo, hi = _numeric_function(lower, x), _numeric_function(upper, x)

    def evaluate(z: mpmath.mpc) -> mpmath.mpc:
        a, b = lo(z), hi(z)
        if mpmath.im(a) != 0 or mpmath.im(b) != 0:
            raise ValueError("a complex bound of an inner integral")
        point = _number_of(z)
        ends = [_subs(e, x, point) if e.has(x) else e for e in (lower, upper)]
        value = evalf_integral(_subs(integrand, x, point), u, ends[0], ends[1], int(mpmath.mp.prec), confirm=False)
        if value is None:
            raise ValueError("no accurate value of an inner integral")
        return mpmath.mpc(value)
    return evaluate


def _number_of(z: mpmath.mpc) -> Expr:
    """An mpmath number as an exact number of the core (the rational of
    its binary digits), for an inner integrand at a value of ``x``."""
    value: Expr = number_from_fraction(_fraction(mpmath.re(z)))
    if mpmath.im(z) != 0:
        value = value + I * number_from_fraction(_fraction(mpmath.im(z)))
    return value


def _fraction(x: mpmath.mpf) -> Fraction:
    if not mpmath.isfinite(x):
        raise ValueError("no exact value of %s" % (x,))
    # (the mantissa of mpmath has no sign)
    man, exp = mpmath.mpf(x).man_exp
    magnitude = Fraction(int(man)) * Fraction(2)**int(exp)
    return -magnitude if x < 0 else magnitude


def _integral_parts(e: Expr) -> Optional[tuple[Expr, Symbol, Expr, Expr]]:
    """``(f, u, a, b)`` of a definite integral node: the native one, or
    SymPy's wrapped in a node of the core (``Integral(f, (u, a, b))``)."""
    if isinstance(e, Integral) and e.bounds is not None:
        return e.function, e.variable, e.bounds[0], e.bounds[1]
    if e._is_foreign_node() and e._compare_name() == 'Integral' and len(e.args) == 2:
        f, limits = e.args
        if isinstance(f, Expr) and len(limits.args) == 3:
            u, a, b = limits.args
            if isinstance(u, Symbol) and isinstance(a, Expr) and isinstance(b, Expr):
                return f, u, a, b
    return None


def _real(value: mpmath.mpc) -> mpmath.mpf:
    if mpmath.im(value) != 0:
        raise ValueError("a relation between complex numbers")
    return mpmath.re(value)


def _relation(kind: type[Relational], lhs: _Numeric, rhs: _Numeric) -> _Condition:
    def evaluate(z: mpmath.mpc) -> bool:
        u, v = lhs(z), rhs(z)
        if kind is Eq:
            return bool(u == v)
        if kind is Ne:
            return bool(u != v)
        p, q = _real(u), _real(v)
        if kind is Lt:
            return bool(p < q)
        if kind is Le:
            return bool(p <= q)
        if kind is Gt:
            return bool(p > q)
        return bool(p >= q)
    return evaluate


def _numeric_condition(c: Basic, x: Symbol) -> _Condition:
    """A condition of a ``Piecewise`` as a test on the value of ``x``;
    ``ValueError`` for one without a numerical rule."""
    if isinstance(c, BooleanTrue):
        return lambda z: True
    if isinstance(c, BooleanFalse):
        return lambda z: False
    if isinstance(c, Relational) and type(c) in (Eq, Ne, Lt, Le, Gt, Ge):
        return _relation(type(c), _numeric_function(c.lhs, x), _numeric_function(c.rhs, x))
    if isinstance(c, (And, Or)):
        parts = [_numeric_condition(a, x) for a in c.args]
        if isinstance(c, And):
            return lambda z: all(part(z) for part in parts)
        return lambda z: any(part(z) for part in parts)
    if isinstance(c, Not):
        inner = _numeric_condition(c.args[0], x)
        return lambda z: not inner(z)
    raise ValueError("%s has no numerical rule" % (c,))


def _numeric_piecewise(node: Piecewise, x: Symbol) -> _Numeric:
    branches: list[tuple[_Numeric, _Condition]] = []
    for pair in node.args:
        branches.append((_numeric_function(pair.expr, x), _numeric_condition(pair.cond, x)))

    def evaluate(z: mpmath.mpc) -> mpmath.mpc:
        for value, condition in branches:
            if condition(z):
                return value(z)
        raise ValueError("no branch of %s holds" % (node,))
    return evaluate


def _numeric_function(e: Expr, x: Symbol) -> _Numeric:
    """``e`` as a function of ``x`` evaluated by mpmath at its working
    precision (the role of SymPy's ``lambdify(x, e, 'mpmath')``): the
    numerical rules of the nodes, the branches of a ``Piecewise`` by its
    conditions; ``ValueError`` for a node without a numerical rule."""
    if e == x:
        return lambda z: z
    if not e.has(x):
        value = numeric_value(e, mpmath.mp.prec)
        if value is None:
            raise ValueError("%s has no numerical value" % (e,))
        return _constant(mpmath.mpc(value))
    if isinstance(e, Add):
        return _sum([_numeric_function(as_expr(a), x) for a in e.args])
    if isinstance(e, Mul):
        return _product([_numeric_function(as_expr(a), x) for a in e.args])
    if isinstance(e, Pow):
        return _power(_numeric_function(e.base, x), _numeric_function(e.exp, x))
    if isinstance(e, Piecewise):
        return _numeric_piecewise(e, x)
    parts = _integral_parts(e)
    if parts is not None:
        return _numeric_integral(parts[0], parts[1], parts[2], parts[3], x)
    if isinstance(e, DefinedFunction):
        return _function(e, [_numeric_function(as_expr(a), x) for a in e.args])
    if isinstance(e, Hyper) and not any(p.has(x) for p in e.ap + e.bq):
        # (the generalised hypergeometric series of an antiderivative found term by term, sympy/sympy#5741)
        return _hypergeometric_function(e, _numeric_function(e.argument, x))
    raise ValueError("%s has no numerical rule" % (e,))


def _hypergeometric_function(e: Hyper, argument: _Numeric) -> _Numeric:
    """``hyper(ap, bq, u)`` by mpmath's ``hyper`` with the numerical
    parameters; ``ValueError`` for a parameter without a numerical
    value."""
    upper: list[mpmath.mpc] = []
    lower: list[mpmath.mpc] = []
    for parameters, values in ((e.ap, upper), (e.bq, lower)):
        for parameter in parameters:
            value = numeric_value(parameter, mpmath.mp.prec)
            if value is None:
                raise ValueError("%s has no numerical value" % (parameter,))
            values.append(mpmath.mpc(value))
    if len(upper) > len(lower) + 1:
        raise ValueError("%s is a divergent series" % (e,))

    def evaluate(z: mpmath.mpc) -> mpmath.mpc:
        return mpmath.mpc(mpmath.hyper(upper, lower, argument(z)))
    return evaluate


def _mpf(e: Expr) -> Optional[mpmath.mpf]:
    """A real number ``e`` as an mpmath number at 20 digits."""
    if e == oo:
        return mpmath.mpf('inf')
    if e == -oo:
        return mpmath.mpf('-inf')
    with working_digits(20):
        value = numeric_value(e, mpmath.mp.prec)
        # (within the precision: a copy made outside it is rounded to the
        # precision of the session, and the node sqrt(2)/2 of a quadrature
        # was 5e-17 off the singularity it cuts the range at)
        return None if value is None else mpmath.mpf(mpmath.re(value))


def _gauss_legendre(f: _Numeric, points: Sequence[mpmath.mpf]) -> mpmath.mpc:
    """The Gauss-Legendre rule between the ``points`` (finite but for the
    first and the last) in variables ``v`` of ``(0, 1)`` in which an
    integrand with half-integer powers at the points and at infinity is
    analytic: ``x = p + (q - p) v**2 (3 - 2 v)`` on a finite piece, ``x =
    c + 1/(1 - v**2)**2 - 1`` on ``(c, oo)``. (The rule in ``x``, and in
    mpmath's own variable at infinity, was off by a hundredth for
    ``sqrt(x**3 - a)/(x + 2)**3`` over ``(101, oo)``, after four hundred
    values of the integrand.)"""
    total = mpmath.mpc(0)
    for p, q in zip(points[:-1], points[1:]):
        if mpmath.isfinite(p) and mpmath.isfinite(q):
            def piece(v: mpmath.mpf) -> mpmath.mpc:
                return 6 * v * (1 - v) * (q - p) * f(p + (q - p) * v**2 * (3 - 2 * v))
        else:
            # (x from c to oo, or from -oo to c)
            start, sign = (p, 1) if mpmath.isfinite(p) else (q, -1)

            def piece(v: mpmath.mpf) -> mpmath.mpc:
                w = 1 - v**2
                return 4 * v / w**3 * f(start + sign * (1 / w**2 - 1))
        total += mpmath.quad(piece, [0, 1], method='gauss-legendre', maxdegree=5)
    return total


def _quadrature(f: Expr, x: Symbol, a: Expr, b: Expr, inside: Sequence[Expr] = (),
                integrable: bool = False) -> Optional[complex]:
    """:func:`_quadrature_at_rest` with the precision of mpmath kept from
    the other threads: the nodes of the subdivision are computed at the
    precision of the process (``lo + 10``, the middles), around the rules
    which set their own."""
    with ambient_precision():
        return _quadrature_at_rest(f, x, a, b, inside, integrable)


def _quadrature_at_rest(f: Expr, x: Symbol, a: Expr, b: Expr, inside: Sequence[Expr],
                        integrable: bool) -> Optional[complex]:
    """:func:`_quadrature_of_pieces`, tried again with the kinks of the
    integrand which :func:`_numeric_kinks` finds as further nodes when
    it is not trusted over a finite real range (the bug: ``sqrt(2 +
    2*sin(x))`` over ``(0, 2*pi)``, whose kink at ``3*pi/2`` no caller
    passed, was not trusted, so that its value ``8`` was not checked and
    the integral stayed unevaluated, sympy/sympy#5677). A node is only a
    point where the range is cut: one which is not a kink changes
    nothing but the work."""
    breaks: list[mpmath.mpf] = []
    if f.has(Piecewise) and _real_bounds(a, b):
        lo_, hi_ = _mpf(a), _mpf(b)
        if lo_ is not None and hi_ is not None and lo_ != hi_:
            breaks = _piecewise_nodes(f, x, min(lo_, hi_), max(lo_, hi_))
    found = _quadrature_of_pieces(f, x, a, b, inside, integrable, breaks)
    if found is not None or not _real_bounds(a, b):
        return found
    lo, hi = _mpf(a), _mpf(b)
    if lo is None or hi is None or not (mpmath.isfinite(lo) and mpmath.isfinite(hi)) or lo == hi:
        return None
    known = [p for p in (_mpf(q) for q in inside if q.is_real is True and not q.free_symbols) if p is not None]
    extra = [k for k in _numeric_kinks(f, x, min(lo, hi), max(lo, hi))
             if not any(abs(k - p) <= mpmath.mpf('1e-12') * (1 + abs(p)) for p in known)]
    if not extra:
        return None
    return _quadrature_of_pieces(f, x, a, b, inside, integrable, extra)


def _piecewise_nodes(f: Expr, x: Symbol, lo: mpmath.mpf, hi: mpmath.mpf) -> list[mpmath.mpf]:
    """The points of ``(lo, hi)`` where a condition of a ``Piecewise`` of
    ``f`` (a function of ``x`` alone) may change: the real roots of the
    differences of the sides of its relations, exactly for polynomials
    with rational coefficients, numerically otherwise
    (:func:`_numeric_kinks`, on a finite range). Nodes of the subdivision
    of the quadrature: the indicator of a short interval came out ``0``,
    the nodes of both rules missing it, and the check refuted the chord
    ``2*sqrt(1 - (y - 5)**2)`` of a disc at ``y = 47/8``
    (sympy/sympy#32181 PI5)."""
    differences: list[Expr] = []
    for node in preorder_traversal(f):
        if not isinstance(node, Piecewise):
            continue
        for pair in node.args:
            if not isinstance(pair, ExprCondPair):
                continue
            for atom in pair.cond.atoms(Relational):
                if isinstance(atom, Relational):
                    difference = atom.lhs - atom.rhs
                    if difference.free_symbols == {x} and difference not in differences:
                        differences.append(difference)
    nodes: list[mpmath.mpf] = []
    numeric: list[Expr] = []
    for difference in differences:
        try:
            roots = real_roots(difference, x)
        except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
            numeric.append(difference)
            continue
        for root in roots:
            point = _mpf(root)
            if point is not None and lo < point < hi and point not in nodes:
                nodes.append(point)
    if numeric and mpmath.isfinite(lo) and mpmath.isfinite(hi):
        nodes.extend(k for k in _numeric_kinks(add(*[Heaviside(d) for d in numeric]), x, lo, hi) if k not in nodes)
    return sorted(nodes)


#: the points of the grid on which :func:`_numeric_kinks` looks for the
#: zeros of an argument, the most arguments it looks at and the most
#: minima of the modulus of one which it refines
_KINK_GRID: Final = 96
_KINK_ARGUMENTS: Final = 6
_KINK_MINIMA: Final = 16


def _numeric_kinks(f: Expr, x: Symbol, lo: mpmath.mpf, hi: mpmath.mpf) -> list[mpmath.mpf]:
    """The points of ``(lo, hi)`` (finite, ``lo < hi``) where an argument
    of ``Abs``, ``sign``, ``Heaviside`` or ``log``, or the base of a power
    whose exponent is not an integer, vanishes, found numerically: the
    sign changes of a real argument on a grid, refined by bisection, and
    the local minima of its modulus on the grid, refined by a golden
    section search and kept when the modulus is negligible there (a
    double zero, ``1 + sin(x)`` at ``3*pi/2``, changes no sign). Only
    nodes of a subdivision come out of here, never a value: a point which
    is not quite a zero (or a zero which is missed) costs work, not
    correctness."""
    arguments: list[Expr] = []
    for node in preorder_traversal(f):
        argument: Optional[Expr] = None
        if isinstance(node, Pow):
            if node.base.has(x) and node.exp.is_integer is not True:
                argument = node.base
        elif isinstance(node, (Abs, Sign, Heaviside, Log)) and isinstance(node.args[0], Expr):
            argument = node.args[0]
        if argument is not None and argument.has(x) and argument not in arguments:
            arguments.append(argument)
    found: list[mpmath.mpf] = []
    with working_digits(30):
        for u in arguments[:_KINK_ARGUMENTS]:
            try:
                g = _numeric_function(u, x)
            except (ValueError, TypeError, ZeroDivisionError, OverflowError):
                continue

            def value(t: mpmath.mpf) -> Optional[mpmath.mpc]:
                try:
                    v = mpmath.mpc(g(mpmath.mpc(t)))
                except (ValueError, TypeError, ZeroDivisionError, OverflowError, NotImplementedError,
                        mpmath.libmp.NoConvergence):
                    return None
                return v if mpmath.isfinite(v) else None
            grid = [lo + (hi - lo) * k / (_KINK_GRID + 1) for k in range(_KINK_GRID + 2)]
            values = [value(t) for t in grid]
            moduli = [abs(v) for v in values if v is not None]
            if not moduli:
                continue
            scale = max(moduli)
            if scale == 0:
                continue
            for i in range(len(grid) - 1):
                v, w = values[i], values[i + 1]
                if v is None or w is None or abs(mpmath.im(v)) > scale * mpmath.mpf('1e-25') \
                        or abs(mpmath.im(w)) > scale * mpmath.mpf('1e-25'):
                    continue
                if mpmath.re(v) == 0:
                    found.append(grid[i])
                elif mpmath.re(v) * mpmath.re(w) < 0:
                    # (a sign change: bisection, to the precision of the work)
                    left, right, sign = grid[i], grid[i + 1], mpmath.sign(mpmath.re(v))
                    for _ in range(100):
                        middle = (left + right) / 2
                        m = value(middle)
                        if m is None:
                            break
                        if mpmath.sign(mpmath.re(m)) == sign:
                            left = middle
                        else:
                            right = middle
                    found.append((left + right) / 2)
            ratio = (mpmath.sqrt(5) - 1) / 2
            minima = 0
            for i in range(1, len(grid) - 1):
                previous, here, following = values[i - 1], values[i], values[i + 1]
                if previous is None or here is None or following is None or here == 0 \
                        or not (abs(here) <= abs(previous) and abs(here) <= abs(following)):
                    continue
                minima += 1
                if minima > _KINK_MINIMA:
                    break
                # (a local minimum of the modulus: a golden section search)
                left, right = grid[i - 1], grid[i + 1]
                for _ in range(150):
                    c, d = right - ratio * (right - left), left + ratio * (right - left)
                    vc, vd = value(c), value(d)
                    if vc is None or vd is None:
                        break
                    if abs(vc) < abs(vd):
                        right = d
                    else:
                        left = c
                point = (left + right) / 2
                least = value(point)
                if least is not None and abs(least) <= scale * mpmath.mpf('1e-12'):
                    found.append(point)
    kinks: list[mpmath.mpf] = []
    for k in sorted(found):
        if lo < k < hi and not any(abs(k - p) <= mpmath.mpf('1e-12') * (1 + abs(p)) for p in kinks):
            kinks.append(k)
    return kinks


def _quadrature_of_pieces(f: Expr, x: Symbol, a: Expr, b: Expr, inside: Sequence[Expr],
                          integrable: bool, extra: Sequence[mpmath.mpf]) -> Optional[complex]:
    """``Integral(f, (x, a, b))`` by mpmath's quadrature, trusted only when
    two rules agree; a complex bound means the straight segment from
    ``a`` to ``b``, parametrised by ``x = a + (b - a) t``. The numeric
    points ``inside`` a real range (singularities, kinks) and the numbers ``extra`` are
    nodes of the subdivision. ``None`` for an infinite value, which checks
    nothing (the bug: ``log(Abs(x - 1/2))`` over ``(0, 1)`` came out as
    ``-oo``, the midpoint of the rules at the singularity). With
    ``integrable`` the nodes are known to be integrable singularities, and
    the two subdivisions of the tanh-sinh rule decide alone: the
    Gauss-Legendre rule does not resolve ``1/sqrt(x**2 - 1/2)`` at
    ``sqrt(2)/2``, a node which is not a binary number, and nothing was
    checked."""
    if not _real_bounds(a, b):
        if a in (-oo, oo) or b in (-oo, oo) or a.free_symbols or b.free_symbols:
            return None
        t = _fresh('t', real=True)
        g_ = _subs(f, x, a + (b - a) * t) * (b - a)
        return _quadrature(g_, t, S.Zero, S.One, _axis_crossings(g_, t))
    with working_digits(20):
        try:
            g = _numeric_function(f, x)
        except (ValueError, TypeError, ZeroDivisionError, OverflowError):
            return None
    # the nodes where the integrand is not finite, taken as 0: a node next
    # to an end of a piece rounds the argument of the integrand onto its
    # singularity (the bug: acoth((1 - u**2)/(1 + u**2)), log-singular at
    # u = 0, is acoth(1) = oo at the nodes u < 1e-10 of the rules, and
    # the quadrature of u**2 times it came out oo, so that nothing was
    # checked), which carries no weight; one elsewhere does, and then the
    # quadrature is not trusted
    singular: list[mpmath.mpf] = []

    def finite(u: mpmath.mpf) -> mpmath.mpc:
        value = g(mpmath.mpc(u))
        if mpmath.isfinite(value):
            return value
        singular.append(u)
        return mpmath.mpc(0)
    lo_, hi_ = _mpf(a), _mpf(b)
    if lo_ is None or hi_ is None:
        return None
    lo, hi = lo_, hi_
    points: list[mpmath.mpf] = [lo]
    if lo == mpmath.mpf('-inf') and hi == mpmath.mpf('inf'):
        points = [lo, mpmath.mpf(-10), mpmath.mpf(-1), mpmath.mpf(0), mpmath.mpf(1), mpmath.mpf(10), hi]
    nodes: list[mpmath.mpf] = []
    for p in inside:
        if p.is_real is True and not p.free_symbols:
            node = _mpf(p)
            if node is not None and min(lo, hi) < node < max(lo, hi) and node not in nodes:
                nodes.append(node)
    for node in extra:
        if min(lo, hi) < node < max(lo, hi) and node not in nodes:
            nodes.append(node)
    if lo == mpmath.mpf('-inf') and hi == mpmath.mpf('inf'):
        # (the bug: the points were left out on the whole line alone, and
        # 1/sqrt(t*(t**2 + a)) at a = -2 was not resolved at -sqrt(2) and
        # sqrt(2): its value for a < 0 was right and was not confirmed)
        points = [lo] + sorted(set(points[1:-1] + nodes)) + [hi]
    elif hi == mpmath.mpf('inf'):
        # (the points inside a half-line are nodes too: an integrable
        # singularity between two of the fixed nodes was not resolved)
        points = [lo] + sorted(set([lo + 1, lo + 10, lo + 100] + nodes)) + [hi]
    elif lo == mpmath.mpf('-inf'):
        points = [lo] + sorted(set([hi - 100, hi - 10, hi - 1] + nodes)) + [hi]
    else:
        # in the direction of the integration (a reversed range stays so)
        points = [lo] + sorted(nodes, reverse=bool(hi < lo)) + [hi]
    finer: list[mpmath.mpf] = []
    for p, q in zip(points[:-1], points[1:]):
        finer.append(p)
        if p != mpmath.mpf('-inf') and q != mpmath.mpf('inf'):
            finer.append((p + q) / 2)
    finer.append(points[-1])
    try:
        with working_digits(20):
            first = mpmath.quad(finite, points, method='tanh-sinh', error=True)
            third = _gauss_legendre(finite, points)
            # two rules of different kinds which agree to ten digits,
            # the first with such an error too, need no other one: a
            # smooth integrand, most of the work being in the second
            least = mpmath.mpf('1e-10') * (1 + abs(first[0]))
            settled = bool(abs(first[0] - third) <= least and first[1] <= least)
            # the same rule on a finer subdivision: an endpoint singularity
            # (a logarithm, a fractional power) which the Gauss-Legendre
            # rule cannot resolve is confirmed this way
            second = first if settled else mpmath.quad(finite, finer, method='tanh-sinh', error=True)
    except (ValueError, TypeError, ZeroDivisionError, OverflowError, NameError, AttributeError,
            NotImplementedError, mpmath.libmp.NoConvergence):
        return None
    ends = [p for p in finer if mpmath.isfinite(p)]
    for u in singular:
        if not any(abs(u - p) < mpmath.mpf('1e-10') * (1 + abs(p)) for p in ends) \
                and not (abs(u) > 10**10 and not (mpmath.isfinite(lo) and mpmath.isfinite(hi))):
            return None
    v1, e1 = complex(first[0]), float(abs(first[1]))
    v2, v3 = complex(second[0]), complex(third)
    if not (cmath.isfinite(v1) and cmath.isfinite(v2)):
        return None
    scale = 1 + max(abs(v1), abs(v2))
    if abs(v1 - v2) > 1e-8 * scale or e1 > 1e-6 * scale:
        return _oscillatory_quadrature(f, x, lo, hi)
    # the error of the first rule measured against the smallest of the three numbers: a rule which does
    # not converge gives a huge number, which made its own error small (the bug: the tanh-sinh rule gave
    # -9.3e20 with the error 1 for x**(-1/8)*sin(x) over (0, oo), the Gauss-Legendre rule -4.5e5, and the
    # value gamma(7/8)*sin(7*pi/16) = 1.07 of the Mellin method was refuted by the first)
    least_scale = 1 + min(abs(v1), abs(v2), abs(v3)) if cmath.isfinite(v3) else scale
    if not integrable and abs(v1 - v3) > 1e-6 * scale and abs(v2 - v3) > 1e-6 * scale \
            and e1 > 1e-12 * least_scale:
        return _oscillatory_quadrature(f, x, lo, hi)
    return v1


def _unit_roots(p: Poly) -> list[Expr]:
    """The real roots of a polynomial over ``QQ`` of degree one to four
    inside ``(0, 1)``: exact for degree one and two, the algebraic numbers
    of the native root isolation otherwise."""
    found: list[Expr] = []
    if p.degree() == 1:
        candidates = roots_linear(p)
    elif p.degree() == 2:
        candidates = roots_quadratic(p)
    else:
        coefficients: list[Fraction] = []
        for c in p.all_coeffs():
            if not isinstance(c, Rational):
                return []
            coefficients.append(Fraction(int(c.p), int(c.q)))
        candidates = [real_root(r, 't') for r in real_roots_of(coefficients)]
    for root in candidates:
        if root.is_extended_real is not True:
            continue
        value = _mpf(root)
        if value is not None and 0 < value < 1 and root not in found:
            found.append(root)
    return found


def _beside_the_cuts(F: Expr, x: Symbol, point: Expr, other: Expr) -> Optional[Expr]:
    """The limit of ``F`` at an end ``point`` of the segment to ``other``
    in the complex plane when the end lies on the cut of a logarithm, on
    whose other side the principal value is: ``log(z)`` tends to ``-I*pi``
    from ``-I`` to ``-1`` (``Integral(log(z)/z**2, (z, -I, -1))`` was
    left unevaluated, sympy/sympy#31017 W5). ``None`` when no logarithm
    needs it, or when the side is not decided."""
    replaced: dict[Basic, Basic] = {}
    for node in F.atoms(Log):
        argument = as_expr(node.args[0])
        if not argument.has(x):
            continue
        value = expand(_subs(argument, x, point))
        if value.is_extended_negative is not True:
            continue
        slope = expand(_subs(argument.diff(x), x, point) * (other - point)).as_real_imag()[1]
        if slope.is_extended_negative is True:
            replaced[node] = log(-value) - I * pi
        elif slope.is_extended_positive is not True:
            return None
    if not replaced:
        return None
    return _subs(as_expr(F.xreplace(replaced)), x, point)


def _axis_crossings(g: Expr, t: Symbol) -> list[Expr]:
    """The points of ``(0, 1)`` where the argument of a function in
    ``g``, or the base of a fractional power, polynomial in the real ``t``,
    crosses the real or the imaginary axis: the branch points and the
    crossings of the branch cuts on a segment of the complex plane, where
    the integrand jumps, for the subdivision of its quadrature (the bug:
    ``2**log(z)`` from ``-I`` to ``I`` passes through the branch point
    ``0`` at the midpoint, a node of the rules, and its quadrature was
    ``nan``, so that nothing was checked).

    >>> from sympy_extras.core import Dummy, I, Integer
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.definite import _axis_crossings
    >>> t = Dummy('t', real=True)
    >>> _axis_crossings(2*I*Integer(2)**log(2*I*t - I), t)
    [1/2]
    """
    found: list[Expr] = []
    for node in g.atoms(Application, Pow):
        arguments: list[Expr]
        if isinstance(node, Pow):
            if node.exp.is_integer:
                continue
            arguments = [node.base]
        else:
            arguments = [as_expr(u) for u in node.args if isinstance(u, Expr)]
        for u in arguments:
            if not u.has(t) or not u.is_polynomial(t):
                continue
            for part in expand(u).as_real_imag():
                try:
                    p = Poly(part, t)
                except (BasePolynomialError, ValueError, TypeError):
                    continue
                if p.is_zero or p.degree() < 1 or p.degree() > 4 or p.domain not in ('QQ', 'ZZ'):
                    continue
                for root in _unit_roots(p):
                    if root not in found:
                        found.append(root)
    return found


def _oscillatory_quadrature(f: Expr, x: Symbol, lo: mpmath.mpf, hi: mpmath.mpf) -> Optional[complex]:
    """``Integral(f, (x, lo, hi))`` over a half-line by mpmath's
    ``quadosc`` when ``f`` oscillates (a sine or cosine of ``k*x``, or of
    an argument which grows as ``k*x``, ``sqrt(x**2 + 1)``): the integral
    summed period by period with Richardson extrapolation, trusted when
    two choices of the period agree (``sin(x)/x`` over ``(2, oo)``, where
    the plain rules do not converge)."""
    if lo == mpmath.mpf('-inf') and hi == mpmath.mpf('inf'):
        left = _oscillatory_quadrature(_subs(f, x, -x), x, mpmath.mpf(0), hi)
        right = _oscillatory_quadrature(f, x, mpmath.mpf(0), hi)
        return None if left is None or right is None else left + right
    if lo == mpmath.mpf('-inf'):
        return _oscillatory_quadrature(_subs(f, x, -x), x, -hi, mpmath.mpf('inf'))
    if hi != mpmath.mpf('inf'):
        return None
    frequencies: list[Rational] = []
    # the frequencies of the arguments which are not monomials, numbers:
    # sin(sqrt(x**2 + 1))/sqrt(x**2 + 1) oscillates as sin(x)/x (the bug:
    # its value pi*besselj(0, 1)/2 was not checked, and the driver left
    # the integral)
    approximate: list[mpmath.mpf] = []
    powers: set[Expr] = set()
    for node in f.atoms(Sin, Cos):
        argument = node.args[0]
        if not isinstance(argument, Expr):
            return None
        found = monomial(argument, x)
        if found is None:
            frequency = _asymptotic_frequency(argument, x)
            if frequency is None:
                return None
            approximate.append(frequency)
            continue
        if not isinstance(found[0], Rational):
            return None
        if found[1] != 1:
            powers.add(found[1])
            continue
        frequencies.append(found[0])
    if powers:
        return None if approximate else _chirp_quadrature(f, x, lo)
    if not frequencies and not approximate:
        return None
    numerator, denominator = 0, 1
    for k in frequencies:
        numerator = gcd(numerator, abs(int(k.p)))
        denominator = lcm(denominator, int(k.q))
    if approximate:
        # one common period: every frequency an integer multiple of the least
        with working_digits(20):
            every = approximate + [mpmath.mpf(int(k.p)) / int(k.q) for k in frequencies if k != 0]
            least = min(abs(k) for k in every)
            if least == 0 or any(abs(abs(k) / least - mpmath.nint(abs(k) / least)) > mpmath.mpf('1e-12')
                                 for k in every):
                return None
            numerator, denominator = 1, 1
    try:
        with working_digits(20):
            g = _numeric_function(f, x)
            period = 2 * mpmath.pi * denominator / numerator if not approximate else 2 * mpmath.pi / least
            # the integrand must decay for the integral to converge: quadosc sums the periods of
            # cos(x) - cos(2*x) to 0 (the bug: its integral over (0, oo), which oscillates without
            # converging, came out 0 from the regularised Mellin method, which this check confirmed)
            near = _envelope(g, lo + 100, period)
            far = _envelope(g, lo + 10**6, period)
            if not (mpmath.isfinite(near) and mpmath.isfinite(far) and far < near * mpmath.mpf('0.9')):
                return None
            first = complex(mpmath.quadosc(lambda u: g(mpmath.mpc(u)), [lo, hi], period=period))
            second = complex(mpmath.quadosc(lambda u: g(mpmath.mpc(u)), [lo, hi], period=2 * period))
    except (ValueError, TypeError, ZeroDivisionError, OverflowError, NameError, AttributeError,
            NotImplementedError, mpmath.libmp.NoConvergence):
        return None
    if abs(first - second) > 1e-8 * (1 + abs(first)):
        return _split_oscillatory_quadrature(f, x, lo, period)
    return first


def _asymptotic_frequency(argument: Expr, x: Symbol) -> Optional[mpmath.mpf]:
    """The limit ``k`` of ``argument/x`` at infinity, numerically, when the
    argument is real and grows as ``k*x + c + O(1/x)`` (``sqrt(x**2 +
    1)``, ``a*sqrt(x**2 + b**2)``, ``x + 1/x``): its differences over
    ``(X, 2*X)`` divided by ``X`` agree at three far points ``X``;
    ``None`` otherwise (``sqrt(x)``, ``x*log(x)``, ``x + log(x)``)."""
    try:
        with working_digits(30):
            g = _numeric_function(argument, x)
            slopes: list[mpmath.mpf] = []
            for X in (mpmath.mpf(10)**6, mpmath.mpf(10)**9, mpmath.mpf(10)**12):
                lower, upper = g(mpmath.mpc(X)), g(mpmath.mpc(2 * X))
                if not (mpmath.isfinite(lower) and mpmath.isfinite(upper)) \
                        or abs(mpmath.im(lower)) > abs(lower) * mpmath.mpf('1e-20') \
                        or abs(mpmath.im(upper)) > abs(upper) * mpmath.mpf('1e-20'):
                    return None
                slopes.append((mpmath.re(upper) - mpmath.re(lower)) / X)
    except (ValueError, TypeError, ZeroDivisionError, OverflowError, NameError, AttributeError,
            NotImplementedError, mpmath.libmp.NoConvergence):
        return None
    k = slopes[-1]
    if k == 0 or not mpmath.isfinite(k):
        return None
    # (k*x + c + O(1/x): the slopes differ by O(1/X**2); a logarithm, by log(2)/X)
    if abs(slopes[0] - k) > abs(k) * mpmath.mpf('1e-9') or abs(slopes[1] - k) > abs(k) * mpmath.mpf('1e-15'):
        return None
    return mpmath.mpf(abs(k))


def _chirp_quadrature(f: Expr, x: Symbol, lo: mpmath.mpf) -> Optional[complex]:
    """``Integral(f, (x, lo, oo))`` for a sum of terms oscillating as
    ``cos(k*x**n)``, ``n`` positive and not 1: the head ``(lo, c)`` by
    :func:`_quadrature`, the tail from ``c > 0`` term by term, each in
    ``u = x**n``, where it oscillates with a fixed period
    (:func:`_oscillatory_quadrature`, which checks that the term decays);
    trusted when two choices of ``c`` agree (the bug: ``(cos(x**2) -
    cos(x))/x**2`` over ``(0, oo)``, whose plain rules disagree, checked
    nothing, sympy/sympy#22487)."""
    if not mpmath.isfinite(lo):
        return None
    terms = Add.make_args(expand(f))
    start = max(int(mpmath.floor(lo)), 0)
    u = _fresh('u', positive=True)
    values: list[complex] = []
    for c in (start + 1, start + 2):
        head = _quadrature(f, x, number_from_fraction(Fraction(str(lo))) if lo != int(lo) else Integer(int(lo)),
                           Integer(c))
        if head is None:
            return None
        total = head
        for term in terms:
            found_powers: set[Expr] = set()
            for node in term.atoms(Sin, Cos):
                argument = node.args[0]
                found = monomial(as_expr(argument), x) if isinstance(argument, Expr) else None
                if found is None:
                    return None
                found_powers.add(found[1])
            if len(found_powers) > 1:
                return None
            if not found_powers:
                tail = _quadrature(term, x, Integer(c), oo)
            else:
                n = found_powers.pop()
                if not (isinstance(n, Rational) and n.is_positive is True):
                    return None
                # x = u**(1/n), dx = u**(1/n - 1)/n du
                moved = _subs(term, x, u**(1 / n)) * u**(1 / n - 1) / n
                tail = _oscillatory_quadrature(moved, u, mpmath.mpf(c)**(mpmath.mpf(int(n.p)) / int(n.q)),
                                               mpmath.inf)
            if tail is None:
                return None
            total += tail
        values.append(total)
    if abs(values[0] - values[1]) > 1e-8 * (1 + abs(values[0])):
        return None
    return values[0]


def _envelope(g: _Numeric, start: mpmath.mpf, period: mpmath.mpf) -> mpmath.mpf:
    """The largest modulus of ``g`` at 64 points of the period from
    ``start``."""
    return max(abs(g(mpmath.mpc(start + period * k / 64))) for k in range(64))


def _split_oscillatory_quadrature(f: Expr, x: Symbol, lo: mpmath.mpf, period: mpmath.mpf) -> Optional[complex]:
    """``Integral(f, (x, lo, oo))`` as the quadrature of a head ``(lo,
    c)`` (:func:`_quadrature`, which resolves a singularity at ``lo`` or
    gives nothing) plus ``quadosc`` of the tail from ``c`` with the period
    of ``f``, trusted when two choices of ``c`` agree: the sums over
    twice the period do not converge for a slow decay (the bug:
    ``x**(-1/8)*sin(x)`` over ``(0, oo)`` gave 1.0687 and 0.8224 with the
    two periods, and nothing was checked)."""
    if not mpmath.isfinite(lo) or lo != int(lo):
        return None
    start = int(lo)
    # the extrapolation of quadosc is trusted for an integrand whose periods nearly cancel: a part which
    # does not oscillate gives sums of one sign, which it gets wrong in the fifth digit, the same for
    # every start ((1 - cos(9*x/8))/x**2 over (0, oo) came out 1.767082 rather than 9*pi/16 = 1.767146)
    try:
        with working_digits(20):
            g = _numeric_function(f, x)
            far = mpmath.mpf(start + 100)
            one_period = mpmath.quad(lambda u: g(mpmath.mpc(u)), [far, far + period])
            size = period * _envelope(g, far, period)
    except (ValueError, TypeError, ZeroDivisionError, OverflowError, NameError, AttributeError,
            NotImplementedError, mpmath.libmp.NoConvergence):
        return None
    if not (mpmath.isfinite(one_period) and mpmath.isfinite(size)) or abs(one_period) > size / 10:
        return None
    values: list[complex] = []
    for c in (start + 1, start + 2):
        head = _quadrature(f, x, Integer(start), Integer(c))
        if head is None:
            return None
        try:
            with working_digits(20):
                g = _numeric_function(f, x)
                tail = complex(mpmath.quadosc(lambda u: g(mpmath.mpc(u)), [mpmath.mpf(c), mpmath.inf],
                                              period=period))
        except (ValueError, TypeError, ZeroDivisionError, OverflowError, NameError, AttributeError,
                NotImplementedError, mpmath.libmp.NoConvergence):
            return None
        values.append(head + tail)
    if not all(cmath.isfinite(v) for v in values) or abs(values[0] - values[1]) > 1e-8 * (1 + abs(values[0])):
        return None
    return values[0]


def _quadrature_converges(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions = None) -> bool:
    """Whether the quadrature of ``Integral(f, (x, a, b))`` gives a
    number of a plausible size at some sample of the parameters: the
    check of a claimed divergence (``1/x`` over ``(0, 1)`` gives none;
    ``exp(x)`` over ``(0, oo)`` gives ``inf`` and ``x**2*log(x + 1)`` a
    number of the order of ``1e74``, which are no convergence)."""
    if f.has(DiracDelta):
        return False
    parameters = _sorted_symbols((f.free_symbols | a.free_symbols | b.free_symbols) - {x})
    rng = random.Random(str((f, a, b)))
    for _ in range(2 if parameters else 1):
        values = _sample_values(parameters, assumptions, rng)
        if values is None:
            return False
        g, lower, upper = _xr(f, values), _xr(a, values), _xr(b, values)
        if _grows_like_a_pole(g, x, lower, '+') or _grows_like_a_pole(g, x, upper, '-') \
                or _decays_too_slowly(g, x, lower) or _decays_too_slowly(g, x, upper):
            # a logarithmic divergence is slow: the quadrature of
            # -sin(x)**2*cot(x - 1) over (0, 1) gives a moderate number,
            # and so does that of atan(x)/x over (0, oo)
            continue
        found = _quadrature(g, x, lower, upper)
        if found is not None and abs(found) < 1e8:
            return True
    return False


def _grows_like_a_pole(g: Expr, x: Symbol, point: Expr, side: str, complex_values: bool = False) -> bool:
    """Whether ``|g(point + h)| * h`` does not shrink with ``h`` on the
    given side of a finite ``point`` (``g`` free of parameters), as it
    does for an integrable singularity ``h**(-p)`` with ``p < 1``: the
    integrand is then not integrable there, whatever a quadrature says.
    Complex values of ``g`` decide nothing unless ``complex_values`` is
    set (``(x**2 - 2)**(-3/2)`` below ``sqrt(2)``)."""
    if point in (oo, -oo) or not point.is_number:
        return False
    step = 1 if side == '+' else -1
    sizes: list[float] = []
    for k in (3, 5, 7):
        h = _rational(1, 10**k)
        try:
            with working_digits(30 if complex_values else 20):
                value = numeric_value(_subs(g, x, point + step * h), mpmath.mp.prec)
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            return False
        if value is None or (mpmath.im(value) != 0 and not complex_values) or not mpmath.isfinite(value):
            return False
        try:
            sizes.append(abs(complex(value)) * float(Fraction(1, 10**k)))
        except (TypeError, ValueError, OverflowError):
            return False
    return sizes[0] > 0 and sizes[1] >= 0.9 * sizes[0] and sizes[2] >= 0.9 * sizes[1]


def _decays_too_slowly(g: Expr, x: Symbol, end: Expr) -> bool:
    """Whether ``|g(X)| * |X|`` does not shrink as ``X`` tends to the
    infinite ``end`` (``g`` free of parameters), as it does for an
    integrable tail ``X**(-p)`` with ``p > 1``: the integrand is then not
    integrable there, whatever a quadrature says (``atan(x)/x``). Complex
    values decide nothing."""
    if end not in (oo, -oo):
        return False
    step = 1 if end == oo else -1
    sizes: list[float] = []
    for k in (3, 5, 7):
        try:
            with working_digits(20):
                value = numeric_value(_subs(g, x, Integer(step * 10**k)), mpmath.mp.prec)
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            return False
        if value is None or mpmath.im(value) != 0 or not mpmath.isfinite(value):
            return False
        try:
            sizes.append(abs(float(mpmath.re(value))) * 10.0**k)
        except (TypeError, ValueError, OverflowError):
            return False
    return sizes[0] > 0 and sizes[1] >= 0.9 * sizes[0] and sizes[2] >= 0.9 * sizes[1]


def verify_numerically(value: Expr, f: Expr, x: Symbol, a: Expr, b: Expr,
                       assumptions: Assumptions = None, samples: int = 2,
                       inside: Sequence[Expr] = ()) -> Optional[bool]:
    """Whether ``value`` agrees with a numerical quadrature of
    ``Integral(f, (x, a, b))`` at ``samples`` random values of the
    parameters satisfying the assumptions: ``False`` when they disagree
    where the quadrature is trusted, ``True`` when they agree there,
    ``None`` when nothing could be checked. The points ``inside`` the
    range (singularities, kinks) subdivide it for the quadrature.

    Every branch of a ``Piecewise`` value is checked at a sample of its
    own region. A branch giving a value in a region which no sample is
    found in, and which is not proved empty, is not verified: the answer
    is ``False`` then, a wrong value being worse than an unevaluated
    integral. When the samples under the assumptions alone fall in a
    branch which claims nothing (the unevaluated integral of the other
    values of the parameters), the answer is ``True`` once every branch
    which gives a value agrees at a sample of its own region.

    >>> from sympy_extras.core import symbols, oo, pi, Integer
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.definite import verify_numerically
    >>> x, a = symbols('x a', positive=True)
    >>> verify_numerically(1/a, exp(-a*x), x, Integer(0), oo), verify_numerically(2/a, exp(-a*x), x, Integer(0), oo)
    (True, False)
    """
    if f.has(DiracDelta):
        return None
    parameters = _sorted_symbols((f.free_symbols | a.free_symbols | b.free_symbols) - {x})
    rng = random.Random(str((f, a, b)))
    verdict: Optional[bool] = None
    cases = _branches(value, parameters)
    for _ in range(samples if parameters else 1):
        values = _sample_values(parameters, assumptions, rng)
        if values is None:
            if cases:
                break
            return None
        expected = _quadrature(_xr(f, values), x, _xr(a, values), _xr(b, values), [_xr(p, values) for p in inside])
        if expected is None:
            continue
        # a value next to a branch cut on a side which a rounding error
        # chooses checks nothing (sympy-extras#65, see reliable_form); nor
        # does one which cannot be computed: mpmath raises
        # ZeroDivisionError on a hypergeometric series at a pole (SymPy's
        # value of Maxima's specint 174 at an integer sample of the order)
        agrees = _agrees(value, expected, values)
        if agrees is None:
            if cases:
                # the sample falls in a branch which claims nothing (the
                # unevaluated integral): the branches which give a value
                # are checked below, each in its own region
                break
            return None
        if not agrees:
            return False
        verdict = True
    # every branch of a Piecewise value at a sample of its own region: the
    # samples above satisfy the assumptions only, and fall in one branch
    # (the bug: SymPy's value of x*y**x over (0, 2), whose branch for
    # y <= 0 is 2, was accepted from samples y > 0, and the value of
    # y**x over (0, 2) differentiated under the integral sign came out
    # 2*log(y) for y <= 0)
    # (a sample on the boundary of the region, where the branch may not
    # be evaluated, gives way to another)
    confirmed = 0
    unconfirmed = 0
    for region, branch in cases:
        claims = _gives_a_value(branch)
        settled = not claims
        for _ in range(_BRANCH_SAMPLES):
            values = _sample_values(parameters, _with(assumptions, [region]), rng)
            if values is None:
                # no sample of the region of a branch which gives a value:
                # unless the region is empty the branch is not verified,
                # and a wrong answer is worse than an unevaluated integral
                # (the bug: the branch -(acot(1/sqrt(-a)) + pi/2)/sqrt(-a)
                # of Integral(1/(t**2 - a), (t, 0, 1)) for -1 < a < 0 under
                # Abs(arg(-1/a)) < pi, which no sample was found for)
                if claims and satisfiable_region(parameters, _with(assumptions, [region])) is not False:
                    return False
                # (an empty region: nothing to confirm)
                settled = True
                break
            expected = _quadrature(_xr(f, values), x, _xr(a, values), _xr(b, values),
                                   [_xr(p, values) for p in inside])
            agrees = None if expected is None else _agrees(value, expected, values)
            if agrees is False:
                return False
            if agrees is True:
                if claims:
                    confirmed += 1
                settled = True
                break
        if not settled:
            unconfirmed += 1
    if verdict is None and confirmed and not unconfirmed and _every_branch_listed(value):
        # every branch which gives a value agrees at a sample of its own
        # region, where the samples under the assumptions alone fell in
        # the unevaluated branch and checked nothing (None for a value
        # right in each of its cases)
        verdict = True
    # the isolated values of the parameters, Eq(y, 1): no sample of a
    # region falls on them, and the value there is checked with the point
    # substituted into the value and the integral (the cases of isolated
    # values the package adds, and those of SymPy's answers)
    for point in equality_points(value, parameters)[:_BRANCHES_CHECKED]:
        at = point_assumptions(point, assumptions)
        if at is None or _xr(f, point).has(nan, zoo):
            continue
        try:
            special = _xr(value, point)
        except TypeError:
            continue
        agrees_there = verify_numerically(special, _xr(f, point), x, _xr(a, point), _xr(b, point), at, 1,
                                          [_xr(p, point) for p in inside])
        if agrees_there is False:
            return False
    # ends with parameters: a sample in each order of the ends (the bug:
    # the antiderivative of 1/sqrt((x - a)*(b - x)) between the ends,
    # I*(log(I*sqrt(a - b)) - log(-I*sqrt(a - b))), is -pi for every a and
    # b, right for a > b alone; the two samples of real a and b were
    # a = b and a > b, and it was the value for a < b too, where the
    # integral is pi)
    if verdict is not False and (a.free_symbols or b.free_symbols) and a not in (oo, -oo) \
            and b not in (oo, -oo) and _real_bounds(a, b) and not isinstance(value, Piecewise):
        for order in (lt(a, b), gt(a, b)):
            if not isinstance(order, Relational):
                continue
            values = _sample_values(parameters, _with(assumptions, [order]), rng)
            if values is None:
                continue
            expected = _quadrature(_xr(f, values), x, _xr(a, values), _xr(b, values),
                                   [_xr(p, values) for p in inside])
            if expected is not None and _agrees(value, expected, values) is False:
                return False
    return verdict


#: the branches of a ``Piecewise`` value checked at a sample of their own
#: region by :func:`verify_numerically`
_BRANCHES_CHECKED: Final = 4

#: the samples tried in the region of a branch until one checks it
_BRANCH_SAMPLES: Final = 3


def _sample_values(symbols: Sequence[Symbol], assumptions: Assumptions,
                   rng: random.Random) -> Optional[dict[Symbol, Expr]]:
    """:func:`~sympy_extras.integrals.conditions.sample_values` with the
    roots of linear and quadratic polynomials written in radicals (SymPy's
    ``CRootOf`` gives them so): ``IndexedRoot(a**2 - 3, a, 0)`` is
    ``-sqrt(3)``, at which the value ``sqrt(3 - a**2)`` is a zero the
    reliable values prove (the bug: the area of a parameter cell bounded
    by a root was left unevaluated, its check giving nothing)."""
    values = sample_values(symbols, assumptions, rng)
    if values is None:
        return None
    return {s: _radical_sample(v) for s, v in values.items()}


def _radical_sample(v: Expr) -> Expr:
    if not isinstance(v, IndexedRoot):
        return v
    coefficients = _coefficients(v.expr, v.variable)
    if coefficients is None or len(coefficients) > 3:
        return v
    found = radical_form(v)
    return v if found is None or found.has(I) else found


def _agrees(value: Expr, expected: complex, values: dict[Symbol, Expr]) -> Optional[bool]:
    """Whether ``value`` at the sample ``values`` agrees with the
    quadrature ``expected``; ``None`` when its number cannot be trusted
    (:func:`~sympy_extras._numeric.reliable_value`) or computed."""
    number = reliable_value(value, 20, values)
    if number is None:
        return None
    with working_digits(20):
        computed = numeric_value(number, mpmath.mp.prec)
    if computed is None:
        return None
    try:
        ours = complex(computed)
    except (TypeError, ValueError, OverflowError):
        return None
    if abs(ours - expected) <= 1e-6 * (1 + abs(expected)):
        return True
    return _refuted_for_good(_xr(value, values), computed, expected)


def _refuted_for_good(value: Expr, computed: mpmath.mpc, expected: complex) -> Optional[bool]:
    """The verdict on a constant ``value`` whose number ``computed`` is
    not the ``expected`` one: ``False`` when the number has its digits,
    and the one of a much higher precision where the terms cancel beyond
    the precision of the first (the bug: ``exp(a**3)*(1 - erf(a**(3/2)))``
    at ``a = 11``, where the error function is 1 but for the 579th digit,
    was an exact 0, and the value of ``sqrt(t + a)*exp(-a**2*t)`` over
    ``(0, oo)`` was refuted); ``None`` when that one has no digits
    either."""
    if value == 0:
        return False

    def same(u: mpmath.mpc, v: mpmath.mpc) -> bool:
        return u != 0 and bool(abs(u - v) <= mpmath.ldexp(abs(u), -30))

    again = numeric_value(value, 150)
    if again is None or same(again, computed):
        return False
    first, second = numeric_value(value, 4000), numeric_value(value, 6000)
    if first is None or second is None or not same(first, second):
        return None
    try:
        return abs(complex(second) - expected) <= 1e-6 * (1 + abs(expected))
    except OverflowError:
        return False


def _branch_regions(value: Expr, parameters: Sequence[Symbol]) -> list[Boolean]:
    """The regions of the parameters in which each branch of a
    ``Piecewise`` value is taken (its condition and the negation of the
    earlier ones), for the first ``_BRANCHES_CHECKED`` branches, those
    whose region depends on the parameters; none for a value without a
    ``Piecewise``.

    >>> from sympy_extras.core import symbols, Integer
    >>> from sympy_extras.core.relational import ne
    >>> from sympy_extras.functions import Piecewise, log
    >>> from sympy_extras.integrals.definite import _branch_regions
    >>> y = symbols('y')
    >>> _branch_regions(Piecewise(((y**2 - 1)/log(y), (y > 0) & ne(y, 1)), (Integer(2), True)), [y])
    [(y > 0) & Ne(y, 1), ~((y > 0) & Ne(y, 1))]
    """
    return [region for region, _ in _branches(value, parameters)]


def _branches(value: Expr, parameters: Sequence[Symbol]) -> list[tuple[Boolean, Expr]]:
    """The regions of :func:`_branch_regions` with the values of their
    branches."""
    if not value.has(Piecewise):
        return []
    folded = piecewise_fold(value)
    if not isinstance(folded, Piecewise):
        return []
    branches: list[tuple[Boolean, Expr]] = []
    earlier: list[Boolean] = []
    for branch, condition in _pairs(folded)[:_BRANCHES_CHECKED]:
        region = and_(condition, *[not_(c) for c in earlier])
        # (a branch at isolated values, Eq(y, 1), has no region to sample:
        # its points are checked apart)
        if region.free_symbols & set(parameters) and not _isolated(condition):
            branches.append((region, branch))
        earlier.append(condition)
    return branches


def _every_branch_listed(value: Expr) -> bool:
    """Whether :func:`_branches` lists every branch of the value with a
    region (no more of them than are checked)."""
    folded = piecewise_fold(value)
    return isinstance(folded, Piecewise) and len(_pairs(folded)) <= _BRANCHES_CHECKED


def _gives_a_value(branch: Expr) -> bool:
    """Whether the branch of a value claims something to check: not an
    unevaluated integral, nor ``nan`` or an infinity (a divergence)."""
    return not branch.has(Integral, nan, zoo, oo)


def _isolated(condition: Boolean) -> bool:
    """Whether a condition holds at isolated points only: equations
    ``Eq(p, v)``, conjunctions and disjunctions of them."""
    disjuncts = [to_boolean(d) for d in condition.args] if isinstance(condition, Or) else [condition]
    return all(bool(condition_point(d)) for d in disjuncts)


# ---------------------------------------------------------------------------
# The integrator

#: the factored argument of a power or a logarithm: the constant, the
#: factors with their multiplicities, whether a square appeared
_Factored = tuple[Expr, list[tuple[Expr, Rational]], bool]


class _Integrator:
    """The strategies, sharing the assumptions; ``parametric`` allows
    differentiation under the integral sign (off inside that method)."""

    def __init__(self, assumptions: Assumptions, parametric: bool = True,
                 principal_value: bool = False, finite_part: bool = False,
                 regularize: bool = False, cases: bool = True) -> None:
        self.assumptions: Final[Assumptions] = assumptions
        self.parametric: Final[bool] = parametric
        self.principal_value: Final[bool] = principal_value
        self.finite_part: Final[bool] = finite_part
        self.regularize: Final[bool] = regularize
        #: whether a singularity or a kink whose position the assumptions
        #: do not settle splits the parameters into cases (:meth:`_cases`);
        #: off in the integrator of a case, which must not split again
        self.cases: Final[bool] = cases
        #: the factored arguments of the powers and logarithms, by argument
        self._factored: Final[dict[Expr, Optional[_Factored]]] = {}
        #: the zeros of the factors placed against the ranges seen
        self._zero_cache: Final[dict[tuple[Expr, Expr, Expr], Optional[_Placement]]] = {}
        #: the singularities of the integrands placed against the ranges seen
        self._singular_cache: Final[dict[tuple[Expr, Expr, Expr], Optional[_Placement]]] = {}
        #: the singularities themselves, before they are placed
        self._singular_points: Final[dict[tuple[Expr, Expr, Expr], Optional[list[Expr]]]] = {}
        #: whether the value found is a case analysis in the parameters
        #: which leaves nothing to another method (where it has no case
        #: the integral diverges)
        self.cases_found: bool = False
        #: whether a value came from an analytic continuation in the
        #: parameters (the Marichev–Adamchik method and Slater's theorem,
        #: a Mellin transform taken at a point): such a value is checked
        #: numerically even when it holds without a condition
        self.continued: bool = False
        #: the integrands of which the cases of the parameters found no
        #: antiderivative under these assumptions (their own set, which
        #: they fill while their cells are computed)
        self.without_antiderivative: set[Expr] = set()

    def ask(self, query: Boolean) -> Optional[bool]:
        return ask(query, self.assumptions)

    def _factors_of(self, base: Expr, x: Symbol) -> Optional[_Factored]:
        if base not in self._factored:
            self._factored[base] = _factored(base, x)
        return self._factored[base]

    def _nodes(self, f: Expr, x: Symbol, full: bool) -> list[tuple[Expr, Expr, list[tuple[Expr, Rational]]]]:
        """The powers and logarithms of ``f`` to split, with the constant
        and the factors of their arguments; without ``full`` only those
        whose argument has a square (``sqrt((x - 1)**2)``, ``(1 -
        cos(x))**(3/2)``), which are rewritten before the other methods;
        with it every one, for the late splitting."""
        found: list[tuple[Expr, Expr, list[tuple[Expr, Rational]]]] = []
        for node in _signed_nodes(f, x):
            base = node.base if isinstance(node, Pow) else as_expr(node.args[0])
            factored = self._factors_of(base, x)
            if factored is not None and (full or factored[2]):
                found.append((node, factored[0], factored[1]))
        return found

    # -- entry point --------------------------------------------------------

    def integrate(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int,
                  fallback: bool = True, mapped: bool = False) -> Optional[ConditionalValue]:
        """``Integral(f, (x, a, b))``; without ``fallback`` SymPy's
        ``integrate`` is not tried (the caller tries it on its own form),
        and inside a ``mapped`` range the slow methods which work on the
        original form (creative telescoping, differentiation under the
        integral sign) are skipped."""
        if depth > _MAX_DEPTH:
            return None
        if a == b:
            return ConditionalValue(S.Zero)
        if self.ask(a > b) is True:
            reversed_ = self.integrate(f, x, b, a, depth, fallback, mapped)
            return None if reversed_ is None else reversed_.scaled(S.NegativeOne)
        if f == 0:
            return ConditionalValue(S.Zero)
        if not f.has(x):
            if a in (-oo, oo) or b in (-oo, oo):
                # a constant over an infinite range: its sign's infinity
                if self.ask(f > 0) is True:
                    return ConditionalValue(oo)
                if self.ask(f < 0) is True:
                    return ConditionalValue(-oo)
                return None
            return ConditionalValue(f * (b - a))
        f = piecewise_fold(f) if f.has(Piecewise) else f
        if f.has(DiracDelta):
            if isinstance(f, Add):
                # term by term: deltaintegrate takes one delta function
                # (sympy/sympy#31320: the written-out Sum(DiracDelta(x -
                # y), (y, 1, 3)))
                total: Optional[ConditionalValue] = None
                for term in f.args:
                    found = self.integrate(as_expr(term), x, a, b, depth + 1, fallback, mapped)
                    if found is None:
                        return None
                    total = found if total is None else total.add(found)
                return None if total is None else self._finish(total)
            return self._last(f, x, a, b)
        f = _combined_exponentials(f, x)
        f = _sums_to_products(f, x)
        f = self._arctangent_pairs(f, x, a, b)
        if f.has(Log) and self.ask(a >= 0) is True and (b == oo or self.ask(b >= 0) is True):
            f = _logarithms_of_powers(f, x)
        # constants out, the common factors of sums pulled first
        # (log(t + 1)/(a**2*t**2 + a**2) is log(t + 1)/(t**2 + 1) over a**2)
        constant, rest = factor_terms(f).as_independent(x, as_Add=False)
        if constant != 1:
            found = self.integrate(rest, x, a, b, depth, fallback, mapped)
            return None if found is None else found.scaled(constant)
        scaled = self._scaled(f, x, a, b)
        if scaled is not None:
            # a positive parameter which only scales the variable taken out:
            # the integral without it is faster for every method (the bug:
            # atan(b*x)/(x*(1 + b**2*x**2)) over (0, oo), the case a = b of
            # atan(a*x)/(x*(1 + b**2*x**2)), took 7 s, beyond the budget of
            # the isolated values, where atan(x)/(x*(1 + x**2)) is in the
            # table)
            found = self.integrate(scaled[1], x, a, b, depth, fallback, mapped)
            return None if found is None else found.scaled(scaled[0])
        found = self._scaled_ends(f, x, a, b, depth, fallback, mapped)
        if found is not None:
            return found
        if _parametric_complex_rational(f, x, a, b):
            # complex coefficients with parameters, first: the partial
            # fractions with the cases of the parameters at which a pole
            # meets the range, before the range is cut where the poles may
            # be (the bug: 1/(x - 1/2 - a*I) over (0, 1) was
            # -log(-2*I*a - 1) + log(1 - 2*I*a) from the Mellin method, I*pi
            # at a = 0, where the integral diverges; 1/(x - a*I) spent 6 s
            # in the other methods, and 1/((x - a)*(x - I)) for a > 0 8 s
            # in the cases of the pole x = a, unevaluated)
            found = self._residues(f, x, a, b, depth)
            if found is not None:
                return found
        found = self._split_integer_parts(f, x, a, b, depth)
        if found is not None:
            return found
        if not mapped:
            # before the powers are split into their factors and the range
            # is mapped, which hide the binomial
            found = self._binomial_differential(f, x, a, b, depth)
            if found is not None:
                return found
        parametric, found = self._split_branches(f, x, a, b, depth)
        if found is not None:
            return found
        if parametric:
            # a kink whose position the assumptions do not settle: the cases
            # of the parameters are the answer, or nothing is (a method on
            # the whole range would be checked at samples of one case)
            return None
        if not mapped:
            # the identities which change the integrand act on the whole
            # range, before it is cut at singularities (Glasser's map has
            # poles inside)
            found = self._transformations(f, x, a, b, depth)
            if found is not None:
                return found
        if not mapped and _has_trigonometric(f) and not _whole_periods(a, b):
            found = self._whole_shorter_periods(f, x, a, b, depth)
            if found is not None:
                return found
            # a rational function of sin and cos with a parameter over a
            # part of a period: the cases of the parameter in real forms,
            # before the range is cut at poles which move with it (the
            # antiderivatives through tan(x/2) have complex logarithms,
            # and 1/(a + cos(x)) over (0, 1) came back unevaluated)
            found = self._partial_period(f, x, a, b, depth)
            if found is not None:
                return found
        if depth == 0 and (a, b) == (S.Zero, oo) and f.has(Log) and not (self.finite_part or self.principal_value):
            # a logarithm over a denominator with a zero at 1 which the numerator removes: the part
            # over (1, oo) folded onto (0, 1) by x = 1/u, the two as one integrand, before the range
            # is cut at 1 (log(t)/(t**2 - 1) over (0, oo) is 2*log(u)/(u**2 - 1) over (0, 1),
            # pi**2/4: the pieces of the cut spent the budget, and it came back unevaluated)
            u = _fresh('u', positive=True)
            folded = _folded_at_one(f, x, u)
            if folded is not None:
                found = self.integrate(folded, u, S.Zero, S.One, depth, fallback, mapped)
                if found is not None:
                    return found
        found = self._exponential_divergence(f, x, a, b)
        if found is not None:
            return found
        if depth == 0 and not mapped:
            # (before the range is cut at the removable singularity of
            # log((1 + cos(x)/2)/(1 - cos(x)/2))/cos(x) at pi/2)
            budget = None if settings.timeout is None else settings.timeout / 4
            found = attempt(lambda: self._generalised_constant(f, x, a, b, depth), budget, native=True)
            if found is not None:
                return found
        singular, found = self._split_singularities(f, x, a, b, depth)
        if singular and depth == 0 and (self.finite_part or self.principal_value) \
                and (found is None or found.value.has(oo, -oo, zoo)):
            # a singularity inside the range whose pieces diverge, or
            # could not be integrated: the finite part or the principal
            # value which was asked for, and not the infinite value of the
            # integral (the bug: 1/x**2 over (-1, 1) with finite_part=True
            # came out oo since the divergences are reported)
            regular: Optional[ConditionalValue]
            if self.finite_part:
                from .antiderivative import finite_part_integral
                regular = self._finish(finite_part_integral(f, x, a, b, self.assumptions))
            else:
                from .antiderivative import principal_value_integral
                regular = self._finish(principal_value_integral(f, x, a, b, self.assumptions))
            if regular is not None:
                return regular
        if found is not None:
            return found
        if singular:
            # an antiderivative evaluated at the endpoints would be wrong
            # with a singularity inside the range, so SymPy is not asked
            return None
        allowed = (f.free_symbols | a.free_symbols | b.free_symbols) - {x}
        # a divergence read off the leading term at an end of the range,
        # before the methods spend the budget on an integral which has
        # no value
        found = self._asymptotic_divergence(f, x, a, b)
        if found is not None:
            return found
        strategies: list[Callable[[Expr, Symbol, Expr, Expr, int], Optional[ConditionalValue]]] = [
            self._table, self._table_termwise, self._elliptic_kernel, self._dirichlet, self._radicals,
            self._quick_antiderivative, self._sine_elliptic, self._canonical,
            self._regularized_termwise,
            self._mean_value, self._elliptic, self._trigonometric, self._logarithm_over_poles]
        # integrals of erf(beta/x)*exp(-(alpha*x)**2) times a Laurent
        # polynomial by their antiderivative (integration round 32, task SE)
        strategies.insert(strategies.index(self._quick_antiderivative), self._gaussian_laurent)
        if (a == 0 or a == -oo) and b == oo and any(e.has(x) for e in f.atoms(Exp, Sin, Cos)):
            # products of oscillatory factors and rational functions by the
            # residues, before Dirichlet's integral and the canonical forms,
            # which have sin(a*x)/x for a > 0 alone (integration round 32,
            # task CR1)
            strategies.insert(strategies.index(self._dirichlet), self._oscillatory)
        if (a, b) == (S.Zero, oo):
            # Laplace transforms of families of symbolic order, hermite(2*n,
            # x), sin(a*x)**(2*n), before the tables, which have numerical
            # orders only (integration round 32, task MG2)
            strategies.insert(0, self._symbolic_order)
        if depth == 0 and not mapped:
            from .branchcuts import complex_valued
            if complex_valued(f, x, a, b):
                # a complex integrand without parameters: the antiderivative
                # made continuous along the range across the branch cuts,
                # first (integration round 32, task CP1; the substitutions
                # spent the budget before the antiderivative was reached)
                strategies.insert(0, self._branch_cuts)
        if _has_trigonometric(f) and _whole_periods(a, b):
            # a rational function of sin and cos over whole periods by the
            # residues inside the unit circle, before the range is cut into
            # quarter periods: 1/(a + cos(x)) over (0, 2*pi) under a > 1
            # spent the whole limit on the quarters and came back
            # unevaluated, where the residue is 2*pi/sqrt(a**2 - 1)
            strategies.insert(strategies.index(self._mean_value), self._residues)
        strategies += [self._logarithmic_substitution, self._parameter_exponentials]
        if not mapped and depth == 0:
            # the substitutions on the integral as given only: inside a
            # mapped range, or on a term of a sum, they would be tried again
            # on the same integral, with the constants of the map (the
            # acoth(sqrt(t + 1) - 1) piece of a sum over (1, 2) lost the
            # budget that way)
            strategies += [self._radical_substitution, self._completed_square, self._tangent_substitution]
        # the residues of a rational function before the range is cut at 0
        # (the quartic of Wester's problem 22 lost its budget on the
        # half-lines); a logarithm with a parameter in the keyhole route
        # spent 15 s where the mapped range had the value
        rational = bool(f.is_rational_function(x))
        # numerical coefficients which are not all real, over a finite range:
        # partial fractions at the poles, with logarithms continuous along
        # the real path, and nothing else (1/((x - 2)*(x - I)) over (0, 1)
        # spent 15 s of the other methods unevaluated; where the poles
        # cannot be had, 1/(x**13 + x + I), the other methods had nothing
        # either, in 12 s)
        complex_rational = rational and _complex_rational(f, x, a, b)
        strategies += [self._residues] if rational else []
        if not mapped:
            strategies.append(self._binomial_terms)
        if not rational and a == -oo and b == oo:
            # a rational function times exp(I*k*x), cos or sin over the real
            # line by Jordan's lemma before the line is cut at 0: the halves
            # of (x + I)*exp(I*x)/(x**2 + 1)**3 spent 15 s of antiderivatives
            # with complex logarithms where the residues answer at once
            strategies.append(self._residues)
        strategies += [self._mapped, self._inversion]
        strategies += [] if rational or self._residues in strategies else [self._residues]
        strategies += [self._contours, self._algebraic]
        if a == -oo and b == oo and f.has(*_HYPERBOLIC):
            # the rectangular contour gives pi**3/4 for x**2/cosh(x) where
            # the Mellin table gives polylogarithms at +-I
            strategies.remove(self._contours)
            strategies.insert(0, self._contours)
        strategies.append(self._split_powers)
        if not mapped and depth == 0:
            # exp(-s*x)*g(x) over (0, oo) by the theorems on Meijer
            # G-functions before the antiderivatives and differentiation
            # under the integral sign: for g = log(x + a), Shi(x), Chi(x)
            # these spent the whole first half of the time limit, and the
            # theorems, the last of the methods, then answered in a second
            # (sympy/sympy#31275 V127, V133, V134)
            strategies.append(self._laplace_theorems)
        # the antiderivative, bounded by a quarter of the time limit and
        # checked numerically, before the slow methods: 1/(cosh(n*t)**2 + 1)
        # over (0, 1) has one in a second, and differentiation under the
        # integral sign spent the whole budget first
        strategies.append(self._antiderivative)
        if not mapped:
            # the methods which work on the original form only, and the
            # slow ones: not inside a mapped range
            # creative telescoping before the Laplace, parametric and series
            # methods, whose time is spent before Chyzak's algorithm is
            # reached otherwise (integration round 31, task D4)
            strategies += [self._holonomic, self._dfinite, self._laplace, self._parametric, self._series]
        strategies.append(self._termwise)
        if depth == 0:
            # the heuristics last, on the integral as given only (a quarter
            # of the limit on every piece of every range ate the budget of
            # log(sin(x)/x) over (0, pi/2) before the splitting of the log)
            strategies.append(self._late_antiderivative)
            # a convergent series summed in closed form (integration round
            # 32, task SE): only a closed form, never an unevaluated Sum
            strategies.append(self._series_values)
            if (a, b) == (S.Zero, oo):
                # Bessel functions of half-odd-integer order written out,
                # last: in front of the other methods besselj(3/2, x)**2/x
                # lost its value (integration round 32, task MG2)
                strategies.append(self._half_integer_bessel)
        for strategy in [self._residues] if complex_rational else strategies:
            try:
                found = strategy(f, x, a, b, depth)
            except (ZeroDivisionError, AttributeError, AssertionError, OverflowError):
                # the internals fail on some inputs (a division by zero in
                # mpmath inside an evaluation, an assertion of a solver):
                # the method is skipped
                found = None
            if found is not None:
                if found.value.free_symbols - allowed or found.condition.free_symbols - allowed:
                    # a constant of integration or a dummy leaked from a method
                    continue
                return found
        if fallback and not complex_rational:
            return self._last(f, x, a, b, depth)
        return None

    def _scaled(self, f: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[tuple[Expr, Expr]]:
        """``(c, g)`` with ``f(x) = c*g(q*x)*q`` for a parameter ``p`` of
        known sign and ``q = |p|`` or ``1/|p|``, ``g`` free of ``p``, over ``(0, oo)`` and
        the real line, which the map ``x -> x/q`` keeps: the integral is
        ``c`` times that of ``g``; ``None`` when no parameter scales ``f``
        that way."""
        if not ((a == 0 and b == oo) or (a == -oo and b == oo)):
            return None
        for p in _sorted_symbols(f.free_symbols - {x}):
            if self.ask(p > 0) is True:
                scales = [p, 1 / p]
            elif self.ask(p < 0) is True:
                scales = [-p, -1 / p]
            else:
                continue
            for q in scales:
                constant, rest = factor_terms(_subs(f, x, x / q) / q).as_independent(x, as_Add=False)
                if rest.has(x) and p not in rest.free_symbols and rest != f:
                    return constant, rest
        return None

    def _scaled_ends(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int, fallback: bool,
                     mapped: bool) -> Optional[ConditionalValue]:
        """A finite range ``(c*p, d*p)``, ``c`` and ``d`` real numbers,
        with an integrand which depends on ``x`` through ``x/p`` only: the
        map ``x = p*t`` gives ``p`` times the integral of ``f(p*t)`` over
        ``(c, d)``, which is free of ``p``. The map holds for every ``p``,
        of either sign or complex (the integral along the segment from
        ``c*p`` to ``d*p``), and at ``p = 0``, where both are 0: no
        condition and no case (the bug: ``sqrt(1 + x**2/p**2)`` over ``(0,
        p)`` for a plain ``p`` spent the time limit on the limits of an
        antiderivative of Euler's substitution, unevaluated, where it is
        ``p*(sqrt(2) + log(1 + sqrt(2)))/2``)."""
        if a in (oo, -oo) or b in (oo, -oo) or a.has(x) or b.has(x):
            return None
        for p in _sorted_symbols((a.free_symbols | b.free_symbols) - {x}):
            lower, upper = cancel(a / p), cancel(b / p)
            if not all(c.is_number and c.is_extended_real is True and c.is_finite is True for c in (lower, upper)):
                continue
            # (a positive t where the range is: sqrt(p*t) is sqrt(p)*sqrt(t))
            t = _fresh('t', positive=True) if lower.is_nonnegative is True and upper.is_nonnegative is True \
                else _fresh('t', real=True)
            g = _subs(f, x, p * t)
            if p in g.free_symbols or not g.has(t):
                continue
            found = self.integrate(g, t, lower, upper, depth, fallback, mapped)
            return None if found is None else found.scaled(p)
        return None

    # -- splitting ----------------------------------------------------------

    def _split_integer_parts(self, f: Expr, x: Symbol, a: Expr, b: Expr,
                             depth: int) -> Optional[ConditionalValue]:
        """``floor``, ``ceiling`` and ``frac`` of real functions ``u`` of
        ``x`` over a finite range. With numeric ends the range is cut at
        the points where ``u`` takes an integer value
        (:meth:`_integer_crossings`), and on each piece the integer part is
        the constant it takes at the midpoint (``floor(x)`` over ``(0,
        7/2)`` is ``0 + 1 + 2 + 3/2``); with an end or an argument which
        has parameters, or where a crossing cannot be found, the polynomials
        in the integer parts of a linear argument have a closed form
        (:meth:`_polynomial_integer_parts`). ``None`` when there is no such
        function or neither applies."""
        nodes = sorted((node for node in f.atoms(Floor, Ceiling, Frac) if node.has(x)), key=str)
        if not nodes or a in (-oo, oo) or b in (-oo, oo):
            return None
        if a.is_number and b.is_number:
            found = self._cut_integer_parts(f, x, a, b, depth, nodes)
            if found is not None:
                return found
        return self._polynomial_integer_parts(f, x, a, b, nodes)

    def _polynomial_integer_parts(self, f: Expr, x: Symbol, a: Expr, b: Expr,
                                  nodes: Sequence[Basic]) -> Optional[ConditionalValue]:
        """A polynomial in ``x`` and in ``floor``, ``ceiling`` and ``frac``
        of one argument ``u = c*x + d`` (``c`` a rational number, ``d``
        real) between real ends which need not be numbers: with ``t = u``
        and ``k = floor(t)`` the integrand is a polynomial ``p(t, k)``,
        ``ceiling`` being ``k + 1`` and ``frac`` ``t - k`` off the integers.
        With ``A`` an antiderivative of ``p`` in ``t``, ``G(k) = A(k + 1, k) -
        A(k, k)`` the integral over ``(k, k + 1)`` and ``S`` the polynomial
        with ``S(0) = 0`` and ``S(m) - S(m - 1) = G(m - 1)`` (checked
        exactly, so that it holds at every integer ``m``, the negative ones
        too),

            ``P(y) = S(floor(y)) + A(y, floor(y)) - A(floor(y), floor(y))``

        is continuous with ``P' = p(y, floor(y))`` off the integers, and the
        integral is ``P(u(b)) - P(u(a))`` whatever the order of the ends:
        ``floor(x)`` over ``(0, n)`` is ``n*(n - 1)/2`` for an integer
        ``n``. ``None`` when the integrand is not of this form."""
        arguments = _distinct([as_expr(node.args[0]) for node in nodes])
        if len(arguments) != 1:
            return None
        u = arguments[0]
        linear = _coefficients(u, x)
        if linear is None or len(linear) != 2 or not isinstance(linear[1], Rational):
            return None
        d, c = linear
        if any(e.is_real is not True and self.ask(element(e, Reals)) is not True for e in (a, b, d)):
            return None
        t, k, m = _fresh('t', real=True), _fresh('k', integer=True), _fresh('m', integer=True)
        piece = f
        for node in nodes:
            replacement: Expr = k
            if isinstance(node, Ceiling):
                replacement = k + 1
            elif isinstance(node, Frac):
                replacement = t - k
            piece = _replaced(piece, as_expr(node), replacement)
        piece = expand(_subs(piece, x, (t - d) / c) / c)
        if piece.has(x) or not piece.is_polynomial(t, k):
            return None
        powers = _coefficients(piece, t)
        if powers is None:
            return None
        antiderivative: Expr = add(*[coefficient * t**(j + 1) / (j + 1) for j, coefficient in enumerate(powers)])
        step = expand(_subs(antiderivative, t, k + 1) - _subs(antiderivative, t, k))
        from sympy_extras.concrete.summations import summation
        total = expand(summation(step, (k, 0, m - 1)))
        if not total.is_polynomial(m) or total.has(k) \
                or _subs(total, m, S.Zero) != 0 \
                or expand(total - _subs(total, m, m - 1) - _subs(step, k, m - 1)) != 0:
            return None

        def primitive(y: Expr) -> Expr:
            level = floor(y)
            inside = _subs(_subs(antiderivative, t, y), k, level) - _subs(_subs(antiderivative, t, level), k, level)
            return _subs(total, m, level) + inside
        value = factor_terms(expand(primitive(c * b + d) - primitive(c * a + d)))
        if settings.numerical_checks:
            # the integers which the argument can take at the samples of the
            # parameters are the nodes of the quadrature
            levels = [(Integer(j) - d) / c for j in range(-_MAX_LEVELS, _MAX_LEVELS + 1)]
            if verify_numerically(value, f, x, a, b, self.assumptions, inside=levels) is False:
                return None
        return ConditionalValue(value)

    def _cut_integer_parts(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int,
                           nodes: Sequence[Basic]) -> Optional[ConditionalValue]:
        """:meth:`_split_integer_parts` over a range with numeric ends."""
        points: list[Expr] = []
        for node in nodes:
            u = as_expr(node.args[0])
            if u.free_symbols != {x}:
                return None
            found = self._integer_crossings(u, x, a, b)
            if found is None:
                return None
            points.extend(found)
        placed = self._points_in(_distinct(points), a, b) if points else []
        if placed is None:
            return None
        bounds = [a] + placed + [b]
        total = ConditionalValue(S.Zero)
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            middle = (lo + hi) / 2
            piece = f
            for node in nodes:
                u = as_expr(node.args[0])
                # u takes no integer value inside the piece, so its integer
                # part there is the one at the midpoint, where the value is
                # not an integer and its floor is not a question of rounding
                level = floor(_subs(u, x, middle))
                if not isinstance(level, Integer):
                    return None
                replacement: Expr
                if isinstance(node, Floor):
                    replacement = level
                elif isinstance(node, Ceiling):
                    replacement = level + 1
                else:
                    replacement = u - level
                piece = _replaced(piece, as_expr(node), replacement)
            if piece.has(Floor, Ceiling, Frac) and any(
                    node.has(x) for node in piece.atoms(Floor, Ceiling, Frac)):
                return None
            value = self.integrate(piece, x, lo, hi, depth + 1)
            if value is None or value.value.has(zoo, nan):
                return None
            total = total.add(value)
        return total

    def _integer_crossings(self, u: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[list[Expr]]:
        """The points of ``(a, b)`` where the real function ``u`` of ``x``
        alone, continuous on ``[a, b]``, takes an integer value: the levels
        between the least and the greatest value of ``u``, at the ends and
        the zeros of ``u'`` (so that no level is missed between two samples),
        each solved for; ``None`` when a zero cannot be found, ``u`` is not
        real there or there are too many levels."""
        singular = self._singular_placement(u, x, a, b)
        if singular is None or singular[0] or singular[1]:
            return None
        derivative = u.diff(x)
        critical: list[Expr] = []
        if derivative.has(x):
            zeros = self._zeros(derivative, x, a, b)
            if zeros is None:
                return None
            critical = zeros
        values: list[float] = []
        for point in [a, b] + critical:
            value = reliable_value(_subs(u, x, point), 30)
            number = None if value is None else numeric_value(value, 60)
            if number is None or abs(number.imag) > 1e-20 * (1 + abs(number.real)):
                return None
            values.append(float(number.real))
        # a level counted once too often only costs a solution outside the
        # range; one missed would leave a jump inside a piece
        lowest, highest = math.ceil(min(values) - 1e-9), math.floor(max(values) + 1e-9)
        if highest - lowest > _MAX_LEVELS:
            return None
        points: list[Expr] = []
        for level in range(lowest, highest + 1):
            zeros = self._zeros(u - level, x, a, b)
            if zeros is None:
                return None
            points.extend(zeros)
        return points

    def _points_in(self, points: Sequence[Expr], a: Expr, b: Expr) -> Optional[list[Expr]]:
        """The points which lie inside ``(a, b)``, sorted; ``None`` when a
        point cannot be placed."""
        placed = self._place(points, a, b)
        if placed is None or placed[1]:
            return None
        return placed[0]

    def _place(self, points: Sequence[Expr], a: Expr, b: Expr) -> Optional[_Placement]:
        """The points which lie strictly inside ``(a, b)``, sorted, and
        those whose position against an endpoint the assumptions do not
        settle (``0`` against ``(a, b)`` for plain ``a`` and ``b``); the
        points known to lie outside are dropped, and so are those known
        not real. ``None`` when two points inside cannot be ordered."""
        inside: list[Expr] = []
        undecided: list[Expr] = []
        for p in points:
            if p.is_real is False or p in inside or p in undecided:
                continue
            if p.is_extended_real is not True and not _real_for_real_parameters(p) \
                    and self.ask(element(p, Reals)) is not True:
                # a point not known real (I*y for a plain y, sqrt(-c) for a
                # plain c): neither placed nor a case of the parameters
                # (the regression: x/(x**2 + y**2) over (a, b) spent the
                # budget on the cases of I*y against the endpoints, and the
                # methods never ran); a plain c is a case, the parameters
                # being taken real
                return None
            below = self.ask(p > a) if a != -oo else True
            above = self.ask(p < b) if b != oo else True
            if below is False or above is False:
                continue
            if below is None or above is None:
                undecided.append(p)
            else:
                inside.append(p)
        for i in range(len(inside)):
            for j in range(i + 1, len(inside)):
                if self.ask(inside[i] < inside[j]) is None:
                    return None
        return sorted(inside, key=lambda p: [0 if self.ask(p < q) else 1 for q in inside]), undecided

    def _zeros(self, u: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[list[Expr]]:
        """The zeros of ``u`` in ``(a, b)``; ``None`` when they cannot be
        found or one cannot be placed."""
        placed = self._zero_placement(u, x, a, b)
        if placed is None or placed[1]:
            return None
        return placed[0]

    def _zero_placement(self, u: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[_Placement]:
        """The zeros of ``u`` placed against ``(a, b)`` (:meth:`_place`)."""
        key = (u, a, b)
        if key not in self._zero_cache:
            self._zero_cache[key] = self._solve_zeros(u, x, a, b)
        return self._zero_cache[key]

    def _solve_zeros(self, u: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[_Placement]:
        zeros = _trigonometric_zeros(u, x, a, b)
        if zeros is not None:
            return zeros, []
        bounds: list[Boolean] = []
        if a != -oo:
            bounds.append(x > a)
        if b != oo:
            bounds.append(x < b)
        # the assumptions on the parameters of u only: an unrelated one
        # (a > 0 for the zeros of sin(t/2)) turns the solver's answer from
        # the empty set into a ConditionSet on the bounds
        relevant = [item for item in _items(self.assumptions) if item.free_symbols & u.free_symbols]
        assumptions = _with(relevant, bounds)
        try:
            found = attempt(lambda: solve(u, x, assumptions, domain=Reals), settings.timeout, native=True)
        except (ValueError, TypeError):
            return None
        if found is None:
            return None
        candidates = _candidate_points(found, x, a, b)
        if candidates is None:
            return None
        return self._place(candidates, a, b)

    def _singular_placement(self, f: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[_Placement]:
        """The singularities of ``f`` placed against ``(a, b)``
        (:meth:`_place`); ``None`` when they cannot be found or listed."""
        key = (f, a, b)
        if key not in self._singular_cache:
            found = attempt(lambda: _singular_points(f, x, a, b), settings.timeout, native=True)
            self._singular_points[key] = found
            self._singular_cache[key] = None if found is None else self._place(found, a, b)
        return self._singular_cache[key]

    def _kink_placement(self, f: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[_Placement]:
        """The points of ``(a, b)`` where a branch of ``Abs``, ``sign``,
        ``Heaviside``, ``Max``, ``Min`` or ``Piecewise`` in ``f`` changes,
        placed (:meth:`_place`); ``None`` when a zero cannot be found."""
        arguments: list[Expr] = []
        for node in _atoms_outside_integrals(f, Abs, Sign, Heaviside):
            arguments.append(as_expr(node.args[0]))
        for node in _atoms_outside_integrals(f, Max, Min):
            if len(node.args) == 2:
                arguments.append(as_expr(node.args[0]) - as_expr(node.args[1]))
        for node in _atoms_outside_integrals(f, Piecewise):
            if not isinstance(node, Piecewise):
                continue
            for _, condition in _pairs(node):
                if not _relations_in(condition, x):
                    # (a condition in x which is not made of relations has no
                    # zeros to cut at: Contains(x, Interval(0, 1)) was decided
                    # at the midpoint of (0, 2) for the whole range, the
                    # integral of Piecewise((1, Contains(x, Interval(0, 1))),
                    # (0, True)) 2 for 1, sympy/sympy#32181 PC13)
                    return None
                for atom in condition.atoms(Relational):
                    if isinstance(atom, Relational):
                        arguments.append(atom.lhs - atom.rhs)
        inside: list[Expr] = []
        undecided: list[Expr] = []
        for u in arguments:
            if not u.has(x):
                continue
            placed = self._zero_placement(u, x, a, b)
            if placed is None:
                return None
            inside.extend(placed[0])
            undecided.extend(p for p in placed[1] if p not in undecided)
        return inside, undecided

    def _parametric_points(self, f: Expr, x: Symbol, a: Expr, b: Expr) -> bool:
        """Whether ``f`` has a kink or, without kinks, a singularity whose
        position against ``(a, b)`` the assumptions do not settle: the
        integral is then a question of cases of the parameters, which
        :meth:`_cases` answers, and no method on the whole range is
        trusted."""
        if not self.cases or not (f.free_symbols | a.free_symbols | b.free_symbols) - {x}:
            return False
        kinks = self._kink_placement(f, x, a, b)
        if kinks is not None and kinks[1]:
            return True
        if f.atoms(*_KINKS):
            return False
        singular = self._singular_placement(f, x, a, b)
        return singular is not None and bool(singular[1])

    def _sample(self, a: Expr, b: Expr) -> Expr:
        if a == -oo and b == oo:
            return S.Zero
        if a == -oo:
            return b - 1
        if b == oo:
            return a + 1
        return (a + b) / 2

    def _branch(self, f: Expr, x: Symbol, a: Expr, b: Expr, unplaced: frozenset[Expr] = frozenset(),
                full: bool = False) -> Optional[Expr]:
        """``f`` with ``Abs``, ``sign``, ``Heaviside``, ``Max``, ``Min`` and
        ``Piecewise`` of arguments depending on ``x`` replaced by their
        branch on ``(a, b)``, decided at a sample point, and the powers
        and logarithms of products split over the factors whose sign on
        ``(a, b)`` is known (:meth:`_signed`); ``None`` when a sign of the
        former is undecided. The factors in ``unplaced`` are those whose
        zeros could not be found, so their sample sign says nothing."""
        sample = self._sample(a, b)
        result = f

        def sign_of(u: Expr) -> Optional[int]:
            value = _subs(u, x, sample)
            if self.ask(value > 0) is True:
                return 1
            if self.ask(value < 0) is True:
                return -1
            # the callers cut the range at the zeros found, so the sign is
            # the same on the whole open range, and a sample at a zero
            # means an empty range: a weak sign decides it (Abs(x) over
            # (a, b) in the case a >= 0, b >= 0 of the kink, where the
            # midpoint is 0 at a = b = 0 only, was left unevaluated)
            if self.ask(value >= 0) is True:
                return 1
            if self.ask(value <= 0) is True:
                return -1
            return None

        for node, constant, factors in self._nodes(result, x, full):
            rewritten = self._signed(node, constant, factors, sign_of, unplaced, full)
            if rewritten is not None:
                result = _replaced(result, node, rewritten)
        for kink in sorted(_atoms_outside_integrals(result, Abs, Sign, Heaviside), key=str):
            u = as_expr(kink.args[0])
            if not u.has(x):
                continue
            s = sign_of(u)
            if s is None:
                return None
            if isinstance(kink, Abs):
                result = _replaced(result, as_expr(kink), s * u)
            elif isinstance(kink, Sign):
                result = _replaced(result, as_expr(kink), Integer(s))
            else:
                result = _replaced(result, as_expr(kink), S.One if s > 0 else S.Zero)
        for extremum in sorted(_atoms_outside_integrals(result, Max, Min), key=str):
            if not extremum.has(x) or len(extremum.args) != 2:
                continue
            u, v = as_expr(extremum.args[0]), as_expr(extremum.args[1])
            s = sign_of(u - v)
            if s is None:
                return None
            larger, smaller = (u, v) if s > 0 else (v, u)
            result = _replaced(result, as_expr(extremum), larger if isinstance(extremum, Max) else smaller)
        for branches in _atoms_outside_integrals(result, Piecewise):
            if not isinstance(branches, Piecewise) or not branches.has(x):
                continue
            chosen: Optional[Expr] = None
            for value, cond in _pairs(branches):
                if cond is true:
                    chosen = value
                    break
                holds = self.ask(to_boolean(cond.subs(x, sample)))
                if holds is None:
                    return None
                if holds:
                    chosen = value
                    break
            if chosen is None:
                return None
            result = _replaced(result, branches, chosen)
        return result

    def _signed(self, node: Expr, constant: Expr, factors: list[tuple[Expr, Rational]],
                sign_of: Callable[[Expr], Optional[int]], unplaced: frozenset[Expr],
                full: bool) -> Optional[Expr]:
        """A power ``P**r`` or a logarithm ``log(P)`` with ``P`` a product
        of factors of known sign on the piece split over the factors, or
        ``None`` when nothing is known.

        ``(u*v)**r = u**r * v**r`` and ``log(u*v) = log(u) + log(v)`` hold
        for ``u > 0`` and any ``v`` (the argument of the product is the
        argument of ``v``), so the factors known positive on the piece,
        with their multiplicities, and the positive constant come out one
        by one, a factor known negative as ``(-g)**e`` with the sign
        ``(-1)**e`` kept with the remainder, and the factors whose sign is
        unknown stay together in the remainder, which is ``(-1)**r`` at
        most when every sign is known: ``sqrt(c*u**2)`` is ``sqrt(c)*(s*u)``
        with the sign ``s`` of ``u`` on the piece, ``sqrt(x - 2 + 1/x)`` on
        ``(0, 1)`` is ``(1 - x)/sqrt(x)``, ``log(x**2)`` is ``2*log(-x)`` on
        the negative axis. Without ``full`` only the factors of even
        multiplicity and the positive constant come out (the square roots
        of squares), the other factors staying together for the methods
        which read a radicand as a whole."""
        exponent = node.exp if isinstance(node, Pow) else S.One
        positive: list[tuple[Expr, Expr]] = []
        remainder: list[Expr] = []
        total_sign: Expr = S.One
        for g, e in factors:
            if g in unplaced or (not full and not _even(e)):
                remainder.append(g**e)
                continue
            s = sign_of(g)
            if s is None:
                remainder.append(g**e)
                continue
            positive.append((s * g, e))
            total_sign = total_sign * Integer(s)**e
        if constant != 1:
            if self.ask(constant > 0) is True:
                positive.append((constant, S.One))
            elif self.ask(constant < 0) is True:
                positive.append((-constant, S.One))
                total_sign = -total_sign
            else:
                remainder.append(constant)
        if not positive:
            return None
        rest = total_sign * mul(*remainder)
        rewritten: Expr
        if isinstance(node, Pow):
            rewritten = mul(*[g**(e * exponent) for g, e in positive]) * (rest**exponent if rest != 1 else S.One)
        else:
            rewritten = add(*[e * log(g) for g, e in positive]) + (log(rest) if rest != 1 else S.Zero)
        return None if rewritten == node else rewritten

    def _breakpoints(self, f: Expr, x: Symbol, a: Expr, b: Expr,
                     full: bool = False) -> Optional[tuple[list[Expr], frozenset[Expr], list[Expr]]]:
        """The points of ``(a, b)`` where a branch of ``f`` changes: the
        zeros of the arguments of ``Abs`` and the like, and of the factors
        of the powers and logarithms to split (:meth:`_signed`); with the
        factors whose zeros could not be found, which are not split, and
        the zeros of the former whose position against an endpoint the
        assumptions do not settle. ``None`` when a zero of the former
        cannot be found, or two of them cannot be ordered."""
        kinks = self._kink_placement(f, x, a, b)
        if kinks is None:
            return None
        points: list[Expr] = list(kinks[0])
        unplaced: set[Expr] = set()
        for _, _, factors in self._nodes(f, x, full):
            for g, e in factors:
                if not full and not _even(e):
                    continue
                zeros = self._zeros(g, x, a, b)
                if zeros is None:
                    unplaced.add(g)
                else:
                    points.extend(zeros)
        placed = self._points_in(_distinct(points), a, b) if points else []
        if placed is None:
            return None
        return placed, frozenset(unplaced), list(kinks[1])

    def _split_at(self, f: Expr, x: Symbol, a: Expr, b: Expr, points: Sequence[Expr], depth: int,
                  branch: bool, unplaced: frozenset[Expr] = frozenset(),
                  full: bool = False) -> Optional[ConditionalValue]:
        bounds = [a] + list(points) + [b]
        total = ConditionalValue(S.Zero)
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            piece = self._branch(f, x, lo, hi, unplaced, full) if branch else f
            if piece is None:
                return None
            # the late splitting is a rewriting: its pieces skip the slow
            # methods and SymPy, which the original form gets afterwards
            found = self.integrate(piece, x, lo, hi, depth + 1, not full, full)
            if found is None or found.value.has(zoo, nan):
                return None
            # a piece divergent to a signed infinity makes the whole so,
            # unless another cancels it (oo - oo below)
            total = total.add(found)
        if total.value.has(zoo, nan):
            return None
        return total

    def _split_signs(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int,
                     full: bool) -> tuple[bool, Optional[ConditionalValue]]:
        """The range cut where a branch of ``f`` changes, each piece
        integrated in its branch; ``None`` when there is nothing to cut or
        to rewrite. A kink whose position against an endpoint the
        assumptions do not settle makes the integral a question of cases
        of the parameters (:meth:`_cases`), which is reported as the first
        item: no method on the whole range answers it."""
        if not f.atoms(*_KINKS) and not self._nodes(f, x, full):
            return False, None
        found = self._breakpoints(f, x, a, b, full)
        if found is None:
            if full or not _moving_conditions(f, x):
                return False, None
            # conditions of a Piecewise which move with the parameters at points which are not found
            # (x**2 + y**2 <= 1, whose points exist for |y| <= 1 only): no method on the whole range, which
            # reads the integrand as one analytic function of the parameters (creative telescoping, from the
            # derivatives of the branches, gave 0 for the chord of the unit disc, sympy/sympy#32181 PI5 with
            # sympy/sympy#27358), but the cells of the cylindrical decomposition
            return True, self._piecewise_by_ranges(f, x, a, b)
        points, unplaced, undecided = found
        if undecided:
            if not self.cases or full:
                return False, None
            return True, self._cases(f, x, a, b, [(p, False) for p in undecided], depth)
        if not points:
            piece = self._branch(f, x, a, b, unplaced, full)
            if piece is None or piece == f:
                return False, None
            return False, self.integrate(piece, x, a, b, depth + 1, not full, full)
        return False, self._split_at(f, x, a, b, points, depth, True, unplaced, full)

    def _piecewise_by_ranges(self, f: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[ConditionalValue]:
        """A ``Piecewise`` whose conditions put ``x`` against the
        parameters, defined everywhere (its last condition true): each
        branch integrated over the part of the range where it applies, its
        condition and none before it, by the cylindrical decomposition with
        the parameters first (:func:`~sympy_extras.integrals.regions.integrate_by_ranges`),
        which gives the cases of the parameters; the range taken in both
        orders when the order of its ends is not known. ``None`` when a
        part is not integrated (a condition which is not polynomial, an
        inner integral not found, the time limit)."""
        from .regions import IntegralByRanges, integrate_by_ranges
        if not isinstance(f, Piecewise):
            return None
        pairs = _pairs(f)
        if not pairs or not isinstance(pairs[-1][1], BooleanTrue):
            # (undefined where no condition holds: the value has a condition on the measure of that set)
            return None
        parameters = _sorted_symbols((f.free_symbols | a.free_symbols | b.free_symbols) - {x})
        if not parameters:
            return None
        ranges: list[tuple[Expr, Expr, Expr]] = []
        if self.ask(a >= b) is not True:
            ranges.append((S.One, a, b))
        if self.ask(a <= b) is not True:
            ranges.append((S.NegativeOne, b, a))
        budget = None if settings.timeout is None else settings.timeout / 2
        total: Expr = S.Zero
        earlier: list[Boolean] = []
        for value, condition in pairs:
            where = and_(condition, *[not_(c) for c in earlier])
            earlier.append(condition)
            if isinstance(where, BooleanFalse) or value == 0:
                continue
            for orientation, lower, upper in ranges:
                region = and_(where, gt(x, lower) if lower != -oo else true, lt(x, upper) if upper != oo else true)
                part = attempt(lambda: integrate_by_ranges(value, region, [x], self.assumptions,
                                                           parameters=parameters), budget, native=True)
                if part is None or is_unevaluated(part) or part.has(IntegralByRanges, nan, zoo):
                    return None
                total = total + orientation * part
        return ConditionalValue(total)

    def _signed_form(self, f: Expr, x: Symbol, a: Expr, b: Expr) -> Expr:
        """``f`` with its powers and logarithms split by the signs of
        their factors on ``(a, b)`` when no factor changes sign inside,
        else ``f`` itself: ``(-cos(t))**(2/3)`` on ``(0, pi/2)`` is
        ``(-1)**(2/3)*cos(t)**(2/3)``, which the substitution of the Beta
        integral reads."""
        if not self._nodes(f, x, True):
            return f
        found = self._breakpoints(f, x, a, b, True)
        if found is None or found[0] or found[2]:
            return f
        piece = self._branch(f, x, a, b, found[1], True)
        return f if piece is None else piece

    def _split_branches(self, f: Expr, x: Symbol, a: Expr, b: Expr,
                        depth: int) -> tuple[bool, Optional[ConditionalValue]]:
        """The branches of ``Abs`` and the like, and the square roots of
        squares, before the methods; whether the kinks made the integral
        a question of cases of the parameters, and the value."""
        return self._split_signs(f, x, a, b, depth, False)

    def _split_powers(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """The powers and logarithms of products split over their factors
        of known sign (``sqrt(x*(4 - x))`` as ``sqrt(x)*sqrt(4 - x)`` on
        ``(0, 4)``, ``log(sin(x)/x)`` as ``log(sin(x)) - log(x)`` on
        ``(0, pi/2)``), after the methods which read them whole."""
        return self._split_signs(f, x, a, b, depth, True)[1]

    def _split_singularities(self, f: Expr, x: Symbol, a: Expr, b: Expr,
                             depth: int) -> tuple[bool, Optional[ConditionalValue]]:
        """Whether singularities were found inside the range, or their
        position against an endpoint is a question of cases of the
        parameters (:meth:`_cases`), and the sum of the integrals over the
        pieces between them, or the cases."""
        if f.atoms(*_KINKS):
            return False, None
        placed = self._singular_placement(f, x, a, b)
        if placed is None:
            return False, None
        points, undecided = placed
        if undecided:
            if not self.cases:
                return False, None
            return True, self._cases(f, x, a, b, [(p, True) for p in undecided], depth)
        if not points:
            return False, None
        if not (self.principal_value or self.finite_part or self.regularize) \
                and _pole_of_an_entire_quotient(f, x, points, True):
            # a simple pole of entire/polynomial inside the range, where the
            # numerator is not zero: no value, finite or infinite, but at the
            # zeros of that value (x*sin(a*x)/(x**2 - b**2) over (0, oo) for
            # positive a and b spent 120 s on the pieces)
            return True, None
        return True, self._split_at(f, x, a, b, points, depth, False)

    # -- the cases of the parameters ----------------------------------------

    def _cases(self, f: Expr, x: Symbol, a: Expr, b: Expr, points: Sequence[tuple[Expr, bool]],
               depth: int) -> Optional[ConditionalValue]:
        """The integral for every position of the ``points`` (each with
        whether it is a singularity of ``f`` or a kink) against the
        endpoints which the assumptions do not settle: below both, above
        both, or between them, in either order of the endpoints; the
        combinations the assumptions refute are dropped. Each case is
        integrated under its condition added to the assumptions
        (:meth:`_case_value`), checked numerically at samples of the
        parameters within the case, and the cases with the same value, or
        whose value checks under the other's condition, are joined. The
        value is a ``Piecewise`` of the cases (or the value of a single
        one) under the disjunction of their conditions; ``None`` when no
        case has a finite value (the divergent cases, and those no method
        answers, are for the other branch of the ``Piecewise`` of the
        caller)."""
        from .antiderivative import antiderivative
        if len(points) > _MAX_CASE_POINTS:
            return None
        alternatives = [_positions(p, a, b, singular) for p, singular in points]
        cases: list[tuple[Boolean, list[Expr], bool]] = []
        for combination in product(*alternatives):
            conjuncts: list[Boolean] = []
            for c, _ in combination:
                if isinstance(c, And):
                    conjuncts.extend(to_boolean(part) for part in c.args)
                else:
                    conjuncts.append(c)
            condition = self._reduced([self._squared(c) for c in conjuncts])
            if condition is None:
                continue
            inside = [p for (p, _), (_, position) in zip(points, combination) if position != 0]
            if not (self.principal_value or self.finite_part or self.regularize) \
                    and _pole_of_an_entire_quotient(f, x, inside, False):
                # a pole of entire/polynomial inside, where the numerator is
                # not zero: divergent in the whole case but for the zeros of
                # that value (x*sin(a*x)/(x**2 - b**2) over (0, oo) with real
                # a, b came back unevaluated after 95-190 s, the antiderivative
                # and the methods of each case spent on a divergent integral)
                continue
            cases.append((condition, inside, any(position < 0 for _, position in combination)))
        if not cases:
            return None
        # the antiderivative once for every case (its limits differ)
        known = None if f in self.without_antiderivative else antiderivative(f, x, self.assumptions)
        budget = None if settings.timeout is None else settings.timeout / 4
        results: list[tuple[Boolean, Expr]] = []
        # the condition of the method with each value found (a candidate
        # of another case holds under it alone)
        conditions_of: dict[Expr, Boolean] = {}
        for condition, inside, reversed_ in cases:
            candidates = [(value, conditions_of.get(value, true))
                          for _, value in sorted(results, key=lambda item: _ops(item[1]))]
            found = attempt(lambda: self._case_value(f, x, a, b, inside, reversed_,
                                                     _with(self.assumptions, [condition]), depth, known, candidates),
                            budget, native=True)
            if found is None or found.value.has(oo, -oo, zoo, nan):
                continue
            case = _canonical_relations(and_(condition, found.condition))
            if found.condition is not true and isinstance(case, And):
                # without the conjuncts the others imply ((c <= 0) & (c < 0)
                # & (1/c < 0) for log(Abs(x - c)) over (0, 1))
                reduced = self._reduced([to_boolean(part) for part in
                                         sorted(case.args, key=_ops, reverse=True)])
                if reduced is None:
                    continue
                case = _canonical_relations(reduced)
            case = _strict_where_undefined(case, found.value)
            if settings.numerical_checks and verify_numerically(
                    found.value, f, x, a, b, _with(self.assumptions, [case]), inside=inside) is False:
                continue
            results.append((case, found.value))
            conditions_of.setdefault(found.value, found.condition)
        joined = [(_merged_disjunction(condition), value) for condition, value in self._joined(results, f, x, a, b)]
        if not joined:
            return None
        if len(joined) == 1:
            return ConditionalValue(joined[0][1], joined[0][0])
        # unevaluated: piecewise simplifies a condition given the negation
        # of the earlier ones, and the conditions of the cases must stay
        # those of their disjunction (ConditionalValue.cases reads them back)
        return ConditionalValue(Piecewise(*[(v, c) for c, v in joined]), or_(*[c for c, _ in joined]))

    def _squared(self, condition: Boolean) -> Boolean:
        """A relation ``k*sqrt(u) > e`` (or ``<``, ``>=``, ``<=``) of a
        point against an endpoint, ``k`` a nonzero rational, written
        without the root under the assumptions: ``u > (e/k)**2`` when
        ``e/k`` is known nonnegative, ``true`` or ``false`` when it is
        known negative (the root real, the point placed being real);
        any other condition as it is. The samples of the parameters
        satisfy polynomial relations (the bug: the case ``sqrt(c) > 1`` of
        ``1/(x**2 - c)`` over ``(0, 1)`` had no samples, and its value no
        check)."""
        if not isinstance(condition, (Lt, Le, Gt, Ge)):
            return condition
        lhs, rhs = condition.lhs, condition.rhs
        for side, other, flipped in ((lhs, rhs, False), (rhs, lhs, True)):
            k, root = side.as_coeff_Mul()
            if not (isinstance(root, Pow) and root.exp == S.Half and isinstance(k, Rational) and k.is_zero is False) \
                    or other.has(root):
                continue
            # side rel other, side = k*sqrt(u): sqrt(u) rel' other/k
            bound = other / k
            greater = isinstance(condition, (Gt, Ge)) != flipped
            if k.is_negative:
                greater = not greater
            strict = isinstance(condition, (Gt, Lt))
            u = root.base
            if self.ask(bound < 0) is True:
                return true if greater else false
            if self.ask(bound >= 0) is not True:
                return condition
            square = bound**2
            if greater:
                return gt(u, square) if strict else ge(u, square)
            return lt(u, square) if strict else le(u, square)
        return condition

    def _reduced(self, conjuncts: Sequence[Boolean]) -> Optional[Boolean]:
        """The conjunction of the conditions without those which follow
        from the others and the assumptions (``c > 0`` next to ``c > 1``),
        or ``None`` when the conjunction is unsatisfiable under the
        assumptions (``c < 0`` next to ``c > 1``), both by the SAT solver
        with the theory of the reals (:func:`~sympy_extras.assumptions.sat.satisfiable`,
        which :func:`ask` on a conjunction without assumptions leaves
        undecided, and which answers in half its time)."""
        kept = list(conjuncts)
        # a conjunct refuted on its own: the SAT solver leaves the
        # relations of a radical undecided (the bug: 1/(x**2 - c) over (0,
        # 1) with c > 0 had a case under sqrt(c) < 0, which never holds,
        # with no sample to check its value at), where ask decides them
        if any(self.ask(part) is False for part in kept):
            return None
        if satisfiable(and_(*kept), self.assumptions) is False:
            return None
        for part in list(kept):
            others = [q for q in kept if q != part]
            related: set[Symbol] = set()
            for q in others + _items(self.assumptions):
                related |= q.free_symbols
            if not part.free_symbols & related:
                # nothing relates the part to the others: not implied
                continue
            if satisfiable(not_(part), _with(self.assumptions, others)) is False:
                kept.remove(part)
        return and_(*kept)

    def _case_value(self, f: Expr, x: Symbol, a: Expr, b: Expr, inside: Sequence[Expr], reversed_: bool,
                    assumptions: Assumptions, depth: int, known: Optional[Expr],
                    candidates: Sequence[tuple[Expr, Boolean]]) -> Optional[ConditionalValue]:
        """The integral in one case, under its assumptions. A point
        ``inside`` the range (the endpoints in their order of the case)
        at which the ``known`` antiderivative has an infinite one-sided
        limit makes the integral divergent: ``None`` at once. Otherwise
        the values of the earlier cases (``candidates``, the simplest
        first, each with the condition under which it was found) are
        tried, each accepted under its condition when it agrees with the
        quadrature at samples of the parameters within the case and the
        condition (``-log(a) + log(b)`` for ``1/x`` holds for negative
        ``a`` and ``b`` too); then SymPy's
        ``integrate``, checked the same way; then the antiderivative with
        limits on each piece between the points inside; then every method
        on the whole range."""
        from .antiderivative import one_sided_limit, real_logarithms
        if inside and f.is_rational_function(x):
            # a pole of a rational integrand inside the range: divergent,
            # decided at once (the bug: 1/((x - a)*(x - b)) over (0, 1)
            # with a < b spent the time of the finite cases on the limits
            # of an antiderivative whose logarithms had unsimplified
            # arguments, and came back unevaluated)
            denominator = cancel(f).as_numer_denom()[1]
            if any(cancel(_subs(denominator, x, s)) == 0 for s in inside):
                return None
        integrator = _Integrator(assumptions, self.parametric, self.principal_value, self.finite_part,
                                 self.regularize, cases=False)
        lower, upper = (b, a) if reversed_ else (a, b)
        ordered = integrator._place(list(inside), lower, upper)
        if ordered is not None and ordered[0] and known is not None:
            real = real_logarithms(known, x)
            for s in ordered[0]:
                for side in ('-', '+'):
                    if one_sided_limit(real, x, s, side, assumptions) in (oo, -oo):
                        return None
        for candidate, holds in candidates:
            # (under the condition of the method which found it: the value
            # of x**a/(x + b) over (0, 1) for a > -1 and b > 0 was taken
            # for b < -1 with no condition on a, the samples a <= -1, where
            # the integral diverges, checking nothing, and it was a finite
            # value of the divergent integral at a = -3/2, b = -2)
            under = assumptions if holds is true else _with(assumptions, [holds])
            if settings.numerical_checks \
                    and verify_numerically(candidate, f, x, a, b, under, samples=3, inside=inside) is True:
                return ConditionalValue(candidate, holds)
        if not inside and f.atoms(*_KINKS):
            # no kink inside the range in this case: the integrand on its
            # branch there (log(Abs(x - c)) is log(x - c) over (0, 1) for
            # c <= 0, which SymPy integrates at once, where it spent the
            # budget of the case on the absolute value)
            kinks = integrator._kink_placement(f, x, lower, upper)
            if kinks is not None and not kinks[0] and not kinks[1]:
                branch = integrator._branch(f, x, lower, upper)
                if branch is not None:
                    f = branch
        found = integrator._last(f, x, a, b, depth)
        if found is not None and not found.value.has(Piecewise):
            return found
        if ordered is not None and not ordered[1] and known is not None:
            # the antiderivative on the pieces, when there is one: sought
            # again on every piece of every case, it took the budget of the
            # cases (the bug: log(Abs(x - c)) over (0, 1) came back with
            # the case c >= 1 only)
            bounds = [lower] + ordered[0] + [upper]
            total: Optional[ConditionalValue] = ConditionalValue(S.Zero)
            for lo, hi in zip(bounds[:-1], bounds[1:]):
                piece = integrator._antiderivative(f, x, lo, hi, depth, known=known)
                if piece is not None and piece.value.has(oo, -oo, zoo, nan):
                    return None
                total = None if piece is None or total is None else total.add(piece)
            if total is not None:
                return total.scaled(S.NegativeOne) if reversed_ else total
        return integrator.integrate(f, x, a, b, depth)

    def _joined(self, results: Sequence[tuple[Boolean, Expr]], f: Expr, x: Symbol, a: Expr,
                b: Expr) -> list[tuple[Boolean, Expr]]:
        """The cases with equal values joined under the disjunction of
        their conditions, the simplest value first: a case joins an
        earlier one when the values are the same expression, or when the
        earlier value agrees with the quadrature at samples of the
        parameters within the case (``-log(a) + log(b)`` for ``1/x`` over
        ``(a, b)`` holds for negative ``a`` and ``b`` too, where the case
        found ``-log(-a) + log(-b)``); failing that, the earlier cases
        join a later one whose value agrees within each of them (the value
        ``-a*log(Abs(a**2)) + ...`` of ``log(x**2)`` over ``(a, b)`` for
        endpoints of opposite signs holds for the endpoints of one sign,
        whose simpler values hold there only)."""
        joined: list[tuple[list[Boolean], Expr]] = []

        def agrees(value: Expr, condition: Boolean) -> bool:
            return settings.numerical_checks and verify_numerically(
                value, f, x, a, b, _with(self.assumptions, [condition]), samples=3) is True

        for condition, value in sorted(results, key=lambda item: (_ops(item[1]), str(item[1]))):
            for i, (earlier, candidate) in enumerate(joined):
                if candidate == value or agrees(candidate, condition):
                    joined[i] = (earlier + [condition], candidate)
                    break
            else:
                joined.append(([condition], value))
        # the later values over the earlier cases, each case checked
        merged: list[tuple[list[Boolean], Expr]] = []
        for conditions, value in reversed(joined):
            for i, (later, candidate) in enumerate(merged):
                if all(agrees(candidate, c) for c in conditions):
                    merged[i] = (later + conditions, candidate)
                    break
            else:
                merged.append((conditions, value))
        return [(or_(*conditions), value) for conditions, value in reversed(merged)]

    # -- the methods on a plain piece ---------------------------------------

    def _finish(self, found: Optional[ConditionalValue]) -> Optional[ConditionalValue]:
        if found is None or found.value.has(zoo, nan):
            return None
        condition = decide(found.condition, self.assumptions)
        if condition is None:
            return None
        return ConditionalValue(found.value, condition)

    def _mellin_on(self, g: Expr, t: Symbol, cutoff: Optional[str]) -> Optional[ConditionalValue]:
        """The Marichev–Adamchik method on ``g``, tried as it is and
        expanded."""
        for candidate in _forms(g, t, self.assumptions):
            found = mellin_integrate(candidate, t, self.assumptions, cutoff, self.regularize)
            if found is not None:
                self.continued = True
                return found
        return None

    def _canonical(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """The Marichev–Adamchik method on the ranges it works on."""
        t = _fresh('t', positive=True)
        if a == 0 and b == oo:
            found = self._mellin_on(_subs(f, x, t), t, None)
            if found is None and f.has(Exp):
                found = self._exponential_substitution(f, x, a, b)
            if found is None:
                found = self._series_mellin(_subs(f, x, t), t)
            return self._finish(found)
        if a == 0 and b == 1:
            return self._finish(self._mellin_on(_subs(f, x, t), t, 'lower'))
        if a == 1 and b == oo:
            return self._finish(self._mellin_on(_subs(f, x, t), t, 'upper'))
        if a == -oo and b == oo and f.has(Exp):
            return self._finish(self._exponential_substitution(f, x, a, b))
        return None

    def _mapped(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """Other ranges mapped linearly onto `(0, oo)` and `(0, 1)`, and
        the real line cut at 0."""
        t = _fresh('t', positive=True)
        if a == -oo and b == oo:
            right = self.integrate(f, x, S.Zero, oo, depth + 1, False, True)
            if right is None:
                return None
            left = self.integrate(f, x, -oo, S.Zero, depth + 1, False, True)
            if left is None:
                return None
            total = left.add(right)
            # halves which hold on disjoint regions (the bug: the halves of
            # exp(-(x - mu)**2/(2*sigma**2)) hold for mu < 0 and mu > 0,
            # |arg(-mu/sigma**2)| < pi/2 and |arg(mu/sigma**2)| < pi/2,
            # and their sum, undefined at mu = 0, cancelled to 0 under the
            # conjunction, which no sample could check)
            parameters = _sorted_symbols((f.free_symbols | total.condition.free_symbols) - {x})
            if _holds_nowhere(total.condition, parameters, self.assumptions):
                return None
            return total
        if a == -oo:
            return self.integrate(_subs(f, x, b - t), t, S.Zero, oo, depth + 1, False, True)
        if b == oo:
            if a == 0:
                return None
            return self.integrate(_shift(f, x, t, a), t, S.Zero, oo, depth + 1, False, True)
        if a == 0:
            if b == 1:
                return None
            # (0, b): x = b t
            if self.ask(b > 0) is not True:
                return None
            g = _subs(f, x, b * t) * b
            return self.integrate(g, t, S.Zero, S.One, depth + 1, False, True)
        # (a, b): x = a + (b - a) t, and reflected, x = b - (b - a) t, when
        # that fails: the singular end of log(-x)/sqrt(1 - x**2) over
        # (-1, 0) is at 0, which the reflection sends to t = 0 where the
        # Mellin method reads it
        length = b - a
        g = _subs(f, x, a + length * t) * length
        found = self.integrate(g, t, S.Zero, S.One, depth + 1, False, True)
        if found is not None:
            return found
        g = _subs(f, x, b - length * t) * length
        return self.integrate(g, t, S.Zero, S.One, depth + 1, False, True)

    def _series_mellin(self, g: Expr, t: Symbol) -> Optional[ConditionalValue]:
        """``Integral(g, (t, 0, oo))`` as the Mellin transform at ``s = 1``
        found by Ramanujan's master theorem or the method of brackets
        (:mod:`.brackets`), for factors outside the table."""
        from .brackets import mellin_transform_series
        s = _fresh('s')
        found = mellin_transform_series(g, t, s)
        if found is None:
            return None
        transform = found.transform
        value = _subs(transform, s, S.One)
        if value.has(nan, zoo, oo, -oo):
            limited = attempt(lambda: limit(transform, s, S.One), settings.timeout, native=True)
            # (an unevaluated limit is no value: the integral of
            # sin(a*x)*sin(b*x)/x over (0, oo) was the Limit of a Piecewise
            # in the transform's variable at 1, whose evaluation for
            # |a| > |b| had -I*pi/2 besides log((a + b)/(a - b))/2)
            if limited is None or limited.has(nan, zoo, oo, -oo, Limit) or limited.has(s):
                return None
            value = limited
        lower, upper = found.strip
        parts: list[Boolean] = []
        if lower != -oo:
            parts.append(lower < 1)
        if upper != oo:
            parts.append(upper > 1)
        self.continued = True
        return ConditionalValue(value, and_(*parts, found.condition))

    def _exponential_substitution(self, f: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[ConditionalValue]:
        """``t = exp(c x)`` for an integrand in ``exp(c_i x)`` with all
        ``c_i`` integer multiples of ``c``: the real line becomes
        ``(0, oo)``, and ``(0, oo)`` becomes ``(0, 1)`` with ``c < 0``."""
        c = _exponential_generator(f, x, negative=(a == 0))
        if c is None:
            return None
        u = _fresh('u', positive=True)
        g = _denest(_powers_of_logarithms(_subs(f, x, log(u) / c) / (c * u), u), self.assumptions)
        if g.has(log(u)) and not _log_powers_only(g, u):
            return None
        negative = c.is_negative is True
        if a == 0:
            cutoff = 'lower' if negative else 'upper'
            found = self._mellin_on(g, u, cutoff)
            return None if found is None else found.scaled(S.NegativeOne if negative else S.One)
        found = self._mellin_on(g, u, None)
        return None if found is None else found.scaled(S.NegativeOne if negative else S.One)

    def _inversion(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """``x = 1/u`` between ``(1, oo)`` and ``(0, 1)``."""
        if (a, b) not in ((S.One, oo), (S.Zero, S.One)):
            return None
        u = _fresh('u', positive=True)
        g = _denest(_subs(f, x, 1 / u) / u**2, self.assumptions)
        cutoff = 'lower' if b == oo else 'upper'
        found = self._finish(self._mellin_on(g, u, cutoff))
        if found is None and b == oo:
            # the other methods on (0, 1), where the Mellin transform is not found: log(t)/(t**2 - 1)
            # over (1, oo) is log(u)/(u**2 - 1) over (0, 1), pi**2/8 (it came back unevaluated, and
            # with it the integral over (0, oo), cut at the removable singularity 1)
            found = self.integrate(g, u, S.Zero, S.One, depth + 1, False, True)
        return found

    def _trigonometric(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """Trigonometric integrands over ranges with endpoints at multiples
        of ``pi/2``: cut into quarter periods, each mapped onto
        ``(0, pi/2)`` and integrated as a Beta integral through
        ``x = asin(sqrt(u))``."""
        if not _has_trigonometric(f) or a in (-oo, oo) or b in (-oo, oo):
            return None
        ka, kb = _quarter(a), _quarter(b)
        if ka is None or kb is None:
            return None
        if kb - ka > 1:
            t = _fresh('t')
            total = ConditionalValue(S.Zero)
            for k in range(ka, kb):
                piece = self.integrate(_subs(f, x, t + k * pi / 2), t, S.Zero, pi / 2, depth + 1, False, True)
                if piece is None:
                    return None
                total = total.add(piece)
            return total
        if ka != 0:
            t = _fresh('t')
            return self.integrate(_subs(f, x, t + ka * pi / 2), t, S.Zero, pi / 2, depth + 1, False, True)
        u = _fresh('u', positive=True)
        f = self._signed_form(f, x, S.Zero, pi / 2)
        g = _arcsine_substitution(f, x, u) / (2 * sqrt(u) * sqrt(1 - u))
        g = _denest(g, self.assumptions)
        # and after the substitution: -log(cos(x)) is -log(sqrt(1 - u)),
        # which is -log(1 - u)/2 on (0, 1)
        g = self._signed_form(g, u, S.Zero, S.One)
        if g.has(Asin):
            return None
        found = self._finish(self._mellin_on(g, u, 'lower'))
        if found is not None:
            return found
        # the other methods on the substituted form: -log(1 - u)/(4*u), from
        # log(1/cos(x))*cos(x)/sin(x), has a dilogarithm antiderivative
        return self.integrate(g, u, S.Zero, S.One, depth + 1, False, True)

    def _mean_value(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """A trigonometric integrand over whole periods as `2 pi k` times
        the constant Laurent coefficient of its form in ``exp(I x)``
        (:mod:`.periodic`)."""
        from .periodic import mean_value_integral
        if not _has_trigonometric(f) or a in (-oo, oo) or b in (-oo, oo):
            return None
        return self._finish(mean_value_integral(f, x, a, b, self.assumptions))

    def _residues(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        from .residues import residue_integral
        return self._finish(residue_integral(f, x, a, b, self.assumptions))

    def _partial_period(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        from .residues import partial_period_integral
        found = self._finish(partial_period_integral(f, x, a, b, self.assumptions))
        if found is not None and depth == 0:
            self.cases_found = True
        return found

    def _real_parts(self, condition: Boolean) -> Boolean:
        """SymPy's conditions with ``re(p)`` replaced by ``p`` and ``im(p)``
        by 0 for the parameters known to be real."""
        replacement: dict[Basic, Basic] = {}
        for node in condition.atoms(Re, Im):
            p = node.args[0]
            if isinstance(p, Symbol) and (p.is_extended_real or self.ask(element(p, Reals)) is True):
                replacement[node] = p if isinstance(node, Re) else S.Zero
        return to_boolean(condition._xreplace_evaluated(replacement)) if replacement else condition

    def _radicals(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """``x**n * Q**(m/2)`` with ``Q`` quadratic (:mod:`.radicals`): the
        real antiderivative of the table evaluated at the endpoints, cheap
        and early, before the methods which spend the budget on the sums
        of radicals the cells of a region leave (the bug: the slices of
        the cylinders reached the antiderivative route, the last one, with
        no time left)."""
        from .radicals import quadratic_radical_antiderivative
        if a.has(x) or b.has(x):
            return None
        between = self._radical_between_ends(f, x, a, b)
        if between is not None:
            return between
        if quadratic_radical_antiderivative(f, x) is None:
            return None
        # under a quarter of the time limit: the Euler substitutions give
        # antiderivatives in arctangents of radicals whose discontinuities
        # can take seconds to place (sqrt(1 - x**2)/(x**2 + 1) over (-1, 1),
        # which another route has in a second)
        return self._under_budget(lambda: self._antiderivative(f, x, a, b, depth), 4)

    def _radical_between_ends(self, f: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[ConditionalValue]:
        """A polynomial with the square root of a quadratic between ends
        with parameters (:mod:`.quadraticradicals`), when the assumptions
        prove every sign its form depends on
        (:meth:`_has_one_radical_form`): the form is then the one at any
        sample (the bug: ``2*sqrt(1 - x**2 - y**2)`` for ``y`` from 0 to
        ``sqrt(1 - x**2)`` and ``0 < x < 1`` had a value with logarithms at
        complex numbers after the general antiderivative, which is not
        integrated in ``x``: a quarter of the unit ball took two
        minutes)."""
        from .quadraticradicals import quadratic_radical_integral
        if not settings.numerical_checks or not (a.free_symbols or b.free_symbols):
            return None
        if not self._has_one_radical_form(f, x, a, b):
            return None
        parameters = _sorted_symbols((f.free_symbols | a.free_symbols | b.free_symbols) - {x})
        sample = _sample_values(parameters, self.assumptions, random.Random(str((f, a, b))))
        if sample is None:
            return None
        value = attempt(lambda: quadratic_radical_integral(f, x, a, b, sample), 1.0, native=True)
        if value is None or verify_numerically(value, f, x, a, b, self.assumptions) is not True:
            return None
        return self._finish(ConditionalValue(value))

    def _has_one_radical_form(self, f: Expr, x: Symbol, a: Expr, b: Expr) -> bool:
        """Whether the signs which :func:`quadratic_radical_integral`
        reads at a sample are the same for all the parameters under the
        assumptions: ``f`` is a polynomial times half-integer powers of
        polynomials ``u`` of degree one, or of degree two and concave,
        nonnegative at both ends and so on the whole range; the product
        of the ``u`` has a leading coefficient of one sign, and its
        derivative one sign at an end with a root."""
        if a in (oo, -oo) or b in (oo, -oo) or self.ask(a <= b) is not True:
            return False
        product: Expr = Integer(1)
        for part in Mul.make_args(f):
            if part.is_polynomial(x):
                continue
            if not isinstance(part, Pow) or not isinstance(part.exp, Rational) or part.exp.q != 2:
                return False
            u = expand(part.base)
            if not u.is_polynomial(x) or u.diff(x, 3) != 0:
                return False
            bend = expand(u.diff(x, 2))
            if bend != 0 and self.ask(bend < 0) is not True:
                return False
            if any(self.ask(expand(_subs(u, x, end)) >= 0) is not True for end in (a, b)):
                return False
            product = product * u
        product = expand(product)
        if not product.has(x) or product.diff(x, 3) != 0:
            return False
        signs = [expand(product.diff(x, 2))]
        signs.extend(expand(_subs(product.diff(x), x, end)) for end in (a, b) if not end.is_rational_function())
        return all(e == 0 or self.ask(e > 0) is True or self.ask(e < 0) is True for e in signs)

    def _arctangent_pairs(self, f: Expr, x: Symbol, a: Expr, b: Expr) -> Expr:
        """``atan(u) + atan(1/u)`` written ``pi/2`` where ``u`` is positive
        on the range (``-pi/2`` where negative): ``(atan(x**(1/3)) +
        atan(x**(-1/3)))*log(x)/(x**2 + 1)`` over ``(0, oo)`` is
        ``pi/2*log(x)/(x**2 + 1)``, which is 0 (Maxima's ``rtestint`` 75).
        On a finite range ``atan(1/u)`` alone, ``u`` a polynomial of one
        sign there, is written ``pi/2 - atan(u)`` (``-pi/2 - atan(u)``)."""
        if not f.has(Atan):
            return f
        sign_: Optional[int] = None
        if self.ask(a >= 0) is True:
            sign_ = 1
        elif self.ask(b <= 0) is True:
            sign_ = -1
        if sign_ is None:
            return f
        orientation = sign_
        signed = _fresh(x.name, positive=True)

        def pairs(node: Basic) -> Basic:
            terms = [as_expr(term) for term in node.args]
            for i, first in enumerate(terms):
                if not isinstance(first, Atan) or not first.has(x):
                    continue
                u = as_expr(first.args[0])
                for j, second in enumerate(terms):
                    if j <= i or not isinstance(second, Atan):
                        continue
                    v = as_expr(second.args[0])
                    if cancel(u * v - 1) != 0:
                        continue
                    positive = _subs(u, x, orientation * signed).is_positive
                    if positive is None:
                        continue
                    rest = [term for k, term in enumerate(terms) if k not in (i, j)]
                    return add(*rest, pi / 2 if positive else -pi / 2)
            return node

        paired = as_expr(f.replace(lambda node: isinstance(node, Add) and node.has(Atan), pairs))
        if a in (-oo, oo) or b in (-oo, oo):
            return paired

        def reciprocal(node: Basic) -> bool:
            argument = node.args[0] if isinstance(node, Atan) else None
            return isinstance(argument, Pow) and argument.exp == -1 and argument.base.has(x) \
                and argument.base.is_polynomial(x) is True

        def complement(node: Basic) -> Basic:
            # (known bugs, batch 31) atan(1/u) of a polynomial u of one sign on a finite range: pi/2 - atan(u) (or
            # -pi/2 - atan(u)), bounded terms which the antiderivatives take at once: atan(1/x) over (0, 1), the
            # case c = 0 of atan(1/(x - c)), spent 10 s on the Mellin route, beyond the budget of the case
            argument = node.args[0]
            if not isinstance(argument, Pow):
                return node
            u = argument.base
            inside = _subs(u, x, orientation * signed)
            if inside.is_positive is True:
                return pi / 2 - atan(u)
            if inside.is_negative is True:
                return -pi / 2 - atan(u)
            return node

        return as_expr(paired.replace(reciprocal, complement))

    def _quick_antiderivative(self, f: Expr, x: Symbol, a: Expr, b: Expr,
                              depth: int) -> Optional[ConditionalValue]:
        """The antiderivative route early, for the shapes it answers at
        once (a polynomial in elementary functions of linear arguments,
        with a ``log(x)`` factor by parts): ``u**3*exp(-u)*log(u)`` over
        ``(sqrt(x), oo)`` in two seconds, where the mapped range spent
        seven on the shifted form first."""
        from .antiderivative import by_parts_shape, quick_shape
        if a.has(x) or b.has(x) or not quick_shape(f, x):
            return None
        if (a in (-oo, oo) or b in (-oo, oo)) and not by_parts_shape(f, x):
            # a polynomial in exponentials over an infinite range is a
            # Laplace transform, which the Mellin routes settle with their
            # conditions; the limits at infinity of the antiderivative
            # spent the budget on Maxima's specint 32 first
            return None
        return self._under_budget(lambda: self._generic_antiderivative(f, x, a, b, depth), 4)

    def _generic_antiderivative(self, f: Expr, x: Symbol, a: Expr, b: Expr,
                                depth: int) -> Optional[ConditionalValue]:
        """The antiderivative route on the generic branch of an
        antiderivative with cases at isolated values of the parameters
        (``x/2 - Piecewise((x, Eq(b, 0)), (sin(2*b*x)/(2*b), True))/2`` for
        ``sin(b*x)**2``): the definite driver writes the cases of the
        integral at those values itself. The bug: the branch could not be
        selected, the methods spent 5 s on the Mellin route of the quarter
        periods of ``sin(b*x)**2`` over ``(0, pi)``, and the case ``a = b``
        of ``sin(a*x)*sin(b*x)`` missed its budget."""
        from .antiderivative import antiderivative, generic_antiderivative
        if a.has(x) or b.has(x):
            return None
        F = antiderivative(f, x, self.assumptions, False)
        if F is None:
            return None
        generic = generic_antiderivative(F, x)
        if generic == F:
            return self._antiderivative(f, x, a, b, depth, known=F)
        # the limits under the assumptions write the cases of the
        # parameters again (nan at b = 0): the values at the endpoints, as
        # the last method takes them, checked numerically
        found = self._evaluated_antiderivative(generic, f, x, a, b)
        if found is None or found.value.has(oo, -oo):
            return None
        if settings.numerical_checks and verify_numerically(found.value, f, x, a, b, self.assumptions) is not True:
            return None
        hidden = self._hidden_isolated_values(F, found.value, f, x, a, b)
        if hidden is None:
            return None
        if hidden:
            found = ConditionalValue(Piecewise(*hidden, (found.value, true)), found.condition)
        return self._finish(found)

    def _hidden_isolated_values(self, F: Expr, value: Expr, f: Expr, x: Symbol, a: Expr,
                                b: Expr) -> Optional[list[tuple[Expr, Boolean]]]:
        """The cases of the isolated values of the parameters which the
        generic branch of the antiderivative ``F`` drops and at which the
        generic ``value`` of the integral is defined, so that the driver,
        which looks for the points where the value is undefined, does not
        find them; each from ``F`` at its point. Under the flags of an
        integer parameter the value can lose its singular points
        (``-4*sin(pi*n)/(n*(n**2 - 4))`` is ``0``). ``None`` when the
        integral at such a point is not found. The bug: the integral of
        ``sin(x)**2*cos(n*x)`` over ``(-pi, pi)`` for a positive integer
        ``n`` was ``0``, without its value ``-pi/2`` at ``n = 2``, and the
        Fourier series of ``sin(x)**2`` had no terms but its constant."""
        parameters = _sorted_symbols(F.free_symbols - {x})
        points: list[Point] = []
        for node in F.atoms(Piecewise):
            found = equality_points(as_expr(node), parameters)
            first = node.args[0]
            if len(node.args) == 2 and isinstance(first, ExprCondPair) and isinstance(first.cond, Ne):
                # (the form of the rules for a single value,
                # Piecewise((generic, Ne(n, 2)), (special, True)))
                point = condition_point(eq(first.cond.lhs, first.cond.rhs))
                if point and set(point) <= set(parameters):
                    found.append(point)
            for point in found:
                if point not in points:
                    points.append(point)
        cases: list[tuple[Expr, Boolean]] = []
        for point in points:
            if point_assumptions(point, self.assumptions) is None or undefined_at(value, point):
                continue
            g = _xr(f, point)
            at = self._evaluated_antiderivative(_xr(F, point), g, x, _xr(a, point), _xr(b, point))
            if at is None or at.condition is not true or at.value.has(oo, -oo, nan, zoo):
                return None
            if settings.numerical_checks and \
                    verify_numerically(at.value, g, x, _xr(a, point), _xr(b, point), self.assumptions) is not True:
                return None
            if at.value != _xr(value, point):
                cases.append((at.value, point_condition(point)))
        return cases

    def _antiderivative(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int,
                        late: bool = False, known: Optional[Expr] = None) -> Optional[ConditionalValue]:
        """An antiderivative evaluated by one-sided limits at the
        endpoints and at its discontinuities (:mod:`.antiderivative`):
        by the exact methods first, by the heuristics ``late``, or the one
        ``known`` already."""
        from .antiderivative import antiderivative_integral
        if a.has(x) or b.has(x):
            return None
        if known is None and not late and f in self.without_antiderivative:
            # the cases of the parameters looked for it under the same
            # assumptions, an eighth of the time limit ago (the bug: the
            # search which failed for the regions of log(t**2 + a)/(t**2 +
            # b) over (0, oo) was made again here, four seconds each)
            return None
        found = antiderivative_integral(f, x, a, b, self.assumptions, late, known)
        if found is None:
            return None
        if found.value in (oo, -oo):
            # a divergence to a signed infinity, from an infinite one-sided
            # limit of the antiderivative: refused when the quadrature
            # converges (a wrong antiderivative, a branch cut taken for a
            # pole), kept otherwise
            if settings.numerical_checks and _quadrature_converges(f, x, a, b, self.assumptions):
                return None
            return self._finish(found)
        if settings.numerical_checks and verify_numerically(found.value, f, x, a, b, self.assumptions) is not True:
            # the antiderivatives sometimes hold for positive parameters
            # or principal branches only: kept when confirmed numerically
            return None
        return self._finish(found)

    def _radical_substitution(self, f: Expr, x: Symbol, a: Expr, b: Expr,
                              depth: int) -> Optional[ConditionalValue]:
        """``u = q(x)**(1/n)`` for the radical ``q(x)**(k/n)`` of ``f``, ``q``
        a polynomial of degree at most two, nonnegative and monotone on
        the range: ``x**(1/3)`` and ``x**(2/3)`` become ``u`` and ``u**2``
        with ``x = u**3``, ``sqrt(z + 1)/(z**2 + 1)`` a rational function of
        ``u = sqrt(z + 1)``, ``z*sqrt(sqrt(z**2 - 1) + 1)`` over ``(1,
        sqrt(2))`` is ``u*sqrt(u + 1)`` over ``(0, 1)`` for ``u = sqrt(z**2
        - 1)``. Taken when the integrand has fewer radicals in ``u`` than
        in ``x``."""
        if isinstance(f, Add):
            # a sum is integrated term by term instead: the substitution
            # in log(z**(1/3) + 1) - acoth(sqrt(z) - 1) took the budget the
            # terms had their values under
            return None
        found = _radical_base(f, x)
        if found is None:
            return None
        q, n = found
        u = _fresh('u', positive=True)
        inverse = self._radical_inverse(q, n, x, u, a, b)
        if inverse is None:
            return None
        x_u, lower, upper = inverse
        # the logarithms expanded for the positive u: log(u**2) is 2*log(u),
        # which the antiderivative route reads at once
        g = _denest(expand_log(_subs(f, x, x_u) * x_u.diff(u)), self.assumptions)
        if g.has(x) or len(_radical_bases(g, u)) >= len(_radical_bases(f, x)):
            return None
        return self._under_budget(lambda: self.integrate(g, u, lower, upper, depth + 1, False, True))

    def _under_budget(self, compute: Callable[[], Optional[ConditionalValue]],
                      share: int = 2) -> Optional[ConditionalValue]:
        """``compute()`` under the time limit divided by ``share``: the
        integral in the new variable of a substitution must not spend the
        whole budget (``u = z**(1/6)`` for ``log(z**(1/3) + 1) -
        acoth(sqrt(z) - 1)`` over ``(1, 2)`` did, where the sum term by
        term had the value)."""
        budget = None if settings.timeout is None else settings.timeout / share
        return attempt(compute, budget, native=True)

    def _radical_inverse(self, q: Expr, n: int, x: Symbol, u: Symbol, a: Expr,
                         b: Expr) -> Optional[tuple[Expr, Expr, Expr]]:
        """``x`` in ``u = q(x)**(1/n)`` on ``(a, b)``, and the range of ``u``;
        ``None`` when ``q`` is not known nonnegative and monotone there."""
        coefficients = _coefficients(q, x)
        if coefficients is None:
            return None
        if len(coefficients) == 2:
            p, r = coefficients[1], coefficients[0]
            ends: list[Expr] = []
            for end in (a, b):
                if end in (oo, -oo):
                    if self.ask(p * end > 0) is not True:
                        return None
                    ends.append(oo)
                    continue
                value = _subs(q, x, end)
                if self.ask(value >= 0) is not True:
                    return None
                ends.append(_simplest_root(value**_rational(1, n)))
            return (u**n - r) / p, ends[0], ends[1]
        if len(coefficients) != 3 or n != 2 or not (a.is_number and b.is_number):
            return None
        # the range on one side of the vertex, where q is monotone, and
        # the branch of the inverse which takes a sample point back
        A, B, C = coefficients[2], coefficients[1], coefficients[0]
        vertex = -B / (2 * A)
        if not (self.ask(a >= vertex) is True or self.ask(b <= vertex) is True):
            return None
        ends = []
        for end in (a, b):
            if end in (oo, -oo):
                if self.ask(A > 0) is not True:
                    return None
                ends.append(oo)
                continue
            value = _subs(q, x, end)
            if self.ask(value >= 0) is not True:
                return None
            ends.append(sqrt(value))
        sample = self._sample(a, b)
        for sign_ in (S.One, S.NegativeOne):
            x_u = (-B + sign_ * sqrt(B**2 - 4 * A * (C - u**2))) / (2 * A)
            back = _subs(x_u, u, sqrt(_subs(q, x, sample)))
            if self.ask(eq(back, sample)) is True:
                return x_u, ends[0], ends[1]
        return None

    def _completed_square(self, f: Expr, x: Symbol, a: Expr, b: Expr,
                          depth: int) -> Optional[ConditionalValue]:
        """``u = x + c`` for a radical of a quadratic ``(x + c)**2 - d``
        with a linear term: ``exp(-s*t)*besselj(0, a*sqrt(t**2 + 2*k*t))``
        over ``(0, oo)`` is ``exp(s*k)*exp(-s*u)*besselj(0, a*sqrt(u**2 -
        k**2))`` over ``(k, oo)``, a table entry."""
        if isinstance(f, Add) or (a not in (-oo, oo) and b not in (-oo, oo)):
            # a finite range is mapped onto (0, 1) instead, where the
            # Mellin method reads log(x)/sqrt(4*x - x**2) over (0, 4)
            return None
        found = _radical_base(f, x)
        if found is None:
            return None
        q, _ = found
        coefficients = _coefficients(q, x)
        if coefficients is None or len(coefficients) != 3:
            return None
        A, B = coefficients[2], coefficients[1]
        if B == 0:
            return None
        c = B / (2 * A)
        u = _fresh('u', real=True)
        g = expand(_subs(f, x, u - c))
        g = as_expr(g.replace(lambda node: isinstance(node, Pow) and node.has(u),
                              lambda node: expand(as_expr(node.args[0]))**as_expr(node.args[1])))
        lower = a + c if a not in (-oo, oo) else a
        upper = b + c if b not in (-oo, oo) else b
        return self._under_budget(lambda: self.integrate(g, u, lower, upper, depth + 1, False, True))

    def _tangent_substitution(self, f: Expr, x: Symbol, a: Expr, b: Expr,
                              depth: int) -> Optional[ConditionalValue]:
        """``t = tan(k*x)`` on a range inside ``(-pi/2, pi/2)/k``, where the
        cosine is positive, and ``t = tan(k*x/2)`` on one inside ``(-pi,
        pi)/k`` (Weierstrass), for an integrand in trigonometric functions
        of ``k*x`` (the arguments expanded first): the integrand becomes
        algebraic in ``t`` over ``(tan(k*a), tan(k*b))``, ``sqrt(tan(x))``
        over ``(0, 1)`` is ``sqrt(t)/(1 + t**2)`` over ``(0, tan(1))`` and
        ``sqrt(tan(x) + sec(x))*sec(x)`` over ``(0, pi/4)`` is
        ``2/(sqrt(1 + t)*(1 - t)**(3/2))`` over ``(0, sqrt(2) - 1)``."""
        if isinstance(f, Add) or not _has_trigonometric(f) or a in (-oo, oo) or b in (-oo, oo):
            return None
        # a rational function of the trigonometric functions has an
        # antiderivative by the trigonometric method, in a better form
        # (-2*log(cos(x))/39 for tan(39*x/2), where the substitution gives
        # log(tan(x)**2 + 1)/39)
        placeholders: dict[Basic, Basic] = {}
        names: list[Symbol] = []
        for node in f.atoms(*_TRIGONOMETRIC):
            if node.has(x):
                names.append(_fresh('w'))
                placeholders[node] = names[-1]
        replaced = as_expr(f._xreplace_evaluated(placeholders))
        if replaced.is_rational_function(x, *names):
            return None
        g = f
        if any(monomial(as_expr(node.args[0]), x) is None for node in f.atoms(*_TRIGONOMETRIC) if node.has(x)):
            g = expand_trig(f)
        k: Optional[Expr] = None
        for node in g.atoms(*_TRIGONOMETRIC):
            if not node.has(x):
                continue
            found = monomial(as_expr(node.args[0]), x)
            if found is None or found[1] != 1 or (k is not None and found[0] != k):
                return None
            k = found[0]
        if k is None or self.ask(k > 0) is not True:
            return None
        frequency = k
        for half in (False, True):
            width = pi if half else pi / 2
            if self.ask(frequency * a >= -width) is not True or self.ask(frequency * b <= width) is not True:
                continue
            t = _fresh('t', positive=True) if self.ask(a >= 0) is True else _fresh('t', real=True)
            sine: Expr
            cosine: Expr
            jacobian: Expr
            if half:
                sine, cosine = 2 * t / (1 + t**2), (1 - t**2) / (1 + t**2)
                jacobian = 2 / (frequency * (1 + t**2))
            else:
                sine, cosine = t / sqrt(1 + t**2), 1 / sqrt(1 + t**2)
                jacobian = 1 / (frequency * (1 + t**2))
            replacement: dict[Basic, Basic] = {}
            for node in g.atoms(*_TRIGONOMETRIC):
                if not node.has(x):
                    continue
                if isinstance(node, Sin):
                    replacement[node] = sine
                elif isinstance(node, Cos):
                    replacement[node] = cosine
                elif isinstance(node, Tan):
                    replacement[node] = sine / cosine
                elif isinstance(node, Cot):
                    replacement[node] = cosine / sine
                elif isinstance(node, Sec):
                    replacement[node] = 1 / cosine
                elif isinstance(node, Csc):
                    replacement[node] = 1 / sine
                else:
                    return None
            lower = _tangent_of(frequency * a / 2 if half else frequency * a)
            upper = _tangent_of(frequency * b / 2 if half else frequency * b)
            h = as_expr(g._xreplace_evaluated(replacement)) * jacobian
            # the radicands factored (sqrt(2*t/(1 - t**2) + (1 + t**2)/(1 - t**2))
            # is sqrt((1 + t)**2/(1 - t**2))), then denested
            variable = t
            h = as_expr(h.replace(lambda node: isinstance(node, Pow) and isinstance(node.exp, Rational)
                                  and node.exp.q != 1 and node.has(variable),
                                  lambda node: factor(together(as_expr(node.args[0])))**as_expr(node.args[1])))
            h = _denest(h, self.assumptions)
            # the nested powers of a base positive on the range of t
            # flattened, sqrt(1/(1 - t**2)) is (1 - t**2)**(-1/2), which the
            # radical table reads (not ((-sin(x))**a)**(1/a), which is not
            # -sin(x) for a general a: the bug gave 0 for its integral)
            h = _flattened_powers(h, t, lower, upper)
            if h.has(x) or not _algebraic(h, t):
                # log(sin(x)) would become log(t/sqrt(1 + t**2)): nothing
                # gained, and the budget lost on it
                continue
            integrand, lo, hi = h, lower, upper
            value = self._under_budget(lambda: self.integrate(integrand, variable, lo, hi, depth + 1, False, True))
            if value is not None:
                return value
        return None

    def _asymptotic_divergence(self, f: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[ConditionalValue]:
        """``oo`` or ``-oo`` when the leading term of ``f`` at a finite end
        of the range is ``c*(x - end)**p`` with ``p <= -1`` and a real ``c``
        of known sign (``-sin(x)*tan(x)*csc(x - 1)`` over ``(0, 1)`` is
        ``sin(1)*tan(1)/(1 - x)`` near 1, whose integral is ``oo``), the
        other end integrable or divergent to the same infinity; ``None``
        otherwise (a divergence at both ends to opposite infinities is
        the principal value's question)."""
        if f.has(Piecewise, Heaviside, Abs, Sign) or self.regularize or self.finite_part:
            # a regularised value or a finite part is another question
            return None
        verdicts: list[Expr] = []
        for end, side in ((a, '+'), (b, '-')):
            if end in (-oo, oo):
                # the tail by its leading term in 1/x (the bug: atan(a*x)/x
                # over (0, oo), the integral of atan(a*x)/(x*(1 + b**2*x**2))
                # at b = 0, spent 15 s of methods and came back unevaluated)
                verdict = self._divergence_at_infinity(f, x, end)
                if verdict is not None:
                    verdicts.append(verdict)
                continue
            if not end.is_number or _finite_at(f, x, end):
                continue
            verdict = self._divergence_at(f, x, end, side)
            if verdict is None:
                continue
            verdicts.append(verdict)
        if not verdicts or len(set(verdicts)) > 1:
            return None
        # nothing is claimed while the integrand may be singular elsewhere
        # in the range (the range has been cut at the singularities found;
        # a singularity not found would make the verdict unfounded), the
        # singularities placed against symbolic endpoints under the
        # assumptions
        singular = attempt(lambda: _singular_points(f, x, a, b),
                           settings.timeout / 8 if settings.timeout else None, native=True)
        if singular is None:
            return None
        placed = self._place(singular, a, b)
        if placed is None or placed[0] or placed[1]:
            return None
        if settings.numerical_checks and _quadrature_converges(f, x, a, b, self.assumptions):
            return None
        return ConditionalValue(verdicts[0])

    def _exponential_divergence(self, f: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[ConditionalValue]:
        """The infinity of the product of an exponential and an algebraic
        function which keeps one sign on the range, where the exponent
        tends to ``oo`` at a finite end of it or at a singularity inside,
        ``exp(-c/x)`` over ``(-1, 1)`` for ``c > 0``. For ``c >= 0`` the
        condition is ``Ne(c, 0)`` (the bug: the antiderivative of
        ``exp(-x**2/y)`` in exponential integrals and its limits spent the
        time limit on an integral with no value)."""
        if self.finite_part or self.regularize or not f.has(Exp):
            return None
        for point, side in self._approaches(f, x, a, b):
            growth = self.exponential_growth(f, x, point, side)
            if growth is None:
                continue
            exponent, coefficient, rest = growth
            inside = _with(self.assumptions, [x > a, x < b])
            if any(ask(element(part, Reals), inside) is not True for part in exponent.as_numer_denom()):
                return None
            for unit in (S.One, S.NegativeOne):
                if ask(unit * rest >= 0, inside) is not True:
                    continue
                if self.ask(coefficient > 0) is True:
                    return ConditionalValue(unit * oo)
                # the isolated values of the parameters where c is 0 are
                # for the special values of the caller
                self.cases_found = True
                return ConditionalValue(unit * oo, ne(coefficient, 0))
        return None

    def _approaches(self, f: Expr, x: Symbol, a: Expr, b: Expr) -> list[tuple[Expr, str]]:
        """The ends of the range and the singularities of ``f`` inside,
        each with the sides from which the range reaches them."""
        placed = self._singular_placement(f, x, a, b)
        inside = [] if placed is None else placed[0]
        return [(a, '+'), (b, '-')] + [(point, side) for point in inside for side in '-+']

    def exponential_growth(self, f: Expr, x: Symbol, end: Expr, side: str) -> Optional[tuple[Expr, Expr, Expr]]:
        """For ``f = g*exp(u)`` with ``u`` rational in ``x`` and ``g`` a
        product of rational powers of polynomials in ``x``, ``u``, the
        coefficient ``c`` of its pole ``c/h**k`` at the finite
        point ``end`` (``h`` the distance to it on the ``side``) and
        ``g``, when ``c >= 0`` is known and ``c`` is not zero: where ``c >
        0``, ``Abs(f)`` grows faster than every power of ``1/h`` and is
        not integrable there. ``None`` otherwise."""
        if end in (-oo, oo):
            return None
        factors = Mul.make_args(_combined_exponentials(f, x))
        exponentials = [e for e in factors if isinstance(e, Exp) and e.has(x)]
        others = [e for e in factors if e not in exponentials]
        if len(exponentials) != 1:
            return None
        exponent = as_expr(exponentials[0].args[0])
        if not exponent.is_rational_function(x):
            return None
        for part in others:
            base = part.base if isinstance(part, Pow) and isinstance(part.exp, Rational) else part
            if not base.is_polynomial(x):
                return None
        h = _fresh('h', positive=True)
        numerator, denominator = together(_subs(exponent, x, end + h if side == '+' else end - h)).as_numer_denom()
        above, below = _lowest_term(numerator, h), _lowest_term(denominator, h)
        if above is None or below is None or above[1] >= below[1]:
            return None
        coefficient = above[0] / below[0]
        if self.ask(coefficient >= 0) is not True or self.ask(eq(coefficient, 0)) is True:
            return None
        return together(exponent), coefficient, Mul(*others)

    def diverges_exponentially(self, f: Expr, x: Symbol, a: Expr, b: Expr) -> bool:
        """Whether ``f`` is not absolutely integrable over ``(a, b)``
        except at isolated values of its parameters, since it grows like
        ``exp(c/h**k)`` at an end of the range or at a singularity inside
        (:meth:`exponential_growth`)."""
        return f.has(Exp) and any(self.exponential_growth(f, x, point, side) is not None
                                  for point, side in self._approaches(f, x, a, b))

    def _divergence_at_infinity(self, f: Expr, x: Symbol, end: Expr) -> Optional[Expr]:
        """The signed infinity the integral of ``f`` diverges to at the
        infinite ``end``: that of ``f(1/h)/h**2`` (``f(-1/h)/h**2`` at
        ``-oo``) at ``h = 0`` from above, read off its leading term; ``None``
        for an integrable tail or an undecided one (an oscillating one has
        no leading term)."""
        h = _fresh('h', positive=True)
        g = _subs(f, x, (S.One if end == oo else S.NegativeOne) / h) / h**2
        if not g.has(h):
            return None
        # the parameters of known sign as symbols with that sign, which the
        # series uses (atan(a/h)/h for a > 0 leads with pi/(2*h); under the
        # statement a > 0 the coefficient is I*log(-I*a)/2 - I*log(I*a)/2)
        signed: dict[Symbol, Expr] = {}
        for p in _sorted_symbols(g.free_symbols - {h}):
            if self.ask(p > 0) is True:
                signed[p] = _fresh(p.name, positive=True)
            elif self.ask(p < 0) is True:
                signed[p] = _fresh(p.name, negative=True)
        return self._leading_divergence(_xr(g, signed), h)

    def _divergence_at(self, f: Expr, x: Symbol, end: Expr, side: str) -> Optional[Expr]:
        """The signed infinity the integral of ``f`` diverges to at ``end``
        by its leading term there, ``None`` for an integrable end or an
        undecided one."""
        exact = _rational_pole_divergence(f, x, end, side)
        if exact is not None:
            return exact
        h = _fresh('h', positive=True)
        return self._leading_divergence(_subs(f, x, end + h if side == '+' else end - h), h)

    def _leading_divergence(self, g: Expr, h: Symbol) -> Optional[Expr]:
        """The signed infinity of the integral of ``g`` at ``h = 0`` from
        above by the leading term ``c*h**p`` of ``g``, ``p <= -1``."""
        budget = None if settings.timeout is None else settings.timeout / 8
        try:
            found = attempt(lambda: g.leadterm(h), budget, native=True)
        except (ValueError, NotImplementedError, PoleError, TypeError):
            return None
        if found is None:
            return None
        coefficient, exponent = found
        if coefficient.has(h) or not exponent.is_number or exponent.is_extended_real is not True \
                or not _is(exponent <= -1):
            return None
        if exponent == -1 and coefficient.has(Log):
            return None
        try:
            if self.ask(coefficient > 0) is True:
                return oo
            if self.ask(coefficient < 0) is True:
                return -oo
        except NonRealComparison:
            # a coefficient which is not real has no signed infinity (the
            # bug: -(2/5 + 4*I/5), at the pole 1/2 of 1/((x - 1/2)*(x - I)),
            # raised out of the method)
            return None
        return None

    def _binomial_differential(self, f: Expr, x: Symbol, a: Expr, b: Expr,
                               depth: int) -> Optional[ConditionalValue]:
        """A binomial differential ``x**m*(a + b*x**n)**p`` without
        parameters whose integral Chebyshev's criterion proves
        non-elementary, over a finite range, by its hypergeometric
        antiderivative (:func:`.algebraic.binomial_hypergeometric_antiderivative`)
        evaluated by one-sided limits on the pieces of the range between
        the points where ``z = -b*x**n/a`` is 1 (one case of the
        antiderivative on each), under half the time limit: on the
        integrand as given, before the powers are split into their
        factors and the range is mapped to ``(0, 1)``, after which
        ``(2 - t)**(7/2)/sqrt(5*t**2 - 20*t + 16)`` is no binomial any more
        (the regression: ``sqrt(t**7/(1 - 5*t**2))`` over ``(-1, -1/2)``
        spent the time limit on its mapped pieces and stayed
        unevaluated). The recognition is structural and cheap, and the
        table, the Marichev–Adamchik method and Legendre's
        elliptic forms, cheap too, are tried first as in the order of the
        strategies."""
        from .algebraic import binomial_exponents, chebyshev_elementary
        if f.free_symbols != {x} or a.has(x) or b.has(x) or a.is_finite is not True or b.is_finite is not True:
            return None
        if not any(isinstance(node, Pow) and isinstance(node.exp, Rational) and not node.exp.is_integer
                   and node.base.has(x) for node in f.atoms(Pow)):
            return None
        binomial = binomial_exponents(f, x)
        if binomial is None or chebyshev_elementary(binomial):
            return None
        ratio = -binomial.b / binomial.a
        if ratio.is_extended_real is not True:
            return None
        # the points where z = ratio*x**n is 1, where the cases of the
        # antiderivative meet: the range is cut there, so that one case
        # holds on each piece
        boundary = abs_(ratio)**(S.NegativeOne / binomial.n)
        candidates = [side * boundary for side in (1, -1)
                      if (side == 1 or binomial.n.q == 1) and (ratio * Integer(side)**binomial.n).is_extended_positive]
        cuts = self._points_in(_distinct(candidates), a, b)
        if cuts is None:
            return None
        for cheap in (self._table, self._canonical, self._elliptic):
            # in the order of the strategies: 1/sqrt(1 - x**4) over (0, 1)
            # is a beta function by the Marichev–Adamchik method, sqrt(x - x**3)
            # over (0, 1) complete elliptic integrals, at once
            found = cheap(f, x, a, b, depth)
            if found is not None:
                return found
        pieces = cuts

        def compute() -> Optional[ConditionalValue]:
            from .indefinite import verified_antiderivative
            known = verified_antiderivative(f, x, self.assumptions, ['binomial'])
            if known is None:
                return None
            bounds = [a] + pieces + [b]
            total = ConditionalValue(S.Zero)
            for lower, upper in zip(bounds[:-1], bounds[1:]):
                piece = self._antiderivative(f, x, lower, upper, depth, known=known[0])
                if piece is None:
                    return None
                total = total.add(piece)
            return self._finish(total)
        return self._under_budget(compute)

    def _binomial_terms(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """A sum, or a product which expands to one, of binomial
        differentials with non-elementary integrals
        (:meth:`_binomial_differential`) and a rational function, the
        parts integrated separately, before the range is mapped to ``(0,
        1)``, which hides the binomials: ``x + 3 - sqrt(x**4 + 2*x)/x``
        over ``(-3, -3/2)`` spent the whole time limit on its mapped form
        and stayed unevaluated. The value is kept only when every part is
        finite."""
        from .algebraic import binomial_exponents, chebyshev_elementary
        if f.free_symbols != {x}:
            return None
        terms = Add.make_args(f)
        if not all(t.is_rational_function(x) or binomial_exponents(t, x) is not None for t in terms):
            terms = Add.make_args(expand(f))
        binomials = [t for t in terms if not t.is_rational_function(x)]
        if len(terms) < 2 or not binomials:
            return None
        for t in binomials:
            binomial = binomial_exponents(t, x)
            if binomial is None or chebyshev_elementary(binomial):
                return None
        rational = Add(*(t for t in terms if t.is_rational_function(x)))
        total = self.integrate(rational, x, a, b, depth + 1, False)
        for t in binomials:
            if total is None or not total.value.is_finite:
                return None
            constant, rest = t.as_independent(x, as_Add=False)
            found = self._binomial_differential(rest, x, a, b, depth)
            total = None if found is None else total.add(found.scaled(constant))
        if total is None or total.value.has(oo, -oo, zoo, nan):
            return None
        return self._finish(total)

    def _branch_cuts(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        from .branchcuts import continuous_definite_integral

        def compute() -> Optional[ConditionalValue]:
            value = continuous_definite_integral(f, x, a, b, None, self.assumptions)
            return None if value is None else ConditionalValue(value)
        return self._finish(self._under_budget(compute))

    def _oscillatory(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        from .residues import oscillatory_integral
        return self._finish(self._under_budget(lambda: oscillatory_integral(f, x, a, b, self.assumptions)))

    def _symbolic_order(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        from .symbolic_order import symbolic_order_integral
        return self._finish(self._under_budget(lambda: symbolic_order_integral(f, x, a, b, self.assumptions)))

    def _half_integer_bessel(self, f: Expr, x: Symbol, a: Expr, b: Expr,
                             depth: int) -> Optional[ConditionalValue]:
        from .symbolic_order import half_integer_bessel_integral
        return self._finish(self._under_budget(lambda: half_integer_bessel_integral(f, x, a, b, self.assumptions), 4))

    def _gaussian_laurent(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        from .gaussian_laurent import gaussian_laurent_integral
        return self._finish(self._under_budget(lambda: gaussian_laurent_integral(f, x, a, b, self.assumptions)))

    def _series_values(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        from sympy_extras.concrete.expr_with_limits import Sum
        from .series_values import series_value
        found = self._finish(self._under_budget(lambda: series_value(f, x, a, b, self.assumptions), 4))
        # an unevaluated Sum is not a closed form: definite_integral
        # returns one only when asked for (series=True, a decision of
        # 2027-01-01, docs/conventions.md)
        return None if found is None or found.value.has(Sum) else found

    def _late_antiderivative(self, f: Expr, x: Symbol, a: Expr, b: Expr,
                             depth: int) -> Optional[ConditionalValue]:
        """The antiderivative by the heuristic methods (the Risch–Norman
        method, the substitutions, SymPy's manual and Meijer routes), last
        of all: ``t*exp(-sqrt(t))*log(t)`` over ``(x, oo)`` has one in
        exponential integrals in seconds."""
        return self._antiderivative(f, x, a, b, depth, True)

    def _termwise(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """A sum integrated term by term when the whole defeats every
        method: the antiderivative of ``sqrt(x)*sqrt(2 - x) - sqrt(1 -
        x)*sqrt(x + 1)`` is a complex ``Piecewise`` whose branches give
        ``nan`` at the endpoints, while each term is elementary. The value
        is kept only when every term has a finite value (terms which
        diverge separately may cancel in the sum, ``1/x - 1/(x + x**2)``
        near 0) and the sum passes the numerical check; a product which
        expands to a few terms is tried in the expanded form."""
        terms = list(Add.make_args(f))
        if len(terms) < 2:
            terms = list(Add.make_args(expand(f)))
            if len(terms) < 2 or len(terms) > _TERMWISE_LIMIT:
                return None
        elif len(terms) > _TERMWISE_LIMIT:
            return None
        total: Optional[ConditionalValue] = None
        for term in terms:
            found = self.integrate(term, x, a, b, depth + 1, False, False)
            if found is None or found.value.has(oo, -oo, zoo, nan):
                return None
            total = found if total is None else total.add(found)
        if total is None:
            return None
        if settings.numerical_checks and verify_numerically(total.value, f, x, a, b, self.assumptions) is False:
            return None
        return self._finish(total)

    def _whole_shorter_periods(self, f: Expr, x: Symbol, a: Expr, b: Expr,
                               depth: int) -> Optional[ConditionalValue]:
        """An integrand of period ``T``, ``2*pi/T`` an integer, over a range
        of whole periods shorter than ``2*pi``: ``(b - a)/(2*pi)`` times the
        integral over ``(0, 2*pi)``, where the residues apply (the bug:
        ``1/(1 - p**2*cos(x)**2)`` over ``(0, pi)`` under ``0 < p < 1`` was
        left unevaluated, ``2*pi/sqrt(1 - p**2)`` over ``(0, 2*pi)``; the
        derivative in sympy/sympy#30869)."""
        if not (a.is_number and b.is_number and a.is_finite is True and b.is_finite is True):
            return None
        # the periods pi/2 and pi, which the shifted sines and cosines show
        # at once (periodicity took 4 s on 1/(1 - p**2*cos(x)**2))
        for period in (pi / 2, pi):
            count, per_turn = (b - a) / period, 2 * pi / period
            if not (isinstance(count, Integer) and 0 < int(count) < int(per_turn)):
                continue
            if cancel(expand(_subs(f, x, x + period) - f)) != 0:
                continue
            break
        else:
            return None
        found = self.integrate(f, x, S.Zero, 2 * pi, depth + 1)
        if found is None:
            return None
        return found.scaled(count / per_turn)

    def _regularized_termwise(self, f: Expr, x: Symbol, a: Expr, b: Expr,
                              depth: int) -> Optional[ConditionalValue]:
        """A sum over ``(0, oo)`` whose terms diverge separately, by the
        analytic (Riesz) regularisation of the Mellin method on each
        term: the value of the formula, analytic in the exponents, beyond
        the strip where the term's own integral converges. The
        divergences cancel in the sum when the whole converges, which the
        numerical check must confirm: ``(exp(-b*t) - exp(-a*t))*exp(-s*t)/
        (2*sqrt(pi)*t**(3/2))`` is ``sqrt(a + s) - sqrt(b + s)``, each term
        alone divergent at 0 and regularised to ``gamma(-1/2)`` times a
        power (Maxima's ``specint`` 45)."""
        if a != 0 or b != oo:
            return None
        terms = list(Add.make_args(expand(f, power_exp=False)))
        if len(terms) < 2 or len(terms) > _TERMWISE_LIMIT:
            return None
        t = _fresh('t', positive=True)
        total: Optional[ConditionalValue] = None
        for term in terms:
            found = None
            for candidate in _forms(_subs(term, x, t), t, self.assumptions):
                found = mellin_integrate(candidate, t, self.assumptions, None, True)
                if found is not None:
                    self.continued = True
                    break
            if found is None:
                total = None
                break
            total = found if total is None else total.add(found)
        at_one = False
        if total is None or total.value.has(oo, -oo, zoo, nan):
            # a term whose transform has a pole at s = 1 (exp(-u)/u is
            # gamma(s - 1), 1/(exp(u) - 1) is gamma(s)*zeta(s)): the
            # transforms summed as functions of s, whose poles cancel, and
            # the limit at 1, with zeta expanded about 1 (there is no
            # series for it there): the Euler-constant integrals
            total = self._transforms_at_one(terms, x, t)
            if total is None:
                return None
            at_one = True
        if not settings.numerical_checks:
            return None
        verdict = verify_numerically(total.value, f, x, a, b, self.assumptions)
        if verdict is not True and not (at_one and verdict is None):
            # the cancellation of the divergences is what the check
            # confirms; the cancelled poles of the transforms confirm it
            # exactly where the quadrature of the sum is inconclusive
            # (-1/u + 1/(1 - exp(-u)) near 0)
            return None
        return self._finish(total)

    def _transforms_at_one(self, terms: Sequence[Expr], x: Symbol, t: Symbol) -> Optional[ConditionalValue]:
        """The limit at ``s = 1`` of the sum of the Mellin transforms of the
        ``terms`` (the integral over ``(0, oo)`` of the sum, where each term
        alone diverges), ``None`` when a transform is missing or the limit
        is not finite."""
        s = _fresh('s')
        summed: Expr = S.Zero
        condition: Boolean = true
        for term in terms:
            transform = None
            for candidate in _forms(_subs(term, x, t), t, self.assumptions):
                transform = mellin_transform(candidate, t, s)
                if transform is not None:
                    break
            if transform is None:
                return None
            summed = summed + transform.transform
            condition = and_(condition, transform.condition)
        expanded = _zeta_about_one(summed, s)
        budget = None if settings.timeout is None else settings.timeout / 4
        value = attempt(lambda: limit(expanded, s, S.One), budget, native=True)
        if value is None or value.has(oo, -oo, zoo, nan, Limit) or value.has(s):
            return None
        self.continued = True
        return ConditionalValue(value, condition)

    def _logarithmic_substitution(self, f: Expr, x: Symbol, a: Expr, b: Expr,
                                  depth: int) -> Optional[ConditionalValue]:
        """``x = exp(-u)`` for an integrand over ``(0, 1)`` with ``log(x)``
        inside a function or a denominator: ``-log(log(1/x)) + 1/log(x) +
        1/(1 - x)`` becomes ``(-log(u) - 1/u + 1/(1 - exp(-u)))*exp(-u)``
        over ``(0, oo)``, a sum of Euler-constant integrals (Wester's
        problem 30, ``2*EulerGamma``)."""
        if a != 0 or b != 1 or not _logarithm_inside(f, x):
            return None
        u = _fresh('u', positive=True)
        g = expand_log(_subs(f, x, exp(-u)) * exp(-u), force=True)
        found = self._under_budget(lambda: self.integrate(g, u, S.Zero, oo, depth + 1, False, True))
        if found is None:
            return None
        if settings.numerical_checks and verify_numerically(found.value, f, x, a, b, self.assumptions) is False:
            # checked on the form as given, whose quadrature is the sounder
            return None
        return found

    def _parameter_exponentials(self, f: Expr, x: Symbol, a: Expr, b: Expr,
                                depth: int) -> Optional[ConditionalValue]:
        """The exponentials (and hyperbolic functions) of the parameters
        of a rational function of ``x`` made a positive symbol ``y``:
        ``1/(x**4 + 2*x**2*cosh(2*a) + 1)`` is ``1/((x**2 + y)*(x**2 + 1/y))``
        for ``y = exp(2*a)``, whose integral over ``(0, oo)`` the residues
        give as ``pi*sqrt(y)/(2*(y + 1))``; the parameters must be real."""
        # the hyperbolic functions of the parameters only (the rewriting
        # in exponentials on the whole would write x**4 as exp(4*log(x)))
        g = as_expr(f.replace(lambda node: isinstance(node, _HYPERBOLIC) and not node.has(x),
                              lambda node: node.rewrite(Exp)))
        exponentials = [as_expr(node) for node in g.atoms(Exp) if not node.has(x)]
        if not exponentials or not g.is_rational_function(x):
            return None
        arguments = [as_expr(node.args[0]) for node in exponentials]
        symbols: set[Symbol] = set()
        for argument in arguments:
            symbols |= argument.free_symbols
        parameters = _sorted_symbols(symbols)
        if len(parameters) != 1:
            return None
        p = parameters[0]
        coefficients: list[Rational] = []
        for argument in arguments:
            c = argument / p
            if c.has(p) or not isinstance(c, Rational):
                return None
            coefficients.append(c)
        # y = exp(g*p) for the generator g of the coefficients
        numerator = 0
        denominator = 1
        for c in coefficients:
            numerator = gcd(numerator, int(c.p))
            denominator = lcm(denominator, int(c.q))
        generator = _rational(numerator, denominator)
        y = _fresh('y', positive=True)
        rule: dict[Basic, Basic] = {}
        for node, c in zip(exponentials, coefficients):
            rule[node] = y**(c / generator)
        h = as_expr(g._xreplace_evaluated(rule))
        if h.has(p):
            return None
        found = self._under_budget(lambda: self.integrate(h, x, a, b, depth + 1, False, True))
        if found is None:
            return None
        real = self.ask(element(p, Reals))
        condition = and_(found.condition, true if real else element(p, Reals))
        return ConditionalValue(_subs(found.value, y, exp(generator * p)), condition)

    def _logarithm_over_poles(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """Logarithms of rational functions over simple poles, in real
        dilogarithms (:func:`.dilogarithms.logarithm_over_poles`), when
        the signs the form depends on are known without a sample of the
        parameters (the bug: ``log(t**2 + 2)/(t + 1)`` over ``(0, 1)``
        came back unevaluated after 24 seconds)."""
        from .dilogarithms import logarithm_over_poles
        from .logarithmic import logarithm_power_times_rational
        if f.has(Log) and logarithm_power_times_rational(f, x) is not None:
            # (its antiderivative in polylogarithms has the shorter forms)
            return None
        value = logarithm_over_poles(f, x, a, b)
        if value is None:
            # (x over a function of exp(x) is a logarithm over the poles in u = exp(x))
            mapped = _in_the_exponential(f, x, a, b)
            if mapped is not None:
                value = logarithm_over_poles(*mapped)
        return None if value is None else ConditionalValue(value)

    def _dirichlet(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """Trigonometric sums over powers of ``x`` on the half-lines and
        the real line (:mod:`.dirichlet`): the Dirichlet, Frullani and
        Borwein integrals."""
        from .dirichlet import dirichlet_integral
        if a not in (S.Zero, -oo) or b not in (S.Zero, oo) or not f.has(Sin, Cos, Exp):
            return None
        return self._finish(dirichlet_integral(f, x, a, b, self.assumptions))

    def _table(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """The table of Gradshteyn and Ryzhik (:mod:`.tables`), cheap and
        first."""
        from .tables import table_integral
        return self._finish(table_integral(f, x, a, b, self.assumptions))

    def _table_termwise(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """A sum every term of which the table has (up to a constant),
        before the methods: the Laplace transform of ``erfc(k/(2*sqrt(t)))
        - exp(a*k)*exp(a**2*t)*erfc(a*sqrt(t) + k/(2*sqrt(t)))`` (Maxima's
        ``specint`` 107) is the difference of two entries, which the
        term-by-term route at the end of the chain reached with no budget
        left."""
        from .tables import table_integral
        terms = Add.make_args(expand(f, power_exp=False))
        if len(terms) < 2 or len(terms) > _TERMWISE_LIMIT:
            return None
        total = ConditionalValue(S.Zero)
        for term in terms:
            constant, rest = _combined_exponentials(term, x).as_independent(x, as_Add=False)
            found = table_integral(rest, x, a, b, self.assumptions)
            if found is None:
                return None
            total = total.add(found.scaled(constant))
        return self._finish(total)

    def _elliptic_kernel(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """The complete elliptic integrals ``K`` and ``E`` as kernels
        (:mod:`.elliptickernels`): times a polynomial over a finite
        range by the antiderivative ``A*K + B*E``, times powers of ``x``
        and ``1 - x`` over ``(0, 1)`` by the series at one (the bug:
        ``t*elliptic_k(t)`` and ``elliptic_e(t)/sqrt(1 - t)`` over ``(0,
        1)`` came back unevaluated)."""
        if not f.has(EllipticK, EllipticE):
            return None
        from .elliptickernels import beta_weight_integral, kernel_integral
        value = kernel_integral(f, x, a, b)
        if value is None:
            value = beta_weight_integral(f, x, a, b)
        return None if value is None else self._finish(ConditionalValue(value))

    def _sine_elliptic(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """Legendre's normal forms over ``(0, b)``, ``0 < b <= 1``, with a
        modulus in the parameters, by ``x = sin(theta)``
        (:func:`.elliptic.sine_substitution`), before the Mellin method,
        whose condition on the G-function of ``(1 - m x**2)**(+-1/2)``,
        ``|arg(-m)| < pi``, shuts out every real ``m`` (known bugs, batch
        37: the integral of ``sqrt(1 - t**2*x**2)/sqrt(1 - x**2)`` over
        ``(0, 1)`` was ``elliptic_e(t**2)`` under that condition, and the
        unevaluated integral for every real ``t``)."""
        if a != 0 or not (f.free_symbols - {x}) or not f.has(Pow):
            return None
        from .elliptic import sine_substitution
        return self._finish(sine_substitution(f, x, a, b, self.assumptions))

    def _elliptic(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """Square roots of cubics and quartics reduced to Legendre's
        elliptic integrals (:mod:`.elliptic`)."""
        from .elliptic import elliptic_integral
        if not any(isinstance(node, Pow) and isinstance(node.exp, Rational) and node.exp.q == 2
                   for node in f.atoms(Pow)):
            return None
        return self._finish(elliptic_integral(f, x, a, b, self.assumptions))

    def _algebraic(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """Rationalising substitutions for algebraic integrands of genus
        zero (:mod:`.algebraic`): Euler's substitutions, Möbius roots,
        Chebyshev's binomial differentials."""
        from .algebraic import algebraic_integral
        if depth > 1 or not any(isinstance(node, Pow) and isinstance(node.exp, Rational) and not node.exp.is_integer
                                and node.base.has(x) for node in f.atoms(Pow)):
            return None
        return self._finish(algebraic_integral(f, x, a, b, self.assumptions))

    def _series(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """Series expansion of a factor and termwise integration, the
        series summed in closed form (:mod:`.series`)."""
        from .series import series_integral
        if depth > 0:
            return None
        if a != 0:
            # a Fourier series on a bounded range, (-pi, pi) or (0, t)
            if a in (oo, -oo) or b in (oo, -oo) or not (f.has(Log) or _has_trigonometric(f)):
                return None
        elif b not in (S.One, oo) and not b.is_positive:
            return None
        return self._finish(series_integral(f, x, a, b, self.assumptions))

    def _laplace(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """The operational rules of the Laplace transform
        (:mod:`.laplace`) for ``g(x)*exp(-s*x)`` over ``(0, oo)``."""
        from .laplace import laplace_integral
        if depth > 1 or a != 0 or b != oo or not f.has(Exp):
            return None
        return self._finish(laplace_integral(f, x, a, b, self.assumptions))

    def _contours(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """Rectangular, sector and indented contours (:mod:`.contours`)."""
        from .contours import contour_integral
        return self._finish(contour_integral(f, x, a, b, self.assumptions))

    def _transformations(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """Frullani's theorem and Glasser's master theorem
        (:mod:`.transformations`)."""
        from .transformations import transformation_integral
        if depth > 1:
            return None
        return self._finish(transformation_integral(f, x, a, b, self.assumptions))

    def _holonomic(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """Creative telescoping (:mod:`.telescoping`) for a hyperexponential
        integrand with one parameter: the integral satisfies a linear
        ODE in the parameter, solved with initial conditions."""
        from .reduction import reduction_integral
        from .telescoping import holonomic_integral, is_hyperexponential
        if not self.parametric or depth > 1:
            return None
        parameters = _sorted_symbols(f.free_symbols - {x} - a.free_symbols - b.free_symbols)
        if len(parameters) != 1 or not is_hyperexponential(f, x, parameters[0]):
            return None
        # the reduction-based telescoper first (minimal order, no bound
        # on the certificate), the ansatz as the fallback
        found = reduction_integral(f, x, a, b, parameters[0], self.assumptions)
        if found is None:
            found = holonomic_integral(f, x, a, b, parameters[0], self.assumptions)
        return self._finish(found)

    def _dfinite(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """Chyzak's algorithm (:mod:`.dfinite`): creative telescoping for
        a D-finite integrand with one parameter which is not
        hyperexponential."""
        from .dfinite import dfinite_integral
        from .telescoping import is_hyperexponential
        if not self.parametric or depth > 1:
            return None
        parameters = _sorted_symbols(f.free_symbols - {x} - a.free_symbols - b.free_symbols)
        if len(parameters) != 1 or is_hyperexponential(f, x, parameters[0]):
            return None
        return self._finish(dfinite_integral(f, x, a, b, parameters[0], self.assumptions))

    def _parametric(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """Differentiation under the integral sign (:mod:`.parametric`),
        for each parameter of the integrand in turn."""
        from .parametric import candidate_parameters, parametric_integral
        if not self.parametric or depth > 1:
            return None
        for p in candidate_parameters(f, x):
            found = parametric_integral(f, x, a, b, p, self.assumptions, depth, DefiniteIntegrator(self.assumptions))
            if found is not None:
                return self._finish(found)
        return None

    def _generalised_constant(self, f: Expr, x: Symbol, a: Expr, b: Expr,
                              depth: int) -> Optional[ConditionalValue]:
        """An integrand without parameters with a logarithm or an inverse
        tangent of a function with a rational coefficient ``r``: ``r``
        replaced by a parameter ``p`` between ``0`` and ``r``, the integral
        by differentiation under the integral sign (:mod:`.parametric`,
        anchored at ``p = 0``) and read at ``p = r`` (the bug:
        ``log((1 + cos(x)/2)/(1 - cos(x)/2))/cos(x)`` over ``(0, pi)`` was
        left unevaluated after 42 s; with ``p`` it is ``2*pi*asin(p)``,
        ``pi**2/3`` at ``1/2``, sympy/sympy#30869)."""
        from .parametric import parametric_integral
        if not self.parametric or f.free_symbols - {x} or not f.has(Log, Atan) \
                or not (a.is_number and b.is_number):
            return None
        coefficients: list[Rational] = []
        for node in f.atoms(Log, Atan):
            for inner in preorder_traversal(node):
                if isinstance(inner, (Mul, Add)):
                    for argument in inner.args:
                        if isinstance(argument, Rational) and not isinstance(argument, Integer) \
                                and abs(argument) not in coefficients:
                            coefficients.append(Rational(abs(int(argument.p)), int(argument.q)))
        for r in coefficients[:2]:
            # (r and -r together: (1 + cos(x)/2)/(1 - cos(x)/2))
            p = _fresh('p', positive=True)
            replaced = {r: p, -r: -p}
            rule: dict[Basic, Basic] = {}
            for node in preorder_traversal(f):
                if isinstance(node, (Mul, Add)) and any(argument in replaced for argument in node.args):
                    arguments = [replaced.get(argument, as_expr(argument)) for argument in node.args]
                    rule[node] = mul(*arguments) if isinstance(node, Mul) else add(*arguments)
            g = as_expr(f.xreplace(rule))
            if not g.has(p):
                continue
            bound = le(p, r)
            found = parametric_integral(g, x, a, b, p, _with(self.assumptions, [bound]), depth + 1,
                                        DefiniteIntegrator(_with(self.assumptions, [bound])))
            if found is None:
                continue
            condition = to_boolean(found.condition.subs(p, r))
            value = _subs(found.value, p, r)
            if condition is not true or value.has(nan, zoo, oo, -oo) or value.free_symbols:
                continue
            if settings.numerical_checks and verify_numerically(value, f, x, a, b, self.assumptions) is not True:
                continue
            return self._finish(ConditionalValue(value))
        return None

    def _laplace_theorems(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        """``exp(-s*x)*g(x)`` over ``(0, oo)`` by the theorems on Meijer
        G-functions (the first route of :meth:`_last`), under a sixteenth
        of the time limit and checked numerically like there; what they
        do not find at once is left to the other methods, and to
        :meth:`_last` with its own budget."""
        if a != 0 or b != oo or not any(isinstance(node, Exp) and node.has(x) for node in f.atoms(Exp)):
            return None
        return self._last(f, x, a, b, depth, False, 16)

    def _last(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int = 0,
              endpoints: bool = True, share: int = 4) -> Optional[ConditionalValue]:
        """The last of the methods, where SymPy's ``integrate`` was: the
        Meijer G-function theorems (:func:`.meijerint.meijerint_definite`)
        and an antiderivative evaluated at the endpoints, in SymPy's order
        (the theorems first over an infinite range), each under a quarter
        of the time limit (the limit divided by ``share``) and checked
        numerically."""
        budget = None if settings.timeout is None else settings.timeout / share
        infinite = a in (oo, -oo) or b in (oo, -oo)
        routes: list[Callable[[Expr, Symbol, Expr, Expr], Optional[ConditionalValue]]] = \
            [self._meijer_value, self._endpoint_value] if endpoints else [self._meijer_value]
        if not infinite:
            routes.reverse()
        # the jumps of an integrand on the cut of a branch, nodes of the
        # quadrature which checks the values (exp(I*x)**I at x = pi)
        jumps: list[Expr] = []
        if settings.numerical_checks and _nested_complex_powers(f):
            from .antiderivative import discontinuities
            located = attempt(lambda: discontinuities(f, x, a, b, self.assumptions) or [], budget, native=True)
            jumps = located or []
        for route in routes:
            try:
                value = attempt(lambda: route(f, x, a, b), budget, native=True)
            except (ZeroDivisionError, AttributeError, AssertionError, OverflowError, IndexError):
                value = None
            if value is None or value.value.has(nan, zoo) or value.condition.has(x):
                continue
            found = self._finish(ConditionalValue(value.value, self._real_parts(value.condition)))
            if found is None:
                continue
            if settings.numerical_checks and not f.has(DiracDelta):
                if found.value.has(oo, -oo):
                    continue
                value_found = found.value
                # (under the budget of the route: the number of a Meijer
                # G-function at a sample of the parameter took 150 s for
                # log(a*t**2 + 1)/(t + 1)**2 over (0, oo), five times the
                # time limit)
                if attempt(lambda: verify_numerically(value_found, f, x, a, b, self.assumptions, inside=jumps),
                           budget, native=True) is not True:
                    # an answer which the quadrature cannot confirm is not
                    # kept: the branch cuts of the antiderivatives and the
                    # conditions of the theorems make such answers wrong
                    # too often (a delta function cannot be integrated
                    # numerically and is integrated symbolically)
                    continue
            tidied = tidy(found.value, self.assumptions)
            if tidied != found.value and settings.numerical_checks and not f.has(DiracDelta) \
                    and attempt(lambda: verify_numerically(tidied, f, x, a, b, self.assumptions, inside=jumps),
                                budget, native=True) is False:
                # the simplification is checked too: it turned the
                # log(-exp_polar(I*pi)) of an answer for u**3*exp(-u)*log(u)
                # over (1, oo) into 2*I*pi
                tidied = found.value
            return ConditionalValue(tidied, found.condition)
        return None

    def _meijer_value(self, f: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[ConditionalValue]:
        """The integral by the theorems on Meijer G-functions, with their
        convergence condition."""
        from .meijerint import meijerint_definite
        g, lower, upper, back = self._with_signed_parameters(f, x, a, b)
        found = meijerint_definite(g, x, lower, upper)
        if found is None or isinstance(found[1], BooleanFalse):
            return None
        if not back:
            return ConditionalValue(found[0], found[1])
        return ConditionalValue(_xr(found[0], back), _xr_boolean(found[1], back))

    def _with_signed_parameters(self, f: Expr, x: Symbol, a: Expr, b: Expr
                                ) -> tuple[Expr, Expr, Expr, dict[Symbol, Expr]]:
        """``f``, ``a`` and ``b`` with the parameters whose properties
        (``real``, ``positive``, ``integer``, ...) follow from the
        assumptions replaced by dummies carrying them, and the substitution
        back: the theorems on Meijer G-functions read the assumptions of
        the symbols only (the bug: the integral of ``sin(a*sqrt(x**2 +
        b**2))/sqrt(x**2 + b**2)`` over ``(0, oo)`` under ``a > 0`` and ``b
        > 0`` was unevaluated, ``pi*besselj(0, a*b)/2`` for positive
        symbols)."""
        from sympy_extras.assumptions.ask import _facts
        from sympy_extras.assumptions.refine import _Refiner
        statements = _items(self.assumptions)
        parameters = sorted((s for s in (f.free_symbols | a.free_symbols | b.free_symbols) - {x}
                             if isinstance(s, Symbol)), key=lambda s: s.name)
        if not statements or not parameters:
            return f, a, b, {}
        mentioned = {s for statement in statements for s in statement.free_symbols}
        refiner = _Refiner(_facts(statements, None, parameters))
        forward: dict[Symbol, Expr] = {}
        back: dict[Symbol, Expr] = {}
        for s in parameters:
            if s not in mentioned:
                continue
            dummy = refiner.dummy_for(s)
            if dummy is None or dummy.assumptions0 == s.assumptions0:
                continue
            forward[s] = dummy
            back[dummy] = s
        if not forward:
            return f, a, b, {}
        return _xr(f, forward), _xr(a, forward), _xr(b, forward), back

    def _endpoint_value(self, f: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[ConditionalValue]:
        """An antiderivative (the verified methods of :mod:`.indefinite`,
        the delta functions by :func:`.deltafunctions.deltaintegrate`) at
        the endpoints, by limits, as SymPy's ``integrate`` evaluates it:
        the exact methods and the rules first, then the heuristics (as in
        SymPy's integrate: 2**log(z) from -I to I and
        log(1 - z)*atanh(sqrt(z)) over (0, 1) by heurisch); never the
        Meijer G route, which the theorems cover and whose antiderivatives
        took the budget to check (lerchphi of polar arguments for
        x**k/(x + 3))."""
        from .antiderivative import _METHODS as EXACT
        from .deltafunctions import deltaintegrate
        from .indefinite import METHODS, verified_antiderivative
        if f.has(DiracDelta):
            F = deltaintegrate(f, x)
            return None if F is None else self._evaluated_antiderivative(F, f, x, a, b)
        exact = [name for name in EXACT if name != 'meijer']
        heuristics = [name for name, _ in METHODS if name != 'meijer' and name not in EXACT]
        # with parameters on a real range the exact methods only: a
        # heuristic antiderivative there lacks the cases of the parameters
        # (the generic value of x*y**x over (0, 2) replaced the methods'
        # cases, and was nan at y = 0)
        passes = [exact] if _real_bounds(a, b) and f.free_symbols - {x} else [exact, heuristics]
        for names in passes:
            found = verified_antiderivative(f, x, self.assumptions, names)
            if found is None:
                continue
            value = self._evaluated_antiderivative(found[0], f, x, a, b)
            if value is not None:
                return value
        return None

    def _evaluated_antiderivative(self, F: Expr, f: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[ConditionalValue]:
        """The antiderivative ``F`` of ``f`` between the endpoints."""
        if is_unevaluated(F) or F.has(Integral):
            return None
        if F.has(Piecewise) and not f.has(Piecewise):
            # an antiderivative with cases of the parameters: the driver
            # writes the cases of the integral itself (the case log(y) = 0
            # of x*y**x became y <= 0 once simplified, and the endpoint
            # value was wrong at y = -2)
            return None
        if _real_bounds(a, b) and not f.has(DiracDelta):
            # cut at the discontinuities of F inside the range (the
            # antiderivative of 1/(cos(x) + 2) jumps at pi)
            from .antiderivative import antiderivative_integral
            found_value = antiderivative_integral(f, x, a, b, self.assumptions, known=F)
            if found_value is not None and not found_value.value.has(oo, -oo):
                return found_value
            # the values at the endpoints, as SymPy's integrate takes them,
            # when no singularity of f lies inside the range (1/x over (-1,
            # 2) came out log(2) - log(-1), which the quadrature of the
            # divergent integral did not refuse)
            inside = singularities(f, x, self.assumptions)
            if inside is None:
                return None
            lower, upper = cancel(a), cancel(b)
            for point in inside:
                if self.ask(lower < point) is not False and self.ask(point < upper) is not False:
                    return None
        if not _real_bounds(a, b) and a.is_number and b.is_number and a not in (oo, -oo) and b not in (oo, -oo):
            # (checked by the quadrature along the segment)
            top, bottom = _beside_the_cuts(F, x, b, a), _beside_the_cuts(F, x, a, b)
            if top is not None or bottom is not None:
                return ConditionalValue((_subs(F, x, b) if top is None else top)
                                        - (_subs(F, x, a) if bottom is None else bottom))
        values: list[Expr] = []
        conditions: list[Boolean] = []
        for point, direction in ((b, '-'), (a, '+')):
            value = _endpoint(F, x, point, direction)
            if value is None:
                return None
            value, condition = _powers_of_zero(value)
            values.append(value)
            conditions.append(condition)
        total = values[0] - values[1]
        if total.has(oo, -oo):
            return None
        if any(isinstance(node, DiracDelta) and node.args[0].is_number for node in preorder_traversal(total)):
            # a delta function left at an end of the range, infinite there:
            # half of the derivative DiracDelta(t, 1) at the end t = 0
            # diverges (known bugs, batch 39: its Laplace integral was u/2 -
            # DiracDelta(0), the antiderivative at the end)
            return None
        return ConditionalValue(total, and_(*conditions))


def _powers_of_zero(value: Expr) -> tuple[Expr, Boolean]:
    """``value``, an antiderivative at an endpoint, with its powers
    ``0**e`` of an exponent which is not a number written ``0``, and the
    condition ``re(e) > 0`` under which ``x**e`` tends to ``0`` there
    (MH3 of sympy/sympy#32173, known bugs batch 39: the integral of
    ``x**(s - 1)*exp(x)`` over ``(0, 1)`` was ``-0**s*hyper((s,), (s + 1,),
    0)/s + hyper((s,), (s + 1,), 1)/s`` under ``Ne(s, floor(s)) | (re(s) >
    -1)``, which takes in the divergent ``re(s) <= 0``).

    >>> from sympy_extras.core import Integer, symbols
    >>> from sympy_extras.integrals.definite import _powers_of_zero
    >>> s = symbols('s')
    >>> _powers_of_zero(1 + Integer(0)**s)
    (1, re(s) > 0)
    """
    powers = [node for node in value.atoms(Pow)
              if isinstance(node, Pow) and node.base == 0 and node.exp.is_number is not True]
    if not powers:
        return value, true
    rule: dict[Basic, Basic] = {node: Integer(0) for node in powers}
    return as_expr(value.subs(rule)), and_(*[gt(re(node.exp), 0) for node in powers])


def _endpoint(F: Expr, x: Symbol, point: Expr, direction: str) -> Optional[Expr]:
    """``F`` at an endpoint: its value when it is finite there (a step
    function of the antiderivative of a delta function takes its value at
    its jump, ``Heaviside(0) = 1/2``, as in SymPy's integrate: half of a
    delta at an endpoint), the limit from inside the range otherwise;
    ``None`` when neither is known. (The steps were refused, or replaced
    by the limits of their arguments at an infinite endpoint, while the
    limit of ``E*Heaviside(x - 1)`` at ``0`` did not finish.)"""
    if point not in (oo, -oo):
        value = F.subs(x, point)
        if not value.has(nan, zoo, oo, -oo):
            return value
    elif F.has(DiracDelta):
        # a delta function of a polynomial in x is 0 beyond its last zero (the limit of DiracDelta(t - 1) at oo
        # was not found, and the Laplace integral of DiracDelta(t - 1, 1), u*exp(-u), stayed unevaluated: known
        # bugs batch 39)
        far: dict[Basic, Basic] = {node: S.Zero for node in F.atoms(DiracDelta)
                                   if isinstance(node, DiracDelta) and node.args[0].has(x)
                                   and node.args[0].is_polynomial(x) is True}
        if far:
            F = as_expr(F._xreplace_evaluated(far))
    value = limit(F, x, point) if point in (oo, -oo) or point.is_extended_real is not True \
        else limit(F, x, point, direction)
    if isinstance(value, Limit) or value.has(nan, zoo):
        return None
    return value


class DefiniteIntegrator(ParametricIntegrator):
    """The integrator of this module without differentiation under the
    integral sign, and its :func:`verify_numerically`, under the
    assumptions: the integrator of
    :func:`sympy_extras.integrals.parametric.parametric_integral`.

    >>> from sympy_extras.core import symbols, oo, Integer
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.definite import DefiniteIntegrator
    >>> x, a = symbols('x a', positive=True)
    >>> DefiniteIntegrator(None).integrate(exp(-a*x), x, Integer(0), oo, 0)
    ConditionalValue(1/a)
    """

    __slots__ = ('assumptions', '_integrator')

    def __init__(self, assumptions: Assumptions) -> None:
        self.assumptions: Final[Assumptions] = assumptions
        self._integrator: Final[_Integrator] = _Integrator(assumptions, parametric=False)

    def integrate(self, f: Expr, x: Symbol, a: Expr, b: Expr, depth: int) -> Optional[ConditionalValue]:
        return self._integrator.integrate(f, x, a, b, depth, True)

    def verify(self, value: Expr, f: Expr, x: Symbol, a: Expr, b: Expr, condition: Boolean = true) -> Optional[bool]:
        return verify_numerically(value, f, x, a, b, _with(self.assumptions, [condition]))


def definite_integrator(assumptions: Assumptions) -> DefiniteIntegrator:
    """The :class:`DefiniteIntegrator` under the assumptions (the default
    integrator of :func:`sympy_extras.integrals.parametric.parametric_integral`)."""
    return DefiniteIntegrator(assumptions)


#: the random points at which a condition must be false before it is
#: taken to hold nowhere
_NOWHERE_POINTS: Final = 8


def _holds_nowhere(condition: Boolean, symbols: Sequence[Symbol], assumptions: Assumptions) -> bool:
    """Whether ``condition`` is false at random real points of every
    sign satisfying the assumptions and the flags of the symbols, at
    ``_NOWHERE_POINTS`` of them at least, where it is decided at every
    one; ``False`` when it holds at one, or cannot be decided.

    >>> from sympy_extras.core import symbols, pi
    >>> from sympy_extras.functions import abs_, arg
    >>> from sympy_extras.integrals.definite import _holds_nowhere
    >>> mu, s = symbols('mu sigma')
    >>> _holds_nowhere((abs_(arg(mu/s**2)) < pi/2) & (abs_(arg(-mu/s**2)) < pi/2), [mu, s], None)
    True
    >>> _holds_nowhere(abs_(arg(mu/s**2)) < pi/2, [mu, s], None)
    False
    """
    if condition is true or not symbols:
        return False
    plain = plain_symbols(symbols)
    facts = with_symbol_facts(assumptions, symbols, plain)
    rng = random.Random(str(condition))
    tested = 0
    for _ in range(4 * _NOWHERE_POINTS):
        values: dict[Symbol, Expr] = {s: _rational(rng.choice((-1, 1)) * rng.randint(1, 19), rng.randint(1, 4))
                                      for s in symbols}
        at = {plain.get(s, s): v for s, v in values.items()}
        if not all(_xr_boolean(fact, at) is true for fact in facts):
            continue
        verdict = _xr_boolean(condition, values)
        if verdict is not false:
            return False
        tested += 1
    return tested >= _NOWHERE_POINTS


#: the samples outside a condition at which a value is checked
_OUTSIDE_SAMPLES: Final = 2


def _holds_outside(value: Expr, condition: Boolean, f: Expr, x: Symbol, a: Expr, b: Expr,
                   assumptions: Assumptions) -> bool:
    """Whether ``value`` agrees with the quadrature of ``Integral(f, (x,
    a, b))`` at random real samples of the parameters satisfying the
    assumptions where ``condition`` is false, at ``_OUTSIDE_SAMPLES`` of
    them: ``False`` at a sample where they disagree, or where the
    quadrature has no finite value (the integral diverges there, or
    cannot be checked); ``True`` when they agree, or when no sample
    falls outside the condition. The samples are drawn at random and
    the condition evaluated at each, since the negation of a condition
    on arguments, ``Abs(arg(-k)) < pi/2``, is beyond the solvers which
    find instances."""
    parameters = _sorted_symbols((f.free_symbols | a.free_symbols | b.free_symbols) - {x})
    if not parameters:
        return True
    plain = plain_symbols(parameters)
    facts = with_symbol_facts(assumptions, parameters, plain)
    rng = random.Random(str((f, condition)))
    checked = 0
    for _ in range(4 * _NOWHERE_POINTS):
        values: dict[Symbol, Expr] = {s: _rational(rng.choice((-1, 1)) * rng.randint(1, 19), rng.randint(1, 4))
                                      for s in parameters}
        at = {plain.get(s, s): v for s, v in values.items()}
        try:
            if not all(_xr_boolean(fact, at) is true for fact in facts) \
                    or _xr_boolean(condition, values) is not false:
                continue
        except TypeError:
            continue
        expected = _quadrature(_xr(f, values), x, _xr(a, values), _xr(b, values))
        if expected is None or _agrees(value, expected, values) is False:
            return False
        checked += 1
        if checked >= _OUTSIDE_SAMPLES:
            break
    return True


def _pairs(node: Piecewise) -> list[tuple[Expr, Boolean]]:
    """The ``(value, condition)`` pairs of a ``Piecewise``."""
    return [(pair.expr, pair.cond) for pair in node.args if isinstance(pair, ExprCondPair)]


def _with(assumptions: Assumptions, extra: Sequence[Boolean]) -> Assumptions:
    """The assumptions together with ``extra``."""
    if not extra:
        return assumptions
    items: list[Boolean] = list(extra)
    items.extend(_items(assumptions))
    return items


def _distinct(points: Sequence[Expr]) -> list[Expr]:
    """The points without repetitions, in their order."""
    found: list[Expr] = []
    for p in points:
        if p not in found:
            found.append(p)
    return found


def _singular_points(f: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[list[Expr]]:
    """The candidate singularities of ``f`` on ``(a, b)``, their position
    against the endpoints left to the placement: the native port of
    SymPy's ``singularities`` under the bounds of the range, and, when
    the solver cannot list them there (a zero ``a`` of ``x - a`` against
    symbolic bounds is a ``ConditionSet``), on the whole real line,
    without the points which are not real for real parameters (the
    complex cube roots of ``x**3 - c**3``); ``None`` when neither lists
    them."""
    bounds: list[Boolean] = []
    if a != -oo:
        bounds.append(x > a)
    if b != oo:
        bounds.append(x < b)
    def zeros(u: Expr) -> Optional[list[Expr]]:
        # the zeros of sin(w*x + c) and cos(w*x + c) on a numeric range
        # enumerated: the native signs of the solver spent seconds on them
        found = _trigonometric_zeros(u, x, a, b)
        return _parametric_polynomial_zeros(u, x) if found is None else found

    found = singularities(f, x, bounds, zeros)
    if found is None:
        found = singularities(f, x, None)
        if found is None:
            return None
        found = [p for p in found if not _complex_for_real_parameters(p)]
    return _distinct([_real_odd_roots(p) for p in found])


def _rational_pole_divergence(f: Expr, x: Symbol, end: Expr, side: str) -> Optional[Expr]:
    """The signed infinity to which the integral of ``f``, a rational
    function of ``x`` with rational coefficients, diverges at ``end`` from
    the ``side`` ('+' or '-'), where ``end`` is a pole of it given as a
    ``CRootOf`` or an ``IndexedRoot``; ``None`` for another integrand or
    point. The series of ``f`` there does not see the zero ``M(end)`` of the
    minimal polynomial ``M`` of ``end``, so the leading term was not found
    and the divergent integral of ``1/(x**3 - 3*x + 1)`` over ``(0, 1)``
    (a pole at a root of the casus irreducibilis) was not recognised
    (sympy/sympy#32193 RT3). Exactly: with ``f = N/D`` in lowest terms and
    ``D = M**m*R``, ``M`` not dividing ``R``, ``f`` is ``c*(x - end)**(-m)``
    near ``end`` with ``c = N(end)/(M'(end)**m*R(end))``, a nonzero
    algebraic number whose sign its value decides."""
    if not isinstance(end, (IndexedRoot, CRootOf)) or side not in ('+', '-') or f.free_symbols != {x}:
        return None
    found = end.polynomial_root()
    if found is None:
        return None
    minimal = found[0]
    try:
        numerator, denominator = cancel(f).as_numer_denom()
        N, D = Poly(numerator, x), Poly(denominator, x)
        M = Poly(minimal.as_expr().xreplace({minimal.gen: x}), x)
        if N.domain not in ('ZZ', 'QQ') or D.domain not in ('ZZ', 'QQ') or M.degree() < 1:
            return None
        if not D.rem(M).is_zero:
            return None
        m = 0
        while D.rem(M).is_zero:
            D = D.quo(M)
            m += 1
        values: list[Expr] = []
        for polynomial in (N, M.diff(x), D):
            at = polynomial.eval(x, end)
            if not isinstance(at, Expr):
                return None
            values.append(at)
        c = values[0] / (values[1]**m * values[2])
    except (BasePolynomialError, ValueError, TypeError, ZeroDivisionError):
        return None
    value = reliable_value(c, 15)
    if value is None or value.is_extended_real is not True or value.is_zero is not False:
        return None
    positive = value.is_extended_positive is True
    if side == '-' and m % 2:
        positive = not positive
    return oo if positive else -oo


def _parametric_polynomial_zeros(u: Expr, x: Symbol) -> Optional[list[Expr]]:
    """The zeros of a polynomial ``u`` in ``x`` with parameters in its
    coefficients which can be real, on the whole line: by the formulas
    for a linear or quadratic one with a numeric leading coefficient,
    by the solver without the bounds of the range otherwise; ``None``
    when ``u`` is not such a polynomial or its zeros are not listed.
    Under the bounds the solver only answers a ``ConditionSet`` on them
    for such zeros, after seconds spent on their position against the
    range (9 s for ``x**2 - a*x + 1`` on ``(0, 1)``, 5 s under the
    bounds and 3 s without them), which :meth:`_Integrator._place`
    decides afterwards anyway."""
    if not u.free_symbols - {x} or not u.has(x):
        return None
    coefficients = _coefficients(u, x)
    if coefficients is None:
        return None
    points: Optional[list[Expr]] = None
    if len(coefficients) in (2, 3) and isinstance(coefficients[-1], Rational):
        try:
            p = Poly(u, x)
            points = roots_linear(p) if len(coefficients) == 2 else roots_quadratic(p)
        except (BasePolynomialError, ValueError, TypeError):
            points = None
    if points is None:
        try:
            found = attempt(lambda: solve(u, x, None, domain=Reals), settings.timeout, native=True)
        except (ValueError, TypeError):
            return None
        # (with the solutions which are real at some values of the parameters only, in an intersection
        # with the reals or under a condition on the parameters)
        points = None if found is None else real_candidates(found, x)
        if points is None:
            return None
    return [point for point in points if not _complex_for_real_parameters(point)]


def _complex_for_real_parameters(p: Expr) -> bool:
    """Whether ``p`` has the imaginary unit and is not known real when its
    symbols are taken real (``c*(-1/2 + sqrt(3)*I/2)``)."""
    if not p.has(I):
        return False
    replacement: dict[Symbol, Expr] = {s: _fresh(s.name, real=True) for s in p.free_symbols}
    return _xr(p, replacement).is_extended_real is not True


def _candidate_points(found: Set, x: Symbol, a: Expr, b: Expr) -> Optional[list[Expr]]:
    """The points of a set of zeros on the range ``(a, b)``, their
    position against the endpoints left to the placement: those of a
    finite set, none of the empty set, and those of the finite part of
    ``Intersection({0}, Interval.open(a, b))`` or of ``ConditionSet(x, (x
    > a) & (x < b), {c})`` (the condition being the bounds), and those
    of a set under a condition on the parameters, ``ConditionSet(x, (c >
    0) & (c - 1 < 0), {c})`` (the answer of the solver for a zero ``c``
    on ``(0, 1)``: the bounds at the candidate; the placement finds the
    cases of the position again, with the points on the endpoints);
    ``None`` for another kind of set."""
    if isinstance(found, Intersection) and len(found.args) == 2:
        finite = [part for part in found.args if isinstance(part, FiniteSet)]
        intervals = [part for part in found.args if isinstance(part, Interval)]
        if len(finite) == 1 and len(intervals) == 1:
            found = finite[0]
    if at_fixed_parameters(found, x):
        # (the case of the solver in which the leading coefficient vanishes: the candidates are those
        # of the other values of the parameters)
        return []
    if isinstance(found, ConditionSet) and x not in found.condition.free_symbols:
        return _candidate_points(found.base_set, x, a, b)
    if isinstance(found, ConditionSet) and isinstance(found.base_set, FiniteSet) \
            and not found.condition.free_symbols - {x} - a.free_symbols - b.free_symbols:
        found = found.base_set
    if isinstance(found, Union):
        # the union of the intersections of the points with the range (the
        # regression: 1/((x - a)*(x - b)) over (0, 1) was left unevaluated)
        points: list[Expr] = []
        for part in found.args:
            if not isinstance(part, Set):
                return None
            listed = _candidate_points(part, x, a, b)
            if listed is None:
                return None
            points.extend(p for p in listed if p not in points)
        return points
    if isinstance(found, FiniteSet):
        return [_real_odd_roots(as_expr(p)) for p in found.args]
    if found is EmptySet:
        return []
    return None


def _real_odd_roots(p: Expr) -> Expr:
    """The point ``p`` with every real odd root ``Abs(w)**(1/n)*sign(w)``
    of a perfect power ``w = v**n`` written ``v``, for real parameters:
    the real zero ``c`` of ``x**3 - c**3`` written so has relations with
    the endpoints which the solvers cannot decide.

    >>> from sympy_extras.core import symbols, Rational
    >>> from sympy_extras.functions import abs_, sign
    >>> from sympy_extras.integrals.definite import _real_odd_roots
    >>> c = symbols('c')
    >>> _real_odd_roots(abs_(8*c**3)**Rational(1, 3)*sign(8*c**3))
    2*c
    >>> _real_odd_roots(abs_(-c**3)**Rational(1, 3)*sign(-c**3))
    -c
    >>> _real_odd_roots(abs_(c + 1)**Rational(1, 3)*sign(c + 1))
    Abs(c + 1)**(1/3)*sign(c + 1)
    """
    def root(node: Basic) -> Optional[Expr]:
        if not isinstance(node, Mul):
            return None
        factors = [as_expr(f) for f in node.args]
        signs = [f for f in factors if isinstance(f, Sign)]
        for power in factors:
            if not (isinstance(power, Pow) and isinstance(power.base, Abs) and isinstance(power.exp, Rational)
                    and power.exp.p == 1 and power.exp.q % 2 == 1):
                continue
            w = as_expr(power.base.args[0])
            n = int(power.exp.q)
            if sign(w) not in signs:
                continue
            for s in (S.One, S.NegativeOne):
                v = powdenest((s * w)**_rational(1, n), force=True)
                if not v.has(Pow) or all(isinstance(e, Pow) and e.exp.is_integer for e in v.atoms(Pow)):
                    rest = [f for f in factors if f != power and f != sign(w)]
                    return mul(s * v, *rest)
        return None

    def rewrite(node: Basic) -> Basic:
        found = root(node)
        return node if found is None else found

    return as_expr(p.replace(lambda node: root(node) is not None, rewrite))


def _entire_in(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` is built from ``x`` by sums, products, powers with
    nonnegative integer exponents, ``exp``, ``sin``, ``cos``, ``sinh``
    and ``cosh`` (an entire function of ``x``)."""
    if not e.has(x) or e == x:
        return True
    if isinstance(e, (Add, Mul)):
        return all(isinstance(t, Expr) and _entire_in(t, x) for t in e.args)
    if isinstance(e, Pow):
        return isinstance(e.exp, Integer) and e.exp.is_nonnegative is True and _entire_in(e.base, x)
    if isinstance(e, (Exp, Sin, Cos, Sinh, Cosh)):
        return all(isinstance(t, Expr) and _entire_in(t, x) for t in e.args)
    return False


def _pole_of_an_entire_quotient(f: Expr, x: Symbol, inside: Sequence[Expr], simple: bool) -> bool:
    """Whether ``f``, written ``N/D`` in lowest terms with ``D`` a
    polynomial in ``x`` and ``N`` an entire function (:func:`_entire_in`),
    has a point of ``inside`` at which ``D`` is zero and ``N`` is not
    identically zero as an expression of the parameters: a pole at which
    ``|f|`` is of the order of ``1/|x - s|`` or more, which no integral over
    a range around it survives but at the zeros of ``N(s)``, a set of lower
    dimension (``x*sin(a*x)/(x**2 - b**2)`` at ``x = b``, where ``N`` is
    ``b*sin(a*b)``). With ``simple``, a simple pole only (``D'(s)`` not
    identically zero), whose sides diverge with opposite signs: the
    integral has no signed infinite value either. ``False`` when this is
    not decided."""
    if not inside:
        return False
    try:
        numerator, denominator = cancel(f).as_numer_denom()
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
        return False
    if not denominator.has(x) or not denominator.is_polynomial(x) or not _entire_in(numerator, x):
        return False
    for s in inside:
        if s.has(x) or s.is_finite is False:
            continue
        try:
            if cancel(_subs(denominator, x, s)) == 0 and cancel(_subs(numerator, x, s)) != 0 \
                    and not (simple and cancel(_subs(diff(denominator, x), x, s)) == 0):
                return True
        except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
            continue
    return False


def _positions(s: Expr, a: Expr, b: Expr, singular: bool) -> list[tuple[Boolean, int]]:
    """The positions of the point ``s`` against the endpoints of ``(a, b)``
    as conditions on the parameters, each with ``0`` for outside the
    range, ``1`` for between ``a < s < b`` and ``-1`` for between ``b < s
    < a``: below both endpoints, above both, and between them in either
    order; the bounds on the outside are strict for a ``singular`` point
    (the integral at ``s = a`` is another question, for the other branch
    of the ``Piecewise``) and closed for a kink, where the integrand is
    continuous. An infinite endpoint drops the positions beyond it.

    >>> from sympy_extras.core import symbols, oo, Integer
    >>> from sympy_extras.integrals.definite import _positions
    >>> a, b = symbols('a b')
    >>> _positions(Integer(0), a, b, True)
    [((a > 0) & (b > 0), 0), ((a < 0) & (b < 0), 0), ((b > 0) & (a < 0), 1), ((a > 0) & (b < 0), -1)]
    >>> _positions(Integer(0), a, oo, False)
    [(a >= 0, 0), (a < 0, 1)]
    """
    below_a = lt(s, a) if singular else le(s, a)
    below_b = lt(s, b) if singular else le(s, b)
    above_a = gt(s, a) if singular else ge(s, a)
    above_b = gt(s, b) if singular else ge(s, b)
    found: list[tuple[Boolean, int]] = []
    if a != -oo:
        found.append((and_(below_a, true if b == oo else below_b), 0))
    if b != oo:
        found.append((and_(true if a == -oo else above_a, above_b), 0))
    found.append((and_(true if a == -oo else gt(s, a), true if b == oo else lt(s, b)), 1))
    if a != -oo and b != oo:
        found.append((and_(lt(s, a), gt(s, b)), -1))
    return [(_canonical_relations(condition), position) for condition, position in found]


def _strict_where_undefined(condition: Boolean, value: Expr) -> Boolean:
    """The condition with a closed bound ``u <= v`` on one parameter,
    linear, made strict when ``value`` is not defined at ``u = v``: the
    value of ``log(Abs(x - c))`` over ``(0, 1)`` for ``c <= 0`` has
    ``c*log(-c)``, which is ``nan`` at ``c = 0``.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.definite import _strict_where_undefined
    >>> c = symbols('c')
    >>> _strict_where_undefined(c <= 0, c*log(-c) - 1)
    c < 0
    >>> _strict_where_undefined(c <= 0, c - 1)
    c <= 0
    """
    replacements: dict[Basic, Basic] = {}
    for atom in condition.atoms(Le, Ge):
        if not isinstance(atom, Relational):
            continue
        lhs, rhs = atom.lhs, atom.rhs
        difference = lhs - rhs
        symbols = _sorted_symbols(difference.free_symbols)
        if len(symbols) != 1:
            continue
        coefficients = _coefficients(difference, symbols[0])
        if coefficients is None or len(coefficients) != 2:
            continue
        point = -coefficients[0] / coefficients[1]
        at = _subs(value, symbols[0], point)
        if at.has(nan, zoo, oo, -oo):
            replacements[atom] = lt(lhs, rhs) if isinstance(atom, Le) else gt(lhs, rhs)
    return to_boolean(condition._xreplace_evaluated(replacements)) if replacements else condition


def _union_of_relations(r: Relational, s: Relational) -> Optional[Boolean]:
    """The disjunction of two relations between the same sides as one
    relation (``a < c`` or ``a > c`` is ``Ne(a, c)``, ``a < c`` or ``a >=
    c`` is ``true``), the sides real; ``None`` when it is not one."""
    if (r.lhs, r.rhs) != (s.lhs, s.rhs):
        return None
    kinds = {type(r), type(s)}
    if kinds == {Lt, Gt}:
        return ne(r.lhs, r.rhs)
    if kinds in ({Le, Gt}, {Lt, Ge}, {Le, Ge}, {Eq, Ne}):
        return true
    if kinds == {Lt, Eq}:
        return le(r.lhs, r.rhs)
    if kinds == {Gt, Eq}:
        return ge(r.lhs, r.rhs)
    return None


def _merged_disjunction(condition: Boolean) -> Boolean:
    """A disjunction of conjunctions of relations with the disjuncts which
    differ in one relation merged (``(a > c) & (b > c) | (a < c) & (b >
    c)`` is ``Ne(a, c) & (b > c)``), and those implied by another dropped,
    until none is left: the positions of a point against both endpoints,
    joined by :meth:`_Integrator._cases` when the values agree, written
    as the few relations they amount to. The parameters are real, as for
    the cases (the relations of the positions say so).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.definite import _merged_disjunction
    >>> a, b, c = symbols('a b c')
    >>> _merged_disjunction(((a > c) & (b > c)) | ((a > c) & (b < c)) | ((a < c) & (b > c)) | ((a < c) & (b < c)))
    Ne(a, c) & Ne(b, c)
    >>> _merged_disjunction(((a > 1) & (b > 1)) | ((a < -1) & (b < -1)))
    ((a > 1) & (b > 1)) | ((a < -1) & (b < -1))
    """
    if not isinstance(condition, Or):
        return condition
    terms: list[frozenset[Boolean]] = []
    for disjunct in condition.args:
        term = to_boolean(disjunct)
        terms.append(frozenset(to_boolean(part) for part in term.args) if isinstance(term, And)
                     else frozenset([term]))
    changed = True
    while changed and len(terms) > 1:
        changed = False
        for i in range(len(terms)):
            for j in range(len(terms)):
                if i == j:
                    continue
                if terms[i] <= terms[j]:
                    # the j-th implies the i-th
                    del terms[j]
                    changed = True
                    break
                only_i, only_j = terms[i] - terms[j], terms[j] - terms[i]
                if len(only_i) != 1 or len(only_j) != 1:
                    continue
                (r,), (s,) = only_i, only_j
                if not isinstance(r, Relational) or not isinstance(s, Relational):
                    continue
                union = _union_of_relations(r, s)
                if union is None:
                    continue
                common = terms[i] & terms[j]
                merged = common if union is true else common | {union}
                terms = [t for k, t in enumerate(terms) if k not in (i, j)] + [merged]
                changed = True
                break
            if changed:
                break
    if any(not term for term in terms):
        return true
    return or_(*[and_(*sorted(term, key=str)) for term in terms])


def _real_for_real_parameters(p: Expr) -> bool:
    """Whether ``p`` is real once its symbols are taken real: a plain
    ``c`` is, ``I*y`` is not, and ``sqrt(-c)`` is not known to be.

    >>> from sympy_extras.core import symbols, I, sqrt
    >>> from sympy_extras.integrals.definite import _real_for_real_parameters
    >>> c, y = symbols('c y')
    >>> _real_for_real_parameters(c), _real_for_real_parameters(I*y), _real_for_real_parameters(sqrt(-c))
    (True, False, False)
    """
    replacement: dict[Symbol, Expr] = {s: _fresh(s.name, real=True) for s in _sorted_symbols(p.free_symbols)}
    return _xr(p, replacement).is_extended_real is True


def _canonical_relations(condition: Boolean) -> Boolean:
    """The relations of a condition in their canonical form (``a >= 0``
    for ``0 <= a``), the form ``Piecewise`` gives its conditions: the
    conditions of the cases and their disjunction must stay the same
    expressions (the bug: the value of ``Abs(x)`` over ``(a, b)`` came
    back as a ``Piecewise`` nested in the ``Piecewise`` on the condition,
    the disjunction written with ``0 <= a``)."""
    def canonical(node: Basic) -> Basic:
        return node.canonical if isinstance(node, Relational) else node

    return to_boolean(condition.replace(lambda node: isinstance(node, Relational), canonical))


def _from_integrate(value: Expr, x: Symbol) -> Optional[ConditionalValue]:
    """A result of ``integrate`` as a conditional value: a ``Piecewise``
    whose last branch is the unevaluated integral gives the first branch
    with its condition."""
    if is_unevaluated(value):
        if isinstance(value, Piecewise) and len(value.args) == 2:
            first, condition = _pairs(value)[0]
            if not is_unevaluated(first) and not condition.has(x):
                return ConditionalValue(first, condition)
        return None
    if value.has(x):
        return None
    return ConditionalValue(value)


def _forms(g: Expr, t: Symbol, assumptions: Assumptions) -> list[Expr]:
    """The integrand as it is and in the forms the Mellin table reads:
    expanded, denested, products and powers of ``sin`` and ``cos``
    written as sums (``sin(x)**2`` is ``1/2 - cos(2 x)/2``), hyperbolic
    functions as exponentials, inverse hyperbolic functions as
    logarithms, orthogonal polynomials expanded."""
    forms = [g]

    def add_form(e: Expr) -> None:
        if e not in forms:
            forms.append(e)

    # the exponentials kept whole: expand writes exp(-(a + s)*t) as
    # exp(-a*t)*exp(-s*t), two kernels for Parseval's formula with the
    # condition a > 0 on each where a + s > 0 is the one; and a sum of
    # products of exponentials (the census's three-exponential Laplace
    # transform) has each term's exponentials combined
    add_form(_combined_exponentials(expand(g, power_exp=False)))
    add_form(_denest(g, assumptions))
    if g.has(Sin, Cos):
        add_form(expand(TR8(g)))
    if g.has(*_HYPERBOLIC):
        add_form(expand(as_expr(g.rewrite(Exp))))
    if g.has(Exp):
        # exp(-u)/(1 - exp(-u)) is 1/(exp(u) - 1), a kernel of the table
        add_form(cancel(g))
    if g.has(*_INVERSE_HYPERBOLIC):
        rewritten = expand(as_expr(g.rewrite(Log)))
        add_form(rewritten)
        add_form(expand_log(rewritten, force=True))
    if g.has(OrthogonalPolynomial):
        add_form(expand(expand_func(g)))
        # a Laguerre polynomial of symbolic degree by Kummer's transformation,
        # laguerre(n, u) = 1F1(-n; 1; u) = exp(u)*1F1(n + 1; 1; -u): the
        # confluent kernel of the Mellin table with a negative argument
        # (the Laplace transform of laguerre(n, t) is (s - 1)**n/s**(n + 1))
        add_form(_combined_exponentials(as_expr(g.replace(
            lambda node: isinstance(node, Laguerre) and not as_expr(node.args[0]).is_Integer,
            lambda node: exp(as_expr(node.args[1])) * hyper([as_expr(node.args[0]) + 1], [1],
                                                             -as_expr(node.args[1]))))))
        # and a Hermite polynomial of symbolic degree 2n or 2n + 1, by
        # H_{2n}(u) = (-1)**n (2n)!/n! 1F1(-n; 1/2; u**2) and
        # H_{2n+1}(u) = (-1)**n (2n + 1)!/n! 2u 1F1(-n; 3/2; u**2), then Kummer
        if g.has(Hermite):
            add_form(_combined_exponentials(as_expr(g.replace(
                lambda node: isinstance(node, Hermite) and not as_expr(node.args[0]).is_Integer,
                lambda node: _hermite_as_kummer(node, assumptions)))))
    return forms


def _simplest_root(e: Expr) -> Expr:
    """A number ``e`` with a root of higher order written through the
    square roots it contains when it is such a combination, checked to
    50 digits: ``(sqrt(5) - 2)**(1/3)`` is ``(sqrt(5) - 1)/2`` (the end of
    the range of ``log(1 - z**(1/3) - z**(2/3))`` in ``u = z**(1/3)``)."""
    if not e.is_number or not e.has(Pow):
        return e
    square_roots = [as_expr(node) for node in e.atoms(Pow)
                    if isinstance(node, Pow) and node.exp == S.Half and node.base.is_Integer]
    higher = [as_expr(node) for node in e.atoms(Pow)
              if isinstance(node, Pow) and isinstance(node.exp, Rational) and node.exp.q > 2]
    if not higher or not square_roots:
        return e
    try:
        candidate = nsimplify(e, tuple(square_roots), tolerance=1e-30, full=True)
    except (TypeError, ValueError, RecursionError, ZeroDivisionError):
        return e
    if candidate.has(*higher) or any(isinstance(node, Pow) and isinstance(node.exp, Rational) and node.exp.q > 2
                                     for node in candidate.atoms(Pow)):
        return e
    difference = reliable_value(candidate - e, 50)
    if difference is None:
        return e
    with working_digits(60):
        number = numeric_value(difference, mpmath.mp.prec)
    if number is not None and abs(complex(number)) < 1e-45:
        return candidate
    return e


def _logarithm_inside(f: Expr, x: Symbol) -> bool:
    """Whether ``log(x)`` (or ``log(1/x)``) sits inside another function
    or a denominator of ``f``: ``log(log(1/x))``, ``1/log(x)`` (not
    ``log(1 + x)``, nor ``log(x)**2``, which the Mellin method reads)."""
    logarithms = (log(x), log(1 / x))
    for node in f.atoms(Application):
        if any(node.has(item) for item in logarithms) and node not in logarithms:
            return True
    for node in f.atoms(Pow):
        if not isinstance(node, Pow):
            continue
        exponent = node.exp
        if node.base in logarithms and (exponent.is_negative or exponent.is_Integer is False):
            return True
    return False


def _zeta_about_one(e: Expr, s: Symbol) -> Expr:
    """``zeta(s)`` in ``e`` replaced by its Laurent expansion about 1,
    ``1/(s - 1) + sum((-1)**n*stieltjes(n)*(s - 1)**n/n!, n >= 0)`` to the
    second order (the series of ``zeta`` at 1 is not taken): enough for a
    limit at 1 where a simple pole cancels."""
    expansion: Expr = 1 / (s - 1)
    for n in range(3):
        expansion = expansion + Integer(-1)**n * stieltjes(Integer(n)) * (s - 1)**n / factorial(Integer(n))
    return as_expr(e.replace(lambda node: isinstance(node, Zeta) and node.args == (s,), lambda node: expansion))


def _lowest_term(p: Expr, h: Symbol) -> Optional[tuple[Expr, int]]:
    """The coefficient and the exponent of the lowest power of ``h`` in
    the polynomial ``p`` whose coefficient is not identically zero;
    ``None`` for a coefficient not recognised as zero or not zero."""
    expanded = expand(p)
    coefficients: dict[int, Expr] = {}
    for term in Add.make_args(expanded):
        coefficient, power = term.as_independent(h, as_Add=False)
        base, exponent = (h, S.Zero) if power == 1 else power.as_base_exp()
        if base != h or not isinstance(exponent, Integer):
            return None
        k = int(exponent)
        coefficients[k] = coefficients.get(k, S.Zero) + coefficient
    for k in sorted(coefficients):
        coefficient = simplify(coefficients[k])
        if coefficient == 0:
            continue
        if coefficient.is_number and coefficient.is_zero is not False:
            return None
        return coefficient, k
    return None


def _finite_at(f: Expr, x: Symbol, point: Expr) -> bool:
    """Whether ``f`` takes a finite value at ``point`` (no divergence to
    look for there): the leading term is computed at the other points.
    A pole at a root given as a ``CRootOf`` or an ``IndexedRoot`` is seen
    exactly: the value there is the reciprocal of a hidden zero, which
    evaluates to a large finite number (sympy/sympy#32193 RT3)."""
    if _rational_pole_divergence(f, x, point, '+') is not None:
        return False
    try:
        value = _subs(f, x, point)
    except (TypeError, ValueError, ZeroDivisionError):
        return False
    if value.has(oo, -oo, zoo, nan):
        return False
    if value.is_number:
        try:
            number = numeric_value(value, 53)
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            return False
        return number is not None and bool(mpmath.isfinite(number))
    return value.is_finite is True


def _flattened_powers(h: Expr, t: Symbol, lower: Expr, upper: Expr) -> Expr:
    """``(u**p)**q`` written ``u**(p*q)`` for rational ``p``, ``q`` and a
    base ``u`` positive on ``(lower, upper)``, and ``(-1/(t - 1))**q`` as
    ``(1 - t)**(-q)``: the identity holds for a positive base, not for
    ``((-sin(x))**a)**(1/a)`` (which is ``-sin(x)`` only for ``|a| <= 1``)."""
    facts: list[Boolean] = [t > lower] if lower not in (-oo, oo) else []
    facts += [t < upper] if upper not in (-oo, oo) else []

    def positive(u: Expr) -> bool:
        return u.is_positive is True or ask(u > 0, facts) is True

    def flatten(node: Basic) -> Basic:
        if not isinstance(node, Pow):
            return node
        base, exponent = node.base, node.exp
        if isinstance(base, Mul) and len(base.args) == 2 and base.args[0] == S.NegativeOne:
            inner = base.args[1]
            if isinstance(inner, Pow) and inner.exp.is_Integer and int(as_expr(inner.exp)) % 2 == 1 \
                    and isinstance(inner.base, Add):
                base = expand(-inner.base)**inner.exp
        if isinstance(base, Pow) and isinstance(exponent, Rational) and isinstance(base.exp, Rational) \
                and positive(base.base):
            return base.base**(base.exp * exponent)
        return node

    return as_expr(h.replace(lambda node: isinstance(node, Pow) and isinstance(node.base, (Pow, Mul)), flatten))


def _algebraic(h: Expr, t: Symbol) -> bool:
    """Whether ``h`` is a rational function of ``t`` and of powers of
    polynomials in ``t`` with rational exponents."""
    replacement: dict[Basic, Basic] = {}
    placeholders: list[Symbol] = []
    for node in h.atoms(Pow):
        if not isinstance(node, Pow):
            continue
        base, exponent = node.base, node.exp
        if base.has(t) and isinstance(exponent, Rational) and exponent.q != 1:
            if not base.is_rational_function(t):
                return False
            placeholders.append(_fresh('r'))
            replacement[node] = placeholders[-1]
    return bool(as_expr(h._xreplace_evaluated(replacement)).is_rational_function(t, *placeholders))


def _tangent_of(v: Expr) -> Expr:
    """``tan(v)``, the infinities at ``+-pi/2`` (where ``tan`` gives ``zoo``)."""
    if v == pi / 2:
        return oo
    if v == -pi / 2:
        return -oo
    return tan(v)


def _coefficients(q: Expr, x: Symbol) -> Optional[list[Expr]]:
    """The coefficients of ``q`` as a polynomial in ``x``, by the power
    (any expressions free of ``x``: the typed ``Poly`` refuses irrational
    ones), the leading one nonzero; ``None`` when ``q`` is not a
    polynomial in ``x``."""
    if not q.is_polynomial(x):
        return None
    terms: dict[int, Expr] = {}
    for term in Add.make_args(expand(q)):
        c, rest = term.as_independent(x, as_Add=False)
        k: int
        if rest == 1:
            k = 0
        elif rest == x:
            k = 1
        elif isinstance(rest, Pow) and rest.base == x and isinstance(rest.exp, Integer) and int(rest.exp) > 0:
            k = int(rest.exp)
        else:
            return None
        terms[k] = terms.get(k, S.Zero) + c
    nonzero = [k for k, c in terms.items() if c != 0]
    top = max(nonzero) if nonzero else 0
    return [terms.get(k, S.Zero) for k in range(top + 1)]


def _radical_bases(f: Expr, x: Symbol) -> list[Expr]:
    """The distinct bases of the powers of ``f`` with a rational exponent
    which is not an integer, depending on ``x``."""
    bases: list[Expr] = []
    for node in f.atoms(Pow):
        if not isinstance(node, Pow):
            continue
        base, exponent = node.base, node.exp
        if base.has(x) and isinstance(exponent, Rational) and exponent.q != 1 and base not in bases:
            bases.append(base)
    return bases


def _radical_base(f: Expr, x: Symbol) -> Optional[tuple[Expr, int]]:
    """``(q, n)`` for the substitution ``u = q**(1/n)``: the one radical
    base of ``f`` which is a polynomial in ``x`` of degree at most two,
    with ``n`` the common denominator of its exponents."""
    bases = _radical_bases(f, x)
    polynomial = [base for base in bases if base.is_polynomial(x)]
    if len(polynomial) != 1:
        return None
    q = polynomial[0]
    coefficients = _coefficients(q, x)
    if coefficients is None or len(coefficients) > 3:
        return None
    n = 1
    for node in f.atoms(Pow):
        if isinstance(node, Pow) and node.base == q and isinstance(node.exp, Rational):
            n = lcm(n, int(node.exp.q))
    return (q, n) if n > 1 else None


def _denest(g: Expr, assumptions: Assumptions) -> Expr:
    """``powdenest(g, force=True)`` done honestly: the forced denesting
    takes every symbol positive (``sqrt(c**2)`` becomes ``c``), so a
    parameter known negative is first written ``-d`` with ``d`` positive,
    and a parameter of unknown sign blocks the forced form (the bug: the
    area of the disc ``x**2 + y**2 < c**2`` came out as 0 for ``c < 0``)."""
    replacement: dict[Symbol, Expr] = {}
    back: dict[Symbol, Expr] = {}
    for p in _sorted_symbols(g.free_symbols):
        if p.is_positive:
            continue
        if ask(p > 0, assumptions) is True:
            d = _fresh(p.name, positive=True)
            replacement[p] = d
            back[d] = p
        elif ask(p < 0, assumptions) is True:
            d = _fresh(p.name, positive=True)
            replacement[p] = -d
            back[d] = -p
        else:
            return powdenest(g)
    denested = powdenest(_xr(g, replacement), force=True)
    return _xr(denested, back)


def _arcsine_substitution(f: Expr, x: Symbol, u: Symbol) -> Expr:
    """``f`` at ``x = asin(sqrt(u))`` with the trigonometric functions of
    ``x`` written in ``u`` (``sin(x)`` is ``sqrt(u)``, ``cos(x)`` is
    ``sqrt(1 - u)``): the compositions ``sin(asin(y))`` and the like,
    which SymPy evaluates, stay unevaluated on the core.

    >>> from sympy_extras.core import Symbol, Rational
    >>> from sympy_extras.functions import sin, cos
    >>> from sympy_extras.integrals.definite import _arcsine_substitution
    >>> x, u = Symbol('x'), Symbol('u', positive=True)
    >>> _arcsine_substitution(sin(x)**Rational(1, 3)*cos(x)**Rational(1, 3), x, u)
    u**(1/6)*(1 - u)**(1/6)
    """
    s, c = sqrt(u), sqrt(1 - u)
    rule: dict[Basic, Basic] = {Sin(x): s, Cos(x): c, Tan(x): s / c, Cot(x): c / s, Sec(x): 1 / c, Csc(x): 1 / s}
    return _subs(as_expr(f._xreplace_evaluated(rule)), x, asin(s))


def _shift(f: Expr, x: Symbol, t: Symbol, a: Expr) -> Expr:
    return _subs(f, x, t + a)


def _quarter(e: Expr) -> Optional[int]:
    """``k`` when ``e == k*pi/2``."""
    k = 2 * e / pi
    if isinstance(k, Integer):
        return int(k)
    return None


def _exponential_generator(f: Expr, x: Symbol, negative: bool) -> Optional[Expr]:
    """``c`` such that every ``exp(c_i x)`` of ``f`` has ``c_i`` an integer
    multiple of ``c`` (the rational ``c_i`` reduced to their common
    fraction), with the sign of the ``c_i`` when they share one and
    ``negative`` deciding otherwise; ``None`` without such exponentials."""
    coefficients: list[Rational] = []
    symbolic = 0
    for node in f.atoms(Exp):
        argument = as_expr(node.args[0])
        if argument.has(Exp) and any(inner.has(x) for inner in argument.atoms(Exp)):
            # exp(-a*exp(-u)): the inner exponential is the one substituted,
            # the outer follows (exp(-a*t) for t = exp(-u))
            continue
        found = monomial(argument, x)
        if found is None or found[1] != 1:
            return None
        if isinstance(found[0], Rational):
            coefficients.append(found[0])
        else:
            symbolic += 1
    if not coefficients and not symbolic:
        return None
    numerator = 0
    denominator = 1
    for c in coefficients:
        numerator = gcd(numerator, int(c.p))
        denominator = lcm(denominator, int(c.q))
    generator: Expr = _rational(numerator, denominator) if coefficients else S.One
    if coefficients and all(k.is_negative for k in coefficients):
        return -generator
    if coefficients and all(k.is_positive for k in coefficients):
        return generator
    return -generator if negative else generator


def _powers_of_logarithms(g: Expr, u: Symbol) -> Expr:
    """``exp(c*log(u) + rest)`` written ``u**c*exp(rest)`` for ``c`` free of
    ``u``, which the evaluation leaves as it is: ``exp(-v*x)`` at ``x =
    -log(u)`` is ``u**v``."""
    logarithm = log(u)

    def rewrite(node: Basic) -> Basic:
        argument = as_expr(node.args[0])
        power: Expr = S.One
        rest: list[Expr] = []
        for term in Add.make_args(argument):
            coefficient, factor_ = term.as_independent(logarithm, as_Add=False)
            if factor_ == logarithm and not coefficient.has(u):
                power = power * u**coefficient
            else:
                rest.append(term)
        return power * exp(add(*rest))

    return as_expr(g.replace(lambda node: isinstance(node, Exp) and node.has(logarithm), rewrite))


def _log_powers_only(g: Expr, u: Symbol) -> bool:
    """Whether ``log(u)`` occurs only as ``log(u)**n``."""
    logarithm = log(u)
    for node in g.atoms(Log):
        if node.has(u) and node != logarithm:
            return False
    return True


def _trigonometric_zeros(u: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[list[Expr]]:
    """The zeros of ``sin(w*x + c)`` or ``cos(w*x + c)`` with numeric
    ``w`` and ``c`` inside a bounded numeric range ``(a, b)``, enumerated
    (``solve`` spends seconds on them, and answers with a ConditionSet
    under an assumption on another symbol); ``None`` for any other
    ``u`` or range."""
    if not isinstance(u, (Sin, Cos)) or not (a.is_number and b.is_number) or a in (-oo, oo) or b in (-oo, oo):
        return None
    argument = as_expr(u.args[0])
    coefficients = _coefficients(argument, x)
    if coefficients is None or len(coefficients) != 2:
        return None
    w, c = coefficients[1], coefficients[0]
    if not (w.is_number and c.is_number and w.is_real and c.is_real) or w == 0:
        return None
    # the zeros are at w x + c = k pi, or k pi + pi/2 for the cosine
    shift = S.Zero if isinstance(u, Sin) else pi / 2
    try:
        ends = sorted([to_float((w * a + c - shift) / pi), to_float((w * b + c - shift) / pi)])
    except (TypeError, ValueError):
        return None
    if ends[1] - ends[0] > 1000:
        return None
    zeros: list[Expr] = []
    for k in range(int(ends[0]) - 1, int(ends[1]) + 2):
        point = (k * pi + shift - c) / w
        above, below = (point - a).is_positive, (b - point).is_positive
        if above is None or below is None:
            return None
        if above and below:
            zeros.append(point)
    return sorted(zeros, key=to_float)


def _hermite_as_kummer(node: Basic, assumptions: Assumptions) -> Basic:
    """``hermite(2*n, u)`` or ``hermite(2*n + 1, u)`` with ``n`` an integer
    under the assumptions, through Kummer's function of a negative
    argument: ``exp(u**2)`` times ``1F1(n + 1/2; 1/2; -u**2)`` or
    ``2*u*1F1(n + 3/2; 3/2; -u**2)`` with the factor ``(-1)**n*(2n)!/n!``
    or ``(-1)**n*(2n + 1)!/n!``. The node itself when the parity of the
    degree is not known (the bug: ``hermite(n, u)`` was read as the even
    degree ``2*(n/2)``, and Maxima's ``specint`` 105 came out wrong)."""
    degree_, u = as_expr(node.args[0]), as_expr(node.args[1])
    for shift in (S.Zero, S.One):
        n = (degree_ - shift) / 2
        if n.is_integer is not True and ask(element(n, Integers), assumptions) is not True:
            continue
        if shift == 0:
            return (S.NegativeOne**n * gamma(2 * n + 1) / gamma(n + 1) * exp(u**2)
                    * hyper([n + S.Half], [S.Half], -u**2))
        return (S.NegativeOne**n * gamma(2 * n + 2) / gamma(n + 1) * 2 * u * exp(u**2)
                * hyper([n + _rational(3, 2)], [_rational(3, 2)], -u**2))
    return node


def _folded_at_one(f: Expr, x: Symbol, u: Symbol) -> Optional[Expr]:
    """``f(u) + f(1/u)/u**2`` for a positive ``u``, whose integral over
    ``(0, 1)`` is that of ``f`` over ``(0, oo)``, when the denominator
    of ``f`` has a simple zero at 1 and its numerator vanishes there
    (a removable singularity); ``None`` otherwise. Only then: at a pole
    the two halves diverge and the sum need not (it is the principal
    value, which is not the integral)."""
    numerator, denominator = together(f).as_numer_denom()
    try:
        above, below = as_expr(numerator.subs(x, S.One)), as_expr(denominator.subs(x, S.One))
        slope = as_expr(diff(denominator, x).subs(x, S.One))
    except (TypeError, ValueError):
        return None
    if above.is_zero is not True or below.is_zero is not True or slope.is_zero is not False:
        return None
    # no other zero of the denominator on the half-line: two poles at t and 1/t can cancel in the sum
    if denominator.free_symbols != {x} or not denominator.is_polynomial(x):
        return None
    try:
        others = [r for r in real_roots(denominator, x) if r != S.One]
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
        return None
    if any(r.is_positive is not False for r in others):
        return None
    inverted = as_expr(expand_log(_subs(f, x, 1/u)))/u**2
    try:
        return cancel(_subs(f, x, u) + inverted)
    except (BasePolynomialError, NotImplementedError, TypeError, ValueError):
        return None


def _logarithms_of_powers(f: Expr, x: Symbol) -> Expr:
    """``log(x**n)`` as ``n*log(x)`` for a rational ``n``, on a range of
    positive ``x`` (there the identity holds: ``log(t**2)/(t**2 - 1)``
    over ``(0, 1)`` is twice ``log(t)/(t**2 - 1)``, and came back
    unevaluated)."""
    rule: dict[Basic, Basic] = {}
    for node in f.atoms(Log):
        argument = node.args[0]
        if isinstance(argument, Pow) and argument.base == x and isinstance(argument.exp, Rational):
            rule[node] = argument.exp*log(x)
    return as_expr(f.xreplace(rule)) if rule else f


def _combined_exponentials(f: Expr, x: Optional[Symbol] = None) -> Expr:
    """The exponential factors of each product combined into one,
    ``exp(-a*t)*exp(-s*t)`` into ``exp(-(a + s)*t)``: the identity
    ``exp(u)*exp(v) = exp(u + v)`` holds everywhere, and the methods read
    one exponential (the bug: the product went through Parseval's formula
    as two kernels, with the condition ``a > 0`` on each instead of
    ``a + s > 0`` on the sum). With ``x`` the exponentials free of it are
    left alone: a constant ``exp(a*k)`` is taken out of the integral, and
    the table's patterns do not carry it."""
    def combine(node: Basic) -> Basic:
        exponentials = [as_expr(part) for part in node.args
                        if isinstance(part, Exp) and (x is None or part.has(x))]
        if len(exponentials) < 2:
            return node
        rest = [as_expr(part) for part in node.args if as_expr(part) not in exponentials]
        return mul(*rest) * exp(add(*[as_expr(e.args[0]) for e in exponentials]))

    if not f.has(Exp):
        return f
    return as_expr(f.replace(lambda n: isinstance(n, Mul), combine))


def _sums_to_products(f: Expr, x: Symbol) -> Expr:
    """A quotient of sums of sines and cosines of multiples of ``x`` with
    the sums written as products (the sum-to-product formulas, ``TR9``)
    and cancelled: ``(sin(19*x) + sin(20*x))/(cos(19*x) + cos(20*x))`` is
    ``tan(39*x/2)``; ``f`` itself when nothing cancels."""
    numerator, denominator = f.as_numer_denom()

    def trigonometric_sum(e: Expr) -> bool:
        if not isinstance(e, Add):
            return False
        for term in e.args:
            _, rest = as_expr(term).as_independent(x, as_Add=False)
            if not isinstance(rest, (Sin, Cos)) or not as_expr(rest.args[0]).is_polynomial(x):
                return False
        return True

    if not (trigonometric_sum(numerator) or trigonometric_sum(denominator)):
        return f
    rewritten = cancel(TR9(numerator) / TR9(denominator))
    return rewritten if _ops(rewritten) < _ops(f) else f


def _trigonometric_squares(base: Expr) -> Expr:
    """The trigonometric sums which are squares written as such, so that
    a power of the sum splits over the factors: ``c - c*cos(u)`` is
    ``2*c*sin(u/2)**2`` and ``c + c*cos(u)`` is ``2*c*cos(u/2)**2`` (the
    half-angle formulas), and a sum which ``trigsimp`` turns into a product
    or a power is taken in that form (``tan(u)**2 + 1`` is ``cos(u)**(-2)``,
    the cardioid's ``a**2*(1 - cos(t))**2 + a**2*sin(t)**2`` is
    ``2*a**2*(1 - cos(t))``)."""
    def half_angle(node: Basic) -> Basic:
        if not isinstance(node, Add) or len(node.args) != 2:
            return node
        terms = [as_expr(t) for t in node.args]
        for constant, other in ((terms[0], terms[1]), (terms[1], terms[0])):
            if _has_trigonometric(constant):
                continue
            cosines = [part for part in Mul.make_args(other) if isinstance(part, Cos)]
            if len(cosines) != 1:
                continue
            coefficient = other / cosines[0]
            u = as_expr(cosines[0].args[0])
            if coefficient == constant:
                return 2 * constant * cos(u / 2)**2
            if coefficient == -constant:
                return 2 * constant * sin(u / 2)**2
        return node

    def squares(node: Expr) -> Expr:
        # the outer sums first, the constants factored out or not (the
        # cardioid's a**2*((1 - cos(t))**2 + sin(t)**2) as well as the
        # expanded sum): trigsimp gives 2 - 2*cos(t), a square by the
        # half-angle formula, only while its 1 - cos(t) is not yet written
        # as one
        if isinstance(node, Add) and _has_trigonometric(node):
            found = as_expr(trigsimp(node).replace(lambda n: isinstance(n, Add), half_angle))
            if not isinstance(found, Add):
                return found
        if not node.args:
            return node
        return as_expr(node._evaluated(tuple(squares(as_expr(argument)) for argument in node.args)))

    return as_expr(squares(base).replace(lambda n: isinstance(n, Add), half_angle))


#: the largest base of a power factored for its signs
_FACTOR_LIMIT: Final = 200


def _factored(base: Expr, x: Symbol) -> Optional[_Factored]:
    """``base`` as a constant times powers of factors depending on ``x``
    with integer or rational exponents (a radical factor, ``sqrt(1 - v)``
    in ``log(sqrt(1 - v))``, keeps its base and its exponent): the
    trigonometric squares written as such, the numerator and the
    denominator factored over the rationals; and whether a square
    appeared (a factor of integer multiplicity two or more, a
    trigonometric square). Each factor is continuous, so that it keeps
    one sign between its zeros; ``None`` when a factor has poles
    (``tan``, a negative power of ``x`` inside it) or the base is too
    large to factor."""
    if _ops(base) > _FACTOR_LIMIT:
        return None
    g = _trigonometric_squares(base) if _has_trigonometric(base) else base
    squares = g != base
    try:
        factored = attempt(lambda: factor(together(g)), settings.timeout, native=True)
    except (BasePolynomialError, ValueError, TypeError):
        return None
    if factored is None:
        return None
    constant, rest = factored.as_independent(x, as_Add=False)
    factors: list[tuple[Expr, Rational]] = []
    for part in Mul.make_args(rest):
        b_, e_ = part.as_base_exp()
        if not isinstance(e_, Rational):
            # a symbolic power, continuous where it is real, as one factor
            b_, e_ = part, S.One
        if b_.has(Tan, Cot, Sec, Csc, Piecewise, Floor, Ceiling, Frac, Sign, Heaviside) or any(
                isinstance(node, Pow) and node.base.has(x) and node.exp.is_negative
                for node in b_.atoms(Pow)):
            return None
        if not isinstance(e_, Rational):
            return None
        factors.append((b_, e_))
        squares = squares or (isinstance(e_, Integer) and abs(int(e_)) >= 2)
    return constant, factors, squares


def _even(e: Rational) -> bool:
    """Whether a multiplicity is an even integer (the square roots of
    squares are rewritten before the other methods)."""
    return isinstance(e, Integer) and int(e) % 2 == 0


def _signed_nodes(f: Expr, x: Symbol) -> list[Expr]:
    """The powers with a non-integer exponent and the logarithms whose
    argument depends on ``x``, the candidates of :meth:`_Integrator._signed`."""
    found: list[Expr] = []
    for node in sorted(f.atoms(Pow, Log), key=str):
        if isinstance(node, Pow):
            if isinstance(node.exp, Integer) or not node.base.has(x):
                continue
        elif not node.args[0].has(x):
            continue
        found.append(as_expr(node))
    return found
