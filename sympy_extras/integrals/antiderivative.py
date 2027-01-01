"""Definite integrals from an antiderivative, with the singularities of
both the integrand and the antiderivative taken into account.

The fundamental theorem of calculus, ``Integral(f, (x, a, b)) = F(b) -
F(a)``, holds when ``F`` is an antiderivative of ``f`` *continuous on
the closed range*. Computer algebra antiderivatives are not: the
logarithms and inverse tangents of a Risch or Risch–Norman antiderivative
jump where their arguments cross a branch cut (``atan(tan(x))`` at
``x = pi/2``), so evaluating at the endpoints gives a wrong answer, and
an integrand singular inside the range gives a finite wrong number where
the integral diverges (``integrate(1/x**2, (x, -1, 1))`` is ``-2`` in
older systems). Rioboo's construction [Rioboo]_ of a continuous real
antiderivative of a rational function repairs the ``atan`` part (SymPy's
``ratint`` uses it); Jeffrey and Rich [Jeffrey]_ do the same for the
trigonometric substitutions. For a definite integral there is a general
repair which needs neither: cut the range at every point where ``F`` or
``f`` is not continuous and add the one-sided limits,

.. math::

    \\int_a^b f\\, dx = \\sum_i \\left( \\lim_{x \\to c_{i+1}^-} F(x) - \\lim_{x \\to c_i^+} F(x) \\right),

with `a = c_0 < c_1 < \\ldots < c_n = b` the singular points. A jump of
``F`` at an interior point is subtracted by the two limits which meet
there, and an infinite limit at a singularity of ``f`` exposes the
divergence instead of hiding it. The limits are taken by
:func:`sympy_extras.assumptions.limits.limit` under the assumptions on
the parameters, the points are found by the native
:func:`sympy_extras.assumptions.solve.solve` and placed by the native
:func:`~sympy_extras.assumptions.ask.ask`.

The module works on the objects of :mod:`sympy_extras.core` and imports
no SymPy. The antiderivative itself is a step of its own, an
:data:`AntiderivativeStep` which every function takes: by default
:func:`antiderivative`, which tries the native table of quadratic
radicals (:mod:`.radicals`), the polynomials in elementary functions by
the native rules of :mod:`.manualintegrate` and the native heuristics
(:func:`elementary_antiderivative`), and the verified methods of the
native :mod:`.indefinite`, whose last methods (SymPy's) load SymPy on
their paths only. A native antiderivative (the native ``ratint`` of
:mod:`.risch.rationaltools`, say) runs the whole method without SymPy. The singularities of the integrand are those of SymPy's
``singularities`` (a port, :func:`singularities`). The functions on SymPy
objects are in :mod:`.antiderivative_sympy`.

Examples
========

>>> from sympy_extras.core import Symbol, S, oo, pi
>>> from sympy_extras.functions import cos
>>> from sympy_extras.integrals.antiderivative import antiderivative_integral
>>> x = Symbol('x')
>>> antiderivative_integral(1/(2 + cos(x)), x, S.Zero, 2*pi)
ConditionalValue(2*sqrt(3)*pi/3)
>>> antiderivative_integral(1/x**2, x, -S.One, S.One)
ConditionalValue(oo)

References
==========

.. [Rioboo] R. Rioboo, *Quelques aspects du calcul exact avec des nombres
   réels*, thèse, Université Paris 6, 1991; and M. Bronstein, *Symbolic
   Integration I*, 2nd ed., Springer, 2005, section 2.8 (Rioboo's
   algorithm for real rational function integration).
.. [Jeffrey] D. J. Jeffrey, A. D. Rich, *The evaluation of trigonometric
   integrals avoiding spurious discontinuities*, ACM Transactions on
   Mathematical Software 20 (1994) 124–135.
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/calculus/singularities.py (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: strict typing, the points as a list (None when a set is not
# finite) solved by the native solve under the assumptions on the range.
# ---------------------------------------------------------------------
from __future__ import annotations

import itertools
import random
from typing import Callable, Final, Optional

from sympy_extras._numeric import reliable_value
from sympy_extras._timeout import attempt
from sympy_extras.assumptions.ask import Assumptions, ask
from sympy_extras.assumptions.facts import element
from sympy_extras.assumptions.limits import limit
from sympy_extras.assumptions.solve import solve
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic, NonRealComparison
from sympy_extras.core.coreerrors import PoleError
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import Application, count_ops, expand
from sympy_extras.core.limits import Limit
from sympy_extras.core.logic import And, Boolean, Or, to_boolean, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, Integer, Rational, nan, oo, pi, zoo
from sympy_extras.core.order import Order
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.relational import Eq, Ne, Relational
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.combinatorial.factorials import Factorial
from sympy_extras.functions.elementary.complexes import Abs, Im, Re, Sign, abs_, im
from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
from sympy_extras.functions.elementary.hyperbolic import (Acoth, Acsch, Asech, Asinh, Atanh, Cosh, Coth, Csch, Sech,
                                                          Sinh, Tanh, cosh, sinh)
from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac
from sympy_extras.functions.elementary.piecewise import ExprCondPair, Piecewise
from sympy_extras.functions.elementary.trigonometric import Acot, Atan, Cos, Cot, Csc, Sec, Sin, Tan, cos, sin
from sympy_extras.functions.special.bessel import BesselK, BesselY
from sympy_extras.functions.special.delta_functions import Heaviside
from sympy_extras.functions.special.error_functions import (ChiNode, CiNode, EiNode, Erf, Expint, LiNode, OffsetLiNode,
                                                            ShiNode, SiNode, erf)
from sympy_extras.functions.special.gamma_functions import DiGamma, Gamma, LogGamma, PolyGamma, TriGamma
from sympy_extras.functions.special.zeta_functions import PolyLog, Zeta
from sympy_extras.polys.polytools import cancel
from sympy_extras.sets import ConditionSet, EmptySet, FiniteSet, Intersection, Reals, Set, Union
from sympy_extras.settings import settings
from sympy_extras.simplify.powsimp import powsimp

from .conditions import ConditionalValue, _items, sample_values

__all__ = ['AntiderivativeStep', 'antiderivative', 'elementary_antiderivative', 'elementary_polynomial', 'quick_shape', 'by_parts_shape',
           'singularities', 'real_candidates', 'at_fixed_parameters', 'discontinuities', 'antiderivative_integral', 'one_sided_limit', 'continuous_at', 'cancelled_logarithms', 'select_branch',
           'generic_antiderivative',
           'real_logarithms', 'principal_value_integral', 'finite_part_integral']


#: an antiderivative of ``f`` in ``x`` under the assumptions, by the exact
#: methods or (with the last argument ``True``) by the heuristic ones;
#: ``None`` when none is found. :func:`antiderivative` is the default
AntiderivativeStep = Callable[[Expr, Symbol, Assumptions, bool], Optional[Expr]]


#: the methods of the indefinite dispatcher tried for a definite integral:
#: the exact ones, which fail fast; the heuristics (the Risch–Norman
#: method, the substitutions, SymPy's manual and Meijer routes) spend
#: their whole budget on every piece of every mapped range
_METHODS: Final[tuple[str, ...]] = ('derivatives', 'hypergeometric', 'half angle', 'tangent power', 'exponential sinusoid',
                                    'rational', 'radicals', 'exponential', 'trigonometric', 'risch', 'trager',
                                    'binomial', 'manual', 'meijer')


#: the heuristic methods, tried late and under a larger budget
_LATE_METHODS: Final[tuple[str, ...]] = ('heurisch', 'rewriting', 'rewritten heurisch', 'manual', 'meijer')

#: the classes of the elementary functions of linear arguments which
#: integrate takes at once, with their evaluating functions
_ELEMENTARY: Final[dict[type[Basic], Callable[[ExprLike], Expr]]] = {
    Sin: sin, Cos: cos, Exp: exp, Sinh: sinh, Cosh: cosh}

_COUNTER: Final = itertools.count()


def _fresh(name: str, **assumptions: bool) -> Dummy:
    """A dummy with a name of its own: the typed polynomials map their
    symbols by name, so a dummy ``x`` beside the variable ``x`` would be
    taken for it."""
    return Dummy('%s_%d' % (name, next(_COUNTER)), **assumptions)


def _budget(share: int) -> Optional[float]:
    return None if settings.timeout is None else settings.timeout / share


def antiderivative(f: Expr, x: Symbol, assumptions: Assumptions = None, late: bool = False) -> Optional[Expr]:
    """An antiderivative of ``f`` by the radical table, by :func:`elementary_antiderivative`
    for a polynomial in elementary functions, and by the verified methods
    of :mod:`.indefinite` otherwise, under an eighth of the time limit;
    ``None`` when none is found (an unevaluated ``Integral`` in the result
    counts as none). The assumptions on the parameters reach the checks
    (``1/(cosh(n*t)**2 + 1)`` has an antiderivative for ``n > 0``, none
    that checks for a general ``n``). With ``late`` the heuristic methods
    are tried instead, under a quarter of the time limit (the second pass
    of the definite driver, after its slow methods).

    The radical table, :func:`elementary_antiderivative` and
    :mod:`.indefinite` are native; the last methods of :mod:`.indefinite`
    are reached through :mod:`.indefinite_sympy`, which loads SymPy.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, sqrt
    >>> from sympy_extras.integrals.antiderivative import antiderivative
    >>> x = Symbol('x')
    >>> antiderivative(1/sqrt(2*x - x**2), x)
    asin(x - 1)
    """
    from .radicals import quadratic_radical_antiderivative
    # (the jumps of the antiderivative are placed by the caller: the
    # substitution which avoids them between the roots of the radicand gave
    # sqrt(x**2 + x)/(x**2 + 1)**2 a form whose values at the ends of (0, 1)
    # were not found in time)
    found = quadratic_radical_antiderivative(f, x, jump_free=False)
    if found is not None:
        # a real form (SymPy writes the arcsine of sqrt(1 - x**2) as a
        # complex logarithm, whose limits at algebraic bounds fail)
        return found
    if elementary_polynomial(f, x):
        # a polynomial in x and in exponentials and trigonometric functions
        # of linear arguments: the rules of manualintegrate and the
        # heuristic Risch method do it at once (SymPy's integrate answered
        # them so), where the Risch port spends seconds on gcds over the
        # constants of the arguments (sin(pi*t/4 + pi/4)**3 took 7 s, on
        # every quarter period, t**2*cos(3*t - 1) 10 s in a tan(1/2) form);
        # the arguments expanded (sin(pi*(t/4 + 1/4)) is
        # sin(pi*t/4 + pi/4))
        g = as_expr(f.replace(lambda n: type(n) in _ELEMENTARY, _expanded_argument))
        found = elementary_antiderivative(g, x, settings.timeout)
        if found is not None:
            return found
    if f.has(Exp):
        from .exponential import half_power_exponential
        found = half_power_exponential(f, x)
        if found is not None:
            return found
    found = _logarithm_by_parts(f, x)
    if found is not None:
        return found
    found = _error_function_by_parts(f, x)
    if found is not None:
        return found
    found = _integral_function_by_parts(f, x)
    if found is not None:
        return found
    if not late:
        # log(P)*R with a rational antiderivative of R, by parts onto a
        # rational integrand, the parameters of P kept (the bug:
        # log(t**2 + a)/(t + 1)**2 had no antiderivative within the time
        # of the step, the rational integrator taking five seconds on
        # 2*t/((t**2 + a)*(t + 1)), and the integral over (0, oo) came
        # back unevaluated)
        from .logarithmic import logarithm_power_times_rational, logarithm_times_rational
        found = logarithm_times_rational(f, x)
        if found is not None:
            return found
        # a power of a logarithm of a linear function times a rational
        # function with simple poles: polylogarithms (the bug:
        # log(t)/(t**2 - 1) over (1, 2) and over (0, 2) came back
        # unevaluated, no method having its antiderivative)
        found = logarithm_power_times_rational(f, x)
        if found is not None:
            return found
    # the exact typed methods of indefinite integration in their order
    # (the tables, the trigonometric integrator, the Risch port, Trager's
    # algorithm, SymPy's integrate last), every candidate checked by
    # differentiation:
    # 1/(cosh(n*t)**2 + 1) has a real logarithmic form there where the
    # Risch port gives up and integrate answers a Piecewise in tanh;
    # an eighth of the time limit: the methods may spend it all, the
    # route is tried on every piece of every mapped range, and the other
    # methods of the driver need their share (log(sin(x)/x) over
    # (0, pi/2) lost its budget to the failures on its pieces)
    from .indefinite import verified_antiderivative
    methods = list(_LATE_METHODS if late else _METHODS)
    verified = attempt(lambda: verified_antiderivative(f, x, assumptions, methods), _budget(4 if late else 8),
                       native=True)
    if verified is not None:
        return verified[0]
    terms = () if late else _numerator_terms(f, x)
    if not terms:
        return None
    total: Expr = S.Zero
    for term in terms:
        part = attempt(lambda: verified_antiderivative(term, x, assumptions, methods), _budget(8), native=True)
        if part is None:
            return None
        total = total + part[0]
    return total


def _numerator_terms(f: Expr, x: Symbol) -> tuple[Expr, ...]:
    """The terms ``c*x**k*g`` of ``f = (c0 + c1*x)*g`` with a square root
    of a quadratic polynomial with parameters in ``g`` (the bug: ``(x +
    1)/(sqrt(a - x**2)*(x**2 + 1))`` had no antiderivative, where
    ``x/(sqrt(a - x**2)*(x**2 + 1))`` and ``1/(sqrt(a - x**2)*(x**2 +
    1))`` have theirs, the field of the two together being too large);
    none for another integrand."""
    if not f.free_symbols - {x} or f.has(Application):
        return ()
    roots = [node for node in f.atoms(Pow) if node.has(x) and isinstance(node, Pow) and not isinstance(node.exp, Integer)]
    if not roots or any(node.exp.has(x) or node.base.is_polynomial(x) is not True for node in roots):
        return ()
    factors = Mul.make_args(f)
    for i, factor in enumerate(factors):
        if isinstance(factor, Add) and factor.has(x) and factor.is_polynomial(x) is True:
            rest = mul(*(factors[:i] + factors[i + 1:]))
            constant: Expr = factor.subs(x, 0)
            linear = expand(factor - constant)
            if constant == 0 or not _linear(linear, x):
                return ()
            return linear * rest, constant * rest
    return ()


#: the methods of the indefinite dispatcher tried on the terms of a
#: polynomial in elementary functions which the rules do not integrate
#: (not the trigonometric one: t*cos(t)*sinh(t) took it 14 s, in a complex
#: form, where the heuristic gives the real one in 1 s)
_ELEMENTARY_METHODS: Final[list[str]] = ['exponential', 'heurisch']


def elementary_antiderivative(f: Expr, x: Symbol, seconds: Optional[float]) -> Optional[Expr]:
    """An antiderivative of ``f``, a polynomial in ``x`` and in elementary
    functions of linear arguments (or a part of the integrations by parts
    of :func:`antiderivative`: an exponential integral, a polynomial times
    a Gaussian), within ``seconds``: the rules of the native
    :func:`~.manualintegrate.manualintegrate`, checked by
    differentiation, and failing them the native exponential and
    heuristic Risch methods of :mod:`.indefinite` on
    the whole and then on each term (the routes by which SymPy's
    ``integrate`` answered these integrands); ``None`` when no
    antiderivative checks in time.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import cos, sinh
    >>> from sympy_extras.integrals.antiderivative import elementary_antiderivative
    >>> t = Symbol('t')
    >>> elementary_antiderivative(t**2*cos(3*t - 1), t, None)
    t**2*sin(3*t - 1)/3 + 2*t*cos(3*t - 1)/9 - 2*sin(3*t - 1)/27
    >>> elementary_antiderivative(t*cos(t)*sinh(t), t, None)
    t*sin(t)*sinh(t)/2 + t*cos(t)*cosh(t)/2 - sin(t)*cosh(t)/2
    """
    from .indefinite import is_antiderivative, verified_antiderivative
    from .integral import Integral
    from .manualintegrate import manualintegrate

    def run() -> Optional[Expr]:
        found = manualintegrate(f, x)
        if not found.has(Integral) and is_antiderivative(found, f, x) is True:
            return found
        verified = verified_antiderivative(f, x, None, _ELEMENTARY_METHODS)
        if verified is not None:
            return verified[0]
        terms = Add.make_args(expand(f))
        if len(terms) < 2:
            return None
        total: Expr = S.Zero
        for term in terms:
            piece = manualintegrate(term, x)
            if piece.has(Integral) or is_antiderivative(piece, term, x) is not True:
                verified = verified_antiderivative(term, x, None, _ELEMENTARY_METHODS)
                if verified is None:
                    return None
                piece = verified[0]
            total = total + piece
        return total
    return attempt(run, seconds, native=True)


def _expanded_argument(node: Basic) -> Basic:
    """An elementary function of :data:`_ELEMENTARY` with its argument
    expanded."""
    function = _ELEMENTARY[type(node)]
    return function(expand(as_expr(node.args[0])))


def elementary_polynomial(f: Expr, x: Symbol) -> bool:
    """Whether ``f`` is a polynomial in ``x`` and in sines, cosines,
    exponentials and hyperbolic functions of arguments linear in ``x``.

    >>> from sympy_extras.core import Symbol, pi
    >>> from sympy_extras.functions import sin, exp, log
    >>> from sympy_extras.integrals.antiderivative import elementary_polynomial
    >>> t = Symbol('t')
    >>> elementary_polynomial(sin(pi*t/4 + pi/4)**3*exp(2*t), t), elementary_polynomial(log(t)*sin(t), t)
    (True, False)
    """
    replacement: dict[Basic, Basic] = {}
    for node in f.atoms(Application):
        if not node.has(x):
            continue
        if type(node) not in _ELEMENTARY or len(node.args) != 1:
            return False
        argument = as_expr(node.args[0])
        if not _linear(argument, x):
            return False
        replacement[node] = _fresh('e')
    substituted = as_expr(f._xreplace_evaluated(replacement))
    variables = [x] + [s for s in replacement.values() if isinstance(s, Symbol)]
    return substituted.is_polynomial(*variables) is True


def _linear(argument: Expr, x: Symbol) -> bool:
    """Whether ``argument`` is a polynomial of degree one in ``x`` (its
    derivative a nonzero constant: the native ``degree`` takes no
    coefficients outside the ported domains, ``pi/4``)."""
    if argument.is_polynomial(x) is not True:
        return False
    slope = argument.diff(x)
    return not slope.has(x) and slope.is_zero is not True


def quick_shape(f: Expr, x: Symbol) -> bool:
    """Whether ``f`` is of a shape the antiderivative comes at once for: a
    polynomial in ``x`` and in elementary functions of linear arguments,
    or such a polynomial with exponentials times ``log(x)`` or times one
    error function, or the square root ``c*sqrt(A + B*sin(u))`` (or with
    ``cos``) with ``B = +-A`` of the half-angle formula.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import exp, log, sin, sqrt
    >>> from sympy_extras.integrals.antiderivative import quick_shape
    >>> x = Symbol('x')
    >>> quick_shape(x**3*exp(-x)*log(x), x), quick_shape(sin(x)/x, x), quick_shape(sqrt(2 + 2*sin(x)), x)
    (True, False, True)
    """
    return elementary_polynomial(f, x) or by_parts_shape(f, x) or _error_function_shape(f, x) \
        or _half_angle_shape(f, x) or _arctangent_shape(f, x)


def _arctangent_shape(f: Expr, x: Symbol) -> bool:
    """Whether ``f`` is a polynomial in ``x`` plus a polynomial in ``x``
    times ``atan`` of a linear argument, whose antiderivative comes by
    parts at once (known bugs, batch 31: ``pi/2 - atan(x)``, the integrand
    of ``atan(1/(x - c))`` over ``(0, 1)`` at ``c = 0``, spent 10 s on the
    Mellin route before the antiderivative).

    >>> from sympy_extras.core import Symbol, pi
    >>> from sympy_extras.functions import atan, exp
    >>> from sympy_extras.integrals.antiderivative import _arctangent_shape
    >>> x = Symbol('x')
    >>> _arctangent_shape(pi/2 - x**2*atan(2*x + 1), x), _arctangent_shape(atan(x)**2, x)
    (True, False)
    >>> _arctangent_shape(exp(x)*atan(x), x)
    False
    """
    nodes = [node for node in f.atoms(Application) if node.has(x)]
    if len(nodes) != 1 or not isinstance(nodes[0], Atan) or not _linear(as_expr(nodes[0].args[0]), x):
        return False
    e = _fresh('e')
    replacement: dict[Basic, Basic] = {nodes[0]: e}
    substituted = as_expr(f._xreplace_evaluated(replacement))
    if substituted.is_polynomial(x, e) is not True:
        return False
    return substituted.diff(e).diff(e) == 0


def _half_angle_shape(f: Expr, x: Symbol) -> bool:
    """Whether the half-angle method of :mod:`.indefinite` integrates
    ``f`` (the bug: ``sqrt(2 + 2*sin(x))`` over ``(0, 2*pi)``, whose
    antiderivative that method has at once, went through the quarter
    periods first, where the methods spent a minute on the substituted
    forms)."""
    from .indefinite import _half_angle_radical
    return f.has(Sin, Cos) and _half_angle_radical(f, x, None) is not None


def _error_functions(f: Expr) -> list[Expr]:
    return [factor for factor in Mul.make_args(f) if isinstance(factor, Erf)]


def _error_function_shape(f: Expr, x: Symbol) -> bool:
    errors = _error_functions(f)
    return len(errors) == 1 and elementary_polynomial(f / errors[0], x)


def by_parts_shape(f: Expr, x: Symbol) -> bool:
    """Whether ``f`` is a polynomial in ``x`` and exponentials times ``log(x)``.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import exp, log
    >>> from sympy_extras.integrals.antiderivative import by_parts_shape
    >>> x = Symbol('x')
    >>> by_parts_shape(x**3*exp(-x)*log(x), x), by_parts_shape(x*log(x), x)
    (True, False)
    """
    logarithms = [factor for factor in Mul.make_args(f) if isinstance(factor, Log)]
    if len(logarithms) != 1 or logarithms[0] != log(x):
        return False
    g = f / log(x)
    return not g.has(Log) and elementary_polynomial(g, x) and g.has(Exp)


def _error_function_by_parts(f: Expr, x: Symbol) -> Optional[Expr]:
    """``g(x)*erf(k*x)`` for a polynomial ``g`` in ``x`` and in elementary
    functions of linear arguments, by parts: ``G*erf(k*x) -
    2*k/sqrt(pi)*Integral(G*exp(-k**2*x**2))``, the last integrated term
    by term with the exponentials combined (``exp(-w**2 - w)`` completes
    its square at once, where ``integrate`` spent a minute on
    ``cosh(u - w)*exp(-w**2)``): ``sinh(u - w)*erf(w)`` over ``(0, u)``
    (Maxima's ``laplace`` 57). ``None`` for another shape."""
    errors = _error_functions(f)
    if len(errors) != 1:
        return None
    argument = as_expr(errors[0].args[0])
    k, variable = argument.as_independent(x, as_Add=False)
    if variable != x or k.has(x):
        return None
    g = f / errors[0]
    if g.has(Erf) or not elementary_polynomial(g, x):
        return None
    plain = _fresh(x.name)
    g = g.subs(x, plain)
    budget = _budget(8)
    G = elementary_antiderivative(g, plain, budget)
    if G is None:
        return None
    remainder = expand(G.rewrite(Exp) * exp(-k**2 * plain**2))
    H: Expr = S.Zero
    for term in Add.make_args(remainder):
        piece = elementary_antiderivative(powsimp(term, combine='exp'), plain, budget)
        if piece is None:
            return None
        H = H + piece
    return (G * erf(k * plain) - 2 * k / sqrt(pi) * H).subs(plain, x)


def _logarithm_by_parts(f: Expr, x: Symbol) -> Optional[Expr]:
    """``g(x)*log(x)`` for a polynomial ``g`` in ``x`` and in exponentials
    of linear arguments, by parts: ``G*log(x) - Integral(G/x)`` with ``G``
    the antiderivative of ``g``, the last an exponential integral
    (``u**3*exp(-u)*log(u)`` in two seconds, where ``integrate`` took
    six). ``None`` for another shape."""
    if not by_parts_shape(f, x):
        return None
    # on a plain dummy: the rules are slower on a symbol declared
    # positive (the assumptions are consulted at every step)
    plain = _fresh(x.name)
    g = (f / log(x)).subs(x, plain)
    budget = _budget(8)
    G = elementary_antiderivative(g, plain, budget)
    if G is None:
        return None
    # (with a parameter in the exponent: the branch of its generic
    # values; the bug: exp(a*x)*log(x) had no antiderivative, the rules
    # giving Piecewise((x, Eq(a, 0)), (exp(a*x)/a, True)) for the
    # exponential, which they do not divide by x and integrate again)
    G = generic_antiderivative(G, plain)
    H = elementary_antiderivative(cancel(G / plain), plain, budget)
    if H is None:
        return None
    return (G * log(plain) - generic_antiderivative(H, plain)).subs(plain, x)


#: the integral functions whose derivatives are elementary
_INTEGRAL_FUNCTIONS: Final[tuple[type[Basic], ...]] = (EiNode, SiNode, CiNode, ShiNode, ChiNode)


def _integral_function_by_parts(f: Expr, x: Symbol) -> Optional[Expr]:
    """``g(x)*S(k*x + c)`` for one of the integral functions ``S`` (``Ei``,
    ``Si``, ``Ci``, ``Shi``, ``Chi``) of an argument linear in ``x`` and
    a polynomial ``g`` in ``x`` and in elementary functions of linear
    arguments, by parts: ``G*S - Integral(G*S')`` with ``G`` the
    antiderivative of ``g`` (the branch of the generic values of the
    parameters) and ``S'`` elementary, ``k*exp(k*x + c)/(k*x + c)`` for
    ``Ei``; ``Ei(a*x)`` gives ``x*Ei(a*x) - exp(a*x)/a`` (the bug: it
    had no antiderivative with a parameter ``a``, and its integral over
    ``(0, 1)`` came back unevaluated). ``None`` for another shape."""
    nodes = [factor for factor in Mul.make_args(f) if isinstance(factor, _INTEGRAL_FUNCTIONS) and factor.has(x)]
    if len(nodes) != 1 or not _linear(as_expr(nodes[0].args[0]), x):
        return None
    g = f / nodes[0]
    if g.has(*_INTEGRAL_FUNCTIONS) or not elementary_polynomial(g, x):
        return None
    plain = _fresh(x.name)
    node = as_expr(nodes[0].subs(x, plain))
    budget = _budget(8)
    argument = as_expr(node.args[0])
    # (for a constant g the antiderivative which vanishes with the
    # argument: (k*x + c)/k, which cancels the denominator of S')
    G = elementary_antiderivative(g.subs(x, plain), plain, budget) if g.has(x) \
        else g * argument / argument.diff(plain)
    if G is None:
        return None
    G = generic_antiderivative(G, plain)
    remainder = expand(cancel(G * node.diff(plain)))
    H: Expr = S.Zero
    for term in Add.make_args(remainder):
        piece = elementary_antiderivative(term, plain, budget)
        if piece is None:
            return None
        H = H + generic_antiderivative(piece, plain)
    return (G * node - H).subs(plain, x)


def _not_real(p: Expr, assumptions: Assumptions) -> bool:
    """Whether ``p`` is not real once the parameters the assumptions make
    real are taken as such: ``(log(3 - 2*sqrt(2)) + I*pi)/(2*n)`` for
    ``n > 0`` (a singularity of an antiderivative in ``exp(2*n*t)`` which
    lies off the real line, where SymPy's ``singularities`` leaves it
    intersected with the range)."""
    replacement: dict[Basic, Basic] = {}
    for q in p.free_symbols:
        if not isinstance(q, Symbol):
            continue
        if ask(q > 0, assumptions) is True:
            replacement[q] = _fresh(q.name, positive=True)
        elif ask(q < 0, assumptions) is True:
            replacement[q] = _fresh(q.name, negative=True)
        elif q.is_extended_real or ask(element(q, Reals), assumptions):
            replacement[q] = _fresh(q.name, real=True)
    if not replacement:
        return False
    substituted = as_expr(p._xreplace_evaluated(replacement))
    if substituted.is_extended_real is False:
        return True
    imaginary = im(substituted)
    return not imaginary.has(Im) and imaginary.is_zero is False


def _points_in(points: list[Expr], a: Expr, b: Expr, assumptions: Assumptions) -> Optional[list[Expr]]:
    """The points strictly inside ``(a, b)``, sorted; ``None`` when a
    position is undecided."""
    inside: list[Expr] = []
    for p in points:
        if p.is_extended_real is False or _not_real(p, assumptions):
            continue
        below = True if a == -oo else ask(p > a, assumptions)
        above = True if b == oo else ask(p < b, assumptions)
        if below is None or above is None:
            return None
        if below and above and p not in inside:
            inside.append(p)
    for i in range(len(inside)):
        for j in range(i + 1, len(inside)):
            if ask(inside[i] < inside[j], assumptions) is None:
                return None
    return sorted(inside, key=lambda p: sum(1 for q in inside if ask(q < p, assumptions)))


def _real_zeros(u: Expr, x: Symbol, facts: list[Boolean]) -> Optional[list[Expr]]:
    """The real zeros of ``u`` in ``x`` under the facts by the native
    solve, none when ``u`` has a sign under them; ``None`` when they are
    not a finite set or the time is up."""
    while isinstance(u, Abs):
        # the zeros of the absolute value are those of its argument (the
        # rational argument stays with the native analysis)
        u = as_expr(u.args[0])
    try:
        signed = ask(u > 0, facts) is True or ask(u < 0, facts) is True
    except NonRealComparison:
        # a target which is not real (x + I, from the antiderivative
        # log(x + I) of 1/(x + I)) has no sign: its real zeros are the
        # solver's (the bug: the comparison raised, and the integral of
        # exp(I*x)/(x**2 + 1)**2 over the real line, whose half-lines
        # tried this antiderivative, came back unevaluated)
        signed = False
    if signed:
        # no zero on the range (exp(2*n*t) - 2*sqrt(2) + 3 for n > 0,
        # where the solver answers a ConditionSet; the absolute value of
        # sin(x)/tan(1) - cos(x) on (0, 1), an unsimplified intersection
        # of image sets)
        return []
    zeros = attempt(lambda: solve(u, x, facts, domain=Reals), settings.timeout, native=True)
    if zeros is None:
        return None
    return real_candidates(zeros, x)


def at_fixed_parameters(zeros: Set, x: Symbol) -> bool:
    """Whether a part of a set of zeros is the case of the solver at
    values of the parameters which an equation fixes: ``ConditionSet(x,
    Eq(a, 0) & Eq(b, 0), Reals)`` beside ``b/a`` for the zeros of ``a*x
    - b``, ``ConditionSet(x, Eq(a, 0), {-1})`` beside the two roots of
    ``a*x**2 + x + 1`` (the case in which the leading coefficient
    vanishes, which the solver gives over the reals). The candidates to
    place against a range are those of the other values of the
    parameters: such a part gives none (the statement that a solution
    is real, ``Eq(im(...), 0)``, is no such equation)."""
    if not isinstance(zeros, ConditionSet) or x in zeros.condition.free_symbols:
        return False
    return any(isinstance(c, Eq) and not c.atoms(Application) for c in And.make_args(zeros.condition))


def real_candidates(zeros: Set, x: Symbol) -> Optional[list[Expr]]:
    """The candidates for the real elements of a set of solutions of the
    native ``solve`` over the reals: the points of a finite set, those of
    ``Intersection({...}, Reals)`` and of a set under a condition ``c``
    on the parameters, ``ConditionSet(x, c, {...})`` (solutions which
    are real numbers, or satisfy the statements on the unknown, at some
    values of the parameters only: ``sqrt(a)`` under ``a >= 0`` for
    ``x**2 = a``, ``c`` under ``(c > 0) & (c < 1)`` for ``x = c`` on
    ``(0, 1)``), and those of the parts of a union (none for a part
    at fixed values of the parameters, :func:`at_fixed_parameters`);
    ``None`` for another set. The callers place the candidates against the range, or
    drop those which are not real for real parameters.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.assumptions.solve import solve
    >>> from sympy_extras.integrals.antiderivative import real_candidates
    >>> from sympy_extras.sets import Reals
    >>> x, a = Symbol('x'), Symbol('a')
    >>> real_candidates(solve(x**2 - a, x, None, domain=Reals), x)
    [-sqrt(a), sqrt(a)]
    """
    if zeros is EmptySet or at_fixed_parameters(zeros, x):
        return []
    if isinstance(zeros, FiniteSet):
        return [as_expr(p) for p in zeros.args]
    if isinstance(zeros, Intersection) and len(zeros.args) == 2:
        finite = [part for part in zeros.args if isinstance(part, FiniteSet)]
        if len(finite) == 1 and any(part is Reals for part in zeros.args):
            return [as_expr(p) for p in finite[0].args]
        return None
    if isinstance(zeros, ConditionSet) and x not in zeros.condition.free_symbols:
        return real_candidates(zeros.base_set, x)
    if isinstance(zeros, Union):
        points: list[Expr] = []
        for part in zeros.args:
            listed = real_candidates(part, x) if isinstance(part, Set) else None
            if listed is None:
                return None
            points.extend(p for p in listed if p not in points)
        return points
    return None


def _integer_values(u: Expr, x: Symbol, facts: list[Boolean], last: Optional[int]) -> Optional[list[Expr]]:
    """The real points where ``u`` is an integer, at most ``last`` when it
    is given; ``None`` when the range of ``x`` under the facts gives no
    bounds of ``u`` up to 64, or the points are not found."""
    def least(v: Expr) -> Optional[int]:
        """An integer ``k`` with ``v > -k``."""
        try:
            return next((k for k in (0, 1, 2, 4, 8, 16, 32, 64) if ask(v > -k, facts) is True), None)
        except NonRealComparison:
            return None
    below = least(u)
    above = last if last is not None else least(-u)
    if below is None or above is None:
        return None
    points: list[Expr] = []
    for value in range(1 - below, above + 1):
        found = _real_zeros(u - value, x, facts)
        if found is None:
            return None
        points.extend(p for p in found if p not in points)
    return points


# PORTED FROM SYMPY: sympy/calculus/singularities.py:singularities
def singularities(f: Expr, x: Symbol, assumptions: Assumptions = None,
                  zeros: Optional[Callable[[Expr], Optional[list[Expr]]]] = None) -> Optional[list[Expr]]:
    """The real isolated singularities of ``f`` in ``x`` as SymPy's
    ``singularities`` finds them, under the assumptions (``x > a`` and ``x
    < b`` for a range): the zeros of the bases of the negative powers
    once the trigonometric and hyperbolic functions are written in
    cosines, of the arguments of ``log``, ``asech``, ``acsch``, and the
    points ``1`` and ``-1`` of the arguments of ``atanh`` and ``acoth``;
    ``None`` when a set of zeros is not finite or not found. ``zeros``,
    when given, finds the real zeros of a target first (a cheaper rule for
    the caller's range, ``None`` when it does not apply).

    >>> from sympy_extras.core import Symbol, pi
    >>> from sympy_extras.functions import log, tan
    >>> from sympy_extras.integrals.antiderivative import singularities
    >>> x = Symbol('x')
    >>> singularities(1/(x**2 - 1) + log(x + 2), x)
    [-1, 1, -2]
    """
    e = f.rewrite(Sec, Csc, Cot, Tan, Cos)
    e = e.rewrite(Sech, Csch, Coth, Tanh, Cosh)
    targets: list[Expr] = []
    for node in e.atoms(Pow):
        if not isinstance(node, Pow):
            continue
        if node.exp.is_infinite:
            return None
        if node.exp.is_negative:
            # XXX (SymPy): an exponent of varying sign is not handled
            targets.append(node.base)
    for node in f.atoms(Log, Asech, Acsch):
        targets.append(as_expr(node.args[0]))
    for node in f.atoms(Atanh, Acoth):
        targets.append(as_expr(node.args[0]) - 1)
        targets.append(as_expr(node.args[0]) + 1)
    # not SymPy's, which finds no singularity of gamma, zeta, li or Ei: the logarithmic points of the integral
    # functions, the pole of zeta and those of the functions of the family of gamma
    for node in f.atoms(EiNode, CiNode, ChiNode, LiNode, OffsetLiNode, Expint, BesselY, BesselK):
        targets.append(as_expr(node.args[-1]))
    for node in f.atoms(LiNode, OffsetLiNode, Zeta):
        targets.append(as_expr(node.args[0]) - 1)
    facts = _facts(assumptions)
    points: list[Expr] = []
    for node in f.atoms(Gamma, LogGamma, PolyGamma, DiGamma, TriGamma, Factorial):
        u = as_expr(node.args[-1])
        if u.has(x):
            poles = _integer_values(u + 1 if isinstance(node, Factorial) else u, x, facts, 0)
            if poles is None:
                return None
            points.extend(p for p in poles if p not in points)
    for u in targets:
        if not u.has(x):
            continue
        found = None if zeros is None else zeros(u)
        if found is None:
            found = _real_zeros(u, x, facts)
        if found is None:
            return None
        points.extend(p for p in found if p not in points)
    return points


def discontinuities(F: Expr, x: Symbol, a: Expr, b: Expr,
                    assumptions: Assumptions = None) -> Optional[list[Expr]]:
    """The points of ``(a, b)`` where the antiderivative ``F`` may be
    discontinuous: its singularities (poles, zeros of the arguments of
    logarithms) and the poles of the arguments of ``atan`` and ``acot``
    (where ``atan`` jumps by ``pi``) and the zeros of those of ``acot``,
    together with the kinks of ``Abs``, ``sign``, ``Heaviside`` and
    ``Piecewise`` and the jumps of ``floor``, ``ceiling`` and ``frac``;
    ``None`` when they cannot be located.

    >>> from sympy_extras.core import Symbol, Integer, S
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.antiderivative import discontinuities
    >>> x = Symbol('x')
    >>> discontinuities(log(x - 1) + 1/(x - 2), x, S.Zero, Integer(3))
    [1, 2]
    """
    bounded = _bounded(assumptions, x, a, b)
    candidates = singularities(F, x, bounded)
    if candidates is None:
        return None
    arguments: list[Expr] = []
    for node in F.atoms(Atan, Acot):
        if node.has(x):
            _, denominator = as_expr(node.args[0]).as_numer_denom()
            if denominator.has(x):
                arguments.append(denominator)
            if isinstance(node, Acot):
                arguments.append(as_expr(node.args[0]))  # (acot(x) jumps by pi at 0)
    for node in F.atoms(Log):
        if node.has(x):
            arguments.append(as_expr(node.args[0]))
    for node in F.atoms(Abs, Sign, Heaviside):
        if node.has(x):
            arguments.append(as_expr(node.args[0]))
    for node in F.atoms(Piecewise):
        for pair in node.args:
            if not isinstance(pair, ExprCondPair):
                continue
            for relation in pair.cond.atoms(Relational):
                if isinstance(relation, Relational):
                    difference = relation.lhs - relation.rhs
                    if difference.has(x):
                        arguments.append(difference)
    for node in F.atoms(Floor, Ceiling, Frac):
        if node.has(x):
            jumps = _integer_values(as_expr(node.args[0]), x, bounded, None)
            if jumps is None:
                return None
            candidates.extend(jumps)
    for u in arguments:
        zeros = _real_zeros(u, x, bounded)
        if zeros is None:
            return None
        candidates.extend(zeros)
    branched = [as_expr(node.args[0]) for node in F.atoms(Log) if node.has(x)]
    branched.extend(node.base for node in F.atoms(Pow)
                    if isinstance(node, Pow) and node.base.has(x) and node.exp.is_integer is not True)
    # (only an argument with the imaginary unit leaves the real line for
    # a real x: the others are real where defined, and their imaginary
    # parts are slow to take)
    for u in dict.fromkeys(u for u in branched if u.has(I)):
        crossings = _cut_crossings(u, x, bounded)
        if crossings is None:
            return None
        candidates.extend(crossings)
    return _points_in(candidates, a, b, assumptions)


def _cut_crossings(u: Expr, x: Symbol, facts: list[Boolean]) -> Optional[list[Expr]]:
    """The points of the real line where ``u``, the argument of a
    logarithm or the base of a power with a non-integer exponent, crosses
    the cut of the principal branch, the negative real numbers, from the
    upper half plane to the lower one or back (the zeros of its imaginary
    part at which its real part may be negative): ``exp(I*x)**I`` jumps at
    ``x = pi``, where ``exp(I*x)`` crosses ``-1`` (the bug: its integral
    over ``(0, 4*pi)`` was ``1 - exp(-4*pi)``, the value of ``exp(-x)``,
    which ignores the jumps of ``log(exp(I*x)) = I*x - 2*pi*I*k``). None for
    a real ``u``; ``None`` when they cannot be located."""
    from sympy_extras.functions.elementary.complexes import Re, re
    r = Dummy('r', real=True)
    imaginary = im(u.xreplace({x: r}))
    if imaginary == 0 or not imaginary.has(r):
        # (a constant imaginary part: the argument never crosses the cut,
        # or stays on the real line, where the zeros are the jumps)
        return []
    if imaginary.has(Im, Re):
        return None
    # (the facts on x itself, x > 0 for a positive x, are true and gone)
    signs = [r > 0] if x.is_positive is True else [r < 0] if x.is_negative is True else []
    signs += [r >= 0] if x.is_nonnegative is True else [r <= 0] if x.is_nonpositive is True else []
    zeros = _real_zeros(imaginary, r, signs + [to_boolean(fact.xreplace({x: r})) for fact in facts])
    if zeros is None:
        return None
    crossings: list[Expr] = []
    for zero in zeros:
        real_part = re(u.xreplace({x: zero}))
        try:
            positive = ask(real_part > 0, facts) is True
        except NonRealComparison:
            positive = False
        if not positive:
            crossings.append(zero)
    return crossings


def _facts(assumptions: Assumptions) -> list[Boolean]:
    if assumptions is None:
        return []
    if isinstance(assumptions, (Basic, bool)):
        return [to_boolean(assumptions)]
    return [to_boolean(s) for s in assumptions]


def _bounded(assumptions: Assumptions, x: Symbol, a: Expr, b: Expr) -> list[Boolean]:
    facts: list[Boolean] = []
    if a != -oo:
        facts.append(x > a)
    if b != oo:
        facts.append(x < b)
    return facts + _facts(assumptions)


def select_branch(F: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions = None) -> Optional[Expr]:
    """The branch of a ``Piecewise`` antiderivative which holds on
    ``(a, b)``, decided at a sample point of the range under the
    assumptions (the conditions of SymPy's antiderivatives are on the
    variable, ``x > 1``); ``None`` when a condition cannot be decided or
    the branches change inside the range (the bug: ``limit`` of a
    ``Piecewise`` with an infinite value on the branch of the range gave
    0, and the area of a disc came out as 0).

    >>> from sympy_extras.core import Symbol, Integer, S
    >>> from sympy_extras.functions import Piecewise
    >>> from sympy_extras.integrals.antiderivative import select_branch
    >>> t = Symbol('t')
    >>> F = Piecewise((t**2, t > 1), (t**3, True))
    >>> select_branch(F, t, Integer(2), Integer(3)), select_branch(F, t, S.Zero, Integer(2))
    (t**2, None)
    """
    if a == -oo and b == oo:
        sample: Expr = S.Zero
    elif a == -oo:
        sample = b - 1
    elif b == oo:
        sample = a + 1
    else:
        sample = (a + b) / 2
    result = F
    for node in result.atoms(Piecewise):
        chosen: Optional[Expr] = None
        for pair in node.args:
            if not isinstance(pair, ExprCondPair):
                return None
            value, condition = pair.expr, pair.cond
            if condition is true:
                chosen = value
                break
            # the same branch must hold on the whole range: no condition
            # met on the way may change inside it
            for atom in condition.atoms(Relational):
                if not isinstance(atom, Relational):
                    continue
                zeros = attempt(lambda: solve(atom.lhs - atom.rhs, x, _bounded(assumptions, x, a, b), domain=Reals),
                                settings.timeout, native=True)
                if zeros is None or zeros is not EmptySet:
                    return None
            holds = ask(to_boolean(condition.subs(x, sample)), assumptions)
            if holds is None:
                return None
            if holds:
                chosen = value
                break
        if chosen is None:
            return None
        result = as_expr(result._xreplace_evaluated({node: chosen}))
    return result


def _equalities_of_parameters(condition: Boolean, x: Symbol) -> bool:
    """Whether ``condition`` is built of equations (``Eq(b, 0)``,
    ``Eq(a, b) & Eq(b, 0)``) free of ``x``: it holds on a set of measure
    zero of the parameters."""
    if condition.has(x):
        return False
    if isinstance(condition, Eq):
        return True
    if isinstance(condition, (And, Or)):
        return all(isinstance(c, Boolean) and _equalities_of_parameters(c, x) for c in condition.args)
    return False


def generic_antiderivative(F: Expr, x: Symbol) -> Expr:
    """``F`` with each ``Piecewise`` whose cases before the last are
    isolated values of the parameters (``Eq(b, 0)``) replaced by its
    last, generic branch (and each ``Piecewise((generic, Ne(b, 0)),
    (special, True))``, the form of the rules for a single value, by its
    first): the antiderivative for the generic values of
    the parameters, whose isolated values the definite driver gives cases
    of their own (:mod:`sympy_extras._special_values`).

    >>> from sympy_extras.core import symbols, Eq
    >>> from sympy_extras.functions import Piecewise, sin
    >>> from sympy_extras.integrals.antiderivative import generic_antiderivative
    >>> x, b = symbols('x b')
    >>> generic_antiderivative(x/2 - Piecewise((x, Eq(b, 0)), (sin(2*b*x)/(2*b), True))/2, x)
    x/2 - sin(2*b*x)/(4*b)
    """
    replacement: dict[Basic, Basic] = {}
    for node in F.atoms(Piecewise):
        pairs = [pair for pair in node.args if isinstance(pair, ExprCondPair)]
        if len(pairs) != len(node.args) or len(pairs) < 2 or pairs[-1].cond is not true:
            continue
        if all(_equalities_of_parameters(pair.cond, x) for pair in pairs[:-1]):
            replacement[node] = pairs[-1].expr
        elif len(pairs) == 2 and isinstance(pairs[0].cond, Ne) and not pairs[0].cond.has(x):
            replacement[node] = pairs[0].expr
    if not replacement:
        return F
    generic = as_expr(F._xreplace_evaluated(replacement))
    # a nested Piecewise of the same kind inside a generic branch
    return generic if generic == F else generic_antiderivative(generic, x)


#: the functions continuous at every complex argument, and those
#: continuous at every real one (their branch points off the real line)
_ENTIRE: Final[tuple[type[Basic], ...]] = (Exp, Sin, Cos, Sinh, Cosh)
_CONTINUOUS_ON_REALS: Final[tuple[type[Basic], ...]] = (Atan, Tanh, Asinh)


def continuous_at(F: Expr, x: Symbol, point: Expr, assumptions: Assumptions = None, generic: bool = False) -> bool:
    """Whether ``F``, as a function of a real ``x``, is proved continuous
    at ``x = point`` under the assumptions, by its tree: sums, products,
    ``Abs``, the entire functions (``Si`` and ``Shi`` among them),
    ``atan``, ``tanh`` and ``asinh`` of a real argument, integer powers
    of a base nonzero at the point, other powers and logarithms of a
    base positive there, ``log(Abs(u))``, ``Ei(u)``, ``Ci(u)`` and
    ``Chi(u)`` with a real ``u`` nonzero there. Anything else is not
    claimed (``False``). With ``generic`` a real ``u`` which is at the
    point a polynomial in the parameters, not the zero one, counts as
    nonzero: the claim is then for the generic values of the parameters,
    those off the zero sets of such polynomials (``Ei(a*x)`` at ``x = 1``
    for a real ``a``, which is not continuous there for ``a = 0``).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import log, abs_
    >>> from sympy_extras.integrals.antiderivative import continuous_at
    >>> x, a = symbols('x a')
    >>> continuous_at(log(abs_(x - 1)), x, a, a > 1), continuous_at(log(abs_(x - 1)), x, a, a > 0)
    (True, False)
    """
    def nonzero(u: Expr) -> bool:
        at = u.subs(x, point)
        if ask(at > 0, assumptions) is True or ask(at < 0, assumptions) is True:
            return True
        symbols = sorted((q for q in at.free_symbols if isinstance(q, Symbol)), key=lambda q: q.name)
        return generic and bool(symbols) and at.is_polynomial(*symbols) is True and expand(at) != 0 \
            and ask(element(at, Reals), assumptions) is True

    def positive(u: Expr) -> bool:
        return ask(u.subs(x, point) > 0, assumptions) is True

    def real(u: Expr) -> bool:
        return ask(element(u.subs(x, point), Reals), assumptions) is True

    def continuous(e: Expr) -> bool:
        if not e.has(x) or e == x:
            return True
        if isinstance(e, (Add, Mul)):
            return all(continuous(as_expr(arg)) for arg in e.args)
        if isinstance(e, Pow):
            base, exponent = e.base, e.exp
            if not continuous(base) or not continuous(exponent):
                return False
            if exponent.has(x) or not isinstance(exponent, Integer):
                return positive(base)
            return exponent.is_nonnegative is True or nonzero(base)
        if not isinstance(e, Application) or len(e.args) != 1:
            return False
        u = as_expr(e.args[0])
        if not continuous(u):
            return False
        if isinstance(e, (Abs, SiNode, ShiNode) + _ENTIRE):
            return True
        if isinstance(e, _CONTINUOUS_ON_REALS):
            return real(u)
        if isinstance(e, (EiNode, CiNode, ChiNode)):
            return real(u) and nonzero(u)
        if isinstance(e, Log):
            return nonzero(as_expr(u.args[0])) if isinstance(u, Abs) else positive(u)
        return False

    return continuous(F)


def one_sided_limit(F: Expr, x: Symbol, point: Expr, direction: str,
                    assumptions: Assumptions = None) -> Optional[Expr]:
    """``lim F(x)`` as ``x`` tends to ``point`` from the side ``'+'`` or
    ``'-'`` (``F(point)`` when ``F`` is continuous there); ``oo`` or
    ``-oo`` for a signed infinity, and ``None`` when the limit does not
    exist (an oscillation, ``AccumBounds``), is complex infinite, or
    cannot be found.

    >>> from sympy_extras.core import Symbol, S, oo
    >>> from sympy_extras.functions import atan, sin
    >>> from sympy_extras.integrals.antiderivative import one_sided_limit
    >>> x = Symbol('x')
    >>> one_sided_limit(atan(x), x, oo, '-'), one_sided_limit(-1/x, x, S.Zero, '+')
    (pi/2, -oo)
    >>> one_sided_limit(sin(x), x, oo, '-') is None
    True
    """
    if point == oo and F.has(PolyLog) and not F.has(I) \
            and all(s.is_extended_real is True for s in F.free_symbols - {x}):
        # polylogarithms at infinity, which the limits do not expand: the
        # inversion formulas (the bug: log(t + 1)/((t + 1)*(t + 2)) over
        # (0, oo), pi**2/12, came back unevaluated, its antiderivative
        # log(t + 1)**2/2 - log(t + 1)*log(t + 2) - polylog(2, -t - 1)
        # having no limit); with real coefficients, so that no argument
        # tends to a cut from a side its lower terms choose
        from .logarithmic import limit_at_infinity
        value = limit_at_infinity(F, x)
        if value is None:
            value = attempt(lambda: limit(F, x, point, assumptions=assumptions), settings.timeout, native=True)
    elif point == oo or point == -oo:
        value = attempt(lambda: limit(F, x, point, assumptions=assumptions), settings.timeout, native=True)
    elif not point.is_number and continuous_at(F, x, point, assumptions):
        # a symbolic point at which F is continuous: its value there,
        # without the limit (the series of the limit at a symbolic point
        # took seconds for log(Abs(x - 1)) at x = a with a > 1, and the
        # cases of 1/(x**2 - 1) over (a, b) ran out of their budget)
        value = F.subs(x, point)
    elif point.is_number and F.free_symbols - {x} and continuous_at(F, x, point, assumptions, True) \
            and not F.subs(x, point).has(oo, -oo, zoo, nan):
        # a number at which F is continuous for the generic values of its
        # parameters: its value there (the limit under the assumptions
        # took ten seconds for exp(a*x)*log(x)/a - Ei(a*x)/a at x = 1 with
        # a real a, case by case on its sign, and the integral over (0,
        # 1) ran out of its time)
        value = F.subs(x, point)
    else:
        value = attempt(lambda: limit(F, x, point, direction, assumptions=assumptions), settings.timeout,
                        native=True)
        if (value is None or value.has(Limit)) and not point.is_number:
            # a symbolic point, where limit gives up: the value of F there
            # when it is finite (the bug: the arcsine of a real antiderivative
            # had no limit at the algebraic bound -sqrt(1 - x**2) of a cell)
            value = F.subs(x, point)
    if isinstance(value, Piecewise):
        value = _generic_limit(F, x, point, direction, value, assumptions)
    if value is None:
        return None
    if value == oo or value == -oo:
        return value
    if value.has(oo, -oo, zoo, nan, Limit, Piecewise, AccumBounds):
        return None
    if value.free_symbols - F.free_symbols - point.free_symbols:
        # a dummy of an unevaluated inner limit leaked (the symbols of a
        # symbolic point are its own: the bug refused every limit at the
        # algebraic bound -sqrt(1 - x**2) of a cell)
        return None
    return value


def _generic_limit(F: Expr, x: Symbol, point: Expr, direction: str, cases: Piecewise,
                   assumptions: Assumptions) -> Optional[Expr]:
    """The one expression for a limit which the limit under the
    assumptions gives case by case on the parameters (the sign of a
    real ``a``): the limit of the core, taken for the generic values of
    the parameters, when it agrees with every case which is not an
    isolated value of them, at a sample of the parameters in the case
    (the bug: ``exp(a*x)*log(x)/a - Ei(a*x)/a`` at ``0`` from above is
    ``(-log(Abs(a)) - EulerGamma)/a`` for a real ``a``, which the cases
    ``a > 0``, ``a < 0`` and ``Eq(a, 0)`` hid, and the integrals of
    ``exp(a*x)*log(x)`` and ``Ei(a*x)`` over ``(0, 1)`` came back
    unevaluated); ``None`` otherwise. The isolated values are left to
    the cases of the special values of the driver."""
    from sympy_extras.core.limits import limit as generic_limit
    pairs = [pair for pair in cases.args if isinstance(pair, ExprCondPair)]
    kept = [pair for pair in pairs if not _equalities_of_parameters(pair.cond, x)]
    if not kept or len(pairs) != len(cases.args):
        return None
    if point == oo or point == -oo:
        generic = attempt(lambda: generic_limit(F, x, point), _budget(8), native=True)
    else:
        generic = attempt(lambda: generic_limit(F, x, point, direction), _budget(8), native=True)
    if generic is None or generic.has(oo, -oo, zoo, nan, Limit, Piecewise, AccumBounds):
        return None
    symbols = sorted((q for q in F.free_symbols | point.free_symbols if isinstance(q, Symbol) and q != x),
                     key=lambda q: q.name)
    rng = random.Random(str((F, point, direction)))
    for pair in kept:
        if pair.expr.has(oo, -oo, zoo, nan, Limit, Piecewise, AccumBounds):
            return None
        under: list[Boolean] = [pair.cond]
        under.extend(_items(assumptions))
        values = sample_values(symbols, under, rng)
        if values is None:
            return None
        difference = reliable_value(generic - pair.expr, 20, values)
        number = None if difference is None else numeric_value(difference, 70)
        if number is None or abs(complex(number)) > 1e-12:
            return None
    return generic


def _prepared(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions, late: bool,
              known: Optional[Expr], step: Optional[AntiderivativeStep]) -> Optional[Expr]:
    """The antiderivative (``known``, or by the ``step``) on its branch of
    the range; ``None`` when there is none or the branch is undecided."""
    if known is not None:
        F: Optional[Expr] = known
    elif step is not None:
        F = step(f, x, assumptions, late)
    else:
        F = antiderivative(f, x, assumptions, late)
    if F is None:
        return None
    F = cancelled_logarithms(F, x)
    if F.has(Piecewise):
        return select_branch(F, x, a, b, assumptions)
    return F


def cancelled_logarithms(F: Expr, x: Symbol) -> Expr:
    """``F`` with the rational arguments of its logarithms in ``x``
    cancelled when that makes them smaller: the same function, whose
    singularities the solver and ``ask`` find at once (the rational
    integrator's ``log(x - a/2 - b/2 + (a - b)/2)`` for ``1/((x - a)*(x -
    b))`` with ``a < b`` is ``log(x - b)``, and the cases of the integral
    over ``(0, 1)`` ran out of their budget on the first form).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.antiderivative import cancelled_logarithms
    >>> x, a, b = symbols('x a b')
    >>> cancelled_logarithms(log(x - a/2 - b/2 - (-a**2/2 + a*b - b**2/2)/(a - b)), x)
    log(-b + x)
    """
    def query(node: Basic) -> bool:
        return isinstance(node, Log) and node.has(x) and as_expr(node.args[0]).is_rational_function(x) is True

    def value(node: Basic) -> Basic:
        argument = as_expr(node.args[0])
        cancelled = cancel(argument)
        return log(cancelled) if _ops(cancelled) < _ops(argument) else node

    return as_expr(F.replace(query, value))


def _ops(e: Expr) -> int:
    return int(as_expr(count_ops(e)))


def _cut_points(f: Expr, F: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions) -> Optional[list[Expr]]:
    points = discontinuities(F, x, a, b, assumptions)
    if points is None:
        return None
    singular = singularities(f, x, _bounded(assumptions, x, a, b))
    if singular is None:
        return None
    return _points_in(singular + points, a, b, assumptions)


def antiderivative_integral(f: Expr, x: Symbol, a: ExprLike, b: ExprLike,
                            assumptions: Assumptions = None, late: bool = False,
                            known: Optional[Expr] = None,
                            step: Optional[AntiderivativeStep] = None) -> Optional[ConditionalValue]:
    """``Integral(f, (x, a, b))`` from an antiderivative ``F``, cut at the
    discontinuities of ``F`` and the singularities of ``f`` inside the
    range and evaluated by one-sided limits; ``oo`` or ``-oo`` when
    the limits are infinite of one sign (the integral diverges to it, as
    ``1/x**2`` over ``(-1, 1)``); ``None`` when there is no
    antiderivative, a point cannot be placed, a limit is unknown, or the
    infinities cancel (``1/x`` over ``(-1, 1)``, where the principal
    value is another question). An antiderivative already ``known`` is
    used instead of computing one (the cases of the parameters of the
    definite driver share it); otherwise the ``step`` computes it
    (:func:`antiderivative` by default).

    Examples
    ========

    >>> from sympy_extras.core import Symbol, S, oo, pi
    >>> from sympy_extras.functions import cos
    >>> from sympy_extras.integrals.antiderivative import antiderivative_integral
    >>> x = Symbol('x')
    >>> antiderivative_integral(1/(5 - 4*cos(x)), x, S.Zero, 2*pi)
    ConditionalValue(2*pi/3)
    >>> antiderivative_integral(1/(1 + x**2), x, -oo, oo)
    ConditionalValue(pi)
    >>> antiderivative_integral(1/x, x, S.Zero, S.One)
    ConditionalValue(oo)

    A native antiderivative keeps SymPy out (the rational integrator of
    :mod:`.risch.rationaltools`):

    >>> from sympy_extras.integrals.risch.rationaltools import ratint
    >>> antiderivative_integral(1/(x**2 - 4), x, S.Zero, S.One, step=lambda f, x, _, __: ratint(f, x))
    ConditionalValue(-log(3)/4)
    """
    a_, b_ = to_expr(a), to_expr(b)
    prepared = _prepared(f, x, a_, b_, assumptions, late, known, step)
    if prepared is None:
        return None
    complex_integrand = False
    if not (f.free_symbols - {x}) and a_.is_number and b_.is_number:
        from .branchcuts import complex_valued, continuous_definite_integral
        if complex_valued(f, x, a_, b_):
            # a complex integrand over a real range: the branch cuts of its
            # antiderivative, crossed along the range, are found exactly
            # and the antiderivative is made continuous (integration round
            # 32, task CP1; the bugs: asinh(1 - 2*I) + asinh(1 + 2*I), about
            # 2.94, for 1/sqrt(1 - (I*x + 2)**2) over (-1, 1), whose value
            # is 0.3048, the cut of asinh at 0 missed; a finite value for the
            # divergent -x/((x - 1)*sqrt(1 - I*x)) over (0, 1), the limit
            # of atan at its branch point I taken finite). When that method
            # declines, the cuts below are used, and the value must agree
            # with the quadrature over the pieces (the piece of
            # sqrt(x**3 - 2) over (0, 2**(1/3)) of the driver)
            value = continuous_definite_integral(f, x, a_, b_, prepared, assumptions)
            if value is not None:
                return ConditionalValue(value)
            complex_integrand = True
    F = real_logarithms(_on_the_real_line(prepared, x, a_, b_), x)
    more = _cut_points(f, F, x, a_, b_, assumptions)
    if more is None:
        return None
    bounds = [a_] + more + [b_]
    total: Expr = S.Zero
    for lower, upper in zip(bounds[:-1], bounds[1:]):
        right = one_sided_limit(F, x, upper, '-', assumptions)
        left = one_sided_limit(F, x, lower, '+', assumptions)
        if right is None or left is None:
            return None
        # an infinite limit is checked against the sign of the integrand
        # near the point (SymPy's limit of x**2*Shi(x)/2 - x*cosh(x)/2 +
        # sinh(x)/2 at oo is -oo; the function grows like x*exp(x)/4)
        if (right == oo or right == -oo) and not _integrand_has_sign(f, x, upper, '-', right, assumptions):
            return None
        if (left == oo or left == -oo) and not _integrand_has_sign(f, x, lower, '+', -left, assumptions):
            return None
        total = total + (right - left)
    if total.has(nan, zoo):
        # oo - oo: infinities of both signs, nothing is claimed
        return None
    if _not_real_number(total) and _real_on_range(f, x, bounds):
        # a real integrand has a real integral: a complex limit is wrong
        # (SymPy's and the core's limit of a real antiderivative of
        # u*log(1 - u**2)*atanh(u) at 1 from below is log(2)/2 - I*pi)
        return None
    if complex_integrand:
        from .branchcuts import _quadrature_agrees
        if _quadrature_agrees(f, x, bounds, total) is not True:
            return None
    return ConditionalValue(_absorbed(total))


def _on_the_real_line(F: Expr, x: Symbol, a: Expr, b: Expr) -> Expr:
    """``F`` with ``re(x)`` written ``x`` and ``im(x)`` written 0 when the
    range ``(a, b)`` is real: the same function on the range, whose jumps
    the solver finds (the bug: the ``floor((re(x)/2 + pi/4)/pi)`` of the
    antiderivative of ``sqrt(2 + 2*sin(x))`` was not solved, the
    antiderivative was refused after four seconds on every piece of the
    range, and the driver spent a minute before the endpoint values gave
    8 over ``(0, 2*pi)``).

    >>> from sympy_extras.core import Symbol, Integer, pi
    >>> from sympy_extras.functions import floor, re, im
    >>> from sympy_extras.integrals.antiderivative import _on_the_real_line
    >>> x = Symbol('x')
    >>> _on_the_real_line(floor(re(x)/pi) + im(x), x, Integer(0), 2*pi)
    floor(x/pi)
    """
    if not (a.is_extended_real is True and b.is_extended_real is True) or not F.has(Re, Im):
        return F
    rule: dict[Basic, Basic] = {}
    for node in F.atoms(Re, Im):
        if isinstance(node, (Re, Im)) and node.args[0] == x:
            rule[node] = x if isinstance(node, Re) else S.Zero
    return as_expr(F.subs(rule)) if rule else F


def _real_on_range(f: Expr, x: Symbol, bounds: list[Expr]) -> bool:
    """Whether ``f`` without parameters is real at a point inside every
    piece between the ``bounds`` (numbers, or infinities at the ends)."""
    if f.free_symbols - {x}:
        return False
    for lower, upper in zip(bounds[:-1], bounds[1:]):
        if not (lower.is_number and upper.is_number):
            return False
        if lower == -oo and upper == oo:
            sample: Expr = S.Zero
        elif lower == -oo:
            sample = upper - 1
        elif upper == oo:
            sample = lower + 1
        else:
            sample = (lower + upper) / 2
        try:
            value = reliable_value(f.subs(x, sample), 15)
        except ZeroDivisionError:
            return False
        if value is None or value.is_extended_real is not True:
            return False
    return True


def _not_real_number(total: Expr) -> bool:
    """Whether ``total`` has an imaginary part known to be nonzero."""
    imaginary = im(total)
    return not imaginary.has(Im) and imaginary.is_zero is False


def real_logarithms(F: Expr, x: Symbol) -> Expr:
    """``log(u)`` written ``log(Abs(u))`` for the real arguments ``u``
    depending on ``x`` whose coefficient in ``F`` does not depend on
    ``x``: the same antiderivative where ``u`` keeps its sign, real where
    ``u`` is negative (``log(sin(x)/tan(1) - cos(x))`` on ``(0, 1)`` is
    ``log(-u) + I*pi``, whose infinite limit at 1 the complex values make
    ``zoo``). A logarithm with a coefficient depending on ``x`` stays:
    ``x*log(Abs(x)) - x`` is no antiderivative of ``log(x)`` where ``x``
    is negative (the bug: the integral of ``log(x)`` over ``(0, b)`` was
    ``b*log(Abs(b)) - b``, which lacks ``I*pi*b`` for ``b < 0``).

    >>> from sympy_extras.core import Symbol, I
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.antiderivative import real_logarithms
    >>> x = Symbol('x')
    >>> real_logarithms(log(x - 1) + log(x + I), x)
    log(x + I) + log(Abs(x - 1))
    >>> real_logarithms(x*log(x) - x, x)
    x*log(x) - x
    """
    real = _fresh(x.name, real=True)

    def constant_coefficient(node: Basic) -> bool:
        t = Dummy('t')
        replaced = F.xreplace({node: t})
        if not isinstance(replaced, Expr):
            return False
        try:
            coefficient = replaced.diff(t)
        except (TypeError, ValueError):
            return False
        return not coefficient.has(x) and not coefficient.has(t)

    def query(node: Basic) -> bool:
        if not isinstance(node, Log) or not node.has(x) or isinstance(node.args[0], Abs):
            return False
        return as_expr(node.args[0]).subs(x, real).is_extended_real is True and constant_coefficient(node)

    def value(node: Basic) -> Basic:
        return log(abs_(as_expr(node.args[0])))

    return as_expr(F.replace(query, value))


def _absorbed(total: Expr) -> Expr:
    """``total`` with the finite numbers of a sum absorbed into its
    infinity: SymPy keeps ``-Si(1)/2 + oo`` as a sum (the finiteness of
    ``Si(1)`` is not known to it), which is ``oo`` (``sin(x)/x**3`` over
    ``(0, 1)``)."""
    if total == oo or total == -oo or not total.has(oo, -oo):
        return total
    infinite = [term for term in Add.make_args(total) if term.has(oo, -oo)]
    finite = [term for term in Add.make_args(total) if not term.has(oo, -oo)]
    if not finite or not all(term.is_number for term in finite):
        return total
    if all(term == oo for term in infinite):
        return oo
    if all(term == -oo for term in infinite):
        return -oo
    return total


def _integrand_has_sign(f: Expr, x: Symbol, point: Expr, side: str, infinity: Expr,
                        assumptions: Assumptions) -> bool:
    """Whether ``f`` has the sign of ``infinity`` (``oo`` or ``-oo``) at
    three points approaching ``point`` from ``side``, the parameters
    sampled under the assumptions: the sign of the integrand near a
    point where its integral is claimed to diverge to that infinity.
    ``True`` when nothing can be checked (no sample of the parameters, a
    complex value)."""
    parameters = sorted((f.free_symbols | point.free_symbols) - {x}, key=lambda s: s.name)
    symbols = [s for s in parameters if isinstance(s, Symbol)]
    values = sample_values(symbols, assumptions, random.Random(str((f, point)))) if symbols else {}
    if values is None:
        return True
    rule: dict[Basic, Basic] = dict(values.items())
    g, p = as_expr(f._xreplace_evaluated(rule)), as_expr(point._xreplace_evaluated(rule))
    if p == oo:
        samples: list[Expr] = [Integer(10), Integer(100), Integer(1000)]
    elif p == -oo:
        samples = [Integer(-10), Integer(-100), Integer(-1000)]
    else:
        step = 1 if side == '+' else -1
        samples = [p + step * Rational(1, 10**k) for k in (2, 4, 6)]
    positive = infinity == oo
    for sample in samples:
        try:
            value = reliable_value(g.subs(x, sample), 15)
        except ZeroDivisionError:
            return True
        if value is None or value.is_extended_real is not True:
            return True
        if (value.is_extended_negative if positive else value.is_extended_positive) is True:
            return False
    return True


def _regularized(f: Expr, x: Symbol, a: ExprLike, b: ExprLike, assumptions: Assumptions,
                 step: Optional[AntiderivativeStep],
                 jump: Callable[[Expr, Symbol, Expr, Symbol], Optional[Expr]]) -> Optional[ConditionalValue]:
    """The limits at the ends of the range minus the ``jump`` of the
    antiderivative across every point inside, for the principal value and
    the finite part."""
    a_, b_ = to_expr(a), to_expr(b)
    F = _prepared(f, x, a_, b_, assumptions, False, None, step)
    if F is None:
        return None
    inside = _cut_points(f, F, x, a_, b_, assumptions)
    if inside is None:
        return None
    right = one_sided_limit(F, x, b_, '-', assumptions)
    left = one_sided_limit(F, x, a_, '+', assumptions)
    if right is None or left is None or right in (oo, -oo) or left in (oo, -oo):
        # the principal value and the finite part take finite limits at
        # the endpoints only
        return None
    total: Expr = right - left
    epsilon = _fresh('epsilon', positive=True)
    for c in inside:
        excised = F.subs(x, c + epsilon) - F.subs(x, c - epsilon)
        value = jump(excised, epsilon, F, x)
        if value is None or value.free_symbols - F.free_symbols:
            return None
        total = total - value
    return ConditionalValue(total)


def principal_value_integral(f: Expr, x: Symbol, a: ExprLike, b: ExprLike,
                             assumptions: Assumptions = None,
                             step: Optional[AntiderivativeStep] = None) -> Optional[ConditionalValue]:
    """Cauchy's principal value of ``Integral(f, (x, a, b))`` from an
    antiderivative ``F`` (by the ``step``, :func:`antiderivative` by
    default): with `c_1, \\ldots, c_n` the singularities of ``f`` and the
    discontinuities of ``F`` inside the range,

    .. math::

        \\mathrm{PV}\\int_a^b f\\, dx = \\lim_{x \\to b^-} F - \\lim_{x \\to a^+} F
        - \\sum_i \\lim_{\\epsilon \\to 0^+} \\left( F(c_i + \\epsilon) - F(c_i - \\epsilon) \\right),

    the symmetric limits at each point taken as one limit, in which the
    divergent parts of a simple pole cancel (``log(epsilon)`` for
    ``1/x``) while a stronger singularity leaves an infinite limit, and
    ``None`` is returned. For a convergent integral the value is the
    integral itself.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, Integer, S
    >>> from sympy_extras.integrals.antiderivative import principal_value_integral
    >>> x = Symbol('x')
    >>> principal_value_integral(1/x, x, -S.One, Integer(2))
    ConditionalValue(log(2))
    >>> principal_value_integral(1/x**2, x, -S.One, S.One) is None
    True
    """
    def jump(excised: Expr, epsilon: Symbol, F: Expr, _: Symbol) -> Optional[Expr]:
        value = attempt(lambda: limit(excised, epsilon, 0, assumptions=assumptions), settings.timeout,
                        native=True)
        if value is None or value.has(oo, -oo, zoo, nan, Limit):
            return None
        return value

    return _regularized(f, x, a, b, assumptions, step, jump)


def _bounded_in(factor: Expr, epsilon: Symbol) -> bool:
    """Whether ``factor`` stays bounded as ``epsilon -> 0+``: a sine or a
    cosine of a real argument, an exponential of ``I`` times one."""
    if isinstance(factor, Pow) and isinstance(factor.exp, Integer) and factor.exp.p > 0:
        return _bounded_in(factor.base, epsilon)
    if isinstance(factor, (Sin, Cos)):
        return factor.args[0].is_extended_real is True
    if isinstance(factor, Exp):
        argument = factor.args[0]
        return isinstance(argument, Expr) and (argument / I).is_extended_real is True
    return False


def _epsilon_order(term: Expr, epsilon: Symbol) -> Optional[tuple[bool, bool]]:
    """For a term ``c*epsilon**p*log(epsilon)**k*B`` with ``B`` a product of
    bounded oscillations (:func:`_bounded_in`): whether ``p`` is positive
    (the term tends to 0, whatever ``k`` and ``B``) and whether ``B`` is
    there; ``None`` for another term."""
    power: Expr = S.Zero
    oscillating = False
    for factor in Mul.make_args(term):
        if factor == epsilon:
            power = power + 1
        elif isinstance(factor, Pow) and factor.base == epsilon and not factor.exp.has(epsilon):
            power = power + factor.exp
        elif isinstance(factor, Log) and factor.args[0] == epsilon:
            continue
        elif isinstance(factor, Pow) and isinstance(factor.base, Log) and factor.base.args[0] == epsilon \
                and isinstance(factor.exp, Integer):
            continue
        elif factor.has(epsilon):
            if not _bounded_in(factor, epsilon):
                return None
            oscillating = True
    return power.is_extended_real is True and power.is_extended_positive is True, oscillating


def _finite_part(jump: Expr, epsilon: Symbol) -> Optional[Expr]:
    """The constant term of the expansion of ``jump`` at ``epsilon = 0``,
    the terms in negative powers of ``epsilon`` and in ``log(epsilon)``
    dropped (Hadamard's finite part); ``None`` when the expansion has
    another term in ``epsilon``, but a bounded oscillation times a
    positive power of ``epsilon``, which tends to 0. The asymptotic
    expansions of the Bessel, Airy and Kelvin functions at infinity have
    such factors (``besselj(1, 1/epsilon)`` is ``sqrt(2*epsilon/pi)*cos(1/epsilon
    - 3*pi/4) + ...``), and exponentials which grow: ``airybi(1/epsilon)``
    has no finite part (known bugs, batch 39: the finite part of the
    integral of the derivative of ``airybi(1/x)`` over ``(-1, 1)`` was
    ``airybi(1) - airybi(-1)``, the exponential dropped as a term in
    ``epsilon``)."""
    try:
        expansion = attempt(lambda: jump.series(epsilon, 0, 1).removeO(), settings.timeout, native=True)
    except PoleError:
        # (cos(1/epsilon): no expansion)
        return None
    if expansion is None:
        return None
    constant: Expr = S.Zero
    for term in Add.make_args(expansion.expand()):
        if not term.has(epsilon):
            constant = constant + term
            continue
        # (the remainders of the factors of the expansion come out as terms: O(epsilon**(3/2)*exp(I/epsilon)))
        order = _epsilon_order(term.expr if isinstance(term, Order) else term, epsilon)
        if order is None or ((order[1] or isinstance(term, Order)) and not order[0]):
            # another term in epsilon, or an oscillation which does not tend to 0
            return None
    if constant.has(nan, zoo, oo, -oo):
        return None
    return constant


def finite_part_integral(f: Expr, x: Symbol, a: ExprLike, b: ExprLike,
                         assumptions: Assumptions = None,
                         step: Optional[AntiderivativeStep] = None) -> Optional[ConditionalValue]:
    """Hadamard's finite part of ``Integral(f, (x, a, b))``: as in
    :func:`principal_value_integral`, but the divergent terms of the
    symmetric excision at each singularity (``1/epsilon``,
    ``log(epsilon)``) are dropped instead of required to cancel, which
    regularises a double pole (``Integral(1/x**2, (x, -1, 1))`` has the
    finite part ``-2``) [Hadamard]_.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, Integer, S
    >>> from sympy_extras.integrals.antiderivative import finite_part_integral
    >>> x = Symbol('x')
    >>> finite_part_integral(1/x**2, x, -S.One, S.One)
    ConditionalValue(-2)
    >>> finite_part_integral(1/x, x, -S.One, Integer(2))
    ConditionalValue(log(2))

    References
    ==========

    .. [Hadamard] J. Hadamard, *Lectures on Cauchy's problem in linear
       partial differential equations*, Yale University Press, 1923,
       chapter on the "partie finie"; the modern account in Estrada and
       Kanwal, *Singular Integral Equations*, Birkhäuser, 2000, chapter 2.
    """
    def jump(excised: Expr, epsilon: Symbol, F: Expr, _: Symbol) -> Optional[Expr]:
        return _finite_part(excised, epsilon)

    return _regularized(f, x, a, b, assumptions, step, jump)
