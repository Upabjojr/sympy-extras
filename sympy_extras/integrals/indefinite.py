r"""Indefinite integration: every antiderivative checked before it is returned.

SymPy's ``integrate`` tries its methods in a fixed order and returns the
first result, and a few of them are wrong (a heuristic which mistakes a
component, a branch of a logarithm, a rule applied outside its
hypotheses); here the methods are the typed ones of this package, and a
candidate antiderivative `F` is returned only when
it *is* one: `F' - f` cancels to zero, or simplifies to zero, or vanishes
at random points where `f` is defined (:func:`is_antiderivative`). A
candidate carrying `i` or a polar number for a real integrand is first
rewritten to a real form when one checks (:func:`real_form`). When no
candidate checks the unevaluated integral (:class:`.integral.Integral`)
is returned.

The order of the methods:

0. the Bessel functions of the second kind ``bessely(n, u)`` and
   ``besselk(n, u)`` of integer order and linear argument, in Struve
   functions (:mod:`.cylinderfunctions`), right on the whole cut plane
   where the G-function forms of the Meijer route hold for
   `\operatorname{Re} u > 0` only;
1. rational functions by Hermite reduction and the Lazard–Rioboo–Trager
   logarithmic part (:mod:`.risch.rationaltools`);
2. radicals of a quadratic, `x^n Q^{m/2}` (:mod:`.radicals`);
3. powers times exponentials of powers, `x^{v-1} e^{a x^n + b}`, by the
   incomplete gamma function and its elementary and error-function
   cases, polynomials times `e^{a x^2 + b x + c}`, and rational functions
   and binomials of an exponential (:mod:`.exponential`);
4. products of powers of trigonometric and hyperbolic functions, their
   rational functions and their products with polynomials, exponentials
   and inverse functions (:mod:`.trigonometric`);
5. the transcendental Risch algorithm (:mod:`.risch`), which also proves
   non-elementarity, and after it the polylogarithms of a power of a
   logarithm of a linear function times a rational function with linear
   factors (:func:`.logarithmic.logarithm_power_times_rational`);
6. Trager's algorithm for one square root or one root of any index of a
   rational function, and on the curve of several or nested radicals
   (:mod:`.trager`, :mod:`.curves`), and right after it the Gauss
   hypergeometric antiderivative of a binomial differential
   `x^m (a + b x^n)^p` whose integral Chebyshev's criterion proves
   non-elementary (:mod:`.algebraic`): it cannot preempt an elementary
   answer, and saves the heuristics their budget;
7. the methods above again on the canonical forms of the integrand and
   on the integrands of its substitutions (:mod:`.rewriting`), before
   the heuristics: `x = t**3` makes an integrand in `x**(1/3)`, `exp(x)`
   and `log(x)` a tower the Risch algorithm settles at once;
8. the heuristic Risch integrator (:mod:`.heurisch`), on the integrand
   and then on its canonical forms (on the exponentials of hyperbolic
   functions already in 7, after the substitutions);
9. The rule-based ``manualintegrate`` (the native port
   :mod:`.manualintegrate`), then the Meijer G-function route (the native
   port :mod:`.meijerint`). SymPy's ``integrate`` is no longer tried: its
   methods are ported (risch, heurisch, manualintegrate, meijerint), and
   on the integrals the native methods leave it answered nothing more.

The module works on the objects of :mod:`sympy_extras.core` and imports
no SymPy: every method, the checks (the native ``cancel``, ``simplify``,
the structure theorem of :mod:`sympy_extras.simplify.structure` and the
reliable values of :mod:`sympy_extras._numeric`) and the cases of the
special values of the parameters (:mod:`sympy_extras._special_values`)
are native. The functions on SymPy objects are in
:mod:`.indefinite_sympy`.

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import sqrt, exp
>>> from sympy_extras.integrals.indefinite import indefinite_integral
>>> x = symbols('x')
>>> indefinite_integral(sqrt(1 - x**2), x)
x*sqrt(1 - x**2)/2 + asin(x)/2
>>> indefinite_integral(x/(x**2 + 1), x)
log(x**2 + 1)/2
>>> indefinite_integral(exp(-x**2), x)
sqrt(pi)*erf(x)/2
"""
from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Final, Optional

import mpmath

from sympy_extras.core.parameters import evaluating
from sympy_extras.core._precision import working_precision

from sympy_extras._numeric import reliable_value
from sympy_extras._special_values import Point, defined_problem, replaced_at_point, with_kernel_values, with_special_values
from sympy_extras._timeout import attempt
from sympy_extras.assumptions.ask import Assumptions, ask
from sympy_extras.assumptions.facts import element
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import Derivative, Subs, diff, expand, expand_log
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue, and_, to_boolean, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, Integer, NegativeInfinity, Rational, nan, oo, zoo
from sympy_extras.core.power import Pow, pow as power, sqrt as sqrt_
from sympy_extras.core.relational import Eq, Ne, eq, ge, gt, ne
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import PolarLift, Sign, im
from sympy_extras.functions.elementary.exponential import Exp, ExpPolar, Log, exp, log
from sympy_extras.functions.elementary.hyperbolic import (Acosh, Acoth, Acsch, Asech, Asinh, Atanh, Cosh, Coth, Csch,
                                                          Sech, Sinh, Tanh)
from sympy_extras.functions.elementary.piecewise import ExprCondPair, Piecewise, piecewise, piecewise_fold
from sympy_extras.functions.elementary.trigonometric import Acot, Atan, Cos, Sin, atan, cos, sin
from sympy_extras.functions.special.delta_functions import DiracDelta
from sympy_extras.functions.special.zeta_functions import PolyLog
from sympy_extras.polys.domains.domain import Domain
from sympy_extras.polys.partfrac import apart
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, cancel, gcd
from sympy_extras.sets.sets import Reals
from sympy_extras.simplify.fu import TR8
from sympy_extras.simplify.radsimp import fraction
from sympy_extras.settings import settings
from sympy_extras.simplify.simplify import logcombine, simplify

from ._ellipticfractions import AlgebraicConstants, _coefficients
from .conditions import sample_values
from .integral import Integral, is_unevaluated
from .rewriting import Substitution

__all__ = ['indefinite_integral', 'verified_antiderivative', 'is_antiderivative', 'real_form', 'conjugate_logarithms',
           'closed_antiderivative', 'METHODS', 'TYPED']

Method = Callable[[Expr, Symbol, Assumptions], Optional[Expr]]

_COUNTER: Final = itertools.count()


def _fresh(name: str, **assumptions: bool) -> Dummy:
    """A dummy with a name of its own: the typed polynomials map their
    symbols by name, so a dummy ``x`` beside the variable ``x`` would be
    taken for it."""
    return Dummy('%s_indefinite_%d' % (name, next(_COUNTER)), **assumptions)


def _budget() -> Optional[float]:
    """A quarter of the limit for a typed method (they answer or decline
    fast) and half for SymPy's routes, which need it: under a 20 s limit
    the elliptic and Piecewise answers of ``integrate`` missed a quarter."""
    return None if settings.timeout is None else settings.timeout / 4


def _long_budget() -> Optional[float]:
    return None if settings.timeout is None else settings.timeout / 2


def _replaced(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    """``e`` with the replacements of ``rule``, evaluated (the core's
    ``xreplace`` builds the nodes as they are)."""
    return as_expr(e._xreplace_evaluated(rule))


def is_antiderivative(F: ExprLike, f: ExprLike, x: Symbol, assumptions: Assumptions = None) -> Optional[bool]:
    """Whether ``F`` is an antiderivative of ``f``: ``True`` when ``F' - f``
    cancels or simplifies to zero, or vanishes numerically at random
    points satisfying the assumptions; ``False`` when it does not vanish
    there; ``None`` when nothing could be decided (an ``F`` which is not
    an expression in ``x``, an unevaluated ``Integral``).

    The points are real, and those where the integrand is not real are
    left out: ``True`` says nothing about them
    (``2*sqrt(x)*log(x) - 4*sqrt(x)`` passes for ``sqrt(1/x)*log(x)`` and
    is wrong for ``x < 0``; :func:`indefinite_integral` gives
    ``2*x*sqrt(1/x)*log(x) - 4*x*sqrt(1/x)``, right on both sides). First,
    where the integrand or ``F' - f`` has nodes of :func:`branch_nodes`
    (``exp(u)**v``, ``sqrt(P**3)``, ``log(exp(u))``), ``F' - f`` is evaluated
    at points where they are not their principal forms, complex ones when
    ``x`` is not known to be real, and a value clearly not zero relatively
    to ``f`` there gives ``False``: ``4*Ei(3*x**(9/4)/2)/9`` is not an
    antiderivative of ``exp(x**(9/4))**(3/2)/x`` (its derivative is
    ``-f`` at ``x = -236/97``).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import log, sin
    >>> from sympy_extras.integrals.indefinite import is_antiderivative
    >>> x = symbols('x')
    >>> is_antiderivative(log(x**2 + 1)/2, x/(x**2 + 1), x)
    True
    >>> is_antiderivative(sin(x), sin(x), x)
    False
    """
    F_, f_ = to_expr(F), to_expr(f)
    if is_unevaluated(F_) or F_.has(nan, zoo):
        return None
    difference = _almost_everywhere(F_.diff(x)) - f_
    if _differs_on_other_branches(difference, f_, x, assumptions):
        return False
    radical = _radical_rational_antiderivative(F_, f_, x)
    reduced = attempt(lambda: cancel(difference), _QUICK_SECONDS if radical else _budget(), native=True)
    if reduced is not None and reduced == S.Zero:
        return True
    if radical and _vanishes_on_both_sides(difference, f_, x, assumptions) is True:
        # a rational function without parameters with an antiderivative
        # in cube roots or nested radicals (Cardano's formulas, the roots
        # of x**3 + sqrt(2)): the exact checks take their whole budgets in
        # vain there (17 s for (x**2 + x + 1)/(x**3 + sqrt(2)), 20 s for
        # 1/(x**5 + x + 1)), the numbers at the points below take a second;
        # a difference seen there goes on to the exact checks, as before
        return True
    # exactly, by the structure theorem: a proof where the heuristics of
    # simplify and the sample points below are evidence
    if attempt(lambda: _exactly_zero(difference, assumptions), _EXACT_SECONDS, native=True) is True:
        return True
    simpler = attempt(lambda: simplify(reduced if reduced is not None else difference), _budget(), native=True)
    if simpler is not None and simpler == S.Zero:
        return True
    # numerically, at points of both signs and several scales where the
    # integrand is real: the census of SymPy's mistakes found nine
    # antiderivatives right for x > 0 and wrong for x < 0 (polar
    # incomplete gammas, -asinh(1/x), Bessel forms), and a complex
    # integrand (1/sqrt(1 - x**2) beyond 1, log(x) asin(x) for x < 0) is
    # met with branches the two sides need not share. A candidate still
    # in complex form (the real-form rewriting failed) is trusted only
    # when the points reach both sides: a non-integer sample of the r of
    # exp(a*x**r) makes x < 0 complex, hides it from the check, and let
    # the polar incomplete gamma of the Meijer route through
    return _vanishes_on_both_sides(difference, f_, x, assumptions,
                                   both_signs=F_.has(I, ExpPolar, PolarLift))


@dataclass(frozen=True)
class BranchNode:
    """A power ``B**v`` (``v`` not known to be an integer) or a logarithm
    ``log(B)`` whose base ``B`` is a product with a factor ``exp(u)`` or
    ``P**n`` (an integer ``|n| >= 2``) varying with the variable, and not
    known to be a nonnegative real number: ``log(B)`` is ``logarithm +
    2*pi*I*m``, ``logarithm`` the sum of the ``u``, of the ``n*log(P)``
    and of the logarithms of the other factors, and ``m`` an integer
    constant on each region where no factor crosses its cut, but not the
    same on all of them (:func:`branch_nodes`)."""
    node: Expr
    base: Expr
    #: ``v`` of a power, ``None`` for a logarithm
    exponent: Optional[Expr]
    logarithm: Expr
    #: ``B**v`` as the product of the principal powers of the factors
    #: (``exp(v*u)``, ``P**(n*v)``, ``k**v``), or ``logarithm`` for a
    #: logarithm: the node is ``exp(2*pi*I*m*v)`` times it, or it plus
    #: ``2*pi*I*m``
    principal: Expr


def _special_factor(factor: Expr, x: Symbol) -> bool:
    """Whether ``factor`` is ``exp(u)``, ``P**n`` (an integer ``|n| >= 2``)
    or ``P**w`` (``w`` varying with ``x``, ``a**(c*x)`` among them) varying
    with ``x``: the logarithm of a product with such a factor is not the
    sum of the logarithms of the factors (``log(P**w)`` is ``w*log(P)``
    only where the imaginary part of the latter is in ``(-pi, pi]``)."""
    if isinstance(factor, Exp):
        return factor.has(x)
    if isinstance(factor, Pow):
        exponent = factor.exp
        if exponent.has(x):
            return True
        return factor.base.has(x) and isinstance(exponent, Integer) and abs(exponent.p) >= 2
    return False


def _known_nonnegative(base: Expr, assumptions: Assumptions) -> bool:
    """Whether ``base`` is known to be a nonnegative real number: by the
    flags of its symbols, or by ``ask`` under the assumptions (the
    arguments of its exponential factors real, the rest real and
    nonnegative)."""
    if base.is_nonnegative is True:
        return True
    facts = _items(assumptions)
    if not facts:
        return False
    statements: list[Boolean] = []
    others: list[Expr] = []
    for factor in Mul.make_args(base):
        if isinstance(factor, Exp):
            statements.append(element(as_expr(factor.args[0]), Reals))
        else:
            others.append(factor)
    rest = mul(*others)
    if rest != S.One:
        statements += [element(rest, Reals), ge(rest, S.Zero)]
    answer = attempt(lambda: ask(and_(*statements), facts), _QUICK_SECONDS, native=True)
    return answer is True


def branch_nodes(f: Expr, x: Symbol, assumptions: Assumptions = None) -> list[BranchNode]:
    """The powers ``B**v`` and the logarithms ``log(B)`` of ``f`` whose
    value is not the one the algebraic methods take: with ``B = k*exp(u)*P**n``,
    ``log(B)`` is ``log(k) + u + n*log(P) + 2*pi*I*m`` and ``B**v`` is
    ``k**v*exp(v*u)*P**(n*v)*exp(2*pi*I*m*v)``, the integer ``m``
    depending on the region of the plane (``exp(u)**v`` is ``exp(u*v)``
    only where ``-pi < im(u) <= pi``, ``sqrt(x**3)`` is ``x**(3/2)`` only
    where ``-pi/3 < arg(x) <= pi/3``, ``(a**x)**v`` is ``a**(v*x)`` only
    where ``-pi < im(x*log(a)) <= pi``); a base known to be a nonnegative
    real number (``exp(u)`` with ``u`` real) leaves them equal. The
    logarithms are nodes only with a factor ``exp(u)`` or ``a**w`` in
    ``B``: ``log(x**2)`` is not ``2*log(x)`` either, but the methods keep it
    whole (and its antiderivative ``log(x**2)**2/4`` of ``log(x**2)/x``
    holds everywhere).

    >>> from sympy_extras.core import symbols, sqrt
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.indefinite import branch_nodes
    >>> x = symbols('x')
    >>> [(b.node, b.principal) for b in branch_nodes(sqrt(exp(x)) + sqrt(x**3), x)]
    [(sqrt(exp(x)), exp(x/2)), (sqrt(x**3), x**(3/2))]
    >>> branch_nodes(sqrt(exp(x)), x, [x > 0])
    []
    """
    found: list[BranchNode] = []
    for node in sorted(f.atoms(Pow, Log), key=str):
        exponent: Optional[Expr]
        if isinstance(node, Pow):
            base, exponent = node.base, node.exp
            if exponent.is_integer is True:
                continue
        elif isinstance(node, Log):
            base, exponent = as_expr(node.args[0]), None
        else:
            continue
        factors = Mul.make_args(base)
        if not base.has(x) or not any(_special_factor(factor, x) for factor in factors):
            continue
        if exponent is None and not any((isinstance(factor, Exp) or isinstance(factor, Pow) and factor.exp.has(x))
                                        and factor.has(x) for factor in factors):
            # (see the docstring: log(x**2) is kept whole)
            continue
        if _known_nonnegative(base, assumptions):
            continue
        terms: list[Expr] = []
        powers: list[Expr] = []
        for factor in factors:
            if isinstance(factor, Exp) and factor.has(x):
                argument = as_expr(factor.args[0])
                terms.append(argument)
                if exponent is not None:
                    powers.append(exp(exponent * argument))
            elif isinstance(factor, Pow) and _special_factor(factor, x):
                terms.append(factor.exp * log(factor.base))
                if exponent is not None:
                    powers.append(power(factor.base, factor.exp * exponent))
            else:
                terms.append(log(factor))
                if exponent is not None:
                    powers.append(power(factor, exponent))
        logarithm = add(*terms)
        principal = logarithm if exponent is None else mul(*powers)
        found.append(BranchNode(node, base, exponent, logarithm, principal))
    return found


def _branch_points(count: int, real: bool) -> tuple[Expr, ...]:
    """Points of both signs at several scales (``1/2`` to ``27``), off the
    axes at the angles ``k*pi/6 + 1/7`` unless ``real``, the nearest
    first: where a candidate built on the principal branches meets the
    others."""
    radii = (Rational(1, 2), Integer(1), Rational(19, 10), Rational(7, 2), Rational(13, 2), Integer(12), Integer(27))
    points: list[Expr] = []
    for radius in radii[:count]:
        if real:
            points += [radius + Rational(1, 13), -radius - Rational(1, 11)]
            continue
        for k in range(12):
            angle = k * math.pi / 6 + 1 / 7
            points.append(radius * (Rational(round(100 * math.cos(angle)), 100)
                                    + I * Rational(round(100 * math.sin(angle)), 100)))
    return tuple(points)


#: the points of :func:`_differs_on_other_branches`
_REAL_BRANCH_POINTS: Final = _branch_points(7, True)
_COMPLEX_BRANCH_POINTS: Final = _branch_points(7, False)

#: the values of the parameters at which :func:`_differs_on_other_branches`
#: tests, none an integer (an exponent at an integer has no other branch)
_BRANCH_VALUES: Final[tuple[Rational, ...]] = (
    Rational(3, 7), Rational(5, 6), Rational(7, 5), Rational(9, 8), Rational(4, 9), Rational(13, 10), Rational(5, 7),
    Rational(11, 6), Rational(13, 8), Rational(7, 4), Rational(8, 11), Rational(3, 5))


def _off_principal(node: BranchNode, at: dict[Basic, Basic]) -> bool:
    """Whether ``node`` at the point ``at`` is not its principal form: the
    integer ``m`` of :class:`BranchNode` is not 0 there, and for a power
    ``exp(2*pi*I*m*v)`` is not 1."""
    with working_precision(64):
        base = numeric_value(_replaced(node.base, at), 64)
        logarithm = numeric_value(_replaced(node.logarithm, at), 64)
        if base is None or logarithm is None or base == 0 or not mpmath.isfinite(logarithm):
            return False
        turns = mpmath.im(mpmath.log(base) - logarithm) / (2 * mpmath.pi)
        m = int(mpmath.nint(turns))
        if m == 0 or abs(turns - m) > mpmath.mpf(10)**-6:
            return False
        if node.exponent is None:
            return True
        exponent = numeric_value(_replaced(node.exponent, at), 64)
        if exponent is None:
            return False
        return bool(abs(mpmath.exp(2j * mpmath.pi * m * exponent) - 1) > mpmath.mpf(10)**-3)


def _branch_values(parameters: list[Symbol], assumptions: Assumptions) -> Optional[dict[Symbol, Expr]]:
    """Values of the parameters for :func:`_differs_on_other_branches`: those of
    :data:`_BRANCH_VALUES`, or a sample under the assumptions when these
    contradict them."""
    values: dict[Symbol, Expr] = {s: _BRANCH_VALUES[k % len(_BRANCH_VALUES)] + k // len(_BRANCH_VALUES)
                                  for k, s in enumerate(parameters)}
    facts = _items(assumptions)
    rule: dict[Basic, Basic] = {s: v for s, v in values.items()}
    if any(not isinstance(fact._xreplace_evaluated(rule), BooleanTrue)
           for fact in facts if fact.free_symbols & set(parameters)):
        return sample_values(parameters, assumptions, random.Random('branches'))
    return values


def _differs_on_other_branches(difference: Expr, f: Expr, x: Symbol, assumptions: Assumptions) -> bool:
    """Whether ``difference``, the derivative of a candidate minus ``f``, is
    clearly not zero, relatively to ``f``, at a point where a node of
    :func:`branch_nodes` of ``f`` or of the difference is not its
    principal form: complex points when ``x`` is not known to be real,
    real ones of both signs otherwise. The algebraic methods (the
    structure theorem, the Risch algorithm, the rewritten forms) take
    ``exp(u)**v`` for ``exp(u*v)`` and ``sqrt(P**3)`` for ``P**(3/2)``: the
    antiderivative ``exp(x**2)/2`` of ``x*exp(x)**x`` is wrong at ``x = -1
    + 5*I`` (sympy/sympy#13280), ``4*Ei(3*x**(9/4)/2)/9`` of
    ``exp(x**(9/4))**(3/2)/x`` at ``x = -236/97``.

    The comparison is relative to ``f``: at the fixed points of the first
    version of the check, ``(1/2 + 4*I, ...)``, the integrand
    ``exp(2*x**2)**(3/2)`` was ``1e-21`` and the wrong ``erfi`` passed."""
    nodes = branch_nodes(f, x, assumptions)
    known = {node.node for node in nodes}
    nodes += [node for node in branch_nodes(difference, x, assumptions) if node.node not in known]
    if not nodes:
        return False
    parameters = sorted((s for s in (difference.free_symbols | f.free_symbols) if s != x), key=lambda s: s.name)
    values = _branch_values(parameters, assumptions)
    if values is None:
        return False
    facts = _items(assumptions)
    real = x.is_extended_real is True or (bool(facts) and attempt(
        lambda: ask(element(x, Reals), facts), _QUICK_SECONDS, native=True) is True)
    tested = 0
    # (the points tested: up to 3 where a node is off its principal form,
    # and more until each node which is off somewhere has been off at one
    # of them: at the points where sqrt(x**2) only is off, the wrong
    # antiderivative of (a**(c*sqrt(x**2)))**v passes)
    uncovered = set(range(len(nodes)))
    for point in _REAL_BRANCH_POINTS if real else _COMPLEX_BRANCH_POINTS:
        rule: dict[Basic, Basic] = {s: v for s, v in values.items()}
        rule[x] = point
        if any(isinstance(fact._xreplace_evaluated(rule), BooleanFalse) for fact in facts):
            continue
        off = {k for k, node in enumerate(nodes) if _off_principal(node, rule)}
        if not off or tested >= 3 and not off & uncovered:
            continue
        at: dict[Symbol, Expr] = dict(values)
        at[x] = point
        scale = attempt(lambda: reliable_value(f, 30, at), _budget(), native=True)
        if scale is None or scale.has(nan, zoo, oo, NegativeInfinity):
            continue
        number = attempt(lambda: reliable_value(difference, 30, at), _budget(), native=True)
        if number is None or number.has(nan, zoo, oo, NegativeInfinity):
            continue
        with working_precision(128):
            residual, size = numeric_value(number, 128), numeric_value(scale, 128)
            if residual is None or size is None or not (mpmath.isfinite(residual) and mpmath.isfinite(size)) \
                    or size == 0:
                continue
            if abs(residual) > abs(size) / mpmath.mpf(10)**12:
                return True
        tested += 1
        uncovered -= off
        if tested >= 3 and not uncovered or tested >= 3 + len(nodes):
            break
    return False


#: the budget of the exact zero test of :func:`is_antiderivative`
_EXACT_SECONDS = 2.0

#: the budget of the cancellation in :func:`is_antiderivative` for the
#: antiderivatives of :func:`_radical_rational_antiderivative`
_QUICK_SECONDS: Final = 1.0


def _radical_rational_antiderivative(F: Expr, f: Expr, x: Symbol) -> bool:
    """Whether ``f`` is a rational function of ``x`` with number
    coefficients and ``F`` has a root of a number which is not a square
    root of a positive rational one (``(-1)**(1/3)``, a cube root, a
    radical under a radical)."""
    if f.free_symbols != {x} or F.free_symbols != {x} or not f.is_rational_function(x):
        return False
    for node in F.atoms(Pow):
        if not isinstance(node, Pow) or node.has(x) or not isinstance(node.exp, Rational) or node.exp.q == 1:
            continue
        if node.exp.q != 2 or not isinstance(node.base, Rational) or node.base.p < 0:
            return True
    return False


def _exactly_zero(difference: Expr, assumptions: Assumptions) -> bool:
    """Whether ``difference`` is zero in the tower of the structure
    theorem (:mod:`sympy_extras.simplify.structure`); ``False`` when it is
    not, or not elementary."""
    from sympy_extras.simplify.structure import ElementaryTower, NotElementary
    tower = ElementaryTower(assumptions)
    try:
        return tower.vanishes(tower.element(difference))
    except (NotElementary, ZeroDivisionError):
        return False


def _almost_everywhere(derivative: Expr) -> Expr:
    """``derivative`` away from the points where a ``sign`` or ``floor``
    factor jumps:
    its derivative (an unevaluated ``Derivative`` for an argument not
    known real, a ``DiracDelta`` otherwise) is zero there, and a numeric
    check at random points never meets the jump.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import sign
    >>> from sympy_extras.integrals.indefinite import _almost_everywhere
    >>> x = symbols('x')
    >>> _almost_everywhere((x**2*sign(x)/2).diff(x))
    x*sign(x)
    """
    from sympy_extras.functions.elementary.integers import Floor

    def jump(node: Basic) -> bool:
        # (and the steps of a floor: the continuous antiderivative of sqrt(2 + 2*sin(x)), sympy/sympy#5677)
        return isinstance(node, DiracDelta) or (isinstance(node, Derivative) and isinstance(node.expr, (Sign, Floor)))

    def zero(node: Basic) -> Basic:
        return S.Zero

    if not derivative.has(DiracDelta, Derivative):
        return derivative
    return as_expr(derivative.replace(jump, zero))


def _items(assumptions: Assumptions) -> list[Boolean]:
    if assumptions is None:
        return []
    if isinstance(assumptions, (Boolean, bool)):
        return [to_boolean(assumptions)]
    return [to_boolean(a) for a in assumptions]


#: the points where the difference of the derivatives is evaluated: both
#: signs, and the scales 1/20, 1/2, 2 and 4, so that a domain such as
#: (-1, 1) or (0, 1) gets several
_POINTS: Final[tuple[Rational, ...]] = (
    Rational(-37, 10), Rational(-19, 10), Rational(-13, 10), Rational(-2, 5), Rational(-1, 20),
    Rational(1, 20), Rational(3, 5), Rational(13, 10), Rational(19, 10), Rational(41, 10))


def _vanishes_on_both_sides(difference: Expr, f: Expr, x: Symbol, assumptions: Assumptions,
                            both_signs: bool = False) -> Optional[bool]:
    """Whether ``difference`` vanishes at the fixed real points of
    :data:`_POINTS` (the parameters sampled under the assumptions) where
    ``f`` is a finite real number; a point where ``f`` is undefined, not
    real, or excluded by the assumptions on ``x`` is skipped, and
    ``None`` is the verdict when fewer than two points remain, the
    parameters sampled three times, every sample tested: ``False`` when
    one of them sees a difference, ``True`` when one at least decides
    and none sees one (one sample can miss where the candidate goes
    wrong: the Meijer G antiderivative of ``log(Abs(c - x))`` is right for
    ``x < c`` only, and a ``c`` drawn large leaves every point there).
    With ``both_signs`` the verdict ``True`` also needs tested points of
    both signs."""
    parameters = sorted((s for s in difference.free_symbols if s != x), key=lambda s: s.name)
    facts = _items(assumptions)
    # a sample of the parameters may leave nothing to test (the integrand
    # real nowhere: c**(d*z) with c drawn negative), or nothing wrong: three samples
    samples = 3 if parameters else 1
    points: list[Expr] = list(_POINTS)
    decided = False
    for index in range(samples):
        values: dict[Symbol, Expr] = {}
        if parameters:
            seed = str(difference) if index == 0 else '%s#%d' % (difference, index)
            found = sample_values(parameters, assumptions, random.Random(seed))
            if found is None:
                break
            values = found
        verdict, signs = _tested_points(difference, f, x, values, facts, points)
        if verdict is None:
            # an integrand real on a parameter-dependent interval the fixed
            # points miss: sqrt(-2*k*s**2 + 2*h*s - a**2)
            extra = _domain_points(f, x, values, random.Random(str(difference)))
            if extra:
                verdict, signs = _tested_points(difference, f, x, values, facts, points + extra)
        if verdict is False:
            return False
        if verdict is True and (not both_signs or len(signs) == 2):
            decided = True
    return True if decided else None


def _domain_points(f: Expr, x: Symbol, values: dict[Symbol, Expr], rng: random.Random,
                   count: int = 6) -> list[Expr]:
    """Points where the radicands and the arguments of the logarithms of
    ``f`` (the parameters at ``values``) are positive, from the sampler of
    the assumptions; none when ``f`` has neither."""
    rule: dict[Basic, Basic] = {s: v for s, v in values.items()}
    conditions: list[Boolean] = []
    for node in f.atoms(Pow):
        if not isinstance(node, Pow):
            continue
        exponent = node.exp
        if isinstance(exponent, Rational) and exponent.is_integer is not True and node.base.has(x):
            conditions.append(gt(_replaced(node.base, rule), S.Zero))
    for node in f.atoms(Log):
        argument = as_expr(node.args[0])
        if argument.has(x):
            conditions.append(gt(_replaced(argument, rule), S.Zero))
    if not conditions:
        return []
    points: list[Expr] = []
    for _ in range(count):
        found = attempt(lambda: sample_values([x], conditions, rng), _budget(), native=True)
        if not found or x not in found:
            break
        point = found[x]
        if point not in points:
            points.append(point)
    return points


def _sign_of(point: Expr) -> int:
    value = numeric_value(point, 64)
    return 1 if value is not None and mpmath.re(value) > 0 else -1


def _tested_points(difference: Expr, f: Expr, x: Symbol, values: dict[Symbol, Expr],
                   facts: list[Boolean], points: list[Expr]) -> tuple[Optional[bool], set[int]]:
    """The verdict of :func:`_vanishes_on_both_sides` at one sample of the
    parameters and the given points, with the signs of the points which
    were tested."""
    tested = 0
    signs: set[int] = set()
    piecewise_difference = difference.has(Piecewise)
    rule: dict[Basic, Basic] = {s: v for s, v in values.items()}
    integrand = _replaced(f, rule) if rule else f
    conditions = [to_boolean(fact._xreplace_evaluated(rule)) for fact in facts] if rule else facts
    for point in points:
        at: dict[Basic, Basic] = {x: point}
        # a point the assumptions on x exclude (x > 0) is not a test
        if any(isinstance(fact._xreplace_evaluated(at), BooleanFalse) for fact in conditions):
            continue
        at_point = _replaced(integrand, at)
        sample = attempt(lambda: at_point.evalf(30), _budget(), native=True)
        if sample is None or not sample.is_number or sample.has(nan, zoo, oo, NegativeInfinity):
            continue
        with working_precision(128):
            value = numeric_value(sample, 128)
            if value is None or not mpmath.isfinite(value):
                continue
            size, imaginary = abs(value), abs(mpmath.im(value))
            # a negligible value of the integrand is no test (its derivative
            # candidate is negligible too), and the imaginary part must be
            # negligible both in itself and next to the value: exp(a*x**r) at
            # x = -37/10 is -2e-48 + 4e-49*I, below an absolute threshold
            # while a fifth of the value, and bessely(11, x) at x < 0 is
            # 2.6e13 + 2e-15*I, negligible next to the value while not real
            tiny = mpmath.mpf(10)**-20
            if size < tiny or imaginary > tiny or imaginary > size * tiny:
                continue
        # a point where the rounding chooses the side of a branch cut is no
        # test (see reliable_form)
        at_both = dict(values)
        at_both[x] = point
        number = attempt(lambda: reliable_value(difference, 30, at_both), _budget(), native=True)
        if number is None or number.has(nan, zoo, oo, NegativeInfinity):
            if piecewise_difference:
                # the branch taken at a point where the integrand is real
                # and its difference has no value is not tested (the bug:
                # the Meijer G antiderivative of sqrt(Abs(x + 1)), right on
                # its branch for Abs(x) < 1 and I times the right one beyond,
                # was accepted on the points of the first branch alone)
                return None, signs
            continue
        with working_precision(128):
            residual = numeric_value(number, 128)
            if residual is None or not mpmath.isfinite(residual):
                continue
            if abs(residual) > max(mpmath.mpf(1), size) / mpmath.mpf(10)**15:
                return False, signs
        tested += 1
        signs.add(_sign_of(point))
    return (True if tested >= 2 else None), signs


def real_form(F: Expr, f: Expr, x: Symbol, assumptions: Assumptions = None) -> Expr:
    """``F`` rewritten without ``I`` and polar numbers when a rewriting
    which is still an antiderivative of ``f`` is found (``logcombine``,
    ``simplify``, the arctangent forms of the logarithms of conjugates);
    ``F`` itself otherwise.

    >>> from sympy_extras.core import symbols, I
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.indefinite import real_form
    >>> x = symbols('x')
    >>> real_form(-I*log(x - I)/2 + I*log(x + I)/2, 1/(x**2 + 1), x)
    atan(x)
    """
    if not F.has(I, ExpPolar) or f.has(I):
        return F
    candidates: list[Callable[[], Expr]] = [
        lambda: conjugate_logarithms(F, x),
        lambda: simplify(conjugate_logarithms(F, x)),
        lambda: logcombine(F, force=True),
        lambda: simplify(F),
        lambda: simplify(logcombine(F, force=True)),
    ]
    for candidate in candidates:
        rewritten = attempt(candidate, _budget(), native=True)
        if rewritten is None or rewritten.has(I, ExpPolar):
            continue
        if is_antiderivative(rewritten, f, x, assumptions) is True:
            return rewritten
    return F


def conjugate_logarithms(F: Expr, x: Symbol) -> Expr:
    """The pairs ``a*log(p) - a*log(conjugate(p))`` of ``F``, ``a`` imaginary
    and ``p = u + I*v`` with ``u``, ``v`` real in a real ``x``, written as
    the arctangents ``2*Im(a)*atan(u/v)`` (continuous where ``v`` does not
    vanish): the form the logarithmic part of a rational integral takes
    when its residues are conjugate.

    >>> from sympy_extras.core import symbols, I
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.indefinite import conjugate_logarithms
    >>> x = symbols('x')
    >>> conjugate_logarithms(-I*log(x - I)/2 + I*log(x + I)/2, x)
    atan(x)
    """
    real = _fresh(x.name, real=True)
    to_real: dict[Basic, Basic] = {x: real}
    back: dict[Basic, Basic] = {real: x}
    terms: list[tuple[Expr, Expr, Expr]] = []                # (coefficient, u, v) of coefficient*log(u + I v)
    others: list[Expr] = []
    for term in Add.make_args(F):
        coefficient, rest = term.as_independent(x, as_Add=False)
        if isinstance(rest, Log) and coefficient.is_imaginary is True:
            u, v = _replaced(as_expr(rest.args[0]), to_real).as_real_imag()
            terms.append((coefficient, _replaced(u, back), _replaced(v, back)))
        else:
            others.append(term)
    used: set[int] = set()
    for i, (a, u, v) in enumerate(terms):
        if i in used:
            continue
        if v == S.Zero or u == S.Zero:
            # not one of a pair: kept as it is (it was dropped)
            others.append(a * log(u + I * v))
            continue
        for j in range(i + 1, len(terms)):
            b, u2, v2 = terms[j]
            if j in used or u2 != u or v2 + v != S.Zero or a + b != S.Zero:
                continue
            # log(u + I v) - log(u - I v) = 2 I atan2(v, u) = 2 I (pi/2 - atan(u/v)) for v > 0:
            # the constant dropped, and atan(u/v) is continuous where v does not vanish
            others.append(2 * im(a) * atan(u / v))
            used.update((i, j))
            break
        else:
            others.append(a * log(u + I * v))
    if not used:
        return F
    return add(*others)


def _roots_of_rationals(e: Expr) -> Optional[list[Expr]]:
    """The roots ``b**(1/q)`` of positive rational numbers in ``e``;
    ``None`` when there is a root of another base."""
    found: list[Expr] = []
    for node in e.atoms(Pow):
        if isinstance(node, Pow) and isinstance(node.exp, Rational) and node.exp.q != 1:
            if not isinstance(node.base, Rational) or node.base.p <= 0:
                return None
            root = as_expr(node.base**Rational(1, node.exp.q))
            if root not in found:
                found.append(root)
    return found


def _centre(Q: list[list[Fraction]], K: Domain[list[Fraction]]) -> tuple[list[Fraction], int]:
    """``s`` and the largest ``k`` for which ``Q`` is a polynomial in
    ``(x - s)**k``, ``s`` the mean of its roots."""
    from sympy_extras.polys.densetools import dup_shift
    n = len(Q) - 1
    mean = K.mul(Q[1], K.invert(K.mul(Q[0], K.from_int(-n))))
    step = 0
    for k, c in enumerate(dup_shift(Q, mean, K)):
        if c:
            step = math.gcd(step, n - k)
    return mean, step


def _terms_over(part: list[list[Fraction]], factor: list[list[Fraction]], multiplicity: int,
                field: AlgebraicConstants, x: Symbol) -> list[tuple[Expr, bool]]:
    """The partial fraction ``part/factor**multiplicity``, with whether the
    roots of the irreducible ``factor``, of degree 3 or more, are given by
    Cardano's or Ferrari's formulas or not at all: not those of a
    polynomial in ``(x - s)**k`` of degree 1 or 2 in it. Over the latter
    the powers of ``x - s`` in the numerator are taken apart by their
    residues modulo ``k``: the residues of ``(x + 1)/(x**4 + sqrt(2)*x**2
    + 1)`` are the roots of a general quartic, those of its two terms the
    roots of biquadratic ones."""
    from sympy_extras.polys.densetools import dup_shift
    K: Domain[list[Fraction]] = field.domain
    below = field.polynomial(factor, x)**multiplicity
    whole = field.polynomial(part, x) / below
    if len(factor) < 4:
        return [(whole, False)]
    mean, step = _centre(factor, K)
    if len(factor) - 1 > 2 * step:
        return [(whole, True)]
    if multiplicity > 1:
        return [(whole, False)]
    centred = dup_shift(part, mean, K)
    top = len(centred) - 1
    y = x - field.expression(mean)
    terms: list[tuple[Expr, bool]] = []
    for residue in range(step):
        kept = [field.expression(c) * y**(top - k) for k, c in enumerate(centred) if c and (top - k) % step == residue]
        if kept:
            terms.append((add(*kept) / below, False))
    return terms if len(terms) > 1 else [(whole, False)]


def _over_the_poles(p: Expr, q: Expr, x: Symbol) -> Expr:
    """The antiderivative ``sum p(r)/q'(r)*log(x - r)`` over the roots
    ``r`` of the square-free ``q``, ``deg p < deg q``. (In the form of
    Lazard, Rioboo and Trager, ``sum s*log(S(s, x))`` over the roots ``s``
    of the resultant, the arguments may cross the branch cut of the
    logarithm between the poles; ``x - r`` with a complex ``r`` does
    not.)"""
    from sympy_extras.core.function import Lambda
    from sympy_extras.polys.rootoftools import RootSum
    t = Dummy('t')
    rule: dict[Basic, Basic] = {x: t}
    residue = _replaced(p, rule) / _replaced(q.diff(x), rule)
    return RootSum(_replaced(q, rule), Lambda(t, residue * log(x - t)), t)


def _split_over_constants(f: Expr, x: Symbol) -> list[tuple[Expr, bool]]:
    """The proper part of the rational function ``f`` of ``x``, whose
    coefficients are numbers with roots of rational numbers, as partial
    fractions over the number field of the coefficients, and its
    polynomial part; ``f`` alone when the coefficients have no root. With
    each term whether the roots of its denominator, a power of an
    irreducible polynomial, need Cardano's formulas
    (:func:`_terms_over`). The logarithmic part of the
    whole fraction has the roots of a polynomial of the degree of the
    denominator: ``1/(x**3 - 12*11**(1/3)*x/11 + 1)`` had Cardano's
    formulas with nested complex cube roots, on which the checks of the
    antiderivative took minutes, and has the pole ``11**(-1/3)``."""
    from sympy_extras.polys.densearith import dup_div, dup_mul
    from sympy_extras.polys.euclidtools import dup_invert
    from sympy_extras.polys.factortools import dup_ext_factor
    from ._ellipticfractions import _number_field
    whole = [(f, False)]
    if f.free_symbols != {x} or f.has(I):
        return whole
    radicals = _roots_of_rationals(f)
    if radicals is not None and not radicals:
        return _split_over_rationals(f, x)
    if not radicals:
        return whole
    numerator, denominator = f.as_numer_denom()
    p, q = _coefficients(numerator, x), _coefficients(denominator, x)
    if not p or not q or max(q) < 3:
        return whole
    # the roots in the expanded coefficients: sqrt(2)*sqrt(3) is sqrt(6) there, which is not one of those of f
    # (the denominator (x**2 - 2)*(x - sqrt(2))*(x + sqrt(3)) was not factored)
    constants = _roots_of_rationals(add(*p.values(), *[c * x for c in q.values()]))
    if not constants:
        return whole
    constants.sort(key=str)
    number_field = _number_field(constants)
    if number_field is None:
        return whole
    field = AlgebraicConstants(number_field)
    K: Domain[list[Fraction]] = field.domain
    P: list[list[Fraction]] = []
    Q: list[list[Fraction]] = []
    for collected, coefficients in ((p, P), (q, Q)):
        for n in range(max(collected), -1, -1):
            c = field.element(collected.get(n, S.Zero))
            if c is None:
                return whole
            coefficients.append(c)
    lead, factors = dup_ext_factor(Q, field.field)
    if not factors or len(factors) == 1 and len(factors[0][0]) < 4:
        return whole
    P = [K.mul(c, K.invert(lead)) for c in P]
    powers: list[list[list[Fraction]]] = []
    product = [K.one]
    for factor, k in factors:
        power = [K.one]
        for _ in range(k):
            power = dup_mul(power, factor, K)
        powers.append(power)
        product = dup_mul(product, power, K)
    quotient, rest = dup_div(P, product, K)
    terms = [(field.polynomial(quotient, x), False)] if quotient else []
    for (factor, k), power in zip(factors, powers):
        others = dup_div(product, power, K)[0]
        part = dup_div(dup_mul(rest, dup_invert(others, power, K), K), power, K)[1]
        if part:
            terms.extend(_terms_over(part, factor, k, field, x))
    return terms


def _needs_formulas(q: Poly, x: Symbol) -> bool:
    """Whether the roots of the irreducible ``q`` with rational
    coefficients are written by Cardano's formulas in complex radicals (a
    cubic with three real roots, the casus irreducibilis) or by Ferrari's
    (a quartic which is not biquadratic in ``x - s``, ``s`` the mean of
    its roots)."""
    n = q.degree()
    if n == 3:
        discriminant = q.discriminant()
        return isinstance(discriminant, Rational) and discriminant.p > 0
    if n == 4:
        coefficients = q.all_coeffs()
        mean = -coefficients[1] / (4 * coefficients[0])
        centred = Poly(expand(_replaced(q.as_expr(), {x: x + mean})), x)
        return centred.nth(1) != 0
    return False


def _split_over_rationals(f: Expr, x: Symbol) -> list[tuple[Expr, bool]]:
    """:func:`_split_over_constants` for rational coefficients: the
    partial fractions over the irreducible factors of the denominator
    whose roots need the formulas of :func:`_needs_formulas`, each with
    ``True``, and the rest of ``f`` as one term with ``False``; ``f``
    alone when no factor needs them. (The bug: ``1/(x**4 + x + 1)`` had
    Ferrari's formulas in nested complex radicals, whose checks took 43
    s, and ``1/(x**3 - 3*x + 1)`` Cardano's, 30 s: the sum over the
    poles is SymPy's answer for both.)"""
    whole = [(f, False)]
    denominator = f.as_numer_denom()[1]
    try:
        below = Poly(denominator, x, domain='QQ')
        if below.degree() < 3:
            return whole
        factors = below.factor_list()[1]
    except (BasePolynomialError, ValueError, TypeError):
        return whole
    needing = [(q, k) for q, k in factors if _needs_formulas(q, x)]
    if not needing:
        return whole
    groups: list[list[Expr]] = [[] for _ in needing]
    rest: list[Expr] = []
    for term in Add.make_args(apart(f, x)):
        try:
            bottom = Poly(term.as_numer_denom()[1], x, domain='QQ')
        except (BasePolynomialError, ValueError, TypeError):
            return whole
        for (q, _), group in zip(needing, groups):
            if bottom.degree() > 0 and bottom.rem(q).is_zero:
                group.append(term)
                break
        else:
            rest.append(term)
    terms: list[tuple[Expr, bool]] = [(add(*rest), False)] if rest else []
    for (q, k), group in zip(needing, groups):
        if group:
            # (over q**k itself: the rational part of Hermite's reduction
            # needs the power as the denominator)
            power = q.as_expr()**k
            terms.append((cancel(add(*group) * power) / power, True))
    return terms


def _by_residues(f: Expr, x: Symbol) -> Expr:
    """The antiderivative of the proper ``f``, its denominator a power of
    an irreducible polynomial: the rational part of Hermite's reduction
    and :func:`_over_the_poles`."""
    from .risch.rationaltools import ratint_ratpart
    numerator, denominator = f.as_numer_denom()
    rational: Expr = S.Zero
    if any(isinstance(factor, Pow) and factor.base.has(x) for factor in Mul.make_args(denominator)):
        # (a power, or a power times a number: 127*(x**3 - 3*x + 1)**2)
        rational, rest = ratint_ratpart(numerator, denominator, x)
        if rest == S.Zero:
            return rational
        numerator, denominator = rest.as_numer_denom()
    denominator = denominator.expand()
    collected = _coefficients(denominator, x)
    lead = collected[max(collected)] if collected else S.One
    if isinstance(lead, Rational):
        # (601*x**3 + 601*sqrt(2)*x + 601)
        numerator, denominator = (numerator / lead).expand(), (denominator / lead).expand()
    return rational + _over_the_poles(numerator, denominator, x)


def _rational(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    from .risch.rationaltools import ratint
    if f.is_rational_function(x) is not True:
        return None

    def by_parts() -> Expr:
        # with parameters, the partial fractions one by one: the
        # logarithmic part of the whole has the roots of the resultant,
        # rational functions of the parameters with poles at values at
        # which the integral is an ordinary one
        if f.free_symbols - {x}:
            return add(*[ratint(term, x) for term in Add.make_args(apart(f, x))])
        # (the roots of x**3 + sqrt(2)*x + 1 by Cardano's formulas: the checks of the antiderivative took 43 s)
        return add(*[_by_residues(term, x) if formulas else ratint(term, x)
                     for term, formulas in _split_over_constants(f, x)])

    return attempt(by_parts, _budget(), native=True)


def _radicals(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    from .radicals import quadratic_radical_antiderivative
    return attempt(lambda: quadratic_radical_antiderivative(f, x, assumptions), _budget(), native=True)


def _exponential(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    from sympy_extras.functions.elementary.exponential import Exp
    if not f.has(Exp):
        # the first test of the module, without importing it
        return None
    from .exponential import exponential_antiderivative
    return attempt(lambda: exponential_antiderivative(f, x, assumptions), _budget(), native=True)


def _trigonometric(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    from .trigonometric import trigonometric_antiderivative
    return attempt(lambda: trigonometric_antiderivative(f, x), _budget(), native=True)


def _symbolic_powers(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    from .trigonometric import symbolic_sin_cos_antiderivative
    return attempt(lambda: symbolic_sin_cos_antiderivative(f, x), _budget(), native=True)


def _risch(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    from .risch.risch import risch_integrate
    if f.is_algebraic_expr(x) and not f.is_rational_function(x):
        # risch_integrate hands an algebraic function to Trager's algorithm,
        # which is a method of its own here: not run twice
        return None
    found = attempt(lambda: risch_integrate(f, x), _budget(), native=True)
    return None if found is None or is_unevaluated(found) else found


#: the last integrands (with the variable) which Cherry's algorithm proved
#: to have no antiderivative in elementary functions and error functions
#: (:func:`_error_functions`), for :func:`_heurisch`: a fact about the
#: expression, whatever the assumptions
_NOT_ERF_ELEMENTARY: Final[list[tuple[Expr, Symbol]]] = []
_NOT_ERF_ELEMENTARY_SIZE: Final[int] = 64


def _heurisch(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """The heuristic Risch method; it stops early on an integrand proved
    to have no antiderivative in elementary functions and error functions
    when its components are all such functions (batch 40, task B40I:
    :func:`.heurisch.heurisch_antiderivative`)."""
    from .heurisch import heurisch_cases
    excluded = (f, x) in _NOT_ERF_ELEMENTARY
    return attempt(lambda: heurisch_cases(f, x, excluded), _budget(), native=True)


def _trager(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    from .trager import trager_antiderivative
    return attempt(lambda: trager_antiderivative(f, x), _budget(), native=True)


def _polylogarithms(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """A power of a logarithm of a linear function times a rational
    function with linear factors, in polylogarithms (the bug:
    ``log(t)/(t**2 - 1)`` had no antiderivative, and ``log(1 - a*t)/t``
    had ``-polylog(2, a*t*exp_polar(2*I*pi))``, the form of the Meijer
    route on the Riemann surface of the logarithm)."""
    from .logarithmic import logarithm_power_times_rational
    from .risch.polylogarithms import polylog_antiderivative
    if f.has(Log, Atan, Acot, Atanh, Acoth, PolyLog):
        # Baddoura's decision procedure for elementary functions and
        # dilogarithms (integration round 31, task S3), then the
        # polylogarithms of higher weight (round 32, task PL)
        found = attempt(lambda: polylog_antiderivative(f, x), _budget(), native=True)
        if found is not None:
            return found
    if not f.has(Log):
        return None
    # (the powers of logarithms which need Li3 and higher)
    return attempt(lambda: logarithm_power_times_rational(f, x), _budget(), native=True)


def _trager_sums(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """A square root of a linear or quadratic radicand over QQ times a
    rational function with a denominator factor of degree 3 or more, as a
    RootSum of logarithms instead of nested radicals (integration round
    32, task TR)."""
    from .trager import rootsum_antiderivative
    return attempt(lambda: rootsum_antiderivative(f, x), _budget(), native=True)


def _binomial(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    from .algebraic import binomial_hypergeometric_antiderivative
    return attempt(lambda: binomial_hypergeometric_antiderivative(f, x), _budget(), native=True)


def _error_functions(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """Antiderivatives with erf, erfi and the Fresnel integrals (Cherry's
    algorithm, integration round 31, task S1)."""
    from .risch.error_functions import erf_integral
    found = attempt(lambda: erf_integral(f, x), _budget(), native=True)
    if found is None:
        return None
    if found.verdict is False and (f, x) not in _NOT_ERF_ELEMENTARY:
        _NOT_ERF_ELEMENTARY.append((f, x))
        del _NOT_ERF_ELEMENTARY[:-_NOT_ERF_ELEMENTARY_SIZE]
    return found.antiderivative


def _logarithmic_integrals(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """Antiderivatives with Ei, li, Si, Ci, Shi and Chi (Cherry's
    algorithm, integration round 31, task S2)."""
    from .risch.logarithmic_integrals import li_antiderivative
    return attempt(lambda: li_antiderivative(f, x), _budget(), native=True)


def _trigonometric_elliptic(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """Legendre's elliptic integrals of rational functions of sines and
    cosines times one square root (integration round 31, task L2)."""
    from .elliptic_trigonometric import trigonometric_elliptic_antiderivative
    return attempt(lambda: trigonometric_elliptic_antiderivative(f, x), _long_budget(), native=True)


def _elliptic_by_parts(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """``A(x)*T(u(x))`` by parts, ``T`` an inverse trigonometric or
    hyperbolic function or a logarithm, when the rest is an elliptic
    integral (integration round 32, task EL)."""
    from .elliptic_indefinite import elliptic_by_parts
    return attempt(lambda: elliptic_by_parts(f, x, assumptions), _long_budget(), native=True)


def _primitive_by_parts(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """The elementary part of the Risch algorithm plus a remainder in
    special functions, for logarithms and inverse trigonometric or
    hyperbolic functions times algebraic functions (integration round 32,
    task RTL)."""
    from .primitive_parts import primitive_by_parts
    return attempt(lambda: primitive_by_parts(f, x, assumptions), _long_budget(), native=True)


def _elliptic(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """Legendre's elliptic integrals of R(x, sqrt(P)), P a cubic or a
    quartic, by intervals (integration round 31, task L1); after the
    binomial method, so that the integrals it writes with 2F1 keep that
    form."""
    from .elliptic_indefinite import elliptic_antiderivative
    return attempt(lambda: elliptic_antiderivative(f, x, assumptions), _long_budget(), native=True)


#: the methods tried on a rewritten form or a substituted integrand
TYPED: Final[list[str]] = ['rational', 'radicals', 'exponential', 'trigonometric', 'risch', 'heurisch', 'trager']

#: the typed methods without the heuristic, which answer or decline fast
_FAST_TYPED: Final[list[str]] = [name for name in TYPED if name != 'heurisch']

#: the hyperbolic functions (without the inverse ones)
_HYPERBOLIC: Final[tuple[type[Basic], ...]] = (Sinh, Cosh, Tanh, Coth, Sech, Csch)

#: the inverse hyperbolic functions
_INVERSE_HYPERBOLIC: Final[tuple[type[Basic], ...]] = (Asinh, Acosh, Atanh, Acoth, Asech, Acsch)


def _hyperbolic(f: Expr) -> bool:
    """Whether ``f`` has hyperbolic functions and no inverse ones: its
    canonical forms are then exponentials, on which the heuristic is
    tried in :func:`_rewriting` rather than in :func:`_rewritten_heurisch`."""
    return f.has(*_HYPERBOLIC) and not f.has(*_INVERSE_HYPERBOLIC)


def _rewriting(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """The typed methods on the canonical forms of ``f`` and on the
    integrands of its substitutions (:mod:`.rewriting`): a power of a
    base not known non-positive as an exponential, hyperbolic functions
    as exponentials, inverse hyperbolic functions as logarithms; ``x = t**k``
    for fractional powers, ``u = exp(c*x)`` for rational functions of an
    exponential, ``x = exp(t)`` for rational functions of a logarithm."""
    from .rewriting import implied_assumptions, power_substitutions, rewritten_forms
    forms = attempt(lambda: rewritten_forms(f, x, assumptions), _budget(), native=True) or []
    # the forms hold under the facts they assume (c > 0 for c**(d*z)), and
    # so does an antiderivative found through them
    implied = _items(assumptions) + (attempt(lambda: implied_assumptions(f, x, assumptions), _budget(),
                                             native=True) or [])
    # the heuristic comes after the substitutions, and after itself on
    # the integrand (:func:`_rewritten_heurisch`): on the logarithms of
    # acoth(sqrt(z)) or acosh(z) it spent up to 15 s and failed, where
    # the substitution z = t**2, or the heuristic on the integrand as
    # given, answer in a tenth of that (the bug: the antiderivative of
    # log(1 - sqrt(z)) - acoth(sqrt(z)), FriCAS's mapleok in2485a, ran out
    # of the budget of the definite integrator)
    for form in forms:
        found = verified_antiderivative(form, x, implied, methods=_FAST_TYPED)
        if found is not None:
            return found[0]
    # the substitutions of f and of its first canonical form: sqrt(a + b*c**(d*z))
    # has its exponential, for u = exp(d*z*log(c)), only once c**(d*z) is written as one
    substitutions = list(attempt(lambda: power_substitutions(f, x), _budget(), native=True) or [])
    for form in forms[:1]:
        for extra in attempt(lambda: power_substitutions(form, x), _budget(), native=True) or []:
            if all(extra.back != s.back for s in substitutions):
                substitutions.append(extra)
    # the facts about the parameters hold in the new variable, those about x do not
    inner = [item for item in implied if not item.has(x)]
    for substitution in substitutions:
        if substitution.facts:
            continue
        F = _substituted(f, x, substitution, inner)
        if F is not None:
            return F if not _wrong_for_negative(F, f, x, assumptions) else _right_for_negative(f, x, assumptions) or F
    # hyperbolic functions (without inverse ones) are the exception: the
    # heuristic on their exponentials answers, where on the integrand as
    # given it spends both of its budgets and fails (the bug:
    # sinh(a + b*log(c*x**n))**2, FriCAS integ 10, ran out of 20 s once the
    # heuristic on the forms came after the one on the integrand)
    if _hyperbolic(f):
        for form in forms:
            found = verified_antiderivative(form, x, implied, methods=['heurisch'])
            if found is not None:
                return found[0]
    # the substitutions holding on a region each (a radicand's factor
    # extracted with its sign): the antiderivatives assembled piecewise
    # when every region has one
    pieces: list[tuple[Expr, Boolean]] = []
    for substitution in substitutions:
        if not substitution.facts:
            continue
        F = _substituted(f, x, substitution, inner)
        if F is None or is_antiderivative(F, f, x, implied + substitution.facts) is not True:
            return None
        pieces.append((F, and_(*substitution.facts)))
    if pieces:
        return piecewise(*pieces[:-1], (pieces[-1][0], true))
    return None


def _wrong_for_negative(F: Expr, f: Expr, x: Symbol, assumptions: Assumptions) -> bool:
    """Whether ``F' - f`` is seen not to vanish at a point ``x < 0``
    where ``f`` is complex, which :func:`is_antiderivative` leaves out: the
    substitution ``x = exp(t)`` holds for ``x > 0``."""
    difference = F.diff(x) - f
    parameters = sorted((s for s in difference.free_symbols if s != x), key=lambda s: s.name)
    values: dict[Symbol, Expr] = {}
    if parameters:
        found = sample_values(parameters, assumptions, random.Random(str(difference)))
        if found is None:
            return False
        values = found
    for point in (Rational(-7, 5), Rational(-3, 11)):
        rule: dict[Basic, Basic] = {s: v for s, v in values.items()}
        rule[x] = point
        size = numeric_value(_replaced(f, rule), 64)
        error = numeric_value(_replaced(difference, rule), 64)
        if size is None or error is None or mpmath.im(size) == 0:
            continue
        if abs(error) > 1e-9*(1 + abs(size)):
            return True
    return False


def _right_for_negative(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """An antiderivative of ``f`` which holds for ``x < 0`` too, term by
    term or by the heuristic; ``None`` when neither gives one."""
    if isinstance(f, Add):
        parts = [verified_antiderivative(as_expr(term), x, assumptions) for term in f.args]
        if all(part is not None for part in parts):
            total = add(*[part[0] for part in parts if part is not None])
            if not _wrong_for_negative(total, f, x, assumptions):
                return total
    found = verified_antiderivative(f, x, assumptions, methods=['heurisch'])
    if found is not None and not _wrong_for_negative(found[0], f, x, assumptions):
        return found[0]
    return None


def _rewritten_heurisch(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """The heuristic Risch integrator on the canonical forms of ``f``
    (:mod:`.rewriting`), after it failed on ``f`` itself; not again on
    the exponential forms of hyperbolic functions, which
    :func:`_rewriting` tried."""
    from .rewriting import implied_assumptions, rewritten_forms
    if _hyperbolic(f):
        return None
    forms = attempt(lambda: rewritten_forms(f, x, assumptions), _budget(), native=True) or []
    implied = _items(assumptions) + (attempt(lambda: implied_assumptions(f, x, assumptions), _budget(),
                                             native=True) or [])
    for form in forms:
        found = verified_antiderivative(form, x, implied, methods=['heurisch'])
        if found is not None:
            return found[0]
    return None


def _substituted(f: Expr, x: Symbol, substitution: Substitution, inner: list[Boolean]) -> Optional[Expr]:
    """The antiderivative of ``f`` through ``substitution``, the typed
    methods on the substituted integrand and on its canonical forms:
    ``d**(a*z + b*sqrt(z))`` becomes ``2*t*d**(a*t**2 + b*t)``, an
    exponential of a quadratic once the power of ``d`` is written as one."""
    from .rewriting import rewritten_forms, substitute_back
    g, t = substitution.integrand, substitution.variable
    candidates = [g] + (attempt(lambda: rewritten_forms(g, t, inner), _budget(), native=True) or [])
    for candidate in candidates:
        found = verified_antiderivative(candidate, t, inner, methods=TYPED)
        if found is not None:
            return substitute_back(found[0], t, substitution.back)
    return None


# ---------------------------------------------------------------------------
# the rule-based integrator and the Meijer G-function route, last (the
# native ports of SymPy's manualintegrate and meijerint)

def _manual(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    from .manualintegrate import manualintegrate
    found = attempt(lambda: manualintegrate(f, x), _long_budget(), native=True)
    return None if found is None or found.has(Integral) else found


def _shifted(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """Sines, cosines and hyperbolic functions over a linear ``c*x + d``
    (``cos(2*x)/(3*x + 2)``): with ``u = c*x + d`` the denominator is the
    variable, and the products of the functions are sums of functions of
    one argument, whose integrals are ``Ci``, ``Si``, ``Chi`` and
    ``Shi`` (sympy/sympy#31275, V120)."""
    from .manualintegrate import manualintegrate
    if not f.has(Sin, Cos, Sinh, Cosh):
        return None
    constant, dependent = f.as_independent(x, as_Add=False)
    for factor in Mul.make_args(dependent):
        if not (isinstance(factor, Pow) and factor.exp == -1):
            continue
        slope = factor.base.diff(x)
        if slope.has(x) or slope == 0:
            continue
        offset = as_expr(factor.base.subs(x, 0))
        rest = as_expr(dependent*factor.base)
        if offset == 0 and not isinstance(rest, (Mul, Pow)):
            continue
        u = _fresh('u')
        moved = as_expr(rest.subs(x, (u - offset)/slope))
        # (each function of an expanded argument, the products as sums)
        moved = expand(TR8(as_expr(moved.replace(
            lambda node: isinstance(node, (Sin, Cos, Sinh, Cosh)),
            lambda node: node.func(expand(as_expr(node.args[0])))))))
        found = attempt(lambda: manualintegrate(expand(moved/u), u), _long_budget(), native=True)
        if found is None or found.has(Integral):
            continue
        return as_expr(constant*found.subs(u, factor.base)/slope)
    return None


def _term_by_term(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """A constant times a finite sum over limits free of ``x``: the sum of
    the antiderivatives of its terms, under the assumption that the
    index is in its range (``Sum(sin(n*x), (n, 1, N))``, sympy/sympy#31275,
    V121)."""
    from sympy_extras.concrete.expr_with_limits import Sum
    constant, dependent = f.as_independent(x, as_Add=False)
    if not isinstance(dependent, Sum) or len(dependent.limits) != 1:
        return None
    n, lower, upper = dependent.limits[0]
    if upper in (oo, NegativeInfinity) or lower in (oo, NegativeInfinity) or (lower.has(x) or upper.has(x)):
        return None
    index = _fresh(n.name, integer=True, positive=True) if lower.is_positive is True else _fresh(n.name, integer=True)
    term = _indefinite(as_expr(dependent.function.subs(n, index)), x, assumptions, True, True)
    if is_unevaluated(term):
        return None
    return constant*Sum(as_expr(term.subs(index, n)), (n, lower, upper))


def order_integral(o: Expr, x: Symbol) -> Optional[Expr]:
    """The integral of an order term in ``x`` alone: ``O(x**(n + 1))`` for
    ``O(x**n)`` at 0 with ``n > -1``, ``O(x**(n + 1), (x, oo))`` for
    ``O(x**n, (x, oo))`` with ``n < -1`` (``n`` rational). It is the order
    of the antiderivative of the remainder which vanishes at the point:
    ``|r(t)| <= C*|t|**n`` near the point gives ``|int_0^x r| <=
    C*|x|**(n + 1)/(n + 1)``, and ``int_x^oo |r| <= C*x**(n + 1)/(-n - 1)``.
    ``None`` elsewhere: where the integral of the remainder diverges at the
    point (``O(1/x)`` and ``O(x**-2)`` at 0, ``O(1/x)`` and ``O(1)`` at
    ``oo``) no antiderivative of it vanishes there, and the order of
    another point or variable, or of another function, is not integrated.

    >>> from sympy_extras.core import Symbol, O, oo
    >>> from sympy_extras.integrals.indefinite import order_integral
    >>> x = Symbol('x')
    >>> order_integral(O(x**2), x), order_integral(O(x**-3, (x, oo)), x)
    (O(x**3), O(x**(-2), (x, oo)))
    >>> order_integral(O(1/x, (x, oo)), x) is None, order_integral(O(x**-2), x) is None
    (True, True)
    """
    from sympy_extras.core.order import Order, order
    if not isinstance(o, Order) or o.variables != (x,) or len(o.point) != 1:
        return None
    base = o.expr
    n: Optional[Rational] = None
    if isinstance(base, Rational) and base.p == 1 and base.q == 1:
        n = Integer(0)
    elif base == x:
        n = Integer(1)
    elif isinstance(base, Pow) and base.base == x and isinstance(base.exp, Rational):
        n = base.exp
    if n is None:
        return None
    point = o.point[0]
    if point == 0 and bool(n > -1):
        return order(x**(n + 1), (x, Integer(0)))
    if point == oo and bool(n < -1):
        return order(x**(n + 1), (x, oo))
    return None


def _with_order_term(f: Expr, x: Symbol, assumptions: Assumptions, special_values: bool,
                     sympy_style: bool) -> Optional[Expr]:
    """The integral of a sum with an order term in ``x`` (a series): that
    of the other terms plus that of the order term
    (:func:`order_integral`), the unevaluated ``Integral`` of the whole
    when either is not found (SymPy moved an order term at ``oo`` to 0,
    where it absorbed the integrated terms: ``integrate(1/x + O(x**-3, (x,
    oo)), x)`` was ``O(x**(-2))``, sympy/sympy#32055 LO5). ``None`` without
    an order term in ``x``."""
    from sympy_extras.core.order import Order
    terms = f.args if isinstance(f, Add) else (f,)
    orders = [t for t in terms if isinstance(t, Order) and t.has(x)]
    if not orders:
        return None
    if len(orders) != 1:
        return Integral(f, x)
    rest = add(*[as_expr(t) for t in terms if t is not orders[0]])
    integrated = order_integral(orders[0], x)
    if integrated is None or rest.has(Order):
        return Integral(f, x)
    antiderivative = _indefinite(rest, x, assumptions, special_values, sympy_style) if rest.has(x) else rest*x
    if is_unevaluated(antiderivative):
        return Integral(f, x)
    return antiderivative + integrated


def _undone_derivative(d: Expr, x: Symbol) -> Optional[Expr]:
    """An antiderivative in ``x`` of ``d``, a ``Derivative`` with a
    positive integer order in ``x`` (one order less) or ``Subs(Derivative(
    g, xi), xi, p*x + q)`` with ``p`` free of ``x`` and nonzero (``g`` at
    ``p*x + q`` with one order less in ``xi``, over ``p``); ``None`` for
    anything else. Partial derivatives of undefined functions are taken
    to commute (the functions are smooth: ``docs/conventions.md``)."""
    if isinstance(d, Derivative):
        if d.has_symbolic_order:
            return None
        orders = d.variable_orders
        if not any(s == x for s, _ in orders):
            return None
        kept: list[tuple[Symbol, Expr]] = []
        for s, n in orders:
            if s != x:
                kept.append((s, n))
            elif n != 1:
                kept.append((s, n - 1))
        return d.expr if not kept else Derivative(d.expr, *kept)
    if isinstance(d, Subs) and len(d.variables) == 1:
        xi, u = d.variables[0], d.point[0]
        inner = d.expr
        if not isinstance(inner, Derivative) or x in inner.free_symbols or not u.is_polynomial(x):
            return None
        p = diff(u, x)
        if p.has(x) or p.is_zero is not False:
            return None
        undone = _undone_derivative(inner, xi)
        if undone is None:
            return None
        return Subs(undone, xi, u).doit() / p
    return None


def _derivatives(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """The terms which are a constant times a derivative in ``x``
    (``Derivative(f(x), x)``, ``Subs(Derivative(f(t), t), t, x - u)``, as
    the substitutions write the derivatives of undefined functions of a
    linear argument), integrated by undoing the derivative
    (sympy/sympy#6407); the other terms by the methods."""
    if not f.has(Derivative):
        return None
    undone: list[Expr] = []
    rest: list[Expr] = []
    for term in Add.make_args(f):
        constant, dependent = term.as_independent(x, as_Add=False)
        found = _undone_derivative(dependent, x)
        if found is None:
            rest.append(term)
        else:
            undone.append(constant * found)
    if not undone:
        return None
    if rest:
        others = verified_antiderivative(add(*rest), x, assumptions)
        if others is None:
            return None
        undone.append(others[0])
    return add(*undone)


def _hypergeometric_power(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """``c*x**(s - 1)*hyper(a, b, k*x**m)`` (``c``, ``k`` free of ``x``,
    ``s`` and ``m > 0`` rational): integrated term by term,
    ``c*x**s/s*hyper(a + [s/m], b + [s/m + 1], k*x**m)``, ``s/m`` not a
    nonpositive integer (the series of ``Cin(pi**2*z)/z``, the last
    integral of sympy/sympy#5741)."""
    from sympy_extras.functions.special.hyper import Hyper, hyper
    constant, dependent = f.as_independent(x, as_Add=False)
    nodes = [factor for factor in Mul.make_args(dependent) if isinstance(factor, Hyper)]
    if len(nodes) != 1:
        return None
    node = nodes[0]
    if not isinstance(node, Hyper) or any(parameter.has(x) for parameter in node.ap + node.bq):
        return None
    power = cancel(dependent / node)
    if power == 1:
        s: Expr = Integer(1)
    elif power == x:
        s = Integer(2)
    elif isinstance(power, Pow) and power.base == x and isinstance(power.exp, Rational):
        s = power.exp + 1
    else:
        return None
    k, monomial = node.argument.as_independent(x, as_Add=False)
    if monomial == x:
        m: Expr = Integer(1)
    elif isinstance(monomial, Pow) and monomial.base == x and isinstance(monomial.exp, Rational):
        m = monomial.exp
    else:
        return None
    if not isinstance(s, Rational) or s == 0 or not isinstance(m, Rational) or m.is_positive is not True:
        return None
    ratio = s / m
    if isinstance(ratio, Integer) and ratio.p <= 0:
        return None
    return constant * x**s / s * hyper(list(node.ap) + [ratio], list(node.bq) + [ratio + 1], node.argument)


def _linear_argument(u: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(p, q)`` with ``u = p*x + q``, ``p`` a nonzero real number and
    ``q`` a real number; ``None`` otherwise."""
    p = diff(u, x)
    if p.has(x) or not p.is_number or p.is_extended_real is not True or p.is_zero is not False:
        return None
    q = expand(u - p * x)
    if not q.is_number or q.is_extended_real is not True:
        return None
    return p, q


def _half_angle_radical(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """``c*sqrt(A + B*cos(u))`` or ``c*sqrt(A + B*sin(u))`` with ``A > 0``,
    ``B = +-A`` numbers and ``u`` linear in ``x``: the radicand is
    ``2*A*sin(v)**2`` for a linear ``v`` (``1 + sin(x) = 2*sin(x/2 +
    pi/4)**2``), and ``sqrt(sin(v)**2)`` (principal) has the
    antiderivative ``2*floor(re(v)/pi) - cos(v - pi*floor(re(v)/pi))``:
    on the strip ``k*pi < re(v) < (k + 1)*pi`` the sign of ``re(sin(v))``
    is ``(-1)**k``, so ``sqrt(sin(v)**2) = (-1)**k*sin(v) = sin(v -
    k*pi)``, and the steps of the floor make it continuous on the real
    line (sympy/sympy#5677: ``sqrt(2 + 2*sin(x))``; the conjugate form
    ``-2*sqrt(2 - 2*sin(x))`` holds where ``cos(x) > 0`` only)."""
    from sympy_extras.functions.elementary.complexes import re
    from sympy_extras.functions.elementary.integers import floor
    from sympy_extras.functions.elementary.trigonometric import cos as cos_
    from sympy_extras.core.numbers import pi
    constant, dependent = f.as_independent(x, as_Add=False)
    if not isinstance(dependent, Pow) or dependent.exp != S.Half or not isinstance(dependent.base, Add):
        return None
    A, rest = dependent.base.as_independent(x, as_Add=True)
    B, trig = rest.as_independent(x, as_Add=False)
    if not isinstance(trig, (Sin, Cos)) or not A.is_number or not B.is_number or A.is_positive is not True:
        return None
    line = _linear_argument(as_expr(trig.args[0]), x)
    if line is None:
        return None
    p, q = line
    # sin(u) = cos(u - pi/2); A + A*cos(w) = 2*A*sin(w/2 + pi/2)**2, A - A*cos(w) = 2*A*sin(w/2)**2
    shift = -pi / 2 if isinstance(trig, Sin) else S.Zero
    if expand(B - A) == 0:
        offset = pi / 2
    elif expand(B + A) == 0:
        offset = S.Zero
    else:
        return None
    v = p * x / 2 + (q + shift) / 2 + offset
    k = floor(re(v) / pi)
    return constant * sqrt_(2 * A) * 2 / p * (2 * k - cos_(v - pi * k))


def _tangent_power(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """``c*tan(u)**(m/n)`` (or ``cot``), ``u`` linear in ``x``, ``m/n``
    not an integer: with ``t = tan(u)**(1/n)``, ``tan(u) = t**n`` and
    ``du = n*t**(n - 1)/(1 + t**(2*n)) dt``, the rational function
    ``n*t**(m + n - 1)/(1 + t**(2*n))`` (``-`` and ``t**(2*n) + 1`` the
    same for ``cot``, ``du = -n*t**(n - 1)/(1 + t**(2*n))``), whose
    antiderivative in ``t`` is put back (sympy/sympy#7051:
    ``sqrt(tan(x))``). The logarithms of the rational integrator are
    kept apart, so that no cut is crossed for ``tan(u) < 0``."""
    from sympy_extras.functions.elementary.trigonometric import Cot, Tan
    constant, dependent = f.as_independent(x, as_Add=False)
    if not isinstance(dependent, Pow) or not isinstance(dependent.base, (Tan, Cot)) \
            or not isinstance(dependent.exp, Rational) or isinstance(dependent.exp, Integer):
        return None
    line = _linear_argument(as_expr(dependent.base.args[0]), x)
    if line is None:
        return None
    p = line[0]
    m, n = dependent.exp.p, dependent.exp.q
    t = Dummy('t')
    sign = 1 if isinstance(dependent.base, Tan) else -1
    rational = sign * n * t**(m + n - 1) / (1 + t**(2 * n))
    found = verified_antiderivative(rational, t, None, ['rational'])
    if found is None:
        return None
    G = expand_log(found[0], force=True)
    return constant / p * as_expr(G._xreplace_evaluated({t: dependent.base**Rational(1, n)}))


def _exponential_sinusoid(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """``c*exp(p*x + q)*trig(u1)*trig(u2)*...`` (sines and cosines of
    linear arguments, ``p`` and the slopes of any symbols): the product
    of the trigonometric factors as a sum of sines and cosines of single
    linear arguments (``TR8``), and for each ``exp(p*x)*sin(k*x + phi)``
    the antiderivative ``exp(p*x)*(p*sin(k*x + phi) - k*cos(k*x +
    phi))/(p**2 + k**2)`` (``p*cos + k*sin`` for a cosine). The values of
    the parameters at which ``p**2 + k**2`` vanishes get their cases from
    :func:`indefinite_integral` (sympy/sympy#4232:
    ``exp(x)*cos(a + b*x)*sin(c + d*x)`` was a quotient of tangent
    polynomials after 90 s)."""
    constant, dependent = f.as_independent(x, as_Add=False)
    exponent: Expr = S.Zero
    trigonometric: list[Expr] = []
    for factor in Mul.make_args(dependent):
        if isinstance(factor, Exp):
            exponent = exponent + as_expr(factor.args[0])
        elif isinstance(factor, (Sin, Cos)):
            trigonometric.append(factor)
        elif isinstance(factor, Pow) and isinstance(factor.base, (Sin, Cos)) and isinstance(factor.exp, Integer) \
                and factor.exp.p > 0:
            trigonometric.extend([factor.base] * factor.exp.p)
        else:
            return None
    if not trigonometric or len(trigonometric) > 6 or exponent == S.Zero:
        # (products of sines and cosines alone: the trigonometric method's answer, as before)
        return None
    if len(trigonometric) == 1 and not (f.free_symbols - {x}):
        # (one sinusoid with numbers: the trigonometric method's answer, as before)
        return None
    p = diff(exponent, x)
    if p.has(x):
        return None
    q = expand(exponent - p * x)
    for node in trigonometric:
        if diff(as_expr(node.args[0]), x).has(x):
            return None
    terms = expand(TR8(Mul(*trigonometric)))
    found: list[Expr] = []
    for term in Add.make_args(terms):
        c, trig = term.as_independent(x, as_Add=False)
        if trig == S.One:
            found.append(c * (exp(p * x) / p if p != 0 else x))
            continue
        if not isinstance(trig, (Sin, Cos)):
            return None
        u = as_expr(trig.args[0])
        k = diff(u, x)
        if k.has(x):
            return None
        sine, cosine = sin(u), cos(u)
        if isinstance(trig, Sin):
            found.append(c * exp(p * x) * (p * sine - k * cosine) / (p**2 + k**2))
        else:
            found.append(c * exp(p * x) * (p * cosine + k * sine) / (p**2 + k**2))
    return constant * exp(q) * add(*found)


def _cylinder_functions(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    from .cylinderfunctions import cylinder_antiderivative
    return cylinder_antiderivative(f, x)


def _meijer(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    from .meijerint import meijer_antiderivative
    return attempt(lambda: meijer_antiderivative(f, x), _long_budget(), native=True)


#: the methods in the order they are tried
METHODS: list[tuple[str, Method]] = [
    ('derivatives', _derivatives), ('cylinder functions', _cylinder_functions),
    ('hypergeometric', _hypergeometric_power), ('half angle', _half_angle_radical),
    ('tangent power', _tangent_power), ('exponential sinusoid', _exponential_sinusoid), ('rational', _rational),
    ('trager sums', _trager_sums), ('radicals', _radicals), ('exponential', _exponential), ('trigonometric', _trigonometric),
    ('symbolic powers', _symbolic_powers), ('shifted', _shifted),
    ('risch', _risch), ('error functions', _error_functions), ('logarithmic integrals', _logarithmic_integrals),
    ('polylogarithms', _polylogarithms), ('trager', _trager), ('binomial', _binomial),
    ('trigonometric elliptic', _trigonometric_elliptic), ('elliptic', _elliptic), ('elliptic by parts', _elliptic_by_parts),
    ('primitive by parts', _primitive_by_parts), ('rewriting', _rewriting), ('heurisch', _heurisch), ('rewritten heurisch', _rewritten_heurisch),
    ('manual', _manual), ('meijer', _meijer)]


def verified_antiderivative(f: ExprLike, x: Symbol, assumptions: Assumptions = None,
                            methods: Optional[list[str]] = None) -> Optional[tuple[Expr, str]]:
    """An antiderivative of ``f`` which checks by :func:`is_antiderivative`,
    with the name of the method which found it; ``None`` when no method
    gives one. ``methods`` restricts the names tried, in the order of
    :data:`METHODS`.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.indefinite import verified_antiderivative
    >>> x = symbols('x')
    >>> verified_antiderivative(x*exp(x), x)
    (x*exp(x) - exp(x), 'exponential')
    """
    f_ = to_expr(f)
    form = _principal_form(f_, x, assumptions) if methods is None else None
    if form is not None:
        principal = _on_principal_branches(f_, x, assumptions, form)
        if principal is not None:
            return principal
        # (then the methods on f itself, whose antiderivatives keep the
        # nodes whole: li(x*exp(x)) of (x + 1)*exp(x)/log(x*exp(x)) holds
        # everywhere, where the form (x + 1)*exp(x)/(x + log(x) + c) has
        # none; those which take exp(u)**v for exp(u*v) are refused by
        # the check of the regions where it is not)
    for name, method in METHODS:
        if methods is not None and name not in methods:
            continue
        try:
            found = method(f_, x, assumptions)
        except (AttributeError, ZeroDivisionError, AssertionError, OverflowError, RecursionError, IndexError):
            # the internals fail on some inputs (an IndexError in SymPy's
            # rational integrator on nested algebraic coefficients)
            found = None
        if found is None or is_unevaluated(found) or found.has(nan, zoo, oo, NegativeInfinity):
            continue
        if found.free_symbols - f_.free_symbols - {x}:
            # a constant of integration or a dummy leaked
            continue
        if found.has(PolyLog) and found.has(ExpPolar, PolarLift):
            # a polylogarithm of an argument on the Riemann surface of
            # the logarithm (the Meijer route): on the plane, as the
            # definite integrals have it, and checked like any other form
            from .marichev import principal_polylogarithms
            found = principal_polylogarithms(found)
        found = real_form(found, f_, x, assumptions)
        if is_antiderivative(found, f_, x, assumptions) is True:
            return (found, name)
    return None


#: how deep the nodes of :func:`branch_nodes` are nested in one another at
#: most, for :func:`_principal_form`
_NESTING: Final = 4


class _ConstantInCondition(Exception):
    """A condition of a ``Piecewise`` of :func:`_on_principal_branches`
    depends on one of its constants."""


def _principal_form(f: Expr, x: Symbol, assumptions: Assumptions
                    ) -> Optional[tuple[Expr, list[dict[Basic, Basic]]]]:
    """``f`` with its nodes of :func:`branch_nodes` written as new constants
    times (or plus, for a logarithm) their principal forms, the innermost
    first (``(a**(c*sqrt(x**2)))**v`` is ``k2*a**(c*v*k1*x)``), and the
    values of the constants, a map for each level of nesting; ``None``
    when ``f`` has no such node, a node has an exponent which varies with
    ``x`` (``exp(x)**x``), or the nodes are nested deeper than
    :data:`_NESTING`."""
    g = f
    backs: list[dict[Basic, Basic]] = []
    for _ in range(_NESTING):
        nodes = branch_nodes(g, x, assumptions)
        if not nodes:
            return (g, backs) if backs else None
        if any(node.exponent is not None and node.exponent.has(x) for node in nodes):
            return None
        inner = [node for node in nodes if not any(other.node != node.node and node.node.has(other.node)
                                                   for other in nodes)]
        forward: dict[Basic, Basic] = {}
        back: dict[Basic, Basic] = {}
        for node in inner:
            if node.exponent is None:
                constant = _fresh('c')
                forward[node.node] = node.principal + constant
                back[constant] = node.node - node.principal
            else:
                constant = _fresh('c', nonzero=True)
                forward[node.node] = constant * node.principal
                back[constant] = node.node / node.principal
        g = _replaced(g, forward)
        backs.append(back)
    return None


def _constants_out_of_conditions(F: Expr, constants: set[Basic]) -> Optional[Expr]:
    """``F`` with the nonzero ``constants`` of :func:`_principal_form` (of
    the powers) taken out of the products of the conditions ``Eq(p, 0)``
    and ``Ne(p, 0)`` of its ``Piecewise`` (the cases of the methods for the
    parameters: ``Ne(c*k*log(a), 0)`` is ``Ne(c*log(a), 0)``); ``None`` when a
    condition still depends on a constant (put back, it would depend on
    ``x``: ``Ne(c*sqrt(x**2)*log(a)/x, 0)``)."""
    if not F.has(Piecewise):
        return F
    nonzero = {c for c in constants if isinstance(c, Expr) and c.is_nonzero is True}

    def plain(relation: Basic) -> Basic:
        if not isinstance(relation, (Eq, Ne)):
            return relation
        if relation.rhs == S.Zero:
            side = relation.lhs
        elif relation.lhs == S.Zero:
            side = relation.rhs
        else:
            return relation
        factors = [factor for factor in Mul.make_args(side)
                   if not (factor in nonzero or isinstance(factor, Pow) and factor.base in nonzero)]
        reduced = mul(*factors)
        return eq(reduced, S.Zero) if isinstance(relation, Eq) else ne(reduced, S.Zero)

    def rebuilt(node: Basic) -> Basic:
        if not isinstance(node, Piecewise):
            return node
        pairs: list[tuple[Expr, Boolean]] = []
        for pair in node.args:
            if not isinstance(pair, ExprCondPair):
                return node
            condition = to_boolean(pair.cond.replace(lambda n: isinstance(n, (Eq, Ne)), plain))
            if condition.has(*constants):
                raise _ConstantInCondition
            pairs.append((pair.expr, condition))
        return piecewise(*pairs)

    try:
        return as_expr(F.replace(lambda n: isinstance(n, Piecewise), rebuilt))
    except _ConstantInCondition:
        return None


def _linear_parts(g: Expr, constants: set[Basic]) -> Optional[list[tuple[Optional[Basic], Expr]]]:
    """``g`` as ``Sum(c_i*h_i) + h_0``, each constant a factor of its terms
    and the ``h`` free of the constants, as the pairs ``(c_i, h_i)`` and
    ``(None, h_0)``; ``None`` when a term has two constants or one inside
    another factor (``(x + c)*x``, ``a**(c*x)``)."""
    groups: dict[Optional[Basic], list[Expr]] = {}
    for term in Add.make_args(g):
        found: Optional[Basic] = None
        rest: list[Expr] = []
        for factor in Mul.make_args(term):
            if factor in constants:
                if found is not None:
                    return None
                found = factor
            elif factor.has(*constants):
                return None
            else:
                rest.append(factor)
        groups.setdefault(found, []).append(mul(*rest))
    return [(c, add(*terms)) for c, terms in groups.items()]


def _integrated_parts(parts: list[tuple[Optional[Basic], Expr]], x: Symbol,
                      assumptions: Assumptions) -> Optional[tuple[Expr, str]]:
    """The antiderivative of :func:`_linear_parts` term by term, with the
    names of the methods; ``None`` when a part has none."""
    total: Expr = S.Zero
    names: list[str] = []
    for constant, h in parts:
        found = verified_antiderivative(h, x, assumptions)
        if found is None:
            return None
        total = total + (found[0] if constant is None else as_expr(constant) * found[0])
        if found[1] not in names:
            names.append(found[1])
    return total, ' and '.join(names)


def _li_of_logarithms(F: Expr) -> Expr:
    """``F`` with ``Ei(log(w))`` written ``li(w)``: the same function on
    the principal branches, for every complex ``w`` (a node put back into
    the antiderivative ``Ei(t)`` of its form gave ``Ei(log(x*exp(x)))``
    for ``(x + 1)*exp(x)/log(x*exp(x))``, whose antiderivative is
    ``li(x*exp(x))``)."""
    from sympy_extras.functions.special.error_functions import EiNode, li
    found = {e: li(e.args[0].args[0]) for e in F.atoms(EiNode)
             if isinstance(e.args[0], Log) and len(e.args[0].args) == 1}
    return F.xreplace(found) if found else F


def _on_principal_branches(f: Expr, x: Symbol, assumptions: Assumptions,
                           form: tuple[Expr, list[dict[Basic, Basic]]]) -> Optional[tuple[Expr, str]]:
    """An antiderivative of ``f`` with the nodes of :func:`branch_nodes`
    written as constants times their principal forms, with the name of
    the method which integrated that form: ``exp(u)**v`` is ``c*exp(u*v)``,
    ``c = exp(2*pi*I*m*v)`` constant on each region of the plane,
    integrated as a parameter and put back as ``exp(u)**v*exp(-u*v)``
    (``sqrt(x**3)`` is ``c*x**(3/2)``, ``c = sqrt(x**3)/x**(3/2)``), and
    ``log(exp(u))`` is ``u + c``, ``c = log(exp(u)) - u``. The
    antiderivative holds on every region, where the methods on ``f``
    itself, which take ``exp(u)**v`` for ``exp(u*v)``, find one which holds
    where ``m = 0`` only (on the real line for a real ``u``):
    ``exp(2*x**2)**(3/2)`` gives
    ``sqrt(3)*sqrt(pi)*exp(-3*x**2)*exp(2*x**2)**(3/2)*erfi(sqrt(3)*x)/6``.
    ``form`` is :func:`_principal_form` of ``f``; ``None`` when it has no
    antiderivative which checks, or one with a case which depends on a
    constant (other than as a factor of a product, see
    :func:`_constants_out_of_conditions`). A form linear in the constants
    is integrated term by term, without them (:func:`_linear_parts`): a
    constant more changed the samples of the numerical checks of the
    methods, and the antiderivative ``z*hyper((1/r,), (1 + 1/r,),
    c*v*z**r)`` of ``exp(c*v*z**r)`` was refused for ``k*exp(c*v*z**r)``
    (a sample at ``r = -1/4``, where it is not defined)."""
    g, backs = form
    constants: set[Basic] = {c for back in backs for c in back}
    parts = _linear_parts(g, constants)
    found = _integrated_parts(parts, x, assumptions) if parts is not None else None
    if found is None and (parts is None or len(parts) > 1):
        # (the parts together: their antiderivatives may need each other)
        found = verified_antiderivative(g, x, assumptions)
    if found is None:
        return None
    F = _constants_out_of_conditions(found[0], constants)
    if F is None:
        return None
    for back in reversed(backs):
        F = _replaced(F, back)
    F = _li_of_logarithms(F)
    if F.has(Piecewise):
        # (the quotients inside the cases: a Piecewise times a factor got
        # its special values in another form than a Piecewise)
        F = piecewise_fold(F)
    # F' is f by construction: the antiderivative of the form holds for
    # every value of the constants (it was checked with them as
    # parameters), and the quotient of a node by its principal form (the
    # difference, for a logarithm) is constant on each region; the check
    # left is that of the regions where a node is not its principal form
    # (the whole check of is_antiderivative took a minute more on the
    # long logarithmic forms of sqrt((a + b*x + c*x**2)**3)/x**2)
    if _differs_on_other_branches(_almost_everywhere(F.diff(x)) - f, f, x, assumptions):
        return None
    return (F, found[1])


@evaluating
def indefinite_integral(f: ExprLike, x: Symbol, assumptions: Assumptions = None,
                        special_values: bool = True) -> Expr:
    """``Integral(f, x)`` by the methods of the module documentation, each
    result checked before it is returned; the unevaluated
    :class:`~.integral.Integral` when none gives an antiderivative which
    checks.

    The antiderivative may jump at points where the integrand is
    continuous (``tan(x/2)`` at its poles): it is one on each interval
    between them, and the definite integral cuts its range there. In an
    integrand with ``exp(u)**v``, ``sqrt(P**3)``, ``log(exp(u))`` (the
    nodes of :func:`branch_nodes`, whose principal value is not
    ``exp(u*v)``, ``P**(3/2)``, ``u`` everywhere), each node is written as a
    constant times its principal form, the integrand integrated so and the
    constant put back as the quotient of the node by its principal form
    (or their difference, for a logarithm), locally constant: the
    antiderivative of ``exp(2*x**2)**(3/2)`` is
    ``sqrt(3)*sqrt(pi)*exp(-3*x**2)*exp(2*x**2)**(3/2)*erfi(sqrt(3)*x)/6``,
    and ``sqrt(3)*sqrt(pi)*erfi(sqrt(3)*x)/6`` for a real ``x`` or under
    ``x > 0``. A node whose exponent varies with ``x`` leaves the integral
    unevaluated (``x*exp(x)**x``: its ``exp(x**2)/2`` holds for a real
    ``x``), and every antiderivative is checked where a node is not its
    principal form (:func:`is_antiderivative`). The functions ``bessely``
    and ``besselk`` of integer order have antiderivatives in Struve
    functions, right on the whole cut plane (``besselj`` and ``besseli``
    keep the hypergeometric forms of the Meijer route; the Hankel functions
    are not integrated). A series with an order term
    in ``x`` is integrated term by term: ``O(x**n)`` at 0 gives
    ``O(x**(n + 1))`` for ``n > -1``, ``O(x**n, (x, oo))`` gives
    ``O(x**(n + 1), (x, oo))`` for ``n < -1``, and the integral of any other
    order term is left unevaluated (:func:`order_integral`). See
    ``docs/conventions.md``.

    Parameters
    ==========

    f : Expr
    x : Symbol
    assumptions : Boolean or list of Booleans, optional
        Assumptions on the parameters: the typed methods which decide
        signs take them (the exponential and radical tables), and the
        numerical part of the check samples its points under them.
    special_values : bool
        Whether the isolated values of the parameters at which the
        antiderivative found is undefined get cases of their own, the
        integrand integrated again at each
        (:mod:`sympy_extras._special_values`), in the form of SymPy's
        ``integrate``: ``exp(k*x)`` gives ``Piecewise((exp(k*x)/k, Ne(k,
        0)), (x, True))``; a value with several cases lists them first,
        each under its equations. A point where the integrand is not
        defined (``a**(b*x)`` at ``a = 0``), or whose antiderivative is
        not found, gets no case. A parameter not known to be real gets,
        with ``settings.complex_special_values``, cases at the exact
        complex roots of the linear and quadratic factors too:
        ``exp((a**2 + 1)*x)`` has the antiderivative ``x`` at ``a = I``
        and ``a = -I`` (docs/conventions.md, *Complex isolated values of
        the parameters*).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import log, tan, exp
    >>> from sympy_extras.integrals.indefinite import indefinite_integral
    >>> x, k = symbols('x k')
    >>> indefinite_integral(1/(x*(log(x)**2 + 1)), x)
    atan(log(x))
    >>> indefinite_integral(tan(x)**3, x)
    log(cos(x)) + tan(x)**2/2
    >>> indefinite_integral(x*exp(k*x), x)
    Piecewise((x*exp(k*x)/k - exp(k*x)/k**2, Ne(k, 0)), (x**2/2, True))
    """
    return _indefinite(to_expr(f), x, assumptions, special_values, True)


def closed_antiderivative(f: ExprLike, x: Symbol, cases: bool = False, closed: bool = False,
                          seconds: Optional[float] = None) -> Optional[Expr]:
    """An antiderivative of ``f`` by :func:`indefinite_integral` within
    ``seconds`` (the time limit of the settings when ``None``), with the
    cases of the special values of the parameters when ``cases`` (the
    generic antiderivative alone otherwise, as SymPy's ``integrate(f, x,
    conds='none')``); ``None`` when no antiderivative checks or the time
    is up, and with ``closed`` also when it has a ``Piecewise`` or a polar
    number. The quadratures of the native ODE solvers.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.indefinite import closed_antiderivative
    >>> x, k = symbols('x k')
    >>> closed_antiderivative(exp(k*x), x), closed_antiderivative(exp(k*x), x, cases=True)
    (exp(k*x)/k, Piecewise((exp(k*x)/k, Ne(k, 0)), (x, True)))
    >>> closed_antiderivative(exp(k*x), x, cases=True, closed=True) is None
    True
    """
    f_ = to_expr(f)
    limit = settings.timeout if seconds is None else seconds
    found = attempt(lambda: _indefinite(f_, x, None, cases, True), limit, native=True)
    if found is None or is_unevaluated(found):
        return None
    if closed and found.has(Piecewise, ExpPolar):
        return None
    return found


def _indefinite(f: Expr, x: Symbol, assumptions: Assumptions, special_values: bool, sympy_style: bool) -> Expr:
    """:func:`indefinite_integral`; the cases of the special values in
    SymPy's form with ``sympy_style``, and each under its equations
    otherwise (inside the case of another value, where the cases are
    flattened into the outer ``Piecewise``)."""
    termwise = _term_by_term(f, x, assumptions)
    if termwise is not None:
        return termwise
    with_order = _with_order_term(f, x, assumptions, special_values, sympy_style)
    if with_order is not None:
        return with_order
    found = verified_antiderivative(f, x, assumptions)
    if found is None:
        # the elementary part which the Risch algorithm splits off a
        # nonelementary integral, and the rest by the methods or left
        # unevaluated (integration round 32, task RX)
        split = _risch_partial(f, x, assumptions)
        if split is None:
            return Integral(f, x)
        if is_unevaluated(split):
            return split
        found = (split, 'risch partial')
    if not special_values:
        return found[0]
    parameters = sorted((s for s in f.free_symbols if s != x), key=lambda s: s.name)

    def at_point(point: Point, at: Assumptions) -> Optional[Expr]:
        return _indefinite(replaced_at_point(f, point), x, at, True, False)

    def defined(point: Point) -> bool:
        return defined_problem(replaced_at_point(f, point), [x])

    # (a point whose antiderivative is not found gets no case: an
    # unevaluated Integral in a case made the whole answer unevaluated,
    # the integral of a**(b*z)/z at a = 0 among them)
    value = with_special_values(found[0], parameters, assumptions, at_point, defined, sympy_style=sympy_style,
                                keep_unevaluated=False, algebraic_points=True,
                                degenerate=lambda e: (_vanishing_radical_norms(e, x)
                                                      + _vanishing_leading_coefficients(e, x)))
    # (and at the zeros of functions of the parameters: sin(a) = -1)
    return with_kernel_values(value, [f], parameters, assumptions,
                              lambda at, statements: _indefinite(at[0], x, statements, True, False),
                              lambda at: defined_problem(at[0], [x]), sympy_style=sympy_style, keep_unevaluated=False)


def _risch_partial(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """When no method integrates ``f``: ``g + G`` with ``(g, h)`` the split
    of :func:`~.risch.risch.risch_integrate_partial` (``f == D(g) + h``,
    ``h`` proved to have no elementary integral) and ``G`` the
    antiderivative of ``h`` by the methods (special functions), checked
    against ``f``; otherwise ``g`` plus the antiderivatives of the terms of
    ``h`` which the methods find (four terms at most) and the unevaluated
    ``Integral`` of the others; ``None`` when the Risch algorithm splits
    nothing off."""
    from .risch.risch import risch_integrate_partial
    split = attempt(lambda: risch_integrate_partial(f, x), _budget(), native=True)
    if split is None:
        return None
    g, h = split
    rest = verified_antiderivative(h, x, assumptions)
    if rest is not None:
        total = add(g, rest[0])
        if is_antiderivative(total, f, x, assumptions) is True:
            return total
    # the terms of h which the methods integrate (exp(x**2) in erfi), the
    # others unevaluated
    terms = Add.make_args(h)
    found: list[Expr] = []
    left: list[Expr] = []
    for term in terms if 1 < len(terms) <= 4 else ():
        antiderivative = verified_antiderivative(as_expr(term), x, assumptions)
        if antiderivative is None:
            left.append(as_expr(term))
        else:
            found.append(antiderivative[0])
    if not found:
        return add(g, Integral(h, x))
    if not left:
        total = add(g, *found)
        return total if is_antiderivative(total, f, x, assumptions) is True else add(g, Integral(h, x))
    return add(g, *found, Integral(add(*left), x))


def _vanishing_leading_coefficients(e: Expr, x: Symbol) -> list[Expr]:
    """The leading coefficients with parameters of the polynomials of the
    ``RootSum`` in ``e``: at a zero the degree drops, roots (residues) go
    to infinity and the sum over the remaining ones is no longer an
    antiderivative, though it is defined (the bug: the antiderivative of
    ``1/(x**3 + a)``, ``RootSum(27*_t**3*a**2 - 1, Lambda(_t,
    _t*log(3*_t*a + x)))``, had no case at ``a = 0``, where the sum over
    the roots of ``-1`` is ``0``)."""
    from sympy_extras.polys.rootoftools import RootSum
    leading: list[Expr] = []
    for node in e.atoms(RootSum):
        if not isinstance(node, RootSum):
            continue
        coefficients = node.coefficients
        if not coefficients:
            continue
        lc = coefficients[0]
        if lc.has(x) or not lc.free_symbols or lc in leading:
            continue
        leading.append(lc)
    return leading


def _vanishing_radical_norms(e: Expr, x: Symbol) -> list[Expr]:
    """The norms ``u**2 - v**2*R`` free of ``x`` of the bases of negative
    powers and the arguments of logarithms ``u + v*sqrt(R)`` in ``e``
    (``u``, ``v``, ``R`` with ``x``): at a zero of the norm in the
    parameters the base vanishes on a whole interval of ``x`` (``x +
    sqrt(x**2 + a)`` for ``x < 0`` at ``a = 0``), where ``e`` is no longer
    an antiderivative though it may still be defined (the bug: the
    antiderivative of ``sqrt(x**2 + a)``, ``(x + sqrt(a + x**2))**2/8 -
    a**2/(8*(x + sqrt(a + x**2))**2) + ...``, was ``(x + Abs(x))**2/8``
    at ``a = 0``, constant for ``x < 0``)."""
    norms: list[Expr] = []
    bases: list[Expr] = []
    for node in e.atoms(Pow, Log):
        if isinstance(node, Pow) and node.exp.is_negative:
            bases.append(node.base)
        elif isinstance(node, Log):
            bases.append(as_expr(node.args[0]))
    for base in bases:
        radicals = {node for node in base.atoms(Pow) if isinstance(node, Pow) and node.exp == S.Half
                    and node.base.has(x)}
        if len(radicals) != 1 or not base.has(x):
            continue
        radical = radicals.pop()
        if not isinstance(radical, Pow):
            continue
        t = Dummy('t')
        rule: dict[Basic, Basic] = {radical: t}
        reduced = _modulo_square(expand(base.xreplace(rule)), t, radical.base)
        if reduced is None:
            continue
        u, v = reduced
        if v == 0:
            continue
        norm = expand(u**2 - v**2 * radical.base)
        if norm.has(x):
            # a norm (x + 1)**2*(a**2 - 4) (or (2 - a)/x) vanishes
            # identically where the content in x of its numerator does (the
            # bug: the antiderivative of the derivative of 3*log(x + 1 +
            # sqrt(x**2 + a*x + 1)) - sqrt(x**2 + a*x + 1)/(x + 1) has the
            # denominator 2*x**2 + (a + 2)*x + a + 2*(x + 1)*sqrt(x**2 + a*x +
            # 1), which vanishes for x < 1 at a = -2 and for x < -1 at a = 2,
            # and had no case there)
            norm = _content_in(fraction(cancel(norm))[0], x)
        if not norm.has(x) and norm.free_symbols and norm not in norms:
            norms.append(norm)
        # the base of an Euler substitution, -1 + (sqrt(a*x**2 + 1) - 1)/x,
        # is constant where the radicand loses its degree in x (the bug: the
        # antiderivative of 2/((x + 1)*sqrt(a*x**2 + 1)) had no case at a =
        # 0, where it is a constant, log(0))
        if radical.base.is_polynomial(x):
            try:
                leading = Poly(radical.base, x).LC()
            except BasePolynomialError:
                continue
            if leading.free_symbols and leading not in norms:
                norms.append(leading)
    return norms


def _modulo_square(e: Expr, t: Dummy, R: Expr) -> Optional[tuple[Expr, Expr]]:
    """``(u, v)`` with ``e == u + v*t`` modulo ``t**2 == R``, ``e`` a
    polynomial in ``t``; ``None`` when it is not one."""
    u: Expr = S.Zero
    v: Expr = S.Zero
    for term in Add.make_args(expand(e)):
        coefficient, power_of_t = term.as_independent(t, as_Add=False)
        if power_of_t == S.One:
            power = 0
        elif power_of_t == t:
            power = 1
        elif isinstance(power_of_t, Pow) and power_of_t.base == t and isinstance(power_of_t.exp, Integer) \
                and power_of_t.exp.p > 0:
            power = power_of_t.exp.p
        else:
            return None
        if power % 2 == 0:
            u = u + coefficient * R**(power // 2)
        else:
            v = v + coefficient * R**(power // 2)
    return expand(u), cancel(expand(v))


def _content_in(e: Expr, x: Symbol) -> Expr:
    """The gcd of the coefficients of the polynomial ``e`` in ``x``; ``e``
    itself when it is not a polynomial in ``x``."""
    if not e.is_polynomial(x):
        return e
    try:
        coefficients: list[Expr] = Poly(e, x).all_coeffs()
        content = coefficients[0]
        for coefficient in coefficients[1:]:
            content = gcd(content, coefficient)
    except BasePolynomialError:
        return e
    return content
