"""Limits and series expansions under statement assumptions.

The core's :func:`~sympy_extras.core.limits.limit` and
:meth:`~sympy_extras.core.expr.Expr.series` know the properties of a
parameter only through the assumptions of its
:class:`~sympy_extras.core.symbol.Symbol` (``Symbol('a', positive=True)``),
and ``limit(exp(a*x), x, oo)`` with a plain ``a`` raises
``NotImplementedError: Result depends on the sign of sign(a)``. Here the
parameters carry the statement assumptions (``a > 0``, ``a < 0``,
``element(a, Integers)``, ...) into the core through dummies with the
matching assumptions, and when the result still depends on the sign of
some expression the limit is computed in each case (positive, zero,
negative) compatible with the assumptions and returned as a
``Piecewise``, the counterpart of Mathematica's ``GenerateConditions``.

The module works on the objects of the core and imports no SymPy:
:mod:`sympy_extras.assumptions.limits_sympy` is its face on SymPy objects.
The limits of sequences are those of the port of SymPy's ``limit_seq``
(:func:`sympy_extras.series.limitseq.limit_seq`, the Stolz--Cesaro
theorem and the dominant terms).
The reliable numerical values of
:func:`sympy_extras._numeric.reliable_value`, with which an infinite limit
of a function taking complex values on the approach is recognised as
``zoo``, are native.
"""
from __future__ import annotations

import itertools
import re
from typing import AbstractSet, Callable, Optional

from sympy_extras.core.parameters import evaluating
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic
from sympy_extras.core.coreerrors import PoleError
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import Application
from sympy_extras.core.limits import Limit, limit as _limit
from sympy_extras.core.logic import And, Boolean, BooleanLike, BooleanTrue, and_, not_, or_, to_boolean, true
from sympy_extras.core.mod import Mod
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer, NegativeInfinity, Infinity, Rational, nan, oo, zoo
from sympy_extras.core.parsing import ParseUnsupported, parse
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import Eq, Gt, Lt, Relational, eq
from sympy_extras.core.symbol import BoundedDummy, Dummy, Symbol
from sympy_extras.functions.elementary.complexes import Sign
from sympy_extras.functions.elementary.exponential import Log, exp, log
from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
from sympy_extras.functions.special.zeta_functions import Zeta
from sympy_extras.sets.sets import Reals, Set
from sympy_extras._timeout import attempt
from sympy_extras.settings import settings

from .ask import Assumptions, _evaluate, _facts
from .facts import Facts, normalize
from .refine import _Refiner
from .sat import satisfiable

__all__ = ['limit', 'limit_seq', 'series', 'Engine']

#: computes a limit of an expression in a variable (raising
#: ``NotImplementedError`` or returning an unevaluated ``Limit`` when it
#: cannot)
Engine = Callable[[Expr, Symbol], Expr]

#: the depth of the case distinctions
_MAX_DEPTH = 3


def _parameters(expr: Expr, x: Symbol) -> list[Symbol]:
    """The free symbols other than the variable, sorted by name."""
    return sorted((s for s in expr.free_symbols if s != x), key=lambda s: s.name)


def _replaced(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    """``e`` with the keys of ``rule`` replaced, evaluated (SymPy's
    ``xreplace``)."""
    return as_expr(e._xreplace_evaluated(rule))


def _holds(statement: BooleanLike, facts: Facts) -> bool:
    """Whether a statement follows from the facts."""
    return _evaluate(normalize(statement), facts) is True


def _abstract(expr: Expr, facts: Facts, x: Symbol) -> tuple[Expr, dict[Basic, Basic]]:
    """The parameters replaced by dummies carrying their assumptions."""
    refiner = _Refiner(facts)
    forward: dict[Basic, Basic] = {}
    back: dict[Basic, Basic] = {}
    # the values of functions of the parameters whose sign the facts state (zeta(a) > 0, a case of a split
    # on the sign of zeta(a)): a dummy of that sign, which no dummy for the parameter gives
    # (limit(exp(x*zeta(a)), x, oo) under a < 0 kept the unevaluated limit in the two sign cases)
    signed: dict[Basic, Basic] = {}
    for conjunct in facts.conjuncts:
        if not isinstance(conjunct, (Gt, Lt)):
            continue
        for side, other, positive in ((conjunct.lhs, conjunct.rhs, isinstance(conjunct, Gt)),
                                      (conjunct.rhs, conjunct.lhs, isinstance(conjunct, Lt))):
            if other == 0 and isinstance(side, Application) and side.free_symbols and x not in side.free_symbols \
                    and side not in signed and expr.has(side):
                of_sign = Dummy('v', positive=True) if positive else Dummy('v', negative=True)
                signed[side] = of_sign
                back[of_sign] = side
    if signed:
        expr = as_expr(expr.xreplace(signed))
    for parameter in _parameters(expr, x):
        if _holds(eq(parameter, 0), facts):
            # a parameter known to vanish is replaced by zero
            forward[parameter] = Integer(0)
            continue
        value = _known_value(parameter, facts)
        if value is not None:
            # a parameter known to equal a constant is replaced by it
            forward[parameter] = value
            continue
        zero = _trivial_zero(parameter, facts)
        if zero is not None:
            # a parameter at the trivial zeros of zeta of one class modulo 4
            forward[parameter] = zero[0]
            back[zero[1]] = zero[2]
            continue
        if _is_base(parameter, expr, x):
            # a parameter compared with 1 in the base of a power: p = exp(q)
            # with q of known sign carries the comparison into the core
            if _holds(parameter > 1, facts):
                q = Dummy('q', positive=True)
                forward[parameter] = exp(q)
                back[q] = log(parameter)
                continue
            if _holds(and_(parameter > 0, parameter < 1), facts):
                q = Dummy('q', positive=True)
                forward[parameter] = exp(-q)
                back[q] = -log(parameter)
                continue
        dummy = refiner.dummy_for(parameter)
        if dummy is not None:
            forward[parameter] = dummy
            back[dummy] = parameter
    return _replaced(expr, forward), back


def _trivial_zero(parameter: Symbol, facts: Facts) -> Optional[tuple[Expr, Dummy, Expr]]:
    """When the facts say ``u < 0`` and ``Eq(Mod(u, 4), r)`` with ``r =
    0`` or ``2`` for ``u = k*parameter + m`` (the cases of
    :func:`_zeta_cases`: ``u`` is a negative even integer, a trivial zero
    of zeta): the parameter written with an integer dummy ``j``, ``u =
    -4*j`` with ``j > 0`` or ``u = -4*j - 2`` with ``j >= 0``, the dummy
    and its value in the parameter."""
    for conjunct in facts.conjuncts:
        if not isinstance(conjunct, Eq):
            continue
        for side, other in ((conjunct.lhs, conjunct.rhs), (conjunct.rhs, conjunct.lhs)):
            if not isinstance(side, Mod) or side.args[1] != Integer(4) or other not in (Integer(0), Integer(2)):
                continue
            u = as_expr(side.args[0])
            form = _linear(u, parameter)
            if form is None or not _holds(u < 0, facts):
                continue
            slope, shift = form
            j: Dummy
            if other == Integer(0):
                j = Dummy('j', integer=True, positive=True)
                return (-4*j - shift)/slope, j, -u/4
            j = Dummy('j', integer=True, nonnegative=True)
            return (-4*j - 2 - shift)/slope, j, -(u + 2)/4
    return None


#: the trivial zeros of zeta in a range are cases of their own up to this number
_MAX_ZEROS = 8


def _zeta_cases(e: Expr, facts: Facts) -> Optional[tuple[Boolean, ...]]:
    """The sign cases of ``zeta(u)`` for ``u = k*p + m`` with a real
    parameter ``p``: on the real line the zeros are the trivial ones, the
    negative even integers (and ``zeta < 0`` on ``(-2, 1)``), so the case
    ``Eq(zeta(u), 0)``, from which nothing can be computed, is

    - each zero ``Eq(p, value)`` when the facts keep ``u`` above a
      number and at most ``_MAX_ZEROS`` of them are in the range (none
      for ``u > -2``),
    - the two classes ``Eq(Mod(u, 4), 0)`` and ``Eq(Mod(u, 4), 2)`` of
      the negative ``u`` otherwise (with ``u < 0`` when the facts do not
      say so): the next term of an expansion has the sign of ``zeta(u +
      1)``, which depends on the class.

    ``None`` for another expression."""
    if not isinstance(e, Zeta) or len(e.args) != 1:
        return None
    u = e.args[0]
    symbols = sorted(u.free_symbols, key=lambda s: s.name)
    if len(symbols) != 1 or symbols[0] not in facts.real:
        return None
    parameter = symbols[0]
    form = _linear(u, parameter)
    if form is None:
        return None
    slope, shift = form
    low, high = _strict_bounds(parameter, facts)
    if slope < 0:
        low, high = high, low
    below = slope*low + shift if low is not None else None
    above = slope*high + shift if high is not None else None
    zeros: list[Boolean] = []
    if below is not None:
        z = -2
        while z > below and len(zeros) <= _MAX_ZEROS:
            if above is None or z < above:
                zeros.append(eq(parameter, (Integer(z) - shift)/slope))
            z -= 2
    if below is None or len(zeros) > _MAX_ZEROS:
        zeros = [eq(Mod(u, Integer(4)), 0), eq(Mod(u, Integer(4)), 2)]
        if not _holds(u < 0, facts):
            zeros = [and_(zero, u < 0) for zero in zeros]
    return (e > 0, *zeros, e < 0)


def _linear(e: Expr, parameter: Symbol) -> Optional[tuple[Rational, Rational]]:
    """``(k, m)`` when ``e = k*parameter + m`` with rational numbers
    ``k != 0`` and ``m``."""
    if e.free_symbols != {parameter}:
        return None
    slope = e.diff(parameter)
    shift = _replaced(e, {parameter: Integer(0)})
    if not isinstance(slope, Rational) or slope == 0 or not isinstance(shift, Rational) \
            or (e - slope*parameter - shift).expand() != 0:
        return None
    return slope, shift


def _strict_bounds(parameter: Symbol, facts: Facts) -> tuple[Optional[Rational], Optional[Rational]]:
    """The largest rational ``lo`` and the smallest rational ``hi`` with
    ``lo < parameter`` and ``parameter < hi`` among the conjuncts of the
    facts which are strict linear inequalities in the parameter alone
    (``None`` for a side without one)."""
    low: Optional[Rational] = None
    high: Optional[Rational] = None
    for conjunct in facts.conjuncts:
        if not isinstance(conjunct, (Gt, Lt)):
            continue
        form = _linear(conjunct.lhs - conjunct.rhs, parameter)
        if form is None:
            continue
        slope, shift = form
        bound = -shift/slope
        if not isinstance(bound, Rational):
            continue
        if (slope > 0) == isinstance(conjunct, Gt):
            low = bound if low is None or bound > low else low
        else:
            high = bound if high is None or bound < high else high
    return low, high


def _pinned(expr: Expr, facts: Facts, x: Symbol, dependency: Expr) -> Optional[tuple[Expr, dict[Basic, Basic]]]:
    """The abstraction of :func:`_abstract` when the facts decide the sign
    of ``dependency = k*p + m`` (one parameter ``p``, numbers ``k`` and
    ``m``) which the engine asked for: a dummy knows the sign of ``p``, and
    not that of ``p - 1``. The parameter is written ``p = c + q`` or ``p =
    c - q`` with a positive dummy ``q``, so that the comparison reaches
    the core (the value ``-m/k`` for the sign 0); ``c`` is the zero
    ``-m/k`` of the dependency, or a bound of the facts on the same side
    which says more (``a > 2`` when the sign of ``a - 1`` was asked).

    A parameter which the facts confine between two numbers (``0 < a <
    1``) cannot be written with one positive dummy: ``a = 1 - q`` forgets
    ``a > 0``, the engine asks for the sign of ``q - 1`` and the limit
    stayed unevaluated. It is replaced by a
    :class:`~sympy_extras.core.symbol.BoundedDummy` of its interval,
    whose comparisons with every rational number the core decides.

    A dependency on several parameters, linear in one of them, is
    written in the same way, ``a = b + 1 + q`` for ``a - b - 1 > 0``.

    ``None`` when the sign is not decided or the dependency is not of
    this form."""
    against = _logarithm_bound(dependency)
    if against is not None and _holds(against[0] > 0, facts):
        # (log(a) > 0 is a > 1)
        dependency = against[0] - against[1] if against[2] else against[1] - against[0]
    symbols = sorted(dependency.free_symbols, key=lambda s: s.name)
    if not symbols or x in symbols:
        return None
    if len(symbols) > 1:
        return _pinned_to_others(expr, facts, x, dependency, symbols)
    parameter = symbols[0]
    form = _linear(dependency, parameter)
    if form is None:
        return None
    slope, shift = form
    sign = _decide_sign(dependency, facts)
    if sign is None:
        return None
    zero = -shift/slope
    if sign == 0:
        abstracted, back = _abstract(_replaced(expr, {parameter: zero}), facts, x)
        return abstracted, back
    low, high = _strict_bounds(parameter, facts)
    if isinstance(zero, Rational):
        if (sign == 1) == (slope > 0):
            low = zero if low is None or zero > low else low
        else:
            high = zero if high is None or zero < high else high
    q: Symbol
    if low is not None and high is not None:
        if not low < high:
            return None
        q = BoundedDummy('q', low.as_fraction(), high.as_fraction())
        rest, back = _abstract(_replaced(expr, {parameter: q}), facts, x)
        value: Expr = parameter
    elif low is not None or high is not None:
        q = Dummy('q', positive=True)
        written = low + q if low is not None else (high - q if high is not None else q)
        rest, back = _abstract(_replaced(expr, {parameter: written}), facts, x)
        value = parameter - low if low is not None else (high - parameter if high is not None else parameter)
    else:
        return None
    if parameter in rest.free_symbols:
        return None
    back[q] = value
    return rest, back


def _pinned_to_others(expr: Expr, facts: Facts, x: Symbol, dependency: Expr,
                      symbols: list[Symbol]) -> Optional[tuple[Expr, dict[Basic, Basic]]]:
    """:func:`_pinned` for a dependency on several parameters (the limit
    of ``gamma(x + a)/gamma(x + b) - x**(a - b)`` asks for the sign of
    ``a - b - 1``, and stayed unevaluated)."""
    sign = _decide_sign(dependency, facts)
    if sign is None:
        return None
    for parameter in symbols:
        slope = dependency.diff(parameter)
        if not isinstance(slope, Rational) or slope == 0:
            continue
        zero = (parameter - dependency/slope).expand()
        if parameter in zero.free_symbols:
            continue
        if sign == 0:
            return _abstract(_replaced(expr, {parameter: zero}), facts, x)
        above = (sign == 1) == (slope > 0)
        q = Dummy('q', positive=True)
        written = zero + q if above else zero - q
        rest, back = _abstract(_replaced(expr, {parameter: written}), facts, x)
        if parameter in rest.free_symbols:
            return None
        back[q] = parameter - zero if above else zero - parameter
        return rest, back
    return None


def _pinned_together(expr: Expr, facts: Facts, x: Symbol,
                     dependencies: list[Expr]) -> Optional[tuple[Expr, dict[Basic, Basic]]]:
    """:func:`_pinned` for several dependencies at once, linear in the
    parameters: each one which the previous substitutions do not decide
    gives one of its symbols, ``a = 1 - q`` for ``a < 1`` and then ``b =
    -q - r`` for ``a - b > 1``, with the positive dummies ``q = 1 - a`` and
    ``r = a - b - 1``. (With the last one alone, ``a = b + 1 + r``, the
    sign of ``a - 1`` was not known any more, and the limit of ``gamma(x +
    a)/gamma(x) - x**a - x**b`` stayed unevaluated under ``a - b > 1``.)
    ``None`` when a sign is not decided or no symbol can be written so."""
    back: dict[Basic, Basic] = {}
    rules: list[dict[Basic, Basic]] = []

    def written(e: Expr) -> Expr:
        for rule in rules:
            e = _replaced(e, rule)
        return e

    for number, dependency in enumerate(dependencies):
        sign = _decide_sign(dependency, facts)
        if sign is None:
            return None
        current = written(dependency).expand()
        if (sign == 1 and current.is_positive is True) or (sign == -1 and current.is_negative is True) \
                or (sign == 0 and current == 0):
            continue
        if x in current.free_symbols:
            return None
        q = Dummy('q%d' % number, positive=True)
        # (the parameters first: a dummy is to stay positive)
        for symbol in sorted(current.free_symbols, key=lambda s: (s in back, s.name)):
            slope = current.diff(symbol)
            if not isinstance(slope, Rational) or slope == 0:
                continue
            value = (symbol - current/slope).expand()
            above = (sign == 1) == (slope > 0)
            if sign != 0:
                value = value + q if above else value - q
            if symbol in value.free_symbols or symbol in back and value.is_positive is not True:
                continue
            rules.append({symbol: value})
            if sign != 0:
                back[q] = (dependency/slope if above else -dependency/slope).expand()
            break
        else:
            return None
    rest, others = _abstract(written(expr), facts, x)
    return rest, {**others, **back}


def _on_the_equations(expr: Expr, x: Symbol, facts: Facts) -> Expr:
    """``expr`` with a parameter written with the others where the facts
    (the case "the sign of ``a + b - 1`` is 0" of a split) have an
    equation between several parameters, linear in it."""
    for conjunct in facts.conjuncts:
        if not isinstance(conjunct, Eq):
            continue
        difference = (conjunct.lhs - conjunct.rhs).expand()
        symbols = sorted(difference.free_symbols, key=lambda s: s.name)
        if len(symbols) < 2 or x in symbols or not set(symbols) <= expr.free_symbols:
            continue
        for parameter in symbols:
            slope = difference.diff(parameter)
            if isinstance(slope, Rational) and slope != 0:
                expr = _replaced(expr, {parameter: (parameter - difference/slope).expand()})
                break
    return expr


def _pinned_value(engine: Engine, expr: Expr, x: Symbol, facts: Facts,
                  dependency: Expr) -> tuple[Optional[tuple[Expr, dict[Basic, Basic]]], Optional[Expr]]:
    """The value of the engine on the abstraction of :func:`_pinned` with
    the substitution which undoes it, and the dependency. Without a value
    (``None``) the dependency is the one whose sign cases are to be made:
    the given one when the facts do not decide it, or the next one the
    engine asked for with the first decided (the sign of ``a - 1/2`` after
    that of ``a - 1``, at most four times); ``None`` for it when the
    engine fails otherwise. When the engine asks again for a sign which an
    earlier substitution said, all of them are written together
    (:func:`_pinned_together`)."""
    asked = [dependency]
    together = False
    for _ in range(5):
        pinned = _pinned_together(expr, facts, x, asked) if together else _pinned(expr, facts, x, asked[-1])
        if pinned is None:
            return None, None if together and _decide_sign(asked[-1], facts) is not None else asked[-1]
        abstracted, back = pinned
        try:
            return (engine(abstracted, x), back), asked[-1]
        except NotImplementedError as error:
            following = _dependency(str(error), back, facts)
            if following is None or together and following in asked:
                return None, None
            if following in asked:
                together = True
            else:
                asked.append(following)
        except (ValueError, TypeError, PoleError):
            return None, None
    return None, None


def _is_base(parameter: Symbol, expr: Expr, x: Symbol) -> bool:
    """Whether the parameter is the base of a power whose exponent
    contains the variable."""
    return any(isinstance(power, Pow) and power.base == parameter and power.exp.has(x)
               for power in expr.atoms(Pow))


def _known_value(parameter: Symbol, facts: Facts) -> Optional[Expr]:
    """The constant a parameter is assumed to equal, if any."""
    for conjunct in facts.conjuncts:
        if isinstance(conjunct, Eq):
            lhs, rhs = conjunct.lhs, conjunct.rhs
            if lhs == parameter and not rhs.free_symbols:
                return rhs
            if rhs == parameter and not lhs.free_symbols:
                return lhs
            # k*p + m = 0 (the case "the sign of p - 1 is 0" of a split)
            difference = lhs - rhs
            if difference.free_symbols == {parameter}:
                slope = difference.diff(parameter)
                shift = _replaced(difference, {parameter: Integer(0)})
                if isinstance(slope, Rational) and slope != 0 and isinstance(shift, Rational) \
                        and (difference - slope*parameter - shift).expand() == 0:
                    return -shift/slope
    return None


def _sign_dependency(message: str, back: dict[Basic, Basic]) -> Optional[Expr]:
    """The expression whose sign the engine needs, from its error message
    (the dummies are found by their names, as SymPy's ``parse_expr`` with
    a ``local_dict`` did)."""
    found = re.search(r"sign of (.*)$", message)
    if not found:
        return None
    text = found.group(1).strip()
    try:
        e = parse(text)
    except (ParseUnsupported, ValueError, TypeError, SyntaxError, NameError):
        return None
    names: dict[Basic, Basic] = {Symbol(str(d)): d for d in back if isinstance(d, Symbol)}
    e = _replaced(e, names)
    # (the sign of -sign(t), which Gruntz's algorithm asks for at -oo, is that of t: it was split on -sign(t),
    # and the limit of exp(t*x) at -oo stayed)
    coefficient, rest = e.as_coeff_Mul()
    if isinstance(rest, Sign) and coefficient.is_extended_real is True and coefficient != 0:
        e = rest
    if isinstance(e, Sign):
        e = e.args[0]
    return _replaced(e, back)


def _dependency(message: str, back: dict[Basic, Basic], facts: Facts) -> Optional[Expr]:
    """:func:`_sign_dependency`, reduced: a quotient whose denominator
    has a sign which the facts decide is replaced by its numerator with
    that sign. The engine asks for the sign of ``-1 + 1/q`` when ``a = 1
    - q`` was written for ``a < 1``: that is ``-1 + 1/(1 - a)``, whose
    cases ``a*(1 - a) > 0`` gave facts in which the bounds of ``a`` were
    not read, and it is the sign of ``a``.

    A quotient whose denominator has no sign the facts decide is replaced
    by the product of its numerator and denominator, of the same sign
    where it is defined (the sign of ``1/(a - 1)``, which the limit of
    ``exp(x/(a - 1))`` at ``oo`` asks for, is that of ``a - 1``); and a
    product, once the factors of a known sign are set apart, by its first
    factor whose sign is not known (:func:`_undecided_factor`): the sign
    of ``a*b`` asked for by the limit of ``atan(a*b*x)`` is split on the
    sign of ``a``, then on that of ``b``. (Both raised ``UnknownSignError``
    with ``cases=True``: the cases of a quotient or of a product did not
    reach the core, which knows the signs of symbols.)"""
    from sympy_extras.polys.polytools import cancel
    from sympy_extras.simplify.radsimp import fraction
    found = _sign_dependency(message, back)
    if found is None or not found.is_rational_function(*sorted(found.free_symbols, key=lambda s: s.name)):
        return found
    try:
        numerator, denominator = fraction(cancel(found))
    except (ValueError, TypeError, NotImplementedError):
        return found
    if not denominator.free_symbols:
        return _undecided_factor(found, facts)
    sign = _decide_sign(denominator, facts)
    if sign is None or sign == 0 or not numerator.free_symbols:
        # (with a constant numerator the parameters are in the denominator, which is to be written with the
        # dummies: the sign of 1/(a - 1) under a > 1 is that of a - 1, where its numerator 1 said nothing)
        return _undecided_factor(mul(numerator, denominator), facts)
    return _undecided_factor(numerator if sign == 1 else -numerator, facts)


def _undecided_factor(e: Expr, facts: Facts) -> Expr:
    """The first factor (by name) of the polynomial ``e`` whose sign the
    facts do not decide, when ``e`` has several factors with parameters
    and its own sign is not decided; ``e`` otherwise. The cases of the
    signs of that factor decide the sign of ``e`` once those of the other
    factors are decided too, which the next questions of the engine split
    in turn."""
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import factor_list
    if len(e.free_symbols) < 2 or _decide_sign(e, facts) is not None:
        return e
    try:
        _, factors = factor_list(e)
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
        return e
    bases = sorted((base for base, _ in factors if base.free_symbols), key=str)
    if len(bases) < 2:
        return e
    for base in bases:
        sign = _decide_sign(base, facts)
        if sign is None or sign == 0:
            return base
    return e


def _cases(e: Expr, facts: Facts, assumptions: Assumptions) -> list[Boolean]:
    """The sign cases of ``e`` compatible with the assumptions (the sign
    of ``log(u)`` is the position of ``u`` with respect to 1)."""
    result: list[Boolean] = []
    if e.is_extended_real is False or e.has(AccumBounds):
        # a sign the engine asked for which is not the sign of a real
        # number: the logarithm of a negative base, or the bounds of an
        # oscillating factor. There is no case to distinguish, and the
        # unevaluated limit is returned instead of a formula whose
        # conditions compare an AccumBounds with zero
        return []
    candidates: tuple[Boolean, ...] = (e > 0, eq(e, 0), e < 0)
    if isinstance(e, Application) and e.free_symbols:
        # the value of a function whose sign the bounds of the parameter decide (zeta(a) < 0 for -2 < a <
        # 0): the one case, as a statement, which gives the value a dummy of its sign
        bounded = _bounded_sign(e, facts)
        if bounded == 1:
            return [normalize(e > 0)]
        if bounded == -1:
            return [normalize(e < 0)]
    of_zeta = _zeta_cases(e, facts)
    if of_zeta is not None:
        candidates = of_zeta
    from sympy_extras.functions.special.gamma_functions import Gamma
    if isinstance(e, Gamma):
        # gamma has no zero: between its two signs are its poles
        candidates = (e > 0, *[pole.condition for pole in _pole_classes(e, Dummy('x'), facts)], e < 0)
    if isinstance(e, Log):
        # the sign of log(u) is the position of u with respect to 1, and
        # only for u > 0: a power of a non-positive base is not covered by
        # the formula the engine asks the sign for, and needs its own cases
        u = e.args[0]
        if _holds(u > 0, facts):
            candidates = (u > 1, eq(u, 1), u < 1)
        else:
            candidates = (u > 1, eq(u, 1), and_(u > 0, u < 1), eq(u, 0), and_(u > -1, u < 0), eq(u, -1),
                          u < -1)
    at_one = _logarithm_bound(e) if not isinstance(e, Log) else None
    if at_one is not None and _holds(at_one[0] > 0, facts):
        # the sign of k*log(u) + m, u > 0, is the position of u with
        # respect to exp(-m/k): at p = E the limit of loggamma(p*x) -
        # p*x*log(x) was left under Eq(p*log(p) - p, 0)
        u, bound, rising = at_one
        candidates = (u > bound, eq(u, bound), u < bound) if rising else (u < bound, eq(u, bound), u > bound)
    for case in candidates:
        case_ = normalize(case)
        value = _evaluate(case_, facts)
        if value is False:
            continue
        if value is True:
            return [true]
        if satisfiable(case_, assumptions) is False:
            continue
        result.append(case_)
    return result


def _logarithm_bound(e: Expr) -> Optional[tuple[Expr, Expr, bool]]:
    """``(u, exp(-m/k), k > 0)`` for ``e = k*log(u) + m`` with rational
    numbers ``k`` and ``m``; ``None`` for another expression."""
    logarithms = e.atoms(Log)
    if len(logarithms) != 1:
        return None
    (node,) = logarithms
    v = Dummy('v')
    form = _linear(_replaced(e, {node: v}), v)
    if form is None or not isinstance(node, Log):
        return None
    k, m = form
    return as_expr(node.args[0]), exp(-m/k), k.is_positive is True


def _with(case: Boolean, assumptions: Assumptions) -> list[BooleanLike]:
    """The assumptions with one more statement."""
    extra: list[BooleanLike] = [case]
    if isinstance(assumptions, (Basic, bool)):
        extra.append(assumptions)
    elif assumptions is not None:
        extra.extend(assumptions)
    return extra


@evaluating
def limit(expr: ExprLike, x: Symbol, x0: ExprLike, direction: str = '+', assumptions: Assumptions = None,
          domain: Optional[Set] = None, cases: bool = False) -> Expr:
    """The limit of ``expr`` as ``x`` tends to ``x0`` under assumptions on
    the parameters (the core's ``limit(expr, x, x0, dir)`` otherwise).

    A limit which depends on the sign of a parameter is split by the
    signs, and a parameter whose value 0 is not covered by the generic
    value gets a case there (sympy-extras#30). With ``cases=True`` every
    isolated value of the parameters at which the limit differs from
    the generic one gets its case, before it
    (:mod:`sympy_extras.series.limitcases`): ``x/(x - b)`` at ``1`` has
    the case ``b = 1``.

    Examples
    ========

    >>> from sympy_extras.core import oo, symbols
    >>> from sympy_extras.functions import exp, log
    >>> from sympy_extras.assumptions.limits import limit
    >>> a, x = symbols('a x')
    >>> limit(exp(a*x), x, oo, assumptions=a < 0)
    0
    >>> limit(exp(a*x), x, oo)
    Piecewise((oo, a > 0), (1, Eq(a, 0)), (0, a < 0))
    >>> limit(x**a, x, oo, assumptions=a > 0)
    oo
    >>> limit((1 + a/x)**x, x, oo)
    exp(a)
    >>> limit(x**a*log(x), x, 0, assumptions=a > 0)
    0
    >>> b = symbols('b')
    >>> limit(x/(x - b), x, 1, assumptions=b < 2), limit(x/(x - b), x, 1, assumptions=b < 2, cases=True)
    (1/(1 - b), Piecewise((oo, Eq(b, 1)), (1/(1 - b), True)))
    """
    expr_ = to_expr(expr)
    x0_ = to_expr(x0)
    if x0_.free_symbols and not x0_.has(oo, -oo, zoo) \
            and not any(x in to_boolean(a).free_symbols for a in _with(true, assumptions)):
        # a symbolic point: the limit of expr(x0 + x) at 0, so that the
        # parameters of the point are those of the expression (the bug:
        # the parameters of the expression were replaced by dummies
        # carrying their assumptions and those of the point were not, and
        # limit(1/(x - c), x, c, '+') under c < 1 was zoo, that of
        # atan(1/(x - b)) at b from above AccumBounds(-pi/2, pi/2), and the
        # integral of atan(1/(x - c)) over (0, 1) for 0 < c < 1 found no
        # limit of its antiderivative at the jump)
        shifted = limit(_replaced(expr_, {x: x + x0_}), x, Integer(0), direction, assumptions, domain, cases)
        return _unshifted(shifted, x, x0_)
    # (the statements listed once: the cases substitute their points in them)
    items = [to_boolean(a) for a in _with(true, assumptions)][1:] if cases else []
    if cases:
        assumptions = items
    facts = _facts(assumptions, Reals if domain is None else domain, expr_.free_symbols | {x})
    if x0_.free_symbols and x0_.is_finite is True:
        # a point with parameters: the limit at 0 of the expression written in the distance from it, so that the
        # parameters are in the expression only and the dummies of their cases replace them there (the point
        # kept them: the limit of x/(x - t) at t for t > 0 stayed unevaluated)
        # (in a dummy without the assumptions of x, which would not hold for the distance: a positive x minus
        # the point goes to 0 from either side)
        distance = Dummy(x.name)
        result = _limit_under(_replaced(expr_, {x: distance + x0_}), distance, Integer(0), direction, facts,
                              assumptions, depth=0)
        # (the unevaluated limits in the distance, cases which are not found, are the limit asked for)
        result = _replaced(result, {node: Limit(expr_, x, x0_, direction) for node in result.atoms(Limit)
                                    if isinstance(node, Limit) and node.variable == distance})
    else:
        result = _limit_under(expr_, x, x0_, direction, facts, assumptions, depth=0)
    if not cases:
        return result
    from sympy_extras._special_values import point_assumptions
    from sympy_extras.series.limitcases import limit_cases

    def at(point: dict[Symbol, Expr]) -> Optional[Expr]:
        under = point_assumptions(point, items)
        if under is None:
            return None
        rule: dict[Basic, Basic] = {p: v for p, v in point.items()}
        try:
            return limit(_replaced(expr_, rule), x, _replaced(x0_, rule), direction, under, domain, cases=True)
        except (NotImplementedError, ValueError, TypeError, PoleError, ZeroDivisionError):
            return None
    return limit_cases(result, expr_, x, x0_, at, items)


def _unshifted(result: Expr, x: Symbol, x0: Expr) -> Expr:
    """The limit at ``0`` of ``expr(x0 + x)`` (:func:`limit` at a symbolic
    point) with its unevaluated limits written back at ``x0``."""
    rule: dict[Basic, Basic] = {}
    for node in result.atoms(Limit):
        if isinstance(node, Limit) and node.variable == x and node.point == 0:
            rule[node] = Limit(_replaced(node.expr, {x: x - x0}), x, x0, node.direction)
    return as_expr(result.xreplace(rule)) if rule else result


def _continuous(x0: Expr, direction: str) -> Engine:
    def engine(e: Expr, x: Symbol) -> Expr:
        return _limit(e, x, x0, direction)
    return engine


def _limit_seq_native(e: Expr, n: Symbol) -> Optional[Expr]:
    """The limit of the sequence by the port of SymPy's ``limit_seq``
    (:func:`sympy_extras.series.limitseq.limit_seq`), ``None`` when it
    gives up."""
    from sympy_extras.series.limitseq import limit_seq as _limit_seq
    return _limit_seq(e, n)


def _sequence(e: Expr, n: Symbol) -> Expr:
    """The limit of a sequence as an engine (an unevaluated ``Limit`` when
    it gives up)."""
    value = _limit_seq_native(e, n)
    if value is None:
        # the limit of the function of a real variable, when it exists,
        # is the limit of the sequence (an oscillation in the real
        # variable says nothing about the integers)
        continuous = _limit(e, n, oo, '-')
        if isinstance(continuous, (Limit, AccumBounds)):
            return Limit(e, n, oo, '-')
        return continuous
    return value


def _nonpositive_base(expr: Expr, x: Symbol, x0: Expr, facts: Facts) -> Optional[Expr]:
    """The limit of ``c*b**(k*x)`` at infinity when the base is known to be
    non-positive, where the engine asks for the sign of ``log(b)`` (which
    is not real there).

    The modulus of ``b**(k*x)`` is ``|b|**(k*x)`` and its argument turns by
    ``pi*k`` at every step, so the limit is ``0`` when the modulus tends to
    zero, ``zoo`` when it tends to infinity, and ``nan`` for ``b = -1``,
    where the value keeps turning on the unit circle.
    """
    if not isinstance(x0, (Infinity, NegativeInfinity)):
        return None
    coefficient, power = expr.as_independent(x, as_Add=False)
    if not isinstance(power, Pow):
        return None
    base, exponent = power.base, power.exp
    slope = exponent.diff(x)
    if x in base.free_symbols or x in slope.free_symbols or (exponent - slope*x) != 0:
        return None
    upwards = _decide_sign(slope, facts)
    if upwards is None or upwards.is_zero:
        return None
    # whether the exponent tends to plus infinity
    growing = (upwards == 1) == isinstance(x0, Infinity)
    if _holds(eq(base, 0), facts):
        return Integer(0) if growing else zoo
    if not _holds(base < 0, facts):
        return None
    if _holds(eq(base, -1), facts):
        return nan
    small = _evaluate(normalize(and_(base > -1, base < 0)), facts)
    large = _evaluate(normalize(base < -1), facts)
    if small is not True and large is not True:
        return None
    if (small is True) == growing:
        return Integer(0)
    return mul(zoo, coefficient) if coefficient != 1 else zoo


def _limit_under(expr: Expr, x: Symbol, x0: Expr, direction: str, facts: Facts, assumptions: Assumptions,
                 depth: int, engine: Optional[Engine] = None) -> Expr:
    if depth > 0:
        expr = _on_the_equations(expr, x, facts)
    if engine is None:
        # the limit of a function of a real variable; a sequence with a
        # negative base oscillates and is left to ``limit_seq``
        special = _nonpositive_base(expr, x, x0, facts)
        if special is not None:
            return special
    engine_ = engine if engine is not None else _continuous(x0, direction)
    for pole in _pole_classes(expr, x, facts):
        # the facts put the parameter at poles of a gamma function of the expression (an integer a > 1 in
        # gamma(1 - a)): the limit of the expression written there
        if _holds(pole.condition, facts):
            at_poles = _pole_value(pole, expr, x, x0, direction, facts, engine_)
            if at_poles is not None:
                return at_poles
    abstracted, back = _abstract(expr, facts, x)
    try:
        value = engine_(abstracted, x)
    except NotImplementedError as error:
        dependency = _dependency(str(error), back, facts)
        if dependency is None or depth > _MAX_DEPTH:
            return Limit(expr, x, x0, direction)
        pinned, following = _pinned_value(engine_, expr, x, facts, dependency)
        if pinned is None:
            if following is None:
                return Limit(expr, x, x0, direction)
            return _split(expr, x, x0, direction, facts, assumptions, following, depth, engine)
        value, back = pinned
    except (ValueError, TypeError, PoleError):
        return Limit(expr, x, x0, direction)
    try:
        replaced = _replaced(value, back)
    except ValueError:
        # (bounds whose ends are not known real once the dummies are the
        # parameters again: AccumBounds(-b**b, b**b), the limit of
        # x**b*sin(1/(x - b)) at b under b > 0, raised)
        return Limit(expr, x, x0, direction)
    result = _unimodular_signs_apart(replaced, facts)
    # signs the engine could not decide, and powers of infinity with a
    # parameter in the exponent, are decided from the assumptions or
    # split into cases
    undecided = _undecided(result)
    if undecided is not None and depth <= _MAX_DEPTH:
        decided = _decide_sign(undecided, facts)
        if decided is not None:
            # (oo**(c - b), the limit of x**(c - b) times a constant, too: it stayed, and the limit of
            # gamma(x + c)/gamma(x + b) at oo was not found)
            powers: dict[Basic, Basic] = {atom: oo if decided == 1 else Integer(1 if decided == 0 else 0)
                                          for atom in result.atoms(Pow) if isinstance(atom, Pow)
                                          and isinstance(atom.base, Infinity) and atom.exp == undecided}
            # (0**u: 0 for u > 0, 1 at u = 0, an infinity of a direction the engine did not say for u < 0)
            powers.update({atom: Integer(0) if decided == 1 else Integer(1) if decided == 0 else zoo
                           for atom in result.atoms(Pow) if isinstance(atom, Pow) and atom.base == 0
                           and atom.exp == undecided})
            result = _replaced(result, {Sign(undecided): decided, **powers})
            if decided == 0 and result.has(nan):
                # oo*sign(u) where u vanishes says nothing: the leading term the engine found is not there
                # (x/gamma(a) at a = 0 is 0, and the limit at infinity was nan)
                return Limit(expr, x, x0, direction)
            return _finish(result, undecided, decided, expr, x, x0, direction, facts, assumptions, depth, engine)
        return _split(expr, x, x0, direction, facts, assumptions, undecided, depth, engine)
    if undecided is not None:
        # a sign which could not be decided within the depth: the formula
        # the engine returned says nothing, the unevaluated limit says so
        return Limit(expr, x, x0, direction)
    if isinstance(result, Limit) and depth <= _MAX_DEPTH:
        # an unevaluated limit: try the sign cases of the parameters' atoms
        for parameter in _parameters(expr, x):
            cases = _cases(parameter, facts, assumptions)
            if len(cases) > 1:
                return _split(expr, x, x0, direction, facts, assumptions, parameter, depth, engine)
    if depth <= _MAX_DEPTH and not isinstance(result, Limit):
        # the generic answer need not hold at the degenerate values of a
        # parameter: (a x + 1)/(b x + 2) -> a/b says nothing at b = 0, where
        # the limit is +-oo (sympy-extras#30). A parameter at which the
        # engine's answer for the instance disagrees with the generic one
        # gets its own cases.
        degenerate = _degenerate_parameter(result, expr, x, facts, assumptions, engine_)
        if degenerate is not None:
            return _split(expr, x, x0, direction, facts, assumptions, degenerate, depth, engine)
    final = _undirected(result, expr, x, x0, direction)
    if depth <= _MAX_DEPTH:
        return _with_pole_cases(final, expr, x, x0, direction, facts, engine_)
    return final


class _PoleClass:
    """Values of a parameter at which a gamma function of the expression
    has a pole: ``condition`` on the parameter, which is ``written``
    there (a number, or an expression in the integer ``dummy``, whose
    value in the parameter is ``index``)."""

    def __init__(self, parameter: Symbol, condition: Boolean, written: Expr, dummy: Optional[Dummy],
                 index: Expr) -> None:
        self.parameter = parameter
        self.condition = condition
        self.written = written
        self.dummy = dummy
        self.index = index


def _pole_classes(expr: Expr, x: Symbol, facts: Facts) -> list[_PoleClass]:
    """The poles of the gamma functions ``gamma(k*p + m)`` of ``expr``
    (``p`` a real parameter, rational ``k`` and ``m``, no variable)
    within the bounds the facts give ``p``: each one when they are at
    most ``_MAX_ZEROS`` in a range bounded below, otherwise the class of
    the integers ``k*p + m <= 0``. The poles of the first such function
    which has some."""
    from math import ceil, floor
    from sympy_extras.functions.special.gamma_functions import Gamma
    from sympy_extras.sets import Integers
    from .facts import element
    for node in sorted(expr.atoms(Gamma), key=str):
        if not isinstance(node, Gamma) or x in node.free_symbols:
            continue
        u = as_expr(node.args[0])
        symbols = sorted(u.free_symbols, key=lambda s: s.name)
        if len(symbols) != 1 or symbols[0] not in facts.real:
            continue
        parameter = symbols[0]
        form = _linear(u, parameter)
        if form is None or _known_value(parameter, facts) is not None:
            continue
        slope, shift = form
        low, high = _strict_bounds(parameter, facts)
        if slope < 0:
            low, high = high, low
        below: Optional[Rational] = None
        above: Optional[Rational] = None
        if low is not None:
            lower = slope*low + shift
            below = lower if isinstance(lower, Rational) else None
        if high is not None:
            upper = slope*high + shift
            above = upper if isinstance(upper, Rational) else None
        for other in sorted(expr.atoms(Gamma), key=str):
            # a gamma function of the same parameter whose sign the facts state (a case of a split on it)
            # is at no pole: gamma(a) > 0 keeps a + 1 off the integers below 2
            if isinstance(other, Gamma) and (_holds(other > 0, facts) or _holds(other < 0, facts)):
                difference = (as_expr(other.args[0]) - u).expand()
                if isinstance(difference, Integer) and (below is None or below < -difference):
                    below = Integer(-difference.p)
        # the largest pole below the upper bound
        top = 0
        if above is not None and not above > 0:
            top = ceil(above.as_fraction()) - 1
        if below is not None:
            bottom = floor(below.as_fraction()) + 1
            if bottom > top:
                continue
            if top - bottom < _MAX_ZEROS:
                return [_PoleClass(parameter, eq(parameter, (Integer(z) - shift)/slope), (Integer(z) - shift)/slope,
                                   None, Integer(0)) for z in range(top, bottom - 1, -1)]
        j = Dummy('j', integer=True, nonnegative=True)
        integer: Boolean = element(parameter if abs(slope) == 1 and shift.q == 1 else u, Integers)
        condition = integer if above is not None and not above > 1 else and_(integer, u <= 0)
        return [_PoleClass(parameter, condition, (Integer(top) - j - shift)/slope, j, Integer(top) - u)]
    return []


def _at_the_poles(e: Expr) -> Expr:
    """``e`` with the gamma functions of an integer which is not
    positive written ``zoo`` (the node of a symbolic one stays)."""
    from sympy_extras.functions.special.gamma_functions import Gamma
    rule: dict[Basic, Basic] = {}
    for node in e.atoms(Gamma):
        if isinstance(node, Gamma):
            argument = as_expr(node.args[0])
            if argument.is_integer is True and argument.is_nonpositive is True:
                rule[node] = zoo
    return _replaced(e, rule) if rule else e


def _pole_value(pole: _PoleClass, expr: Expr, x: Symbol, x0: Expr, direction: str, facts: Facts,
                engine: Engine) -> Optional[Expr]:
    """The limit of the expression written at the values of a class of
    poles; ``None`` when the expression is defined there (``1/gamma(a)``:
    the generic result is trusted)."""
    try:
        instance = _at_the_poles(_replaced(expr, {pole.parameter: pole.written}))
    except (ValueError, TypeError, PoleError):
        return None
    if not instance.has(zoo, nan):
        return None
    value: Expr
    if not instance.has(x):
        value = instance
    else:
        abstracted, back = _abstract(instance, facts, x)
        try:
            value = _replaced(engine(abstracted, x), back)
        except (NotImplementedError, ValueError, TypeError, PoleError):
            value = Limit(instance, x, x0, direction)
    if pole.dummy is not None:
        value = _replaced(value, {pole.dummy: pole.index})
    return value


def _with_pole_cases(result: Expr, expr: Expr, x: Symbol, x0: Expr, direction: str, facts: Facts,
                     engine: Engine) -> Expr:
    """The result with cases for the values of a parameter at which the
    expression itself is not defined because a gamma function of it has
    a pole (isolated values, which the generic answer does not see:
    ``polylog(a, x) - gamma(1 - a)*(-log(x))**(a - 1)`` has the limit
    ``zeta(a)`` at 1 for ``a > 1``, and is ``zoo`` for every ``x`` at the
    integers ``a >= 2``). The limit is that of the expression written at
    these values; no case when it is what the result gives there."""
    pieces: list[tuple[Expr, Boolean]] = []
    for pole in _pole_classes(expr, x, facts):
        value = _pole_value(pole, expr, x, x0, direction, facts, engine)
        if value is None:
            continue
        try:
            generic = _at_the_poles(_replaced(result, {pole.parameter: pole.written}))
        except (ValueError, TypeError, PoleError):
            continue
        if pole.dummy is not None:
            generic = _replaced(generic, {pole.dummy: pole.index})
        if value == generic:
            continue
        pieces.append((value, pole.condition))
    if not pieces or isinstance(result, Limit):
        # (the cases of a limit which is not found say nothing more)
        return result
    merged: list[tuple[Expr, list[Boolean]]] = []
    for value, condition in pieces:
        for existing in merged:
            if existing[0] == value:
                existing[1].append(condition)
                break
        else:
            merged.append((value, [condition]))
    cases: list[tuple[Expr, Boolean]] = [(value, or_(*conditions)) for value, conditions in merged]
    if isinstance(result, Piecewise):
        cases.extend((pair.expr, pair.cond) for pair in result.args)
    else:
        cases.append((result, true))
    return piecewise(*cases)


def _engine_value(engine: Engine, instance: Expr, x: Symbol) -> Optional[Expr]:
    """The engine's limit of an instance within the time limit; ``None``
    when it fails, gives up or returns bounds."""
    try:
        value = attempt(lambda: engine(instance, x), settings.timeout, native=True)
    except (NotImplementedError, ValueError, TypeError, PoleError):
        return None
    if value is None or isinstance(value, Limit) or value.has(AccumBounds):
        return None
    return value


def _degenerate_parameter(result: Expr, expr: Expr, x: Symbol, facts: Facts, assumptions: Assumptions,
                          engine: Engine) -> Optional[Symbol]:
    """A parameter whose value 0 is not covered by the generic answer."""
    for parameter in _parameters(expr, x):
        cases = _cases(parameter, facts, assumptions)
        if len(cases) <= 1:
            continue                            # its sign is already known
        generic = _replaced(result, {parameter: Integer(0)})
        instance = _replaced(expr, {parameter: Integer(0)})
        if generic.has(zoo, nan):
            return parameter
        value = _engine_value(engine, instance, x)
        if value is not None and _same_limit(value, generic) is False:
            return parameter
    return None


def _same_limit(first: Expr, second: Expr) -> Optional[bool]:
    """Whether two limit values are the same; ``None`` when undecided."""
    from sympy_extras.simplify.simplify import simplify
    if first == second:
        return True
    if first.is_infinite or second.is_infinite:
        return first == second
    difference = attempt(lambda: simplify(first - second), settings.timeout, native=True)
    if difference is None:
        return None
    if difference == 0:
        return True
    if difference.is_number and difference.is_zero is False:
        return False
    return None


def _undirected(result: Expr, expr: Expr, x: Symbol, x0: Expr, direction: str) -> Expr:
    """A directed infinity (``oo``, ``-oo``, ``oo*I``, ...) is only right
    for a function which is real -- or on one ray -- along the approach.
    ``exp(x**2 + I*x)`` has a diverging modulus and an argument which never
    settles: the limit is ``zoo``, not ``oo`` (sympy-extras#52). A function
    which takes complex values on the approach cannot run off along a real
    ray, so its infinite limit is written ``zoo``."""
    if not (result.is_infinite and result != zoo and result != nan):
        return result
    if expr.free_symbols != {x}:
        return result                           # parameters: not sampled
    from sympy_extras._numeric import reliable_value
    for sample in _approach_samples(x0, direction):
        number = reliable_value(expr, 30, {x: sample})
        if number is None:
            return result
        try:
            value = complex(number)
        except (TypeError, ValueError, OverflowError):
            return result
        if abs(value.imag) > 1e-12*max(1.0, abs(value.real)):
            return zoo
    return result


def _approach_samples(x0: Expr, direction: str) -> list[Expr]:
    """A few points on the approach to ``x0``."""
    if isinstance(x0, Infinity):
        return [Integer(7), Rational(31, 2), Integer(101)]
    if isinstance(x0, NegativeInfinity):
        return [Integer(-7), Rational(-31, 2), Integer(-101)]
    if not x0.is_number:
        return []
    steps = [Rational(1, 10), Rational(1, 100), Rational(1, 1000)]
    return [x0 + (h if direction == '+' else -h) for h in steps]


def _sign_case(undecided: Expr, decided: Expr) -> Boolean:
    if decided == 1:
        return undecided > 0
    if decided == -1:
        return undecided < 0
    return eq(undecided, 0)


def _finish(result: Expr, undecided: Expr, decided: Expr, expr: Expr, x: Symbol, x0: Expr, direction: str,
            facts: Facts, assumptions: Assumptions, depth: int, engine: Optional[Engine] = None) -> Expr:
    """The result with a decided sign substituted; when the substitution
    leaves other undecided parts, the corresponding case is recomputed
    with the sign as an extra assumption."""
    if _undecided(result) is None:
        return result
    extra = _with(_sign_case(undecided, decided), assumptions)
    return _limit_under(expr, x, x0, direction, Facts(extra, Reals, list(facts.real)), and_(*extra), depth + 1,
                        engine)


def _is_infinity(e: Basic) -> bool:
    return isinstance(e, (Infinity, NegativeInfinity))


def _undecided(result: Expr) -> Optional[Expr]:
    """An expression whose sign the result depends on: the argument of a
    ``sign`` or the exponent of a power of infinity or of 0 (``0**t``, the
    limit of ``x**t`` at 0 from the left, was left as it is)."""
    for atom in result.atoms(Sign):
        if isinstance(atom, Sign):
            return atom.args[0]
    for atom in result.atoms(Pow):
        if isinstance(atom, Pow) and (_is_infinity(atom.base) or atom.base == 0) and atom.exp.free_symbols:
            return atom.exp
    for atom in result.atoms(Mul):
        if isinstance(atom, Mul) and any(_is_infinity(a) for a in atom.args) and atom.free_symbols:
            # (a turning direction exp(I*t) has no sign: oo*exp(I*pi*(c - 1)) is decided)
            others = [as_expr(a) for a in atom.args if not _is_infinity(a)
                      and not _is_unimodular(as_expr(a), atom.free_symbols)]
            if others and mul(*others).free_symbols:
                return mul(*others)
    return None


def _is_unimodular(f: Expr, real: AbstractSet[Symbol]) -> bool:
    """Whether ``f`` is ``exp(I*t)`` or ``(-1)**t`` for a polynomial ``t``
    with real coefficients in the ``real`` parameters: a number of modulus
    1, which has no sign."""
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.exponential import Exp

    def real_polynomial(t: Expr) -> bool:
        return not t.has(I) and t.free_symbols <= real and t.is_polynomial(*sorted(
            t.free_symbols, key=lambda s: s.name))

    if isinstance(f, Exp):
        argument = as_expr(f.args[0])
        coefficient, rest = argument.as_independent(I, as_Add=False)
        return rest == I and real_polynomial(coefficient)
    return isinstance(f, Pow) and f.base == -1 and real_polynomial(f.exp)


def _unimodular_signs_apart(result: Expr, facts: Facts) -> Expr:
    """``result`` with ``sign(exp(I*t)*u)``, ``t`` a real polynomial in the
    real parameters, written ``exp(I*t)*sign(u)``: the direction of an
    infinity which turns with a parameter. Its sign cannot be split into
    cases (a complex number has none), the sign of ``u`` can (the limit of
    sympy/sympy#5172 at ``r = -1``, ``c > 1``, is ``oo*sign(exp(I*pi*(c -
    1))*(1 - 2**(c - 1)))``, ``-oo*exp(I*pi*(c - 1))``)."""
    from sympy_extras.core.exprtools import factor_terms
    from sympy_extras.functions.elementary.complexes import sign

    def unimodular(f: Expr) -> bool:
        return _is_unimodular(f, facts.real)

    rule: dict[Basic, Basic] = {}
    for atom in result.atoms(Sign):
        if not isinstance(atom, Sign):
            continue
        argument = factor_terms(as_expr(atom.args[0]))
        turning = [f for f in Mul.make_args(argument) if unimodular(f)]
        if turning:
            rest = mul(*[f for f in Mul.make_args(argument) if not unimodular(f)])
            rule[atom] = mul(*turning)*sign(rest)
    return _replaced(result, rule) if rule else result


def _decide_sign(e: Expr, facts: Facts) -> Optional[Expr]:
    if e.is_extended_real is False:
        # (the direction of an infinity, oo*sign(1 - I): the comparison raised NonRealComparison)
        return None
    if _holds(e > 0, facts):
        return Integer(1)
    if _holds(e < 0, facts):
        return Integer(-1)
    if _holds(eq(e, 0), facts):
        return Integer(0)
    against = _logarithm_bound(e) if not isinstance(e, Log) else None
    if against is not None and _holds(against[0] > 0, facts):
        # (log(p) - 1 for 0 < p < E)
        u, bound, rising = against
        if _holds(u > bound, facts):
            return Integer(1 if rising else -1)
        if _holds(u < bound, facts):
            return Integer(-1 if rising else 1)
    return _bounded_sign(e, facts)


def _bounded_sign(e: Expr, facts: Facts) -> Optional[Expr]:
    """The sign of ``e`` which the core finds once every parameter is
    written with the dummy of the interval the facts give it (``c + q``,
    ``c - q`` with a positive dummy, a
    :class:`~sympy_extras.core.symbol.BoundedDummy` between two bounds):
    ``gamma(1 - a)`` is negative for ``1 < a < 2``, ``zeta(a)`` for ``-2
    < a < 1``, which the statements about polynomials do not say.
    ``None`` when a parameter has no bound or the core does not know."""
    rule: dict[Basic, Basic] = {}
    for parameter in sorted(e.free_symbols, key=lambda s: s.name):
        low, high = _strict_bounds(parameter, facts)
        if low is not None and high is not None:
            if not low < high:
                return None
            rule[parameter] = BoundedDummy('q', low.as_fraction(), high.as_fraction())
        elif low is not None:
            rule[parameter] = low + Dummy('q', positive=True)
        elif high is not None:
            rule[parameter] = high - Dummy('q', positive=True)
        else:
            return None
    if not rule:
        return None
    try:
        written = _replaced(e, rule)
    except (ValueError, TypeError, PoleError):
        return None
    if written.is_positive is True:
        return Integer(1)
    if written.is_negative is True:
        return Integer(-1)
    if written.is_zero is True:
        return Integer(0)
    return None


def _split(expr: Expr, x: Symbol, x0: Expr, direction: str, facts: Facts, assumptions: Assumptions,
           dependency: Expr, depth: int, engine: Optional[Engine] = None) -> Expr:
    pieces: list[tuple[Expr, Boolean]] = []
    for case in _cases(dependency, facts, assumptions):
        extra = _with(case, assumptions)
        case_facts = Facts(extra, Reals, list(facts.real))
        if isinstance(case, BooleanTrue):
            return _limit_under(expr, x, x0, direction, case_facts, and_(*extra), depth + 1, engine)
        value = _limit_under(expr, x, x0, direction, case_facts, and_(*extra), depth + 1, engine)
        if isinstance(value, Limit) and value.expr.has(zoo, nan):
            # the expression is not defined in the case (a denominator of a parameter zero there: exp(x/(a - 1))
            # at a = 1, whose limit was the unevaluated limit of exp(zoo*x) next to the values at a > 1 and a < 1)
            continue
        value = _verified_piece(value, case, expr, x, x0, direction, case_facts, and_(*extra), depth, engine)
        pieces.append((value, case))
    if not pieces:
        return Limit(expr, x, x0, direction)
    result = _piecewise(pieces)
    if isinstance(result, Piecewise):
        if len(_EXCLUSIVE) > 256:
            _EXCLUSIVE.clear()
        _EXCLUSIVE.add(result)
    return result


#: the results of :func:`_split`: their conditions exclude one another (unions of sign cases), which
#: :func:`_piecewise` need not say again when one of them is a piece of the next split. (A node which is not
#: here gets the conditions of an ordered ``Piecewise``, which are right for every one.)
_EXCLUSIVE: set[Expr] = set()


def _verified_piece(value: Expr, case: Boolean, expr: Expr, x: Symbol, x0: Expr, direction: str,
                    facts: Facts, assumptions: Assumptions, depth: int, engine: Optional[Engine]) -> Expr:
    """The piece, checked at a point of its case against the engine on the
    instance. A wrong piece -- ``log(x**a + x**b)/log(x)`` split on the sign
    of ``b`` alone gives ``b`` where the answer is ``max(a, b)``
    (sympy-extras#28) -- is refined on the differences of the parameters,
    and left as the unevaluated limit when that does not settle it."""
    if isinstance(value, (Limit, Piecewise)) or value.has(AccumBounds) or depth > _MAX_DEPTH:
        return value
    parameters = _parameters(expr, x)
    engine_ = engine if engine is not None else _continuous(x0, direction)
    # several points of the case: one can agree with a wrong piece by
    # accident (a = b = 2 satisfies both b and max(a, b))
    wrong = False
    # (points of the case which the assumptions exclude say nothing: a*(1 - a) < 0 under a < 1 is a < 0)
    under: Boolean = and_(case, assumptions) if isinstance(assumptions, Boolean) else case
    for point in _points_of(under, parameters, 4):
        instance = _engine_value(engine_, _replaced(expr, point), x)
        if instance is None:
            continue
        if _same_limit(instance, _replaced(value, point)) is False:
            singular = _vanishing_base(value, point, facts, assumptions)
            if singular is None:
                singular = _vanishing_leading_coefficient(expr, x, point, facts, assumptions)
            if singular is not None:
                # the piece is not defined at the point, a degenerate value of the parameters (r = -1 in
                # (2/(r + 1))**c, sympy/sympy#5172): the sign cases of the base which vanishes there,
                # not of the differences of the parameters
                return _split(expr, x, x0, direction, facts, assumptions, singular, depth + 1, engine)
            wrong = True
            break
    if not wrong:
        return value
    for first, second in itertools.combinations(parameters, 2):
        difference = first - second
        if len(_cases(difference, facts, assumptions)) > 1:
            return _split(expr, x, x0, direction, facts, assumptions, difference, depth + 1, engine)
    return Limit(expr, x, x0, direction)


def _vanishing_base(value: Expr, point: dict[Basic, Basic], facts: Facts, assumptions: Assumptions
                    ) -> Optional[Expr]:
    """A base of a power with a negative or symbolic exponent in ``value``
    (a denominator), polynomial in the parameters, which vanishes at the
    ``point`` and whose sign the facts do not decide; ``None`` when the
    value is defined there."""
    found: list[Expr] = []
    for node in value.atoms(Pow):
        if not isinstance(node, Pow) or node.exp.is_extended_nonnegative is True:
            continue
        base = node.base
        if not base.free_symbols or not base.is_polynomial(*sorted(base.free_symbols, key=lambda s: s.name)):
            continue
        if _replaced(base, point) == 0 and len(_cases(base, facts, assumptions)) > 1:
            found.append(base)
    if not found:
        return None
    return min(found, key=lambda e: (len(e.free_symbols), str(e)))


def _vanishing_leading_coefficient(expr: Expr, x: Symbol, point: dict[Basic, Basic], facts: Facts,
                                   assumptions: Assumptions) -> Optional[Expr]:
    """The leading coefficient in ``x`` of a numerator or denominator of a
    base of a power in ``expr``, polynomial in ``x``, which vanishes at the
    ``point`` of the parameters and whose sign the facts do not decide:
    there the degree drops and the generic limit need not hold (``n + r*(n
    - r + 1)`` is ``-2`` at ``r = -1``, sympy/sympy#5172); ``None`` when
    there is none."""
    from sympy_extras.core.function import expand
    found: list[Expr] = []
    for node in expr.atoms(Pow):
        if not isinstance(node, Pow) or x not in node.base.free_symbols:
            continue
        for polynomial in node.base.as_numer_denom():
            if not polynomial.is_polynomial(x):
                continue
            degree = -1
            leading: Expr = Integer(0)
            for term in Add.make_args(expand(polynomial)):
                coefficient, dependent = term.as_independent(x, as_Add=False)
                base, exponent = dependent.as_base_exp()
                k = 0 if dependent == 1 else int(exponent) if base == x and isinstance(exponent, Integer) else -1
                if k < 0:
                    degree = -1
                    break
                if k > degree:
                    degree, leading = k, coefficient
                elif k == degree:
                    leading = leading + coefficient
            if degree <= 0 or not leading.free_symbols:
                continue
            if _replaced(leading, point) == 0 and len(_cases(leading, facts, assumptions)) > 1:
                found.append(leading)
    if not found:
        return None
    return min(found, key=lambda e: (len(e.free_symbols), str(e)))


def _admissible(parameter: Symbol, value: Expr) -> bool:
    """Whether the assumptions of the symbol ``parameter`` allow the
    rational ``value``."""
    checks = ((parameter.is_positive, value.is_positive), (parameter.is_negative, value.is_negative),
              (parameter.is_nonnegative, value.is_nonnegative), (parameter.is_nonpositive, value.is_nonpositive),
              (parameter.is_nonzero, value.is_nonzero), (parameter.is_integer, value.is_integer))
    return all(holds is not True or value_holds is True for holds, value_holds in checks)


def _points_of(case: Boolean, parameters: list[Symbol], count: int) -> list[dict[Basic, Basic]]:
    """Up to ``count`` rational points of the parameters at which the case
    holds, spread over the candidate values."""
    candidates: list[Expr] = [Integer(2), Rational(1, 2), Integer(-1), Integer(3), Rational(-5, 2), Integer(0),
                              Integer(1), Integer(5), Integer(-3), Integer(-2), Integer(-4)]
    found: list[dict[Basic, Basic]] = []
    for choice in itertools.product(candidates, repeat=len(parameters)):
        if not all(_admissible(parameter, value) for parameter, value in zip(parameters, choice)):
            # (a point which the assumptions of a symbol exclude: p = -1 for a positive p, where (-1)**x has no
            # limit, made the piece 0 of p**x under p < 1 an unevaluated limit)
            continue
        point: dict[Basic, Basic] = dict(zip(parameters, choice))
        try:
            holds = isinstance(case._xreplace_evaluated(point), BooleanTrue)
        except TypeError:
            # (1/b > 0 at b = 0: no comparison with zoo)
            continue
        if holds:
            found.append(point)
            if len(found) >= count:
                break
    return found


def _piecewise(pieces: list[tuple[Expr, Boolean]]) -> Expr:
    """A ``Piecewise`` over exhaustive cases, flattened, with the cases of
    equal value merged (a single value is returned as it is)."""
    flat: list[tuple[Expr, Boolean]] = []
    for value, condition in pieces:
        if isinstance(value, Piecewise):
            # the pieces of a Piecewise are ordered: a condition holds
            # when the previous ones fail
            # (the cases of a split exclude one another, and so do their unions; saying so again left
            # ~((zeta(a) > 0) | Eq(Mod(a, 4), 0)) next to (zeta(a) < 0) | Eq(Mod(a, 4), 2), which no
            # simplification of the formulas removes)
            ordered = value not in _EXCLUSIVE
            previous: list[Boolean] = []
            for pair in value.args:
                # (the last condition is written true when it is the rest of the others: taken alone it was the
                # whole case, and the limit of gamma(x + a)/gamma(x) - x**a - x**b at a = 3, b = 1 was 0, not oo)
                said = previous if ordered or isinstance(pair.cond, BooleanTrue) else []
                exclusive = and_(condition, pair.cond, *[not_(p) for p in said])
                flat.append((pair.expr, exclusive))
                previous.append(pair.cond)
        else:
            flat.append((value, condition))
    merged: list[tuple[Expr, list[Boolean]]] = []
    for value, condition in flat:
        for existing in merged:
            if existing[0] == value:
                existing[1].append(condition)
                break
        else:
            merged.append((value, [condition]))
    if len(merged) == 1:
        return merged[0][0]
    return piecewise(*[(value, _condition(or_(*conditions))) for value, conditions in merged])


def _condition(formula: Boolean) -> Boolean:
    """A condition on the parameters simplified over the reals when it is
    polynomial (``(a > 0) & (a > 1)`` is ``a > 1``)."""
    from .resolve import resolve
    # the values of functions of the parameters compared with numbers (zeta(a) > 0, the sign the limit of
    # x**a*zeta(a, x) depends on) are variables of their own for the simplification: what holds for every
    # real value of them holds for theirs (the conditions were left as the cases had piled them up,
    # (zeta(a) <= 0) & (zeta(a) < 0) & Ne(zeta(a), 0) & ~(...))
    names: dict[Basic, Basic] = {}
    compared: dict[Basic, list[Basic]] = {}
    for relation in formula.atoms(Relational):
        if isinstance(relation, Relational):
            for side, other in ((relation.lhs, relation.rhs), (relation.rhs, relation.lhs)):
                if isinstance(side, Application) and side.free_symbols and isinstance(other, Rational) \
                        and side.is_extended_real is not False:
                    compared.setdefault(side, []).append(relation)
    for atom in sorted(compared, key=str):
        # (only a value which is nowhere else: Eq(1/gamma(a), 0) holds at the poles of gamma, and of no
        # real number)
        elsewhere = formula.xreplace({relation: true for relation in compared[atom]})
        if not elsewhere.has(atom):
            names[atom] = Dummy('v', real=True)
    abstracted = formula
    if names:
        replaced = formula.xreplace(names)
        abstracted = replaced if isinstance(replaced, Boolean) else formula
    simplified = attempt(lambda: resolve(abstracted), settings.timeout, native=True)
    if not isinstance(simplified, Boolean):
        return formula
    if simplified == abstracted and isinstance(abstracted, And) and names:
        # nothing came of the whole formula ((a < 0) & (a < 1) & (Eq(v, 0) | (w > 0)) with two values of
        # functions): the statements on the parameters alone are simplified together
        dummies = set(names.values())
        alone = [c for c in abstracted.args if isinstance(c, Boolean) and not c.free_symbols & dummies]
        others = [c for c in abstracted.args if isinstance(c, Boolean) and c.free_symbols & dummies]
        if len(alone) > 1:
            together = attempt(lambda: resolve(and_(*alone)), settings.timeout, native=True)
            if isinstance(together, Boolean):
                simplified = and_(together, *others)
    if names:
        restored = simplified.xreplace({dummy: atom for atom, dummy in names.items()})
        return restored if isinstance(restored, Boolean) else formula
    return simplified


@evaluating
def limit_seq(expr: ExprLike, n: Symbol, assumptions: Assumptions = None, domain: Optional[Set] = None) -> Expr:
    """The limit of the sequence ``expr`` as the integer ``n`` tends to
    infinity under assumptions on the parameters (SymPy's ``limit_seq``
    otherwise), with case distinctions on the signs the result depends
    on, as :func:`limit`.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import binomial, factorial
    >>> from sympy_extras.assumptions.limits import limit_seq
    >>> a, n, x = symbols('a n x')
    >>> limit_seq(x**n/factorial(n), n)
    0
    >>> limit_seq(a**n, n, assumptions=(a > 0) & (a < 1))
    0
    >>> limit_seq(a**n, n, assumptions=a > 0)
    Piecewise((oo, a > 1), (1, Eq(a, 1)), (0, a < 1))
    >>> limit_seq(a**n, n, assumptions=(a > -1) & (a < 0))
    0
    >>> limit_seq((1 + x/n)**n, n)
    exp(x)
    >>> limit_seq(binomial(2*n, n)/4**n, n)
    0
    """
    expr_ = to_expr(expr)
    facts = _facts(assumptions, Reals if domain is None else domain, expr_.free_symbols | {n})
    return _limit_seq_under(expr_, n, facts, assumptions, 0)


def _limit_seq_under(expr: Expr, n: Symbol, facts: Facts, assumptions: Assumptions, depth: int) -> Expr:
    """The limit of a sequence: powers with a parameter in the base and
    ``n`` in the exponent oscillate for a negative base, so the sign of
    the base is decided or split into cases first; a negative base gives
    ``(-1)**e * (-b)**e``, whose limit is zero when ``(-b)**e`` tends to
    zero and does not exist otherwise."""
    negative: list[Pow] = []
    for power in sorted(expr.atoms(Pow), key=str):
        if not isinstance(power, Pow):
            continue
        base, exponent = power.base, power.exp
        if not (exponent.has(n) and not base.has(n) and base.free_symbols):
            continue
        s = _decide_sign(base, facts)
        if s is None and depth <= _MAX_DEPTH:
            pieces: list[tuple[Expr, Boolean]] = []
            for case in _cases(base, facts, assumptions):
                extra = _with(case, assumptions)
                case_facts = Facts(extra, Reals, list(facts.real))
                value = _limit_seq_under(expr, n, case_facts, and_(*extra), depth + 1)
                if isinstance(case, BooleanTrue):
                    return value
                pieces.append((value, case))
            return _piecewise(pieces) if pieces else Limit(expr, n, oo, '-')
        if s == -1:
            negative.append(power)
    if negative:
        # b**e = (-1)**e * (-b)**e: the sequence tends to zero when the
        # rest does, and has no limit when the rest has a nonzero one
        magnitude = expr
        for power in negative:
            magnitude = _replaced(magnitude, {power: (-power.base)**power.exp})
        size = _limit_under(magnitude, n, oo, '-', facts, assumptions, depth, _sequence)
        pieces_: list[tuple[Expr, Boolean]] = [(size, true)]
        if isinstance(size, Piecewise):
            pieces_ = [(pair.expr, pair.cond) for pair in size.args]
        return _piecewise([(Integer(0) if v == 0 else Limit(expr, n, oo, '-'), c) for v, c in pieces_])
    return _limit_under(expr, n, oo, '-', facts, assumptions, depth, _sequence)


@evaluating
def series(expr: ExprLike, x: Symbol, x0: ExprLike = 0, n: int = 6, assumptions: Assumptions = None,
           domain: Optional[Set] = None) -> Expr:
    """The series expansion of ``expr`` about ``x0`` with the parameters
    carrying the assumptions.

    Examples
    ========

    >>> from sympy_extras.core import symbols, sqrt
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.assumptions.limits import series
    >>> a, x = symbols('a x')
    >>> series(sqrt(a**2 + x), x, 0, 2, assumptions=a > 0)
    x/(2*a) + a + O(x**2)
    >>> series(sqrt(a**2 + x), x, 0, 2, assumptions=a < 0)
    -x/(2*a) - a + O(x**2)
    >>> series(log(a*x), x, 1, 2, assumptions=a > 0)
    -1 + log(a) + x + O((x - 1)**2, (x, 1))
    """
    expr_ = to_expr(expr)
    x0_ = to_expr(x0)
    facts = _facts(assumptions, Reals if domain is None else domain, expr_.free_symbols | {x})
    abstracted, back = _abstract(expr_, facts, x)
    expansion = abstracted.series(x, x0_, n)
    return _replaced(expansion, back)
