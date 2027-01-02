"""Limits: the unevaluated ``Limit`` and the function ``limit``.

``limit(e, z, z0, dir)`` is the limit of ``e`` as ``z`` goes to ``z0``
from the right (``'+'``), the left (``'-'``) or both (``'+-'``): the
leading term of a meromorphic expression, the leading term of the series
at the point, then Gruntz's algorithm, then heuristics (the limits of the
arguments combined). ``Limit(e, z, z0, dir)`` is the unevaluated node,
evaluated by ``doit``; ``limit`` returns it when nothing finds the limit.

References
==========

.. [1] SymPy Development Team, *SymPy documentation: limits*,
       https://docs.sympy.org/latest/modules/series/series.html#limits
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/series/limits.py (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; the direction is a string argument.
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import Final, Iterable, Mapping, Optional, Union

import mpmath

from .parameters import evaluating
from .basic import Basic, NodePrinter
from .coreerrors import NoLeadingTerm, PoleError, UnknownSignError
from .expr import Expr, ExprLike, as_expr, to_expr
from .kind import Kind, NumberKind
from .logic import Boolean
from .numbers import ComplexInfinity, Float, I, Infinity, Integer, NaN, NegativeInfinity, Number, Rational, nan, oo, zoo
from .sorting import ClassKey
from .symbol import Dummy, Symbol

__all__ = ['Limit', 'limit', 'heuristics']


class _Nesting:
    """How many limits are being computed inside one another."""

    def __init__(self) -> None:
        self.depth: int = 0


_NESTING: Final[_Nesting] = _Nesting()
#: how many quotients simplified by the heuristics are being examined inside one another
_SIMPLIFIED: Final[_Nesting] = _Nesting()


#: whether the rules of :mod:`sympy_extras.series.limitrules` are being applied to the limit asked for
_RULES: Final[_Nesting] = _Nesting()
#: whether a limit of gamma functions of gamma functions is being computed by the usual route (no bounds tried again)
_ENCLOSING: Final[_Nesting] = _Nesting()
#: the seconds of the usual route, then of the bounds, for gamma functions of gamma functions at oo
#: (:meth:`Limit._doit_nested_gammas`; ``settings.time_scale`` multiplies them)
_GAMMA_SECONDS: Final = 10.0
_ENCLOSURE_SECONDS: Final = 40.0


def _is_number(e: Expr, value: int) -> bool:
    return e.is_Number and e == value


def _positive_number(e: Expr) -> bool:
    """``e > 0`` of SymPy for a number (``TypeError`` when undecided)."""
    answer = e.is_extended_positive
    if answer is None:
        raise TypeError("cannot determine truth value of %s > 0" % (e,))
    return answer


# PORTED FROM SYMPY: sympy/series/limits.py:limit
@evaluating
def limit(e: ExprLike, z: Symbol, z0: ExprLike, dir: Union[str, ExprLike] = "+", cases: bool = False) -> Expr:
    """The limit of ``e`` as ``z`` goes to ``z0`` (from the right with
    ``dir='+'``, from the left with ``'-'``, both with ``'+-'``); the
    unevaluated ``Limit`` when it is not found. A number ``dir = d`` off
    the real axis is the limit along ``z0 + d*t`` as ``t -> 0+`` (a
    positive real ``d`` is ``'+'``, a negative one ``'-'``; Mathematica's
    ``Direction -> d`` is ``-d`` here, docs/conventions.md, *Limits in a
    direction of the complex plane*): ``limit(log(x), x, -1, -I)`` is
    ``-I*pi``, from below the cut.

    The limit is the generic one, for the values of the parameters in
    general position, as in SymPy and Mathematica: ``limit(x/(x + b), x,
    0)`` is ``0``, which is wrong at ``b = 0``. With ``cases=True`` the
    isolated values of the parameters at which the limit is another one
    get cases of their own, before the generic value
    (:mod:`sympy_extras.series.limitcases`), each the limit of the
    expression written there; a limit which depends on the sign of a
    real parameter (``x**a`` at ``0``, which raises ``UnknownSignError``
    without it) is split by the signs
    (:func:`sympy_extras.assumptions.limits.limit`), with the
    unevaluated ``Limit`` as the last case when a parameter may be
    complex. With nothing special found, the generic value alone. A
    parameter not known to be real gets, with
    ``settings.complex_special_values``, the exact complex roots of the
    linear and quadratic factors too (``limit(x/(x + a**2 + 1), x, 0,
    cases=True)`` is ``1`` at ``a = I`` and ``a = -I``;
    docs/conventions.md, *Complex isolated values of the parameters*).

    Unevaluated sums, integrals, products and limits in ``z`` are
    evaluated first, ``z`` taken with the sign it has next to ``z0``, or
    taken at the point when ``z`` is a bound (``Integral(sin(s)/s, s, 0,
    x)`` at ``oo`` is the improper integral); when that fails the limit
    stays unevaluated, it raises no error. ``Piecewise`` is replaced by
    the piece which holds next to ``z0``; when that depends on the sign
    of an expression of the parameters, and the limit with it,
    ``UnknownSignError`` is raised, which ``cases=True`` splits; a
    ``Piecewise`` whose conditions are in the parameters only gives the
    ``Piecewise`` of the limits of its pieces, and a condition which mixes
    ``z`` with relations of the parameters is read relation by relation
    (``(x < 1) & (y > 0)`` next to 0 is the case ``y > 0``; see "Limits
    with unevaluated objects, pieces and cuts" in ``docs/conventions.md``).
    ``floor``, ``ceiling``
    and ``frac`` of an argument which tends to a point with parameters
    from one side take their one-sided values at every point:
    ``floor(x + r)`` at ``0`` from the left is ``ceiling(r) - 1``. A
    function whose argument tends with real parameters to a real point
    from off the real axis, where a cut may lie for some of their values
    (``log(r + I*x)`` at ``0`` from the left, ``log(r)`` for ``r > 0``
    and ``log(-r) - I*pi`` for ``r < 0``), raises ``UnknownSignError``
    for the expression whose sign decides, and stays unevaluated when the
    value found is the one from the other side of the cut for every sign
    (docs/conventions.md, *Limits with unevaluated objects, pieces and
    cuts*).

    An integer variable with ``floor``, ``ceiling``, ``frac`` or ``Mod``
    of it and no limit leaves the limit unevaluated: the bounds of the
    function of a real variable are not those of the integers
    (``2*floor(m/2) - m`` is 0 or -1, the function fills ``[-2, 0]``);
    ``limit_seq`` gives the bounds of the terms. So does an expression
    in which Gruntz's algorithm finds no leading term. ``0**g`` tends to
    0 where the real part of ``g`` is positive next to ``z0``, to ``zoo``
    where it is negative (docs/conventions.md, *Integer parts and powers
    of zero in limits*; sympy/sympy#32055 LG6, LG10, LF20).

    ``atan`` of an argument which goes to ``oo`` or ``-oo`` by the sign of
    a real parameter is computed for both signs: one value, or a value
    with ``sign`` (``limit(atan(a*x), x, oo)`` is ``pi*sign(a)/2``, which
    ``cases=True`` splits), or ``UnknownSignError`` when a value is
    infinite (``x*(atan(a*x) - pi/2)``: ``-1/a`` for ``a > 0``, ``-oo``
    for ``a < 0``). A power with an
    oscillating exponent inside a sum (``x**sin(x) - x``), or with a base
    which is not eventually nonnegative (``x**sin(x)`` at ``-oo``), is left
    unevaluated. Gamma functions of gamma functions at ``oo`` and ``-oo``
    are tried between elementary bounds when the usual route has not
    finished within its time (:mod:`sympy_extras.series.enclosures`). See
    docs/conventions.md: *``atan`` of a real parameter times the variable*,
    *Limits with unevaluated objects, pieces and cuts*, *Limits of gamma
    functions of gamma functions*.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, oo
    >>> from sympy_extras.core.limits import limit
    >>> from sympy_extras.functions import cos, exp, sin
    >>> x = Symbol('x')
    >>> limit(sin(x)/x, x, 0), limit(1/x, x, 0, '-'), limit((1 + 1/x)**x, x, oo)
    (1, -oo, E)
    >>> limit((1 - cos(x))/x**2, x, 0), limit(x*exp(-x), x, oo), limit(1/x, x, 0, '+-')
    (1/2, 0, zoo)
    >>> a, b = Symbol('a'), Symbol('b')
    >>> limit(x/(x + b), x, 0), limit(x/(x + b), x, 0, cases=True)
    (0, Piecewise((1, Eq(b, 0)), (0, True)))
    >>> limit(x**a, x, 0, cases=True)
    Piecewise((0, a > 0), (1, Eq(a, 0)), (oo, a < 0), (Limit(x**a, x, 0, dir='+'), True))
    >>> r = Symbol('r', real=True)
    >>> limit(x**r, x, 0, cases=True)
    Piecewise((0, r > 0), (1, Eq(r, 0)), (oo, r < 0))
    >>> from sympy_extras.concrete.expr_with_limits import Sum
    >>> from sympy_extras.functions import factorial, floor, log
    >>> from sympy_extras.functions.elementary.piecewise import Piecewise
    >>> k = Symbol('k', integer=True)
    >>> limit(Sum(x**k/factorial(k), (k, 0, oo)), x, 0), limit(floor(x + r), x, 0, '-')
    (1, ceiling(r) - 1)
    >>> limit(Piecewise((1, x < r), (2, True)), x, 0, '+', cases=True)
    Piecewise((1, r > 0), (2, True))
    >>> from sympy_extras.core import I
    >>> limit(log(x), x, -1, I), limit(log(x), x, -1, -I), limit(exp(1/x), x, 0, I)
    (I*pi, -I*pi, Limit(exp(1/x), x, 0, dir=I))
    """
    return Limit(e, z, z0, dir).doit(deep=False, cases=cases)


def _nonnegative_base(b: Expr, z: Symbol, z0: Expr, dir: str) -> bool:
    """Whether the base ``b`` of a power is not negative near the limit
    point, as far as its limit tells: an infinity ``oo``, a positive
    number, bounds of nonnegative numbers (``sin(x) + 1``), or 0 for a
    base which is nonnegative by the facts on the path."""
    from .accumbounds import AccumBounds
    found = _as_asked(b, z, z0, dir)
    if found is None:
        return False
    if isinstance(found, AccumBounds):
        return found.min.is_extended_nonnegative is True
    if found.is_zero is True:
        t = Dummy('t', positive=True)
        if z0.is_infinite is True:
            path = t if z0.is_extended_positive is True else -t
        else:
            path = z0 - t if dir == '-' else z0 + t
        return as_expr(b.subs(z, path)).is_extended_nonnegative is True
    return found.is_extended_positive is True


def _as_asked(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """The limit of ``e`` with every step of a limit asked for (those of
    the outermost limit: the oscillations, the rules), from inside another
    limit; ``None`` when it is not found or has ``z``."""
    nesting, rules = _NESTING.depth, _RULES.depth
    try:
        _NESTING.depth, _RULES.depth = 0, 0
        found = limit(e, z, z0, dir)
    except (NotImplementedError, ValueError, TypeError, PoleError):
        return None
    finally:
        _NESTING.depth, _RULES.depth = nesting, rules
    return None if isinstance(found, Limit) or found.has(z) else found


def _direction_of_a_number(d: Expr, point: Expr) -> tuple[str, Optional[Expr]]:
    """The side (``'+'``, ``'-'``) of a real direction ``d``, or the
    printed form and ``d`` itself for a direction off the real axis, in
    which a finite ``point`` is approached along ``point + d*t``, ``t ->
    0+``. ``ValueError`` for a direction which is not a nonzero finite
    number, or which is given with an infinite point (the point is its
    direction)."""
    if not d.is_number or d.has(oo, -oo, zoo, nan) or d.is_zero is not False:
        raise ValueError("direction must be one of '+', '-' or '+-', or a nonzero number, not %s" % (d,))
    real = d.is_extended_real
    if real is True:
        positive = d.is_extended_positive
        if positive is None:
            raise ValueError("the sign of the direction %s is not decided" % (d,))
        return ('+' if positive else '-'), None
    if real is None:
        from sympy_extras.functions.elementary.complexes import im
        if im(d).is_zero is not False:
            raise ValueError("the direction %s is not decided to be real or not" % (d,))
    if point.is_infinite is True:
        raise ValueError("a direction off the real axis is for a finite point, not %s" % (point,))
    return str(d), d


def _unevaluated_nodes(e: Basic, z: Symbol) -> list[Expr]:
    """The outermost unevaluated sums, products, integrals and limits of
    ``e`` in which ``z`` is free (Gruntz's algorithm has no mrv set for
    them)."""
    from sympy_extras.concrete.expr_with_limits import ExprWithLimits
    from sympy_extras.integrals.integral import Integral
    found: list[Expr] = []

    def visit(node: Basic) -> None:
        if z not in node.free_symbols:
            return
        if isinstance(node, (ExprWithLimits, Integral, Limit)):
            if node not in found:
                found.append(node)
            return
        for a in node.args:
            visit(a)

    visit(e)
    return found


#: the unevaluated nodes which :func:`_unevaluated_in_the_variable` is evaluating (their values may hold them again,
#: in the case of a ``Piecewise`` where a series is not found to converge)
_EVALUATING: set[Expr] = set()


def _partial_to_infinity(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """The limit of a constant times ``Sum(f, (k, a, z))``, ``Product(f,
    (k, a, z))`` or ``Integral(f, s, a, z)`` with ``f`` and ``a`` free of
    ``z`` at ``z0 = oo``: the series, the infinite product or the improper
    integral to ``oo``, the limit of the partial sums, products or
    integrals by definition (sympy/sympy#6491). ``None`` for another
    expression, or when the series, product or integral is not found or
    is not found to converge."""
    from sympy_extras.concrete.expr_with_limits import Product, Sum
    from sympy_extras.integrals.integral import Integral
    from sympy_extras._timeout import attempt
    from sympy_extras.settings import settings
    if not isinstance(z0, Infinity):
        return None
    constant, rest = e.as_independent(z, as_Add=False)
    infinite: Expr
    if isinstance(rest, (Sum, Product)) and len(rest.limits) == 1 and not rest.function.has(z):
        k, lower, upper = rest.limits[0]
        if upper != z or lower.has(z):
            return None
        infinite = Sum(rest.function, (k, lower, oo)) if isinstance(rest, Sum) \
            else Product(rest.function, (k, lower, oo))
    elif isinstance(rest, Integral) and rest.bounds is not None and not rest.function.has(z):
        lower, upper = rest.bounds
        if upper != z or lower.has(z):
            return None
        infinite = Integral(rest.function, rest.variable, lower, oo)
    else:
        return None
    total = attempt(infinite.doit, settings.timeout, native=True)
    if total is None or total == infinite:
        return None
    # (the series unevaluated where it is not found to converge, a case of a Piecewise: this limit there)
    dropped: dict[Basic, Basic] = {infinite: Integer(0)}
    unevaluated: dict[Basic, Basic] = {infinite: Limit(rest, z, z0, dir)}
    if _unevaluated_nodes(total.xreplace(dropped), z) or total.xreplace(dropped).has(type(infinite)):
        return None
    if isinstance(infinite, Integral) and total.is_finite is not True:
        # (an improper integral which the integrator does not find to converge says nothing of the limit)
        return None
    return constant * as_expr(total.xreplace(unevaluated))


def _unevaluated_in_the_variable(e: Expr, z: Symbol, z0: Expr, dir: str, deep: bool) -> Optional[Expr]:
    """The limit of an expression with unevaluated sums, products,
    integrals or limits in which the variable ``z`` is free (Gruntz's
    algorithm has no mrv set for them: SymPy raises
    ``NotImplementedError``): the nodes evaluated (within the time limit
    of the settings) and the limit of the closed forms; the series, the
    infinite product or the improper integral for the partial sums,
    products or integrals to ``z`` at infinity
    (:func:`_partial_to_infinity`). ``None`` when there is no such node
    or none is evaluated; an unevaluated ``Limit`` when the limit of the
    closed forms is not found.

    ``limit(Sum(x**k/factorial(k), (k, 0, oo)), x, 0)`` (``exp(x)``) and
    ``limit(Integral(sin(s)/s, s, 0, x), x, oo)`` raised
    ``NotImplementedError``; they are 1 and ``pi/2``."""
    from sympy_extras._timeout import attempt
    from sympy_extras.settings import settings
    nodes = [node for node in _unevaluated_nodes(e, z) if node not in _EVALUATING]
    if not nodes:
        return None
    at_infinity = _partial_to_infinity(e, z, z0, dir)
    if at_infinity is not None:
        return at_infinity
    rule: dict[Basic, Basic] = {}
    # (the variable with the sign it has next to z0: the integral of exp(-x*s) over (0, oo) is 1/x for x > 0, the
    # inner limit of x**y at 0 is 0 for y > 0)
    signed = _signed_variable(z, z0, dir)
    for node in nodes:
        written = as_expr(node._xreplace_evaluated({z: signed}))
        done = attempt(written.doit, settings.timeout, native=True)
        if done is None or done == written or (isinstance(done, Limit) and done.has(signed)):
            continue
        rule[node] = as_expr(done._xreplace_evaluated({signed: z}))
    if not rule:
        return None
    replaced = as_expr(e._xreplace_evaluated(rule))
    _EVALUATING.update(nodes)
    try:
        return Limit(replaced, z, z0, dir)._doit_with_rules(deep)
    except NotImplementedError as error:
        if _depends_on_a_sign(error):
            raise
        return Limit(e, z, z0, dir)
    except (ValueError, TypeError, PoleError):
        return Limit(e, z, z0, dir)
    finally:
        _EVALUATING.difference_update(nodes)


def _signs_undecided(value: Expr) -> bool:
    """Whether the limit ``value`` holds a sign which its parameters
    decide: a power of ``oo`` or of 0 with a parameter in the exponent
    (``oo**t``, ``0**t``), or ``sign(u)`` and ``oo*u`` for an expression
    ``u`` of real parameters (``oo*sign(t)``; for complex ones they are a
    direction, not cases)."""
    from sympy_extras.functions.elementary.complexes import Sign
    from .mul import Mul
    from .power import Pow
    infinities = (Infinity, NegativeInfinity, ComplexInfinity)
    for node in value.atoms(Pow):
        if isinstance(node, Pow) and node.exp.free_symbols and (
                isinstance(node.base, infinities) or (node.base.is_zero is True and node.base.is_number)):
            return True
    for node in value.atoms(Sign):
        if isinstance(node, Sign) and node.free_symbols and all(s.is_extended_real for s in node.free_symbols):
            return True
    for node in value.atoms(Mul):
        if isinstance(node, Mul) and any(isinstance(a, infinities) for a in node.args) and node.free_symbols \
                and all(s.is_extended_real for s in node.free_symbols):
            return True
    return False


def _two_sided(whole: Limit, right: Expr, left: Expr) -> Expr:
    """The limit from both sides of the limits ``right`` and ``left``
    from the two sides: their common value, ``zoo`` for two infinities,
    ``whole`` (the unevaluated limit) when one side is not found;
    ``ValueError`` when they differ."""
    if isinstance(right, Limit) or isinstance(left, Limit):
        # (one side not found is no proof that the sides differ: limit(x*loggamma(1/x), x, 0, '+-') raised
        # "The limit does not exist" with the unevaluated limit from the left in the message; SymPy too)
        return whole
    if right == left:
        return left
    if right.is_infinite is True and left.is_infinite is True:
        return zoo
    raise ValueError("The limit does not exist since left hand limit = %s and right hand limit = %s"
                     % (left, right))


def _conditions_in_the_variable(e: Basic, z: Symbol) -> bool:
    """Whether ``e`` has a ``Piecewise`` with ``z`` in a condition."""
    from sympy_extras.functions.elementary.piecewise import Piecewise
    return any(isinstance(node, Piecewise) and any(z in pair.cond.free_symbols for pair in node.args)
               for node in e.atoms(Piecewise))


def _sign_of_a_number(error: Exception) -> bool:
    """Whether the expression whose sign ``error`` asks for (its text
    after "sign of") has no symbols."""
    from .parsing import ParseUnsupported, parse
    text = str(error)
    at = text.find('sign of ')
    if at < 0:
        return False
    try:
        e = parse(text[at + len('sign of '):].strip())
    except (ParseUnsupported, ValueError, TypeError, SyntaxError, NameError):
        return False
    return isinstance(e, Expr) and not e.free_symbols


def _depends_on_a_sign(error: Exception) -> bool:
    """Whether ``error`` says that the limit depends on the sign of an
    expression (``UnknownSignError``, Gruntz's "Result depends on the sign
    of ..."), which ``cases=True`` splits."""
    return isinstance(error, UnknownSignError) or 'depends on the sign' in str(error)


class _SignNeeded(Exception):
    """Whether a condition holds next to the limit point depends on the
    sign of ``expression``, an expression of the parameters."""

    def __init__(self, expression: Expr) -> None:
        Exception.__init__(self, str(expression))
        self.expression: Final[Expr] = expression


def _signed_variable(z: Symbol, z0: Expr, dir: str) -> Symbol:
    """A dummy for ``z`` with the sign it has next to the real point
    ``z0`` on the side ``dir`` (and its other assumptions: integer);
    ``z`` itself when the point is not real or the sign is not known."""
    if _has_sign(z) or dir not in ('+', '-'):
        return z
    positive: Optional[bool] = None
    if isinstance(z0, Infinity):
        positive = True
    elif isinstance(z0, NegativeInfinity):
        positive = False
    elif z0.is_zero is True:
        positive = dir == '+'
    elif z0.is_extended_positive is True:
        positive = True
    elif z0.is_extended_negative is True:
        positive = False
    if positive is None:
        return z
    if z.is_integer is True:
        return Dummy(z.name, integer=True, positive=True) if positive else Dummy(z.name, integer=True, negative=True)
    return Dummy(z.name, positive=True) if positive else Dummy(z.name, negative=True)


def _condition_near(condition: Basic, z: Symbol, z0: Expr, dir: str) -> Optional[bool]:
    """Whether ``condition`` holds at every point next to ``z0`` on the
    side ``dir`` (``None`` when this is not decided): a relation by the
    limit of the sign of the difference of its sides, which is that of
    their limits where these differ (``x < a`` is false next to ``oo``,
    ``Abs(x) < 1`` true next to 0) and that of the leading term where they
    are the same (``x > 0`` true next to 0 from the right).
    :class:`_SignNeeded` when that limit is the sign of an expression of
    the parameters (``x < t`` next to 0)."""
    from sympy_extras.functions.elementary.complexes import Sign, sign
    from .logic import And, BooleanFalse, BooleanTrue, Not, Or
    from .relational import Eq, Ge, Gt, Le, Lt, Ne, Relational
    if isinstance(condition, BooleanTrue):
        return True
    if isinstance(condition, BooleanFalse):
        return False
    if z not in condition.free_symbols:
        return None
    if isinstance(condition, (And, Or)):
        values = [_condition_near(a, z, z0, dir) for a in condition.args]
        if isinstance(condition, And):
            return False if False in values else True if all(v is True for v in values) else None
        return True if True in values else False if all(v is False for v in values) else None
    if isinstance(condition, Not):
        inner = _condition_near(condition.args[0], z, z0, dir)
        return None if inner is None else not inner
    if not isinstance(condition, Relational):
        return None
    difference = condition.lhs - condition.rhs
    if difference.is_extended_real is False:
        return None
    try:
        found = limit(sign(difference), z, z0, dir)
    except (NotImplementedError, ValueError, TypeError, PoleError):
        return None
    if not (isinstance(found, Integer) and found.p in (-1, 0, 1)):
        coefficient, rest = found.as_coeff_Mul()
        if isinstance(rest, Sign) and rest.free_symbols and coefficient in (Integer(1), Integer(-1)) \
                and not isinstance(condition, (Eq, Ne)):
            # (x < t next to 0: the sign of -t; an equation which holds there at isolated values of the
            # parameters, Eq(exp(a/x), 1) next to oo at a = 0, is left to the series: the limit stays)
            raise _SignNeeded(as_expr(rest.args[0]))
        return None
    s = found.p
    if isinstance(condition, Lt):
        return s < 0
    if isinstance(condition, Le):
        return s <= 0
    if isinstance(condition, Gt):
        return s > 0
    if isinstance(condition, Ge):
        return s >= 0
    if isinstance(condition, Eq):
        return s == 0
    if isinstance(condition, Ne):
        return s != 0
    return None


def _condition_near_with_parameters(condition: Boolean, z: Symbol, z0: Expr, dir: str) -> Optional[Boolean]:
    """``condition`` next to ``z0`` on the side ``dir``: each relation
    with ``z`` replaced by whether it holds there (:func:`_condition_near`)
    and the relations of the parameters alone kept, so that ``(x < 1) &
    (y > 0)`` next to 0 is ``y > 0``; ``None`` when a relation with ``z``
    is not decided or a part with ``z`` is not a relation.
    ``limit(Piecewise((sin(x)/x, (x < 1) & (y > 0) & (z > 0)), (x,
    True)), x, 0)`` was 0, the limit of the last piece, for every ``y``
    and ``z`` (sympy/sympy#32181 PC12)."""
    from .logic import And, BooleanFalse, BooleanTrue, Not, Or, and_, false, not_, or_, true
    from .relational import Relational
    if isinstance(condition, (BooleanTrue, BooleanFalse)) or z not in condition.free_symbols:
        return condition
    if isinstance(condition, (And, Or, Not)):
        parts: list[Boolean] = []
        for a in condition.args:
            if not isinstance(a, Boolean):
                return None
            near = _condition_near_with_parameters(a, z, z0, dir)
            if near is None:
                return None
            parts.append(near)
        if isinstance(condition, Not):
            return not_(parts[0])
        return and_(*parts) if isinstance(condition, And) else or_(*parts)
    if isinstance(condition, Relational):
        holds = _condition_near(condition, z, z0, dir)
        if holds is None:
            return None
        return true if holds else false
    return None


def _cases_of_the_parameters(e: Expr, z: Symbol) -> Optional[Expr]:
    """``e`` as one ``Piecewise`` (``piecewise_fold``) when it has a
    ``Piecewise`` with ``z`` in its pieces and conditions on the
    parameters only, whose limit is the ``Piecewise`` of the limits of the
    pieces; ``None`` otherwise."""
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise_fold
    if not any(isinstance(node, Piecewise) and node.has(z)
               and not any(z in pair.cond.free_symbols for pair in node.args) for node in e.atoms(Piecewise)):
        return None
    folded = piecewise_fold(e)
    if not isinstance(folded, Piecewise) or len(folded.args) < 2 \
            or any(z in pair.cond.free_symbols or pair.expr.has(Piecewise) for pair in folded.args):
        return None
    return folded


def _rounded_at_parameters(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """``e`` with its ``floor``, ``ceiling`` and ``frac`` of a real
    argument ``a`` which tends to a point ``a0`` with parameters from one
    side written by their values next to ``z0``, which hold for every
    ``a0``: from below ``floor(a) = ceiling(a0) - 1`` and ``ceiling(a) =
    ceiling(a0)``, from above ``floor(a) = floor(a0)`` and ``ceiling(a) =
    floor(a0) + 1``, and ``frac(a) = a - floor(a)``. ``None`` when there
    is no such function. The limit of ``floor(x + t)`` at 0 from the left
    was ``floor(t)``, which is ``t`` at an integer ``t``, where the limit
    is ``t - 1``."""
    from sympy_extras.functions.elementary.complexes import sign
    from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac, ceiling, floor
    real = Dummy('x', real=True)
    rules: dict[Basic, Basic] = {}
    for node in e.atoms(Floor, Ceiling, Frac):
        if not isinstance(node, (Floor, Ceiling, Frac)) or not node.has(z):
            continue
        a = as_expr(node.args[0])
        if as_expr(a.subs(z, real)).is_extended_real is not True:
            continue
        try:
            a0 = limit(a, z, z0, dir)
            if isinstance(a0, Limit) or a0.has(z) or a0.is_extended_real is not True or a0.is_finite is not True:
                continue
            side = limit(sign(a - a0), z, z0, dir)
        except (NotImplementedError, ValueError, TypeError, PoleError):
            continue
        if not (isinstance(side, Integer) and side.p in (-1, 1)):
            # the side from which the argument comes is the sign of an expression of real parameters (a*x at 0 from
            # the right: sign(a)): the limit depends on it, which cases=True splits (it raised "Not sure of the side
            # from which _w*a tends to 0", which the cases did not split)
            undecided = _sign_argument(side)
            if undecided is not None:
                raise UnknownSignError("Not sure of sign of %s" % (undecided,))
            continue
        if not a0.free_symbols:
            continue  # (the series has the rules of a number)
        below = floor(a0) if side.p == 1 else ceiling(a0) - 1
        if isinstance(node, Floor):
            rules[node] = below
        elif isinstance(node, Ceiling):
            rules[node] = floor(a0) + 1 if side.p == 1 else ceiling(a0)
        else:
            rules[node] = a - below
    if not rules:
        return None
    return as_expr(e._xreplace_evaluated(rules))


def _sign_argument(side: Expr) -> Optional[Expr]:
    """``u`` for ``side = sign(u)`` or ``-sign(u)`` with ``u`` an
    expression of real parameters; ``None`` otherwise."""
    from sympy_extras.functions.elementary.complexes import Sign
    for candidate in (side, -side):
        if isinstance(candidate, Sign):
            u = as_expr(candidate.args[0])
            if u.free_symbols and all(s.is_extended_real is True for s in u.free_symbols):
                return u
    return None


def _same_whatever_the_sign(e: Expr, node: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """A piece of the ``Piecewise`` ``node`` of ``e`` with which ``e`` has
    the same limit as with each of the others, when which of them holds
    next to ``z0`` depends on the sign of an expression of the parameters
    (so that the limit does not); ``None`` otherwise."""
    from sympy_extras.functions.elementary.piecewise import Piecewise
    if not isinstance(node, Piecewise):
        return None
    common: Optional[Expr] = None
    for pair in node.args:
        try:
            found = limit(as_expr(e._xreplace_evaluated({node: pair.expr})), z, z0, dir)
        except (NotImplementedError, ValueError, TypeError, PoleError):
            return None
        if isinstance(found, Limit) or (common is not None and found != common):
            return None
        common = found
    return node.args[0].expr if common is not None else None


def _piecewise_near(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """``e`` with each ``Piecewise`` whose conditions have the variable
    ``z`` written as the piece which holds next to ``z0`` on the side
    ``dir`` (:func:`_condition_near`; the conditions on the parameters
    only are kept as cases); ``None`` when there is none or no piece is
    decided. ``limit(Piecewise((x, x < a), (x**2, True)), x, oo)`` raised
    an invalid comparison of ``zoo``. ``UnknownSignError`` when the piece
    which holds depends on the sign of an expression of the parameters
    and the limit with it too (``Piecewise((1, x < t), (2, True))`` next to
    0: 1 for ``t > 0``, 2 for ``t <= 0``, where the limit was 2)."""
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    from .logic import BooleanFalse, BooleanTrue
    rules: dict[Basic, Basic] = {}

    def visit(node: Basic) -> None:
        if z not in node.free_symbols:
            return
        if isinstance(node, Piecewise) and any(z in pair.cond.free_symbols for pair in node.args):
            pieces: list[tuple[Expr, Boolean]] = []
            decided = False
            for pair in node.args:
                if z not in pair.cond.free_symbols:
                    pieces.append((pair.expr, pair.cond))
                    if isinstance(pair.cond, BooleanTrue):
                        decided = True
                        break
                    continue
                try:
                    near = _condition_near_with_parameters(pair.cond, z, z0, dir)
                except _SignNeeded as needed:
                    piece = _same_whatever_the_sign(e, node, z, z0, dir)
                    if piece is not None:
                        rules[node] = piece
                        return
                    raise UnknownSignError("Not sure of sign of %s" % (needed.expression,))
                if near is None:
                    break
                if isinstance(near, BooleanFalse):
                    continue
                pieces.append((pair.expr, near))
                if isinstance(near, BooleanTrue):
                    decided = True
                    break
            else:
                # every condition decided next to z0, those on the parameters kept as cases
                decided = bool(pieces)
            if decided:
                rules[node] = piecewise(*pieces)
                return
            for pair in node.args:
                visit(pair.expr)
            return
        for a in node.args:
            visit(a)

    visit(e)
    if not rules:
        return None
    return as_expr(e._xreplace_evaluated(rules))


#: the sums which :func:`heuristics` is taking the limit of as products of their factors
_FACTORING: set[tuple[Expr, Symbol, Expr, str]] = set()


# PORTED FROM SYMPY: sympy/series/limits.py:heuristics
def heuristics(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """The limit from the limits of the arguments (``None`` when they do
    not decide it)."""
    from .add import Add
    from .exprtools import factor_terms
    from .accumbounds import AccumBounds
    from .function import AppliedUndef, Application, DefinedFunction
    from .mul import Mul
    from .power import Pow
    from sympy_extras.functions.elementary._bounds import function_of_bounds
    from sympy_extras.functions.elementary.exponential import Exp, exp
    from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan
    rv: Optional[Expr] = None
    if isinstance(z0, Infinity):
        # (an integer z in a dummy without that assumption, which 1/z has not: sin(pi/z) became sin(pi*z) = 0,
        # so that the limit of m*sin(pi/m) for an integer m was 0, not pi)
        inverse = z
        if z.is_integer is True:
            inverse = Dummy(z.name, positive=True) if z.is_positive is True else Dummy(z.name)
        found = limit(e.subs(z, 1 / inverse), inverse, Integer(0), "+")
        if isinstance(found, Limit):
            return None
        rv = found
    elif isinstance(e, (Mul, Add, Pow)) or (isinstance(e, Application) and not isinstance(e, AppliedUndef)):
        r: list[Expr] = []
        from sympy_extras.polys.rationaltools import together
        if isinstance(e, Mul) and _has_waves(e, z):
            swung = _infinity_times_both_signs(e, z, z0, dir)
            if swung is not None:
                return swung
        for a in e.args:
            if not isinstance(a, Expr):
                return None
            lim = limit(a, z, z0, dir)
            if isinstance(lim, (Infinity, NegativeInfinity)) and isinstance(e, (Sin, Cos, Tan, Cot, Sec, Csc)) \
                    and leaves_the_real_axis(a, z, z0, dir):
                # (cos(log(x)) at 0 from the left: the values cos(log(-x) + I*pi); a bound of the modulus, for the
                # products with a function which vanishes)
                bound = wave_bound(e, z, z0, dir)
                return None if bound is None else AccumBounds(-bound, bound)
            if isinstance(lim, AccumBounds) and isinstance(e, DefinedFunction):
                # (bounds with an infinite end too: atan(x*sin(x)) accumulates on atan(AccumBounds(-oo, oo)))
                over = function_of_bounds(type(e), (lim,)) if len(e.args) == 1 else None
                if over is None and isinstance(e, Exp):
                    over = exp(lim)
                if over is not None:
                    return over
            if lim.has(oo) and lim.is_finite is None:
                if isinstance(e, Add):
                    m = factor_terms(e)
                    if not isinstance(m, Mul):  # together then
                        m = together(m)
                    if not isinstance(m, Mul):  # factor when the others failed
                        m = e.factor()
                    if isinstance(m, Mul):
                        # not SymPy's, which goes round without end: the product m has no limit by its
                        # factors, ratsimp below expands it into this sum again, whose limit factors it
                        # again (log(n)*(Abs(sin(1/n)) - Abs(sin(1 + 1/n))) at 0; limit_seq of
                        # Abs(sin(n))*log(n)/n did not return)
                        key = (e, z, z0, dir)
                        if key in _FACTORING:
                            return None
                        _FACTORING.add(key)
                        try:
                            return heuristics(m, z, z0, dir)
                        finally:
                            _FACTORING.discard(key)
                    return None
                return None
            if isinstance(lim, Limit):
                return None
            if isinstance(lim, NaN):
                return None
            r.append(lim)
        if sum(1 for b in r if b.has(AccumBounds)) >= 2:
            if isinstance(e, Add):
                # (the exact bounds when the terms are written in one phase: sin(1/x) + cos(1/x) at 0)
                from sympy_extras.series.oscillation import oscillation_limit
                exact = oscillation_limit(e, z, z0, dir)
                if exact is not None:
                    return exact
            # the bounds of two arguments combined as if they were independent: a bound of the values, not the
            # values on which the expression accumulates (the oscillations may cancel: x*(Si(x) - pi/2) + cos(x)
            # at oo had AccumBounds(-2, 2), the limit is 0; sin(x) + cos(x) accumulates on [-sqrt(2), sqrt(2)])
            return None
        if r and isinstance(e, Pow) and len(r) == 2 and r[1].is_zero is True \
                and (r[0].is_zero is True or r[0].is_infinite is True or r[0].has(oo)):
            # not SymPy's: oo**0 and 0**0 are 1 by evaluation, no limit: lucas(1/z)**z at 0, and so the limit
            # of lucas(n)**(1/n) at oo, was 1 for GoldenRatio (SymPy has the same)
            return None
        if r:
            rebuilt = e._evaluated(tuple(r))
            rv = as_expr(rebuilt)
            if _function_at_infinity(rv):
                return None  # (zeta(-oo) is no value: limit(zeta(1/x), x, 0, '+-') raised "does not exist" with it)
            if isinstance(e, DefinedFunction) and isinstance(rv, type(e)):
                if any(isinstance(b, AccumBounds) for b in r):
                    return None  # (besselj(0, AccumBounds(-1, 1)))
                # the node at a singular point is no finite constant: jn(s, 0), by which x*jn(s, x) had the limit 0
                near = e._evaluated(tuple(b if a == b else b + z for a, b in zip(e.args, r)))
                if isinstance(near, DefinedFunction) and near._regular_form(z) is not None:
                    return None
            if isinstance(rv, NaN) and isinstance(e, Mul) and any(isinstance(rr, AccumBounds) for rr in r):
                # the bounds apart, the limit of the rest simplified
                r2: list[Expr] = []
                e2: list[Expr] = []
                for ii, rval in enumerate(r):
                    if isinstance(rval, AccumBounds):
                        r2.append(rval)
                    else:
                        arg_ii = e.args[ii]
                        if isinstance(arg_ii, Expr):
                            e2.append(arg_ii)
                if e2:
                    from .mul import mul
                    e3 = mul(*e2).simplify()
                    lim3 = limit(e3, z, z0, dir)
                    rv = lim3 * mul(*r2)
            if isinstance(rv, NaN):
                from sympy_extras.polys.polyerrors import PolynomialError
                from sympy_extras.simplify.ratsimp import ratsimp
                try:
                    rat_e = ratsimp(e)
                except PolynomialError:
                    return None
                if isinstance(rat_e, NaN) or rat_e == e or _SIMPLIFIED.depth >= 3:
                    # (the simplified quotients of (airyai(sqrt(x)) - c)/sqrt(x), c another form of airyai(0),
                    # were simplified again without end)
                    return None
                before = _SIMPLIFIED.depth
                try:
                    _SIMPLIFIED.depth = before + 1
                    return limit(rat_e, z, z0, dir)
                finally:
                    _SIMPLIFIED.depth = before
    return rv


#: the distances from the point at which :func:`_values_are_noise` evaluates (those of
#: :func:`sympy_extras.series.branchcuts.contradicted`) and its two precisions (bits)
_NOISE_DISTANCES: Final = ((307, 10), (1003, 10), (3027, 10), (10004, 10))
_NOISE_PRECISIONS: Final = (160, 400)


def _values_are_noise(e: Expr, z: Symbol, z0: Expr, dir: str) -> bool:
    """Whether the values of ``e`` on the way to ``z0`` which the check of
    :func:`~sympy_extras.series.branchcuts.contradicted` compares with a
    limit are rounding noise: at some of its points the values at 160 and
    400 bits differ by more than a millionth of their size (``erf(z) - 1``
    at ``z = 1000*exp(I*pi/8)`` is below ``10**-400000``, and ``1 - 1`` at
    both precisions, a different noise at each). Values which agree, or
    which cannot be computed, are no noise (the check stands)."""
    from .evalf import numeric_value
    infinite = isinstance(z0, (Infinity, NegativeInfinity))
    for numerator, denominator in _NOISE_DISTANCES:
        distance = Rational(numerator, denominator)
        point: Expr
        if infinite:
            point = distance if isinstance(z0, Infinity) else -distance
        else:
            point = z0 + 1/distance if dir == '+' else z0 - 1/distance
        at = as_expr(e.subs(z, point))
        try:
            low, high = (numeric_value(at, prec) for prec in _NOISE_PRECISIONS)
        except (ValueError, ZeroDivisionError, OverflowError, NotImplementedError, TypeError, RecursionError):
            return False
        if low is None or high is None or not (mpmath.isfinite(low) and mpmath.isfinite(high)):
            return False
        if abs(high - low) > abs(high)/10**6:
            return True
    return False


def _zoo_times_zero(e: Expr, z: Symbol) -> bool:
    """Whether ``e`` is ``zoo`` times a function of ``z`` which cancels to 0."""
    from .mul import Mul, mul
    if not (isinstance(e, Mul) and any(isinstance(a, ComplexInfinity) for a in e.args)):
        return False
    rest = mul(*[a for a in e.args if isinstance(a, Expr) and not isinstance(a, ComplexInfinity)])
    if not rest.has(z):
        return False
    try:
        return rest.cancel() == 0
    except (ValueError, TypeError, NotImplementedError):
        return False


class Limit(Expr):
    """The unevaluated limit of ``e`` as ``z`` goes to ``z0``.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, oo
    >>> from sympy_extras.core.limits import Limit
    >>> from sympy_extras.functions import sin
    >>> x = Symbol('x')
    >>> Limit(sin(x)/x, x, 0), Limit(sin(x)/x, x, 0).doit(), Limit(1/x, x, oo).args
    (Limit(sin(x)/x, x, 0, dir='+'), 1, (1/x, x, oo, -))
    """

    __slots__ = ('_expr', '_z', '_z0', '_dir', '_cdir')

    def __init__(self, e: ExprLike, z: Symbol, z0: ExprLike, dir: Union[str, ExprLike] = "+") -> None:
        self._expr: Final[Expr] = to_expr(e)
        point = to_expr(z0)
        if isinstance(dir, Symbol):
            # the direction as the node stores it among its arguments (as SymPy's Limit does), so that
            # ``e.func(*e.args)`` and the tree printed by ``srepr`` rebuild the limit (they raised ValueError)
            dir = dir.name
        complex_direction: Optional[Expr] = None
        if not isinstance(dir, str):
            # a number: the point is approached along z0 + dir*t, t -> 0+ (a real one is a side)
            dir, complex_direction = _direction_of_a_number(to_expr(dir), point)
        if isinstance(point, Infinity) or point == I * oo:
            dir = "-"
        elif isinstance(point, NegativeInfinity) or point == I * (-oo):
            dir = "+"
        if point.has(z):
            raise NotImplementedError("Limits approaching a variable point are not supported (%s -> %s)"
                                      % (z, point))
        if complex_direction is None and dir not in ('+', '-', '+-'):
            raise ValueError("direction must be one of '+', '-' or '+-', or a nonzero number, not %s" % dir)
        self._z: Final[Symbol] = z
        self._z0: Final[Expr] = point
        self._dir: Final[str] = dir
        #: the direction ``d`` of an approach along ``z0 + d*t``, ``t -> 0+``, off the real axis (``None`` for
        #: the sides ``'+'``, ``'-'`` and ``'+-'``; ``_dir`` is then its printed form)
        self._cdir: Final[Optional[Expr]] = complex_direction
        Basic.__init__(self)

    def _direction_argument(self) -> Union[str, Expr]:
        """The direction as the constructor takes it."""
        return self._dir if self._cdir is None else self._cdir

    @property
    def args(self) -> tuple[Basic, ...]:
        return (self._expr, self._z, self._z0, Symbol(self._dir) if self._cdir is None else self._cdir)

    @property
    def expr(self) -> Expr:
        return self._expr

    @property
    def variable(self) -> Symbol:
        return self._z

    @property
    def point(self) -> Expr:
        return self._z0

    @property
    def direction(self) -> str:
        """``'+'``, ``'-'``, ``'+-'``, or the printed form of a direction off the real axis
        (:attr:`complex_direction`)."""
        return self._dir

    @property
    def complex_direction(self) -> Optional[Expr]:
        """The number ``d`` of an approach along ``z0 + d*t``, ``t -> 0+``, which is not real; ``None`` for the
        sides of the real axis."""
        return self._cdir

    @property
    def kind(self) -> Kind:
        return NumberKind

    @classmethod
    def class_key(cls) -> ClassKey:
        return (5, 0, 'Limit')

    @property
    def free_symbols(self) -> set[Symbol]:
        symbols = set(self._expr.free_symbols)
        symbols.discard(self._z)
        return symbols | self._z0.free_symbols

    @property
    def bound_symbols(self) -> tuple[Symbol, ...]:
        return (self._z,)

    def _rename_bound(self, rule: Mapping[Basic, Basic]) -> Basic:
        variable = rule.get(self._z, self._z)
        assert isinstance(variable, Symbol)
        return Limit(as_expr(self._expr._xreplace_evaluated(rule)), variable, self._z0, self._direction_argument())

    def _scopes(self) -> Iterable[tuple[Basic, frozenset[Symbol]]]:
        bound = frozenset((self._z,))
        return [(self._expr, bound), (self._z, bound), (self._z0, frozenset())]

    def _subs_partial(self, old: Basic, new: Basic) -> Optional[Basic]:
        # (a value in place of the variable, which is bound, raised TypeError)
        return self if old == self._z and not isinstance(new, Symbol) else None

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        e, z, z0, d = args
        if not (isinstance(e, Expr) and isinstance(z, Symbol) and isinstance(z0, Expr) and isinstance(d, Expr)):
            raise TypeError("a limit of an expression is expected")
        return Limit(e, z, z0, d.name if isinstance(d, Symbol) else d)

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        return self._rebuild(args)

    def _eval_facts(self) -> dict[str, bool]:
        return {}

    def _sympystr(self, printer: NodePrinter) -> str:
        if self._cdir is not None:
            return "Limit(%s, %s, %s, dir=%s)" % (printer.doprint(self._expr), printer.doprint(self._z),
                                                  printer.doprint(self._z0), printer.doprint(self._cdir))
        return "Limit(%s, %s, %s, dir='%s')" % (printer.doprint(self._expr), printer.doprint(self._z),
                                                printer.doprint(self._z0), self._dir)

    # PORTED FROM SYMPY: sympy/series/limits.py:Limit.pow_heuristics
    def pow_heuristics(self, e: Expr) -> Optional[Expr]:
        from .power import Pow
        from sympy_extras.functions.elementary.exponential import exp, log
        if not isinstance(e, Pow):
            return None
        z, z0 = self._z, self._z0
        b1, e1 = e.base, e.exp
        if b1.is_zero is True:
            # 0**g: 0 where re(g) > 0, zoo where re(g) < 0, by the limit of g and the side from which it comes
            # to 0 (not SymPy's exp(limit(g*log(0))), which is exp(Limit(zoo*x, ...)) and nan here; its limit
            # of 0**x at 1 was that, sympy/sympy#32055 LF20)
            return _zero_to_the(e1, z, z0, self._dir)
        if not b1.has(z):
            return exp(limit(e1 * log(b1), z, z0, self._dir))
        ex_lim = limit(e1, z, z0)
        base_lim = limit(b1, z, z0)
        if _is_number(base_lim, 1):
            if isinstance(ex_lim, (Infinity, NegativeInfinity)):
                return exp(limit(e1 * (b1 - 1), z, z0))
        if isinstance(base_lim, NegativeInfinity) and isinstance(ex_lim, Infinity):
            return zoo
        return None

    # PORTED FROM SYMPY: sympy/series/limits.py:Limit.doit
    @evaluating
    def doit(self, deep: bool = True, cases: bool = False) -> Expr:
        """The limit (the node itself when it is not found); with
        ``cases=True`` the cases of the isolated values of the parameters
        at which it is another one (:func:`limit`)."""
        if self._cdir is not None:
            return self._doit_in_direction(deep, cases)
        if cases:
            return self._doit_with_cases(deep)
        if _zoo_times_zero(self._expr, self._z):
            # zoo times a function which cancels to 0 is nan at every point (the case c = 1 of
            # sympy/sympy#5172, a quotient 0/0, was searched for two minutes and left unevaluated)
            return nan
        if _NESTING.depth == 0 and _RULES.depth == 0:
            _RULES.depth = 1
            try:
                return self._doit_with_rules(deep)
            finally:
                _RULES.depth = 0
        from .accumbounds import AccumBounds
        # (the value is restored, not decremented: a time limit may end the computation between any two steps)
        outside = _NESTING.depth
        try:
            _NESTING.depth = outside + 1
            if _NESTING.depth == 1:
                # Min and Max of real arguments with Abs: Gruntz's algorithm has no mrv set for a function of
                # several arguments (limit(Min(x, x**2, x**3), x, 0) raised NotImplementedError, as in SymPy:
                # sympy/sympy#30586)
                without = _min_max_as_abs(self._expr, self._z)
                if without is not None:
                    through = limit(without, self._z, self._z0, self._dir)
                    # bounds of the rewritten form are found term by term, so they can be looser than
                    # those of the Min or Max itself (Max(0, sin(x)) at oo: AccumBounds(-1/2, 1), not
                    # AccumBounds(0, 1)): those go to the general code below, and so does a sum of bounds which
                    # is refused (the parts of Max(0, sin(x)) both oscillate)
                    if not through.has(AccumBounds) \
                            and not (isinstance(through, Limit) and _has_waves(self._expr, self._z)):
                        return self if isinstance(through, Limit) or through.has(self._z) else through
            if _NESTING.depth == 1 and self._dir != '+-':
                from sympy_extras.series.branchcuts import limit_on_cut
                on_cut = limit_on_cut(self._expr, self._z, self._z0, self._dir)
                if on_cut is not None:
                    return on_cut
                if self._z.is_integer is True:
                    kept = _without_reciprocal_gammas(self._expr, self._z, self._z0)
                    if kept != self._expr:
                        return limit(kept, self._z, self._z0, self._dir)
                fewer = _fractional_parts_cancelled(self._expr, self._z)
                if fewer is not None:
                    # (floor(x) - x + frac(x) is 0: its limit was AccumBounds(-1, 1), the sum of the bounds of the
                    # terms)
                    return limit(fewer, self._z, self._z0, self._dir)
                parts = _rounded_parts(self._expr, self._z, self._z0, self._dir)
                if parts is not None:
                    if parts[0] is None:
                        return self
                    through = limit(parts[0], parts[1], Integer(0), '+')
                    return self if isinstance(through, Limit) or through.has(parts[1]) else through
                if self._z.is_integer is not True:
                    from sympy_extras.series.reflection import reflected
                    other = reflected(self._expr, self._z, self._z0, self._dir)
                    if other is None:
                        return self
                    if other != self._expr:
                        moved = Limit(other, self._z, self._z0, self._dir)
                        try:
                            through = moved._doit_with_waves(deep) if _has_waves(other, self._z) \
                                else moved._doit_or_rewrite(deep, True)
                        except (NotImplementedError, ValueError, PoleError):
                            return self
                        return self if isinstance(through, Limit) or through.has(self._z) else through
            if _NESTING.depth == 1 and self._z.is_integer is True and self._z0.is_infinite is True \
                    and _periodic_waves(self._expr, self._z):
                # a wave of a rational multiple of pi in an integer variable takes finitely many values, which are
                # not those of the phase over a period (sin(pi*n/3)**2 at oo is 0 or 3/4, its limit was
                # AccumBounds(0, 1)): the bounds of the terms by their residue classes
                return self._doit_as_a_sequence()
            if _NESTING.depth == 1 and _ENCLOSING.depth == 0 and self._z0.is_infinite is True \
                    and self._z0.is_extended_real is True:
                from sympy_extras.series.enclosures import nested_gamma_functions
                if nested_gamma_functions(self._expr, self._z):
                    return self._doit_nested_gammas(deep)
            if _NESTING.depth == 1 and _has_waves(self._expr, self._z) and self._dir != '+-':
                found = self._doit_with_waves(deep)
            else:
                try:
                    found = self._doit_or_rewrite(deep, _NESTING.depth == 1)
                except RecursionError:
                    if _NESTING.depth > 1:
                        raise
                    return self  # (the series of catalan(x - 2) asks for this limit again)
                except (NotImplementedError, PoleError) as error:
                    if _NESTING.depth > 1 or self._dir == '+-' or isinstance(error, UnknownSignError):
                        raise
                    waved = self._doit_with_exponential_waves()
                    if waved is None:
                        raise
                    found = waved
            if _NESTING.depth == 1 and isinstance(found, Limit) and self._dir != '+-':
                # Bessel functions at infinity in the waves of Hankel's expansions (sqrt(x)*besselj(0, x) at oo
                # accumulates on [-sqrt(2/pi), sqrt(2/pi)]; it stayed unevaluated)
                from sympy_extras.series.oscillation import bessel_in_waves
                waves = bessel_in_waves(self._expr, self._z, self._z0, self._dir)
                if waves is not None:
                    try:
                        through = Limit(waves, self._z, self._z0, self._dir)._doit_with_waves(False)
                    except (NotImplementedError, ValueError, PoleError):
                        through = self
                    if not isinstance(through, Limit) and not through.has(self._z):
                        found = through
            if _NESTING.depth == 1 and isinstance(found, Limit) and self._dir != '+-':
                waved = self._doit_with_exponential_waves()
                if waved is not None:
                    found = waved
            if _NESTING.depth == 1 and not isinstance(found, Limit) and (
                    _function_at_infinity(found)
                    or not found.free_symbols <= self._expr.free_symbols | self._z0.free_symbols
                    or (found.has(oo, -oo, zoo) and _no_factor(_finite_part(found)))):
                return self  # (gamma(-oo), uppergamma(-oo, 1) and oo*0: no value)
            if _NESTING.depth == 1 and self._dir != '+-' and found.has(oo, -oo, AccumBounds) \
                    and _complex_waves(self._expr, self._z, self._z0, self._dir):
                return self  # (the bounds of cos(x + I) are those of its modulus)
            if _NESTING.depth == 1 and found.has(AccumBounds) and self._z.is_integer is True \
                    and _rounded_in_the_variable(self._expr, self._z):
                # the bounds of a real variable, which an integer one may not reach: Mod(n, 2) takes the values
                # 0 and 1, its bounds at oo are not AccumBounds(0, 2) (sympy/sympy#32055 LG6)
                return self
            if _NESTING.depth == 1 and self._dir != '+-' and not isinstance(found, Limit):
                from sympy_extras.series.branchcuts import contradicted
                if contradicted(self._expr, found, self._z, self._z0, self._dir) \
                        and not _values_are_noise(self._expr, self._z, self._z0, self._dir):
                    # (values which are rounding noise contradict nothing: erf(z) - 1 at z = 1000*exp(I*pi/8)
                    # is 1 - 1 at 160 bits, and the limit 0 of x*exp(x**2)*(erf(sqrt(2)*x*exp(I*pi/8)) - 1) at
                    # oo, which Gruntz's algorithm proves, was refused on those values)
                    return self
            if _NESTING.depth == 1 and not isinstance(found, Limit):
                from sympy_extras.series.branchcuts import undecided_cut
                undecided = undecided_cut(self._expr, found, self._z, self._z0, self._dir)
                if isinstance(undecided, NaN):
                    # the value found is the limit from the other side of a cut for every sign of the points of
                    # the arguments (asin(1 + v + I*x) at 0 from the right, v > 0, was asin(1 + v)): unevaluated
                    return self
                if undecided is not None:
                    # an argument tends to a point which lies on a cut for some real values of the parameters,
                    # where the value found is the limit from the other side (log(t + I*x) at 0 from the left was
                    # log(t)): the limit depends on the sign of that point, which cases=True splits
                    raise UnknownSignError("Not sure of sign of %s" % (undecided,))
            if _NESTING.depth == 1 and found.has(AccumBounds) and not isinstance(found, AccumBounds):
                # the products and sums of bounds and numbers evaluated (x*(fresnelc(x) - 1/2) at oo was
                # AccumBounds(-1, 1)/pi)
                from sympy_extras.series.oscillation import evaluated_bounds
                found = evaluated_bounds(found)
            return found
        finally:
            _NESTING.depth = outside

    def _doit_with_exponential_waves(self) -> Optional[Expr]:
        """The limit with the exponentials of imaginary arguments which
        tend to an infinity written in their waves (``cosh(x)`` written in
        exponentials at ``oo*I``, ``exp(I*x) + exp(-I*x)`` at ``oo``: both
        unevaluated before; ``AccumBounds(-1, 1)`` and ``AccumBounds(-2,
        2)``); ``None`` when there is no such exponential or no limit."""
        turned = _exponentials_as_waves(self._expr, self._z, self._z0, self._dir)
        if turned is None:
            return None
        moved, t, at, side = turned
        try:
            through = Limit(moved, t, at, side)._doit_with_waves(False)
        except (NotImplementedError, ValueError, PoleError):
            return None
        return None if isinstance(through, Limit) or through.has(t) else through

    def _doit_as_a_sequence(self) -> Expr:
        """The limit at an infinity in an integer variable by
        :func:`sympy_extras.series.limitseq.limit_seq` (the node itself when
        it is not found)."""
        from sympy_extras.series.limitseq import limit_seq
        n = Dummy(self._z.name, integer=True, positive=True)
        moved = as_expr(self._expr.subs(self._z, n if isinstance(self._z0, Infinity) else -n))
        found = limit_seq(moved, n)
        return self if found is None or found.has(n) else found

    def _doit_in_direction(self, deep: bool, cases: bool) -> Expr:
        """The limit along ``z0 + d*t`` as ``t -> 0+`` for a direction ``d``
        off the real axis: the limit from the right of the expression in
        ``t``, by definition (the node itself when it is not found)."""
        assert self._cdir is not None
        t = Dummy('t', positive=True)
        moved = as_expr(self._expr.subs(self._z, self._z0 + self._cdir*t))
        inner = Limit(moved, t, Integer(0), '+')
        found = inner.doit(deep, cases)
        if found.has(t):
            # (an unevaluated case of a Piecewise: this limit there)
            back: dict[Basic, Basic] = {inner: self}
            found = as_expr(found.xreplace(back))
        return self if isinstance(found, Limit) or found.has(t) else found

    def _doit_with_cases(self, deep: bool) -> Expr:
        """The limit with the cases of :func:`limit` with ``cases=True``."""
        from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
        from sympy_extras.series.limitcases import limit_cases
        from .logic import true
        e, z, z0, dir = self._expr, self._z, self._z0, self._dir
        from sympy_extras.assumptions.limits import limit as limit_under
        parameters = (e.free_symbols | z0.free_symbols) - {z}
        generic: Expr
        try:
            generic = self.doit(deep)
        except NotImplementedError:
            # the limit depends on the sign of a parameter (UnknownSignError, "Result depends on the sign of
            # sign(a)"): split by the signs (the conditions are those of real parameters, so the unevaluated limit
            # stays for the others); the error stays when they do not decide it either
            generic = limit_under(e, z, z0, dir)
            if isinstance(generic, Limit):
                raise
            if isinstance(generic, Piecewise) and not all(s.is_extended_real for s in parameters):
                generic = piecewise(*[(pair.expr, pair.cond) for pair in generic.args], (Limit(e, z, z0, dir), true))
        else:
            if _signs_undecided(generic):
                # a value which holds the sign of a parameter, oo**t or 0**t (the limits of x**t at oo and at 0 from
                # the left for a real t were these), oo*sign(t) for a real t: split by the signs as above
                split = limit_under(e, z, z0, dir)
                # (a split with a case left unevaluated says less than the value with the sign in it)
                if not split.has(Limit):
                    if isinstance(split, Piecewise) and not all(s.is_extended_real for s in parameters):
                        split = piecewise(*[(pair.expr, pair.cond) for pair in split.args],
                                          (Limit(e, z, z0, dir), true))
                    generic = split

        def at(point: dict[Symbol, Expr]) -> Optional[Expr]:
            rule: dict[Basic, Basic] = {p: v for p, v in point.items()}
            try:
                return limit(as_expr(e._xreplace_evaluated(rule)), z, as_expr(z0._xreplace_evaluated(rule)), dir,
                             cases=True)
            except (NotImplementedError, ValueError, TypeError, PoleError, ZeroDivisionError):
                return None
        return limit_cases(generic, e, z, z0, at)

    def _doit_with_rules(self, deep: bool) -> Expr:
        """The limit with the cases of the poles of the gamma functions in
        the parameters, and by the asymptotic forms and the moduli of
        :mod:`sympy_extras.series.limitrules` when the algorithms below do
        not find it."""
        from sympy_extras.functions.combinatorial.factorials import Factorial2
        from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
        from sympy_extras.series.limitrules import (airy_ray_limit, dominant_modulus_limit, equivalent_limit,
                                                    limit_by_gammas, modulus_limit, with_cases_at_poles,
                                                    without_catalan)
        z, z0, dir = self._z, self._z0, self._dir
        if isinstance(z0, ComplexInfinity) or not self._expr.has(z):
            return self.doit(deep)
        nodes = _unevaluated_nodes(self._expr, z)
        if dir == '+-':
            # each side by the steps below (the pieces which hold there, the nodes evaluated, the oscillations of the
            # limit asked for: sin(1/x)**2 + cos(1/x)**2 at 0 from both sides stayed unevaluated, each side is 1)
            right = Limit(self._expr, z, z0, '+')._doit_with_rules(deep)
            left = Limit(self._expr, z, z0, '-')._doit_with_rules(deep)
            return _two_sided(self, right, left)
        near = _piecewise_near(self._expr, z, z0, dir)
        if near is None:
            near = _rounded_at_parameters(self._expr, z, z0, dir)
        if near is not None:
            through = Limit(near, z, z0, dir)._doit_with_rules(deep)
            return self if isinstance(through, Limit) else through
        folded = _cases_of_the_parameters(self._expr, z)
        if isinstance(folded, Piecewise):
            # the limit of each piece under its condition (the limit of Piecewise((x, Eq(t, 0)), (sin(x)/x, True))
            # at 0 stayed unevaluated)
            return piecewise(*[(Limit(pair.expr, z, z0, dir)._doit_with_rules(deep), pair.cond)
                               for pair in folded.args])
        e = without_catalan(self._expr, z, z0)
        cases = with_cases_at_poles(e, z, z0, dir)
        if cases is not None:
            return cases
        if dir != '+-' and any(node.has(z) and as_expr(node.args[0].subs(z, z0)).is_finite is not True
                               for node in e.atoms(Factorial2)):
            # (the limits of the factors, oo and 0, gave 0 for factorial2(x)*factorial2(x - 1)/factorial(x), which is
            # 1 at the integers)
            value = equivalent_limit(e, z, z0, dir)
            return self if value is None else value
        refused: Optional[Exception] = None
        found: Expr = self
        try:
            found = (self if e == self._expr else Limit(e, z, z0, dir)).doit(deep)
        except NotImplementedError as error:
            refused = error
        except (ValueError, TypeError, PoleError):
            if not nodes:
                raise
            found = self
        if not isinstance(found, Limit):
            return found
        if nodes:
            # the sums, products, integrals and limits evaluated (after the algorithms, which find the limits of
            # some integrals by their series, at once where the integrator takes seconds to give up)
            evaluated = _unevaluated_in_the_variable(self._expr, z, z0, dir, deep)
            if evaluated is not None and not isinstance(evaluated, Limit):
                return evaluated
        if dir != '+-':
            for rule in (modulus_limit, dominant_modulus_limit, equivalent_limit, limit_by_gammas, airy_ray_limit):
                try:
                    value = rule(e, z, z0, dir)
                except (NotImplementedError, ValueError, TypeError, PoleError):
                    continue
                if value is not None:
                    return value
        if refused is not None:
            if _depends_on_a_sign(refused) and _sign_of_a_number(refused):
                # the sign of a number which is not real (exp(I/x) at 0, exp(I*x) at oo: "Result depends on the sign
                # of I"): no parameter decides it, the values turn on a circle; the limit stays. Once more with
                # the sign the variable has on the way, when its symbol has none: the series are found for a
                # positive x (the limit of x*exp(x**2)*(erf(sqrt(2)*x*exp(I*pi/8)) - 1) at oo is 0 for a positive
                # x, and Gruntz's algorithm asked for the sign of 1 - 2*exp(I*pi/4) for a plain one)
                signed = _signed_variable(z, z0, dir)
                if signed != z:
                    try:
                        through = Limit(as_expr(e.subs(z, signed)), signed, z0, dir)._doit_with_rules(deep)
                    except (NotImplementedError, ValueError, TypeError, PoleError):
                        return self
                    return self if isinstance(through, Limit) or through.has(signed) else through
                return self
            if nodes and not _depends_on_a_sign(refused):
                # (Gruntz's algorithm has no mrv set for a sum, product, integral or limit which is not evaluated:
                # limit(Sum(1/(k**k + x), (k, 1, oo)), x, 0) raised NotImplementedError; it stays)
                return self
            raise refused
        return found if e == self._expr else self

    def _doit_with_waves(self, deep: bool) -> Expr:
        """:meth:`_doit_or_rewrite` for an expression with trigonometric
        functions of the variable: the bounds which interval arithmetic
        finds are replaced by the exact ones where these are known
        (:func:`sympy_extras.series.oscillation.oscillation_limit`,
        ``sin(x)**2 + cos(x)**2`` at infinity is 1, not ``AccumBounds(0,
        2)``), and are not an answer where a pole at their end is crossed."""
        from sympy_extras.series.oscillation import (bounds_are_values, evaluated_bounds, leaves_the_bounds,
                                                     misses_the_waves, one_sided, oscillation_limit,
                                                     sine_integrals_in_waves)
        from sympy_extras.functions.elementary._bounds import function_of_bounds
        from sympy_extras.functions.elementary.exponential import Exp, exp, log
        from sympy_extras.functions.elementary.hyperbolic import Asinh, Tanh
        from sympy_extras.functions.elementary.trigonometric import Atan
        from .accumbounds import AccumBounds
        from .power import Pow
        from .function import DefinedFunction
        refused: Optional[NotImplementedError] = None
        found: Expr = self
        e = self._expr.doit() if deep else self._expr
        squeezed = _squeezed_power(e, self._z, self._z0, self._dir)
        if squeezed is not None:
            return squeezed
        if any(isinstance(p, Pow) and p.base.has(self._z) and _has_waves(p.exp, self._z)
               and not _nonnegative_base(p.base, self._z, self._z0, self._dir) for p in e.atoms(Pow)):
            # a negative base to an oscillating power is complex, with no bounds on the real line: x**sin(x) at -oo
            # was AccumBounds(0, oo), the limit of log(x)*sin(x) losing I*pi*sin(x); its value at sin(x) = 1/2 is
            # I*sqrt(-x)
            return self
        waves = sine_integrals_in_waves(e, self._z, self._z0, self._dir)
        if waves is not None:
            # (the oscillations of Si(x) and cos(x) cancel in one phase: x*(Si(x) - pi/2) + cos(x) at oo is
            # -sin(x)/x there, the limit 0, which the terms by themselves, AccumBounds(-1, 1) each, did not give)
            moved = Limit(waves, self._z, self._z0, self._dir)
            try:
                rewritten = moved._doit_with_waves(False) if _has_waves(waves, self._z) \
                    else moved._doit_or_rewrite(False, True)
            except (NotImplementedError, ValueError, PoleError):
                rewritten = self
            if not isinstance(rewritten, Limit) and not rewritten.has(self._z):
                return rewritten
        if isinstance(e, DefinedFunction) and len(e.args) == 1 and isinstance(e.args[0], Expr) \
                and _has_waves(e.args[0], self._z):
            # through the function (the series of atan(x*(sin(x) + 1)) at oo mixes the logarithms of the bounds)
            try:
                inner = Limit(e.args[0], self._z, self._z0, self._dir)._doit_with_waves(False)
            except (NotImplementedError, ValueError, PoleError):
                inner = self
            if isinstance(inner, (Infinity, NegativeInfinity)) and isinstance(e, (Atan, Tanh, Asinh)):
                return as_expr(e._evaluated((inner,)))
            if isinstance(inner, AccumBounds):
                # (its value is proved, the poles in the argument too)
                over = exp(inner) if isinstance(e, Exp) else function_of_bounds(type(e), (inner,))
                if over is not None:
                    return over
        if isinstance(e, Pow) and e.exp.has(self._z) and e.base.has(self._z) \
                and _nonnegative_base(e.base, self._z, self._z0, self._dir):
            # by the logarithm, as a limit asked for (with the oscillations of its own): (sin(x) + 1)**x accumulates
            # on AccumBounds(0, oo), x*log(sin(x) + 1) on the whole line; the series raised after 20 s, and took 90 s
            # for x**sin(x). (Not for a negative base, whose powers are complex: x**sin(x) at -oo was
            # AccumBounds(0, oo), its values at sin(x) = 1/2 are I*sqrt(-x))
            power = _as_asked(e.exp*log(e.base), self._z, self._z0, self._dir)
            if power is not None:
                return exp(power)
        try:
            found = self._doit_or_rewrite(deep, True)
        except NotImplementedError as error:
            refused = error
        except RecursionError:
            pass  # (the series of erf(sin(x)) and besselj(0, sin(x)) at oo ask for this limit again)
        missed = False
        if refused is None and not isinstance(found, Limit) and not found.has(AccumBounds) \
                and not leaves_the_bounds(e, found, self._z, self._z0, self._dir):
            missed = misses_the_waves(e, found, self._z, self._z0, self._dir)
            if not missed:
                return found
        exact = oscillation_limit(e, self._z, self._z0, self._dir, exact=not isinstance(found, Limit) and not missed)
        if exact is not None:
            return exact
        if isinstance(e, Pow) and e.exp.has(self._z) and e.base.has(self._z):
            # by the logarithm: (sin(x) + 2)**x accumulates on AccumBounds(1, oo), not on (0, oo)
            try:
                power = limit(e.exp*log(e.base), self._z, self._z0, self._dir)
            except (NotImplementedError, ValueError, PoleError):
                power = self
            if not isinstance(power, Limit) and not power.has(self._z):
                return exp(power)
        if refused is not None:
            raise refused
        if isinstance(found, Limit):
            return found
        if not found.has(AccumBounds):
            return self  # (a pole which the value found leaves out)
        found = evaluated_bounds(found)
        if leaves_the_bounds(e, found, self._z, self._z0, self._dir):
            return self
        if not bounds_are_values(e, found, self._z, self._z0, self._dir):
            # bounds of interval arithmetic which are not the accumulation points (exp(sin(x))*cos(x) at oo had
            # AccumBounds(-E, E), the values are within +-1.46)
            return self
        return one_sided(e, found, self._z, self._z0, self._dir) if isinstance(found, AccumBounds) else found

    def _doit_or_rewrite(self, deep: bool, outermost: bool) -> Expr:
        """:meth:`_doit`, then the rewritings of the functions which have
        no series at the point; the retries which are the whole search
        again (the distance from the point as the variable, the terms of
        a sum one by one) for the ``outermost`` limit only (in the limits
        which these and the heuristics ask for they multiplied: 50 s for
        a limit which is not found)."""
        refused: Optional[NotImplementedError] = None
        found: Expr
        try:
            found = self._doit(deep)
        except NotImplementedError as error:
            # (Gruntz's algorithm has no mrv set for a function of several arguments, lowergamma(x, x))
            if self._dir == '+-':
                raise
            refused = error
            found = self
        if isinstance(found, Limit) and self._dir != '+-':
            e = _elementary_hypergeometric(self._expr.doit() if deep else self._expr, self._z, self._z0, self._dir)
            # the terms without the variable apart: with them the leading terms may cancel (the constant
            # is the opposite of the value of a hypergeometric function at its singular point), and the
            # next term of the rest is not always known
            from .add import Add, add
            if isinstance(e, Add):
                constant, rest = e.as_independent(self._z, as_Add=True)
                if constant != 0 and rest != 0 and constant.is_finite is True:
                    try:
                        through = limit(rest, self._z, self._z0, self._dir)
                    except (NotImplementedError, ValueError, PoleError):
                        through = self
                    if not isinstance(through, Limit) and not through.has(self._z) and not isinstance(through, NaN):
                        return constant + through
            # the functions which are factors by equivalent ones first: a closed form may have a function
            # whose limit is not known (the limit of polylog(2, -x)/log(x)**2 at oo was 0)
            for rewrite in (_hypergeometric_equivalents, _hypergeometric_closed_form):
                rewritten = rewrite(e, self._z, self._z0, self._dir)
                if rewritten is None:
                    continue
                try:
                    through = limit(rewritten, self._z, self._z0, self._dir)
                except (NotImplementedError, ValueError, PoleError):
                    # (the series of elliptic_k at 1, the closed form of a 2F1, is that of the function)
                    continue
                if not isinstance(through, Limit) and not through.has(self._z):
                    return through
            if not outermost or _no_series_whatever_the_variable(e, self._z):
                if refused is not None:
                    raise refused
                return found
            if self._z0.is_finite is True and self._z0.is_real is True and not self._z0.has(self._z) \
                    and not (self._z0.is_zero is True and self._dir == '+' and self._z.is_positive is True):
                # in the positive distance t from the point: (1 - x)**(5/12) is t**(5/12), where the powers of
                # -x, x going to 0 from the left, have no leading term
                distance = Dummy('t', positive=True)
                moved = as_expr(e.subs(self._z, self._z0 + distance if self._dir == '+' else self._z0 - distance))
                try:
                    through = Limit(moved, distance, Integer(0), '+')._doit(False)
                except (NotImplementedError, ValueError, PoleError):
                    through = self
                if not isinstance(through, Limit) and not through.has(distance):
                    return through
            if isinstance(e, Add):
                # term by term, when every term has a finite limit
                total: list[Expr] = []
                for term in e.args:
                    try:
                        through = limit(term, self._z, self._z0, self._dir) if isinstance(term, Expr) else self
                    except (NotImplementedError, ValueError, PoleError):
                        through = self
                    if isinstance(through, Limit) or through.has(self._z) or not through.is_number \
                            or through.is_finite is not True:
                        if refused is not None:
                            raise refused
                        return found
                    total.append(through)
                return add(*total)
        if refused is not None:
            raise refused
        return found

    def _without_leading_term(self, e: Expr, z: Symbol, c: Expr, exponent: Expr, cdir: Expr) -> Expr:
        """The limit of ``e`` at 0 when the coefficient of the leading term
        ``c*z**exponent`` found for it is zero: that of ``e - c*z**exponent``,
        where the same terms cancel (``(sech(x + 1) - 1/cosh(1))/x`` had the
        limit ``oo*sign(sech(1) - 1/cosh(1)) = 0`` at 0, not
        ``-sinh(1)/cosh(1)**2``)."""
        from .power import Pow
        if _NESTING.depth > 12:
            return self
        outside = _NESTING.depth
        try:
            _NESTING.depth = outside + 1
            found = limit(e - (c*Pow(z, exponent)).expand(), z, Integer(0), '-' if cdir == -1 else '+')
        finally:
            _NESTING.depth = outside
        return self if isinstance(found, Limit) or found.has(z) else found

    def _doit_nested_gammas(self, deep: bool) -> Expr:
        """The limit at ``oo`` or ``-oo`` of gamma functions of gamma
        functions: by the usual route within ``_GAMMA_SECONDS``, then
        between elementary bounds (:func:`~sympy_extras.series.enclosures.enclosed_limit`)
        within ``_ENCLOSURE_SECONDS``, then by the usual route without a
        time limit, as before the bounds. Stirling's series of
        ``loggamma(loggamma(x))`` in Gruntz's algorithm took minutes for
        ``digamma`` of it, and hours where the first terms cancel; the
        bounds are slower on what the usual route finds at once
        (``gamma(gamma(x))/gamma(x)``) and find nothing where the bounds
        of ``exp(exp(digamma(u)))`` do not pinch the value."""
        from sympy_extras._timeout import attempt
        from sympy_extras.series.enclosures import enclosed_limit

        def usual() -> Expr:
            _ENCLOSING.depth += 1
            try:
                return Limit(self._expr, self._z, self._z0, self._dir).doit(deep)
            finally:
                _ENCLOSING.depth -= 1

        # (each is a limit asked for anew, with the heuristics of the outermost one)
        saved = _NESTING.depth
        _NESTING.depth = 0
        try:
            first = attempt(usual, _GAMMA_SECONDS, native=True)
            if first is not None and not isinstance(first, Limit):
                return first
            squeezed = attempt(lambda: enclosed_limit(self._expr, self._z, self._z0), _ENCLOSURE_SECONDS,
                               native=True)
            if squeezed is not None:
                return squeezed
            if first is not None:
                return self  # (left unevaluated within its time)
            # (an UnknownSignError, which attempt gives up on, is raised again here)
            return usual()
        finally:
            _NESTING.depth = saved

    def _by_gruntz_only(self, e: Expr, z: Symbol, z0: Expr, dir: str) -> Expr:
        """The limit of ``e`` by Gruntz's algorithm, the node itself when
        it is not found (no heuristics: the leading term found before was
        no value)."""
        from .gruntz import gruntz
        try:
            r = _signed_infinity(gruntz(e, z, z0, dir))
        except UnknownSignError:
            raise
        except (NotImplementedError, PoleError, ValueError):
            return self
        return self if isinstance(r, NaN) or r.has(z) else r

    def _doit(self, deep: bool) -> Expr:
        from .exprtools import factor_terms
        from .gruntz import gruntz
        from .mul import Mul
        from .order import Order, order
        from .power import Pow
        from .containers import Tuple
        from sympy_extras.functions.elementary.complexes import abs_, re, sign
        from sympy_extras.functions.elementary.exponential import Exp
        from sympy_extras.functions.special.gamma_functions import Gamma, LogGamma
        from sympy_extras.functions.combinatorial.factorials import Factorial
        from .numbers import Exp1
        e, z, z0, dir = self._expr, self._z, self._z0, self._dir
        if dir == '+-':
            return _two_sided(self, limit(e, z, z0, dir='+'), limit(e, z, z0, dir='-'))
        if isinstance(z0, ComplexInfinity):
            raise NotImplementedError("Limits at complex infinity are not implemented")
        if z0.is_infinite is True:
            cdir_inf = sign(z0)
            cdir_inf = cdir_inf / abs_(cdir_inf)
            if _has_sign(z) and (cdir_inf == -1 or z.is_positive is not True):
                # not SymPy's: the variable which goes to +oo is positive, and a negative z kept its assumption
                # (the limit of m + sqrt(m**2 + 1) at -oo was -oo for a negative m, and is 0)
                ahead = Dummy('z', positive=True, integer=True) if z.is_integer is True else Dummy('z', positive=True)
                e = e.subs(z, cdir_inf * ahead)
                z = ahead
            else:
                e = e.subs(z, cdir_inf * z)
            dir = "-"
            z0 = oo
        if deep:
            e = e.doit()
            z0 = z0.doit()
        e = _terminating_hypergeometric(e, z)
        e = _elementary_hypergeometric(e, z, z0, dir)
        if e == z:
            return z0
        if not e.has(z):
            return e
        if isinstance(z0, NaN):
            return nan
        if e.has(zoo) and not e.has(nan):
            # not SymPy's, which keeps Limit(zoo*x, x, 0): an expression written with zoo which is zoo at
            # every point of the approach
            undefined = _complex_infinity_on_the_way(e, z, z0, dir)
            if undefined is not None:
                return undefined
        if e.has(nan, oo, -oo, zoo) and _has_infinite_value(e):
            return self
        if _NESTING.depth == 1 and _has_hypergeometric(e) and _vanishes_on_the_way(e, z, z0, dir):
            # (for the limit which was asked for and a sum with a hypergeometric function only: the test took
            # more than half of the time of the limits when every sum of every inner limit went through it)
            return Integer(0)
        if isinstance(z0, Infinity) and (e.has(Gamma, Factorial, LogGamma) or _has_binomial(e)):
            # a product of gamma functions by the first term of Stirling's series: Gruntz's algorithm on
            # exp(loggamma) took 12 s for sqrt(n)*binomial(2*n, n)/4**n
            from sympy_extras.series.stirling import stirling_limit, stirling_sum_limit
            stirling = stirling_limit(e, z)
            if stirling is None:
                stirling = stirling_sum_limit(e, z)
            if stirling is not None:
                return stirling
        elif isinstance(z0, Infinity) and not e.has(Order):
            # (x + 1)**p - x**p: the terms are ordered by the signs of the differences of their exponents, which
            # are asked for; Gruntz's algorithm stopped at "the terms are not ordered"
            from sympy_extras.series.stirling import has_symbolic_powers, stirling_sum_limit
            if has_symbolic_powers(e, z):
                by_powers = stirling_sum_limit(e, z)
                if by_powers is not None:
                    return by_powers
        if isinstance(e, Order):
            return order(limit(e.expr, z, z0), *[Tuple(v, p) for v, p in zip(e.variables, e.point)])
        cdir: Expr = Integer(0)
        if dir == "+":
            cdir = Integer(1)
        elif dir == "-":
            cdir = Integer(-1)

        if e.has(Float):
            from sympy_extras.simplify.simplify import nsimplify
            e = nsimplify(e)
            if isinstance(z0, Float):
                # the point read exactly as the floats of the expression are: x - 0.1 at 0.1 was 5.55e-18, the
                # expression's 0.1 made 1/10 and the point left at the binary value of 0.1; the limit is given back
                # as a float of the precision of the point
                point = z0
                through = Limit(e, z, nsimplify(point), dir)._doit(deep)
                if isinstance(through, Limit):
                    return self
                return through.evalf(point.dps) if through.is_number else through
        e = _set_signs(e, z, z0, dir)
        signed = _atan_direction(e, z, z0, dir)
        if signed is not None:
            # an atan whose argument goes to oo or -oo by the sign of a real parameter: the values for both signs,
            # joined by sign(s) when finite, else the sign is asked for (UnknownSignError; cases=True splits both)
            return _same_for_both_signs(e, z, z0, dir, signed)
        if _oscillating_power_in_sum(e, z):
            # the order of x**sin(x) swings between 1/x and x: the series code takes it as bounded (the leading
            # term of z**(-sin(1/z)) - 1/z at 0 was -1/z), and the limit of x**sin(x) - x at oo was -oo, where 0 is
            # a value at every x = pi/2 + 2*k*pi; that of x**(2*sin(x)) - x was -oo too
            return self
        if dir == '-' and z0.is_finite is True and (_special_function_at_infinity(e, z, z0) or _roots_inside(e, z, z0)):
            # the orders of the terms are compared from the right: airybi(-1/x) vanishes there, and the limit of
            # airybi(-1/x) + 1/x at 0 from the left was -oo; the series of (exp(sqrt(-x)) - 1)/x is I/sqrt(x) there,
            # and -I/sqrt(x) on the left, where the limit was oo
            t = Dummy('t', positive=True)
            through = Limit(as_expr(e.subs(z, z0 - t)), t, Integer(0), '+')._doit(False)
            return through if not isinstance(through, Limit) and not through.has(t) else self

        if e.is_meromorphic(z, z0):
            mz = z
            if isinstance(z0, Infinity):
                # not SymPy's: 1/z in a variable of its own (with the assumptions of an integer z, sin(pi/z) became
                # sin(pi*z), which is 0: the limit of m*sin(pi/m) at oo for an integer m was 0, and that of
                # sin(pi/(2*m)) for an odd m was -I; SymPy has both)
                mz = Dummy('z', positive=True)
                newe = e.subs(z, 1 / mz)
                cdir = -cdir
            else:
                mz = _shifted_variable(z, z0, dir)
                newe = e.subs(z, mz + z0)
            try:
                coeff, ex = newe.leadterm(mz, cdir=cdir)
            except ValueError:
                pass
            else:
                if _positive_number(ex):
                    return Integer(0)
                if _is_number(ex, 0):
                    return coeff
                if hidden_zero(coeff):
                    return self._without_leading_term(newe, mz, coeff, ex, cdir)
                if _is_number(cdir, 1) or not (_int_of(ex) & 1):
                    swings = _unbounded_oscillation(coeff)
                    if swings is not None:
                        return swings
                    return oo * sign(coeff)
                if _is_number(cdir, -1):
                    return -oo * sign(coeff)
                return zoo

        newz: Symbol
        if isinstance(z0, Infinity):
            # (from the right in 1/z; not SymPy's, which changes the direction of the attempt above again when that
            # failed: the limit of x*Subs(Derivative(f(x), x), x, 0) at oo was -oo*sign(...))
            cdir = Integer(1)
            if isinstance(e, Mul):
                e = factor_terms(e)
            assumptions = {k: v for k, v in (('positive', z.is_positive), ('negative', z.is_negative),
                                              ('real', z.is_real)) if v is not None}
            dummy = Dummy('z', **assumptions)
            newe = e.subs(z, 1 / dummy)
            newz = dummy
        else:
            newz = _shifted_variable(z, z0, dir)
            newe = e.subs(z, newz + z0)
        try:
            coeff, ex = newe.leadterm(newz, cdir=cdir)
        except (ValueError, NotImplementedError, PoleError):
            from sympy_extras.simplify.powsimp import powsimp
            e = powsimp(e)
            if isinstance(e, Pow):
                found = self.pow_heuristics(e)
                if found is not None:
                    return found
            leftward: Optional[tuple[Expr, Expr]] = None
            try:
                coeff = newe.as_leading_term(newz, cdir=cdir)
                if coeff != newe and (coeff.has(Exp) or coeff.has(Exp1)):
                    side = "-" if re(cdir).is_negative is True else "+"
                    if not _sum_with(coeff, newz):
                        return gruntz(coeff, newz, Integer(0), side)
                    # not SymPy's: a sum with a term which has no leading term of the form c*x**e is no leading
                    # term, the other terms are cut and what they cancel is lost: sqrt(y*exp(-1/y) + y + 1) - 1
                    # for that expression minus sqrt(y + 1). The function itself, then
                    through = gruntz(newe, newz, Integer(0), side)
                    if not isinstance(through, NaN) and not through.has(newz):
                        return _signed_infinity(through)
                if _is_number(cdir, -1) and coeff.has(newz) and not isinstance(z0, Infinity):
                    # not SymPy's: from the left the leading term c*(-z)**ex of an exponent with
                    # parameters is no c*z**ex (leadterm refused it, and the limit of
                    # sqrt(1 - x)*polylog(q, x) at 1 stayed unevaluated without the sign of q - 1/2
                    # being asked): written in t = -z > 0
                    positive = Dummy('t', positive=True)
                    leftward = as_expr(coeff.subs(newz, -positive)).leadterm(positive)
                    if leftward[0].has(positive) or not leftward[1].free_symbols \
                            or leftward[0].has(oo, -oo, zoo, nan):
                        leftward = None
            except (ValueError, NotImplementedError, PoleError):
                leftward = None
            if leftward is not None:
                if leftward[1].is_positive is True:
                    return Integer(0)
                if leftward[1].is_zero is True:
                    return leftward[0]
                if leftward[1].is_negative is True:
                    swings = _unbounded_oscillation(leftward[0])
                    if swings is not None:
                        return swings
                    return oo * sign(leftward[0])
                raise UnknownSignError("Not sure of sign of %s" % (leftward[1],))
        else:
            from .accumbounds import AccumBounds
            if isinstance(coeff, AccumBounds) and _is_number(ex, 0):
                if _bounds_of_several_terms(newe, newz, cdir):
                    return self
                return coeff
            if coeff.has(oo, -oo, zoo, nan) and _has_infinite_value(coeff):
                if not isinstance(z0, Infinity):
                    return self
                # a leading term with a function of an infinite argument, which is no value
                # (gamma(log(gamma(zoo))) for gamma(log(gamma(x))) at oo): Gruntz's algorithm, or nothing
                return self._by_gruntz_only(e, z, z0, dir)
            if not coeff.has(newz):
                if ex.is_positive is True:
                    return Integer(0)
                if _is_number(ex, 0):
                    return coeff
                if hidden_zero(coeff):
                    return self._without_leading_term(newe, newz, coeff, ex, cdir)
                if ex.is_negative is True:
                    if _is_number(cdir, 1):
                        swings = _unbounded_oscillation(coeff)
                        if swings is not None:
                            return swings
                        return oo * sign(coeff)
                    if _is_number(cdir, -1):
                        return -oo * sign(coeff) * Integer(-1)**(Integer(1) + ex)
                    return zoo
                if ex.is_number and ex.is_extended_real is False and coeff.is_zero is False:
                    # an exponent which is not real: the modulus of c*t**ex is |c|*t**re(ex) and its argument
                    # turns with im(ex)*log(t), so the limit is 0, zoo or none (on a circle) by the sign of re(ex)
                    # (the limit of x**(1 + I) at 0 raised "Not sure of sign of 1 + I")
                    real_part = re(ex)
                    if real_part.is_positive is True:
                        return Integer(0)
                    if real_part.is_negative is True:
                        return zoo
                    if real_part.is_zero is True:
                        return self
                raise UnknownSignError("Not sure of sign of %s" % (ex,))

        if z0.is_finite is True and cdir != 0:
            # (1 + 1/x)**p - x**(-p) at 0 is (u + 1)**p - u**p at infinity
            from sympy_extras.series.stirling import has_symbolic_powers, stirling_sum_limit
            if has_symbolic_powers(e, z):
                inverse = Dummy('u', positive=True)
                moved = as_expr(e.subs(z, z0 + cdir/inverse))
                by_powers = stirling_sum_limit(moved, inverse) if has_symbolic_powers(moved, inverse) else None
                if by_powers is not None:
                    return by_powers
        if z0.is_extended_nonnegative is True:
            e = as_expr(e.rewrite(Factorial, Gamma))
        try:
            r = _signed_infinity(gruntz(e, z, z0, dir))
            if isinstance(r, NaN):
                raise PoleError()
        except (PoleError, ValueError):
            found_h = heuristics(e, z, z0, dir)
            if found_h is None:
                return self
            return found_h
        except NotImplementedError as error:
            if isinstance(error, NoLeadingTerm):
                # (a coefficient which still oscillates in w: besselj(0, x - floor(x)) at oo raised; SymPy returned
                # it with its dummy w, sympy/sympy#32055 LG10)
                found_h = heuristics(e, z, z0, dir)
                return self if found_h is None else found_h
            # a function with the variable in a tuple of parameters (hyper,
            # meijerg) which has no leading term there: Gruntz's algorithm
            # has no mrv set for it, and the limit is not found (it raised)
            if _variable_in_parameters(e, z) or _unbounded_hypergeometric(e, z, z0, dir):
                if isinstance(z0, Infinity) and z.is_positive is not True and _variable_in_parameters(e, z):
                    # at +oo the variable is positive: sqrt(1/z)*sqrt(z), the coefficient of the leading
                    # term of sqrt(x)*(hyper((1,), (sqrt(x),), 1) - 1), is 1 for a positive symbol only
                    positive = Dummy(z.name, positive=True)
                    retried = Limit(as_expr(e.subs(z, positive)), positive, z0, dir).doit(deep=False)
                    if not retried.has(positive):
                        return retried
                return self
            raise
        return r


def _rounded_parts(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[tuple[Optional[Expr], Symbol]]:
    """``e`` in the distance ``t > 0`` from the point with ``floor``,
    ``ceiling`` and ``frac`` of complex arguments as those of their real and
    imaginary parts (``None`` when these are not known), and ``t``;
    ``None`` without such functions. Their
    rules have the direction of a real argument: the limit of
    ``floor(sqrt(x))`` at 0 from the left was -1."""
    from sympy_extras.functions.elementary.complexes import Abs, Arg, Im, Re, Sign
    from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac
    from sympy_extras.functions.elementary.trigonometric import atan
    from .evalf import numeric_value
    if z0.is_real is not True or z0.has(z):
        return None
    kinds = (Floor, Ceiling, Frac, Sign, Abs, Arg)
    nodes = [node for node in e.atoms(*kinds) if isinstance(node, kinds) and node.has(z)]
    t = Dummy('t', positive=True)
    rules: dict[Basic, Basic] = {}
    for node in nodes:
        a = as_expr(node.args[0])
        moved = as_expr(a.subs(z, z0 + t if dir == '+' else z0 - t))
        if moved.is_extended_real is True:
            continue
        real, imaginary = moved.as_real_imag()
        if imaginary == 0:
            continue
        if real.has(Re, Im) or imaginary.has(Re, Im):
            if isinstance(node, (Abs, Arg)):
                continue
            near = numeric_value(as_expr(moved.subs(t, Rational(1, 10**6))), 100) if moved.free_symbols == {t} else None
            if near is not None and near.imag != 0:
                return None, t  # (floor(asin(x + 1)): 1 - I, not 1)
            continue
        if isinstance(node, Sign):
            # (constant in the series: the limit of (sign(x + I) - I)/x at 0 was 0)
            rules[node] = (real + I*imaginary)/(real**2 + imaginary**2)**Rational(1, 2)
            continue
        if isinstance(node, Abs):
            # (the argument itself where its limit is real: the limit of (Abs(-1 + I*x) - 1)/x at 0 was -I)
            rules[node] = (real**2 + imaginary**2)**Rational(1, 2)
            continue
        if isinstance(node, Arg):
            # (0 where the argument has a positive limit: the limit of arg(x + I*x**2)/x at 0 was 0)
            if imaginary.is_nonzero is True or real.is_positive is True:
                rules[node] = 2*atan(imaginary/((real**2 + imaginary**2)**Rational(1, 2) + real))
            continue
        rules[node] = as_expr(node._evaluated((real,))) + I*as_expr(node._evaluated((imaginary,)))
    if not rules:
        return None
    return as_expr(e._xreplace_evaluated(rules).subs(z, z0 + t if dir == '+' else z0 - t)), t


def _zero_to_the(g: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """The limit of ``0**g`` as ``z`` goes to ``z0`` from ``dir``: ``0``
    where the real part of ``g`` is positive next to ``z0``, ``zoo`` where
    it is negative; ``None`` when that is not known (``g`` tends to a point
    of real part 0 from an undecided side, or oscillates)."""
    from sympy_extras.functions.elementary.complexes import re, sign
    found = limit(re(g), z, z0, dir)
    if isinstance(found, Limit) or found.has(z):
        return None
    if found.is_extended_positive is True:
        return Integer(0)
    if found.is_extended_negative is True:
        return zoo
    if found.is_zero is not True:
        return None
    side = limit(sign(re(g)), z, z0, dir)
    if _is_number(side, 1):
        return Integer(0)
    if _is_number(side, -1):
        return zoo
    return None


def _rounded_in_the_variable(e: Expr, z: Symbol) -> bool:
    """Whether ``e`` has ``floor``, ``ceiling``, ``frac`` or ``Mod`` of an
    expression in ``z``."""
    from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac
    from .mod import Mod
    return any(node.has(z) for node in e.atoms(Floor, Ceiling, Frac, Mod))


def _min_max_as_abs(e: Expr, z: Symbol) -> Optional[Expr]:
    """``e`` with its ``Min`` and ``Max`` which depend on ``z`` written with
    ``Abs`` (``Min(a, b) = (a + b - Abs(a - b))/2``), valid for real
    arguments; ``None`` when there are none or an argument is known not to
    be real."""
    from sympy_extras.functions.elementary.complexes import Abs
    from sympy_extras.functions.elementary.miscellaneous import MinMaxBase
    from .basic import preorder_traversal
    nodes = [node for node in preorder_traversal(e) if isinstance(node, MinMaxBase) and node.has(z)]
    if not nodes:
        return None
    for node in nodes:
        for argument in node.args:
            if not isinstance(argument, Expr) or argument.is_extended_real is False:
                return None
    rewritten = e.rewrite(*sorted({type(node) for node in nodes}, key=lambda c: c.__name__), Abs)
    if not isinstance(rewritten, Expr) or rewritten.has(MinMaxBase):
        return None
    return rewritten


def _finite_part(e: Expr) -> Expr:
    """The product ``e`` without its infinite factors."""
    from .mul import Mul, mul
    return mul(*[a for a in Mul.make_args(e) if not isinstance(a, (Infinity, NegativeInfinity, ComplexInfinity))])


def _no_factor(c: Expr) -> bool:
    """Whether the number ``c`` is zero, or may be: with a derivative
    which has no value (that of ``lucas`` at 0, which is 0)."""
    from .function import AppliedUndef, Derivative, Subs
    return hidden_zero(c) or (not c.free_symbols and c.has(Derivative, Subs) and not c.has(AppliedUndef))


def _function_at_infinity(e: Expr) -> bool:
    """Whether a function of ``e`` which did not evaluate has an infinite
    argument."""
    from .function import DefinedFunction
    return any(isinstance(node, DefinedFunction) and type(node).__module__.startswith('sympy_extras.functions.')
               and any(isinstance(a, (Infinity, NegativeInfinity, ComplexInfinity)) or _directed_infinity(a)
                       for a in node.args)
               for node in e.atoms(DefinedFunction))


def _infinity_times_both_signs(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """``AccumBounds(-oo, oo)`` when the product ``e`` is a factor which
    oscillates and takes both signs in every period
    (:func:`sympy_extras.series.oscillation.takes_both_signs`) times the
    rest, which tends to an infinity; ``None`` otherwise. (The bounds of
    the oscillating factor, a sum of two oscillating terms, are not added
    to find it: the limit of ``log(x)*(Abs(sin(1/x)) - Abs(sin(1 + 1/x)))``
    at 0 came from them.)"""
    from .accumbounds import AccumBounds
    from .add import Add
    from .mul import Mul, div
    from sympy_extras.series.oscillation import takes_both_signs
    for factor in Mul.make_args(e):
        if not _has_waves(factor, z) or not isinstance(factor, Add):
            continue
        rest = div(e, factor)
        if _has_waves(rest, z):
            continue
        try:
            at = limit(rest, z, z0, dir)
        except (NotImplementedError, ValueError, TypeError, PoleError):
            return None
        if isinstance(at, (Infinity, NegativeInfinity)) and takes_both_signs(factor, z, z0, dir):
            return AccumBounds(-oo, oo)
        return None
    return None


def _bounds_of_several_terms(e: Expr, z: Symbol, cdir: Expr) -> bool:
    """Whether a sum in ``e`` has two terms whose leading terms in ``z``
    are bounds (``AccumBounds``): the leading term of the sum adds them as
    if they were independent, a bound of its values and not the values on
    which it accumulates, the oscillations may cancel (the limit of
    ``x*(Si(x) - pi/2) + cos(x)`` at ``oo`` was ``AccumBounds(-2, 2)``,
    it is 0). ``True`` too when a leading term is not found."""
    from .accumbounds import AccumBounds
    from .add import Add
    for node in e.atoms(Add):
        if not isinstance(node, Add) or not node.has(z):
            continue
        oscillating = 0
        for term in node.args:
            if not isinstance(term, Expr) or not term.has(z):
                continue
            try:
                lead = term.as_leading_term(z, cdir=cdir)
            except (ValueError, NotImplementedError, PoleError):
                return True
            if lead.has(AccumBounds) or _rounds_without_bound(term, z, cdir):
                oscillating += 1
        if oscillating >= 2:
            return True
    return False


def _rounds_without_bound(e: Expr, z: Symbol, cdir: Expr) -> bool:
    """Whether ``e`` has ``floor``, ``ceiling``, ``frac`` or ``Mod`` of an
    argument which is not bounded next to ``z = 0``: its series has bounds
    below the leading term (``floor(1/z) = 1/z + AccumBounds(-1, 0)``), so
    that a sum with another such term adds bounds as if they were
    independent (``floor(x) - x + frac(x)``, which is 0, had the limit
    ``AccumBounds(-1, 1)`` at ``oo``)."""
    from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac
    from .mod import Mod
    for node in e.atoms(Floor, Ceiling, Frac, Mod):
        if not isinstance(node, (Floor, Ceiling, Frac, Mod)) or not node.has(z):
            continue
        argument = node.args[0]
        if not isinstance(argument, Expr) or not argument.has(z):
            continue
        try:
            exponent = argument.as_leading_term(z, cdir=cdir).as_coeff_exponent(z)[1]
        except (ValueError, NotImplementedError, PoleError):
            return True
        if exponent.is_negative is not False:
            return True
    return False


def _directed_infinity(a: Basic) -> bool:
    """Whether ``a`` is an infinity in a direction off the real axis,
    ``oo*I`` or ``oo*exp(I*pi/4)`` (a function there, ``airyai(oo*I)``,
    is no value: the limit of ``airyai(I*x)`` at ``oo`` was that)."""
    from .mul import Mul
    return isinstance(a, Mul) and any(isinstance(f, (Infinity, NegativeInfinity)) for f in a.args) \
        and all(isinstance(f, (Infinity, NegativeInfinity)) or (isinstance(f, Expr) and f.is_number)
                for f in a.args)


def _special_function_at_infinity(e: Expr, z: Symbol, z0: Expr) -> bool:
    """Whether a function in ``e`` which is not elementary has an argument
    with a pole at ``z0``."""
    from .function import DefinedFunction
    from sympy_extras.functions.elementary.exponential import Exp, Log
    for node in e.atoms(DefinedFunction):
        if not isinstance(node, DefinedFunction) or isinstance(node, (Exp, Log)) \
                or not type(node).__module__.startswith(
                    ('sympy_extras.functions.special', 'sympy_extras.functions.combinatorial')):
            continue
        for a in node.args:
            if isinstance(a, Expr) and a.has(z) and as_expr(a.subs(z, z0)).has(zoo, oo, -oo):
                return True
    return False


def _roots_inside(e: Expr, z: Symbol, z0: Expr) -> bool:
    """Whether ``e`` has two nodes with ``z``, one a root of a base which
    vanishes at ``z0``."""
    from .function import DefinedFunction
    from .power import Pow
    if isinstance(e, Pow) or not e.has(DefinedFunction, Pow):
        return False
    return any(isinstance(node, Pow) and node.base.has(z) and node.exp.is_integer is not True
               and as_expr(node.base.subs(z, z0)).is_zero is True for node in e.atoms(Pow))


def hidden_zero(c: Expr) -> bool:
    """Whether the number ``c`` has a factor which is a sum cancelling to
    400 bits without being 0 for ``is_zero``: ``sech(1) - 1/cosh(1)``, the
    coefficient of a leading term which is none."""
    from .add import Add
    from .evalf import numeric_value
    from .mul import Mul
    from .power import Pow
    from sympy_extras.functions.elementary.complexes import Abs, Sign
    if c.free_symbols or not c.is_number or isinstance(c, Number):
        return False
    if isinstance(c, Mul):
        return any(hidden_zero(a) for a in c.args if isinstance(a, Expr))
    if isinstance(c, Pow):
        return c.exp.is_positive is True and hidden_zero(c.base)
    if isinstance(c, (Sign, Abs)):
        return hidden_zero(as_expr(c.args[0]))
    if not isinstance(c, Add):
        return False
    for prec in (120, 400):
        values = [numeric_value(a, prec) for a in c.args]
        total = numeric_value(c, prec)
        sizes = [abs(v) for v in values if v is not None]
        if len(sizes) != len(values) or total is None or max(sizes) == 0:
            return False
        if abs(total) > max(sizes)*mpmath.mpf(2)**(-3*prec//4):
            return False
    return True


def _has_waves(e: Expr, z: Symbol) -> bool:
    """Whether a trigonometric function of ``z`` occurs in ``e``."""
    from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan
    return any(node.has(z) for kind in (Sin, Cos, Tan, Cot, Sec, Csc) for node in e.atoms(kind))


def _exponentials_as_waves(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[tuple[Expr, Dummy, Expr, str]]:
    """``e`` on the path of the limit, ``z = z0 + t`` or ``z0 - t`` with
    ``t -> 0+`` at a finite point, ``z = d*t`` with ``t -> oo`` at the
    infinity ``d*oo``, with every exponential whose argument has an
    imaginary part in ``t`` written ``exp(re)*(cos(im) + I*sin(im))``; the
    expression, ``t``, the point and the side of ``t``. ``None`` when there
    is no such exponential."""
    from sympy_extras.functions.elementary.complexes import sign
    from sympy_extras.functions.elementary.exponential import Exp, exp
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    t = Dummy('t', positive=True)
    at: Expr
    if isinstance(z0, ComplexInfinity):
        return None
    if z0.is_infinite is True:
        d = sign(z0)
        if not d.is_number or d.is_zero is not False:
            return None
        moved, at, side = e.subs(z, d*t), oo, '-'
    elif dir in ('+', '-'):
        moved, at, side = e.subs(z, z0 + t if dir == '+' else z0 - t), Integer(0), '+'
    else:
        return None
    rule: dict[Basic, Basic] = {}
    for node in moved.atoms(Exp):
        argument = node.args[0]
        if not isinstance(argument, Expr) or not argument.has(t):
            continue
        real, imaginary = argument.as_real_imag()
        if imaginary.has(t):
            rule[node] = exp(real)*(cos(imaginary) + I*sin(imaginary))
    if not rule:
        return None
    return as_expr(moved.xreplace(rule)), t, at, side


def _fractional_parts_cancelled(e: Expr, z: Symbol) -> Optional[Expr]:
    """``e`` with every ``frac(u)`` written ``u - floor(u)`` when this
    leaves fewer integer parts of ``z`` (``floor(x) - x + frac(x)`` is
    0); ``None`` otherwise."""
    from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac, floor
    nodes = [node for node in e.atoms(Frac) if node.has(z)]
    if not nodes:
        return None
    rule: dict[Basic, Basic] = {}
    for node in nodes:
        u = as_expr(node.args[0])
        rule[node] = u - floor(u)
    rewritten = as_expr(e.xreplace(rule))

    def parts(f: Expr) -> int:
        return sum(1 for node in f.atoms(Floor, Ceiling, Frac) if node.has(z))
    return rewritten if parts(rewritten) < parts(e) else None


def _periodic_waves(e: Expr, z: Symbol) -> bool:
    """Whether a trigonometric function in ``e`` has an argument ``a*z +
    b`` with ``a`` a rational multiple of ``pi``."""
    from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan
    from sympy_extras.polys.polyerrors import PolynomialError
    from sympy_extras.polys.polytools import Poly, degree
    from .numbers import pi
    for kind in (Sin, Cos, Tan, Cot, Sec, Csc):
        for node in e.atoms(kind):
            argument = node.args[0]
            if not isinstance(argument, Expr) or not argument.has(z):
                continue
            try:
                if degree(argument, z) != 1:
                    continue
                slope = as_expr(Poly(argument, z).LC())
            except PolynomialError:
                continue
            if (slope/pi).is_rational is True:
                return True
    return False


def _has_hypergeometric(e: Expr) -> bool:
    from sympy_extras.functions.special.hyper import Hyper
    return e.has(Hyper)


def _vanishes_on_the_way(e: Expr, z: Symbol, z0: Expr, dir: str) -> bool:
    """Whether the sum ``e`` is proved to vanish identically next to
    ``z0`` on the side ``dir``: its value at a point on the way is 0 to
    the precision, against its terms too (the test which costs little,
    about 1 ms, passed by few sums), and
    then its closed form without hypergeometric functions is zero by the
    structure theorem (:func:`sympy_extras.simplify.structure.is_zero`,
    whose ``True`` is a proof) on an interval which ends at ``z0``.

    The leading term of such a sum is looked for in expansions to the
    orders 2, 3, 5, ..., 65 before it is taken for 0: 6 s for ``x*hyper(
    (1/2, 1), (3/2,), x**2) - log((x + 1)/(1 - x))/2`` at 1 from below
    (``atanh(x)`` minus itself)."""
    from sympy_extras._numeric import reliable_complex
    from sympy_extras.functions.special.hyper import Hyper, MeijerG
    from sympy_extras.simplify.hyperexpand import hyperexpand
    from sympy_extras.simplify.structure import is_zero
    from .evalf import numeric_value
    from .add import Add
    from .logic import and_
    if not isinstance(e, Add) or e.free_symbols != {z} or dir not in ('+', '-'):
        return False
    # (a point at some distance: next to a singular point the series of the functions converge slowly,
    # 37 s for hyper((1, 1, 1), (2, 2), x) at 999/1000)
    step = Rational(1, 16)
    if isinstance(z0, Infinity):
        point: Expr = Integer(10)
        region = z > 8
    elif z0.is_number and z0.is_real is True and z0.is_finite is True:
        point = z0 + step if dir == '+' else z0 - step
        region = and_(z > z0, z < z0 + 2*step) if dir == '+' else and_(z < z0, z > z0 - 2*step)
    else:
        return False
    # at the precision of a float first: nearly every sum stops here
    try:
        rough = numeric_value(as_expr(e.subs(z, point)), 64)
        if rough is None or abs(complex(rough)) > 1e-9:
            return False
    except (ValueError, TypeError, ArithmeticError, RecursionError):
        return False
    value = reliable_complex(e, 20, {z: point})
    if value is None or abs(value) > 1e-15:
        return False
    # small against its terms, not only small (exp(-x) + exp(-2*x) is not looked at further)
    largest = 0.0
    for term in e.args:
        size = reliable_complex(term, 20, {z: point}) if isinstance(term, Expr) else None
        if size is None:
            return False
        largest = max(largest, abs(size))
    if largest == 0.0 or abs(value) > 1e-15*largest:
        return False
    closed = hyperexpand(e) if e.has(Hyper) else e
    if closed.has(Hyper) or closed.has(MeijerG) or closed.has(nan, zoo):
        return False
    return is_zero(closed, region) is True


def _no_series_whatever_the_variable(e: Expr, z: Symbol) -> bool:
    """Whether the search for the limit of ``e`` fails for a reason which
    another variable or the terms taken one by one do not change: an
    infinity or ``nan`` in ``e`` (the search stops at once), or a node
    with ``z`` which has no expansion at all (an undefined function, an
    unevaluated derivative, substitution, limit, sum, product or
    integral). The retries of :meth:`Limit._doit_or_rewrite` are the
    whole search again, twice."""
    from sympy_extras.concrete.expr_with_limits import ExprWithLimits
    from sympy_extras.integrals.integral import Integral
    from .function import AppliedUndef, Derivative, Subs
    if e.has(nan, oo, -oo, zoo):
        return True
    for kind in (AppliedUndef, Derivative, Subs, Limit, ExprWithLimits, Integral):
        if any(node.has(z) for node in e.atoms(kind)):
            return True
    return False


def _unbounded_oscillation(coeff: Expr) -> Optional[Expr]:
    """The limit of ``coeff*t`` as ``t`` tends to ``+oo`` when ``coeff``
    is a positive or negative number times the set ``AccumBounds(a, b)``
    of the values a bounded continuous oscillation keeps taking: ``oo``
    or ``-oo`` when the set lies on one side of 0, else the set of the
    accumulation points, ``AccumBounds(-oo, oo)`` when 0 lies inside.

    ``limit(x*cos(x), x, oo)`` was ``oo*sign(AccumBounds(-1, 1))`` (SymPy
    1.14 answers the same), ``limit(x*(cos(x) + 2), x, oo)`` was
    ``oo*sign(AccumBounds(1, 3))``, which is ``oo``."""
    from .accumbounds import AccumBounds, accum_bounds
    from .mul import Mul, mul
    bounds = [f for f in Mul.make_args(coeff) if isinstance(f, AccumBounds)]
    if len(bounds) != 1:
        return None
    rest = mul(*[f for f in Mul.make_args(coeff) if not isinstance(f, AccumBounds)])
    if not rest.is_number or rest.is_finite is not True:
        return None
    low, high = bounds[0].min, bounds[0].max
    if rest.is_negative is True:
        low, high = -high, -low
    elif rest.is_positive is not True:
        return None
    if low.is_positive is True:
        return oo
    if high.is_negative is True:
        return -oo
    if low.is_negative is True and high.is_positive is True:
        return accum_bounds(-oo, oo)
    if low.is_zero is True and high.is_positive is True:
        return accum_bounds(Integer(0), oo)
    if high.is_zero is True and low.is_negative is True:
        return accum_bounds(-oo, Integer(0))
    return None


def _signed_infinity(r: Expr) -> Expr:
    """``oo*sign(c)`` and ``-oo*sign(c)`` with ``c`` the values of a
    bounded oscillation (Gruntz's algorithm on ``exp(x)*cos(x)``) as
    :func:`_unbounded_oscillation` writes them."""
    from sympy_extras.functions.elementary.complexes import Sign
    from .mul import Mul
    factors = Mul.make_args(r)
    if len(factors) != 2:
        return r
    for infinite, other in ((factors[0], factors[1]), (factors[1], factors[0])):
        if isinstance(infinite, (Infinity, NegativeInfinity)) and isinstance(other, Sign):
            inner = other.args[0]
            swings = _unbounded_oscillation(inner) if isinstance(inner, Expr) else None
            if swings is not None:
                return swings if isinstance(infinite, Infinity) else -swings
    return r


def _has_binomial(e: Expr) -> bool:
    from sympy_extras.functions.combinatorial.factorials import Binomial
    return e.has(Binomial)


def _terminating_hypergeometric(e: Expr, z: Symbol) -> Expr:
    """``e`` with the hypergeometric functions which are polynomials (an
    upper parameter is a nonpositive integer) and whose parameters do not
    depend on ``z`` written as these polynomials.

    The limit of ``(hyper((x - 2,), (3,), 1/2) - hyper((-2,), (3,), 1/2))/x``
    at 0 was ``oo*sign(11/16 - hyper((-2,), (3,), 1/2))``: the constant
    is 11/16, and a difference which cancels was not seen to."""
    from sympy_extras.functions.special.hyper import Hyper
    rules: dict[Basic, Basic] = {}
    for h in e.atoms(Hyper):
        if isinstance(h, Hyper) and not any(a.has(z) for a in h.ap + h.bq):
            value = h.terminating_value()
            if value is None and not h.has(z):
                # the value at 1 in the form of the constant term of the expansion there, which it cancels:
                # the limit of (hyper((1/3, 1/2), (2,), x) - hyper((1/3, 1/2), (2,), 1))/(1 - x) at 1 was
                # oo*sign(...) of a difference which is zero
                value = h.value_at_one()
            if value is not None and value != h:
                rules[h] = value
    return as_expr(e._xreplace_evaluated(rules)) if rules else e


def _elementary_hypergeometric(e: Expr, z: Symbol, z0: Expr, dir: str) -> Expr:
    """``e`` with the hypergeometric functions whose parameters depend on
    ``z`` written in elementary terms where they are for every parameter:

    - ``hyper((a,), (), w) = (1 - w)**(-a)`` where ``w < 1`` on the way of
      ``z`` to ``z0`` (the binomial series and its continuation);
    - ``hyper((a, b), (c,), 1) = gamma(c)*gamma(c - a - b)/(gamma(c - a)*
      gamma(c - b))`` (Gauss) where ``c - a - b > 0`` on the way and in
      the limit.

    ``limit(hyper((1, 1), (x + 2,), 1), x, 0, '+')`` (``(x + 1)/x``, the
    sum diverges at ``x = 0``) and ``limit(hyper((-x,), (), 1/2), x, oo)``
    (``2**(-x)``) stayed. The way is sampled at three points.

    And the complete elliptic integrals whose argument tends to their
    singular point 1 as the hypergeometric functions they are,
    ``elliptic_k(m) = pi/2*hyper((1/2, 1/2), (1,), m)`` and ``elliptic_e(m)
    = pi/2*hyper((-1/2, 1/2), (1,), m)``, whose behaviour there is known
    (:meth:`Hyper.behaviour_at_one`): the limits of ``elliptic_k(x)`` and
    of ``elliptic_e(x)`` at 1 from below were ``zoo`` (SymPy 1.14 answers
    the same) and are ``oo`` and 1."""
    from sympy_extras._numeric import reliable_complex
    from sympy_extras.functions.special.elliptic_integrals import EllipticE, EllipticK
    from sympy_extras.functions.special.gamma_functions import gamma
    from sympy_extras.functions.special.hyper import Hyper
    from .numbers import pi
    points = _approach_points(z0, dir)
    if points is None:
        return e

    def positive_on_the_way(d: Expr) -> bool:
        if d.free_symbols - {z}:
            return False
        values = [reliable_complex(d, 20, {z: point}) for point in points]
        return all(value is not None and value.imag == 0 and value.real > 0 for value in values)

    rules: dict[Basic, Basic] = {}
    for k in e.atoms(EllipticK) | e.atoms(EllipticE):
        if isinstance(k, (EllipticK, EllipticE)) and len(k.args) == 1 and _tends_to_one(k.args[0], z, z0, dir):
            first = Rational(1, 2) if isinstance(k, EllipticK) else Rational(-1, 2)
            rules[k] = pi/2*Hyper((first, Rational(1, 2)), (Integer(1),), as_expr(k.args[0]))
    for h in e.atoms(Hyper):
        if not isinstance(h, Hyper) or not any(a.has(z) for a in h.ap + h.bq):
            continue
        if len(h.ap) == 1 and not h.bq:
            if positive_on_the_way(1 - h.argument):
                rules[h] = (1 - h.argument)**(-h.ap[0])
        elif len(h.ap) == 2 and len(h.bq) == 1 and _is_number(h.argument, 1):
            a, b = h.ap
            c = h.bq[0]
            excess = c - a - b
            if not positive_on_the_way(excess):
                continue
            try:
                at = limit(excess, z, z0, dir)
            except (NotImplementedError, ValueError, PoleError):
                continue
            if isinstance(at, Infinity) or (not at.has(z) and at.is_nonnegative is True):
                rules[h] = gamma(c)*gamma(excess)/(gamma(c - a)*gamma(c - b))
    return as_expr(e._xreplace_evaluated(rules)) if rules else e


#: the time of one numerical value of a hypergeometric function on the way to the limit point
_NUMERIC_SECONDS = 3.0


def _tends_to_one(argument: Basic, z: Symbol, z0: Expr, dir: str) -> bool:
    if not isinstance(argument, Expr) or not argument.has(z):
        return False
    try:
        return _is_number(limit(argument, z, z0, dir), 1)
    except (NotImplementedError, ValueError, PoleError):
        return False


def _approach_points(z0: Expr, dir: str) -> Optional[list[Expr]]:
    """Three points on the way of the variable to ``z0`` from ``dir``."""
    sign = -1 if dir == '-' else 1
    if isinstance(z0, Infinity):
        return [Integer(7), Integer(23), Integer(61)]
    if isinstance(z0, NegativeInfinity):
        return [Integer(-7), Integer(-23), Integer(-61)]
    if z0.is_finite is True and not z0.free_symbols:
        return [z0 + sign*Rational(1, 8), z0 + sign*Rational(1, 32), z0 + sign*Rational(1, 128)]
    return None


def _hypergeometric_equivalents(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """``e`` with the hypergeometric functions which are factors of it (or
    bases of factors with a real exponent free of ``z``) replaced by
    functions equivalent to them as ``z`` tends to ``z0`` (the quotient
    tends to 1, so that the limit of the product is the same), when their
    argument tends to 1 from below, to ``-oo`` or to ``+oo`` and they have
    one (:meth:`Hyper.behaviour_at_one`, ``behaviour_at_minus_infinity``,
    ``behaviour_at_plus_infinity``); ``None`` when no factor is replaced.

    A polylogarithm ``polylog(s, w)`` of a positive number ``s`` whose
    argument tends to ``-oo`` likewise, by ``-log(-w)**s/gamma(s + 1)``.

    ``sqrt(x)*hyper((1/2, 1/2), (1,), -x)/log(x)`` tends to ``1/pi`` at
    infinity, ``x**(1/3)*hyper((1/3,), (5/4,), -x)`` to ``gamma(5/4)/
    gamma(11/12)``: these limits stayed. A function in a sum is not
    replaced (the leading terms may cancel)."""
    from sympy_extras._numeric import reliable_complex
    from sympy_extras.functions.elementary.exponential import log
    from sympy_extras.functions.special.gamma_functions import Gamma, gamma
    from sympy_extras.functions.special.hyper import Hyper
    from sympy_extras.functions.special.zeta_functions import PolyLog
    from .mul import Mul, mul
    points = _approach_points(z0, dir)
    if points is None or e.free_symbols != {z}:
        return None
    factors: list[Expr] = []
    equivalents: list[Expr] = []
    replaced = False
    waves = False
    for factor in Mul.make_args(e):
        base, exponent = factor.as_base_exp()
        moving = _moving_gamma_equivalent(base, z, z0, dir, e.has(Gamma))
        if moving is not None and not exponent.has(z) and exponent.is_real is True:
            factors.append(moving**exponent)
            replaced = True
            equivalents.append(factors[-1])
            continue
        if isinstance(base, PolyLog) and not exponent.has(z) and exponent.is_real is True:
            # polylog(s, -t) ~ -log(t)**s/gamma(s + 1) as t -> oo for a positive number s (the leading term
            # of the inversion formula; DLMF 25.12.12 for the Fermi-Dirac integrals)
            order, argument = base.args
            if isinstance(order, Expr) and isinstance(argument, Expr) and not order.free_symbols \
                    and order.is_positive is True and argument.has(z):
                try:
                    at = limit(argument, z, z0, dir)
                except (NotImplementedError, ValueError, PoleError):
                    return None
                if isinstance(at, NegativeInfinity):
                    factors.append((-log(-argument)**order/gamma(order + 1))**exponent)
                    replaced = True
                    continue
        if not isinstance(base, Hyper) or not base.argument.has(z) or any(a.has(z) for a in base.ap + base.bq) \
                or exponent.has(z) or exponent.is_real is not True:
            factors.append(factor)
            continue
        argument = base.argument
        try:
            at = limit(argument, z, z0, dir)
        except (NotImplementedError, ValueError, PoleError):
            return None
        behaviour: Optional[Expr] = None
        if isinstance(at, NegativeInfinity):
            behaviour = base.behaviour_at_minus_infinity(-argument)
            if behaviour is None and isinstance(exponent, Integer) and exponent.p > 0:
                # the waves lead: the function is wave + o(envelope), and so is its product with the other
                # factors when none of them is unbounded on a bounded range (see below)
                behaviour = base.wave_at_minus_infinity(-argument)
                waves = waves or behaviour is not None
        elif isinstance(at, Infinity):
            behaviour = base.behaviour_at_plus_infinity(argument)
        elif _is_number(at, 1):
            # from below: 1 - argument is positive on the way
            values = [reliable_complex(1 - argument, 20, {z: point}) for point in points]
            if all(value is not None and value.imag == 0 and value.real > 0 for value in values):
                behaviour = base.behaviour_at_one(1 - argument)
        if behaviour is None:
            factors.append(factor)
            continue
        factors.append(behaviour**exponent)
        replaced = True
        equivalents.append(factors[-1])
    if waves and not all(factor in equivalents or _is_exp_log(factor, z) for factor in factors):
        # a factor like 1/cos(2*sqrt(z)) would cancel the wave, and not the rest of the function
        return None
    return mul(*factors) if replaced else None


def _is_exp_log(e: Expr, z: Symbol) -> bool:
    """Whether ``e`` is built from ``z`` and constants by the arithmetic
    operations, real constant powers, ``exp`` and ``log`` (a function of
    a Hardy field in ``z``: it is monotone from some point on)."""
    from sympy_extras.functions.elementary.exponential import Exp, Log
    from .add import Add
    from .mul import Mul
    from .power import Pow
    if not e.has(z) or e == z:
        return True
    if isinstance(e, (Add, Mul)):
        return all(isinstance(a, Expr) and _is_exp_log(a, z) for a in e.args)
    if isinstance(e, Pow):
        return not e.exp.has(z) and e.exp.is_real is True and _is_exp_log(e.base, z)
    if isinstance(e, (Exp, Log)):
        argument = e.args[0]
        return isinstance(argument, Expr) and _is_exp_log(argument, z)
    return False


def _moving_gamma_equivalent(f: Expr, z: Symbol, z0: Expr, dir: str, with_gamma: bool = False) -> Optional[Expr]:
    """A function equivalent to ``f`` as ``z`` tends to ``z0`` (the
    quotient tends to 1) when ``f`` is an incomplete gamma function
    ``lowergamma(a, w)`` or ``uppergamma(a, w)`` whose two arguments tend
    to ``+oo``, by the uniform behaviour of the regularised functions:
    with ``tau`` the limit of ``(w - a)/sqrt(2*a)``, finite or infinite,

    ``lowergamma(a, w)/gamma(a) -> (1 + erf(tau))/2``, ``uppergamma(a, w)/gamma(a) -> (1 - erf(tau))/2``

    (``lowergamma(a, w)/gamma(a)`` is the probability that a gamma
    variable of the shape ``a``, of the mean ``a`` and the variance
    ``a``, is at most ``w``, and its distribution function tends
    uniformly to the normal one: the central limit theorem; [DLMF]_
    8.12.3-8.12.7 for the expansion); ``gamma(a)`` times the limit when
    it is not 0. ``lowergamma(x, x)/gamma(x)`` tends to 1/2.

    Kummer's ``hyper((1,), (b,), w)`` with ``b`` and ``w`` tending to
    ``+oo`` likewise, as ``(b - 1)*exp(w)*w**(1 - b)*lowergamma(b - 1,
    w)`` ([DLMF]_ 13.6.5): ``hyper((1,), (x,), x)`` is equivalent to
    ``sqrt(pi*x/2)`` (its limit at infinity stayed unevaluated). ``None``
    for another function or when the limit is 0 or unknown.

    ``with_gamma``: the tail as ``gamma(a)`` times an exp-log function
    (Stirling's formula for the quotient), for an expression which has
    gamma functions: ``gamma(a)`` cancels the one of the regularised
    function, where Gruntz's algorithm took 12 s to compare ``(x - x**(3/
    4))**x*exp(x**(3/4) - x)`` with ``gamma(x)``.

    References
    ==========

    .. [DLMF] NIST Digital Library of Mathematical Functions, 8.12, 13.6.5.
    """
    from sympy_extras.functions.elementary.exponential import exp, log
    from sympy_extras.functions.special.error_functions import erf
    from sympy_extras.functions.special.gamma_functions import LowerGamma, UpperGamma, gamma
    from sympy_extras.functions.special.hyper import Hyper
    from .numbers import pi
    from .power import sqrt
    lower = True
    kummer = 0
    if isinstance(f, Hyper):
        if len(f.ap) != 1 or len(f.bq) != 1:
            return None
        top = f.ap[0]
        if not top.free_symbols and (top.is_positive is True and not isinstance(top, Integer)
                                     or top.is_negative is True and top.is_integer is False):
            return _moving_kummer_equivalent(top, f.bq[0], f.argument, z, z0, dir)
        if not isinstance(top, Integer) or not 1 <= top.p <= 32:
            return None
        kummer = top.p
        a, w = f.bq[0] - 1, f.argument
    elif isinstance(f, (LowerGamma, UpperGamma)):
        first, second = f.args
        if not isinstance(first, Expr) or not isinstance(second, Expr):
            return None
        a, w = first, second
        lower = isinstance(f, LowerGamma)
    else:
        return None
    if not a.has(z) or not w.has(z) or (a.free_symbols | w.free_symbols) != {z}:
        return None
    try:
        if not isinstance(limit(a, z, z0, dir), Infinity) or not isinstance(limit(w, z, z0, dir), Infinity):
            return None
        tau = limit((w - a)/sqrt(2*a), z, z0, dir)
    except (NotImplementedError, ValueError, PoleError):
        return None
    if isinstance(tau, Limit) or tau.has(z) or not (tau.is_finite is True and tau.is_real is True
                                                    or isinstance(tau, (Infinity, NegativeInfinity))):
        return None
    equivalent: Expr
    if isinstance(tau, NegativeInfinity if lower else Infinity):
        # the tail: the integral of exp(-|w - a|*t) over (0, oo)
        equivalent = w**a*exp(-w)/(a - w if lower else w - a)
        if with_gamma and kummer == 0:
            # w**a*exp(-w)/gamma(a) is equivalent to sqrt(a/(2*pi))*exp(a - w + a*log(w/a))
            equivalent = gamma(a)*sqrt(a/(2*pi))*exp(a - w + a*log(w/a))/(a - w if lower else w - a)
    else:
        share = (1 + erf(tau))/2 if lower else (1 - erf(tau))/2
        if share.is_positive is not True:
            return None
        equivalent = gamma(a)*share
    if kummer == 0:
        return equivalent
    # hyper((1,), (a + 1,), w) = a*exp(w)*w**(-a)*lowergamma(a, w) (DLMF 13.6.5)
    # (with Stirling's formula for gamma(a), sqrt(2*pi/a)*(a/e)**a: no gamma function is left)
    equivalent = a/(a - w) if isinstance(tau, NegativeInfinity) else \
        sqrt(2*pi*a)*exp(w - a + a*log(a/w))*(1 + erf(tau))/2
    if kummer == 1:
        return equivalent
    # hyper((n,), (b,), w) = P*hyper((1,), (b,), w) + Q by the relation between three functions contiguous in
    # the upper parameter, k*M(k + 1) = (2*k - b + w)*M(k) + (b - k)*M(k - 1), M(0) = 1 (DLMF 13.3.1)
    b = a + 1
    before: tuple[Expr, Expr] = (Integer(0), Integer(1))
    current: tuple[Expr, Expr] = (Integer(1), Integer(0))
    for k in range(1, kummer):
        following = (((2*k - b + w)*current[0] + (b - k)*before[0])/k, ((2*k - b + w)*current[1] + (b - k)*before[1])/k)
        before, current = current, following
    leading = current[0].expand()*equivalent
    total = leading + current[1].expand()
    # equivalent to the function when the term which is known up to a factor tending to 1 is not
    # cancelled: it stays within a constant multiple of the sum
    try:
        weight = limit(leading/total, z, z0, dir)
    except (NotImplementedError, ValueError, PoleError):
        return None
    if isinstance(weight, Limit) or weight.has(z) or weight.is_finite is not True:
        return None
    return total


def _moving_kummer_equivalent(a: Expr, b: Expr, w: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """A function equivalent to Kummer's ``hyper((a,), (b,), w)`` as ``z``
    tends to ``z0`` for a positive number ``a`` when ``b`` and ``w`` tend
    to ``+oo``, from Laplace's method on Euler's integral ([DLMF]_ 13.4.1)

    ``gamma(b)/(gamma(a)*gamma(b - a))*Integral(exp(w*t)*t**(a - 1)*(1 - t)**(b - a - 1), (t, 0, 1))``,

    whose exponent ``w*t + beta*log(1 - t)``, ``beta = b - a - 1``, has
    its maximum at ``t = 1 - beta/w``. With ``sigma`` the limit of ``(w -
    b)/sqrt(b)`` (the place of the maximum in units of its width):

    - ``sigma = -oo``: the end ``t = 0`` leads, ``(b/(b - w))**a``;
    - ``sigma`` finite: the maximum is at the end within its width, and
      with ``t = s/sqrt(beta)`` the integral is that of ``s**(a -
      1)*exp(sigma*s - s**2/2)`` over ``(0, oo)`` (a parabolic cylinder
      function, here by its two series): ``b**(a/2)/gamma(a)*2**(a/2 -
      1)*(gamma(a/2)*hyper((a/2,), (1/2,), sigma**2/2) + sqrt(2)*sigma*
      gamma((a + 1)/2)*hyper(((a + 1)/2,), (3/2,), sigma**2/2))``;
    - ``sigma = +oo``: the maximum is inside, ``b**a/gamma(a)*(1 -
      b/w)**(a - 1)*exp(w - beta + beta*log(beta/w))*sqrt(2*pi*b)/w``

    (``gamma(b)/gamma(b - a)`` is equivalent to ``b**a``; [DLMF]_ 13.8 for
    the expansions of which these are the first terms). For ``a = 1``
    these are the equivalents of :func:`_moving_gamma_equivalent`.
    ``hyper((1/3,), (x,), x)`` is equivalent to ``2**(-5/6)*gamma(1/6)/
    gamma(1/3)*x**(1/6)`` (its limit at infinity stayed unevaluated).
    ``None`` when ``sigma`` is not found. When ``w`` tends to ``-oo``
    the integrand decreases from ``t = 0`` whatever ``b`` does, and the
    equivalent is the first one, ``(b/(b - w))**a``.

    A negative number ``a`` which is not an integer has the same three
    equivalents: they are analytic in ``a`` (the second one is
    ``b**(a/2)*exp(sigma**2/4)*D(-a, -sigma)`` with the parabolic
    cylinder function ``D``), and the relation between the functions
    contiguous in ``a`` ([DLMF]_ 13.3.1), ``(b - a)*M(a - 1) = a*M(a + 1)
    - (2*a - b + w)*M(a)``, carries them from ``a + 1`` and ``a + 2`` to
    ``a`` wherever the equivalent found is not 0: the second one has
    zeros in ``sigma`` for ``a < 0`` (``None`` at them), the third one
    has the sign of ``1/gamma(a)``, and beside it the end ``t = 0`` gives
    ``(b/(b - w))**a``, smaller by ``sigma**(2*a - 1)*exp(sigma**2/2)``.
    ``hyper((-1/3,), (x,), x)`` is equivalent to ``2**(-7/6)*gamma(-1/6)/
    gamma(-1/3)/x**(1/6)`` (checked against ``mpmath.hyp1f1`` like the
    others).

    References
    ==========

    .. [DLMF] NIST Digital Library of Mathematical Functions, 13.3.1, 13.4.1, 13.8.
    """
    from sympy_extras._numeric import reliable_complex
    from sympy_extras.functions.elementary.exponential import exp, log
    from sympy_extras.functions.special.gamma_functions import gamma
    from sympy_extras.functions.special.hyper import hyper
    from .numbers import pi
    from .power import sqrt
    if not b.has(z) or not w.has(z) or (b.free_symbols | w.free_symbols) != {z}:
        return None
    try:
        if not isinstance(limit(b, z, z0, dir), Infinity):
            return None
        argument = limit(w, z, z0, dir)
        if isinstance(argument, NegativeInfinity):
            # exp(w*t) decreases too: the end t = 0 leads as for sigma = -oo (hyper((1/3,), (x,), -x) tends
            # to 2**(-1/3); its limit stayed unevaluated)
            return (b/(b - w))**a
        if not isinstance(argument, Infinity):
            return None
        sigma = limit((w - b)/sqrt(b), z, z0, dir)
    except (NotImplementedError, ValueError, PoleError):
        return None
    if isinstance(sigma, NegativeInfinity):
        return (b/(b - w))**a
    if isinstance(sigma, Infinity):
        beta = b - a - 1
        return b**a/gamma(a)*(1 - b/w)**(a - 1)*exp(w - beta + beta*log(beta/w))*sqrt(2*pi*b)/w
    if isinstance(sigma, Limit) or sigma.has(z) or not (sigma.is_finite is True and sigma.is_real is True):
        return None
    half = a/2
    if _is_number(sigma, 0):
        return b**half*2**(half - 1)*gamma(half)/gamma(a)
    one_half = Rational(1, 2)
    integral = 2**(half - 1)*(gamma(half)*hyper((half,), (one_half,), sigma**2/2)
                              + sqrt(Integer(2))*sigma*gamma(half + one_half)
                              * hyper((half + one_half,), (Rational(3, 2),), sigma**2/2))
    if a.is_positive is not True:
        # the integral is positive for a > 0; its continuation has zeros in sigma
        value = reliable_complex(integral, 30)
        if value is None or abs(value) < 1e-20:
            return None
    return b**half*integral/gamma(a)


def _hypergeometric_closed_form(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """``e`` with its hypergeometric functions of ``z`` (in the argument
    only) replaced by their closed forms, when ``hyperexpand`` has one for
    each without hypergeometric functions and the closed form has the
    values of the function at three points on the way of ``z`` to ``z0``;
    ``None`` otherwise.

    A limit of ``hyper((1, 1), (2,), -x)`` at infinity stayed unevaluated
    (the function has no leading term there): it is that of ``log(x +
    1)/x``. The closed forms are compared numerically with the function
    because an expansion holds on a branch, which need not be the one of
    the function on the whole way (on the cut of a 2F1 beyond 1)."""
    from sympy_extras._numeric import reliable_complex
    from sympy_extras._timeout import attempt
    from sympy_extras.functions.special.elliptic_integrals import EllipticE, EllipticK
    from sympy_extras.functions.special.hyper import Hyper, MeijerG
    from sympy_extras.simplify.hyperexpand import hyperexpand
    functions = [h for h in e.atoms(Hyper) | e.atoms(MeijerG) if isinstance(h, (Hyper, MeijerG)) and h.has(z)]
    if not functions or e.free_symbols != {z}:
        return None
    points = _approach_points(z0, dir)
    if points is None:
        return None
    closed_forms: dict[Basic, Basic] = {}
    for h in functions:
        if any(a.has(z) for a in h.ap + h.bq):
            return None
        closed = hyperexpand(h)
        if closed.atoms(Hyper) or closed.atoms(MeijerG) or closed.has(nan, zoo, oo, -oo):
            return None
        if closed.has(EllipticK, EllipticE) and _tends_to_one(h.argument, z, z0, dir):
            # (the limit writes these as the hypergeometric function again, see _elementary_hypergeometric)
            return None
        for point in points:
            # (within a time: mpmath sums a 3F2 beyond 1 by extrapolation, for minutes)
            value = attempt(lambda: reliable_complex(h, 20, {z: point}), _NUMERIC_SECONDS, native=True)
            other = attempt(lambda: reliable_complex(closed, 20, {z: point}), _NUMERIC_SECONDS, native=True)
            if value is None or other is None or abs(value - other) > 1e-9*(1 + abs(value)):
                return None
        closed_forms[h] = closed
    return as_expr(e.xreplace(closed_forms))


def _unbounded_hypergeometric(e: Expr, z: Symbol, z0: Expr, dir: str) -> bool:
    """Whether ``e`` has a hypergeometric function whose argument is
    not known to stay finite as ``z`` tends to ``z0``: Gruntz's algorithm
    has no mrv set for it."""
    from sympy_extras.functions.special.hyper import Hyper, MeijerG
    for h in e.atoms(Hyper) | e.atoms(MeijerG):
        if isinstance(h, (Hyper, MeijerG)) and h.argument.has(z):
            try:
                at = limit(h.argument, z, z0, dir)
            except (NotImplementedError, ValueError, PoleError):
                return True
            if at.is_finite is not True:
                return True
            if isinstance(h, Hyper) and len(h.ap) == len(h.bq) + 1 and _is_number(at, 1):
                # the singular point of the function, where it has no series
                return True
    return False


def _variable_in_parameters(e: Expr, z: Symbol) -> bool:
    """Whether a function of ``e`` has ``z`` in an argument which is not
    an expression (the parameter tuples of ``hyper`` and ``meijerg``)."""
    from .basic import preorder_traversal
    for node in preorder_traversal(e):
        if isinstance(node, Expr) and node.is_Function and any(
                not isinstance(argument, Expr) and argument.has(z) for argument in node.args):
            return True
    return False


def _finite_constants(e: Basic, z: Symbol) -> bool:
    """Whether every part of ``e`` without the variable is known to be
    finite (``gamma(1 - j)/x`` with an integer ``j`` is not: where the
    gamma function has a pole it is ``zoo`` whatever ``x``, and its limit
    at infinity says nothing of its values)."""
    if z not in e.free_symbols:
        return not isinstance(e, Expr) or e.is_finite is True
    return all(_finite_constants(a, z) for a in e.args)


def _has_infinite_value(e: Basic) -> bool:
    """Whether ``oo``, ``-oo``, ``zoo`` or ``nan`` is written in ``e``
    elsewhere than in the limits of a sum or product (the constant
    ``Sum(f(n), (n, 1, oo))`` of an expansion is a number: with it as the
    coefficient of a leading term the limit stayed unevaluated)."""
    from sympy_extras.concrete.expr_with_limits import ExprWithLimits
    if isinstance(e, (NaN, Infinity, NegativeInfinity, ComplexInfinity)):
        return True
    if isinstance(e, ExprWithLimits):
        return _has_infinite_value(e.function)
    return any(_has_infinite_value(a) for a in e.args)


def _complex_infinity_on_the_way(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """``zoo`` when ``e``, in which ``zoo`` is written (the value of a
    function at a pole in a parameter: ``gamma(1 - a)*f(x)`` at ``a =
    2``), is ``zoo`` at every point of the approach of ``z`` to ``z0``,
    so that this is its limit: ``zoo`` itself, ``zoo`` times factors
    which are finite and not 0 there (``zoo*log(x)`` at 1, where the
    logarithm has the limit 0 without taking the value), one such term
    plus terms which are finite there. ``None`` when this is not
    established (two infinite terms, a factor which may vanish on the
    way)."""
    from .add import Add, add
    from .mul import Mul, mul
    if isinstance(e, ComplexInfinity):
        return zoo
    if isinstance(e, Mul):
        factors = [a for a in e.args if isinstance(a, Expr)]
        infinite = [a for a in factors if isinstance(a, ComplexInfinity)]
        others = [a for a in factors if not isinstance(a, ComplexInfinity)]
        if len(infinite) != 1 or len(factors) != len(e.args):
            return None
        return zoo if _finite_on_the_way(mul(*others), z, z0, dir, True) else None
    if isinstance(e, Add):
        terms = [a for a in e.args if isinstance(a, Expr)]
        with_infinity = [a for a in terms if a.has(zoo)]
        others = [a for a in terms if not a.has(zoo)]
        if len(with_infinity) != 1 or len(terms) != len(e.args):
            return None
        if _complex_infinity_on_the_way(with_infinity[0], z, z0, dir) is None:
            return None
        return zoo if _finite_on_the_way(add(*others), z, z0, dir, False) else None
    return None


def _finite_on_the_way(e: Expr, z: Symbol, z0: Expr, dir: str, nonzero: bool) -> bool:
    """Whether ``e`` is known to be finite (and, with ``nonzero``, not
    0) at the points next to ``z0`` on the approach: an expression
    without the variable by its assumptions; one with it when it has a
    limit there (its singularities are then away from the point), and
    for ``nonzero`` a limit which is not 0, or a leading term, or
    factors and bases of powers of which this holds."""
    from .mul import Mul
    from .power import Pow
    from sympy_extras.functions.elementary.exponential import Exp
    if e.has(nan, oo, -oo, zoo):
        return False
    if not e.has(z):
        return e.is_finite is True and (not nonzero or e.is_zero is False)
    if not _finite_constants(e, z):
        return False
    if nonzero and isinstance(e, Mul):
        return all(isinstance(a, Expr) and _finite_on_the_way(a, z, z0, dir, True) for a in e.args)
    if nonzero and isinstance(e, Pow) and not e.exp.has(z) and e.exp.is_finite is True:
        return _finite_on_the_way(e.base, z, z0, dir, True)
    if nonzero and isinstance(e, Exp):
        # (no value of the exponential is 0)
        return _finite_on_the_way(as_expr(e.args[0]), z, z0, dir, False)
    try:
        value = limit(e, z, z0, dir)
    except (ValueError, PoleError):
        return False
    if isinstance(value, (Limit, NaN)) or value.has(z) or value.has(nan):
        return False
    if not nonzero or value.is_zero is False:
        return True
    if value.is_zero is not True:
        return False
    # the limit 0: a leading term says that the value 0 is not taken next to the point
    newz: Symbol
    if isinstance(z0, (Infinity, NegativeInfinity)):
        newz = Dummy('z', positive=True)
        shifted = e.subs(z, (1 if isinstance(z0, Infinity) else -1)/newz)
    else:
        newz = _shifted_variable(z, z0, dir)
        shifted = e.subs(z, newz + z0)
    try:
        coeff, _ = as_expr(shifted).leadterm(newz, cdir=Integer(-1 if dir == '-' and newz == z else 1))
    except (ValueError, NotImplementedError, PoleError):
        return False
    return coeff.is_zero is False and not coeff.has(nan, zoo)


def _without_reciprocal_gammas(e: Expr, z: Symbol, z0: Expr) -> Expr:
    """``e`` without its terms which are exactly 0 for every large value of
    the integer variable ``z``: the products with ``1/gamma(a)``, ``a`` an
    integer which tends to ``-oo``, and other factors which are finite (the
    limit of ``gamma(n + 1)/(gamma(k)*gamma(n - k + 2))``, the
    antidifference of a sum of binomials)."""
    from sympy_extras.functions.elementary.exponential import Exp, Log
    from sympy_extras.functions.special.gamma_functions import Gamma
    from .add import Add, add
    from .function import Application
    from .mul import Mul
    from .power import Pow
    if not isinstance(z0, (Infinity, NegativeInfinity)):
        return e

    def end(a: Expr) -> Expr:
        # of an argument linear in the variable, whose limit is the sign of its slope
        slope = a.diff(z)
        if slope.has(z) or slope.is_extended_real is not True:
            return nan
        ahead = slope if isinstance(z0, Infinity) else -slope
        return oo if ahead.is_positive is True else -oo if ahead.is_negative is True else nan

    def zero(f: Expr) -> bool:
        return isinstance(f, Pow) and isinstance(f.base, Gamma) and f.exp.is_negative is True and not f.exp.has(z) \
            and as_expr(f.base.args[0]).is_integer is True and end(as_expr(f.base.args[0])) == -oo

    def finite(f: Expr) -> bool:
        for node in f.atoms(Application):
            if not node.has(z) or isinstance(node, Exp):
                continue
            if not isinstance(node, (Gamma, Log)) or end(as_expr(node.args[0])) != oo:
                return False
        return not f.has(nan, zoo, oo, -oo)

    terms: list[Expr] = []
    for term in Add.make_args(e):
        factors = Mul.make_args(term)
        vanishing = [f for f in factors if zero(f)]
        if not vanishing or not all(finite(f) for f in factors if f not in vanishing):
            terms.append(term)
    return add(*terms)


def _has_sign(z: Symbol) -> bool:
    """Whether the assumptions of ``z`` say something of its sign."""
    return any(v is not None for v in (z.is_positive, z.is_negative, z.is_nonnegative, z.is_nonpositive))


def _sum_with(e: Expr, z: Symbol) -> bool:
    """Whether a sum with ``z`` occurs in ``e``."""
    from .add import Add
    return any(node.has(z) for node in e.atoms(Add))


def imaginary_part_on_the_way(a: Expr, z: Symbol, z0: Expr, dir: str) -> tuple[Optional[Expr], Symbol, Expr]:
    """``(im, t, p)``: the imaginary part of ``a`` on the way of ``z`` to
    ``z0`` in a positive variable ``t`` which goes to ``p`` (0 or ``oo``);
    ``im`` is ``None`` when it is not known."""
    from sympy_extras.functions.elementary.complexes import Im, Re
    t = Dummy('t', positive=True)
    way: Expr
    point: Expr = Integer(0)
    if isinstance(z0, (Infinity, NegativeInfinity)):
        way, point = (t if isinstance(z0, Infinity) else -t), oo
    else:
        way = z0 - t if dir == '-' else z0 + t
    moved = as_expr(a.subs(z, way))
    if moved.is_extended_real is True:
        return Integer(0), t, point
    _, imaginary = moved.as_real_imag()
    return (None if imaginary.has(Re, Im) else imaginary), t, point


def leaves_the_real_axis(a: Expr, z: Symbol, z0: Expr, dir: str) -> bool:
    """Whether the imaginary part of ``a`` is known not to tend to 0 as
    ``z`` tends to ``z0``."""
    if a.is_extended_real is True:
        return False
    imaginary, t, point = imaginary_part_on_the_way(a, z, z0, dir)
    if imaginary is None or imaginary.is_zero is True:
        return False
    try:
        end = limit(imaginary, t, point, '+')
    except (NotImplementedError, ValueError, PoleError):
        return True
    return end.is_zero is not True and not (end.free_symbols and end.is_zero is None)


def wave_bound(node: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """A bound of the modulus of the sine or cosine ``node`` whose argument
    goes to an infinity with a bounded imaginary part: ``cosh(c)`` for the
    limit ``c`` of this; ``None`` for the other functions and arguments."""
    from sympy_extras.functions.elementary.hyperbolic import cosh
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    if not isinstance(node, (Sin, Cos)):
        return None
    imaginary, t, point = imaginary_part_on_the_way(node.args[0], z, z0, dir)
    if imaginary is None:
        return None
    try:
        end = limit(imaginary, t, point, '+')
    except (NotImplementedError, ValueError, PoleError):
        return None
    return cosh(end) if end.is_number and end.is_finite is True and not end.has(Limit) else None


def _complex_waves(e: Expr, z: Symbol, z0: Expr, dir: str) -> bool:
    """Whether ``e`` has a trigonometric function whose argument goes to
    an infinity off the real axis."""
    from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan
    for node in e.atoms(Sin, Cos, Tan, Cot, Sec, Csc):
        a = node.args[0]
        if isinstance(a, Expr) and a.has(z) and a.is_extended_real is not True:
            try:
                end = limit(a, z, z0, dir)
            except (NotImplementedError, ValueError, PoleError):
                continue
            if isinstance(end, (Infinity, NegativeInfinity)) and leaves_the_real_axis(a, z, z0, dir):
                return True
    return False


def _known_not_real(a: Expr, z: Symbol, z0: Expr, dir: str) -> bool:
    """Whether ``a`` is known to have an imaginary part at a point near
    ``z0`` on the side ``dir``."""
    from .evalf import numeric_value
    if a.free_symbols != {z} or a.is_extended_real is True:
        return False
    imaginary, t, point = imaginary_part_on_the_way(a, z, z0, dir)
    if imaginary == 0:
        return False
    near = Rational(1, 10**6)
    way = z0 - near if dir == '-' else z0 + near
    if point == oo:
        way = Integer(10**6 if isinstance(z0, Infinity) else -10**6)
    value = numeric_value(as_expr(a.subs(z, way)), 100)
    return value is not None and abs(value.imag) > abs(value)*mpmath.mpf(2)**(-80)


def _shifted_variable(z: Symbol, z0: Expr, dir: str) -> Symbol:
    """The variable ``h`` of ``z = z0 + h``, which goes to ``0`` from
    ``dir``: ``z`` itself when its assumptions say nothing of its sign,
    otherwise a dummy of the sign of the direction (not in SymPy: the
    shifted ``z`` kept the assumptions of ``z``, so ``z = 1 + z`` with
    ``z`` positive went to ``1`` from the right whatever the direction,
    and ``limit(atanh(u) + log(1 - u)/2, u, 1, '-')`` was ``-log(2)/2``,
    sympy-extras#25)."""
    if not _has_sign(z):
        return z
    if z.is_extended_real is True and z0.is_extended_real is True and dir in ('+', '-'):
        return Dummy('h', positive=True) if dir == '+' else Dummy('h', negative=True)
    return Dummy('h')


def signed_infinity_of(value: Expr) -> Optional[Expr]:
    """``s`` for a limit ``oo*sign(s)`` or ``-oo*sign(s)`` in which ``s``
    is a real expression of the parameters whose sign their assumptions
    do not decide (``a*x`` at ``oo`` for a real ``a``); ``None`` for
    another value."""
    from sympy_extras.functions.elementary.complexes import Sign
    from .mul import Mul
    if not isinstance(value, Mul) or len(value.args) != 2:
        return None
    infinite = [t for t in value.args if isinstance(t, (Infinity, NegativeInfinity))]
    signs = [t for t in value.args if isinstance(t, Sign)]
    if len(infinite) != 1 or len(signs) != 1:
        return None
    s = signs[0].args[0]
    if not isinstance(s, Expr):
        return None
    # (x/a at oo is oo*sign(1/a): the sign of its base, which is asked for as that of 1/a, so that no case a = 0
    # is made, where the problem is not defined)
    base = _reciprocal_base(s)
    if not base.free_symbols or base.is_extended_real is not True \
            or base.is_extended_nonnegative is not None or base.is_extended_nonpositive is not None:
        return None
    return s


def _oscillating_power_in_sum(e: Expr, z: Symbol) -> bool:
    """Whether ``e`` has a power of a function of ``z`` with a
    trigonometric function of ``z`` in the exponent (``x**sin(x)``) inside
    a sum, whose leading term is then no leading term: the order of the
    power swings with the exponent."""
    from .add import Add
    from .power import Pow
    powers = [p for p in e.atoms(Pow) if isinstance(p, Pow) and p.base.has(z) and _has_waves(p.exp, z)]
    return any(isinstance(s, Add) and s.has(p) for s in e.atoms(Add) for p in powers)


def _squeezed_power(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """The limit of a sum ``c*B**h + R`` in which ``B`` tends to ``oo`` or
    ``-oo`` and the exponent ``h`` oscillates between the real bounds
    ``m`` and ``M`` (``x**sin(x) + x`` at ``oo``), ``R`` and the constant
    ``c != 0`` without such a power; ``None`` when it is not found so.

    On the way ``|B**h| = |B|**h`` lies between ``|B|**m`` and ``|B|**M``
    (``|B| > 1``, ``h`` real), so the power is negligible beside an ``R``
    tending to an infinity with ``|B|**M/R -> 0``: the limit is that of
    ``R`` (``x**sin(x) - x**2`` at ``oo`` and at ``-oo``, where the power
    takes complex values). Where ``B`` is real and tends to ``oo`` and ``c``
    is real the sum lies between ``R + c*B**m`` and ``R + c*B**M`` (in the order of
    the sign of ``c``): the limit is ``oo`` when the lower one tends to
    ``oo``, ``-oo`` when the upper one tends to ``-oo``, and their common
    limit when they have the same (``x**sin(x) + x`` at ``oo`` is at least
    ``x + 1/x``). The series, which took the power for a bounded one,
    are not asked: the limit of ``x**sin(x) - x`` at ``oo``, whose values
    accumulate on ``[-oo, 0]``, is not found."""
    from .accumbounds import AccumBounds
    from .add import Add, add
    from .mul import mul
    from .power import Pow, pow
    if not isinstance(e, Add) or (z0.is_infinite is not True and dir not in ('+', '-')):
        return None
    terms = [t for t in e.args if isinstance(t, Expr)
             and any(isinstance(p, Pow) and p.base.has(z) and _has_waves(p.exp, z) for p in t.atoms(Pow))]
    if len(terms) != 1:
        return None
    term = terms[0]
    c, power = term.as_independent(z, as_Add=False)
    if not isinstance(power, Pow) or c.is_zero is not False or c.is_finite is not True:
        return None
    base, h = power.base, power.exp
    rest = add(*[t for t in e.args if isinstance(t, Expr) and t is not term])
    try:
        bounds = limit(h, z, z0, dir)
        growth = limit(base, z, z0, dir)
        whole = limit(rest, z, z0, dir)
    except (NotImplementedError, ValueError, TypeError, PoleError):
        return None
    if not isinstance(bounds, AccumBounds) or not isinstance(growth, (Infinity, NegativeInfinity)):
        return None
    low, high = bounds.min, bounds.max
    if not (low.is_number and high.is_number and low.is_finite is True and high.is_finite is True):
        return None
    modulus = base if isinstance(growth, Infinity) else mul(Integer(-1), base)
    try:
        if isinstance(whole, (Infinity, NegativeInfinity)):
            ratio = limit(mul(pow(modulus, high), pow(rest, Integer(-1))), z, z0, dir)
            if ratio == 0:
                return whole
        if not isinstance(growth, Infinity) or c.is_extended_real is not True \
                or as_expr(base.subs(z, _signed_variable(z, z0, dir))).is_extended_real is not True:
            # (the bounds of the power hold for a real base: (x + I)**sin(x) has no order between them)
            return None
        below, above = (low, high) if c.is_positive is True else (high, low)
        lower = limit(add(rest, mul(c, pow(base, below))), z, z0, dir)
        upper = limit(add(rest, mul(c, pow(base, above))), z, z0, dir)
    except (NotImplementedError, ValueError, TypeError, PoleError):
        return None
    if isinstance(lower, Infinity):
        return lower
    if isinstance(upper, NegativeInfinity):
        return upper
    if lower == upper and lower.is_number and lower.is_finite is True and not lower.has(AccumBounds):
        return lower
    return None


def _reciprocal_base(s: Expr) -> Expr:
    """``b`` for ``s = 1/b``, ``s`` itself otherwise."""
    from .power import Pow
    if isinstance(s, Pow) and isinstance(s.exp, Integer) and s.exp.p == -1:
        return s.base
    return s


def _atan_direction(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """The real expression ``s`` of the parameters, of a sign which their
    assumptions do not decide, when the argument of an ``atan`` in ``e``
    tends to ``oo*sign(s)`` (``atan(a*x)`` at ``oo``, ``pi/2`` for ``a >
    0`` and ``-pi/2`` for ``a < 0``); ``None`` when there is none.

    The leading term of such an ``atan`` is written with logarithms,
    ``I*log(-I*a)/2 - I*log(I*a)/2``, right for every real ``a`` but not
    recognised as ``pi/2`` or ``-pi/2``: the limit of ``x*(atan(a*x) -
    pi/2)`` at ``oo`` was ``oo*sign(I*log(-I*a)/2 - I*log(I*a)/2 - pi/2)``,
    which is wrong for ``a > 0`` (it is ``-1/a``)."""
    from sympy_extras.functions.elementary.trigonometric import Atan
    for node in sorted(e.atoms(Atan), key=str):
        u = node.args[0]
        if not isinstance(node, Atan) or not isinstance(u, Expr) or z not in u.free_symbols:
            continue
        parameters = u.free_symbols - {z}
        if not parameters or not all(p.is_extended_real is True for p in parameters):
            continue
        try:
            found = limit(u, z, z0, dir)
        except (NotImplementedError, ValueError, TypeError, PoleError):
            continue
        s = signed_infinity_of(found)
        if s is not None:
            return s
    return None


def _same_for_both_signs(e: Expr, z: Symbol, z0: Expr, dir: str, s: Expr) -> Expr:
    """The limit of ``e`` for ``s > 0`` and for ``s < 0``, ``s`` linear in
    one real parameter ``a`` (or its reciprocal): each found with ``a = r +
    p`` and ``a = r - p`` for a positive ``p`` (``r`` the root of ``s``)
    and written back in ``a``. The same expression for both signs is the
    limit (``atan(a*x) - atan(a*x + 1)`` at ``oo`` is 0, ``x*(atan(a*x) -
    pi*sign(a)/2)`` is ``-1/a``); two finite values ``v`` and ``w`` are
    ``(v + w)/2 + sign(s)*(v - w)/2``, which holds for every real ``a``
    with ``s`` not 0 (``atan(a*x)`` at ``oo`` is ``pi*sign(a)/2``: the sign
    which ``cases=True`` splits); an infinite one raises
    ``UnknownSignError`` for the sign of ``s`` (``x*(atan(a*x) - pi/2)`` is
    ``-1/a`` for ``a > 0`` and ``-oo`` for ``a < 0``), as does an ``s`` of
    another form."""
    from sympy_extras.functions.elementary.complexes import sign
    from .accumbounds import AccumBounds
    asked = UnknownSignError("Result depends on the sign of %s" % (s,))
    base = _reciprocal_base(s)
    if len(base.free_symbols) != 1:
        raise asked
    (a,) = base.free_symbols
    slope = base.diff(a)
    if slope.free_symbols or not isinstance(slope, Rational) or slope == 0:
        raise asked
    root = (a - base/slope).expand()
    if root.has(a):
        raise asked
    p = Dummy('p', positive=True)
    values: list[Expr] = []
    for side in (1, -1):
        moved = as_expr(e.subs(a, root + side*p))
        try:
            found = limit(moved, z, z0, dir)
        except (NotImplementedError, ValueError, TypeError, PoleError):
            raise asked
        if isinstance(found, Limit) or found.has(z) or found.has(Limit):
            raise asked
        values.append(as_expr(found.subs(p, side*(a - root))))
    if values[0] == values[1] or (values[0] - values[1]).expand().cancel() == 0:
        return values[0]
    if any(v.has(oo, -oo, zoo, nan, AccumBounds) for v in values):
        raise asked
    # (a = root + p makes base = slope*p, of the sign of the slope)
    positive, negative = (values[0], values[1]) if slope > 0 else (values[1], values[0])
    return (positive + negative)/2 + sign(base)*(positive - negative)/2


def _int_of(e: Expr) -> int:
    from .numbers import Rational
    if isinstance(e, Integer):
        return e.p
    if isinstance(e, Rational):
        return int(e.p / e.q)
    raise TypeError("an integer is expected, got %s" % (e,))


# PORTED FROM SYMPY: sympy/series/limits.py:Limit.doit (set_signs)
def _set_signs(expr: Expr, z: Symbol, z0: Expr, dir: str) -> Expr:
    """``Abs``, ``sign`` and ``arg`` of arguments of known sign at the
    point replaced (``Abs(x)`` is ``x`` as ``x`` goes to ``0+``)."""
    from sympy_extras.functions.elementary.complexes import Abs, Arg, Sign
    from sympy_extras.functions.special.delta_functions import Heaviside
    from .numbers import pi
    if not expr.args:
        return expr
    newargs = tuple(_set_signs(a, z, z0, dir) if isinstance(a, Expr) else a for a in expr.args)
    if newargs != expr.args:
        expr = as_expr(expr._evaluated(newargs))
    abs_flag = isinstance(expr, Abs)
    arg_flag = isinstance(expr, Arg)
    sign_flag = isinstance(expr, Sign)
    # a step function too, 0 or 1 by the sign of its argument (not in
    # SymPy: the bug, SymPy's too, was that limit(Heaviside(x - 1), x, 0,
    # '+') did not finish, the Taylor terms of the step at -1 being zero
    # however far gruntz expanded it)
    step_flag = isinstance(expr, Heaviside)
    if abs_flag or sign_flag or arg_flag or step_flag:
        inner = expr.args[0]
        if not isinstance(inner, Expr):
            return expr
        try:
            sig = limit(inner, z, z0, dir)
            if sig.is_zero is True:
                sig = limit(1 / inner, z, z0, dir)
        except NotImplementedError:
            return expr
        if sig.is_extended_real is True and sig.is_extended_nonzero is True and _known_not_real(inner, z, z0, dir):
            # not SymPy's: of a limit which is real the function is not (-1 + I*x at 0): Abs(-1 + I*x) is not
            # 1 - I*x, and arg(x + I*x**2) is not 0
            return expr
        if sig.is_extended_real is True:
            if sig.is_extended_negative is True:
                return -inner if abs_flag else Integer(-1) if sign_flag else Integer(0) if step_flag else pi
            if sig.is_extended_positive is True:
                return inner if abs_flag else Integer(1) if sign_flag or step_flag else Integer(0)
    return expr
