"""The germ of a ``Piecewise`` at a point: what it is next to the point,
for the series (native, original code).

The series of an expression at ``x = 0`` depends on its values next to
0 only. A ``Piecewise`` there is the branch whose condition holds for the
small positive ``x`` (the series driver brings every point and direction
to ``0`` from the right), the conditions before it failing there: the
condition of each branch is replaced by its truth next to 0, a condition
on the parameters alone (``y < 1``, ``y > 0`` for ``x < y``) where that
truth depends on them. :func:`condition_near_zero` decides a relation
``p(x) op q(x)`` from the leading term of the part of ``p - q`` with
``x`` in it: a part which tends to 0 leaves the sign of the rest, which
decides the relation, and its own sign at the boundary where the rest
vanishes (``x < y`` holds next to 0 for ``y > 0``, and fails at ``y =
0``); a part which grows decides alone.

SymPy's ``Piecewise._eval_nseries`` returns the ``Piecewise`` of the series
of the branches, a node which the series of a product, a power or a
function reads as one term: only its leading term was kept, and
``Piecewise((exp(x), x < 1), (cos(x), True))*sin(x)`` had the series ``x +
O(x**3)`` instead of ``x + x**2 + O(x**3)`` (sympy/sympy#32181 PI2).
:func:`piecewise_series` replaces each ``Piecewise`` by its germ and,
when a ``Piecewise`` is left (conditions on the parameters, or conditions
in ``x`` not decided), brings it to the top (``piecewise_fold``) and
expands each branch on its own: the series is the ``Piecewise`` of the
series of the branches, under conditions which are free of ``x`` where
they are decided.

Examples
========

>>> from sympy_extras.core import symbols, lt, true
>>> from sympy_extras.functions import exp, cos, piecewise
>>> from sympy_extras.functions.elementary._piecewise_germs import condition_near_zero, piecewise_germ
>>> x, y = symbols('x y', real=True)
>>> condition_near_zero(lt(x, y), x), condition_near_zero(lt(x, 1), x), condition_near_zero(lt(x, 0), x)
(y > 0, True, False)
>>> piecewise_germ(piecewise((exp(x), lt(x, 1)), (cos(x), true)), x)
exp(x)
"""
from __future__ import annotations

from typing import Callable, Final, Optional

from sympy_extras.core.add import Add, add, sub
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.coreerrors import PoleError
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import And, Boolean, BooleanFalse, BooleanTrue, Not, Or, and_, false, not_, or_, true
from sympy_extras.core.numbers import Integer, Number
from sympy_extras.core.relational import Eq, Ge, Gt, Le, Lt, Ne, Relational, eq, ge, gt, le, lt, ne
from sympy_extras.core.symbol import Dummy, Symbol

from .piecewise import ExprCondPair, Piecewise, piecewise, piecewise_fold

__all__ = ['condition_near_zero', 'has_piecewise_of', 'piecewise_germ', 'piecewise_germs', 'piecewise_series']

#: how often a part of the difference which tends to a nonzero constant is moved to the other side
_SHIFTS: Final = 2

#: the evaluating function of each relation
_RELATIONS: Final[dict[type[Relational], Callable[[Expr, Expr], Boolean]]] = {
    Eq: eq, Ne: ne, Lt: lt, Le: le, Gt: gt, Ge: ge}

#: the most rounds of :func:`piecewise_germs` (one per level of nesting)
_ROUNDS: Final = 8


def has_piecewise_of(e: Basic, x: Symbol) -> bool:
    """Whether ``e`` has a ``Piecewise`` with ``x`` in it."""
    return any(isinstance(node, Piecewise) and x in node.free_symbols for node in preorder_traversal(e))


def _sign(c: Expr) -> int:
    """``1`` or ``-1`` for a sign which the assumptions decide, else ``0``."""
    if c.is_positive is True:
        return 1
    if c.is_negative is True:
        return -1
    return 0


def _behaviour(part: Expr, x: Symbol) -> Optional[tuple[int, int, Expr]]:
    """How ``part`` behaves for the small positive ``x``, by its leading
    term ``c*x**k*log(x)**m``: ``(1, s, 0)`` when it tends to 0 with the
    sign ``s`` (``0`` when the sign is not decided), ``(-1, s, 0)`` when it
    grows to the infinity of the sign ``s``, ``(0, 0, c)`` when it tends to
    the constant ``c``; ``None`` when the leading term is not found or not
    of that form."""
    from sympy_extras.functions.elementary.exponential import log
    try:
        leading = part.as_leading_term(x, cdir=Integer(1))
    except (NotImplementedError, ValueError, TypeError, PoleError):
        return None
    big = Dummy('L', positive=True)
    leading = leading.subs(log(x), -big)
    if not isinstance(leading, Expr):
        return None
    c, k = leading.as_coeff_exponent(x)
    if x in c.free_symbols or not isinstance(k, Number) or k.is_extended_real is not True:
        return None
    logarithmic = big in c.free_symbols
    if logarithmic:
        m = c.as_coeff_exponent(big)
        if big in m[0].free_symbols or not isinstance(m[1], Number) or m[1].is_positive is not True:
            return None
        sign = _sign(m[0])
    else:
        sign = _sign(c)
    if k.is_positive is True:
        return (1, sign, Integer(0))
    if k.is_negative is True or logarithmic:
        return (-1, sign, Integer(0))
    return (0, 0, c)


#: the relation with its sides exchanged
_REVERSED: Final[dict[type[Relational], type[Relational]]] = {Eq: Eq, Ne: Ne, Lt: Gt, Le: Ge, Gt: Lt, Ge: Le}


def _versus_zero(relation: type[Relational], fixed: Expr) -> Boolean:
    """``fixed relation 0``, with the number of ``fixed`` on the right and
    the rest written without a leading minus sign (``y > 0`` rather than
    ``-y < 0``)."""
    number, rest = fixed.as_coeff_Add()
    if rest.could_extract_minus_sign():
        return _RELATIONS[_REVERSED[relation]](-rest, number)
    return _RELATIONS[relation](rest, -number)


def _relation_near_zero(c: Boolean, x: Symbol) -> Optional[Boolean]:
    """A relation in ``x`` for the small positive ``x`` (see
    :func:`condition_near_zero`)."""
    if not isinstance(c, (Eq, Ne, Lt, Le, Gt, Ge)):
        return None
    difference = sub(c.lhs, c.rhs)
    terms = Add.make_args(difference)
    fixed = add(*[t for t in terms if x not in t.free_symbols])
    moving = add(*[t for t in terms if x in t.free_symbols])
    for _ in range(_SHIFTS + 1):
        if moving == 0:
            return _versus_zero(type(c), fixed)
        found = _behaviour(moving, x)
        if found is None:
            return None
        kind, sign, constant = found
        if kind == 0:
            # the part tends to a constant: moved to the other side
            fixed, moving = add(fixed, constant), sub(moving, constant)
            continue
        if isinstance(c, (Eq, Ne)):
            if sign == 0 and moving.free_symbols - {x}:
                # (a coefficient which vanishes for some values of the parameters: Eq(x*y, 0) at y = 0)
                return None
            # the part is not zero next to 0 (its leading term is not), and moves away from any value
            return false if isinstance(c, Eq) else true
        smaller = isinstance(c, (Lt, Le))
        if kind == -1:
            if sign == 0:
                return None
            return true if (sign < 0) == smaller else false
        if moving.free_symbols - {x} or sign == 0:
            # the part tends to 0 whatever the parameters: the rest decides where it is not zero
            if fixed.is_zero is not False:
                return None
            return _versus_zero(Lt if smaller else Gt, fixed)
        # fixed + part < 0 next to 0: fixed < 0, or fixed = 0 and the part negative there
        if smaller:
            return _versus_zero(Lt if sign > 0 else Le, fixed)
        return _versus_zero(Ge if sign > 0 else Gt, fixed)
    return None


def condition_near_zero(c: Boolean, x: Symbol) -> Optional[Boolean]:
    """The condition ``c`` for every small positive ``x``: a condition
    without ``x`` (``True``, ``False`` or one on the parameters), ``None``
    when it is not decided (an atom which is no relation, a leading term
    which is not found, a sign which depends on the parameters at a
    boundary).

    >>> from sympy_extras.core import symbols, lt, le, gt, eq, ne
    >>> from sympy_extras.functions import sin
    >>> from sympy_extras.functions.elementary._piecewise_germs import condition_near_zero
    >>> x, y = symbols('x y', real=True)
    >>> condition_near_zero(le(x, y), x), condition_near_zero(gt(sin(x), y), x)
    (y > 0, y <= 0)
    >>> condition_near_zero(lt(1/x, 1), x), condition_near_zero(eq(x, 0), x), condition_near_zero(ne(x, 0), x)
    (False, False, True)
    """
    if x not in c.free_symbols:
        return c
    if isinstance(c, (And, Or)):
        parts: list[Boolean] = []
        for a in c.args:
            if not isinstance(a, Boolean):
                return None
            part = condition_near_zero(a, x)
            if part is None:
                return None
            parts.append(part)
        return and_(*parts) if isinstance(c, And) else or_(*parts)
    if isinstance(c, Not):
        inner = c.args[0]
        if not isinstance(inner, Boolean):
            return None
        decided = condition_near_zero(inner, x)
        return None if decided is None else not_(decided)
    return _relation_near_zero(c, x)


def piecewise_germ(p: Piecewise, x: Symbol) -> Optional[Expr]:
    """The ``Piecewise`` ``p`` for the small positive ``x``: its branches
    with the conditions of :func:`condition_near_zero`, those which fail
    dropped and those after one which holds too, so that a single branch
    is its expression; ``None`` when a condition is not decided or no
    branch holds next to 0."""
    pairs: list[tuple[Expr, Boolean]] = []
    for pair in p.args:
        if not isinstance(pair, ExprCondPair):
            return None
        condition = condition_near_zero(pair.cond, x)
        if condition is None:
            return None
        if isinstance(condition, BooleanFalse):
            continue
        pairs.append((pair.expr, condition))
        if isinstance(condition, BooleanTrue):
            break
    if not pairs:
        return None
    return piecewise(*pairs)


def piecewise_germs(e: Expr, x: Symbol) -> Expr:
    """``e`` with each ``Piecewise`` in ``x`` replaced by its germ next to
    ``0`` on the right (:func:`piecewise_germ`) where it is found; a
    ``Piecewise`` inside a branch which is kept is replaced in the next
    round."""
    for _ in range(_ROUNDS):
        rules: dict[Basic, Basic] = {}
        for node in preorder_traversal(e):
            if isinstance(node, Piecewise) and x in node.free_symbols and node not in rules:
                germ = piecewise_germ(node, x)
                if germ is not None and germ != node:
                    rules[node] = germ
        if not rules:
            return e
        replaced = e._xreplace_evaluated(rules)
        if not isinstance(replaced, Expr):
            return e
        e = replaced
    return e


def piecewise_series(e: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """The series of ``e`` at ``x = 0`` from the right for an ``e`` with a
    ``Piecewise`` in ``x`` (the driver :func:`sympy_extras.core.series.series`
    calls it there): the series of the germs (:func:`piecewise_germs`), or,
    when a ``Piecewise`` is left, the ``Piecewise`` of the series of the
    branches of ``e`` brought to the top. ``None`` when ``e`` cannot be
    brought to that form."""
    from sympy_extras.core.series import series
    germ = piecewise_germs(e, x)
    if not has_piecewise_of(germ, x):
        return series(germ, x, Integer(0), n, '+', logx, cdir)
    folded = piecewise_fold(germ)
    if not isinstance(folded, Piecewise):
        return None
    pairs: list[tuple[Expr, Boolean]] = []
    for pair in folded.args:
        if not isinstance(pair, ExprCondPair) or has_piecewise_of(pair.expr, x):
            return None
        pairs.append((series(pair.expr, x, Integer(0), n, '+', logx, cdir), pair.cond))
    return piecewise(*pairs)
