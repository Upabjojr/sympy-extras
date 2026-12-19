"""The domain rule of the solvers over the reals: where a Boolean
combination of relations holds when a part of it is not defined.

A relation such as ``1/x > 1``, ``sqrt(x) > 1`` or ``log(x) < 0`` is
undefined at some real numbers: a division by zero, a root of a negative
number, the logarithm of a number which is not positive, a pole of the
tangent, ``asin`` outside ``[-1, 1]``. On its own it is false there (the
solution set of ``sqrt(x) > 1`` is ``(1, oo)``); in a Boolean combination
two rules are possible, and the solvers over the reals
(:func:`sympy_extras.assumptions.solve.solve`,
:func:`sympy_extras.solvers.transcendental.solve_transcendental`) follow
the one they are given by their keyword ``domain_rule``:

``'formula'`` (the default)
    The formula as a whole: a point where any part of the formula is
    undefined is no solution, as for Mathematica's ``Reduce`` over the
    reals. ``(1/x > 1) | (x**2 < 1)`` is ``(-1, 0) U (0, 1)``, and
    ``(sqrt(x) > 1) | (x < 0)`` is ``(1, oo)``.

``'branch'``
    Each relation on its own domain: a relation which is undefined at a
    point is false there, and so is its negation (the undefinedness stays
    with the relation, ``~(sqrt(x) > 1)`` is ``sqrt(x) <= 1``, false at
    ``x = -1``); a disjunction keeps the point when another alternative
    holds, a conjunction drops it. ``(1/x > 1) | (x**2 < 1)`` is ``(-1,
    1)``, and ``(sqrt(x) > 1) | (x < 0)`` is ``(-oo, 0) U (1, oo)``.

``Implies``, ``Xor``, ``Equivalent`` and ``ITE`` are read through their
expansions into ``And``, ``Or`` and negated relations
(``Implies(a, b)`` is ``~a | b``).

The rules differ on disjunctions only, and only when the alternatives
are not defined on the same set: :func:`pieces_by_domain_rule` writes such
a formula as a list of conjunctions of relations, its disjunctive normal
form, each conjunction with the conditions under which the relations of
the others are defined for the rule ``'formula'``; a conjunction is
undefined exactly where one of its relations is, so that the two rules
agree on it, and every solving path of the solvers reads it the same way.
The solutions of the formula are the union of the solutions of the
pieces. The conditions of definition are those of
:func:`defined_where`.

The module imports no SymPy.

Examples
========

>>> from sympy_extras.core import Symbol, sqrt
>>> from sympy_extras.solvers.domainrule import pieces_by_domain_rule
>>> x = Symbol('x')
>>> pieces_by_domain_rule((sqrt(x) > 1) | (x < 0), 'formula', {x})
[sqrt(x) > 1]
>>> pieces_by_domain_rule((sqrt(x) > 1) | (x < 0), 'branch', {x})
[x < 0, sqrt(x) > 1]
"""
from __future__ import annotations

from typing import Literal, Optional, Sequence

from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import Application
from sympy_extras.core.logic import (ITE, And, Boolean, BooleanAtom, Equivalent, Implies, Not, Or, Xor, and_,
    false, not_, or_, true)
from sympy_extras.core.mul import Mul
from sympy_extras.core.numbers import E, Integer
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import Ne, Relational, ge, gt, le, lt, ne
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.exponential import LambertW, Log
from sympy_extras.functions.elementary.hyperbolic import Acosh, Acoth, Acsch, Asech, Atanh, Coth, Csch
from sympy_extras.functions.elementary.trigonometric import (Acos, Acsc, Asec, Asin, Cot, Csc, Sec, Tan, cos,
    sin)
from sympy_extras.sets.sets import Contains

__all__ = ['DomainRule', 'DOMAIN_RULES', 'check_domain_rule', 'defined_where', 'pieces_by_domain_rule']

#: how a Boolean combination is read where one of its relations is
#: undefined (see the module)
DomainRule = Literal['formula', 'branch']

#: the domain rules, the default first
DOMAIN_RULES: tuple[str, ...] = ('formula', 'branch')

#: the most conjunctions a disjunctive normal form is written with
_MAX_PIECES = 64

_ONE = Integer(1)


def check_domain_rule(rule: Optional[str]) -> None:
    """Raise ``ValueError`` for a domain rule which is not one of
    :data:`DOMAIN_RULES` (``None``, for the callers which applied the
    rule already, is accepted)."""
    if rule is not None and rule not in DOMAIN_RULES:
        raise ValueError("domain_rule must be 'formula' or 'branch', not %r" % (rule,))


def _own_conditions(e: Expr) -> list[Boolean]:
    """The conditions under which the outermost function of ``e`` is
    defined and real, its arguments being real numbers."""
    if isinstance(e, Pow):
        base, exponent = e.base, e.exp
        if not base.free_symbols and base.is_positive is True:
            return []
        if exponent.is_integer is True:
            return [] if exponent.is_nonnegative is True else [ne(base, 0)]
        if exponent.is_positive is True:
            return [ge(base, 0)]
        return [gt(base, 0)]
    if isinstance(e, Log):
        return [gt(e.args[0], 0)] if isinstance(e.args[0], Expr) else []
    if not isinstance(e, Application) or not e.args or not isinstance(e.args[0], Expr):
        return []
    u = e.args[0]
    if isinstance(e, (Tan, Sec)):
        return [ne(cos(u), 0)]
    if isinstance(e, (Cot, Csc)):
        return [ne(sin(u), 0)]
    if isinstance(e, (Asin, Acos)):
        return [ge(u, -_ONE), le(u, _ONE)]
    if isinstance(e, (Asec, Acsc)):
        return [or_(le(u, -_ONE), ge(u, _ONE))]
    if isinstance(e, Acosh):
        return [ge(u, _ONE)]
    if isinstance(e, Atanh):
        return [gt(u, -_ONE), lt(u, _ONE)]
    if isinstance(e, Acoth):
        return [or_(lt(u, -_ONE), gt(u, _ONE))]
    if isinstance(e, Asech):
        return [gt(u, 0), le(u, _ONE)]
    if isinstance(e, (Acsch, Coth, Csch)):
        return [ne(u, 0)]
    if isinstance(e, LambertW):
        branch = e.args[1] if len(e.args) > 1 else Integer(0)
        if branch == 0:
            return [ge(u, -1/E)]
        if branch == -1:
            return [ge(u, -1/E), lt(u, 0)]
    return []


def _collect(e: Basic, real: set[Symbol], found: list[Boolean]) -> None:
    if not isinstance(e, Expr):
        return
    if isinstance(e, (Add, Mul, Pow)) or isinstance(e, Application):
        for a in e.args:
            _collect(a, real, found)
    else:
        # (sums, integrals, piecewise functions, ...: taken as defined)
        return
    if not e.free_symbols <= real:
        # (a parameter which may be complex: no real condition is written for it)
        return
    for c in _own_conditions(e):
        if c not in found:
            found.append(c)


def defined_where(e: Expr, real: set[Symbol]) -> list[Boolean]:
    """The conditions under which ``e`` is defined and real, its symbols
    in ``real`` being real numbers: the argument of a logarithm positive,
    the base of a power with an exponent which is not an integer
    nonnegative (positive under a negative exponent; principal roots:
    ``x**(1/3)`` is not real at a negative ``x``), the base of a negative
    integer power nonzero, no pole of a tangent, secant, cotangent or
    cosecant, the arguments of the inverse trigonometric and hyperbolic
    functions in their real domains, the argument of Lambert's function
    at least ``-1/e`` (and negative on the branch ``-1``). The other
    functions (``exp``, ``sin``, ``Abs``, ...) are defined on the real
    line; those with poles of their own (``gamma``) are taken as defined.
    A subexpression with a symbol outside ``real`` gets no condition.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, sqrt
    >>> from sympy_extras.functions import log, asin
    >>> from sympy_extras.solvers.domainrule import defined_where
    >>> x = Symbol('x')
    >>> defined_where(log(sqrt(x) - 1) + 1/x, {x})
    [Ne(x, 0), x >= 0, sqrt(x) - 1 > 0]
    >>> defined_where(asin(2*x), {x})
    [2*x >= -1, 2*x <= 1]
    """
    found: list[Boolean] = []
    _collect(e, real, found)
    return [c for c in found if c is not true]


def _atom_conditions(atom: Boolean, real: set[Symbol]) -> list[Boolean]:
    """The conditions under which a relation (or a membership) is
    defined."""
    if isinstance(atom, Not):
        inner = atom.args[0]
        return _atom_conditions(inner, real) if isinstance(inner, Boolean) else []
    expressions: list[Expr] = []
    if isinstance(atom, Relational):
        expressions = [atom.lhs, atom.rhs]
    elif isinstance(atom, Contains) and isinstance(atom.args[0], Expr):
        expressions = [atom.args[0]]
    found: list[Boolean] = []
    for e in expressions:
        for c in defined_where(e, real):
            if c not in found:
                found.append(c)
    return found


def _nnf(formula: Boolean) -> Boolean:
    """The negation normal form: ``And`` and ``Or`` of relations (negated
    ones reversed) and of negated other atoms."""
    if isinstance(formula, And):
        return and_(*[_nnf(_argument(a)) for a in formula.args])
    if isinstance(formula, Or):
        return or_(*[_nnf(_argument(a)) for a in formula.args])
    if isinstance(formula, Implies):
        first, second = [_argument(a) for a in formula.args]
        return or_(_negated(first), _nnf(second))
    if isinstance(formula, Xor):
        arguments = [_argument(a) for a in formula.args]
        result = arguments[0]
        for a in arguments[1:]:
            result = or_(and_(result, not_(a)), and_(not_(result), a))
        return _nnf(result)
    if isinstance(formula, Equivalent):
        arguments = [_argument(a) for a in formula.args]
        return or_(and_(*[_nnf(a) for a in arguments]), and_(*[_negated(a) for a in arguments]))
    if isinstance(formula, ITE):
        c, a, b = [_argument(a) for a in formula.args]
        return or_(and_(_nnf(c), _nnf(a)), and_(_negated(c), _nnf(b)))
    if isinstance(formula, Not):
        return _negated(_argument(formula.args[0]))
    return formula


def _negated(formula: Boolean) -> Boolean:
    """The negation normal form of ``~formula``."""
    if isinstance(formula, And):
        return or_(*[_negated(_argument(a)) for a in formula.args])
    if isinstance(formula, Or):
        return and_(*[_negated(_argument(a)) for a in formula.args])
    if isinstance(formula, Not):
        return _nnf(_argument(formula.args[0]))
    if isinstance(formula, (Implies, Xor, Equivalent, ITE)):
        return _negated(_nnf(formula))
    return not_(formula)


def _argument(b: Basic) -> Boolean:
    if not isinstance(b, Boolean):
        raise TypeError('a condition is expected, not %s' % (b,))
    return b


def _literals(formula: Boolean) -> list[Boolean]:
    """The literals of a formula in negation normal form."""
    if isinstance(formula, (And, Or)):
        found: list[Boolean] = []
        for a in formula.args:
            for literal in _literals(_argument(a)):
                if literal not in found:
                    found.append(literal)
        return found
    return [] if isinstance(formula, BooleanAtom) else [formula]


def _has_or(formula: Boolean) -> bool:
    if isinstance(formula, Or):
        return True
    return isinstance(formula, And) and any(_has_or(_argument(a)) for a in formula.args)


def _dnf(formula: Boolean) -> Optional[list[list[Boolean]]]:
    """The conjunctions of literals of the disjunctive normal form of a
    formula in negation normal form; ``None`` past :data:`_MAX_PIECES`."""
    if isinstance(formula, Or):
        terms: list[list[Boolean]] = []
        for a in formula.args:
            inner = _dnf(_argument(a))
            if inner is None:
                return None
            terms.extend(inner)
            if len(terms) > _MAX_PIECES:
                return None
        return terms
    if isinstance(formula, And):
        product: list[list[Boolean]] = [[]]
        for a in formula.args:
            inner = _dnf(_argument(a))
            if inner is None:
                return None
            product = [left + [c for c in right if c not in left] for left in product for right in inner]
            if len(product) > _MAX_PIECES:
                return None
        return product
    if formula is true:
        return [[]]
    if formula is false:
        return []
    return [[formula]]


def pieces_by_domain_rule(formula: Boolean, rule: Optional[DomainRule], real: set[Symbol]) -> Optional[list[Boolean]]:
    """The formulas whose solutions together are the solutions of
    ``formula`` under the domain rule (see the module), each read the same
    way by either rule; ``None`` when the formula is so already (no
    disjunction, or alternatives defined on the same set, or ``rule`` is
    ``None``).

    Parameters
    ==========

    formula : Boolean
        A Boolean combination of relations.
    rule : 'formula', 'branch' or None
        The domain rule.
    real : set of Symbols
        The symbols which are real numbers (the unknowns over the reals,
        the real parameters): the conditions of definition are written
        for the expressions in them only.

    Returns
    =======

    A list of conjunctions (for the rule ``'formula'``, with the
    conditions under which the relations of the other alternatives are
    defined; with either rule, with the conditions under which its
    inequations are defined, which the solving paths would take for true
    where they are not), or ``None``; a formula whose rules agree but which has a
    negation of a conjunction, a disjunction, an implication, ... is
    returned in negation normal form, as one piece (the negation of a
    relation undefined at a point is false there). With the rule ``'formula'`` and a disjunctive
    normal form of more than 64 conjunctions, the formula with the
    conditions of all its relations, as one piece; with the rule
    ``'branch'``, ``None`` then (the formula is solved as it is).

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.solvers.domainrule import pieces_by_domain_rule
    >>> x = Symbol('x')
    >>> pieces_by_domain_rule((1/x > 1) | (x**2 < 1), 'formula', {x})
    [1/x > 1, Ne(x, 0) & (x**2 < 1)]
    >>> pieces_by_domain_rule((log(x) < 0) | (x < -1), 'branch', {x})
    [x < -1, log(x) < 0]
    >>> pieces_by_domain_rule((log(x) < 0) & (x < 2), 'formula', {x}) is None
    True
    """
    check_domain_rule(rule)
    if rule is None:
        return None
    normal = _nnf(formula)
    # (a negation over a conjunction or a disjunction is moved to the relations: ~(Ne(x, 1) | (1/(x - 1) < -1))
    # was {1}, its negated relation with the denominator cleared, (x - 1)*x >= 0 & Ne(x, 1), true at the pole)
    as_it_is = None if normal == formula else [normal]
    literals = _literals(normal)
    conditions = {literal: _atom_conditions(literal, real) for literal in literals}
    first = set(conditions[literals[0]]) if literals else set()
    if not _has_or(normal) or all(set(conditions[literal]) == first for literal in literals):
        inequations = _inequation_conditions(literals, conditions)
        # (the relations are defined on the same set, which the conditions of an inequation are)
        return [and_(normal, *inequations)] if inequations else as_it_is
    terms = _dnf(normal)
    every: list[Boolean] = []
    for literal in literals:
        for c in conditions[literal]:
            if c not in every:
                every.append(c)
    if terms is None:
        return [and_(normal, *every)] if rule == 'formula' else None
    pieces: list[Boolean] = []
    for term in terms:
        own: set[Boolean] = set()
        for literal in term:
            own.update(conditions[literal])
        guard: list[Boolean] = [c for c in every if c not in own] if rule == 'formula' else []
        piece = and_(*term, *guard, *_inequation_conditions(term, conditions))
        if piece is not false and piece not in pieces:
            pieces.append(piece)
    return pieces


def _inequation_conditions(literals: Sequence[Boolean], conditions: dict[Boolean, list[Boolean]]) -> list[Boolean]:
    """The conditions of definition of the inequations among the
    literals, written beside them: the solving paths take an inequation
    for true where its sides are not real numbers (``Ne(asin(x), 0)`` at
    ``x = 4``, where ``asin(4)`` is not real: ``Ne(asin(x), 0) &
    Eq(sqrt(x), 2)`` was ``{4}``)."""
    found: list[Boolean] = []
    for literal in literals:
        if isinstance(literal, Ne):
            for c in conditions[literal]:
                if c not in found:
                    found.append(c)
    return found
