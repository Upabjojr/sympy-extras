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

A relation is read by the solving paths as ``lhs - rhs op 0``, in which
terms may have cancelled (``1/x < 1 + 1/x`` is ``-1 < 0`` there), or
normalised away (``tan(x) < oo`` is true): under either rule the relation
holds only where its sides are defined (``x != 0``, ``cos(x) != 0``), so
the conditions which the difference lost (:func:`lost_conditions`) are
written beside it, and the relation is replaced by its difference.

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
    false, not_, or_, to_boolean, true)
from sympy_extras.core.mul import Mul
from sympy_extras.core.numbers import E, Integer
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import Ne, Relational, ge, gt, le, lt, ne
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.exponential import LambertW, Log
from sympy_extras.functions.elementary.hyperbolic import Acosh, Acoth, Acsch, Asech, Atanh, Coth, Csch
from sympy_extras.functions.elementary.trigonometric import (Acos, Acsc, Asec, Asin, Cot, Csc, Sec, Tan, cos,
    sin)
from sympy_extras.concrete.expr_with_limits import ExprWithLimits
from sympy_extras.functions.elementary.complexes import Atan2
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.special.beta_functions import Beta
from sympy_extras.functions.special.gamma_functions import Gamma, LogGamma, PolyGamma
from sympy_extras.functions.special.zeta_functions import Zeta
from sympy_extras.integrals.integral import Integral
from sympy_extras.sets.fancysets import Integers
from sympy_extras.sets.sets import Contains, contains

__all__ = ['DomainRule', 'DOMAIN_RULES', 'check_domain_rule', 'defined_where', 'lost_conditions',
           'pieces_by_domain_rule']

#: how a Boolean combination is read where one of its relations is
#: undefined (see the module)
DomainRule = Literal['formula', 'branch']

#: the domain rules, the default first
DOMAIN_RULES: tuple[str, ...] = ('formula', 'branch')

#: the most conjunctions a disjunctive normal form is written with
_MAX_PIECES = 64

_ONE = Integer(1)

#: the functions with poles (or cases, or bound variables) of their own, whose conditions are written
#: beside the relations with them
_POLES: tuple[type[Basic], ...] = (Gamma, LogGamma, PolyGamma, Zeta, Beta, Atan2, Piecewise, ExprWithLimits,
                                   Integral)

#: the longest finite sum or product whose terms get their conditions one by one
_MAX_TERMS = 32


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
    if isinstance(e, Gamma):
        return [_not_a_pole(u)]
    if isinstance(e, LogGamma):
        # (log(gamma(u)) on the principal branch is real for u > 0 only: loggamma(-1/2) is 1.27 - pi*I)
        return [gt(u, 0)]
    if isinstance(e, PolyGamma):
        order, v = e.args[0], e.args[1] if len(e.args) > 1 else None
        if isinstance(order, Integer) and order.is_nonnegative is True and isinstance(v, Expr):
            return [_not_a_pole(v)]
        return []
    if isinstance(e, Zeta):
        s = u
        if len(e.args) < 2 or not isinstance(e.args[1], Expr):
            return [ne(s, _ONE)]
        a = e.args[1]
        # (Hurwitz's zeta: a polynomial in a at an integer s <= 0; real at a < 0 for an integer s only)
        return [ne(s, _ONE), or_(gt(a, 0), and_(contains(s, Integers), or_(le(s, 0), not_(contains(a, Integers)))))]
    if isinstance(e, Beta):
        b = e.args[1] if len(e.args) > 1 and isinstance(e.args[1], Expr) else u
        # (gamma(a)*gamma(b)/gamma(a + b): at a pole a = -m, finite for an integer b > 0 with a + b <= 0 only,
        # beta(-1, 1) = -1, beta(-1, 2) = zoo)
        return [or_(_not_a_pole(p), and_(contains(q, Integers), gt(q, 0), le(p + q, 0))) for p, q in ((u, b), (b, u))]
    if isinstance(e, Atan2) and len(e.args) > 1 and isinstance(e.args[1], Expr):
        return [or_(ne(u, 0), ne(e.args[1], 0))]
    if isinstance(e, LambertW):
        branch = e.args[1] if len(e.args) > 1 else Integer(0)
        if branch == 0:
            return [ge(u, -1/E)]
        if branch == -1:
            return [ge(u, -1/E), lt(u, 0)]
    return []


def _not_a_pole(u: Expr) -> Boolean:
    """``u`` is no pole of the gamma function: not an integer ``<= 0``
    (written so that the solvers over the reals take it apart:
    ``u > 0 | ~Contains(u, Integers)``)."""
    return or_(gt(u, 0), not_(contains(u, Integers)))


def _add(found: list[Boolean], conditions: Sequence[Boolean]) -> None:
    for c in conditions:
        if c is not true and c not in found:
            found.append(c)


def _piecewise_conditions(e: Piecewise, real: set[Symbol]) -> list[Boolean]:
    """The conditions under which a piecewise expression is defined:
    the conditions of the first pair defined, those of each later one
    where the earlier ones are false, the expression of each pair
    defined where it is the value, and a condition which holds (a
    piecewise expression with no pair for a point is undefined there,
    ``nan``)."""
    found: list[Boolean] = []
    earlier: list[Boolean] = []
    for pair in e.args:
        reached = and_(*earlier)
        literals = _literals(_nnf(pair.cond))
        own: list[Boolean] = []
        for literal in literals:
            _add(own, _atom_conditions(literal, real))
        if own:
            _add(found, [or_(not_(reached), and_(*own))])
        chosen = and_(reached, pair.cond)
        value = defined_where(pair.expr, real)
        if value and chosen is not false:
            _add(found, [or_(not_(chosen), and_(*value))])
        earlier.append(not_(pair.cond))
    _add(found, [not_(and_(*earlier))])
    return found


def _bound_conditions(e: Expr, real: set[Symbol]) -> list[Boolean]:
    """The conditions under which a sum, a product or an integral is
    defined, as far as they are written: its bounds defined, the parts of
    its function free of the bound variables defined (``1/x`` in
    ``Integral(t/x, (t, 0, 1))``), and the terms of a finite sum or product
    with numeric bounds of at most 32 terms defined. Convergence is not
    examined: an infinite sum, a product or an improper integral is taken
    as convergent."""
    found: list[Boolean] = []
    bound: set[Symbol] = set()
    bounds: list[Expr] = []
    terms: list[Expr] = []
    if isinstance(e, Integral):
        bound.add(e.variable)
        if e.bounds is not None:
            bounds.extend(e.bounds)
    elif isinstance(e, ExprWithLimits):
        limits = e.limits
        for v, lo, hi in limits:
            bound.add(v)
            bounds.extend((lo, hi))
        if len(limits) == 1:
            v, lo, hi = limits[0]
            if isinstance(lo, Integer) and isinstance(hi, Integer) and int(hi) - int(lo) < _MAX_TERMS:
                replaced = [e.function._xreplace_evaluated({v: Integer(k)}) for k in range(int(lo), int(hi) + 1)]
                terms = [t for t in replaced if isinstance(t, Expr)]
    else:
        return found
    for b in bounds:
        _add(found, defined_where(b, real))
    inner: list[Boolean] = []
    _collect(e.function, real - bound, inner)
    _add(found, [c for c in inner if not c.free_symbols & bound])
    for t in terms:
        _add(found, defined_where(t, real))
    return found


def _collect(e: Basic, real: set[Symbol], found: list[Boolean]) -> None:
    if not isinstance(e, Expr):
        return
    if isinstance(e, (Piecewise, Integral, ExprWithLimits)):
        if e.free_symbols <= real:
            _add(found, _piecewise_conditions(e, real) if isinstance(e, Piecewise) else _bound_conditions(e, real))
        return
    if isinstance(e, Pow) and isinstance(e.base, Gamma) and e.exp.is_integer is True and e.exp.is_negative is True:
        # (1/gamma(u) is an entire function, 0 at the poles of gamma(u), as the core evaluates it)
        for a in e.base.args:
            _collect(a, real, found)
        return
    if isinstance(e, (Add, Mul, Pow)) or isinstance(e, Application):
        for a in e.args:
            _collect(a, real, found)
    else:
        return
    if not e.free_symbols <= real:
        # (a parameter which may be complex: no real condition is written for it)
        return
    _add(found, _own_conditions(e))


def defined_where(e: Expr, real: set[Symbol]) -> list[Boolean]:
    """The conditions under which ``e`` is defined and real, its symbols
    in ``real`` being real numbers: the argument of a logarithm positive,
    the base of a power with an exponent which is not an integer
    nonnegative (positive under a negative exponent; principal roots:
    ``x**(1/3)`` is not real at a negative ``x``), the base of a negative
    integer power nonzero, no pole of a tangent, secant, cotangent or
    cosecant, the arguments of the inverse trigonometric and hyperbolic
    functions in their real domains, the argument of Lambert's function
    at least ``-1/e`` (and negative on the branch ``-1``), no pole of
    ``gamma``, ``digamma`` and ``polygamma`` (an integer ``<= 0``), the
    argument of ``loggamma`` positive, ``zeta(s)`` at ``s != 1`` (and
    Hurwitz's ``zeta(s, a)`` real), ``beta`` finite, ``atan2`` not at
    ``(0, 0)``, a piecewise expression with a pair for the point and that
    pair defined, the bounds of a sum, a product or an integral and the
    parts of its function free of the bound variables defined (the terms
    of a short finite sum with numeric bounds each; convergence is not
    examined). The other functions (``exp``, ``sin``, ``Abs``, ...) are
    taken as defined on the real line. A subexpression with a symbol
    outside ``real`` gets no condition.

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
    >>> from sympy_extras.functions import gamma, zeta
    >>> defined_where(gamma(x) + zeta(x), {x})
    [(x > 0) | ~Contains(x, Integers), Ne(x, 1)]
    """
    found: list[Boolean] = []
    _collect(e, real, found)
    return found


def _difference(relation: Relational) -> Optional[Boolean]:
    """The relation as ``lhs - rhs op 0``, evaluated; a relation between
    an expression and ``oo`` or ``-oo`` as its truth where the expression
    is a real number (``tan(x) < oo`` is true, ``Eq(1/x, oo)`` false);
    ``None`` for another infinite side."""
    from sympy_extras.core.relational import eq
    from sympy_extras.core.numbers import Infinity, NegativeInfinity
    lhs, rhs = relation.lhs, relation.rhs
    op = relation.rel_op
    if lhs.is_infinite is True and rhs.is_infinite is not True:
        lhs, rhs = rhs, lhs
        op = {'<': '>', '<=': '>=', '>': '<', '>=': '<=', '==': '==', '!=': '!='}[op]
    if rhs.is_infinite is True:
        if lhs.is_infinite is True or not isinstance(rhs, (Infinity, NegativeInfinity)):
            return None
        if op in ('==', '!='):
            return true if op == '!=' else false
        below = op in ('<', '<=')
        return true if below == isinstance(rhs, Infinity) else false
    relate = {'<': lt, '<=': le, '>': gt, '>=': ge, '==': eq, '!=': ne}[op]
    return relate(lhs - rhs, Integer(0))


def lost_conditions(relation: Boolean, real: set[Symbol]) -> list[Boolean]:
    """The conditions of definition of the sides of a relation which the
    solving paths, which read the relation as ``lhs - rhs op 0``, do not
    see: those which the difference lost because terms cancelled in it
    (``1/x < 1 + 1/x`` is ``-1 < 0`` there, true at ``x = 0``;
    ``sqrt(x) + x > sqrt(x) - 1`` is ``x + 1 > 0``, true at ``x = -1/2``;
    sympy/sympy#32063 IT2), and all of them when a side is infinite
    (``tan(x) < oo`` holds wherever ``tan(x)`` is defined, and only
    there). ``[]`` for another formula.

    >>> from sympy_extras.core import Symbol, sqrt, oo
    >>> from sympy_extras.functions import log, tan
    >>> from sympy_extras.solvers.domainrule import lost_conditions
    >>> x = Symbol('x')
    >>> lost_conditions(sqrt(x) + x > sqrt(x) - 1, {x}), lost_conditions(log(x) < log(x) + 1, {x})
    ([x >= 0], [x > 0])
    >>> lost_conditions(tan(x) < oo, {x}), lost_conditions(1/x > 1, {x})
    ([Ne(cos(x), 0)], [])
    """
    if not isinstance(relation, Relational):
        return []
    lhs, rhs = relation.lhs, relation.rhs
    if not isinstance(lhs, Expr) or not isinstance(rhs, Expr):
        return []
    own = _atom_conditions(relation, real)
    if not own:
        return []
    if lhs.is_infinite is True or rhs.is_infinite is True:
        return own
    difference = lhs - rhs
    kept = defined_where(difference, real) if isinstance(difference, Expr) else []
    return [c for c in own if c not in kept]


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


def _expanded(formula: Boolean) -> Boolean:
    """``Implies``, ``Xor``, ``Equivalent`` and ``ITE`` written with
    ``And``, ``Or`` and ``Not``, none of them evaluated: no pair of
    complementary relations is taken for ``True`` (``(log(x) <= 0) ^
    (log(x) > 0)`` was read as ``True``, true at ``x = -1``, where neither
    relation is defined)."""
    if isinstance(formula, (And, Or)):
        parts = [_expanded(_argument(a)) for a in formula.args]
        return And(*parts) if isinstance(formula, And) else Or(*parts)
    if isinstance(formula, Not):
        return Not(_expanded(_argument(formula.args[0])))
    if isinstance(formula, Implies):
        first, second = [_expanded(_argument(a)) for a in formula.args]
        return Or(Not(first), second)
    if isinstance(formula, Xor):
        arguments = [_expanded(_argument(a)) for a in formula.args]
        result = arguments[0]
        for a in arguments[1:]:
            result = Or(And(result, Not(a)), And(Not(result), a))
        return result
    if isinstance(formula, Equivalent):
        arguments = [_expanded(_argument(a)) for a in formula.args]
        return Or(And(*arguments), And(*[Not(a) for a in arguments]))
    if isinstance(formula, ITE):
        c, a, b = [_expanded(_argument(a)) for a in formula.args]
        return Or(And(c, a), And(Not(c), b))
    return formula


def _polar_dnf(formula: Boolean, positive: bool) -> Optional[list[list[Boolean]]]:
    """The conjunctions of literals of the disjunctive normal form of an
    expanded formula (:func:`_expanded`), negated when ``positive`` is
    false, with no simplification across literals; ``None`` past
    :data:`_MAX_PIECES`."""
    if isinstance(formula, Not):
        return _polar_dnf(_argument(formula.args[0]), not positive)
    if isinstance(formula, (And, Or)):
        inner: list[list[list[Boolean]]] = []
        for a in formula.args:
            part = _polar_dnf(_argument(a), positive)
            if part is None:
                return None
            inner.append(part)
        if isinstance(formula, Or) == positive:
            terms = [term for part in inner for term in part]
            return terms if len(terms) <= _MAX_PIECES else None
        product: list[list[Boolean]] = [[]]
        for part in inner:
            product = [left + [c for c in right if c not in left] for left in product for right in part]
            if len(product) > _MAX_PIECES:
                return None
        return product
    if isinstance(formula, BooleanAtom):
        return [[]] if (formula is true) == positive else []
    return [[formula if positive else not_(formula)]]


def _polar_literals(formula: Boolean, positive: bool, found: list[Boolean]) -> None:
    """The literals of the negation normal form of an expanded formula,
    with no simplification across them."""
    if isinstance(formula, Not):
        _polar_literals(_argument(formula.args[0]), not positive, found)
    elif isinstance(formula, (And, Or)):
        for a in formula.args:
            _polar_literals(_argument(a), positive, found)
    elif not isinstance(formula, BooleanAtom):
        literal = formula if positive else not_(formula)
        if literal not in found:
            found.append(literal)


def _polar_has_or(formula: Boolean, positive: bool) -> bool:
    if isinstance(formula, Not):
        return _polar_has_or(_argument(formula.args[0]), not positive)
    if isinstance(formula, (And, Or)):
        return isinstance(formula, Or) == positive and len(formula.args) > 1 \
            or any(_polar_has_or(_argument(a), positive) for a in formula.args)
    return False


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
    expanded = _expanded(formula)
    literals: list[Boolean] = []
    _polar_literals(expanded, True, literals)
    conditions = {literal: _atom_conditions(literal, real) for literal in literals}
    every: list[Boolean] = []
    for literal in literals:
        _add(every, conditions[literal])
    kept = _literals(normal)
    # (the relations whose difference of the sides lost conditions, by that difference, the conditions beside
    # them (_inequation_conditions): 1/(x - pi) > 1/(x - pi) - 1 is 1 > 0 where Ne(x - pi, 0), sympy/sympy#32063
    # IT2)
    differences: dict[Basic, Basic] = {}
    for literal in literals:
        if isinstance(literal, Relational) and lost_conditions(literal, real):
            difference = _difference(literal)
            if difference is not None:
                differences[literal] = difference

    def by_differences(b: Boolean) -> Boolean:
        return to_boolean(b._xreplace_evaluated(differences)) if differences else b

    # (relations whose conditions the negation normal form lost, a pair of complementary ones taken for
    # True or False)
    lost = any(conditions[literal] and literal not in kept for literal in literals)
    first = set(conditions[literals[0]]) if literals else set()
    if not _polar_has_or(expanded, True) or all(set(conditions[literal]) == first for literal in literals):
        inequations = _inequation_conditions(literals, conditions, real)
        if lost:
            # (the relations are defined on the same set, or the formula is a conjunction: it is undefined
            # where one of them is, by either rule)
            return [and_(by_differences(normal), *every, *inequations)]
        # (the relations are defined on the same set, which the conditions of an inequation are)
        return [and_(by_differences(normal), *inequations)] if inequations else as_it_is
    terms = _polar_dnf(expanded, True)
    if terms is None:
        return [and_(by_differences(normal), *every)] if rule == 'formula' else None
    pieces: list[Boolean] = []
    for term in terms:
        own: set[Boolean] = set()
        for literal in term:
            own.update(conditions[literal])
        guard: list[Boolean] = [c for c in every if c not in own] if rule == 'formula' else []
        piece = and_(*[by_differences(literal) for literal in term], *guard,
                     *_inequation_conditions(term, conditions, real))
        if piece is not false and piece not in pieces:
            pieces.append(piece)
    return pieces


def _inequation_conditions(literals: Sequence[Boolean], conditions: dict[Boolean, list[Boolean]],
                           real: set[Symbol]) -> list[Boolean]:
    """The conditions of definition of the inequations among the
    literals, written beside them: the solving paths take an inequation
    for true where its sides are not real numbers (``Ne(asin(x), 0)`` at
    ``x = 4``, where ``asin(4)`` is not real: ``Ne(asin(x), 0) &
    Eq(sqrt(x), 2)`` was ``{4}``), and those of the relations with a
    function with poles or cases of its own (:data:`_POLES`), which the
    core evaluates at a pole (``loggamma(0)`` is ``oo``, ``gamma(-1)`` is
    ``zoo``): ``(loggamma(x) >= 0) | (sqrt(x) <= 1)`` had ``0``; and
    the conditions which the difference of the sides of a relation lost
    (:func:`lost_conditions`: ``1/x < 1 + 1/x`` was true at ``x = 0``,
    sympy/sympy#32063 IT2)."""
    found: list[Boolean] = []
    for literal in literals:
        if isinstance(literal, Ne) or literal.has(*_POLES):
            selected = conditions[literal]
        else:
            lost = set(lost_conditions(literal, real))
            selected = [c for c in conditions[literal] if c in lost]
        for c in selected:
            if c not in found:
                found.append(c)
    return found
