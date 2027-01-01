"""Relations in one real unknown solved by taking logarithms.

Two equivalences on the set ``D`` where the relation is defined
(:func:`~sympy_extras.solvers.domainrule.defined_where`):

* **Products of positive powers.** When both sides are products of
  factors which are positive wherever they are defined (positive
  constants, ``exp(u)``, powers ``b**e`` whose exponent holds the
  unknown, which are defined for ``b > 0`` only), the logarithm, which is
  strictly increasing, keeps the relation, and the logarithm of each side
  is the sum of ``e*log(b)`` over its factors: ``2**x > 3**x`` is ``x*log(2)
  > x*log(3)``, that is ``x < 0``; ``x**x > 1`` is ``x*log(x) > 0`` with ``x
  > 0``, that is ``x > 1``. (The kernel reduction of
  :mod:`~sympy_extras.solvers.transcendental` takes one exponential base
  at a time, and left these as a ``ConditionSet``.)

* **Sums of logarithms.** When the relation is ``sum(c_i*log(u_i)) + K op
  0`` with the ``c_i`` rational multiples ``lambda*r_i`` of one constant and
  ``K`` free of the unknown, on ``D`` (every ``u_i > 0``) the sum is
  ``lambda*log(prod(u_i**r_i))``, and the relation is the algebraic one
  ``prod(u_i**r_i) op exp(-K/lambda)`` (``op`` reversed for a negative
  ``lambda``, the negative powers moved to the other side):
  ``log(x, 2) + log(x - 2, 2) < 3`` is ``x*(x - 2) < 8`` with ``x > 2``,
  the interval ``(2, 4)``, where the isolation of the roots of the
  transcendental function gave a ``TranscendentalRoot`` at 4.

Each step is an equivalence on ``D``, and ``D`` is written beside the new
relation, so that the solutions are exact; a relation of another form
gives ``None``.
"""
from __future__ import annotations

from typing import Optional

from sympy_extras.core.add import Add
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import expand
from sympy_extras.core.logic import Boolean, and_
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import Relational, gt
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
from sympy_extras.sets.sets import Reals, Set

__all__ = ['solve_by_logarithms', 'solve_by_combined_logarithms']

_REVERSED = {'<': '>', '<=': '>=', '>': '<', '>=': '<=', '==': '==', '!=': '!='}


def _relation(op: str, lhs: Expr, rhs: Expr) -> Boolean:
    from sympy_extras.core.relational import eq, ge, le, lt, ne
    return {'<': lt, '<=': le, '>': gt, '>=': ge, '==': eq, '!=': ne}[op](lhs, rhs)


def _solve(formula: Boolean, x: Symbol) -> Optional[Set]:
    from sympy_extras.assumptions.solve import solve
    from sympy_extras.sets.conditionset import ConditionSet
    try:
        found = solve(formula, x, domain=Reals)
    except (NotImplementedError, ValueError, TypeError):
        return None
    if not found.has(ConditionSet):
        return found
    split = _by_signs_of_factors(formula, x)
    if split is None:
        return None
    try:
        found = solve(split, x, domain=Reals)
    except (NotImplementedError, ValueError, TypeError):
        return None
    return None if found.has(ConditionSet) else found


def _by_signs_of_factors(formula: Boolean, x: Symbol) -> Optional[Boolean]:
    """A relation ``f*g op 0`` (two factors with ``x``, beside a constant
    one) by the signs of the factors: ``f*g > 0`` is ``(f > 0) & (g > 0)``
    or ``(f < 0) & (g < 0)``, with the conditions under which ``f*g`` is
    defined beside them (the formula is false where a factor is not
    defined, also where the other one is 0). The other conditions of the
    conjunction are kept; ``None`` for another formula."""
    from sympy_extras.core.logic import And, or_
    from sympy_extras.core.relational import eq, lt, ne
    from sympy_extras.solvers.domainrule import defined_where
    conjuncts = list(formula.args) if isinstance(formula, And) else [formula]
    relations = [c for c in conjuncts if isinstance(c, Relational) and c.rhs == 0 and isinstance(c.lhs, Mul)]
    if len(relations) != 1:
        return None
    relation = relations[0]
    assert isinstance(relation, Relational)
    constant, product = as_expr(relation.lhs).as_independent(x, as_Add=False)
    factors = [as_expr(f) for f in Mul.make_args(product)]
    if len(factors) != 2 or constant.is_zero is not False \
            or (constant.is_positive is not True and constant.is_negative is not True):
        return None
    op = relation.rel_op if constant.is_positive is True else _REVERSED[relation.rel_op]
    f, g = factors
    zero = Integer(0)
    positive = or_(and_(gt(f, zero), gt(g, zero)), and_(lt(f, zero), lt(g, zero)))
    negative = or_(and_(gt(f, zero), lt(g, zero)), and_(lt(f, zero), gt(g, zero)))
    vanishing = or_(eq(f, zero), eq(g, zero))
    signs = {'>': positive, '<': negative, '>=': or_(positive, vanishing), '<=': or_(negative, vanishing),
             '==': vanishing, '!=': and_(ne(f, zero), ne(g, zero))}[op]
    others = [c for c in conjuncts if c is not relation]
    return and_(signs, *defined_where(product, {x}), *[c for c in others if isinstance(c, Boolean)])


def _logarithm_of_positive(side: Expr, x: Symbol) -> Optional[tuple[Expr, bool]]:
    """The logarithm of a product of factors positive wherever they are
    defined, as a sum of ``e*log(b)``, and whether a factor is a power
    whose exponent holds ``x`` (or an exponential of it); ``None`` for
    another expression."""
    from sympy_extras.solvers.domainrule import defined_where
    terms: list[Expr] = []
    exponential = False
    for factor in Mul.make_args(side):
        f = as_expr(factor)
        if not f.has(x):
            if f.is_positive is not True:
                return None
            terms.append(log(f))
            continue
        if isinstance(f, Exp):
            u = as_expr(f.args[0])
            terms.append(u)
            exponential = True
            continue
        if isinstance(f, Pow) and f.exp.has(x):
            base = f.base
            # (positive wherever the power is defined: Abs(x)**(1/x) is defined where x != 0 and Abs(x) > 0)
            if base.is_positive is not True and gt(base, Integer(0)) not in defined_where(f, {x}):
                return None
            terms.append(mul(f.exp, log(base)))
            exponential = True
            continue
        return None
    return Add(*terms) if len(terms) > 1 else (terms[0] if terms else Integer(0)), exponential


def solve_by_logarithms(formula: Boolean, x: Symbol) -> Optional[Set]:
    """The real solutions of a relation between two products of factors
    positive wherever they are defined, one of them a power with the
    unknown in its exponent: the relation between their logarithms on
    the set where it is defined. ``None`` for another formula.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import Abs
    >>> from sympy_extras.solvers.inequalities_logarithmic import solve_by_logarithms
    >>> x = Symbol('x', real=True)
    >>> solve_by_logarithms(2**x > 3**x, x), solve_by_logarithms(x**x > 1, x)
    (Interval.open(-oo, 0), Interval.open(1, oo))
    >>> solve_by_logarithms(Abs(x)**x > 1, x)
    Union(Interval.open(-1, 0), Interval.open(1, oo))
    """
    from sympy_extras.solvers.domainrule import defined_where
    if not isinstance(formula, Relational) or formula.free_symbols != {x}:
        return None
    lhs, rhs = as_expr(formula.lhs), as_expr(formula.rhs)
    left = _logarithm_of_positive(lhs, x)
    right = _logarithm_of_positive(rhs, x)
    if left is None or right is None or not (left[1] or right[1]):
        return None
    conditions = defined_where(lhs, {x}) + defined_where(rhs, {x})
    taken = _relation(formula.rel_op, expand(left[0]), expand(right[0]))
    return _solve(and_(taken, *conditions), x)


def _logarithms(e: Expr, x: Symbol) -> Optional[tuple[list[tuple[Expr, Expr]], Expr]]:
    """``e`` as ``sum(c_i*log(u_i)) + K``: the pairs ``(c_i, u_i)`` with
    constant ``c_i`` and ``K`` free of ``x``; ``None`` when ``x`` occurs
    elsewhere."""
    pairs: list[tuple[Expr, Expr]] = []
    constant: Expr = Integer(0)
    for term in Add.make_args(expand(e)):
        t = as_expr(term)
        if not t.has(x):
            constant = constant + t
            continue
        c, rest = t.as_independent(x, as_Add=False)
        if not isinstance(rest, Log) or c.has(x):
            return None
        pairs.append((c, as_expr(rest.args[0])))
    return pairs, constant


def solve_by_combined_logarithms(formula: Boolean, x: Symbol) -> Optional[Set]:
    """The real solutions of a relation ``sum(c_i*log(u_i)) + K op 0``
    with two logarithms or more, their coefficients rational multiples of
    one constant: ``prod(u_i**r_i) op exp(-K/lambda)`` with every ``u_i >
    0``. ``None`` for another formula.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.solvers.inequalities_logarithmic import solve_by_combined_logarithms
    >>> x = Symbol('x', real=True)
    >>> solve_by_combined_logarithms(log(x, 2) + log(x - 2, 2) < 3, x)
    Interval.open(2, 4)
    >>> solve_by_combined_logarithms(2*log(x) - log(x + 6) >= 0, x)
    Interval(3, oo)
    """
    from sympy_extras.solvers.domainrule import defined_where
    if not isinstance(formula, Relational) or formula.free_symbols != {x}:
        return None
    difference = as_expr(formula.lhs - formula.rhs)
    found = _logarithms(difference, x)
    if found is None:
        return None
    pairs, constant = found
    if len(pairs) < 2:
        return None
    scale = pairs[0][0]
    if scale.is_zero is not False or (scale.is_positive is not True and scale.is_negative is not True):
        return None
    ratios: list[Rational] = []
    for c, _ in pairs:
        r = c/scale
        if not isinstance(r, Rational):
            return None
        ratios.append(r)
    op = formula.rel_op if scale.is_positive is True else _REVERSED[formula.rel_op]
    above: Expr = Integer(1)
    below: Expr = exp(-constant/scale)
    for r, (_, u) in zip(ratios, pairs):
        if r > 0:
            above = above*u**r
        else:
            below = below*u**(-r)
    conditions: list[Boolean] = [gt(u, Integer(0)) for _, u in pairs]
    for t in Add.make_args(difference):
        conditions.extend(defined_where(as_expr(t), {x}))
    return _solve(and_(_relation(op, above, below), *conditions), x)

