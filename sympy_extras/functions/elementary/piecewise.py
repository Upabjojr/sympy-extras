"""``Piecewise`` on the typed core: the unevaluated node (its pairs kept
as given) and the evaluating ``piecewise``.

Ported from SymPy's ``Piecewise`` and ``ExprCondPair``: ``piecewise``
drops the false conditions and the pairs after a true one, returns the
expression of a single true pair (``nan`` when no pair is left), makes
the relations canonical with their leading coefficient divided out
(``-2*x + 1 < 0`` is ``x > 1/2``), drops repeated conditions and the
redundant parts of a conjunction, collapses a nested ``Piecewise`` with
the same condition, and merges successive pairs with the same expression
(their conditions joined by ``Or``). Substitution re-evaluates, the
conditions first (SymPy's ``_eval_subs``): the expression of a pair
whose condition became false is not substituted, nor a pair after a
condition which became true. The
derivative and the conjugate apply to the expressions; the facts are
those all the expressions agree on. :func:`piecewise_fold` brings the
``Piecewise`` of a sum, product or function to the top. Not ported:
``piecewise_exclusive`` and the integration; ``piecewise_fold`` keeps an ``ITE`` condition as it is where
SymPy rewrites it in conjunctive normal form.

Examples
========

>>> from sympy_extras.core import Symbol, Integer, lt, gt, true, false
>>> from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
>>> x = Symbol('x')
>>> f = piecewise((x**2, lt(x, 0)), (x, true))
>>> f, f.subs(x, -2), f.subs(x, 3), f.diff(x)
(Piecewise((x**2, x < 0), (x, True)), 4, 3, Piecewise((2*x, x < 0), (1, True)))
>>> piecewise((1, lt(-x, -1)), (4, lt(-x, -1)), (3, false), (2, true), (5, lt(x, 1)))
Piecewise((1, x > 1), (2, True))
>>> piecewise((x, true)), piecewise((1, lt(x, 0)), (1, gt(x, 2)), (0, true)), Piecewise((x, true))
(x, Piecewise((1, (x > 2) | (x < 0)), (0, True)), Piecewise((x, True)))
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py (Piecewise, ExprCondPair,
# _piecewise_collapse_arguments), sympy/core/relational.py (_canonical_coeff),
# sympy/logic/boolalg.py (distribute_and_over_or, to_nnf) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: an unevaluating class with an evaluating function, strict
# typing; the folding, simplification and integration not ported.
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import Callable, Final, Optional, Union

import mpmath

from sympy_extras.core.add import sub
from sympy_extras.core.assumptions import facts_of
from sympy_extras.core.basic import Basic, NodePrinter, ReplacementRule
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.logic import (And, Boolean, BooleanFalse, BooleanLike, BooleanTrue, Or, and_, or_,
                                     false, to_boolean, true)
from sympy_extras.core.mul import div
from sympy_extras.core.numbers import Integer, Rational, nan, zoo
from sympy_extras.core.relational import Ge, Gt, Le, Lt, Relational, _FUNCTIONS, _REVERSED
from sympy_extras.core.sorting import ClassKey
from sympy_extras.core.symbol import Symbol

__all__ = ['ExprCondPair', 'Piecewise', 'piecewise', 'piecewise_fold']

PairLike = Union['ExprCondPair', tuple[ExprLike, BooleanLike]]

#: the facts SymPy's Piecewise gives when all its expressions agree
_AGREEING = ('finite', 'complex', 'even', 'imaginary', 'integer', 'irrational', 'negative', 'nonnegative',
             'nonpositive', 'nonzero', 'odd', 'polar', 'positive', 'extended_real', 'extended_positive',
             'extended_negative', 'extended_nonzero', 'extended_nonpositive', 'extended_nonnegative', 'real', 'zero',
             'commutative')


# PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:ExprCondPair
class ExprCondPair(Basic):
    """An expression with the condition under which it applies."""

    __slots__ = ('_expr', '_cond')

    def __init__(self, expr: ExprLike, cond: BooleanLike) -> None:
        self._expr: Final[Expr] = to_expr(expr)
        self._cond: Final[Boolean] = to_boolean(cond)
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (self._expr, self._cond)

    @property
    def expr(self) -> Expr:
        return self._expr

    @property
    def cond(self) -> Boolean:
        return self._cond

    @classmethod
    def class_key(cls) -> ClassKey:
        return (3, 1, 'ExprCondPair')

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        expr, cond = args
        if not isinstance(expr, Expr) or not isinstance(cond, Boolean):
            raise TypeError("ExprCondPair takes an expression and a condition")
        return ExprCondPair(expr, cond)

    def _sympystr(self, printer: NodePrinter) -> str:
        return '(%s, %s)' % (printer.doprint(self._expr), printer.doprint(self._cond))


def _pair(p: PairLike) -> ExprCondPair:
    return p if isinstance(p, ExprCondPair) else ExprCondPair(p[0], p[1])


#: the verdicts of :func:`_equation_near_zero`
_HOLDS, _FAILS, _UNDECIDED, _OTHER = 1, -1, 0, 2


def _equation_near_zero(c: Boolean, x: Symbol, cdir: Expr) -> int:
    """Whether the equation, inequation or inequality ``c`` in ``x``
    whose sides are equal at ``x = 0`` holds for the small ``x`` which are
    not zero, on the side ``cdir`` for an inequality: ``_OTHER`` for
    another condition (the leading term of a :class:`Piecewise` then
    takes SymPy's rule, the truth at ``x = 0``).

    The difference of the sides of ``Eq(l, r)`` vanishes at 0: when it has
    no other symbol it is not zero next to 0 (it would have been cancelled
    were it zero identically, and the zeros of an analytic function are
    isolated), so that the equation fails there although it holds at 0;
    with parameters it holds at some values of them only and the verdict
    is ``_UNDECIDED``: the limit of ``Piecewise((n, Eq(exp(a/n), 1)),
    (n**2, True))/n`` at infinity was 1, the first piece, which is right
    for ``a = 0`` alone (SymPy 1.14 answers the same). An inequality has
    the sign of the leading term of the difference on the side of the
    limit: the limit of ``Piecewise((1, x > 0), (2, True))`` at 0 from
    the right was 2."""
    from sympy_extras.core.relational import Eq, Ne
    if not isinstance(c, (Eq, Ne, Gt, Lt, Ge, Le)) or x not in c.free_symbols:
        return _OTHER
    difference = sub(c.lhs, c.rhs)
    at = difference.subs(x, Integer(0))
    if not isinstance(at, Expr) or at.is_zero is not True:
        return _OTHER
    if difference.free_symbols != {x}:
        return _UNDECIDED if isinstance(c, (Eq, Ne)) else _OTHER
    if difference.simplify() == 0:
        return _HOLDS if isinstance(c, (Eq, Ge, Le)) else _FAILS
    if isinstance(c, (Eq, Ne)):
        return _FAILS if isinstance(c, Eq) else _HOLDS
    if cdir.is_zero is not False:
        return _OTHER
    try:
        side = difference.as_leading_term(x, cdir=cdir).subs(x, cdir)
    except (NotImplementedError, ValueError):
        return _OTHER
    if not isinstance(side, Expr) or side.is_real is not True or side.is_zero is not False:
        return _OTHER
    positive = side.is_positive is True
    return _HOLDS if positive == isinstance(c, (Gt, Ge)) else _FAILS


# PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:Piecewise
class Piecewise(Expr):
    """The unevaluated piecewise expression: the first pair whose condition
    holds gives the value (``piecewise`` evaluates)."""

    __slots__ = ('_args',)
    #: SymPy's class is a Function
    is_Function = True

    def __init__(self, *pairs: PairLike) -> None:
        if not pairs:
            raise TypeError("At least one (expr, cond) pair expected.")
        self._args: Final[tuple[ExprCondPair, ...]] = tuple(_pair(p) for p in pairs)
        Basic.__init__(self)

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        """The series of the branch which holds next to 0 on the side of
        ``cdir`` (:mod:`~sympy_extras.functions.elementary._piecewise_germs`).
        ``NotImplementedError`` when no single branch does: SymPy's
        ``Piecewise`` of the series of the branches is one term for the
        series of a product, a power or a function, which kept its leading
        term only (sympy/sympy#32181 PI2); the series driver brings such a
        ``Piecewise`` to the top and expands each branch instead."""
        from sympy_extras.core.symbol import Dummy
        from ._piecewise_germs import piecewise_germ
        germ: Optional[Expr]
        if cdir.is_negative is True:
            # (from the left: x -> -x, the germ on the right)
            t = Dummy('t', positive=True)
            flipped = self.subs(x, -t)
            found = piecewise_germ(flipped, t) if isinstance(flipped, Piecewise) \
                else flipped if isinstance(flipped, Expr) else None
            back = None if found is None else found.subs(t, -x)
            germ = back if isinstance(back, Expr) else None
        else:
            germ = piecewise_germ(self, x)
        if germ is None or isinstance(germ, Piecewise):
            raise NotImplementedError('the series of %s in %s: no branch holds next to the point' % (self, x))
        return germ._eval_nseries(x, n, logx, cdir)

    # PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:Piecewise._eval_as_leading_term
    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        """The leading term of the first piece whose condition holds at 0
        (None in SymPy when none does: then ``as_leading_term`` raises)."""
        from sympy_extras.core.numbers import Integer as _Integer
        for pair in self.args:
            c = pair.cond
            if isinstance(c, BooleanTrue):
                return pair.expr.as_leading_term(x)
            if x not in c.free_symbols and not isinstance(c, BooleanFalse):
                # not SymPy's: a condition on the parameters only, undecided,
                # keeps its case (the leading term of Piecewise((0, Ne(a,
                # 0)), (x, True)) was that of x, sympy/sympy#30249)
                rest = [(p.expr, p.cond) for p in self.args[self.args.index(pair) + 1:]]
                if not rest:
                    raise NotImplementedError('as_leading_term(%s, %s)' % (self, x))
                return piecewise((pair.expr.as_leading_term(x), c),
                                 (piecewise(*rest).as_leading_term(x), true))
            near = _equation_near_zero(c, x, cdir)
            if near == _UNDECIDED:
                # not SymPy's: an equation in x and parameters which holds at x = 0 need not hold next to it
                raise NotImplementedError('as_leading_term(%s, %s): the condition %s next to 0' % (self, x, c))
            if near == _HOLDS:
                return pair.expr.as_leading_term(x)
            if near == _OTHER:
                at = c.subs(x, _Integer(0))
                if isinstance(at, BooleanTrue):
                    return pair.expr.as_leading_term(x)
                if not isinstance(at, BooleanFalse):
                    # (not SymPy's: a condition which the parameters decide
                    # at 0 was passed over as false, so that the leading term
                    # of Piecewise((sin(x)/x, (x < 1) & (y > 0)), (x, True))
                    # was x for every y, sympy/sympy#32181 PC12)
                    raise NotImplementedError('as_leading_term(%s, %s): the condition %s at 0' % (self, x, c))
        raise NotImplementedError('as_leading_term(%s, %s)' % (self, x))

    @property
    def args(self) -> tuple[ExprCondPair, ...]:
        return self._args

    @classmethod
    def class_key(cls) -> ClassKey:
        return (4, 10000, 'Piecewise')

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        pairs: list[ExprCondPair] = []
        for a in args:
            if not isinstance(a, ExprCondPair):
                raise TypeError("Piecewise takes (expr, cond) pairs")
            pairs.append(a)
        return _evaluate_pairs(pairs)

    # PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:Piecewise._eval_subs
    def _reachable(self, f: Callable[[Basic], Basic], shortcut: bool) -> Optional[Expr]:
        """The ``Piecewise`` of the pairs with ``f`` applied, evaluated,
        the conditions first: the expression of a pair whose condition
        became false is left alone (it may be expensive or singular
        there), and so is every pair after a condition which became
        true; a condition which stays undecided keeps its pair. This is
        what ``f`` on every pair followed by the evaluation gives.

        With ``shortcut``: the node itself when ``f`` changes nothing,
        and ``None`` when it changes nothing in the pairs which were
        looked at while others were not (a node which was not evaluated,
        with a false or a true condition: the caller applies ``f`` to
        all of it, as before)."""
        pairs: list[ExprCondPair] = []
        changed = False
        skipped = False
        for position, pair in enumerate(self._args):
            cond = f(pair.cond)
            if not isinstance(cond, Boolean):
                raise TypeError("ExprCondPair takes an expression and a condition")
            if isinstance(cond, BooleanFalse):
                changed = changed or cond is not pair.cond
                skipped = True
                continue
            expr = f(pair.expr)
            if not isinstance(expr, Expr):
                raise TypeError("ExprCondPair takes an expression and a condition")
            if cond is pair.cond and expr is pair.expr:
                pairs.append(pair)
            else:
                changed = True
                pairs.append(ExprCondPair(expr, cond))
            if isinstance(cond, BooleanTrue):
                skipped = skipped or position + 1 < len(self._args)
                break
        if shortcut and not changed:
            return None if skipped else self
        return _evaluate_pairs(pairs)

    def _subs_partial(self, old: Basic, new: Basic) -> Optional[Basic]:
        return self._reachable(lambda part: part._subs(old, new), True)

    def _xreplace_evaluated(self, rule: ReplacementRule) -> Basic:
        if self in rule:
            return rule[self]
        value = self._reachable(lambda part: part._xreplace_evaluated(rule), True)
        if value is None:
            return Basic._xreplace_evaluated(self, rule)
        return value

    def doit(self) -> Expr:
        """The pairs evaluated, the conditions first: the expressions
        of the pairs which cannot apply are not evaluated."""
        value = self._reachable(lambda part: part.doit(), False)
        assert value is not None
        return value

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        """The value of the first pair whose condition holds, for a
        node which was not evaluated (``Piecewise((sqrt(2), 1 < 0),
        (sqrt(3), True))``): the conditions are evaluated in turn, and
        there is no value when one of them stays undecided before one
        which holds, or when none holds."""
        from sympy_extras.core.evalf import numeric_value
        for pair in self._args:
            cond = pair.cond if isinstance(pair.cond, (BooleanTrue, BooleanFalse)) else pair.cond.doit()
            if isinstance(cond, BooleanFalse):
                continue
            if not isinstance(cond, BooleanTrue):
                return None
            return numeric_value(pair.expr, prec)
        return None

    def _sympystr(self, printer: NodePrinter) -> str:
        return 'Piecewise(%s)' % ', '.join(printer.doprint(p) for p in self._args)

    def _eval_facts(self) -> dict[str, bool]:
        sub_facts = [facts_of(p.expr) for p in self._args]
        facts: dict[str, bool] = {}
        if not _covers_everything([p.cond for p in self._args]):
            # nan where no condition holds (not SymPy's: Piecewise((0, x < -3)).is_zero was True, and
            # simplify replaced it by 0)
            return {'commutative': True}
        for name in _AGREEING:
            values = [s.get(name) for s in sub_facts]
            if all(v is True for v in values):
                facts[name] = True
            elif all(v is False for v in values):
                facts[name] = False
        return facts

    # PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:Piecewise._eval_power
    def _eval_power_node(self, exponent: Expr) -> Optional[Expr]:
        """Each piece raised: ``Piecewise((x, c), (y, True))**2`` is
        ``Piecewise((x**2, c), (y**2, True))``."""
        from sympy_extras.core.power import pow
        return piecewise(*[(pow(p.expr, exponent), p.cond) for p in self._args])

    # PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:Piecewise._eval_transpose, _eval_adjoint
    def _eval_transpose_node(self) -> Optional[Expr]:
        return self.map_expressions(lambda e: e.transpose())

    def _eval_adjoint_node(self) -> Optional[Expr]:
        return self.map_expressions(lambda e: e.adjoint())

    def map_expressions(self, f: Callable[[Expr], Expr]) -> Expr:
        """``f`` applied to every expression, the conditions kept
        (SymPy's ``_eval_derivative``, ``_eval_conjugate``, ...), evaluated."""
        return piecewise(*[(f(p.expr), p.cond) for p in self._args])



def _covers_everything(conditions: list[Boolean]) -> bool:
    """Whether one of the conditions is known to hold everywhere."""
    return any(isinstance(c, BooleanTrue) for c in conditions) or isinstance(or_(*conditions), BooleanTrue)


def piecewise(*pairs: PairLike) -> Expr:
    """The piecewise expression of the pairs, evaluated (SymPy's
    ``Piecewise(...)``)."""
    from sympy_extras.core.parameters import global_parameters
    given = [_pair(p) for p in pairs]
    if not given:
        raise TypeError("At least one (expr, cond) pair expected.")
    if not global_parameters.evaluate:
        return Piecewise(*given)
    return _evaluate_pairs(given)


def _evaluate_pairs(given: list[ExprCondPair]) -> Expr:
    # SymPy's __new__: the false conditions dropped, nothing after a true one
    kept: list[ExprCondPair] = []
    for p in given:
        if isinstance(p.cond, BooleanFalse):
            continue
        kept.append(p)
        if isinstance(p.cond, BooleanTrue):
            break
    value = _eval(kept)
    if value is not None:
        return value
    return Piecewise(*kept)


# PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:Piecewise.eval
def _eval(args: list[ExprCondPair]) -> Optional[Expr]:
    if not args:
        return nan
    if len(args) == 1 and isinstance(args[0].cond, BooleanTrue):
        return args[0].expr
    collapsed = _collapse_arguments(args)
    if not collapsed:
        raise ValueError("There are no conditions (or none that are not trivially false) to define an expression.")
    if len(collapsed) != len(args) or any(a != b for a, b in zip(collapsed, args)):
        return _evaluate_pairs(collapsed)
    return None


def _coeff_add_rational(e: Expr) -> tuple[Expr, Expr]:
    c, rest = e.as_coeff_Add()
    if isinstance(c, Rational):
        return c, rest
    return Rational(0), e


# PORTED FROM SYMPY: sympy/core/relational.py:_canonical_coeff
def _canonical_coeff(rel: Relational) -> Boolean:
    """``-2*x + 1 < 0`` as ``x > 1/2``: the canonical relation with the
    rational constant moved right and the rational coefficient divided
    out, evaluated."""
    rel = rel.canonical
    b, rest = _coeff_add_rational(rel.lhs)
    m, lhs = rest.as_coeff_Mul(rational=True)
    cls = type(rel)
    if m == 0:
        # a relation between numbers (unevaluated Eq(1, 1)): SymPy divides
        # by m = 0 and gets Eq(0, nan), False, so that its Piecewise drops
        # a true condition (issue #25); it is evaluated instead
        return _FUNCTIONS[cls](rel.lhs, rel.rhs)
    rhs = div(sub(rel.rhs, b), m)
    if m.is_negative:
        cls = _REVERSED[cls]
    return _FUNCTIONS[cls](lhs, rhs)


def _canonical_conditions(c: Boolean) -> Boolean:
    """Every relation of ``c`` replaced by its :func:`_canonical_coeff`."""
    relations: dict[Basic, Basic] = {}
    stack: list[Basic] = [c]
    while stack:
        node = stack.pop()
        if isinstance(node, Relational):
            relations[node] = _canonical_coeff(node)
        elif isinstance(node, Boolean):
            stack.extend(node.args)
    if not relations:
        return c
    if isinstance(c, Relational):
        replaced = relations[c]
    else:
        replaced = c.xreplace(relations)
    if not isinstance(replaced, Boolean):
        raise TypeError("a condition is expected")
    return replaced


# PORTED FROM SYMPY: sympy/logic/boolalg.py:_distribute (distribute_and_over_or)
def _distribute_and_over_or(e: Boolean) -> Boolean:
    """The conjunctive normal form by distribution of ``Or`` over ``And``."""
    if isinstance(e, Or):
        for arg in e.args:
            if isinstance(arg, And):
                others = [a for a in e.args if a is not arg]
                rest = or_(*[to_boolean(a) for a in others])
                return and_(*[_distribute_and_over_or(or_(to_boolean(c), rest)) for c in arg.args])
        return e
    if isinstance(e, And):
        return and_(*[_distribute_and_over_or(to_boolean(a)) for a in e.args])
    return e


def _weak(r: Relational) -> Optional[Relational]:
    if isinstance(r, Lt):
        return Le(r.lhs, r.rhs)
    if isinstance(r, Gt):
        return Ge(r.lhs, r.rhs)
    return None


# PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:_piecewise_collapse_arguments
def _collapse_arguments(args: list[ExprCondPair]) -> list[ExprCondPair]:
    newargs: list[ExprCondPair] = []
    current: set[Boolean] = set()
    for pair in args:
        expr, cond = pair.expr, _canonical_conditions(pair.cond)
        if isinstance(expr, Piecewise):
            unmatching: list[ExprCondPair] = []
            for inner in expr.args:
                if inner.cond in current:
                    continue
                if inner.cond == cond:
                    if not isinstance(inner.cond, BooleanTrue):
                        expr = _evaluate_pairs(unmatching + [inner]) if unmatching else inner.expr
                    break
                unmatching.append(inner)
        candidates: list[Basic] = [cond]
        if isinstance(cond, And):
            candidates.extend(cond.args)
        if any(isinstance(c, Boolean) and c in current for c in candidates):
            continue
        if isinstance(cond, And):
            nonredundant: list[Boolean] = []
            contradicted = False
            for part in cond.args:
                c = to_boolean(part)
                if isinstance(c, Relational):
                    if c.negated.canonical in current:
                        continue
                    weak = _weak(c)
                    if weak is not None and weak in current:
                        contradicted = True
                        break
                nonredundant.append(c)
            cond = false if contradicted else and_(*nonredundant)
        elif isinstance(cond, Relational):
            if cond.negated.canonical in current:
                cond = true
        current.add(cond)
        if newargs:
            if newargs[-1].expr == expr:
                joined = or_(cond, newargs[-1].cond)
                if isinstance(joined, (And, Or)):
                    joined = _distribute_and_over_or(joined)
                newargs[-1] = ExprCondPair(expr, joined)
                continue
            if newargs[-1].cond == cond:
                continue
        newargs.append(ExprCondPair(expr, cond))
    return newargs




def _has_piecewise(e: Basic) -> bool:
    stack: list[Basic] = [e]
    while stack:
        node = stack.pop()
        if isinstance(node, Piecewise):
            return True
        stack.extend(node.args)
    return False


def _has_liftable_piecewise(e: Basic, bound: frozenset[Symbol] = frozenset()) -> bool:
    """Whether :func:`piecewise_fold` brings a ``Piecewise`` of ``e`` up:
    one whose conditions have no variable bound by a node above it (those
    stay inside, see :func:`_bound_variables`)."""
    if isinstance(e, Piecewise):
        return not any(pair.cond.free_symbols & bound for pair in e.args)
    inner = bound | frozenset(_bound_variables(e)) if isinstance(e, Expr) else bound
    return any(_has_liftable_piecewise(a, inner) for a in e.args)


def _common_prefix(lists: list[list[Boolean]]) -> list[Boolean]:
    prefix: list[Boolean] = []
    for items in zip(*lists):
        if all(item == items[0] for item in items):
            prefix.append(items[0])
        else:
            break
    return prefix


def _bound_variables(expr: Basic) -> set[Symbol]:
    """The symbols which a condition must not have to leave ``expr``: its
    bound symbols, and the variable of an indefinite integral (the
    antiderivative of a ``Piecewise`` is continuous, its branches folded
    out are not)."""
    from sympy_extras.integrals.integral import Integral
    found = set(expr.bound_symbols)
    if isinstance(expr, Integral):
        found.add(expr.variable)
    return found


# PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:piecewise_fold
def piecewise_fold(expr: Expr, evaluate: Optional[bool] = True) -> Expr:
    """The ``Piecewise`` parts of ``expr`` brought to the top: ``x +
    Piecewise((1, x > 0), (2, True))`` is ``Piecewise((x + 1, x > 0),
    (x + 2, True))``; Piecewise sums and products with the same conditions
    are combined pairwise. ``evaluate=None`` drops the repeated conditions,
    each pair kept where its condition first appears, and unwraps a single
    true pair, as SymPy's; ``evaluate=False`` gives the raw pairs, of the
    inner ``Piecewise`` too (none is evaluated on the way).

    Examples
    ========

    >>> from sympy_extras.core import Symbol, gt, lt, true
    >>> from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise, piecewise_fold
    >>> x = Symbol('x')
    >>> piecewise_fold(x*piecewise((1, gt(x, 0)), (2, true)) + 3)
    Piecewise((x + 3, x > 0), (2*x + 3, True))
    >>> piecewise_fold(2*Piecewise((1, lt(x, 0)), (1, lt(x, 1)), (2, true)), evaluate=False)
    Piecewise((2, x < 0), (2, x < 1), (4, True))
    """
    from itertools import product
    from sympy_extras.core.add import Add
    from sympy_extras.core.mul import Mul
    from sympy_extras.core.sorting import default_sort_key
    if not _has_piecewise(expr):
        return expr
    new_args: list[tuple[Expr, Boolean]] = []
    if isinstance(expr, Piecewise):
        for pair in expr.args:
            e, c = pair.expr, pair.cond
            # (the evaluation passed on: the inner Piecewise were folded
            # with the default, evaluated, so that evaluate=False gave
            # Piecewise((f(1), (x < 0) | (x < 1)), (f(2), True)) for
            # f(Piecewise((1, x < 0), (1, x < 1), (2, True))) with its pairs
            # merged, sympy/sympy#32181 PC18)
            if not isinstance(e, Piecewise):
                e = piecewise_fold(e, evaluate)
            if isinstance(e, Piecewise):
                new_args.extend([(piecewise_fold(inner.expr, evaluate), and_(inner.cond, c)) for inner in e.args])
            else:
                new_args.append((e, c))
    else:
        args: list[Expr]
        if isinstance(expr, Add) or (isinstance(expr, Mul) and expr.is_commutative):
            pieces = [a for a in expr.args if isinstance(a, Piecewise)]
            args = [a for a in expr.args if not isinstance(a, Piecewise)]
            groups: dict[tuple[Boolean, ...], list[Piecewise]] = {}
            for piece in pieces:
                if isinstance(piece, Piecewise):
                    groups.setdefault(tuple(pair.cond for pair in piece.args), []).append(piece)
            for key in sorted(groups, key=lambda cs: tuple(default_sort_key(c) for c in cs)):
                group = groups[key]
                if len(group) > 1:
                    pargs = [list(g.args) for g in group]
                    common = _common_prefix([[pair.cond for pair in a] for a in pargs])
                    n = len(common)
                    collected: list[tuple[Expr, BooleanLike]] = []
                    for i in range(n):
                        collected.append((_as_expression(expr._evaluated(tuple(a[i].expr for a in pargs))), common[i]))
                    remains: list[Expr] = []
                    for a in pargs:
                        if n == len(a):
                            continue
                        if isinstance(a[n].cond, BooleanTrue):
                            remains.append(a[n].expr)
                        else:
                            remains.append(Piecewise(*a[n:]))
                    if remains:
                        collected.append((_as_expression(expr._evaluated(tuple(remains))), true))
                    args.append(Piecewise(*collected))
                    continue
                args.extend(group)
        else:
            args = [a for a in expr.args if isinstance(a, Expr)]
        # the arguments which are not expressions (the limits of a Sum) are
        # kept as they are: dropped, the node could not be rebuilt
        parts: list[Basic] = list(args) if len(args) == len(expr.args) or isinstance(expr, (Add, Mul)) \
            else list(expr.args)
        options: list[list[tuple[Basic, Boolean]]] = []
        bound = _bound_variables(expr)
        for part in parts:
            f = piecewise_fold(part, evaluate) if isinstance(part, Expr) else part
            # (not SymPy's: a Piecewise whose conditions have a variable bound by the node stays inside it:
            # Integral(Piecewise((exp(x), x < 1), (0, True)), (x, 0, 2)) was folded into Piecewise((-1 +
            # exp(2), x < 1), (0, True)), not -1 + E, and the indefinite integral into an antiderivative
            # which jumps at 1, a wrong particular solution of y' + y = Piecewise((1, x < 1), (0, True)))
            if isinstance(f, Piecewise) and not any(pair.cond.free_symbols & bound for pair in f.args):
                options.append([(pair.expr, pair.cond) for pair in f.args])
            else:
                options.append([(f, true)])
        for combination in product(*options):
            expressions = tuple(e for e, _ in combination)
            conditions: list[Boolean] = [c for _, c in combination]
            rebuilt = expr._evaluated(expressions)
            if not isinstance(rebuilt, Expr):
                raise TypeError("an expression is expected")
            new_args.append((rebuilt, and_(*conditions)))
    if evaluate is None:
        # each condition once, with the expression and in the place of its
        # first pair (SymPy's dictionary of the reversed pairs kept the
        # first expression in the place of the last pair:
        # Piecewise((1, x <= 0), (2, x <= -1), (3, x < -2), (4, x <= 0))
        # became Piecewise((2, x <= -1), (3, x < -2), (1, x <= 0)), 2 at
        # x = -5 for 1, sympy/sympy#32181 PC3)
        seen: set[Boolean] = set()
        unique: list[tuple[Expr, Boolean]] = []
        for e, c in new_args:
            if c not in seen:
                seen.add(c)
                unique.append((e, c))
        new_args = unique
    result = piecewise(*new_args) if evaluate is not False else Piecewise(*new_args)
    if evaluate is None and isinstance(result, Piecewise) and len(result.args) == 1 \
            and isinstance(result.args[0].cond, BooleanTrue):
        return result.args[0].expr
    # (only the Piecewise which a folding brings up: one kept inside an
    # integral by its variable made the folding of Piecewise((Integral(
    # Piecewise((x, x < 1), (0, True)), (x, 0, 2)), y < 0), (1, True))
    # recurse without end)
    if isinstance(result, Piecewise) and any(_has_liftable_piecewise(pair.expr) for pair in result.args):
        return piecewise_fold(result, evaluate)
    return result


def _as_expression(e: Basic) -> Expr:
    if not isinstance(e, Expr):
        raise TypeError("an expression is expected")
    return e


# ---------------------------------------------------------------------
# the intervals of a Piecewise and piecewise_simplify


def _lts_gts(r: Relational) -> tuple[Expr, Expr]:
    """SymPy's ``r.lts`` and ``r.gts``: the smaller and the greater side."""
    if isinstance(r, (Lt, Le)):
        return r.lhs, r.rhs
    return r.rhs, r.lhs


# PORTED FROM SYMPY: sympy/logic/boolalg.py:to_nnf (simplify=False; And, Or, Not, Xor, Implies,
# Equivalent, ITE)
def _to_nnf(b: Boolean) -> Boolean:
    """The negations pushed to the relations and ``Xor``, ``Implies``,
    ``Equivalent`` and ``ITE`` written with ``And`` and ``Or`` (SymPy's
    ``eliminate_implications``, ``to_nnf(simplify=False)``)."""
    from itertools import combinations
    from sympy_extras.core.logic import ITE, Equivalent, Implies, Not, Xor, not_
    from sympy_extras.logic.boolalg import is_literal

    def xor_clauses(args: tuple[Boolean, ...], first: int) -> list[Boolean]:
        # the clauses with an even (first = 0) or odd (first = 1) number of
        # negated arguments
        clauses: list[Boolean] = []
        for i in range(first, len(args) + 1, 2):
            for negated in combinations(args, i):
                clauses.append(or_(*[not_(s) if s in negated else s for s in args]))
        return clauses

    if isinstance(b, Not):
        if is_literal(b):
            return b
        inner = b.arg
        if isinstance(inner, And):
            return or_(*[_to_nnf(not_(to_boolean(a))) for a in inner.args])
        if isinstance(inner, Or):
            return and_(*[_to_nnf(not_(to_boolean(a))) for a in inner.args])
        if isinstance(inner, Implies):
            return and_(_to_nnf(inner.args[0]), _to_nnf(not_(inner.args[1])))
        if isinstance(inner, Equivalent):
            return and_(_to_nnf(or_(*inner.args)), _to_nnf(or_(*[not_(a) for a in inner.args])))
        if isinstance(inner, Xor):
            return and_(*[_to_nnf(c) for c in xor_clauses(inner.args, 1)])
        if isinstance(inner, ITE):
            c, t, e = inner.args
            return and_(_to_nnf(or_(c, not_(e))), _to_nnf(or_(not_(c), not_(t))))
        return b
    if isinstance(b, And):
        return and_(*[_to_nnf(to_boolean(a)) for a in b.args])
    if isinstance(b, Or):
        return or_(*[_to_nnf(to_boolean(a)) for a in b.args])
    if isinstance(b, Xor):
        return and_(*[_to_nnf(c) for c in xor_clauses(b.args, 0)])
    if isinstance(b, Implies):
        return or_(_to_nnf(not_(b.args[0])), _to_nnf(b.args[1]))
    if isinstance(b, Equivalent):
        args = b.args
        return and_(*[_to_nnf(or_(not_(p), q)) for p, q in zip(args, args[1:] + args[:1])])
    if isinstance(b, ITE):
        c, t, e = b.args
        return and_(_to_nnf(or_(not_(c), t)), _to_nnf(or_(c, e)))
    return b


def _to_cnf(b: Boolean) -> Boolean:
    """SymPy's ``to_cnf`` (without simplification)."""
    return _distribute_and_over_or(_to_nnf(b))


def _distribute_or_over_and(e: Boolean) -> Boolean:
    """The disjunctive normal form by distribution of ``And`` over ``Or``
    (SymPy's ``distribute_or_over_and``)."""
    if isinstance(e, And):
        for arg in e.args:
            if isinstance(arg, Or):
                others = [a for a in e.args if a is not arg]
                rest = and_(*[to_boolean(a) for a in others])
                return or_(*[_distribute_or_over_and(and_(to_boolean(c), rest)) for c in arg.args])
        return e
    if isinstance(e, Or):
        return or_(*[_distribute_or_over_and(to_boolean(a)) for a in e.args])
    return e


IntervalPiece = tuple[Expr, Expr, Expr, int]


# PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:Piecewise._intervals
def piecewise_intervals(pw: Piecewise, sym: Symbol,
                        err_on_Eq: bool = False) -> tuple[bool, Union[str, list[IntervalPiece]]]:
    """The intervals of ``sym`` on which the pieces apply: ``(True, [(lower,
    upper, expr, index), ...])``, or ``(False, reason)`` when a condition
    cannot be written with intervals of ``sym``. The isolated points where
    a relation holds (``Eq(x, 0)``, the solution of ``Abs(x) <= 0``) are
    dropped, which does not change an integral; with ``err_on_Eq`` they
    make it fail, as an equation among the conditions does.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions.elementary.piecewise import piecewise, piecewise_intervals
    >>> x = Symbol('x')
    >>> piecewise_intervals(piecewise((1, x < 0), (x, x < 2), (2, True)), x)
    (True, [(-oo, 0, 1, 0), (-oo, 2, x, 1), (-oo, oo, 2, 2)])
    """
    from sympy_extras.core.basic import preorder_traversal
    from sympy_extras.core.logic import false as false_, true as true_
    from sympy_extras.core.numbers import NegativeInfinity, oo
    from sympy_extras.core.relational import Eq, Ne
    from sympy_extras.core.sorting import ordered
    from sympy_extras.functions.elementary.miscellaneous import max_, min_
    from sympy_extras.solvers.inequalities import solve_inequality

    def nonsymfail(cond: Boolean) -> tuple[bool, str]:
        return False, 'A condition not involving %s appeared: %s' % (sym, cond)

    def solve_relational(r: Relational) -> tuple[bool, Union[str, Boolean]]:
        if sym not in r.free_symbols:
            return nonsymfail(r)
        try:
            rv = solve_inequality(r, sym)
        except NotImplementedError:
            return False, 'Unable to solve relational %s for %s.' % (r, sym)
        if err_on_Eq and any(isinstance(a, Eq) for a in preorder_traversal(rv)):
            # the isolated points where a relation holds (Abs(x) <= 0 at
            # x = 0, (x - 3)*(x - 1)**2 >= 0 at x = 1) are no intervals:
            # dropped, as for an integral, they were lost by simplify
            # (sympy/sympy#32180 SI2)
            return False, 'encountered Eq condition: %s' % rv
        if isinstance(rv, Relational):
            if rv.lhs != sym or sym in rv.rhs.free_symbols:
                return False, 'Unable to solve relational %s for %s.' % (r, sym)
            if rv.rel_op == '==':
                rv = false_
            elif rv.rel_op == '!=':
                try:
                    rv = or_(sym < rv.rhs, sym > rv.rhs)
                except TypeError:
                    rv = true_
        elif rv == and_(NegativeInfinity() < sym, sym < oo):
            rv = true_
        return True, rv

    reps: dict[Basic, Basic] = {}
    for r in ordered(list(pw.atoms(Relational))):
        assert isinstance(r, Relational)
        ok, solved = solve_relational(r)
        if not ok:
            assert isinstance(solved, str)
            return False, solved
        assert isinstance(solved, Boolean)
        reps[r] = solved
    args: list[tuple[Expr, Boolean]] = []
    for pair in pw.args:
        c = pair.cond.xreplace(reps)
        assert isinstance(c, Boolean)
        args.append((pair.expr, c))
    expr_cond: list[tuple[int, Expr, Boolean]] = []
    default: Optional[Expr] = None
    idefault = -1
    for i, (expr, cond) in enumerate(args):
        if cond is false_:
            continue
        if cond is true_:
            default, idefault = expr, i
            break
        if isinstance(cond, Eq):
            if err_on_Eq:
                return False, 'encountered Eq condition: %s' % cond
            continue
        cond = _to_cnf(cond)
        if isinstance(cond, And):
            cond = _distribute_or_over_and(cond)
        if isinstance(cond, Or):
            if err_on_Eq and any(isinstance(o, Eq) for o in cond.args):
                return False, 'encountered Eq condition: %s' % cond
            expr_cond.extend((i, expr, to_boolean(o)) for o in cond.args if not isinstance(o, Eq))
        elif cond is not false_:
            expr_cond.append((i, expr, cond))
    int_expr: list[IntervalPiece] = []
    k = 0
    while k < len(expr_cond):   # SymPy extends the list it iterates over
        iarg, expr, cond = expr_cond[k]
        k += 1
        lower: Expr
        upper: Expr
        if isinstance(cond, And):
            lower, upper = NegativeInfinity(), oo
            exclude: list[Expr] = []
            for cond2 in cond.args:
                if not isinstance(cond2, Relational):
                    return False, 'expecting only Relationals'
                if isinstance(cond2, Eq):
                    lower = upper
                    if err_on_Eq:
                        return False, 'encountered secondary Eq condition'
                    break
                if isinstance(cond2, Ne):
                    l_, r_ = cond2.lhs, cond2.rhs
                    if l_ == sym:
                        exclude.append(r_)
                    elif r_ == sym:
                        exclude.append(l_)
                    else:
                        return nonsymfail(cond2)
                    continue
                lts, gts = _lts_gts(cond2)
                if lts == sym:
                    upper = min_(gts, upper)
                elif gts == sym:
                    lower = max_(lts, lower)
                else:
                    return nonsymfail(cond2)
            if exclude:
                # SymPy's `e < lower == True or e > upper == True` is a chained
                # comparison which never holds: no excluded point is skipped
                points = [e for e in ordered(exclude) if isinstance(e, Expr)]
                bounds: list[tuple[Expr, Expr]] = []
                previous = lower
                for e in points:
                    bounds.append((previous, e))
                    previous = e
                bounds.append((previous, upper))
                expr_cond.extend((iarg, expr, and_(lo < sym, sym < hi)) for lo, hi in bounds)
                continue
        elif isinstance(cond, Relational) and cond.rel_op != '!=':
            lower, upper = _lts_gts(cond)
            if lower == sym:
                lower = NegativeInfinity()
            elif upper == sym:
                upper = oo
            else:
                return nonsymfail(cond)
        else:
            return False, 'unrecognized condition: %s' % cond
        upper = max_(lower, upper)
        if err_on_Eq and lower == upper:
            return False, 'encountered Eq condition'
        if (lower >= upper) is not true_:
            int_expr.append((lower, upper, expr, iarg))
    if default is not None:
        int_expr.append((NegativeInfinity(), oo, default, idefault))
    unique: list[IntervalPiece] = []
    for piece in int_expr:
        if piece not in unique:
            unique.append(piece)
    return True, unique


def _simplify_condition(c: Boolean) -> Boolean:
    """SymPy's ``simplify`` of a condition, natively
    (:func:`~sympy_extras.logic.boolsimp.simplify_boolean` on SymPy's
    univariate intervals, ``sympy_intervals``; an ``Xor`` by its algebraic
    normal form, :mod:`sympy_extras.logic.anf`); the condition as it is
    when an equation substituted into its other relations makes one of
    them invalid (``Eq(f(x), -1) & (sqrt(f(x)) < y)``: an invalid
    comparison of ``I`` was raised, sympy/sympy#32181 PC14)."""
    from sympy_extras.logic.boolsimp import simplify_boolean
    try:
        return simplify_boolean(c, sympy_intervals=True)
    except TypeError:
        return c


# PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:piecewise_simplify_arguments
def piecewise_simplify_arguments(pw: Piecewise, doit: bool = True) -> Expr:
    """The pieces simplified: for one variable, the conditions rewritten as
    disjoint intervals of it (``nan`` where no piece applies); otherwise
    each condition simplified; the expressions simplified."""
    from sympy_extras.core.relational import Eq
    from sympy_extras.simplify.simplify import simplify
    first = pw.args[0].cond.free_symbols
    new_args: Optional[list[tuple[Expr, Boolean]]] = None
    if len(first) == 1 and not pw.atoms(Eq):
        x = next(iter(first))
        assert isinstance(x, Symbol)
        ok, abe = piecewise_intervals(pw, x, err_on_Eq=True)
        if ok:
            assert isinstance(abe, list)
            try:
                new_args = _interval_arguments(pw, x, abe)
            except _UndecidedMembership:
                # a bound of a later condition may be another symbol (2 < y
                # for Max(2, y) in the intervals of x > 2): the conditions
                # are then simplified one by one, where SymPy raises
                # TypeError (sympy/sympy#32180 SI11)
                new_args = None
    if new_args is None:
        new_args = [(p.expr, _simplify_condition(p.cond)) for p in pw.args]
    final: list[PairLike] = []
    for e, c in new_args:
        newe = simplify(e, doit=False)
        final.append((newe if newe != e else e, c))
    return piecewise(*final)


class _UndecidedMembership(Exception):
    """A membership of an endpoint which the sets do not decide."""


# PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:piecewise_simplify_arguments (the intervals)
def _interval_arguments(pw: Piecewise, x: Symbol, abe: list[IntervalPiece]) -> list[tuple[Expr, Boolean]]:
    """The pieces of :func:`piecewise_simplify_arguments` on the disjoint
    intervals of ``x`` from ``abe`` (:func:`piecewise_intervals`);
    ``_UndecidedMembership`` when an endpoint cannot be placed."""
    from sympy_extras.core.logic import true as true_
    from sympy_extras.core.numbers import Infinity, NegativeInfinity
    from sympy_extras.sets import EmptySet, Reals, Set, finite_set, interval, union

    def include(c: Boolean, a: Expr) -> bool:
        try:
            return c.subs(x, a) is true_
        except TypeError:
            return False

    def member(s: Set, a: Expr) -> bool:
        # SymPy's `a in covered`, which raises a TypeError when it is not decided
        c = s.contains(a)
        if c is true_:
            return True
        if c is false:
            return False
        raise _UndecidedMembership(c)

    def covers_up_to(s: Set, a: Expr) -> bool:
        # whether s holds every real number up to a, a included
        try:
            return interval(NegativeInfinity(), a).is_subset(s) is True
        except (TypeError, ValueError):
            return False

    new_args: list[tuple[Expr, Boolean]] = []
    covered: Set = EmptySet
    for a, b, e, i in abe:
        c = pw.args[i].cond
        incl_a = include(c, a)
        incl_b = include(c, b)
        iv = interval(a, b, not incl_a, not incl_b)
        cset = iv - covered
        if cset is EmptySet:
            continue
        try:
            a = cset.inf
        except NotImplementedError:
            pass
        else:
            incl_a = include(c, a)
        if incl_a and incl_b:
            if a.is_infinite and b.is_infinite:
                c = true_
            elif b.is_infinite:
                c = (x > a) if member(covered, a) else (x >= a)
            elif a.is_infinite:
                c = x <= b
            elif member(covered, a):
                c = and_(a < x, x <= b)
            else:
                c = and_(a <= x, x <= b)
        elif incl_a:
            if a.is_infinite:
                c = x < b
            elif member(covered, a):
                c = and_(a < x, x < b)
            else:
                c = and_(a <= x, x < b)
        elif incl_b:
            if b.is_infinite:
                c = x > a
            else:
                c = and_(a < x, x <= b)
        else:
            # (x < b only when the pieces before cover everything up to a:
            # SymPy asks whether they cover a, so that Piecewise((0, (x >= 0)
            # & (x <= 1)), (x, (x > 1) & (x < 2)), (5, True)) became
            # Piecewise((0, ...), (x, x < 2), (5, True)), -1 at x = -1 for 5,
            # sympy/sympy#32181 PC1)
            if covers_up_to(covered, a):
                c = x < b
            else:
                c = and_(a < x, x < b)
        covered = union(covered, iv)
        if isinstance(a, NegativeInfinity) and incl_a:
            covered = union(covered, finite_set(NegativeInfinity()))
        if isinstance(b, Infinity) and incl_b:
            covered = union(covered, finite_set(b))
        new_args.append((e, c))
    if Reals.is_subset(covered) is not True:
        new_args.append((nan, true_))
    return new_args


def _diff_wrt(e: Expr) -> bool:
    """SymPy's ``_diff_wrt``: a symbol, an undefined function, a derivative."""
    from sympy_extras.core.function import AppliedUndef, Derivative
    return isinstance(e, (Symbol, AppliedUndef, Derivative))


def _blessed(e: Relational) -> bool:
    from sympy_extras.core.numbers import NumberSymbol
    return _diff_wrt(e.lhs) and (_diff_wrt(e.rhs) or isinstance(e.rhs, (Rational, NumberSymbol)))


def _eqs_and_others(cond: Boolean) -> tuple[list[Relational], list[Boolean]]:
    from sympy_extras.core.relational import Eq
    if isinstance(cond, And):
        eqs: list[Relational] = [a for a in cond.args if isinstance(a, Eq)]
        others = [to_boolean(a) for a in cond.args if not isinstance(a, Eq)]
        return eqs, others
    if isinstance(cond, Eq):
        single: list[Relational] = [cond]
        return single, []
    return [], []


def _binding(node: Basic) -> set[Symbol]:
    """The symbols which ``node`` binds against a substitution of a
    function of them: the variables of an integral (an indefinite one
    too: its value at ``x`` depends on the integrand elsewhere), a sum, a
    product, a ``Subs`` or a limit, and those of a derivative (taken at
    ``x``, but through the values next to it)."""
    from sympy_extras.core.function import Derivative
    from sympy_extras.integrals.integral import Integral
    found = set(node.bound_symbols)
    if isinstance(node, Integral):
        found.add(node.variable)
    if isinstance(node, Derivative):
        found.update(v for v, _ in node.variable_orders)
    return found


def _subs_outside_binding(e: Basic, old: Expr, new: Expr) -> Basic:
    """``e.subs(old, new)`` for the equation ``Eq(old, new)`` of a
    condition, which holds at the point of the condition only: an
    applied function or a derivative ``old`` is not replaced inside the
    integrals, sums, derivatives, ``Subs`` and limits which bind one of
    its symbols (``subs`` already leaves a bound symbol alone).
    ``Eq(f(x), 0)`` says that ``f`` vanishes at ``x``, not on ``(0,
    1)``: ``simplify`` wrote ``Piecewise((Integral(f(x), (x, 0, 1)),
    Eq(f(x), 0)), (1, True))`` with ``Integral(0, (x, 0, 1))``, and
    ``Derivative(f(x), x)`` under the same condition as ``Derivative(0,
    x)`` (sympy/sympy#32181 PC2)."""
    from sympy_extras.core.symbol import Dummy
    if isinstance(old, Symbol):
        return e.subs(old, new)
    symbols = old.free_symbols
    hidden: dict[Basic, Basic] = {}
    stack: list[Basic] = [e]
    while stack:
        node = stack.pop()
        if node == old:
            continue
        if isinstance(node, Expr) and _binding(node) & symbols:
            if node not in hidden:
                hidden[node] = Dummy('bound')
            continue
        stack.extend(node.args)
    if not hidden:
        return e.subs(old, new)
    replaced = e._xreplace_evaluated(hidden).subs(old, new)
    return replaced._xreplace_evaluated({dummy: node for node, dummy in hidden.items()})


def _subs_pair(e: Basic, eq: Relational) -> Basic:
    return _subs_outside_binding(e, eq.lhs, eq.rhs)


def _equations_substituted(expr: Expr, eqs: list[Relational],
                           other: list[Boolean]) -> Optional[tuple[Expr, Boolean]]:
    """The pair ``(expr, And(*eqs, *other))`` with each blessed equation
    substituted into the expression, the equations after it and the other
    relations; ``None`` when a relation the substitution gives is not
    valid (a side ``zoo``, ``nan`` or not real)."""
    pending: list[Boolean] = list(eqs)
    kept: list[Boolean] = []
    others = list(other)
    while pending:
        e = pending.pop(0)
        if isinstance(e, BooleanTrue):
            continue
        if isinstance(e, BooleanFalse):
            # (the port dropped an equation which became False, and then
            # read past the end of its list)
            return expr, false
        if isinstance(e, Relational) and _blessed(e):
            expr = _as_expression(_subs_pair(expr, e))
            pending = [to_boolean(_subs_pair(p, e)) for p in pending]
            others = [to_boolean(_subs_pair(o, e)) for o in others]
        kept.append(e)
    if any(b.has(nan, zoo) for b in kept + others):
        return None
    return expr, and_(*(kept + others))


# PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:_piecewise_simplify_eq_and
def _piecewise_simplify_eq_and(args: list[tuple[Expr, Boolean]]) -> list[tuple[Expr, Boolean]]:
    """The expression of a piece with the equations of its condition
    substituted (``(x*y, Eq(y, 0) & ...)`` becomes ``(0, ...)``); a piece
    is left as it is when the substitution makes one of its relations
    invalid (``1/f(x) > 1`` under ``Eq(f(x), 0)``)."""
    from sympy_extras.core.sorting import ordered
    for i, (expr, cond) in enumerate(args):
        eqs, other = _eqs_and_others(cond)
        if not eqs:
            continue
        try:
            found = _equations_substituted(expr, [e for e in ordered(eqs) if isinstance(e, Relational)], other)
        except TypeError:
            # (an invalid comparison: Piecewise((1, Eq(f(x), 0) & (1/f(x) >
            # 1)), (2, True)) raised one of zoo, sympy/sympy#32181 PC14)
            found = None
        if found is not None:
            args[i] = found
    return args


# PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:_piecewise_simplify_equal_to_next_segment
def _piecewise_simplify_equal_to_next_segment(args: list[tuple[Expr, Boolean]]) -> list[tuple[Expr, Boolean]]:
    """A piece whose expression equals the next one under its equations
    takes the next expression."""
    from sympy_extras.core.sorting import ordered
    prevexpr: Optional[Expr] = None
    for i, (expr, cond) in reversed(list(enumerate(args))):
        if prevexpr is not None:
            eqs, other = _eqs_and_others(cond)
            _prevexpr, _expr = prevexpr, expr
            if eqs and not other:
                for e in ordered(eqs):
                    assert isinstance(e, Relational)
                    if len(args) == 2 or _blessed(e):
                        _prevexpr = _as_expression(_subs_pair(_prevexpr, e))
                        _expr = _as_expression(_subs_pair(_expr, e))
            if _prevexpr == _expr:
                args[i] = (args[i + 1][0], cond)
            else:
                prevexpr = expr
        else:
            prevexpr = expr
    return args


# PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:piecewise_simplify
def piecewise_simplify(expr: Expr, doit: bool = True) -> Expr:
    """A ``Piecewise`` simplified: its pieces (:func:`piecewise_simplify_arguments`),
    the equations of the conditions substituted, the pieces equal to the
    next one merged. An equation holds at the point of its condition only:
    ``Eq(f(x), 0)`` is not substituted under an integral, sum, derivative,
    ``Subs`` or limit which binds ``x``, and a pair whose relations the
    substitution makes invalid (``1/f(x) > 1``) is left as it is (see
    "Equations of a condition in ``simplify`` of a ``Piecewise``" in
    ``docs/conventions.md``).

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions.elementary.piecewise import piecewise, piecewise_simplify
    >>> x = Symbol('x')
    >>> piecewise_simplify(piecewise((1, x < 0), (1, x < 1), (2, True)))
    Piecewise((1, (x <= 0) | (x < 1)), (2, True))
    >>> piecewise_simplify(piecewise((x**2, (x > 0) & (x < 2)), (x + x, x <= 0), (0, True)))
    Piecewise((x**2, (x > 0) & (x < 2)), (2*x, x <= 0), (0, x >= 2))
    """
    if not isinstance(expr, Piecewise):
        return expr
    simplified = piecewise_simplify_arguments(expr, doit=doit)
    if not isinstance(simplified, Piecewise):
        return simplified
    args = [(p.expr, p.cond) for p in simplified.args]
    args = _piecewise_simplify_eq_and(args)
    args = _piecewise_simplify_equal_to_next_segment(args)
    return piecewise(*args)
