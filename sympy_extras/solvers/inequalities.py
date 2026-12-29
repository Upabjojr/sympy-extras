"""A relational solved for one variable (SymPy's ``_solve_inequality``).

Ported from SymPy's ``sympy.solvers.inequalities``: a relational linear
in the variable is solved here (the coefficient divided out when its sign
is known, the conditions at the infinities added), and so is a
relational rational in the variable with rational coefficients (SymPy's
``reduce_rational_inequalities``: the set of the cylindrical algebraic
decomposition, :mod:`sympy_extras.polys.cad.qe`, as a relational). A
relational which is not rational in the variable is solved by the native
transcendental solver (:mod:`sympy_extras.solvers.transcendental`, in
place of SymPy's ``solve_univariate_inequality``); the module imports no
SymPy and goes through it at no step.

Examples
========

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.solvers.inequalities import solve_inequality
>>> x, a = Symbol('x'), Symbol('a', positive=True)
>>> solve_inequality(2*x - 4 > 0, x), solve_inequality(3 - x <= 1, x), solve_inequality(a*x < 1, x)
(x > 2, x >= 2, x < 1/a)
>>> solve_inequality(x**2 - 4 < 0, x), solve_inequality(x**2 > 2, x)
((-2 < x) & (x < 2), (sqrt(2) < x) | (x < -sqrt(2)))
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/solvers/inequalities.py (_solve_inequality,
# the linear part; reduce_rational_inequalities over QQ) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; linearity is read from the expanded terms (our Poly
# does not take every coefficient domain); the rational case by the CAD;
# the other nonlinear cases by the native transcendental solver.
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import Optional

from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, and_, false, not_, true
from sympy_extras.core.numbers import Integer, NaN, NegativeInfinity, oo
from sympy_extras.core.relational import Relational, eq, ne
from sympy_extras.core.symbol import Symbol
from sympy_extras.sets.sets import Set

__all__ = ['solve_inequality', 'denominators']


def _degree(e: Expr, s: Symbol) -> Optional[int]:
    """The degree of the expanded ``e`` in ``s``, ``None`` when it is not a
    polynomial in ``s``."""
    from sympy_extras.core.function import expand
    degree = 0
    ex = expand(e)
    for t in (ex.args if isinstance(ex, Add) else (ex,)):
        assert isinstance(t, Expr)
        c, k = t.as_coeff_exponent(s)
        if c.has(s) or not isinstance(k, Integer) or k.p < 0:
            return None
        degree = max(degree, k.p)
    return degree


def _classify(ie: Boolean, s: Symbol, value: Expr) -> Optional[Basic]:
    """SymPy's ``classify``: the truth of ``ie`` at ``s = value`` (``nan``
    for a ``TypeError``), ``None`` when it is not decided."""
    try:
        v = ie.subs(s, value)
    except TypeError:
        return NaN()
    if isinstance(v, NaN):
        return v
    if v is not true and v is not false:
        return None
    return v


def _relation(op: str, lhs: Expr, rhs: Expr) -> Boolean:
    """SymPy's ``ie.func(lhs, rhs)``: the relation, evaluated."""
    from sympy_extras.core.relational import eq, ge, gt, le, lt, ne
    return {'<': lt, '<=': le, '>': gt, '>=': ge, '==': eq, '!=': ne}[op](lhs, rhs)


_REVERSED = {'<': '>', '<=': '>=', '>': '<', '>=': '<=', '==': '==', '!=': '!='}


def _rational_set(ie: Relational, s: Symbol) -> Optional[Set]:
    """SymPy's ``reduce_rational_inequalities([[ie]], s, relational=False)``
    when ``ie`` is rational in ``s`` with rational coefficients (the set
    of the real ``s`` where it holds, by the CAD), ``None`` otherwise."""
    from sympy_extras.polys.cad.qe import solution_set
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.polys.roots import in_radicals
    numerator, denominator = together(ie.lhs - ie.rhs).as_numer_denom()
    for part in (numerator, denominator):
        coefficients = _coefficients(part, s)
        if coefficients is None or not all(c.is_rational is True for c in coefficients):
            return None
    # the denominators which together cancelled (x - 1 in (2*x - 2)/(x - 1)) vanish where ie is not defined
    lost = [d for d in denominators(ie.lhs - ie.rhs) if d.has(s)]
    for d in lost:
        coefficients = _coefficients(d, s)
        if coefficients is None or not all(c.is_rational is True for c in coefficients):
            return None
    formula = _relation(ie.rel_op, numerator*denominator, Integer(0))
    formula = and_(formula, *[ne(d, 0) for d in lost + ([denominator] if denominator.has(s) else [])])
    return in_radicals(solution_set(formula, s))


def _coefficients(e: Expr, s: Symbol) -> Optional[list[Expr]]:
    """The coefficients of the expanded ``e`` as a polynomial in ``s``,
    ``None`` when it is not one."""
    from sympy_extras.core.function import expand
    ex = expand(e)
    found: list[Expr] = []
    for t in (ex.args if isinstance(ex, Add) else (ex,)):
        assert isinstance(t, Expr)
        c, k = t.as_coeff_exponent(s)
        if c.has(s) or not isinstance(k, Integer) or k.p < 0:
            return None
        found.append(c)
    return found


def _transcendental_set(ie: Relational, s: Symbol) -> Set:
    """The real ``s`` where a relational which is not rational in ``s``
    holds (SymPy's ``solve_univariate_inequality``), by the native
    :func:`~sympy_extras.solvers.transcendental.solve_transcendental`
    (absolute values by cases, exponentials, logarithms, trigonometric
    functions and roots through kernels); ``NotImplementedError``, as
    SymPy's, when it is not a union of intervals and points."""
    from sympy_extras.assumptions.analysis import _native_solver
    from sympy_extras.sets.sets import EmptySetClass, FiniteSet, Interval, Union
    from .transcendental import solve_transcendental
    solved = solve_transcendental(ie, s, solver=_native_solver, lambert=False)

    def plain(t: Basic) -> bool:
        if isinstance(t, (EmptySetClass, FiniteSet, Interval)):
            return True
        return isinstance(t, Union) and all(plain(a) for a in t.args)

    if solved is None or not plain(solved):
        raise NotImplementedError("The inequality %s cannot be solved for %s" % (ie, s))
    return solved


# PORTED FROM SYMPY: sympy/solvers/inequalities.py:_solve_inequality
def _nonlinear(ie: Relational, s: Symbol) -> Boolean:
    """The nonlinear case of SymPy's ``_solve_inequality``: the set of
    ``reduce_rational_inequalities`` as a relational, without the
    restrictions at the infinities which the relational does not have."""
    solved = _rational_set(ie, s)
    if solved is None:
        solved = _transcendental_set(ie, s)
    rv = solved.as_relational(s)
    okoo = _classify(ie, s, oo)
    if okoo is true and _classify(rv, s, oo) is false:
        rv = _boolean(rv.subs(s < oo, true))
    oknoo = _classify(ie, s, NegativeInfinity())
    if oknoo is true and _classify(rv, s, NegativeInfinity()) is false:
        rv = _boolean(rv.subs(NegativeInfinity() < s, true))
        rv = _boolean(rv.subs(s > NegativeInfinity(), true))
    if rv is true:
        rv = (s <= oo) if okoo is true else (s < oo)
        if oknoo is not true:
            rv = and_(NegativeInfinity() < s, rv)
    return rv


def _boolean(b: Basic) -> Boolean:
    if not isinstance(b, Boolean):
        raise TypeError('a condition is expected, not %s' % (b,))
    return b


# PORTED FROM SYMPY: sympy/solvers/solvers.py:denoms
def denominators(b: Basic) -> set[Expr]:
    """SymPy's ``denoms``: the factors of the denominators of every
    subexpression, those which a cancellation removes included.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.solvers.inequalities import denominators
    >>> x = Symbol('x')
    >>> denominators((2*x - 2)/(x - 1) + 1/x) == {x - 1, x}
    True
    """
    from sympy_extras.core.basic import preorder_traversal
    from sympy_extras.core.mul import Mul
    from sympy_extras.simplify.radsimp import denom
    found: set[Expr] = set()
    for p in preorder_traversal(b):
        if not isinstance(p, Expr):
            continue
        d = denom(p)
        if d == 1:
            continue
        found.update(Mul.make_args(d))
    return found


def _solved_condition(c: Boolean, s: Symbol) -> Boolean:
    """A condition of definition (a relation, or a Boolean combination of
    relations) solved for ``s`` by :func:`solve_inequality`."""
    from sympy_extras.core.logic import And, Or, or_
    if isinstance(c, (And, Or)):
        parts = [_solved_condition(_boolean(a), s) for a in c.args]
        return and_(*parts) if isinstance(c, And) else or_(*parts)
    return solve_inequality(c, s)


# PORTED FROM SYMPY: sympy/solvers/inequalities.py:_solve_inequality
def solve_inequality(ie: Boolean, s: Symbol) -> Boolean:
    """``ie`` solved for ``s``: ``s < c``, ``s >= c``, ..., with the
    conditions SymPy adds (a relational not rational in ``s`` with
    rational coefficients by the transcendental solver;
    ``NotImplementedError`` when it is not solved).

    Departures from SymPy (sympy/sympy#32063): the coefficient of ``s``
    in an inequality is divided out only when it is known positive or
    known negative, which makes it finite (``x/y**2 > 1`` for a real
    ``y`` and ``p*x > 1`` for an ``extended_positive`` ``p`` are returned
    as they are; SymPy reversed them); a value of ``s`` at which a
    denominator which the result lost vanishes is excluded unless it is
    known not to satisfy the result (``x*(y/x - 1) < 0`` is ``(x > y) &
    Ne(x, 0)``); and the conditions of definition of terms which cancel
    in ``lhs - rhs`` are kept (``1/x < 1 + 1/x`` is ``Ne(x, 0)``, not
    ``True``).

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.solvers.inequalities import solve_inequality
    >>> x, y = Symbol('x', real=True), Symbol('y', real=True)
    >>> solve_inequality(x*(y/x - 1) < 0, x), solve_inequality(1/x < 1 + 1/x, x)
    ((x > y) & Ne(x, 0), Ne(x, 0))
    >>> solve_inequality(log(x) < log(x) + 1, x), solve_inequality(x/y**2 > 1, x)
    (x > 0, x/y**2 > 1)
    """
    from sympy_extras.core.exprtools import factor_terms
    from sympy_extras.core.function import expand
    if not isinstance(ie, Relational) or s not in ie.free_symbols:
        return ie
    from sympy_extras.solvers.domainrule import lost_conditions
    lost = lost_conditions(ie, {s} | {p for p in ie.free_symbols if isinstance(p, Symbol) and p.is_real is True})
    if lost:
        # the relation is solved as lhs - rhs op 0, which lost the conditions of definition of the terms which
        # cancelled: 1/x < 1 + 1/x is Ne(x, 0), not True (sympy/sympy#32063 IT2)
        return and_(solve_inequality(_relation(ie.rel_op, ie.lhs - ie.rhs, Integer(0)), s),
                    *[_solved_condition(c, s) for c in lost])
    if ie.rhs == s:
        ie = ie.reversed
    if ie.lhs == s and s not in ie.rhs.free_symbols:
        return ie
    expr = ie.lhs - ie.rhs
    degree = _degree(expr, s)
    if degree is None or degree > 1:
        return _nonlinear(ie, s)
    rv: Boolean
    conds: list[Boolean] = []
    if degree == 0:
        rv = _relation(ie.rel_op, expand(expr), Integer(0))
    else:
        e = expand(expr)
        rhs: Expr = Integer(0)
        b, _ = e.as_independent(s, as_Add=True)
        e = e - b
        rhs = rhs - b
        ef = factor_terms(e)
        a, e = ef.as_independent(s, as_Add=False)
        # (a coefficient of an inequality is divided out when its sign is known: 1/y**2 is not known positive,
        # it is infinite at y = 0, and x/y**2 > 1 came back reversed as x < y**2, sympy/sympy#32063 IA1)
        if a.is_zero is not False or (a.is_positive is not True and a.is_negative is not True
                                      and ie.rel_op not in ('!=', '==')):
            e = ef
            a = Integer(1)
        rhs = rhs / a
        if a.is_positive is True:
            rv = _relation(ie.rel_op, e, rhs)
        else:
            rv = _relation(_REVERSED[ie.rel_op], e, rhs)
        # the denominators of ie which rv lost: the values of s where they
        # vanish are not solutions (x < x*(2/x - 1) is x < 1 with x != 0)
        current = denominators(rv)
        for d in denominators(ie) - current:
            c = solve_inequality(eq(d, 0), s)
            if isinstance(c, Relational) and c.rel_op == '==' and c.lhs == s:
                # (also where this is not decided: x*(y/x - 1) < 0 is x > y without x = 0, sympy/sympy#32063 IA5)
                if _classify(rv, s, c.rhs) is not false:
                    conds.append(not_(c))
        for i in (NegativeInfinity(), oo):
            if _classify(rv, s, i) is true and _classify(ie, s, i) is not true:
                conds.append(s < i if i is oo else i < s)
    conds.append(rv)
    return and_(*conds)
