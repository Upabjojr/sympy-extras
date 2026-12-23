"""Sequences on the typed core (SymPy's ``sympy.series.sequences``): the
sequences given by a formula (:class:`SeqFormula`) or by a period
(:class:`SeqPer`), their termwise sums and products (:class:`SeqAdd`,
:class:`SeqMul`) and the function :func:`sequence` which builds them.

This module is a typed port of the parts of SymPy's
``sympy/series/sequences.py`` which the formal power series and the
Fourier series use. The classes never evaluate: ``SeqAdd(a, b)`` is the
node, :func:`seq_add` (what ``a + b`` calls) combines two formulas into
one formula on the intersection of their intervals as SymPy's ``SeqAdd``
does, and :func:`sequence` returns :class:`EmptySequence` for an empty
range. The sequences are not expressions (``Basic`` nodes, as in SymPy).

Examples
========

>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.series.sequences import sequence
>>> n = Symbol('n')
>>> s = sequence(n**2, (n, 0, oo))
>>> s, s[:4], s.coeff(5)
(SeqFormula(n**2, (n, 0, oo)), [0, 1, 4, 9], 25)
>>> (s + sequence(n, (n, 2, oo)))[:3]
[6, 12, 20]
>>> p = sequence((1, 2), (n, 0, oo))
>>> (p*s)[:4], (-p)[:3]
([0, 2, 4, 18], [-1, -2, -1])
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/series/sequences.py (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: strict typing; unevaluating classes with the evaluating functions
# sequence, seq_add, seq_mul; SeqFormula, SeqPer, RecursiveSeq, SeqAdd, SeqMul, EmptySequence and
# SeqBase.find_linear_recurrence; RecursiveSeq indexes its cache from start (SymPy's from 0).
# ---------------------------------------------------------------------
from __future__ import annotations

from fractions import Fraction
from math import lcm
from typing import Final, Iterator, Optional, Sequence, Union, overload

from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.containers import Tuple
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import AppliedUndef, UndefinedFunction
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Infinity, Integer, NegativeInfinity, oo
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.series.series_class import from_the_end, slice_indices

__all__ = ['SeqBase', 'SeqFormula', 'SeqPer', 'RecursiveSeq', 'SeqAdd', 'SeqMul', 'EmptySequence', 'sequence',
           'seq_add', 'seq_mul']

#: a point of a sequence: an integer or an expression
Point = Union[int, Expr]
#: the limits of a sequence: ``(start, stop)`` or ``(variable, start, stop)``
SeqLimits = Sequence[ExprLike]


def _less(a: Expr, b: Expr) -> bool:
    """Whether ``a < b`` is known to hold."""
    return (b - a).is_extended_positive is True


def _max(a: Expr, b: Expr) -> Expr:
    from sympy_extras.functions.elementary.miscellaneous import max_
    return max_(a, b)


def _min(a: Expr, b: Expr) -> Expr:
    from sympy_extras.functions.elementary.miscellaneous import min_
    return min_(a, b)


def _is_zero(e: Expr) -> bool:
    """Whether ``e`` is zero once expanded or simplified."""
    from sympy_extras.core.function import expand
    from sympy_extras.simplify.simplify import simplify
    return e == 0 or expand(e) == 0 or simplify(e) == 0


def _empty_range(start: Expr, stop: Expr) -> bool:
    return _less(stop, start)


class SeqBase(Basic):
    """The base class of the sequences (SymPy's ``SeqBase``)."""

    __slots__ = ()

    @property
    def start(self) -> Expr:
        """The first point of the sequence (included)."""
        raise NotImplementedError("(%s).start" % self)

    @property
    def stop(self) -> Expr:
        """The last point of the sequence (included)."""
        raise NotImplementedError("(%s).stop" % self)

    @property
    def length(self) -> Expr:
        """The number of points of the sequence (``oo`` for an infinite one)."""
        return self.stop - self.start + 1

    @property
    def variables(self) -> tuple[Symbol, ...]:
        """The bound variables."""
        return ()

    @property
    def bound_symbols(self) -> tuple[Symbol, ...]:
        return self.variables

    def _subs(self, old: Basic, new: Basic) -> Basic:
        # (the value of a bound variable raised TypeError)
        if old in self.variables and self != old and not isinstance(new, Symbol):
            return self
        return Basic._subs(self, old, new)

    @property
    def free_symbols(self) -> set[Symbol]:
        result: set[Symbol] = set()
        for a in self.args:
            result |= a.free_symbols
        return result - set(self.variables)

    def _intersect_interval(self, other: SeqBase) -> tuple[Expr, Expr]:
        return _max(self.start, other.start), _min(self.stop, other.stop)

    # PORTED FROM SYMPY: sympy/series/sequences.py:SeqBase.coeff
    def coeff(self, pt: Point) -> Expr:
        """The term at the point ``pt``; ``IndexError`` outside the range."""
        p = to_expr(pt)
        if _less(p, self.start) or _less(self.stop, p):
            raise IndexError("Index %s out of bounds (%s, %s)" % (p, self.start, self.stop))
        return self._eval_coeff(p)

    def _eval_coeff(self, pt: Expr) -> Expr:
        raise NotImplementedError("(%s)._eval_coeff" % self)

    # PORTED FROM SYMPY: sympy/series/sequences.py:SeqBase._ith_point
    def _ith_point(self, i: int) -> Expr:
        if isinstance(self.start, NegativeInfinity):
            return self.stop - i
        return self.start + i

    @overload
    def find_linear_recurrence(self, n: int, d: Optional[int] = None, gfvar: None = None) -> list[Expr]: ...

    @overload
    def find_linear_recurrence(self, n: int, d: Optional[int], gfvar: Expr) -> tuple[list[Expr], Optional[Expr]]: ...

    @overload
    def find_linear_recurrence(self, n: int, *, gfvar: Expr) -> tuple[list[Expr], Optional[Expr]]: ...

    # PORTED FROM SYMPY: sympy/series/sequences.py:SeqBase.find_linear_recurrence
    def find_linear_recurrence(self, n: int, d: Optional[int] = None, gfvar: Optional[Expr] = None
                               ) -> Union[list[Expr], tuple[list[Expr], Optional[Expr]]]:
        r"""The shortest linear recurrence of order at most ``n/2`` (at most
        ``min(d, n/2)`` when ``d`` is given) which the first ``n`` terms
        satisfy: the coefficients ``[b(1), b(2), ...]`` of
        ``x(n) = b(1)*x(n-1) + b(2)*x(n-2) + ...``, ``[]`` when there is
        none. With ``gfvar``, also the ordinary generating function in
        ``gfvar`` (``None`` when there is no recurrence).

        >>> from sympy_extras.core import Symbol, oo, sqrt
        >>> from sympy_extras.series.sequences import sequence
        >>> n, x, y = Symbol('n'), Symbol('x'), Symbol('y')
        >>> sequence(n**2).find_linear_recurrence(10, 2)
        []
        >>> sequence(n**2).find_linear_recurrence(10)
        [3, -3, 1]
        >>> sequence(2**n).find_linear_recurrence(10)
        [2]
        >>> sequence(sqrt(5)*(((1 + sqrt(5))/2)**n - (-(1 + sqrt(5))/2)**(-n))/5).find_linear_recurrence(10)
        [1, 1]
        >>> sequence(x + y*(-2)**(-n), (n, 0, oo)).find_linear_recurrence(30)
        [1/2, 1/2]
        >>> sequence(3*5**n + 12).find_linear_recurrence(20, gfvar=x)
        ([6, -5], 3*(5 - 21*x)/((x - 1)*(5*x - 1)))
        """
        from sympy_extras.core.function import expand
        from sympy_extras.matrices.dense import ExprMatrix
        from sympy_extras.polys.polytools import factor
        from sympy_extras.simplify.simplify import simplify
        x = [simplify(expand(t)) for t in self[:n]]
        lx = len(x)
        r = lx // 2 if d is None else min(d, lx // 2)
        coeffs: list[Expr] = []
        for l in range(1, r + 1):
            l2 = 2 * l
            m = ExprMatrix.from_rows([x[k:k + l] for k in range(l)])
            if m.det() == 0:
                continue
            sol = [simplify(e) for e in m.solve(ExprMatrix.column(x[l:l2])).entries]
            if lx == l2:
                coeffs = sol[::-1]
                break
            rest = ExprMatrix.from_rows([x[k:k + l] for k in range(l, lx - l)])
            # SymPy compares the matrices structurally; a zero difference is enough here
            if all(_is_zero(a - b) for a, b in zip((rest * ExprMatrix.column(sol)).entries, x[l2:])):
                coeffs = sol[::-1]
                break
        if gfvar is None:
            return coeffs
        l = len(coeffs)
        if l == 0:
            return [], None
        num = x[l - 1] * gfvar**(l - 1)
        den = 1 - coeffs[l - 1] * gfvar**l
        for i in range(l - 1):
            num += x[i] * gfvar**i
            for j in range(l - i - 1):
                num -= coeffs[i] * x[j] * gfvar**(i + j + 1)
            den -= coeffs[i] * gfvar**(i + 1)
        return coeffs, simplify(factor(num) / factor(den))

    def _add(self, other: SeqBase) -> Optional[SeqBase]:
        """The termwise sum when ``self`` knows how to add ``other``."""
        return None

    def _mul(self, other: SeqBase) -> Optional[SeqBase]:
        """The termwise product when ``self`` knows how to multiply ``other``."""
        return None

    def coeff_mul(self, c: ExprLike) -> SeqBase:
        """The sequence multiplied termwise by the expression ``c``."""
        raise NotImplementedError("(%s).coeff_mul" % self)

    def __add__(self, other: SeqBase) -> SeqBase:
        if not isinstance(other, SeqBase):
            raise TypeError('cannot add sequence and %s' % type(other))
        return seq_add(self, other)

    def __sub__(self, other: SeqBase) -> SeqBase:
        if not isinstance(other, SeqBase):
            raise TypeError('cannot subtract sequence and %s' % type(other))
        return seq_add(self, -other)

    def __neg__(self) -> SeqBase:
        return self.coeff_mul(-1)

    def __mul__(self, other: SeqBase) -> SeqBase:
        if not isinstance(other, SeqBase):
            raise TypeError('cannot multiply sequence and %s' % type(other))
        return seq_mul(self, other)

    def __iter__(self) -> Iterator[Expr]:
        if isinstance(self, EmptySequence):
            return
        length = self.length
        if not isinstance(length, (Integer, Infinity)):
            raise ValueError("the length of %s is not known" % (self,))
        i = 0
        while isinstance(length, Infinity) or i < int(length):
            yield self.coeff(self._ith_point(i))
            i += 1

    @overload
    def __getitem__(self, index: Union[int, Integer]) -> Expr: ...

    @overload
    def __getitem__(self, index: slice) -> list[Expr]: ...

    def __getitem__(self, index: Union[int, Integer, slice]) -> Union[Expr, list[Expr]]:
        if isinstance(index, slice):
            return [self.coeff(self._ith_point(i)) for i in slice_indices(index, self.length)]
        return self.coeff(self._ith_point(from_the_end(int(index), self.length)))


# PORTED FROM SYMPY: sympy/series/sequences.py:EmptySequence
class EmptySequence(SeqBase):
    """The sequence without terms."""

    __slots__ = ()

    def __init__(self) -> None:
        Basic.__init__(self)

    @property
    def length(self) -> Expr:
        return Integer(0)

    @property
    def start(self) -> Expr:
        return oo

    @property
    def stop(self) -> Expr:
        return -oo

    def coeff_mul(self, c: ExprLike) -> SeqBase:
        return self

    def _sympystr(self, printer: object) -> str:
        return 'EmptySequence'


def _common_variable(a: _SeqExpr, b: _SeqExpr, parameters: set[Symbol]) -> Symbol:
    """A variable for both sequences, which is no parameter of ``b`` (the
    free symbols of its formula): the variable of ``a``, or a new one. SymPy
    takes the variable of ``a``, and ``SeqFormula(n, (n, 0, oo)) +
    SeqFormula(n*m, (m, 0, oo))`` had the terms ``0, 2, 6``."""
    v = a.variables[0]
    return Dummy(v.name) if v in parameters and b.variables[0] != v else v


class _SeqExpr(SeqBase):
    """A sequence on a range of its own variable (SymPy's ``SeqExpr``)."""

    __slots__ = ('_variable', '_start', '_stop')

    def __init__(self, variable: Symbol, start: ExprLike, stop: ExprLike) -> None:
        if not isinstance(variable, Symbol):
            raise ValueError('Invalid limits given: %s' % ((variable, start, stop),))
        s, e = to_expr(start), to_expr(stop)
        if isinstance(s, NegativeInfinity) and isinstance(e, Infinity):
            raise ValueError("Both the start and end value cannot be unbounded")
        self._variable: Final[Symbol] = variable
        self._start: Final[Expr] = s
        self._stop: Final[Expr] = e

    @property
    def limits(self) -> Tuple:
        """``(variable, start, stop)``."""
        return Tuple(self._variable, self._start, self._stop)

    @property
    def start(self) -> Expr:
        return self._start

    @property
    def stop(self) -> Expr:
        return self._stop

    @property
    def variables(self) -> tuple[Symbol, ...]:
        return (self._variable,)

    def _subs(self, old: Basic, new: Basic) -> Basic:
        # the variable is bound
        if old == self._variable:
            return self
        return SeqBase._subs(self, old, new)


def _parse_limits(free: set[Symbol], limits: Optional[SeqLimits], what: str) -> tuple[Symbol, Expr, Expr]:
    if limits is None:
        return _find_x(free, what), Integer(0), oo
    if len(limits) == 3:
        v = limits[0]
        if not isinstance(v, Symbol):
            raise ValueError('Invalid limits given: %s' % (tuple(limits),))
        return v, to_expr(limits[1]), to_expr(limits[2])
    if len(limits) == 2:
        return _find_x(free, what), to_expr(limits[0]), to_expr(limits[1])
    raise ValueError('Invalid limits given: %s' % (tuple(limits),))


def _find_x(free: set[Symbol], what: str) -> Symbol:
    if len(free) == 1:
        return next(iter(free))
    if not free or what == 'periodical':
        return Dummy('k')
    raise ValueError("specify dummy variables for %s. If the formula contains more than one free symbol, "
                     "a dummy variable should be supplied explicitly e.g., SeqFormula(m*n**2, (n, 0, 5))" % what)


# PORTED FROM SYMPY: sympy/series/sequences.py:SeqFormula
class SeqFormula(_SeqExpr):
    """The sequence of the values of ``formula`` at the integers of a range.

    >>> from sympy_extras.core import Symbol, oo
    >>> from sympy_extras.series.sequences import SeqFormula
    >>> n = Symbol('n')
    >>> s = SeqFormula(n**2, (n, 0, 5))
    >>> s, s.formula, s.length, list(s)
    (SeqFormula(n**2, (n, 0, 5)), n**2, 6, [0, 1, 4, 9, 16, 25])
    >>> SeqFormula(n**2, (n, 0, oo)).coeff_mul(2)[:3]
    [0, 2, 8]
    """

    __slots__ = ('_formula',)

    def __init__(self, formula: ExprLike, limits: Optional[Union[SeqLimits, Tuple]] = None) -> None:
        f = to_expr(formula)
        lims: Optional[SeqLimits] = None
        if isinstance(limits, Tuple):
            lims = [as_expr(a) for a in limits.args]
        else:
            lims = limits
        v, start, stop = _parse_limits(f.free_symbols, lims, str(f))
        self._formula: Final[Expr] = f
        _SeqExpr.__init__(self, v, start, stop)
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (self._formula, self.limits)

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        f, limits = args
        if not isinstance(limits, Tuple):
            raise TypeError("the limits of a sequence are a Tuple")
        return SeqFormula(as_expr(f), limits)

    @property
    def formula(self) -> Expr:
        """The formula of the terms."""
        return self._formula

    @property
    def gen(self) -> Expr:
        return self._formula

    def _eval_coeff(self, pt: Expr) -> Expr:
        return self._formula.subs(self._variable, pt)

    def _add(self, other: SeqBase) -> Optional[SeqBase]:
        if isinstance(other, SeqFormula):
            v = _common_variable(self, other, other.formula.free_symbols)
            formula = self._formula.subs(self._variable, v) + other.formula.subs(other.variables[0], v)
            start, stop = self._intersect_interval(other)
            return SeqFormula(formula, (v, start, stop))
        return None

    def _mul(self, other: SeqBase) -> Optional[SeqBase]:
        if isinstance(other, SeqFormula):
            v = _common_variable(self, other, other.formula.free_symbols)
            formula = self._formula.subs(self._variable, v) * other.formula.subs(other.variables[0], v)
            start, stop = self._intersect_interval(other)
            return SeqFormula(formula, (v, start, stop))
        return None

    def coeff_mul(self, c: ExprLike) -> SeqFormula:
        return SeqFormula(self._formula * to_expr(c), self.limits)

    def expand(self) -> SeqFormula:
        """The sequence of the expanded formula."""
        from sympy_extras.core.function import expand
        return SeqFormula(expand(self._formula), self.limits)


# PORTED FROM SYMPY: sympy/series/sequences.py:SeqPer
class SeqPer(_SeqExpr):
    """The periodic sequence repeating ``periodical``.

    >>> from sympy_extras.core import Symbol, oo
    >>> from sympy_extras.series.sequences import SeqPer
    >>> n = Symbol('n')
    >>> s = SeqPer((1, n, 3), (n, 0, oo))
    >>> s.period, s[:6]
    (3, [1, 1, 3, 1, 4, 3])
    """

    __slots__ = ('_periodical',)

    def __init__(self, periodical: Union[Sequence[ExprLike], Tuple],
                 limits: Optional[Union[SeqLimits, Tuple]] = None) -> None:
        if isinstance(periodical, Tuple):
            elements = tuple(as_expr(a) for a in periodical.args)
        else:
            elements = tuple(to_expr(a) for a in periodical)
        if not elements:
            raise ValueError("invalid period %s should be something like e.g (1, 2)" % (periodical,))
        free: set[Symbol] = set()
        for e in elements:
            free |= e.free_symbols
        lims: Optional[SeqLimits]
        if isinstance(limits, Tuple):
            lims = [as_expr(a) for a in limits.args]
        else:
            lims = limits
        v, start, stop = _parse_limits(free, lims, 'periodical')
        self._periodical: Final[tuple[Expr, ...]] = elements
        _SeqExpr.__init__(self, v, start, stop)
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (Tuple(*self._periodical), self.limits)

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        per, limits = args
        if not isinstance(per, Tuple) or not isinstance(limits, Tuple):
            raise TypeError("invalid arguments of a SeqPer: %s" % (args,))
        return SeqPer(per, limits)

    @property
    def period(self) -> int:
        return len(self._periodical)

    @property
    def periodical(self) -> tuple[Expr, ...]:
        return self._periodical

    def _eval_coeff(self, pt: Expr) -> Expr:
        if isinstance(self._start, NegativeInfinity):
            idx = self._stop - pt
        else:
            idx = pt - self._start
        if not isinstance(idx, Integer):
            raise ValueError("a periodic sequence takes integer points, not %s" % (pt,))
        return self._periodical[int(idx) % self.period].subs(self._variable, pt)

    def _combine(self, other: SeqPer, product: bool) -> Optional[SeqPer]:
        n = lcm(self.period, other.period)
        start, stop = self._intersect_interval(other)
        # not SymPy's, which takes the first elements of both at the first common point: the sum of (1, 2) from 0 and
        # (1, 2) from 1 had the terms 2, 4, 2, ... and has 3, 3, 3
        backwards = isinstance(self._start, NegativeInfinity)
        if backwards != isinstance(other.start, NegativeInfinity):
            return None
        first = self._stop - stop if backwards else start - self._start
        second = other.stop - stop if backwards else start - other.start
        if not (isinstance(first, Integer) and isinstance(second, Integer)):
            return None
        parameters: set[Symbol] = set()
        for e in other.periodical:
            parameters |= e.free_symbols
        v = _common_variable(self, other, parameters)
        new: list[Expr] = []
        for i in range(n):
            a = self._periodical[(i + int(first)) % self.period].subs(self._variable, v)
            b = other.periodical[(i + int(second)) % other.period].subs(other.variables[0], v)
            new.append(mul(a, b) if product else add(a, b))
        return SeqPer(new, (v, start, stop))

    def _add(self, other: SeqBase) -> Optional[SeqBase]:
        return self._combine(other, False) if isinstance(other, SeqPer) else None

    def _mul(self, other: SeqBase) -> Optional[SeqBase]:
        return self._combine(other, True) if isinstance(other, SeqPer) else None

    def coeff_mul(self, c: ExprLike) -> SeqPer:
        ce = to_expr(c)
        return SeqPer([e * ce for e in self._periodical], self.limits)


# PORTED FROM SYMPY: sympy/series/sequences.py:RecursiveSeq
class RecursiveSeq(SeqBase):
    """The sequence ``a(n) = f(a(n - 1), ..., a(n - d))`` of a recurrence of
    fixed degree ``d``, from ``start`` (included) to ``oo``.

    ``recurrence`` is the expression ``f(y(n - 1), ..., y(n - d))`` (not an
    equation), ``yn`` the applied undefined function ``y(n)``, ``n`` the
    index; ``initial`` holds the ``d`` values at ``start, ..., start + d - 1``
    (dummies ``c_0, ...`` when omitted). The terms computed are cached.

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.series.sequences import RecursiveSeq
    >>> y, n = Function('y'), Symbol('n')
    >>> fib = RecursiveSeq(y(n - 1) + y(n - 2), y(n), n, [0, 1])
    >>> fib, fib.coeff(3), fib[:6], fib.degree
    (RecursiveSeq(y(n - 2) + y(n - 1), y(n), n, (0, 1), 0), 2, [0, 1, 1, 2, 3, 5], 2)
    >>> fib.recurrence, fib.interval
    (Eq(y(n), y(n - 2) + y(n - 1)), (0, oo))
    >>> RecursiveSeq(y(n - 1) + y(n - 2), y(n), n, [0, 1], start=2)[:5]
    [0, 1, 1, 2, 3]

    Unlike SymPy 1.14, the terms of a sequence starting at a point other
    than ``0`` are right (SymPy computes the term at ``start + i`` from
    the cache index ``i``).
    """

    __slots__ = ('_recurrence', '_yn', '_n', '_initial', '_start', '_degree', '_terms')

    def __init__(self, recurrence: ExprLike, yn: Basic, n: Basic, initial: Optional[Sequence[ExprLike]] = None,
                 start: ExprLike = 0) -> None:
        if not isinstance(yn, AppliedUndef):
            raise TypeError("recurrence sequence must be an applied undefined function, found `{}`".format(yn))
        if not isinstance(n, Symbol):
            raise TypeError("recurrence variable must be a symbol, found `{}`".format(n))
        if yn.args != (n,):
            raise TypeError("recurrence sequence does not match symbol")
        rec = to_expr(recurrence)
        degree = 0
        # every application of y has one argument n + k with k a negative integer
        for prev in rec.atoms(AppliedUndef):
            if not isinstance(prev, AppliedUndef) or prev.function != yn.function:
                continue
            if len(prev.args) != 1:
                raise TypeError("Recurrence should be in a single variable")
            shift = as_expr(prev.args[0]) - n
            if not isinstance(shift, Integer) or int(shift) >= 0:
                raise TypeError("Recurrence should have constant, negative, integer shifts (found {})".format(prev))
            degree = max(degree, -int(shift))
        values: list[Expr] = []
        if initial:
            values = [to_expr(v) for v in initial]
        else:
            values = [Dummy("c_{}".format(k)) for k in range(degree)]
        if len(values) != degree:
            raise ValueError("Number of initial terms must equal degree")
        self._recurrence: Final[Expr] = rec
        self._yn: Final[AppliedUndef] = yn
        self._n: Final[Symbol] = n
        self._initial: Final[Tuple] = Tuple(*values)
        self._start: Final[Expr] = to_expr(start)
        self._degree: Final[int] = degree
        #: the terms computed, from ``start`` on (the cache)
        self._terms: Final[list[Expr]] = values
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (self._recurrence, self._yn, self._n, self._initial, self._start)

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        rec, yn, n, initial, start = args
        if not isinstance(initial, Tuple):
            raise TypeError("the initial values of a RecursiveSeq are a Tuple")
        return RecursiveSeq(as_expr(rec), yn, n, [as_expr(a) for a in initial.args], as_expr(start))

    @property
    def recurrence(self) -> Eq:
        """The equation ``y(n) = f(...)`` of the recurrence."""
        return Eq(self._yn, self._recurrence)

    @property
    def yn(self) -> AppliedUndef:
        """The applied function of the ``n``-th term."""
        return self._yn

    @property
    def y(self) -> UndefinedFunction:
        """The undefined function of the terms."""
        return self._yn.function

    @property
    def n(self) -> Symbol:
        """The index."""
        return self._n

    def _subs(self, old: Basic, new: Basic) -> Basic:
        if old == self._n and not isinstance(new, Symbol):
            return self  # (the index is bound)
        return SeqBase._subs(self, old, new)

    def coeff_mul(self, c: ExprLike) -> SeqBase:
        # (the product with a constant sequence; no multiple of the recurrence, which need not be linear)
        return seq_mul(self, SeqFormula(c, (Dummy('k'), self._start, oo)))

    @property
    def initial(self) -> Tuple:
        """The initial values."""
        return self._initial

    @property
    def degree(self) -> int:
        """The degree of the recurrence (the largest shift)."""
        return self._degree

    @property
    def start(self) -> Expr:
        return self._start

    @property
    def stop(self) -> Expr:
        return oo

    @property
    def interval(self) -> tuple[Expr, Expr]:
        """``(start, oo)``."""
        return (self._start, oo)

    @property
    def cache(self) -> dict[Expr, Expr]:
        """The terms computed so far, keyed by ``y(start + k)``."""
        y = self._yn.function
        return {y(self._start + k): t for k, t in enumerate(self._terms)}

    def _eval_coeff(self, pt: Expr) -> Expr:
        offset = pt - self._start
        if not isinstance(offset, Integer):
            raise ValueError("a recursive sequence takes the points start + k, not %s" % (pt,))
        i = int(offset)
        y = self._yn.function
        while len(self._terms) <= i:
            current = len(self._terms)
            point = self._start + current
            rule: dict[Basic, Basic] = {y(self._start + k): self._terms[k]
                                        for k in range(max(0, current - self._degree), current)}
            # subs, not SymPy's xreplace: the native xreplace does not evaluate
            self._terms.append(self._recurrence.subs(self._n, point).subs(rule))
        return self._terms[i]

    def __iter__(self) -> Iterator[Expr]:
        i = 0
        while True:
            yield self._eval_coeff(self._start + i)
            i += 1


class _SeqExprOp(SeqBase):
    """A termwise operation on sequences (SymPy's ``SeqExprOp``)."""

    __slots__ = ('_sequences',)

    def __init__(self, *sequences: SeqBase) -> None:
        self._sequences: Final[tuple[SeqBase, ...]] = sequences
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return self._sequences

    @property
    def sequences(self) -> tuple[SeqBase, ...]:
        return self._sequences

    @property
    def start(self) -> Expr:
        result = self._sequences[0].start
        for s in self._sequences[1:]:
            result = _max(result, s.start)
        return result

    @property
    def stop(self) -> Expr:
        result = self._sequences[0].stop
        for s in self._sequences[1:]:
            result = _min(result, s.stop)
        return result

    @property
    def variables(self) -> tuple[Symbol, ...]:
        return tuple(v for s in self._sequences for v in s.variables)

    @property
    def free_symbols(self) -> set[Symbol]:
        # (the variable of one sequence may be a parameter of another)
        return set().union(*[s.free_symbols for s in self._sequences])

    def _subs(self, old: Basic, new: Basic) -> Basic:
        return Basic._subs(self, old, new)

    @staticmethod
    def _checked(args: tuple[Basic, ...]) -> list[SeqBase]:
        result: list[SeqBase] = []
        for a in args:
            if not isinstance(a, SeqBase):
                raise TypeError("Input must be Sequences")
            result.append(a)
        return result


# PORTED FROM SYMPY: sympy/series/sequences.py:SeqAdd
class SeqAdd(_SeqExprOp):
    """The termwise sum of sequences, unevaluated (:func:`seq_add` evaluates)."""

    __slots__ = ()

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        return SeqAdd(*self._checked(args))

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        return seq_add(*self._checked(args))

    def _eval_coeff(self, pt: Expr) -> Expr:
        return add(*[s.coeff(pt) for s in self._sequences])

    def coeff_mul(self, c: ExprLike) -> SeqBase:
        return seq_add(*[s.coeff_mul(c) for s in self._sequences])


# PORTED FROM SYMPY: sympy/series/sequences.py:SeqMul
class SeqMul(_SeqExprOp):
    """The termwise product of sequences, unevaluated (:func:`seq_mul` evaluates)."""

    __slots__ = ()

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        return SeqMul(*self._checked(args))

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        return seq_mul(*self._checked(args))

    def _eval_coeff(self, pt: Expr) -> Expr:
        return mul(*[s.coeff(pt) for s in self._sequences])

    def coeff_mul(self, c: ExprLike) -> SeqBase:
        first = self._sequences[0].coeff_mul(c)
        return seq_mul(first, *self._sequences[1:])


def _flatten(sequences: Sequence[SeqBase], cls: type[_SeqExprOp]) -> list[SeqBase]:
    result: list[SeqBase] = []
    for s in sequences:
        if isinstance(s, cls):
            result.extend(_flatten(s.sequences, cls))
        else:
            result.append(s)
    return result


def _reduce(args: list[SeqBase], product: bool) -> list[SeqBase]:
    # adapted from Union.reduce: combine the pairs which know how to
    changed = True
    while changed:
        changed = False
        for i, s in enumerate(args):
            for j, t in enumerate(args):
                if i == j:
                    continue
                combined = s._mul(t) if product else s._add(t)
                if combined is not None:
                    args = [a for k, a in enumerate(args) if k not in (i, j)] + [combined]
                    changed = True
                    break
            if changed:
                break
    return args


def _start_key(s: SeqBase) -> tuple[int, str]:
    return (0, str(s.start))


def _empty(args: list[SeqBase]) -> bool:
    start = args[0].start
    stop = args[0].stop
    for a in args[1:]:
        start, stop = _max(start, a.start), _min(stop, a.stop)
    return _empty_range(start, stop)


# PORTED FROM SYMPY: sympy/series/sequences.py:SeqAdd.__new__
def seq_add(*sequences: SeqBase) -> SeqBase:
    """The termwise sum of the sequences on the intersection of their
    ranges: two formulas give one formula (SymPy's ``SeqAdd``).

    >>> from sympy_extras.core import Symbol, oo
    >>> from sympy_extras.series.sequences import SeqFormula, SeqPer, seq_add
    >>> n = Symbol('n')
    >>> seq_add(SeqFormula(n**2, (n, 0, oo)), SeqFormula(n**3, (n, 0, oo)))
    SeqFormula(n**3 + n**2, (n, 0, oo))
    >>> seq_add(SeqFormula(n**2, (n, 0, 5)), SeqFormula(n**2, (n, 6, 10)))
    EmptySequence
    """
    args = [a for a in _flatten(sequences, SeqAdd) if not isinstance(a, EmptySequence)]
    if not args or _empty(args):
        return EmptySequence()
    reduced = _reduce(args, False)
    if len(reduced) == 1:
        return reduced[0]
    return SeqAdd(*sorted(reduced, key=_start_key))


# PORTED FROM SYMPY: sympy/series/sequences.py:SeqMul.__new__
def seq_mul(*sequences: SeqBase) -> SeqBase:
    """The termwise product of the sequences on the intersection of their
    ranges: two formulas give one formula (SymPy's ``SeqMul``).

    >>> from sympy_extras.core import Symbol, oo
    >>> from sympy_extras.series.sequences import SeqFormula, SeqPer, seq_mul
    >>> n = Symbol('n')
    >>> seq_mul(SeqFormula(n**2, (n, 0, oo)), SeqFormula(n**3, (n, 0, oo)))
    SeqFormula(n**5, (n, 0, oo))
    >>> seq_mul(SeqFormula(n**2, (n, 0, oo)), SeqPer((1, 2), (n, 0, oo)))[:4]
    [0, 2, 4, 18]
    """
    args = _flatten(sequences, SeqMul)
    if not args or any(isinstance(a, EmptySequence) for a in args) or _empty(args):
        return EmptySequence()
    reduced = _reduce(args, True)
    if len(reduced) == 1:
        return reduced[0]
    return SeqMul(*sorted(reduced, key=_start_key))


# PORTED FROM SYMPY: sympy/series/sequences.py:sequence
def sequence(seq: Union[ExprLike, Sequence[ExprLike], Tuple], limits: Optional[SeqLimits] = None) -> SeqBase:
    """The sequence of a formula (:class:`SeqFormula`) or, for a tuple,
    the periodic sequence (:class:`SeqPer`); :class:`EmptySequence` for an
    empty range.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.series.sequences import sequence
    >>> n = Symbol('n')
    >>> sequence(n**2, (n, 0, 5)), sequence((1, 2, 3), (n, 0, 5)), sequence(n, (n, 3, 1))
    (SeqFormula(n**2, (n, 0, 5)), SeqPer((1, 2, 3), (n, 0, 5)), EmptySequence)
    """
    result: _SeqExpr
    if isinstance(seq, (Expr, int, float, Fraction)):
        result = SeqFormula(seq, limits)
    else:
        result = SeqPer(seq, limits)
    if _empty_range(result.start, result.stop):
        return EmptySequence()
    return result
