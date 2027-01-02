r"""Division of polynomials with parameters: the cases of the parameters.

:func:`~sympy_extras.polys.polytools.div`,
:func:`~sympy_extras.polys.polytools.reduced` and
:func:`~sympy_extras.polys.polytools.groebner` compute over the field of
rational functions in the parameters (the symbols of the coefficients), as
SymPy's do: their answer is the *generic* one, which holds for all values
of the parameters but those of a proper algebraic subset. ``div(x**2, a*x
+ 1, x)`` is ``(x/a - 1/a**2, a**(-2))``, undefined at ``a = 0``, where
the quotient is ``x**2``. The functions of this module give all the
answers, as a list of pairs ``(condition, answer)``, in the manner of
:func:`~sympy_extras.matrices.parametric.parametric_cases` and of
``solve(..., cases=True)``: the conditions are conjunctions of equations
and inequations in the parameters, the isolated values at which the
answer changes have a case of their own, ``Eq(a, 0)``, and the generic
case, whose condition is the inequations of all the others, comes last.
``div``, ``reduced`` and ``groebner`` give them with ``cases=True``.

>>> from sympy_extras.core import symbols
>>> from sympy_extras.polys.divisioncases import division_cases
>>> a, x = symbols('a x')
>>> division_cases(x**2, a*x + 1, x)
[(Eq(a, 0), (x**2, 0)), (Ne(a, 0), (x/a - 1/a**2, a**(-2)))]

The algorithm
=============

1. **The generic answer** is computed by the function of the operation.

2. **The candidates** come from a trace of the computation: it is run
   again over the field of rational functions in the parameters, with a
   zero test which records every nonzero value it meets, and every
   divisor. The division algorithm (:func:`reduced`), the recursive
   division (:func:`div`) and the Gröbner basis algorithms (F4,
   Buchberger) only use the operations of the field and these zero tests:
   at values of the parameters where none of the numerators recorded
   vanishes, nor those of the coefficients of the data, nor their
   denominators, every decision of the algorithm (a coefficient zero or
   not, hence the leading terms, the pivots, when the recursive division
   stops) is the same as on the data with the values substituted, so that
   its answer there is the generic answer substituted. The numerators are
   factored, and each irreducible factor gives points ``{p: v}``
   (:func:`~sympy_extras._special_values.special_points`: a parameter
   solved for, as ``a = b`` or ``a = 1/b``, or a real root of a
   polynomial in one parameter written with radicals). For
   :func:`reduced` and the division in one generator the numerators of
   the leading coefficients of the divisors are enough: where none of
   them vanishes, a coefficient of the dividend which vanishes only makes
   a step which does nothing (a zero term divided or moved to the
   remainder).

3. **At each point** the operation is applied to the data with the point
   substituted, and its own cases are found in turn for the parameters
   left. The point is kept when the generic answer, substituted, is
   undefined there or is not the answer there (for the Gröbner bases: not
   the same leading monomials, or elements which are not proportional).

4. **The generic case** has the condition ``Ne(p, v)`` for each point
   kept, and ``Ne(f, 0)`` for each factor ``f`` whose zeros are no finite
   set of such points (``a**2 - b**3``, ``a**2 + b**2 - 1``): on those the
   answer may change, and no case describes them.

The parameters are real, as everywhere in the package: a factor without
real zeros, ``a**2 + 1``, gives no case. A point at which the data are
undefined (a coefficient ``1/a`` at ``a = 0``) gives no case, nor one at
which a divisor is the zero polynomial (``div(x, a*x, x)`` at ``a = 0``):
the problem is not defined there, and the generic condition excludes it.
At most 24 points are looked at for one computation; the others only
have their inequation in the generic condition. The
coefficients must be rational functions of the parameters with rational
coefficients (``NotImplementedError`` otherwise: ``pi``, ``sin(b)`` or an
algebraic number among the coefficients); a point where the data take
algebraic values (``a = sqrt(2)``) and other parameters are left keeps
its inequation in the generic condition, with no case.

References
==========

.. [1] V. Weispfenning, Comprehensive Gröbner bases, Journal of Symbolic
       Computation 14 (1992) 1-29 (the specialisation of a computation
       over the field of rational functions).
.. [2] D. Cox, J. Little, D. O'Shea, *Ideals, Varieties, and Algorithms*,
       4th ed., Springer, 2015, Section 6.3 (Gröbner bases and
       specialisation).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Final, Generic, Optional, Sequence, TypeVar

from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import expand
from sympy_extras.core.logic import Boolean, and_, or_, true
from sympy_extras.core.numbers import Integer
from sympy_extras.core.power import pow
from sympy_extras.core.relational import eq, ne
from sympy_extras.core.symbol import Symbol

from .domains.domain import Domain, U
from .domains.sparsefractionfield import SparseFracElement, SparseFractionField
from .domains.sparsepolynomialring import RationalPolynomialRing
from .orderings import MonomialOrder, as_order
from .polytools import (GroebnerBasis, OrderLike, Poly, PolyLike, _internal_names, _parallel_polys,
                        _rational_function_image, _recursive_division, div, groebner, reduced)
from .rings import Monomial, PolyElement, PolyRing

__all__ = ['division_cases', 'reduction_cases', 'groebner_cases']

R = TypeVar('R')

#: the values of some parameters, ``{a: 1}``, ``{a: b}``
_Point = dict[Symbol, Expr]

#: the largest number of candidate points looked at for one computation
_MAX_POINTS: Final[int] = 24

#: an element of the field of rational functions in the parameters
_Fraction = SparseFracElement[Fraction]


class _RecordingField(Domain[_Fraction]):
    """The field of rational functions of ``field``, whose zero test
    records the numerator of every nonzero value it is asked about, and of
    every divisor: the trace of a computation."""

    is_field = True

    def __init__(self, field: SparseFractionField[Fraction]) -> None:
        self._field: Final[SparseFractionField[Fraction]] = field
        self.name = 'trace of %s' % field.name
        #: the numerators met, in order (a dictionary as an ordered set)
        self.recorded: Final[dict[PolyElement[Fraction], None]] = {}

    def note(self, a: _Fraction) -> None:
        """Record the numerator of the nonzero ``a`` (not a number)."""
        if not a.numer.is_ground:
            self.recorded[a.numer] = None

    @property
    def zero(self) -> _Fraction:
        return self._field.zero

    @property
    def one(self) -> _Fraction:
        return self._field.one

    def is_zero(self, a: _Fraction) -> bool:
        if self._field.is_zero(a):
            return True
        self.note(a)
        return False

    def is_one(self, a: _Fraction) -> bool:
        return self._field.is_one(a)

    def is_unit(self, a: _Fraction) -> bool:
        return not self.is_zero(a)

    def add(self, a: _Fraction, b: _Fraction) -> _Fraction:
        return self._field.add(a, b)

    def sub(self, a: _Fraction, b: _Fraction) -> _Fraction:
        return self._field.sub(a, b)

    def neg(self, a: _Fraction) -> _Fraction:
        return self._field.neg(a)

    def mul(self, a: _Fraction, b: _Fraction) -> _Fraction:
        return self._field.mul(a, b)

    def pow(self, a: _Fraction, n: int) -> _Fraction:
        if n < 0:
            self.note(a)
        return self._field.pow(a, n)

    def exquo(self, a: _Fraction, b: _Fraction) -> _Fraction:
        self.note(b)
        return self._field.exquo(a, b)

    def quo(self, a: _Fraction, b: _Fraction) -> _Fraction:
        self.note(b)
        return self._field.quo(a, b)

    def rem(self, a: _Fraction, b: _Fraction) -> _Fraction:
        return self._field.rem(a, b)

    def invert(self, a: _Fraction) -> _Fraction:
        self.note(a)
        return self._field.invert(a)

    def gcd(self, a: _Fraction, b: _Fraction) -> _Fraction:
        return self._field.gcd(a, b)

    def lcm(self, a: _Fraction, b: _Fraction) -> _Fraction:
        return self._field.lcm(a, b)

    def canonical_unit(self, a: _Fraction) -> _Fraction:
        return self._field.canonical_unit(a)

    def from_int(self, n: int) -> _Fraction:
        return self._field.from_int(n)

    def convert(self, a: U, K: Domain[U]) -> _Fraction:
        return self._field.convert(a, K)

    def to_expr(self, a: _Fraction) -> Expr:
        return self._field.to_expr(a)

    def from_expr(self, e: Expr) -> _Fraction:
        return self._field.from_expr(e)

    def to_str(self, a: _Fraction) -> str:
        return self._field.to_str(a)

    def size(self, a: _Fraction) -> int:
        return self._field.size(a)


class _Operation(Generic[R]):
    """An operation on polynomials with parameters: ``compute`` (the
    generic answer of the data), ``trace`` (the polynomials in the
    parameters at whose zeros the answer may change), ``substitute`` (the
    answer at a point, ``None`` when undefined there) and ``holds``
    (whether the generic answer, substituted, is the answer computed at
    the point)."""

    def __init__(self, compute: Callable[[Sequence[Expr]], R], trace: Callable[[Sequence[Expr]], list[Expr]],
                 substitute: Callable[[R, _Point], Optional[R]], holds: Callable[[R, R], bool]) -> None:
        self.compute: Final[Callable[[Sequence[Expr]], R]] = compute
        self.trace: Final[Callable[[Sequence[Expr]], list[Expr]]] = trace
        self.substitute: Final[Callable[[R, _Point], Optional[R]]] = substitute
        self.holds: Final[Callable[[R, R], bool]] = holds


# ---------------------------------------------------------------------------
# the trace

def _checked_polys(data: Sequence[Expr], gens: tuple[Expr, ...]) -> list[Poly]:
    """The data as polynomials over one domain, which must be one of
    rational functions in symbols (``NotImplementedError`` otherwise)."""
    polys = _parallel_polys(list(data), gens, None, 'cases')
    template = polys[0]
    if template.is_ex or template.is_algebraic:
        raise NotImplementedError('the cases of coefficients which are not rational in the parameters: %s'
                                  % (template,))
    if not all(isinstance(p, Symbol) for p in template._domain.params):
        raise NotImplementedError('the cases of coefficients which are not rational in symbols: %s' % (template,))
    return polys


def _traced(data: Sequence[Expr], gens: tuple[Expr, ...], order: MonomialOrder,
            run: Callable[[list[PolyElement[_Fraction]], PolyRing[_Fraction], _RecordingField], None]) -> list[Expr]:
    """The numerators recorded by ``run`` on the data over the recording
    field, with those of the coefficients of the data, as expressions in
    the parameters."""
    polys = _checked_polys(data, gens)
    template = polys[0]
    params = template._domain.params
    if not params:
        return []
    R = RationalPolynomialRing(_internal_names(0, len(params)))
    field = _RecordingField(SparseFractionField(R))
    image = _rational_function_image(template, order, field)
    elements = [image.image(p) for p in polys]
    for e in elements:
        for c in e.terms.values():
            field.note(c)
    run(elements, image.ring, field)
    return [template._coefficient_expr(dict(numer.terms)) for numer in field.recorded]


def _division_run(elements: list[PolyElement[_Fraction]], ring: PolyRing[_Fraction], field: _RecordingField) -> None:
    if elements[1].terms:
        _recursive_division(dict(elements[0].terms), dict(elements[1].terms), field)


def _leading_coefficients(polys: Sequence[Poly], order: MonomialOrder) -> list[Expr]:
    """The numerators of the leading coefficients of the polynomials in
    ``order``, as expressions in the parameters: the division algorithm
    (and the division in one variable) takes the same steps at the values
    of the parameters where none of them vanishes. A coefficient of what
    is left which vanishes there only makes a step which does nothing (it
    divides or moves a zero term), so that the answer is the generic one
    substituted."""
    found: list[Expr] = []
    for p in polys:
        terms = p.terms()
        if terms:
            lead = max(terms, key=lambda t: order.key(t[0]))[1]
            found.append(lead.as_numer_denom()[0])
    return found


def _groebner_run(elements: list[PolyElement[_Fraction]], ring: PolyRing[_Fraction], field: _RecordingField) -> None:
    from .modulargroebner import direct_groebner
    direct_groebner([e for e in elements if e.terms], ring)


# ---------------------------------------------------------------------------
# substitution and comparison

def _at(e: Expr, point: _Point) -> Optional[Expr]:
    """``e`` at the point, ``None`` when it is undefined there."""
    from sympy_extras._special_values import replaced_at_point, undefined_at
    if undefined_at(e, point):
        return None
    return expand(replaced_at_point(e, point))


def _all_at(exprs: Sequence[Expr], point: _Point) -> Optional[list[Expr]]:
    found: list[Expr] = []
    for e in exprs:
        v = _at(e, point)
        if v is None:
            return None
        found.append(v)
    return found


def _same(a: Expr, b: Expr) -> bool:
    """Whether ``a`` and ``b`` are proved equal."""
    if a == b:
        return True
    d = expand(a - b)
    if d == Integer(0):
        return True
    from .polytools import cancel
    try:
        if cancel(d) == Integer(0):
            return True
    except (ValueError, ZeroDivisionError, NotImplementedError):
        pass
    from sympy_extras.simplify.structure import is_zero
    return is_zero(d) is True


def _same_all(a: Sequence[Expr], b: Sequence[Expr]) -> bool:
    return len(a) == len(b) and all(_same(u, v) for u, v in zip(a, b))


# ---------------------------------------------------------------------------
# the points

def _factor_points(parts: Sequence[Expr], parameters: list[Symbol]) -> tuple[list[_Point], list[Expr]]:
    """The points of the irreducible factors of the ``parts``, and the
    factors whose zeros are not such points."""
    from sympy_extras._special_values import algebraic_value, special_points
    from .polyerrors import BasePolynomialError
    from .polytools import degree, factor_list
    wanted = set(parameters)
    points: list[_Point] = []
    unresolved: list[Expr] = []
    seen: set[Expr] = set()
    for part in dict.fromkeys(parts):
        if not part.free_symbols & wanted:
            continue
        try:
            factors = [f for f, _ in factor_list(part)[1]]
        except (BasePolynomialError, NotImplementedError):
            factors = [part]
        for g in factors:
            symbols = [s for s in parameters if s in g.free_symbols]
            if not symbols or g in seen:
                continue
            seen.add(g)
            # (real points only, as for the matrices with parameters, whatever settings.complex_special_values)
            found = special_points(pow(g, Integer(-1)), symbols, complex_points=False)
            kept = [point for point in found if not any(algebraic_value(v) for v in point.values())]
            for point in kept:
                if point not in points:
                    points.append(point)
            if len(kept) < len(found) or (not kept and (len(symbols) > 1 or degree(g, symbols[0]) > 4)):
                unresolved.append(g)
    return points, unresolved


def _point_inequation(point: _Point) -> Boolean:
    return or_(*[ne(p, v) for p, v in sorted(point.items(), key=lambda item: item[0].name)])


def _point_equation(point: _Point) -> Boolean:
    return and_(*[eq(p, v) for p, v in sorted(point.items(), key=lambda item: item[0].name)])


def _parameters(data: Sequence[Expr], gens: tuple[Expr, ...]) -> list[Symbol]:
    taken: set[Basic] = set()
    for g in gens:
        taken |= g.free_symbols
    found: set[Symbol] = set()
    for e in data:
        found |= {s for s in e.free_symbols if isinstance(s, Symbol) and s not in taken}
    return sorted(found, key=lambda s: s.name)


def _holds_at(operation: _Operation[R], generic: R, point: _Point, computed: R) -> bool:
    try:
        generic_at = operation.substitute(generic, point)
        return generic_at is not None and operation.holds(generic_at, computed)
    except (ZeroDivisionError, NotImplementedError, ValueError):
        return False


def _cases(operation: _Operation[R], data: Sequence[Expr], gens: tuple[Expr, ...]) -> list[tuple[Boolean, R]]:
    generic = operation.compute(data)
    parameters = _parameters(data, gens)
    if not parameters:
        return [(true, generic)]
    points, unresolved = _factor_points(operation.trace(data), parameters)
    points.sort(key=lambda point: str(sorted(point.items(), key=str)))
    cases: list[tuple[Boolean, R]] = []
    inequations: list[Boolean] = []
    for point in points[:_MAX_POINTS]:
        at = _all_at(data, point)
        if at is None:
            # the data themselves are undefined there
            continue
        try:
            inner = _cases(operation, at, gens)
        except (NotImplementedError, ZeroDivisionError):
            # no case: a division by the zero polynomial (the problem is
            # not defined there), or one not computed
            inequations.append(_point_inequation(point))
            continue
        if len(inner) == 1 and inner[0][0] == true and _holds_at(operation, generic, point, inner[0][1]):
            continue
        inequations.append(_point_inequation(point))
        condition = _point_equation(point)
        for c, answer in inner:
            joined = and_(condition, c)
            if all(joined != known for known, _ in cases):
                cases.append((joined, answer))
    for point in points[_MAX_POINTS:]:
        inequations.append(_point_inequation(point))
    cases.append((and_(*inequations, *[ne(f, 0) for f in unresolved]), generic))
    return cases


# ---------------------------------------------------------------------------
# the operations

_Division = tuple[Expr, Expr]
_Reduction = tuple[list[Expr], Expr]


def _generators(given: Sequence[PolyLike], data: Sequence[Expr], gens: Sequence[ExprLike]) -> tuple[Expr, ...]:
    """The generators given, those of the first ``Poly`` among the data
    given, or those of all the data together (then nothing is a
    parameter)."""
    if gens:
        return tuple(to_expr(g) for g in gens)
    for f in given:
        if isinstance(f, Poly):
            return f.gens
    polys = _parallel_polys(list(data), (), None, 'cases')
    return polys[0].gens


def _plain(f: PolyLike) -> Expr:
    return f.as_expr() if isinstance(f, Poly) else to_expr(f)


def division_cases(f: PolyLike, g: PolyLike, *gens: ExprLike) -> list[tuple[Boolean, _Division]]:
    """The quotient and the remainder of :func:`~sympy_extras.polys.polytools.div`
    for all the values of the parameters: pairs ``(condition, (q, r))``,
    the generic answer last (see the module documentation). The generators
    are those given, those of ``f`` or ``g`` when it is a ``Poly``, or all
    the symbols of ``f`` and ``g`` (then nothing is a parameter). In one generator the quotient and the remainder are those
    of the division of the polynomials with the values substituted; in
    several, those of SymPy's recursive division, which stops at the first
    leading coefficient which is not divisible (that changes at the values
    where a coefficient vanishes too).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.polys.divisioncases import division_cases
    >>> a, b, x, y = symbols('a b x y')
    >>> division_cases(x**3 + b*x, a*x**2 + x, x)
    [(Eq(a, 0), (b + x**2, 0)), (Ne(a, 0), (x/a - 1/a**2, x*(a**2*b + 1)/a**2))]
    >>> division_cases(x*y + b*x, x*y + 1, x, y)
    [(Eq(b, 0), (1, -1)), (Ne(b, 0), (0, b*x + x*y))]
    """
    data = [_plain(f), _plain(g)]
    generators = _generators([f, g], data, gens)

    def compute(values: Sequence[Expr]) -> _Division:
        return div(values[0], values[1], *generators)

    def trace(values: Sequence[Expr]) -> list[Expr]:
        if len(generators) == 1:
            return _leading_coefficients(_checked_polys(values[1:], generators), as_order('lex'))
        return _traced(values, generators, as_order('lex'), _division_run)

    def substitute(answer: _Division, point: _Point) -> Optional[_Division]:
        found = _all_at([answer[0], answer[1]], point)
        return None if found is None else (found[0], found[1])

    def holds(generic: _Division, computed: _Division) -> bool:
        return _same(generic[0], computed[0]) and _same(generic[1], computed[1])

    return _cases(_Operation(compute, trace, substitute, holds), data, generators)


def reduction_cases(f: PolyLike, G: Sequence[PolyLike], *gens: ExprLike, order: OrderLike = 'lex'
                    ) -> list[tuple[Boolean, _Reduction]]:
    """The reduction of :func:`~sympy_extras.polys.polytools.reduced` for
    all the values of the parameters: pairs ``(condition, (Q, r))``, the
    generic answer last (see the module documentation). The generic
    answer holds where no leading coefficient of ``G`` in the order
    vanishes: there the division algorithm takes the same steps.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.polys.divisioncases import reduction_cases
    >>> a, x, y = symbols('a x y')
    >>> for case in reduction_cases(x**2*y, [a*x + y, y**2 - 1], x, y):
    ...     print(case)
    (Eq(a, 0), ([x**2, 0], 0))
    (Ne(a, 0), ([x*y/a - y**2/a**2, y/a**2], y/a**2))
    """
    data = [_plain(f)] + [_plain(g) for g in G]
    generators = _generators([f] + list(G), data, gens)
    monomial_order = as_order(order)

    def compute(values: Sequence[Expr]) -> _Reduction:
        return reduced(values[0], list(values[1:]), *generators, order=monomial_order)

    def trace(values: Sequence[Expr]) -> list[Expr]:
        return _leading_coefficients(_checked_polys(values[1:], generators), monomial_order)

    def substitute(answer: _Reduction, point: _Point) -> Optional[_Reduction]:
        found = _all_at(answer[0] + [answer[1]], point)
        return None if found is None else (found[:-1], found[-1])

    def holds(generic: _Reduction, computed: _Reduction) -> bool:
        return _same_all(generic[0], computed[0]) and _same(generic[1], computed[1])

    return _cases(_Operation(compute, trace, substitute, holds), data, generators)


def _leading_term(e: Expr, gens: tuple[Expr, ...], order: MonomialOrder) -> Optional[tuple[Monomial, Expr]]:
    """The leading monomial and coefficient of ``e`` in ``order``, ``None``
    for zero."""
    terms = Poly(e, *gens).terms()
    if not terms:
        return None
    return max(terms, key=lambda t: order.key(t[0]))


def _same_basis(generic: Sequence[Expr], computed: Sequence[Expr], gens: tuple[Expr, ...],
                order: MonomialOrder) -> bool:
    """Whether two reduced Gröbner bases are the same up to the scalars:
    the same leading monomials, the elements proportional."""
    if len(generic) != len(computed):
        return False
    for g, h in zip(generic, computed):
        lg, lh = _leading_term(g, gens, order), _leading_term(h, gens, order)
        if lg is None or lh is None or lg[0] != lh[0]:
            return False
        if not _same(g*lh[1], h*lg[1]):
            return False
    return True


def groebner_cases(F: Sequence[PolyLike], *gens: ExprLike, order: OrderLike = 'lex'
                   ) -> list[tuple[Boolean, GroebnerBasis]]:
    """The reduced Gröbner basis of :func:`~sympy_extras.polys.polytools.groebner`
    for all the values of the parameters: pairs ``(condition, basis)``, the
    generic basis last (see the module documentation), each basis that of
    the polynomials with the values of its condition substituted (over the
    domain of their coefficients there). This is a comprehensive Gröbner
    system whose every branch holds the reduced basis: the generic basis
    holds outside the zeros of the pivots of the computation and of the
    coefficients of the data, and each of their factors is looked at.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.polys.divisioncases import groebner_cases
    >>> a, x, y = symbols('a x y')
    >>> for case in groebner_cases([a*x - 1, x*y - a], x, y):
    ...     print(case)
    (Eq(a, 0), GroebnerBasis([1], x, y, domain='ZZ', order='lex'))
    (Ne(a, 0), GroebnerBasis([a*x - 1, -a**2 + y], x, y, domain='ZZ[a]', order='lex'))
    """
    data = [_plain(f) for f in F]
    if not data:
        return [(true, groebner([], *gens, order=order))]
    generators = _generators(F, data, gens)
    monomial_order = as_order(order)

    def compute(values: Sequence[Expr]) -> GroebnerBasis:
        return groebner(list(values), *generators, order=monomial_order)

    def trace(values: Sequence[Expr]) -> list[Expr]:
        return _traced(values, generators, monomial_order, _groebner_run)

    def substitute(answer: GroebnerBasis, point: _Point) -> Optional[GroebnerBasis]:
        found = _all_at(answer.exprs, point)
        if found is None or any(e == Integer(0) for e in found):
            return None
        polys = [Poly(e, *generators) for e in found]
        return GroebnerBasis(polys, generators, polys[0]._domain if polys else answer._domain, monomial_order)

    def holds(generic: GroebnerBasis, computed: GroebnerBasis) -> bool:
        return _same_basis(generic.exprs, computed.exprs, generators, monomial_order)

    return _cases(_Operation(compute, trace, substitute, holds), data, generators)
