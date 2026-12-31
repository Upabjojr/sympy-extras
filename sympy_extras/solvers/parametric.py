"""Polynomial systems with parameters: the cases of the parameters.

``a*x = b`` has the solution ``b/a`` for ``a != 0``, every ``x`` for
``a = b = 0`` and none otherwise. SymPy's solvers (and Mathematica's
``Solve``) give the first case, the generic one; Mathematica's ``Reduce``
gives them all. They are computed here as a *comprehensive triangular
decomposition* [CTD]_: a partition of the space of the parameters into
cells, and for each cell regular chains in the unknowns which *specialise
well* at every point `u` of the cell, so that the solutions of the system
at `u` are the union of the zeros of the specialised chains.

**The cells.** A cell is a constructible set ``{u : E(u) = 0, N(u) != 0}``
of the parameters. The zeros of the system over it are given by a
triangular decomposition in the sense of Lazard
(:func:`~sympy_extras.polys.regularchains.triangularize`) of the system
with the equations ``E`` and the inequations ``N``, the unknowns greater
than the parameters: they are the union of the quasi-components
`W(T) = V(T) \\setminus V(h_T)` of its chains `T` [ChenMorenoMaza]_. For a
chain `T`, the polynomials whose main variable is a parameter (`T_U`) say
where it lies, the others (`T_X`) give the unknowns. The *special*
polynomials of the cell are those of the parameters at whose zeros the
description changes:

* a polynomial of `T_U` which does not vanish on the whole cell (the chain
  lies over a smaller set), and the factors of the initials of `T_U`;
* the factors of the *border polynomials* of `T` (the chains whose `T_U`
  vanishes on the cell): for every initial of `T_X`, and every inequation
  of the system in the unknowns, its iterated resultant with the
  polynomials of `T_X` below it. Where the borders do not vanish, the
  initials do not vanish at any zero of the polynomials below, so that
  every zero of the lower polynomials extends and the formulas of the
  unknowns divide by no zero; the inequations do not vanish at any
  solution;
* the polynomials at which the radical formulas of a cubic or a quartic
  change (below).

The *generic part* of the cell, where no special polynomial vanishes, is a
case: its solutions are the union of the zeros of the chains `T_X` of the
chains whose `T_U` vanishes on the cell. The rest of the cell is cut into
the disjoint cells ``E = 0, g_i = 0, g_1 ... g_{i-1} != 0, N != 0`` (as
Kapur, Sun and Wang cut the parameters of a comprehensive Gröbner system
[KapurSunWang]_), which are decomposed again. A special polynomial does
not vanish on the whole of its cell, so that the closure of the cells
decreases and the recursion ends.

**The cases.** The cells are disjoint and cover the parameters, those
where the system has no solution included. The cells whose solutions are
the same formula are joined: a cell joins a more general one when the
formula of the latter, at the values of the parameters which the
equations of the cell solve, has no denominator which vanishes on the
cell and gives the same points (``a*x = b``: ``b/a`` at ``b = 0, a != 0``
is the solution ``0`` of that cell). The condition of a joined case is a
conjunction when one is found which holds on its cells and on none of the
others (the inequations of its cells are dropped one after the other
while this holds), a disjunction of the conditions of its cells otherwise.
Every value of the parameters is then in at most one case, and in none
where the system has no solution. The only exception: a cell whose
solutions are several families of the unknowns, one of which has an
inequation in the unknowns or is not solved, gives one case for each, with
the same condition on the parameters.

**The solutions** of a case are written one unknown after the other, the
smallest first: a polynomial of degree one in its main variable by a
division (its initial does not vanish in the case), one of degree two by
the quadratic formula, which holds over the complex numbers whatever the
values of the parameters. A cubic or a quartic in an unknown whose
coefficients are polynomials in the parameters (``radicals=True``, the
default) is solved by the formulas of Cardano and Ferrari, which hold for
every branch of the roots:

* the cubic `c_3 x^3 + c_2 x^2 + c_1 x + c_0` becomes `w^3 + P w + Q` by
  `x = w - c_2/(3 c_3)`, with the roots `\\omega^k C - P/(3 \\omega^k C)`,
  `C^3 = -Q/2 + \\sqrt{Q^2/4 + P^3/27}`, when `P \\ne 0`, that is
  `3 c_3 c_1 - c_2^2 \\ne 0` (then `C \\ne 0` for either square root:
  the product of the two values of `C^3` is `-P^3/27`), and the roots
  `\\omega^k \\sqrt[3]{-Q}` when `P = 0`;
* the quartic becomes `w^4 + P w^2 + Q w + R`; for `Q = 0` (`c_3^3 - 4 c_4
  c_3 c_2 + 8 c_4^2 c_1 = 0`) it is a quadratic in `w^2`; otherwise a root
  `m` of the resolvent cubic `m^3 + P m^2 + (P^2/4 - R) m - Q^2/8`, which
  is not zero since `Q \\ne 0`, factors it into
  `w^2 \\mp s w + P/2 + m \\pm Q/(2 s)`, `s = \\sqrt{2 m}`; the resolvent
  is solved by the cubic formula, whose own condition is `c_2^2 - 3 c_3
  c_1 + 12 c_4 c_0 \\ne 0`.

Each condition is a special polynomial of the cell, so that every case
has one formula. With ``radicals=False``, and for an unknown of higher
degree or whose polynomial involves the other unknowns, a case whose
parameters are all fixed rational numbers gets the exact roots of its
system (radicals, :class:`~sympy_extras.polys.cad.indexedroot.IndexedRoot`
for the real roots, the native ``CRootOf`` for the others); the other cases
are left as the equations of their chains (``solutions`` is ``None``).
Over the complex numbers there is no root object with parameters: the
complex roots of a polynomial cannot be numbered continuously in its
coefficients (going round a branch point permutes them), and
``IndexedRoot`` numbers real roots only.

An unknown which is not the main variable of a polynomial of its chain is
free in the case and stands for itself in the solutions, as in SymPy's
``nonlinsolve``: the solutions are then a parametrisation of a family of
positive dimension, with the inequations in the unknowns (the initials
whose resultants with the polynomials below depend on the free unknowns,
and those of the system) in the condition of the case.

When the decomposition needs more than ``_BUDGET`` cells, the cases are
read from one triangular decomposition, as before the comprehensive
decomposition: they cover the solutions, but may overlap.

The module works on objects of the core and imports no SymPy
(:mod:`sympy_extras.solvers.parametric_sympy` is its face on SymPy
objects).

References
==========

.. [CTD] C. Chen, O. Golubitsky, F. Lemaire, M. Moreno Maza, W. Pan,
   *Comprehensive triangular decomposition*, CASC 2007, LNCS 4770,
   73-101 (the cells, the chains which specialise well, the border
   polynomials).
.. [ChenMorenoMaza] C. Chen, M. Moreno Maza, *Algorithms for computing
   triangular decomposition of polynomial systems*, J. Symbolic Comput. 47
   (2012).
.. [KapurSunWang] D. Kapur, Y. Sun, D. Wang, *A new algorithm for
   computing comprehensive Gröbner systems*, ISSAC 2010 (the disjoint
   cutting of the parameters).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Final, Iterable, Optional, Sequence

from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.containers import Tuple
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.logic import Boolean, and_, or_
from sympy_extras.core.numbers import I, Integer, NaN, Rational, ComplexInfinity
from sympy_extras.core.power import Pow, pow, sqrt
from sympy_extras.core.relational import eq, ne
from sympy_extras.core.symbol import Symbol
from sympy_extras.polys.domains.rationalfield import QQ
from sympy_extras.polys.ideals import Ideal
from sympy_extras.polys.orderings import lex
from sympy_extras.polys.polyerrors import PolynomialError
from sympy_extras.polys.polytools import Poly, cancel, factor_list, gcd, resultant
from sympy_extras.polys.regularchains import RegularChain, triangularize
from sympy_extras.sets.sets import Set, point_set

__all__ = ['ParametricCase', 'parametric_cases']

#: values of the unknowns, from the smallest
Family = dict[Symbol, Expr]

#: the largest number of cells of a comprehensive decomposition
_BUDGET: Final = 400


class ParametricCase:
    """A case of a system with parameters.

    Attributes
    ==========

    condition : Boolean
        The equations and inequations of the case. They are in the
        parameters, but for the inequations in the unknowns of a family of
        solutions of positive dimension.
    equations : list of Expr
        The polynomials of the chain in the unknowns, which vanish: with
        the condition, they are the case (for a case of several chains,
        those of the first one).
    systems : list of list of Expr
        The polynomials of each chain of the case: its solutions are the
        zeros of one of them (``[equations]`` for a case of one chain).
    solutions : Set or None
        Their solutions, a finite set of tuples of the unknowns in terms of
        the parameters; an unknown which is free in the case stands for
        itself. ``None`` when an unknown is a root of a polynomial which is
        not solved (degree five or more, a cubic or quartic with
        ``radicals=False``, or whose coefficients involve other unknowns).
    """

    __slots__ = ('condition', 'solutions', 'equations', 'systems')

    def __init__(self, condition: Boolean, solutions: Optional[Set], equations: list[Expr],
                 systems: Optional[list[list[Expr]]] = None) -> None:
        self.condition: Final[Boolean] = condition
        self.solutions: Final[Optional[Set]] = solutions
        self.equations: Final[list[Expr]] = equations
        self.systems: Final[list[list[Expr]]] = systems if systems is not None else [equations]

    def __repr__(self) -> str:
        shown = str(self.solutions) if self.solutions is not None else str([eq(e, 0) for e in self.equations])
        return "ParametricCase(%s, %s)" % (self.condition, shown)

    def as_formula(self) -> Boolean:
        """The case as a formula in polynomials of the unknowns and the
        parameters."""
        return and_(self.condition, or_(*[and_(*[eq(e, 0) for e in system]) for system in self.systems]))


def parametric_cases(equations: Iterable[Expr], unknowns: Sequence[Symbol],
                     parameters: Optional[Sequence[Symbol]] = None,
                     inequations: Iterable[Expr] = (), radicals: bool = True) -> list[ParametricCase]:
    """The complex solutions of polynomial ``equations`` with rational
    coefficients in the ``unknowns``, for every value of the
    ``parameters`` (the other symbols of the system, by default; the
    symbols which are neither are parameters too, after the given ones):
    disjoint cases of the parameters, each with its solutions, none where
    the system has no solution. The ``inequations`` are polynomials which
    do not vanish. With ``radicals=False`` the cubics and quartics are not
    solved by radicals (see the module docstring).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.parametric import parametric_cases
    >>> a, b, c, p, q, x, y = symbols('a b c p q x y')
    >>> parametric_cases([a*x - b], [x])
    [ParametricCase(Ne(a, 0), {(b/a,)}), ParametricCase(Eq(a, 0) & Eq(b, 0), {(x,)})]
    >>> for case in parametric_cases([a*x**2 + b*x + c], [x]):
    ...     print(case)
    ParametricCase(Ne(a, 0), {(-b/(2*a) - sqrt(-4*a*c + b**2)/(2*a),), (-b/(2*a) + sqrt(-4*a*c + b**2)/(2*a),)})
    ParametricCase(Eq(a, 0) & Ne(b, 0), {(-c/b,)})
    ParametricCase(Eq(a, 0) & Eq(b, 0) & Eq(c, 0), {(x,)})

    The cases are disjoint: at ``a = 1`` the two equations are one.

    >>> for case in parametric_cases([a*x + y - 1, x + a*y - 1], [x, y]):
    ...     print(case)
    ParametricCase(Ne(a - 1, 0) & Ne(a + 1, 0), {(1/(a + 1), 1/(a + 1))})
    ParametricCase(Eq(a, 1), {(1 - y, y)})

    A cubic by Cardano's formula, where it holds:

    >>> for case in parametric_cases([x**3 + p*x + q], [x]):
    ...     print(case.condition, len(case.solutions.args))
    Ne(p, 0) 3
    Eq(p, 0) 3
    """
    given = list(equations)
    excluded = list(inequations)
    names = list(unknowns)
    found: set[Symbol] = set()
    for e in given + excluded:
        found |= e.free_symbols
    others = sorted(found - set(names), key=lambda s: s.name)
    if parameters is None:
        chosen = others
    else:
        chosen = [p for p in parameters if p not in names]
        chosen += [s for s in others if s not in chosen]
    decomposition = _Decomposition(given, excluded, names, chosen, radicals)
    try:
        decomposition.run()
    except _Exhausted:
        return _overlapping_cases(given, excluded, names, names + chosen)
    return decomposition.cases()


# ----------------------------------------------------------------------
# the parameters: cells, their consistency, the polynomials which vanish on them


class _Exhausted(Exception):
    """The decomposition needs more cells than its budget."""


class _Cell:
    """The parameters at which the ``equations`` vanish and the
    ``nonzero`` polynomials do not."""

    __slots__ = ('equations', 'nonzero')

    def __init__(self, equations: list[Expr], nonzero: list[Expr]) -> None:
        self.equations: Final[list[Expr]] = equations
        self.nonzero: Final[list[Expr]] = nonzero

    def __repr__(self) -> str:
        return "_Cell(%s, %s)" % (self.equations, self.nonzero)


def _primitive(e: Expr) -> Expr:
    """``e`` without its constant factor (the irreducible factors of a
    polynomial, with their multiplicities); ``1`` for a constant."""
    if not e.free_symbols:
        return Integer(1)
    result: Expr = Integer(1)
    for f, k in factor_list(e)[1]:
        result = result * pow(f, k)
    return result


def _irreducible(e: Expr) -> list[Expr]:
    """The irreducible factors of a polynomial which is not zero."""
    return [f for f, _ in factor_list(e)[1] if f.free_symbols]


class _Shape:
    """The equations of a cell in a solved form: the parameters which
    their reduced lexicographic Gröbner basis gives as polynomials in the
    others (an element of degree one in its greatest parameter with a
    constant coefficient: no other element contains that parameter), and
    the other elements of the basis, in the parameters which are not
    solved; ``empty`` when the equations have no common zero."""

    __slots__ = ('values', 'rest', 'empty')

    def __init__(self, values: dict[Symbol, Expr], rest: list[Expr], empty: bool) -> None:
        self.values: Final[dict[Symbol, Expr]] = values
        self.rest: Final[list[Expr]] = rest
        self.empty: Final[bool] = empty


class _Space:
    """The polynomials of the parameters over a cell: consistency, the
    polynomials which vanish on the whole cell or nowhere on it, the
    normal forms modulo its equations, the parameters its equations
    solve.

    The equations are put in solved form first (:class:`_Shape`): the
    parameters they solve are substituted, and with at most one equation
    left the questions are answered by factorisations (the zeros of an
    irreducible polynomial where a polynomial does not vanish are dense in
    its hypersurface unless it divides that polynomial); Gröbner bases
    (radical membership by Rabinowitsch's trick) answer the others."""

    def __init__(self, parameters: list[Symbol]) -> None:
        self.parameters: Final[list[Symbol]] = parameters
        self._ideals: dict[frozenset[Expr], Ideal[Fraction]] = {}
        self._shapes: dict[frozenset[Expr], _Shape] = {}
        self._factors: dict[Expr, list[Expr]] = {}
        self._consistent: dict[tuple[frozenset[Expr], frozenset[Expr]], bool] = {}

    def ideal(self, equations: list[Expr]) -> Ideal[Fraction]:
        key = frozenset(equations)
        found = self._ideals.get(key)
        if found is None:
            found = Ideal(equations, *self.parameters, domain=QQ)
            self._ideals[key] = found
        return found

    def factors(self, p: Expr) -> list[Expr]:
        """The irreducible factors of a polynomial which is not zero."""
        found = self._factors.get(p)
        if found is None:
            found = _irreducible(p) if p.free_symbols else []
            self._factors[p] = found
        return found

    def divides(self, f: Expr, polys: Sequence[Expr]) -> bool:
        """Whether the irreducible ``f`` divides one of the polynomials."""
        return any(g == f or g == -f for p in polys for g in self.factors(p))

    def shape(self, equations: list[Expr]) -> _Shape:
        equations = [e for e in equations if e != Integer(0)]
        key = frozenset(equations)
        found = self._shapes.get(key)
        if found is not None:
            return found
        if not equations:
            found = _Shape({}, [], False)
        elif any(not e.free_symbols for e in equations) or not self.parameters:
            found = _Shape({}, [], True)
        else:
            ideal = self.ideal(equations)
            basis = [ideal.to_expr(g) for g in ideal.groebner_basis(lex)]
            if len(basis) == 1 and not basis[0].free_symbols:
                found = _Shape({}, [], True)
            else:
                values: dict[Symbol, Expr] = {}
                rest: list[Expr] = []
                for g in reversed(basis):
                    head = next(v for v in self.parameters if v in g.free_symbols)
                    poly = Poly(g, head)
                    if poly.degree() == 1 and not poly.LC().free_symbols:
                        values[head] = expand(_substituted(-poly.TC() / poly.LC(), values))
                    else:
                        rest.append(_primitive(g))
                found = _Shape(values, rest, False)
        self._shapes[key] = found
        return found

    def consistent(self, cell: _Cell) -> bool:
        """Whether the cell is not empty."""
        key = (frozenset(cell.equations), frozenset(cell.nonzero))
        known = self._consistent.get(key)
        if known is None:
            known = self._is_consistent(cell)
            self._consistent[key] = known
        return known

    def _is_consistent(self, cell: _Cell) -> bool:
        if any(n == Integer(0) for n in cell.nonzero):
            return False
        shape = self.shape(cell.equations)
        if shape.empty:
            return False
        nonzero = [expand(_substituted(n, shape.values)) for n in cell.nonzero]
        if any(n == Integer(0) for n in nonzero):
            return False
        nonzero = [n for n in nonzero if n.free_symbols]
        if not shape.rest:
            return True
        if len(shape.rest) == 1:
            return any(not self.divides(f, nonzero) for f in self.factors(shape.rest[0]))
        product: Expr = Integer(1)
        for n in nonzero:
            product = product * n
        return not self.ideal(shape.rest).radical_contains(product)

    def vanishes_on(self, p: Expr, cell: _Cell) -> bool:
        """Whether ``p`` vanishes at every point of the (consistent) cell."""
        shape = self.shape(cell.equations)
        reduced = expand(_substituted(p, shape.values))
        if reduced == Integer(0):
            return True
        if not reduced.free_symbols or not shape.rest:
            return False
        nonzero = [n for n in (expand(_substituted(n, shape.values)) for n in cell.nonzero) if n.free_symbols]
        if len(shape.rest) == 1:
            return all(self.divides(f, [reduced]) for f in self.factors(shape.rest[0])
                       if not self.divides(f, nonzero))
        product = reduced
        for n in nonzero:
            product = product * n
        return self.ideal(shape.rest).radical_contains(product)

    def nowhere_zero(self, p: Expr, cell: _Cell) -> bool:
        """Whether ``p`` vanishes at no point of the cell."""
        shape = self.shape(cell.equations)
        reduced = expand(_substituted(p, shape.values))
        if not reduced.free_symbols:
            return reduced != Integer(0) or not self.consistent(cell)
        if not shape.rest:
            nonzero = [n for n in (expand(_substituted(n, shape.values)) for n in cell.nonzero) if n.free_symbols]
            return all(self.divides(f, nonzero) for f in self.factors(reduced))
        return not self.consistent(_Cell(cell.equations + [p], cell.nonzero))

    def disjoint(self, first: _Cell, second: _Cell) -> bool:
        """Whether two cells have no common point: at once when an
        equation of one vanishes nowhere on the other because its factors
        divide inequations of the other."""
        for one, other in ((first, second), (second, first)):
            for e in one.equations:
                if e.free_symbols and all(self.divides(f, other.nonzero) for f in self.factors(e)):
                    return True
        return not self.consistent(_Cell(first.equations + second.equations, first.nonzero + second.nonzero))

    def normal(self, cell: _Cell) -> _Cell:
        """The same cell with simpler equations: the elements of their basis
        without repeated factors and without the factors which divide an
        inequation of the cell (``b*f = 0`` with ``f != 0`` is ``b = 0``)."""
        if not cell.equations:
            return cell
        shape = self.shape(cell.equations)
        nonzero = [n for n in (expand(_substituted(n, shape.values)) for n in cell.nonzero) if n.free_symbols]
        equations: list[Expr] = []
        changed = False
        for g in self.basis(cell.equations):
            kept: Expr = Integer(1)
            for f in self.factors(g):
                if not self.divides(f, nonzero):
                    kept = kept * f
            if kept != g:
                changed = True
            equations.append(kept)
        if not changed:
            return _Cell(self.basis(cell.equations), cell.nonzero)
        return _Cell(self.basis(equations), cell.nonzero)

    def reduced(self, p: Expr, cell: _Cell) -> Expr:
        """The normal form of ``p`` modulo the equations of the cell."""
        equations = [e for e in cell.equations if e != Integer(0)]
        if not equations or not p.free_symbols:
            return p
        ideal = self.ideal(equations)
        return ideal.to_expr(ideal.normal_form(p))

    def basis(self, equations: list[Expr]) -> list[Expr]:
        """The reduced lexicographic Gröbner basis of the equations (the
        parameters in their order, the first one the greatest), primitive."""
        equations = [e for e in equations if e != Integer(0)]
        if not equations:
            return []
        ideal = self.ideal(equations)
        return [_primitive(ideal.to_expr(g)) for g in ideal.groebner_basis(lex)]

    def solved(self, cell: _Cell) -> dict[Symbol, Expr]:
        """The parameters which the equations of the cell give as rational
        functions of the others: an element of their basis of degree one in
        its greatest parameter whose coefficient vanishes nowhere on the
        cell. Each value is written in the parameters which are not
        solved."""
        values: dict[Symbol, Expr] = {}
        for g in reversed(self.basis(cell.equations)):
            head = next((s for s in self.parameters if s in g.free_symbols), None)
            if head is None:
                continue
            poly = Poly(g, head)
            if poly.degree() != 1:
                continue
            coefficient = poly.LC()
            if coefficient.free_symbols and not self.nowhere_zero(coefficient, cell):
                continue
            values[head] = cancel(_substituted(-poly.TC() / coefficient, values))
        return values


# ----------------------------------------------------------------------
# the solutions of a chain


class _Component:
    """The solutions of one chain in a cell: the polynomials of the
    unknowns, their solutions (``None`` when they are not solved) and the
    inequations in the unknowns which hold at the solutions."""

    __slots__ = ('polys', 'families', 'conditions')

    def __init__(self, polys: list[Expr], families: Optional[list[Family]], conditions: list[Expr]) -> None:
        self.polys: Final[list[Expr]] = polys
        self.families: Final[Optional[list[Family]]] = families
        self.conditions: Final[list[Expr]] = conditions


class _Leaf:
    """A cell of the partition and the solutions of the system over it."""

    __slots__ = ('cell', 'components')

    def __init__(self, cell: _Cell, components: list[_Component]) -> None:
        self.cell: Final[_Cell] = cell
        self.components: Final[list[_Component]] = components


def _substituted(e: Expr, values: dict[Symbol, Expr]) -> Expr:
    """``e`` with the values of some symbols, evaluated."""
    if not values:
        return e
    rule: dict[Basic, Basic] = {s: value for s, value in values.items()}
    result = e._xreplace_evaluated(rule)
    if not isinstance(result, Expr):
        raise TypeError("expected an expression, got %s" % (result,))
    return result


def _finite(e: Expr) -> bool:
    """Whether ``e`` is not ``zoo`` or ``nan`` and has no such part."""
    return not e.has(ComplexInfinity, NaN)


_HALF: Final = Rational(1, 2)
_THIRD: Final = Rational(1, 3)
#: the cube roots of unity
_OMEGAS: Final = (Integer(1), -_HALF + sqrt(Integer(3)) * I / 2, -_HALF - sqrt(Integer(3)) * I / 2)


def _cubic_roots(c3: Expr, c2: Expr, c1: Expr, c0: Expr, degenerate: bool) -> list[Expr]:
    """The roots of ``c3*x**3 + c2*x**2 + c1*x + c0`` by Cardano's formula
    (``degenerate``: where ``3*c3*c1 - c2**2`` vanishes)."""
    shift = cancel(-c2 / (3 * c3))
    P = cancel((3 * c3 * c1 - c2**2) / (3 * c3**2))
    Q = cancel((2 * c2**3 - 9 * c3 * c2 * c1 + 27 * c3**2 * c0) / (27 * c3**3))
    if degenerate:
        C = pow(-Q, _THIRD)
        return [shift + w * C for w in _OMEGAS]
    C = pow(-Q / 2 + sqrt(cancel(Q**2 / 4 + P**3 / 27)), _THIRD)
    # 1/omega is the conjugate root of unity
    inverses = (_OMEGAS[0], _OMEGAS[2], _OMEGAS[1])
    return [shift + w * C - v * P / (3 * C) for w, v in zip(_OMEGAS, inverses)]


def _quartic_roots(c4: Expr, c3: Expr, c2: Expr, c1: Expr, c0: Expr, biquadratic: bool,
                   degenerate: bool) -> list[Expr]:
    """The roots of the quartic by Ferrari's formula (``biquadratic``:
    where its depressed form has no term of degree one; ``degenerate``:
    where its resolvent cubic is a pure cube)."""
    shift = cancel(-c3 / (4 * c4))
    P = cancel((8 * c4 * c2 - 3 * c3**2) / (8 * c4**2))
    Q = cancel((c3**3 - 4 * c4 * c3 * c2 + 8 * c4**2 * c1) / (8 * c4**3))
    R = cancel((-3 * c3**4 + 256 * c4**3 * c0 - 64 * c4**2 * c3 * c1 + 16 * c4 * c3**2 * c2) / (256 * c4**4))
    if biquadratic:
        root = sqrt(cancel(P**2 - 4 * R))
        squares = [(-P + root) / 2, (-P - root) / 2]
        return [shift + sign * sqrt(z) for z in squares for sign in (Integer(1), Integer(-1))]
    # a root of the resolvent m**3 + P*m**2 + (P**2/4 - R)*m - Q**2/8
    m = _cubic_roots(Integer(1), P, cancel(P**2 / 4 - R), cancel(-Q**2 / 8), degenerate)[0]
    s = sqrt(2 * m)
    first = sqrt(-(m + P) / 2 - Q / (2 * s))
    second = sqrt(-(m + P) / 2 + Q / (2 * s))
    return [shift + s / 2 + first, shift + s / 2 - first, shift - s / 2 + second, shift - s / 2 - second]


class _Decomposition:
    """The comprehensive triangular decomposition of a system: the leaves
    of the cutting of the parameters, then the cases."""

    def __init__(self, equations: list[Expr], inequations: list[Expr], unknowns: list[Symbol],
                 parameters: list[Symbol], radicals: bool) -> None:
        self.unknowns: Final[list[Symbol]] = unknowns
        self.parameters: Final[list[Symbol]] = parameters
        self.symbols: Final[list[Symbol]] = unknowns + parameters
        self.equations: Final[list[Expr]] = equations
        self.inequations: Final[list[Expr]] = [h for h in inequations if h.free_symbols & set(unknowns)]
        self.in_parameters: Final[list[Expr]] = [h for h in inequations if not h.free_symbols & set(unknowns)]
        self.radicals: Final[bool] = radicals
        self.space: Final[_Space] = _Space(parameters)
        self.leaves: list[_Leaf] = []
        self.nodes: int = 0

    def run(self) -> None:
        self._node(_Cell([], list(self.in_parameters)))

    def _in_unknowns(self, e: Expr) -> bool:
        return any(s in e.free_symbols for s in self.unknowns)

    # ------------------------------------------------------------------
    # the cutting

    def _node(self, cell: _Cell) -> None:
        """Append the leaves of a cell: its generic part, then the cells
        where a special polynomial vanishes, decomposed again."""
        self.nodes += 1
        if self.nodes > _BUDGET:
            raise _Exhausted()
        if not self.space.consistent(cell):
            return
        cell = self.space.normal(cell)
        chains = triangularize(self.equations + cell.equations, *self.symbols,
                               inequations=self.inequations + cell.nonzero)
        specials: list[Expr] = []
        components: list[_Component] = []
        elsewhere: list[list[Expr]] = []
        for chain in chains:
            outside = self._outside(chain, cell)
            if outside:
                elsewhere.append(outside)
                continue
            component = self._component(chain, cell, specials)
            if component is not None:
                components.append(component)
        for outside in elsewhere:
            # the chain lies over the zeros of its polynomials in the parameters which do not vanish on
            # the whole cell: the generic part leaves out those of one of them (one which is special
            # already if there is one)
            if any(self.space.divides(f, specials) for p in outside for f in self.space.factors(p)):
                continue
            chosen = min(outside, key=lambda p: (_total_degree(p), len(self.space.factors(p))))
            for f in self.space.factors(chosen):
                if f not in specials and -f not in specials:
                    specials.append(f)
        generic = _Cell(cell.equations, cell.nonzero + specials)
        if self.space.consistent(generic):
            self.leaves.append(_Leaf(self.space.normal(generic), components))
        for i, g in enumerate(specials):
            self._node(_Cell(cell.equations + [g], cell.nonzero + specials[:i]))

    def _special(self, p: Expr, cell: _Cell, specials: list[Expr]) -> bool:
        """Add to the special polynomials the factors of a polynomial in the
        parameters which vanish somewhere on the cell; ``False`` (and
        nothing added) when one vanishes on the whole cell."""
        reduced = self.space.reduced(p, cell)
        if reduced == Integer(0):
            return False
        if not reduced.free_symbols:
            return True
        factors = _irreducible(reduced)
        if any(self.space.vanishes_on(f, cell) for f in factors):
            return False
        for f in factors:
            if f not in specials and -f not in specials and not self.space.nowhere_zero(f, cell):
                specials.append(f)
        return True

    def _outside(self, chain: RegularChain, cell: _Cell) -> list[Expr]:
        """The polynomials of the chain in the parameters which do not
        vanish on the whole cell, reduced modulo its equations: the chain
        lies over a smaller set."""
        found: list[Expr] = []
        for p, v in zip(chain.polys, chain.main_variables):
            if v not in self.unknowns and not self.space.vanishes_on(p, cell):
                found.append(self.space.reduced(p, cell))
        return found

    def _component(self, chain: RegularChain, cell: _Cell, specials: list[Expr]) -> Optional[_Component]:
        """The solutions of a chain in the generic part of the cell, with its
        special polynomials added; ``None`` when the chain has no point
        there."""
        in_parameters: list[tuple[Expr, Expr]] = []
        in_unknowns: list[tuple[Expr, Symbol]] = []
        for p, v, h in zip(chain.polys, chain.main_variables, chain.initials):
            if v in self.unknowns:
                in_unknowns.append((p, v))
            else:
                in_parameters.append((p, h))
        for _, h in in_parameters:
            if h.free_symbols and not self._special(h, cell, specials):
                # an initial vanishes on the whole cell: no point of the chain lies over it
                return None
        conditions: list[Expr] = []
        lower: list[tuple[Expr, Symbol]] = []
        for p, v in in_unknowns:
            for f in _irreducible(Poly(p, v).LC()):
                if not self._border(f, lower, cell, specials, conditions, True):
                    return None
            lower.append((p, v))
        for h in self.inequations:
            for f in _irreducible(h):
                if self._in_unknowns(f):
                    self._border(f, in_unknowns, cell, specials, conditions, False)
        families = self._formulas(in_unknowns, cell, specials)
        return _Component([p for p, _ in in_unknowns], families, conditions)

    def _border(self, f: Expr, lower: Sequence[tuple[Expr, Symbol]], cell: _Cell, specials: list[Expr],
                conditions: list[Expr], initial: bool) -> bool:
        """Add the special polynomials at which ``f`` (a factor of an
        initial, or of an inequation) vanishes at a zero of the polynomials
        ``lower`` of the chain, or keep ``f != 0`` as an inequation in the
        unknowns when this depends on the free unknowns. ``False`` when
        ``f`` is an initial in the parameters which vanishes on the whole
        cell."""
        if not self._in_unknowns(f):
            return self._special(f, cell, specials) if initial else True
        r = f
        for q, w in reversed(lower):
            if w in r.free_symbols:
                r = resultant(r, q, w)
        if r == Integer(0):
            conditions.append(f)
            return True
        free = [s for s in self.unknowns if s in r.free_symbols]
        content = r
        if free:
            content = Integer(0)
            for coefficient in Poly(r, *free).coeffs():
                content = gcd(content, coefficient)
            conditions.append(f)
        if content.free_symbols and not self._special(content, cell, specials):
            # vanishes on the whole cell: the points where f vanishes are taken out by the inequation
            if f not in conditions:
                conditions.append(f)
        return True

    def _vanishing(self, d: Expr, cell: _Cell, specials: list[Expr]) -> bool:
        """Whether the polynomial ``d`` of the parameters vanishes on the
        whole cell; otherwise its factors are special polynomials."""
        d = self.space.reduced(cancel(d), cell)
        if d == Integer(0):
            return True
        if not d.free_symbols:
            return False
        return not self._special(d, cell, specials)

    def _formulas(self, polys: Sequence[tuple[Expr, Symbol]], cell: _Cell,
                  specials: list[Expr]) -> Optional[list[Family]]:
        """The unknowns from the polynomials of a chain, the smallest main
        variable first; ``None`` when one is not solved."""
        families: list[Family] = [{}]
        for p, v in polys:
            poly = Poly(p, v)
            degree = poly.degree()
            coefficients = poly.all_coeffs()
            if degree > 2:
                if not self.radicals or degree > 4 or any(self._in_unknowns(c) for c in coefficients):
                    return None
                values = self._radical_roots(coefficients, cell, specials)
                families = [_extended(family, v, value) for family in families for value in values]
                continue
            extended: list[Family] = []
            for family in families:
                at = [_substituted(c, family) for c in coefficients]
                if len(at) == 2:
                    found = [_cancelled(-at[1] / at[0])]
                else:
                    a, b, c = at
                    root = sqrt(_cancelled(b**2 - 4 * a * c))
                    two = Integer(2)
                    found = [-b / (two * a) - root / (two * a), -b / (two * a) + root / (two * a)]
                extended.extend(_extended(family, v, value) for value in found)
            families = extended
        return families

    def _radical_roots(self, c: list[Expr], cell: _Cell, specials: list[Expr]) -> list[Expr]:
        """The roots of a cubic or a quartic with coefficients in the
        parameters, by the formula of the case."""
        if len(c) == 4:
            degenerate = self._vanishing(3 * c[0] * c[2] - c[1]**2, cell, specials)
            return _cubic_roots(c[0], c[1], c[2], c[3], degenerate)
        biquadratic = self._vanishing(c[1]**3 - 4 * c[0] * c[1] * c[2] + 8 * c[0]**2 * c[3], cell, specials)
        degenerate = False
        if not biquadratic:
            degenerate = self._vanishing(c[2]**2 - 3 * c[1] * c[3] + 12 * c[0] * c[4], cell, specials)
        return _quartic_roots(c[0], c[1], c[2], c[3], c[4], biquadratic, degenerate)

    # ------------------------------------------------------------------
    # the cases

    def cases(self) -> list[ParametricCase]:
        """The cases: the leaves with the same solutions joined."""
        leaves = [self._exact(leaf) for leaf in self.leaves]
        solvable = [leaf for leaf in leaves if leaf.components]
        solvable.sort(key=lambda leaf: (len(self.space.basis(leaf.cell.equations)), len(leaf.cell.nonzero)))
        groups: list[list[_Leaf]] = []
        for leaf in solvable:
            for group in groups:
                if self._agrees(group[0], leaf):
                    group.append(leaf)
                    break
            else:
                groups.append([leaf])
        # the values of the parameters at which an inequation of the system in the parameters vanishes
        # are no cell: they have no solution, as the cells without one
        outside = [_Leaf(_Cell([f], []), []) for h in self.in_parameters if h.free_symbols
                   for f in self.space.factors(h)]
        result: list[ParametricCase] = []
        for group in groups:
            others = [leaf for leaf in leaves if not any(leaf is member for member in group)] + outside
            condition, solved = self._condition(group, others)
            result.extend(self._written(group[0], condition, solved))
        return result

    def _exact(self, leaf: _Leaf) -> _Leaf:
        """A leaf whose parameters are fixed rational numbers, with an
        unknown which is not solved: its solutions, exactly (radicals, root
        objects), from the system with the values put in."""
        if all(component.families is not None for component in leaf.components):
            return leaf
        values = self.space.solved(leaf.cell)
        if set(values) != set(self.parameters) or any(v.free_symbols for v in values.values()):
            return leaf
        system = [_substituted(e, values) for e in self.equations]
        nonzero = [_substituted(h, values) for h in self.inequations]
        if any(e == Integer(0) for e in nonzero):
            return _Leaf(leaf.cell, [])
        if not self.unknowns:
            return leaf
        chains = triangularize([e for e in system if e != Integer(0)], *self.unknowns, inequations=nonzero)
        if any(chain.dimension for chain in chains):
            return leaf
        families: list[Family] = []
        try:
            for chain in chains:
                for point in chain.solutions():
                    families.append({s: point[s] for s in self.unknowns})
        except NotImplementedError:
            # the roots are not told apart: the equations are kept
            return leaf
        if not families:
            return _Leaf(leaf.cell, [])
        return _Leaf(leaf.cell, [_Component([], families, [])])

    def _points(self, leaf: _Leaf, values: dict[Symbol, Expr]) -> Optional[tuple[list[Tuple], list[_Component]]]:
        """The solutions of a leaf without inequations in the unknowns as
        points, the values of the parameters put in, and the components
        with such inequations; ``None`` when a component is not solved."""
        points: list[Tuple] = []
        rest: list[_Component] = []
        for component in leaf.components:
            if component.families is None:
                return None
            if component.conditions:
                rest.append(component)
                continue
            for family in component.families:
                points.append(Tuple(*[_substituted(family.get(s, s), values) for s in self.unknowns]))
        return points, rest

    def _agrees(self, general: _Leaf, leaf: _Leaf) -> bool:
        """Whether the solutions of the leaf ``general`` hold on the cell of
        ``leaf`` and are those of ``leaf`` there: the same expressions, or
        at the values of the parameters which the equations of ``leaf``
        solve, the same points, without a denominator which vanishes on
        its cell."""
        mine = self._points(general, {})
        own = self._points(leaf, {})
        if mine is None or own is None or mine[1] or own[1] or not mine[0] or not own[0]:
            return False
        if all(p in own[0] for p in mine[0]) and all(p in mine[0] for p in own[0]):
            return True
        if any(_high_roots(point) for point in mine[0] + own[0]):
            return False
        values = self.space.solved(leaf.cell)
        theirs = self._points(leaf, values)
        if theirs is None:
            return False
        at: list[Tuple] = []
        for point in mine[0]:
            coordinates: list[Expr] = []
            for e in point.args:
                if not isinstance(e, Expr):
                    return False
                if not self._nonzero_on(_substituted(e.as_numer_denom()[1], values), leaf.cell):
                    return False
                value = _substituted(e, values)
                if not _finite(value):
                    return False
                coordinates.append(value)
            at.append(Tuple(*coordinates))
        return _same_points(at, theirs[0])

    def _nonzero_on(self, d: Expr, cell: _Cell) -> bool:
        """Whether ``d``, a polynomial in the parameters, vanishes nowhere on
        the cell (``False`` for any other expression)."""
        if not _finite(d) or any(s in d.free_symbols for s in self.unknowns):
            return False
        # (the denominators of the values of the parameters vanish nowhere on the cell)
        d = d.as_numer_denom()[0]
        if not d.free_symbols:
            return d != Integer(0)
        try:
            Poly(d, *self.parameters)
        except PolynomialError:
            return False
        return self.space.nowhere_zero(d, cell)

    def _condition(self, group: list[_Leaf], others: list[_Leaf]) -> tuple[Boolean, dict[Symbol, Expr]]:
        """The condition of the union of the cells of a group, and the
        parameters which it solves: one conjunction when one holds on them
        and on none of the other cells, a disjunction otherwise."""
        space = self.space
        equations: list[Expr] = []
        for leaf in group:
            for e in leaf.cell.equations:
                if e not in equations and all(space.vanishes_on(e, other.cell) for other in group):
                    equations.append(e)
        candidates: list[Expr] = []
        for leaf in group:
            for n in leaf.cell.nonzero:
                for f in _irreducible(space.reduced(n, _Cell(equations, []))) if n.free_symbols else []:
                    if f not in candidates and -f not in candidates:
                        candidates.append(f)
        nonzero = [f for f in candidates if all(space.nowhere_zero(f, leaf.cell) for leaf in group)]

        def separated(nonzero: list[Expr]) -> bool:
            return all(space.disjoint(_Cell(equations, nonzero), other.cell) for other in others)

        if separated(nonzero):
            for f in list(reversed(nonzero)):
                fewer = [g for g in nonzero if g is not f]
                if separated(fewer):
                    nonzero = fewer
            for e in list(reversed(equations)):
                fewer = [g for g in equations if g is not e]
                if all(space.disjoint(_Cell(fewer, nonzero), other.cell) for other in others):
                    equations = fewer
            cell = self._tidied(_Cell(equations, nonzero))
            return self._conjunction(cell.equations, cell.nonzero), space.solved(cell)
        pieces = [self._tidied(leaf.cell) for leaf in group]
        return or_(*[self._conjunction(piece.equations, piece.nonzero) for piece in pieces]), {}

    def _tidied(self, cell: _Cell) -> _Cell:
        """The same cell, written shorter: the basis of its equations
        without the factors which vanish nowhere on it nor the elements
        which the others imply there, the inequations reduced modulo the
        equations, without those which the others imply."""
        space = self.space
        cell = space.normal(cell)
        equations = list(cell.equations)
        for g in list(equations):
            fewer = [e for e in equations if e is not g]
            if space.vanishes_on(g, _Cell(fewer, cell.nonzero)):
                equations = fewer
        cell = _Cell(space.basis(equations) if len(equations) < len(cell.equations) else equations, cell.nonzero)
        return _Cell(cell.equations, self._simplified(cell))

    def _simplified(self, cell: _Cell) -> list[Expr]:
        """The inequations of a cell, reduced modulo its equations, without
        those which the others imply."""
        space = self.space
        factors: list[Expr] = []
        for n in cell.nonzero:
            for f in space.factors(space.reduced(n, cell)):
                if f not in factors and -f not in factors:
                    factors.append(f)
        kept = list(factors)
        for f in factors:
            fewer = [g for g in kept if g is not f]
            if space.nowhere_zero(f, _Cell(cell.equations, fewer)):
                kept = fewer
        return kept

    def _conjunction(self, equations: list[Expr], nonzero: list[Expr]) -> Boolean:
        return and_(*[_solved_parameter(e, self.parameters) for e in equations], *[ne(f, 0) for f in nonzero])

    def _written(self, leaf: _Leaf, condition: Boolean, values: dict[Symbol, Expr]) -> list[ParametricCase]:
        """The cases of a group: one with the points of the families
        without inequations in the unknowns, one for each other family."""
        result: list[ParametricCase] = []
        points: list[Tuple] = []
        plain: list[_Component] = []
        for component in leaf.components:
            if component.families is None:
                result.append(ParametricCase(and_(condition, *[ne(f, 0) for f in component.conditions]), None,
                                             [_substituted(p, values) for p in component.polys]))
            elif component.conditions:
                found = [Tuple(*[_tidy(_substituted(family.get(s, s), values)) for s in self.unknowns])
                         for family in component.families]
                result.append(ParametricCase(and_(condition, *[ne(_substituted(f, values), 0)
                                                               for f in component.conditions]),
                                             point_set(*found), [_substituted(p, values) for p in component.polys]))
            else:
                plain.append(component)
                for family in component.families:
                    points.append(Tuple(*[_tidy(_substituted(family.get(s, s), values)) for s in self.unknowns]))
        if plain:
            systems = [[_substituted(p, values) for p in component.polys] for component in plain]
            result.insert(0, ParametricCase(condition, point_set(*points), systems[0], systems))
        return result


def _high_roots(e: Basic) -> bool:
    """Whether ``e`` has a root of an order above two (the formulas of the
    cubics and quartics), on which ``cancel`` and the evaluation at values
    of the parameters take very long."""
    for node in preorder_traversal(e):
        if isinstance(node, Pow) and isinstance(node.exp, Rational) and not isinstance(node.exp, Integer) \
                and node.exp.q > 2:
            return True
    return False


def _cancelled(e: Expr) -> Expr:
    """``e`` in lowest terms (``cancel``), unless it has roots of an order
    above two, which are left as they are."""
    return e if _high_roots(e) else cancel(e)


def _total_degree(p: Expr) -> int:
    gens = sorted(p.free_symbols, key=lambda s: s.name)
    return Poly(p, *gens).total_degree() if gens else 0


def _tidy(e: Expr) -> Expr:
    """A rational function of the parameters in lowest terms; other
    expressions (with roots) as they are."""
    if not e.free_symbols:
        return e
    for node in preorder_traversal(e):
        if isinstance(node, Pow) and not isinstance(node.exp, Integer):
            return e
    return cancel(e)


def _extended(family: Family, v: Symbol, value: Expr) -> Family:
    longer = dict(family)
    longer[v] = value
    return longer


def _same_points(first: list[Tuple], second: list[Tuple]) -> bool:
    """Whether two lists of points are the same set (coordinates equal by
    ``cancel``)."""
    def equal(p: Tuple, q: Tuple) -> bool:
        for x, y in zip(p.args, q.args):
            if not isinstance(x, Expr) or not isinstance(y, Expr):
                return False
            if x != y and _cancelled(x - y) != Integer(0):
                return False
        return True
    return all(any(equal(p, q) for q in second) for p in first) and \
        all(any(equal(p, q) for p in first) for q in second)


def _solved_parameter(p: Expr, parameters: Sequence[Symbol]) -> Boolean:
    """The equation of a case, solved for its greatest parameter when that
    one occurs alone in it with a constant coefficient (``a = 0``, ``b =
    2``, ``b = c``)."""
    for v in parameters:
        if v not in p.free_symbols:
            continue
        poly = Poly(p, v)
        if poly.degree() == 1 and not poly.LC().free_symbols and not poly.TC().free_symbols:
            return eq(v, -poly.TC() / poly.LC())
        break
    return eq(p, 0)


# ----------------------------------------------------------------------
# the cases of one triangular decomposition (when the comprehensive one
# exceeds its budget): they may overlap


def _factors(h: Expr) -> list[Expr]:
    """The irreducible factors of a polynomial which is not zero: it does
    not vanish when none of them does."""
    return [f for f, _ in factor_list(h)[1]]


def _overlapping_cases(given: list[Expr], excluded: list[Expr], names: list[Symbol],
                       symbols: list[Symbol]) -> list[ParametricCase]:
    """The cases read from one triangular decomposition, chain by chain."""
    cases: list[ParametricCase] = []
    for chain in triangularize(given, *symbols, inequations=excluded):
        _chain_cases(chain, names, symbols, excluded, cases, 0)
    return cases


def _kept_inequations(chain: RegularChain, inequations: list[tuple[Expr, int]], symbols: Sequence[Symbol],
                      unknowns: Sequence[Symbol]) -> tuple[list[Expr], list[Expr]]:
    """The inequations to write in the case of a chain, and the polynomials
    in the parameters at whose zeros the case is split.

    An inequation in the parameters stays even when it is implied: the
    chain ``(a + 1)*y - 1, (a + 1)*x - 1`` has no zero with ``a = -1``, but
    its solution ``1/(a + 1)`` is only written for the other values. One in
    the unknowns is dropped when it is implied, kept otherwise, but for one
    which vanishes at some values of the parameters only: the case is then
    split at them (the polynomials returned), and the inequation holds in
    the generic case.

    Each inequation comes with the number of polynomials of the chain,
    from the smallest, which must imply it: a factor of the initial of the
    ``k``-th polynomial divides the formula of its main variable, which is
    written at every zero of the ``k`` polynomials below it, also at those
    where no zero of the chain lies above. The whole chain implied ``y != 0``
    for ``(3*a + 6)*x*y - 1`` above ``3*a**2*y**2 + ... - 2*a - 1`` (with
    ``y = 0`` the first is ``-1``), but at ``a = -1/2`` the second has the
    root ``y = 0``, at which the formula of ``x`` divided by zero. The
    implication is decided with the inequations in the parameters only:
    two inequations in the unknowns may not each be dropped because of the
    other."""
    in_parameters = [h for h, _ in inequations if not h.has(*unknowns)]
    case = [p for p, v in zip(chain.polys, chain.main_variables) if v not in unknowns]
    kept = list(in_parameters)
    splits: list[Expr] = []
    for h, below in inequations:
        if not h.has(*unknowns):
            continue
        meets = triangularize(list(chain.polys)[:below] + [h], *symbols, inequations=in_parameters)
        if not meets:
            continue
        # where h vanishes at a zero of the polynomials below, in the parameters: a polynomial in the
        # parameters of each chain which is not one of the case already (y != 0 for x*y - 1 with
        # 3*a - 1 below: the chain 3*a - 1, y restricts no parameter, y is free)
        bad: list[Expr] = []
        for c in meets:
            new = [p for p, v in zip(c.polys, c.main_variables)
                   if v not in unknowns and not any(_proportional(p, q) for q in case)]
            if not new:
                bad = []
                break
            bad.append(new[0])
        if bad:
            splits.extend(g for g in bad if g not in splits)
        else:
            kept.append(h)
    return kept, splits


def _proportional(p: Expr, q: Expr) -> bool:
    """Whether two polynomials differ by a constant factor."""
    ratio = cancel(p/q)
    return not ratio.free_symbols


def _chain_cases(chain: RegularChain, names: list[Symbol], symbols: list[Symbol], excluded: list[Expr],
                 cases: list[ParametricCase], depth: int) -> None:
    """Append the cases of a chain: the generic one, and those of the values
    of the parameters at which the formulas of its unknowns fail (a
    division by zero at a root of the polynomials below), from the chain
    with their equation added."""
    # each factor with the number of polynomials of the chain below the first whose initial it
    # divides (the whole chain for the inequations of the system)
    factors: list[tuple[Expr, int]] = []
    height = len(chain.polys)
    for k, h in list(enumerate(chain.initials)) + [(height, h) for h in excluded]:
        for factor in _factors(h):
            if factor.free_symbols and factor not in [f for f, _ in factors]:
                factors.append((factor, k))
    nonzero, splits = _kept_inequations(chain, factors, symbols, names)
    if splits and depth > len(symbols):
        # (no more splitting: the inequations are written)
        nonzero = nonzero + [f for f, _ in factors if f.has(*names) and f not in nonzero]
        splits = []
    conditions: list[Boolean] = []
    in_unknowns: list[tuple[Expr, Symbol]] = []
    for p, v in zip(chain.polys, chain.main_variables):
        if v in names:
            in_unknowns.append((p, v))
        else:
            conditions.append(_solved_parameter(p, [v]))
    conditions.extend(ne(h, 0) for h in nonzero)
    conditions.extend(ne(g, 0) for g in splits)
    solutions = _families(in_unknowns, names)
    cases.append(ParametricCase(and_(*conditions), solutions, [p for p, _ in in_unknowns]))
    # the zeros of the chain at the values of the splits: those of the chain with the equation added
    # where its initials and the inequations of the system do not vanish
    nonvanishing = [f for f, _ in factors]
    for g in splits:
        for special in triangularize(list(chain.polys) + [g], *symbols, inequations=nonvanishing):
            _chain_cases(special, names, symbols, excluded, cases, depth + 1)


def _families(polys: Sequence[tuple[Expr, Symbol]], unknowns: Sequence[Symbol]) -> Optional[Set]:
    """The unknowns from the polynomials of a chain, the smallest main
    variable first; ``None`` when one has degree three or more."""
    families: list[dict[Symbol, Expr]] = [{}]
    for p, v in polys:
        poly = Poly(p, v)
        if poly.degree() > 2:
            return None
        extended: list[dict[Symbol, Expr]] = []
        for family in families:
            coefficients = [_substituted(c, family) for c in poly.all_coeffs()]
            if len(coefficients) == 2:
                values = [cancel(-coefficients[1] / coefficients[0])]
            else:
                a, b, c = coefficients
                root = sqrt(cancel(b**2 - 4 * a * c))
                two = Integer(2)
                values = [-b / (two * a) - root / (two * a), -b / (two * a) + root / (two * a)]
            for value in values:
                longer = dict(family)
                longer[v] = value
                extended.append(longer)
        families = extended
    return point_set(*[Tuple(*[family.get(s, s) for s in unknowns]) for family in families])
