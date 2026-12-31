"""Cylindrical descriptions of semialgebraic sets.

The set of the real points at which a (possibly quantified) formula in
polynomial relations holds is a union of cells of a cylindrical algebraic
decomposition of the space of its free variables. A cell is cylindrical:
its first coordinate ranges over an interval between two real algebraic
numbers, or is one; over a point of the cell of the first ``j - 1``
coordinates the ``j``-th coordinate ranges between two consecutive real
roots of the projection polynomials of level ``j``, or is one of them.
By delineability the ``k``-th real root of a projection polynomial is a
continuous function on the cell below, so that the cell is described by

.. math::

    a_1 < x_1 < b_1 \\;\\wedge\\; a_2(x_1) < x_2 < b_2(x_1) \\;\\wedge\\; \\cdots

with *root functions* for bounds (the description of Mathematica's
``CylindricalDecomposition`` and ``Reduce``, which writes them with
parametric ``Root`` objects; the extended Tarski formulas of [Brown]_).
This is a solution formula for any number of free variables: the signs
of the projection factors, which :func:`~sympy_extras.polys.cad.quantifier_elimination`
uses, do not always tell the true cells from the false ones, the root
functions do.

A root function is written explicitly when the polynomial has degree one
or two in its variable on the cell (the coefficients of a projection
polynomial have constant signs on the cell, which tell its degree there
and the branch of the quadratic formula), and as an
:class:`~sympy_extras.polys.cad.indexedroot.IndexedRoot` otherwise. Consecutive cells of a stack with the
same description of their higher coordinates are joined (a sector, the
section which closes it and the next sector give one interval).

The module is native: formulas, expressions and sets are those of the
core, on the native decompositions of :mod:`sympy_extras.polys.cad.qe`;
SymPy is not imported. The SymPy face is
:mod:`sympy_extras.polys.cad.cylindrical_sympy`.

References
==========

.. [Brown] C. W. Brown, *Solution formula construction for truth
   invariant CAD's*, PhD thesis, University of Delaware, 1999 (the
   extended language with indexed roots).
.. [Collins] G. E. Collins, *Quantifier elimination for real closed
   fields by cylindrical algebraic decomposition*, LNCS 33, 1975
   (delineability, the stack construction).
.. [Strzebonski] A. Strzeboński, *Cylindrical algebraic decomposition
   using validated numerics*, J. Symbolic Comput. 41 (2006) (the form of
   the output of ``CylindricalDecomposition``).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Optional, Sequence, Union

from sympy_extras._timeout import attempt
from sympy_extras.core.add import add
from sympy_extras.core.containers import Tuple
from sympy_extras.core.exprtools import factor_terms
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.logic import And, Boolean, BooleanLike, Not, Or, and_, false, or_, true
from sympy_extras.core.numbers import ComplexInfinity, Infinity, Integer, NaN, NegativeInfinity, Rational, oo
from sympy_extras.core.power import sqrt
from sympy_extras.core.relational import Relational, eq, ge, gt, le, lt, ne
from sympy_extras.core.symbol import Symbol
from sympy_extras.polys.numberfields.qqbar import Algebraic
from sympy_extras.polys.polytools import Poly
from sympy_extras.sets.conditionset import condition_set
from sympy_extras.sets.sets import EmptySet, Reals, Set, finite_set, interval, point_set, product_set, union

from .indexedroot import IndexedRoot, indexed_root, real_number
from .lifting import CAD, CADCell, NotWellOriented
from .qe import CellTruth, QuantifierSpec, _sign_formula, _truth_values
from .samplepoints import _order, as_poly, compare_real

__all__ = ['IndexedRoot', 'cylindrical_formula', 'cylindrical_set', 'cylindrical_cases', 'cylindrical_counts',
           'CylindricalCase']

#: a case of :func:`cylindrical_cases`: a condition on the parameters and
#: the set of the solutions under it
CylindricalCase = tuple[Boolean, Set]

#: the seconds given to the core to tell whether two bounds meet
_PROOF_SECONDS = 2.0


def _symbol(v: Expr) -> Symbol:
    if not isinstance(v, Symbol):
        raise TypeError("expected a symbol, got %s" % (v,))
    return v


class _Root:
    """A real root over a cell: the ``index``-th of ``poly``."""

    __slots__ = ('poly', 'index', 'value', 'degree')

    def __init__(self, poly: Poly, index: int, value: Algebraic, degree: int) -> None:
        self.poly = poly
        self.index = index
        self.value = value
        self.degree = degree


class _Bound:
    """The meaning of a root function, for its values over other cells
    than the one it was written on (:func:`_bound_value`): a ``'number'``
    (a constant, written over a cell of dimension 0), or a root of the
    projection factor ``poly`` written by the formula of its ``kind``: the
    one root of a polynomial of degree one (``'linear'``), the double root
    ``-b/(2*a)`` of a quadratic one (``'double'``), the root
    ``(-b + selector*sqrt(b**2 - 4*a*c))/(2*a)`` of a quadratic one
    (``'quadratic'``), the ``selector``-th distinct real root
    (``'indexed'``, an :class:`IndexedRoot`), or a root by radicals of a
    polynomial ``h(x**power)`` with ``h`` of the ``degree`` one or two
    (``'radical'``, :func:`_radical_root`): ``sign*(inner_sign*u)**(1/power)``
    with ``u`` the root of ``deflated`` (``h``, or ``h/u`` when it is
    ``reduced``) given by its ``form``, ``'linear'``, ``'double'`` or
    ``'quadratic'`` with the branch ``selector``; or the root 0 of a
    polynomial whose constant coefficient vanishes (``'zero'``)."""

    __slots__ = ('poly', 'kind', 'selector', 'value', 'power', 'form', 'sign', 'inner_sign', 'deflated', 'degree',
                 'reduced')

    def __init__(self, poly: Optional[Poly], kind: str, selector: int, value: Optional[Algebraic]) -> None:
        self.poly = poly
        self.kind = kind
        self.selector = selector
        self.value = value
        self.power = 1
        self.form = ''
        self.sign = 1
        self.inner_sign = 1
        self.deflated: Optional[Poly] = None
        self.degree = 1
        self.reduced = False


#: the coefficients of the projection factors in their last generator,
#: as polynomials in the others (:func:`_coefficients`), kept
_COEFFICIENTS: dict[tuple[Poly, tuple[Expr, ...]], list[Poly]] = {}
#: how many are kept
_KEPT_COEFFICIENTS = 4096


def _coefficients(poly: Poly, gens: Sequence[Expr]) -> list[Poly]:
    """The coefficients of the polynomial in its last generator, the
    leading one first, as polynomials in the others (at least one)."""
    key = (poly, tuple(gens))
    found = _COEFFICIENTS.get(key)
    if found is None:
        f = as_poly(poly, gens)
        groups: dict[int, dict[tuple[int, ...], Union[int, Fraction]]] = {}
        for monomial, c in f.rep.terms.items():
            groups.setdefault(monomial[-1], {})[tuple(monomial[:-1])] = c
        top = max(groups) if groups else 0
        found = [Poly.from_dict(groups.get(d, {}), *gens[:-1]) for d in range(top, -1, -1)]
        if len(_COEFFICIENTS) >= _KEPT_COEFFICIENTS:
            _COEFFICIENTS.clear()
        _COEFFICIENTS[key] = found
    return list(found)


def _degree_over(poly: Poly, parent: CADCell, gens: Sequence[Expr]) -> tuple[int, list[Poly], list[int]]:
    """The degree of the polynomial in the last generator over the parent
    cell (of at least two generators), with the coefficients from that
    degree down and their signs there: the coefficients of a projection
    polynomial have constant signs on the cell, the sample point tells
    them."""
    coefficients = _coefficients(poly, gens)
    lower = list(gens[:-1])
    signs = [parent.sample.sign(c, lower) for c in coefficients]
    while signs and signs[0] == 0:
        signs.pop(0)
        coefficients.pop(0)
    return len(coefficients) - 1, coefficients, signs


def _degree(poly: Poly, parent: CADCell, gens: Sequence[Expr]) -> int:
    """The degree of the polynomial in the last generator over the parent
    cell."""
    if len(gens) == 1:
        return as_poly(poly, gens).degree()
    return _degree_over(poly, parent, gens)[0]


def _root_sequence(parent: CADCell, polys: Sequence[Poly], gens: Sequence[Expr]) -> list[_Root]:
    """The distinct real roots of the polynomials of a level over the
    parent cell, in increasing order (they are the sections of the stack),
    each as a root of the polynomial of least degree which has it."""
    found: list[_Root] = []
    for poly in polys:
        roots = parent.sample.real_roots(poly, gens)
        if not roots:
            continue
        degree = _degree(poly, parent, gens)
        for index, value in enumerate(roots):
            found.append(_Root(poly, index, value, degree))
    return [min((found[i] for i in group), key=lambda root: root.degree)
            for group in _order([root.value for root in found])]


#: the monic forms of the projection factors of the levels up to a cell's,
#: as expressions in the variables of the cell (:func:`_known_factors`)
_KNOWN: dict[tuple[tuple[tuple[Poly, ...], ...], tuple[Expr, ...]], set[Expr]] = {}


def _monic(poly: Poly, gens: Sequence[Expr]) -> Expr:
    f = as_poly(poly.as_expr(), gens)
    return expand(f.as_expr()/f.LC())


def _known_factors(projection: Sequence[Sequence[Poly]], gens: Sequence[Expr]) -> set[Expr]:
    """The projection factors of the levels of the variables ``gens``,
    monic, kept for the decomposition."""
    key = (tuple(tuple(level) for level in projection[:len(gens)]), tuple(gens))
    found = _KNOWN.get(key)
    if found is None:
        found = {_monic(f, gens) for level in projection[:len(gens)] for f in level}
        if len(_KNOWN) >= _KEPT_COEFFICIENTS:
            _KNOWN.clear()
        _KNOWN[key] = found
    return found


def _vanishes_on(c: Poly, cell: CADCell, gens: Sequence[Expr], projection: Sequence[Sequence[Poly]]) -> bool:
    """Whether the polynomial ``c`` in the variables ``gens`` of ``cell``
    vanishes on the whole cell: it vanishes at the sample point, and the
    cell is a point, or ``c`` is zero, or each irreducible factor of ``c``
    is a projection factor (on which the decomposition is sign-invariant)
    and one of them vanishes at the sample point."""
    if cell.sample.sign(c, list(gens)) != 0:
        return False
    if cell.dimension == 0 or c.is_zero:
        return True
    known = _known_factors(projection, gens)
    _, factors = c.factor_list()
    for f, _ in factors:
        if f.is_ground:
            continue
        if _monic(f, gens) not in known:
            return False
    return True


def _power_form(poly: Poly, cell: CADCell, gens: Sequence[Expr], projection: Sequence[Sequence[Poly]],
                wanted: Optional[tuple[int, int]] = None) -> Optional[tuple[int, int, list[Poly]]]:
    """``(m, d, h)`` when the polynomial is ``h(x**m)`` over the whole
    cell, ``h`` of degree ``d`` (one or two) and ``m >= 2``, with the
    coefficients of ``h`` from degree ``d`` down to 0 (those of the
    polynomial at ``d*m``, ..., ``m``, 0); ``None`` otherwise, also when a
    coefficient which vanishes at the sample point is not known to vanish
    on the whole cell (:func:`_vanishes_on`). With ``wanted``, whether it
    is of that form ``(m, d)`` (a coefficient of ``h`` other than the
    leading one may vanish too)."""
    coefficients = _coefficients(poly, gens)
    lower = list(gens[:-1])
    top = len(coefficients) - 1
    exponents: list[int] = []
    for i, c in enumerate(coefficients):
        if c.is_zero:
            continue
        if cell.sample.sign(c, lower) != 0:
            exponents.append(top - i)
        elif not _vanishes_on(c, cell, lower, projection):
            return None
    if not exponents:
        return None
    degree = max(exponents)
    if wanted is not None:
        m, d = wanted
        if degree != m*d or any(e % m for e in exponents):
            return None
    elif degree > 2 and all(e in (0, degree) for e in exponents):
        m, d = degree, 1
    elif degree > 2 and degree % 2 == 0 and all(e in (0, degree//2, degree) for e in exponents):
        m, d = degree//2, 2
    else:
        return None
    return m, d, [coefficients[top - k*m] for k in range(d, -1, -1)]


def _deflated(h: Sequence[Poly], gens: Sequence[Expr]) -> Poly:
    """The polynomial ``h`` in the last generator, from its coefficients."""
    x = gens[-1]
    d = len(h) - 1
    return as_poly(add(*[c.as_expr()*x**(d - k) for k, c in enumerate(h)]), gens)


def _zero_root(root: _Root, parent: CADCell, gens: Sequence[Expr],
               projection: Sequence[Sequence[Poly]]) -> bool:
    """Whether the root is 0 over the whole cell: it is 0 at the sample
    point and the constant coefficient of its polynomial vanishes on the
    cell."""
    if root.value.sign() != 0:
        return False
    constant = _coefficients(root.poly, gens)[-1]
    return constant.is_zero or _vanishes_on(constant, parent, gens[:-1], projection)


def _radical_root(root: _Root, parent: CADCell, gens: Sequence[Expr],
                  projection: Sequence[Sequence[Poly]]) -> Optional[tuple[Expr, _Bound]]:
    """The root by radicals when its polynomial is ``h(x**m)`` over the
    cell with ``h`` of degree one or two: ``s*(sigma*u)**(1/m)`` with ``u``
    the root of ``h`` (by the quadratic formula, or ``-B/A`` when the
    constant coefficient of ``h = A*u**2 + B*u + C`` vanishes on the cell
    and ``u`` is not 0), ``sigma`` the sign of ``u`` and ``s`` that of the
    root (``u`` is ``x**m``, the values are compared exactly)."""
    form = _power_form(root.poly, parent, gens, projection)
    if form is None:
        return None
    m, d, h = form
    lower = list(gens[:-1])
    u_value = root.value**m
    sign = -1 if root.value.sign() < 0 else 1
    sigma = -1 if u_value.sign() < 0 else 1
    reduced = d == 2 and _vanishes_on(h[2], parent, lower, projection)
    used = h[:2] if reduced else h
    deflated = _deflated(used, gens)
    u_roots = parent.sample.real_roots(deflated, gens)
    if u_roots is None:
        return None  # pragma: no cover
    matching = [k for k, u in enumerate(u_roots) if u == u_value]
    if len(matching) != 1:
        return None
    u = matching[0]
    coefficients = [c.as_expr() for c in used]
    if len(used) == 2:
        value: Expr = -coefficients[1]/coefficients[0]
        kind, branch = 'linear', 0
    elif len(u_roots) == 1:
        a, b, c = coefficients
        value = -b/(2*a)
        kind, branch = 'double', 0
    else:
        a, b, c = coefficients
        lead = parent.sample.sign(used[0], lower)
        branch = (-1 if lead > 0 else 1)*(1 if u == 0 else -1)
        value = (-b + branch*sqrt(factor_terms(expand(b**2 - 4*a*c))))/(2*a)
        kind = 'quadratic'
    radical = Integer(sign)*(Integer(sigma)*value)**Rational(1, m)
    bound = _Bound(root.poly, 'radical', branch, None)
    bound.power, bound.form, bound.sign, bound.inner_sign = m, kind, sign, sigma
    bound.deflated, bound.degree, bound.reduced = deflated, d, reduced
    return radical, bound


def _radical_value(bound: _Bound, cell: CADCell, gens: Sequence[Expr],
                   projection: Sequence[Sequence[Poly]]) -> Optional[Algebraic]:
    """The value of a root function of :func:`_radical_root` at the sample
    point of ``cell``: the real root of the polynomial of the sign
    ``bound.sign`` whose ``m``-th power is the root of ``h`` which the
    formula selects, when the polynomial has the same form there."""
    poly, deflated = bound.poly, bound.deflated
    if poly is None or deflated is None:
        return None  # pragma: no cover
    m = bound.power
    form = _power_form(poly, cell, gens, projection, (m, bound.degree))
    if form is None:
        return None
    lower = list(gens[:-1])
    if bound.reduced and not _vanishes_on(form[2][2], cell, lower, projection):
        return None
    u_roots = cell.sample.real_roots(deflated, gens)
    x_roots = cell.sample.real_roots(poly, gens)
    if u_roots is None or x_roots is None:
        return None  # pragma: no cover
    if bound.form == 'linear' or bound.form == 'double':
        if len(u_roots) != 1:
            return None
        u_value = u_roots[0]
    elif len(u_roots) == 1:
        u_value = u_roots[0]
    elif len(u_roots) == 2:
        lead = cell.sample.sign(form[2][0], lower)
        u_value = u_roots[1] if bound.selector*lead > 0 else u_roots[0]
    else:
        return None
    sigma = u_value.sign()
    if sigma != 0 and sigma != bound.inner_sign:
        return None
    for x_value in x_roots:
        if sigma == 0:
            if x_value.sign() == 0:
                return x_value
        elif x_value.sign() == bound.sign and x_value**m == u_value:
            return x_value
    return None  # pragma: no cover


def _root_function(root: _Root, parent: CADCell, gens: Sequence[Expr], projection: Sequence[Sequence[Poly]],
                   radicals: bool = False) -> tuple[Expr, _Bound]:
    """The root as an expression in the variables of the parent cell, and
    its meaning. Over a cell of dimension 0 (a point: the first level, or
    the values of the parameters at which a case is isolated) it is the
    number itself, in radicals when they exist. Over a larger cell a root
    of a polynomial of degree one or two is written by radicals, and one of
    a higher degree as an :class:`IndexedRoot`, or with ``radicals`` by
    radicals when the polynomial is ``h(x**m)`` with ``h`` of degree one or
    two there (:func:`_radical_root`); a root which is 0 on the whole cell
    is 0 (the ``projection`` factors tell which coefficients vanish on the
    cell)."""
    x = _symbol(gens[-1])
    if len(gens) == 1 or parent.dimension == 0:
        return real_number(root.value, x.name), _Bound(None, 'number', 0, root.value)
    degree, coefficient_polys, signs = _degree_over(root.poly, parent, gens)
    coefficients = [c.as_expr() for c in coefficient_polys[:3]]
    if degree == 1:
        return -coefficients[1]/coefficients[0], _Bound(root.poly, 'linear', 0, None)
    if degree == 2:
        a, b, c = coefficients
        roots = parent.sample.real_roots(root.poly, gens)
        if roots is not None and len(roots) == 1:
            return -b/(2*a), _Bound(root.poly, 'double', 0, None)
        # the smaller root has the sign of -a before its square root
        branch = (-1 if signs[0] > 0 else 1)*(1 if root.index == 0 else -1)
        return (-b + branch*sqrt(factor_terms(expand(b**2 - 4*a*c))))/(2*a), _Bound(root.poly, 'quadratic', branch, None)
    if _zero_root(root, parent, gens, projection):
        return Integer(0), _Bound(root.poly, 'zero', 0, None)
    if radicals:
        found = _radical_root(root, parent, gens, projection)
        if found is not None:
            return found
    return indexed_root(root.poly.as_expr(), x, root.index), _Bound(root.poly, 'indexed', root.index, None)


def _bound_value(bound: _Bound, cell: CADCell, gens: Sequence[Expr],
                 projection: Sequence[Sequence[Poly]]) -> Optional[Algebraic]:
    """The value of the root function ``bound`` (a function of the
    variables ``gens[:-1]``) at the sample point of ``cell``, as its
    formula gives it there; ``None`` where the formula is not defined or
    not real (a denominator which vanishes, a negative radicand, an index
    beyond the roots).

    The polynomial of a bound is a projection factor of its level, which
    is delineable over every cell of the level below: over such a cell its
    distinct real roots are continuous functions which do not meet, and
    its degree and the sign of its leading coefficient are constant (they
    are among the projection factors, or a constant coefficient comes
    first), so that the formula of a bound which is defined at the sample
    point of a cell is defined on the whole cell and is the same root
    there. Two such functions which are equal at the sample point are
    equal on the cell: this is how :func:`_same_over` compares the
    descriptions of different cells. A number is a constant function:
    it is compared over a point only."""
    if bound.kind == 'number':
        return bound.value if cell.dimension == 0 else None
    poly = bound.poly
    if poly is None:
        return None  # pragma: no cover
    if bound.kind == 'radical':
        return _radical_value(bound, cell, gens, projection)
    if bound.kind == 'zero':
        # a root, not a polynomial which vanishes identically over the cell
        coefficients = _coefficients(poly, gens)
        if all(cell.sample.sign(c, list(gens[:-1])) == 0 for c in coefficients):
            return None
        vanishes = coefficients[-1].is_zero or _vanishes_on(coefficients[-1], cell, gens[:-1], projection)
        return Algebraic.from_rational(0) if vanishes else None
    degree, _, signs = _degree_over(poly, cell, gens)
    roots = cell.sample.real_roots(poly, gens)
    if not roots:
        return None
    if bound.kind == 'linear':
        return roots[0] if degree == 1 else None
    if bound.kind == 'double':
        return roots[0] if degree == 2 and len(roots) == 1 else None
    if bound.kind == 'quadratic':
        if degree != 2:
            return None
        if len(roots) == 1:
            return roots[0]
        return roots[1] if bound.selector*signs[0] > 0 else roots[0]
    return roots[bound.selector] if bound.selector < len(roots) else None


class _Run:
    """Consecutive cells of a stack with one description of the higher
    coordinates: the variable between two root functions (``None`` for an
    infinite end), or equal to one (``point``); the meanings of the bounds
    (``None`` when not known) serve the comparisons with other cells."""

    __slots__ = ('lower', 'lower_closed', 'upper', 'upper_closed', 'inner', 'lower_bound', 'upper_bound')

    def __init__(self, lower: Optional[Expr], lower_closed: bool, upper: Optional[Expr], upper_closed: bool,
                 inner: _Description, lower_bound: Optional[_Bound] = None,
                 upper_bound: Optional[_Bound] = None) -> None:
        self.lower = lower
        self.lower_closed = lower_closed
        self.upper = upper
        self.upper_closed = upper_closed
        self.inner = inner
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound

    @property
    def point(self) -> bool:
        return self.lower is not None and self.lower == self.upper

    def key(self) -> tuple[Optional[Expr], bool, Optional[Expr], bool, _Key]:
        return (self.lower, self.lower_closed, self.upper, self.upper_closed, _key(self.inner))


#: the true cells over a cell: all of the stack (``True``), none
#: (``False``), or runs; ``_Key`` is its hashable form
_Description = Union[bool, list[_Run]]
_Key = Union[bool, tuple[tuple[Optional[Expr], bool, Optional[Expr], bool, '_Key'], ...]]


def _key(description: _Description) -> _Key:
    if isinstance(description, bool):
        return description
    return tuple(run.key() for run in description)


class _Context:
    """A decomposition with the truth values of its cells (``truth``: the
    cells of the last level, ``last``, and the cells of lower levels whose
    stacks were not built because the formula has one truth value over
    them) and the stacks over its cells (``children``, which the stacks
    built later for comparisons join)."""

    def __init__(self, cad: CAD, truth: dict[CADCell, bool], last: int,
                 children: Optional[dict[CADCell, list[CADCell]]] = None, radicals: bool = False) -> None:
        self.cad = cad
        self.truth = truth
        self.last = last
        if children is None:
            children = {}
            for level in range(1, len(cad.gens) + 1):
                for cell in cad.cells_at(level):
                    assert cell.parent is not None
                    children.setdefault(cell.parent, []).append(cell)
        self.children = children
        self.radicals = radicals
        root = cad.cells_at(1)[0].parent
        assert root is not None
        self.root: CADCell = root
        self._values: dict[tuple[_Bound, CADCell], Optional[Algebraic]] = {}

    def stack(self, cell: CADCell) -> Optional[list[CADCell]]:
        """The cells over ``cell``, built when a partial decomposition did
        not (``None`` when they cannot be)."""
        found = self.children.get(cell)
        if found is not None:
            return found
        lifting = self.cad.lifting
        if lifting is None or cell.level >= len(self.cad.gens):
            return None
        try:
            found = lifting.stack(cell)
        except NotWellOriented:
            return None
        self.children[cell] = found
        return found

    def value(self, bound: _Bound, cell: CADCell) -> Optional[Algebraic]:
        """:func:`_bound_value` over ``cell``, kept."""
        key = (bound, cell)
        if key not in self._values:
            self._values[key] = _bound_value(bound, cell, self.cad.gens[:cell.level + 1], self.cad.projection)
        return self._values[key]


def _inner_at(description: _Description, cell: CADCell, parent: CADCell, ctx: _Context) -> Optional[_Description]:
    """The description of the cells over ``cell``, a cell of the stack
    over ``parent``, which ``description`` (of that stack) gives: the
    inner description of the run which contains it, ``False`` when none
    does; ``None`` when a bound has no value over ``parent``."""
    if isinstance(description, bool):
        return description
    here = cell.point[-1]
    for run in description:
        if run.lower is not None:
            if run.lower_bound is None:
                return None
            low = ctx.value(run.lower_bound, parent)
            if low is None:
                return None
            order = compare_real(here, low)
            if order < 0 or order == 0 and not run.lower_closed:
                continue
        if run.upper is not None:
            if run.upper_bound is None:
                return None
            high = ctx.value(run.upper_bound, parent)
            if high is None:
                return None
            order = compare_real(here, high)
            if order > 0 or order == 0 and not run.upper_closed:
                continue
        return run.inner
    return False


def _same_over(first: _Description, second: _Description, cell: CADCell, ctx: _Context) -> bool:
    """Whether two descriptions of the stack over ``cell`` describe the
    same set there, their bounds evaluated as functions over the cell
    (:func:`_bound_value`): the cells of the stack (and of the stacks
    above them, up to the last level) are each in the same run of both
    descriptions, or in none, and their bounds are equal at the sample
    points, hence on the cells. A description written for another cell
    which is the same over ``cell`` as its own is valid there.

    The value of every bound over ``cell`` must be a section of the stack:
    the runs are then unions of cells of the stack, whose sample points
    decide. A number written over another point of the parameters, or the
    root 0 of a polynomial which vanishes identically over ``cell``, may
    fall inside a sector, whose sample point alone tells nothing (``x = 1``
    and ``0 < x < 2`` agree at the sample point 1)."""
    if isinstance(first, bool) and isinstance(second, bool):
        return first == second
    if _key(first) == _key(second):
        return True
    stack = ctx.stack(cell)
    if stack is None:
        return False
    sections = [child.point[-1] for child in stack if child.is_section]
    for description in (first, second):
        if isinstance(description, bool):
            continue
        for run in description:
            for written, bound in ((run.lower, run.lower_bound), (run.upper, run.upper_bound)):
                if written is None:
                    continue
                if bound is None:
                    return False  # pragma: no cover
                value = ctx.value(bound, cell)
                if value is None or not any(compare_real(value, section) == 0 for section in sections):
                    return False
    for child in stack:
        one, other = _inner_at(first, child, cell, ctx), _inner_at(second, child, cell, ctx)
        if one is None or other is None:
            return False
        if child.level >= ctx.last:
            if not (isinstance(one, bool) and isinstance(other, bool)) or one != other:
                return False
        elif not _same_over(one, other, child, ctx):
            return False
    return True


def _is_zero(gap: Expr) -> Callable[[], Optional[bool]]:
    def decide() -> Optional[bool]:
        return gap.is_zero
    return decide


def _specialized(description: _Description, x: Symbol, value: Expr, own: bool) -> Optional[_Description]:
    """The description at ``x = value``, a point of the closure of the
    cell it was made on: the bounds are continuous functions there when
    they are written explicitly and stay finite, a run whose bounds meet
    is a point when both are closed and empty otherwise. ``None`` when
    this is not decided. The index of an :class:`IndexedRoot` is that of
    the root on the cell, not at its boundary, where roots may meet: such
    a bound is specialized on its ``own`` cell only. The meanings of the
    bounds are kept: they do not depend on how the bounds are written."""
    if isinstance(description, bool):
        return description
    runs: list[_Run] = []
    for run in description:
        ends: list[Optional[Expr]] = []
        for end in (run.lower, run.upper):
            if end is None:
                ends.append(None)
                continue
            if not own and end.has(IndexedRoot) and end.has(x):
                return None
            moved = end.subs(x, value)
            if not isinstance(moved, Expr):
                return None  # pragma: no cover
            if moved.has(NaN, ComplexInfinity, Infinity, NegativeInfinity) or moved.is_extended_real is False:
                return None
            ends.append(moved)
        lower, upper = ends
        upper_bound = run.upper_bound
        inner = _specialized(run.inner, x, value, own)
        if inner is None:
            return None
        if lower is not None and upper is not None and lower != upper:
            gap = upper - lower
            if not gap.free_symbols:
                met = attempt(_is_zero(gap), _PROOF_SECONDS, native=True)
                if met is None:
                    return None
                if met:
                    upper, upper_bound = lower, run.lower_bound
        if lower is not None and lower == upper and not (run.lower_closed and run.upper_closed):
            continue
        if inner is False:
            continue
        moved_run = _Run(lower, run.lower_closed, upper, run.upper_closed, inner, run.lower_bound, upper_bound)
        # two branches which meet at the boundary give one point
        if moved_run.point and any(moved_run.key() == other.key() for other in runs):
            continue
        runs.append(moved_run)
    return runs if runs else False


def _stack(ctx: _Context, parent: CADCell, level: int) -> _Description:
    """The description of the true cells over ``parent`` (the cells of
    ``level`` and above)."""
    cad = ctx.cad
    gens = cad.gens[:level]
    x = _symbol(gens[-1])
    cells = ctx.children.get(parent, [])
    descriptions: list[_Description] = []
    for cell in cells:
        if cell in ctx.truth:
            # a cell of the last level, or one which a partial decomposition
            # did not lift: the formula has one truth value over it
            descriptions.append(ctx.truth[cell])
        else:
            descriptions.append(_stack(ctx, cell, level + 1))
    if all(d is False for d in descriptions):
        return False
    roots = _root_sequence(parent, cad.projection[level - 1], gens)
    functions: dict[int, tuple[Expr, _Bound]] = {}

    def bound(position: int) -> tuple[Expr, _Bound]:
        # the section at ``position`` of the stack (the odd positions, from 0)
        if position not in functions:
            functions[position] = _root_function(roots[(position - 1)//2], parent, gens, cad.projection, ctx.radicals)
        return functions[position]

    # a section whose description is that of a neighbour, its bounds taken
    # over the section, joins it: the closed disc is one run, not an open
    # one and two points
    keys = [_key(d) for d in descriptions]
    for i, cell in enumerate(cells):
        if not cell.is_section or descriptions[i] is False:
            continue
        for j in (i - 1, i + 1):
            if 0 <= j < len(cells) and descriptions[j] is not False and keys[j] != keys[i] \
                    and _same_over(descriptions[j], descriptions[i], cell, ctx):
                descriptions[i], keys[i] = descriptions[j], keys[j]
                break
    runs: list[_Run] = []
    i = 0
    while i < len(cells):
        if descriptions[i] is False:
            i += 1
            continue
        j = i
        while j + 1 < len(cells) and keys[j + 1] == keys[i]:
            j += 1
        inner = descriptions[i]
        if i == j and cells[i].is_section:
            value, meaning = bound(i)
            # at a number, the higher bounds are written there
            if value.is_number and not value.has(IndexedRoot):
                at_value = _specialized(inner, x, value, True)
                inner = inner if at_value is None else at_value
            runs.append(_Run(value, True, value, True, inner, meaning, meaning))
        else:
            lower: Optional[Expr] = None
            upper: Optional[Expr] = None
            lower_bound: Optional[_Bound] = None
            upper_bound: Optional[_Bound] = None
            if cells[i].is_section or i > 0:
                lower, lower_bound = bound(i if cells[i].is_section else i - 1)
            if cells[j].is_section or j + 1 < len(cells):
                upper, upper_bound = bound(j if cells[j].is_section else j + 1)
            runs.append(_Run(lower, cells[i].is_section, upper, cells[j].is_section, inner, lower_bound,
                             upper_bound))
        i = j + 1
    if len(runs) == 1 and runs[0].lower is None and runs[0].upper is None and runs[0].inner is True:
        return True
    return runs


def _formula(description: _Description, gens: Sequence[Symbol], level: int) -> Boolean:
    if isinstance(description, bool):
        return true if description else false
    x = gens[level - 1]
    parts: list[Boolean] = []
    for run in description:
        conditions: list[Boolean] = []
        if run.point:
            assert run.lower is not None
            conditions.append(eq(x, run.lower))
        else:
            if run.lower is not None:
                conditions.append(ge(x, run.lower) if run.lower_closed else gt(x, run.lower))
            if run.upper is not None:
                conditions.append(le(x, run.upper) if run.upper_closed else lt(x, run.upper))
        parts.append(and_(*conditions, _formula(run.inner, gens, level + 1)))
    return or_(*parts)


def cylindrical_formula(formula: BooleanLike, gens: Sequence[Symbol], quantifiers: QuantifierSpec = (),
                        method: Optional[str] = None, partial: bool = True, radicals: bool = False) -> Boolean:
    """A cylindrical description of the set of the real points
    ``gens`` at which the formula (with its ``quantifiers``, over other
    variables) holds: a disjunction of conjunctions which bound the first
    variable by numbers, the second by root functions of the first, and so
    on; ``true`` for the whole space and ``false`` for the empty set. The
    counterpart of Mathematica's ``CylindricalDecomposition``. A root
    function of degree above two is an :class:`IndexedRoot`, or with
    ``radicals=True`` radicals where :func:`cylindrical_cases` explains.

    Examples
    ========

    >>> from sympy_extras.core import symbols, Eq
    >>> from sympy_extras.polys.cad.cylindrical import cylindrical_formula
    >>> x, y, z = symbols('x y z')
    >>> cylindrical_formula(x**2 + y**2 < 1, [x, y])
    (x > -1) & (x < 1) & (y < sqrt(1 - x**2)) & (y > -sqrt(1 - x**2))
    >>> cylindrical_formula((x**2 + y**2 <= 1) & (y >= x), [x, y])
    ((y >= x) & (x <= sqrt(2)/2) & (x > -sqrt(2)/2) & (y <= sqrt(1 - x**2))) | ((x >= -1) & (x <= -sqrt(2)/2) & (y <= sqrt(1 - x**2)) & (y >= -sqrt(1 - x**2)))

    The example of sympy-extras#9, whose solution set the signs of the
    projection factors do not describe:

    >>> cylindrical_formula(Eq(z**2, x) & (z > y), [x, y], [('exists', z)])
    (x >= 0) & (y < sqrt(x))

    A bound which is not a root of a polynomial of degree two (at ``x = 2``
    the cubic has the roots -2 and 1, the second one double):

    >>> cylindrical_formula((y**3 - 3*y + x > 0) & (x > 1), [x, y])
    (Eq(x, 2) & ((y > 1) | ((y > -2) & (y < 1)))) | ((x > 2) & (y > IndexedRoot(x + y**3 - 3*y, y, 0))) | ((x > 1) & (x < 2) & ((y > IndexedRoot(x + y**3 - 3*y, y, 2)) | ((y > IndexedRoot(x + y**3 - 3*y, y, 0)) & (y < IndexedRoot(x + y**3 - 3*y, y, 1)))))
    """
    free, description = _description(formula, gens, quantifiers, method, partial, radicals)
    return _formula(description, free, 1)


def _description(formula: BooleanLike, gens: Sequence[Symbol], quantifiers: QuantifierSpec,
                 method: Optional[str], partial: bool = True, radicals: bool = False
                 ) -> tuple[list[Symbol], _Description]:
    variables = [_symbol(g) for g in gens]
    # a cell over which the formula has one truth value is not lifted: the
    # description of the stack over it is that truth value
    cad, free, _, cells = _truth_values(formula, variables, quantifiers, method, partial, 'both')
    if not free:
        raise ValueError("the formula has no free variable among %s" % (variables,))
    return free, _described(cad, len(free), cells, radicals)


def _described(cad: CAD, last: int, cells: Sequence[CellTruth], radicals: bool = False) -> _Description:
    """The description of the true cells of the space of the first
    ``last`` variables of a decomposition."""
    ctx = _Context(cad, {cell: value for cell, value in cells}, last, None, radicals)
    return _stack(ctx, ctx.root, 1)


def described_by_root_functions(cad: CAD, free: Sequence[Symbol], cells: Sequence[CellTruth]) -> Boolean:
    """The cylindrical formula of the true ``cells`` of the space of the
    ``free`` variables of a decomposition (for
    :func:`~sympy_extras.polys.cad.qe.quantifier_elimination`, when the
    signs of the projection factors do not describe them)."""
    return _formula(_described(cad, len(free), cells), free, 1)


def _isolated(description: _Description, gens: Sequence[Symbol]) -> tuple[list[tuple[Expr, ...]], _Description]:
    """The points of the description whose coordinates are all numbers,
    and the description without them."""
    if isinstance(description, bool):
        return ([()] if description else []), False
    points: list[tuple[Expr, ...]] = []
    rest: list[_Run] = []
    for run in description:
        if run.point and run.lower is not None and run.lower.is_number and run.inner is not True:
            inner = _specialized(run.inner, gens[0], run.lower, True)
            if inner is not None and _all_points(inner):
                points.extend((run.lower,) + tail for tail in _points(inner, gens[1:]))
                continue
        rest.append(run)
    return points, (rest if rest else False)


def _all_points(description: _Description) -> bool:
    if isinstance(description, bool):
        return description
    return all(run.point and run.lower is not None and run.lower.is_number and _all_points(run.inner)
               for run in description)


def _points(description: _Description, gens: Sequence[Symbol]) -> list[tuple[Expr, ...]]:
    """The points of a description whose runs are all points: a coordinate
    is a function of the ones before, whose values are put in it. A
    description ``True`` before the last variable leaves the variables
    after it free: they stand for themselves (``x = 0`` then ``True`` of
    ``(x, y)`` is ``(0, y)``, not the point ``(0,)``)."""
    if isinstance(description, bool):
        return [tuple(gens)]
    found: list[tuple[Expr, ...]] = []
    for run in description:
        value = run.lower
        assert value is not None
        for tail in _points(run.inner, gens[1:]):
            moved: list[Expr] = []
            for coordinate in tail:
                substituted = coordinate.subs(gens[0], value)
                if not isinstance(substituted, Expr):
                    raise TypeError("expected an expression, got %s" % (substituted,))  # pragma: no cover
                moved.append(substituted)
            found.append((value,) + tuple(moved))
    return found


def _space(n: int) -> Set:
    return product_set(*[Reals]*n)


def cylindrical_set(formula: BooleanLike, gens: Sequence[Symbol], method: Optional[str] = None,
                    partial: bool = True, quantifiers: QuantifierSpec = (), radicals: bool = False) -> Set:
    """The set of the real points ``gens`` at which the formula holds:
    its isolated points with algebraic coordinates as a finite set, and
    the rest as a condition set with the cylindrical description of
    :func:`cylindrical_formula`. The first symbols of ``gens`` may be
    parameters of a problem in the others: the description bounds them
    first. The other variables of the formula are bound by
    ``quantifiers``, as in :func:`cylindrical_formula`.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.polys.cad.cylindrical import cylindrical_set
    >>> x, y = symbols('x y')
    >>> cylindrical_set((x**2 + y**2 <= 1) & (x + y >= 1), [x, y])
    ConditionSet((x, y), (x >= 0) & (x <= 1) & (y >= 1 - x) & (y <= sqrt(1 - x**2)), ProductSet(Reals, Reals))
    >>> cylindrical_set((x**2 + y**2)*((x - 3)**2 + y**2 - 1) <= 0, [x, y])
    Union(ConditionSet((x, y), (x >= 2) & (x <= 4) & (y <= sqrt(-x**2 + 6*x - 8)) & (y >= -sqrt(-x**2 + 6*x - 8)), ProductSet(Reals, Reals)), {(0, 0)})
    >>> cylindrical_set(x**2 + y**2 < 0, [x, y])
    EmptySet
    """
    free, description = _description(formula, gens, quantifiers, method, partial, radicals)
    space = _space(len(free))
    if description is True:
        return space
    points, rest = _isolated(description, free)
    finite: Set = point_set(*[Tuple(*point) for point in points]) if points else EmptySet
    if rest is False:
        return finite
    region = condition_set(Tuple(*free), _formula(rest, free, 1), space)
    return union(finite, region) if points else region


def _as_set(description: _Description, gens: Sequence[Symbol]) -> Set:
    """The set of the points ``gens`` of a description: a finite set when
    every coordinate is given, a union of intervals for one variable, a
    condition set otherwise."""
    space: Set = Reals if len(gens) == 1 else _space(len(gens))
    if isinstance(description, bool):
        return space if description else EmptySet
    if _every_run_is_a_point(description):
        points = _points(description, gens)
        if len(gens) == 1:
            return finite_set(*[point[0] for point in points])
        return point_set(*[Tuple(*point) for point in points])
    if len(gens) == 1:
        pieces: list[Set] = []
        for run in description:
            if run.point:
                assert run.lower is not None
                pieces.append(finite_set(run.lower))
            else:
                pieces.append(interval(-oo if run.lower is None else run.lower,
                                       oo if run.upper is None else run.upper,
                                       not run.lower_closed, not run.upper_closed))
        return union(*pieces)
    return condition_set(Tuple(*gens), _formula(description, gens, 1), space)


def _every_run_is_a_point(description: _Description) -> bool:
    if isinstance(description, bool):
        return description
    return all(run.point and _every_run_is_a_point(run.inner) for run in description)


def _parameter_cells(ctx: _Context, k: int) -> list[tuple[CADCell, _Description]]:
    """The cells of the space of the first ``k`` variables (the
    parameters), in lexicographic order, with the descriptions of the
    solutions over them; a cell over which the formula has one truth
    value is lifted to that level when its stacks can be built, and stands
    for the cells over it otherwise."""
    found: list[tuple[CADCell, _Description]] = []

    def walk(cell: CADCell, value: Optional[bool]) -> None:
        if value is None and cell in ctx.truth:
            value = ctx.truth[cell]
        if cell.level == k:
            found.append((cell, _stack(ctx, cell, k + 1) if value is None else value))
            return
        stack = ctx.stack(cell)
        if stack is None:
            if value is None:
                raise ValueError("a stack of the decomposition is missing")  # pragma: no cover
            found.append((cell, value))
            return
        for child in stack:
            walk(child, value)

    walk(ctx.root, None)
    return found


class _Group:
    """Cells of the space of the parameters with one description of the
    solutions: the one of ``home``, valid on the others."""

    __slots__ = ('home', 'description', 'members')

    def __init__(self, home: CADCell, description: _Description) -> None:
        self.home = home
        self.description = description
        self.members: list[CADCell] = [home]


def _groups(ctx: _Context, cells: Sequence[tuple[CADCell, _Description]], k: int) -> list[_Group]:
    """The cells with solutions grouped by their descriptions: first those
    written alike, then a cell of a lower dimension joins a group of a
    higher dimension (or a larger one) whose description is the same over
    it (:func:`_same_over`): the solutions ``(-b +- sqrt(b**2 - 4*a*c))/(2*a)``
    of ``a*x**2 + b*x + c = 0`` are those of ``b = 0`` too, and of ``b = c
    = 0``, while at ``a = 0`` the formula is not defined and the case
    stays."""
    by_key: dict[_Key, _Group] = {}
    groups: list[_Group] = []
    for cell, description in cells:
        if description is False:
            continue
        key = _key(description)
        group = by_key.get(key)
        if group is None:
            group = by_key[key] = _Group(cell, description)
            groups.append(group)
        else:
            group.members.append(cell)
            if cell.dimension > group.home.dimension:
                group.home = cell
    description_of = {cell: description for cell, description in cells}
    # the groups of the highest dimensions first, the largest of them first:
    # a cell joins the first one whose description is valid on it; the
    # order changes as the groups grow, and the rounds go on while cells move
    for _ in range(_ROUNDS):
        groups.sort(key=lambda g: (-g.home.dimension, -len(g.members)))
        moved = False
        for position, group in enumerate(groups):
            for cell in list(group.members):
                if cell.level != k:
                    continue
                for other in groups[:position]:
                    if other.members and _same_over(other.description, description_of[cell], cell, ctx):
                        group.members.remove(cell)
                        other.members.append(cell)
                        moved = True
                        break
        groups = [group for group in groups if group.members]
        for group in groups:
            if group.home not in group.members:
                group.home = max(group.members, key=lambda cell: cell.dimension)
                group.description = description_of[group.home]
        if not moved:
            break
    return groups


#: the rounds of the grouping of the cells (:func:`_groups`)
_ROUNDS = 4


def _constant_values(ctx: _Context, cell: CADCell, names: Sequence[Symbol]) -> dict[Symbol, Expr]:
    """The parameters which are constant on the cell (its sections whose
    root functions are numbers), with their values."""
    values: dict[Symbol, Expr] = {}
    current: Optional[CADCell] = cell
    while current is not None and current.parent is not None:
        if current.is_section:
            level = current.level
            gens = ctx.cad.gens[:level]
            for root in _root_sequence(current.parent, ctx.cad.projection[level - 1], gens):
                if compare_real(root.value, current.point[-1]) == 0:
                    value = _root_function(root, current.parent, gens, ctx.cad.projection, ctx.radicals)[0]
                    if not value.free_symbols:
                        values[names[level - 1]] = value
                    break
        current = current.parent
    return values


def _atoms(formula: Boolean) -> list[Boolean]:
    if isinstance(formula, (And, Or, Not)):
        found: list[Boolean] = []
        for argument in formula.args:
            if isinstance(argument, Boolean):
                found.extend(_atoms(argument))
        return found
    return [] if formula in (true, false) else [formula]


def _cost(formula: Boolean) -> tuple[int, int]:
    """How complicated a condition is: its relations, then the root
    functions in them."""
    atoms = _atoms(formula)
    return len(atoms), sum(1 for atom in atoms if atom.has(IndexedRoot))


def _solved(formula: Boolean) -> Boolean:
    """The relations of a polynomial of degree one in one symbol solved
    for it: ``a + 1 > 0`` is ``a > -1``."""
    if isinstance(formula, And):
        return and_(*[_solved(a) for a in formula.args if isinstance(a, Boolean)])
    if isinstance(formula, Or):
        return or_(*[_solved(a) for a in formula.args if isinstance(a, Boolean)])
    if not isinstance(formula, Relational) or formula.rhs != 0:
        return formula
    symbols = formula.lhs.free_symbols
    if len(symbols) != 1:
        return formula
    [s] = symbols
    if not isinstance(s, Symbol):
        return formula  # pragma: no cover
    poly = Poly(formula.lhs, s)
    if poly.degree() != 1:
        return formula
    slope, offset = poly.all_coeffs()
    if not isinstance(slope, Rational):
        return formula  # pragma: no cover
    value = -offset/slope
    relation = _RELATIONS[formula.rel_op] if slope > 0 else _REVERSED[formula.rel_op]
    return relation(s, value)


_RELATIONS: dict[str, Callable[[Expr, Expr], Boolean]] = {
    '==': eq, '!=': ne, '<': lt, '<=': le, '>': gt, '>=': ge}
_REVERSED: dict[str, Callable[[Expr, Expr], Boolean]] = {
    '==': eq, '!=': ne, '<': gt, '<=': ge, '>': lt, '>=': le}


def _condition(ctx: _Context, members: set[CADCell], cells: Sequence[tuple[CADCell, _Description]],
               names: Sequence[Symbol]) -> Boolean:
    """The condition on the parameters of a case, true on the cells
    ``members`` and false on the others: the cylindrical description of
    the cells (the parameters bounded one after the other by root
    functions), or the sign conditions on the projection factors of the
    parameters which hold there (prime implicants, a minimum cover,
    :func:`~sympy_extras.polys.cad.qe._sign_formula`), whichever has
    fewer relations, then fewer root functions; the cylindrical one,
    solved for the parameters, when they tie (``a < -3*2**(1/3)/2``
    rather than ``4*a**3 + 27 < 0``)."""
    k = len(names)
    truth = [(cell, cell in members) for cell, _ in cells]
    region = _Context(ctx.cad, dict(truth), k, ctx.children, ctx.radicals)
    candidates: list[Boolean] = [_formula(_stack(region, region.root, 1), names, 1)]
    if all(cell.level == k for cell, _ in cells):
        signs = _sign_formula(ctx.cad, truth, k)
        if signs is not None:
            candidates.append(_solved(signs))
    return min(candidates, key=_cost)


def _decomposed(formula: BooleanLike, parameters: Sequence[Symbol], unknowns: Sequence[Symbol],
                method: Optional[str], partial: bool, quantifiers: QuantifierSpec, radicals: bool = False
                ) -> tuple[list[Symbol], list[Symbol], _Context]:
    """The parameters, the unknowns and the (partial) decomposition of
    their space, the parameters first."""
    names = [_symbol(p) for p in parameters]
    variables = [_symbol(u) for u in unknowns]
    if not variables:
        raise ValueError("no unknown")
    gens = names + variables
    cad, free, _, truth_values = _truth_values(formula, gens, quantifiers, method, partial, 'both')
    if free != gens:
        raise ValueError("the parameters and the unknowns are the symbols of the formula")  # pragma: no cover
    return names, variables, _Context(cad, {cell: value for cell, value in truth_values}, len(gens), None, radicals)


def cylindrical_cases(formula: BooleanLike, parameters: Sequence[Symbol], unknowns: Sequence[Symbol],
                      method: Optional[str] = None, partial: bool = True,
                      quantifiers: QuantifierSpec = (), radicals: bool = False) -> list[CylindricalCase]:
    """The real solutions in the ``unknowns`` of a formula in polynomial
    relations, for every real value of its ``parameters``: pairs of a
    condition on the parameters and of the set of the solutions under it,
    in terms of the parameters. The conditions exclude each other; the
    values of the parameters for which there is no solution are in no
    pair.

    The cases are those of the cells of a cylindrical decomposition of
    the space of the parameters (the parameters first), grouped: the
    cells whose solutions are written alike, and a cell of lower dimension
    on which the solutions of a group are valid (their formulas defined
    and equal to its own solutions, :func:`_same_over`) with that group.
    The values of the parameters at which the formulas of a group are not
    defined are cases of their own (``a = 0`` for ``a*x**2 + x + 1``).
    The condition of a case is the shorter of the cylindrical description
    of its cells and of a formula in the signs of the projection factors
    of the parameters (:func:`_condition`). Where all the parameters are
    numbers (an isolated case) the solutions are numbers, in radicals when
    their minimal polynomials allow. Elsewhere a root of a polynomial of
    degree one or two in the unknown is written by radicals, one of a
    higher degree as an :class:`IndexedRoot` (Mathematica's ``Root``), or
    with ``radicals=True`` by radicals when the polynomial is ``h(x**m)``
    over the cell with ``h`` of degree one or two (Cardano's formulas are
    not used); a root which is 0 on a whole cell is 0.

    Examples
    ========

    >>> from sympy_extras.core import symbols, Eq
    >>> from sympy_extras.polys.cad.cylindrical import cylindrical_cases
    >>> a, b, c, x = symbols('a b c x')
    >>> cylindrical_cases(Eq(x**2, a), [a], [x])
    [(a >= 0, {-sqrt(a), sqrt(a)})]
    >>> cylindrical_cases(x**2 <= a, [a], [x])
    [(a >= 0, Interval(-sqrt(a), sqrt(a)))]
    >>> cylindrical_cases(Eq(a*x, 1), [a], [x])
    [(Ne(a, 0), {1/a})]

    The quadratic formula holds where the discriminant is not negative,
    for ``b = 0`` too, but not at ``a = 0``:

    >>> for case in cylindrical_cases(Eq(a*x**2 + b*x + c, 0), [a, b, c], [x]):
    ...     print(case)
    (Ne(a, 0) & (4*a*c - b**2 <= 0), {(-b - sqrt(-4*a*c + b**2))/(2*a), (-b + sqrt(-4*a*c + b**2))/(2*a)})
    (Eq(a, 0) & Ne(b, 0), {-c/b})
    (Eq(a, 0) & Eq(b, 0) & Eq(c, 0), Reals)

    With ``quantifiers`` over other variables of the formula (the values
    ``t`` taken by ``y**2 + a*y`` for each ``a``):

    >>> t, y = symbols('t y')
    >>> cylindrical_cases(Eq(y**2 + a*y, t), [a], [t], quantifiers=[('exists', y)])
    [(True, Interval(-a**2/4, oo))]

    The real cube root, as an :class:`IndexedRoot` and by radicals:

    >>> cylindrical_cases(Eq(x**3, a), [a], [x])
    [(True, {IndexedRoot(a - x**3, x, 0)})]
    >>> cylindrical_cases(Eq(x**3, a), [a], [x], radicals=True)
    [(a <= 0, {-(-a)**(1/3)}), (a > 0, {a**(1/3)})]
    >>> cylindrical_cases(Eq(x**4 + a*x**2 + 1, 0), [a], [x], radicals=True)
    [(a <= -2, {-sqrt(-a/2 - sqrt(a**2 - 4)/2), sqrt(-a/2 - sqrt(a**2 - 4)/2), -sqrt(-a/2 + sqrt(a**2 - 4)/2), sqrt(-a/2 + sqrt(a**2 - 4)/2)})]
    """
    names, variables, ctx = _decomposed(formula, parameters, unknowns, method, partial, quantifiers, radicals)
    if not names:
        found = _as_set(_stack(ctx, ctx.root, 1), variables)
        return [] if found is EmptySet else [(true, found)]
    k = len(names)
    cells = _parameter_cells(ctx, k)
    groups = _groups(ctx, cells, k)
    # the sets of the groups, the constant parameters of all their cells put in
    solutions: list[Set] = []
    for group in groups:
        description: Optional[_Description] = group.description
        shared: Optional[dict[Symbol, Expr]] = None
        for cell in group.members:
            values = _constant_values(ctx, cell, names)
            shared = values if shared is None else {s: v for s, v in shared.items() if values.get(s) == v}
        for name, value in (shared or {}).items():
            if description is not None:
                description = _specialized(description, name, value, True)
        solutions.append(_as_set(group.description if description is None else description, variables))
    # the groups with one set of solutions are one group
    joined: list[tuple[set[CADCell], Set]] = []
    for group, found in zip(groups, solutions):
        for members, same in joined:
            if same == found:
                members.update(group.members)
                break
        else:
            joined.append((set(group.members), found))
    position = {cell: i for i, (cell, _) in enumerate(cells)}
    joined.sort(key=lambda item: min(position[cell] for cell in item[0]))
    return [(_condition(ctx, members, cells, names), found) for members, found in joined]


def _count_points(description: _Description, level: int, last: int) -> Optional[int]:
    """The number of points which a description of the stack of
    ``level`` gives, ``None`` when they are infinitely many."""
    if isinstance(description, bool):
        if not description:
            return 0
        return 1 if level > last else None
    total = 0
    for run in description:
        if not run.point:
            return None
        found = _count_points(run.inner, level + 1, last)
        if found is None:
            return None
        total += found
    return total


def cylindrical_counts(formula: BooleanLike, parameters: Sequence[Symbol], unknowns: Sequence[Symbol],
                       method: Optional[str] = None, partial: bool = True,
                       quantifiers: QuantifierSpec = ()) -> list[tuple[Boolean, Optional[int]]]:
    """The number of distinct real solutions in the ``unknowns`` of a
    formula in polynomial relations for every real value of its
    ``parameters``: pairs of a condition on the parameters and of the
    count (``None`` for infinitely many), in increasing order of the
    counts (``None`` last). The conditions exclude each other and cover
    the space of the parameters: the count 0 is a case too. They are
    written as in :func:`cylindrical_cases`.

    Examples
    ========

    >>> from sympy_extras.core import symbols, Eq
    >>> from sympy_extras.polys.cad.cylindrical import cylindrical_counts
    >>> a, b, x, y = symbols('a b x y')
    >>> cylindrical_counts(Eq(x**3 - 3*x, a), [a], [x])
    [((a > 2) | (a < -2), 1), (Eq(a, -2) | Eq(a, 2), 2), ((a > -2) & (a < 2), 3)]
    >>> cylindrical_counts(Eq(x**2 + y**2, 1) & Eq(y, a*x + b), [a, b], [x, y])
    [(a**2 - b**2 + 1 < 0, 0), (Eq(a**2 - b**2 + 1, 0), 1), (a**2 - b**2 + 1 > 0, 2)]
    """
    names, variables, ctx = _decomposed(formula, parameters, unknowns, method, partial, quantifiers)
    k = len(names)
    if not names:
        return [(true, _count_points(_stack(ctx, ctx.root, 1), 1, ctx.last))]
    cells = _parameter_cells(ctx, k)
    by_count: dict[Optional[int], set[CADCell]] = {}
    for cell, description in cells:
        # (a cell of a lower level with one truth value stands for the cells over it)
        by_count.setdefault(_count_points(description, k + 1, ctx.last), set()).add(cell)
    order = sorted(by_count, key=lambda n: (n is None, -1 if n is None else n))
    return [(_condition(ctx, by_count[n], cells, names), n) for n in order]
