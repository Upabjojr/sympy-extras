r"""Complex roots of polynomials with rational coefficients as nodes of the
core: SymPy's ``CRootOf``, ported.

``ComplexRootOf(f, k)`` is the ``k``-th root, from 0, of the univariate
polynomial ``f`` with rational coefficients, in SymPy's order of the roots
(the order of ``CRootOf``, which SymPy's ``Poly.all_roots`` follows):

* the real roots first, in increasing order;
* then the roots which are not real, the irreducible factors one after
  the other (in the order of SymPy's ``ordered``: smaller expressions
  first, then ``default_sort_key``), and the roots of one factor in the
  order of SymPy's isolating rectangles: the root below the real axis
  just before its conjugate, the pairs by the lower left corners of the
  rectangles of the roots above the axis;
* a root of multiplicity ``m`` is counted ``m`` times.

**The rectangles.** SymPy isolates the roots above the real axis by the
bisection of Collins and Krandick [CK]_: the rectangle $[-B, B] \times
[0, B]$, $B = 2 \max_i |a_i/a_n|$, is cut in two halves across its longer
side (vertically when it is wider than high), the halves holding roots
are cut again, and a half holding one root is that root's rectangle. A
root on a vertical cut belongs to the right half, a root on a horizontal
cut to the lower half (SymPy's winding numbers exclude the southern and
eastern edges). The rectangles depend only on which half each root lies
in, so that they are found here from exact isolating regions
(:class:`~sympy_extras.polys.numberfields.qqbar.Algebraic`) instead of
SymPy's winding numbers: a region is refined until it lies on one side of
the cut, and a root on the cut line itself is recognised exactly, as a
real root of $\gcd(\operatorname{Re} f(c + i y), \operatorname{Im} f(c +
i y))$ (or of $f(t + i c)$ for a horizontal cut) whose point lies in the
region of the root.

:class:`ComplexRootOf` is the node, which never evaluates; :func:`rootof`
is the evaluating function, as SymPy's constructor: a root of a linear
factor is a rational number, a root of a quadratic factor or of a
binomial is written in radicals with ``radicals=True`` (SymPy's
``_roots_trivial``), and any other root is the node of its irreducible
factor (primitive, positive leading coefficient) with its index among the
roots of that factor, times the integer basis of the factor which
``rootof`` of the factor takes out: a root has one form, whichever
polynomial it is taken from (SymPy takes out the basis of the polynomial
given only, see docs/conventions.md). :func:`all_roots` and :func:`real_roots` list the
roots as SymPy's ``Poly.all_roots`` and ``Poly.real_roots`` do. The
numerical value of a node is that of its algebraic number
(:func:`algebraic_number`), refined exactly to any precision; a root on
the imaginary axis has a real part which is exactly zero.

**Algebraic coefficients.** The coefficients of the polynomial may be
algebraic numbers written with ``I``, radicals and ``CRootOf`` nodes
(SymPy's ``CRootOf`` refuses them; its ``Poly.all_roots`` over an
algebraic field lists them): they are elements of their number field
(:class:`~sympy_extras.polys.numberfieldpolys.NumberField`, an
:class:`~sympy_extras.polys.domains.algebraicfield.AlgebraicField` whose
generator is the ``CRootOf`` node itself when it is the only atom, exact
arithmetic). The roots are those of the norm $N(f)$ (the resultant with
the minimal polynomial of the generator, SymPy's ``lift``) which are roots
of $f$, in the order of the roots of the norm, each at its first place
with its multiplicity in $f$ (SymPy's ``_get_roots_alg``). Which roots of
an irreducible factor $g$ of the norm are roots of a square-free factor
$q$ of $f$ is decided exactly: $\gcd(q, g)$ over the field has that many
roots, and the others are excluded by the value of the gcd on their
isolating regions in rational interval arithmetic (SymPy evaluates $q$
numerically at the roots of the norm).

The module is native: it imports no SymPy. Its classes and functions are
a port of SymPy's ``sympy.polys.rootoftools`` (``ComplexRootOf``: the
order of the roots, the normalisation of the polynomial, the trivial
roots, the roots over an algebraic field) and of the bisection order of
``dup_isolate_complex_roots_sqf`` (``sympy.polys.rootisolation``);
:mod:`sympy_extras.interop` converts the node to and from SymPy's
``CRootOf`` (a node with algebraic coefficients to SymPy's ``CRootOf`` of
the minimal polynomial of the root).

Examples
========

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.polys.complexrootof import ComplexRootOf, rootof, all_roots
>>> x = Symbol('x')
>>> r = rootof(x**5 - x - 1, 2); r
CRootOf(x**5 - x - 1, 2)
>>> r.evalf(10), r.is_real
(-0.7648844336 + 0.352471546*I, False)
>>> all_roots(x**3 - 2)
[2**(1/3), -2**(1/3)/2 - 2**(1/3)*sqrt(3)*I/2, -2**(1/3)/2 + 2**(1/3)*sqrt(3)*I/2]
>>> all_roots((x**2 + 1)*(x**2 + 4), radicals=False)
[CRootOf(x**2 + 1, 0), CRootOf(x**2 + 1, 1), 2*CRootOf(x**2 + 1, 0), 2*CRootOf(x**2 + 1, 1)]
>>> ComplexRootOf(x**2 + 4, 1).evalf()
2.0*I
>>> y = Symbol('y')
>>> all_roots(x**2 - ComplexRootOf(y**3 - y - 1, 0))
[CRootOf(x**6 - x**2 - 1, 0), CRootOf(x**6 - x**2 - 1, 1)]

References
==========

.. [CK] G. E. Collins, W. Krandick, *An efficient algorithm for infallible
   polynomial complex root isolation*, ISSAC '92, 189-194.
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/polys/rootoftools.py (ComplexRootOf), sympy/polys/rootisolation.py
# (dup_isolate_complex_roots_sqf: the bisection order) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: an unevaluating node ComplexRootOf and the evaluating function rootof; the
# rectangles of the bisection found from exact isolating regions (qqbar.Algebraic), not from
# SymPy's winding numbers; numerical values by exact refinement; the roots over an algebraic
# field (_get_roots_alg) selected exactly, not numerically, and for CRootOf too.
# ---------------------------------------------------------------------
from __future__ import annotations

from collections import OrderedDict
from fractions import Fraction
from typing import Final, Optional, Sequence, Union

import mpmath

from sympy_extras.core.parameters import evaluating
from sympy_extras.core._precision import working_precision

from sympy_extras.core.basic import Basic, NodePrinter, ReplacementRule
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import ImaginaryUnit, Integer, Rational, number_from_fraction
from sympy_extras.core.sorting import SortKey, _nodes
from sympy_extras.core.symbol import Symbol
from sympy_extras.polys.densebasic import dup_from_dict
from sympy_extras.polys.densetools import dup_shift
from sympy_extras.polys.domains import QQ, ZZ
from sympy_extras.polys.domains.algebraicfield import AlgebraicField
from sympy_extras.polys.euclidtools import dup_gcd, dup_qq_gcd
from sympy_extras.polys.factortools import dup_ext_norm, dup_zz_factor
from sympy_extras.polys.numberfieldpolys import NumberField, ext_polys
from sympy_extras.polys.numberfields.qqbar import Algebraic, Box, _box_product, _roots as _unsorted_roots
from sympy_extras.polys.polyerrors import BasePolynomialError, CoercionFailed
from sympy_extras.polys.polyroots import preprocess_roots
from sympy_extras.polys.polytools import Poly
from sympy_extras.polys.rootisolation import Interval, dup_isolate_real_roots_sqf, dup_refine_real_root
from sympy_extras.polys.sqfreetools import dup_sqf_list, dup_sqf_part

__all__ = ['ComplexRootOf', 'CRootOf', 'rootof', 'all_roots', 'real_roots', 'polynomial_roots',
           'algebraic_number', 'root_count', 'complex_rectangles', 'real_roots_indexed']

#: a polynomial with integer coefficients, highest degree first
IntegerPoly = tuple[int, ...]

_ZERO: Final = Fraction(0)


# ---------------------------------------------------------------------------
# The roots on the lines of the cuts

class _LineRoots:
    """The roots of a polynomial on one line: the real roots of the gcd
    ``g`` of the real and imaginary parts of the polynomial along the
    line, as isolating intervals refined on demand."""

    __slots__ = ('_g', '_intervals')

    def __init__(self, g: list[Fraction], intervals: list[Interval]) -> None:
        self._g: Final[list[Fraction]] = g
        self._intervals: list[Interval] = intervals

    @property
    def empty(self) -> bool:
        return not self._intervals

    def refined(self, eps: Fraction) -> list[Interval]:
        """The intervals, narrower than ``eps``."""
        self._intervals = [dup_refine_real_root(self._g, a, b, eps) for a, b in self._intervals]
        return self._intervals


def _line_roots(real: list[Fraction], imaginary: list[Fraction]) -> _LineRoots:
    """The common real roots of ``real`` and ``imaginary`` (dense, highest
    degree first)."""
    g = dup_qq_gcd(_stripped(real), _stripped(imaginary))
    if len(g) < 2:
        return _LineRoots([], [])
    g = dup_sqf_part(g, QQ)
    return _LineRoots(g, dup_isolate_real_roots_sqf(g))


def _stripped(f: list[Fraction]) -> list[Fraction]:
    k = 0
    while k < len(f) and f[k] == 0:
        k += 1
    return f[k:]


def _vertical(f: IntegerPoly, c: Fraction) -> _LineRoots:
    """The roots ``c + i y`` of ``f``, ``y`` real."""
    h = dup_shift([Fraction(a) for a in f], c, QQ)
    n = len(h) - 1
    real: list[Fraction] = []
    imaginary: list[Fraction] = []
    # h(i y) = sum h_k i**k y**k, h_k the coefficient of degree k
    for k in range(n, -1, -1):
        coefficient = h[n - k]
        sign = 1 if k % 4 in (0, 1) else -1
        if k % 2 == 0:
            real.append(sign*coefficient)
            imaginary.append(_ZERO)
        else:
            real.append(_ZERO)
            imaginary.append(sign*coefficient)
    return _line_roots(real, imaginary)


def _horizontal(f: IntegerPoly, c: Fraction) -> _LineRoots:
    """The roots ``t + i c`` of ``f``, ``t`` real."""
    # Horner's rule in t + i c, the coefficients as (real, imaginary)
    re: list[Fraction] = []
    im: list[Fraction] = []
    for a in f:
        # (re + i im)(t + i c): the new coefficient of t**j is the old one
        # of t**(j-1) plus i c times the old one of t**j
        new_re = re + [_ZERO]
        new_im = im + [_ZERO]
        for j in range(len(re)):
            new_re[j + 1] -= c*im[j]
            new_im[j + 1] += c*re[j]
        new_re[-1] += a
        re, im = new_re, new_im
    return _line_roots(re, im)


class _Lines:
    """The roots of an irreducible polynomial on the lines of the cuts,
    computed once per line."""

    __slots__ = ('_f', '_vertical', '_horizontal')

    def __init__(self, f: IntegerPoly) -> None:
        self._f: Final[IntegerPoly] = f
        self._vertical: Final[dict[Fraction, _LineRoots]] = {}
        self._horizontal: Final[dict[Fraction, _LineRoots]] = {}

    def vertical(self, c: Fraction) -> _LineRoots:
        found = self._vertical.get(c)
        if found is None:
            found = _vertical(self._f, c)
            self._vertical[c] = found
        return found

    def horizontal(self, c: Fraction) -> _LineRoots:
        found = self._horizontal.get(c)
        if found is None:
            found = _horizontal(self._f, c)
            self._horizontal[c] = found
        return found


_LINES: OrderedDict[IntegerPoly, _Lines] = OrderedDict()


def _lines(f: IntegerPoly) -> _Lines:
    found = _LINES.get(f)
    if found is None:
        found = _Lines(f)
        _LINES[f] = found
        while len(_LINES) > _KEPT:
            _LINES.popitem(last=False)
    return found


def _finer(eps: Fraction, width: Fraction) -> Fraction:
    """A width for the line roots, below ``eps`` and the width of the
    region they are to fit in."""
    return min(eps, width/4) if width > 0 else eps


def _compare_real_part(z: Algebraic, c: Fraction, eps: Fraction) -> int:
    """The sign of ``re(z) - c`` for a number ``z`` which is not real,
    decided exactly (``eps`` the first width of the regions tried)."""
    lines: Optional[_LineRoots] = None
    while True:
        re_min, re_max, im_min, im_max = z.enclosure(eps)
        if re_max < c:
            return -1
        if re_min > c:
            return 1
        if lines is None:
            lines = _lines(tuple(z.minpoly)).vertical(c)
        if not lines.empty:
            # a root of the minimal polynomial on the line, in the region
            # which isolates z, is z
            for a, b in lines.refined(_finer(eps, im_max - im_min)):
                if im_min <= a and b <= im_max:
                    return 0
        eps = eps/16


def _compare_imaginary_part(z: Algebraic, c: Fraction, eps: Fraction) -> int:
    """The sign of ``im(z) - c``, decided exactly."""
    lines: Optional[_LineRoots] = None
    while True:
        re_min, re_max, im_min, im_max = z.enclosure(eps)
        if im_max < c:
            return -1
        if im_min > c:
            return 1
        if lines is None:
            lines = _lines(tuple(z.minpoly)).horizontal(c)
        if not lines.empty:
            for a, b in lines.refined(_finer(eps, re_max - re_min)):
                if re_min <= a and b <= re_max:
                    return 0
        eps = eps/16


# ---------------------------------------------------------------------------
# SymPy's order of the roots of a square-free polynomial

def _bound(f: Sequence[int]) -> Fraction:
    """SymPy's bound of the isolation: ``2 max |a_i/a_n|``."""
    lc = abs(f[0])
    return 2*max(Fraction(abs(c), lc) for c in f)


#: a cell of the bisection: its lower left and upper right corners and the
#: roots in it
_Cell = tuple[Fraction, Fraction, Fraction, Fraction, list[Algebraic]]


# PORTED FROM SYMPY: sympy/polys/rootisolation.py:dup_isolate_complex_roots_sqf
def complex_rectangles(f: Sequence[int], upper: Sequence[Algebraic]
                       ) -> list[tuple[tuple[Fraction, Fraction, Fraction, Fraction], Algebraic]]:
    """SymPy's isolating rectangles ``(ax, ay, bx, by)`` of the roots above
    the real axis of the square-free ``f`` (integer coefficients, highest
    degree first), in SymPy's order (by the lower left corners), each with
    its root among ``upper`` (all the roots of ``f`` above the axis).

    Examples
    ========

    >>> from fractions import Fraction
    >>> from sympy_extras.polys.numberfields.qqbar import algebraic_roots
    >>> from sympy_extras.polys.complexrootof import complex_rectangles
    >>> f = [1, 0, 6, 0, 4]                       # x**4 + 6*x**2 + 4: roots on the imaginary axis
    >>> upper = [r for r in algebraic_roots(f) if not r.is_real and r.enclosure(Fraction(1))[3] > 0]
    >>> [box for box, _ in complex_rectangles(f, upper)]
    [(Fraction(0, 1), Fraction(0, 1), Fraction(3, 1), Fraction(3, 2)), (Fraction(0, 1), Fraction(3, 2), Fraction(3, 1), Fraction(3, 1))]
    """
    if not upper:
        return []
    B = _bound(f)
    found: list[tuple[tuple[Fraction, Fraction, Fraction, Fraction], Algebraic]] = []
    cells: list[_Cell] = [(-B, _ZERO, B, B, list(upper))]
    first = True
    while cells:
        u, v, s, t, roots = cells.pop()
        if len(roots) == 1 and not first:
            found.append(((u, v, s, t), roots[0]))
            continue
        first = False
        if s - u > t - v:
            x = (u + s)/2
            eps = (s - u)/4
            left = [r for r in roots if _compare_real_part(r, x, eps) < 0]
            right = [r for r in roots if not any(r is l for l in left)]
            if left:
                cells.append((u, v, x, t, left))
            if right:
                cells.append((x, v, s, t, right))
        else:
            y = (v + t)/2
            eps = (t - v)/4
            lower = [r for r in roots if _compare_imaginary_part(r, y, eps) <= 0]
            higher = [r for r in roots if not any(r is l for l in lower)]
            if lower:
                cells.append((u, v, s, y, lower))
            if higher:
                cells.append((u, y, s, t, higher))
    found.sort(key=lambda item: (item[0][0], item[0][1]))
    return found


def _above(z: Algebraic) -> bool:
    """Whether a number which is not real lies above the real axis."""
    eps = Fraction(1)
    while True:
        _, _, im_min, im_max = z.enclosure(eps)
        if im_min > 0:
            return True
        if im_max < 0:
            return False
        eps = eps/16


#: the roots of the irreducible polynomials in SymPy's order, with the
#: number of real roots (the refinements of the regions are kept)
_ROOTS: OrderedDict[IntegerPoly, tuple[int, list[Algebraic]]] = OrderedDict()
_KEPT = 2000


def _irreducible_roots(f: IntegerPoly) -> tuple[int, list[Algebraic]]:
    """The number of real roots and the roots of the irreducible ``f``
    (primitive, positive leading coefficient) in SymPy's order."""
    found = _ROOTS.get(f)
    if found is not None:
        _ROOTS.move_to_end(f)
        return found
    if len(f) == 2:
        result: tuple[int, list[Algebraic]] = (1, [Algebraic.from_rational(Fraction(-f[1], f[0]))])
    else:
        # unsorted: qqbar's order of the complex roots compares their real
        # parts exactly (resultants), which SymPy's order does not need
        reals, others = _unsorted_roots(list(f))
        reals.sort(key=_RealKey)
        upper = [r for r in others if _above(r)]
        ordered: list[Algebraic] = list(reals)
        for _, r in complex_rectangles(f, upper):
            ordered.extend([r.conjugate(), r])
        result = (len(reals), ordered)
    _ROOTS[f] = result
    while len(_ROOTS) > _KEPT:
        _ROOTS.popitem(last=False)
    return result


# ---------------------------------------------------------------------------
# Polynomials

def _integer_coefficients(coefficients: Sequence[Fraction]) -> list[int]:
    """The coefficients times their common denominator."""
    denominator = 1
    for c in coefficients:
        denominator = denominator*c.denominator//_gcd(denominator, c.denominator)
    return [int(c*denominator) for c in coefficients]


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return abs(a)


def _factor_expr(f: IntegerPoly, x: Symbol) -> Expr:
    n = len(f) - 1
    return Poly.from_dict({(n - i,): c for i, c in enumerate(f) if c}, x).as_expr()


# PORTED FROM SYMPY: sympy/polys/rootoftools.py:_pure_factors
def _pure_factors(coefficients: Sequence[Fraction]) -> list[tuple[IntegerPoly, int]]:
    """The irreducible factors over ``ZZ`` (primitive, positive leading
    coefficients) with their multiplicities."""
    _, factors = dup_zz_factor(_integer_coefficients(coefficients), ZZ)
    return [(tuple(g), k) for g, k in factors if len(g) > 1]


#: a root by its irreducible factor and its index among the roots of the factor
_Address = tuple[IntegerPoly, int]


def _factor_key(f: IntegerPoly, x: Symbol) -> tuple[float, SortKey]:
    """SymPy's ``ordered`` of the factors: ``_nodes`` then ``default_sort_key``."""
    e = _factor_expr(f, x)
    return _nodes(e), e.sort_key()


# PORTED FROM SYMPY: sympy/polys/rootoftools.py:ComplexRootOf._all_roots
def _addresses(coefficients: Sequence[Fraction], x: Symbol, real: bool) -> list[_Address]:
    """The roots of the polynomial in SymPy's order, with their
    multiplicities, by their factors and their indices in them: the real
    roots in increasing order, then (without ``real``) the others factor
    by factor in SymPy's order of the factors."""
    factors = _pure_factors(coefficients)
    reals: list[tuple[Algebraic, _Address, int]] = []
    for g, k in factors:
        count, roots = _irreducible_roots(g)
        reals.extend((roots[i], (g, i), k) for i in range(count))
    reals.sort(key=lambda item: _RealKey(item[0]))
    result: list[_Address] = [address for _, address, k in reals for _ in range(k)]
    if real:
        return result
    for g, k in sorted(factors, key=lambda item: _factor_key(item[0], x)):
        count, roots = _irreducible_roots(g)
        for i in range(count, len(roots)):
            result.extend([(g, i)]*k)
    return result


class _RealKey:
    """Sorting key: the order of the real numbers."""

    __slots__ = ('value',)

    def __init__(self, value: Algebraic) -> None:
        self.value: Final[Algebraic] = value

    def __lt__(self, other: _RealKey) -> bool:
        return self.value < other.value


# PORTED FROM SYMPY: sympy/polys/rootoftools.py:ComplexRootOf._roots_trivial
def _trivial(f: IntegerPoly, index: int, x: Symbol, radicals: bool) -> Optional[Expr]:
    """The root of a linear factor, and with ``radicals`` of a quadratic
    one or of a binomial, in radicals (SymPy's ``_roots_trivial``)."""
    if len(f) == 2:
        return number_from_fraction(Fraction(-f[1], f[0]))
    if not radicals:
        return None
    if len(f) == 3 or (sum(1 for c in f if c) == 2 and f[-1] != 0):
        from sympy_extras.polys.roots import _trivial_roots
        found = _trivial_roots(Poly(_factor_expr(f, x), x))
        if found is None or not 0 <= index < len(found):
            return None
        if len(found) <= 2:
            # a quadratic: SymPy's formula lists its roots in the order of the indices
            return found[index]
        # a binomial: the formula lists its roots by their arguments, which is
        # not the order of the indices (the rectangles of the bisection);
        # SymPy's _roots_trivial takes found[index], another root
        # (CRootOf(x**8 + 1, 4, radicals=True) is 0.38 - 0.92*I, the root of
        # index 4 is 0.92 - 0.38*I)
        return _matching_radical(found, _irreducible_roots(f)[1][index])
    return None


def _matching_radical(candidates: Sequence[Expr], z: Algebraic) -> Optional[Expr]:
    """The candidate (exact, distinct roots of the polynomial of ``z``)
    whose value is ``z``: the one nearest to ``z``, nearer than a third of
    the smallest distance between two candidates (``None`` when no
    candidate is so near, or one cannot be evaluated)."""
    from sympy_extras.core.evalf import numeric_value
    prec = 64
    target = _complex_value(z, prec)
    values: list[mpmath.mpc] = []
    for c in candidates:
        v = numeric_value(c, prec)
        if v is None:
            return None
        values.append(v)
    with working_precision(prec):
        gap = min(abs(u - v) for i, u in enumerate(values) for v in values[i + 1:])
        distances = [abs(v - target) for v in values]
        best = min(range(len(values)), key=lambda i: distances[i])
        if not distances[best] < gap/3:
            return None
    return candidates[best]


def _root(address: _Address, x: Symbol, radicals: bool) -> Expr:
    """The root as :func:`rootof` of its irreducible factor gives it: the
    integer basis of the factor taken out too (``rootof(f, k)`` of a
    composite ``f`` takes out that of ``f`` only, and SymPy's node of the
    factor was not the one of ``rootof`` of the factor itself:
    sympy/sympy#32061 FR19, ``CRootOf(x**4 - 32*x**2 + 1280, 0)`` for a
    root of ``(x**4 - 32*x**2 + 1280)*(4*x**5 - ...)`` where ``rootof(x**4
    - 32*x**2 + 1280, 0)`` is ``4*CRootOf(x**4 - 2*x**2 + 5, 0)``)."""
    f, index = address
    trivial = _trivial(f, index, x, radicals)
    if trivial is not None:
        return trivial
    coeff, scaled = _preprocessed([Fraction(c) for c in f], x)
    if not (isinstance(coeff, Integer) and coeff.p == 1):
        # the factor is irreducible, and so is the scaled one (primitive,
        # positive leading coefficient), whose roots are in the same order
        return _scaled(coeff, _root((tuple(_integer_coefficients(scaled)), index), x, radicals))
    return ComplexRootOf(_factor_expr(f, x), index)


def polynomial_roots(coefficients: Sequence[Fraction], x: Symbol, radicals: bool = True,
                     real: bool = False) -> list[Expr]:
    """The roots of the polynomial with the rational ``coefficients``
    (highest degree first) in ``x``, as SymPy's ``Poly.all_roots`` (with
    ``real``, ``Poly.real_roots``) gives them: with their multiplicities,
    in SymPy's order, rational numbers, radicals (``radicals``: the roots
    of quadratic factors and binomials) or :class:`ComplexRootOf`.

    Examples
    ========

    >>> from fractions import Fraction
    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.polys.complexrootof import polynomial_roots
    >>> x = Symbol('x')
    >>> polynomial_roots([Fraction(1), Fraction(0), Fraction(-1), Fraction(-1)], x)
    [CRootOf(x**3 - x - 1, 0), CRootOf(x**3 - x - 1, 1), CRootOf(x**3 - x - 1, 2)]
    >>> polynomial_roots([Fraction(1), Fraction(-2), Fraction(1)], x, real=True)
    [1, 1]
    """
    if not any(coefficients):
        raise ValueError("the roots of the zero polynomial")
    coeff, scaled = _preprocessed(coefficients, x)
    return [_scaled(coeff, _root(address, x, radicals)) for address in _addresses(scaled, x, real)]


# PORTED FROM SYMPY: sympy/polys/rootoftools.py:ComplexRootOf._get_roots
def _preprocessed(coefficients: Sequence[Fraction], x: Symbol) -> tuple[Expr, list[Fraction]]:
    """SymPy's ``preprocess_roots``: the roots of the polynomial are
    ``coeff`` times those of the polynomial returned (an integer basis of
    the roots taken out)."""
    n = len(coefficients) - 1
    poly = Poly.from_dict({(n - i,): c for i, c in enumerate(coefficients) if c}, x)
    coeff, scaled = preprocess_roots(poly)
    found: list[Fraction] = []
    for c in scaled.all_coeffs():
        if not isinstance(c, Rational):
            raise TypeError("rational coefficients are expected, got %s" % (c,))
        found.append(c.as_fraction())
    return coeff, found


def _scaled(coeff: Expr, root: Expr) -> Expr:
    if isinstance(coeff, Integer) and coeff.p == 1:
        return root
    return mul(coeff, root)


# ---------------------------------------------------------------------------
# Polynomials with algebraic coefficients

#: a polynomial with algebraic coefficients, by its variable, the atoms of
#: its number field and its coefficients in that field
_AlgebraicKey = tuple[Symbol, tuple[Expr, ...], tuple[tuple[Fraction, ...], ...]]


class _AlgebraicPolynomial:
    """A univariate polynomial whose coefficients are algebraic numbers
    written with ``I``, radicals and :class:`ComplexRootOf` nodes, not all
    of them rational: the number field of the coefficients
    (:class:`~sympy_extras.polys.numberfieldpolys.NumberField`: an
    :class:`~sympy_extras.polys.domains.algebraicfield.AlgebraicField`
    whose generator is the ``CRootOf`` node itself when it is the only
    atom, exact arithmetic) and the dense coefficients in that field
    (highest degree first)."""

    __slots__ = ('field', 'coefficients', 'variable', 'key')

    def __init__(self, field: NumberField, coefficients: list[list[Fraction]], variable: Symbol) -> None:
        self.field: Final[NumberField] = field
        self.coefficients: Final[list[list[Fraction]]] = coefficients
        self.variable: Final[Symbol] = variable
        self.key: Final[_AlgebraicKey] = (variable, field.atoms, tuple(tuple(c) for c in coefficients))

    @property
    def degree(self) -> int:
        return len(self.coefficients) - 1

    def coefficient_exprs(self) -> tuple[Expr, ...]:
        """The coefficients as expressions in the atoms of the field."""
        return tuple(self.field.expr(c) for c in self.coefficients)


class _Polynomial:
    """A univariate polynomial whose roots are taken: its rational
    coefficients, or its coefficients in a number field (``algebraic``,
    the rational ones then empty)."""

    __slots__ = ('rational', 'algebraic', 'variable')

    def __init__(self, rational: list[Fraction], algebraic: Optional[_AlgebraicPolynomial], variable: Symbol) -> None:
        self.rational: Final[list[Fraction]] = rational
        self.algebraic: Final[Optional[_AlgebraicPolynomial]] = algebraic
        self.variable: Final[Symbol] = variable

    @property
    def degree(self) -> int:
        if self.algebraic is not None:
            return self.algebraic.degree
        return len(self.rational) - 1


def _as_poly(f: ExprLike, x: Optional[Symbol]) -> _Polynomial:
    """The univariate polynomial ``f`` in ``x`` (or in the one symbol of
    ``f``): its rational coefficients, or its coefficients in the number
    field of the algebraic numbers among them (``I``, radicals and
    ``CRootOf`` nodes); ``NotImplementedError`` for a coefficient which is
    not such a number (``pi``, a float, a parameter)."""
    e = to_expr(f)
    if x is None:
        symbols = sorted(e.free_symbols, key=str)
        if len(symbols) != 1:
            raise ValueError("a univariate polynomial is expected, got %s" % (e,))
        x = symbols[0]
    poly: Optional[Poly] = None
    try:
        poly = Poly(e, x)
    except CoercionFailed:
        # ZZ_I, RR: not domains of the ported Poly
        poly = None
    except BasePolynomialError:
        raise ValueError("%s is not a polynomial in %s" % (e, x))
    if poly is not None and poly.domain in ('ZZ', 'QQ'):
        coefficients: list[Fraction] = []
        for c in poly.all_coeffs():
            if not isinstance(c, Rational):
                raise NotImplementedError("CRootOf is not supported over %s" % poly.domain)
            coefficients.append(c.as_fraction())
        return _Polynomial(coefficients, None, x)
    algebraic = _algebraic_polynomial(e, x)
    if algebraic is None:
        raise NotImplementedError("CRootOf is not supported over the coefficients of %s" % (e,))
    if all(len(c) <= 1 for c in algebraic.coefficients):
        # rational numbers written with algebraic ones (r**3 - r for a root r of y**3 - y - 1)
        return _Polynomial([c[0] if c else _ZERO for c in algebraic.coefficients], None, x)
    return _Polynomial([], algebraic, x)


def _algebraic_polynomial(e: Expr, x: Symbol) -> Optional[_AlgebraicPolynomial]:
    """``e`` as a polynomial in ``x`` over the number field of its
    coefficients (:func:`~sympy_extras.polys.numberfieldpolys.ext_polys`);
    ``None`` when a coefficient is not a number of such a field."""
    try:
        found = ext_polys([e], (x,), [], True)
    except (BasePolynomialError, ValueError, ArithmeticError):
        return None
    if found is None:
        return None
    F, _, (f,) = found
    return _AlgebraicPolynomial(F, dup_from_dict({m[0]: c for m, c in f.terms.items()}, F.field), x)


def _polynomial_box(c: Sequence[Fraction], t: Box) -> Box:
    """A box containing the values of the polynomial ``c`` (rational
    coefficients, highest degree first) on the box ``t``."""
    box: Box = (_ZERO, _ZERO, _ZERO, _ZERO)
    for a in c:
        box = _box_product(box, t)
        box = (box[0] + a, box[1] + a, box[2], box[3])
    return box


def _horner_box(coefficients: Sequence[Box], z: Box) -> Box:
    """A box containing the values of the polynomial whose coefficients
    lie in the boxes ``coefficients`` (highest degree first) on ``z``."""
    box: Box = (_ZERO, _ZERO, _ZERO, _ZERO)
    for c in coefficients:
        box = _box_product(box, z)
        box = (box[0] + c[0], box[1] + c[1], box[2] + c[2], box[3] + c[3])
    return box


def _contains_zero(box: Box) -> bool:
    return box[0] <= 0 <= box[1] and box[2] <= 0 <= box[3]


def _roots_among(h: Sequence[Sequence[Fraction]], theta: Algebraic, candidates: Sequence[Algebraic],
                 count: int) -> list[int]:
    """The indices of the ``count`` candidates (distinct numbers among
    which are the roots of ``h``, whose coefficients are polynomials in
    ``theta`` with rational coefficients, ``count`` of them) which are
    roots of ``h``. A candidate is excluded when the value of ``h`` on
    the boxes of the candidate and of ``theta``, in exact rational
    interval arithmetic, does not contain zero, which proves that it is
    no root; the boxes are refined until ``count`` candidates are left,
    which are then the roots (the value at a root is zero, those at the
    others are not, and the boxes shrink to them). No numerical
    comparison decides: an exclusion is a proof, the rest is a count."""
    left = list(range(len(candidates)))
    eps = Fraction(1, 4)
    while True:
        t = theta.enclosure(eps)
        boxes = [_polynomial_box(c, t) for c in h]
        left = [i for i in left if _contains_zero(_horner_box(boxes, candidates[i].enclosure(eps)))]
        if len(left) == count:
            return left
        if len(left) < count:
            raise ArithmeticError('a root of the gcd was excluded')
        eps = eps/16


def _scaled_argument(q: list[list[Fraction]], c: Fraction, K: AlgebraicField) -> list[list[Fraction]]:
    """``q(c*x)`` (dense over ``K``, highest degree first)."""
    if c == 1:
        return q
    n = len(q) - 1
    return [K.mul(a, K.from_rational(c**(n - i))) for i, a in enumerate(q)]


def _common_roots(q: list[list[Fraction]], g: IntegerPoly, F: NumberField) -> list[int]:
    """The indices, among the roots of the irreducible ``g`` (integer
    coefficients) in SymPy's order, of the roots of ``q`` (dense over the
    field of ``F``): ``gcd(q, g)`` over the field has as many roots, all
    the roots of ``g`` when its degree is that of ``g``, otherwise found
    by :func:`_roots_among`."""
    K = F.field
    h = dup_gcd(q, [K.from_int(a) for a in g], K)
    count = len(h) - 1
    n = len(g) - 1
    if count <= 0:
        return []
    if count == n:
        return list(range(n))
    return _roots_among(h, F.theta, _irreducible_roots(g)[1], count)


#: a root of a polynomial with algebraic coefficients: its address among
#: the roots of the norm with the integer basis taken out, and its
#: multiplicity
_AlgebraicEntry = tuple[_Address, int]

#: the distinct roots of the polynomials with algebraic coefficients in
#: SymPy's order, with the integer basis of the norm
_ALGEBRAIC_ROOTS: OrderedDict[_AlgebraicKey, tuple[Fraction, list[_AlgebraicEntry]]] = OrderedDict()


# PORTED FROM SYMPY: sympy/polys/rootoftools.py:ComplexRootOf._get_roots_alg
def _algebraic_entries(p: _AlgebraicPolynomial) -> tuple[Fraction, list[_AlgebraicEntry]]:
    """The distinct roots of ``p`` in SymPy's order of ``Poly.all_roots``
    over an algebraic field (``_get_roots_alg``), with their
    multiplicities: the roots of the norm ``N(p)`` (SymPy's ``lift``, the
    resultant with the minimal polynomial of the generator of the field,
    whose roots are those of ``p`` and of its conjugates), the integer
    basis ``c`` taken out (``preprocess_roots``), in SymPy's order; each
    root of ``p`` at its first place, with the multiplicity of its
    square-free factor in ``p``. Which roots of an irreducible factor
    ``g`` of the norm are roots of a square-free factor ``q`` of ``p`` is
    decided exactly (:func:`_common_roots`), where SymPy evaluates
    ``q`` numerically at the roots of the norm (``which_all_roots``).
    Returns ``c`` and the roots by their addresses among the roots of
    the factors of the norm divided by ``c``."""
    found = _ALGEBRAIC_ROOTS.get(p.key)
    if found is not None:
        _ALGEBRAIC_ROOTS.move_to_end(p.key)
        return found
    K = p.field.field
    x = p.variable
    coeff, scaled = _preprocessed(dup_ext_norm(p.coefficients, K), x)
    if not isinstance(coeff, Rational):
        raise NotImplementedError("the integer basis %s of the norm of %s" % (coeff, p.coefficient_exprs()))
    c = coeff.as_fraction()
    _, squarefree = dup_sqf_list(p.coefficients, K)
    shifted = [(_scaled_argument(q, c, K), k) for q, k in squarefree]
    factors = [g for g, _ in _pure_factors(scaled)]
    chosen: dict[_Address, int] = {}
    for g in factors:
        for q, k in shifted:
            for index in _common_roots(q, g, p.field):
                chosen[(g, index)] = k
    # the order of _addresses restricted to the roots of p: the real roots
    # in increasing order, then the others factor by factor
    reals: list[tuple[Algebraic, _Address]] = []
    for g in factors:
        count, roots = _irreducible_roots(g)
        reals.extend((roots[i], (g, i)) for i in range(count) if (g, i) in chosen)
    reals.sort(key=lambda item: _RealKey(item[0]))
    entries: list[_AlgebraicEntry] = [(address, chosen[address]) for _, address in reals]
    for g in sorted(factors, key=lambda g: _factor_key(g, x)):
        count, roots = _irreducible_roots(g)
        entries.extend(((g, i), chosen[(g, i)]) for i in range(count, len(roots)) if (g, i) in chosen)
    result = (c, entries)
    _ALGEBRAIC_ROOTS[p.key] = result
    while len(_ALGEBRAIC_ROOTS) > _KEPT:
        _ALGEBRAIC_ROOTS.popitem(last=False)
    return result


def _algebraic_roots(p: _AlgebraicPolynomial, radicals: bool, real: bool) -> list[Expr]:
    """The roots of ``p`` with multiplicities, in SymPy's order
    (:func:`_algebraic_entries`), as SymPy's ``_get_roots_alg`` writes
    them: those of the norm, radicals for its quadratic factors and its
    binomials with ``radicals``; with ``real`` the real roots only."""
    c, entries = _algebraic_entries(p)
    coeff = number_from_fraction(c)
    result: list[Expr] = []
    for address, k in entries:
        g, index = address
        if real and index >= _irreducible_roots(g)[0]:
            continue
        result.extend([_scaled(coeff, _root(address, p.variable, radicals))]*k)
    return result


def _algebraic_address(p: _AlgebraicPolynomial, k: int) -> _Address:
    """The address of the ``k``-th root of ``p`` (multiplicities counted)
    among the roots of its own minimal polynomial (primitive, positive
    leading coefficient)."""
    c, entries = _algebraic_entries(p)
    for (g, index), m in entries:
        if k < m:
            if c == 1:
                return g, index
            value = _irreducible_roots(g)[1][index]*c
            minimal = tuple(value.minpoly)
            for i, candidate in enumerate(_irreducible_roots(minimal)[1]):
                if candidate == value:
                    return minimal, i
            raise ArithmeticError('the root %s is not found among the roots of its minimal polynomial' % (value,))
        k -= m
    raise IndexError("root index out of range")


def _roots_of(p: _Polynomial, radicals: bool, real: bool) -> list[Expr]:
    if p.degree < 1:
        return []
    if p.algebraic is not None:
        return _algebraic_roots(p.algebraic, radicals, real)
    return polynomial_roots(p.rational, p.variable, radicals, real)


def all_roots(f: ExprLike, x: Optional[Symbol] = None, radicals: bool = True) -> list[Expr]:
    """The roots of the polynomial ``f``, with multiplicities, in SymPy's
    order (SymPy's ``Poly(f, x).all_roots``), see
    :func:`polynomial_roots`. The coefficients are rational numbers, or
    algebraic numbers written with ``I``, radicals and ``CRootOf`` nodes:
    then the roots are those of the norm of ``f`` which are roots of
    ``f``, in the order of the roots of the norm, as SymPy's
    ``Poly(f, x, extension=True).all_roots()`` gives them (decided
    exactly, see docs/conventions.md).

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.polys.complexrootof import ComplexRootOf, all_roots
    >>> x, y = Symbol('x'), Symbol('y')
    >>> all_roots(x**4 + 1, radicals=False)
    [CRootOf(x**4 + 1, 0), CRootOf(x**4 + 1, 1), CRootOf(x**4 + 1, 2), CRootOf(x**4 + 1, 3)]
    >>> r = ComplexRootOf(y**3 - y - 1, 0)
    >>> all_roots(x**2 + x - r)
    [CRootOf(x**3 + 2*x**2 + x + 1, 0), CRootOf(x**3 + x**2 - 1, 0)]
    """
    return _roots_of(_as_poly(f, x), radicals, False)


@evaluating
def real_roots(f: ExprLike, x: Optional[Symbol] = None, radicals: bool = True) -> list[Expr]:
    """The real roots of ``f`` with multiplicities, in increasing order
    (SymPy's ``Poly(f, x).real_roots``); algebraic coefficients as in
    :func:`all_roots`.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.polys.complexrootof import ComplexRootOf, real_roots
    >>> x, y = Symbol('x'), Symbol('y')
    >>> real_roots((x**3 - x - 1)*(x**2 - 2))
    [-sqrt(2), CRootOf(x**3 - x - 1, 0), sqrt(2)]
    >>> real_roots(x**2 - ComplexRootOf(y**3 - y - 1, 0))
    [CRootOf(x**6 - x**2 - 1, 0), CRootOf(x**6 - x**2 - 1, 1)]
    """
    return _roots_of(_as_poly(f, x), radicals, True)


def root_count(f: ExprLike, x: Optional[Symbol] = None) -> tuple[int, int]:
    """The numbers of real roots and of all roots of ``f``, with
    multiplicities.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.polys.complexrootof import root_count
    >>> root_count(Symbol('x')**5 - Symbol('x') - 1)
    (1, 5)
    """
    p = _as_poly(f, x)
    if p.algebraic is not None:
        c, entries = _algebraic_entries(p.algebraic)
        real = sum(k for (g, index), k in entries if index < _irreducible_roots(g)[0])
        return real, p.degree
    _, scaled = _preprocessed(p.rational, p.variable)
    return len(_addresses(scaled, p.variable, True)), p.degree


def rootof(f: ExprLike, index: Union[int, Integer], x: Optional[Symbol] = None, radicals: bool = True) -> Expr:
    """The ``index``-th root of the polynomial ``f`` in SymPy's order of
    the roots, evaluated as SymPy's ``rootof``: a rational number, in
    radicals with ``radicals`` for a root of a quadratic factor or of a
    binomial, otherwise the :class:`ComplexRootOf` of its irreducible
    factor. A negative index counts from the end.

    The coefficients may be algebraic numbers written with ``I``,
    radicals and ``CRootOf`` nodes (SymPy's ``CRootOf`` refuses them):
    the roots are then in the order of :func:`all_roots`, and each is
    written as a root of the norm of ``f``, a polynomial with rational
    coefficients.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.polys.complexrootof import ComplexRootOf, rootof
    >>> x, y = Symbol('x'), Symbol('y')
    >>> rootof(x**2 - 2, 0), rootof(x**2 - 2, 0, radicals=False), rootof(2*x**3 - 2*x - 2, -1)
    (-sqrt(2), CRootOf(x**2 - 2, 0), CRootOf(x**3 - x - 1, 2))
    >>> rootof((x - 1)*(x**3 - x - 1), 1)
    CRootOf(x**3 - x - 1, 0)
    >>> rootof(x**2 - ComplexRootOf(y**3 - y - 1, 0), 1)
    CRootOf(x**6 - x**2 - 1, 1)
    """
    k = index.p if isinstance(index, Integer) else index
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError("expected an integer root index, got %s" % (index,))
    p = _as_poly(f, x)
    degree = p.degree
    if degree <= 0:
        raise ValueError("cannot construct CRootOf object for %s" % (f,))
    if k < -degree or k >= degree:
        raise IndexError("root index out of [%d, %d] range, got %d" % (-degree, degree - 1, k))
    if k < 0:
        k += degree
    gen = p.variable
    if p.algebraic is not None:
        c, entries = _algebraic_entries(p.algebraic)
        for address, m in entries:
            if k < m:
                return _scaled(number_from_fraction(c), _root(address, gen, radicals))
            k -= m
        raise IndexError("root index out of range")
    coeff, scaled = _preprocessed(p.rational, gen)
    addresses = _addresses(scaled, gen, False)
    return _scaled(coeff, _root(addresses[k], gen, radicals))


# ---------------------------------------------------------------------------
# The node

class ComplexRootOf(Expr):
    """The ``index``-th root, from 0, of the univariate polynomial ``f``
    with rational coefficients, in SymPy's order of the roots (SymPy's
    ``CRootOf``). The constructor checks and stores its arguments
    (:func:`rootof` evaluates); the variable of ``f`` is bound, and two
    roots of the same polynomial in different variables are equal.

    The coefficients of ``f`` may also be algebraic numbers written with
    ``I``, radicals and ``CRootOf`` nodes (which SymPy's ``CRootOf``
    refuses): the roots are then in the order of :func:`all_roots`, that
    of SymPy's ``Poly(f, x, extension=True).all_roots()``, and
    :func:`rootof` writes the root as a root of the norm of ``f``, a
    polynomial with rational coefficients.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.polys.complexrootof import ComplexRootOf
    >>> x, y = symbols('x y')
    >>> r = ComplexRootOf(x**3 - x - 1, 1)
    >>> r, r.args, r.free_symbols, r == ComplexRootOf(y**3 - y - 1, 1)
    (CRootOf(x**3 - x - 1, 1), (x**3 - x - 1, 1), set(), True)
    >>> r.subs(x, 2) == r, r.is_real, ComplexRootOf(x**3 - x - 1, 0).is_positive
    (True, False, True)
    >>> s = ComplexRootOf(x**2 - ComplexRootOf(y**3 - y - 1, 0), 1)
    >>> s, s.is_positive, s.polynomial_root()
    (CRootOf(x**2 - CRootOf(y**3 - y - 1, 0), 1), True, (Poly(x**6 - x**2 - 1, x, domain='ZZ'), 1))
    """

    __slots__ = ('_polynomial', '_variable', '_coefficients', '_index', '_algebraic', '_ground')

    def __init__(self, f: Expr, k: Union[int, Integer]) -> None:
        if not isinstance(f, Expr):
            raise TypeError("an expression is expected, got %s" % (f,))
        index = k.p if isinstance(k, Integer) else k
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("expected an integer root index, got %s" % (k,))
        symbols = list(f.free_symbols)
        if len(symbols) != 1:
            raise ValueError("CRootOf(f, k) takes a univariate polynomial, got %s" % (f,))
        p = _as_poly(f, symbols[0])
        degree = p.degree
        if degree < 1:
            raise ValueError("cannot construct CRootOf object for %s" % (f,))
        if not 0 <= index < degree:
            raise IndexError("root index out of [0, %d] range, got %d" % (degree - 1, index))
        self._polynomial: Final[Expr] = f
        self._variable: Final[Symbol] = p.variable
        self._coefficients: Final[tuple[Fraction, ...]] = tuple(p.rational)
        self._index: Final[int] = index
        self._algebraic: Final[Optional[_AlgebraicPolynomial]] = p.algebraic
        self._ground: Final[tuple[Expr, ...]] = () if p.algebraic is None else p.algebraic.coefficient_exprs()
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (self._polynomial, Integer(self._index))

    def _hashable_content(self) -> tuple[Basic, ...]:
        # the variable is bound: as SymPy's PurePoly, the polynomial is its
        # coefficients
        if self._algebraic is not None:
            return self._ground + (Integer(self._index),)
        return tuple(number_from_fraction(c) for c in self._coefficients) + (Integer(self._index),)

    @property
    def expr(self) -> Expr:
        """The polynomial."""
        return self._polynomial

    @property
    def variable(self) -> Symbol:
        """The variable of the polynomial."""
        return self._variable

    @property
    def index(self) -> int:
        """The index of the root in SymPy's order."""
        return self._index

    @property
    def coefficients(self) -> tuple[Fraction, ...]:
        """The coefficients of the polynomial, highest degree first, when
        they are rational (empty otherwise: :attr:`ground_coefficients`)."""
        return self._coefficients

    @property
    def has_rational_coefficients(self) -> bool:
        """Whether the coefficients of the polynomial are rational numbers
        (SymPy's ``CRootOf``), not algebraic ones."""
        return self._algebraic is None

    @property
    def ground_coefficients(self) -> tuple[Expr, ...]:
        """The coefficients of the polynomial, highest degree first, as
        expressions: the rational numbers, or the algebraic numbers
        written in the atoms of their number field."""
        if self._algebraic is not None:
            return self._ground
        return tuple(number_from_fraction(c) for c in self._coefficients)

    @property
    def degree(self) -> int:
        """The degree of the polynomial."""
        if self._algebraic is not None:
            return self._algebraic.degree
        return len(self._coefficients) - 1

    @property
    def free_symbols(self) -> set[Symbol]:
        return set()

    def _is_number_node(self) -> Optional[bool]:
        return True

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        f, k = args
        if not (isinstance(f, Expr) and isinstance(k, Integer)):
            raise TypeError("invalid arguments of a CRootOf: %s" % (args,))
        return ComplexRootOf(f, k)

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        f, k = args
        if not (isinstance(f, Expr) and isinstance(k, Integer)):
            raise TypeError("invalid arguments of a CRootOf: %s" % (args,))
        if f != self._polynomial:
            # the variable of the polynomial is bound: a rewriting of the
            # polynomial which treats it as a free symbol is no polynomial
            # in it (expand(complex=True) writes y as re(y) + I*im(y), and
            # SymPy's CRootOf then raises: roots(x**3 - r, x) failed in
            # roots_binomial); the root itself is unchanged
            try:
                return rootof(f, k.p, self._variable, radicals=False)
            except (ValueError, NotImplementedError):
                return rootof(self._polynomial, self._index, self._variable, radicals=False)
        return rootof(f, k.p, self._variable, radicals=False)

    def _subs(self, old: Basic, new: Basic) -> Basic:
        # a number: no substitution of its bound variable changes it
        return new if self == old else self

    def _xreplace(self, rule: ReplacementRule) -> Basic:
        return rule[self] if self in rule else self

    def _xreplace_evaluated(self, rule: ReplacementRule) -> Basic:
        return rule[self] if self in rule else self

    def doit(self) -> Expr:
        return self

    def address(self) -> tuple[IntegerPoly, int]:
        """The irreducible factor (primitive, positive leading coefficient)
        of the root and its index among the roots of that factor (for
        algebraic coefficients, the minimal polynomial of the root over
        ``QQ``)."""
        if self._algebraic is not None:
            return _algebraic_address(self._algebraic, self._index)
        return _address_of(self._coefficients, self._variable, self._index)

    def is_canonical(self) -> bool:
        """Whether the polynomial is irreducible, primitive with integer
        coefficients and a positive leading coefficient (the form which
        :func:`rootof` gives)."""
        if self._algebraic is not None:
            return False
        f, index = self.address()
        return index == self._index and tuple(Fraction(c) for c in f) == self._coefficients

    def algebraic(self) -> Algebraic:
        """The algebraic number of the root."""
        f, index = self.address()
        return _irreducible_roots(f)[1][index]

    def polynomial_root(self) -> tuple[Poly, int]:
        """The polynomial and the index of the root as SymPy's ``CRootOf``
        has them: the irreducible factor in the variable of the node."""
        f, index = self.address()
        return Poly(_factor_expr(f, self._variable), self._variable), index

    def _eval_facts(self) -> dict[str, bool]:
        a = self.algebraic()
        facts = {'commutative': True, 'complex': True, 'finite': True, 'algebraic': True,
                 'transcendental': False}
        if a.is_real:
            s = a.sign()
            facts.update({'real': True, 'extended_real': True, 'imaginary': False, 'zero': s == 0,
                          'positive': s > 0, 'negative': s < 0, 'rational': a.is_rational})
            if not a.is_rational:
                facts['irrational'] = True
            return facts
        facts.update({'real': False, 'extended_real': False, 'zero': False, 'rational': False,
                      'integer': False, 'imaginary': _real_part_is_zero(a)})
        return facts

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        return _complex_value(self.algebraic(), prec)

    def _eval_is_eq(self, other: Expr) -> Optional[bool]:
        """Whether the root is the algebraic number ``other``, decided
        exactly (``None`` for a number which is not built from rationals,
        ``I``, radicals and roots of polynomials, or not a number): not
        equal when the minimal polynomial of ``other`` is not that of the
        root (``f(other) != 0``), else equal when the isolating regions of
        the two numbers, refined, leave one root of that polynomial between
        them (:class:`~sympy_extras.polys.numberfields.qqbar.Algebraic`).
        Never a numerical comparison alone, unlike SymPy, whose answer was
        ``True`` for any number inside the current isolating rectangle
        (``Eq(CRootOf(x**3 - 2, 1), -5/8 - I)``, SymPy issue 32061).

        Examples
        ========

        >>> from sympy_extras.core import Symbol, Rational, I, sqrt, eq
        >>> from sympy_extras.polys.complexrootof import ComplexRootOf
        >>> x = Symbol('x')
        >>> r = ComplexRootOf(x**3 - 2, 1)
        >>> eq(r, -Rational(5, 8) - I), eq(r, -2**Rational(1, 3)/2 - 2**Rational(1, 3)*sqrt(3)*I/2)
        (False, True)
        """
        if not other.is_number or other.free_symbols:
            return None
        value = exact_algebraic(other)
        if value is None:
            return None
        return self.algebraic() == value

    def _sympystr(self, printer: NodePrinter) -> str:
        return "CRootOf(%s, %d)" % (printer.doprint(self._polynomial), self._index)


#: SymPy's name of the class
CRootOf = ComplexRootOf


def _address_of(coefficients: Sequence[Fraction], x: Symbol, index: int) -> _Address:
    if len(coefficients) > 2:
        integers = tuple(_integer_coefficients(coefficients))
        content = 0
        for c in integers:
            content = _gcd(content, c)
        normalised = tuple(c//content for c in integers)
        if normalised[0] < 0:
            normalised = tuple(-c for c in normalised)
        cached = _ROOTS.get(normalised)
        if cached is not None:
            # already known to be irreducible
            return normalised, index
    return _addresses(coefficients, x, False)[index]


def _real_part_is_zero(z: Algebraic) -> bool:
    """Whether the number which is not real is on the imaginary axis."""
    return _compare_real_part(z, _ZERO, Fraction(1)) == 0


def _complex_value(a: Algebraic, prec: int) -> mpmath.mpc:
    """The value of an algebraic number at ``prec`` bits: the middle of its
    isolating region refined until each part has a relative width below
    ``2**-prec`` (a real part which is exactly zero is zero)."""
    eps = Fraction(1, 2**(prec + 4))
    floor = Fraction(1, 2**(4*prec + 64))
    imaginary: Optional[bool] = False if a.is_real else None
    while True:
        re_min, re_max, im_min, im_max = a.enclosure(eps)
        re_mid, im_mid = (re_min + re_max)/2, (im_min + im_max)/2
        if imaginary is None and re_min <= 0 <= re_max:
            imaginary = _real_part_is_zero(a)
        if imaginary:
            re_mid, re_min, re_max = _ZERO, _ZERO, _ZERO
        real_done = re_mid == 0 or re_max - re_min <= abs(re_mid)*Fraction(1, 2**(prec + 2))
        imaginary_done = im_mid == 0 or im_max - im_min <= abs(im_mid)*Fraction(1, 2**(prec + 2))
        if (real_done and imaginary_done) or eps < floor:
            break
        eps = eps/4
        smallest = min((abs(m) for m in (re_mid, im_mid) if m != 0), default=Fraction(1))
        if smallest < 1:
            eps = min(eps, smallest*Fraction(1, 2**(prec + 4)))
    with working_precision(prec):
        return mpmath.mpc(mpmath.mpf(re_mid.numerator)/re_mid.denominator,
                          mpmath.mpf(im_mid.numerator)/im_mid.denominator)


def exact_algebraic(e: Expr) -> Optional[Algebraic]:
    """The algebraic number of an expression built from rationals, ``I``,
    principal radicals and :class:`ComplexRootOf` nodes by sums, products
    and powers with rational exponents, exactly; ``None`` for any other
    expression (a float, ``pi``, a symbol).

    >>> from sympy_extras.core import Symbol, Rational, I, sqrt
    >>> from sympy_extras.polys.complexrootof import ComplexRootOf, exact_algebraic
    >>> x = Symbol('x')
    >>> exact_algebraic(1 + sqrt(2)*I).minpoly, exact_algebraic(ComplexRootOf(x**3 - 2, 0)**3)
    ([1, -2, 3], Algebraic([1, -2], 2))
    >>> exact_algebraic(Rational(1, 3) + 0.5) is None
    True
    """
    from sympy_extras.core.add import Add
    from sympy_extras.core.mul import Mul
    from sympy_extras.core.power import Pow
    from sympy_extras.polys.numberfieldpolys import algebraic_value
    if isinstance(e, ComplexRootOf):
        return e.algebraic()
    if not e.has(ComplexRootOf):
        if not _radical_expression(e):
            return None
        try:
            return algebraic_value(e)
        except (ValueError, ArithmeticError, TypeError):
            return None
    try:
        if isinstance(e, (Add, Mul)):
            parts: list[Algebraic] = []
            for a in e.args:
                if not isinstance(a, Expr):
                    return None
                part = exact_algebraic(a)
                if part is None:
                    return None
                parts.append(part)
            result = parts[0]
            for part in parts[1:]:
                result = result + part if isinstance(e, Add) else result*part
            return result
        if isinstance(e, Pow) and isinstance(e.exp, Rational):
            base = exact_algebraic(e.base)
            if base is None:
                return None
            n, q = e.exp.p, e.exp.q
            if base.is_zero:
                return base if n > 0 else None
            root = base.nth_root(q) if q > 1 else base
            return root**n if n >= 0 else root.inverse()**(-n)
    except (ValueError, ArithmeticError):
        return None
    return None


def _radical_expression(e: Basic) -> bool:
    """Whether ``e`` is built from rationals and ``I`` by sums, products
    and powers with rational exponents (what ``algebraic_value`` takes)."""
    from sympy_extras.core.add import Add
    from sympy_extras.core.mul import Mul
    from sympy_extras.core.power import Pow
    if isinstance(e, (Rational, ImaginaryUnit)):
        return True
    if isinstance(e, (Add, Mul)):
        return all(_radical_expression(a) for a in e.args)
    if isinstance(e, Pow):
        return isinstance(e.exp, Rational) and _radical_expression(e.base)
    return False


def algebraic_number(e: Expr) -> Optional[Algebraic]:
    """The algebraic number of a rational number, of ``I``, of a
    :class:`ComplexRootOf` or of an
    :class:`~sympy_extras.polys.cad.indexedroot.IndexedRoot` with rational
    coefficients; ``None`` for any other expression.

    >>> from sympy_extras.core import Symbol, I
    >>> from sympy_extras.polys.complexrootof import ComplexRootOf, algebraic_number
    >>> x = Symbol('x')
    >>> algebraic_number(ComplexRootOf(x**3 - 2, 2)), algebraic_number(I)
    (Algebraic([1, 0, 0, -2], -0.6299605249 + 1.091123636*I), Algebraic([1, 0, 1], 0 + 1*I))
    """
    if isinstance(e, Rational):
        return Algebraic.from_rational(e.as_fraction())
    if isinstance(e, ImaginaryUnit):
        return Algebraic.imaginary_unit()
    if isinstance(e, ComplexRootOf):
        return e.algebraic()
    from sympy_extras.polys.cad.indexedroot import algebraic_of
    return algebraic_of(e)


def real_roots_indexed(e: Expr) -> Expr:
    """``e`` with its real :class:`ComplexRootOf` nodes written as the
    canonical :class:`~sympy_extras.polys.cad.indexedroot.IndexedRoot` of
    the same number (the real algebraic numbers of the CAD), in the
    variable of the node.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.polys.complexrootof import ComplexRootOf, real_roots_indexed
    >>> x = Symbol('x')
    >>> real_roots_indexed(ComplexRootOf(x**3 - x - 1, 0) + ComplexRootOf(x**3 - x - 1, 1))
    IndexedRoot(x**3 - x - 1, x, 0) + CRootOf(x**3 - x - 1, 1)
    """
    from sympy_extras.core.basic import preorder_traversal
    from sympy_extras.polys.cad.indexedroot import real_root
    rule: dict[Basic, Basic] = {}
    for node in preorder_traversal(e):
        if isinstance(node, ComplexRootOf) and node not in rule:
            a = node.algebraic()
            if a.is_real:
                rule[node] = real_root(a, node.variable.name)
    if not rule:
        return e
    replaced = e._xreplace_evaluated(rule)
    if not isinstance(replaced, Expr):
        raise TypeError("expected an expression, got %s" % (replaced,))
    return replaced
