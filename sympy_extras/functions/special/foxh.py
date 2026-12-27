"""The Fox H-function, the Wright function and the Mittag-Leffler function
on the typed core: ``FoxH`` (node) and ``foxh`` (building it),
``WrightPhi``/``wright_phi``, ``MittagLeffler``/``mittag_leffler``.

The Fox H-function is the Mellin–Barnes integral ([MSH]_ chapter 1;
[KS]_ chapter 1)

.. math::

    H^{m,n}_{p,q}\\left[z \\middle| {(a_j, A_j) \\atop (b_j, B_j)}\\right]
    = \\frac{1}{2\\pi i} \\int_L \\Theta(s) z^{-s} \\,ds, \\qquad
    \\Theta(s) = \\frac{\\prod_{j=1}^m \\Gamma(b_j + B_j s)
    \\prod_{j=1}^n \\Gamma(1 - a_j - A_j s)}
    {\\prod_{j=m+1}^q \\Gamma(1 - b_j - B_j s)
    \\prod_{j=n+1}^p \\Gamma(a_j + A_j s)},

with positive scales ``A_j``, ``B_j`` and a contour ``L`` separating the
poles of the ``Gamma(b_j + B_j s)`` (the left poles) from those of the
``Gamma(1 - a_j - A_j s)`` (the right poles). With all the scales 1 it is
the Meijer G-function (``foxh`` returns a ``meijerg`` then), with the
lists ``an``, ``aother``, ``bm``, ``bother`` of ``meijerg`` written as
lists of pairs ``(parameter, scale)``. The quantities of [KS]_ chapter 1
are properties of the node: ``a_star`` (``a*``), ``Delta``, ``radius``
(``delta``, the radius of convergence when ``Delta = 0``) and ``mu``.

The numerical value (:func:`foxh_value`) is, by the expansions of [KS]_
chapter 1, the sum of the residues at the left poles when ``Delta > 0`` (or
``Delta = 0`` and ``|z| < radius``), minus that at the right poles when
``Delta < 0`` (or ``Delta = 0`` and ``|z| > radius``); a simple pole has
the residue of its gamma function in closed form, coinciding poles (the
logarithmic cases, ``Gamma(s)*Gamma(sqrt(2)*s)`` at ``s = 0``) the
integral over a small circle around them by the trapezoidal rule, which
converges geometrically. The working precision grows with the
cancellation in the sum. When neither series applies, or the series
cancels too much, the integral along a vertical line is computed by
mpmath's quadrature: it converges absolutely when ``a* > 0`` and
``|arg z| < a* pi/2`` ([KS]_ chapter 1). Commensurable scales are
reduced to a G-function by Gauss' multiplication theorem
(:meth:`FoxH.as_meijerg`; [DLMF]_ 5.5.6), whose value is mpmath's.

The derivative is ``z*H'(z)`` = the H-function with ``(0, 1)`` put first
in ``an`` and ``(1, 1)`` last in ``bother`` (the factor
``Gamma(1 - s)/Gamma(-s) = -s`` of the Mellin–Barnes integrand).

The Wright function ([DLMF]_ 10.46.1) and the Mittag-Leffler function
([DLMF]_ 10.46.3, [GKMR]_ chapter 4) are the H-functions (the residues of
``Gamma(s)`` at ``s = -k`` give the terms of the series; [KS]_ chapter 2,
[MSH]_ chapter 1)

.. math::

    \\phi(\\rho, \\beta; z) = \\sum_{k \\ge 0} \\frac{z^k}{k!\\,\\Gamma(\\rho k + \\beta)}
    = H^{1,0}_{0,2}\\left[-z \\middle| {- \\atop (0, 1), (1 - \\beta, \\rho)}\\right]
    \\quad (\\rho > 0),
    \\qquad
    E_{\\alpha,\\beta}(z) = \\sum_{k \\ge 0} \\frac{z^k}{\\Gamma(\\alpha k + \\beta)}
    = H^{1,1}_{1,2}\\left[-z \\middle| {(0, 1) \\atop (0, 1), (1 - \\beta, \\alpha)}\\right],

(for ``-1 < rho < 0`` the Wright function is ``H^{1,0}_{1,1}[-z | (beta,
-rho); (0, 1)]``); :meth:`WrightPhi.as_foxh`, :meth:`MittagLeffler.as_foxh`
and :meth:`FoxH.as_wright` convert. Their values are the power series,
summed at a precision raised by the cancellation, then the H-function's.

Examples
========

>>> from sympy_extras.core import Symbol, Integer, Rational, sqrt
>>> from sympy_extras.functions.special.foxh import foxh, FoxH, mittag_leffler, wright_phi
>>> z = Symbol('z')
>>> foxh([], [], [(0, 1)], [], z)
meijerg(((), ()), ((0,), ()), z)
>>> h = foxh([], [], [(0, sqrt(2))], [], z)
>>> h
foxh(((), ()), (((0, sqrt(2)),), ()), z)
>>> h.Delta, h.a_star
(sqrt(2), sqrt(2))
>>> h.subs(z, Integer(2)).evalf(15)      # exp(-2**(1/sqrt(2)))/sqrt(2)
0.138193485119551
>>> foxh([], [], [(0, Rational(1, 2))], [], Symbol('x', positive=True)).as_meijerg()
2*meijerg(((), ()), ((0,), ()), x**2)
>>> mittag_leffler(1, 1, z), mittag_leffler(2, 1, z), mittag_leffler(3, 2, 0)
(exp(z), cosh(sqrt(z)), 1)
>>> mittag_leffler(Rational(1, 3), 1, Integer(-2)).evalf(15)
0.284813938386566
>>> wright_phi(Rational(1, 2), 1, z).diff(z)
wright_phi(1/2, 3/2, z)

References
==========

.. [MSH] A. M. Mathai, R. K. Saxena, H. J. Haubold, *The H-Function:
   Theory and Applications*, Springer, 2010.
.. [KS] A. A. Kilbas, M. Saigo, *H-Transforms: Theory and Applications*,
   Chapman & Hall/CRC, 2004.
.. [DLMF] NIST Digital Library of Mathematical Functions, section 10.46.
.. [GKMR] R. Gorenflo, A. A. Kilbas, F. Mainardi, S. V. Rogosin,
   *Mittag-Leffler Functions, Related Topics and Applications*, Springer,
   2014.
"""
from __future__ import annotations

import heapq
from math import lcm
from typing import Callable, Final, Optional, Sequence, Union

import mpmath

from sympy_extras.core._precision import working_precision
from sympy_extras.core.add import add, sub
from sympy_extras.core.basic import Basic, NodePrinter
from sympy_extras.core.containers import Tuple
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import DefinedFunction
from sympy_extras.core.mul import div, mul
from sympy_extras.core.numbers import Integer, Rational, pi
from sympy_extras.core.power import pow
from sympy_extras.core.sorting import ClassKey, default_sort_key
from sympy_extras.core.symbol import Symbol

from .hyper import MeijerG, meijerg

__all__ = ['FoxH', 'foxh', 'foxh_value', 'WrightPhi', 'wright_phi', 'MittagLeffler', 'mittag_leffler', 'to_foxh',
           'HPair']

#: a parameter of an H-function and its scale
HPair = tuple[Expr, Expr]
#: the pairs of a list of an H-function as given to :func:`foxh`
PairsLike = Union[Tuple, Sequence[Union[Tuple, tuple[ExprLike, ExprLike]]]]

ZERO = Integer(0)
ONE = Integer(1)
HALF = Rational(1, 2)


def _pair(item: Union[Basic, tuple[ExprLike, ExprLike]]) -> HPair:
    if isinstance(item, Tuple):
        parts = item.args
    elif isinstance(item, tuple):
        parts = tuple(to_expr(e) for e in item)
    else:
        raise TypeError("a parameter of an H-function is a pair (parameter, scale), not %s" % (item,))
    if len(parts) != 2 or not all(isinstance(e, Expr) for e in parts):
        raise TypeError("a parameter of an H-function is a pair (parameter, scale), not %s" % (item,))
    first, second = parts
    if not isinstance(first, Expr) or not isinstance(second, Expr):
        raise TypeError("a parameter of an H-function is a pair of expressions")
    return first, second


def _pairs(p: PairsLike) -> tuple[HPair, ...]:
    if isinstance(p, Tuple):
        return tuple(_pair(item) for item in p.args)
    return tuple(_pair(item) for item in p)


def _pairs_node(pairs: Sequence[HPair]) -> Tuple:
    return Tuple(*[Tuple(a, A) for a, A in pairs])


def _ordered(pairs: Sequence[HPair]) -> tuple[HPair, ...]:
    return tuple(sorted(pairs, key=lambda pair: default_sort_key(Tuple(pair[0], pair[1]))))


def _check_scales(lists: Sequence[Sequence[HPair]]) -> None:
    for pairs in lists:
        for a, A in pairs:
            if A.is_positive is False or (A.is_extended_real is False):
                raise ValueError("the scales of an H-function are positive, not %s" % (A,))


class FoxH(Expr):
    """The Fox H-function ``foxh(an, aother, bm, bother, z)``, each list a
    tuple of pairs ``(parameter, scale)``, printed as
    ``foxh(((an), (aother)), ((bm), (bother)), z)``; the node does not
    evaluate (``foxh`` turns unit scales into a ``meijerg``)."""

    __slots__ = ('_an', '_aother', '_bm', '_bother', '_z')
    is_Function = True

    def __init__(self, an: PairsLike, aother: PairsLike, bm: PairsLike, bother: PairsLike, z: ExprLike) -> None:
        self._an: Final[tuple[HPair, ...]] = _pairs(an)
        self._aother: Final[tuple[HPair, ...]] = _pairs(aother)
        self._bm: Final[tuple[HPair, ...]] = _pairs(bm)
        self._bother: Final[tuple[HPair, ...]] = _pairs(bother)
        self._z: Final[Expr] = to_expr(z)
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (Tuple(_pairs_node(self._an), _pairs_node(self._aother)),
                Tuple(_pairs_node(self._bm), _pairs_node(self._bother)), self._z)

    @property
    def an(self) -> tuple[HPair, ...]:
        return self._an

    @property
    def aother(self) -> tuple[HPair, ...]:
        return self._aother

    @property
    def bm(self) -> tuple[HPair, ...]:
        return self._bm

    @property
    def bother(self) -> tuple[HPair, ...]:
        return self._bother

    @property
    def ap(self) -> tuple[HPair, ...]:
        """All the ``a`` pairs, ``an`` then ``aother``."""
        return self._an + self._aother

    @property
    def bq(self) -> tuple[HPair, ...]:
        """All the ``b`` pairs, ``bm`` then ``bother``."""
        return self._bm + self._bother

    @property
    def argument(self) -> Expr:
        return self._z

    @property
    def a_star(self) -> Expr:
        """``a* = sum(A, an) - sum(A, aother) + sum(B, bm) - sum(B, bother)``
        ([KS]_ chapter 1): the Mellin–Barnes integral along a vertical line
        converges absolutely for ``|arg z| < a* pi/2``."""
        total: Expr = ZERO
        for _, A in self._an:
            total = add(total, A)
        for _, A in self._aother:
            total = sub(total, A)
        for _, B in self._bm:
            total = add(total, B)
        for _, B in self._bother:
            total = sub(total, B)
        return total

    @property
    def Delta(self) -> Expr:
        """``Delta = sum(B) - sum(A)`` ([KS]_ chapter 1): the series of the
        residues at the left poles converges for ``Delta > 0``."""
        total: Expr = ZERO
        for _, B in self.bq:
            total = add(total, B)
        for _, A in self.ap:
            total = sub(total, A)
        return total

    @property
    def radius(self) -> Expr:
        """``delta = prod(A**(-A)) * prod(B**B)`` ([KS]_ chapter 1): for
        ``Delta = 0`` the left series converges for ``|z| < delta``, the
        right one for ``|z| > delta``."""
        result: Expr = ONE
        for _, A in self.ap:
            result = mul(result, pow(A, mul(Integer(-1), A)))
        for _, B in self.bq:
            result = mul(result, pow(B, B))
        return result

    @property
    def mu(self) -> Expr:
        """``mu = sum(b) - sum(a) + (p - q)/2`` ([KS]_ chapter 1)."""
        total: Expr = Rational(len(self.ap) - len(self.bq), 2)
        for b, _ in self.bq:
            total = add(total, b)
        for a, _ in self.ap:
            total = sub(total, a)
        return total

    @classmethod
    def class_key(cls) -> ClassKey:
        return (4, 10000, 'AppliedSymPyFunction')

    def _compare_name(self) -> str:
        return 'foxh'

    def _lists(self, args: tuple[Basic, ...]) -> tuple[tuple[HPair, ...], tuple[HPair, ...], tuple[HPair, ...],
                                                       tuple[HPair, ...], Expr]:
        first, second, z = args
        if not (isinstance(first, Tuple) and isinstance(second, Tuple) and isinstance(z, Expr)):
            raise TypeError("foxh takes two pairs of tuples of pairs and an expression")
        lists = [first.args[0], first.args[1], second.args[0], second.args[1]]
        parsed: list[tuple[HPair, ...]] = []
        for t in lists:
            if not isinstance(t, Tuple):
                raise TypeError("foxh takes two pairs of tuples of pairs")
            parsed.append(_pairs(t))
        return parsed[0], parsed[1], parsed[2], parsed[3], z

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        an, aother, bm, bother, z = self._lists(args)
        return foxh(an, aother, bm, bother, z)

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        an, aother, bm, bother, z = self._lists(args)
        return FoxH(an, aother, bm, bother, z)

    def _sympystr(self, printer: NodePrinter) -> str:
        first = Tuple(_pairs_node(self._an), _pairs_node(self._aother))
        second = Tuple(_pairs_node(self._bm), _pairs_node(self._bother))
        return 'foxh(%s, %s, %s)' % (printer.doprint(first), printer.doprint(second), printer.doprint(self._z))

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}

    def derivative_in_argument(self) -> Expr:
        """``dH/dz``: ``(1/z)*H`` with ``(0, 1)`` first in ``an`` and
        ``(1, 1)`` last in ``bother`` (the factor
        ``Gamma(1 - s)/Gamma(-s) = -s`` of ``z*d/dz z**(-s)``)."""
        h = foxh(((ZERO, ONE),) + self._an, self._aother, self._bm, self._bother + ((ONE, ONE),), self._z)
        return div(h, self._z)

    def _eval_derivative_node(self, s: Symbol) -> Optional[Expr]:
        from sympy_extras.core.function import diff
        for pairs in (self._an, self._aother, self._bm, self._bother):
            for a, A in pairs:
                if s in a.free_symbols or s in A.free_symbols:
                    # the derivatives in the parameters are not expressible
                    return None
        return mul(self.derivative_in_argument(), diff(self._z, s))

    def as_meijerg(self) -> Optional[Expr]:
        """The function as a constant times a G-function when the scales
        are commensurable (rational multiples of one number ``c``), by the
        substitution ``s = L*u/c`` and Gauss' multiplication theorem
        ``Gamma(N*w) = (2*pi)**((1 - N)/2)*N**(N*w - 1/2)*prod(Gamma(w + k/N))``
        ([DLMF]_ 5.5.6, Gauss' multiplication formula); ``None`` for incommensurable or
        symbolic scales. The argument of the G-function has the power
        ``z**(L/c)``, of the polar lift of ``z`` unless ``z`` is positive or
        the power is 1.

        >>> from sympy_extras.core import Symbol, Rational
        >>> from sympy_extras.functions.special.foxh import FoxH
        >>> z = Symbol('z', positive=True)
        >>> FoxH([], [], [(0, 1)], [(Rational(1, 2), Rational(1, 2))], z).as_meijerg()
        meijerg(((), ()), ((0, 1/2), (1/2,)), z**2/4)/sqrt(pi)
        """
        from sympy_extras.functions.elementary.complexes import polar_lift
        scales = [A for _, A in self.ap + self.bq]
        if not scales:
            return meijerg([], [], [], [], self._z)
        c = scales[0]
        if not c.is_number or c.is_positive is not True:
            return None
        L = 1
        for A in scales:
            r = div(A, c)
            if not isinstance(r, Rational) or r <= 0:
                return None
            L = lcm(L, r.q)
        constant: Expr = div(Integer(L), c)
        K: Expr = ONE
        two_pi = mul(Integer(2), pi)
        lists: list[list[Expr]] = []
        for kind, pairs in (('an', self._an), ('aother', self._aother), ('bm', self._bm), ('bother', self._bother)):
            params: list[Expr] = []
            for a, A in pairs:
                r = div(A, c)
                if not isinstance(r, Rational):
                    return None
                N = int(r * L)
                nn = Integer(N)
                params += [div(add(a, Integer(k)), nn) for k in range(N)]
                base = pow(two_pi, Rational(1 - N, 2))
                if kind == 'bm':
                    constant = mul(constant, base, pow(nn, sub(a, HALF)))
                    K = mul(K, pow(nn, Integer(-N)))
                elif kind == 'an':
                    constant = mul(constant, base, pow(nn, sub(HALF, a)))
                    K = mul(K, pow(nn, nn))
                elif kind == 'bother':
                    constant = div(constant, mul(base, pow(nn, sub(HALF, a))))
                    K = mul(K, pow(nn, Integer(-N)))
                else:
                    constant = div(constant, mul(base, pow(nn, sub(a, HALF))))
                    K = mul(K, pow(nn, nn))
            lists.append(params)
        exponent = div(Integer(L), c)
        z = self._z
        if exponent == 1:
            power = z
        elif z.is_positive is True:
            power = pow(z, exponent)
        else:
            power = pow(polar_lift(z), exponent)
        an, aother, bm, bother = lists
        try:
            g = meijerg(an, aother, bm, bother, mul(K, power))
        except ValueError:
            # a left pole on a right one: the function is not defined
            return None
        return mul(constant, g)

    def _meijerg_size(self) -> Optional[int]:
        """The number of parameters of :meth:`as_meijerg`, ``None`` when it
        gives none."""
        scales = [A for _, A in self.ap + self.bq]
        if not scales:
            return 0
        c = scales[0]
        if not c.is_number or c.is_positive is not True:
            return None
        ratios: list[Rational] = []
        L = 1
        for A in scales:
            r = div(A, c)
            if not isinstance(r, Rational) or r <= 0:
                return None
            ratios.append(r)
            L = lcm(L, r.q)
        return sum(int(r * L) for r in ratios)

    def as_wright(self) -> Optional[Expr]:
        """The function as a Wright function or a Mittag-Leffler function
        when it has one of their forms, up to a power of ``z``, a change
        of the scales and the inversion of the argument
        (``z**c*H[z | (a + c*A, A); (b + c*B, B)]`` is ``H[z | (a, A); (b,
        B)]``, ``H[z | (a, A); (b, B)]`` is ``(1/k)*H[z**(1/k) | (a, A/k);
        (b, B/k)]``, ``H^{m,n}_{p,q}[z | (a, A); (b, B)]`` is
        ``H^{n,m}_{q,p}[1/z | (1 - b, B); (1 - a, A)]``, [KS]_ chapter 1);
        ``None`` otherwise, and when a power ``z**c`` or ``z**(1/k)`` with
        ``z`` not known positive would leave the principal branch.

        >>> from sympy_extras.core import Symbol, Rational, sqrt
        >>> from sympy_extras.functions.special.foxh import FoxH
        >>> z = Symbol('z')
        >>> FoxH([(0, 1)], [], [(0, 1)], [(Rational(1, 2), Rational(1, 3))], z).as_wright()
        mittag_leffler(1/3, 1/2, -z)
        >>> t = Symbol('t', positive=True)
        >>> FoxH([(1, 1)], [], [], [(1, sqrt(2)/2)], t).as_wright()    # a stable density
        wright_phi(-sqrt(2)/2, 0, -1/t)
        """
        found = _wright_form(self._an, self._aother, self._bm, self._bother, self._z)
        if found is not None:
            return found
        if not self._bm and len(self._an) == 1:
            def tr(pairs: Sequence[HPair]) -> list[HPair]:
                return [(sub(ONE, p), A) for p, A in pairs]
            # (the inverse of z on the branch of -log(z): only for a positive z or integer powers)
            flipped = _wright_form(tr(self._bm), tr(self._bother), tr(self._an), tr(self._aother),
                                   div(ONE, self._z), integer_powers=self._z.is_positive is not True)
            if flipped is not None:
                return flipped
        return None

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        from sympy_extras.core.evalf import numeric_value
        from sympy_extras.functions.elementary.complexes import polar_sheet
        if all(A == 1 for _, A in self.ap + self.bq):
            g = MeijerG([a for a, _ in self._an], [a for a, _ in self._aother], [b for b, _ in self._bm],
                        [b for b, _ in self._bother], self._z)
            return g._numeric_node(prec)
        size = self._meijerg_size()
        if size is not None and size <= _SMALL_MEIJERG:
            reduced = self.as_meijerg()
            if reduced is not None:
                return numeric_value(reduced, prec)
        lists: list[list[_NumPair]] = []
        for pairs in (self._an, self._aother, self._bm, self._bother):
            numeric = _numeric_pairs(pairs, prec)
            if numeric is None:
                return None
            lists.append(numeric)
        sheet = polar_sheet(self._z, prec)
        with working_precision(prec + 20):
            if sheet is not None:
                w, k = sheet
                if w == 0:
                    return None
                logz = mpmath.log(w) + 2j * mpmath.pi * k
            else:
                value = numeric_value(self._z, prec + 20)
                if value is None:
                    return None
                if value == 0:
                    return _value_at_zero(_NumericH(lists[0], lists[1], lists[2], lists[3]))
                logz = mpmath.log(value)
        return foxh_value(_NumericH(lists[0], lists[1], lists[2], lists[3]), mpmath.mpc(logz), prec)


def _wright_form(an: Sequence[HPair], aother: Sequence[HPair], bm: Sequence[HPair], bother: Sequence[HPair],
                 z: Expr, integer_powers: bool = False) -> Optional[Expr]:
    """The Wright or Mittag-Leffler form of the H-function of the lists
    (one left pole family), ``None`` without one; with ``integer_powers``
    only when no power of ``z`` but integer ones appears."""
    if len(bm) != 1:
        return None
    b1, B1 = bm[0]
    if not B1.is_number or B1.is_positive is not True:
        return None
    shift = div(b1, B1)
    if integer_powers and (B1 != 1 or shift != 0):
        return None
    if B1 != 1 and not (z.is_positive is True or sub(B1, ONE).is_nonnegative is True):
        return None

    def normal(pairs: Sequence[HPair]) -> list[HPair]:
        # (a, A) -> (a - shift*A, A/B1): the power z**shift taken out, the scales divided by B1
        return [(sub(a, mul(shift, A)), div(A, B1)) for a, A in pairs]
    an_, aother_, bother_ = normal(an), normal(aother), normal(bother)
    w = z if B1 == 1 else pow(z, div(ONE, B1))
    prefactor = div(pow(z, shift), B1)
    found: Optional[Expr] = None
    if not an_ and not aother_ and not bother_:
        # H^{1,0}_{0,1}[w | (0, 1)] = exp(-w) = phi(0, 1; -w)
        from sympy_extras.functions.elementary.exponential import exp
        found = exp(mul(Integer(-1), w))
    elif not an_ and not aother_ and len(bother_) == 1:
        c, rho = bother_[0]
        found = wright_phi(rho, sub(ONE, c), mul(Integer(-1), w))
    elif not an_ and len(aother_) == 1 and not bother_:
        beta, A = aother_[0]
        if sub(ONE, A).is_positive is True:
            found = wright_phi(mul(Integer(-1), A), beta, mul(Integer(-1), w))
    elif len(an_) == 1 and not aother_ and len(bother_) == 1 and an_[0] == (ZERO, ONE):
        c, alpha = bother_[0]
        found = mittag_leffler(alpha, sub(ONE, c), mul(Integer(-1), w))
    if found is None:
        return None
    return mul(prefactor, found)


def foxh(an: PairsLike, aother: PairsLike, bm: PairsLike, bother: PairsLike, z: ExprLike) -> Expr:
    """``foxh(an, aother, bm, bother, z)``, each list of pairs
    ``(parameter, scale)`` ordered: the ``meijerg`` of the parameters when
    every scale is 1, the :class:`FoxH` node otherwise. A scale which is
    not positive is refused (``ValueError``).

    >>> from sympy_extras.core import Symbol, sqrt
    >>> from sympy_extras.functions.special.foxh import foxh
    >>> z = Symbol('z')
    >>> foxh([(0, 1)], [], [(0, 1)], [], z), foxh([(0, sqrt(2))], [], [(0, 1)], [], z)
    (meijerg(((0,), ()), ((0,), ()), z), foxh((((0, sqrt(2)),), ()), (((0, 1),), ()), z))
    """
    lists = [_ordered(_pairs(p)) for p in (an, aother, bm, bother)]
    _check_scales(lists)
    if all(A == 1 for pairs in lists for _, A in pairs):
        return meijerg([a for a, _ in lists[0]], [a for a, _ in lists[1]], [b for b, _ in lists[2]],
                       [b for b, _ in lists[3]], z)
    return FoxH(lists[0], lists[1], lists[2], lists[3], z)


# ---------------------------------------------------------------------------
# the numerical value

#: the most parameters of the G-function of commensurable scales which
#: mpmath evaluates in place of the series here (a G-function of 41
#: parameters took minutes)
_SMALL_MEIJERG = 12

#: a numerical parameter and its (positive) scale
_NumPair = tuple[mpmath.mpc, mpmath.mpf]


def _numeric_pairs(pairs: Sequence[HPair], prec: int) -> Optional[list[_NumPair]]:
    from sympy_extras.core.evalf import numeric_value
    result: list[_NumPair] = []
    for a, A in pairs:
        va = numeric_value(a, prec + 20)
        vA = numeric_value(A, prec + 20)
        if va is None or vA is None or vA.imag != 0 or vA.real <= 0:
            return None
        result.append((mpmath.mpc(va), mpmath.mpf(vA.real)))
    return result


class _NumericH:
    """The numbers of an H-function: its four lists of ``(parameter,
    scale)`` and the integrand of its Mellin–Barnes integral."""

    __slots__ = ('an', 'aother', 'bm', 'bother')

    def __init__(self, an: list[_NumPair], aother: list[_NumPair], bm: list[_NumPair],
                 bother: list[_NumPair]) -> None:
        self.an: Final[list[_NumPair]] = an
        self.aother: Final[list[_NumPair]] = aother
        self.bm: Final[list[_NumPair]] = bm
        self.bother: Final[list[_NumPair]] = bother

    def theta(self, s: mpmath.mpc, skip_left: int = -1, skip_right: int = -1) -> mpmath.mpc:
        """The integrand without ``z**(-s)``, without the gamma function
        of the left pole family ``skip_left`` or the right one
        ``skip_right``."""
        value = mpmath.mpc(1)
        for j, (b, B) in enumerate(self.bm):
            if j != skip_left:
                value *= mpmath.gamma(b + B * s)
        for j, (a, A) in enumerate(self.an):
            if j != skip_right:
                value *= mpmath.gamma(1 - a - A * s)
        for b, B in self.bother:
            value *= mpmath.rgamma(1 - b - B * s)
        for a, A in self.aother:
            value *= mpmath.rgamma(a + A * s)
        return value

    def delta(self) -> mpmath.mpf:
        return mpmath.fsum([B for _, B in self.bm + self.bother]) - mpmath.fsum([A for _, A in self.an + self.aother])

    def a_star(self) -> mpmath.mpf:
        return (mpmath.fsum([A for _, A in self.an]) - mpmath.fsum([A for _, A in self.aother])
                + mpmath.fsum([B for _, B in self.bm]) - mpmath.fsum([B for _, B in self.bother]))

    def log_radius(self) -> mpmath.mpf:
        total = mpmath.mpf(0)
        for _, A in self.an + self.aother:
            total -= A * mpmath.log(A)
        for _, B in self.bm + self.bother:
            total += B * mpmath.log(B)
        return total

    def left_pole(self, j: int, k: int) -> mpmath.mpc:
        b, B = self.bm[j]
        return -(b + k) / B

    def right_pole(self, j: int, k: int) -> mpmath.mpc:
        a, A = self.an[j]
        return (1 - a + k) / A


def _poles_meet(h: _NumericH, tol: mpmath.mpf) -> bool:
    """Whether a left pole coincides with a right pole (no contour separates
    them: the function is not defined)."""
    for b, B in h.bm:
        for a, A in h.an:
            # A*k + B*l = R for integers k, l >= 0
            R = -(A * b + B * (1 - a))
            if abs(mpmath.im(R)) > tol:
                continue
            r = mpmath.re(R)
            if r < -tol:
                continue
            kmax = int(mpmath.floor((r + tol) / A))
            if kmax > 10000:
                return True
            for k in range(kmax + 1):
                rest = (r - A * k) / B
                if abs(rest - mpmath.nint(rest)) <= tol * (1 + abs(rest)):
                    return True
    return False


def _value_at_zero(h: _NumericH) -> Optional[mpmath.mpc]:
    """The value at ``z = 0``: 0 when every left exponent ``b/B`` has a
    positive real part, or without left poles when ``Delta >= 0`` or
    ``a* > 0``; ``None`` otherwise."""
    if not h.bm:
        if h.delta() >= 0 or h.a_star() > 0:
            return mpmath.mpc(0)
        return None
    if all(mpmath.re(b) / B > 0 for b, B in h.bm):
        return mpmath.mpc(0)
    return None


class _SeriesState:
    """The sum of the residues so far and the size of its largest term."""

    __slots__ = ('total', 'largest')

    def __init__(self) -> None:
        self.total: mpmath.mpc = mpmath.mpc(0)
        self.largest: mpmath.mpf = mpmath.mpf(0)


#: the most poles a residue series sums
_MAX_POLES = 6000
#: the most bits of working precision the series is summed at, beyond the target
_MAX_EXTRA_BITS = 1500


def _pole_neighbours(h: _NumericH, c: mpmath.mpc) -> list[mpmath.mpc]:
    """The poles (left and right) near ``c``."""
    found: list[mpmath.mpc] = []
    for j, (b, B) in enumerate(h.bm):
        k_real = -(mpmath.re(c) * B + mpmath.re(b))
        start = max(0, int(mpmath.floor(k_real)) - 1)
        for k in range(start, start + 4):
            found.append(h.left_pole(j, k))
    for j, (a, A) in enumerate(h.an):
        k_real = mpmath.re(c) * A - 1 + mpmath.re(a)
        start = max(0, int(mpmath.floor(k_real)) - 1)
        for k in range(start, start + 4):
            found.append(h.right_pole(j, k))
    return found


def _circle_residue(h: _NumericH, logz: mpmath.mpc, members: Sequence[mpmath.mpc], tol: mpmath.mpf,
                    wp: int) -> Optional[mpmath.mpc]:
    """The sum of the residues of ``theta(s)*z**(-s)`` at the poles
    ``members`` (which coincide, or nearly): its integral over a circle
    around them by the trapezoidal rule (the points of ``N`` reused for
    ``2*N``), ``None`` when it does not converge."""
    c = mpmath.fsum(members) / len(members)
    r_in = max(abs(s - c) for s in members)
    others = [s for s in _pole_neighbours(h, c) if min(abs(s - t) for t in members) > tol]
    r_out = min([abs(s - c) for s in others], default=mpmath.mpf(1))
    if r_out <= 8 * r_in:
        return None
    r = mpmath.sqrt(r_in * r_out) if r_in > 0 else r_out / 8
    total = mpmath.mpc(0)
    largest = mpmath.mpf(0)

    def add_points(N: int, step: int) -> None:
        nonlocal total, largest
        for k in range(0, N, step):
            w = mpmath.expjpi(mpmath.mpf(2 * k) / N)
            s = c + r * w
            term = h.theta(s) * mpmath.exp(-s * logz) * r * w
            total += term
            largest = max(largest, abs(term))
    N = 16
    add_points(N, 1)
    previous = total / N
    while N < 8192:
        N *= 2
        add_points(N, 2)
        current = total / N
        if abs(current - previous) <= mpmath.ldexp(largest, 8 - wp):
            return current
        previous = current
    return None


def _double_residue(h: _NumericH, logz: mpmath.mpc, left: bool, cluster: Sequence[tuple[int, int]],
                    s0: mpmath.mpc) -> Optional[mpmath.mpc]:
    """The residue of ``theta(s)*z**(-s)`` at a double pole ``s0`` of two
    gamma functions of the same side, ``cluster`` their (family, index)
    pairs, in closed form by the digamma functions: ``c1*c2*z**(-s0)*R*(B1*psi(k1
    + 1) + B2*psi(k2 + 1) + R'/R - log z)`` with ``Gamma(-k + B*e) =
    (-1)**k/(k!*B*e)*(1 + B*psi(k + 1)*e + ...)``; ``None`` when another
    factor vanishes or has a pole there (the circle then)."""
    (j1, k1), (j2, k2) = cluster
    # the residue of the gamma functions, and the first order of their Laurent series
    if left:
        B1, B2 = h.bm[j1][1], h.bm[j2][1]
        sign = 1
    else:
        B1, B2 = -h.an[j1][1], -h.an[j2][1]
        sign = 1
    c = (-1)**(k1 + k2) * mpmath.rgamma(k1 + 1) * mpmath.rgamma(k2 + 1) / (B1 * B2)
    log_derivative = B1 * mpmath.digamma(k1 + 1) + B2 * mpmath.digamma(k2 + 1) - logz
    rest = mpmath.mpc(1)
    for j, (b, B) in enumerate(h.bm):
        if left and j in (j1, j2):
            continue
        u = b + B * s0
        rest *= mpmath.gamma(u)
        log_derivative += B * mpmath.digamma(u)
    for j, (a, A) in enumerate(h.an):
        if not left and j in (j1, j2):
            continue
        u = 1 - a - A * s0
        rest *= mpmath.gamma(u)
        log_derivative -= A * mpmath.digamma(u)
    for b, B in h.bother:
        u = 1 - b - B * s0
        value = mpmath.rgamma(u)
        if value == 0:
            return None
        rest *= value
        log_derivative += B * mpmath.digamma(u)
    for a, A in h.aother:
        u = a + A * s0
        value = mpmath.rgamma(u)
        if value == 0:
            return None
        rest *= value
        log_derivative -= A * mpmath.digamma(u)
    return sign * c * rest * mpmath.exp(-s0 * logz) * log_derivative


def _series(h: _NumericH, logz: mpmath.mpc, left: bool, prec: int, wp: int,
            peak: mpmath.mpf) -> Optional[_SeriesState]:
    """The sum of the residues at the left poles (``left``) or minus that
    at the right poles, at ``wp`` bits, stopped when the terms are below
    the precision ``prec`` of the sum for a while past ``peak`` (the
    distance from the first pole beyond which the terms decrease);
    ``None`` when a cluster of poles is not summed or the budget of poles
    is spent."""
    state = _SeriesState()
    with working_precision(wp):
        families = h.bm if left else h.an
        count = len(families)
        if count == 0:
            return state
        tol = mpmath.ldexp(1, -(wp // 3))
        eps = mpmath.ldexp(1, -prec - 8)

        def location(j: int, k: int) -> mpmath.mpc:
            return h.left_pole(j, k) if left else h.right_pole(j, k)

        def key(s: mpmath.mpc) -> mpmath.mpf:
            return -mpmath.re(s) if left else mpmath.re(s)

        heap: list[tuple[mpmath.mpf, int, int]] = []
        for j in range(count):
            heapq.heappush(heap, (key(location(j, 0)), j, 0))
        first = heap[0][0]
        window = 2 * count + 3
        recent: list[mpmath.mpf] = []
        poles = 0
        while heap:
            k0, j0, i0 = heapq.heappop(heap)
            heapq.heappush(heap, (key(location(j0, i0 + 1)), j0, i0 + 1))
            slab: list[tuple[int, int]] = [(j0, i0)]
            while heap[0][0] <= k0 + tol:
                _, j1, i1 = heapq.heappop(heap)
                heapq.heappush(heap, (key(location(j1, i1 + 1)), j1, i1 + 1))
                slab.append((j1, i1))
            poles += len(slab)
            if poles > _MAX_POLES:
                return None
            # the clusters of the slab, by distance
            clusters: list[list[tuple[int, int]]] = []
            for item in slab:
                s = location(item[0], item[1])
                for cluster in clusters:
                    if any(abs(s - location(j, i)) <= tol for j, i in cluster):
                        cluster.append(item)
                        break
                else:
                    clusters.append([item])
            magnitude = mpmath.mpf(0)
            for cluster in clusters:
                term: Optional[mpmath.mpc] = None
                if len(cluster) == 1:
                    j, k = cluster[0]
                    s = location(j, k)
                    try:
                        if left:
                            rest = h.theta(s, skip_left=j)
                            scale = h.bm[j][1]
                        else:
                            rest = h.theta(s, skip_right=j)
                            scale = h.an[j][1]
                        term = (-1)**k * mpmath.rgamma(k + 1) / scale * rest * mpmath.exp(-s * logz)
                    except (ValueError, ZeroDivisionError):
                        # a pole of another gamma function within the tolerance
                        term = None
                if term is None and len(cluster) == 2:
                    try:
                        s = location(cluster[0][0], cluster[0][1])
                        double = _double_residue(h, logz, left, cluster, s)
                        if double is not None:
                            term = double if left else -double
                    except (ValueError, ZeroDivisionError):
                        term = None
                if term is None:
                    residue = _circle_residue(h, logz, [location(j, i) for j, i in cluster], tol, wp)
                    if residue is None:
                        return None
                    term = residue if left else -residue
                state.total += term
                magnitude = max(magnitude, abs(term))
            state.largest = max(state.largest, magnitude)
            recent.append(magnitude)
            if len(recent) >= 2 * window and k0 - first > peak:
                last = max(recent[-window:])
                before = max(recent[-2 * window:-window])
                if last <= eps * abs(state.total) and last <= before:
                    return state
                if state.total == 0 and last == 0 and before == 0:
                    return state
    return state


def _peak(h: _NumericH, logz: mpmath.mpc, left: bool) -> Optional[mpmath.mpf]:
    """The distance from the first pole beyond which the terms of the
    series decrease (by a factor 2 or more), ``None`` when the series
    does not converge."""
    delta = h.delta()
    excess = (mpmath.re(logz) - h.log_radius()) * (1 if left else -1)
    if delta == 0:
        if excess >= -mpmath.mpf(1) / 1000:
            return None
        return mpmath.mpf(4) / -excess
    if (delta > 0) != left:
        return None
    rate = abs(delta)
    return mpmath.exp(max(excess + mpmath.log(2), mpmath.mpf(0)) / rate) + 2


def _residue_sum(h: _NumericH, logz: mpmath.mpc, left: bool, prec: int) -> Optional[mpmath.mpc]:
    """The series of the residues at the working precision raised by the
    cancellation, ``None`` when it does not converge or needs more than
    ``_MAX_EXTRA_BITS`` more bits."""
    peak = _peak(h, logz, left)
    if peak is None:
        return None
    wp = prec + 30
    while True:
        state = _series(h, logz, left, prec, wp, peak)
        if state is None:
            return None
        if state.largest == 0:
            return mpmath.mpc(0)
        if state.total == 0:
            lost = wp
        else:
            lost = max(0, int(mpmath.mag(state.largest)) - int(mpmath.mag(state.total)))
        if wp - lost >= prec + 12:
            return state.total
        if wp - prec >= _MAX_EXTRA_BITS:
            return None
        wp = min(prec + _MAX_EXTRA_BITS, max(2 * wp - prec, prec + lost + 40))


def _real_parameters(h: _NumericH) -> bool:
    return all(mpmath.im(a) == 0 for a, _ in h.an + h.aother + h.bm + h.bother)


def _log_size(h: _NumericH, gamma_: mpmath.mpf, logz: mpmath.mpc) -> mpmath.mpf:
    """``log|theta(gamma)*z**(-gamma)|`` on the real axis."""
    total = -gamma_ * mpmath.re(logz)
    for b, B in h.bm:
        total += mpmath.re(mpmath.loggamma(b + B * gamma_))
    for a, A in h.an:
        total += mpmath.re(mpmath.loggamma(1 - a - A * gamma_))
    for b, B in h.bother:
        total -= mpmath.re(mpmath.loggamma(1 - b - B * gamma_))
    for a, A in h.aother:
        total -= mpmath.re(mpmath.loggamma(a + A * gamma_))
    return total


def _saddle_line(h: _NumericH, logz: mpmath.mpc, lower: Optional[mpmath.mpf],
                 upper: Optional[mpmath.mpf]) -> mpmath.mpf:
    """A line ``Re(s) = gamma`` between the left poles (``> lower``) and
    the right ones (``< upper``) near the minimum of the integrand on the
    real axis (the saddle point): the integral along it does not cancel
    when the value is exponentially small."""
    if lower is not None and upper is not None:
        width = upper - lower
        candidates = [lower + width * k / 32 for k in range(1, 32)]
    elif lower is not None:
        candidates = [lower + mpmath.ldexp(1, k) / 16 for k in range(0, 20)]
    elif upper is not None:
        candidates = [upper - mpmath.ldexp(1, k) / 16 for k in range(0, 20)]
    else:
        candidates = [sign * mpmath.ldexp(1, k) / 16 for sign in (1, -1) for k in range(0, 20)] + [mpmath.mpf(0)]

    def size(g: mpmath.mpf) -> mpmath.mpf:
        try:
            value = _log_size(h, g, logz)
        except (ValueError, ZeroDivisionError):
            return mpmath.inf
        return value if mpmath.isfinite(value) else mpmath.inf
    sizes = [size(g) for g in candidates]
    best = min(range(len(candidates)), key=lambda i: sizes[i])
    # a few steps of golden section between the neighbours of the best candidate
    lo = candidates[best - 1] if best > 0 else (lower if lower is not None else candidates[best] - 1)
    hi = candidates[best + 1] if best + 1 < len(candidates) else (upper if upper is not None else candidates[best] + 1)
    ratio = (mpmath.sqrt(5) - 1) / 2
    for _ in range(30):
        g1 = hi - ratio * (hi - lo)
        g2 = lo + ratio * (hi - lo)
        if size(g1) <= size(g2):
            hi = g2
        else:
            lo = g1
    middle = (lo + hi) / 2
    # away from the poles by a little
    if lower is not None:
        middle = max(middle, lower + mpmath.mpf(1) / 64)
    if upper is not None:
        middle = min(middle, upper - mpmath.mpf(1) / 64)
    return middle


def _line_integral(h: _NumericH, logz: mpmath.mpc, prec: int) -> Optional[mpmath.mpc]:
    """The Mellin–Barnes integral along a vertical line between the left
    and the right poles, at the saddle point of the integrand on the real
    axis, by mpmath's quadrature: when ``a* > 0`` and ``|arg z| < a* pi/2``
    ([KS]_ chapter 1); ``None`` otherwise or when the error estimate is
    too large (computed at ``prec + 60`` bits: at fewer, mpmath's
    tanh-sinh rule stopped at its highest degree with an error estimate
    far above the error)."""
    wp = prec + 60
    with working_precision(wp):
        rate = h.a_star() * mpmath.pi / 2 - abs(mpmath.im(logz))
        if rate <= 0:
            return None
        lower = max([-mpmath.re(b) / B for b, B in h.bm], default=None)
        upper = min([(1 - mpmath.re(a)) / A for a, A in h.an], default=None)
        if lower is not None and upper is not None and lower >= upper:
            return None
        gamma_ = _saddle_line(h, logz, lower, upper)

        def integrand(t: mpmath.mpf) -> mpmath.mpc:
            s = mpmath.mpc(gamma_, t)
            return h.theta(s) * mpmath.exp(-s * logz)

        try:
            peak = abs(integrand(mpmath.mpf(0)))
            # the integrand decays like exp(-rate*|t|) times a power of |t|
            T = mpmath.mpf(8) / rate
            threshold = mpmath.ldexp(peak, -wp - 10)
            while T < 10**6 and max(abs(integrand(T)), abs(integrand(-T))) > threshold:
                T *= mpmath.mpf(3) / 2
            frequency = abs(mpmath.re(logz)) + abs(h.delta()) * mpmath.log(1 + T) + 1
            pieces = int(min(40, max(2, mpmath.ceil(T * frequency / 16))))
            if _real_parameters(h) and mpmath.im(logz) == 0:
                # the integrand at -t is the conjugate of that at t
                points = [T * k / pieces for k in range(pieces + 1)] + [mpmath.inf]
                half, error = mpmath.quad(integrand, points, error=True)
                value, error = 2 * mpmath.re(half), 2 * error
            else:
                points = [-mpmath.inf] + [-T + 2 * T * k / (2 * pieces) for k in range(2 * pieces + 1)] \
                    + [mpmath.inf]
                value, error = mpmath.quad(integrand, points, error=True)
        except (ValueError, ZeroDivisionError):
            return None
        value = value / (2 * mpmath.pi)
        error = error / (2 * mpmath.pi)
        if not mpmath.isfinite(abs(value)) or error > mpmath.ldexp(abs(value), -prec - 2):
            return None
        return mpmath.mpc(value)


def foxh_value(h: _NumericH, logz: mpmath.mpc, prec: int) -> Optional[mpmath.mpc]:
    """The value of the H-function of the numbers ``h`` at the point of
    logarithm ``logz`` (on the Riemann surface of the logarithm) to
    ``prec`` bits: the series of the residues which converges, else the
    integral along a vertical line; ``None`` when neither is available
    (or the poles are not separated)."""
    with working_precision(prec + 30):
        if _poles_meet(h, mpmath.ldexp(1, -prec)):
            return None
        delta = h.delta()
        log_radius = h.log_radius()
    order: list[bool] = []
    if delta > 0:
        order = [True]
    elif delta < 0:
        order = [False]
    elif mpmath.re(logz) < log_radius:
        order = [True]
    else:
        order = [False]
    for left in order:
        value = _residue_sum(h, logz, left, prec)
        if value is not None:
            return value
    return _line_integral(h, logz, prec)


def _value_of(an: Sequence[tuple[float, float]], aother: Sequence[tuple[float, float]],
              bm: Sequence[tuple[float, float]], bother: Sequence[tuple[float, float]], z: complex,
              prec: int = 53, line: bool = False) -> Optional[mpmath.mpc]:
    """The value of the H-function of the numbers (a helper of the tests):
    by the series, or by the line integral with ``line``."""
    with working_precision(prec + 30):
        lists = [[(mpmath.mpc(a), mpmath.mpf(A)) for a, A in pairs] for pairs in (an, aother, bm, bother)]
        h = _NumericH(lists[0], lists[1], lists[2], lists[3])
        logz = mpmath.log(mpmath.mpc(z))
    if line:
        return _line_integral(h, logz, prec)
    return foxh_value(h, logz, prec)


# ---------------------------------------------------------------------------
# the Wright function and the Mittag-Leffler function

def _series_value(coefficient: Callable[[int], mpmath.mpc], z: mpmath.mpc, prec: int,
                  growth: mpmath.mpf) -> Optional[mpmath.mpc]:
    """``sum(coefficient(k)*z**k)`` at a precision raised by the
    cancellation; ``growth`` is ``1/rho`` of the terms ``|z|**k/k!**rho``,
    for the position of the largest term. ``None`` beyond the budget,
    found at once from the size of the largest term when ``z`` is not
    near the positive axis (``E(1/3, -30)`` has terms of ``2**39000``: the
    budget was exhausted in a minute and a half)."""
    with working_precision(53):
        zz = mpmath.mpc(z)
        if zz != 0 and abs(mpmath.arg(zz)) > mpmath.mpf(1) / 8:
            k_peak = int(mpmath.ceil(abs(zz)**growth))
            estimate = max(mpmath.log(abs(coefficient(k)) + mpmath.ldexp(1, -10**6), 2) + k * mpmath.log(abs(zz), 2)
                           for k in {max(0, k_peak // 2), k_peak, 2 * k_peak})
            if estimate > 600:
                return None
    wp = prec + 30
    while True:
        with working_precision(wp):
            zz = mpmath.mpc(z)
            peak = int(mpmath.ceil(abs(zz)**growth)) + 10 if zz != 0 else 0
            total = mpmath.mpc(0)
            largest = mpmath.mpf(0)
            power = mpmath.mpc(1)
            eps = mpmath.ldexp(1, -wp)
            small = 0
            k = 0
            while True:
                term = coefficient(k) * power
                total += term
                size = abs(term)
                largest = max(largest, size)
                if k > peak and size <= eps * abs(total):
                    small += 1
                    if small >= 3:
                        break
                else:
                    small = 0
                k += 1
                if k > 100000:
                    return None
                power *= zz
            if largest == 0:
                return mpmath.mpc(0)
            lost = wp if total == 0 else max(0, int(mpmath.mag(largest)) - int(mpmath.mag(total)))
            if wp - lost >= prec + 12:
                return mpmath.mpc(total)
            if wp - prec >= 600:
                return None
            wp = min(prec + 600, max(2 * wp - prec, prec + lost + 40))


class WrightPhi(DefinedFunction):
    """The Wright function ``wright_phi(rho, beta, z)`` =
    ``sum(z**k/(k!*gamma(rho*k + beta)))`` ([DLMF]_ 10.46.1), entire for
    ``rho > -1``; unevaluated (``wright_phi`` evaluates).

    ``wright_phi(1, nu + 1, -z**2/4)`` is ``(z/2)**(-nu)*besselj(nu, z)``;
    ``wright_phi(-1/2, 1/2, -z)`` is ``exp(-z**2/4)/sqrt(pi)``."""

    function_name = 'wright_phi'
    nargs = frozenset({3})
    call_nargs = frozenset({3})
    generic_nseries = True
    unbranched = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from sympy_extras.functions.elementary.exponential import exp
        from sympy_extras.functions.special.gamma_functions import gamma
        rho, beta, z = args
        if z.is_zero is True:
            return div(ONE, gamma(beta))
        if rho.is_zero is True:
            return div(exp(z), gamma(beta))
        return None

    def fdiff(self, argindex: int) -> Expr:
        if argindex != 3:
            return DefinedFunction.fdiff(self, argindex)
        rho, beta, z = self.args
        return wright_phi(rho, add(rho, beta), z)

    def as_foxh(self) -> Optional[Expr]:
        """The H-function: ``H^{1,0}_{0,2}[-z | -; (0, 1), (1 - beta, rho)]``
        for ``rho > 0``, ``H^{1,0}_{1,1}[-z | (beta, -rho); (0, 1)]`` for
        ``-1 < rho < 0`` (the residues of ``Gamma(s)`` give the series); ``None`` when the
        sign of ``rho`` is not known or ``rho`` is 0."""
        rho, beta, z = self.args
        w = mul(Integer(-1), z)
        if rho.is_positive is True:
            return FoxH([], [], [(ZERO, ONE)], [(sub(ONE, beta), rho)], w)
        if rho.is_negative is True and add(rho, ONE).is_positive is True:
            return FoxH([], [(beta, mul(Integer(-1), rho))], [(ZERO, ONE)], [], w)
        return None

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        rho, beta, z = values
        if mpmath.im(rho) != 0 or mpmath.re(rho) <= -1:
            return None
        r = mpmath.re(rho)

        def coefficient(k: int) -> mpmath.mpc:
            return mpmath.rgamma(k + 1) * mpmath.rgamma(r * k + beta)
        growth = 1 / (1 + r)
        value = _series_value(coefficient, z, int(mpmath.mp.prec), growth)
        if value is not None:
            return value
        h = self.as_foxh()
        if h is None:
            return None
        from sympy_extras.core.evalf import numeric_value
        prec = int(mpmath.mp.prec)
        return numeric_value(h, prec) if not h.free_symbols else None

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


def wright_phi(rho: ExprLike, beta: ExprLike, z: ExprLike) -> Expr:
    """The Wright function ``phi(rho, beta; z)`` ([DLMF]_ 10.46.1),
    evaluated: ``1/gamma(beta)`` at ``z = 0``, ``exp(z)/gamma(beta)`` for
    ``rho = 0``.

    >>> from sympy_extras.core import Symbol, Rational
    >>> from sympy_extras.functions.special.foxh import wright_phi
    >>> z = Symbol('z')
    >>> wright_phi(Rational(1, 2), 1, 0), wright_phi(0, 2, z), wright_phi(1, 1, z).diff(z)
    (1, exp(z), wright_phi(1, 2, z))
    """
    return WrightPhi.apply(to_expr(rho), to_expr(beta), to_expr(z))


class MittagLeffler(DefinedFunction):
    """The Mittag-Leffler function ``mittag_leffler(alpha, beta, z)`` =
    ``sum(z**k/gamma(alpha*k + beta))`` ([DLMF]_ 10.46.3), entire for
    ``alpha > 0``; unevaluated (``mittag_leffler`` evaluates).

    The derivative is ``(E(alpha, beta - 1, z) + (1 - beta)*E(alpha, beta,
    z))/(alpha*z)`` (differentiating the series), Mathematica's form, undefined at
    ``z = 0`` where the function is differentiable (a decision, see
    ``docs/conventions.md``)."""

    function_name = 'mittag_leffler'
    nargs = frozenset({3})
    call_nargs = frozenset({2, 3})
    generic_nseries = True
    unbranched = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from sympy_extras.functions.elementary.exponential import exp
        from sympy_extras.functions.elementary.hyperbolic import cosh
        from sympy_extras.functions.special.error_functions import erfc
        from sympy_extras.functions.special.gamma_functions import gamma
        from sympy_extras.core.power import sqrt
        alpha, beta, z = args
        if z.is_zero is True:
            return div(ONE, gamma(beta))
        if beta == 1:
            if alpha == 1:
                return exp(z)
            if alpha == 2:
                return cosh(sqrt(z))
            if alpha == HALF:
                return mul(exp(pow(z, Integer(2))), erfc(mul(Integer(-1), z)))
        return None

    def fdiff(self, argindex: int) -> Expr:
        if argindex != 3:
            return DefinedFunction.fdiff(self, argindex)
        alpha, beta, z = self.args
        return div(add(mittag_leffler(alpha, sub(beta, ONE), z), mul(sub(ONE, beta), mittag_leffler(alpha, beta, z))),
                   mul(alpha, z))

    def as_foxh(self) -> Optional[Expr]:
        """The H-function ``H^{1,1}_{1,2}[-z | (0, 1); (0, 1), (1 - beta,
        alpha)]`` (the residues of ``Gamma(s)`` give the series) for ``alpha > 0``; ``None`` when the sign
        of ``alpha`` is not known."""
        alpha, beta, z = self.args
        if alpha.is_positive is not True:
            return None
        return FoxH([(ZERO, ONE)], [], [(ZERO, ONE)], [(sub(ONE, beta), alpha)], mul(Integer(-1), z))

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        alpha, beta, z = values
        if mpmath.im(alpha) != 0 or mpmath.re(alpha) <= 0:
            return None
        a = mpmath.re(alpha)

        def coefficient(k: int) -> mpmath.mpc:
            return mpmath.rgamma(a * k + beta)
        prec = int(mpmath.mp.prec)
        value = _series_value(coefficient, z, prec, 1 / a)
        if value is not None:
            return value
        # the line integral of the H-function: no cancellation (a* = 2 - alpha)
        with working_precision(prec + 30):
            h = _NumericH([(mpmath.mpc(0), mpmath.mpf(1))], [], [(mpmath.mpc(0), mpmath.mpf(1))],
                          [(1 - beta, a)])
            if -z == 0:
                return None
            logz = mpmath.log(-z)
        return _line_integral(h, logz, prec)

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


def mittag_leffler(alpha: ExprLike, beta: ExprLike, z: Optional[ExprLike] = None) -> Expr:
    """The Mittag-Leffler function ``E(alpha, beta; z)`` ([DLMF]_ 10.46.3),
    ``mittag_leffler(alpha, z)`` being ``E(alpha, 1; z)`` (Mathematica's
    ``MittagLefflerE``), evaluated: ``1/gamma(beta)`` at ``z = 0``,
    ``exp(z)``, ``cosh(sqrt(z))`` and ``exp(z**2)*erfc(-z)`` for
    ``(alpha, beta) = (1, 1), (2, 1), (1/2, 1)`` ([GKMR]_ chapter 3).

    >>> from sympy_extras.core import Symbol, Rational
    >>> from sympy_extras.functions.special.foxh import mittag_leffler
    >>> z = Symbol('z')
    >>> mittag_leffler(Rational(1, 2), z), mittag_leffler(Rational(3, 2), z)
    ((2 - erfc(z))*exp(z**2), mittag_leffler(3/2, 1, z))
    """
    if z is None:
        return MittagLeffler.apply(to_expr(alpha), ONE, to_expr(beta))
    return MittagLeffler.apply(to_expr(alpha), to_expr(beta), to_expr(z))


def to_foxh(e: Expr) -> Expr:
    """``e`` with its Wright and Mittag-Leffler functions (of known sign of
    the first parameter) and its G-functions written as :class:`FoxH`
    nodes (the G-functions with unit scales, unevaluated).

    >>> from sympy_extras.core import Symbol, Rational
    >>> from sympy_extras.functions.special.foxh import to_foxh, mittag_leffler
    >>> z = Symbol('z')
    >>> to_foxh(mittag_leffler(Rational(1, 2), 2, z))
    foxh((((0, 1),), ()), (((0, 1),), ((-1, 1/2),)), -z)
    """
    rule: dict[Basic, Basic] = {}
    for node in e.atoms(WrightPhi, MittagLeffler, MeijerG):
        if isinstance(node, (WrightPhi, MittagLeffler)):
            h = node.as_foxh()
            if h is not None:
                rule[node] = h
        elif isinstance(node, MeijerG):
            one = ONE
            rule[node] = FoxH([(a, one) for a in node.an], [(a, one) for a in node.aother],
                              [(b, one) for b in node.bm], [(b, one) for b in node.bother], node.argument)
    result = e.xreplace(rule)
    if not isinstance(result, Expr):
        raise TypeError("to_foxh changed the expression into a %s" % (type(result).__name__,))
    return result
