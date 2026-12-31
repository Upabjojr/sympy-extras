"""The numerical value of a definite ``Integral``: SymPy's ``evalf_integral``.

Ported from SymPy's ``sympy.core.evalf`` (``evalf_integral``,
``do_integral``): the tanh-sinh quadrature of mpmath (``quadts``) of the
integrand evaluated by the numerical rules of the core's nodes, at
increasing working precision until the accuracy estimated from the
largest value of the integrand and the error of the quadrature reaches
the precision asked for (or the largest precision, twice the asked one
and at least 333 bits, SymPy's ``maxprec`` of ``evalf``). Unlike SymPy,
the accuracy is relative to each part of the value (SymPy takes mpmath's
absolute error for a relative accuracy, sympy/sympy#32168 EB1), each part
integrated on its own with the integrand scaled to a value of about 1.

References
==========

.. [1] F. Johansson, mpmath: a Python library for arbitrary-precision
       floating-point arithmetic, http://mpmath.org (``quad``).
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/core/evalf.py (evalf_integral, do_integral) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: strict typing; mpmath numbers instead of SymPy's mpf tuples;
# the integrand compiled by the numerical rules of the core's nodes; no
# oscillatory quadrature option (``quad='osc'``); None when not evaluable;
# the accuracy relative to each part, the parts integrated apart, scaled.
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import Callable, Optional

import mpmath

from sympy_extras.core._precision import working_precision

from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import Infinity, NegativeInfinity
from sympy_extras.core.symbol import Symbol

__all__ = ['evalf_integral', 'do_integral']

#: a value of the quadrature with its estimated accuracy in bits
Quadrature = tuple[mpmath.mpc, int]

_MINUS_INF = -(10**9)


def _fastlog(x: mpmath.mpf) -> int:
    """SymPy's ``fastlog``: an estimate of ``log2(|x|)``."""
    if x == 0 or not mpmath.isfinite(x):
        return _MINUS_INF
    sign, man, exp, bc = mpmath.mpf(x)._mpf_
    return int(exp) + int(bc)


def _bound(e: Expr, prec: int) -> Optional[mpmath.mpf]:
    """An end of the range as an mpmath number (``inf`` for ``oo``)."""
    from sympy_extras.core.evalf import numeric_value
    if isinstance(e, Infinity):
        return mpmath.mpf('inf')
    if isinstance(e, NegativeInfinity):
        return mpmath.mpf('-inf')
    value = numeric_value(e, prec)
    if value is None or mpmath.im(value) != 0:
        return None
    return mpmath.mpf(mpmath.re(value))


def _integrand(f: Expr, x: Symbol) -> Optional[Callable[[mpmath.mpc], mpmath.mpc]]:
    """``f`` as a function of ``x`` evaluated by mpmath at its working
    precision; ``None`` for a node without a numerical rule, and for a
    delta function of ``x`` (``DiracDelta``, ``SingularityFunction`` of a
    negative order): a distribution, zero at every point of the
    quadrature but one, whose integral the quadrature cannot see
    (``x**3*DiracDelta(x - 2)`` over ``(0, 3)`` was ``0.0`` for ``8``,
    sympy/sympy#17546)."""
    from sympy_extras.core.basic import preorder_traversal
    from sympy_extras.functions.special.delta_functions import DiracDelta
    from sympy_extras.functions.special.singularity_functions import SingularityFunctionNode
    from sympy_extras.integrals.definite import _numeric_function
    for node in preorder_traversal(f):
        if isinstance(node, DiracDelta) and node.has(x):
            return None
        if isinstance(node, SingularityFunctionNode) and node.has(x) and node.args[2].is_nonnegative is not True:
            return None
    try:
        return _numeric_function(f, x)
    except (ValueError, TypeError, ZeroDivisionError, OverflowError):
        return None


def _subdivision(lo: mpmath.mpf, hi: mpmath.mpf) -> list[mpmath.mpf]:
    """The nodes of the subdivision of the range: a long finite range in
    pieces of length about one (at most 100), an infinite one with nodes
    at distances 1, 10, 100 and 1000 of its finite end (a single
    tanh-sinh rule over ``(-326, 500)`` misses the peak of ``exp(-x**2)``
    and estimates no error; SymPy's ``quadts`` over the whole range
    does)."""
    inf = mpmath.mpf('inf')
    if lo == -inf and hi == inf:
        return [lo, mpmath.mpf(-100), mpmath.mpf(-10), mpmath.mpf(-1), mpmath.mpf(0), mpmath.mpf(1),
                mpmath.mpf(10), mpmath.mpf(100), hi]
    if hi == inf or hi == -inf:
        sign = 1 if hi == inf else -1
        return [lo] + [lo + sign * mpmath.mpf(d) for d in (1, 10, 100, 1000)] + [hi]
    if lo == inf or lo == -inf:
        return list(reversed(_subdivision(hi, lo)))
    pieces = min(int(mpmath.ceil(abs(hi - lo))), 100)
    if pieces <= 2:
        return [lo, hi]
    return [lo + (hi - lo) * k / pieces for k in range(pieces)] + [hi]


def _kinks(f: Expr, x: Symbol, prec: int, lo: mpmath.mpf, hi: mpmath.mpf) -> list[mpmath.mpf]:
    """The real points where an argument of ``Abs``, ``sign``,
    ``Heaviside``, ``Max``, ``Min`` or a relation of a ``Piecewise``,
    linear in ``x``, changes sign, or one of ``floor`` and ``ceiling`` is
    an integer (at most 400 in the range ``(lo, hi)``): nodes of the
    subdivision (the integrand has a kink or a jump there, which SymPy's
    single tanh-sinh rule resolves to five digits only)."""
    from sympy_extras.core.basic import preorder_traversal
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.relational import Relational
    from sympy_extras.functions.elementary.complexes import Abs, Sign
    from sympy_extras.functions.elementary.integers import Ceiling, Floor
    from sympy_extras.functions.elementary.miscellaneous import Max, Min
    from sympy_extras.functions.elementary.piecewise import Piecewise
    from sympy_extras.functions.special.delta_functions import Heaviside
    arguments: list[Expr] = []
    steps: list[Expr] = []
    for node in preorder_traversal(f):
        if isinstance(node, (Floor, Ceiling)) and isinstance(node.args[0], Expr):
            steps.append(node.args[0])
        elif isinstance(node, (Abs, Sign, Heaviside)) and isinstance(node.args[0], Expr):
            arguments.append(node.args[0])
        elif isinstance(node, (Max, Min)):
            items = [a for a in node.args if isinstance(a, Expr)]
            arguments.extend(a - b for a, b in zip(items, items[1:]))
        elif isinstance(node, Piecewise):
            for c in preorder_traversal(node):
                if isinstance(c, Relational) and isinstance(c.lhs, Expr) and isinstance(c.rhs, Expr):
                    arguments.append(c.lhs - c.rhs)
    points: list[mpmath.mpf] = []
    for u, step in [(u, False) for u in arguments] + [(u, True) for u in steps]:
        if not u.has(x):
            continue
        slope = u.diff(x)
        if slope.has(x) or not slope.is_number:
            continue
        rest = u.subs(x, 0)
        if not isinstance(rest, Expr):
            continue
        a, b = numeric_value(slope, prec), numeric_value(rest, prec)
        if a is None or b is None or a == 0 or mpmath.im(a) != 0 or mpmath.im(b) != 0:
            continue
        with working_precision(prec):
            slope_, rest_ = mpmath.re(a), mpmath.re(b)
            if not step:
                points.append(-rest_ / slope_)
                continue
            # floor and ceiling jump where the argument is an integer
            ends = sorted([slope_ * lo + rest_, slope_ * hi + rest_]) if mpmath.isfinite(lo) and mpmath.isfinite(hi) \
                else None
            if ends is None or ends[1] - ends[0] > 400:
                continue
            for n in range(int(mpmath.ceil(ends[0])), int(mpmath.floor(ends[1])) + 1):
                points.append((n - rest_) / slope_)
    return points


def _quadrature(h: Callable[[mpmath.mpf], mpmath.mpc], nodes: list[mpmath.mpf],
                maxdegree: Optional[int] = None) -> Optional[tuple[mpmath.mpc, mpmath.mpf]]:
    """mpmath's tanh-sinh quadrature of ``h`` over the pieces between the
    ``nodes`` with its error estimate (of degree at most ``maxdegree``,
    mpmath's own limit when ``None``); ``None`` when ``h`` fails at a
    point or the value is not finite."""
    try:
        if maxdegree is None:
            result, error = mpmath.quad(h, nodes, method='tanh-sinh', error=True)
        else:
            result, error = mpmath.quad(h, nodes, method='tanh-sinh', error=True, maxdegree=maxdegree)
    except (ValueError, TypeError, ZeroDivisionError, OverflowError, NotImplementedError,
            mpmath.libmp.NoConvergence):
        return None
    value = mpmath.mpc(result)
    if not (mpmath.isfinite(mpmath.re(value)) and mpmath.isfinite(mpmath.im(value))):
        return None
    return value, mpmath.mpf(abs(error))


#: the degree of the first, coarse quadrature, which estimates the size of
#: the value (its nodes are among those of the full quadrature)
_COARSE_DEGREE = 3

#: the bits by which the size of a part of the value may differ from 1
#: before its quadrature is done on the integrand scaled to about 1
_SCALE_BITS = 4


def _scale(part: mpmath.mpf) -> int:
    """The exponent ``m`` by which a part of the value is scaled, ``2**-m``
    times the part being of about 1 (0 for a part near 1 or zero)."""
    m = _fastlog(part)
    return 0 if m == _MINUS_INF or abs(m) <= _SCALE_BITS else m


def _part_quadrature(h: Callable[[mpmath.mpf], mpmath.mpc], nodes: list[mpmath.mpf], imaginary: bool,
                     guess: mpmath.mpf) -> Optional[tuple[mpmath.mpf, mpmath.mpf]]:
    """The quadrature of the real (imaginary) part of ``h`` with its
    absolute error estimate, the integrand scaled by a power of two to a
    value of about 1, ``guess`` the size expected (mpmath stops at an
    absolute error ``2**-prec`` and caps its estimate at 1: a value of
    ``10**-30`` was right to five digits, one of ``10**64`` estimated
    its error to 1 whatever it was, sympy/sympy#32168 EB1). The scale is
    corrected, at most twice, when the value is not of the size guessed."""
    m = _scale(guess)
    for _ in range(3):
        k = m

        def scaled(t: mpmath.mpf) -> mpmath.mpf:
            value = h(t)
            return mpmath.ldexp(mpmath.im(value) if imaginary else mpmath.re(value), -k)
        found = _quadrature(scaled, nodes)
        if found is None:
            return None
        part, error = mpmath.ldexp(mpmath.re(found[0]), k), mpmath.ldexp(found[1], k)
        m = _scale(part)
        if m == k:
            break
    return part, error


# PORTED FROM SYMPY: sympy/core/evalf.py:do_integral
def do_integral(f: Expr, x: Symbol, lower: Expr, upper: Expr, prec: int) -> Optional[Quadrature]:
    """The quadrature of ``f`` over ``(lower, upper)`` at ``prec`` bits with
    its estimated accuracy (SymPy's ``re_acc``/``im_acc``, the smaller);
    ``None`` when the integrand or the ends are not evaluable.

    The accuracy of a part is relative to the part (its bits right), as
    in SymPy's ``evalf``; that of a part below ``2**-prec`` times the
    modulus of the value relative to ``2**-prec`` times the modulus (the
    rounding error of a part which is exactly zero). SymPy subtracts the
    absolute error of mpmath without the size of the value: a value of
    ``10**-30`` claimed all of its bits with five right, a value of
    ``50!`` none (sympy/sympy#32168 EB1). Each part is integrated on its
    own, scaled to a size of about 1 (:func:`_part_quadrature`), its size
    estimated by a first quadrature of low degree; the values of the
    integrand are computed once."""
    if lower == upper:
        return mpmath.mpc(0), prec
    with working_precision(prec + 5):
        lo, hi = _bound(lower, prec + 15), _bound(upper, prec + 15)
        if lo is None or hi is None:
            return None
        g = _integrand(f, x)
        if g is None:
            return None
        largest = [_MINUS_INF, _MINUS_INF]
        known: dict[mpmath.mpf, mpmath.mpc] = {}

        def h(t: mpmath.mpf) -> mpmath.mpc:
            cached = known.get(t)
            if cached is not None:
                return cached
            value = g(mpmath.mpc(t))
            largest[0] = max(largest[0], _fastlog(mpmath.re(value)))
            largest[1] = max(largest[1], _fastlog(mpmath.im(value)))
            known[t] = value
            return value
        nodes = _subdivision(lo, hi)
        kinks = [k for k in _kinks(f, x, prec + 15, lo, hi) if min(lo, hi) < k < max(lo, hi) and k not in nodes]
        if kinks:
            nodes = sorted(nodes + kinks, reverse=bool(hi < lo))
        coarse = _quadrature(h, nodes, _COARSE_DEGREE)
        if coarse is None and len(nodes) <= 64:
            # a removable singularity at the centre of a piece, where the
            # tanh-sinh rule evaluates the integrand (sin(x)/x at 0 over
            # (-1, 1), sympy/sympy#4706): the pieces halved, the point an
            # end of two, where the rule does not evaluate
            halved = [nodes[0]]
            for left, right in zip(nodes, nodes[1:]):
                if mpmath.isfinite(left) and mpmath.isfinite(right):
                    halved.append((left + right) / 2)
                halved.append(right)
            if len(halved) > len(nodes):
                largest[0], largest[1] = _MINUS_INF, _MINUS_INF
                known.clear()
                nodes = halved
                coarse = _quadrature(h, nodes, _COARSE_DEGREE)
        if coarse is None:
            return None
        # the real part (zero at every point when its largest value is
        # still -oo: exact), then the imaginary part, present if a point
        # of either quadrature has one
        parts: list[Optional[tuple[mpmath.mpf, mpmath.mpf]]] = [None, None]
        for k in (0, 1):
            if k == 1 and largest[1] == _MINUS_INF:
                break
            found = _part_quadrature(h, nodes, k == 1, mpmath.im(coarse[0]) if k else mpmath.re(coarse[0]))
            if found is None:
                return None
            parts[k] = found
        re_part, im_part = parts
        value = mpmath.mpc(re_part[0] if re_part is not None else 0, im_part[0] if im_part is not None else 0)
        size = _fastlog(abs(value))
    accuracies: list[int] = []
    for found, big in ((re_part, largest[0]), (im_part, largest[1])):
        if found is None or big == _MINUS_INF:
            continue  # the part is zero all along: exact
        part, error = found
        if part == 0:
            accuracies.append(-1)
            continue
        # (the rounding error of the values of the integrand, of their
        # largest size, and the error of the quadrature, both absolute,
        # against the size of the part, or 2**-prec times the modulus)
        reference = max(_fastlog(part), size - prec)
        accuracies.append(int(reference - max(big - prec, _fastlog(error))))
    return value, min(accuracies) if accuracies else prec


# PORTED FROM SYMPY: sympy/core/evalf.py:evalf_integral
def evalf_integral(f: Expr, x: Symbol, lower: Expr, upper: Expr, prec: int,
                   confirm: bool = True) -> Optional[mpmath.mpc]:
    """The value of ``Integral(f, (x, lower, upper))`` at ``prec`` bits,
    the working precision raised until the estimated accuracy reaches
    ``prec`` and the value is confirmed at a higher precision (unless
    ``confirm`` is false: an integral inside the integrand of another,
    confirmed with the outer one, whose confirmation computes it again
    at the higher precision); ``None`` when not evaluable or not accurate
    (SymPy returns such a value with the digits it trusts; a value of the
    core has no accuracy, so a value not accurate is none: the quadrature
    of ``sin(x)/x`` over ``(0, oo)`` is not decided by tanh-sinh).

    Examples
    ========

    >>> from sympy_extras.core import Symbol, Integer, oo
    >>> from sympy_extras.functions import exp, sin
    >>> x = Symbol('x')
    >>> print(evalf_integral(exp(-x**2), x, Integer(0), oo, 53).real)
    0.886226925452758
    >>> print(evalf_integral(sin(x)/x, x, Integer(1), Integer(2), 53).real)
    0.659329906435512
    >>> evalf_integral(sin(x)/x, x, Integer(0), oo, 53) is None
    True
    """
    workprec = prec
    maxprec = max(2 * prec + 40, 333)
    i = 0
    previous: Optional[mpmath.mpc] = None
    while True:
        found = do_integral(f, x, lower, upper, workprec)
        if found is None:
            return None
        result, accuracy = found
        if accuracy >= prec:
            # confirmed by the value at a higher precision (mpmath's error
            # estimate is optimistic for an algebraic decay: x**(-3/2)
            # over (161, oo) at 90 bits estimates 98 bits of accuracy and
            # has 53)
            if not confirm or (previous is not None and _agree(previous, result, prec)):
                return result
            previous = result
            if workprec >= maxprec:
                return None
            workprec = min(workprec + max(prec // 2, 20), maxprec)
            continue
        previous = None
        if workprec >= maxprec:
            return None
        if accuracy == -1:
            # maybe the answer is zero: the precision doubled
            workprec *= 2
        else:
            workprec += max(prec, 2**i)
        workprec = min(workprec, maxprec)
        i += 1


def _agree(a: mpmath.mpc, b: mpmath.mpc, prec: int) -> bool:
    """Whether the real parts and the imaginary parts of ``a`` and ``b``
    agree to ``prec`` bits relative to the part of ``b``, a part below
    ``2**-prec`` times the modulus of ``b`` to ``2**(-2*prec)`` times the
    modulus (the convention of the core's ``evalf``; an absolute floor
    ``2**-prec`` let two values of ``10**-60`` agree on no digit,
    sympy/sympy#32168 EB1)."""
    with working_precision(prec + 20):
        size = mpmath.ldexp(abs(b), -prec)
        for part_of in (mpmath.re, mpmath.im):
            u, v = part_of(a), part_of(b)
            if u == v:
                continue
            if abs(u - v) > mpmath.ldexp(max(abs(v), size), -prec):
                return False
        return True
