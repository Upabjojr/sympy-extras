"""The limits of bounded oscillations, with the dependence between their
terms.

The limit of ``sin(x)**2 + cos(x)**2`` at infinity by the limits of its
terms is ``AccumBounds(0, 1) + AccumBounds(0, 1) = AccumBounds(0, 2)``:
interval arithmetic forgets that the terms move together, and the limit is
1. Here the trigonometric functions whose arguments tend to infinity are
written in one common phase ``theta``,

    ``sin(a_i(x)) = sin(n_i*theta + d_i(x))``, ``n_i`` integer, ``d_i(x)`` with a finite limit,

and the limit in ``x`` is taken for a fixed ``theta``. When it is uniform in
``theta`` (sums and products of bounded terms, continuous functions on the
closed range of their argument) and the phase is continuous and tends to
infinity, the accumulation points of the expression are the values of the
limit ``g(theta)`` over one period. They are written exactly when ``g`` is

- a constant (``sin(sqrt(x + 1)) - sin(sqrt(x))`` tends to 0);
- a function of one quantity whose range is known (interval arithmetic is
  exact: a continuous image of an interval);
- one harmonic ``A*sin(n*theta) + B*cos(n*theta) + C``: ``C -+ sqrt(A**2 +
  B**2)``;
- a polynomial in ``cos(theta)`` or ``sin(theta)``, by its critical points;
- a rational function of ``sin(theta)`` and ``cos(theta)`` with rational
  coefficients, without poles: its values at the critical points in ``t =
  tan(theta/2)``, when these are rational or quadratic.

The functions return ``None`` for everything else, and the caller keeps the
bounds of the interval arithmetic, which contain the accumulation points.
"""
from __future__ import annotations

from math import gcd
from typing import Optional

import mpmath

from sympy_extras.core._precision import working_precision
from sympy_extras.core.accumbounds import AccumBounds, accum_bounds
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.coreerrors import PoleError
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, Infinity, Integer, NegativeInfinity, Rational, nan, oo, pi, zoo
from sympy_extras.core.power import Pow, pow, sqrt
from sympy_extras.core.symbol import Dummy, Symbol

__all__ = ['oscillation_limit', 'leaves_the_bounds', 'one_sided', 'evaluated_bounds', 'takes_both_signs',
           'sine_integrals_in_waves', 'bounds_are_values', 'bessel_in_waves']

#: the largest multiple of the common phase
_LARGEST_HARMONIC = 12


def _limit(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """The limit of ``e``, ``None`` when it is not found."""
    from sympy_extras.core.limits import Limit, limit
    if not e.has(z):
        return e
    try:
        found = limit(e, z, z0, dir)
    except (NotImplementedError, ValueError, PoleError, TypeError):
        return None
    if found.has(Limit, z) or found.has(nan, zoo):
        return None
    return found


def _oscillating(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[list[Expr]]:
    """The trigonometric functions in ``e`` whose argument tends to an
    infinity (``None`` when the limit of an argument is not known or is
    not a number)."""
    from sympy_extras.core.limits import leaves_the_real_axis
    from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan
    found: list[Expr] = []
    for kind in (Sin, Cos, Tan, Cot, Sec, Csc):
        for node in e.atoms(kind):
            argument = node.args[0]
            if not isinstance(node, Expr) or not isinstance(argument, Expr) or not argument.has(z):
                continue
            at = _limit(argument, z, z0, dir)
            if at is None or at.has(AccumBounds):
                return None
            if isinstance(at, (Infinity, NegativeInfinity)):
                if leaves_the_real_axis(argument, z, z0, dir):
                    # (cos(log(x)) at 0 from the left is cos(log(-x) + I*pi), not within AccumBounds(-1, 1))
                    return None
                found.append(node)
            elif at.is_finite is not True:
                return None
    return sorted(found, key=lambda node: node.sort_key())


def _in_one_phase(e: Expr, nodes: list[Expr], z: Symbol, z0: Expr, dir: str, theta: Symbol) -> Optional[Expr]:
    """``e`` with the functions ``nodes`` written with ``sin(n*theta)`` and
    ``cos(n*theta)``."""
    from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, cos, sin
    arguments = [as_expr(node.args[0]) for node in nodes]
    ratios: list[Rational] = []
    for argument in arguments:
        ratio = _limit((argument/arguments[0]).cancel(), z, z0, dir)
        if not isinstance(ratio, Rational) or ratio.p == 0:
            return None
        ratios.append(ratio)
    common = 1
    for ratio in ratios:
        common = common*ratio.q//gcd(common, ratio.q)
    multiples = [ratio.p*(common//ratio.q) for ratio in ratios]
    divisor = 0
    for n in multiples:
        divisor = gcd(divisor, n)
    multiples = [n//divisor for n in multiples]
    if max(abs(n) for n in multiples) > _LARGEST_HARMONIC:
        return None
    phase = arguments[0]/multiples[0]
    rules: dict[Basic, Basic] = {}
    for node, argument, n in zip(nodes, arguments, multiples):
        shift = (argument - n*phase).expand()
        at = _limit(shift, z, z0, dir)
        if at is None or at.is_finite is not True:
            return None
        s, c = sin(n*theta), cos(n*theta)
        sine, cosine = s*cos(shift) + c*sin(shift), c*cos(shift) - s*sin(shift)
        if isinstance(node, Sin):
            rules[node] = sine
        elif isinstance(node, Cos):
            rules[node] = cosine
        elif isinstance(node, Sec):
            rules[node] = 1/cosine
        elif isinstance(node, Csc):
            rules[node] = 1/sine
        elif isinstance(node, Cot):
            rules[node] = cosine/sine
        else:
            rules[node] = sine/cosine
    return as_expr(e._xreplace_evaluated(rules))


def _enclosure(g: Expr, theta: Symbol) -> Optional[Expr]:
    """Bounds which contain the values of ``g`` (interval arithmetic), a
    number when ``g`` has no ``theta``."""
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    if not g.has(theta):
        return g
    if isinstance(g, (Sin, Cos)):
        return AccumBounds(Integer(-1), Integer(1))
    if g == theta or not g.args:
        return None
    arguments: list[Expr] = []
    for a in g.args:
        inner = _enclosure(a, theta) if isinstance(a, Expr) else None
        if inner is None:
            return None
        arguments.append(inner)
    return _with_numbers(g, arguments)


def _with_numbers(e: Expr, arguments: list[Expr]) -> Optional[Expr]:
    """The operation ``e`` on bounds and real numbers (``AccumBounds(-1, 1)
    + pi/2`` is evaluated here, a sum for the core); ``None`` when no
    bounds or number comes out."""
    value: Expr
    if any(a.has(AccumBounds) for a in arguments if not isinstance(a, AccumBounds)):
        return None
    if isinstance(e, (Add, Mul)):
        value = arguments[0]
        for a in arguments[1:]:
            if isinstance(a, AccumBounds):
                value = a + value if isinstance(e, Add) else a*value
            else:
                value = value + a if isinstance(e, Add) else value*a
    else:
        value = as_expr(e._evaluated(tuple(arguments)))
    if isinstance(value, AccumBounds):
        return value
    if value.has(AccumBounds) or value.has(nan, zoo) or value.is_extended_real is not True:
        return None
    return value


def _bounded(g: Expr, theta: Symbol) -> Optional[tuple[Expr, Expr]]:
    over = _enclosure(g, theta)
    if over is None:
        return None
    low, high = (over.min, over.max) if isinstance(over, AccumBounds) else (over, over)
    if low.is_finite is not True or high.is_finite is not True:
        return None
    return low, high


def _by_waves(e: Expr, z: Symbol, theta: Symbol) -> Optional[list[tuple[Expr, Expr]]]:
    """``e`` expanded as a sum of products (function of ``z``)*(function of
    ``theta``), the terms with the same function of ``theta`` together."""
    collected: dict[Expr, list[Expr]] = {}
    for term in Add.make_args(e.expand()):
        constant, wave = term.as_independent(theta, as_Add=False)
        if wave.has(z):
            return None
        collected.setdefault(wave, []).append(constant)
    return [(add(*constants), wave) for wave, constants in collected.items()]


def _uniform(e: Expr, z: Symbol, z0: Expr, dir: str, theta: Symbol) -> Optional[Expr]:
    """The limit of ``e`` in ``z`` for every ``theta`` when it is bounded
    and proved to be uniform in ``theta``; ``None`` otherwise."""
    from sympy_extras.functions.elementary.complexes import Abs
    from sympy_extras.functions.elementary.exponential import Exp, Log
    from sympy_extras.functions.elementary.hyperbolic import Asinh, Cosh, Sinh, Tanh
    from sympy_extras.functions.elementary.miscellaneous import Max, Min
    from sympy_extras.functions.elementary.trigonometric import Acos, Asin, Atan, Cos, Sin
    from sympy_extras.functions.special.error_functions import Erf, Erfc
    if not e.has(z):
        return e if _bounded(e, theta) is not None else None
    if not e.has(theta):
        # (a part which oscillates in another phase, the bound of its values no limit: x*(Si(x) - pi/2) + cos(x)
        # at oo had AccumBounds(-1, 1) + cos(theta), whose range AccumBounds(-2, 2) was its limit, which is 0)
        at = _limit(e, z, z0, dir)
        return at if at is not None and at.is_finite is True and at.is_real is True and not at.has(AccumBounds) \
            else None
    if isinstance(e, (Add, Mul)):
        parts = [_uniform(a, z, z0, dir, theta) if isinstance(a, Expr) else None for a in e.args]
        known = [p for p in parts if p is not None]
        if len(known) == len(parts):
            return add(*known) if isinstance(e, Add) else mul(*known)
        waves = _by_waves(e, z, theta)
        if waves is None:
            return None
        total: list[Expr] = []
        for constant, wave in waves:
            at = _limit(constant, z, z0, dir)
            if at is None or at.is_finite is not True or at.is_real is not True or at.has(AccumBounds) \
                    or _bounded(wave, theta) is None:
                return None
            total.append(at*wave)
        return add(*total)
    if isinstance(e, Pow) and not e.exp.has(z) and not e.exp.has(theta) and e.exp.is_real is True:
        base = _uniform(e.base, z, z0, dir, theta)
        over = _bounded(base, theta) if base is not None else None
        if base is None or over is None:
            return None
        low, high = over
        if e.exp.is_integer is True and e.exp.is_positive is True:
            return pow(base, e.exp)
        if low.is_positive is True or (high.is_negative is True and e.exp.is_integer is True):
            return pow(base, e.exp)
        return None
    if isinstance(e, (Exp, Log, Abs, Sinh, Cosh, Tanh, Asinh, Atan, Asin, Acos, Sin, Cos, Erf, Erfc, Max, Min)):
        arguments: list[Expr] = []
        for a in e.args:
            inner = _uniform(a, z, z0, dir, theta) if isinstance(a, Expr) else None
            over = _bounded(inner, theta) if inner is not None else None
            if inner is None or over is None:
                return None
            low, high = over
            if isinstance(e, Log) and low.is_positive is not True:
                return None
            if isinstance(e, (Asin, Acos)) and not ((low + 1).is_positive is True and (1 - high).is_positive is True):
                return None
            arguments.append(inner)
        return as_expr(e._evaluated(tuple(arguments)))
    return None


def _harmonics(g: Expr, theta: Symbol) -> Optional[dict[int, Expr]]:
    """The coefficients ``c_k`` of ``g = Sum(c_k*exp(I*k*theta))`` for a
    polynomial in ``sin(n*theta)`` and ``cos(n*theta)``."""
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    if not g.has(theta):
        return {0: g}
    if isinstance(g, (Sin, Cos)):
        n = as_expr(g.args[0])/theta
        if not isinstance(n, Integer):
            return None
        half = Rational(1, 2)
        return {n.p: half, -n.p: half} if isinstance(g, Cos) else {n.p: -I*half, -n.p: I*half}
    if isinstance(g, Add):
        total: dict[int, Expr] = {}
        for a in g.args:
            part = _harmonics(a, theta) if isinstance(a, Expr) else None
            if part is None:
                return None
            for k, c in part.items():
                total[k] = total.get(k, Integer(0)) + c
        return total
    factors: list[Expr]
    if isinstance(g, Mul):
        factors = [a for a in g.args if isinstance(a, Expr)]
    elif isinstance(g, Pow) and isinstance(g.exp, Integer) and 0 < g.exp.p <= _LARGEST_HARMONIC:
        factors = [g.base]*g.exp.p
    else:
        return None
    product: dict[int, Expr] = {0: Integer(1)}
    for a in factors:
        part = _harmonics(a, theta)
        if part is None:
            return None
        following: dict[int, Expr] = {}
        for k, c in product.items():
            for m, d in part.items():
                following[k + m] = following.get(k + m, Integer(0)) + (c*d).expand()
        product = following
    return product


def _one_harmonic(g: Expr, theta: Symbol) -> Optional[Expr]:
    from sympy_extras.simplify.simplify import simplify
    found = _harmonics(g, theta)
    if found is None:
        return None
    kept: dict[int, Expr] = {}
    for k, c in found.items():
        if k < 0:
            continue
        value = c.expand()
        if value.is_zero is not True and not isinstance(value, Integer):
            value = simplify(value)
        if value.is_zero is True:
            continue
        kept[k] = value
    constant = kept.pop(0, Integer(0))
    if not kept:
        return constant
    if len(kept) > 1:
        return None
    [c] = kept.values()
    # c*exp(I*k*theta) and its conjugate: the amplitude is 2*|c|
    real, imaginary = c.as_real_imag()
    amplitude = 2*sqrt(simplify((real**2 + imaginary**2).expand()))
    if amplitude.is_nonnegative is not True:
        return None
    low, high = simplify(constant - amplitude), simplify(constant + amplitude)
    if low.is_real is not True or high.is_real is not True:
        return None
    return accum_bounds(low, high)


def _polynomial_range(g: Expr, theta: Symbol) -> Optional[Expr]:
    """The range of a polynomial in ``cos(theta)`` alone or in
    ``sin(theta)`` alone with rational coefficients, when its critical
    points in this variable are rational or quadratic."""
    from sympy_extras.core.numbers import I
    found = _harmonics(g, theta)
    if found is None:
        return None
    u = Dummy('u', real=True)
    # the second time in theta = pi/2 - phi: exp(I*k*theta) = I**k*exp(-I*k*phi)
    for turned in (False, True):
        coefficients = {k: (c*I**k if turned else c).expand() for k, c in found.items()}
        if not all(isinstance(c, Rational) and coefficients.get(-k) == c for k, c in coefficients.items()):
            continue
        # Sum(c_k*exp(I*k*theta)) = c_0 + Sum(2*c_k*T_k(u)), u = cos(theta)
        previous: Expr = Integer(1)
        current: Expr = u
        value = coefficients.get(0, Integer(0))
        for k in range(1, max(coefficients) + 1):
            value = value + 2*coefficients.get(k, Integer(0))*current
            previous, current = current, (2*u*current - previous).expand()
        value = value.expand()
        points = _critical_points(value.diff(u), u)
        if points is None:
            return None
        inside = [p for p in points if (1 - p**2).is_positive is True]
        return _between([as_expr(value.subs(u, p)) for p in (Integer(-1), Integer(1), *inside)])
    return None


def _critical_points(derivative: Expr, t: Symbol) -> Optional[list[Expr]]:
    """The real roots of a polynomial, ``None`` when one has no square
    root form."""
    from sympy_extras.polys.complexrootof import ComplexRootOf, real_roots
    if not derivative.has(t):
        return []
    roots = real_roots(derivative, t)
    return None if any(r.has(ComplexRootOf) for r in roots) else roots


def _between(values: list[Expr]) -> Optional[Expr]:
    """The bounds from the least to the greatest of real numbers."""
    from sympy_extras._numeric import reliable_value
    from sympy_extras.simplify.radsimp import radsimp
    sized: list[tuple[float, Expr]] = []
    for value in values:
        v = radsimp(value).expand()
        size = reliable_value(v, 30)
        if size is None:
            return None
        sized.append((float(size), v))
    least = min(size for size, _ in sized)
    most = max(size for size, _ in sized)
    low = min((v for size, v in sized if abs(size - least) < 1e-12*(1 + abs(least))), key=lambda v: v.sort_key())
    high = min((v for size, v in sized if abs(size - most) < 1e-12*(1 + abs(most))), key=lambda v: v.sort_key())
    return accum_bounds(low, high)


def _half_angle(g: Expr, theta: Symbol, t: Dummy) -> Optional[Expr]:
    """``g``, a rational function of ``sin(n*theta)`` and ``cos(n*theta)``,
    written in ``t = tan(theta/2)``; ``None`` when a sine or cosine is not
    of an integer multiple of ``theta`` or ``theta`` remains."""
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    rules: dict[Basic, Basic] = {}
    for kind in (Sin, Cos):
        for node in g.atoms(kind):
            n = as_expr(node.args[0])/theta
            if not isinstance(n, Integer):
                return None
            # ((1 - t**2 + 2*I*t)/(1 + t**2))**n
            real, imaginary = Integer(1), Integer(0)
            x, y = 1 - t**2, 2*t
            c: Expr = real
            s: Expr = imaginary
            for _ in range(abs(n.p)):
                c, s = (c*x - s*y).expand(), (c*y + s*x).expand()
            if n.p < 0:
                s = -s
            rules[node] = (c if kind is Cos else s)/(1 + t**2)**abs(n.p)
    quotient = as_expr(g._xreplace_evaluated(rules))
    return None if quotient.has(theta) else quotient


def _rational_quotient(quotient: Expr, t: Dummy) -> Optional[tuple[Expr, Expr, Expr]]:
    """The numerator and the denominator, polynomials in ``t`` with rational
    coefficients, of a rational function without real poles, and its value
    at ``t = oo`` (``theta = pi``); ``None`` for another function."""
    from sympy_extras.polys.complexrootof import real_roots
    from sympy_extras.polys.polyerrors import CoercionFailed, PolynomialError
    from sympy_extras.polys.polytools import Poly, cancel
    try:
        top, bottom = cancel(quotient).as_numer_denom()
        numerator, denominator = Poly(top, t), Poly(bottom, t)
        if not all(isinstance(c, Rational) for c in numerator.all_coeffs() + denominator.all_coeffs()):
            return None
        if denominator.degree() > 0 and real_roots(bottom, t):
            return None   # (a pole)
    except (PolynomialError, CoercionFailed):  # (coefficients atan(3))
        return None
    difference = numerator.degree() - denominator.degree()
    if difference > 0:
        return None
    return top, bottom, as_expr(numerator.LC()/denominator.LC()) if difference == 0 else Integer(0)


def _rational_range(g: Expr, theta: Symbol) -> Optional[Expr]:
    """The range of a rational function of ``sin(n*theta)`` and
    ``cos(n*theta)`` by its critical points in ``t = tan(theta/2)``: their
    values in radicals, or, where the critical points are not, the roots
    of the resultant ``res_t(p - v*q, f)`` of the numerator ``p``, the
    denominator ``q`` and the irreducible factor ``f`` of the derivative
    which vanishes at the extreme (:func:`_algebraic_extremes`)."""
    from sympy_extras.polys.polyerrors import CoercionFailed, PolynomialError
    t = Dummy('t', real=True)
    quotient = _half_angle(g, theta, t)
    found = None if quotient is None else _rational_quotient(quotient, t)
    if found is None:
        return None
    top, bottom, at_infinity = found
    derivative = (top.diff(t)*bottom - top*bottom.diff(t)).expand()
    if derivative == 0:
        return top/bottom
    try:
        points = _critical_points(derivative, t)
    except (PolynomialError, CoercionFailed):
        return None
    if points is None:
        return _algebraic_extremes([(top, bottom)], [derivative], at_infinity, t, False)
    values = [as_expr((top/bottom).subs(t, p)) for p in points]
    # the value at theta = pi, t = oo
    values.append(at_infinity)
    return _between(values)


#: the bits of the numerical values by which the extreme values are told apart
_EXTREME_PREC = 320


def _number(e: Expr) -> Optional[mpmath.mpf]:
    """The real number ``e`` at :data:`_EXTREME_PREC` bits, ``None`` when it
    is not evaluated or not real."""
    from sympy_extras.core.evalf import numeric_value
    value = numeric_value(e, _EXTREME_PREC)
    if value is None:
        return None
    with working_precision(_EXTREME_PREC):
        if abs(mpmath.im(value)) > mpmath.mpf(2)**(-_EXTREME_PREC//2)*(1 + abs(value)):
            return None
        return mpmath.re(value)


def _real_points(polynomials: list[Expr], t: Dummy) -> Optional[list[tuple[Expr, Expr, mpmath.mpf]]]:
    """The real roots of the polynomials (rational coefficients), each with
    the irreducible factor of which it is a root and its value; ``None`` when
    one is not evaluated."""
    from sympy_extras.polys.complexrootof import real_roots
    from sympy_extras.polys.polytools import factor_list
    found: list[tuple[Expr, Expr, mpmath.mpf]] = []
    seen: set[Expr] = set()
    for polynomial in polynomials:
        _, factors = factor_list(polynomial, t)
        for factor, _ in factors:
            if not factor.has(t) or factor in seen:
                continue
            seen.add(factor)
            for root in real_roots(factor, t):
                value = _number(root)
                if value is None:
                    return None
                found.append((root, factor, value))
    return found


def _value_of(top: Expr, bottom: Expr, t: Dummy, point: mpmath.mpf) -> mpmath.mpf:
    """``top/bottom`` at the number ``point``."""
    from sympy_extras.polys.polytools import Poly
    with working_precision(_EXTREME_PREC):
        p = mpmath.polyval([mpmath.mpf(c.p)/c.q for c in Poly(top, t).all_coeffs() if isinstance(c, Rational)], point)
        q = mpmath.polyval([mpmath.mpf(c.p)/c.q for c in Poly(bottom, t).all_coeffs() if isinstance(c, Rational)],
                           point)
        return p/q


def _exact_value(top: Expr, bottom: Expr, factor: Expr, root: Expr, t: Dummy, near: mpmath.mpf) -> Optional[Expr]:
    """The value of ``top/bottom`` at ``root``, a root of the irreducible
    ``factor``, whose number is ``near``: by substitution when the root is
    written in radicals; else the root of the resultant ``res_t(top -
    v*bottom, factor)`` (a polynomial in ``v`` whose roots are the values of
    the quotient at the roots of ``factor``) which is ``near``, in radicals
    when its factor has them (degree up to 4, real radicals), else as a
    ``CRootOf``."""
    from sympy_extras.polys.complexrootof import ComplexRootOf, real_roots
    from sympy_extras.polys.polyroots import roots
    from sympy_extras.polys.polytools import Poly, factor_list, resultant
    from sympy_extras.core.numbers import I
    from sympy_extras.simplify.radsimp import radsimp
    if not root.has(ComplexRootOf):
        return radsimp(as_expr((top/bottom).subs(t, root))).expand()
    v = Dummy('v', real=True)
    resolvent = resultant(top - v*bottom, factor, t)
    if not resolvent.has(v):
        return None
    _, factors = factor_list(resolvent, v)
    tolerance = mpmath.mpf(2)**(-_EXTREME_PREC//2)
    matches: list[Expr] = []
    for f, _ in factors:
        if not f.has(v):
            continue
        candidates: list[Expr] = []
        if Poly(f, v).degree() <= 4:
            found = roots(Poly(f, v))
            if isinstance(found, dict):
                candidates = [c for c in found if not c.has(I)]
        if not candidates:
            candidates = real_roots(f, v)
        for c in candidates:
            value = _number(c)
            if value is not None and abs(value - near) < tolerance*(1 + abs(near)):
                matches.append(c)
    return matches[0] if len(matches) == 1 else None


def _algebraic_extremes(pieces: list[tuple[Expr, Expr]], polynomials: list[Expr], at_infinity: Expr, t: Dummy,
                        envelope_of_least: bool) -> Optional[Expr]:
    """The bounds of the envelope of the rational functions ``pieces``
    (``top/bottom`` in ``t``, rational coefficients, no real poles; their
    greatest, or with ``envelope_of_least`` their least, at each ``t``),
    whose extremes are at the real roots of ``polynomials`` (critical points
    and crossings) or at ``t = oo``, where its value is ``at_infinity``.
    The candidates are compared by their numbers, and the extremes written
    exactly by :func:`_exact_value`; ``None`` when one is not found."""
    points = _real_points(polynomials, t)
    if points is None:
        return None
    infinity = _number(at_infinity)
    if infinity is None:
        return None
    # (value of the envelope, the active piece, the factor and the root; None for t = oo)
    candidates: list[tuple[mpmath.mpf, Optional[tuple[int, Expr, Expr]]]] = [(infinity, None)]
    for root, factor, point in points:
        values = [_value_of(top, bottom, t, point) for top, bottom in pieces]
        active = min(range(len(values)), key=lambda i: values[i]) if envelope_of_least \
            else max(range(len(values)), key=lambda i: values[i])
        candidates.append((values[active], (active, factor, root)))
    bounds: list[Expr] = []
    for chosen in (min(candidates, key=lambda c: c[0]), max(candidates, key=lambda c: c[0])):
        value, where = chosen
        if where is None:
            bounds.append(at_infinity)
            continue
        # (the candidates of the same value: the exact value from the one whose root is in radicals)
        same = [c for c in candidates if abs(c[0] - value) < mpmath.mpf(2)**(-_EXTREME_PREC//2)*(1 + abs(value))]
        if any(c[1] is None for c in same):
            bounds.append(at_infinity)
            continue
        exact: Optional[Expr] = None
        for _, place in sorted(same, key=lambda c: c[1] is not None and c[1][2].sort_key()):
            if place is None:
                continue
            active, factor, root = place
            top, bottom = pieces[active]
            exact = _exact_value(top, bottom, factor, root, t, value)
            if exact is not None:
                break
        if exact is None:
            return None
        bounds.append(exact)
    return accum_bounds(bounds[0], bounds[1])


def _envelope_range(g: Expr, theta: Symbol) -> Optional[Expr]:
    """The range of ``Max`` or ``Min`` of rational functions of
    ``sin(n*theta)`` and ``cos(n*theta)``: its extremes are at the critical
    points of the functions, at their crossings and at ``theta = pi``
    (``Max(sin(theta), cos(theta))`` has the least value ``-sqrt(2)/2``
    where they cross)."""
    from sympy_extras.functions.elementary.miscellaneous import Max, Min, max_, min_
    from sympy_extras.polys.polyerrors import CoercionFailed, PolynomialError
    if not isinstance(g, (Max, Min)):
        return None
    t = Dummy('t', real=True)
    pieces: list[tuple[Expr, Expr]] = []
    ends: list[Expr] = []
    for a in g.args:
        quotient = _half_angle(as_expr(a), theta, t) if isinstance(a, Expr) else None
        found = None if quotient is None else _rational_quotient(quotient, t)
        if found is None:
            return None
        pieces.append((found[0], found[1]))
        ends.append(found[2])
    try:
        polynomials = [(top.diff(t)*bottom - top*bottom.diff(t)).expand() for top, bottom in pieces]
        for i, (p, q) in enumerate(pieces):
            for r, s in pieces[i + 1:]:
                polynomials.append((p*s - r*q).expand())
        polynomials = [p for p in polynomials if p.has(t)]
        least = isinstance(g, Min)
        at_infinity = min_(*ends) if least else max_(*ends)
        return _algebraic_extremes(pieces, polynomials, at_infinity, t, least)
    except (PolynomialError, CoercionFailed):
        return None


def _apart_from_a_line(g: Expr, theta: Symbol) -> tuple[Expr, Optional[tuple[Expr, Expr]]]:
    """``g`` as ``c + d*h`` with ``c`` and ``d`` free of ``theta`` and ``h``
    free of the imaginary unit: ``c`` and ``(d, h)``; ``(c, None)`` when
    ``h`` has the imaginary unit or is ``g`` itself."""
    shift, rest = g.as_independent(theta, as_Add=True)
    scale, h = rest.as_independent(theta, as_Add=False)
    if h.has(I) or h == g:
        return shift, None
    return shift, (scale, h)


def _range(g: Expr, theta: Symbol) -> Optional[Expr]:
    """The exact range of ``g`` over a period of ``theta``."""
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    if not g.has(theta):
        return g
    if g.has(I):
        # a complex function: the bounds of its values are those of a real function moved and turned in the plane,
        # c + d*h(theta); else there are none (cos(theta) + I*sin(theta) runs over the unit circle, whose range was
        # AccumBounds(-2, 2))
        shift, line = _apart_from_a_line(g, theta)
        if line is None:
            return None
        over = _range(line[1], theta)
        return None if over is None else shift + line[0]*over
    if isinstance(g, (Sin, Cos)) and isinstance(as_expr(g.args[0])/theta, Integer):
        return AccumBounds(Integer(-1), Integer(1))
    moving = [a for a in g.args if a.has(theta)]
    if len(moving) == 1 and isinstance(moving[0], Expr):
        # the range of a function of one quantity is the function over its range
        over = _range(moving[0], theta)
        if over is None:
            return None
        rounded = _rounded_range(g, over)
        if rounded is not None:
            return rounded
        arguments = [over if a is moving[0] else a for a in g.args if isinstance(a, Expr)]
        return _with_numbers(g, arguments) if len(arguments) == len(g.args) else None
    if isinstance(g, (Add, Mul)):
        # a constant which is no rational number apart: cos(2*x) - cos(x) + atan(3) raised CoercionFailed
        constant, rest = g.as_independent(theta, as_Add=isinstance(g, Add))
        if not isinstance(constant, Rational) and constant.is_real is True:
            over = _range(rest, theta)
            return None if over is None else _with_numbers(g, [constant, over])
    found = _envelope_range(g, theta)
    if found is None:
        found = _one_harmonic(g, theta)
    if found is None:
        found = _polynomial_range(g, theta)
    if found is None:
        found = _rational_range(g, theta)
    if found is None:
        found = _range_through_one_wave(g, theta)
    return found


def _range_through_one_wave(g: Expr, theta: Symbol) -> Optional[Expr]:
    """The range of ``g = h(q)`` when ``theta`` occurs only in one wave
    ``q``, ``sin(k*theta)`` or ``cos(k*theta)`` (in several places), and
    ``h`` is a rational function of ``q`` and ``Abs(q)`` with rational
    coefficients: ``q`` runs over ``[-1, 1]``, and the extremes of ``h`` on
    ``[-1, 0]`` and ``[0, 1]``, where ``Abs(q)`` is ``-q`` and ``q``, are at
    the ends and at the critical points (``Abs(sin(theta))**3``, which the
    core writes ``sin(theta)**2*Abs(sin(theta))``, has the range ``[0,
    1]``). ``None`` when ``h`` has no ``Abs`` (the methods in the phase
    cover it) or is not such a function, or has a pole in ``[-1, 1]``."""
    from sympy_extras.functions.elementary.complexes import Abs, abs_
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    from sympy_extras.polys.polytools import Poly
    waves = {node for node in g.atoms(Sin, Cos) if node.has(theta)}
    if len(waves) != 1:
        return None
    q = waves.pop()
    s = Dummy('s', real=True)
    h = as_expr(g.xreplace({q: s}))
    if h.has(theta) or not h.has(Abs) or any(node != abs_(s) for node in h.atoms(Abs)):
        return None
    candidates: list[tuple[mpmath.mpf, Expr]] = []
    for low, high in ((-1, 0), (0, 1)):
        piece = as_expr(h.xreplace({abs_(s): s if low == 0 else -s})).together()
        top, bottom = piece.as_numer_denom()
        if top.is_polynomial(s) is not True or bottom.is_polynomial(s) is not True \
                or not all(isinstance(c, Rational) for p in (top, bottom) for c in Poly(p, s).all_coeffs()):
            return None
        poles = _real_points([bottom], s) if bottom.has(s) else []
        if poles is None or any(low <= at <= high for _, _, at in poles):
            return None
        for end in (low, high):
            at_end = as_expr(piece.subs(s, Integer(end)))
            value = _number(at_end)
            if value is None:
                return None
            candidates.append((value, at_end))
        derivative = (top.diff(s)*bottom - top*bottom.diff(s)).expand()
        if derivative == 0:
            continue
        points = _real_points([derivative], s)
        if points is None:
            return None
        for root, factor, at in points:
            if not low < at < high:
                continue
            near = _value_of(top, bottom, s, at)
            exact = _exact_value(top, bottom, factor, root, s, near)
            if exact is None:
                return None
            candidates.append((near, exact))
    least = min(candidates, key=lambda c: c[0])
    greatest = max(candidates, key=lambda c: c[0])
    return AccumBounds(least[1], greatest[1])


def _dense_at_the_integers(nodes: list[Expr], z: Symbol) -> bool:
    """Whether the arguments of the waves ``nodes`` are dense modulo the
    period at the integers ``z`` (``sequenceclasses.dense_oscillations``:
    ``a*z + b`` with ``a/pi`` irrational, Weyl's polynomials, slowly
    varying arguments); an argument of a rational multiple of ``pi`` takes
    finitely many values, its phase does not cover a period."""
    from sympy_extras.series.sequenceclasses import dense_oscillations
    return all(dense_oscillations(node, z) for node in nodes)


def _rounded_range(g: Expr, over: Expr) -> Optional[Expr]:
    """The values of ``floor``, ``ceiling`` or ``frac`` of a continuous
    function of the phase whose range is ``over``, closed (it takes every
    value between its least and its greatest one in each period): ``floor``
    takes every integer from ``floor(m)`` to ``floor(M)``, ``ceiling`` from
    ``ceiling(m)`` to ``ceiling(M)``, and ``frac`` accumulates on ``[0, 1]``
    when an integer lies in ``(m, M]`` (the values just below it and at
    it), else on ``[m - floor(m), M - floor(m)]``. ``floor(sin(x))`` at
    ``oo`` takes the values -1, 0 and 1 (at ``pi/2 + 2*pi*k``): ``AccumBounds(-1,
    1)``; ``None`` for another function."""
    from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac, ceiling, floor
    if not isinstance(g, (Floor, Ceiling, Frac)) or not isinstance(over, AccumBounds):
        return None
    low, high = over.min, over.max
    if low.is_finite is not True or high.is_finite is not True:
        return None
    if isinstance(g, Floor):
        return accum_bounds(floor(low), floor(high))
    if isinstance(g, Ceiling):
        return accum_bounds(ceiling(low), ceiling(high))
    below, above = floor(low), floor(high)
    if not isinstance(below, Integer) or not isinstance(above, Integer):
        return None
    if above.p > below.p:
        return AccumBounds(Integer(0), Integer(1))
    return accum_bounds(low - below, high - below)


def _vanishing_factor(e: Expr, nodes: list[Expr], z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """The limit of ``c(z)*U`` when ``c`` tends to 0 with one sign and
    ``U`` is an unbounded oscillation without ``z`` outside its waves
    (``tan(x)/x``, ``log(sin(x) + 1)/x``): next to each pole ``U`` goes
    through all the values from a bounded one to the infinity, so that
    the accumulation points are 0 and the half lines on which ``U`` is
    unbounded."""
    from sympy_extras.functions.elementary.complexes import sign
    theta = Dummy('theta', real=True)
    waves: list[Expr] = []
    rest: list[Expr] = []
    for factor in Mul.make_args(e):
        (waves if any(factor.has(node) for node in nodes) else rest).append(factor)
    if not waves or not any(factor.has(z) for factor in rest):
        return None
    written = _in_one_phase(mul(*waves), nodes, z, z0, dir, theta)
    if written is None or written.has(z):
        return None
    side = _limit(sign(mul(*rest)), z, z0, dir)
    if side not in (1, -1) or _limit(mul(*rest), z, z0, dir) != 0:
        return None
    over = _range(written, theta) or _limit(mul(*waves), z, z0, dir)
    if not isinstance(over, AccumBounds):
        return None
    low: Expr = Integer(0) if over.min.is_finite is True else -oo
    high: Expr = Integer(0) if over.max.is_finite is True else oo
    return accum_bounds(low, high) if side == 1 else accum_bounds(-high, -low)


def _growing_factor(e: Expr, nodes: list[Expr], z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """The limit of ``c(z)*U`` when ``c`` tends to an infinity and ``U``
    oscillates in one phase without ``z`` outside its waves, with the exact
    range ``[m, M]``: for each phase where ``U`` is not 0 the product goes
    to an infinity of the sign of ``U``, and next to a zero of ``U`` it
    takes every value between 0 and that infinity, so it accumulates on
    the whole line when ``m < 0 < M``, on ``[0, oo]`` when ``m = 0 < M``
    and tends to ``oo`` when ``m > 0`` (for ``c -> +oo``; the opposites
    for ``c -> -oo``). ``x*log(sin(x) + 1)`` at ``oo``:
    ``AccumBounds(-oo, oo)``; ``x*(sin(x) + 1)``: ``AccumBounds(0, oo)``."""
    theta = Dummy('theta', real=True)
    waves: list[Expr] = []
    rest: list[Expr] = []
    for factor in Mul.make_args(e):
        (waves if any(factor.has(node) for node in nodes) else rest).append(factor)
    if not waves or not any(factor.has(z) for factor in rest):
        return None
    written = _in_one_phase(mul(*waves), nodes, z, z0, dir, theta)
    if written is None or written.has(z):
        return None
    at = _limit(mul(*rest), z, z0, dir)
    if not isinstance(at, (Infinity, NegativeInfinity)):
        return None
    over = _range(written, theta)
    if over is None:
        return None
    flip = isinstance(at, NegativeInfinity)
    if not isinstance(over, AccumBounds):
        if over.is_extended_positive is True:
            return -oo if flip else oo
        if over.is_extended_negative is True:
            return oo if flip else -oo
        return None
    low, high = over.min, over.max
    found: Expr
    if low.is_extended_negative is True and high.is_extended_positive is True:
        return AccumBounds(-oo, oo)
    if low.is_zero is True and high.is_extended_positive is True:
        found = AccumBounds(Integer(0), oo)
    elif high.is_zero is True and low.is_extended_negative is True:
        found = AccumBounds(-oo, Integer(0))
    elif low.is_extended_positive is True:
        found = oo
    elif high.is_extended_negative is True:
        found = -oo
    else:
        return None
    return -found if flip else found


def oscillation_limit(e: Expr, z: Symbol, z0: Expr, dir: str, exact: bool = True) -> Optional[Expr]:
    """The limit of ``e`` as ``z`` tends to ``z0`` when trigonometric
    functions of one phase oscillate in it: the exact bounds of its
    accumulation points, or a number when they are one; ``None`` when they
    are not found. With ``exact=False`` the bounds of interval arithmetic,
    which contain the accumulation points, when the exact ones are not
    found.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, oo
    >>> from sympy_extras.functions import cos, sin
    >>> from sympy_extras.series.oscillation import oscillation_limit
    >>> x = Symbol('x')
    >>> oscillation_limit(sin(x)**2 + cos(x)**2, x, oo, '-')
    1
    >>> oscillation_limit(sin(x) + cos(x), x, oo, '-')
    AccumBounds(-sqrt(2), sqrt(2))
    >>> oscillation_limit(sin(x)/(2 + cos(x)), x, oo, '-')
    AccumBounds(-sqrt(3)/3, sqrt(3)/3)
    """
    nodes = _oscillating(e, z, z0, dir)
    if not nodes or (z.is_integer is True and not _dense_at_the_integers(nodes, z)):
        return None
    theta = Dummy('theta', real=True)
    if isinstance(e, Mul):
        vanishing = _vanishing_factor(e, nodes, z, z0, dir)
        if vanishing is not None:
            return vanishing
        growing = _growing_factor(e, nodes, z, z0, dir)
        if growing is not None:
            return growing
    written = _in_one_phase(e, nodes, z, z0, dir, theta)
    if written is None:
        return None
    g = _uniform(written, z, z0, dir, theta) if written.has(z) else written
    if g is None:
        return None
    found = _range(g, theta)
    if found is None and not exact:
        # the bounds of interval arithmetic are an answer only where they are the values of g: a function of one
        # wave (exp(sin(theta))), or a term which does not move (they cover the values of sin(x) + sin(2*x), [-2, 2],
        # and are not its accumulation points, +-1.76)
        over = _enclosure(g, theta)
        if over is not None and _one_wave(g, theta):
            return over
        return None
    return found


def _one_wave(g: Expr, theta: Symbol) -> bool:
    """Whether ``theta`` occurs in ``g`` in one place."""
    from sympy_extras.core.basic import preorder_traversal
    return sum(1 for node in preorder_traversal(g) if node == theta) == 1


#: the largest number of terms of the auxiliary functions of ``Si`` and ``Ci``
_AUXILIARY_TERMS = 4


def _auxiliary(u: Expr, terms: int) -> tuple[Expr, Expr]:
    """The first ``terms`` terms of the asymptotic expansions of the
    auxiliary functions ``f(u)`` and ``g(u)`` of the sine and cosine
    integrals at infinity (DLMF 6.12.3, 6.12.4)."""
    from sympy_extras.functions.combinatorial.factorials import factorial
    f = add(*[Integer(-1)**k*factorial(Integer(2*k))/u**(2*k + 1) for k in range(terms)])
    g = add(*[Integer(-1)**k*factorial(Integer(2*k + 1))/u**(2*k + 2) for k in range(terms)])
    return f, g


def sine_integrals_in_waves(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """``e`` with the sine and cosine integrals of real arguments which tend
    to infinity (as ``z`` tends to ``oo`` or ``-oo``) written in waves of
    their arguments, ``Si(u) = pi/2 - f(u)*cos(u) - g(u)*sin(u)`` and
    ``Ci(u) = f(u)*sin(u) - g(u)*cos(u)`` (DLMF 6.2.17, 6.2.18), the
    auxiliary functions ``f`` and ``g`` cut after ``N`` terms; ``None``
    when there is none, or when a remainder is not proved to vanish in
    ``e``.

    For ``u > 0`` the remainders of ``f`` and ``g`` are less in absolute
    value than their first omitted terms, ``(2*N)!/u**(2*N + 1)`` and
    ``(2*N + 1)!/u**(2*N + 2)`` (DLMF 6.12(ii)); ``e`` is linear in the
    node, ``A + B*Si(u)``, and the remainder vanishes when ``B/u**(2*N +
    1)`` tends to 0. ``e`` and the rewritten expression then differ by a
    term which tends to 0, and have the same limit, or the same points of
    accumulation: the oscillations of ``Si`` cancel against those of the
    trigonometric functions of the same argument (known bugs, batch 31:
    ``x*(Si(x) - pi/2) + cos(x)`` tends to 0, ``-sin(x)/x``, where the
    bounds of the terms, ``AccumBounds(-1, 1)`` each, cancel nothing).

    >>> from sympy_extras.core import Symbol, oo, pi
    >>> from sympy_extras.functions import Si, cos
    >>> from sympy_extras.series.oscillation import sine_integrals_in_waves
    >>> x = Symbol('x')
    >>> sine_integrals_in_waves(x*(Si(x) - pi/2) + cos(x), x, oo, '-')
    -sin(x)/x
    """
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    from sympy_extras.functions.special.error_functions import CiNode, SiNode
    if not isinstance(z0, (Infinity, NegativeInfinity)):
        return None
    nodes = sorted((node for node in e.atoms(SiNode, CiNode) if node.has(z)), key=lambda node: node.sort_key())
    if not nodes:
        return None
    positive = Dummy('p', positive=True)
    along = positive if isinstance(z0, Infinity) else -positive
    for node in nodes:
        u = as_expr(node.args[0])
        if as_expr(u._xreplace_evaluated({z: along})).is_extended_real is not True:
            return None
        at = _limit(u, z, z0, dir)
        if isinstance(at, NegativeInfinity) and isinstance(node, SiNode):
            sign, u = Integer(-1), -u
        elif isinstance(at, Infinity):
            sign = Integer(1)
        else:
            return None
        s = Dummy('s')
        linear = as_expr(e._xreplace_evaluated({node: s}))
        if linear.is_polynomial(s) is not True:
            return None
        B = linear.diff(s)
        if B.has(s):
            return None
        for terms in range(1, _AUXILIARY_TERMS + 1):
            if _limit(B/u**(2*terms + 1), z, z0, dir) == 0:
                break
        else:
            return None
        f, g = _auxiliary(u, terms)
        waves = pi/2 - f*cos(u) - g*sin(u) if isinstance(node, SiNode) else f*sin(u) - g*cos(u)
        e = as_expr(linear._xreplace_evaluated({s: sign*waves})).expand()
    return e


#: the largest number of terms of the Hankel expansions of the Bessel functions
_HANKEL_TERMS = 8


def _hankel_coefficient(nu: Expr, k: int) -> Expr:
    """``a_k(nu) = (4*nu**2 - 1)*(4*nu**2 - 9)*...*(4*nu**2 - (2*k -
    1)**2)/(k!*8**k)`` (DLMF 10.17.1)."""
    from sympy_extras.functions.combinatorial.factorials import factorial
    product: Expr = Integer(1)
    for j in range(1, k + 1):
        product = product*(4*nu**2 - (2*j - 1)**2)
    return (product/(factorial(Integer(k))*Integer(8)**k)).expand()


def _coefficients_in(polynomial: Expr, s: Symbol) -> Optional[dict[int, Expr]]:
    """The coefficients of the powers of ``s`` in the expanded polynomial
    ``polynomial``; ``None`` when a term is not a coefficient times a
    power of ``s``."""
    found: dict[int, Expr] = {}
    for term in Add.make_args(polynomial):
        coefficient, power = term.as_independent(s, as_Add=False)
        if power == 1:
            k = 0
        elif power == s:
            k = 1
        elif isinstance(power, Pow) and power.base == s and isinstance(power.exp, Integer) and power.exp > 1:
            k = int(power.exp)
        else:
            return None
        found[k] = found.get(k, Integer(0)) + coefficient
    return found


def bessel_in_waves(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """``e`` with the Bessel functions ``J`` and ``Y`` of a real order and
    of a real argument ``u`` which tends to ``oo`` written in waves of the
    phase ``w = u - nu*pi/2 - pi/4`` by Hankel's expansions (DLMF 10.17.3,
    10.17.4),

        ``J(nu, u) = sqrt(2/(pi*u))*(P(u)*cos(w) - Q(u)*sin(w))``,
        ``Y(nu, u) = sqrt(2/(pi*u))*(P(u)*sin(w) + Q(u)*cos(w))``,

    ``P = Sum((-1)**k*a_2k(nu)/u**(2*k))``, ``Q = Sum((-1)**k*a_(2k+1)(nu)/
    u**(2*k + 1))`` cut after ``N`` terms in all; ``None`` when there is no
    such function, or when a remainder is not proved to vanish in ``e``.
    The remainders ``R`` are ``O(u**(-N - 1/2))`` as ``u -> oo`` (an
    asymptotic expansion, for every fixed ``nu``), and the function and
    its waves ``W`` are ``O(u**(-1/2))``; ``e`` is a polynomial in the
    node, ``Sum(c_k*J(nu, u)**k)``, and ``|(W + R)**k - W**k| <= k*|R|*(|W|
    + |R|)**(k - 1)``, so that the rewritten expression differs from ``e``
    by a term which tends to 0 when every ``c_k*u**(-N - k/2)`` does: both
    have the same limit or the same points of accumulation.
    ``sqrt(x)*besselj(0, x)`` at ``oo`` accumulates on ``[-sqrt(2/pi),
    sqrt(2/pi)]``.

    >>> from sympy_extras.core import Rational, Symbol, oo
    >>> from sympy_extras.functions import besselj
    >>> from sympy_extras.series.oscillation import bessel_in_waves
    >>> x = Symbol('x', positive=True)
    >>> bessel_in_waves(x**Rational(1, 2)*besselj(0, x), x, oo, '-')
    sqrt(2)*sin(x + pi/4)/sqrt(pi)
    """
    from sympy_extras.core.numbers import pi
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    from sympy_extras.functions.special.bessel import BesselJ, BesselY
    if not isinstance(z0, (Infinity, NegativeInfinity)):
        return None
    nodes = sorted((node for node in e.atoms(BesselJ, BesselY) if node.has(z)), key=lambda node: node.sort_key())
    if not nodes:
        return None
    positive = Dummy('p', positive=True)
    along = positive if isinstance(z0, Infinity) else -positive
    for node in nodes:
        nu, u = as_expr(node.args[0]), as_expr(node.args[1])
        if nu.has(z) or nu.is_extended_real is not True or \
                as_expr(u._xreplace_evaluated({z: along})).is_extended_real is not True:
            return None
        if not isinstance(_limit(u, z, z0, dir), Infinity):
            return None
        s = Dummy('s')
        polynomial = as_expr(e._xreplace_evaluated({node: s}))
        if polynomial.is_polynomial(s) is not True:
            return None
        coefficients = _coefficients_in(polynomial.expand(), s)
        if coefficients is None:
            return None
        for terms in range(1, _HANKEL_TERMS + 1):
            if all(_limit(c/u**(terms + Rational(k, 2)), z, z0, dir) == 0
                   for k, c in coefficients.items() if k > 0):
                break
        else:
            return None
        P = add(*[Integer(-1)**(k//2)*_hankel_coefficient(nu, k)/u**k for k in range(0, terms, 2)])
        Q = add(*[Integer(-1)**(k//2)*_hankel_coefficient(nu, k)/u**k for k in range(1, terms, 2)])
        w = u - nu*pi/2 - pi/4
        amplitude = sqrt(2/(pi*u))
        waves = amplitude*(P*cos(w) - Q*sin(w)) if isinstance(node, BesselJ) else amplitude*(P*sin(w) + Q*cos(w))
        e = as_expr(polynomial._xreplace_evaluated({s: waves})).expand()
    return e


def takes_both_signs(e: Expr, z: Symbol, z0: Expr, dir: str, bounded: bool = True) -> bool:
    """Whether ``e``, which oscillates in one phase next to ``z0``, takes
    a positive and a negative value in every period, with a limit uniform
    in the phase: the values on which it accumulates contain an interval
    around 0, so that its product with a factor which tends to an
    infinity accumulates on the whole real line. Proved by the values of
    the limit at the points of a period, whose signs are reliable.

    With ``bounded`` false, ``e`` written exactly as a function of the
    phase may have poles (``sin(pi*x)/cos(pi*x)``): its values at the
    points of a period where it is finite take both signs, so that its
    product with a factor which tends to an infinity accumulates at
    ``oo`` and ``-oo`` (the bounds of ``AccumBounds(-oo, oo)`` are values),
    though not always on the whole line (``x/sin(x)``).

    >>> from sympy_extras.core import Integer, Symbol
    >>> from sympy_extras.functions import Abs, sin
    >>> from sympy_extras.series.oscillation import takes_both_signs
    >>> x = Symbol('x', positive=True)
    >>> takes_both_signs(Abs(sin(1/x)) - Abs(sin(1/x + 1)), x, Integer(0), '+')
    True
    >>> takes_both_signs(sin(1/x)**2, x, Integer(0), '+')
    False
    """
    from sympy_extras._numeric import reliable_value
    from sympy_extras.core.numbers import pi
    nodes = _oscillating(e, z, z0, dir)
    if not nodes:
        return False
    theta = Dummy('theta', real=True)
    written = _in_one_phase(e, nodes, z, z0, dir, theta)
    if written is None:
        return False
    g = _uniform(written, z, z0, dir, theta) if written.has(z) else written
    if g is None or g.has(z) or (bounded or written.has(z)) and _bounded(g, theta) is None:
        return False
    signs: set[int] = set()
    for k in range(24):
        value = reliable_value(g, 30, {theta: k*pi/12 + Rational(1, 7)})
        if value is None or value.is_extended_real is not True:
            continue
        if value.is_extended_positive is True:
            signs.add(1)
        elif value.is_extended_negative is True:
            signs.add(-1)
        if len(signs) == 2:
            return True
    return False


def _rounding_nodes(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[list[Expr]]:
    """The ``floor``, ``ceiling``, ``frac`` and ``Mod`` of ``e`` whose
    argument tends to an infinity (``None`` when the limit of one is not
    known)."""
    from sympy_extras.core.mod import Mod
    from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac
    found: list[Expr] = []
    for node in e.atoms(Floor, Ceiling, Frac, Mod):
        argument = node.args[0]
        if not isinstance(node, Expr) or not isinstance(argument, Expr) or not argument.has(z):
            continue
        at = _limit(argument, z, z0, dir)
        if at is None:
            return None
        if at.is_finite is not True:
            found.append(node)
    return found


def _unbounded_waves(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[list[Expr]]:
    """The trigonometric functions in ``e`` whose argument tends to an
    infinity (those of a bounded oscillation, ``sin(sin(x))``, are
    functions of it, not waves of their own); ``None`` when the limit of
    an argument is not known."""
    from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan
    found: list[Expr] = []
    for kind in (Sin, Cos, Tan, Cot, Sec, Csc):
        for node in e.atoms(kind):
            argument = node.args[0]
            if not isinstance(node, Expr) or not isinstance(argument, Expr) or not argument.has(z):
                continue
            at = _limit(argument, z, z0, dir)
            if at is None:
                return None
            if isinstance(at, (Infinity, NegativeInfinity)):
                found.append(node)
            elif not at.has(AccumBounds) and at.is_finite is not True:
                return None
    return found


def bounds_are_values(e: Expr, found: Expr, z: Symbol, z0: Expr, dir: str) -> bool:
    """Whether the bounds ``found`` for the limit of ``e`` by interval
    arithmetic are the least and the greatest of its accumulation points,
    not only bounds of them. So they are when the oscillating functions
    (trigonometric functions whose argument tends to an infinity, and
    ``floor``, ``ceiling``, ``frac`` of such an argument) occur once in
    ``e``: the operations of the bounds are then those on the values of
    one quantity, which covers its range; or twice, two waves ``sin(a*z +
    b)``, ``sin(c*z + d)`` with ``a/c`` irrational, each once, which move
    independently (Kronecker's theorem: the pair of phases is dense on the
    torus); and the whole line when a factor which tends to an infinity
    multiplies an oscillation which takes both signs. With two occurrences
    of one wave, the bounds of the sum or the product are not values
    (``sin(x) + sin(2*x)`` within ``[-2, 2]`` accumulates on ``[-1.76,
    1.76]``); in an integer variable the phases are those of the integers,
    so only a wave of an irrational multiple of ``pi`` (``sin(n)``) is
    dense.

    >>> from sympy_extras.core import Symbol, oo, sqrt
    >>> from sympy_extras.core.accumbounds import AccumBounds
    >>> from sympy_extras.functions import cos, exp, sin
    >>> x = Symbol('x')
    >>> bounds_are_values(exp(sin(x)), AccumBounds(exp(-1), exp(1)), x, oo, '-')
    True
    >>> bounds_are_values(exp(sin(x))*cos(x), AccumBounds(-exp(1), exp(1)), x, oo, '-')
    False
    >>> bounds_are_values(sin(x)*sin(sqrt(2)*x), AccumBounds(-1, 1), x, oo, '-')
    True
    """
    from sympy_extras.core.basic import preorder_traversal
    from sympy_extras.polys.polytools import Poly, degree
    from sympy_extras.polys.polyerrors import PolynomialError
    if isinstance(found, AccumBounds):
        bounds = found
    else:
        inside = [b for b in found.atoms(AccumBounds) if isinstance(b, AccumBounds)]
        if not inside:
            return True
        # c + d*AccumBounds(m, M), a line in the plane (I*sin(x) at oo is I*AccumBounds(-1, 1)), is the set of the
        # values of c + d*h when those of h are the bounds
        h = Dummy('h')
        rule: dict[Basic, Basic] = {inside[0]: h}
        shift, line = _apart_from_a_line(as_expr(found.xreplace(rule)), h)
        if len(inside) != 1 or line is None or line[1] != h:
            return False
        bounds = inside[0]
    waves = _unbounded_waves(e, z, z0, dir)
    rounding = _rounding_nodes(e, z, z0, dir)
    if waves is None or rounding is None:
        return False
    if isinstance(bounds.min, NegativeInfinity) and isinstance(bounds.max, Infinity) and isinstance(e, Mul) \
            and not rounding:
        moving = mul(*[f for f in e.args if isinstance(f, Expr) and any(f.has(node) for node in waves)])
        rest = mul(*[f for f in e.args if isinstance(f, Expr) and not any(f.has(node) for node in waves)])
        at = _limit(rest, z, z0, dir)
        # (only oo and -oo need be values: the oscillating factor may have poles, the reflection
        # -sin(pi*x)*gamma(x + 1)/(cos(pi*x)*gamma(x + 1/2)) of gamma(1/2 - x)/gamma(-x))
        if isinstance(at, (Infinity, NegativeInfinity)) and takes_both_signs(moving, z, z0, dir, bounded=False):
            return True
    nodes = waves + rounding
    counts = [sum(1 for node in preorder_traversal(e) if node == wave) for wave in nodes]
    if any(count != 1 for count in counts) or not 1 <= len(nodes) <= 2:
        return False
    if z.is_integer is True:
        return not rounding and len(waves) == 1 and _dense_at_the_integers(waves, z)
    if len(nodes) == 1:
        return True
    if rounding:
        return False
    slopes: list[Expr] = []
    for wave in waves:
        argument = as_expr(wave.args[0])
        try:
            if degree(argument, z) != 1:
                return False
            slopes.append(as_expr(Poly(argument, z).LC()))
        except PolynomialError:
            return False
    return (slopes[0]/slopes[1]).is_rational is False


def leaves_the_bounds(e: Expr, found: Expr, z: Symbol, z0: Expr, dir: str) -> bool:
    """Whether the value ``found`` for the limit of ``e`` is not proved
    because a pole of an oscillation is reached on the way:

    - ``e`` has a negative power or a logarithm of a quantity which
      accumulates on bounds with 0 at an end and is not proved to stay on
      their side of 0: ``1/(sin(x)**2 - 1/x)`` takes large negative values
      too, and its limit was ``AccumBounds(1, oo)``, the range of ``1/y``
      over ``[0, 1]``;
    - an unbounded oscillation meets a term or a factor which tends to 0 or
      to an infinity: ``exp(-x)*tan(x)`` takes every value next to each
      pole, and its limit was 0."""
    from sympy_extras.functions.elementary.exponential import Exp, Log
    from sympy_extras.functions.elementary.complexes import Abs
    from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh
    from sympy_extras.functions.elementary.trigonometric import Cot, Csc, Sec, Tan
    whole = isinstance(found, AccumBounds) and isinstance(found.min, NegativeInfinity) \
        and isinstance(found.max, Infinity)
    if whole:
        return False
    nodes = _oscillating(e, z, z0, dir)
    if not nodes:
        return False
    theta = Dummy('theta', real=True)
    written = _in_one_phase(e, nodes, z, z0, dir, theta)
    mixed = written is None or written.has(z)
    half = isinstance(found, AccumBounds) and (isinstance(found.min, NegativeInfinity)
                                               or isinstance(found.max, Infinity))
    pending: list[Expr] = [e]
    while pending:
        node = pending.pop()
        if not node.has(z):
            continue
        inner: Optional[Expr] = None
        even = False
        if isinstance(node, (Tan, Cot, Sec, Csc)):
            if mixed and node in nodes:
                return True
            continue
        if isinstance(node, Pow) and not node.exp.has(z):
            pending.append(node.base)
            if node.exp.is_negative is not True:
                continue
            inner, even = node.base, node.exp.is_even is True
        elif isinstance(node, Log) and isinstance(node.args[0], Expr):
            pending.append(node.args[0])
            inner = node.args[0]
        elif isinstance(node, (Add, Mul, Pow, Exp, Abs, Sinh, Cosh)):
            pending.extend(a for a in node.args if isinstance(a, Expr))
        if inner is None or not inner.has(z):
            continue
        at = _limit(inner, z, z0, dir)
        if not isinstance(at, AccumBounds) or at.min.is_extended_positive is True or at.max.is_extended_negative is True:
            continue
        if mixed and not half:
            return True
        for side, end in ((1, at.min), (-1, at.max)):
            if end.is_zero is True and not even and not _stays(side*inner, z, z0, dir):
                return True
    return False


def misses_the_waves(e: Expr, found: Expr, z: Symbol, z0: Expr, dir: str) -> bool:
    """Whether the values of ``e``, an expression in ``z`` only, do not
    approach the number ``found``: next to 1/300 and 1/100000 from the
    point they stay as far from it. The series of ``atan(sin(x))`` in
    Gruntz's algorithm is that of logarithms of complex bounds, which
    cancel: ``sqrt(atan(sin(x)) + 2) - exp(-x)`` tended to ``sqrt(2)``."""
    from sympy_extras.series.branchcuts import number_near
    if e.free_symbols != {z} or not found.is_number or found.is_finite is False or z0.has(z):
        return False
    target = number_near(found, z, found)
    if target is None or not _oscillating(e, z, z0, dir):
        return False
    deviations: list[float] = []
    for far in (300, 100000):
        largest = 0.0
        for j in range(12):
            t = far + Rational(37*j, 7)
            if isinstance(z0, Infinity):
                point: Expr = t
            elif isinstance(z0, NegativeInfinity):
                point = -t
            else:
                point = z0 - 1/t if dir == '-' else z0 + 1/t
            value = number_near(e, z, point)
            if value is None:
                return False
            largest = max(largest, float(abs(value - target)))
        deviations.append(largest)
    return deviations[1] > 1e-9 and deviations[1] > 0.9*deviations[0]


def one_sided(e: Expr, found: AccumBounds, z: Symbol, z0: Expr, dir: str) -> Expr:
    """The bounds ``found`` of the limit of ``e`` when they are ``(0, oo)``
    or ``(-oo, 0)``, the sign of a leading term ``t*AccumBounds(0, b)``, and
    ``e`` is proved to stay on their side of 0; the whole line otherwise:
    ``x**2*(sin(x) + 1) - x`` is negative where ``sin(x)`` is next to -1."""
    if found.min.is_zero is True and isinstance(found.max, Infinity):
        side = e
    elif found.max.is_zero is True and isinstance(found.min, NegativeInfinity):
        side = -e
    else:
        return found
    return found if _stays(side, z, z0, dir) else AccumBounds(-oo, oo)


def _stays(e: Expr, z: Symbol, z0: Expr, dir: str) -> bool:
    """Whether ``e >= 0`` is proved on the way: the terms which do not
    oscillate are nonnegative next to ``z0``, the others have a
    nonnegative sum by interval arithmetic."""
    from sympy_extras.core.exprtools import factor_terms
    factored = factor_terms(e)
    if isinstance(factored, Mul):
        negative = False
        for a in factored.args:
            if not isinstance(a, Expr):
                return False
            if not _stays(a, z, z0, dir):
                if not _stays(-a, z, z0, dir):
                    return False
                negative = not negative
        return not negative
    distance = Dummy('t', positive=True)
    if isinstance(z0, Infinity):
        moved = e.subs(z, 1/distance)
    elif isinstance(z0, NegativeInfinity):
        moved = e.subs(z, -1/distance)
    else:
        moved = e.subs(z, z0 + distance if dir == '+' else z0 - distance)
    if as_expr(moved).is_nonnegative is True:
        return True
    nodes = _oscillating(e, z, z0, dir)
    if not nodes:
        return False
    theta = Dummy('theta', real=True)
    written = _in_one_phase(e, nodes, z, z0, dir, theta)
    if written is None:
        return False
    still: list[Expr] = []
    waves: list[Expr] = []
    for term in Add.make_args(written):
        if not term.has(z):
            waves.append(term)
        elif not term.has(theta):
            still.append(term)
        else:
            return False
    low = _range(add(*waves), theta)
    if low is None:
        return False
    least = low.min if isinstance(low, AccumBounds) else low
    if least.is_nonnegative is not True:
        return False
    if not still:
        return True
    rest = add(*still)
    from sympy_extras.functions.elementary.complexes import Sign, sign
    at = _limit(sign(rest), z, z0, dir) if not isinstance(rest, Sign) else None
    return at == 1


def evaluated_bounds(e: Expr) -> Expr:
    """``e`` with the sums and products of bounds and real numbers
    evaluated (``AccumBounds(-1, 1) + pi/2``, ``exp(log(2)*AccumBounds(-1,
    1))``), as the operators of the bounds do."""
    if isinstance(e, AccumBounds) or not e.has(AccumBounds):
        return e
    arguments = [evaluated_bounds(a) for a in e.args if isinstance(a, Expr)]
    if len(arguments) != len(e.args):
        return e
    value = _with_numbers(e, arguments)
    if value is not None:
        return value
    return as_expr(e._evaluated(tuple(arguments)))
