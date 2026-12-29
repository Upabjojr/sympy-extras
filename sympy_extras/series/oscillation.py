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

from sympy_extras.core.accumbounds import AccumBounds, accum_bounds
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.coreerrors import PoleError
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Infinity, Integer, NegativeInfinity, Rational, nan, oo, pi, zoo
from sympy_extras.core.power import Pow, pow, sqrt
from sympy_extras.core.symbol import Dummy, Symbol

__all__ = ['oscillation_limit', 'leaves_the_bounds', 'one_sided', 'evaluated_bounds', 'takes_both_signs',
           'sine_integrals_in_waves']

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


def _rational_range(g: Expr, theta: Symbol) -> Optional[Expr]:
    """The range of a rational function of ``sin(n*theta)`` and
    ``cos(n*theta)`` by its critical points in ``t = tan(theta/2)``."""
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    from sympy_extras.polys.complexrootof import real_roots
    from sympy_extras.polys.polyerrors import CoercionFailed, PolynomialError
    from sympy_extras.polys.polytools import Poly, cancel
    t = Dummy('t', real=True)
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
    if quotient.has(theta):
        return None
    try:
        top, bottom = cancel(quotient).as_numer_denom()
        numerator, denominator = Poly(top, t), Poly(bottom, t)
        if not all(isinstance(c, Rational) for c in numerator.all_coeffs() + denominator.all_coeffs()):
            return None
        if denominator.degree() > 0 and real_roots(bottom, t):
            return None   # (a pole)
        derivative = (top.diff(t)*bottom - top*bottom.diff(t)).expand()
        if derivative == 0:
            return top/bottom
        points = _critical_points(derivative, t)
    except (PolynomialError, CoercionFailed):  # (coefficients atan(3))
        return None
    if points is None:
        return None
    values = [as_expr((top/bottom).subs(t, p)) for p in points]
    # the value at theta = pi, t = oo
    difference = numerator.degree() - denominator.degree()
    if difference > 0:
        return None
    values.append(as_expr(numerator.LC()/denominator.LC()) if difference == 0 else Integer(0))
    return _between(values)


def _range(g: Expr, theta: Symbol) -> Optional[Expr]:
    """The exact range of ``g`` over a period of ``theta``."""
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    if not g.has(theta):
        return g
    if isinstance(g, (Sin, Cos)) and isinstance(as_expr(g.args[0])/theta, Integer):
        return AccumBounds(Integer(-1), Integer(1))
    moving = [a for a in g.args if a.has(theta)]
    if len(moving) == 1 and isinstance(moving[0], Expr):
        # the range of a function of one quantity is the function over its range
        over = _range(moving[0], theta)
        if over is None:
            return None
        arguments = [over if a is moving[0] else a for a in g.args if isinstance(a, Expr)]
        return _with_numbers(g, arguments) if len(arguments) == len(g.args) else None
    if isinstance(g, (Add, Mul)):
        # a constant which is no rational number apart: cos(2*x) - cos(x) + atan(3) raised CoercionFailed
        constant, rest = g.as_independent(theta, as_Add=isinstance(g, Add))
        if not isinstance(constant, Rational) and constant.is_real is True:
            over = _range(rest, theta)
            return None if over is None else _with_numbers(g, [constant, over])
    found = _one_harmonic(g, theta)
    if found is None:
        found = _polynomial_range(g, theta)
    if found is None:
        found = _rational_range(g, theta)
    return found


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
    if not nodes:
        return None
    theta = Dummy('theta', real=True)
    if isinstance(e, Mul):
        vanishing = _vanishing_factor(e, nodes, z, z0, dir)
        if vanishing is not None:
            return vanishing
    written = _in_one_phase(e, nodes, z, z0, dir, theta)
    if written is None:
        return None
    g = _uniform(written, z, z0, dir, theta) if written.has(z) else written
    if g is None:
        return None
    found = _range(g, theta)
    return _enclosure(g, theta) if found is None and not exact else found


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


def takes_both_signs(e: Expr, z: Symbol, z0: Expr, dir: str) -> bool:
    """Whether ``e``, which oscillates in one phase next to ``z0``, takes
    a positive and a negative value in every period, with a limit uniform
    in the phase: the values on which it accumulates contain an interval
    around 0, so that its product with a factor which tends to an
    infinity accumulates on the whole real line. Proved by the values of
    the limit at the points of a period, whose signs are reliable.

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
    if g is None or g.has(z) or _bounded(g, theta) is None:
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
