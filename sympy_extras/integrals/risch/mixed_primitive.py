r"""Radicals over a tower whose top is an inverse trigonometric or hyperbolic
function: the integrands with ``asin(v)``, ``acos(v)``, ``asinh(v)``,
``acosh(v)`` (``asec``, ``acsc``, ``asech``, ``acsch``) of one Moebius
function ``v`` of ``x``, and radicals whose radicands mix ``x`` with these
functions (``sqrt(x + asin(x))``, ``(acosh(x) + x)**(1/3)``), or square
roots dependent on the one of the conic through a locally constant sign
(``sqrt(x**2 - 1)`` next to ``acosh(x)``, whose derivative has
``sqrt(x - 1)*sqrt(x + 1)``).

**The change of variable.** The functions of one conic
(:mod:`~sympy_extras.integrals.risch.arcs`) are logarithms over the field
`\mathbb{Q}(x, r)` of the square root `r` of the conic, which a rational
parametrisation `x = X(p)`, `r = Q(p)` makes the rational function field
`\mathbb{Q}(p)`: ``asin(v) == 2*atan(p)``, ``asinh(v) == log(p)``,
``acosh(v) == log(p)``, identities of the principal branches (see the
docstring of :mod:`~sympy_extras.integrals.risch.arcs`). The integrand
`f(x)` becomes `g(p) = f(X(p)) X'(p)`, rational in `p`, in the
transcendental generator ``atan(p)`` or ``log(p)`` and in the radicals of
the integrand, whose radicands are now rational functions of `p` and of
the generator: a radical over a transcendental tower, which
:mod:`.radical_tower` decides (the components in the powers of the
radical, a Risch differential equation for each, the residues and units of
the curve over `K[t]`; [Bronstein90]_, [Risch]_). The change of variable
is a decision procedure: `x \leftrightarrow p` is algebraic, so `\int f\,dx
= G(p(x))` is elementary if and only if `\int g\,dp = G(p)` is (elementary
functions are closed under composition with algebraic functions), and a
:class:`~.risch.NonElementaryIntegral` of `g` is one of `f`. A radical
``B**(k/n)`` of the integrand becomes ``B(X(p), ...)**(k/n)``, whose value
at `p = p(x)` is that of the user's radical (the radicand takes the same
value), and the antiderivative is written back by
``arcs._Back``: the rational functions of `p` reduced modulo `r^2 = R(x)`,
the generator through the user's function and the radicals of the answer
through their radicands written back the same way.

**Dependent square roots.** A square root ``sqrt(B)`` with `B = \lambda
R`, `R = r^2` the radicand of the conic and `\lambda` a rational number,
is ``sigma*sqrt(lambda)*r`` with ``sigma = sqrt(B)/(sqrt(lambda)*r)``,
``sigma**2 == 1``: ``sigma`` is locally constant (``1`` for ``x > 1``,
``-1`` for ``x < -1`` with ``sqrt(x**2 - 1)`` and the ``r = sqrt(x -
1)*sqrt(x + 1)`` of ``acosh(x)``), and ``1`` everywhere for `\lambda > 0`
on the circle and the conic of ``asinh`` (``(lambda*R)**(1/2) ==
lambda**(1/2)*R**(1/2)`` for the principal roots), where nothing is
needed. The integrand is `g_0 + \sigma g_1` with `g_0`, `g_1` free of
``sigma``; since ``sigma`` is constant wherever the radicals are analytic,
`\int g_0 + \sigma \int g_1` is an antiderivative. When one component has
no elementary integral and the other has one, `f` has none on every
region where ``sigma`` is constant ([Liouville]_: the integral of `g_0 \pm
g_1` minus the elementary one of the other component would be elementary);
when both have none, `g_0 + g_1` and `g_0 - g_1` (the integrand where
``sigma`` is `1`, respectively `-1`) are integrated again, and the verdict
is given only when neither has an elementary integral.

What is not done (``None``): several conics, arguments which are not
Moebius functions of ``x`` over the rationals, parameters, square roots of
``x`` dependent on the conic's through two different signs (``sqrt(x**2 -
1)`` and ``sqrt(1 - x**2)`` next to ``acosh(x)``), radicals of ``x`` which
the Risch algorithm in ``p`` does not decide (``sqrt(x)*sqrt(x +
asin(x))``: ``sqrt(x)`` makes an elliptic curve in ``p``), and the cases
which :mod:`.radical_tower` refuses.

Behaviour decisions (also in ``docs/conventions.md``): the antiderivative
is written through the user's functions and radicals, the locally constant
``sigma`` through its value ``sqrt(B)/(sqrt(lambda)*r)`` (so
``1/(sqrt(x**2 - 1)*sqrt(acosh(x)))`` integrates to
``2*sqrt(x**2 - 1)*sqrt(acosh(x))/(sqrt(x - 1)*sqrt(x + 1))``, right on
both sides of the cut ``[-1, 1]``, where ``sigma`` is ``1`` and ``-1``).

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import asin, acosh, sqrt
>>> from sympy_extras.integrals.risch.mixed_primitive import integrate_mixed_arcs
>>> x = symbols('x')
>>> integrate_mixed_arcs((1 + 1/sqrt(1 - x**2))/(2*sqrt(x + asin(x))), x)
(sqrt(x + asin(x)), 0)
>>> integrate_mixed_arcs(sqrt(x + asin(x)), x)
(0, Integral(sqrt(x + asin(x)), x))
>>> integrate_mixed_arcs(1/(sqrt(x**2 - 1)*sqrt(acosh(x))), x)
(2*sqrt(x**2 - 1)*sqrt(acosh(x))/(sqrt(x - 1)*sqrt(x + 1)), 0)

References
==========

.. [Bronstein90] M. Bronstein, *Integration of elementary functions*,
   J. Symb. Comp. 9 (1990): the integration of algebraic functions over a
   transcendental tower.
.. [Risch] R. H. Risch, *The solution of the problem of integration in
   finite terms*, Bull. AMS 76 (1970).
.. [Liouville] M. Bronstein, *Symbolic Integration I: Transcendental
   Functions*, 2nd edition, Springer, 2005, section 5.1 (Liouville's
   theorem).
"""
from __future__ import annotations

from typing import Final, Optional

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import Pow, pow, sqrt
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.polys.polyerrors import BasePolynomialError
from .arcs import ARCS, _Back, _Conic, _display, _moebius, _paired, _same, _split_logs, _arc, has_arcs
from .risch import NonElementaryIntegral, risch_integrate_separate, smaller_first
from .tower import RationalFunction, UnsupportedConstant

__all__ = ['integrate_mixed_arcs']

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)
_MINUS_ONE: Final[Expr] = Integer(-1)


class _Refused(Exception):
    """A case the module does not decide."""


def integrate_mixed_arcs(f: Expr, x: Symbol, handle_first: str = 'log', rewrite_complex: Optional[bool] = None,
                         conds: str = 'piecewise') -> Optional[tuple[Expr, Expr]]:
    r"""The integral of ``f``, with the inverse trigonometric or hyperbolic
    functions of one conic of a Moebius function of ``x`` and radicals
    whose radicands mix ``x`` with them or square roots dependent on the
    conic's, as :func:`~.risch.risch_integrate_separate` returns it:
    ``(ans, i)``, ``ans`` elementary and ``i`` a proved
    :class:`~.risch.NonElementaryIntegral` or ``0``; ``None`` when ``f`` is
    not of this kind or the integral is not decided (see the module
    docstring).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import asinh, sqrt
    >>> from sympy_extras.integrals.risch.mixed_primitive import integrate_mixed_arcs
    >>> x = symbols('x')
    >>> integrate_mixed_arcs(sqrt(x + asinh(x))*(1 + 1/sqrt(x**2 + 1)), x)
    (2*x*sqrt(x + asinh(x))/3 + 2*sqrt(x + asinh(x))*asinh(x)/3, 0)
    """
    if not has_arcs(f, x) or f.free_symbols != {x}:
        return None
    try:
        return _integrate(f, x, handle_first, rewrite_complex, conds)
    except (_Refused, NotImplementedError, UnsupportedConstant, BasePolynomialError, ValueError,
            ZeroDivisionError):
        return None


def _integrate(f: Expr, x: Symbol, handle_first: str, rewrite_complex: Optional[bool], conds: str
               ) -> tuple[Expr, Expr]:
    arcs = [_arc(a) for a in smaller_first(as_expr(a) for a in f.atoms(*ARCS) if a.has(x))]
    if len({a.family for a in arcs}) > 1:
        raise _Refused("several conics in %s" % (f,))
    family = arcs[0].family
    v = arcs[0].v
    for other in arcs[1:]:
        if _same(other.v, v):
            continue
        if family != 'acosh' and _same(other.v, mul(_MINUS_ONE, v)):
            other.negate()
            continue
        raise _Refused("the arguments of the functions of %s have different conics" % (f,))
    abcd = _moebius(v, x)
    if abcd is None:
        raise _Refused("the argument %s is not a Moebius function of %s" % (v, x))
    a, b, c, d = abcd
    p = Dummy('p')
    conic = _Conic(family, v, x, p)
    vp = conic.v_of_p
    x_of_p = (d*vp - b) / (a - c*vp)
    dx = x_of_p.diff(p).as_expr()
    reps: dict[Basic, Basic] = {}
    values: dict[Basic, Basic] = {}
    placeholders: list[Dummy] = []
    for arc in arcs:
        h = Dummy('h')
        reps[arc.node] = h
        placeholders.append(h)
        values[h] = add(mul(arc.sign, conic.base_of_p(arc.kind)), arc.shift)
    g = as_expr(f._xreplace_evaluated(reps))
    rh = Dummy('r')
    values[rh] = conic.r_of_p.as_expr()
    if family == 'acosh':
        V = RationalFunction.from_expr(v)
        g = _paired(g, x, V - 1, V + 1, rh)
    sigma = Dummy('sigma')
    sigma_value: Optional[Expr] = None
    sigma_sign = 0
    radicals: dict[Basic, Basic] = {}
    for node in g.atoms(Pow):
        if not (isinstance(node, Pow) and isinstance(node.exp, Rational)) or isinstance(node.exp, Integer):
            continue
        base = node.base
        if base.has(*placeholders) or not base.has(x):
            # a radical over the tower (its radicand mixes x and the
            # functions), or a constant: a radical in p as it is
            continue
        if node.exp.q != 2:
            continue
        lam = _ratio(base, conic.radicand)
        if lam is None:
            # another radical of x: a radical of a rational function of p
            continue
        k = node.exp.p
        if family != 'acosh' and lam.p > 0:
            # (lam*R)**(k/2) == lam**(k/2)*sqrt(R)**k for lam > 0
            radicals[node] = mul(pow(lam, node.exp), pow(rh, Integer(k)))
            continue
        # sqrt(lam*R) == sigma*sqrt(lam)*r, sigma**2 == 1 locally constant,
        # and (lam*R)**(k/2) == sqrt(lam*R)**k
        sign = 1 if lam.p > 0 else -1
        if sigma_sign and sign != sigma_sign:
            raise _Refused("square roots of %s with two signs over the conic" % (conic.radicand.as_expr(),))
        sigma_sign = sign
        if sigma_value is None:
            sigma_value = mul(sqrt(base), pow(mul(sqrt(lam), conic.r_expr), _MINUS_ONE))
        radicals[node] = mul(pow(sigma, Integer(k % 2)), pow(sqrt(lam), Integer(k)), pow(rh, Integer(k)))
    g = as_expr(g._xreplace_evaluated(radicals))
    g = g.subs(x, x_of_p.as_expr())
    g = as_expr(g._xreplace_evaluated(values))
    if g.has(x):
        raise _Refused("the integrand %s is not a function of the conic" % (f,))
    if sigma_value is None:
        parts = (mul(g, dx), _ZERO)
    else:
        split = _sigma_parts(g, sigma)
        if split is None:
            raise _Refused("the integrand %s is not a polynomial in the sign" % (f,))
        parts = (mul(split[0], dx), mul(split[1], dx))
    node, gen_value = _display(arcs, conic, v)
    placeholder = Dummy('A')
    back = _Back(conic, gen_value.subs(node, placeholder), placeholder)

    def to_x(e: Expr) -> Expr:
        found = as_expr(back.to_x(e)._xreplace_evaluated({placeholder: node}))
        if found.has(p):
            raise _Refused("%s could not be written back in %s" % (e, x))
        return found

    answers: list[Expr] = []
    rests: list[Expr] = []
    for i, part in enumerate(parts):
        if part == _ZERO:
            continue
        ans_p, rest_p = risch_integrate_separate(part, p, None, handle_first, rewrite_complex, conds)
        factor = _ONE if i == 0 or sigma_value is None else sigma_value
        answers.append(_distributed(factor, to_x(ans_p)))
        if isinstance(rest_p, NonElementaryIntegral):
            rests.append(_distributed(factor, to_x(mul(rest_p.function, pow(dx, _MINUS_ONE)))))
    if len(rests) > 1:
        # both components nonelementary: g_0 + sigma*g_1 is decided only if
        # it is nonelementary for both values of sigma
        for s in (_ONE, _MINUS_ONE):
            _, rest = risch_integrate_separate(add(parts[0], mul(s, parts[1])), p, None, handle_first,
                                               rewrite_complex, conds)
            if not isinstance(rest, NonElementaryIntegral):
                raise _Refused("%s may be elementary where the sign is %s" % (f, s))
    ans = add(*answers)
    ans = _split_logs(add(*[as_expr(t) for t in Add.make_args(ans) if t.has(x)]), x)
    if not rests:
        return ans, _ZERO
    if ans == _ZERO:
        return _ZERO, NonElementaryIntegral(f, x)
    return ans, NonElementaryIntegral(add(*rests), x)


def _ratio(B: Expr, target: RationalFunction) -> Optional[Rational]:
    """``B/target`` if it is a nonzero rational number."""
    try:
        q = (RationalFunction.from_expr(B) / target).as_fraction()
    except (UnsupportedConstant, ZeroDivisionError, BasePolynomialError):
        return None
    if q is None or q == 0:
        return None
    return Rational(q.numerator, q.denominator)


def _distributed(factor: Expr, e: Expr) -> Expr:
    """``factor*e`` multiplied into the terms of ``e``."""
    if factor == _ONE:
        return e
    return add(*[mul(factor, as_expr(t)) for t in Add.make_args(e)])


def _sigma_parts(e: Expr, sigma: Dummy) -> Optional[tuple[Expr, Expr]]:
    """``(e0, e1)`` with ``e == e0 + sigma*e1`` and ``sigma**2 == 1``, the
    ``e_i`` free of ``sigma``; ``None`` when ``sigma`` is inside another
    function."""
    if not e.has(sigma):
        return e, _ZERO
    if e == sigma:
        return _ZERO, _ONE
    if isinstance(e, Add):
        e0: list[Expr] = []
        e1: list[Expr] = []
        for t in e.args:
            found = _sigma_parts(as_expr(t), sigma)
            if found is None:
                return None
            e0.append(found[0])
            e1.append(found[1])
        return add(*e0), add(*e1)
    if isinstance(e, Mul):
        acc: tuple[Expr, Expr] = (_ONE, _ZERO)
        for t in e.args:
            found = _sigma_parts(as_expr(t), sigma)
            if found is None:
                return None
            acc = _product(acc, found)
        return acc
    if isinstance(e, Pow) and isinstance(e.exp, Integer):
        base = _sigma_parts(e.base, sigma)
        if base is None:
            return None
        n = e.exp.p
        if n < 0:
            # (b0 + sigma*b1)**(-1) == (b0 - sigma*b1)/(b0**2 - b1**2)
            norm = add(pow(base[0], Integer(2)), mul(_MINUS_ONE, pow(base[1], Integer(2))))
            if norm == _ZERO:
                return None
            inverse = pow(norm, _MINUS_ONE)
            base = (mul(base[0], inverse), mul(_MINUS_ONE, base[1], inverse))
            n = -n
        power: tuple[Expr, Expr] = (_ONE, _ZERO)
        for _ in range(n):
            power = _product(power, base)
        return power
    return None


def _product(u: tuple[Expr, Expr], w: tuple[Expr, Expr]) -> tuple[Expr, Expr]:
    """``(u0 + sigma*u1)*(w0 + sigma*w1)`` with ``sigma**2 == 1``."""
    return (add(mul(u[0], w[0]), mul(u[1], w[1])), add(mul(u[0], w[1]), mul(u[1], w[0])))
