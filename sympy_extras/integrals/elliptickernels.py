"""Integrals of the complete elliptic integrals ``K`` and ``E`` as kernels.

Two families of ``Integral(f, (x, a, b))`` with ``elliptic_k(c*x)`` or
``elliptic_e(c*x)`` in the integrand (the functions of the parameter
``m``, ``K(m) = Integral(1/sqrt(1 - m*sin(t)**2), (t, 0, pi/2))``):

- ``p(x)*K(c*x) + q(x)*E(c*x)`` with polynomials ``p`` and ``q``: the
  antiderivative is ``A(x)*K(c*x) + B(x)*E(c*x)`` with polynomials ``A``
  and ``B``, found by undetermined coefficients from the derivatives

  .. math::

      \\frac{dK}{dm} = \\frac{E - (1 - m) K}{2 m (1 - m)}, \\qquad
      \\frac{dE}{dm} = \\frac{E - K}{2 m}

  (:func:`kernel_antiderivative`; Byrd–Friedman 610, 611). At an end
  with ``c*x = 1``, where ``K`` has a logarithmic singularity, ``A``
  vanishes and the value is ``B`` (``E(1) = 1``);

- ``x**(alpha - 1)*(1 - x)**(beta - 1)`` times ``K(x)`` or ``E(x)`` over
  ``(0, 1)``: with ``K(x) = pi/2*hyper((1/2, 1/2), (1,), x)`` and
  ``E(x) = pi/2*hyper((-1/2, 1/2), (1,), x)`` integrated term by term
  against the beta density (Gradshteyn–Ryzhik 7.512.5),

  .. math::

      \\int_0^1 x^{\\alpha-1} (1-x)^{\\beta-1}\\, {}_2F_1(a, b; c; x)\\,dx
      = B(\\alpha, \\beta)\\, {}_3F_2(a, b, \\alpha; c, \\alpha+\\beta; 1),

  kept when the series at one has a closed form which agrees with the
  quadrature (:func:`beta_weight_integral`).

The module is native: SymPy is not imported.

Examples
========

>>> from sympy_extras.core import symbols, Integer
>>> from sympy_extras.functions import elliptic_k, elliptic_e
>>> from sympy_extras.integrals.elliptickernels import kernel_antiderivative, kernel_integral
>>> x = symbols('x')
>>> kernel_antiderivative(elliptic_k(x), x)
(2*x - 2)*elliptic_k(x) + 2*elliptic_e(x)
>>> kernel_integral(x*elliptic_k(x), x, Integer(0), Integer(1))
10/9

References
==========

.. [BF] P. F. Byrd, M. D. Friedman, *Handbook of Elliptic Integrals for
   Engineers and Scientists*, 2nd ed., Springer, 1971, 610-611 (the
   integrals with respect to the modulus), 710 (the derivatives).
.. [GR] I. S. Gradshteyn, I. M. Ryzhik, *Table of Integrals, Series, and
   Products*, 7th ed., 7.512.5, 6.141-6.148.
"""
from __future__ import annotations

from typing import Optional

import mpmath

from sympy_extras.core._precision import working_digits

from sympy_extras.core.add import Add
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff, expand
from sympy_extras.core.logic import Boolean, true
from sympy_extras.core.mul import Mul
from sympy_extras.core.numbers import Integer, Rational, nan, oo, pi, zoo
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import eq
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import ExpPolar
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.special.beta_functions import beta
from sympy_extras.functions.special.elliptic_integrals import EllipticE, EllipticK, elliptic_e, elliptic_k
from sympy_extras.functions.special.hyper import Hyper, MeijerG, hyper
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, cancel
from sympy_extras.simplify.hyperexpand import hyperexpand
from sympy_extras.solvers.linsolve import solve_linear_unique

__all__ = ['kernel_antiderivative', 'kernel_integral', 'beta_weight_integral']

#: the degree of the polynomial factors beyond which the ansatz is not tried
_MAX_DEGREE: int = 12

_HALF: Rational = Rational(1, 2)


def _split(f: Expr, x: Symbol) -> Optional[tuple[Expr, Expr, Expr]]:
    """``(p, q, c)`` for ``f = p(x)*K(c*x) + q(x)*E(c*x)`` with ``p`` and
    ``q`` free of the two functions and ``c`` free of ``x``."""
    p: Expr = S.Zero
    q: Expr = S.Zero
    scale: Optional[Expr] = None
    for term in Add.make_args(expand(f)):
        kernels = [factor for factor in Mul.make_args(term) if isinstance(factor, (EllipticK, EllipticE))]
        if len(kernels) != 1:
            return None
        node = kernels[0]
        argument = node.args[0]
        if not isinstance(argument, Expr):
            return None
        c = cancel(argument / x)
        if c.has(x) or c == 0 or (scale is not None and c != scale):
            return None
        scale = c
        coefficient = term / node
        if coefficient.has(EllipticK, EllipticE):
            return None
        if isinstance(node, EllipticK):
            p = p + coefficient
        else:
            q = q + coefficient
    if scale is None:
        return None
    return p, q, scale


def _degree(e: Expr, x: Symbol) -> Optional[int]:
    if e == 0:
        return 0
    if not e.is_polynomial(x):
        return None
    try:
        return int(Poly(e, x).degree())
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
        return None


def _ansatz(p: Expr, q: Expr, c: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """Polynomials ``A`` and ``B`` in ``x`` with ``d/dx (A*K(c*x) +
    B*E(c*x)) = p*K(c*x) + q*E(c*x)``, by undetermined coefficients: the
    coefficients of ``K`` and of ``E`` in ``2*x*(1 - c*x)`` times the
    difference of the two sides vanish identically."""
    dp, dq = _degree(p, x), _degree(q, x)
    if dp is None or dq is None or max(dp, dq) > _MAX_DEGREE:
        return None
    n = max(dp, dq) + 1
    unknown_a = [Dummy('a%d' % i) for i in range(n + 1)]
    unknown_b = [Dummy('b%d' % i) for i in range(n + 1)]
    A: Expr = Add(*[u * x**i for i, u in enumerate(unknown_a)])
    B: Expr = Add(*[u * x**i for i, u in enumerate(unknown_b)])
    w = 2 * x * (1 - c * x)
    first = expand(w * diff(A, x) - (1 - c * x) * A - (1 - c * x) * B - w * p)
    second = expand(w * diff(B, x) + A + (1 - c * x) * B - w * q)
    equations: list[Expr] = []
    for e in (first, second):
        try:
            equations.extend(coefficient for coefficient in Poly(e, x).all_coeffs() if coefficient != 0)
        except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
            return None
    solution = solve_linear_unique(equations, unknown_a + unknown_b)
    if solution is None:
        return None
    rule: dict[Expr, Expr] = {}
    for u, value in zip(unknown_a + unknown_b, solution):
        rule[u] = value
    return A.subs(rule), B.subs(rule)


def kernel_antiderivative(f: Expr, x: Symbol) -> Optional[Expr]:
    """An antiderivative of ``f = p(x)*K(c*x) + q(x)*E(c*x)`` for
    polynomials ``p`` and ``q`` and ``c`` free of ``x``, of the form
    ``A(x)*K(c*x) + B(x)*E(c*x)``; ``None`` for another shape.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import elliptic_k, elliptic_e
    >>> from sympy_extras.integrals.elliptickernels import kernel_antiderivative
    >>> x, a = symbols('x a')
    >>> kernel_antiderivative(elliptic_e(x), x)
    (2*x/3 - 2/3)*elliptic_k(x) + (2*x/3 + 2/3)*elliptic_e(x)
    >>> kernel_antiderivative(elliptic_k(a*x), x)
    (2*x - 2/a)*elliptic_k(a*x) + 2*elliptic_e(a*x)/a
    >>> kernel_antiderivative(elliptic_k(x)/x, x) is None
    True
    """
    parts = _split(f, x)
    if parts is None:
        return None
    p, q, c = parts
    found = _ansatz(p, q, c, x)
    if found is None:
        return None
    A, B = found
    return A * elliptic_k(c * x) + B * elliptic_e(c * x)


def _at(A: Expr, B: Expr, c: Expr, x: Symbol, point: Expr) -> Optional[Expr]:
    """``A*K(c*x) + B*E(c*x)`` at the point: where ``c*x = 1`` the
    function ``K`` has a logarithmic singularity which the zero of ``A``
    removes, and the value is ``B`` (``E(1) = 1``)."""
    m = cancel(c * point)
    if m == 1:
        if cancel(A.subs(x, point)) != 0:
            return None
        return B.subs(x, point)
    value = A.subs(x, point) * elliptic_k(m) + B.subs(x, point) * elliptic_e(m)
    return None if value.has(nan, zoo, oo, -oo) else value


def kernel_integral(f: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[Expr]:
    """``Integral(f, (x, a, b))`` over a finite range for ``f = p(x)*K(c*x)
    + q(x)*E(c*x)`` with polynomials ``p`` and ``q``, from
    :func:`kernel_antiderivative`, which is continuous on the line (at
    ``c*x = 1`` too, where ``(1 - m)*K(m)`` tends to zero: beyond it the
    functions are those of the principal branch, as in the integrand);
    ``None`` for another shape.

    >>> from sympy_extras.core import symbols, Integer
    >>> from sympy_extras.functions import elliptic_k, elliptic_e
    >>> from sympy_extras.integrals.elliptickernels import kernel_integral
    >>> x, a = symbols('x a')
    >>> kernel_integral(elliptic_e(x), x, Integer(0), Integer(1))
    4/3
    >>> kernel_integral(elliptic_k(a*x), x, Integer(0), Integer(1))
    Piecewise((2, Eq(a, 1)), ((2 - 2/a)*elliptic_k(a) + 2*elliptic_e(a)/a, True))

    With a symbol for ``c`` the values of it which put the singularity
    of ``K`` at an end of the range are cases of their own, the value
    computed there.
    """
    if a in (oo, -oo) or b in (oo, -oo) or a.has(x) or b.has(x):
        return None
    parts = _split(f, x)
    if parts is None:
        return None
    p, q, c = parts
    found = _ansatz(p, q, c, x)
    if found is None:
        return None
    A, B = found
    upper, lower = _at(A, B, c, x, b), _at(A, B, c, x, a)
    if upper is None or lower is None:
        return None
    generic = upper - lower
    if not isinstance(c, Symbol) or not generic.has(EllipticK):
        return generic
    cases: list[tuple[Expr, Boolean]] = []
    for end in (b, a):
        if end == 0 or end.free_symbols:
            continue
        # c*end = 1: the logarithmic singularity of K at this end
        special = 1 / end
        try:
            A_, B_ = A.subs(c, special), B.subs(c, special)
        except (ZeroDivisionError, ValueError, TypeError):
            return None
        upper_, lower_ = _at(A_, B_, special, x, b), _at(A_, B_, special, x, a)
        if upper_ is None or lower_ is None:
            return None
        cases.append((upper_ - lower_, eq(c, special)))
    if not cases:
        return generic
    return Piecewise(*cases, (generic, true))


def _exponent(factor: Expr, base: Expr) -> Optional[Expr]:
    if factor == base:
        return S.One
    if isinstance(factor, Pow) and factor.base == base and isinstance(factor.exp, Rational):
        return factor.exp
    return None


def beta_weight_integral(f: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[Expr]:
    """``Integral(x**(alpha - 1)*(1 - x)**(beta - 1)*K(x), (x, 0, 1))``
    (or with ``E(x)``) for rational ``alpha > 0`` and ``beta > 0``, by the
    hypergeometric series of the kernel integrated against the beta
    density; ``None`` for another shape, or when the series at one has
    no closed form which agrees with the quadrature of the integral.

    >>> from sympy_extras.core import symbols, Integer, sqrt
    >>> from sympy_extras.functions import elliptic_k, elliptic_e
    >>> from sympy_extras.integrals.elliptickernels import beta_weight_integral
    >>> x = symbols('x')
    >>> beta_weight_integral(elliptic_e(x)/sqrt(1 - x), x, Integer(0), Integer(1))
    pi**2/4
    >>> beta_weight_integral(elliptic_k(x)/sqrt(x), x, Integer(0), Integer(1))
    4*Catalan
    >>> beta_weight_integral(elliptic_e(x)/sqrt(1 - x), x, Integer(0), Integer(1)/2) is None
    True
    """
    if a != 0 or b != 1:
        return None
    constant, rest = f.as_independent(x, as_Add=False)
    kernel: Optional[Expr] = None
    alpha: Expr = S.One
    beta_: Expr = S.One
    for factor in Mul.make_args(rest):
        if isinstance(factor, (EllipticK, EllipticE)):
            if kernel is not None or factor.args[0] != x:
                return None
            kernel = factor
            continue
        e = _exponent(factor, x)
        if e is not None:
            alpha = alpha + e
            continue
        e = _exponent(factor, 1 - x)
        if e is None:
            return None
        beta_ = beta_ + e
    if kernel is None or not isinstance(alpha, Rational) or not isinstance(beta_, Rational) \
            or alpha.p <= 0 or beta_.p <= 0:
        return None
    first = _HALF if isinstance(kernel, EllipticK) else -_HALF
    series = hyperexpand(hyper((first, _HALF, alpha), (Integer(1), alpha + beta_), Integer(1)))
    if series.has(Hyper, MeijerG, ExpPolar, nan, zoo, oo, -oo) or series.free_symbols:
        return None
    value = constant * pi / 2 * beta(alpha, beta_) * series
    # the closed form of a series at one is checked: the expansion of a
    # hypergeometric function at its singular point is not always right
    # (hyper((1/2, 1/2, 3), (1, 4), 1) comes out with a division by zero)
    with working_digits(30):
        number = numeric_value(value / constant, mpmath.mp.prec)
        if number is None:
            return None
        elliptic = mpmath.ellipk if isinstance(kernel, EllipticK) else mpmath.ellipe
        p, q = mpmath.mpf(alpha.p) / alpha.q - 1, mpmath.mpf(beta_.p) / beta_.q - 1
        expected = mpmath.quad(lambda u: u**p * (1 - u)**q * elliptic(u), [0, mpmath.mpf(1) / 2, 1])
        if abs(number - expected) > mpmath.mpf(10)**(-12) * (1 + abs(expected)):
            return None
    return value
