"""Proofs that special functions solve a differential equation, by the
differential equations of the functions themselves.

A solution such as ``C1*hyper((1/3,), (1/2,), x) + C2*sqrt(x)*hyper((5/6,),
(3/2,), x)`` of ``x*y'' + (1/2 - x)*y' - y/3 = 0`` is not proved by
substituting it and simplifying: the derivatives of ``hyper`` are
hypergeometric functions of shifted parameters, and the residual is zero
only by the contiguous relations between them. Here every special function
``F(g(x))`` of the solution which satisfies a second order linear equation
``F'' = alpha(t) F' + beta(t) F`` (the Gauss, Kummer and confluent limit
hypergeometric functions, Bessel, Airy, Whittaker and parabolic cylinder
functions, the Legendre, associated Legendre, Gegenbauer, Jacobi,
Chebyshev, Hermite and Laguerre functions of any degree, the complete
elliptic integrals) is replaced by a symbol ``U``, its derivative by a
symbol ``V``, and the derivatives of the solution are taken with ``U' =
g' V``, ``V' = g' (alpha(g) V + beta(g) U)``: the residual is then linear in
the ``U`` and ``V``, with elementary coefficients, and it is proved zero
when each coefficient is (:func:`~sympy_extras.solvers._special_values.proved_identically_zero`).

This is sufficient, not necessary: the functions are taken as independent
of each other and of the elementary functions, so a residual which
vanishes only through a relation between them (two contiguous functions,
a function which is elementary for the parameters given) is not proved,
and nothing is decided then. It is the holonomic view of special
functions (Zeilberger, Salvy and Zimmermann's ``gfun``, Mathematica's
``DifferentialRootReduce``) restricted to the functions of order two.

References
==========

.. [DLMF] NIST Digital Library of Mathematical Functions, 10.2.1 (Bessel),
   10.25.1 (modified Bessel), 9.2.1 (Airy), 12.2.2 (parabolic cylinder),
   13.2.1 and 13.14.1 (Kummer, Whittaker), 14.2.2 (associated Legendre),
   15.10.1 (Gauss), 18.8 table 1 (classical orthogonal polynomials),
   19.4.1 (complete elliptic integrals in the parameter ``m``).

Examples
========

>>> from sympy_extras.core import Function, Rational, Symbol, sqrt
>>> from sympy_extras.functions import hyper
>>> from sympy_extras.solvers.special_check import solves_by_special_odes
>>> x = Symbol('x')
>>> y = Function('y')(x)
>>> equation = x*y.diff(x, 2) + (Rational(1, 2) - x)*y.diff(x) - y/3
>>> solves_by_special_odes(equation, y, sqrt(x)*hyper([Rational(5, 6)], [Rational(3, 2)], x))
True
"""
from __future__ import annotations

from typing import Final, Optional

from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef, Derivative
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.special.bessel import AiryAi, AiryBi, BesselI, BesselJ, BesselK, BesselY, Hankel1, Hankel2
from sympy_extras.functions.special.elliptic_integrals import EllipticE, EllipticK
from sympy_extras.functions.special.hyper import Hyper, MeijerG
from sympy_extras.functions.special.parabolic_cylinder import ParabolicCylinderD, ParabolicCylinderV
from sympy_extras.functions.special.polynomials import (AssocLaguerre, AssocLegendre, ChebyshevT, ChebyshevU,
                                                        Gegenbauer, Hermite, HermiteProb, Jacobi, Laguerre, Legendre)
from sympy_extras.functions.special.whittaker import WhittakerM, WhittakerW

__all__ = ['solves_by_special_odes', 'second_order_equation']

_ZERO: Final[Expr] = Integer(0)
_HALF: Final[Expr] = Rational(1, 2)
_QUARTER: Final[Expr] = Rational(1, 4)
_PROOF_SECONDS: Final[float] = 4.0


class _Atom:
    """Special functions of one argument ``g(x)`` as a first order
    system: the symbols standing for them (``U`` for ``F``, ``V`` for
    ``F'(t)``; or ``K``, ``E`` for the complete elliptic integrals of one
    parameter) and the derivatives in ``x`` of the symbols, linear in
    them."""

    def __init__(self, symbols: list[Dummy], derivatives: list[Expr]) -> None:
        self.symbols: Final[list[Dummy]] = symbols
        self.derivatives: Final[list[Expr]] = derivatives


def _arguments(node: Basic) -> Optional[list[Expr]]:
    values = [a for a in node.args if isinstance(a, Expr)]
    return values if len(values) == len(node.args) else None


def second_order_equation(node: Basic, t: Symbol) -> Optional[tuple[Expr, Expr, Expr]]:
    """``(g, alpha, beta)`` for a special function ``F(g)`` satisfying ``F''
    = alpha(t) F' + beta(t) F`` in its argument ``t`` (``alpha``, ``beta``
    written in ``t``), ``None`` for any other node.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import besselj
    >>> from sympy_extras.solvers.special_check import second_order_equation
    >>> x, t, n = Symbol('x'), Symbol('t'), Symbol('n')
    >>> second_order_equation(besselj(n, x**2), t)
    (x**2, -1/t, n**2/t**2 - 1)
    """
    if isinstance(node, Hyper):
        ap, bq, z = list(node.ap), list(node.bq), node.argument
        if len(ap) == 2 and len(bq) == 1:
            a, b = ap
            c = bq[0]
            # t (1 - t) F'' + (c - (a + b + 1) t) F' - a b F = 0
            return z, ((a + b + 1)*t - c)/(t*(1 - t)), a*b/(t*(1 - t))
        if len(ap) == 1 and len(bq) == 1:
            a, b = ap[0], bq[0]
            # t F'' + (b - t) F' - a F = 0
            return z, (t - b)/t, a/t
        if not ap and len(bq) == 1:
            b = bq[0]
            # t F'' + b F' - F = 0
            return z, -b/t, 1/t
        return None
    if isinstance(node, MeijerG):
        return _meijer_equation(node, t)
    arguments = _arguments(node)
    if arguments is None or not arguments:
        return None
    z = arguments[-1]
    parameters = arguments[:-1]
    if isinstance(node, (BesselJ, BesselY, Hankel1, Hankel2)) and len(parameters) == 1:
        nu = parameters[0]
        return z, -1/t, -1 + nu**2/t**2
    if isinstance(node, (BesselI, BesselK)) and len(parameters) == 1:
        nu = parameters[0]
        return z, -1/t, 1 + nu**2/t**2
    if isinstance(node, (AiryAi, AiryBi)) and not parameters:
        return z, _ZERO, t
    if isinstance(node, (WhittakerM, WhittakerW)) and len(parameters) == 2:
        kappa, mu = parameters
        return z, _ZERO, _QUARTER - kappa/t + (mu**2 - _QUARTER)/t**2
    if isinstance(node, ParabolicCylinderD) and len(parameters) == 1:
        nu = parameters[0]
        return z, _ZERO, t**2/4 - nu - _HALF
    if isinstance(node, ParabolicCylinderV) and len(parameters) == 1:
        a = parameters[0]
        return z, _ZERO, t**2/4 + a
    if isinstance(node, Legendre) and len(parameters) == 1:
        n = parameters[0]
        return z, 2*t/(1 - t**2), -n*(n + 1)/(1 - t**2)
    if isinstance(node, AssocLegendre) and len(parameters) == 2:
        n, m = parameters
        return z, 2*t/(1 - t**2), (m**2/(1 - t**2) - n*(n + 1))/(1 - t**2)
    if isinstance(node, Jacobi) and len(parameters) == 3:
        n, a, b = parameters
        return z, ((a + b + 2)*t + a - b)/(1 - t**2), -n*(n + a + b + 1)/(1 - t**2)
    if isinstance(node, Gegenbauer) and len(parameters) == 2:
        n, a = parameters
        return z, (2*a + 1)*t/(1 - t**2), -n*(n + 2*a)/(1 - t**2)
    if isinstance(node, ChebyshevT) and len(parameters) == 1:
        n = parameters[0]
        return z, t/(1 - t**2), -n**2/(1 - t**2)
    if isinstance(node, ChebyshevU) and len(parameters) == 1:
        n = parameters[0]
        return z, 3*t/(1 - t**2), -n*(n + 2)/(1 - t**2)
    if isinstance(node, Hermite) and len(parameters) == 1:
        n = parameters[0]
        return z, 2*t, -2*n
    if isinstance(node, HermiteProb) and len(parameters) == 1:
        n = parameters[0]
        return z, t, -n
    if isinstance(node, Laguerre) and len(parameters) == 1:
        n = parameters[0]
        return z, (t - 1)/t, -n/t
    if isinstance(node, AssocLaguerre) and len(parameters) == 2:
        n, a = parameters
        return z, (t - a - 1)/t, -n/t
    if isinstance(node, EllipticK) and not parameters:
        # t (1 - t) K'' + (1 - 2 t) K' - K/4 = 0
        return z, (2*t - 1)/(t*(1 - t)), _QUARTER/(t*(1 - t))
    if isinstance(node, EllipticE) and not parameters:
        # t (1 - t) E'' + (1 - t) E' + E/4 = 0
        return z, -1/t, -_QUARTER/(t*(1 - t))
    return None


def _replaced(e: Expr, rule: dict[Basic, Basic]) -> Optional[Expr]:
    value = e._xreplace_evaluated(rule)
    return value if isinstance(value, Expr) else None


def _elliptic_atom(g: Expr, x: Symbol) -> _Atom:
    """``K(g)`` and ``E(g)``: ``dK/dm = (E - (1 - m) K)/(2 m (1 - m))``,
    ``dE/dm = (E - K)/(2 m)`` (DLMF 19.4.1)."""
    K, E = Dummy('K'), Dummy('E')
    dg = g.diff(x)
    return _Atom([K, E], [dg*(E - (1 - g)*K)/(2*g*(1 - g)), dg*(E - K)/(2*g)])


def _theta_coefficients(shifts: list[Expr]) -> Optional[list[Expr]]:
    """``[c0, c1, c2]`` of ``prod (theta + s)`` over at most two shifts."""
    if len(shifts) > 2:
        return None
    c: list[Expr] = [Integer(1), _ZERO, _ZERO]
    for s in shifts:
        c = [c[0]*s, c[1]*s + c[0], c[2]*s + c[1]]
    return c


def _meijer_equation(node: MeijerG, t: Symbol) -> Optional[tuple[Expr, Expr, Expr]]:
    """The equation of a G-function with ``max(p, q) = 2``: ``((-1)**(p - m
    - n) t prod (theta - a_j + 1) - prod (theta - b_j)) G = 0`` (DLMF
    16.21.1), ``theta = t d/dt``."""
    p, q = len(node.ap), len(node.bq)
    if max(p, q) != 2:
        return None
    upper = _theta_coefficients([1 - a for a in node.ap])
    lower = _theta_coefficients([-b for b in node.bq])
    if upper is None or lower is None:
        return None
    sign = -1 if (p - len(node.bm) - len(node.an)) % 2 else 1
    c = [sign*t*u - v for u, v in zip(upper, lower)]
    if c[2] == _ZERO:
        return None
    # c2 (t**2 G'' + t G') + c1 t G' + c0 G = 0
    return node.argument, -(c[2] + c[1])/(c[2]*t), -c[0]/(c[2]*t**2)


def _atoms(value: Expr, x: Symbol) -> Optional[dict[Basic, tuple[_Atom, Dummy]]]:
    """The special functions of ``value`` depending on ``x``, each with
    its system and the symbol standing for it; ``None`` when one of them
    has ``x`` in a parameter or another special function in its
    argument."""
    found: dict[Basic, tuple[_Atom, Dummy]] = {}
    elliptic: dict[Expr, _Atom] = {}
    t = Dummy('t')
    for node in preorder_traversal(value):
        if node in found or x not in node.free_symbols:
            continue
        equation = second_order_equation(node, t)
        if equation is None:
            continue
        g, alpha, beta = equation
        arguments = [a for a in node.args if isinstance(a, Expr)]
        if isinstance(node, (Hyper, MeijerG)):
            parameters: list[Expr] = list(node.ap) + list(node.bq)
        else:
            parameters = arguments[:-1]
        if any(x in p.free_symbols for p in parameters):
            return None
        if any(second_order_equation(inner, t) is not None for inner in preorder_traversal(g)):
            return None
        if isinstance(node, (EllipticK, EllipticE)):
            atom = elliptic.get(g)
            if atom is None:
                atom = elliptic[g] = _elliptic_atom(g, x)
            found[node] = (atom, atom.symbols[0] if isinstance(node, EllipticK) else atom.symbols[1])
            continue
        rule: dict[Basic, Basic] = {t: g}
        alpha_x = _replaced(alpha, rule)
        beta_x = _replaced(beta, rule)
        if alpha_x is None or beta_x is None:
            return None
        U, V = Dummy('U'), Dummy('V')
        dg = g.diff(x)
        found[node] = (_Atom([U, V], [dg*V, dg*(alpha_x*V + beta_x*U)]), U)
    return found


def _derivative(e: Expr, x: Symbol, atoms: list[_Atom]) -> Expr:
    """``d e/dx``, the symbols of the atoms differentiated by their
    systems."""
    result = e.diff(x)
    for atom in atoms:
        for s, ds in zip(atom.symbols, atom.derivatives):
            result = result + e.diff(s)*ds
    return result


def _order(equation: Expr, f: AppliedUndef) -> int:
    orders = [sum(int(c) for _, c in d.variable_count) for d in preorder_traversal(equation)
              if isinstance(d, Derivative) and d.expr == f]
    return max(orders, default=0)


def solves_by_special_odes(equation: Expr, f: AppliedUndef, value: Expr, seconds: float = _PROOF_SECONDS) -> bool:
    """Whether ``f = value`` is proved to satisfy ``equation = 0`` (an
    ordinary differential equation in ``f``, linear in ``f`` and its
    derivatives) through the second order equations of the special
    functions of ``value``. ``False`` proves nothing: no such special
    function, an equation which is not linear, or a residual not proved
    zero within about ``seconds`` per coefficient.

    >>> from sympy_extras.core import Function, Symbol, symbols
    >>> from sympy_extras.functions import legendre
    >>> from sympy_extras.solvers.special_check import solves_by_special_odes
    >>> x, n = symbols('x n')
    >>> y = Function('y')(x)
    >>> equation = (1 - x**2)*y.diff(x, 2) - 2*x*y.diff(x) + n*(n + 1)*y
    >>> solves_by_special_odes(equation, y, legendre(n, x)), solves_by_special_odes(equation, y, legendre(n + 1, x))
    (True, False)
    """
    try:
        return _solves(equation, f, value, seconds)
    except (ValueError, TypeError, NotImplementedError, ZeroDivisionError, ArithmeticError):
        # a node the check cannot take proves nothing
        return False


def _solves(equation: Expr, f: AppliedUndef, value: Expr, seconds: float) -> bool:
    from ._special_values import proved_identically_zero
    from sympy_extras.functions.elementary.piecewise import ExprCondPair, Piecewise, piecewise_fold
    x_ = f.args[0]
    if not isinstance(x_, Symbol):
        return False
    x = x_
    if value.has(Piecewise):
        # each branch, when the conditions do not depend on x
        folded = piecewise_fold(value)
        if isinstance(folded, Piecewise):
            pairs = [pair for pair in folded.args if isinstance(pair, ExprCondPair)]
            if len(pairs) != len(folded.args) or any(x in pair.cond.free_symbols for pair in pairs):
                return False
            return all(_solves(equation, f, pair.expr, seconds) for pair in pairs)
        if folded.has(Piecewise):
            return False
        value = folded
    atoms_ = _atoms(value, x)
    if not atoms_:
        return False
    atoms: list[_Atom] = []
    for atom, _ in atoms_.values():
        if atom not in atoms:
            atoms.append(atom)
    rule: dict[Basic, Basic] = {node: symbol for node, (_, symbol) in atoms_.items()}
    replaced = value._xreplace_evaluated(rule)
    if not isinstance(replaced, Expr) or any(replaced.has(node) for node in atoms_):
        return False
    n = _order(equation, f)
    derivatives: list[Expr] = [replaced]
    for _ in range(n):
        derivatives.append(_derivative(derivatives[-1], x, atoms))
    substitution: dict[Basic, Basic] = {}
    for d in preorder_traversal(equation):
        if isinstance(d, Derivative) and d.expr == f:
            k = sum(int(c) for _, c in d.variable_count)
            substitution[d] = derivatives[k]
    substitution[f] = replaced
    residual = equation._xreplace_evaluated(substitution)
    if not isinstance(residual, Expr) or residual.has(f):
        return False
    symbols: list[Dummy] = [s for atom in atoms for s in atom.symbols]
    zero_rule: dict[Basic, Basic] = {s: _ZERO for s in symbols}
    parts: list[Expr] = []
    rest = residual._xreplace_evaluated(zero_rule)
    if not isinstance(rest, Expr):
        return False
    parts.append(rest)
    for s in symbols:
        coefficient = residual.diff(s)
        if any(coefficient.has(other) for other in symbols):
            # not linear in the special functions
            return False
        parts.append(coefficient)
    return all(part == _ZERO or proved_identically_zero(part, seconds) for part in parts)
