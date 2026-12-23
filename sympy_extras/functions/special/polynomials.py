"""Orthogonal polynomials on the typed core: ``Legendre``,
``ChebyshevT``, ``ChebyshevU``, ``Hermite``, ``Laguerre``,
``AssocLaguerre`` (unevaluated nodes) and ``legendre``, ``chebyshevt``,
``chebyshevu``, ``hermite``, ``laguerre``, ``assoc_laguerre``
(evaluating).

Ported from SymPy's ``sympy.functions.special.polynomials``: a numerical
order gives the polynomial (from the three-term recurrences, written as
SymPy's ``Poly.as_expr`` writes it: a sum of ``c_k*x**k``), negative
orders are reflected (``legendre(-n, x) = legendre(n - 1, x)``,
``chebyshevu(-n, x) = -chebyshevu(n - 2, x)``, ``laguerre(-n, x) =
exp(x)*laguerre(n - 1, -x)``); a symbolic order keeps the node but takes
out ``-x`` and evaluates at ``0``, ``1`` and ``oo``; the derivatives in
``x`` and the conjugates. Also ``jacobi``, ``gegenbauer``,
``assoc_legendre`` and ``hermite_prob`` with SymPy's reductions
(``jacobi(n, a, a, x)`` through ``gegenbauer``, ``chebyshevt``,
``legendre``, ``chebyshevu``; ``jacobi(n, a, -a, x)`` through
``assoc_legendre``; at ``x = 0`` a ``hyper``). Not ported: the
derivatives in the parameters (SymPy's are ``Sum``), the Chebyshev
roots, the rewrites.

Examples
========

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions.special.polynomials import legendre, chebyshevt, hermite, laguerre, assoc_laguerre
>>> x, n, a, k = Symbol('x'), Symbol('n'), Symbol('a'), Symbol('k', integer=True)
>>> legendre(3, x), chebyshevt(4, x), hermite(3, x), laguerre(2, x), legendre(-3, x)
(5*x**3/2 - 3*x/2, 8*x**4 - 8*x**2 + 1, 8*x**3 - 12*x, x**2/2 - 2*x + 1, 3*x**2/2 - 1/2)
>>> legendre(k, -x), chebyshevt(n, 0), assoc_laguerre(2, a, x), legendre(n, x).diff(x)
((-1)**k*legendre(k, x), cos(pi*n/2), a**2/2 + 3*a/2 + x**2/2 + x*(-a - 2) + 1, n*(x*legendre(n, x) - legendre(n - 1, x))/(x**2 - 1))
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/functions/special/polynomials.py (legendre, chebyshevt,
# chebyshevu, hermite, laguerre, assoc_laguerre, jacobi, gegenbauer, assoc_legendre,
# hermite_prob) and the recurrences of
# sympy/polys/orthopolys.py (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: unevaluating classes with evaluating functions, strict typing,
# the polynomials from the recurrences on coefficient lists of the core;
# jacobi, gegenbauer, assoc_legendre, hermite_prob not ported.
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import Callable, Optional, Sequence

import mpmath

from sympy_extras.core._precision import working_precision
from sympy_extras.core.add import add, sub
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import DefinedFunction, expand
from sympy_extras.core.mul import div, mul
from sympy_extras.core.numbers import Infinity, Integer, NaN, NegativeInfinity, Rational, nan, oo, pi, zoo
from sympy_extras.core.power import pow, sqrt
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions._numeric_zeros import value_or_zero

__all__ = ['Legendre', 'ChebyshevT', 'ChebyshevU', 'Hermite', 'Laguerre', 'AssocLaguerre', 'Jacobi', 'Gegenbauer',
           'AssocLegendre', 'HermiteProb', 'legendre', 'chebyshevt', 'chebyshevu', 'hermite', 'laguerre', 'assoc_laguerre',
           'jacobi', 'gegenbauer', 'assoc_legendre', 'hermite_prob', 'chebyshevt_root', 'chebyshevu_root',
           'jacobi_normalized']

ONE = Integer(1)
ZERO = Integer(0)
MINUS_ONE = Integer(-1)
HALF = Rational(1, 2)

Coefficients = list[Expr]
Step = Callable[[int, Coefficients, Coefficients], Coefficients]


def _shift(p: Coefficients) -> Coefficients:
    """``x*p``."""
    return [ZERO] + p


def _combine(*terms: tuple[Expr, Coefficients]) -> Coefficients:
    """``sum(c*p)``, the coefficients expanded."""
    size = max(len(p) for _, p in terms)
    result: Coefficients = []
    for k in range(size):
        result.append(expand(add(*[mul(c, p[k]) for c, p in terms if k < len(p)])))
    return result


def _recurrence(n: int, first: Coefficients, second: Coefficients, step: Step) -> Coefficients:
    """``p_n`` from ``p_0``, ``p_1`` and ``p_{k+1} = step(k, p_k, p_{k-1})``."""
    if n == 0:
        return first
    previous, current = first, second
    for k in range(1, n):
        previous, current = current, step(k, current, previous)
    return current


def _as_expr(coefficients: Coefficients, x: Expr) -> Expr:
    """SymPy's ``Poly.as_expr``: ``sum(c_k*x**k)``."""
    return add(*[mul(c, pow(x, Integer(k))) for k, c in enumerate(coefficients) if c != 0])


def _legendre(n: int) -> Coefficients:
    # (k + 1)*P_{k+1} = (2k + 1)*x*P_k - k*P_{k-1}
    return _recurrence(n, [ONE], [ZERO, ONE], lambda k, p, q: _combine(
        (Rational(2*k + 1, k + 1), _shift(p)), (Rational(-k, k + 1), q)))


def _chebyshev(n: int, second: Coefficients) -> Coefficients:
    # p_{k+1} = 2*x*p_k - p_{k-1}
    return _recurrence(n, [ONE], second, lambda k, p, q: _combine((Integer(2), _shift(p)), (MINUS_ONE, q)))


def _hermite(n: int) -> Coefficients:
    # H_{k+1} = 2*x*H_k - 2*k*H_{k-1}
    return _recurrence(n, [ONE], [ZERO, Integer(2)], lambda k, p, q: _combine(
        (Integer(2), _shift(p)), (Integer(-2*k), q)))


def _laguerre(n: int, alpha: Expr) -> Coefficients:
    # (k + 1)*L_{k+1} = (2k + 1 + alpha - x)*L_k - (k + alpha)*L_{k-1}
    def step(k: int, p: Coefficients, q: Coefficients) -> Coefficients:
        inverse = Rational(1, k + 1)
        return _combine((mul(inverse, add(Integer(2*k + 1), alpha)), p), (mul(MINUS_ONE, inverse), _shift(p)),
                        (mul(MINUS_ONE, inverse, add(Integer(k), alpha)), q))
    return _recurrence(n, [ONE], [expand(add(ONE, alpha)), MINUS_ONE], step)


def _integer(n: Expr) -> Optional[int]:
    return n.p if isinstance(n, Rational) and n.q == 1 else None


class OrthogonalPolynomial(DefinedFunction):
    """The common conjugate ``f(n, conjugate(x))``."""

    nargs = frozenset({2})
    call_nargs = frozenset({2})

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        n, x = self.args
        return type(self).apply(n, conjugate(x)) if _off_cut(n, x) else None

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


def _off_cut(n: Expr, x: Expr) -> bool:
    """Whether the function of the degree ``n`` has conjugate values at
    conjugate arguments: a polynomial, or ``x`` off ``(-oo, -1)`` and ``n``
    real (not SymPy's, which took ``legendre(1/2, -3/2) = -0.25 + 1.17*I``
    for its own conjugate; the degree was not conjugated)."""
    return n.is_integer is True or (n.is_extended_real is True and (
        x.is_extended_real is False or (x + 1).is_extended_nonnegative is True))


def _minus_x(cls_function: Callable[[Expr, Expr], Expr], n: Expr, x: Expr) -> Optional[Expr]:
    """``(-1)**n*f(n, -x)`` when ``x`` has a minus sign, for an integer
    ``n`` only: the functions of a noninteger degree have no parity
    (``legendre(1/2, -x)`` is real on (-1, 1), ``(-1)**(1/2)*legendre(1/2, x)``
    is not; SymPy reflects for any symbolic ``n``)."""
    if n.is_integer is True and x.could_extract_minus_sign():
        return mul(pow(MINUS_ONE, n), cls_function(n, mul(MINUS_ONE, x)))
    return None


# PORTED FROM SYMPY: sympy/functions/special/polynomials.py:legendre
class Legendre(OrthogonalPolynomial):
    """The Legendre polynomial ``legendre(n, x)``, unevaluated
    (``legendre`` evaluates)."""

    function_name = 'legendre'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from .gamma_functions import gamma
        n, x = args
        order = _integer(n)
        if order is None:
            if n.is_Number:
                return None
            reflected = _minus_x(legendre, n, x)
            if reflected is not None:
                return reflected
            minus_n = mul(MINUS_ONE, n)
            if n.could_extract_minus_sign() and not sub(minus_n, ONE).could_extract_minus_sign():
                return legendre(sub(minus_n, ONE), x)
            if x.is_zero:
                return div(sqrt(pi), mul(gamma(sub(HALF, div(n, Integer(2)))), gamma(add(ONE, div(n, Integer(2))))))
            if x == ONE:
                return ONE
            if isinstance(x, Infinity) and n.is_positive:
                # for a positive order only: the polynomial of order 0 is 1
                # (SymPy returns oo for any symbolic order)
                return oo
            return None
        if order < 0:
            order = -order - 1
        return _as_expr(_legendre(order), x)

    def fdiff(self, argindex: int) -> Expr:
        n, x = self.args
        if argindex == 2:
            return mul(div(n, sub(pow(x, Integer(2)), ONE)), sub(mul(x, legendre(n, x)), legendre(sub(n, ONE), x)))
        return DefinedFunction.fdiff(self, argindex)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        # (mpmath tests the order with int(), which refuses the complex 3 + 0j)
        n, x = (mpmath.re(v) if mpmath.im(v) == 0 else v for v in values)
        return value_or_zero(lambda options: mpmath.legendre(n, x, **options))


# PORTED FROM SYMPY: sympy/functions/special/polynomials.py:chebyshevt
class ChebyshevT(OrthogonalPolynomial):
    """The Chebyshev polynomial of the first kind ``chebyshevt(n, x)``,
    unevaluated (``chebyshevt`` evaluates)."""

    function_name = 'chebyshevt'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from sympy_extras.functions.elementary.trigonometric import cos
        n, x = args
        order = _integer(n)
        if order is None:
            if n.is_Number:
                return None
            reflected = _minus_x(chebyshevt, n, x)
            if reflected is not None:
                return reflected
            if n.could_extract_minus_sign():
                return chebyshevt(mul(MINUS_ONE, n), x)
            if x.is_zero:
                return cos(mul(HALF, pi, n))
            if x == ONE:
                return ONE
            if isinstance(x, Infinity) and n.is_positive:
                # for a positive order only: the polynomial of order 0 is 1
                # (SymPy returns oo for any symbolic order)
                return oo
            return None
        return _as_expr(_chebyshev(abs(order), [ZERO, ONE]), x)

    def fdiff(self, argindex: int) -> Expr:
        n, x = self.args
        if argindex == 2:
            return mul(n, chebyshevu(sub(n, ONE), x))
        return DefinedFunction.fdiff(self, argindex)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return value_or_zero(lambda options: mpmath.chebyt(values[0], values[1], **options))


# PORTED FROM SYMPY: sympy/functions/special/polynomials.py:chebyshevu
class ChebyshevU(OrthogonalPolynomial):
    """The Chebyshev polynomial of the second kind ``chebyshevu(n, x)``,
    unevaluated (``chebyshevu`` evaluates)."""

    function_name = 'chebyshevu'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from sympy_extras.functions.elementary.trigonometric import cos
        n, x = args
        order = _integer(n)
        if order is None:
            if n.is_Number:
                return None
            reflected = _minus_x(chebyshevu, n, x)
            if reflected is not None:
                return reflected
            if n.could_extract_minus_sign():
                if n == MINUS_ONE:
                    return ZERO
                shifted = sub(mul(MINUS_ONE, n), Integer(2))
                if not shifted.could_extract_minus_sign():
                    return mul(MINUS_ONE, chebyshevu(shifted, x))
            if x.is_zero:
                return cos(mul(HALF, pi, n))
            if x == ONE:
                return add(ONE, n)
            if isinstance(x, Infinity) and n.is_positive:
                # for a positive order only: the polynomial of order 0 is 1
                # (SymPy returns oo for any symbolic order)
                return oo
            return None
        if order < 0:
            if order == -1:
                return ZERO
            return mul(MINUS_ONE, _as_expr(_chebyshev(-order - 2, [ZERO, Integer(2)]), x))
        return _as_expr(_chebyshev(order, [ZERO, Integer(2)]), x)

    def fdiff(self, argindex: int) -> Expr:
        n, x = self.args
        if argindex == 2:
            return div(sub(mul(add(n, ONE), chebyshevt(add(n, ONE), x)), mul(x, chebyshevu(n, x))),
                       sub(pow(x, Integer(2)), ONE))
        return DefinedFunction.fdiff(self, argindex)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return value_or_zero(lambda options: mpmath.chebyu(values[0], values[1], **options))


def _taylor_in_the_argument(f: DefinedFunction, x: Symbol, n: int, logx: Optional[Expr],
                            cdir: Expr) -> Optional[Expr]:
    """The expansion to ``O(x**n)`` of ``f(degree, argument)``, a function
    which is entire in its argument for any degree (Hermite's functions),
    where the argument has a finite limit ``c`` at ``x = 0`` without being
    meromorphic there (``sqrt(x)``): the Taylor series in ``argument - c``,
    by the derivatives in the argument. ``None`` in another case (the
    generic expansion by the derivatives in ``x`` is right there).

    The generic expansion differentiates in ``x``: the derivative of
    ``hermite(m, sqrt(x))`` is ``m*hermite(m - 1, sqrt(x))/sqrt(x)``, whose
    value at 0, ``zoo*m*hermite(m - 1, 0)``, is not known to be infinite
    for a symbol ``m`` and was taken for a coefficient (and so on to the
    order 129 for Gruntz's algorithm: 19 s for the limit of
    ``exp(-s*t)*hermite(m, sqrt(t))/sqrt(t)`` at 0, which came out as
    ``oo*(zoo*2**m*m/gamma(1 - m/2) + ...)``)."""
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.core.limits import Limit, limit
    from sympy_extras.core.numbers import NaN
    from sympy_extras.core.order import order
    from sympy_extras.core.symbol import Dummy
    degree, argument = f._args
    if x in degree.free_symbols or x not in argument.free_symbols:
        return None
    if argument.is_meromorphic(x, ZERO):
        return None
    try:
        at = argument.subs(x, ZERO)
        if isinstance(at, NaN):
            at = limit(argument, x, ZERO, '-' if cdir.is_negative is True else '+')
        if isinstance(at, Limit) or at.has(x) or at.is_finite is not True:
            return None
        _, exponent = sub(argument, at).leadterm(x, logx=logx, cdir=cdir)
    except (ValueError, NotImplementedError, PoleError):
        return None
    if not isinstance(exponent, Rational) or exponent <= 0:
        return None
    terms = -((-max(n, 1)*exponent.q)//exponent.p) + 1
    y = Dummy('y')
    derivative: Expr = type(f).apply(degree, y)
    distance = sub(argument, at)
    parts: list[Expr] = []
    factorial = 1
    for k in range(terms):
        if k:
            derivative = derivative.diff(y)
            factorial *= k
        parts.append(div(mul(derivative.subs(y, at), pow(distance, Integer(k))), Integer(factorial)))
    return add(add(*parts)._eval_nseries(x, n, logx, cdir), order(pow(x, Integer(n)), x))


# PORTED FROM SYMPY: sympy/functions/special/polynomials.py:hermite
class Hermite(OrthogonalPolynomial):
    """The (physicists') Hermite polynomial ``hermite(n, x)``, unevaluated
    (``hermite`` evaluates)."""

    function_name = 'hermite'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from .gamma_functions import gamma
        n, x = args
        order = _integer(n)
        if order is None:
            if n.is_Number:
                return None
            reflected = _minus_x(hermite, n, x)
            if reflected is not None:
                return reflected
            if x.is_zero:
                return div(mul(pow(Integer(2), n), sqrt(pi)), gamma(div(sub(ONE, n), Integer(2))))
            if isinstance(x, Infinity) and n.is_positive:
                # for a positive order only: the polynomial of order 0 is 1
                # (SymPy returns oo for any symbolic order)
                return oo
            return None
        if order < 0:
            # Hermite's function, not a polynomial (SymPy raises a ValueError: the derivative
            # 2*n*hermite(n - 1, x) could not be taken at n = 0)
            return None
        return _as_expr(_hermite(order), x)

    def fdiff(self, argindex: int) -> Expr:
        n, x = self.args
        if argindex == 2:
            return mul(Integer(2), n, hermite(sub(n, ONE), x))
        return DefinedFunction.fdiff(self, argindex)

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        """The generic expansion, but the Taylor series in the argument
        where that is not meromorphic (:func:`_taylor_in_the_argument`)."""
        found = _taylor_in_the_argument(self, x, n, logx, cdir)
        if found is not None:
            return found
        return DefinedFunction._eval_nseries(self, x, n, logx, cdir)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return value_or_zero(lambda options: mpmath.hermite(values[0], values[1], **options))


# PORTED FROM SYMPY: sympy/functions/special/polynomials.py:laguerre
class Laguerre(OrthogonalPolynomial):
    """The Laguerre polynomial ``laguerre(n, x)``, unevaluated
    (``laguerre`` evaluates)."""

    function_name = 'laguerre'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from sympy_extras.functions.elementary.exponential import exp
        n, x = args
        if n.is_integer is False:
            raise ValueError("Error: n should be an integer.")
        order = _integer(n)
        if order is None:
            if n.is_Number:
                return None
            minus_n = mul(MINUS_ONE, n)
            if (n.could_extract_minus_sign() and not sub(minus_n, ONE).could_extract_minus_sign()
                    and not isinstance(x, (Infinity, NegativeInfinity))):
                # not at infinity, where exp(x) and the other factor have no product
                return mul(exp(x), laguerre(sub(minus_n, ONE), mul(MINUS_ONE, x)))
            if x.is_zero:
                return ONE
            # at infinity for a positive order only (laguerre(0, x) is 1),
            # and (-1)**n*oo at +oo for the polynomials only: the sign is
            # that of 1/gamma(-n) for the other orders (SymPy returns both
            # for any symbolic order)
            if isinstance(x, NegativeInfinity) and n.is_positive:
                return oo
            if isinstance(x, Infinity) and n.is_positive and n.is_integer:
                return mul(pow(MINUS_ONE, n), oo)
            return None
        if order < 0:
            return mul(exp(x), laguerre(Integer(-order - 1), mul(MINUS_ONE, x)))
        return _as_expr(_laguerre(order, ZERO), x)

    def fdiff(self, argindex: int) -> Expr:
        n, x = self.args
        if argindex == 2:
            return mul(MINUS_ONE, assoc_laguerre(sub(n, ONE), ONE, x))
        return DefinedFunction.fdiff(self, argindex)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        n, x = values
        if mpmath.isint(n) and n.real < 0:
            # Kummer's relation, as in eval (mpmath has 0: a pole of gamma over another)
            return mpmath.mpc(mpmath.exp(x) * self._value(-n - 1, -x))
        return self._value(n, x)

    @staticmethod
    def _value(n: mpmath.mpc, x: mpmath.mpc) -> mpmath.mpc:
        return value_or_zero(lambda options: mpmath.laguerre(n, 0, x, **options))


# PORTED FROM SYMPY: sympy/functions/special/polynomials.py:assoc_laguerre
class AssocLaguerre(DefinedFunction):
    """The generalised Laguerre polynomial ``assoc_laguerre(n, alpha, x)``,
    unevaluated (``assoc_laguerre`` evaluates)."""

    function_name = 'assoc_laguerre'
    generic_nseries = True
    nargs = frozenset({3})
    call_nargs = frozenset({3})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from sympy_extras.functions.combinatorial.factorials import binomial
        n, alpha, x = args
        if alpha.is_zero:
            return laguerre(n, x)
        order = _integer(n)
        if order is None:
            if n.is_Number:
                return None
            if x.is_zero:
                # (SymPy has binomial(n + alpha, alpha), 0 for a negative integer alpha: the value at n = 1,
                # alpha = -2 is -1)
                return binomial(add(n, alpha), n)
            if isinstance(x, Infinity) and n.is_positive:
                return mul(pow(MINUS_ONE, n), oo)
            if isinstance(x, NegativeInfinity) and n.is_positive:
                return oo
            return None
        if order < 0:
            # the value of gamma(n + alpha + 1)/(gamma(n + 1)*gamma(alpha + 1))*1F1(-n; alpha + 1; x) (SymPy
            # raises a ValueError: the derivative -assoc_laguerre(n - 1, alpha + 1, x) could not be taken at
            # n = 0)
            return _vanishing_degree(add(alpha, n, ONE))
        return _as_expr(_laguerre(order, alpha), x)

    def fdiff(self, argindex: int) -> Expr:
        n, alpha, x = self.args
        if argindex == 3:
            return mul(MINUS_ONE, assoc_laguerre(sub(n, ONE), add(alpha, ONE), x))
        return DefinedFunction.fdiff(self, argindex)  # SymPy: a Sum in alpha, not ported

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        n, alpha, x = self.args
        # binomial(n + alpha, n)*hyper([-n], [alpha + 1], x) has no cut: every
        # argument conjugated (SymPy keeps the degree, assoc_laguerre(1 + I, 2,
        # 1/3) was conjugated to assoc_laguerre(1 + I, 2, 1/3) itself)
        return assoc_laguerre(conjugate(n), conjugate(alpha), conjugate(x))

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        n, alpha, x = values
        if alpha == 0:
            return Laguerre(*self.args[::2]).numeric([n, x])
        return value_or_zero(lambda options: mpmath.laguerre(n, alpha, x, **options))

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


def legendre(n: ExprLike, x: ExprLike) -> Expr:
    """``legendre(n, x)``, evaluated."""
    return Legendre.apply(to_expr(n), to_expr(x))


def chebyshevt(n: ExprLike, x: ExprLike) -> Expr:
    """``chebyshevt(n, x)``, evaluated."""
    return ChebyshevT.apply(to_expr(n), to_expr(x))


def chebyshevu(n: ExprLike, x: ExprLike) -> Expr:
    """``chebyshevu(n, x)``, evaluated."""
    return ChebyshevU.apply(to_expr(n), to_expr(x))


def hermite(n: ExprLike, x: ExprLike) -> Expr:
    """``hermite(n, x)``, evaluated."""
    return Hermite.apply(to_expr(n), to_expr(x))


def laguerre(n: ExprLike, x: ExprLike) -> Expr:
    """``laguerre(n, x)``, evaluated."""
    return Laguerre.apply(to_expr(n), to_expr(x))


def assoc_laguerre(n: ExprLike, alpha: ExprLike, x: ExprLike) -> Expr:
    """``assoc_laguerre(n, alpha, x)``, evaluated."""
    return AssocLaguerre.apply(to_expr(n), to_expr(alpha), to_expr(x))


def _lmul(*factors: Expr) -> Expr:
    """The product evaluated left to right, as Python evaluates SymPy's
    ``a*b/c*d``."""
    result = factors[0]
    for f in factors[1:]:
        result = mul(result, f)
    return result


def _hermite_prob(n: int) -> Coefficients:
    # He_{k+1} = x*He_k - k*He_{k-1}
    return _recurrence(n, [ONE], [ZERO, ONE], lambda k, p, q: _combine((ONE, _shift(p)), (Integer(-k), q)))


def _gegenbauer(n: int, a: Expr) -> Coefficients:
    # k*C_k = 2*(k + a - 1)*x*C_{k-1} - (k + 2*a - 2)*C_{k-2}
    def step(k: int, p: Coefficients, q: Coefficients) -> Coefficients:
        j = k + 1
        return _combine((mul(Rational(2, j), add(Integer(j - 1), a)), _shift(p)),
                        (mul(Rational(-1, j), add(Integer(j - 2), mul(Integer(2), a))), q))
    return _recurrence(n, [ONE], [ZERO, expand(mul(Integer(2), a))], step)


def _binomial_polynomial(top: Expr, k: int) -> Expr:
    """``binomial(top, k)`` as an expanded polynomial in ``top``."""
    from math import factorial as integer_factorial
    product: Expr = ONE
    for i in range(k):
        product = mul(product, sub(top, Integer(i)))
    return expand(mul(Rational(1, integer_factorial(k)), product))


def _power_coefficients(shift: int, power: int) -> list[Rational]:
    """The coefficients of ``((x + shift)/2)**power``."""
    from math import comb
    return [Rational(comb(power, k) * shift**(power - k), 2**power) for k in range(power + 1)]


def _jacobi(n: int, a: Expr, b: Expr) -> Coefficients:
    """``P_n^(a, b) = sum(binomial(n + a, n - s)*binomial(n + b, s)
    *((x - 1)/2)**s*((x + 1)/2)**(n - s))``, the coefficients expanded."""
    coefficients: list[list[Expr]] = [[] for _ in range(n + 1)]
    for s in range(n + 1):
        weight = mul(_binomial_polynomial(add(Integer(n), a), n - s), _binomial_polynomial(add(Integer(n), b), s))
        minus, plus = _power_coefficients(-1, s), _power_coefficients(1, n - s)
        for i, c in enumerate(minus):
            for j, d in enumerate(plus):
                coefficients[i + j].append(mul(c, d, weight))
    return [expand(add(*terms)) for terms in coefficients]


def _derivative(coefficients: Coefficients, order: int) -> Coefficients:
    result = list(coefficients)
    for _ in range(order):
        result = [mul(Integer(k), c) for k, c in enumerate(result)][1:] or [ZERO]
    return result


def _between_cuts(x: Expr) -> bool:
    """Whether the number ``x`` is not on the cuts ``(-oo, -1]`` and
    ``[1, oo)``."""
    if x.is_extended_real is False:
        return True
    return sub(ONE, pow(x, Integer(2))).is_positive is True


def _vanishing_degree(top: Expr) -> Optional[Expr]:
    """``gamma(top)/gamma(n + 1)`` at a negative integer ``n``: 0, but where
    ``gamma(top)`` may have a pole as well (``laguerre(-1, x)`` is
    ``exp(x)``): ``None`` there."""
    return ZERO if top.is_positive is True or top.is_integer is False else None


# PORTED FROM SYMPY: sympy/functions/special/polynomials.py:jacobi
class Jacobi(DefinedFunction):
    """The Jacobi polynomial ``jacobi(n, a, b, x)``, unevaluated
    (``jacobi`` evaluates)."""

    function_name = 'jacobi'
    generic_nseries = True
    nargs = frozenset({4})
    call_nargs = frozenset({4})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from sympy_extras.functions.combinatorial.factorials import factorial, rf
        from .gamma_functions import gamma
        n, a, b, x = args
        if a == b:
            if a == Rational(-1, 2):
                return _lmul(div(rf(HALF, n), factorial(n)), chebyshevt(n, x))
            if a.is_zero:
                return legendre(n, x)
            if a == HALF:
                return _lmul(div(rf(Rational(3, 2), n), factorial(add(n, ONE))), chebyshevu(n, x))
            twice = add(mul(Integer(2), a), ONE)
            if not (twice.is_integer is True and twice.is_nonpositive is True):
                # (rf(2*a + 1, n) is 0 for 2*a + 1 = 0, -1, ... and n > -2*a - 1:
                # jacobi(3, -1, -1, 11) was nan, the polynomial is 660; SymPy too)
                return _lmul(div(rf(add(a, ONE), n), rf(twice, n)), gegenbauer(n, add(a, HALF), x))
        if (b == mul(MINUS_ONE, a) and not isinstance(n, Integer) and x != ONE and x != MINUS_ONE
                and x.is_infinite is not True
                and not (n.is_number and x.is_number and not _between_cuts(x))):
            # (Ferrers' function is the one between -1 and 1, infinite at the ends: in SymPy jacobi(4, 3/2,
            # -3/2, -1) is 0, not -5/128, jacobi(n, a, -a, 1) a product of zoo**a, and jacobi(0, 1, -1, x) an error. The polynomial, below, for a degree
            # which is a number)
            half_a = div(a, Integer(2))
            return _lmul(div(gamma(add(n, a, ONE)), gamma(add(n, ONE))), pow(add(ONE, x), half_a),
                         pow(pow(sub(ONE, x), half_a), MINUS_ONE), assoc_legendre(n, mul(MINUS_ONE, a), x))
        if not n.is_Number:
            if n.is_integer is True and x.could_extract_minus_sign():
                # (an integer degree only: no parity otherwise)
                return mul(pow(MINUS_ONE, n), jacobi(n, b, a, mul(MINUS_ONE, x)))
            if x.is_zero:
                from .hyper import hyper
                return _lmul(pow(Integer(2), mul(MINUS_ONE, n)), gamma(add(a, n, ONE)),
                             pow(mul(gamma(add(a, ONE)), factorial(n)), MINUS_ONE),
                             hyper([sub(mul(MINUS_ONE, b), n), mul(MINUS_ONE, n)], [add(a, ONE)], MINUS_ONE))
            if x == ONE:
                return div(rf(add(a, ONE), n), factorial(n))
            if isinstance(x, Infinity) and n.is_positive:
                # the leading coefficient is rf(a + b + n + 1, n)/(2**n*n!), which vanishes when a + b is a
                # negative integer above -2*n - 1 (SymPy raises a ValueError for every integer a + b + 2*n)
                total = add(a, b, n, ONE)
                if total.is_positive is not True and add(a, b).is_integer is True:
                    return None
                return oo if total.is_positive is True else mul(rf(total, n), oo)
            return None
        order = _integer(n)
        if order is None:
            return None
        if order < 0:
            # (as assoc_laguerre; SymPy raises a ValueError)
            return _vanishing_degree(add(a, n, ONE))
        return _as_expr(_jacobi(order, a, b), x)

    def fdiff(self, argindex: int) -> Expr:
        n, a, b, x = self.args
        if argindex == 4:
            return _lmul(HALF, add(a, b, n, ONE), jacobi(sub(n, ONE), add(a, ONE), add(b, ONE), x))
        return DefinedFunction.fdiff(self, argindex)  # SymPy: a Sum, not ported

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        n, a, b, x = self.args
        return jacobi(n, conjugate(a), conjugate(b), conjugate(x)) if _off_cut(n, x) else None

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        value = value_or_zero(lambda options: mpmath.jacobi(*values, **options))
        n, a, b, x = values
        if mpmath.isfinite(value) or mpmath.im(n) != 0 or not mpmath.isint(mpmath.re(n)) or mpmath.re(n) < 0:
            return value
        # mpmath's quotients of gamma functions at their poles: nan for the
        # polynomial jacobi(7, -7, -12, -7) = 5406720, which the sum of
        # binomial(n + a, n - k)*binomial(n + b, k)*((x - 1)/2)**k*((x + 1)/2)**(n - k)
        # gives, as the evaluated function does
        degree = int(mpmath.re(n))
        with working_precision(mpmath.mp.prec + 2*degree + 20):
            total = mpmath.fsum(mpmath.binomial(n + a, degree - k)*mpmath.binomial(n + b, k)
                                * ((x - 1)/2)**k*((x + 1)/2)**(degree - k) for k in range(degree + 1))
        return mpmath.mpc(total)

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


def _nonpositive_integer(value: Expr) -> bool:
    return isinstance(value, Integer) and value.p <= 0


# PORTED FROM SYMPY: sympy/functions/special/polynomials.py:gegenbauer
class Gegenbauer(DefinedFunction):
    """The Gegenbauer polynomial ``gegenbauer(n, a, x)``, unevaluated
    (``gegenbauer`` evaluates)."""

    function_name = 'gegenbauer'
    generic_nseries = True
    nargs = frozenset({3})
    call_nargs = frozenset({3})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from sympy_extras.core.relational import gt
        from sympy_extras.core.logic import true
        from sympy_extras.functions.combinatorial.factorials import rf
        from sympy_extras.functions.elementary.complexes import re
        from sympy_extras.functions.elementary.trigonometric import cos, sec
        from .gamma_functions import gamma
        n, a, x = args
        if n.is_negative and n.is_integer:
            # (an integer degree only: the function of a negative degree which is not an integer is not 0)
            return ZERO
        if a == HALF:
            return legendre(n, x)
        if a == ONE:
            return chebyshevu(n, x)
        if not n.is_Number:
            two_a = mul(Integer(2), a)
            if isinstance(two_a, Rational) and two_a.q == 1 and two_a.p <= 0:
                # (1 - 2*x*t + t**2)**(-a) with 2*a = -m: the closed forms below are quotients of gamma functions
                # at their poles, 0 or nan, where the polynomials of degree n <= m are not 0 (C(0) = 1,
                # C(1) = 2*a*x; SymPy returns 0 for a = -1 and every n). The generating function is a polynomial
                # of degree m in t for an integer a: 0 for n > m.
                if isinstance(a, Rational) and a.q == 1 and add(n, two_a).is_positive:
                    return ZERO
                if n.is_integer is True and x.could_extract_minus_sign():
                    return mul(pow(MINUS_ONE, n), gegenbauer(n, a, mul(MINUS_ONE, x)))
                return None
            if x == MINUS_ONE:
                if gt(re(a), HALF) == true:
                    # the pole of the functions of a noninteger order: the
                    # polynomials have the value (-1)**n*C(n, a, 1) there
                    # (SymPy returns zoo for any symbolic order)
                    from sympy_extras.core.numbers import zoo
                    if n.is_integer is False:
                        return zoo
                    if n.is_integer is True and n.is_nonnegative is True:
                        return div(mul(pow(MINUS_ONE, n), gamma(add(two_a, n))), mul(gamma(two_a), gamma(add(n, ONE))))
                    return None
                return div(_lmul(cos(mul(pi, add(a, n))), sec(mul(pi, a)), gamma(add(two_a, n))),
                           _lmul(gamma(two_a), gamma(add(n, ONE))))
            if n.is_integer is True and x.could_extract_minus_sign():
                # (an integer degree only: no parity otherwise)
                return mul(pow(MINUS_ONE, n), gegenbauer(n, a, mul(MINUS_ONE, x)))
            if x.is_zero:
                return div(_lmul(pow(Integer(2), n), sqrt(pi), gamma(add(a, mul(HALF, n)))),
                           _lmul(gamma(div(sub(ONE, n), Integer(2))), gamma(add(n, ONE)), gamma(a)))
            if x == ONE:
                return div(gamma(add(two_a, n)), mul(gamma(two_a), gamma(add(n, ONE))))
            if isinstance(x, Infinity) and n.is_positive:
                return mul(rf(a, n), oo)
            return None
        order = _integer(n)
        if order is None:
            return None
        return _as_expr(_gegenbauer(order, a), x)

    def fdiff(self, argindex: int) -> Expr:
        n, a, x = self.args
        if argindex == 3:
            return _lmul(Integer(2), a, gegenbauer(sub(n, ONE), add(a, ONE), x))
        return DefinedFunction.fdiff(self, argindex)  # SymPy: a Sum, not ported

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        n, a, x = self.args
        return gegenbauer(n, conjugate(a), conjugate(x)) if _off_cut(n, x) else None

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        n, a, x = values
        if n.imag == 0 and n.real == int(n.real) and 0 <= n.real <= 10000:
            # a polynomial, by its recurrence k*C(k) = 2*x*(k + a - 1)*C(k - 1) - (k + 2*a - 2)*C(k - 2): mpmath's
            # product of a binomial coefficient and a 2F1 is 0 for every degree where 2*a is a nonpositive
            # integer (mpmath.gegenbauer(1, -1, x) is 0, the polynomial is -2*x)
            before, value = mpmath.mpc(0), mpmath.mpc(1)
            for k in range(1, int(n.real) + 1):
                before, value = value, (2*x*(k + a - 1)*value - (k + 2*a - 2)*before)/k
            return value
        order, parameter = as_expr(self.args[0]), as_expr(self.args[1])
        twice = mul(Integer(2), parameter)
        if _nonpositive_integer(add(order, twice)) and not _nonpositive_integer(twice) \
                and not _nonpositive_integer(add(order, ONE)):
            # (a pole of gamma(n + 2*a), over gamma(n + 1)*gamma(2*a): gegenbauer(-1/2, -41/4, -1/2), for which mpmath
            # raises a ValueError after a long search)
            return None
        return mpmath.mpc(mpmath.gegenbauer(n, a, x))

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


def _legendre_below_the_degree(n: int, m: int, x: Expr) -> Optional[Expr]:
    """``assoc_legendre(n, -m, x)`` for ``0 <= n < m``, not a multiple of the
    function of the order ``m`` (which is 0): ``((1 - x)/(1 + x))**(m/2)/m!*
    2F1(-n, n + 1; m + 1; (1 - x)/2)`` (DLMF 14.3.1), a finite sum. SymPy
    raises a ``ValueError``, also for the derivative of
    ``assoc_legendre(n, -1, x)`` at ``n = 1``. The power is written ``(1 -
    x**2)**(m/2)/(1 + x)**m``, as in the other functions."""
    from sympy_extras.functions.combinatorial.factorials import factorial, rf
    if x == MINUS_ONE:
        return zoo
    if x.is_finite is False or isinstance(x, NaN):
        return nan if isinstance(x, NaN) else None
    half = div(sub(ONE, x), Integer(2))
    terms = [mul(rf(Integer(-n), Integer(k)), rf(Integer(n + 1), Integer(k)), pow(half, Integer(k)),
                 div(ONE, mul(rf(Integer(m + 1), Integer(k)), factorial(Integer(k))))) for k in range(n + 1)]
    return mul(pow(sub(ONE, pow(x, Integer(2))), Rational(m, 2)), pow(add(ONE, x), Integer(-m)),
               div(ONE, factorial(Integer(m))), add(*terms))


# PORTED FROM SYMPY: sympy/functions/special/polynomials.py:assoc_legendre
class AssocLegendre(DefinedFunction):
    """The associated Legendre function ``assoc_legendre(n, m, x)``,
    unevaluated (``assoc_legendre`` evaluates)."""

    function_name = 'assoc_legendre'
    generic_nseries = True
    nargs = frozenset({3})
    call_nargs = frozenset({3})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from sympy_extras.functions.combinatorial.factorials import factorial
        from .gamma_functions import gamma
        n, m, x = args
        degree, negated = _integer(n), _integer(mul(MINUS_ONE, m))
        if degree is not None and negated is not None and degree >= 0 and negated > degree:
            return _legendre_below_the_degree(degree, negated, x)
        if m.could_extract_minus_sign() and m.is_integer is True:
            # (an integer order: DLMF 14.9.3 has a term in the function of the second kind for another one,
            # where SymPy's value was wrong, or zoo at a pole of the factorials; an order of unknown
            # integrality is left)
            minus_m = mul(MINUS_ONE, m)
            return _lmul(pow(MINUS_ONE, minus_m), div(factorial(add(m, n)), factorial(sub(n, m))),
                         assoc_legendre(n, minus_m, x))
        if m == ZERO:
            return legendre(n, x)
        if x == ZERO:
            return div(mul(pow(Integer(2), m), sqrt(pi)),
                       mul(gamma(div(sub(sub(ONE, m), n), Integer(2))), gamma(sub(ONE, div(sub(m, n), Integer(2))))))
        nn, mm = _integer(n), _integer(m)
        if nn is not None and mm is not None:
            if nn < 0:
                # DLMF 14.9.5 (SymPy raises a ValueError, and the derivative in x could not be taken at n = 0)
                return assoc_legendre(Integer(-nn - 1), m, x)
            if mm > nn:
                return ZERO  # the derivative of the order m of a polynomial of the degree n
            # SymPy builds the function in a dummy and substitutes x
            from sympy_extras.core.symbol import Dummy
            order = abs(mm)
            dummy = Dummy('x')
            derivative = _as_expr(_derivative(_legendre(nn), order), dummy)
            built = _lmul(pow(MINUS_ONE, Integer(order)), pow(sub(ONE, pow(dummy, Integer(2))), Rational(order, 2)),
                          derivative)
            substituted = built.subs(dummy, x)
            if not isinstance(substituted, Expr):
                raise TypeError("an expression is expected")
            return substituted
        return None

    def fdiff(self, argindex: int) -> Expr:
        n, m, x = self.args
        if argindex == 3:
            return _lmul(div(ONE, sub(pow(x, Integer(2)), ONE)),
                         sub(_lmul(x, n, assoc_legendre(n, m, x)), mul(add(m, n), assoc_legendre(sub(n, ONE), m, x))))
        return DefinedFunction.fdiff(self, argindex)

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        n, m, x = self.args
        # (1 - x**2)**(m/2) and the hypergeometric function in (1 - x)/2 have
        # their cuts on the real axis out of [-1, 1]: conjugate values at
        # conjugate arguments off them, or for a polynomial (SymPy conjugates
        # for any x and keeps the degree: conjugate(assoc_legendre(1, 1, 2)),
        # I*sqrt(3), was assoc_legendre(1, 1, 2) = -I*sqrt(3))
        polynomial = n.is_integer is True and n.is_nonnegative is True and m.is_even is True
        inside = sub(ONE, pow(x, Integer(2))).is_extended_nonnegative is True
        if polynomial or inside or x.is_extended_real is False:
            return assoc_legendre(conjugate(n), conjugate(m), conjugate(x))
        return None

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        # mpmath compares the orders, which must be real where they are
        # (legenp of the complex 1 + 0j raised a TypeError)
        n, m, x = (mpmath.re(v) if mpmath.im(v) == 0 else v for v in values)
        if x == 1 and mpmath.re(m) < 0:
            # (the factor (1 - x)**(-m/2) vanishes; mpmath has inf for a complex m)
            return mpmath.mpc(0)
        return value_or_zero(lambda options: mpmath.legenp(n, m, x, **options))

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


# PORTED FROM SYMPY: sympy/functions/special/polynomials.py:hermite_prob
class HermiteProb(OrthogonalPolynomial):
    """The probabilists' Hermite polynomial ``hermite_prob(n, x)``,
    unevaluated (``hermite_prob`` evaluates)."""

    function_name = 'hermite_prob'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from .gamma_functions import gamma
        n, x = args
        order = _integer(n)
        if order is None:
            if n.is_Number:
                return None
            reflected = _minus_x(hermite_prob, n, x)
            if reflected is not None:
                return reflected
            if x.is_zero:
                # He_n(0) = 2**(-n/2)*H_n(0) (SymPy leaves the power of 2 out)
                return div(mul(pow(Integer(2), div(n, Integer(2))), sqrt(pi)), gamma(div(sub(ONE, n), Integer(2))))
            if isinstance(x, Infinity) and n.is_positive:
                # for a positive order only: the polynomial of order 0 is 1
                # (SymPy returns oo for any symbolic order)
                return oo
            return None
        if order < 0:
            return None  # (as for hermite; SymPy builds a ValueError without raising it)
        return _as_expr(_hermite_prob(order), x)

    def fdiff(self, argindex: int) -> Expr:
        n, x = self.args
        if argindex == 2:
            return mul(n, hermite_prob(sub(n, ONE), x))
        return DefinedFunction.fdiff(self, argindex)

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        """The generic expansion, but the Taylor series in the argument
        where that is not meromorphic (:func:`_taylor_in_the_argument`)."""
        found = _taylor_in_the_argument(self, x, n, logx, cdir)
        if found is not None:
            return found
        return DefinedFunction._eval_nseries(self, x, n, logx, cdir)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        n, x = values
        return mpmath.mpc(2**(-n/2)*value_or_zero(lambda options: mpmath.hermite(n, x/mpmath.sqrt(2), **options)))


def jacobi(n: ExprLike, a: ExprLike, b: ExprLike, x: ExprLike) -> Expr:
    """``jacobi(n, a, b, x)``, evaluated."""
    return Jacobi.apply(to_expr(n), to_expr(a), to_expr(b), to_expr(x))


def gegenbauer(n: ExprLike, a: ExprLike, x: ExprLike) -> Expr:
    """``gegenbauer(n, a, x)``, evaluated."""
    return Gegenbauer.apply(to_expr(n), to_expr(a), to_expr(x))


def assoc_legendre(n: ExprLike, m: ExprLike, x: ExprLike) -> Expr:
    """``assoc_legendre(n, m, x)``, evaluated."""
    return AssocLegendre.apply(to_expr(n), to_expr(m), to_expr(x))


def hermite_prob(n: ExprLike, x: ExprLike) -> Expr:
    """``hermite_prob(n, x)``, evaluated."""
    return HermiteProb.apply(to_expr(n), to_expr(x))



def _check_root_index(n: Expr, k: Expr) -> None:
    from sympy_extras.core.logic import true
    from sympy_extras.core.relational import le, lt
    if not (le(ZERO, k) == true and lt(k, n) == true):
        raise ValueError("must have 0 <= k < n, got k = %s and n = %s" % (k, n))


# PORTED FROM SYMPY: sympy/functions/special/polynomials.py:chebyshevt_root
def chebyshevt_root(n: ExprLike, k: ExprLike) -> Expr:
    """The ``k``-th root of ``chebyshevt(n, x)``, ``cos(pi*(2*k + 1)/(2*n))``
    (SymPy's class always evaluates: a function here)."""
    from sympy_extras.functions.elementary.trigonometric import cos
    nn, kk = to_expr(n), to_expr(k)
    _check_root_index(nn, kk)
    return cos(div(mul(pi, add(mul(Integer(2), kk), ONE)), mul(Integer(2), nn)))


# PORTED FROM SYMPY: sympy/functions/special/polynomials.py:chebyshevu_root
def chebyshevu_root(n: ExprLike, k: ExprLike) -> Expr:
    """The ``k``-th root of ``chebyshevu(n, x)``, ``cos(pi*(k + 1)/(n + 1))``."""
    from sympy_extras.functions.elementary.trigonometric import cos
    nn, kk = to_expr(n), to_expr(k)
    _check_root_index(nn, kk)
    return cos(div(mul(pi, add(kk, ONE)), add(nn, ONE)))


# PORTED FROM SYMPY: sympy/functions/special/polynomials.py:jacobi_normalized
def jacobi_normalized(n: ExprLike, a: ExprLike, b: ExprLike, x: ExprLike) -> Expr:
    """The Jacobi polynomial divided by the square root of its norm."""
    from sympy_extras.functions.combinatorial.factorials import factorial
    from .gamma_functions import gamma
    nn, aa, bb = to_expr(n), to_expr(a), to_expr(b)
    factor = div(div(mul(pow(Integer(2), add(aa, bb, ONE)), mul(gamma(add(nn, aa, ONE)), gamma(add(nn, bb, ONE)))),
                     add(mul(Integer(2), nn), aa, bb, ONE)),
                 mul(factorial(nn), gamma(add(nn, aa, bb, ONE))))
    return div(jacobi(nn, aa, bb, x), sqrt(factor))
