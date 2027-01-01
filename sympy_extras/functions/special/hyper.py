"""The generalised hypergeometric function and the Meijer G-function on
the typed core: ``Hyper``, ``MeijerG`` (the nodes) and ``hyper``,
``meijerg`` (building them as SymPy's constructors do).

Ported from SymPy's ``sympy.functions.special.hyper``. The parameters are
lists, so the nodes are expressions of their own (not
``DefinedFunction``, whose arguments are expressions) with the
parameter lists as ``Tuple`` arguments, as in SymPy. ``hyper`` cancels
the parameters common to ``ap`` and ``bq`` and orders them (SymPy's
``hyper.__new__``); ``meijerg`` orders its four lists and refuses
infinite parameters and an ``a_i - b_j`` that is a positive integer.
Both have the derivative in the argument (``Derivative`` when a
parameter depends on the variable: SymPy's derivatives in the
parameters are not available either), mpmath values, and ``hyper`` its
radius of convergence; ``meijerg`` its quantities ``nu``, ``delta`` and
``get_period`` of the integration theorems. Not ported: ``hyperexpand``, the series,
``convergence_statement`` and the polar arguments. Appell's ``appellf1``
(a function of the core, its parameters being plain arguments) is here
too.

Not from SymPy: the series and leading terms of ``meijerg`` at ``0`` and
infinity (the residues of its Mellin-Barnes integral, with logarithms at
the poles of higher order, and the exponentially small expansion of
``G^{q,0}_{p,q}``) and of ``hyper`` at infinity, in
:mod:`._meijerg_expansions`; the values of both by the Mellin-Barnes
integral where mpmath's series fail, in :mod:`._meijerg_numeric`.

Examples
========

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions.special.hyper import hyper, meijerg
>>> a, b, c, z = Symbol('a'), Symbol('b'), Symbol('c'), Symbol('z')
>>> hyper((b, a), (c,), z), hyper((a, c), (c,), z), hyper((a, b), (c,), z).diff(z)
(hyper((a, b), (c,), z), hyper((a,), (), z), a*b*hyper((a + 1, b + 1), (c + 1,), z)/c)
>>> hyper((a, b), (c,), z).radius_of_convergence, meijerg((a,), (b,), (c,), (), z)
(1, meijerg(((a,), (b,)), ((c,), ()), z))
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/functions/special/hyper.py (hyper, meijerg, _prep_tuple,
# TupleParametersBase._eval_derivative, meijerg.nu, delta, get_period), sympy/core/function.py
# (Function._eval_nseries, the asymptotic branch) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed expression nodes with the parameter lists as fields,
# strict typing; hyperexpand, the series, convergence_statement, the
# polar arguments and appellf1 not ported.
# ---------------------------------------------------------------------

from __future__ import annotations

from collections import Counter
from typing import Callable, Final, Optional, Sequence, Union

import mpmath

from sympy_extras.core._precision import working_precision

from sympy_extras.core.add import Add, add, sub
from sympy_extras.core.basic import Basic, NodePrinter
from sympy_extras.core.containers import Tuple
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.logic import Boolean
from sympy_extras.core.mul import div, mul
from sympy_extras.core.numbers import ComplexInfinity, Infinity, Integer, NegativeInfinity, Rational, nan, oo, zoo
from sympy_extras.core.sorting import ClassKey, default_sort_key
from sympy_extras.core.symbol import Symbol

from ._hyper_at_one import Expansion as _Expansion, frobenius_at_one

__all__ = ['Hyper', 'MeijerG', 'AppellF1', 'hyper', 'meijerg', 'appellf1']

Parameters = Union[Tuple, Sequence[ExprLike]]
ONE = Integer(1)


def _parameters(p: Parameters) -> tuple[Expr, ...]:
    items: Sequence[Union[Basic, ExprLike]] = p.args if isinstance(p, Tuple) else p
    result: list[Expr] = []
    for item in items:
        if isinstance(item, Basic) and not isinstance(item, Expr):
            raise TypeError("the parameters are expressions, not %s" % (item,))
        result.append(item if isinstance(item, Expr) else to_expr(item))
    return tuple(result)


def _ordered(p: Sequence[Expr]) -> tuple[Expr, ...]:
    return tuple(sorted(p, key=default_sort_key))


def Limit_() -> type:
    from sympy_extras.core.limits import Limit
    return Limit


def _depends(parameters: Sequence[Expr], s: Symbol) -> bool:
    return any(s in a.free_symbols for a in parameters)


def _numeric_list(parameters: Sequence[Expr], prec: int) -> Optional[list[mpmath.mpc]]:
    """The values of the parameters, the real ones as mpmath reals (the
    bug: mpmath's ``meijerg`` compares its parameters with integers to
    find the poles, which raises ``TypeError`` on complex numbers, so the
    G-functions with half-integer parameters had no value)."""
    from sympy_extras.core.evalf import numeric_value
    values: list[mpmath.mpc] = []
    for a in parameters:
        value = numeric_value(a, prec)
        if value is None:
            return None
        values.append(mpmath.mpf(value.real) if value.imag == 0 else value)
    return values


#: the degree up to which a terminating series is summed exactly
_EXACT_DEGREE = 1000

#: the size, in bits below the first term 1, under which a value of the
#: series which keeps shrinking as the precision grows is zero (that of
#: :func:`~sympy_extras.functions._numeric_zeros.value_or_zero`)
_ZERO_BITS = 1000


def _parts_agree(a: mpmath.mpc, b: mpmath.mpc, bits: int) -> bool:
    """Whether the real parts and the imaginary parts of ``a`` and ``b``
    agree to ``bits`` bits relative to the modulus of ``b``."""
    size = mpmath.ldexp(abs(b), -bits)
    return bool(mpmath.fabs(mpmath.re(a) - mpmath.re(b)) <= size and mpmath.fabs(mpmath.im(a) - mpmath.im(b)) <= size)


def _exact_terminating_value(ap: Sequence[Expr], bq: Sequence[Expr], z: Expr) -> Optional[tuple[int, int]]:
    """The numerator and the denominator of the polynomial ``hyper(ap, bq,
    z)`` with rational parameters, an upper one ``-m`` (the least such
    ``m``, up to a bound), and a rational argument; ``None`` for others,
    and when a lower parameter is an integer from ``-m + 1`` to 0, where a
    term is ``1/0`` (for one below, every term up to ``z**m`` is defined).

    mpmath has no value where the terms cancel: ``hyper((-3, -3/2),
    (-1/2,), -1)`` is exactly 0."""
    upper = [a.as_fraction() for a in ap if isinstance(a, Rational)]
    lower = [b.as_fraction() for b in bq if isinstance(b, Rational)]
    if len(upper) != len(ap) or len(lower) != len(bq) or not isinstance(z, Rational):
        return None
    degrees = [-a.numerator for a in upper if a.denominator == 1 and a <= 0]
    if not degrees or min(degrees) > _EXACT_DEGREE:
        return None
    degree = min(degrees)
    if any(b.denominator == 1 and -degree < b <= 0 for b in lower):
        return None
    x = z.as_fraction()
    numerator, denominator = 1, 1
    for k in range(degree - 1, -1, -1):
        # 1 + t_0*(1 + t_1*(1 + ...)), t_k the quotient of the terms k + 1 and k
        p, q = x.numerator, x.denominator*(k + 1)
        for a in upper:
            p, q = p*(a.numerator + k*a.denominator), q*a.denominator
        for b in lower:
            p, q = p*b.denominator, q*(b.numerator + k*b.denominator)
        numerator, denominator = denominator*q + p*numerator, denominator*q
    return numerator, denominator


def _series_at_one(ap: Sequence[Expr], bq: Sequence[Expr], prec: int) -> Optional[mpmath.mpc]:
    """The sum of the series ``hyper(ap, bq, 1)`` for ``p = q + 1``,
    rational parameters (none a nonpositive integer) and a positive
    excess ``sum(bq) - sum(ap)``, with ``prec`` bits: a sum of quotients
    of gamma functions, ``C*prod(gamma(n + a))/(prod(gamma(n + b))*n!)``,
    whose first terms are added and whose tail is the asymptotic
    expansion of the terms in powers of ``1/n`` summed with Hurwitz zeta
    functions (:func:`sympy_extras.concrete._evalf.gamma_quotient_sum`);
    ``None`` for other functions or when that sum fails.

    mpmath sums the series at 1 by extrapolation, which takes minutes at
    50 digits when the excess is small: 164 s for Watson's ``hyper((1/2,
    3/4, 2/5), (9/8, 4/5), 1)`` of the excess ``11/40``, 0.3 s this way
    (noon round, task SF)."""
    from sympy_extras.concrete._evalf import gamma_quotient_sum
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.functions.special.gamma_functions import gamma
    if len(ap) != len(bq) + 1 or any(_nonpositive_integer(c) for c in list(ap) + list(bq)):
        return None
    if not all(isinstance(c, Rational) for c in list(ap) + list(bq)):
        with working_precision(prec + 64):
            upper, lower = _numeric_list(ap, prec + 64), _numeric_list(bq, prec + 64)
        if upper is None or lower is None:
            return None
        return _numeric_series_at_one(upper, lower, prec)
    if sub(add(*bq), add(*ap)).is_positive is not True:
        return None
    n = Dummy('n', integer=True, nonnegative=True)
    constant = div(mul(*[gamma(b) for b in bq]), mul(*[gamma(a) for a in ap]))
    term = div(mul(constant, *[gamma(add(n, a)) for a in ap]), mul(gamma(add(n, ONE)), *[gamma(add(n, b)) for b in bq]))
    try:
        return gamma_quotient_sum(term, n, 0, prec)
    except (ValueError, ZeroDivisionError, ArithmeticError):
        return None


def _numeric_series_at_one(ap: list[mpmath.mpc], bq: list[mpmath.mpc], prec: int) -> Optional[mpmath.mpc]:
    """:func:`_series_at_one` for numerical parameters (complex ones):
    the terms ``t_n`` before ``N`` added, and after it ``t_n =
    C*n**(-s - 1)*exp(sum(c_k/n**k))`` by Stirling's series of the
    logarithms of the gamma functions ([DLMF]_ 5.11.8, ``log(gamma(n +
    h)) = (n + h - 1/2)*log(n) - n + log(2*pi)/2 + sum((-1)**(k + 1)*
    B_(k + 1)(h)/(k*(k + 1)*n**k))``), ``s`` the excess and ``C =
    prod(gamma(b))/prod(gamma(a))``, the powers of ``1/n`` summed with
    Hurwitz zeta functions: ``sum(d_k*zeta(s + 1 + k, N))``. The series is
    asymptotic; ``N`` is taken so that its terms fall below the
    precision before they grow (``None`` when they do not, or when a
    parameter is a nonpositive integer or the excess has no positive
    real part).

    mpmath took 235 s at 50 digits for ``hyper((1/2 + I, 2/3, 3/4), (1,
    17/12), 1)`` (noon round, task SF).

    .. [DLMF] NIST Digital Library of Mathematical Functions, 5.11.8."""
    order = prec//3 + 24
    reach = int(max(abs(c) for c in ap + bq + [mpmath.mpc(1)])) + 1
    if reach > 1000:
        # (as many terms added one by one: mpmath's extrapolation)
        return None
    # (the Bernoulli polynomials B_(k + 1)(h) grow like h**(k + 1) and cancel in the coefficients: bits for them)
    wp = prec + 60 + order*(reach.bit_length() + 1)
    with working_precision(wp):
        excess = mpmath.fsum(bq) - mpmath.fsum(ap)
        if mpmath.re(excess) <= 0 or any(mpmath.isint(c) and mpmath.re(c) <= 0 for c in ap + bq):
            return None
        first = reach + order + 8
        logarithm = [mpmath.mpc(0)]*(order + 1)
        for k in range(1, order + 1):
            total = mpmath.fsum(mpmath.bernpoly(k + 1, a) for a in ap) \
                - mpmath.fsum(mpmath.bernpoly(k + 1, b) for b in bq) - mpmath.bernpoly(k + 1, 1)
            logarithm[k] = (-1)**(k + 1)*total/(k*(k + 1))
        coefficients = [mpmath.mpc(1)] + [mpmath.mpc(0)]*order
        for k in range(1, order + 1):
            coefficients[k] = mpmath.fsum(m*logarithm[m]*coefficients[k - m] for m in range(1, k + 1))/k
        eps = mpmath.ldexp(1, -prec - 8)
        for _ in range(3):
            # (the terms of the expansion grow like k!/(2*pi*N)**k times exp(2*pi*|im(a)|): N doubled when they
            # grow before they are small)
            tail = mpmath.mpc(0)
            smallest: Optional[mpmath.mpf] = None
            for k in range(order + 1):
                piece = coefficients[k]*mpmath.zeta(excess + 1 + k, first)
                size = abs(piece)
                if smallest is not None and size > 4*smallest:
                    break
                tail += piece
                smallest = size if smallest is None else min(smallest, size)
            if smallest is not None and smallest <= eps*abs(tail):
                constant = mpmath.fprod(mpmath.gamma(b) for b in bq)/mpmath.fprod(mpmath.gamma(a) for a in ap)
                head, term = mpmath.mpc(0), mpmath.mpc(1)
                for n in range(first):
                    head += term
                    term *= mpmath.fprod(a + n for a in ap)/(mpmath.fprod(b + n for b in bq)*(n + 1))
                return mpmath.mpc(head + constant*tail)
            first *= 2
        return None


# PORTED FROM SYMPY: sympy/core/function.py:Function._eval_nseries (the branch of an argument going to an infinity)
def _asymptotic_nseries(name: str, parameters: Sequence[Expr], z: Expr, rebuild: Callable[[Expr], Expr],
                        x: Symbol, n: int, logx: Optional[Expr]) -> Expr:
    """SymPy's generic expansion of ``hyper`` and ``meijerg`` (``rebuild``
    puts the argument back) when an argument goes to an infinity: the
    leading terms going to an infinity call ``_eval_aseries``, which these
    classes do not have (``PoleError``, as SymPy raises); otherwise (the
    argument grows like ``log(x)``, ``logx`` standing for it) the
    expansion around the logarithmic term, ``f(a0 + p)`` expanded in ``p``
    with ``p`` the rest of the series of the argument."""
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.core.limits import limit
    from sympy_extras.core.numbers import NaN
    from sympy_extras.core.order import Order, order
    from sympy_extras.core.symbol import Dummy
    zero = Integer(0)
    args = list(parameters) + [z]
    a0 = [limit(a.as_leading_term(x, logx=logx), x, zero) for a in args]
    if any(t.has(Infinity, NegativeInfinity, ComplexInfinity, NaN) or isinstance(t, (Infinity, NegativeInfinity,
                                                                                     ComplexInfinity, NaN))
           for t in a0):
        points = ', '.join(str(limit(a, x, zero)) for a in args)
        raise PoleError('Asymptotic expansion of %s around [%s] is not implemented.' % (name, points))
    if any(x in a.free_symbols for a in parameters):
        # SymPy expands in one argument only
        raise NotImplementedError('the parameters of %s depend on %s' % (name, x))
    series = z._eval_nseries(x, n, logx, zero)
    rest = series - a0[-1]
    if not rest.has(x):
        return rebuild(a0[-1])
    p = Dummy('p')
    s = rebuild(a0[-1] + p)._eval_nseries(p, n, logx, zero)
    o = s.getO()
    terms = s.removeO()
    expanded = terms.subs(p, rest)
    assert isinstance(expanded, Expr)
    if o is None:
        return expanded.expand()
    assert isinstance(o, Order)
    big = o.expr.subs(p, rest)
    assert isinstance(big, Expr)
    return expanded.expand() + order(big, x)


class _Confluence:
    """The limit of a hypergeometric function with parameters tending to
    ``+oo`` (:meth:`Hyper._confluence`): the limits of the other upper and
    lower parameters, ``growth = z*prod(A)/prod(B)`` and its limit ``w``."""

    def __init__(self, upper: list[Expr], lower: list[Expr], growth: Expr, w: Expr,
                 infinite_upper: list[Expr], infinite_lower: list[Expr]) -> None:
        self.upper: Final[list[Expr]] = upper
        self.lower: Final[list[Expr]] = lower
        self.growth: Final[Expr] = growth
        self.w: Final[Expr] = w
        #: the parameters ``A`` and ``B`` as given
        self.infinite_upper: Final[list[Expr]] = infinite_upper
        self.infinite_lower: Final[list[Expr]] = infinite_lower


def _has_polar(e: Expr) -> bool:
    """Whether ``e`` has numbers of the Riemann surface of the logarithm."""
    from sympy_extras.functions.elementary.complexes import PolarLift
    from sympy_extras.functions.elementary.exponential import ExpPolar
    return e.has(ExpPolar, PolarLift)


def _parameter_derivative(node: Hyper, s: Symbol, point: Expr) -> Optional[Expr]:
    """The derivative of ``hyper(ap, bq, z)`` in ``s`` at ``s = point``
    when only one upper parameter ``a(s)`` depends on ``s`` and it is a
    nonpositive integer ``-m`` at the point (the function is a polynomial
    there), ``None`` otherwise.

    With ``F = sum((a)_k*C_k)``, ``C_k = prod((a_i)_k)*z**k/(prod((b)_k)*k!)``
    over the other parameters: the derivative of ``(a)_k = prod(a + i, i
    < k)`` at ``a = -m`` is ``(-m)_k*sum(1/(i - m), i < k)`` for ``k <=
    m`` (differences of harmonic numbers) and, for ``k > m``, the product
    without its factor ``a + m``, ``(-1)**m*m!*(k - m - 1)!``. The first
    are a finite sum, the second the series

    ``(-1)**m*m!*C_(m+1)*hyper([1, 1] + [a_i + m + 1], [m + 2] + [b + m + 1], z)``

    which is written in closed form when it has one. It has the
    convergence of the function: asked are ``p <= q``, or ``p = q + 1``
    with ``|z| < 1``, and lower parameters which are not nonpositive
    integers."""
    from sympy_extras.functions.combinatorial.factorials import factorial, rf
    from sympy_extras.functions.elementary.complexes import abs_
    from sympy_extras.simplify.hyperexpand import hyperexpand
    z = node.argument
    if s in z.free_symbols or any(s in b.free_symbols for b in node.bq):
        return None
    moving = [a for a in node.ap if s in a.free_symbols]
    if len(moving) != 1:
        return None
    others = list(node.ap)
    others.remove(moving[0])
    at = moving[0].subs(s, point)
    slope = as_expr(moving[0].diff(s).subs(s, point))
    if not isinstance(at, Integer) or at.p > 0 or at.p < -64 or slope.is_finite is not True:
        return None
    if any(not (b.is_integer is False or b.is_positive is True) for b in node.bq):
        return None
    p, q = len(node.ap), len(node.bq)
    # (another upper parameter which is a nonpositive integer: polynomials in z)
    terminating = any(isinstance(a, Integer) and a.p <= 0 for a in others)
    if not terminating and (p > q + 1 or (p == q + 1 and (ONE - abs_(z)).is_positive is not True)):
        return None
    m = -at.p

    def term(k: int) -> Expr:
        """``C_k``."""
        return div(mul(*[rf(a, Integer(k)) for a in others], z**k),
                   mul(*[rf(b, Integer(k)) for b in node.bq], factorial(Integer(k))))

    total: list[Expr] = []
    for k in range(1, m + 1):
        harmonic = add(*[Rational(1, i - m) for i in range(k)])
        total.append(mul(rf(at, Integer(k)), harmonic, term(k)))
    shift = Integer(m + 1)
    if term(m + 1).is_zero is True:
        # the other parameter ends the series at a degree which is at most m
        value = mul(slope, add(*total))
        return None if value.has(nan, zoo, oo) else value
    tail = hyper([ONE, ONE] + [add(a, shift) for a in others], [Integer(m + 2)] + [add(b, shift) for b in node.bq], z)
    closed = hyperexpand(tail)
    if not _has_polar(closed):
        # (a closed form on another sheet, expint(1, -2*exp_polar(I*pi)) at z = -2, is right with the
        # I*pi terms beside it and evaluates wrongly: the series is kept)
        tail = closed
    total.append(mul(Integer(-1)**m, factorial(Integer(m)), term(m + 1), tail))
    value = mul(slope, add(*total))
    return None if value.has(nan, zoo, oo) else value


def _with_parameter_derivatives(e: Expr) -> Expr:
    """``e`` with the first derivatives of hypergeometric functions in a
    parameter at a point, ``Subs(Derivative(hyper(...), xi), xi, x0)``,
    evaluated where :func:`_parameter_derivative` does: the limit of
    ``(hyper((x - 2,), (3,), 1/2) - 11/16)/x`` at 0 was this unevaluated
    node."""
    from sympy_extras.core.function import Derivative, Subs
    rules: dict[Basic, Basic] = {}
    for node in e.atoms(Subs):
        if not isinstance(node, Subs) or len(node.variables) != 1:
            continue
        inner = node.expr
        if not isinstance(inner, Derivative) or not isinstance(inner.expr, Hyper):
            continue
        if inner.variable_orders != ((node.variables[0], ONE),):
            continue
        value = _parameter_derivative(inner.expr, node.variables[0], node.point[0])
        if value is not None:
            rules[node] = value
    return as_expr(e._xreplace_evaluated(rules)) if rules else e


def _nonpositive_integer(e: Expr) -> bool:
    return isinstance(e, Integer) and e.p <= 0


def _reciprocal_gamma(e: Expr) -> Expr:
    """``1/gamma(e)``, which is 0 at the poles of the gamma function."""
    from sympy_extras.functions.special.gamma_functions import gamma
    return Integer(0) if _nonpositive_integer(e) else div(ONE, gamma(e))


def _cancelled(ap: Sequence[Expr], bq: Sequence[Expr]) -> tuple[list[Expr], list[Expr]]:
    """The parameters without those common to the two lists (but for the
    nonpositive integers, at which the series ends, as in :func:`hyper`)."""
    upper = list(ap)
    lower: list[Expr] = []
    for b in bq:
        if b in upper and not _nonpositive_integer(b):
            upper.remove(b)
        else:
            lower.append(b)
    return upper, lower


#: the values at 1 which were asked (the closed forms are searched within a time, once)
_UNIT_VALUES: Final[dict[tuple[tuple[Expr, ...], tuple[Expr, ...]], Expr]] = {}


def _unit_value(ap: Sequence[Expr], bq: Sequence[Expr]) -> Expr:
    """``hyper(ap, bq, 1)`` for ``p = q + 1`` and a positive excess: by
    Gauss's theorem for a 2F1, in the closed form of ``hyperexpand`` when
    it has one with the value of the series, else the node at 1."""
    key = (tuple(ap), tuple(bq))
    known = _UNIT_VALUES.get(key)
    if known is None:
        if len(_UNIT_VALUES) > 1024:
            _UNIT_VALUES.clear()
        known = _unit_value_uncached(ap, bq)
        _UNIT_VALUES[key] = known
    return known


def _unit_value_uncached(ap: Sequence[Expr], bq: Sequence[Expr]) -> Expr:
    from sympy_extras._numeric import reliable_complex
    from sympy_extras._timeout import attempt
    from sympy_extras.functions.special.gamma_functions import gamma
    if any(a.is_zero is True for a in ap):
        return ONE
    ap, bq = _cancelled(ap, bq)
    if len(ap) == 1:
        # (1 - z)**(-a) with a < 0
        return Integer(0)
    if len(ap) == 2 and len(bq) == 1:
        a, b = ap
        c = bq[0]
        gauss = mul(gamma(c), gamma(sub(c, add(a, b))), _reciprocal_gamma(sub(c, a)), _reciprocal_gamma(sub(c, b)))
        # (a quotient of gamma functions which is a rational number as this number: gamma(2/3)/gamma(5/3))
        from sympy_extras.simplify.gammasimp import gammasimp
        simpler = gammasimp(gauss)
        return simpler if isinstance(simpler, Rational) else gauss
    from sympy_extras.simplify.hyperexpand import hyperexpand
    node = Hyper(ap, bq, ONE)
    polynomial = node.terminating_value()
    if polynomial is not None:
        return polynomial
    # (within a time: the plans of hyperexpand between parameters far apart take 4 s each, and find nothing)
    value = attempt(lambda: hyperexpand(node), 1.5, native=True)
    if value is None or value == node or value.atoms(Hyper) or value.atoms(MeijerG) or value.has(nan, zoo, oo, -oo) \
            or _has_polar(value):
        return node
    # (within a time: mpmath sums the series at 1 by extrapolation)
    number = attempt(lambda: reliable_complex(node, 20), 3.0, native=True)
    other = attempt(lambda: reliable_complex(value, 20), 3.0, native=True)
    if number is None or other is None or abs(number - other) > 1e-12*(1 + abs(number)):
        return node
    return value


def _ceiling(n: Rational) -> int:
    return -((-n.p)//n.q)


def _gauss_at_one(a: Expr, b: Expr, c: Expr, w: Expr, n: Rational) -> Optional[_Expansion]:
    """The terms of the exponents below ``n`` of the expansion of
    ``hyper((a, b), (c,), 1 - w)`` at ``w = 0`` (:meth:`Hyper.expansion_at_one`),
    ``a`` and ``b`` no nonpositive integers."""
    from sympy_extras.functions.combinatorial.factorials import factorial, rf
    from sympy_extras.functions.elementary.exponential import log
    from sympy_extras.functions.special.gamma_functions import digamma, gamma
    s = sub(c, add(a, b))
    top = _ceiling(n)
    terms: list[Expr] = []
    if s.is_integer is False:
        # DLMF 15.8.4 (the connection formula between the solutions at 0 and at 1)
        regular = _unit_value([a, b], [c]) if s.is_positive is True else \
            mul(gamma(c), gamma(s), _reciprocal_gamma(sub(c, a)), _reciprocal_gamma(sub(c, b)))
        singular = div(mul(gamma(c), gamma(-s)), mul(gamma(a), gamma(b)))
        for k in range(top):
            index = Integer(k)
            terms.append(mul(regular, rf(a, index), rf(b, index), w**k, div(ONE, mul(rf(sub(ONE, s), index), factorial(index)))))
        for k in range(65):
            fits = sub(n, add(s, Integer(k))).is_positive
            if fits is None:
                return None
            if not fits:
                return _Expansion(add(*terms), False)
            index = Integer(k)
            terms.append(mul(singular, rf(sub(c, a), index), rf(sub(c, b), index), w**add(s, index),
                             div(ONE, mul(rf(add(ONE, s), index), factorial(index)))))
        return None
    if not isinstance(s, Integer):
        return None
    m = s.p
    if m < 0:
        # Euler's transformation: (1 - z)**s*hyper((c - a, c - b), (c,), z), of the excess -s
        first, second = sub(c, a), sub(c, b)
        if _nonpositive_integer(first) or _nonpositive_integer(second):
            polynomial = Hyper((first, second), (c,), sub(ONE, w)).terminating_value()
            return None if polynomial is None else _Expansion(mul(w**m, polynomial).expand(), False)
        inner = _gauss_at_one(first, second, c, w, Rational(n.p - m*n.q, n.q))
        return None if inner is None else _Expansion(mul(w**m, inner.terms).expand(), inner.logarithmic)
    # DLMF 15.8.10: the excess is the integer m >= 0
    start = div(gamma(c), mul(gamma(add(a, s)), gamma(add(b, s))))
    for k in range(min(m, top)):
        index = Integer(k)
        terms.append(mul(start, rf(a, index), rf(b, index), factorial(Integer(m - k - 1)), (-w)**k, div(ONE, factorial(index))))
    coefficient = div(gamma(c), mul(gamma(a), gamma(b)))
    for k in range(top - m):
        index = Integer(k)
        bracket = add(log(w), -digamma(Integer(k + 1)), -digamma(Integer(k + m + 1)), digamma(add(a, Integer(k + m))),
                      digamma(add(b, Integer(k + m))))
        terms.append(mul(Integer(-(-1)**m), coefficient, rf(add(a, s), index), rf(add(b, s), index), w**(m + k), bracket,
                         div(ONE, mul(factorial(index), factorial(Integer(k + m))))))
    return _Expansion(add(*terms), True)


# PORTED FROM SYMPY: sympy/functions/special/hyper.py:hyper
class Hyper(Expr):
    """The generalised hypergeometric function ``hyper(ap, bq, z)``, the
    node as given (``hyper`` cancels and orders the parameters)."""

    __slots__ = ('_ap', '_bq', '_z')
    #: SymPy's class is a Function
    is_Function = True

    def __init__(self, ap: Parameters, bq: Parameters, z: ExprLike) -> None:
        self._ap: Final[tuple[Expr, ...]] = _parameters(ap)
        self._bq: Final[tuple[Expr, ...]] = _parameters(bq)
        self._z: Final[Expr] = to_expr(z)
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (Tuple(*self._ap), Tuple(*self._bq), self._z)

    # PORTED FROM SYMPY: sympy/functions/special/hyper.py:hyper._eval_nseries
    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        """The power series in the argument when it is ``x`` itself, else
        the generic expansion of functions, hyperexpanded."""
        from sympy_extras.core.function import _generic_function_nseries
        from sympy_extras.core.limits import limit
        from sympy_extras.core.order import order
        from sympy_extras.functions.combinatorial.factorials import factorial, rf
        from sympy_extras.simplify.hyperexpand import hyperexpand
        arg = self.argument
        x0 = limit(arg, x, Integer(0))
        if _depends(self.ap + self.bq, x) and not self._analytic_in_parameters(x, x0):
            # not SymPy's: the expansion by the derivatives at x = 0 is that of a function analytic there,
            # and the function at x = 0 is not its limit at a pole of a lower parameter
            confluent = self._confluent_nseries(x, n, logx, cdir)
            if confluent is not None:
                return confluent
            raise NotImplementedError('hyper has no series at these parameters')
        if not _depends(self.ap + self.bq, x) and self._singular_at(x0):
            # not SymPy's: the expansion by the derivatives at the singular point 1 (hyper((1, 1), (3,), 1 + x)
            # was 2 + zoo*x + O(x**2)); that of the closed form, from below
            from sympy_extras.core.coreerrors import PoleError
            from sympy_extras.functions.special.elliptic_integrals import EllipticE, EllipticK
            closed = hyperexpand(self)
            if not (self._distance_from_one(x, logx, cdir) is None or closed.atoms(Hyper) or closed.atoms(MeijerG)
                    or closed.has(nan, zoo) or _has_polar(closed) or closed.has(EllipticK, EllipticE)):
                try:
                    return closed._eval_nseries(x, n, logx, cdir)
                except (NotImplementedError, PoleError, ValueError):
                    pass
            # the terms of the expansion at 1 which are known, to the order asked or not at all (the value
            # at 1 with an order term for the rest was once given: where the value cancels, the limit of
            # (hyper((1/3, 1/2), (2,), x) - value)/(1 - x) was then taken for 0; it is minus the derivative)
            expansion = self._nseries_at_one(x, n, logx, cdir)
            if expansion is None:
                raise NotImplementedError('hyper has no series at the singular point 1')
            return expansion
        if not (arg == x and x0 == 0):
            from sympy_extras.core.coreerrors import PoleError
            try:
                generic = _generic_function_nseries(self, x, n, logx, cdir)
            except PoleError:
                # not SymPy's (nan): an argument tending to 0 with no value at 0, x*log(x), whose terms
                # are put into the series one by one (sympy/sympy#32178 HH4)
                from sympy_extras.core.function import _composed_nseries
                composed = None if _depends(self.ap + self.bq, x) or x0 != 0 else \
                    _composed_nseries(self, x, n, logx, cdir)
                if composed is None:
                    raise
                return hyperexpand(composed)
            if generic is None and not _depends(self.ap + self.bq, x) and x0.is_infinite is True:
                # not SymPy's (PoleError): the asymptotic expansions at infinity
                from ._meijerg_expansions import hyper_expansion_at_infinity
                generic = hyper_expansion_at_infinity(self.ap, self.bq, arg, x, n, logx, cdir)
                if generic is not None:
                    return generic
            if generic is None:
                ap, bq = self.ap, self.bq
                generic = _asymptotic_nseries('hyper', ap + bq, arg, lambda w: Hyper(ap, bq, w), x, n, logx)
            evaluated = _with_parameter_derivatives(generic)
            with_derivatives = evaluated != generic
            generic = evaluated
            expanded = hyperexpand(generic)
            # a closed form in a parameter with a removable singularity at x = 0 ((2**(xi + 1) - 2)/xi
            # in the derivatives of hyper((x + 1, 1), (2,), 1/2), whose series was nan) is not taken
            if _depends(self.ap + self.bq, x) and expanded.has(nan, zoo):
                return generic
            if with_derivatives and _has_polar(expanded) and not _has_polar(generic):
                # function by function, without those whose closed form is on another sheet
                rules: dict[Basic, Basic] = {}
                for h in generic.atoms(Hyper):
                    if isinstance(h, Hyper):
                        closed = hyperexpand(h)
                        if not _has_polar(closed):
                            rules[h] = closed
                return as_expr(generic._xreplace_evaluated(rules)) if rules else generic
            return expanded
        terms: list[Expr] = []
        for i in range(n):
            num = mul(*[rf(a, Integer(i)) for a in self.ap])
            den = mul(*[rf(b, Integer(i)) for b in self.bq])
            terms.append(num / den * arg**i / factorial(Integer(i)))
        return add(*terms) + order(x**n, x)

    # PORTED FROM SYMPY: sympy/functions/special/hyper.py:hyper._eval_as_leading_term
    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        """1 when the argument vanishes, otherwise SymPy's generic rule of
        functions (here on the argument; SymPy fails on a parameter
        depending on ``x``)."""
        from sympy_extras.core.limits import limit
        from sympy_extras.core.numbers import NaN
        from sympy_extras.core.order import Order, order
        from sympy_extras.functions.elementary.complexes import re
        arg = self.argument
        x0 = arg.subs(x, Integer(0))
        if isinstance(x0, NaN):
            x0 = limit(arg, x, Integer(0), '-' if re(cdir).is_negative is True else '+')
        if isinstance(x0, Integer) and x0 == 0:
            # 1 when the terms of the series tend to 0: not with a parameter
            # which is infinite at 0, nor with a lower one tending to a
            # nonpositive integer (hyper([1], [x], x) tends to 2)
            if _depends(self.ap + self.bq, x) and not self._continuous_parameters(x):
                value = self._pole_in_a_lower_parameter(x, x0, logx, cdir)
                if value is None:
                    value = self._confluent_value(x, cdir)
                if value is None:
                    raise NotImplementedError('hyper has no _eval_as_leading_term routine for these parameters')
                return value
            return Integer(1)
        if _depends(self.ap + self.bq, x):
            # not SymPy's (it raises AttributeError, sympy/sympy#31017 C5): the
            # value at the limits of the parameters where the series converges
            # locally uniformly in them, so that the function is continuous
            value = self._value_at_parameters(x, x0)
            if value is None:
                value = self._pole_in_a_lower_parameter(x, x0, logx, cdir)
            if value is None:
                value = self._confluent_value(x, cdir)
            if value is None:
                raise NotImplementedError('hyper has no _eval_as_leading_term routine for these parameters')
            return value
        lead = arg.as_leading_term(x, logx=logx)
        o = order(Integer(1), x)
        assert isinstance(o, Order)
        if x in lead.free_symbols and o.contains(lead):
            raise NotImplementedError('hyper has no _eval_as_leading_term routine')
        if x0.is_infinite is True or (x in lead.free_symbols and not o.contains(lead)):
            # not SymPy's, which answers the function itself, as if it were bounded and not 0: its limit of
            # x*exp(-x)*hyper((1,), (2,), x) at oo is 0, and the product is 1 - exp(-x); the asymptotic
            # expansions at infinity where they are known
            from ._meijerg_expansions import hyper_leading_term_at_infinity
            found = hyper_leading_term_at_infinity(self.ap, self.bq, arg, x, logx, cdir)
            if found is not None:
                return found
            raise NotImplementedError('hyper has no leading term where its argument is infinite')
        if self._singular_at(x0):
            # not SymPy's, which answers the function itself here too: its limit of hyper((1, 1), (3,), x)
            # at 1 is zoo (the value is 2), that of sqrt(1 - x)*hyper((1, 1), (3/2,), x) is 0 (pi/2)
            w = self._distance_from_one(x, logx, cdir)
            s = sub(add(*self.bq), add(*self.ap))
            behaviour = None if w is None or s.is_zero is True else self.behaviour_at_one(w)
            if behaviour is None:
                behaviour = self._leading_term_at_one(x, logx, cdir)
            if behaviour is None:
                raise NotImplementedError('hyper has no leading term at the singular point 1 here')
            return behaviour
        return self

    def _leading_term_at_one(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
        """The leading term in ``x`` where the argument tends to 1, from
        the first terms of :meth:`expansion_at_one` (the logarithm and
        the constant for the excess 0; on the cut beyond 1 too); ``None``
        when they are not known or vanish."""
        from sympy_extras.core.symbol import Dummy
        s = sub(add(*self.bq), add(*self.ap))
        bound: Expr
        if s.is_nonnegative is True:
            bound = ONE
        elif s.is_negative is True:
            bound = Integer(0) if add(s, ONE).is_positive is True else add(s, ONE)
        else:
            return None
        if not isinstance(bound, Rational):
            return None
        v = Dummy('w')
        expansion = self.expansion_at_one(v, bound)
        if expansion is None or expansion.is_zero is True:
            return None
        terms = as_expr(expansion.subs(v, sub(ONE, self.argument)))
        if x not in terms.free_symbols:
            return None if terms.is_zero is not False else terms
        return terms.as_leading_term(x, logx=logx, cdir=cdir)

    def _singular_at(self, x0: Expr) -> bool:
        """Whether the argument ``x0`` is the singular point 1 of a
        function with ``p = q + 1`` which is no polynomial."""
        return (len(self.ap) == len(self.bq) + 1 and sub(x0, ONE).is_zero is True
                and self.terminating_value() is None)

    def _distance_from_one(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
        """The leading term of ``1 - argument`` at ``x = 0`` when it is
        positive on the side ``cdir`` (the argument tends to 1 from
        below, where the function is its series), ``None`` otherwise."""
        w = sub(ONE, self.argument).as_leading_term(x, logx=logx, cdir=cdir)
        if cdir.is_zero is not False:
            return None
        side = w.subs(x, cdir)
        if not isinstance(side, Expr) or side.is_positive is not True:
            return None
        return w

    def _continuous_parameters(self, x: Symbol) -> bool:
        """Whether the parameters are finite at ``x = 0`` and no lower one
        is a nonpositive integer there (or may be one)."""
        ap0 = [a.subs(x, Integer(0)) for a in self.ap]
        bq0 = [b.subs(x, Integer(0)) for b in self.bq]
        return all(c.is_finite is True for c in ap0 + bq0) \
            and all(b.is_integer is False or b.is_positive is True for b in bq0)

    def _pole_in_a_lower_parameter(self, x: Symbol, z0: Expr, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
        """The leading term at ``x = 0`` when one lower parameter ``b(x)``
        tends to a nonpositive integer ``-m`` and the function is
        continuous in the other parameters: the terms of the series from
        ``z**(m + 1)`` on have the factor ``1/(b + m)``, and

        ``(b + m)*hyper(ap, [b] + cq, z) -> (-1)**m*prod((a)_(m+1))*z**(m+1)
        /(m!*(m + 1)!*prod((c)_(m+1)))*hyper(ap + m + 1, cq + m + 1 + [m + 2], z)``

        (``(b)_(m+1) = (b + m)*(-1)**m*m!*(1 + O(b + m))`` and ``(b + m +
        1)_j -> j!``). With an upper parameter which is a nonpositive
        integer ``-j``, ``j <= m``, and does not depend on ``x``, the
        function is a polynomial of degree ``j`` whose terms have no pole:
        its value. ``None`` when the limit is not of these kinds (an upper
        parameter tending to such an integer, two lower ones at
        nonpositive integers, a series which does not converge).
        """
        from sympy_extras.functions.combinatorial.factorials import factorial, rf
        from sympy_extras.functions.elementary.complexes import abs_
        ap0 = [a.subs(x, Integer(0)) for a in self.ap]
        bq0 = [b.subs(x, Integer(0)) for b in self.bq]
        if x in z0.free_symbols or not all(c.is_finite is True for c in ap0 + bq0 + [z0]):
            return None
        unsafe = [i for i, b in enumerate(bq0) if not (b.is_integer is False or b.is_positive is True)]
        if len(unsafe) != 1:
            return None
        index = unsafe[0]
        pole = bq0[index]
        if not isinstance(pole, Integer) or x not in self.bq[index].free_symbols:
            return None
        m = -pole.p
        truncating = [(a, given) for a, given in zip(ap0, self.ap)
                      if isinstance(a, Integer) and a.p <= 0 and -a.p <= m]
        fixed = [-a.p for a, given in truncating if x not in given.free_symbols]
        if fixed:
            # a polynomial whose terms have no pole (the terms beyond the degree are 0 for every x)
            degree = min(fixed)
            terms = [div(mul(*[rf(a, Integer(k)) for a in ap0], z0**k),
                         mul(*[rf(b, Integer(k)) for b in bq0], factorial(Integer(k)))) for k in range(degree + 1)]
            value = add(*terms)
            return None if value.is_zero is True else value
        if len(ap0) > len(bq0) + 1 or (len(ap0) == len(bq0) + 1 and (ONE - abs_(z0)).is_positive is not True):
            return None
        from sympy_extras.core.limits import limit
        from sympy_extras.functions.elementary.complexes import re
        from sympy_extras.simplify.hyperexpand import hyperexpand
        shift = Integer(m + 1)
        others = [b for i, b in enumerate(bq0) if i != index]
        # the terms from z**(m + 1) on: (a)_k = (a + j)*(-1)**j*j!*(k - j - 1)!*(1 + O(a + j)) for an upper
        # parameter a(x) which tends to -j, j <= m, so that with the factor (a + j) taken out it counts as
        # (-1)**j*j!*(m - j)! in the coefficient and as m + 1 - j in the shifted function
        coefficient: list[Expr] = [Integer(-1)**m]
        moving: list[Expr] = [self.argument**shift]
        for a, given in zip(ap0, self.ap):
            if isinstance(a, Integer) and a.p <= 0 and -a.p <= m:
                j = -a.p
                coefficient.append(mul(Integer(-1)**j, factorial(Integer(j)), factorial(Integer(m - j))))
                moving.append(add(given, Integer(j)))
            else:
                coefficient.append(rf(a, shift))
        denominator = mul(factorial(Integer(m)), factorial(shift), *[rf(c, shift) for c in others])
        # in closed form when it has one: its sign is the sign of an infinite limit
        residue = mul(div(mul(*coefficient), denominator), hyperexpand(
            hyper([add(a, shift) for a in ap0], [add(c, shift) for c in others] + [Integer(m + 2)], z0)))
        quotient = div(mul(*moving), add(self.bq[index], Integer(m)))
        if not truncating and x not in self.argument.free_symbols:
            if residue.is_zero is True:
                return None
            return mul(residue, div(z0**shift, add(self.bq[index], Integer(m)).as_leading_term(x, logx=logx, cdir=cdir)))
        # the terms up to z**m at the limits (those beyond a degree -a are 0 there), and the limit of the rest
        head = add(*[div(mul(*[rf(a, Integer(k)) for a in ap0], z0**k),
                         mul(*[rf(b, Integer(k)) for b in bq0], factorial(Integer(k)))) for k in range(m + 1)])
        try:
            at = limit(quotient, x, Integer(0), '-' if re(cdir).is_negative is True else '+')
        except (NotImplementedError, ValueError):
            return None
        if x in at.free_symbols or at.has(Limit_()):
            return None
        if at.is_finite is True:
            value = add(head, mul(residue, at))
            return None if value.is_zero is True else value
        if residue.is_zero is True:
            return None
        return mul(residue, quotient.as_leading_term(x, logx=logx, cdir=cdir))

    def _confluence(self, x: Symbol, cdir: Expr) -> Optional[_Confluence]:
        """The data of the limit at ``x = 0`` when parameters tend to
        ``+oo`` (the confluence of hypergeometric functions): with the
        upper parameters ``A`` and the lower ones ``B`` which do, the term
        ``k`` of the series tends to that of the function of the other
        parameters at ``w = lim z*prod(A)/prod(B)``, as ``(A)_k/A**k`` and
        ``(B)_k/B**k`` tend to 1. The terms are dominated (``(A)_k <=
        A**k*k!`` for ``A >= 1``, ``(B)_k >= B**k``) by those of a series
        with one more upper parameter for every ``A``, which converges
        when it has no more upper than lower parameters, or one more and
        ``|w| < 1``: ``hyper((x,), (1,), 1/x)`` tends to ``hyper((), (1,),
        1) = besseli(0, 2)`` at infinity, ``hyper((1,), (x,), 1)`` to 1.
        An ``A`` with a ``B`` of its own for which ``B - A`` tends to a
        real number ``-d`` or to ``+oo`` is dominated with it, ``(A)_k/(B)_k
        = prod(1 + (A - B)/(B + i)) <= (e*k)**max(d, 0)`` for ``B >= 1``
        (a power of ``k``, which keeps a series of these kinds
        convergent), and counts for no upper parameter: ``hyper((x,), (x
        + 1,), 1)`` and ``hyper((x,), (x - 1,), 1)`` tend to ``hyper((),
        (), 1) = E``. So does a finite upper parameter ``a`` with a ``B``
        which is left, ``|(a)_k|/(B)_k <= 1`` from ``B >= |a|`` on:
        ``hyper((1, 1), (x,), 1/2)`` tends to 1. The function must be its
        series near the limit (``p <=
        q``, or ``p = q + 1`` with ``|lim z| < 1``, or ``z = 1`` and no
        ``A``). ``None`` when the rule does not apply."""
        from sympy_extras.core.limits import limit
        from sympy_extras.functions.elementary.complexes import abs_, re
        direction = '-' if re(cdir).is_negative is True else '+'

        def at_zero(e: Expr) -> Optional[Expr]:
            try:
                found = limit(e, x, Integer(0), direction)
            except (NotImplementedError, ValueError):
                return None
            return None if x in found.free_symbols or found.has(Limit_()) else found

        upper: list[Expr] = []
        lower: list[Expr] = []
        infinite_upper: list[Expr] = []
        infinite_lower: list[Expr] = []
        for given in self.ap:
            value = at_zero(given)
            if value is None:
                return None
            if isinstance(value, Infinity):
                infinite_upper.append(given)
            elif value.is_finite is True:
                upper.append(value)
            else:
                return None
        for given in self.bq:
            value = at_zero(given)
            if value is None:
                return None
            if isinstance(value, Infinity):
                infinite_lower.append(given)
            elif value.is_finite is True and (value.is_integer is False or value.is_positive is True):
                lower.append(value)
            else:
                return None
        if not infinite_upper and not infinite_lower:
            return None
        p, q = len(self.ap), len(self.bq)
        if p > q + 1:
            return None
        if p == q + 1:
            z0 = at_zero(self.argument)
            if z0 is None or z0.is_finite is not True:
                return None
            inside = (ONE - abs_(z0)).is_positive is True
            if not inside and not (self.argument == ONE and not infinite_upper):
                return None
        growth = mul(self.argument, *infinite_upper, *[div(ONE, b) for b in infinite_lower])
        w = at_zero(growth)
        if w is None or w.is_finite is not True:
            return None
        excess = len(upper) + len(infinite_upper) - len(lower)
        if excess > 1 or (excess == 1 and (ONE - abs_(w)).is_positive is not True):
            # the upper parameters with a lower one of their own
            free = list(infinite_lower)
            unpaired = 0
            for a in infinite_upper:
                for b in free:
                    gap = at_zero(sub(b, a))
                    if gap is not None and (isinstance(gap, Infinity) or (gap.is_finite is True and gap.is_real is True)):
                        free.remove(b)
                        break
                else:
                    unpaired += 1
            # and the finite ones with those which are left
            spared = min(len(free), len(upper))
            free = free[spared:]
            excess = len(upper) - spared + unpaired - len(lower)
            if unpaired or excess > 1:
                return None
            bound = at_zero(mul(self.argument, *[div(ONE, b) for b in free]))
            if bound is None or bound.is_finite is not True:
                return None
            if excess == 1 and (ONE - abs_(bound)).is_positive is not True:
                return None
        return _Confluence(upper, lower, growth, w, infinite_upper, infinite_lower)

    def _confluent_value(self, x: Symbol, cdir: Expr) -> Optional[Expr]:
        """The limit at ``x = 0`` when parameters tend to ``+oo``
        (:meth:`_confluence`); ``None`` when the rule does not apply, or
        for the value zero."""
        data = self._confluence(x, cdir)
        if data is None:
            return None
        if data.w.is_zero is True or any(a.is_zero is True for a in data.upper):
            return ONE
        from sympy_extras.simplify.hyperexpand import hyperexpand
        value = hyperexpand(hyper(data.upper, data.lower, data.w))
        return None if value.is_zero is True else value

    def _confluent_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
        """The expansion at ``x = 0`` when parameters tend to ``+oo`` and
        ``z*prod(A)/prod(B)`` of :meth:`_confluence` tends to 0 as
        ``x**rho``: the term ``k`` of the series is ``O(x**(k*rho))``, and
        the rest from the term ``K`` on is that term times a series of the
        same kind, which is bounded: the sum of the expansions of the
        terms below ``K = ceiling(n/rho)``. ``hyper((1,), (x,), 1)`` is ``1
        + 1/x + 1/(x*(x + 1)) + ...`` at infinity. ``None`` when this
        does not apply."""
        from sympy_extras.core.order import order
        from sympy_extras.core.symbol import Dummy
        from sympy_extras.functions.combinatorial.factorials import factorial
        if x.is_positive is not True and cdir == ONE:
            # from the right the variable is positive: sqrt(1/x), the parameter of hyper((1,), (sqrt(x),), 1)
            # at infinity, has no leading term for a variable which is not known to be
            positive = Dummy(x.name, positive=True)
            node = Hyper([as_expr(a.subs(x, positive)) for a in self.ap], [as_expr(b.subs(x, positive)) for b in self.bq],
                         as_expr(self.argument.subs(x, positive)))
            found = node._confluent_nseries(positive, n, logx, cdir)
            return None if found is None else as_expr(found.subs(positive, x))
        data = self._confluence(x, cdir)
        if data is None:
            return None
        if data.w.is_zero is not True:
            return self._confluent_expansion(data, x, n, logx, cdir)
        try:
            _, rho = data.growth.leadterm(x, cdir=cdir)
        except (ValueError, NotImplementedError):
            return None
        if not isinstance(rho, Rational) or rho.p <= 0:
            return None
        count = -((-n*rho.q)//rho.p)
        if count > 64:
            return None
        terms: list[Expr] = []
        for k in range(count):
            top = mul(*[add(a, Integer(i)) for a in self.ap for i in range(k)])
            bottom = mul(*[add(b, Integer(i)) for b in self.bq for i in range(k)])
            term = div(mul(top, self.argument**k), mul(bottom, factorial(Integer(k))))
            terms.append(term._eval_nseries(x, n, logx, cdir) if x in term.free_symbols else term)
        return add(*terms) + order(x**n, x)

    def _confluent_expansion(self, data: _Confluence, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
        """The expansion at ``x = 0`` when parameters tend to ``+oo`` and
        ``z*prod(A)/prod(B)`` of :meth:`_confluence` tends to a number
        ``w`` which is not 0, the other parameters being constants. The
        term ``k`` of the series is the term ``T_k`` of ``F(w) =
        hyper(upper, lower, w)`` times

        ``G_k = (z*prod(A)/(prod(B)*w))**k * prod((A)_k/A**k) / prod((B)_k/B**k)``

        which tends to 1, and ``log((P)_k/P**k) = sum(log(1 + i/P), i <
        k) = sum((-1)**(m+1)/(m*P**m)*S_m(k), m >= 1)`` with the sums of
        powers ``S_m(k) = sum(i**m, i < k)``, polynomials in ``k``
        (Faulhaber). So ``G_k`` has an expansion in powers of ``x`` whose
        coefficients are polynomials in ``k``, and ``sum(k**j*T_k) =
        (w*d/dw)**j F(w)``: the function is

        ``sum(c_j(x)*(w*d/dw)**j F(w))``

        up to ``O(x**n)``. (The expansion of ``G_k`` holds uniformly for
        ``k**2*x**rho <= 1`` with a remainder ``O(k**(2*n)*x**n)``, and
        the terms beyond are smaller than every power of ``x``: the
        series of :meth:`_confluence` are dominated by ``sum(k**d*r**k)``
        or by ``sum(k**d/k!)``.) ``hyper((x,), (x + 1,), 1)`` is ``E*(1 -
        1/x + 2/x**2 - ...)`` at infinity (the Bell numbers). ``None``
        when this does not apply."""
        from sympy_extras.core.order import order
        from sympy_extras.core.symbol import Dummy
        from sympy_extras.functions.elementary.exponential import exp, log
        from sympy_extras.functions.special.zeta_functions import bernoulli_polynomial
        from sympy_extras.simplify.hyperexpand import hyperexpand
        moving = data.infinite_upper + data.infinite_lower
        if any(x in given.free_symbols for given in self.ap + self.bq if given not in moving):
            return None
        if data.w.is_finite is not True or data.w.is_zero is not False or x in data.w.free_symbols:
            return None
        k = Dummy('k', positive=True)
        exponent: Expr = k*log(data.growth/data.w)
        for sign, parameters in ((1, data.infinite_upper), (-1, data.infinite_lower)):
            for parameter in parameters:
                try:
                    _, rho = div(ONE, parameter).leadterm(x, cdir=cdir)
                except (ValueError, NotImplementedError):
                    return None
                if not isinstance(rho, Rational) or rho.p <= 0:
                    return None
                count = -((-n*rho.q)//rho.p)
                if count > 16:
                    return None
                for m in range(1, count + 1):
                    powers = (bernoulli_polynomial(m + 1, k) - bernoulli_polynomial(m + 1, Integer(0)))/(m + 1)
                    exponent = exponent + sign*Integer(-1)**(m + 1)*powers/(m*parameter**m)
        try:
            series = exp(exponent)._eval_nseries(x, n, logx, cdir)
        except (ValueError, NotImplementedError):
            return None
        v = Dummy('v')
        limiting = hyperexpand(hyper(data.upper, data.lower, v))
        derivatives: list[Expr] = []
        total: list[Expr] = []
        for term in Add.make_args(series.removeO().expand()):
            coefficient, power = term.as_independent(k, as_Add=False)
            base, degree = power.as_base_exp()
            if power == ONE:
                degree = Integer(0)
            elif base != k or not isinstance(degree, Integer) or degree.p < 0:
                return None
            while len(derivatives) <= degree.p:
                derivatives.append(limiting if not derivatives else v*derivatives[-1].diff(v))
            value = as_expr(derivatives[degree.p].subs(v, data.w))
            if value.has(nan, zoo, oo) or value.is_finite is False:
                return None
            total.append(coefficient*value)
        return add(*total) + order(x**n, x)

    def terminating_value(self) -> Optional[Expr]:
        """The polynomial which the function is when an upper parameter is
        a nonpositive integer ``-j`` (the terms beyond ``z**j`` are 0) and
        no lower parameter is, or may be, a nonpositive integer; ``None``
        otherwise.

        >>> from sympy_extras.core import Rational
        >>> from sympy_extras.functions.special.hyper import Hyper
        >>> Hyper((-2,), (3,), Rational(1, 2)).terminating_value()
        11/16
        """
        from sympy_extras.functions.combinatorial.factorials import factorial
        degrees = [-a.p for a in self.ap if isinstance(a, Integer) and a.p <= 0]
        if not degrees or min(degrees) > 64:
            return None
        if any(not (b.is_integer is False or b.is_positive is True) for b in self.bq):
            return None
        terms: list[Expr] = []
        for k in range(min(degrees) + 1):
            top = mul(*[add(a, Integer(i)) for a in self.ap for i in range(k)])
            bottom = mul(*[add(b, Integer(i)) for b in self.bq for i in range(k)])
            terms.append(div(mul(top, self.argument**k), mul(bottom, factorial(Integer(k)))))
        return add(*terms)

    def _generic_gauss(self) -> bool:
        """Whether the function is a 2F1 with symbolic parameters whose
        excess ``c - a - b`` is an integer, none of them a number which is
        a nonpositive integer nor a symbolic integer (the expansion at 1
        is then the generic one of DLMF 15.8.10, as Slater's theorem would
        take it: ``hyper((a, b), (a + b,), z)`` for ``a`` a nonpositive
        integer is a polynomial, its value at 1 finite)."""
        if len(self.ap) != 2 or len(self.bq) != 1:
            return False
        if not isinstance(sub(self.bq[0], add(*self.ap)), Integer):
            return False
        for c in self.ap + self.bq:
            if c.is_integer is True or c.is_finite is False:
                return False
            if not c.free_symbols and (c.is_real is not True or c.is_integer is not False):
                return False
        return any(c.free_symbols for c in self.ap + self.bq)

    def _constant_parameters(self) -> bool:
        """Whether the parameters are real numbers, none of them a
        nonpositive integer (the function is then neither a polynomial
        nor undefined)."""
        return all(not c.free_symbols and c.is_real is True and c.is_finite is True
                   and (c.is_integer is False or c.is_positive is True) for c in self.ap + self.bq)

    def _gamma_quotient(self) -> Expr:
        """``prod(gamma(b))/prod(gamma(a))``."""
        from sympy_extras.functions.special.gamma_functions import gamma
        return div(mul(*[gamma(b) for b in self.bq]), mul(*[gamma(a) for a in self.ap]))

    def behaviour_at_one(self, w: Expr) -> Optional[Expr]:
        """A function ``g(w)`` with ``hyper(ap, bq, 1 - w)/g(w) -> 1`` as
        ``w`` tends to 0 from the right, for ``p = q + 1`` and constant
        parameters: with ``s = sum(bq) - sum(ap)`` and ``C =
        prod(gamma(b))/prod(gamma(a))``,

        - ``s > 0``: the value at 1 (the series converges there, and by
          Abel's theorem to the limit), which is ``gamma(c)*gamma(s)/
          (gamma(c - a)*gamma(c - b))`` for a 2F1 (Gauss);
        - ``s = 0``: ``-C*log(w)``;
        - ``s < 0``: ``C*gamma(-s)*w**s``

        ([DLMF]_ 15.4.20-15.4.23 for 2F1, 16.8(ii) and [Buehring]_ for
        ``p = q + 1`` in general: the coefficient of ``k**(-s - 1)`` in
        the terms of the series is ``C``). ``None`` when this does not
        apply or the value is zero.

        >>> from sympy_extras.core import Rational, Symbol
        >>> from sympy_extras.functions.special.hyper import Hyper
        >>> w = Symbol('w', positive=True)
        >>> Hyper((1, 1), (3,), 1 - w).behaviour_at_one(w), Hyper((1, 2), (2,), 1 - w).behaviour_at_one(w)
        (2, 1/w)
        >>> Hyper((Rational(1, 2), Rational(1, 2)), (1,), 1 - w).behaviour_at_one(w)
        -log(w)/pi

        References
        ==========

        .. [DLMF] NIST Digital Library of Mathematical Functions, 15.4(ii), 16.8(ii), 16.11.
        .. [Buehring] W. Buehring, Generalized hypergeometric functions at
           unit argument, Proc. Amer. Math. Soc. 114 (1992).
        """
        from sympy_extras._numeric import reliable_complex
        from sympy_extras._timeout import attempt
        from sympy_extras.functions.elementary.exponential import log
        from sympy_extras.functions.special.gamma_functions import gamma
        if len(self.ap) != len(self.bq) + 1 or not self._constant_parameters():
            return None
        s = sub(add(*self.bq), add(*self.ap))
        if s.is_positive is True:
            value: Expr
            if len(self.ap) == 2:
                a, b = self.ap
                c = self.bq[0]
                if any(not (d.is_integer is False or d.is_positive is True) for d in (sub(c, a), sub(c, b))):
                    return None
                value = div(mul(gamma(c), gamma(s)), mul(gamma(sub(c, a)), gamma(sub(c, b))))
            else:
                from sympy_extras.simplify.hyperexpand import hyperexpand
                node = Hyper(self.ap, self.bq, ONE)
                value = hyperexpand(node)
                if value.atoms(Hyper) or value.atoms(MeijerG) or value.has(nan, zoo, oo, -oo) or _has_polar(value):
                    value = node
            if all(c.is_positive is True for c in self.ap + self.bq):
                # a sum of positive terms, the first of them 1
                return value
            # within a time: mpmath sums the series at 1 by extrapolation (52 s for a 3F2 of excess 1/2)
            number = attempt(lambda: reliable_complex(value, 20), 3.0, native=True)
            if number is None or abs(number) < 1e-12:
                return None
            return value
        if s.is_zero is True:
            return mul(Integer(-1), self._gamma_quotient(), log(w))
        if s.is_negative is True:
            return mul(self._gamma_quotient(), gamma(-s), w**s)
        return None

    def value_at_one(self) -> Optional[Expr]:
        """The value of the function when its argument is 1, ``p = q +
        1``, the parameters are constant and the excess ``sum(bq) -
        sum(ap)`` is positive (the series converges): Gauss's sum for a
        2F1, the closed form of ``hyperexpand`` when it has one, else
        the node itself; ``None`` otherwise. The constant term of
        :meth:`expansion_at_one` in the same form.

        >>> from sympy_extras.core import Rational
        >>> from sympy_extras.functions.special.hyper import Hyper
        >>> Hyper((1, 1), (3,), 1).value_at_one(), Hyper((1, 1, 1), (2, 2), 1).value_at_one()
        (2, pi**2/6)
        """
        if self.argument != ONE or len(self.ap) != len(self.bq) + 1 or not self._constant_parameters():
            return None
        if sub(add(*self.bq), add(*self.ap)).is_positive is not True:
            return None
        return _unit_value(self.ap, self.bq)

    def expansion_at_one(self, w: Expr, n: Rational) -> Optional[Expr]:
        """The terms ``c*w**e*log(w)**j`` with ``e < n`` of the expansion
        of ``hyper(ap, bq, 1 - w)`` at ``w = 0``, for ``p = q + 1`` and
        constant parameters (the rest is of the order ``w**n*log(w)``, of
        the order ``w**n`` when the excess is no integer); ``None`` when
        they are not all known.

        For a 2F1 with the excess ``s = c - a - b``, every term: when
        ``s`` is no integer by the connection formula

        ``A*hyper((a, b), (1 - s,), w) + B*w**s*hyper((c - a, c - b), (1 + s,), w)``,

        ``A = gamma(c)*gamma(s)/(gamma(c - a)*gamma(c - b))``, ``B =
        gamma(c)*gamma(-s)/(gamma(a)*gamma(b))`` ([DLMF]_ 15.8.4); for an
        integer ``s = m >= 0`` by the series with ``log(w)`` and digamma
        functions ([DLMF]_ 15.8.10), whose constant for ``m = 0`` is
        ``C*(2*psi(1) - psi(a) - psi(b))``; for a negative integer ``s``
        through Euler's transformation.

        For ``p > 2`` the function is ``R(w) + w**s*S(w)`` with ``R`` and
        ``S`` analytic at 0 (``R(w) + w**s*log(w)*S(w)`` for an integer
        ``s >= 0``), ``S(0) = C*gamma(-s)`` (``(-1)**(s + 1)*C/s!`` with
        the logarithm), and for ``k < s`` the coefficients of ``R`` are
        those of Taylor, with the derivatives at 1 (Abel's theorem: the
        series of the ``k``-th derivative converges there). For a 3F2 of
        the excess 0 the constant after ``-C*log(w)`` is ([Buehring]_,
        (4.6))

        ``C*(2*psi(1) - psi(a1) - psi(a2) + sum((b1 - a3)_k*(b2 - a3)_k/(k*(a1)_k*(a2)_k), (k, 1, oo)))``.

        With rational parameters the other coefficients come from the
        differential equation at its singular point 1
        (:mod:`sympy_extras.functions.special._hyper_at_one`): every
        term, in values at 1 of functions contiguous to this one and,
        for ``p > 3`` and an integer excess, the constant ``1 +
        C*Sum(g(n) - 1/n, (n, 1, oo))`` of the function of the excess 0,
        ``g`` the quotient of gamma functions of its coefficients (at
        ``n = s`` the term of ``w**s*log(w)`` is given too, the rest
        being of the order ``w**s``).

        With a negative ``w`` (the argument on the cut beyond 1) the
        powers and logarithms of ``w`` have their principal values: the
        function there is the limit from below the cut, as mpmath's and
        SymPy's.

        >>> from sympy_extras.core import Integer, Rational, Symbol
        >>> from sympy_extras.functions.special.hyper import Hyper
        >>> w = Symbol('w')
        >>> Hyper((Rational(1, 2), Rational(1, 2)), (1,), 1 - w).expansion_at_one(w, Integer(1))
        -(log(w) - 4*log(2))/pi
        >>> Hyper((1, 1), (3,), 1 - w).expansion_at_one(w, Integer(2))
        2*w*(log(w) + 1) + 2
        >>> Hyper((1, 1, 1), (2, 2), 1 - w).expansion_at_one(w, Integer(2))
        w*log(w) + w*(-1 + pi**2/6) + pi**2/6
        """
        expansion = self._expansion_at_one(w, n)
        return None if expansion is None else expansion.terms

    def _expansion_at_one(self, w: Expr, n: Rational) -> Optional[_Expansion]:
        """:meth:`expansion_at_one` with the kind of the rest. At ``n =
        s`` for an integer excess ``s >= 0`` and ``p > 2`` the term of
        ``w**s*log(w)`` is given too, the rest being of the order
        ``w**s``."""
        if len(self.ap) != len(self.bq) + 1:
            return None
        if not self._constant_parameters():
            if self._generic_gauss():
                # (series round, task AS2) symbolic parameters, generic: DLMF 15.8.10 for an integer excess
                return _gauss_at_one(self.ap[0], self.ap[1], self.bq[0], w, n)
            return None
        upper, lower = _cancelled(self.ap, self.bq)
        if len(upper) < len(self.ap):
            if len(upper) == 1:
                # (1 - z)**(-a)
                return _Expansion(w**(-upper[0]) if sub(n, -upper[0]).is_positive is True else Integer(0), False)
            return Hyper(upper, lower, self.argument)._expansion_at_one(w, n)
        expansion = self._first_terms_at_one(w, n)
        if expansion is None and len(self.ap) > 2:
            rational_upper = [a for a in self.ap if isinstance(a, Rational)]
            rational_lower = [b for b in self.bq if isinstance(b, Rational)]
            if len(rational_upper) == len(self.ap) and len(rational_lower) == len(self.bq):
                # every term, from the differential equation
                expansion = frobenius_at_one(rational_upper, rational_lower, w, n)
        return expansion

    def _first_terms_at_one(self, w: Expr, n: Rational) -> Optional[_Expansion]:
        """The terms of :meth:`_expansion_at_one` which have a formula of
        their own."""
        from sympy_extras.functions.combinatorial.factorials import factorial, rf
        from sympy_extras.functions.elementary.exponential import log
        from sympy_extras.functions.special.gamma_functions import digamma, gamma
        if len(self.ap) != len(self.bq) + 1 or not self._constant_parameters():
            return None
        if len(self.ap) == 2:
            return _gauss_at_one(self.ap[0], self.ap[1], self.bq[0], w, n)
        s = sub(add(*self.bq), add(*self.ap))
        top = _ceiling(n)
        quotient = self._gamma_quotient()
        terms: list[Expr] = []
        taylor = False
        logarithmic = False
        if s.is_integer is False:
            fits = sub(n, s).is_positive
            if s.is_positive is None or fits is None:
                return None
            if s.is_positive:
                # the first term which is not known is the one of w**(floor(s) + 1) of R
                if sub(add(s, ONE), Integer(top)).is_positive is not True:
                    return None
                taylor = True
            elif not (n.p <= 0 and sub(add(s, ONE), n).is_nonnegative is True):
                # w**(s + 1) of S, or the constant of R
                return None
            if fits:
                terms.append(mul(quotient, gamma(-s), w**s))
        elif isinstance(s, Integer):
            m = s.p
            if m >= 0 and n == s:
                terms.append(mul(Integer(-(-1)**m), quotient, w**m, log(w), div(ONE, factorial(s))))
                taylor = True
            elif m > 0:
                if top > m:
                    return None
                taylor = True
                logarithmic = True
            elif m == 0:
                if top > 1:
                    return None
                logarithmic = True
                if top == 1:
                    if len(self.ap) != 3:
                        return None
                    last = self.ap[0]
                    for a in self.ap[1:]:
                        if sub(a, last).is_positive is True:
                            last = a
                    if last.is_positive is not True:
                        return None
                    others = list(self.ap)
                    others.remove(last)
                    u, v = sub(self.bq[0], last), sub(self.bq[1], last)
                    series: Expr = Integer(0)
                    if u.is_zero is not True and v.is_zero is not True:
                        series = mul(u, v, _unit_value([add(u, ONE), add(v, ONE), ONE, ONE],
                                                       [add(others[0], ONE), add(others[1], ONE), Integer(2)]),
                                     div(ONE, mul(others[0], others[1])))
                    constant = add(mul(Integer(2), digamma(ONE)), -digamma(others[0]), -digamma(others[1]), series)
                    terms.append(mul(quotient, add(-log(w), constant)))
            else:
                if top > m + 1:
                    return None
                logarithmic = True
                if top == m + 1:
                    terms.append(mul(quotient, gamma(-s), w**s))
        else:
            return None
        if taylor:
            for k in range(top):
                index = Integer(k)
                value = _unit_value([add(a, index) for a in self.ap], [add(b, index) for b in self.bq])
                terms.append(mul(value, (-w)**k, *[rf(a, index) for a in self.ap],
                                 div(ONE, mul(factorial(index), *[rf(b, index) for b in self.bq]))))
        return _Expansion(add(*terms), logarithmic)

    def _nseries_at_one(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
        """The series in ``x`` where the argument tends to the singular
        point 1, from the expansion in ``w = 1 - argument``
        (:meth:`expansion_at_one`) to the order asked, ``O(x**n)`` or
        ``O(x**n*log(x))`` (never less: a caller which asks for more
        terms until they do not cancel gets them or the refusal);
        ``None`` when the terms are not known that far."""
        from sympy_extras.core.order import order
        from sympy_extras.core.symbol import Dummy
        from sympy_extras.functions.elementary.exponential import log
        w = sub(ONE, self.argument)
        try:
            exponent = w.leadterm(x, logx=logx, cdir=cdir)[1]
        except (ValueError, NotImplementedError):
            return None
        if not isinstance(exponent, Rational) or exponent.p <= 0:
            return None
        bound = Rational(n*exponent.q, exponent.p)
        v = Dummy('w')
        expansion = self._expansion_at_one(v, bound)
        if expansion is None:
            return None
        rest = order(x**n*log(x), x) if expansion.logarithmic and logx is None else order(x**n, x)
        terms = as_expr(expansion.terms.subs(v, w))
        if x not in terms.free_symbols:
            return add(terms, rest)
        return add(terms._eval_nseries(x, n, logx, cdir), rest)

    def behaviour_at_minus_infinity(self, t: Expr) -> Optional[Expr]:
        """A function ``g(t)`` with ``hyper(ap, bq, -t)/g(t) -> 1`` as
        ``t`` tends to ``+oo``, for constant parameters and ``p >= q - 1``:
        the residue of the Barnes integral at its first pole, with ``a``
        the least upper parameter, of multiplicity ``m``,

        ``C*gamma(a)*prod(gamma(a_j - a))/prod(gamma(b - a))*t**(-a)*log(t)**(m - 1)/(m - 1)!``

        (``C = prod(gamma(b))/prod(gamma(a_i))``, the product over the
        other upper parameters ``a_j``; [DLMF]_ 15.8.2 for 2F1, 16.11(ii),
        13.7.1 for 2F0). For ``p = q - 1`` the terms ``t**nu*cos(2*sqrt(t)
        + ...)``, ``nu = (sum(ap) - sum(bq) + 1/2)/2``, must be of a
        lower order (``nu < -a``). ``None`` when this does not apply (a
        coefficient zero: ``b - a`` a nonpositive integer).

        >>> from sympy_extras.core import Rational, Symbol
        >>> from sympy_extras.functions.special.hyper import Hyper
        >>> t = Symbol('t', positive=True)
        >>> Hyper((1, 2), (Rational(5, 2),), -t).behaviour_at_minus_infinity(t)
        3/(2*t)
        >>> Hyper((1, 1, 1), (2, 2), -t).behaviour_at_minus_infinity(t)
        log(t)**2/(2*t)
        """
        p, q = len(self.ap), len(self.bq)
        if p == q - 1 and p > 0 and self._constant_parameters():
            nu = div(add(*self.ap) - add(*self.bq) + Rational(1, 2), Integer(2))
            if any(add(nu, a).is_negative is not True for a in self.ap):
                return None
        return self._algebraic_at_minus_infinity(t)

    def _algebraic_at_minus_infinity(self, t: Expr) -> Optional[Expr]:
        """The leading term of the algebraic part of the expansion at
        ``-oo`` (:meth:`behaviour_at_minus_infinity`, which gives it where
        it leads)."""
        from sympy_extras.functions.combinatorial.factorials import factorial
        from sympy_extras.functions.elementary.exponential import log
        from sympy_extras.functions.special.gamma_functions import gamma
        p, q = len(self.ap), len(self.bq)
        if p == 0 or p < q - 1 or not self._constant_parameters():
            return None
        least = self.ap[0]
        for a in self.ap[1:]:
            lower = sub(least, a).is_positive
            if lower is None:
                return None
            if lower:
                least = a
        if any(sub(a, least).is_zero is None for a in self.ap):
            return None
        m = len([a for a in self.ap if sub(a, least).is_zero is True])
        others = [a for a in self.ap if sub(a, least).is_zero is not True]
        gaps = [sub(b, least) for b in self.bq]
        if any(not (d.is_integer is False or d.is_positive is True) for d in gaps):
            return None
        coefficient = div(mul(self._gamma_quotient(), gamma(least), *[gamma(sub(a, least)) for a in others]),
                          mul(*[gamma(d) for d in gaps]))
        return mul(coefficient, t**(-least), log(t)**(m - 1), div(ONE, factorial(Integer(m - 1))))

    def oscillation_at_minus_infinity(self, t: Expr) -> Optional[Expr]:
        """The leading term of the exponential part of the expansion of
        ``hyper(ap, bq, -t)`` as ``t`` tends to ``+oo``, for constant
        parameters and ``p <= q - 1``: with ``kappa = q - p + 1``, ``nu =
        sum(ap) - sum(bq) + (kappa - 1)/2`` and ``theta = pi/kappa``, the
        sum of the two conjugate exponential expansions ([DLMF]_ 16.11.8,
        16.11.9, with 16.11.3),

        ``2*C*(2*pi)**((1 - kappa)/2)*kappa**(-1/2)*t**(nu/kappa)*exp(kappa*t**(1/kappa)*cos(theta))*cos(kappa*t**(1/kappa)*sin(theta) + nu*theta)``

        (``C*t**(nu/2)*cos(2*sqrt(t) + pi*nu/2)/sqrt(pi)`` for ``p = q -
        1``, a wave: ``gamma(b)*t**((1 - b)/2)*besselj(b - 1, 2*sqrt(t))``
        for a 0F1). The function is this plus its algebraic part
        (:meth:`behaviour_at_minus_infinity`, of the order ``t**(-a)``
        with ``a`` the least upper parameter) plus terms of a lower order
        than the envelope ``t**(nu/kappa)*exp(...)`` of the wave.

        >>> from sympy_extras.core import Rational, Symbol
        >>> from sympy_extras.functions.special.hyper import Hyper
        >>> t = Symbol('t', positive=True)
        >>> Hyper((1,), (Rational(1, 2), Rational(3, 2)), -t).oscillation_at_minus_infinity(t)
        sqrt(pi)*sin(2*sqrt(t) + pi/4)/(2*t**(1/4))
        """
        from sympy_extras.core.numbers import pi
        from sympy_extras.functions.elementary.exponential import exp
        from sympy_extras.functions.elementary.trigonometric import cos, sin
        p, q = len(self.ap), len(self.bq)
        if p > q - 1 or not self._constant_parameters():
            return None
        kappa = Integer(q - p + 1)
        nu = add(*self.ap) - add(*self.bq) + (kappa - 1)/2
        theta = pi/kappa
        root = t**(1/kappa)
        return mul(Integer(2), self._gamma_quotient(), (2*pi)**((1 - kappa)/2), kappa**Rational(-1, 2), t**(nu/kappa),
                   exp(kappa*root*cos(theta)), cos(add(kappa*root*sin(theta), nu*theta)))

    def wave_at_minus_infinity(self, t: Expr) -> Optional[Expr]:
        """A function ``g(t)`` with ``hyper(ap, bq, -t) = g(t) + o(E(t))``
        as ``t`` tends to ``+oo``, ``E`` the envelope of the exponential
        part (:meth:`oscillation_at_minus_infinity`), where that part is
        not of a lower order than the algebraic one: the exponential part
        for ``p <= q - 2`` (it grows) and for ``p = q - 1`` when ``nu/2 >
        -a``, ``a`` the least upper parameter (or there is none); the sum
        of both for ``nu/2 = -a`` and a simple ``a``. ``None`` otherwise
        (the algebraic part leads, see :meth:`behaviour_at_minus_infinity`).

        >>> from sympy_extras.core import Rational, Symbol
        >>> from sympy_extras.functions.special.hyper import Hyper
        >>> t = Symbol('t', positive=True)
        >>> Hyper((), (Rational(1, 2),), -t).wave_at_minus_infinity(t)
        cos(2*sqrt(t))
        """
        p, q = len(self.ap), len(self.bq)
        wave = self.oscillation_at_minus_infinity(t)
        if wave is None:
            return None
        if p < q - 1 or p == 0:
            return wave
        nu = add(*self.ap) - add(*self.bq) + Rational(1, 2)
        least = self.ap[0]
        for a in self.ap[1:]:
            lower = sub(least, a).is_positive
            if lower is None:
                return None
            if lower:
                least = a
        above = add(nu/2, least)
        if above.is_positive is True:
            return wave
        if above.is_zero is True and len([a for a in self.ap if sub(a, least).is_zero is not False]) == 1:
            algebraic = self._algebraic_at_minus_infinity(t)
            return None if algebraic is None else add(algebraic, wave)
        return None

    def behaviour_at_plus_infinity(self, z: Expr) -> Optional[Expr]:
        """A function ``g(z)`` with ``hyper(ap, bq, z)/g(z) -> 1`` as ``z``
        tends to ``+oo``, for constant parameters and ``p <= q``: with
        ``kappa = q - p + 1`` and ``nu = sum(ap) - sum(bq) + (kappa - 1)/2``

        ``C*(2*pi)**((1 - kappa)/2)*kappa**(-1/2)*exp(kappa*z**(1/kappa))*z**(nu/kappa)``

        ([DLMF]_ 16.11.5 and 16.11.9; ``exp(z)*z**(a - b)*gamma(b)/gamma(a)``
        for 1F1, 13.7.1). ``None`` when this does not apply.

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.functions.special.hyper import Hyper
        >>> z = Symbol('z', positive=True)
        >>> Hyper((1,), (3,), z).behaviour_at_plus_infinity(z), Hyper((), (2,), z).behaviour_at_plus_infinity(z)
        (2*exp(z)/z**2, exp(2*sqrt(z))/(2*sqrt(pi)*z**(3/4)))
        """
        from sympy_extras.core.numbers import pi
        from sympy_extras.functions.elementary.exponential import exp
        p, q = len(self.ap), len(self.bq)
        if p > q or not self._constant_parameters():
            return None
        kappa = Integer(q - p + 1)
        nu = add(*self.ap) - add(*self.bq) + (kappa - 1)/2
        return mul(self._gamma_quotient(), (2*pi)**((1 - kappa)/2), kappa**Rational(-1, 2),
                   exp(kappa*z**(1/kappa)), z**(nu/kappa))

    def _value_at_parameters(self, x: Symbol, z0: Expr) -> Optional[Expr]:
        """The function at ``x = 0`` when it is continuous there in its
        parameters and its argument (of the value ``z0``): finite
        parameters, no lower one a nonpositive integer, and ``p <= q``, or
        ``p = q + 1`` with ``|z0| < 1`` or ``z0 = 1`` and
        ``re(sum(bq) - sum(ap)) > 0``; ``None`` otherwise or for the value
        zero (which is no leading term)."""
        from sympy_extras.simplify.hyperexpand import hyperexpand
        ap0 = [a.subs(x, Integer(0)) for a in self.ap]
        bq0 = [b.subs(x, Integer(0)) for b in self.bq]
        if not self._analytic_in_parameters(x, z0):
            return None
        if any(a.is_zero is True for a in ap0):
            return ONE
        # in closed form when it has one, so that a difference which cancels is seen to (the limit of
        # (hyper((x - 2,), (3,), 1/2) - 11/16)/x was oo*sign(11/16 - hyper((-2,), (3,), 1/2)))
        value = hyperexpand(hyper(ap0, bq0, z0))
        return None if value.is_zero is True else value

    def _analytic_in_parameters(self, x: Symbol, z0: Expr) -> bool:
        """Whether the function is known to be continuous at ``x = 0`` in
        its parameters and its argument (of the value ``z0``), see
        :meth:`_value_at_parameters`."""
        from sympy_extras.functions.elementary.complexes import abs_, re
        ap0 = [a.subs(x, Integer(0)) for a in self.ap]
        bq0 = [b.subs(x, Integer(0)) for b in self.bq]
        if x in z0.free_symbols or not all(c.is_finite is True for c in ap0 + bq0 + [z0]):
            return False
        if any(not (b.is_integer is False or b.is_positive is True) for b in bq0):
            return False
        if len(ap0) > len(bq0) + 1:
            return False
        if len(ap0) == len(bq0) + 1:
            inside = (ONE - abs_(z0)).is_positive is True
            gauss = z0 == ONE and re(add(*bq0) - add(*ap0)).is_positive is True
            # the continuation is analytic in the parameters at a fixed argument which is not 1
            # (hyper((1, x - 3), (2,), 2) tends to the polynomial of x = 0)
            fixed = x not in self.argument.free_symbols and sub(z0, ONE).is_zero is False
            if not (inside or gauss or fixed):
                return False
        return True

    @property
    def ap(self) -> tuple[Expr, ...]:
        return self._ap

    @property
    def bq(self) -> tuple[Expr, ...]:
        return self._bq

    @property
    def argument(self) -> Expr:
        return self._z

    @classmethod
    def class_key(cls) -> ClassKey:
        return (4, 10000, 'AppliedSymPyFunction')

    def _compare_name(self) -> str:
        return 'hyper'

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        ap, bq, z = args
        if not (isinstance(ap, Tuple) and isinstance(bq, Tuple) and isinstance(z, Expr)):
            raise TypeError("hyper takes two parameter tuples and an expression")
        return hyper(ap, bq, z)

    def _sympystr(self, printer: NodePrinter) -> str:
        return 'hyper(%s, %s, %s)' % (printer.doprint(Tuple(*self._ap)), printer.doprint(Tuple(*self._bq)),
                                      printer.doprint(self._z))

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}

    # PORTED FROM SYMPY: sympy/functions/special/hyper.py:hyper.fdiff
    def derivative_in_argument(self) -> Expr:
        """``prod(ap)/prod(bq)*hyper(ap + 1, bq + 1, z)``."""
        factor = div(mul(*self._ap), mul(*self._bq))
        return mul(factor, hyper([add(a, ONE) for a in self._ap], [add(b, ONE) for b in self._bq], self._z))

    def _eval_derivative_node(self, s: Symbol) -> Optional[Expr]:
        from sympy_extras.core.function import Derivative, diff
        if _depends(self._ap + self._bq, s):
            return Derivative(self, s)
        return mul(self.derivative_in_argument(), diff(self._z, s))

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        """mpmath's value; where mpmath fails (``NoConvergence`` on the
        circle ``|z| = 1``), that of the Mellin-Barnes integral of the
        function (:mod:`._meijerg_numeric`), for ``p <= q + 1``. The
        integral comes first for ``p = q + 1 >= 3`` near ``z = 1`` (not
        at 1), where mpmath's sums take tens of seconds or do not converge
        (``hyper([1/2, 1/2, 1/2], [1, 1], exp(I*pi/100))``: 45 s, then
        ``NoConvergence``).

        A value far below the first term of the series, 1, is a sum which
        has cancelled: of the parameters and the argument rounded to the
        working precision, so that mpmath's value, right for them, was the
        rounding noise around an exact zero (``hyper([4/3], [1/3], -1/3)``,
        which is 0, was 3.3e-23; sympy/sympy#32168 EC20). It is evaluated
        again with the parameters and the argument at twice the precision
        until two values agree; a value which keeps shrinking with the
        precision down to ``2**-1000`` (the bound of
        :func:`~sympy_extras.functions._numeric_zeros.value_or_zero`) is 0,
        a sum which a precision of mpmath's own does not settle either
        (``ValueError``) is summed once more with mpmath's ``zeroprec``."""
        value = self._value_at(prec)
        if value is None or value == 0 or not mpmath.isfinite(value):
            return value
        with working_precision(prec):
            if abs(value) >= mpmath.ldexp(1, -(prec//2)):
                return value
        work, previous = prec, value
        while work < max(_ZERO_BITS, 8*prec):
            work *= 2
            # (not by the Mellin-Barnes integral, a minute at a few hundred bits: a small value which mpmath's
            # sums do not confirm has no value)
            again = self._value_at(work, False)
            if again is None or not mpmath.isfinite(again):
                return None
            with working_precision(prec):
                if again == 0 or abs(again) <= mpmath.ldexp(abs(previous), -(work//4)):
                    # (shrinking with the precision)
                    previous = again
                    continue
                if _parts_agree(previous, again, prec):
                    return mpmath.mpc(again)
            previous = again
        # a value which never settled: zero when it kept shrinking, else none
        with working_precision(prec):
            return mpmath.mpc(0) if abs(previous) <= mpmath.ldexp(1, -_ZERO_BITS) else None

    def _value_at(self, prec: int, integral: bool = True) -> Optional[mpmath.mpc]:
        """The value of :meth:`_numeric_node` with the parameters and the
        argument at ``prec`` bits, mpmath at that precision (by mpmath's
        sums only when ``integral`` is false)."""
        from sympy_extras.core.evalf import numeric_value
        from ._meijerg_numeric import hyper_by_mellin_barnes
        exact = _exact_terminating_value(self._ap, self._bq, self._z)
        if exact is not None:
            with working_precision(prec):
                return mpmath.mpc(mpmath.mpf(exact[0])/exact[1])
        with working_precision(prec):
            # (the parameters as mpmath numbers at that precision, not at the precision found)
            ap, bq, z = _numeric_list(self._ap, prec), _numeric_list(self._bq, prec), numeric_value(self._z, prec)
        if ap is None or bq is None or z is None:
            return None
        if self._z == ONE:
            # (the series at 1 as a sum of quotients of gamma functions, faster than mpmath's extrapolation)
            summed = _series_at_one(self._ap, self._bq, prec)
            if summed is not None:
                return summed
        integral = integral and not any(_nonpositive_integer(b) for b in self._bq)
        if integral and len(ap) == len(bq) + 1 >= 3 and 0 < abs(z - 1) < mpmath.mpf(1)/4:
            integral = False
            try:
                value = hyper_by_mellin_barnes([mpmath.mpc(a) for a in ap], [mpmath.mpc(b) for b in bq], mpmath.mpc(z), prec)
            except (ValueError, ZeroDivisionError, mpmath.libmp.NoConvergence):
                value = None
            if value is not None:
                return value
        try:
            with working_precision(prec):
                return mpmath.mpc(mpmath.hyper(ap, bq, z))
        except (ValueError, ZeroDivisionError, mpmath.libmp.NoConvergence):
            pass
        try:
            # (a sum which mpmath finds to cancel to the last digit, also at a precision of its own: zero below
            # 2**-1000 times its terms, hyper([-1/2, 3/2], [1/2], 1/2) and hyper([3/2], [1/2], -1/2))
            with working_precision(prec):
                return mpmath.mpc(mpmath.hyper(ap, bq, z, zeroprec=max(_ZERO_BITS, 8*prec)))
        except (ValueError, ZeroDivisionError, mpmath.libmp.NoConvergence):
            pass
        if not integral:
            # (a lower parameter 0, -1, ...: not defined, or a polynomial which mpmath sums; or tried)
            return None
        try:
            return hyper_by_mellin_barnes([mpmath.mpc(a) for a in ap], [mpmath.mpc(b) for b in bq], mpmath.mpc(z), prec)
        except (ValueError, ZeroDivisionError, mpmath.libmp.NoConvergence):
            return None

    # PORTED FROM SYMPY: sympy/functions/special/hyper.py:hyper.eta
    @property
    def eta(self) -> Expr:
        """``sum(ap) - sum(bq)``, which decides the convergence on the circle."""
        return sub(add(*self.ap), add(*self.bq))

    # PORTED FROM SYMPY: sympy/functions/special/hyper.py:hyper.convergence_statement
    @property
    def convergence_statement(self) -> Union[bool, 'Boolean']:
        """The condition under which the series converges (``False`` for a
        zero radius, ``True`` for an infinite one, as SymPy)."""
        from sympy_extras.core.logic import and_, or_
        from sympy_extras.core.relational import ne
        from sympy_extras.functions.elementary.complexes import abs_, re
        from sympy_extras.core.logic import false, not_, true
        from sympy_extras.functions.elementary.piecewise import Piecewise

        def statement(R: Expr) -> Boolean:
            if isinstance(R, Piecewise):
                # a radius which depends on the parameters: each case with its own statement
                cases: list[Boolean] = []
                before: Boolean = true
                for pair in R.args:
                    cases.append(and_(before, pair.cond, statement(pair.expr)))
                    before = and_(before, not_(pair.cond))
                return or_(*cases)
            if R == 0:
                return false
            if R == oo:
                return true
            e = self.eta
            z = self.argument
            c1 = and_(re(e) < 0, abs_(z) <= 1)
            c2 = and_(0 <= re(e), re(e) < 1, abs_(z) <= 1, ne(z, 1))
            c3 = and_(re(e) >= 1, abs_(z) < 1)
            return or_(c1, c2, c3)

        R = self.radius_of_convergence
        if R == 0:
            return False
        if R == oo:
            return True
        if isinstance(R, Piecewise):
            from sympy_extras.logic.boolsimp import simplify_boolean, simplify_univariate
            return simplify_univariate(simplify_boolean(statement(R)))
        return statement(R)

    # PORTED FROM SYMPY: sympy/functions/special/hyper.py:hyper.radius_of_convergence
    @property
    def radius_of_convergence(self) -> Expr:
        """The radius of convergence of the defining series: 0, 1 or oo
        (a nonpositive integer parameter can terminate it), with cases for
        the integer parameters of unknown sign."""
        return _radius_of_convergence(list(self._ap), list(self._bq))


def _radius_of_convergence(ap: list[Expr], bq: list[Expr]) -> Expr:
    """The radius of the series of the parameters ``ap``, ``bq``.

    A numerator a which is a nonpositive integer ends the series after the
    term -a; a denominator b which is one makes the term 1 - b a division
    by zero, unless some a >= b ended the series before (equal parameters
    which are nonpositive integers are not cancelled by ``hyper``: the
    series ends there; the others do not change the radius). The series is not defined
    (radius 0) when a division by zero comes first, a polynomial (radius
    oo) when it ends, and the general rule holds otherwise. SymPy pairs
    every b with an a of its own and forgets the end of the series once
    the pairs are made: hyper((-1, 1, 2), (-4,), z) = 1 + z/2 has the
    radius 0 there, and a symbolic nonpositive integer gets the general
    rule."""
    from sympy_extras.core.logic import and_, false, not_, or_, true
    from sympy_extras.core.relational import ge, gt, le
    from sympy_extras.functions.elementary.piecewise import piecewise

    def may_be_nonpositive_integer(a: Expr) -> bool:
        return a.is_integer is True and a.is_positive is not True

    tops = [a for a in ap if may_be_nonpositive_integer(a)]
    bottoms = [b for b in bq if may_be_nonpositive_integer(b)]
    zero = Integer(0)
    defined = and_(*[or_(gt(b, zero), *[and_(le(a, zero), ge(a, b)) for a in tops]) for b in bottoms])
    ends = or_(*[le(a, zero) for a in tops])
    general: Expr
    if len(ap) == len(bq) + 1:
        general = ONE
    elif len(ap) <= len(bq):
        general = oo
    else:
        general = zero
    cases: list[tuple[Expr, Boolean]] = []
    if defined == false:
        cases.append((zero, true))
    else:
        if defined != true:
            cases.append((zero, not_(defined)))
        if ends == true:
            cases.append((oo, true))
        elif ends == false:
            cases.append((general, true))
        else:
            cases.extend([(oo, ends), (general, true)])
    if len(cases) == 1:
        return cases[0][0]
    return piecewise(*cases)

def hyper(ap: Parameters, bq: Parameters, z: ExprLike) -> Expr:
    """``hyper(ap, bq, z)`` as SymPy builds it: the parameters common to
    ``ap`` and ``bq`` cancelled, both lists ordered; not as SymPy, a series
    which ends (an upper parameter ``-m``, a nonpositive integer, and no
    lower one from ``-m + 1`` to 0) with rational parameters and a
    rational argument is its value, a rational number (up to ``m =
    1000``).

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions.special.hyper import hyper
    >>> n = Symbol('n', integer=True, nonnegative=True)
    >>> h = hyper((-n, -n, -n), (1, 1), -1)
    >>> h, [h.subs(n, j) for j in range(5)]
    (hyper((-n, -n, -n), (1, 1), -1), [1, 2, 10, 56, 346])
    """
    from sympy_extras.core.parameters import global_parameters
    top, bottom = _parameters(ap), _parameters(bq)
    if not global_parameters.evaluate:
        return Hyper(_ordered(top), _ordered(bottom), z)
    counted_top, counted_bottom = Counter(top), Counter(bottom)
    # (not a nonpositive integer: the series ends there, the terms beyond being 0/0, and hyper((0,), (0,), z) is 1,
    # not exp(z), the value of the sum of (-1)**k*binomial(n, k)/RisingFactorial(a, k) at a = 0, n = 0, where it was
    # e; SymPy cancels them too)
    common = Counter({p: c for p, c in (counted_top & counted_bottom).items() if not _nonpositive_integer(p)})
    counted_top -= common
    counted_bottom -= common
    new_top = [k for k in sorted(counted_top, key=default_sort_key) for _ in range(counted_top[k])]
    new_bottom = [k for k in sorted(counted_bottom, key=default_sort_key) for _ in range(counted_bottom[k])]
    argument = to_expr(z)
    # (not SymPy's: a terminating series with rational parameters and argument is its rational value, the
    # polynomial at the argument: hyper((-n, -n, -n), (1, 1), -1), the sum of binomial(n, k)**3, is 56 at n = 3,
    # as the sum; SymPy keeps hyper((-3, -3, -3), (1, 1), -1) until hyperexpand)
    exact = _exact_terminating_value(new_top, new_bottom, argument)
    if exact is not None:
        return Rational(exact[0], exact[1])
    return Hyper(new_top, new_bottom, _unpolarified_argument(new_top, new_bottom, argument))


# PORTED FROM SYMPY: sympy/functions/special/hyper.py:hyper.eval
def _unpolarified_argument(ap: Sequence[Expr], bq: Sequence[Expr], z: Expr) -> Expr:
    """The argument without its polar numbers where the series is entire
    (``p <= q``) or converges on ``|z| <= 1`` (``p = q + 1``): the
    function is single valued there (``hyperexpand`` leaves
    ``hyper((1/6,), (1/2,), exp_polar(I*pi))`` when it finds no formula)."""
    from sympy_extras.core.logic import BooleanTrue
    from sympy_extras.core.relational import le
    from sympy_extras.functions.elementary.complexes import abs_, unpolarify
    if len(ap) <= len(bq) or (len(ap) == len(bq) + 1 and isinstance(le(abs_(z), 1), BooleanTrue)):
        return unpolarify(z)
    return z


# PORTED FROM SYMPY: sympy/functions/special/hyper.py:meijerg
class MeijerG(Expr):
    """The Meijer G-function ``meijerg(an, aother, bm, bother, z)``, printed
    as SymPy's ``meijerg(((an), (aother)), ((bm), (bother)), z)``."""

    __slots__ = ('_an', '_aother', '_bm', '_bother', '_z')
    #: SymPy's class is a Function
    is_Function = True

    def __init__(self, an: Parameters, aother: Parameters, bm: Parameters, bother: Parameters, z: ExprLike) -> None:
        self._an: Final[tuple[Expr, ...]] = _parameters(an)
        self._aother: Final[tuple[Expr, ...]] = _parameters(aother)
        self._bm: Final[tuple[Expr, ...]] = _parameters(bm)
        self._bother: Final[tuple[Expr, ...]] = _parameters(bother)
        self._z: Final[Expr] = to_expr(z)
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (Tuple(Tuple(*self._an), Tuple(*self._aother)), Tuple(Tuple(*self._bm), Tuple(*self._bother)), self._z)

    @property
    def an(self) -> tuple[Expr, ...]:
        return self._an

    @property
    def aother(self) -> tuple[Expr, ...]:
        return self._aother

    @property
    def bm(self) -> tuple[Expr, ...]:
        return self._bm

    @property
    def bother(self) -> tuple[Expr, ...]:
        return self._bother

    @property
    def ap(self) -> tuple[Expr, ...]:
        """All the ``a`` parameters, ``an`` then ``aother``."""
        return self._an + self._aother

    @property
    def bq(self) -> tuple[Expr, ...]:
        """All the ``b`` parameters, ``bm`` then ``bother``."""
        return self._bm + self._bother

    # PORTED FROM SYMPY: sympy/functions/special/hyper.py:meijerg.nu
    @property
    def nu(self) -> Expr:
        """``sum(bq) - sum(ap)``, a quantity of the convergence region of the
        Mellin–Barnes integral."""
        total: Expr = Integer(0)
        for b in self.bq:
            total = add(total, b)
        for a in self.ap:
            total = sub(total, a)
        return total

    # PORTED FROM SYMPY: sympy/functions/special/hyper.py:meijerg.delta
    @property
    def delta(self) -> Rational:
        """``m + n - (p + q)/2``, a quantity of the convergence region of the
        Mellin–Barnes integral.

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.functions.special.hyper import meijerg
        >>> g = meijerg([], [], [Symbol('a')], [Symbol('b')], Symbol('z'))
        >>> g.delta, g.nu
        (0, a + b)
        """
        return Rational(2 * (len(self._bm) + len(self._an)) - len(self.ap) - len(self.bq), 2)

    # PORTED FROM SYMPY: sympy/functions/special/hyper.py:meijerg.get_period
    def get_period(self) -> Expr:
        """The period of the function in ``log(z)``: ``2*pi`` times the least
        common multiple of the denominators of the rational ``bm`` (``an``,
        for ``p > q``; both for ``p = q``), ``oo`` when a parameter is not
        rational or two of them differ by an integer.

        >>> from sympy_extras.core import Rational, Symbol
        >>> from sympy_extras.functions.special.hyper import meijerg
        >>> z = Symbol('z')
        >>> meijerg([], [], [0], [], z).get_period(), meijerg([], [], [Rational(1, 2)], [0], z).get_period()
        (2*pi, 4*pi)
        >>> meijerg([], [], [0, 1], [], z).get_period()
        oo
        """
        from math import lcm
        from sympy_extras.core.mod import mod
        from sympy_extras.core.numbers import pi
        from sympy_extras.simplify.simplify import simplify

        def compute(parameters: Sequence[Expr]) -> Optional[int]:
            # None for SymPy's oo: a parameter not rational, or two
            # differing by an integer
            for i, b in enumerate(parameters):
                if not isinstance(b, Rational):
                    return None
                for other in parameters[i + 1:]:
                    r = mod(simplify(sub(b, other)), Integer(1))
                    if isinstance(r, Integer) and r == 0:
                        return None
            period = 1
            for b in parameters:
                if isinstance(b, Rational):
                    period = lcm(period, b.q)
            return period

        beta = compute(self._bm)
        alpha = compute(self._an)
        p, q = len(self.ap), len(self.bq)
        if p == q:
            if alpha is None or beta is None:
                return oo
            return mul(Integer(2), mul(pi, Integer(lcm(alpha, beta))))
        if p < q:
            return oo if beta is None else mul(Integer(2), mul(pi, Integer(beta)))
        return oo if alpha is None else mul(Integer(2), mul(pi, Integer(alpha)))

    # PORTED FROM SYMPY: sympy/core/function.py:Function._eval_nseries (meijerg has none of its own)
    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        from sympy_extras.core.coreerrors import PoleError
        from sympy_extras.core.function import _generic_function_nseries
        from sympy_extras.simplify.hyperexpand import hyperexpand
        if not _depends(self.ap + self.bq, x) and self._at_zero_or_infinity(x, cdir):
            # not SymPy's: the expansions by the residues of the Mellin-Barnes integral (the series at 0 of
            # meijerg(((1/3,), (1/2,)), ((1/7, 2/9), (1/5,)), x) was meijerg(..., 0) + O(x), its value at 0
            # being 0, and the limits at infinity of the functions without a closed form stayed)
            from ._meijerg_expansions import g_expansion
            found = g_expansion(self.an, self.aother, self.bm, self.bother, self.argument, x, n, logx, cdir)
            if found is not None:
                return found
            closed = hyperexpand(self)
            if closed.has(MeijerG, nan, zoo):
                raise PoleError('meijerg has no expansion here: %s' % (self,))
            return closed._eval_nseries(x, n, logx, cdir)
        try:
            generic = _generic_function_nseries(self, x, n, logx, cdir)
        except PoleError:
            # the derivatives at 0 are zoo*meijerg(..., 0), the terms of SymPy's series; the closed form has one
            closed = hyperexpand(self)
            if closed.has(MeijerG, nan, zoo):
                raise
            return closed._eval_nseries(x, n, logx, cdir)
        if generic is None:
            an, aother, bm, bother = self.an, self.aother, self.bm, self.bother
            return _asymptotic_nseries('meijerg', an + aother + bm + bother, self.argument,
                                       lambda w: MeijerG(an, aother, bm, bother, w), x, n, logx)
        return generic

    # PORTED FROM SYMPY: sympy/functions/special/hyper.py:meijerg._eval_as_leading_term
    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        """Where the argument tends to 0 or to an infinity, the first
        residues of the Mellin-Barnes integral (not SymPy's: it takes the
        leading term of the closed form, and recursed without end on a
        function without one); otherwise SymPy's rule.

        Symbolic parameters are generic (two collide only when their
        difference is an integer); the leading term is 0 where the residue
        series converges and has no term; where it has none and diverges
        (``G^{q,0}_{p,q}`` at infinity) the exponential of Luke's
        expansion is kept as a factor (docs/conventions.md, "Meijer G and
        hypergeometric functions at 0 and infinity").

        Examples
        ========

        >>> from sympy_extras.core import Rational, Symbol
        >>> from sympy_extras.functions import meijerg
        >>> x = Symbol('x', positive=True)
        >>> meijerg([], [], [Rational(1, 7), Rational(2, 9)], [], 1/x).as_leading_term(x)
        sqrt(pi)*x**(17/252)*exp(-2/sqrt(x))
        """
        from sympy_extras.simplify.hyperexpand import hyperexpand
        if not _depends(self.ap + self.bq, x) and self._at_zero_or_infinity(x, cdir):
            from ._meijerg_expansions import g_leading_term
            found = g_leading_term(self.an, self.aother, self.bm, self.bother, self.argument, x, logx, cdir)
            if found is not None:
                return found
        closed = hyperexpand(self)
        if closed == self or closed.has(MeijerG):
            raise NotImplementedError('meijerg has no leading term here: %s' % (self,))
        return closed.as_leading_term(x, logx=logx, cdir=cdir)

    def _at_zero_or_infinity(self, x: Symbol, cdir: Expr) -> bool:
        """Whether the argument tends to 0 or to an infinity as ``x``
        tends to 0 from the side ``cdir``."""
        from sympy_extras.core.limits import limit
        from sympy_extras.functions.elementary.complexes import re
        if x not in self.argument.free_symbols:
            return False
        try:
            x0 = limit(self.argument, x, Integer(0), '-' if re(cdir).is_negative is True else '+')
        except (NotImplementedError, ValueError):
            return False
        return x0.is_zero is True or x0.is_infinite is True

    @property
    def argument(self) -> Expr:
        return self._z

    @classmethod
    def class_key(cls) -> ClassKey:
        return (4, 10000, 'AppliedSymPyFunction')

    def _compare_name(self) -> str:
        return 'meijerg'

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        first, second, z = args
        if not (isinstance(first, Tuple) and isinstance(second, Tuple) and isinstance(z, Expr)):
            raise TypeError("meijerg takes two pairs of parameter tuples and an expression")
        lists = [first.args[0], first.args[1], second.args[0], second.args[1]]
        if not all(isinstance(t, Tuple) for t in lists):
            raise TypeError("meijerg takes two pairs of parameter tuples")
        an, aother, bm, bother = (_parameters(t) for t in lists if isinstance(t, Tuple))
        return meijerg(an, aother, bm, bother, z)

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        # the arguments are two pairs of tuples and the argument, not the
        # five arguments of the constructor (xreplace raised TypeError)
        first, second, z = args
        if not (isinstance(first, Tuple) and isinstance(second, Tuple) and isinstance(z, Expr)):
            raise TypeError("meijerg takes two pairs of parameter tuples and an expression")
        lists = [first.args[0], first.args[1], second.args[0], second.args[1]]
        if not all(isinstance(t, Tuple) for t in lists):
            raise TypeError("meijerg takes two pairs of parameter tuples")
        an, aother, bm, bother = (_parameters(t) for t in lists if isinstance(t, Tuple))
        return MeijerG(an, aother, bm, bother, z)

    def _sympystr(self, printer: NodePrinter) -> str:
        first = Tuple(Tuple(*self._an), Tuple(*self._aother))
        second = Tuple(Tuple(*self._bm), Tuple(*self._bother))
        return 'meijerg(%s, %s, %s)' % (printer.doprint(first), printer.doprint(second), printer.doprint(self._z))

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}

    # PORTED FROM SYMPY: sympy/functions/special/hyper.py:meijerg.fdiff
    def derivative_in_argument(self) -> Expr:
        z = self._z
        if self._an:
            lowered = (sub(self._an[0], ONE),) + self._an[1:]
            g = meijerg(lowered, self._aother, self._bm, self._bother, z)
            return mul(div(ONE, z), add(mul(sub(self._an[0], ONE), self), g))
        if self._bm:
            raised = (add(self._bm[0], ONE),) + self._bm[1:]
            g = meijerg(self._an, self._aother, raised, self._bother, z)
            return mul(div(ONE, z), sub(mul(self._bm[0], self), g))
        return Integer(0)

    # PORTED FROM SYMPY: sympy/functions/special/hyper.py:TupleParametersBase._eval_derivative
    def _eval_derivative_node(self, s: Symbol) -> Optional[Expr]:
        from sympy_extras.core.function import Derivative, diff
        params = self._an + self._aother + self._bm + self._bother
        if not _depends(params, s):
            return mul(self.derivative_in_argument(), diff(self._z, s))
        try:
            res: Expr = Integer(0)
            for i, p in enumerate(params):
                m = diff(p, s)
                if not (m.is_Number and m == 0):
                    res = res + self._diff_wrt_parameter(i) * m
            return res + mul(self.derivative_in_argument(), diff(self._z, s))
        except NotImplementedError:
            return Derivative(self, s)

    # PORTED FROM SYMPY: sympy/functions/special/hyper.py:meijerg._diff_wrt_parameter
    def _diff_wrt_parameter(self, idx: int) -> Expr:
        """The derivative in the parameter ``idx`` (over ``an``,
        ``aother``, ``bm``, ``bother``): ``log(z)*G`` minus G-functions, when
        the other parameters pair up by integer differences (then the other
        gamma factors of the Mellin transform reduce to rational functions;
        the digamma difference equation gives the G-functions)."""
        from sympy_extras.core.mod import mod
        from sympy_extras.functions.elementary.exponential import log
        from sympy_extras.simplify.simplify import simplify
        an, ap, bm, bq = list(self._an), list(self._aother), list(self._bm), list(self._bother)
        if idx < len(an):
            an.pop(idx)
        else:
            idx -= len(an)
            if idx < len(ap):
                ap.pop(idx)
            else:
                idx -= len(ap)
                if idx < len(bm):
                    bm.pop(idx)
                else:
                    bq.pop(idx - len(bm))
        pairs1: list[tuple[Expr, Expr]] = []
        pairs2: list[tuple[Expr, Expr]] = []
        for l1, l2, pairs in [(an, bq, pairs1), (ap, bm, pairs2)]:
            while l1:
                x = l1.pop()
                found: Optional[int] = None
                for i, y in enumerate(l2):
                    r = mod(simplify(x - y), Integer(1))
                    if r.is_Number and r == 0:
                        found = i
                        break
                if found is None:
                    raise NotImplementedError('Derivative not expressible as G-function?')
                pairs.append((x, l2.pop(found)))
            if l2:
                # not SymPy's, which leaves the digamma functions of these out: the derivative of
                # meijerg([a], [], [0], [], z) in a was log(z) times the function
                raise NotImplementedError('Derivative not expressible as G-function?')

        def count(e: Expr) -> int:
            # range(n) in SymPy: an integer (not SymPy's, which simplifies the difference for the pairs
            # only: the parameters sin(a)**2 and -cos(a)**2 raised TypeError)
            e = simplify(e)
            if not isinstance(e, Integer):
                raise TypeError('%s cannot be interpreted as an integer' % (e,))
            return int(e)

        res: Expr = log(self._z) * self
        for a, b in pairs1:
            sign, n, base = 1, count(a - b), b
            if n < 0:
                sign, n, base = -1, -n, a
            for k in range(n):
                res = res - sign * meijerg(self._an + (base + k + 1,), self._aother, self._bm,
                                           self._bother + (base + k,), self._z)
        for a, b in pairs2:
            sign, n, base = 1, count(b - a), a
            if n < 0:
                sign, n, base = -1, -n, b
            for k in range(n):
                res = res - sign * meijerg(self._an, self._aother + (base + k + 1,), self._bm + (base + k,),
                                           self._bother, self._z)
        return res

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        """The value, at a polar argument ``w*exp_polar(2*pi*I*k)`` on the
        sheet of the Riemann surface of the logarithm it is written on
        (the G-function is not single-valued): with an argument
        ``theta`` beyond ``(-pi, pi]``, mpmath's ``meijerg(..., z', r)``
        evaluates ``G(z'**(1/r))`` with ``z' = |z|**(1/n)*exp(I*theta/n)``
        and ``r = 1/n`` (SymPy's ``meijerg._eval_evalf`` does the same
        for ``exp_polar``). The bug: the value of the Laplace transform
        ``meijerg(..., polar_lift(s)**2/16)`` of ``sqrt(t)*erfc(2*t)`` at
        ``s = -1/2 + I/2`` was that of the principal sheet, argument
        ``-pi/2`` instead of ``3*pi/2``."""
        from sympy_extras.core.evalf import numeric_value
        from sympy_extras.functions.elementary.complexes import polar_sheet
        from ._meijerg_numeric import integral_first, mellin_barnes_value
        lists = [_numeric_list(p, prec) for p in _cancelled_g_parameters(self._an, self._aother, self._bm, self._bother)]
        an, aother, bm, bother = lists
        if an is None or aother is None or bm is None or bother is None:
            return None
        sheet = polar_sheet(self._z, prec)
        point = sheet[0] if sheet is not None else numeric_value(self._z, prec)
        if point is None:
            return None
        with working_precision(prec):
            modulus = abs(point)
            angle = mpmath.arg(point) + (2*mpmath.pi*sheet[1] if sheet is not None else 0)
        integral: Optional[mpmath.mpc] = None
        tried = False
        # not mpmath's alone: on the circle |z| = 1 of a function with p = q its series diverge or do not
        # converge in time (the G-functions of SymPy's variance of an arcsine distribution, at 1); and where
        # they do not give a value, the Mellin-Barnes integral (:mod:`._meijerg_numeric`)
        if integral_first(len(an) + len(aother), len(bm) + len(bother), len(bm) + len(an), modulus, angle):
            tried = True
            integral = mellin_barnes_value(an, aother, bm, bother, modulus, angle, prec)
            if integral is not None:
                return integral
        value = self._mpmath_value(an, aother, bm, bother, point, sheet[1] if sheet is not None else 0, prec)
        if tried or (value is not None and mpmath.isfinite(value)):
            return value
        integral = mellin_barnes_value(an, aother, bm, bother, modulus, angle, prec)
        return value if integral is None else integral

    @staticmethod
    def _mpmath_value(an: list[mpmath.mpc], aother: list[mpmath.mpc], bm: list[mpmath.mpc], bother: list[mpmath.mpc],
                      w: mpmath.mpc, k: int, prec: int) -> Optional[mpmath.mpc]:
        """mpmath's value at ``w*exp_polar(2*pi*I*k)``, ``None`` where it
        fails.

        With ``p = q`` and ``|z| > 1`` the value is the sum of the residues
        at the poles of ``Gamma(1 - a_j + s)``, ``j <= n`` (mpmath's
        ``series=2``): the loop around them is the only contour of the
        definition which converges there (DLMF 16.17), and the vertical
        line, where it converges, gives the same. Not mpmath's default,
        which takes it for ``m + n = p`` only and otherwise continues the
        series at 0 on its principal branch: ``meijerg([], [-4/3, -1/3],
        [1/2], [2/3], 5/2)``, which is 0 (``n = 0``: no such poles), was
        0.00236, and the values at ``|arg z| >= delta*pi`` had no winding
        (``log(1 + z)`` at ``2*exp_polar(2*I*pi)`` was ``log(3)``),
        sympy/sympy#32178 HG6."""
        series = 2 if len(an) + len(aother) == len(bm) + len(bother) and abs(w) > 1 else None
        try:
            with working_precision(prec):
                if k != 0:
                    theta = mpmath.arg(w) + 2 * mpmath.pi * k
                    n = int(mpmath.ceil(abs(theta) / mpmath.pi)) + 1
                    root = mpmath.power(abs(w), mpmath.mpf(1) / n) * mpmath.expj(theta / n)
                    return mpmath.mpc(mpmath.meijerg([an, aother], [bm, bother], root, r=mpmath.mpf(1) / n,
                                                     series=series))
                return mpmath.mpc(mpmath.meijerg([an, aother], [bm, bother], w, series=series))
        except (ValueError, ZeroDivisionError, mpmath.libmp.NoConvergence):
            return None


def _cancelled_g_parameters(an: Sequence[Expr], aother: Sequence[Expr], bm: Sequence[Expr], bother: Sequence[Expr]
                            ) -> tuple[list[Expr], list[Expr], list[Expr], list[Expr]]:
    """The parameter lists without the pairs which cancel in the integrand
    of the Mellin-Barnes integral: an ``a`` of ``aother`` equal to a ``b``
    of ``bm`` (``gamma(b - s)/gamma(a - s) = 1``), an ``a`` of ``an`` equal
    to a ``b`` of ``bother`` (``gamma(1 - a + s)/gamma(1 - b + s) = 1``);
    the function of the lists left is the same (the reductions of the
    order: Y. L. Luke, The Special Functions and Their Approximations,
    vol. 1, 5.4; Prudnikov, Brychkov, Marichev, Integrals and Series,
    vol. 3, 8.2.2).

    The bug: mpmath's ``meijerg`` perturbs the parameters which differ by
    integers, and the perturbation breaks such a pair:
    ``mpmath.meijerg([[], [1]], [[1/2, 1, -1/2, 0], [1]], 1.7**4/256)`` is
    -2.599, the function -2.0547."""
    upper_n, upper_other, lower_m, lower_other = list(an), list(aother), list(bm), list(bother)
    for a in list(upper_other):
        if a in lower_m:
            upper_other.remove(a)
            lower_m.remove(a)
    for a in list(upper_n):
        if a in lower_other:
            upper_n.remove(a)
            lower_other.remove(a)
    return upper_n, upper_other, lower_m, lower_other


def meijerg(an: Parameters, aother: Parameters, bm: Parameters, bother: Parameters, z: ExprLike) -> Expr:
    """``meijerg(an, aother, bm, bother, z)`` as SymPy builds it: each list
    ordered; infinite parameters and an ``a_i - b_j`` (over ``an`` and
    ``bm``) that is a positive integer refused."""
    lists = [_ordered(_parameters(p)) for p in (an, aother, bm, bother)]
    if any(isinstance(a, (Infinity, NegativeInfinity, ComplexInfinity)) for p in lists for a in p):
        raise ValueError("G-function parameters must be finite")
    for a in lists[0]:
        for b in lists[2]:
            d = sub(a, b)
            if isinstance(d, Rational) and d.q == 1 and d.p > 0:
                raise ValueError("no parameter a1, ..., an may differ from any b1, ..., bm by a positive integer")
    return MeijerG(lists[0], lists[1], lists[2], lists[3], z)



# PORTED FROM SYMPY: sympy/functions/special/hyper.py:appellf1
from sympy_extras.core.function import DefinedFunction  # noqa: E402 (the classes above do not need it)


class AppellF1(DefinedFunction):
    """Appell's hypergeometric function ``appellf1(a, b1, b2, c, x, y)``,
    unevaluated (``appellf1`` evaluates): the symmetry ``(b1, x) <-> (b2,
    y)`` put in canonical order, ``1`` at ``x = y = 0``."""

    function_name = 'appellf1'
    nargs = frozenset({6})
    call_nargs = frozenset({6})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        a, b1, b2, c, x, y = args
        if default_sort_key(b1) > default_sort_key(b2):
            return appellf1(a, b2, b1, c, y, x)
        if b1 == b2 and default_sort_key(x) > default_sort_key(y):
            return appellf1(a, b1, b2, c, y, x)
        if x == 0 and y == 0:
            return ONE
        return None

    def fdiff(self, argindex: int) -> Expr:
        from sympy_extras.core.function import Derivative
        a, b1, b2, c, x, y = self.args
        if argindex == 5:
            return mul(div(mul(a, b1), c), appellf1(add(a, ONE), add(b1, ONE), b2, add(c, ONE), x, y))
        if argindex == 6:
            return mul(div(mul(a, b2), c), appellf1(add(a, ONE), b1, add(b2, ONE), add(c, ONE), x, y))
        parameter = self.args[argindex - 1]
        if isinstance(parameter, Symbol):
            return Derivative(self, parameter)
        return DefinedFunction.fdiff(self, argindex)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        try:
            return mpmath.mpc(mpmath.appellf1(*values))
        except (ValueError, ZeroDivisionError, mpmath.libmp.NoConvergence):
            return None

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


def appellf1(a: ExprLike, b1: ExprLike, b2: ExprLike, c: ExprLike, x: ExprLike, y: ExprLike) -> Expr:
    """``appellf1(a, b1, b2, c, x, y)``, evaluated."""
    return AppellF1.apply(to_expr(a), to_expr(b1), to_expr(b2), to_expr(c), to_expr(x), to_expr(y))
