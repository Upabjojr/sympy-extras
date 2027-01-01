r"""Limits at infinity by elementary enclosures of the gamma functions.

Gruntz's algorithm expands ``loggamma(u)`` by Stirling's series in the
most rapidly varying subexpression; when ``u`` is itself a gamma function
of the variable (``digamma(log(gamma(log(gamma(x)))))``) the nested series
took minutes, or did not finish. Here every gamma function, logarithm of
a gamma function, digamma function and harmonic number of an argument
``u`` which tends to ``+oo`` is replaced by elementary bounds which hold
for every real ``u > 0`` [1]_:

.. math::

    S(u) < \log\Gamma(u) < S(u) + \frac{1}{12u}, \qquad
    S(u) = (u - \tfrac12)\log u - u + \tfrac12\log(2\pi),

    \log u - \frac{1}{2u} - \frac{1}{12u^2} < \psi(u) < \log u - \frac{1}{2u},

(DLMF 5.6.1, and 5.9.13 with ``0 < 1/(e**t - 1) - 1/t + 1/2 < t/12`` for
``t > 0``; ``harmonic(u) = psi(u + 1) + EulerGamma``), and, from these and
``1 + y <= exp(y) <= 1 + y + y**2`` for ``|y| <= 1``,
``u - 1/2 - 1/(12*u) < exp(psi(u)) < u - 1/2 + 1/(4*u)`` for ``u >= 1``
(``exp(psi(u))`` within ``u*exp(-1/(2*u))`` and ``u*exp(-1/(2*u) -
1/(12*u**2))`` would leave the quotient below to Gruntz's algorithm,
which takes minutes on the exponential of it). The bounds go up
through the expression by monotony: sums, products and powers of terms of
known signs, ``exp``, ``log``, ``atan`` and the functions above (increasing
for ``u > 3/2``), each subexpression enclosed as ``lo(x) <= f(x) <=
hi(x)`` for ``x`` large enough with elementary ``lo`` and ``hi`` (equal for
a subexpression without such a function). When the limits of ``lo`` and
``hi`` are the same, the expression has that limit (squeezed between
them); otherwise nothing is concluded. The limits of the bounds have no
gamma functions left: they are found part by part where the parts have
limits which add or multiply (:func:`limit_by_parts`), and by Gruntz's
algorithm otherwise. ``core/limits.py`` tries this after 10 seconds of the
usual route (docs/conventions.md, "Limits of gamma functions of gamma
functions").

Examples
========

>>> from sympy_extras.core import E, Symbol, oo, sqrt
>>> from sympy_extras.functions import digamma, exp, gamma, log
>>> from sympy_extras.series.enclosures import enclosed_limit
>>> x = Symbol('x')
>>> enclosed_limit(log(gamma(log(gamma(x))))/(x*log(x)**2), x, oo)
1
>>> f = digamma(log(gamma(log(gamma(x)))))
>>> enclosed_limit((2*x*sqrt(E) - 2*E*exp(exp(f)) - E)/x, x, oo)
-oo

References
==========

.. [1] NIST Digital Library of Mathematical Functions, 5.6.1 and 5.9.13,
       https://dlmf.nist.gov/5.6, https://dlmf.nist.gov/5.9
"""
from __future__ import annotations

from typing import Optional

from sympy_extras.core.add import Add, add
from sympy_extras.core.coreerrors import PoleError
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import EulerGamma, Infinity, Integer, NegativeInfinity, Rational, oo, pi
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.combinatorial.numbers import Harmonic
from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
from sympy_extras.functions.elementary.trigonometric import Atan, atan
from sympy_extras.functions.special.gamma_functions import DiGamma, Gamma, LogGamma, PolyGamma

__all__ = ['enclosed_limit', 'limit_by_parts', 'nested_gamma_functions']

#: an enclosure ``(lo, hi)``: ``lo(x) <= f(x) <= hi(x)`` for ``x`` large enough
Enclosure = tuple[Expr, Expr]


def _stirling(u: Expr, x: Symbol) -> Expr:
    """``(u - 1/2)*log(u) - u + log(2*pi)/2`` for a ``u`` which goes to
    ``+oo``."""
    return (u - Rational(1, 2))*_log_of(u, x) - u + log(2*pi)/2


def _log_of(u: Expr, x: Symbol) -> Expr:
    """``log(u)`` of a ``u`` positive for ``x`` large enough, split where
    the signs of the parts are known (:func:`_logarithm`):
    ``log(sqrt(2*pi)*exp(S))`` is ``log(2*pi)/2 + S``, on which Gruntz's
    algorithm is much faster."""
    split = _logarithm(u, x)
    return log(u) if split is None else split


def _family_argument(e: Expr) -> Optional[Expr]:
    """The argument ``u`` of ``gamma(u)``, ``loggamma(u)``,
    ``polygamma(0, u)``, ``digamma(u)`` or ``harmonic(u)``; ``None`` for
    another expression."""
    if isinstance(e, (Gamma, LogGamma, DiGamma)) or (isinstance(e, Harmonic) and len(e.args) == 1):
        u = e.args[0]
        return u if isinstance(u, Expr) else None
    if isinstance(e, PolyGamma) and e.args[0] == 0:
        u = e.args[1]
        return u if isinstance(u, Expr) else None
    return None


def nested_gamma_functions(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` has a gamma function (of the kinds above) of an
    argument which has another one of the variable ``x``."""
    def depth(node: Expr) -> int:
        if x not in node.free_symbols:
            return 0
        u = _family_argument(node)
        inner = max([depth(a) for a in node.args if isinstance(a, Expr)], default=0)
        return inner + 1 if u is not None else inner
    return depth(e) >= 2


def _full_limit(e: Expr, x: Symbol) -> Optional[Expr]:
    """The limit of ``e`` at ``oo`` by :func:`limit`, ``None`` when it is
    not found."""
    from sympy_extras.core.limits import Limit, limit
    try:
        found = limit(e, x, oo)
    except (NotImplementedError, ValueError, TypeError, PoleError):
        return None
    return None if isinstance(found, Limit) or found.has(x) or found.has(Limit) else found


def _infinite_sign(v: Expr) -> int:
    """1 for ``oo``, -1 for ``-oo``, 0 for another value."""
    return 1 if isinstance(v, Infinity) else -1 if isinstance(v, NegativeInfinity) else 0


def _sign_of_value(v: Expr) -> Optional[int]:
    """The sign of a real limit value (``oo`` and ``-oo`` too); ``None``
    when it is not known or the value is not real."""
    if v.is_extended_positive is True:
        return 1
    if v.is_extended_negative is True:
        return -1
    if v.is_zero is True:
        return 0
    return None


def limit_by_parts(e: Expr, x: Symbol, depth: int = 0) -> Optional[Expr]:
    """The limit of ``e`` at ``oo`` from the limits of its parts where
    they combine without an indeterminate form (sums without ``oo -
    oo``, products without ``0*oo``, ``exp``, ``log`` and ``atan`` of a
    limit, powers with a constant exponent), by :func:`limit` for the
    other nodes; ``None`` when it is not found. ``oo - oo`` is decided by
    the limit of the quotient of the two infinite parts (``P + N`` is
    ``-oo`` where ``-N/P`` tends to ``oo``), ``0*oo`` of factors of known
    signs by the limit of the sum of their logarithms; :func:`limit` takes
    what is left. The bounds of the enclosures are nested logarithms of
    sums, on which Gruntz's algorithm took minutes: ``log(L) - 1/(2*L)``
    with ``L`` Stirling's form of Stirling's form of ``x``, whose limit is
    that of ``log(L)``."""
    if x not in e.free_symbols:
        return e if _sign_of_value(e) is not None or e.is_extended_real is True else None
    key = (e, x)
    if key in _FOUND:
        return _FOUND[key]
    found = _by_parts(e, x, depth)
    if found is None:
        found = _full_limit(e, x)
    _FOUND[key] = found
    return found


#: how many quotients (for ``oo - oo``) and sums of logarithms (for ``0*oo``) :func:`limit_by_parts` takes
#: inside one another before it asks :func:`limit` (with more, the iterated logarithms of the quotients of the
#: quotients took minutes)
_TRICKS = 2

#: the limits found by :func:`limit_by_parts` in the enclosure being examined (cleared by :func:`enclosed_limit`)
_FOUND: dict[tuple[Expr, Symbol], Optional[Expr]] = {}




def _by_parts(e: Expr, x: Symbol, depth: int) -> Optional[Expr]:
    """:func:`limit_by_parts` at the top of ``e``: ``None`` for a node it
    does not decide."""
    if isinstance(e, Add):
        return _sum_by_parts([as_expr(a) for a in e.args], x, depth)
    if isinstance(e, Mul):
        return _product_by_parts([as_expr(a) for a in e.args], x, depth)
    if isinstance(e, Exp):
        v = limit_by_parts(as_expr(e.args[0]), x, depth)
        if v is None:
            return None
        return oo if _infinite_sign(v) == 1 else Integer(0) if _infinite_sign(v) == -1 \
            else exp(v) if v.is_extended_real is True else None
    if isinstance(e, Atan):
        v = limit_by_parts(as_expr(e.args[0]), x, depth)
        if v is None:
            return None
        return atan(v) if v.is_extended_real is True or _infinite_sign(v) else None
    if isinstance(e, Log) and len(e.args) == 1:
        v = limit_by_parts(as_expr(e.args[0]), x, depth)
        if v is None:
            return None
        if _infinite_sign(v) == 1:
            return oo
        if v.is_zero is True and _eventual_sign(as_expr(e.args[0]), x) == 1:
            return -oo
        return log(v) if v.is_extended_positive is True and v.is_finite is True else None
    if isinstance(e, Pow) and x not in e.exp.free_symbols and e.exp.is_extended_real is True:
        v = limit_by_parts(e.base, x, depth)
        if v is None:
            return None
        if _infinite_sign(v) == 1:
            return oo if e.exp.is_extended_positive is True else Integer(0) \
                if e.exp.is_extended_negative is True else None
        if v.is_finite is True and (v.is_extended_positive is True
                                    or isinstance(e.exp, Integer) and v.is_extended_nonzero is True):
            return Pow(v, e.exp)
        return None
    return None


def _sum_by_parts(terms: list[Expr], x: Symbol, depth: int) -> Optional[Expr]:
    """The limit of a sum of ``terms``."""
    values = [limit_by_parts(a, x, depth) for a in terms]
    known = [v for v in values if v is not None]
    if len(known) != len(values) or any(v.is_extended_real is not True and not _infinite_sign(v) for v in known):
        return None
    signs = {_infinite_sign(v) for v in known}
    if 1 in signs and -1 in signs:
        # oo - oo: P + N by the limit of -N/P, plus the finite terms
        positive = add(*[a for a, v in zip(terms, known) if _infinite_sign(v) == 1])
        negative = add(*[a for a, v in zip(terms, known) if _infinite_sign(v) == -1])
        finite = [v for v in known if not _infinite_sign(v)]
        ratio = _product_by_parts([-negative, Pow(positive, Integer(-1))], x, depth + 1) if depth < _TRICKS else None
        if ratio is None or ratio == 1 or ratio.is_extended_nonnegative is not True:
            found = _full_limit(positive + negative, x)
            return None if found is None else add(found, *finite)
        return oo if ratio.is_zero is True or (ratio.is_finite is True and (ratio - 1).is_extended_negative is True) \
            else -oo
    if 1 in signs:
        return oo
    if -1 in signs:
        return -oo
    return add(*known)


def _product_by_parts(factors: list[Expr], x: Symbol, depth: int) -> Optional[Expr]:
    """The limit of a product of ``factors``."""
    values = [limit_by_parts(a, x, depth) for a in factors]
    known = [v for v in values if v is not None]
    if len(known) != len(values):
        return None
    if not any(_infinite_sign(v) for v in known):
        return mul(*known) if all(v.is_extended_real is True for v in known) else None
    signs = [_sign_of_value(v) for v in known]
    if any(s is None for s in signs):
        return None
    if not any(s == 0 for s in signs):
        product = 1
        for s in signs:
            product *= s if s is not None else 0
        return oo if product == 1 else -oo
    # 0*oo: the factors which go to 0 or an infinity, of known signs, by the sum of the logarithms of their
    # moduli; the others are constants in the limit
    moving = [(a, v) for a, v in zip(factors, known) if _infinite_sign(v) or v.is_zero is True]
    rest = [v for v in known if not (_infinite_sign(v) or v.is_zero is True)]
    sums = [a for a, _ in moving if isinstance(a, Add)]
    if len(sums) == 1:
        # a sum times the others, distributed: (2*x - exp(F))/x is 2 - exp(F)/x, where the quotient of the
        # logarithm of the sum by log(x) took half a minute
        others = [a for a, _ in moving if a is not sums[0]]
        distributed = _sum_by_parts([mul(as_expr(term), *others) for term in sums[0].args], x, depth)
        if distributed is not None:
            return limit_by_parts(mul(distributed, *rest), x)
    sign = 1
    logarithms: list[Expr] = []
    for a, v in moving:
        s = _infinite_sign(v) or _eventual_sign(a, x)
        if s is None or s == 0:
            return None
        sign *= s
        logarithm = _logarithm(s*a, x)
        if logarithm is None:
            return None
        logarithms.append(logarithm)
    total = _sum_by_parts(logarithms, x, depth + 1) if depth < _TRICKS else None
    if total is None:
        found = _full_limit(mul(*[a for a, _ in moving]), x)
        return None if found is None else limit_by_parts(mul(found, *rest), x)
    if _infinite_sign(total) == 1:
        value: Expr = sign*oo
    elif _infinite_sign(total) == -1:
        value = Integer(0)
    else:
        value = sign*exp(total)
    return limit_by_parts(mul(value, *rest), x)


def _logarithm(a: Expr, x: Symbol) -> Optional[Expr]:
    """``log(a)`` of an ``a`` positive for ``x`` large enough, written as
    a sum where the signs of the parts are known: ``log(1/P)`` is
    ``-log(P)`` for ``P > 0`` (its limit by parts was not found: ``log``
    of a limit 0), ``log(exp(u))`` is ``u``; ``None`` for a part whose sign
    is not found."""
    if isinstance(a, Exp) and _real_for_large(as_expr(a.args[0]), x):
        return as_expr(a.args[0])
    if isinstance(a, Pow) and a.exp.is_extended_real is True and x not in a.exp.free_symbols:
        if _eventual_sign(a.base, x) == 1:
            inner = _logarithm(a.base, x)
            return None if inner is None else a.exp*inner
        return log(a)
    if isinstance(a, Mul):
        parts: list[Expr] = []
        sign = 1
        for factor in a.args:
            f = as_expr(factor)
            s = _eventual_sign(f, x)
            if s is None:
                return log(a)
            sign *= s
            inner = _logarithm(s*f, x) if x in f.free_symbols else log(s*f)
            if inner is None:
                return None
            parts.append(inner)
        return add(*parts) if sign == 1 else None
    return log(a)


def _eventual_sign(e: Expr, x: Symbol) -> Optional[int]:
    """1 or -1 when ``e`` is positive or negative for ``x`` large enough
    (by its limit, or by the sign of Gruntz's algorithm when that is 0);
    ``None`` when this is not found."""
    if x not in e.free_symbols:
        if e.is_extended_positive is True:
            return 1
        if e.is_extended_negative is True:
            return -1
        return None
    # by the form first: the sign of Gruntz's algorithm for an exponential of an exponent whose facts do not say
    # that it is real took a minute
    if isinstance(e, Exp) and _real_for_large(as_expr(e.args[0]), x):
        return 1
    if isinstance(e, Mul):
        product = 1
        for factor in e.args:
            s = _eventual_sign(as_expr(factor), x)
            if s is None:
                break
            product *= s
        else:
            return product
    if isinstance(e, Pow) and x not in e.exp.free_symbols and e.exp.is_extended_real is True:
        s = _eventual_sign(e.base, x)
        if s == 1:
            return 1
        if s == -1 and isinstance(e.exp, Integer):
            return 1 if e.exp.p % 2 == 0 else -1
    found = limit_by_parts(e, x)
    if found is None:
        return None
    if found.is_extended_positive is True:
        return 1
    if found.is_extended_negative is True:
        return -1
    if found.is_zero is True:
        from sympy_extras.core.gruntz import sign
        try:
            direction = sign(e, x)
        except (NotImplementedError, ValueError, TypeError, PoleError):
            return None
        if direction == 1:
            return 1
        if direction == -1:
            return -1
    return None


def _tends_to_infinity(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` tends to ``+oo``."""
    return isinstance(limit_by_parts(e, x), Infinity)


def _has_family(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` has a gamma function of the kinds above with ``x``."""
    if x not in e.free_symbols:
        return False
    if _family_argument(e) is not None:
        return True
    return any(_has_family(a, x) for a in e.args if isinstance(a, Expr))


def _real_for_large(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` is known to be real for ``x`` large enough (``1/log(x)**2``,
    whose facts leave it open for ``x = 1``)."""
    if e.is_extended_real is True:
        return True
    if isinstance(e, (Add, Mul)):
        return all(_real_for_large(as_expr(a), x) for a in e.args)
    if isinstance(e, Exp):
        return _real_for_large(as_expr(e.args[0]), x)
    if isinstance(e, Log) and len(e.args) == 1:
        argument = as_expr(e.args[0])
        return _real_for_large(argument, x) and _eventual_sign(argument, x) == 1
    if isinstance(e, Pow):
        if not _real_for_large(e.base, x) or not _real_for_large(e.exp, x):
            return False
        return isinstance(e.exp, Integer) or _eventual_sign(e.base, x) == 1
    return False


def _enclosure(e: Expr, x: Symbol) -> Optional[Enclosure]:
    """Elementary bounds of ``e`` for ``x`` large enough; ``None`` where
    they are not found."""
    if not _has_family(e, x):
        # (a real subexpression without them is its own bound: sin(x) too)
        return (e, e) if _real_for_large(e, x) else None
    u = _family_argument(e)
    if u is not None:
        inner = _enclosure(u, x)
        if inner is None or not _tends_to_infinity(inner[0], x):
            return None
        lo, hi = inner
        if isinstance(e, Gamma):
            return exp(_stirling(lo, x)), exp(_stirling(hi, x) + 1/(12*hi))
        if isinstance(e, LogGamma):
            return _stirling(lo, x), _stirling(hi, x) + 1/(12*hi)
        if isinstance(e, Harmonic):
            lo, hi = lo + 1, hi + 1
        lower = _log_of(lo, x) - 1/(2*lo) - 1/(12*lo**2)
        upper = _log_of(hi, x) - 1/(2*hi)
        if isinstance(e, Harmonic):
            return lower + EulerGamma, upper + EulerGamma
        return lower, upper
    if isinstance(e, Add):
        parts = [_enclosure(as_expr(a), x) for a in e.args]
        if any(p is None for p in parts):
            return None
        return add(*[p[0] for p in parts if p is not None]), add(*[p[1] for p in parts if p is not None])
    if isinstance(e, Mul):
        return _product_enclosure([as_expr(a) for a in e.args], x)
    if isinstance(e, Exp):
        argument = as_expr(e.args[0])
        u = _family_argument(argument)
        if u is not None and isinstance(argument, (DiGamma, PolyGamma)):
            # exp(psi(u)) between u - 1/2 - 1/(12*u) and u - 1/2 + 1/(4*u), by 1 + y <= exp(y) <= 1 + y + y**2
            # for |y| <= 1 (y = -1/(2*u) - 1/(12*u**2) and -1/(2*u)), rather than u*exp(-1/(2*u)), whose exponential
            # of a small term took minutes in the limits of the bounds above it
            inner = _enclosure(u, x)
            if inner is None or not _tends_to_infinity(inner[0], x):
                return None
            lo, hi = inner
            return lo - Rational(1, 2) - 1/(12*lo), hi - Rational(1, 2) + 1/(4*hi)
        inner = _enclosure(argument, x)
        return None if inner is None else (exp(inner[0]), exp(inner[1]))
    if isinstance(e, Atan):
        inner = _enclosure(as_expr(e.args[0]), x)
        return None if inner is None else (atan(inner[0]), atan(inner[1]))
    if isinstance(e, Log) and len(e.args) == 1:
        argument = as_expr(e.args[0])
        if isinstance(argument, Gamma):
            # (log(gamma(u)) is loggamma(u) for u > 0)
            return _enclosure(LogGamma(as_expr(argument.args[0])), x)
        inner = _enclosure(argument, x)
        if inner is None or _eventual_sign(inner[0], x) != 1:
            return None
        return _log_of(inner[0], x), _log_of(inner[1], x)
    if isinstance(e, Pow):
        if x in e.exp.free_symbols:
            # exp(exponent*log(base)), the nodes unevaluated (exp(y*log(b)) is b**y again)
            base = _enclosure(e.base, x)
            if base is None or _eventual_sign(base[0], x) != 1:
                return None
            inner = _product_enclosure([e.exp, Log(e.base)], x)
            return None if inner is None else (exp(inner[0]), exp(inner[1]))
        return _power_enclosure(e.base, e.exp, x)
    return None


def _power_enclosure(base: Expr, exponent: Expr, x: Symbol) -> Optional[Enclosure]:
    """Bounds of ``base**exponent`` for a real constant exponent."""
    inner = _enclosure(base, x)
    if inner is None or exponent.is_extended_real is not True:
        return None
    lo, hi = inner
    sign = _eventual_sign(lo, x)
    if sign == 1:
        if exponent.is_extended_positive is True:
            return Pow(lo, exponent), Pow(hi, exponent)
        if exponent.is_extended_negative is True:
            return Pow(hi, exponent), Pow(lo, exponent)
        return None
    if isinstance(exponent, Integer) and _eventual_sign(hi, x) == -1:
        # a negative base: (-1)**k times the power of its opposite
        positive = _power_enclosure(-base, exponent, x)
        if positive is None:
            return None
        return positive if exponent.p % 2 == 0 else (-positive[1], -positive[0])
    return None


def _product_enclosure(factors: list[Expr], x: Symbol) -> Optional[Enclosure]:
    """Bounds of a product: each factor of one sign for ``x`` large
    enough."""
    sign = 1
    lows: list[Expr] = []
    highs: list[Expr] = []
    for factor in factors:
        inner = _enclosure(factor, x)
        if inner is None:
            return None
        lo, hi = inner
        if lo == hi:
            s = _eventual_sign(lo, x)
            if s is None:
                return None
            sign *= s
            lows.append(s*lo)
            highs.append(s*lo)
            continue
        if _eventual_sign(lo, x) == 1:
            lows.append(lo)
            highs.append(hi)
        elif _eventual_sign(hi, x) == -1:
            sign = -sign
            lows.append(-hi)
            highs.append(-lo)
        else:
            return None
    low, high = mul(*lows), mul(*highs)
    return (low, high) if sign == 1 else (-high, -low)


def enclosed_limit(e: Expr, x: Symbol, x0: Expr) -> Optional[Expr]:
    """The limit of ``e`` as the real variable ``x`` goes to ``x0 = oo``
    or ``-oo``, by the enclosure of its gamma functions, logarithms of
    gamma functions, digamma functions and harmonic numbers of arguments
    which go to ``+oo`` between elementary bounds (module docstring);
    ``None`` when there is none, when the bounds are not found or when
    their limits differ."""
    if not isinstance(x0, (Infinity, NegativeInfinity)) or not _has_family(e, x):
        return None
    t = Dummy('t', positive=True)
    moved = as_expr(e.subs(x, t if isinstance(x0, Infinity) else -t))
    _FOUND.clear()
    try:
        return _squeezed(moved, t)
    finally:
        _FOUND.clear()


def _squeezed(moved: Expr, t: Dummy) -> Optional[Expr]:
    """:func:`enclosed_limit` of ``moved`` at ``t = oo``."""
    bounds = _enclosure(moved, t)
    if bounds is None:
        return None
    lo, hi = bounds
    upper = limit_by_parts(hi, t)
    if upper is None:
        return None
    if isinstance(upper, NegativeInfinity):
        return upper  # (below a bound which goes to -oo)
    lower = limit_by_parts(lo, t)
    if lower is None:
        return None
    if isinstance(lower, Infinity) or lower == upper or (lower - upper).expand() == 0:
        return lower
    return None
