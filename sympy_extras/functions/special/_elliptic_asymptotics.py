"""Series of the complete elliptic integral of the third kind
``elliptic_pi(n, m)`` at its singular parameters.

* ``m -> 1`` (``n`` fixed off ``[1, oo)``): with ``u = 1 - m``,
  ``elliptic_pi(n, m) = sum(u**k*(A_k + B_k*log(u)))``. The derivative in
  ``m`` ([DLMF]_ 19.4.4 with ``m = k**2``),
  ``d/dm elliptic_pi(n, m) = (elliptic_e(m)/(m - 1) + elliptic_pi(n, m))/(2*(n - m))``,
  is in ``u`` the equation ``2*(n - 1 + u)*P' + P = E/u``, ``E = elliptic_e(1 -
  u) = sum(u**k*(c_k + d_k*log(u)))`` (the series of the second kind,
  [DLMF]_ 19.12.2), whose powers give ``B_0 = 1/(2*(n - 1))``,
  ``B_j = (d_j - (2*j - 1)*B_(j - 1))/(2*(n - 1)*j)``,
  ``A_j = (c_j - 2*(n - 1)*B_j - (2*j - 1)*A_(j - 1) - 2*B_(j - 1))/(2*(n - 1)*j)``.
  The homogeneous solution ``(n - 1 + u)**(-1/2)`` is regular at ``u = 0``,
  so the constant ``A_0`` is the one condition: from ``1/(1 - n*s**2) =
  1/(1 - n) - n*(1 - s**2)/((1 - n)*(1 - n*s**2))``, ``elliptic_pi(n, m) =
  elliptic_k(m)/(1 - n) - n/(1 - n)*J(m)`` with ``J(1) =
  atanh(sqrt(n))/sqrt(n)`` and ``elliptic_k(m) = 2*log(2) - log(u)/2 +
  o(1)`` ([DLMF]_ 19.12.1), ``A_0 = (2*log(2) - sqrt(n)*atanh(sqrt(n)))/(1 - n)``
  (cf. [DLMF]_ 19.12.4).
* ``n -> -oo`` (``m`` fixed): ``elliptic_pi(n, m) = elliptic_k(m) -
  elliptic_pi(m/n, m) + pi/2*sqrt(n/((1 - n)*(n - m)))`` ([DLMF]_ 19.7.9 for
  ``n < 0``), whose second term is the convergent series
  ``sum((m/n)**j*I_j)`` of the moments ``I_j = Integral(sin(t)**(2*j)/sqrt(1 -
  m*sin(t)**2), (t, 0, pi/2))`` (by parts: ``(2*j + 1)*m*I_(j + 1) =
  2*j*(1 + m)*I_j - (2*j - 1)*I_(j - 1)``).

Both were checked against mpmath (``n = 1/3, -2, 1/2 + 7*I/10``; ``n = -5,
-50, -1/2``).

References
==========

.. [DLMF] NIST Digital Library of Mathematical Functions, 19.4, 19.7, 19.12.
"""

from __future__ import annotations

from typing import Optional

from sympy_extras.core.add import add, sub
from sympy_extras.core.expr import Expr
from sympy_extras.core.mul import div, mul
from sympy_extras.core.numbers import Integer, Rational, pi
from sympy_extras.core.power import pow, sqrt
from sympy_extras.core.symbol import Symbol

__all__ = ['elliptic_pi_series']

#: the most terms of an expansion in 1 - m
_MOST_TERMS = 24


def _off_cut(n: Expr) -> bool:
    """Whether ``n`` is known not to be in ``[1, oo)``."""
    from sympy_extras.core.evalf import numeric_value
    if n.is_extended_real is True:
        return sub(Integer(1), n).is_extended_positive is True
    if n.free_symbols:
        return False
    value = numeric_value(n, 53)
    return value is not None and value.imag != 0


def _near_one(n: Expr, m: Expr, x: Symbol, order: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """The series of ``elliptic_pi(n, m)`` as ``m -> 1`` from below (see the
    module); ``None`` where it is not known."""
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.order import order as big_o
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.functions.elementary.exponential import log
    from sympy_extras.functions.elementary.hyperbolic import atanh
    from sympy_extras.functions.special.elliptic_integrals import elliptic_e
    if not _off_cut(n):
        return None
    u = sub(Integer(1), m)
    try:
        c, e = u.leadterm(x, logx=logx, cdir=cdir)
    except (ValueError, NotImplementedError, ZeroDivisionError, TypeError):
        return None
    if not isinstance(e, Rational) or e <= 0 or c.has(x):
        return None
    if c.is_extended_positive is not True:
        # (u on the negative axis is m on the cut beyond 1)
        value = None if c.free_symbols else numeric_value(c, 53)
        if value is None or value.imag == 0:
            return None
    count = max(1, min(_MOST_TERMS, -((-order*e.q)//e.p)))
    t = Dummy('t', positive=True)
    big_l = Dummy('L')
    second = elliptic_e(sub(Integer(1), t)).series(t, Integer(0), count + 1).removeO().expand()
    second = second.xreplace({log(t): big_l})
    lower = sub(n, Integer(1))
    a_list: list[Expr] = [div(sub(mul(Integer(2), log(Integer(2))), mul(sqrt(n), atanh(sqrt(n)))), sub(Integer(1), n))]
    b_list: list[Expr] = [div(Integer(1), mul(Integer(2), lower))]
    for j in range(1, count):
        part = second.coeff(t, j)
        c_j, d_j = part.coeff(big_l, 0), part.coeff(big_l, 1)
        b_j = div(sub(d_j, mul(Integer(2*j - 1), b_list[-1])), mul(Integer(2*j), lower))
        a_j = div(add(c_j, mul(Integer(-2), lower, b_j), mul(Integer(1 - 2*j), a_list[-1]), mul(Integer(-2), b_list[-1])),
                  mul(Integer(2*j), lower))
        a_list.append(a_j.expand())
        b_list.append(b_j.expand())
    log_u = log(u)
    terms = add(*[mul(pow(u, Integer(k)), add(a_list[k], mul(b_list[k], log_u))) for k in range(count)])
    series = terms.nseries(x, n=order, logx=logx, cdir=cdir)
    log_x = logx if logx is not None else log(x)
    return add(series, big_o(mul(pow(x, mul(e, Integer(count))), log_x), x))


def _at_minus_infinity(n: Expr, m: Expr, x: Symbol, order: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """The series of ``elliptic_pi(n, m)`` as ``n -> -oo`` (see the module);
    ``None`` where it is not known."""
    from sympy_extras.core.order import order as big_o
    from sympy_extras.functions.special.elliptic_integrals import elliptic_e, elliptic_k
    if not _off_cut(m):
        return None
    try:
        c, e = n.leadterm(x, logx=logx, cdir=cdir)
    except (ValueError, NotImplementedError, ZeroDivisionError, TypeError):
        return None
    if not isinstance(e, Rational) or e >= 0 or c.has(x) or c.is_extended_negative is not True:
        return None
    if m.is_zero is not False:
        return None
    one = Integer(1)
    # the moments I_j = Integral(sin(t)**(2*j)/sqrt(1 - m*sin(t)**2), (t, 0, pi/2)): I_0 = elliptic_k(m),
    # I_1 = (elliptic_k(m) - elliptic_e(m))/m, (2*j + 1)*m*I_(j + 1) = 2*j*(1 + m)*I_j - (2*j - 1)*I_(j - 1)
    count = max(2, min(_MOST_TERMS, -((-order*e.q)//(-e.p)) + 1))
    moments: list[Expr] = [elliptic_k(m), div(sub(elliptic_k(m), elliptic_e(m)), m)]
    for j in range(1, count - 1):
        moments.append(div(sub(mul(Integer(2*j), add(one, m), moments[j]), mul(Integer(2*j - 1), moments[j - 1])),
                           mul(Integer(2*j + 1), m)).expand())
    ratio = div(m, n)
    taylor = add(*[mul(pow(ratio, Integer(j)), moments[j]) for j in range(1, count)])
    closed = add(mul(Integer(-1), taylor), mul(div(pi, Integer(2)), sqrt(div(n, mul(sub(one, n), sub(n, m))))))
    series = closed.nseries(x, n=order, logx=logx, cdir=cdir)
    return add(series, big_o(pow(x, mul(Rational(-e.p, e.q), Integer(count))), x))


def elliptic_pi_series(n: Expr, m: Expr, x: Symbol, order: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """The series to ``O(x**order)`` of the complete ``elliptic_pi(n, m)``
    where ``m`` tends to 1 (``n`` fixed off ``[1, oo)``) or ``n`` to ``-oo``
    (``m`` fixed off ``[1, oo)``); ``None`` elsewhere."""
    if not n.has(x) and m.has(x):
        if m.limit(x, Integer(0)) != Integer(1):
            return None
        return _near_one(n, m, x, order, logx, cdir)
    if n.has(x) and not m.has(x):
        return _at_minus_infinity(n, m, x, order, logx, cdir)
    return None
