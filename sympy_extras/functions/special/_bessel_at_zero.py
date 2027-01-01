"""The Bessel functions of a symbolic or complex order at an argument
going to 0: leading terms and series of ``besselk``, ``bessely``,
``hankel1``, ``hankel2`` (and of ``besselj``, ``besseli`` of a negative
symbolic order), for :class:`~sympy_extras.functions.special.bessel.BesselBase`
(gaps round, task LS).

For an order ``nu`` which is not an integer ([DLMF]_ 10.2.2, 10.2.3,
10.4.7, 10.4.8, 10.25.2, 10.27.4 and the reflection formula of
``gamma``)::

    f(nu, z) = c_A*(z/2)**(-nu)*sum(s**k*(z/2)**(2*k)/(k!*rf(1 - nu, k)))
             + c_B*(z/2)**nu*sum(s**k*(z/2)**(2*k)/(k!*rf(1 + nu, k)))

with ``s = 1`` for ``besseli`` and ``besselk``, ``s = -1`` for the others,
and

============  =========================  ===================================
function      ``c_A``                    ``c_B``
============  =========================  ===================================
``besselj``   ``0``                      ``1/gamma(1 + nu)``
``besseli``   ``0``                      ``1/gamma(1 + nu)``
``besselk``   ``gamma(nu)/2``            ``gamma(-nu)/2``
``bessely``   ``-gamma(nu)/pi``          ``-cos(pi*nu)*gamma(-nu)/pi``
``hankel1``   ``-I*gamma(nu)/pi``        ``-I*exp(-I*pi*nu)*gamma(-nu)/pi``
``hankel2``   ``I*gamma(nu)/pi``         ``I*exp(I*pi*nu)*gamma(-nu)/pi``
============  =========================  ===================================

Decisions:

- Leading terms (those of the limits). For ``re(nu) > 0`` the first part
  leads: ``c_A*(z/2)**(-nu)`` (DLMF 10.7.7, 10.30.2), which holds at the
  integers as well; for ``re(nu) < 0`` the second: ``c_B*(z/2)**nu``, at
  the integers too (``bessely(-n, z) = (-1)**n*bessely(n, z)``), and for
  ``bessely`` at a half-odd order, where ``cos(pi*nu)`` is zero, the first
  part again. Where ``cos(pi*nu)`` may vanish but is not known to, the
  ``bessely`` term is the generic one, as the limits are (a coefficient
  which vanishes at isolated orders; ``limit(..., cases=True)`` is the
  way to the cases). ``nu = 0`` keeps its logarithmic term (the existing
  rules); ``re(nu) = 0`` with ``nu`` not zero is refused (the two parts are
  of one size: the function oscillates in ``log(z)``, with no leading term
  ``c*x**e``), and an unknown sign of ``re(nu)`` raises
  :class:`~sympy_extras.core.coreerrors.UnknownSignError` naming it, which
  ``limit(..., cases=True)`` splits on. ``besselj`` and ``besseli`` keep
  their rules (``(z/2)**nu/gamma(nu + 1)``, exact at every order but the
  negative integers, which have their own).
- Series. Each part is written as its power of ``z/2`` times its series to
  the relative order ``x**n`` (``(z/2)**(-nu)*(gamma(nu)/2 + ... +
  O(x**n))``): the orders of the two parts cannot be compared without the
  sign of ``re(nu)``, and the count of terms of an absolute order would
  depend on ``nu``. The series of ``besselk``, ``bessely``, ``hankel1``,
  ``hankel2`` is given for an order known not to be an integer only: at
  the integers the coefficients have poles and the function has
  logarithmic terms (DLMF 10.8.1, 10.31.1), so an order which may be an
  integer (``nu`` positive, or plain) is refused, as are the generic
  formulas at isolated parameter values elsewhere. ``besselj`` and
  ``besseli`` of an order with a negative real part (whose series SymPy
  writes with a count of terms ``ceiling(-nu) + n``) have theirs at every
  order, with ``1/gamma(nu + k + 1)``, which is zero at the poles.
- Numeric real orders keep the existing rules.

References
==========

.. [DLMF] F. W. J. Olver et al. (eds.), *NIST Digital Library of
   Mathematical Functions*, https://dlmf.nist.gov, 10.2, 10.4, 10.7, 10.8,
   10.25, 10.27, 10.30, 10.31.
"""
from __future__ import annotations

from typing import Optional

from sympy_extras.core.add import add
from sympy_extras.core.expr import Expr
from sympy_extras.core.mul import div, mul
from sympy_extras.core.numbers import I, Integer, Rational, pi
from sympy_extras.core.power import pow
from sympy_extras.core.symbol import Symbol

__all__ = ['bessel_parts', 'leading_term_at_zero', 'nseries_at_zero']

ONE = Integer(1)
MINUS_ONE = Integer(-1)
TWO = Integer(2)

#: the functions of two parts, and besselj, besseli
_TWO_PARTS = ('BesselK', 'BesselY', 'Hankel1', 'Hankel2')
_ONE_PART = ('BesselJ', 'BesselI')


def bessel_parts(name: str, nu: Expr) -> tuple[Expr, Expr, int]:
    """``(c_A, c_B, s)`` of the module docstring for the class ``name``
    (``'BesselK'``, ...) and the order ``nu``.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions.special._bessel_at_zero import bessel_parts
    >>> nu = Symbol('nu')
    >>> bessel_parts('BesselK', nu)
    (gamma(nu)/2, gamma(-nu)/2, 1)
    >>> bessel_parts('Hankel1', nu)
    (-I*gamma(nu)/pi, -I*exp(-I*pi*nu)*gamma(-nu)/pi, -1)
    """
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.functions.elementary.trigonometric import cos
    from .gamma_functions import gamma
    first = gamma(nu)
    second = gamma(mul(MINUS_ONE, nu))
    if name in _ONE_PART:
        return Integer(0), div(ONE, gamma(add(nu, ONE))), 1 if name == 'BesselI' else -1
    if name == 'BesselK':
        return div(first, TWO), div(second, TWO), 1
    if name == 'BesselY':
        return div(mul(MINUS_ONE, first), pi), div(mul(MINUS_ONE, cos(mul(pi, nu)), second), pi), -1
    if name == 'Hankel1':
        return (div(mul(MINUS_ONE, I, first), pi),
                div(mul(MINUS_ONE, I, exp(mul(MINUS_ONE, I, pi, nu)), second), pi), -1)
    if name == 'Hankel2':
        return div(mul(I, first), pi), div(mul(I, exp(mul(I, pi, nu)), second), pi), -1
    raise ValueError('no parts for %s' % (name,))


def _vanishing(z: Expr, x: Symbol) -> Optional[tuple[Expr, Rational]]:
    """The leading term ``c*x**e`` of ``z`` and ``e``, a positive rational
    number, with ``c`` free of ``x``; ``None`` otherwise."""
    if not z.has(x):
        return None
    try:
        lead = z.as_leading_term(x)
    except (NotImplementedError, ValueError):
        return None
    c, e = lead.as_coeff_exponent(x)
    if c.has(x) or not isinstance(e, Rational) or e.is_positive is not True or c.is_zero is not False:
        return None
    return lead, e


def _applies(f: Expr, x: Symbol) -> bool:
    """Whether ``f`` is one of the functions of this module, of an order
    free of ``x`` which is not a real number."""
    name = type(f).__name__
    if name not in _TWO_PARTS and name not in _ONE_PART:
        return False
    nu = f.args[0]
    if not isinstance(nu, Expr) or nu.has(x) or (nu.is_number and nu.is_extended_real is True):
        return False
    if name in _ONE_PART:
        # (besselj, besseli: the rules hold but at an order of a negative real part, not a number)
        from sympy_extras.functions.elementary.complexes import re
        return not nu.is_number and re(nu).is_negative is True
    return True


def _real_part_sign(nu: Expr) -> Optional[int]:
    from sympy_extras.functions.elementary.complexes import re
    r = re(nu)
    if r.is_positive is True:
        return 1
    if r.is_negative is True:
        return -1
    if r.is_zero is True:
        return 0
    return None


def leading_term_at_zero(f: Expr, x: Symbol) -> Optional[Expr]:
    """The leading term of ``besselk``, ``bessely``, ``hankel1`` or
    ``hankel2`` at an argument going to 0, for an order which is not a
    real number (module docstring); ``None`` where the existing rules apply
    (another function, a real number or zero as the order, an argument
    which does not vanish).

    >>> from sympy_extras.core import Symbol, I
    >>> from sympy_extras.functions import besselk, bessely
    >>> from sympy_extras.functions.special._bessel_at_zero import leading_term_at_zero
    >>> x = Symbol('x', positive=True)
    >>> nu = Symbol('nu', negative=True)
    >>> leading_term_at_zero(besselk(nu, x), x)
    x**nu*gamma(-nu)/(2*2**nu)
    >>> leading_term_at_zero(bessely(1 + I, x), x)
    -2**(1 + I)*x**(-1 - I)*gamma(1 + I)/pi
    >>> leading_term_at_zero(besselk(Symbol('t'), x), x)
    Traceback (most recent call last):
    ...
    sympy_extras.core.coreerrors.UnknownSignError: Cannot proceed without knowing the sign of re(t)
    """
    from sympy_extras.core.coreerrors import UnknownSignError
    from sympy_extras.functions.elementary.complexes import re
    from sympy_extras.functions.elementary.trigonometric import cos
    name = type(f).__name__
    if name not in _TWO_PARTS or not _applies(f, x):
        return None
    nu, z = f.args[0], f.args[1]
    if not isinstance(nu, Expr) or not isinstance(z, Expr) or nu.is_zero is True:
        return None
    found = _vanishing(z, x)
    if found is None:
        return None
    lead, _ = found
    sign = _real_part_sign(nu)
    if sign is None:
        what = nu if nu.is_extended_real is True else re(nu)
        raise UnknownSignError('Cannot proceed without knowing the sign of %s' % (what,))
    if sign == 0:
        raise NotImplementedError('%s oscillates as its argument goes to 0 (the order has no real part): '
                                  'no leading term' % (f,))
    c_a, c_b, _ = bessel_parts(name, nu)
    if sign > 0 or (name == 'BesselY' and cos(mul(pi, nu)).is_zero is True):
        coefficient, power = c_a, mul(MINUS_ONE, nu)
    else:
        coefficient, power = c_b, nu
    return mul(coefficient, _power_of(lead, power, x))


def _power_of(lead: Expr, power: Expr, x: Symbol) -> Expr:
    """``(lead/2)**power`` for the leading term ``lead = c*x**e`` of the
    argument, as ``(c/2)**power*(x**e)**power`` where ``c`` or ``x`` is
    positive (exact: a positive factor comes out of any power), so that
    the coefficient of the power of ``x`` is seen (``leadterm`` found none
    in ``(x/2)**nu``)."""
    c, e = lead.as_coeff_exponent(x)
    if c.is_positive is True or x.is_positive is True:
        return mul(pow(div(c, TWO), power), pow(pow(x, e), power))
    return pow(div(lead, TWO), power)


def _part_series(coefficients: list[Expr], z: Expr, x: Symbol, n: int, logx: Optional[Expr],
                 cdir: Expr) -> Expr:
    """``sum(coefficients[k]*(z/2)**(2*k)) + O(x**n)``, expanded in ``x``
    (the series' own order term when it stops earlier)."""
    from sympy_extras.core.order import order
    quarter = div(pow(z, TWO), Integer(4))
    body = add(*[mul(c, pow(quarter, Integer(k))) for k, c in enumerate(coefficients)])
    found = body._eval_nseries(x, n, logx, cdir)
    if found.getO() is None:
        return add(found, order(pow(x, Integer(n)), x))
    return found


def nseries_at_zero(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """The series of the module docstring at an argument going to 0, each
    part to the relative order ``x**n``; ``None`` where the existing rules
    apply. An order which may be an integer is refused
    (``NotImplementedError``) for ``besselk``, ``bessely``, ``hankel1``,
    ``hankel2``.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import besselk
    >>> from sympy_extras.functions.special._bessel_at_zero import nseries_at_zero
    >>> x = Symbol('x', positive=True)
    >>> s = Symbol('s', positive=True, noninteger=True)
    >>> nseries_at_zero(besselk(s, x), x, 3, None, 0)
    (x/2)**s*(gamma(-s)/2 + x**2*gamma(-s)/(8*(s + 1)) + O(x**3)) + (gamma(s)/2 + x**2*gamma(s)/(8*(1 - s)) + O(x**3))/(x/2)**s
    """
    from sympy_extras.functions.combinatorial.factorials import factorial
    from .gamma_functions import gamma
    name = type(f).__name__
    if not _applies(f, x):
        return None
    nu, z = f.args[0], f.args[1]
    if not isinstance(nu, Expr) or not isinstance(z, Expr) or nu.is_zero is True:
        return None
    found = _vanishing(z, x)
    if found is None:
        return None
    _, e = found
    # (z/2)**(2*k) is x**(2*k*e): the terms k < n/(2*e)
    count = max(1, -((-n * e.q) // (2 * e.p)))
    if name in _ONE_PART:
        s = ONE if name == 'BesselI' else MINUS_ONE
        # 1/gamma(nu + k + 1), zero at the poles (the negative integers among the orders)
        ones = [div(pow(s, Integer(k)), mul(factorial(Integer(k)), gamma(add(nu, Integer(k + 1)))))
                for k in range(count)]
        return mul(pow(div(z, TWO), nu), _part_series(ones, z, x, n, logx, cdir))
    if nu.is_integer is not False:
        if _real_part_sign(nu) is None:
            # (the leading term needs that sign: limit(..., cases=True) splits on it, and in each case the
            # leading term is found where this series is refused)
            from sympy_extras.core.coreerrors import UnknownSignError
            from sympy_extras.functions.elementary.complexes import re
            what = nu if nu.is_extended_real is True else re(nu)
            raise UnknownSignError('the expansion of %s at 0 is implemented for an order known not to be an '
                                   'integer; its leading term depends on the sign of %s' % (f, what))
        raise NotImplementedError('the expansion of %s at 0 is implemented for an order known not to be an '
                                  'integer (at the integers it has logarithmic terms)' % (f,))
    c_a, c_b, sign = bessel_parts(name, nu)
    s = Integer(sign)
    first: list[Expr] = []
    second: list[Expr] = []
    rising_a: Expr = ONE
    rising_b: Expr = ONE
    for k in range(count):
        if k:
            rising_a = mul(rising_a, add(ONE, mul(MINUS_ONE, nu), Integer(k - 1)))
            rising_b = mul(rising_b, add(ONE, nu, Integer(k - 1)))
        base = mul(pow(s, Integer(k)), pow(factorial(Integer(k)), MINUS_ONE))
        first.append(div(mul(c_a, base), rising_a))
        second.append(div(mul(c_b, base), rising_b))
    half = div(z, TWO)
    return add(mul(pow(half, mul(MINUS_ONE, nu)), _part_series(first, z, x, n, logx, cdir)),
               mul(pow(half, nu), _part_series(second, z, x, n, logx, cdir)))
