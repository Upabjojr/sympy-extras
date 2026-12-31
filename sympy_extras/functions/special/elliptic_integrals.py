"""The elliptic integrals on the typed core: ``EllipticK``,
``EllipticF``, ``EllipticE``, ``EllipticPi`` (unevaluated nodes) and
``elliptic_k``, ``elliptic_f``, ``elliptic_e``, ``elliptic_pi``
(evaluating).

Ported from SymPy's ``sympy.functions.special.elliptic_integrals``: the
special values (``elliptic_k(0) = pi/2``, ``elliptic_k(1) = zoo``, the
gamma forms at ``1/2`` and ``-1``, the infinities), the incomplete
integrals at ``z = 0``, ``m = 0``, the multiples of ``pi/2`` reduced to
the complete ones, the minus sign of ``z`` taken out, ``elliptic_pi``'s
cases ``n = 0``, ``1``, ``m``; the derivatives, conjugates off the cut
``m > 1``, the zero facts and mpmath values. Not ported: the series and
the rewrites.

Examples
========

>>> from sympy_extras.core import Symbol, pi, Rational
>>> from sympy_extras.functions.special.elliptic_integrals import elliptic_k, elliptic_f, elliptic_e, elliptic_pi
>>> z, m, n = Symbol('z'), Symbol('m'), Symbol('n')
>>> elliptic_k(0), elliptic_k(1), elliptic_e(0), elliptic_e(1), elliptic_f(z, 0), elliptic_f(pi, m), elliptic_e(-z, m)
(pi/2, zoo, pi/2, 1, z, 2*elliptic_k(m), -elliptic_e(z, m))
>>> elliptic_pi(0, m), elliptic_pi(n, 0), elliptic_k(m).diff(m)
(elliptic_k(m), pi/(2*sqrt(1 - n)), (-(1 - m)*elliptic_k(m) + elliptic_e(m))/(2*m*(1 - m)))
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/functions/special/elliptic_integrals.py (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: unevaluating classes with evaluating functions, strict typing;
# the series and rewrites not ported.
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import Optional, Sequence

import mpmath

from sympy_extras.core._precision import working_precision
from sympy_extras.core.add import add, sub
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import DefinedFunction
from sympy_extras.core.mul import div, mul
from sympy_extras.core.numbers import (ComplexInfinity, I, Infinity, Integer, NegativeInfinity, Rational, oo, pi,
                                       zoo)
from sympy_extras.core.power import pow, sqrt
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions._confirmed import confirmed

__all__ = ['EllipticK', 'EllipticF', 'EllipticE', 'EllipticPi', 'elliptic_k', 'elliptic_f', 'elliptic_e',
           'elliptic_pi']

ONE = Integer(1)
ZERO = Integer(0)
MINUS_ONE = Integer(-1)
HALF = Rational(1, 2)


def _python_and(first: Optional[bool], second: Optional[bool]) -> Optional[bool]:
    """Python's ``first and second`` on SymPy's three-valued facts, as
    SymPy's conjugate conditions are written."""
    return second if first else first


def _off_cut(m: Expr) -> bool:
    """SymPy's ``(m.is_real and (m - 1).is_positive) is False``."""
    return _python_and(m.is_real, sub(m, ONE).is_positive) is False


def _is_real_infinity(e: Expr) -> bool:
    return isinstance(e, (Infinity, NegativeInfinity))


def _two_z_over_pi_integer(z: Expr) -> Optional[Expr]:
    k = div(mul(Integer(2), z), pi)
    return k if k.is_integer else None


def _lmul(*factors: Expr) -> Expr:
    """The product evaluated left to right as Python evaluates SymPy's
    ``a*b*c``: ``4*(1 - m)*f`` distributes ``4`` over ``1 - m`` first."""
    result = factors[0]
    for f in factors[1:]:
        result = mul(result, f)
    return result


def _sin(z: Expr) -> Expr:
    from sympy_extras.functions.elementary.trigonometric import sin
    return sin(z)


def _tan(z: Expr) -> Expr:
    from sympy_extras.functions.elementary.trigonometric import tan
    return tan(z)


# PORTED FROM SYMPY: sympy/functions/special/elliptic_integrals.py:elliptic_k
class EllipticK(DefinedFunction):
    """The complete elliptic integral of the first kind ``elliptic_k(m)``,
    unevaluated (``elliptic_k`` evaluates)."""

    function_name = 'elliptic_k'

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from .gamma_functions import gamma
        [m] = args
        if m.is_zero:
            return mul(pi, HALF)
        if m == HALF:
            return div(mul(Integer(8), pow(pi, Rational(3, 2))), pow(gamma(Rational(-1, 4)), Integer(2)))
        if m == ONE:
            return zoo
        if m == MINUS_ONE:
            return div(pow(gamma(Rational(1, 4)), Integer(2)), mul(Integer(4), sqrt(mul(Integer(2), pi))))
        if _is_real_infinity(m) or isinstance(m, ComplexInfinity) or m == mul(I, oo) or m == mul(I, NegativeInfinity()):
            return ZERO
        return None

    def fdiff(self, argindex: int) -> Expr:
        m = self.args[0]
        return div(sub(elliptic_e(m), mul(sub(ONE, m), elliptic_k(m))), mul(Integer(2), m, sub(ONE, m)))

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        m = self.args[0]
        return elliptic_k(conjugate(m)) if _off_cut(m) else None

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        m = values[0]
        if m == 1:
            return None
        # (confirmed at twice the precision: mpmath's value at a complex m next to 1 has no right digit,
        # sympy/sympy#32168 EC13)
        return confirmed(lambda: mpmath.ellipk(m)) if mpmath.im(m) != 0 else mpmath.mpc(mpmath.ellipk(m))

    def _eval_facts(self) -> dict[str, bool]:
        facts: dict[str, bool] = {'commutative': True}
        if self.args[0].is_infinite:
            facts['zero'] = True
        return facts


# PORTED FROM SYMPY: sympy/functions/special/elliptic_integrals.py:elliptic_f
class EllipticF(DefinedFunction):
    """The incomplete elliptic integral of the first kind
    ``elliptic_f(z, m)``, unevaluated (``elliptic_f`` evaluates)."""

    function_name = 'elliptic_f'
    generic_nseries = True
    nargs = frozenset({2})
    call_nargs = frozenset({2})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        z, m = args
        if z.is_zero:
            return ZERO
        if m.is_zero:
            return z
        k = _two_z_over_pi_integer(z)
        if k is not None:
            return mul(k, elliptic_k(m))
        if _is_real_infinity(m):
            return ZERO
        if z.could_extract_minus_sign():
            return mul(MINUS_ONE, elliptic_f(mul(MINUS_ONE, z), m))
        return None

    def fdiff(self, argindex: int) -> Expr:
        z, m = self.args
        fm = sqrt(sub(ONE, mul(m, pow(_sin(z), Integer(2)))))
        if argindex == 1:
            return div(ONE, fm)
        return add(div(elliptic_e(z, m), mul(Integer(2), m, sub(ONE, m))), mul(MINUS_ONE, div(elliptic_f(z, m), mul(Integer(2), m))),
                   mul(MINUS_ONE, div(_sin(mul(Integer(2), z)), _lmul(Integer(4), sub(ONE, m), fm))))

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        z, m = self.args
        return elliptic_f(conjugate(z), conjugate(m)) if _off_cut(m) else None

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        try:
            return mpmath.mpc(mpmath.ellipf(values[0], values[1]))
        except (ValueError, ZeroDivisionError):
            return None

    def _eval_facts(self) -> dict[str, bool]:
        z, m = self.args
        facts: dict[str, bool] = {'commutative': True}
        if z.is_zero or (m.is_extended_real and m.is_infinite):
            facts['zero'] = True
        return facts


# PORTED FROM SYMPY: sympy/functions/special/elliptic_integrals.py:elliptic_e
class EllipticE(DefinedFunction):
    """The elliptic integral of the second kind, complete ``elliptic_e(m)``
    or incomplete ``elliptic_e(z, m)``, unevaluated (``elliptic_e``
    evaluates)."""

    function_name = 'elliptic_e'
    nargs = frozenset({1, 2})
    call_nargs = frozenset({1, 2})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        if len(args) == 2:
            z, m = args
            if m.is_zero:
                return z
            if z.is_zero:
                return ZERO
            k = _two_z_over_pi_integer(z)
            if k is not None:
                return mul(k, elliptic_e(m))
            if _is_real_infinity(m):
                return zoo
            if z.could_extract_minus_sign():
                return mul(MINUS_ONE, elliptic_e(mul(MINUS_ONE, z), m))
            return None
        [m] = args
        if m.is_zero:
            return mul(pi, HALF)
        if m == ONE:
            return ONE
        if isinstance(m, Infinity):
            return mul(I, oo)
        if isinstance(m, NegativeInfinity):
            return oo
        if isinstance(m, ComplexInfinity):
            return zoo
        return None

    def fdiff(self, argindex: int) -> Expr:
        if len(self.args) == 2:
            z, m = self.args
            if argindex == 1:
                return sqrt(sub(ONE, mul(m, pow(_sin(z), Integer(2)))))
            return div(sub(elliptic_e(z, m), elliptic_f(z, m)), mul(Integer(2), m))
        m = self.args[0]
        return div(sub(elliptic_e(m), elliptic_k(m)), mul(Integer(2), m))

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        m = self.args[-1]
        if not _off_cut(m):
            return None
        return elliptic_e(*[conjugate(a) for a in self.args])

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        try:
            if mpmath.im(values[-1]) != 0:
                # (mpmath's value at a complex m next to 1 had no right digit: elliptic_e(1 + I/10**25) was
                # 0.99999999867 + 3.2e-5*I for 1.0 - 1.48e-24*I, sympy/sympy#32168 EC13; confirmed at
                # twice the precision)
                return confirmed(lambda: mpmath.ellipe(*values))
            return mpmath.mpc(mpmath.ellipe(*values))
        except (ValueError, ZeroDivisionError):
            return None

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


def _periods(z: Expr) -> Optional[int]:
    """The integer nearest to ``re(z)/pi`` for a number ``z``, ``None``
    for another argument or halfway between two."""
    from sympy_extras.core.evalf import numeric_value
    value = numeric_value(z, _CHECK_PRECISION) if z.is_number else None
    if value is None:
        return None
    turns = mpmath.re(value) / mpmath.pi
    nearest = int(mpmath.nint(turns))
    return nearest if abs(turns - nearest) < mpmath.mpf(1) / 2 - _CHECK_TOLERANCE else None


# PORTED FROM SYMPY: sympy/functions/special/elliptic_integrals.py:elliptic_pi
class EllipticPi(DefinedFunction):
    """The elliptic integral of the third kind, complete
    ``elliptic_pi(n, m)`` or incomplete ``elliptic_pi(n, z, m)``,
    unevaluated (``elliptic_pi`` evaluates)."""

    function_name = 'elliptic_pi'
    nargs = frozenset({2, 3})
    call_nargs = frozenset({2, 3})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import sign
        from sympy_extras.functions.elementary.hyperbolic import atanh
        if len(args) == 3:
            n, z, m = args
            if n.is_zero:
                return elliptic_f(z, m)
            if n == ONE:
                return add(elliptic_f(z, m), div(sub(mul(sqrt(sub(ONE, mul(m, pow(_sin(z), Integer(2))))), _tan(z)),
                                                     elliptic_e(z, m)), sub(ONE, m)))
            k = _two_z_over_pi_integer(z)
            if k is not None:
                return mul(k, elliptic_pi(n, m))
            periods = _periods(z) if m.is_zero else None
            if periods is not None:
                # (for z between -pi/2 and pi/2 and the periods apart: SymPy has the first for any z, and
                # elliptic_pi(1/3, 2, 0) was -1.298..., 2.549... less a period)
                inner = sub(z, mul(Integer(periods), pi))
                return add(mul(Integer(2*periods), elliptic_pi(n, m)),
                           div(atanh(mul(sqrt(sub(n, ONE)), _tan(inner))), sqrt(sub(n, ONE))))
            if n == m:
                return add(sub(elliptic_f(z, n), elliptic_pi(ONE, z, n)),
                           div(_tan(z), sqrt(sub(ONE, mul(n, pow(_sin(z), Integer(2)))))))
            if _is_real_infinity(n) or _is_real_infinity(m):
                return ZERO
            if z.could_extract_minus_sign():
                return mul(MINUS_ONE, elliptic_pi(n, mul(MINUS_ONE, z), m))
            if (m.is_extended_real and m.is_infinite) or (n.is_extended_real and n.is_infinite):
                return ZERO
            return None
        n, m = args
        if n.is_zero:
            return elliptic_k(m)
        if n == ONE:
            return zoo
        if m.is_zero:
            return div(pi, mul(Integer(2), sqrt(sub(ONE, n))))
        if m == ONE:
            return div(NegativeInfinity(), sign(sub(n, ONE)))
        if n == m:
            return div(elliptic_e(n), sub(ONE, n))
        if _is_real_infinity(n) or _is_real_infinity(m):
            return ZERO
        if (m.is_extended_real and m.is_infinite) or (n.is_extended_real and n.is_infinite):
            return ZERO
        return None

    def fdiff(self, argindex: int) -> Expr:
        if len(self.args) == 3:
            n, z, m = self.args
            fm, fn = sqrt(sub(ONE, mul(m, pow(_sin(z), Integer(2))))), sub(ONE, mul(n, pow(_sin(z), Integer(2))))
            if argindex == 1:
                return div(add(elliptic_e(z, m), div(mul(sub(m, n), elliptic_f(z, m)), n),
                               div(mul(sub(pow(n, Integer(2)), m), elliptic_pi(n, z, m)), n),
                               mul(MINUS_ONE, div(mul(n, fm, _sin(mul(Integer(2), z))), mul(Integer(2), fn)))),
                           _lmul(Integer(2), sub(m, n), sub(n, ONE)))
            if argindex == 2:
                return div(ONE, mul(fm, fn))
            return div(add(div(elliptic_e(z, m), sub(m, ONE)), elliptic_pi(n, z, m),
                           mul(MINUS_ONE, div(mul(m, _sin(mul(Integer(2), z))), _lmul(Integer(2), sub(m, ONE), fm)))),
                       mul(Integer(2), sub(n, m)))
        n, m = self.args
        if argindex == 1:
            return div(add(elliptic_e(m), div(mul(sub(m, n), elliptic_k(m)), n),
                           div(mul(sub(pow(n, Integer(2)), m), elliptic_pi(n, m)), n)),
                       _lmul(Integer(2), sub(m, n), sub(n, ONE)))
        return div(add(div(elliptic_e(m), sub(m, ONE)), elliptic_pi(n, m)), mul(Integer(2), sub(n, m)))

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        # (not SymPy's, which has none: elliptic_pi(1/3, 1 - x) at 0 was a PoleError) the complete integral
        # as m tends to 1 and as n tends to -oo (:mod:`._elliptic_asymptotics`)
        if len(self.args) == 2:
            from ._elliptic_asymptotics import elliptic_pi_series
            first, second = self.args
            assert isinstance(first, Expr) and isinstance(second, Expr)
            found = elliptic_pi_series(first, second, x, n, logx, cdir)
            if found is not None:
                return found
        return DefinedFunction._eval_nseries(self, x, n, logx, cdir)

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        if len(self.args) == 3:
            n, _, m = self.args
            if not (_off_cut(n) and _off_cut(m)):
                return None
        elif not all(isinstance(a, Expr) and _off_cut(a) for a in self.args):
            # (not SymPy's, which had the value itself for the conjugate of elliptic_pi(5/2, 1/2))
            return None
        return elliptic_pi(*[conjugate(a) for a in self.args])

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        try:
            if len(values) == 3:
                return mpmath.mpc(third_kind_value(values[0], values[1], values[2]))
            return mpmath.mpc(third_kind_value(values[0], None, values[1]))
        except (ValueError, ZeroDivisionError):
            return None

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


#: the bits of an argument which are taken for rounding noise: an
#: imaginary part smaller than the modulus by the working precision
#: less these bits is the one of a real number
_NOISE_BITS = 16

#: the precision of the check of Carlson's algorithm outside the region
#: where it is proved, and the agreement asked of it
_CHECK_PRECISION = 53
_CHECK_TOLERANCE = mpmath.mpf(2)**(-30)


def _without_noise(v: mpmath.mpc, noise: mpmath.mpf) -> mpmath.mpc:
    """``v`` with the real and the imaginary part which are rounding
    noise (below ``noise``, the precision times the size of the terms
    whose difference ``v`` is) removed."""
    real = mpmath.mpf(0) if abs(v.real) <= noise else v.real
    imaginary = mpmath.mpf(0) if abs(v.imag) <= noise else v.imag
    return mpmath.mpc(real, imaginary)


def carlson_rj(x: mpmath.mpc, y: mpmath.mpc, z: mpmath.mpc, p: mpmath.mpc) -> mpmath.mpc:
    """Carlson's integral ``R_J(x, y, z, p)`` with the values of
    ``mpmath.elliprj``, by the duplication algorithm wherever it gives
    them.

    mpmath runs the algorithm when the real parts of ``x, y, z`` are not
    negative and the one of ``p`` is positive, or two of ``x, y, z`` are
    conjugate and the third is real and not negative, and integrates
    numerically over a segment first otherwise; the integral is slow,
    and does not end in minutes for a pole or a branch point next to the
    path, which is where a characteristic ``n > 1`` with an imaginary
    part of rounding noise puts it. Carlson proves more [1]_: the
    algorithm is right for ``x, y, z`` real and not negative, at most
    one of them zero, with any ``p`` off the negative real axis (on it,
    its square roots are those of ``p + 0*I``, the side mpmath's path
    takes). Elsewhere the algorithm is run at the working precision and
    checked against mpmath's integral at 53 bits, which tells a wrong
    branch from the right one; mpmath's integral at the working
    precision is the value only when they differ.

    References
    ==========

    .. [1] B. C. Carlson, Numerical computation of real or complex
       elliptic integrals, Numerical Algorithms 10 (1995), 13-26,
       section 2 (the conditions of the algorithm for R_J).
    """
    ctx = mpmath.mp
    reals = all(v.imag == 0 and v.real >= 0 for v in (x, y, z)) and sum(1 for v in (x, y, z) if v == 0) <= 1
    if reals and p != 0:
        return mpmath.mpc(mpmath.elliprj(x, y, z, p, integration=0))
    proved = all(v.real >= 0 for v in (x, y, z)) and (p.real > 0 or p in (x, y, z))
    if proved or ctx.prec <= _CHECK_PRECISION + 20 or not all(mpmath.isnormal(v) or v == 0 for v in (x, y, z, p)):
        return mpmath.mpc(mpmath.elliprj(x, y, z, p))
    fast = mpmath.mpc(mpmath.elliprj(x, y, z, p, integration=0))
    with working_precision(_CHECK_PRECISION):
        safe = mpmath.mpc(mpmath.elliprj(x, y, z, p))
        agree = mpmath.isnormal(safe) and abs(fast - safe) <= _CHECK_TOLERANCE*abs(safe)
    if agree:
        return fast
    return mpmath.mpc(mpmath.elliprj(x, y, z, p))


def third_kind_value(n: mpmath.mpc, phi: Optional[mpmath.mpc], m: mpmath.mpc) -> mpmath.mpc:
    """The value of ``elliptic_pi(n, phi, m)``, of the complete
    ``elliptic_pi(n, m)`` without ``phi``, at the precision of mpmath:
    ``mpmath.ellippi`` with :func:`carlson_rj` for its ``R_J`` (the
    reduction of the amplitude to ``(-pi/2, pi/2)`` and the sum
    ``s*R_F(c**2, 1 - m*s**2, 1) + n*s**3*R_J(c**2, 1 - m*s**2, 1, 1 - n*s**2)/3``
    are mpmath's).

    The real and imaginary parts of ``c**2``, ``1 - m*s**2`` and
    ``1 - n*s**2`` which are rounding noise (within 16 bits of the
    working precision, for the size of the terms) are taken to be zero:
    the value is the one at arguments within the rounding error of those
    given, and on a cut or at a branch point it is the one of the real
    argument, not the one of the side which the noise chooses (an
    amplitude with ``m*sin(phi)**2 = 1`` left a branch point ``1e-49``
    away from the path of mpmath's integral, which did not end)."""
    ctx = mpmath.mp
    special = not (mpmath.isnormal(n) and mpmath.isnormal(m) and (phi is None or mpmath.isnormal(phi))) or m == 1
    if special:
        # (zeros, infinities, m = 1: no R_J)
        if phi is None:
            return mpmath.mpc(mpmath.ellippi(n, m))
        return mpmath.mpc(mpmath.ellippi(n, phi, m))
    noise = mpmath.mpf(2)**(-(ctx.prec - _NOISE_BITS))
    period = mpmath.mpc(0)
    amplitude: Optional[mpmath.mpc] = phi
    extra = 0
    if phi is not None:
        extra = max(0, int(mpmath.mag(phi.real))) if phi.real != 0 else 0
    with working_precision(ctx.prec + extra):
        if phi is not None and abs(phi.real) > mpmath.pi/2:
            turns = mpmath.nint(phi.real/mpmath.pi)
            amplitude = phi - mpmath.pi*turns
            period = 2*turns*third_kind_value(n, None, m)
            if mpmath.isinf(period):
                return mpmath.mpc(mpmath.inf)

        def terms() -> tuple[mpmath.mpc, mpmath.mpc]:
            c, s = (mpmath.mpc(0), mpmath.mpc(1)) if amplitude is None else mpmath.cos_sin(amplitude)
            x = _without_noise(mpmath.mpc(c**2), noise*max(1, abs(c)**2))
            y = _without_noise(mpmath.mpc(1 - m*s**2), noise*max(1, abs(m*s**2)))
            p = _without_noise(mpmath.mpc(1 - n*s**2), noise*max(1, abs(n*s**2)))
            one = mpmath.mpc(1)
            return s*mpmath.elliprf(x, y, one), n*s**3*carlson_rj(x, y, one, p)/3

        return mpmath.mpc(mpmath.mp.sum_accurately(terms) + period)


def elliptic_k(m: ExprLike) -> Expr:
    """``elliptic_k(m)``, evaluated."""
    return EllipticK.apply(to_expr(m))


def elliptic_f(z: ExprLike, m: ExprLike) -> Expr:
    """``elliptic_f(z, m)``, evaluated."""
    return EllipticF.apply(to_expr(z), to_expr(m))


def elliptic_e(m: ExprLike, z: Optional[ExprLike] = None) -> Expr:
    """``elliptic_e(m)``, or ``elliptic_e(z, m)`` when called with two
    arguments (SymPy's order: the amplitude first)."""
    if z is None:
        return EllipticE.apply(to_expr(m))
    return EllipticE.apply(to_expr(m), to_expr(z))


def elliptic_pi(n: ExprLike, m: ExprLike, z: Optional[ExprLike] = None) -> Expr:
    """``elliptic_pi(n, m)``, or ``elliptic_pi(n, z, m)`` when called with
    three arguments (SymPy's order)."""
    if z is None:
        return EllipticPi.apply(to_expr(n), to_expr(m))
    return EllipticPi.apply(to_expr(n), to_expr(m), to_expr(z))
