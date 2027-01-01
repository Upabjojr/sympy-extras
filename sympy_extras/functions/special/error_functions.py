"""The error functions on the typed core: ``Erf``, ``Erfc``, ``Erfi``,
``Erfinv``, ``Erfcinv`` (unevaluated nodes) and ``erf``, ``erfc``,
``erfi``, ``erfinv``, ``erfcinv`` (evaluating).

Ported from SymPy's ``sympy.functions.special.error_functions``: the
values at ``0``, ``oo``, ``-oo``, along the imaginary infinities, the
compositions with the inverses, the odd symmetry (``erf(-x) =
-erf(x)``, ``erfc(-x) = 2 - erfc(x)``), the derivatives, conjugates,
SymPy's ``real_to_real_as_real_imag`` complex parts and the facts.
``Si``, ``Ci``, ``Shi``, ``Chi``, ``li``, ``Li`` and ``expint``, ``Ei``
are in the same module, as in SymPy. ``erfcinv`` of a float is evaluated (as ``erfinv(1 - x)``), where SymPy,
lacking it in mpmath, leaves the node. SymPy's helpers
``_erfs`` and ``_eis`` of the Gruntz algorithm are the nodes ``Erfs`` and
``Eis`` (functions ``erfs``, ``eis``), with their asymptotic series and
their rewrites back.

Examples
========

>>> from sympy_extras.core import Symbol, I, oo
>>> from sympy_extras.functions.special.error_functions import erf, erfc, erfi, erfinv, erfcinv, Erf
>>> x, r = Symbol('x'), Symbol('r', real=True)
>>> erf(0), erf(oo), erf(-x), erfc(-x), erfi(-x), erf(I*oo), erfi(I*oo), erf(erfinv(x)), erfinv(erf(r))
(0, 1, -erf(x), 2 - erfc(x), -erfi(x), oo*I, I, x, r)
>>> erf(x).diff(x), erfcinv(2), Erf(0)
(2*exp(-x**2)/sqrt(pi), -oo, erf(0))
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/functions/special/error_functions.py (erf, erfc, erfi,
# erfinv, erfcinv, real_to_real_as_real_imag, the integrals, the Fresnel integrals and their asymptotic
# series, _erfs, _eis) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: unevaluating classes with evaluating functions, strict typing;
# the helpers _erfs, _eis as the nodes Erfs, Eis.
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import Callable, Optional, Sequence

import mpmath

from sympy_extras.core._precision import working_precision
from sympy_extras.core.add import add, sub
from sympy_extras.core.assumptions import facts_of
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import DefinedFunction, ExpandHints
from sympy_extras.core.mul import div, mul
from sympy_extras.core.numbers import I, Infinity, Integer, NaN, NegativeInfinity, Rational, nan, oo, pi, zoo
from sympy_extras.core.power import pow, sqrt
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.exponential import exp
from sympy_extras.functions._confirmed import confirmed, record_lost_bits

__all__ = ['Erf', 'Erfc', 'Erfi', 'Erfinv', 'Erfcinv', 'Expint', 'EiNode', 'erf', 'erfc', 'erfi', 'erfinv', 'erfcinv',
           'expint', 'Ei', 'TrigonometricIntegral', 'SiNode', 'CiNode', 'ShiNode', 'ChiNode', 'LiNode', 'OffsetLiNode',
           'Si', 'Ci', 'Shi', 'Chi', 'li', 'Li', 'FresnelIntegral', 'FresnelS', 'FresnelC', 'fresnels', 'fresnelc', 'E1', 'Erf2', 'Erf2inv', 'erf2',
           'erf2inv', 'Erfs', 'Eis', 'erfs', 'eis']

ONE = Integer(1)
ZERO = Integer(0)
MINUS_ONE = Integer(-1)
HALF = Rational(1, 2)


def _is_infinity(e: Optional[Expr]) -> bool:
    return isinstance(e, (Infinity, NegativeInfinity))


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:real_to_real_as_real_imag
def _real_to_real_parts(f: DefinedFunction, deep: bool) -> Optional[tuple[Expr, Expr]]:
    from sympy_extras.functions.elementary.complexes import as_real_imag
    a = f.args[0]
    if a.is_extended_real:
        return (f, ZERO)
    parts = as_real_imag(a.expand() if deep else a, deep)
    if parts is None:
        return None
    x, y = parts
    cls = type(f)
    plus, minus = cls.apply(add(x, mul(I, y))), cls.apply(sub(x, mul(I, y)))
    return (div(add(plus, minus), Integer(2)), div(sub(plus, minus), mul(Integer(2), I)))


class _ErrorFunction(DefinedFunction):
    """The common methods: conjugate and complex parts."""

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        return type(self).apply(conjugate(self.args[0]))

    def _eval_as_real_imag(self, deep: bool, ignore: Optional[Expr], hints: Optional[ExpandHints] = None) -> Optional[tuple[Expr, Expr]]:
        return _real_to_real_parts(self, deep)


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:erf._eval_aseries
def _erf_aseries(f: DefinedFunction, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
    """The asymptotic series of ``erf(z)`` at an argument going to an
    infinity faster than logarithmically (the node itself when the leading
    term of the argument is not found, as SymPy)."""
    from sympy_extras.core.order import order
    from sympy_extras.functions.combinatorial.factorials import factorial2
    from sympy_extras.functions.elementary.integers import ceiling
    if isinstance(args0[0], (Infinity, NegativeInfinity)):
        z = f.args[0]
        assert isinstance(z, Expr)
        try:
            _, ex = z.leadterm(x)
        except (ValueError, NotImplementedError):
            return f
        ex = -ex  # as x -> 1/x for the aseries
        if ex.is_positive:
            count = ceiling(Integer(n) / ex)
            if not isinstance(count, Integer):
                raise TypeError('the number of terms is not an integer: %s' % (count,))
            newn = count.p
            s = [MINUS_ONE**k * factorial2(Integer(2 * k - 1)) / (z**(2 * k + 1) * Integer(2)**k) for k in range(newn)]
            # (not SymPy's, which has 1 at -oo too: (erf(1/x) + 1)/x had the limit -oo at 0 from the left)
            end = ONE if isinstance(args0[0], Infinity) else MINUS_ONE
            return end - (exp(-z**2) / sqrt(pi)) * add(*s, order(1 / z**newn, x))
    # not SymPy's (PoleError): the other directions, erf = 1 - erfc with the constant of the sector
    from sympy_extras.functions._asymptotic_rules import erfc_at_infinity
    z = f.args[0]
    assert isinstance(z, Expr)
    found = erfc_at_infinity(z, args0[0], n, x)
    if found is not None:
        return ONE - found
    return DefinedFunction._eval_aseries(f, n, args0, x, logx)


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:erf
class Erf(_ErrorFunction):
    """The error function, unevaluated (``erf`` evaluates)."""

    unbranched = True

    function_name = 'erf'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [a] = args
        if isinstance(a, NaN):
            return nan
        if isinstance(a, Infinity):
            return ONE
        if isinstance(a, NegativeInfinity):
            return MINUS_ONE
        if a.is_zero:
            return ZERO
        if isinstance(a, Erfinv):
            return a.args[0]
        if isinstance(a, Erfcinv):
            return sub(ONE, a.args[0])
        if _is_infinity(a.extract_multiplicatively(I)):
            return a
        if a.could_extract_minus_sign():
            return mul(MINUS_ONE, erf(mul(MINUS_ONE, a)))
        return None

    # PORTED FROM SYMPY: sympy/functions/special/error_functions.py:erf._eval_aseries
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        return _erf_aseries(self, n, args0, x, logx)

    def fdiff(self, argindex: int) -> Expr:
        return div(mul(Integer(2), exp(mul(MINUS_ONE, pow(self.args[0], Integer(2))))), sqrt(pi))

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mpmath.mpc(mpmath.erf(values[0]))

    def _eval_facts(self) -> dict[str, bool]:
        a = facts_of(self.args[0])
        facts: dict[str, bool] = {'commutative': True}
        if a.get('finite') or a.get('extended_real'):
            facts['finite'] = True
        if a.get('extended_real'):
            facts.update(real=True)
            for name, source in (('zero', 'zero'), ('positive', 'extended_positive'), ('negative', 'extended_negative')):
                if a.get(source) is not None:
                    facts[name] = a[source]
        return facts


def complementary_error(z: mpmath.mpc) -> mpmath.mpc:
    """mpmath's ``erfc(z)``; where it overflows (``erfc(10**155)``, a
    square beyond the floats of the machine: sympy/sympy#32168 EC21) the
    asymptotic series ``exp(-z**2)/(z*sqrt(pi))*sum((-1)**k*(2*k -
    1)!!/(2*z**2)**k)`` (DLMF 7.12.1, for ``|arg(z)| < 3*pi/4``) at a
    precision raised by the bits of ``z**2``, and ``2 - erfc(-z)`` on the
    left half-plane; the bits which the value loses with respect to its
    argument (``2*z**2`` relative to the argument) are recorded for
    :func:`~sympy_extras.core.evalf.evalf`."""
    try:
        return mpmath.mpc(mpmath.erfc(z))
    except OverflowError:
        pass
    if mpmath.re(z) < 0:
        return mpmath.mpc(2 - complementary_error(-z))
    target = int(mpmath.mp.prec)
    size = int(mpmath.mag(z))
    record_lost_bits(2*size + 2)
    with working_precision(target + 2*size + 16):
        square = z*z
        w = 1/(2*square)
        term, total = mpmath.mpc(1), mpmath.mpc(1)
        for k in range(1, target + 1):
            term *= -(2*k - 1)*w
            if abs(term) < mpmath.ldexp(1, -target - 8):
                break
            total += term
        # exp(-z**2) as 2**(-n)*exp(n*log(2) - z**2) (mpmath's exp of -10**800 took a second)
        n = int(mpmath.nint(mpmath.re(square)/mpmath.ln2))
        value = mpmath.exp(n*mpmath.ln2 - square)/(z*mpmath.sqrt(mpmath.pi))*total
        return mpmath.mpc(mpmath.ldexp(mpmath.re(value), -n), mpmath.ldexp(mpmath.im(value), -n))


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:erfc
class Erfc(_ErrorFunction):
    """The complementary error function ``1 - erf(x)``, unevaluated
    (``erfc`` evaluates)."""

    unbranched = True

    function_name = 'erfc'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [a] = args
        if isinstance(a, NaN):
            return nan
        if isinstance(a, Infinity):
            return ZERO
        if a.is_zero:
            return ONE
        if isinstance(a, Erfinv):
            return sub(ONE, a.args[0])
        if isinstance(a, Erfcinv):
            return a.args[0]
        if _is_infinity(a.extract_multiplicatively(I)):
            return mul(MINUS_ONE, a)
        if a.could_extract_minus_sign():
            return sub(Integer(2), erfc(mul(MINUS_ONE, a)))
        return None

    # PORTED FROM SYMPY: sympy/functions/special/error_functions.py:erfc._eval_aseries
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        return sub(ONE, _erf_aseries(Erf(self._args[0]), n, args0, x, logx))

    def fdiff(self, argindex: int) -> Expr:
        return div(mul(Integer(-2), exp(mul(MINUS_ONE, pow(self.args[0], Integer(2))))), sqrt(pi))

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return complementary_error(values[0])

    def _eval_facts(self) -> dict[str, bool]:
        a = facts_of(self.args[0])
        facts: dict[str, bool] = {'commutative': True}
        if a.get('extended_real'):
            facts['real'] = True
        elif a.get('imaginary'):
            facts['real'] = False
        if a.get('real'):
            # (not SymPy's: erfc is positive on the real line, between 0 and 2; erfc(10**400) > 0 needed its
            # value, sympy/sympy#32168 EC21)
            facts['positive'] = True
        return facts


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:erfi
class Erfi(_ErrorFunction):
    """The imaginary error function ``-I*erf(I*x)``, unevaluated (``erfi``
    evaluates)."""

    unbranched = True

    function_name = 'erfi'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [z] = args
        if isinstance(z, NaN):
            return nan
        if z.is_zero:
            return ZERO
        if isinstance(z, Infinity):
            return oo
        if z.could_extract_minus_sign():
            return mul(MINUS_ONE, erfi(mul(MINUS_ONE, z)))
        rotated = z.extract_multiplicatively(I)
        if rotated is not None:
            if isinstance(rotated, Infinity):
                return I
            if isinstance(rotated, Erfinv):
                return mul(I, rotated.args[0])
            if isinstance(rotated, Erfcinv):
                return mul(I, sub(ONE, rotated.args[0]))
        return None

    # PORTED FROM SYMPY: sympy/functions/special/error_functions.py:erfi._eval_aseries
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        from sympy_extras.core.order import order
        from sympy_extras.functions.combinatorial.factorials import factorial2
        z = self._args[0]
        if isinstance(args0[0], (Infinity, NegativeInfinity)):
            # (the function is odd; SymPy has the expansion at oo only, with the constant -I of the sector
            # above the real axis: on the axis, where the function is real, the constant is 0, the one of
            # erfc(I*y) = 1 - I*erfi(y) on its Stokes line, see _asymptotic_rules)
            s = [factorial2(Integer(2 * k - 1)) / (Integer(2)**k * z**(2 * k + 1)) for k in range(n)]
            return (exp(z**2) / sqrt(pi)) * add(*s, order(1 / z**n, x))
        # not SymPy's (PoleError): erfi(z) = -I*erf(I*z) in the other directions
        from sympy_extras.functions._asymptotic_rules import erfc_at_infinity
        found = erfc_at_infinity(mul(I, z), mul(I, args0[0]), n, x)
        if found is not None:
            return mul(MINUS_ONE, I, sub(ONE, found))
        return DefinedFunction._eval_aseries(self, n, args0, x, logx)

    def fdiff(self, argindex: int) -> Expr:
        return div(mul(Integer(2), exp(pow(self.args[0], Integer(2)))), sqrt(pi))

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mpmath.mpc(mpmath.erfi(values[0]))

    def _eval_facts(self) -> dict[str, bool]:
        a = facts_of(self.args[0])
        facts: dict[str, bool] = {'commutative': True}
        if a.get('extended_real'):
            facts['extended_real'] = True
        # (no False for an argument which may not be real: 1.8809... - 1.4506...*I is a zero)
        if a.get('zero') or (a.get('zero') is False and a.get('extended_real')):
            facts['zero'] = a['zero']
        return facts


def _erfc_inverse(y: mpmath.mpf) -> mpmath.mpf:
    """The solution ``w >= 0`` of ``erfc(w) = y`` for ``0 < y <= 1``: Newton's
    steps from the asymptotic value, on the logarithms."""
    if y > mpmath.mpf(1)/16:
        return mpmath.erfinv(1 - y)
    target = mpmath.log(y)
    w = mpmath.sqrt(-target)
    w = mpmath.sqrt(-target - mpmath.log(w*mpmath.sqrt(mpmath.pi)))
    for _ in range(100):
        value = mpmath.erfc(w)
        step = value*(mpmath.log(value) - target)*mpmath.sqrt(mpmath.pi)*mpmath.exp(w*w)/2
        w += step
        if abs(step) <= abs(w)*mpmath.ldexp(1, 2 - mpmath.mp.prec):
            break
    return w


def _erf_inverse(z: mpmath.mpf) -> mpmath.mpf:
    if abs(z) < mpmath.mpf(15)/16:
        return mpmath.erfinv(z)
    return _erfc_inverse(1 - z) if z > 0 else -_erfc_inverse(1 + z)


def _inverse_next_to_an_end(node: DefinedFunction, prec: int, low: Expr, low_sign: Expr, high: Expr,
                            high_sign: Expr) -> Optional[mpmath.mpc]:
    """``low_sign*w`` with ``erfc(w) = low`` where the distance ``low`` to
    one end of the interval is small, ``high_sign*w`` for the other end,
    else ``None`` (the evaluation at the rounded argument)."""
    from sympy_extras.core.evalf import numeric_value
    for distance, sign in ((low, low_sign), (high, high_sign)):
        value = numeric_value(distance, prec)
        if value is None or mpmath.im(value) != 0:
            return None
        if 0 < mpmath.re(value) < mpmath.mpf(1)/16:
            with working_precision(prec + 10):
                w = _erfc_inverse(mpmath.re(value))
            return mpmath.mpc(-w if sign == MINUS_ONE else w)
    return None


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:erfinv
class Erfinv(DefinedFunction):
    """The inverse of ``erf`` on ``(-1, 1)``, unevaluated (``erfinv``
    evaluates)."""

    function_name = 'erfinv'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [z] = args
        if isinstance(z, NaN):
            return nan
        if z == MINUS_ONE:
            return NegativeInfinity()
        if z.is_zero:
            return ZERO
        if z == ONE:
            return oo
        if isinstance(z, Erf) and z.args[0].is_extended_real:
            return z.args[0]
        negated = z.extract_multiplicatively(MINUS_ONE)
        if isinstance(negated, Erf) and negated.args[0].is_extended_real:
            return mul(MINUS_ONE, negated.args[0])
        return None

    def fdiff(self, argindex: int) -> Expr:
        return mul(sqrt(pi), exp(pow(erfinv(self.args[0]), Integer(2))), HALF)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        z = values[0]
        if mpmath.im(z) != 0 or not -1 < mpmath.re(z) < 1:
            return None
        return mpmath.mpc(_erf_inverse(mpmath.re(z)))

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        """The value from the distance to the end 1 or -1 next to it, taken
        before the rounding: ``erfinv(1 - 10**(-20))``."""
        return _inverse_next_to_an_end(self, prec, self.args[0] + ONE, MINUS_ONE, ONE - self.args[0], ONE)

    def _eval_facts(self) -> dict[str, bool]:
        a = facts_of(self.args[0])
        facts: dict[str, bool] = {'commutative': True}
        if a.get('zero') is not None:
            facts['zero'] = a['zero']
        return facts


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:erfcinv
class Erfcinv(DefinedFunction):
    """The inverse of ``erfc`` on ``(0, 2)``, unevaluated (``erfcinv``
    evaluates)."""

    function_name = 'erfcinv'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [z] = args
        if isinstance(z, NaN):
            return nan
        if z.is_zero:
            return oo
        if z == ONE:
            return ZERO
        if z == Integer(2):
            return NegativeInfinity()
        return None

    def fdiff(self, argindex: int) -> Expr:
        return mul(MINUS_ONE, sqrt(pi), exp(pow(erfcinv(self.args[0]), Integer(2))), HALF)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        z = values[0]
        if mpmath.im(z) != 0 or not 0 < mpmath.re(z) < 2:
            return None
        z = mpmath.re(z)
        return mpmath.mpc(_erfc_inverse(z) if z < 1 else -_erfc_inverse(2 - z))

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        """As for ``erfinv``, next to 0 and 2 (SymPy evaluates ``erfinv(1 -
        z)``: ``oo`` for ``z = 10**(-20)``)."""
        return _inverse_next_to_an_end(self, prec, self.args[0], ONE, Integer(2) - self.args[0], MINUS_ONE)

    def _eval_facts(self) -> dict[str, bool]:
        facts: dict[str, bool] = {'commutative': True}
        zero = sub(self.args[0], ONE).is_zero
        if zero is not None:
            facts['zero'] = zero
        return facts


def erf(x: ExprLike) -> Expr:
    """The error function of ``x``, evaluated."""
    return Erf.apply(to_expr(x))


def erfc(x: ExprLike) -> Expr:
    """``erfc(x)``, evaluated."""
    return Erfc.apply(to_expr(x))


def erfi(x: ExprLike) -> Expr:
    """``erfi(x)``, evaluated."""
    return Erfi.apply(to_expr(x))


def erfinv(x: ExprLike) -> Expr:
    """``erfinv(x)``, evaluated."""
    return Erfinv.apply(to_expr(x))


def erfcinv(x: ExprLike) -> Expr:
    """``erfcinv(x)``, evaluated."""
    return Erfcinv.apply(to_expr(x))


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:expint
class Expint(DefinedFunction):
    """The generalised exponential integral ``expint(nu, z)``, unevaluated
    (``expint`` evaluates); a polar argument loses its branch factor as
    SymPy's rules say."""

    function_name = 'expint'
    nargs = frozenset({2})
    call_nargs = frozenset({2})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from sympy_extras.core.function import expand_mul
        from sympy_extras.functions.special.gamma_functions import uppergamma
        from sympy_extras.functions.combinatorial.factorials import factorial
        from sympy_extras.functions.elementary.complexes import unpolarify
        from sympy_extras.functions.special.gamma_functions import gamma
        from sympy_extras.core.logic import true
        nu, z = args
        nu2 = unpolarify(nu)
        if nu != nu2:
            return expint(nu2, z)
        integer = isinstance(nu, Rational) and nu.q == 1
        if z.is_zero and sub(nu, ONE).is_positive:
            # the integral of t**(-nu) over (1, oo) (SymPy's value is nan at nu = 3/2)
            return div(ONE, sub(nu, ONE))
        if (integer and nu.is_nonpositive) or (not integer and isinstance(nu, Rational) and nu.q == 2):
            return unpolarify(expand_mul(mul(pow(z, sub(nu, ONE)), uppergamma(sub(ONE, nu), z))))
        # the branch factor (C/f lowergamma)
        z, n = z.extract_branch_factor()
        if n == 0:
            return None
        if nu.is_integer is True:
            if not ((nu > 0) is true):
                return None
            return sub(expint(nu, z), mul(Integer(2), pi, I, n, pow(MINUS_ONE, sub(nu, ONE)),
                                          div(pow(unpolarify(z), sub(nu, ONE)), factorial(sub(nu, ONE)))))
        return add(mul(sub(exp(mul(Integer(2), I, pi, nu, n)), ONE), pow(z, sub(nu, ONE)), gamma(sub(ONE, nu))),
                   expint(nu, z))

    # PORTED FROM SYMPY: sympy/functions/special/error_functions.py:expint._eval_aseries
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        from sympy_extras.core.order import order
        from sympy_extras.functions.combinatorial.factorials import rf
        if isinstance(args0[1], Infinity) and x not in self._args[0].free_symbols:
            # (not SymPy's: an order which depends on x. The terms (nu)_k/z**k do not decrease when nu
            # grows with z: expint(x, x) was (1 + 1/x + O(x**(-3)))*exp(-x)/x, and it is exp(-x)/(2*x)*(1 + ...))
            nu, z = self._args
            s = [MINUS_ONE**k * rf(nu, Integer(k)) / z**k for k in range(n)]
            return (exp(-z) / z) * add(*s, order(1 / z**n, x))
        # not SymPy's (PoleError): the same series in the other directions of the principal sheet (DLMF 8.20.2),
        # and the series in 1/(nu - 1) as the order goes to oo with the argument fixed
        from sympy_extras.functions._asymptotic_rules import expint_at_infinity, expint_large_order
        found: Optional[Expr] = None
        if isinstance(args0[0], Infinity) and x not in self._args[1].free_symbols:
            found = expint_large_order(self._args[0], self._args[1], n, x, logx)
        else:
            found = expint_at_infinity(self._args[0], self._args[1], args0[1], n, x)
        return DefinedFunction._eval_aseries(self, n, args0, x, logx) if found is None else found

    def fdiff(self, argindex: int) -> Expr:
        nu, z = self.args
        if argindex == 2:
            return mul(MINUS_ONE, expint(sub(nu, ONE), z))
        return DefinedFunction.fdiff(self, argindex)  # SymPy: with meijerg, not ported

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        try:
            return mpmath.mpc(mpmath.expint(values[0], values[1]))
        except (ValueError, ZeroDivisionError):
            return None

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        """The value at a polar argument beyond the principal sheet (DLMF
        8.19.17, 8.19.18), the rules of :meth:`eval` on numbers: ``expint(1,
        -2*exp_polar(I*pi))`` is ``expint(1, 2) - 2*I*pi`` (SymPy has the
        value at 2)."""
        from sympy_extras.core.evalf import numeric_value
        from sympy_extras.functions.elementary.complexes import polar_sheet
        sheet = polar_sheet(self.args[1], prec)
        nu = numeric_value(self.args[0], prec) if sheet is not None else None
        if sheet is None or nu is None:
            return None
        w, n = sheet
        value = self.numeric([nu, w])
        if value is None or n == 0:
            return value
        if mpmath.isint(nu):
            return mpmath.mpc(value - 2j * mpmath.pi * n * (-w)**(nu - 1) * mpmath.rgamma(nu))
        return mpmath.mpc(value + mpmath.expm1(2j * mpmath.pi * nu * n) * w**(nu - 1) * mpmath.gamma(1 - nu))

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:Ei
class EiNode(DefinedFunction):
    """The exponential integral ``Ei(z)``, unevaluated (``Ei`` evaluates)."""

    function_name = 'Ei'

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [z] = args
        if z.is_zero:
            return NegativeInfinity()
        if isinstance(z, Infinity):
            return oo
        if isinstance(z, NegativeInfinity):
            return ZERO
        nz, n = z.extract_branch_factor()
        if n != 0:
            return add(Ei(nz), mul(Integer(2), I, pi, n))
        return None

    # PORTED FROM SYMPY: sympy/functions/special/error_functions.py:Ei._eval_aseries
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        from sympy_extras.core.order import order
        from sympy_extras.functions.combinatorial.factorials import factorial
        from sympy_extras.core.coreerrors import PoleError
        from sympy_extras.functions.elementary.complexes import PolarLift
        from sympy_extras.functions.elementary.exponential import ExpPolar
        if isinstance(args0[0], (Infinity, NegativeInfinity)):
            z = self._args[0]
            if z.has(ExpPolar, PolarLift):
                # SymPy's series forgets the branch: its expansion of
                # Ei(exp_polar(I*pi)/w) misses I*pi, so that of expint(2, 1/w)
                # is -I*pi/w + O(w**4) (the function is exponentially small,
                # sympy-extras#25). Ei(q*exp_polar(+-I*pi)) with q -> +oo is
                # Ei(-q) +- I*pi, the principal value just above (below) the cut
                from sympy_extras.functions.elementary.complexes import polar_lift, unpolarify
                if isinstance(args0[0], NegativeInfinity):
                    for side, branch in ((ONE, polar_lift(MINUS_ONE)), (MINUS_ONE, ExpPolar(mul(MINUS_ONE, I, pi)))):
                        q = div(z, branch)
                        if not q.has(ExpPolar, PolarLift):
                            zp = unpolarify(z)
                            s = [factorial(Integer(k)) / zp**k for k in range(n)]
                            return add(mul(side, I, pi), (exp(zp) / zp) * add(*s, order(1 / zp**n, x)))
                raise PoleError('Asymptotic expansion of Ei of the polar number %s is not implemented.' % (z,))
        # (not SymPy's: the constant I*pi*sign(im(z)) beside the cut and off the real axis, where it leads in
        # the left half-plane: Ei(-x + I) had no constant at oo, and tends to I*pi; the other directions
        # raised PoleError)
        from sympy_extras.functions._asymptotic_rules import ei_at_infinity
        found = ei_at_infinity(self._args[0], args0[0], n, x)
        return DefinedFunction._eval_aseries(self, n, args0, x, logx) if found is None else found

    def fdiff(self, argindex: int) -> Expr:
        z = self.args[0]
        return div(exp(z), z)

    # PORTED FROM SYMPY: sympy/functions/special/error_functions.py:Ei._eval_evalf
    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        if values[0] == 0:
            return None
        return mpmath.mpc(mpmath.ei(values[0]))

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        """The value at a polar argument: ``Ei(z) + 2*pi*I*n`` on the
        sheet ``n``, and the branch above the cut on the negative axis
        (``Ei(-x) + I*pi`` for a positive number ``x`` times
        ``polar_lift(-1)``), where ``Ei`` of a number is the mean value."""
        from sympy_extras.functions.elementary.complexes import polar_sheet
        sheet = polar_sheet(self.args[0], prec)
        if sheet is None:
            return None
        w, n = sheet
        on_cut = mpmath.im(w) == 0 and mpmath.re(w) < 0
        return mpmath.mpc(mpmath.ei(w) + 1j * mpmath.pi * (2 * n + (1 if on_cut else 0)))

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


def expint(nu: ExprLike, z: ExprLike) -> Expr:
    """``expint(nu, z)``, evaluated."""
    return Expint.apply(to_expr(nu), to_expr(z))


def Ei(z: ExprLike) -> Expr:
    """The exponential integral ``Ei(z)``, evaluated (the class is
    :class:`EiNode`, since the function keeps SymPy's name)."""
    return EiNode.apply(to_expr(z))


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:TrigonometricIntegral
class TrigonometricIntegral(DefinedFunction):
    """The common rules of ``Si``, ``Ci``, ``Shi``, ``Chi``: the values at
    zero and the infinities, ``I`` and ``-1`` taken out of the argument
    (of the even ones only as polar numbers, ``polar_lift(I)``), the
    branch factor of a polar argument, the derivative ``trigfunc(z)/z``."""

    #: whether the integrand is odd (sin, sinh): its value at 0 is 0
    odd: bool = True

    @classmethod
    def at_zero(cls) -> Expr:
        raise NotImplementedError

    @classmethod
    def at_infinity(cls) -> Expr:
        raise NotImplementedError

    @classmethod
    def at_negative_infinity(cls) -> Expr:
        raise NotImplementedError

    @classmethod
    def minus_factor(cls, z: Expr) -> Expr:
        raise NotImplementedError

    @classmethod
    def i_factor(cls, z: Expr, sign: int) -> Expr:
        raise NotImplementedError

    @classmethod
    def integrand(cls, z: Expr) -> Expr:
        raise NotImplementedError

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [z] = args
        if z.is_zero:
            return cls.at_zero()
        if isinstance(z, Infinity):
            return cls.at_infinity()
        if isinstance(z, NegativeInfinity):
            return cls.at_negative_infinity()
        from sympy_extras.functions.elementary.complexes import polar_lift
        nz = z.extract_multiplicatively(polar_lift(I))
        if nz is None and cls.odd:
            nz = z.extract_multiplicatively(I)
        if nz is not None:
            return cls.i_factor(nz, 1)
        nz = z.extract_multiplicatively(polar_lift(mul(MINUS_ONE, I)))
        if nz is not None:
            return cls.i_factor(nz, -1)
        nz = z.extract_multiplicatively(polar_lift(MINUS_ONE))
        if nz is None and cls.odd:
            nz = z.extract_multiplicatively(MINUS_ONE)
        if nz is not None:
            return cls.minus_factor(nz)
        # the branch factor: 2*pi*I*n*trigfunc(0) + f(z)
        bz, n = z.extract_branch_factor()
        if n == 0 and bz == z:
            return None
        jump = ZERO if cls.odd else mul(Integer(2), pi, I, n)
        return add(jump, cls.apply(bz))

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        """The value of ``Ci`` and ``Chi`` at a polar argument: ``2*pi*I*n``
        more on the sheet ``n``."""
        from sympy_extras.functions.elementary.complexes import polar_sheet
        sheet = None if self.odd else polar_sheet(self.args[0], prec)
        value = self.numeric([sheet[0]]) if sheet is not None else None
        return None if sheet is None or value is None else value + 2j * mpmath.pi * sheet[1]

    def fdiff(self, argindex: int) -> Expr:
        z = self.args[0]
        return div(self.integrand(z), z)

    def _eval_facts(self) -> dict[str, bool]:
        facts: dict[str, bool] = {'commutative': True}
        if self.odd and self.args[0].is_zero:
            facts['zero'] = True
        return facts


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:Si
class SiNode(TrigonometricIntegral):
    """The sine integral ``Si(z)``, unevaluated (``Si`` evaluates)."""

    function_name = 'Si'

    @classmethod
    def at_zero(cls) -> Expr:
        return ZERO

    @classmethod
    def at_infinity(cls) -> Expr:
        return mul(pi, HALF)

    @classmethod
    def at_negative_infinity(cls) -> Expr:
        return mul(MINUS_ONE, pi, HALF)

    @classmethod
    def minus_factor(cls, z: Expr) -> Expr:
        return mul(MINUS_ONE, Si(z))

    @classmethod
    def i_factor(cls, z: Expr, sign: int) -> Expr:
        return mul(I, Shi(z), Integer(sign))

    @classmethod
    def integrand(cls, z: Expr) -> Expr:
        from sympy_extras.functions.elementary.trigonometric import sin
        return sin(z)

    # PORTED FROM SYMPY: sympy/functions/special/error_functions.py:Si._eval_aseries
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        from sympy_extras.core.order import order
        from sympy_extras.functions.combinatorial.factorials import factorial
        from sympy_extras.functions.elementary.trigonometric import cos, sin
        if isinstance(args0[0], Infinity):
            z = self._args[0]
            p = [MINUS_ONE**k * factorial(Integer(2 * k)) / z**(2 * k + 1) for k in range(n // 2 + 1)]
            q = [MINUS_ONE**k * factorial(Integer(2 * k + 1)) / z**(2 * (k + 1)) for k in range(n // 2)]
            o = order(1 / z**n, x)
            return pi / 2 - cos(z) * add(*p, o) - sin(z) * add(*q, o)
        return DefinedFunction._eval_aseries(self, n, args0, x, logx)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mpmath.mpc(mpmath.si(values[0]))


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:Ci
class CiNode(TrigonometricIntegral):
    """The cosine integral ``Ci(z)``, unevaluated (``Ci`` evaluates)."""

    function_name = 'Ci'
    odd = False

    @classmethod
    def at_zero(cls) -> Expr:
        return zoo

    @classmethod
    def at_infinity(cls) -> Expr:
        return ZERO

    @classmethod
    def at_negative_infinity(cls) -> Expr:
        return mul(I, pi)

    @classmethod
    def minus_factor(cls, z: Expr) -> Expr:
        return add(Ci(z), mul(I, pi))

    @classmethod
    def i_factor(cls, z: Expr, sign: int) -> Expr:
        return add(Chi(z), mul(I, pi, HALF, Integer(sign)))

    @classmethod
    def integrand(cls, z: Expr) -> Expr:
        from sympy_extras.functions.elementary.trigonometric import cos
        return cos(z)

    # PORTED FROM SYMPY: sympy/functions/special/error_functions.py:Ci._eval_aseries
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        from sympy_extras.core.order import order
        from sympy_extras.functions.combinatorial.factorials import factorial
        from sympy_extras.functions.elementary.trigonometric import cos, sin
        point = args0[0]
        if isinstance(point, (Infinity, NegativeInfinity)):
            z = self._args[0]
            p = [MINUS_ONE**k * factorial(Integer(2 * k)) / z**(2 * k + 1) for k in range(n // 2 + 1)]
            q = [MINUS_ONE**k * factorial(Integer(2 * k + 1)) / z**(2 * (k + 1)) for k in range(n // 2)]
            o = order(1 / z**n, x)
            result = sin(z) * add(*p, o) - cos(z) * add(*q, o)
            if isinstance(point, NegativeInfinity):
                result += I * pi
            return result
        # not SymPy's (PoleError): Ci(I*y) = Chi(y) + I*pi/2 on the imaginary axis
        from sympy_extras.functions._asymptotic_rules import ci_on_imaginary_axis
        found = ci_on_imaginary_axis(self._args[0], point, n, x)
        return DefinedFunction._eval_aseries(self, n, args0, x, logx) if found is None else found

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return None if values[0] == 0 else mpmath.mpc(mpmath.ci(values[0]))


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:Shi
class ShiNode(TrigonometricIntegral):
    """The hyperbolic sine integral ``Shi(z)``, unevaluated (``Shi``
    evaluates)."""

    function_name = 'Shi'

    @classmethod
    def at_zero(cls) -> Expr:
        return ZERO

    @classmethod
    def at_infinity(cls) -> Expr:
        return oo

    @classmethod
    def at_negative_infinity(cls) -> Expr:
        return NegativeInfinity()

    @classmethod
    def minus_factor(cls, z: Expr) -> Expr:
        return mul(MINUS_ONE, Shi(z))

    @classmethod
    def i_factor(cls, z: Expr, sign: int) -> Expr:
        return mul(I, Si(z), Integer(sign))

    @classmethod
    def integrand(cls, z: Expr) -> Expr:
        from sympy_extras.functions.elementary.hyperbolic import sinh
        return sinh(z)

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The asymptotic series along the real axis, from those of ``Ei``
        and ``E1`` (not SymPy's, which has none: the series at ``oo`` was the
        function itself; :mod:`sympy_extras.functions._asymptotic_rules`)."""
        from sympy_extras.functions._asymptotic_rules import hyperbolic_integral_at_infinity
        found = hyperbolic_integral_at_infinity(True, self._args[0], args0[0], n, x)
        return DefinedFunction._eval_aseries(self, n, args0, x, logx) if found is None else found

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mpmath.mpc(mpmath.shi(values[0]))


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:Chi
class ChiNode(TrigonometricIntegral):
    """The hyperbolic cosine integral ``Chi(z)``, unevaluated (``Chi``
    evaluates)."""

    function_name = 'Chi'
    odd = False

    @classmethod
    def at_zero(cls) -> Expr:
        return zoo

    @classmethod
    def at_infinity(cls) -> Expr:
        return oo

    @classmethod
    def at_negative_infinity(cls) -> Expr:
        return oo

    @classmethod
    def minus_factor(cls, z: Expr) -> Expr:
        return add(Chi(z), mul(I, pi))

    @classmethod
    def i_factor(cls, z: Expr, sign: int) -> Expr:
        return add(Ci(z), mul(I, pi, HALF, Integer(sign)))

    @classmethod
    def integrand(cls, z: Expr) -> Expr:
        from sympy_extras.functions.elementary.hyperbolic import cosh
        return cosh(z)

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The asymptotic series along the real axis, from those of ``Ei``
        and ``E1`` (not SymPy's, which has none: the series at ``oo`` was the
        function itself; :mod:`sympy_extras.functions._asymptotic_rules`)."""
        from sympy_extras.functions._asymptotic_rules import hyperbolic_integral_at_infinity
        found = hyperbolic_integral_at_infinity(False, self._args[0], args0[0], n, x)
        return DefinedFunction._eval_aseries(self, n, args0, x, logx) if found is None else found

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return None if values[0] == 0 else mpmath.mpc(mpmath.chi(values[0]))


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:li
class LiNode(DefinedFunction):
    """The logarithmic integral ``li(z)``, unevaluated (``li``
    evaluates)."""

    function_name = 'li'

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [z] = args
        if z.is_zero:
            return ZERO
        if z == ONE:
            return NegativeInfinity()
        if isinstance(z, Infinity):
            return oo
        return None

    def fdiff(self, argindex: int) -> Expr:
        from sympy_extras.functions.elementary.exponential import log
        return div(ONE, log(self.args[0]))

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        z = self.args[0]
        if z.is_extended_negative is not False:
            # the branch cut (-oo, 0), unless z is known to be off it (SymPy
            # only excludes a z known to be on it: conjugate(li(-z)) is
            # li(-z) there for a real z)
            return None
        return li(conjugate(z))

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return None if values[0] == 1 else mpmath.mpc(mpmath.li(values[0]))

    def _eval_facts(self) -> dict[str, bool]:
        facts: dict[str, bool] = {'commutative': True}
        if self.args[0].is_zero:
            facts['zero'] = True
        return facts


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:Li
class OffsetLiNode(DefinedFunction):
    """The offset logarithmic integral ``Li(z) = li(z) - li(2)``,
    unevaluated (``Li`` evaluates)."""

    function_name = 'Li'

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [z] = args
        if isinstance(z, Infinity):
            return oo
        if z == Integer(2):
            return ZERO
        if z == ONE:
            return NegativeInfinity()  # (not SymPy's: no value)
        return None

    def _regular_form(self, x: Symbol) -> Optional[Expr]:
        z = self.args[0]
        return sub(li(z), li(Integer(2))) if z.has(x) and z.subs(x, ZERO) == ONE else None

    def fdiff(self, argindex: int) -> Expr:
        from sympy_extras.functions.elementary.exponential import log
        return div(ONE, log(self.args[0]))

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return None if values[0] == 1 else mpmath.mpc(mpmath.li(values[0], offset=True))

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


def Si(z: ExprLike) -> Expr:
    """The sine integral, evaluated (the class is :class:`SiNode`)."""
    return SiNode.apply(to_expr(z))


def Ci(z: ExprLike) -> Expr:
    """The cosine integral, evaluated (the class is :class:`CiNode`)."""
    return CiNode.apply(to_expr(z))


def Shi(z: ExprLike) -> Expr:
    """The hyperbolic sine integral, evaluated (the class is :class:`ShiNode`)."""
    return ShiNode.apply(to_expr(z))


def Chi(z: ExprLike) -> Expr:
    """The hyperbolic cosine integral, evaluated (the class is :class:`ChiNode`)."""
    return ChiNode.apply(to_expr(z))


def li(z: ExprLike) -> Expr:
    """The logarithmic integral, evaluated (the class is :class:`LiNode`)."""
    return LiNode.apply(to_expr(z))


def Li(z: ExprLike) -> Expr:
    """The offset logarithmic integral, evaluated (the class is
    :class:`OffsetLiNode`)."""
    return OffsetLiNode.apply(to_expr(z))


#: the largest binary exponent of an argument of the Fresnel integrals
#: which is evaluated (with twice as many bits more than the precision)
_FRESNEL_EXPONENT_BITS = 2**15


def _fresnel_value(f: Callable[[mpmath.mpc], mpmath.mpc], z: mpmath.mpc) -> Optional[mpmath.mpc]:
    """``f(z)`` for mpmath's ``fresnels`` or ``fresnelc``. At a large
    argument mpmath reduces ``pi*z**2/2`` at the working precision, and
    the oscillating part had no right digit (``fresnels(10**20)`` at 30
    digits, sympy/sympy#32168 EC8): the value is computed with ``2*k``
    more bits for an argument near ``2**k`` and confirmed at twice the
    precision; and the function has lost as many bits with respect to
    its argument (its derivative is ``sin(pi*z**2/2)``), recorded for
    :func:`~sympy_extras.core.evalf.evalf` to raise the precision of
    the argument."""
    size = int(mpmath.mag(z)) if z != 0 and mpmath.isfinite(z) else 0
    if size <= 2:
        return mpmath.mpc(f(z))
    if size > _FRESNEL_EXPONENT_BITS:
        return None
    record_lost_bits(2*size + 2)
    return confirmed(lambda: f(z), 2*size)


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:FresnelIntegral
class FresnelIntegral(DefinedFunction):
    """The common rules of ``fresnels`` and ``fresnelc``: ``1/2`` at
    ``oo``, ``0`` at ``0``, ``-1`` and ``I`` taken out of the argument
    (``fresnels(I*z) = -I*fresnels(z)``, ``fresnelc(I*z) =
    I*fresnelc(z)``), the derivative ``trigfunc(pi*z**2/2)``."""

    #: SymPy's _sign: the factor of I taken out (-1 for fresnels)
    sign: int = 1

    @classmethod
    def evaluating(cls, z: Expr) -> Expr:
        raise NotImplementedError

    @classmethod
    def integrand(cls, z: Expr) -> Expr:
        raise NotImplementedError

    @classmethod
    def cointegrand(cls, z: Expr) -> Expr:
        """The other trigonometric function of the asymptotic series
        (``cos`` for ``fresnels``, ``sin`` for ``fresnelc``)."""
        raise NotImplementedError

    # PORTED FROM SYMPY: sympy/functions/special/error_functions.py:fresnels._eval_aseries
    # PORTED FROM SYMPY: sympy/functions/special/error_functions.py:fresnelc._eval_aseries
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The asymptotic series at ``oo`` and ``-oo``: ``1/2`` (``-1/2``)
        plus odd powers of the argument times ``sin`` and ``cos`` of its
        square, SymPy's expansion of ``S1(z) = S(z*sqrt(2/pi))`` rescaled."""
        from math import factorial
        from sympy_extras.core.order import order
        point = args0[0]
        if not isinstance(point, (Infinity, NegativeInfinity)):
            return DefinedFunction._eval_aseries(self, n, args0, x, logx)
        scale = sqrt(Integer(2) / pi)
        # (S1 at z/scale: SymPy puts scale*x for x in the series instead, right for a multiple of 1/x only,
        # and fresnels(x + 1) had another phase)
        z = self.args[0] / scale
        two = Integer(2)
        p = [Integer((-1)**k * factorial(4 * k + 1)) / (two**(2 * k + 2) * z**(4 * k + 3) * two**(2 * k)
                                                      * Integer(factorial(2 * k)))
             for k in range(n) if 4 * k + 3 < n]
        q = [ONE / (two * z)] + [Integer((-1)**k * factorial(4 * k - 1))
                                 / (two**(2 * k + 1) * z**(4 * k + 1) * two**(2 * k - 1) * Integer(factorial(2 * k - 1)))
                                 for k in range(1, n) if 4 * k + 1 < n]
        p = [-scale * t for t in p]
        q = [Integer(type(self).sign) * scale * t for t in q]
        s = ONE if isinstance(point, Infinity) else MINUS_ONE
        series = add(mul(self.integrand(z**2), add(*p)), mul(self.cointegrand(z**2), add(*q)))
        return s * HALF + series + order(ONE / z**n, x)

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [z] = args
        if isinstance(z, Infinity):
            return HALF
        if z.is_zero:
            return ZERO
        prefactor: Expr = ONE
        argument = z
        changed = False
        negated = argument.extract_multiplicatively(MINUS_ONE)
        if negated is not None:
            prefactor, argument, changed = mul(MINUS_ONE, prefactor), negated, True
        rotated = argument.extract_multiplicatively(I)
        if rotated is not None:
            prefactor, argument, changed = mul(Integer(cls.sign), I, prefactor), rotated, True
        if changed:
            return mul(prefactor, cls.evaluating(argument))
        return None

    def fdiff(self, argindex: int) -> Expr:
        return self.integrand(mul(HALF, pi, pow(self.args[0], Integer(2))))

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        return type(self).apply(conjugate(self.args[0]))

    def _eval_facts(self) -> dict[str, bool]:
        a = facts_of(self.args[0])
        facts: dict[str, bool] = {'commutative': True}
        # (no False for an argument which may not be real: the functions have zeros there, fresnels at
        # 0.28854... + 2.00925...*I; SymPy has the facts of the argument)
        if a.get('extended_real'):
            facts['extended_real'] = True
        if a.get('zero') or (a.get('zero') is False and a.get('extended_real')):
            facts['zero'] = a['zero']
        return facts


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:fresnels
class FresnelS(FresnelIntegral):
    """The Fresnel integral ``fresnels(z)``, unevaluated (``fresnels``
    evaluates)."""

    unbranched = True

    function_name = 'fresnels'
    generic_nseries = True
    sign = -1

    @classmethod
    def evaluating(cls, z: Expr) -> Expr:
        return fresnels(z)

    @classmethod
    def integrand(cls, z: Expr) -> Expr:
        from sympy_extras.functions.elementary.trigonometric import sin
        return sin(z)

    @classmethod
    def cointegrand(cls, z: Expr) -> Expr:
        from sympy_extras.functions.elementary.trigonometric import cos
        return cos(z)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return _fresnel_value(mpmath.fresnels, values[0])


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:fresnelc
class FresnelC(FresnelIntegral):
    """The Fresnel integral ``fresnelc(z)``, unevaluated (``fresnelc``
    evaluates)."""

    unbranched = True

    function_name = 'fresnelc'
    generic_nseries = True
    sign = 1

    @classmethod
    def evaluating(cls, z: Expr) -> Expr:
        return fresnelc(z)

    @classmethod
    def integrand(cls, z: Expr) -> Expr:
        from sympy_extras.functions.elementary.trigonometric import cos
        return cos(z)

    @classmethod
    def cointegrand(cls, z: Expr) -> Expr:
        from sympy_extras.functions.elementary.trigonometric import sin
        return sin(z)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return _fresnel_value(mpmath.fresnelc, values[0])


def fresnels(z: ExprLike) -> Expr:
    """``fresnels(z)``, evaluated."""
    return FresnelS.apply(to_expr(z))


def fresnelc(z: ExprLike) -> Expr:
    """``fresnelc(z)``, evaluated."""
    return FresnelC.apply(to_expr(z))



# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:E1
def E1(z: ExprLike) -> Expr:
    """The classical exponential integral ``expint(1, z)``."""
    return expint(Integer(1), z)



# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:erf2
class Erf2(DefinedFunction):
    """The two-argument error function ``erf2(x, y) = erf(y) - erf(x)``,
    unevaluated (``erf2`` evaluates)."""

    function_name = 'erf2'
    generic_nseries = True
    nargs = frozenset({2})
    call_nargs = frozenset({2})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        x, y = args
        special = (oo, NegativeInfinity(), ZERO)
        if isinstance(x, NaN) or isinstance(y, NaN):
            return nan
        if x == y:
            return ZERO
        if x in special or y in special:
            return sub(erf(y), erf(x))
        if isinstance(y, Erf2inv) and y.args[0] == x:
            return y.args[1]
        if x.is_zero or y.is_zero or (x.is_extended_real and x.is_infinite) or (y.is_extended_real and y.is_infinite):
            return sub(erf(y), erf(x))
        sign_x, sign_y = x.could_extract_minus_sign(), y.could_extract_minus_sign()
        if sign_x and sign_y:
            return mul(MINUS_ONE, erf2(mul(MINUS_ONE, x), mul(MINUS_ONE, y)))
        if sign_x or sign_y:
            return sub(erf(y), erf(x))
        return None

    def fdiff(self, argindex: int) -> Expr:
        x, y = self.args
        if argindex == 1:
            return div(mul(Integer(-2), exp(mul(MINUS_ONE, pow(x, Integer(2))))), sqrt(pi))
        return div(mul(Integer(2), exp(mul(MINUS_ONE, pow(y, Integer(2))))), sqrt(pi))

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        return erf2(conjugate(self.args[0]), conjugate(self.args[1]))

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        from sympy_extras.core.evalf import record_cancellation
        x, y = values
        # erf(y) - erf(x) as a difference of complementary error functions
        # on the side where both are near 1 or -1 (erf2(55/2, 12), -1.4e-64,
        # was 0.0: erf(12) and erf(55/2) are 1 to 64 digits); the bits which
        # the difference loses are recorded as a sum's, for evalf to raise
        # the working precision (of the arguments too)
        if mpmath.re(x) >= 0 and mpmath.re(y) >= 0:
            first, second = complementary_error(x), complementary_error(y)
        elif mpmath.re(x) <= 0 and mpmath.re(y) <= 0:
            first, second = complementary_error(-y), complementary_error(-x)
        else:
            first, second = mpmath.erf(y), mpmath.erf(x)
        difference = mpmath.mpc(first - second)
        record_cancellation([mpmath.mpc(first), mpmath.mpc(-second)], difference, int(mpmath.mp.prec))
        return difference

    def _eval_facts(self) -> dict[str, bool]:
        from sympy_extras.core.logic import false, true
        from sympy_extras.core.relational import eq
        x, y = self.args
        facts: dict[str, bool] = {'commutative': True}
        real = x.is_extended_real is True and y.is_extended_real is True
        if real:
            facts['extended_real'] = True
        equal = eq(x, y)
        if equal == true:
            facts['zero'] = True
        elif equal == false and real:
            # erf is increasing on the extended real line only: off it,
            # erf(y) = erf(x) at distinct points (not SymPy's zero False
            # for every x != y: erf2(x, x + 1) vanishes at x =
            # -1/2 + 3.30911...*I; noon round, task AX1)
            facts['zero'] = False
        return facts


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:erf2inv
class Erf2inv(DefinedFunction):
    """The inverse ``erf2inv(x, y)`` of ``erf2`` in its second argument,
    unevaluated (``erf2inv`` evaluates)."""

    function_name = 'erf2inv'
    generic_nseries = True
    nargs = frozenset({2})
    call_nargs = frozenset({2})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        x, y = args
        if isinstance(x, NaN) or isinstance(y, NaN):
            return nan
        if x.is_zero and y.is_zero:
            return ZERO
        if x.is_zero and y == ONE:
            return oo
        if x == ONE and y.is_zero:
            return ONE
        if x.is_zero:
            return erfinv(y)
        if isinstance(x, Infinity):
            return erfcinv(mul(MINUS_ONE, y))
        if y.is_zero:
            return x
        # no value at y = oo: erf(w) - erf(x) is bounded (SymPy returns
        # erfinv(x), for which erf2 is x - erf(x))
        return None

    def fdiff(self, argindex: int) -> Expr:
        x, y = self.args
        if argindex == 1:
            return exp(sub(pow(erf2inv(x, y), Integer(2)), pow(x, Integer(2))))
        return mul(sqrt(pi), HALF, exp(pow(erf2inv(x, y), Integer(2))))

    def _eval_facts(self) -> dict[str, bool]:
        x, y = self.args
        facts: dict[str, bool] = {'commutative': True}
        if x.is_zero and y.is_zero:
            facts['zero'] = True
        return facts


def erf2(x: ExprLike, y: ExprLike) -> Expr:
    """``erf2(x, y)``, evaluated."""
    return Erf2.apply(to_expr(x), to_expr(y))


def erf2inv(x: ExprLike, y: ExprLike) -> Expr:
    """``erf2inv(x, y)``, evaluated."""
    return Erf2inv.apply(to_expr(x), to_expr(y))


# ---------------------------------------------------------------------
# the helpers which make erf, Ei and li tractable for the Gruntz algorithm

def _helper_aseries(terms: list[Expr], o: Expr, x: Symbol, n: int, logx: Optional[Expr]) -> Expr:
    """The terms expanded and the order added (SymPy: "it is very
    inefficient to first add the order and then do the nseries")."""
    return add(*terms)._eval_nseries(x, n, logx, ZERO) + o


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:_erfs
class Erfs(DefinedFunction):
    """SymPy's helper ``_erfs(z) = (1 - erf(z))*exp(z**2)``, which makes
    ``erf`` tractable for the Gruntz algorithm, unevaluated (``erfs``
    evaluates). As SymPy's, it has no numerical value."""

    function_name = '_erfs'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [a] = args
        if a.is_zero:
            return ONE
        return None

    # PORTED FROM SYMPY: sympy/functions/special/error_functions.py:_erfs._eval_aseries
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        from sympy_extras.core.order import order
        from sympy_extras.functions.combinatorial.factorials import factorial
        from .gamma_functions import within_sector
        point = args0[0]
        # the expansion at oo, and at I*oo (SymPy: "is the series really correct?"); not SymPy's: along every ray
        # of |arg(z)| < 3*pi/4, where it holds (DLMF 7.12.1; erf((1 + I)*x) had no limit)
        if isinstance(point, Infinity) or isinstance(point.extract_multiplicatively(I), Infinity) \
                or within_sector(point, Rational(3, 4)):
            z = self._args[0]
            terms = [div(factorial(Integer(2 * k)) * pow(Integer(-4), Integer(-k)), sqrt(pi) * factorial(Integer(k)))
                     * pow(div(ONE, z), Integer(2 * k + 1)) for k in range(n)]
            return _helper_aseries(terms, order(div(ONE, pow(z, Integer(2 * n + 1))), x), x, n, logx)
        return DefinedFunction._eval_aseries(self, n, args0, x, logx)

    def fdiff(self, argindex: int) -> Expr:
        z = self._args[0]
        return -2 / sqrt(pi) + 2 * z * erfs(z)

    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        """``1/(sqrt(pi)*z)`` where the argument goes to infinity along a
        ray of the asymptotic series (not SymPy's, for which the helper is
        its own leading term: a power of it had no series, and
        ``Abs(erf((1 + I)*x) - 1)`` no limit)."""
        from .gamma_functions import within_sector
        z = self._args[0]
        if z.has(x):
            point = z.limit(x, ZERO)
            if isinstance(point, Infinity) or within_sector(point, Rational(3, 4)):
                return div(ONE, mul(sqrt(pi), z)).as_leading_term(x, logx=logx, cdir=cdir)
        return DefinedFunction._eval_as_leading_term(self, x, logx, cdir)

    def _eval_conjugate(self) -> Optional[Expr]:
        """``_erfs(conjugate(z))``: ``erfc`` and ``exp`` are real on the
        real axis and entire."""
        from sympy_extras.functions.elementary.complexes import conjugate
        return erfs(conjugate(self._args[0]))

    def rewrite_intractable(self, args: tuple[Expr, ...]) -> Expr:
        """SymPy's ``_eval_rewrite_as_intractable``: ``(1 - erf(z))*exp(z**2)``."""
        z = args[0]
        return mul(sub(ONE, erf(z)), exp(pow(z, Integer(2))))

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


def erfs(z: ExprLike) -> Expr:
    """``_erfs(z)``, evaluated."""
    return Erfs.apply(to_expr(z))


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:_eis
class Eis(DefinedFunction):
    """SymPy's helper ``_eis(z) = exp(-z)*Ei(z)``, which makes ``Ei`` and
    ``li`` tractable for the Gruntz algorithm, unevaluated (``eis``
    evaluates). As SymPy's, it has no numerical value."""

    function_name = '_eis'

    # PORTED FROM SYMPY: sympy/functions/special/error_functions.py:_eis._eval_aseries
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        from sympy_extras.core.order import order
        from sympy_extras.functions.combinatorial.factorials import factorial
        if not isinstance(args0[0], (Infinity, NegativeInfinity)):
            return DefinedFunction._eval_aseries(self, n, args0, x, logx)
        z = self._args[0]
        terms = [factorial(Integer(k)) * pow(div(ONE, z), Integer(k + 1)) for k in range(n)]
        return _helper_aseries(terms, order(div(ONE, pow(z, Integer(n + 1))), x), x, n, logx)

    def fdiff(self, argindex: int) -> Expr:
        z = self._args[0]
        return sub(div(ONE, z), eis(z))

    def rewrite_intractable(self, args: tuple[Expr, ...]) -> Expr:
        """SymPy's ``_eval_rewrite_as_intractable``: ``exp(-z)*Ei(z)``."""
        z = args[0]
        return mul(exp(mul(MINUS_ONE, z)), Ei(z))

    # PORTED FROM SYMPY: sympy/functions/special/error_functions.py:_eis._eval_as_leading_term
    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        from sympy_extras.core.function import Application, on_the_log_scale
        if logx is not None:
            # (_eis(log(1/x)) is _eis(-logx), of the order of 1/logx: the limit of li(x)*log(x)/x - 1 at oo,
            # whose tractable form is log(x)*_eis(log(x)) - 1, was -1; sympy/sympy#32055 LG1)
            slow = on_the_log_scale(self, x, logx, cdir)
            if slow is not None:
                return slow
        x0 = self._args[0].limit(x, ZERO)
        if x0.is_zero:
            return self.rewrite_intractable(self._args)._eval_as_leading_term(x, logx, cdir)
        return Application._eval_as_leading_term(self, x, logx, cdir)

    # PORTED FROM SYMPY: sympy/functions/special/error_functions.py:_eis._eval_nseries
    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        from sympy_extras.core.function import Application
        x0 = self._args[0].limit(x, ZERO)
        if x0.is_zero:
            return self.rewrite_intractable(self._args)._eval_nseries(x, n, logx, ZERO)
        return Application._eval_nseries(self, x, n, logx, ZERO)

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


def eis(z: ExprLike) -> Expr:
    """``_eis(z)``, evaluated (nothing to evaluate: the node)."""
    return Eis.apply(to_expr(z))
