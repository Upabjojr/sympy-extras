"""The leading terms of the special functions with a rule of their own in
SymPy (``_eval_as_leading_term``), as a table by class name for
:meth:`~sympy_extras.core.function.DefinedFunction._eval_as_leading_term`.

Ported from SymPy's ``sympy.functions`` (the ``_eval_as_leading_term``
methods of LambertW, factorial, binomial, gamma, polygamma, digamma,
trigamma, zeta, erf, erfc, erfi, Ei, Si, Ci, Shi, Chi, fresnels, fresnelc,
arg, floor, ceiling, frac, besselj, bessely, besseli, besselk and
SingularityFunction).
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: the _eval_as_leading_term methods of
# sympy/functions/special/error_functions.py, gamma_functions.py,
# zeta_functions.py, bessel.py, singularity_functions.py,
# sympy/functions/combinatorial/factorials.py and
# sympy/functions/elementary/exponential.py (LambertW), complexes.py (arg),
# integers.py (floor, ceiling, frac) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; a table of functions by class name.
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import Callable, Optional

from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import ComplexInfinity, EulerGamma, I, Infinity, Integer, NaN, NegativeInfinity, Rational, pi
from sympy_extras.core.symbol import Symbol

__all__ = ['rules']

Rule = Callable[[Expr, Symbol, Optional[Expr], Expr], Expr]


def _e(b: Basic) -> Expr:
    assert isinstance(b, Expr)
    return b


def _arg(f: Expr, i: int = 0) -> Expr:
    return _e(f.args[i])


def _same(f: Expr, *args: Expr) -> Expr:
    """SymPy's ``self.func(*args)``: the function of the new arguments."""
    return _e(f._evaluated(tuple(args)))


def _lead(e: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    return e.as_leading_term(x, logx=logx, cdir=cdir)


def _limit_dir(arg: Expr, x: Symbol, negative: bool) -> Expr:
    from sympy_extras.core.limits import limit
    return limit(arg, x, Integer(0), '-' if negative else '+')


def _at_zero(arg: Expr, x: Symbol, cdir: Expr) -> Expr:
    """The value of ``arg`` at ``x = 0``, from the side ``cdir`` where
    ``arg`` may jump there (``acot(x)``, ``floor(x)``: the substitution
    gave the value at the point, ``gamma(acot(x))`` at 0 from the left was
    ``gamma(pi/2)``, in SymPy too)."""
    from sympy_extras.functions.elementary._series import one_sided_value
    return one_sided_value(arg, x, _e(arg.subs(x, Integer(0))), cdir)


def _log_term(arg: Expr, x: Symbol, logx: Optional[Expr]) -> Expr:
    """``log(c) + e*log(x) + EulerGamma`` for the leading term ``c*x**e``."""
    from sympy_extras.functions.elementary.exponential import log
    c, ex = arg.as_coeff_exponent(x)
    lx = log(x) if logx is None else logx
    return log(c) + ex * lx + EulerGamma


def _re_negative(cdir: Expr) -> bool:
    from sympy_extras.functions.elementary.complexes import re
    return re(cdir).is_negative is True


def lambertw_branch(arg: Expr, k: Expr, arg0: Expr, x: Symbol, cdir: Expr) -> Expr:
    """The branch whose value at ``arg0`` is the limit of
    ``LambertW(arg, k)`` at ``x = 0`` from the side ``cdir``: ``k``, or for
    an ``arg0`` on the cut (``(-oo, -1/E)`` for ``k = 0``, ``(-oo, 0)`` for
    the others) with ``arg`` below it the next one, ``k - 1`` (``-1`` for
    ``k = 1`` on ``(-1/E, 0)``; Corless et al., On the Lambert W function,
    1996, section 4)."""
    from sympy_extras.core.numbers import E
    from sympy_extras.functions.elementary._series import approach_side
    from sympy_extras.functions.elementary.complexes import im
    beyond = (arg0 + 1/E).is_negative
    if k.is_zero is True:
        if beyond is not True:
            return k
    elif arg0.is_negative is not True:
        return k
    side = approach_side(arg, x, cdir, im)
    if side is None:
        raise NotImplementedError('the side of the branch cut of LambertW(%s, %s) is not known' % (arg, k))
    if side >= 0:
        return k
    if k == Integer(1) and beyond is not True:
        return Integer(-1)
    return k - 1


# PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:LambertW._eval_as_leading_term
def _lambertw(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.polys.polytools import cancel
    if len(f.args) == 1:
        arg = _arg(f)
        arg0 = cancel(_at_zero(arg, x, cdir))
        if arg0.is_finite is not True or arg0.has(NaN, ComplexInfinity):
            # not SymPy's, which gave LambertW(zoo) for LambertW(1/x) and LambertW(nan) for
            # LambertW(exp(1/x)): at an infinite argument LambertW(z) = log(z) - log(log(z)) + o(1), whose
            # leading term is that of log(z) when it is a power of x. When it is a logarithm (LambertW(1/x)),
            # log(log(z)) is no smaller for the leading terms, which cannot tell them apart: -log(x) - (-log(x))
            # + log(-log(x)) made the limit of LambertW(x) - log(x) + log(log(x)) at oo oo, for 0
            from sympy_extras.core.coreerrors import PoleError
            from sympy_extras.core.limits import limit
            from sympy_extras.functions.elementary.exponential import log
            lim = limit(arg, x, Integer(0), '-' if _re_negative(cdir) else '+')
            if lim.is_infinite is True:
                lead = log(arg).as_leading_term(x, logx=logx, cdir=cdir)
                coeff, exponent = lead.as_coeff_exponent(x)
                if exponent.is_zero is False and not coeff.has(x):
                    return lead
                raise PoleError('Cannot expand %s around 0' % (f,))
            if lim.is_finite is True and not lim.has(NaN, ComplexInfinity):
                arg0 = lim
        if arg0.is_zero is not True:
            # (SymPy has the value from above on the cut for both sides)
            k = lambertw_branch(arg, Integer(0), arg0, x, cdir)
            return _same(f, arg0) if k.is_zero is True else _same(f, arg0, k)
        return arg.as_leading_term(x)
    # (SymPy's method returns None for two arguments: Expr.as_leading_term raises)
    arg, k = _arg(f), _arg(f, 1)
    if not k.has(x):
        arg0 = cancel(_at_zero(arg, x, cdir))
        if arg0.is_finite is not False and arg0.is_zero is not True and not arg0.has(NaN, ComplexInfinity):
            return _same(f, arg0, lambertw_branch(arg, k, arg0, x, cdir))
    raise NotImplementedError('as_leading_term(%s, %s)' % (f, x))


# PORTED FROM SYMPY: sympy/functions/combinatorial/factorials.py:factorial._eval_as_leading_term
def _factorial(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.coreerrors import PoleError
    arg = _arg(f).as_leading_term(x, cdir=cdir)
    arg0 = _e(arg.subs(x, Integer(0)))
    if arg0.is_zero is True:
        return Integer(1)
    if arg0.is_integer is True and arg0.is_negative is True:
        # a pole, where SymPy has the node at the pole, zoo: factorial(x - 2) + 1/x had the limit oo at 0
        from sympy_extras.functions.special.gamma_functions import gamma
        return gamma(_arg(f) + 1).as_leading_term(x, logx=logx, cdir=cdir)
    if arg0.is_infinite is not True:
        return _same(f, arg)
    raise PoleError('Cannot expand %s around 0' % (f,))


# PORTED FROM SYMPY: sympy/functions/combinatorial/factorials.py:binomial._eval_as_leading_term
def _binomial(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.functions.special.gamma_functions import Gamma
    rewritten = f.rewrite(Gamma)
    assert isinstance(rewritten, Expr)
    return rewritten._eval_as_leading_term(x, logx, cdir)


# PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:gamma._eval_as_leading_term
def _gamma(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.coreerrors import PoleError
    arg = _arg(f)
    x0 = _at_zero(arg, x, cdir)
    if x0.is_integer is True and x0.is_nonpositive is True:
        n = -x0
        res = Integer(-1)**n / _same(f, n + 1)
        return res / (arg + n).as_leading_term(x)
    if x0.is_infinite is not True:
        return _same(f, x0)
    raise PoleError()


# PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:polygamma._eval_as_leading_term
def _polygamma(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.order import Order, order
    from sympy_extras.functions.combinatorial.factorials import factorial
    from sympy_extras.functions.elementary.exponential import log
    if logx is not None:
        from sympy_extras.core.function import DefinedFunction, on_the_log_scale
        assert isinstance(f, DefinedFunction)
        slow = on_the_log_scale(f, x, logx, cdir)
        if slow is not None:
            return slow
    n, z = [a.as_leading_term(x, cdir=cdir) for a in f.args if isinstance(a, Expr)]
    o = order(z, x)
    assert isinstance(o, Order)
    if n == 0 and o.contains(1 / x):
        lx = log(x) if logx is None else logx
        n_o = o.getn()
        assert n_o is not None
        # not SymPy's: with the logarithm of the coefficient, which is of the same order as the other
        # terms of a sum once log(x) is a symbol of its own (digamma(3/x) is log(3) - log(x) + o(1)): the
        # limit of 1 - digamma(3*x) + digamma(x) at oo was 1 (SymPy 1.14 too), it is 1 - log(3)
        c, ex = z.as_coeff_exponent(x)
        if c.has(x):
            c, ex = _power_apart(z, x)
        if ex == n_o and (c.has(x) or logx is not None and bool(c.free_symbols & logx.free_symbols)):
            # not SymPy's: a coefficient in log(x) (loggamma(1/x) has the leading term (-log(x) - 1)/x), whose
            # logarithm was dropped though it is of the order of the other terms once log(x) is a symbol of
            # its own: digamma(loggamma(1/x)) had the leading term -logx, exp(digamma(loggamma(1/x))) that of
            # 1/x, which is (-log(x) - 1)/x, and the limit of 2 - exp(exp(digamma(loggamma(x)))/x)/x at oo
            # was 2, it is 2 - exp(-1)
            return _log_of_coefficient(c, x, logx, cdir) + n_o * lx
        # (and of a coefficient off the real axis, where Stirling's series holds: the limit of
        # x*(digamma(I*x) - log(x) - I*pi/2) at oo was -oo*I, it is I/2)
        if (c.is_positive is True or (c.is_number and c.is_extended_real is False)) and ex == n_o:
            return log(c) + n_o * lx
        if c.is_extended_negative is True:
            # not SymPy's: on the negative axis digamma(z) = digamma(1 - z) - pi*cot(pi*z) has the poles of the
            # cotangent, and no leading term (digamma(-1/x) had -log(x))
            from sympy_extras.core.coreerrors import PoleError
            raise PoleError('%s has no leading term on the negative axis' % (f,))
        return n_o * lx
    at = _at_zero(_arg(f, 1), x, cdir)
    if isinstance(n, Integer) and n >= 0 and isinstance(at, Integer) and at <= 0:
        # not SymPy's, which has the value zoo at the poles -1, -2, ... (the limit of gamma(2*x - 1)/digamma(x
        # - 2) at 0 was 0, it is -1/2; digamma(x) had none): the leading term of the pole
        return Integer(-1)**(n + 1) * factorial(n) * (_arg(f, 1) - at).as_leading_term(x)**(-n - 1)
    return _same(f, n, z)


def _power_apart(z: Expr, x: Symbol) -> tuple[Expr, Expr]:
    """``(c, e)`` with ``z = c*x**e``, the powers of ``x`` with exponents
    free of ``x`` among the factors of ``z`` in ``x**e`` (``-log(x)/x`` is
    ``(-log(x), -1)``, which ``as_coeff_exponent`` gives as
    ``(-log(x)/x, 0)``)."""
    from sympy_extras.core.add import add
    from sympy_extras.core.mul import Mul, mul
    from sympy_extras.core.power import Pow
    rest: list[Expr] = []
    e: Expr = Integer(0)
    for factor in Mul.make_args(z):
        if factor == x:
            e = add(e, Integer(1))
        elif isinstance(factor, Pow) and factor.base == x and not factor.exp.has(x):
            e = add(e, factor.exp)
        else:
            rest.append(factor)
    return mul(*rest), e


def _log_of_coefficient(c: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    """``log(c)`` for a coefficient ``c`` which is a function of ``log(x)``
    (written ``logx`` when given: a symbol, or a nonzero number times a
    symbol, ``-X`` in Gruntz's algorithm) positive near ``x = 0`` from the
    right; ``PoleError`` when ``c`` has ``x`` otherwise, is not known to be
    positive near 0, or ``x`` goes to 0 from another direction (the
    logarithm of the argument is then not that of ``c`` plus a multiple of
    ``log(x)``)."""
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.core.function import expand_log
    from sympy_extras.core.limits import Limit, limit
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.functions.elementary.exponential import log
    if not (cdir.is_zero is True or cdir.is_positive is True):
        raise PoleError('the logarithm of %s from the direction %s' % (c, cdir))
    lx: Expr
    s: Expr
    if logx is None:
        s = lx = Dummy('logx')
        toward: Expr = NegativeInfinity()
    else:
        k, s = logx.as_coeff_Mul()
        if not isinstance(s, Symbol) or not k.is_number or k.is_extended_real is not True or k.is_zero is not False:
            raise PoleError('the logarithm of %s with log(%s) = %s' % (c, x, logx))
        lx = logx
        # (logx goes to -oo)
        toward = NegativeInfinity() if k.is_positive is True else Infinity()
    on_scale = c.xreplace({log(x): lx})
    if on_scale.has(x):
        on_scale = expand_log(c, force=True).xreplace({log(x): lx})
    if on_scale.has(x) or not isinstance(s, Symbol):
        raise PoleError('%s is no function of log(%s)' % (c, x))
    try:
        found = limit(on_scale, s, toward)
    except (NotImplementedError, PoleError, ValueError):
        raise PoleError('the sign of %s near 0 is not known' % (c,))
    if isinstance(found, Limit) or found.is_extended_positive is not True:
        raise PoleError('%s is not known to be positive near 0' % (c,))
    back: dict[Basic, Basic] = {lx: log(x)} if logx is None else {}
    return log(on_scale).xreplace(back)


# PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:digamma._eval_as_leading_term
def _digamma(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.functions.special.gamma_functions import polygamma
    return polygamma(Integer(0), _arg(f)).as_leading_term(x, logx=logx, cdir=cdir)


# PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:trigamma._eval_as_leading_term
def _trigamma(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.functions.special.gamma_functions import polygamma
    return polygamma(Integer(1), _arg(f)).as_leading_term(x, logx=logx, cdir=cdir)


# PORTED FROM SYMPY: sympy/functions/special/zeta_functions.py:zeta._eval_as_leading_term
def _zeta(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.function import _generic_leading_term
    s = _arg(f)
    a = _arg(f, 1) if len(f.args) == 2 else Integer(1)
    try:
        _, ex = a.leadterm(x)
    except NotImplementedError:
        return f
    if ex.is_negative is True and s.is_positive is not True:
        raise NotImplementedError
    from sympy_extras.core.function import DefinedFunction
    assert isinstance(f, DefinedFunction)
    return _generic_leading_term(f, x, logx, cdir)


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:erf._eval_as_leading_term
def _erf(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.power import sqrt
    arg = _lead(_arg(f), x, logx, cdir)
    arg0 = _e(arg.subs(x, Integer(0)))
    if isinstance(arg0, ComplexInfinity):
        arg0 = _limit_dir(arg, x, cdir == -1)
    if x in arg.free_symbols and arg0.is_zero is True:
        return 2 * arg / sqrt(pi)
    from sympy_extras.core.numbers import Rational
    from sympy_extras.functions.special.gamma_functions import infinite_direction, within_sector
    if infinite_direction(arg0) is not None:
        # not SymPy's (erf((1 + I)*oo) unevaluated): along a ray of |arg(z)| <= pi/4, erf(z) = 1 - erfc(z) tends
        # to 1, erfc(z) ~ exp(-z**2)/(sqrt(pi)*z) tending to 0 (DLMF 7.12.1), and to -1 along the opposite rays
        if within_sector(arg0, Rational(1, 4), closed=True):
            return Integer(1)
        if within_sector(-arg0, Rational(1, 4), closed=True):
            return Integer(-1)
        # not SymPy's (erf(oo*I), the value oo*I): between those sectors exp(-z**2) grows, -exp(-z**2)/(sqrt(pi)*z)
        # leads (DLMF 7.12.1)
        from sympy_extras.functions._asymptotic_rules import ray
        r = ray(arg0)
        if r is not None and r.compare(Rational(1, 4)) == 1 and r.compare(Rational(3, 4)) == -1:
            from sympy_extras.functions.elementary.exponential import exp
            return -exp(-_arg(f)**2) / (sqrt(pi) * arg)
    return _same(f, arg0)


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:erfc._eval_as_leading_term
def _erfc(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    arg = _lead(_arg(f), x, logx, cdir)
    arg0 = _e(arg.subs(x, Integer(0)))
    if isinstance(arg0, ComplexInfinity):
        arg0 = _limit_dir(arg, x, cdir == -1)
    if arg0.is_zero is True:
        return Integer(1)
    if isinstance(arg0, Infinity):
        # (DLMF 7.12.1; SymPy has 0, the value at oo)
        from sympy_extras.core.power import sqrt
        from sympy_extras.functions.elementary.exponential import exp
        return exp(-_arg(f)**2) / (sqrt(pi) * arg)
    from sympy_extras.core.numbers import Rational
    from sympy_extras.functions.special.gamma_functions import infinite_direction, within_sector
    if infinite_direction(arg0) is not None and x in arg.free_symbols:
        # not SymPy's (erfc((1 + I)*oo) unevaluated): the first term of the asymptotic series along the rays of
        # |arg(z)| < 3*pi/4 (DLMF 7.12.1), and 2 along the rays opposite to those where erf tends to 1
        if within_sector(arg0, Rational(3, 4)):
            from sympy_extras.core.power import sqrt
            from sympy_extras.functions.elementary.exponential import exp
            return exp(-_arg(f)**2) / (sqrt(pi) * arg)
        if within_sector(-arg0, Rational(1, 4), closed=True):
            return Integer(2)
    return _same(f, arg0)


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:erfi._eval_as_leading_term
def _erfi(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.power import sqrt
    arg = _lead(_arg(f), x, logx, cdir)
    arg0 = _e(arg.subs(x, Integer(0)))
    if x in arg.free_symbols and arg0.is_zero is True:
        return 2 * arg / sqrt(pi)
    if arg0.is_finite is True:
        return _same(f, arg0)
    return _same(f, arg)


def li_on_the_log_scale(arg: Expr, x: Symbol, logx: Expr, cdir: Expr) -> Optional[Expr]:
    """The leading term of ``li(arg)`` for an argument ``c*x**k + ...``
    with ``c > 0`` and ``k`` other than 0: that of ``Ei(log(arg))``
    (``_ei_on_the_log_scale``); ``None`` otherwise."""
    from sympy_extras.functions.elementary.exponential import log
    from sympy_extras.core.coreerrors import PoleError
    try:
        c, k = arg.leadterm(x, logx=logx, cdir=cdir)
    except (NotImplementedError, PoleError, ValueError):
        return None
    if c.has(x) or c.is_positive is not True or not isinstance(k, Rational) or k == 0:
        return None
    return _ei_on_the_log_scale(log(arg), x, logx, cdir)


def _ei_on_the_log_scale(arg: Expr, x: Symbol, logx: Expr, cdir: Expr) -> Optional[Expr]:
    """The leading term of ``Ei(arg)`` for an argument whose leading term
    is ``k*logx + r``, free of ``x`` with a rational ``k`` other than 0
    (``Ei(log(1/x))``, which is ``li(1/x)``): ``x**k`` times the
    coefficient ``exp(-k*logx)*Ei(k*logx + r)``, of the order of
    ``1/logx`` (not SymPy's, which had ``Ei(-logx)`` itself, a coefficient
    of ``x**0`` growing like ``1/x``: the limit of
    ``li(x)*log(x)/x - 1`` at ``oo`` was -1, it is 0; sympy/sympy#32055
    LG1)."""
    from sympy_extras.core.mul import mul
    from sympy_extras.core.power import pow
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.functions.special.error_functions import Ei
    # (a symbol of its own for logx, which Gruntz's algorithm gives as -X)
    lx = Dummy('logx')
    try:
        lead = arg.as_leading_term(x, logx=lx, cdir=cdir)
    except (NotImplementedError, PoleError, ValueError):
        return None
    if lead.has(x) or not lead.has(lx):
        return None
    k = lead.expand().coeff(lx)
    if not (isinstance(k, Rational) and k != 0) or (lead - k * lx).expand().has(lx):
        return None
    back: dict[Basic, Basic] = {lx: logx}
    return mul(pow(x, k), exp(mul(-k, logx)), Ei(lead.xreplace(back)))


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:Ei._eval_as_leading_term
def _ei(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.function import DefinedFunction, _generic_leading_term
    from sympy_extras.core.limits import limit
    from sympy_extras.functions.elementary.complexes import PolarLift, abs_
    from sympy_extras.functions.elementary.exponential import ExpPolar, log
    if logx is not None:
        on_scale = _ei_on_the_log_scale(_arg(f), x, logx, cdir)
        if on_scale is not None:
            return on_scale
    x0 = limit(_arg(f), x, Integer(0))
    if cdir == 0:
        # (no direction is the positive one: the limit of log(x) + expint(1, x) at 0, by Ei(-w) and Gruntz's
        # algorithm, was -EulerGamma - I*pi)
        cdir = Integer(1)
    arg = _arg(f).as_leading_term(x, cdir=cdir)
    direction = arg.dir(x, cdir)
    if x0.is_zero is True:
        c, ex = arg.as_coeff_exponent(x)
        if (c.is_extended_real is True and c.is_nonnegative is not True and c.is_negative is not True
                and not c.has(ExpPolar, PolarLift) and ex.is_integer is True):
            # not SymPy's: a real coefficient whose sign is not known
            # (Ei(a*x) with a real a). Ei is real on both half-lines,
            # EulerGamma + log(Abs(z)) + ..., where log(c) has the I*pi of
            # a negative c which nothing takes out (the bug: the limit of
            # Ei(a*x) - log(x) at 0 was EulerGamma + log(a) for every real
            # a, and Integral((exp(a*x) - 1)/x, (x, 0, 1)) came out as
            # Ei(a) - log(a) - EulerGamma, off by I*pi for a < 0; SymPy
            # 1.14 has the same). The I*pi of log(x) on the negative side
            # of x is taken out as for a known sign.
            lx = log(x) if logx is None else logx
            return log(abs_(c)) + ex * lx + EulerGamma - (ex * I * pi if _re_negative(cdir) else Integer(0))
        term = _log_term(arg, x, logx)
        if c.is_negative is True and ex.is_integer is True and cdir.is_negative is True:
            # not SymPy's: a negative coefficient on the negative side of
            # x, where log(c) and each log(x) have their I*pi (SymPy takes
            # none out: limit(Ei(-x) - log(-x), x, 0, '-') is EulerGamma +
            # 2*I*pi there, and EulerGamma)
            return term - (ex + 1) * I * pi
        if c.is_positive is True and ex.is_integer is True and cdir.is_negative is True:
            return term - ex * I * pi
        return term - (I * pi if _re_negative(direction) else Integer(0))
    from sympy_extras.functions._asymptotic_rules import ray
    r = ray(x0)
    if r is not None and r.upper() in (1, -1):
        # not SymPy's (the function itself): off the real axis Ei(z) = I*pi*sign(im(z)) - E1(-z), whose constant
        # leads in the left half-plane and on the imaginary axis (Ei(I/x) tends to I*pi), exp(z)/z in the right
        # one (DLMF 6.12.2)
        side = r.upper()
        position = r.compare(Rational(1, 2))
        if position is not None and side is not None:
            if position >= 0:
                return side * I * pi
            from sympy_extras.functions.elementary.exponential import exp
            return exp(_arg(f)) / arg
    assert isinstance(f, DefinedFunction)
    return _generic_leading_term(f, x, logx, cdir)


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:Si._eval_as_leading_term and Shi._eval_as_leading_term
def _odd_integral(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr, own_arg: Expr) -> Expr:
    """Si and Shi: the argument for a vanishing one."""
    arg = own_arg
    arg0 = _e(arg.subs(x, Integer(0)))
    if isinstance(arg0, NaN):
        arg0 = _limit_dir(arg, x, _re_negative(cdir))
    if arg0.is_zero is True:
        return arg
    if arg0.is_infinite is not True:
        return _same(f, arg0)
    return f


def _si(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    return _odd_integral(f, x, logx, cdir, _lead(_arg(f), x, logx, cdir))


def _shi(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    return _odd_integral(f, x, logx, cdir, _lead(_arg(f), x, logx, cdir))


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:Ci._eval_as_leading_term and Chi._eval_as_leading_term
def _even_integral(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    """Ci and Chi: the logarithm for a vanishing argument."""
    arg = _lead(_arg(f), x, logx, cdir)
    arg0 = _e(arg.subs(x, Integer(0)))
    if isinstance(arg0, NaN):
        arg0 = _limit_dir(arg, x, _re_negative(cdir))
    if arg0.is_zero is True:
        return _log_term(arg, x, logx)
    if arg0.is_finite is True:
        # not SymPy's: on the cut (-oo, 0) from below the value is the conjugate of the one taken there
        # (Ci(-1 - I*x) had Ci(-1), Ci(-1) - 2*I*pi is the limit; task AS1)
        from sympy_extras.functions._series_rules import beside_cut
        other_side = beside_cut(f, x, 1, logx, cdir)
        if other_side is not None and other_side.removeO().is_zero is not True:
            return other_side.removeO()
        return _same(f, arg0)
    return f


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:fresnels._eval_as_leading_term and fresnelc._eval_as_leading_term
def _fresnel(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr, sine: bool) -> Expr:
    from sympy_extras.core.numbers import Rational
    from sympy_extras.core.order import order
    arg = _lead(_arg(f), x, logx, cdir)
    arg0 = _e(arg.subs(x, Integer(0)))
    if isinstance(arg0, ComplexInfinity):
        arg0 = _limit_dir(arg, x, _re_negative(cdir))
    if arg0.is_zero is True:
        return pi * arg**3 / 6 if sine else arg
    if isinstance(arg0, (Infinity, NegativeInfinity)):
        s = 1 if isinstance(arg0, Infinity) else -1
        return s * Rational(1, 2) + order(x, x)
    return _same(f, arg0)


# PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:arg._eval_as_leading_term
def _arg_rule(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.core.symbol import Dummy
    t = Dummy('t', positive=True)
    d = Integer(1) if cdir == 0 else cdir
    z = _e(_arg(f).subs(x, d * t))
    if z.is_positive is True:
        return Integer(0)
    if z.is_negative is True:
        return pi
    raise PoleError('Cannot expand %s around 0' % (f,))


def _abs(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    """The absolute value of the leading term of the argument, on the ray
    of the direction (``x = cdir*t``, ``t > 0``): ``Abs(x**6 - x**5)`` is
    ``x**5`` from the right. Not SymPy's: its ``Abs`` has no rule, so that
    ``(1/Abs(x**5 + x**6)).series(x, 0, 3, dir='-')`` raises
    NotImplementedError (sympy/sympy#31275)."""
    from sympy_extras.core.accumbounds import AccumBounds
    from sympy_extras.core.function import DefinedFunction, _generic_leading_term
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.functions.elementary.complexes import abs_
    t = Dummy('t', positive=True)
    d = Integer(1) if cdir == 0 else cdir
    lead = _lead(_arg(f), x, logx, cdir)
    coefficient, _ = lead.as_coeff_exponent(x)
    if x in coefficient.free_symbols or lead.has(AccumBounds, ComplexInfinity, Infinity, NegativeInfinity, NaN):
        # no power of x (a logarithm) or no leading term at all (an
        # oscillating argument, bounds): SymPy's rule of functions
        assert isinstance(f, DefinedFunction)
        return _generic_leading_term(f, x, logx, cdir)
    return _e(abs_(_e(lead.subs(x, d * t))).subs(t, x / d))


# PORTED FROM SYMPY: sympy/functions/elementary/integers.py:floor._eval_as_leading_term and ceiling._eval_as_leading_term
def _round(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr, up: bool) -> Expr:
    from sympy_extras.core.accumbounds import AccumBounds
    arg = _arg(f)
    arg0 = _e(arg.subs(x, Integer(0)))
    r = _e(f.subs(x, Integer(0)))
    one_sided = _at_zero(arg, x, cdir)
    if one_sided != arg0 and not isinstance(arg0, (NaN, AccumBounds)):
        # (floor(acot(x)) at 0 from the left was floor(pi/2) = 1)
        arg0, r = one_sided, _same(f, one_sided)
    if isinstance(arg0, (NaN, AccumBounds)):
        arg0 = _limit_dir(arg, x, _re_negative(cdir))
        r = _same(f, arg0)
    if arg0.has(AccumBounds):
        if arg0.is_finite is True:
            return r
        return _lead(arg, x, logx, cdir)
    if arg0.is_infinite is True or (arg0.is_finite is not True and not arg0.free_symbols):
        return _lead(arg, x, logx, cdir)
    if cdir.is_extended_real is not True:
        # (SymPy's rule along a direction off the real axis)
        if arg0.is_finite is not True:
            return _lead(arg, x, logx, cdir)
        if arg0 == r:
            ndir = arg.dir(x, cdir)
            if ndir.is_negative is True:
                return r if up else r - 1
            if ndir.is_positive is True:
                return r + 1 if up else r
            raise NotImplementedError('Not sure of sign of %s' % ndir)
        return r
    # a finite point, or one with parameters (not SymPy's, which took the argument itself for a point whose
    # finiteness is not known: the limit of floor(x) at a was a; sympy/sympy#32055 LF7)
    from sympy_extras.functions.elementary._series import rounded_one_sided
    found = rounded_one_sided(r, arg, arg0, x, cdir, up)
    if found is None:
        raise NotImplementedError('Not sure of the side from which %s tends to %s' % (arg, arg0))
    return found


# PORTED FROM SYMPY: sympy/functions/elementary/integers.py:frac._eval_as_leading_term
def _frac(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.accumbounds import AccumBounds
    from sympy_extras.functions.elementary.integers import frac
    arg = _arg(f)
    arg0 = _e(arg.subs(x, Integer(0)))
    r = _e(f.subs(x, Integer(0)))
    one_sided = _at_zero(arg, x, cdir)
    if one_sided != arg0 and not isinstance(arg0, (NaN, AccumBounds)):
        # (frac(acot(x)) at 0 from the left was frac(pi/2))
        arg0, r = one_sided, frac(one_sided)
    if arg0.is_finite is True and r.is_zero is True:
        # (frac(2 - x) + exp(-1/x) had the limit 0 at 0: no direction is the positive one)
        if cdir.is_extended_real is True:
            from sympy_extras.functions.elementary._series import moving_side
            from sympy_extras.core.symbol import Dummy
            t = Dummy('t', positive=True)
            moving = _e((arg - arg0).subs(x, (Integer(1) if cdir == 0 else cdir) * t))
            side = moving_side(moving, t) if moving.is_extended_real is True else None
            if side == -1:
                return Integer(1)
            if side is not None:
                return _lead(arg - arg0, x, logx, cdir)
        ndir = arg.dir(x, cdir if cdir != 0 else Integer(1))
        if ndir.is_negative is True:
            return Integer(1)
        return _lead(arg - arg0, x, logx, cdir)
    if arg0.free_symbols and not arg0.has(AccumBounds) and arg0.is_infinite is not True \
            and cdir.is_extended_real is True:
        # a point with parameters: frac(a) = a - floor(a) by the value of floor from the side (not SymPy's, which
        # took the argument when the point is not known finite: the limit of frac(x) at a was a, and that at a real
        # r from the left frac(r), which is 0 for an integer r; sympy/sympy#32055 LF7)
        from sympy_extras.functions.elementary._series import rounded_one_sided
        from sympy_extras.functions.elementary.integers import floor
        below = rounded_one_sided(floor(arg0), arg, arg0, x, cdir, False)
        if below is None:
            raise NotImplementedError('Not sure of the side from which %s tends to %s' % (arg, arg0))
        return arg0 - below
    if arg0.is_finite is True:
        return r
    if isinstance(arg0, (ComplexInfinity, Infinity, NegativeInfinity)):
        return AccumBounds(Integer(0), Integer(1))
    if arg0.has(AccumBounds):
        # (not SymPy's, which takes the argument: the limit of frac(sin(x)) at oo was AccumBounds(-1, 1))
        return frac(arg0)
    return _lead(arg, x, logx, cdir)


def _bessel_parts(f: Expr, x: Symbol) -> Optional[tuple[Expr, Expr, Expr, Expr, Expr]]:
    """``nu, z``, the leading term of ``z`` and its ``c*x**e``; None when
    the leading term of ``z`` is not known (SymPy then returns the function)."""
    nu, z = _arg(f), _arg(f, 1)
    try:
        lead = z.as_leading_term(x)
    except NotImplementedError:
        return None
    c, ex = lead.as_coeff_exponent(x)
    return nu, z, lead, c, ex


def _generic(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.function import DefinedFunction, _generic_leading_term
    assert isinstance(f, DefinedFunction)
    return _generic_leading_term(f, x, logx, cdir)


def _large_positive(c: Expr, ex: Expr, cdir: Expr) -> bool:
    """SymPy's ``not (c*cdir**e).is_negative`` with ``cdir`` 0 taken as 1."""
    d = Integer(1) if cdir == 0 else cdir
    return (c * d**ex).is_negative is not True


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:besselj._eval_as_leading_term and besseli._eval_as_leading_term
def _bessel_ji(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr, modified: bool) -> Expr:
    from sympy_extras.core.power import sqrt
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.functions.elementary.trigonometric import cos
    from sympy_extras.functions.special.gamma_functions import gamma
    parts = _bessel_parts(f, x)
    if parts is None:
        return f
    nu, z, lead, c, ex = parts
    if ex.is_positive is True:
        if nu.is_integer is True and nu.is_negative is not False:
            # not SymPy's, which has the pole of gamma(nu + 1) there: 0 for nu = -2
            if nu.is_negative is not True:
                raise NotImplementedError(f'Cannot proceed without knowing the sign of {nu}.')
            sign = Integer(1) if modified else Integer(-1)**nu
            return sign * lead**(-nu) / (2**(-nu) * gamma(1 - nu))
        return lead**nu / (2**nu * gamma(nu + 1))
    if ex.is_negative is True:
        if _large_positive(c, ex, cdir):
            # Abramowitz and Stegun 1965, p. 364 (J) and p. 377 (I)
            if modified:
                return exp(z) / sqrt(2 * pi * z)
            return sqrt(2) * cos(z - pi * (2 * nu + 1) / 4) / sqrt(pi * z)
        return f
    return _generic(f, x, logx, cdir)


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:bessely._eval_as_leading_term
def _bessel_y(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.add import add
    from sympy_extras.core.power import sqrt
    from sympy_extras.functions.combinatorial.factorials import factorial
    from sympy_extras.functions.elementary.exponential import log
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    from sympy_extras.functions.special.bessel import besselj
    from sympy_extras.functions.special.gamma_functions import digamma, gamma
    parts = _bessel_parts(f, x)
    if parts is None:
        return f
    nu, z, lead, c, ex = parts
    if ex.is_positive is True:
        if nu.is_negative is True and nu.is_integer is False:
            # (not SymPy's, whose leading term is that of log(z/2)*besselj(nu, z): DLMF 10.2.3)
            order = -nu if cos(pi * nu).is_zero is True else nu
            factor = cos(pi * nu) if order == nu else Integer(-1)
            return (factor * (z / 2)**order / (sin(pi * nu) * gamma(order + 1))).as_leading_term(x, logx=logx)
        if nu.is_nonnegative is not True:
            raise NotImplementedError(f'Cannot proceed without knowing the sign of {nu}.')
        term_one = (2 / pi) * log(z / 2) * besselj(nu, z)
        term_two = -(z / 2)**(-nu) * factorial(nu - 1) / pi if nu.is_positive is True else Integer(0)
        term_three = -(z / 2)**nu / (pi * factorial(nu)) * (digamma(nu + 1) - EulerGamma)
        return add(term_one, term_two, term_three).as_leading_term(x, logx=logx)
    if ex.is_negative is True:
        if _large_positive(c, ex, cdir):
            # Abramowitz and Stegun 1965, p. 364
            return (sqrt(2) * (-sin(pi * nu / 2 - z + pi / 4) + 3 * cos(pi * nu / 2 - z + pi / 4) / (8 * z))
                    * sqrt(1 / z) / sqrt(pi))
        return f
    return _generic(f, x, logx, cdir)


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:besselk._eval_as_leading_term
def _bessel_k(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.power import sqrt
    from sympy_extras.functions.elementary.complexes import abs_
    from sympy_extras.functions.elementary.exponential import exp, log
    from sympy_extras.functions.special.gamma_functions import gamma
    parts = _bessel_parts(f, x)
    if parts is None:
        return f
    nu, z, lead, _, ex = parts
    if ex.is_positive is True:
        if nu.is_zero is True:
            # Abramowitz and Stegun (10th ed, 1972), 9.6.8
            term = -log(z) - EulerGamma + log(Integer(2))
        elif nu.is_nonzero is True:
            # Abramowitz and Stegun (10th ed, 1972), 9.6.9
            term = gamma(abs_(nu)) * (z / 2)**(-abs_(nu)) / 2
        else:
            raise NotImplementedError(f'Cannot proceed without knowing if {nu} is zero or not.')
        return term.as_leading_term(x, logx=logx)
    if ex.is_negative is True:
        # Abramowitz and Stegun (10th ed, 1972), 9.7.2
        return sqrt(pi) * exp(-lead) / sqrt(2 * lead)
    return _same(f, nu, lead)


# PORTED FROM SYMPY: sympy/functions/special/singularity_functions.py:SingularityFunction._eval_as_leading_term
def _singularity(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    z, a, n = _arg(f), _arg(f, 1), _arg(f, 2)
    if n.is_negative is True and n.is_integer is True:
        return Integer(0)
    if not singularity_positive(f, x, cdir):
        return Integer(0)
    return ((z - a)**n).as_leading_term(x, logx=logx, cdir=cdir)


def singularity_positive(f: Expr, x: Symbol, cdir: Expr) -> bool:
    """Whether the singularity function ``<z - a>**n`` is the power near
    ``x = 0``, and not 0. SymPy looks at the side for ``n = 0`` only, and
    there at ``cdir`` without the sign of ``z - a`` (the leading term of
    ``<x + l - l>**1`` is 0 for it), and takes 0 for a shift of unknown
    sign."""
    d = _arg(f) - _arg(f, 1)
    shift = _e(d.subs(x, Integer(0)))
    if shift.is_zero is True:
        return singularity_side_positive(d, x, cdir)
    if shift.is_positive is True:
        return True
    if shift.is_negative is True:
        return False
    raise NotImplementedError('the sign of %s is not known' % (shift,))


# own code: SymPy has no leading term of Heaviside (NotImplementedError)
def _heaviside(f: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.functions.elementary._series import approach_side
    from sympy_extras.functions.elementary.complexes import re
    arg = _arg(f)
    shift = _at_zero(arg, x, cdir)
    if shift.is_zero is True:
        side = approach_side(arg, x, cdir, re)
        if side is None:
            raise NotImplementedError('as_leading_term(%s, %s)' % (f, x))
        return _arg(f, 1) if side == 0 else Integer(1) if side == 1 else Integer(0)
    if shift.is_positive is True or shift.is_negative is True:
        return Integer(1) if shift.is_positive is True else Integer(0)
    raise NotImplementedError('as_leading_term(%s, %s)' % (f, x))


def singularity_side_positive(d: Expr, x: Symbol, cdir: Expr) -> bool:
    """Whether ``d``, which vanishes at ``x = 0``, is positive on the side
    of ``cdir`` (the right one unless ``cdir`` is ``-1``)."""
    try:
        coefficient, exponent = d.leadterm(x)
    except (ValueError, NotImplementedError):
        return cdir != -1
    if cdir == -1:
        coefficient = coefficient * Integer(-1)**exponent
    return coefficient.is_negative is not True


def _at_a_pole(e: Expr, x: Symbol, cdir: Expr) -> bool:
    """Whether ``e`` tends to ``0, -1, -2, ...`` at ``x = 0``, a pole of ``gamma``."""
    from sympy_extras.core.coreerrors import PoleError
    if not e.has(x):
        return False
    try:
        at = _limit_dir(e, x, _re_negative(cdir))
    except (NotImplementedError, PoleError, ValueError):
        return False
    return isinstance(at, Integer) and at.p <= 0


# own code: the beta function at a pole and at infinity (DLMF 5.12.1, 5.11.12)
def beta_leading_term(a: Expr, b: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """The leading term of ``beta(a, b)``: that of
    ``gamma(a)*gamma(b)/gamma(a + b)`` where an argument or their sum tends
    to a pole of ``gamma``, ``gamma(b)*a**(-b)`` where ``a`` goes to an
    infinity off the negative axis with ``b`` fixed; ``None`` otherwise."""
    from sympy_extras.functions._asymptotic_rules import ray
    from sympy_extras.functions.special.gamma_functions import gamma
    if any(_at_a_pole(e, x, cdir) for e in (a, b, a + b)):
        return (gamma(a) * gamma(b) / gamma(a + b)).as_leading_term(x, logx=logx, cdir=cdir)
    if x in b.free_symbols and x not in a.free_symbols:
        a, b = b, a
    if x in b.free_symbols or x not in a.free_symbols:
        return None
    from sympy_extras.core.coreerrors import PoleError
    try:
        point = _limit_dir(a, x, _re_negative(cdir))
    except (NotImplementedError, PoleError, ValueError):
        return None
    r = ray(point)
    if r is None or r.compare(Integer(1)) != -1:
        return None
    return gamma(b) * _lead(a**(-b), x, logx, cdir)


def rules() -> dict[str, Rule]:
    """The leading-term rules by class name."""
    return {
        'LambertW': _lambertw, 'Factorial': _factorial, 'Binomial': _binomial, 'Gamma': _gamma,
        'PolyGamma': _polygamma, 'DiGamma': _digamma, 'TriGamma': _trigamma, 'Zeta': _zeta,
        'Erf': _erf, 'Erfc': _erfc, 'Erfi': _erfi, 'EiNode': _ei, 'SiNode': _si, 'ShiNode': _shi,
        'CiNode': _even_integral, 'ChiNode': _even_integral,
        'FresnelS': lambda f, x, logx, cdir: _fresnel(f, x, logx, cdir, True),
        'FresnelC': lambda f, x, logx, cdir: _fresnel(f, x, logx, cdir, False),
        'Arg': _arg_rule, 'Abs': _abs, 'Frac': _frac,
        'Floor': lambda f, x, logx, cdir: _round(f, x, logx, cdir, False),
        'Ceiling': lambda f, x, logx, cdir: _round(f, x, logx, cdir, True),
        'BesselJ': lambda f, x, logx, cdir: _bessel_ji(f, x, logx, cdir, False),
        'BesselI': lambda f, x, logx, cdir: _bessel_ji(f, x, logx, cdir, True),
        'BesselY': _bessel_y, 'BesselK': _bessel_k, 'SingularityFunctionNode': _singularity,
        'Heaviside': _heaviside,
    }
