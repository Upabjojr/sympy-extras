"""The series of the trigonometric and hyperbolic functions.

The Taylor terms (``taylor_term``), the series (``_eval_nseries``) and the
leading terms (``_eval_as_leading_term``) of ``sin``, ``cos``, ``tan``,
``cot``, ``sec``, ``csc`` and of their hyperbolic counterparts, as the
methods of the classes call them. A leading term at an infinite argument
(``sin(1/x)``) is an ``AccumBounds``.
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py and
# sympy/functions/elementary/hyperbolic.py (the series methods) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; module functions shared by the classes; the previous
# terms of taylor_term are not used (SymPy's series pass only one).
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import Callable, Optional, Sequence

from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.coreerrors import PoleError
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import Application
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import ComplexInfinity, I, Infinity, Integer, NaN, NegativeInfinity, Rational, nan, pi, zoo
from sympy_extras.core.power import pow
from sympy_extras.core.symbol import Symbol

__all__ = ['sin_taylor_term', 'cos_taylor_term', 'tan_taylor_term', 'cot_taylor_term', 'sec_taylor_term',
           'csc_taylor_term', 'sinh_taylor_term', 'cosh_taylor_term', 'tanh_taylor_term', 'coth_taylor_term',
           'sech_taylor_term', 'csch_taylor_term', 'approach_side']


def _factorial(n: int) -> Expr:
    from sympy_extras.functions.combinatorial.factorials import factorial
    return factorial(Integer(n))


def _bernoulli(n: int) -> Expr:
    from sympy_extras.functions.combinatorial.numbers import bernoulli
    return bernoulli(Integer(n))


def _euler(n: int) -> Expr:
    from sympy_extras.functions.combinatorial.numbers import euler
    return euler(Integer(n))


def _div(a: Expr, b: Expr) -> Expr:
    return mul(a, pow(b, Integer(-1)))


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:sin.taylor_term
def sin_taylor_term(n: int, x: Expr) -> Expr:
    if n < 0 or n % 2 == 0:
        return Integer(0)
    return _div(mul(Integer((-1) ** (n // 2)), pow(x, Integer(n))), _factorial(n))


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:cos.taylor_term
def cos_taylor_term(n: int, x: Expr) -> Expr:
    if n < 0 or n % 2 == 1:
        return Integer(0)
    return _div(mul(Integer((-1) ** (n // 2)), pow(x, Integer(n))), _factorial(n))


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:tan.taylor_term
def tan_taylor_term(n: int, x: Expr) -> Expr:
    if n < 0 or n % 2 == 0:
        return Integer(0)
    a, b = (n - 1) // 2, 2 ** (n + 1)
    return mul(Integer((-1) ** a * b * (b - 1)), _div(_bernoulli(n + 1), _factorial(n + 1)), pow(x, Integer(n)))


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:cot.taylor_term
def cot_taylor_term(n: int, x: Expr) -> Expr:
    if n == 0:
        return pow(x, Integer(-1))
    if n < 0 or n % 2 == 0:
        return Integer(0)
    return mul(Integer((-1) ** ((n + 1) // 2) * 2 ** (n + 1)), _div(_bernoulli(n + 1), _factorial(n + 1)),
               pow(x, Integer(n)))


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:sec.taylor_term
def sec_taylor_term(n: int, x: Expr) -> Expr:
    if n < 0 or n % 2 == 1:
        return Integer(0)
    k = n // 2
    return mul(Integer((-1) ** k), _div(_euler(2 * k), _factorial(2 * k)), pow(x, Integer(2 * k)))


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:csc.taylor_term
def csc_taylor_term(n: int, x: Expr) -> Expr:
    if n == 0:
        return pow(x, Integer(-1))
    if n < 0 or n % 2 == 0:
        return Integer(0)
    k = n // 2 + 1
    return _div(mul(Integer((-1) ** (k - 1) * 2 * (2 ** (2 * k - 1) - 1)), _bernoulli(2 * k),
                    pow(x, Integer(2 * k - 1))), _factorial(2 * k))


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:sinh.taylor_term
def sinh_taylor_term(n: int, x: Expr) -> Expr:
    if n < 0 or n % 2 == 0:
        return Integer(0)
    return _div(pow(x, Integer(n)), _factorial(n))


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:cosh.taylor_term
def cosh_taylor_term(n: int, x: Expr) -> Expr:
    if n < 0 or n % 2 == 1:
        return Integer(0)
    return _div(pow(x, Integer(n)), _factorial(n))


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:tanh.taylor_term
def tanh_taylor_term(n: int, x: Expr) -> Expr:
    if n < 0 or n % 2 == 0:
        return Integer(0)
    a = 2 ** (n + 1)
    return mul(Integer(a * (a - 1)), _div(_bernoulli(n + 1), _factorial(n + 1)), pow(x, Integer(n)))


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:coth.taylor_term
def coth_taylor_term(n: int, x: Expr) -> Expr:
    if n == 0:
        return pow(x, Integer(-1))
    if n < 0 or n % 2 == 0:
        return Integer(0)
    return mul(Integer(2 ** (n + 1)), _div(_bernoulli(n + 1), _factorial(n + 1)), pow(x, Integer(n)))


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:sech.taylor_term
def sech_taylor_term(n: int, x: Expr) -> Expr:
    if n < 0 or n % 2 == 1:
        return Integer(0)
    return mul(_div(_euler(n), _factorial(n)), pow(x, Integer(n)))


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:csch.taylor_term
def csch_taylor_term(n: int, x: Expr) -> Expr:
    if n == 0:
        return pow(x, Integer(-1))
    if n < 0 or n % 2 == 0:
        return Integer(0)
    return mul(Integer(2 * (1 - 2 ** n)), _div(_bernoulli(n + 1), _factorial(n + 1)), pow(x, Integer(n)))


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:sin._eval_nseries (and cos)
def sincos_nseries(node: Application, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.functions.elementary.exponential import log
    arg = node.args[0]
    if logx is not None:
        arg = arg.subs(log(x), logx)
    if arg.subs(x, Integer(0)).has(nan, zoo):
        # not SymPy's: an argument written as 1/(x*(1 + x**(-2))) is nan at 0 and goes to 0 there
        # (cos(x/(x**2 + 1)) at oo was a PoleError, and the series went to aseries)
        if arg.limit(x, Integer(0), _limit_dir(cdir)).is_finite is not True:
            raise PoleError("Cannot expand %s around 0" % (node,))
    return Application._eval_nseries(node, x, n, logx, cdir)


def _limit_dir(cdir: Expr) -> str:
    from sympy_extras.functions.elementary.complexes import re
    return '-' if re(cdir).is_negative is True else '+'


def _accum_bounds(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    """The leading term at an infinite argument: the accumulation bounds of
    the function (``[-1, 1]`` for sin and cos, ``[-oo, oo]`` otherwise)."""
    from sympy_extras.core.accumbounds import AccumBounds
    from sympy_extras.core.numbers import oo
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    if isinstance(node, (Sin, Cos)):
        return AccumBounds(Integer(-1), Integer(1))
    return AccumBounds(-oo, oo)


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:{sin,cos,tan,cot,sec,csc}._eval_as_leading_term
def trig_leading_term(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr,
                      multiple: Callable[[Expr], Expr],
                      at_multiple: Callable[[Expr, Expr], Expr],
                      shift: Callable[[Expr], Expr]) -> Expr:
    """The leading term of a trigonometric function: ``multiple(x0)`` is
    the multiple of the period at the value ``x0`` of the argument (an
    integer there), ``at_multiple(n, lt)`` the leading term from the one
    ``lt`` of ``arg - shift(n)``."""
    arg = node.args[0]
    from sympy_extras.core.accumbounds import AccumBounds
    x0 = _value_at_zero(arg, x, cdir)
    if isinstance(x0, (ComplexInfinity, NaN)) or x0.has(AccumBounds):
        # not SymPy's for the bounds: atan(1/x) is AccumBounds(-pi/2, pi/2) at x = 0 by substitution, and
        # tends to pi/2 from the right; the limit of cos(atan(x)/2) at oo was AccumBounds(sqrt(2)/2, 1)
        # (SymPy 1.14 answers the same) and is sqrt(2)/2
        x0 = arg.limit(x, Integer(0), dir=_limit_dir(cdir))
    k = multiple(x0)
    if k.is_integer is True:
        lt = add(arg, mul(Integer(-1), shift(k))).as_leading_term(x, cdir=cdir)
        return at_multiple(k, lt)
    if isinstance(x0, (Infinity, NegativeInfinity)):
        from sympy_extras.core.limits import leaves_the_real_axis, wave_bound
        if leaves_the_real_axis(arg, x, Integer(0), _limit_dir(cdir)):
            # not SymPy's: the limit of log(x) at 0 from the left is -oo, its imaginary part pi lost, and
            # cos(log(x)) takes the values cos(log(-x) + I*pi), not those of AccumBounds(-1, 1)
            bound = wave_bound(node, x, Integer(0), _limit_dir(cdir))
            if bound is None:
                raise PoleError("Cannot expand %s around 0" % (node,))
            return AccumBounds(-bound, bound)
        return _accum_bounds(node, x, logx, cdir)
    return node._rebuilt([x0]) if x0.is_finite is True else node


def _half_pi() -> Expr:
    return mul(pi, pow(Integer(2), Integer(-1)))


def sin_leading_term(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    return trig_leading_term(node, x, logx, cdir, lambda x0: _div(x0, pi),
                             lambda k, lt: mul(pow(Integer(-1), k), lt), lambda k: mul(k, pi))


def cos_leading_term(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    return trig_leading_term(node, x, logx, cdir, lambda x0: _div(add(x0, _half_pi()), pi),
                             lambda k, lt: mul(pow(Integer(-1), k), lt),
                             lambda k: add(mul(k, pi), mul(Integer(-1), _half_pi())))


def tan_leading_term(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    return trig_leading_term(node, x, logx, cdir, lambda x0: _div(mul(Integer(2), x0), pi),
                             lambda k, lt: lt if k.is_even is True else mul(Integer(-1), pow(lt, Integer(-1))),
                             lambda k: mul(k, _half_pi()))


def cot_leading_term(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    return trig_leading_term(node, x, logx, cdir, lambda x0: _div(mul(Integer(2), x0), pi),
                             lambda k, lt: pow(lt, Integer(-1)) if k.is_even is True else mul(Integer(-1), lt),
                             lambda k: mul(k, _half_pi()))


def sec_leading_term(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    return trig_leading_term(node, x, logx, cdir, lambda x0: _div(add(x0, _half_pi()), pi),
                             lambda k, lt: _div(pow(Integer(-1), k), lt),
                             lambda k: add(mul(k, pi), mul(Integer(-1), _half_pi())))


def csc_leading_term(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    return trig_leading_term(node, x, logx, cdir, lambda x0: _div(x0, pi),
                             lambda k, lt: _div(pow(Integer(-1), k), lt), lambda k: mul(k, pi))


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:tan._eval_nseries
def tan_nseries(node: Application, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.functions.elementary.trigonometric import Cos
    i = _div(mul(node.args[0].limit(x, Integer(0)), Integer(2)), pi)
    if not (i.is_Number and i == 0) and isinstance(i, Integer):
        return node.rewrite(Cos)._eval_nseries(x, n, logx, Integer(0))
    return Application._eval_nseries(node, x, n, logx, Integer(0))


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:cot._eval_nseries
def cot_nseries(node: Application, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.functions.elementary.trigonometric import Cos, Tan
    i = _div(node.args[0].limit(x, Integer(0)), pi)
    if not (i.is_Number and i == 0) and isinstance(i, Integer):
        return node.rewrite(Cos)._eval_nseries(x, n, logx, Integer(0))
    return node.rewrite(Tan)._eval_nseries(x, n, logx, Integer(0))


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:ReciprocalTrigonometricFunction._eval_nseries
def reciprocal_nseries(reciprocal: Expr, x: Symbol, n: int, logx: Optional[Expr]) -> Expr:
    return pow(reciprocal, Integer(-1))._eval_nseries(x, n, logx, Integer(0))


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:ReciprocalHyperbolicFunction._eval_as_leading_term
def reciprocal_leading_term(reciprocal: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    return pow(reciprocal, Integer(-1))._eval_as_leading_term(x, logx, cdir)


def _hyperbolic_arg0(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr) -> tuple[Expr, Expr]:
    arg = node.args[0].as_leading_term(x, logx=logx, cdir=cdir)
    arg0 = arg.subs(x, Integer(0))
    if isinstance(arg0, NaN):
        arg0 = arg.limit(x, Integer(0), dir='-' if cdir.is_negative is True else '+')
    return arg, arg0


def _quarter_periods(node: Application, arg0: Expr, x: Symbol, logx: Optional[Expr],
                     cdir: Expr) -> Optional[tuple[Expr, Expr]]:
    """``(k, w)`` for an argument with the value ``arg0 = k*I*pi/2`` at 0,
    ``k`` an integer known to be even or odd, and the leading term ``w`` of
    the argument less that value; ``None`` for the others. There a
    hyperbolic function vanishes, has a pole or is 1 up to the sign."""
    from sympy_extras.core.numbers import I
    k = _div(arg0, mul(I, _half_pi())).cancel()
    if k.is_integer is not True or k.is_even is None:
        return None
    rest = add(node.args[0], mul(Integer(-1), arg0))
    if rest.is_zero is True:
        return None
    return k, rest.as_leading_term(x, logx=logx, cdir=cdir)


def _fourth_root(k: Expr) -> Expr:
    """``I**k`` with the sign of an even or odd ``k`` taken out."""
    from sympy_extras.core.numbers import I
    if k.is_even is True:
        return pow(Integer(-1), _div(k, Integer(2)))
    return mul(I, pow(Integer(-1), _div(add(k, Integer(-1)), Integer(2))))


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:sinh._eval_as_leading_term
def sinh_leading_term(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    arg, arg0 = _hyperbolic_arg0(node, x, logx, cdir)
    if arg0.is_zero is True:
        return arg
    if arg0.is_finite is True:
        # (not SymPy's: sinh(log(x - 1)) was sinh(I*pi) = 0 where it is x + ...)
        found = _quarter_periods(node, arg0, x, logx, cdir)
        if found is not None and found[0].is_even is True:
            return mul(_fourth_root(found[0]), found[1])
        return node._rebuilt([arg0])
    return node


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:cosh._eval_as_leading_term
def cosh_leading_term(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    _, arg0 = _hyperbolic_arg0(node, x, logx, cdir)
    if arg0.is_zero is True:
        return Integer(1)
    if arg0.is_finite is True:
        found = _quarter_periods(node, arg0, x, logx, cdir)
        if found is not None and found[0].is_odd is True:
            return mul(_fourth_root(found[0]), found[1])
        return node._rebuilt([arg0])
    return node


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:tanh._eval_as_leading_term (and coth)
def tanh_coth_leading_term(node: Application, x: Symbol, inverted: bool, cdir: Expr) -> Expr:
    from sympy_extras.core.order import Order, order
    # (from the side cdir: tanh(acot(x)) at 0 from the left was tanh(pi/2))
    arg = node.args[0].as_leading_term(x, cdir=cdir)
    o = order(Integer(1), x)
    if x in arg.free_symbols and isinstance(o, Order) and o.contains(arg):
        return pow(arg, Integer(-1)) if inverted else arg
    if x not in arg.free_symbols:
        # tanh(k*I*pi/2 + w) is w + ... for an even k and 1/w + ... for an odd one
        found = _quarter_periods(node, arg, x, None, cdir)
        if found is not None:
            return found[1] if (found[0].is_even is True) != inverted else pow(found[1], Integer(-1))
    return node._rebuilt([arg])


def hyperbolic_nseries(node: Application, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    """The series of ``tanh``, ``coth``, ``sech``, ``csch``: at a pole
    ``k*I*pi/2`` other than 0 (the Taylor terms have the one at 0) by the
    trigonometric function of ``I*arg``, as SymPy does for ``tan``; it
    raises ``PoleError`` for the hyperbolic ones."""
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.hyperbolic import Coth, Csch, Sech, Tanh, cosh, sinh
    arg = node.args[0]
    arg0 = arg.subs(x, Integer(0))
    if arg0.is_finite is True and arg0.is_zero is not True:
        k = _div(arg0, mul(I, _half_pi())).cancel()
        if k.is_even is True and isinstance(node, (Coth, Csch)) or k.is_odd is True and isinstance(node, (Tanh, Sech)):
            rest = add(arg, mul(Integer(-1), arg0)).expand()
            # f(k*I*pi/2 + w) by the function of w, with the pole at w = 0
            if isinstance(node, (Tanh, Coth)):
                moved: Expr = _div(cosh(rest), sinh(rest))
            else:
                moved = _div(pow(_fourth_root(k), Integer(-1)), sinh(rest))
            return moved._eval_nseries(x, n, logx, cdir)
    return Application._eval_nseries(node, x, n, logx, cdir)


# ---------------------------------------------------------------------
# the inverse trigonometric functions

def _sqrt(e: Expr) -> Expr:
    from sympy_extras.core.numbers import Rational
    return pow(e, Rational(1, 2))


def _rewrite_log(node: Expr) -> Expr:
    from sympy_extras.functions.elementary.exponential import Log
    return node.rewrite(Log)


def approach_side(arg: Expr, x: Symbol, cdir: Expr, part: Callable[[Expr], Expr]) -> Optional[int]:
    """The sign (``1``, ``0`` or ``-1``) of the part ``part`` (``im`` or
    ``re``) of ``arg`` near ``x = 0`` from the direction ``cdir``, for an
    ``arg`` whose value at 0 has none; ``None`` when it is not known.

    SymPy takes the sign from the direction ``arg.dir(x, cdir)`` alone,
    which is real for an argument tangent to the cut: ``acosh(1/2 + x -
    I*x**2)`` runs below the cut and was expanded from above."""
    first = part(_ndir(arg, x, cdir))
    if first.is_positive is True:
        return 1
    if first.is_negative is True:
        return -1
    if first.is_zero is not True:
        return None
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.functions.elementary.complexes import Im, Re
    t = Dummy('t', positive=True)
    step = Integer(1) if _is_number(cdir, 0) else cdir
    e = part(arg.subs(x, mul(step, t)).expand()).expand()
    if e.is_zero is True:
        return 0
    if e.has(Re, Im):
        return None
    try:
        c, _ = e.as_leading_term(t).as_coeff_exponent(t)
    except (NotImplementedError, PoleError, ValueError):
        return None
    if c.has(t):
        return None
    return 1 if c.is_positive is True else -1 if c.is_negative is True else None


def _upper_half(arg: Expr, x: Symbol, cdir: Expr) -> Optional[int]:
    """``1`` for a vanishing ``arg`` which comes from the upper half plane
    or along the positive axis, ``-1`` from the lower one or along the
    negative axis: the two sides of a cut along the real axis through 0,
    with the values on it (``asec(z) = asech(z)*I`` on the first)."""
    from sympy_extras.functions.elementary.complexes import im, re
    side = approach_side(arg, x, cdir, im)
    return approach_side(arg, x, cdir, re) if side == 0 else side


def _right_half(arg: Expr, x: Symbol, cdir: Expr) -> Optional[int]:
    """``1`` for a vanishing ``arg`` which comes from the right half plane
    or along the negative imaginary axis, ``-1`` for the others: the two
    sides of a cut along the imaginary axis through 0, with the values on
    it (``acsch(z) = log(2/z) + ...`` on the first)."""
    from sympy_extras.functions.elementary.complexes import im, re
    side = approach_side(arg, x, cdir, re)
    if side != 0:
        return side
    along = approach_side(arg, x, cdir, im)
    return None if along is None else -along


def _by_asin(arg: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    """The series of ``-I*asin(arg)``."""
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.trigonometric import Asin
    return (-I * asin_acos_nseries(Asin(arg), x, n, logx, cdir, False)).expand()


def _asech_node(arg: Expr) -> Application:
    from sympy_extras.functions.elementary.hyperbolic import Asech
    return Asech(arg)


def _acsch_node(arg: Expr) -> Application:
    from sympy_extras.functions.elementary.hyperbolic import Acsch
    return Acsch(arg)


def _asec_by_asech(side: int, value: Expr) -> Expr:
    """``asec(z) = acos(1/z)`` near 0 from the expansion ``value`` of
    ``asech(z) = acosh(1/z)``: ``I*asech(z)`` in the upper half plane and
    on the positive axis, ``-I*asech(z)`` on the other ``side`` (SymPy has
    the first everywhere)."""
    from sympy_extras.core.numbers import I
    return (Integer(side) * I * value).expand()


def _expanded_series(node: Application, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """The series of the expanded ``node`` when it is another node. The
    generic expansion goes on with it by itself and finds the values on the
    side ``cdir`` of the cut; the callers corrected them once more (SymPy:
    ``atanh(2*(1 + I*x)**2)`` had ``5*I*pi/2`` for ``I*pi/2``)."""
    expanded = node.expand()
    if expanded == node:
        return None
    return expanded.nseries(x, n=n, logx=logx, cdir=cdir)


def _root_sign(u: Expr, f: Expr, x: Symbol, cdir: Expr) -> int:
    """``sqrt(u)/sqrt(f)`` (``1`` or ``-1``) near ``x = 0`` for the leading
    term ``f`` of ``u``: ``sqrt(-x**2 - I*x**3)`` is ``-I*x + ...`` where
    ``sqrt(-x**2)`` is ``I*x``, the root has its cut there."""
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.functions.elementary.complexes import im
    t = Dummy('t', positive=True)
    step = Integer(1) if _is_number(cdir, 0) else cdir
    if f.subs(x, mul(step, t)).is_negative is not True:
        return 1
    return -1 if approach_side(u, x, cdir, im) == -1 else 1


def _ndir(arg: Expr, x: Symbol, cdir: Expr) -> Expr:
    return arg.dir(x, Integer(1) if cdir.is_Number and cdir == 0 else cdir)


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:asin.taylor_term (and acos)
def asin_taylor_term(n: int, x: Expr) -> Expr:
    if n < 0 or n % 2 == 0:
        return Integer(0)
    from sympy_extras.core.numbers import Rational
    from sympy_extras.functions.combinatorial.factorials import rf
    k = (n - 1) // 2
    return _div(mul(rf(Rational(1, 2), Integer(k)), pow(x, Integer(n))), mul(_factorial(k), Integer(n)))


def acos_taylor_term(n: int, x: Expr) -> Expr:
    if n == 0:
        return _half_pi()
    if n < 0 or n % 2 == 0:
        return Integer(0)
    return mul(Integer(-1), asin_taylor_term(n, x))


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:atan.taylor_term
def atan_taylor_term(n: int, x: Expr) -> Expr:
    if n < 0 or n % 2 == 0:
        return Integer(0)
    return _div(mul(Integer((-1) ** ((n - 1) // 2)), pow(x, Integer(n))), Integer(n))


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:acot.taylor_term
def acot_taylor_term(n: int, x: Expr) -> Expr:
    if n == 0:
        return _half_pi()
    if n < 0 or n % 2 == 0:
        return Integer(0)
    return _div(mul(Integer((-1) ** ((n + 1) // 2)), pow(x, Integer(n))), Integer(n))


def _value_at_zero(arg: Expr, x: Symbol, cdir: Expr) -> Expr:
    """The value of ``arg`` at ``x = 0``; where the substitution gives
    ``nan`` (``sin(x)/x``) and the leading term is a constant, that
    constant. SymPy goes on with ``f(constant)`` there, which is not the
    leading term at a branch point: ``acos(sin(x)/x)`` is
    ``sqrt(3)*sqrt(x**2)/3``, not ``acos(1) = 0``. Where ``arg`` may jump
    at ``x = 0`` (see :func:`one_sided_value`), the constant leading term
    from the side ``cdir``."""
    x0 = arg.subs(x, Integer(0)).cancel()
    if isinstance(x0, NaN):
        leading = arg.as_leading_term(x)
        if not leading.has(x) and leading.is_finite is True:
            return leading
        return x0
    return one_sided_value(arg, x, x0, cdir)


def _may_jump(arg: Expr, x: Symbol) -> bool:
    """Whether ``arg`` has a function of ``x`` which may jump where its
    argument is a real number (``floor``, ``ceiling``, ``frac``, ``sign``,
    ``Heaviside``, ``acot`` at 0; ``atan`` at an infinity is
    ``AccumBounds(-pi/2, pi/2)`` by substitution)."""
    from sympy_extras.core.basic import preorder_traversal
    from sympy_extras.functions.elementary.complexes import Sign
    from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac
    from sympy_extras.functions.elementary.trigonometric import Acot
    from sympy_extras.functions.special.delta_functions import Heaviside
    return any(isinstance(node, (Floor, Ceiling, Frac, Sign, Heaviside, Acot)) and node.has(x)
               for node in preorder_traversal(arg))


#: the sides of the arguments of integer parts being found inside one another (Gruntz's sign may expand
#: floor again)
_SIDE_DEPTH: list[int] = [0]


def below_one(d: Expr, t: Symbol, s: Symbol) -> Expr:
    """``d`` at ``t = s/(1 + s)``, which is in ``(0, 1)`` for ``s > 0``,
    with the arguments of its functions in lowest terms (``sqrt(1 - t)``
    becomes ``sqrt(1/(s + 1))``, which is known positive)."""
    from sympy_extras.core.traversal import bottom_up
    moved = as_expr(d.subs(t, mul(s, pow(add(s, Integer(1)), Integer(-1)))))
    return as_expr(bottom_up(moved, lambda e: e.normal() if isinstance(e, Expr) else e))


def _steps_fixed(d: Expr, t: Symbol) -> Expr:
    """``d`` with its ``floor`` and ``ceiling`` of an argument with a finite
    limit at ``t = 0+`` replaced by their values next to 0 (constant
    there), ``frac(a)`` by ``a - floor(a)``: their derivatives are not
    known, and ``sign(floor(x))`` at 1/2 was 1."""
    from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac, floor
    rules: dict[Basic, Basic] = {}
    for node in d.atoms(Floor, Ceiling, Frac):
        if not isinstance(node, (Floor, Ceiling, Frac)) or not node.has(t):
            continue
        a = as_expr(node.args[0])
        rounded = floor(a) if isinstance(node, Frac) else node
        try:
            value = rounded.as_leading_term(t, cdir=Integer(1))
        except (NotImplementedError, PoleError, ValueError, TypeError):
            continue
        if value.has(t) or value.is_finite is not True:
            continue
        rules[node] = add(a, mul(Integer(-1), value)) if isinstance(node, Frac) else value
    return as_expr(d.xreplace(rules)) if rules else d


def moving_side(d: Expr, t: Symbol) -> Optional[int]:
    """The sign (``1``, ``0`` or ``-1``) of the real ``d`` for ``t > 0``
    next to 0, ``0`` when ``d`` is 0 there; ``None`` when it is not known.

    The assumptions first (also at ``t = s/(1 + s)``, ``s > 0``, which is
    below 1: ``cos(atan2(0, t - 1)/2)``, the real part of ``sqrt(t - 1)``,
    is 0 there), then the first derivative which does not vanish at 0
    (among two), then Gruntz's sign at ``t = 1/u``, ``u -> oo``, then the
    derivatives again (at most five). Not
    SymPy's ``dir``, which takes the derivatives alone: their loop has no
    end for an argument flat at the point (``exp(-1/t)``, every derivative
    0: the limit of ``floor(exp(-x))`` at ``oo`` did not return), and a
    derivative which tends to an infinity (``floor(x**x)`` at 0) or the 0
    of a constant argument (``floor(cos(x)**2 + sin(x)**2)``) raised
    NotImplementedError (sympy/sympy#32055 LG21, LF17)."""
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.functions.elementary.complexes import Abs, Arg, Atan2, Im, Re, Sign
    from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac
    if not d.has(t):
        return 0 if d.is_zero is True else None
    d = _steps_fixed(d, t)
    if not d.has(t):
        return 0 if d.is_zero is True else 1 if d.is_extended_positive is True \
            else -1 if d.is_extended_negative is True else None
    s = Dummy('s', positive=True)
    for e in (d, below_one(d, t, s)):
        if e.is_zero is True:
            return 0
        if e.is_extended_positive is True:
            return 1
        if e.is_extended_negative is True:
            return -1
    quick = _derivative_side(d, t, 2)
    if quick is not None:
        return quick
    if _SIDE_DEPTH[0] < 2 and not d.has(Abs, Arg, Atan2, Im, Re, Sign, Ceiling, Floor, Frac):
        from sympy_extras.core.gruntz import sign as gruntz_sign
        from sympy_extras.core.rewriting import rewrite_tractable
        u = Dummy('u', positive=True)
        _SIDE_DEPTH[0] += 1
        try:
            far = rewrite_tractable(as_expr(d.subs(t, pow(u, Integer(-1)))), u)
            found: Optional[Expr] = gruntz_sign(far, u) if isinstance(far, Expr) else None
        except (NotImplementedError, PoleError, ValueError, TypeError, ZeroDivisionError):
            found = None
        finally:
            _SIDE_DEPTH[0] -= 1
        if found is not None and found.is_Number and found in (Integer(1), Integer(-1)):
            return 1 if found == 1 else -1
    return _derivative_side(d, t, 5)


def _derivative_side(d: Expr, t: Symbol, most: int) -> Optional[int]:
    """The sign of ``d`` next to ``t = 0+`` from its first derivative which
    does not vanish there (``0`` when one is identically 0: ``d`` is
    constant); ``None`` when the first ``most`` give none."""
    try:
        direction = d.dir(t, Integer(1), most)
    except (NotImplementedError, PoleError, ValueError, TypeError):
        return None
    if direction.is_Number and direction == 0:
        return 0
    if direction.is_extended_positive is True:
        return 1
    if direction.is_extended_negative is True:
        return -1
    return None


def rounded_one_sided(f_value: Expr, arg: Expr, arg0: Expr, x: Symbol, cdir: Expr, up: bool) -> Optional[Expr]:
    """The limit of ``floor(arg)`` (``ceiling`` with ``up``) at ``x = 0``
    from the side ``cdir`` (real), ``arg`` tending to the finite ``arg0``:
    each of the real and the imaginary parts of ``arg`` which comes from
    below and may be an integer has ``ceiling(p0) - 1`` (``floor`` of the
    part from above, or constant, ``floor(p0)``; for ``ceiling``,
    ``floor(p0) + 1`` from above and ``ceiling(p0)`` otherwise), where
    ``floor(a + b*I) = floor(a) + floor(b)*I``. ``f_value`` is the function
    at ``arg0``, which is the limit when no part needs another value;
    ``None`` when a side is not known.

    Not SymPy's, which compares ``arg0`` with its floor (an integer only
    when it is a number) and takes ``arg.dir`` as a real sign: ``floor(x)``
    at a symbolic ``a`` was ``a`` and at a real ``r`` from the left
    ``floor(r)`` (``ceiling(r) - 1``), ``floor(log(x))`` at -1 was ``3*I``
    (``-1 + 3*I``) (sympy/sympy#32055 LF7, LF15)."""
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.functions.elementary.complexes import im, re
    from sympy_extras.functions.elementary.integers import ceiling, floor
    t = Dummy('t', positive=True)
    step = Integer(1) if _is_number(cdir, 0) else cdir
    if step.is_extended_real is not True:
        return None
    d = as_expr(add(arg, mul(Integer(-1), arg0)).subs(x, mul(step, t)))
    if d.is_extended_real is True:
        parts: list[tuple[Expr, Expr, Expr]] = [(d, arg0, Integer(1))]
    else:
        # (in t = s/(1 + s) < 1 the parts of log(t - 1) are log(1 - t) and pi, not log(Abs(t - 1)) and arg(t - 1))
        s = Dummy('s', positive=True)
        d = below_one(d, t, s)
        t = s
        if d.is_extended_real is True:
            parts = [(d, arg0, Integer(1))]
        else:
            real, imaginary = d.as_real_imag()
            parts = [(real, re(arg0), Integer(1)), (imaginary, im(arg0), I)]
    pieces: list[Expr] = []
    changed = False
    for moving, p0, unit in parts:
        if p0.is_integer is False:
            side: Optional[int] = 0
        else:
            side = moving_side(moving, t)
        if side is None:
            return None
        if up:
            value = add(floor(p0), Integer(1)) if side == 1 else ceiling(p0)
            changed = changed or side == 1
        else:
            value = add(ceiling(p0), Integer(-1)) if side == -1 else floor(p0)
            changed = changed or side == -1
        pieces.append(mul(unit, value))
    return add(*pieces) if changed else f_value


def one_sided_value(arg: Expr, x: Symbol, x0: Expr, cdir: Expr) -> Expr:
    """The value ``x0`` of ``arg`` at ``x = 0`` found by substitution,
    replaced by the constant leading term of ``arg`` from the side
    ``cdir`` when ``arg`` has a function which may jump there (the
    substitution gives the value at the point, not the one-sided limit:
    ``acot(x)`` is ``pi/2`` at 0 and tends to ``-pi/2`` from the left,
    ``floor(x)`` is 0 and tends to ``-1``; ``sin(acot(x))`` at 0 from the
    left was 1, SymPy has the same for ``exp`` and ``gamma``)."""
    from sympy_extras.core.accumbounds import AccumBounds
    if not (x0.has(AccumBounds) or _may_jump(arg, x)):
        return x0
    try:
        leading = arg.as_leading_term(x, cdir=cdir)
    except (NotImplementedError, PoleError, ValueError):
        return x0
    if not leading.has(x) and leading.is_finite is True:
        return leading
    c, e = leading.as_coeff_exponent(x)
    if not c.has(x) and e.is_positive is True:
        # (a vanishing argument: atan(cos(atan(x))) at oo was AccumBounds(0, pi/4), the bounds of cos at
        # AccumBounds(-pi/2, pi/2))
        return Integer(0)
    return x0


def _signed_root(u: Expr, x: Symbol, cdir: Expr) -> Expr:
    """The leading term of ``sqrt(u)`` from the direction ``cdir``."""
    f = u.as_leading_term(x)
    return mul(Integer(_root_sign(u, f, x, cdir)), _sqrt(f))


def _is_number(e: Expr, value: int) -> bool:
    return e.is_Number and e == value


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:asin._eval_as_leading_term (and acos)
def asin_acos_leading_term(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr, is_acos: bool) -> Expr:
    from sympy_extras.functions.elementary.complexes import im
    arg = node.args[0]
    x0 = _value_at_zero(arg, x, cdir)
    if isinstance(x0, NaN):
        return node._rebuilt([arg.as_leading_term(x)])
    if not is_acos and x0.is_zero is True:
        return arg.as_leading_term(x)
    # the branch points
    if is_acos and _is_number(x0, 1):
        return mul(_sqrt(Integer(2)), _signed_root(add(Integer(1), mul(Integer(-1), arg)), x, cdir))
    branch_points = (Integer(-1), zoo) if is_acos else (Integer(-1), Integer(1), zoo)
    if x0 in branch_points:
        lt = _rewrite_log(node)._eval_as_leading_term(x, logx, cdir)
        return lt if is_acos else lt.expand()
    # the points on the branch cuts (-oo, -1) U (1, oo)
    if add(Integer(1), mul(Integer(-1), pow(x0, Integer(2)))).is_negative is True:
        side = approach_side(arg, x, cdir, im)
        fx0 = node._rebuilt([x0])
        if side == -1:
            if x0.is_negative is True:
                return add(mul(Integer(2), pi), mul(Integer(-1), fx0)) if is_acos \
                    else add(mul(Integer(-1), pi), mul(Integer(-1), fx0))
        elif side == 1:
            if x0.is_positive is True:
                return mul(Integer(-1), fx0) if is_acos else add(pi, mul(Integer(-1), fx0))
        else:
            return _rewrite_log(node)._eval_as_leading_term(x, logx, cdir).expand()
    return node._rebuilt([x0])


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:asin._eval_nseries (and acos)
def asin_acos_nseries(node: Application, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr, is_acos: bool) -> Expr:
    from sympy_extras.core.order import order
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.functions.elementary.complexes import im
    arg0 = node.args[0].subs(x, Integer(0))
    if _tends_to_infinity(node.args[0], x, arg0):
        return _at_infinity_by_log(node, x, n, logx, cdir)
    for point in (1, -1):
        if not _is_number(arg0, point):
            continue
        # the branch points
        t = Dummy('t', positive=True)
        at = add(Integer(point), mul(Integer(-point), pow(t, Integer(2))))
        arg1 = add(Integer(1), mul(Integer(-point), node.args[0]))
        f = arg1.as_leading_term(x)
        # t = sqrt(arg1) is of order x**(m/2): the series in t to t**(2*n/m) (not SymPy's, which goes to
        # t**(2*n), enough for m >= 1 only: asin(1 - x**(1/3)).series(x, 0, 3) stopped at x**(5/6))
        m = f.as_coeff_exponent(x)[1]
        terms = 2 * n
        if isinstance(m, Rational) and 0 < m < 1:
            from sympy_extras.functions.elementary.integers import ceiling
            more = ceiling(Integer(2 * n) / m)
            if isinstance(more, Integer):
                terms = more.p
        ser = _rewrite_log(node._rebuilt([at])).nseries(t, 0, terms)
        g = _div(add(arg1, mul(Integer(-1), f)), f)
        if not g.is_meromorphic(x, 0):
            # cannot be expanded
            if n == 0:
                return order(Integer(1))
            if is_acos:
                value: Expr = Integer(0) if point == 1 else pi
            else:
                value = mul(Integer(point), _half_pi())
            return add(value, order(_sqrt(x)))
        res1 = _sqrt(add(Integer(1), g))._eval_nseries(x, n, logx, Integer(0))
        res = mul(res1.removeO(), Integer(_root_sign(arg1, f, x, cdir)), _sqrt(f)).expand()
        return add(ser.removeO().subs(t, res).expand().powsimp(), order(pow(x, Integer(n)), x))
    again = _expanded_series(node, x, n, logx, cdir)
    if again is not None:
        return again
    res = Application._eval_nseries(node, x, n, logx, Integer(0))
    if isinstance(arg0, ComplexInfinity):
        return res
    # the points on the branch cuts (-oo, -1) U (1, oo)
    if add(Integer(1), mul(Integer(-1), pow(arg0, Integer(2)))).is_negative is True:
        side = approach_side(node.args[0], x, cdir, im)
        if side == -1:
            if arg0.is_negative is True:
                return add(mul(Integer(2), pi), mul(Integer(-1), res)) if is_acos \
                    else add(mul(Integer(-1), pi), mul(Integer(-1), res))
        elif side == 1:
            if arg0.is_positive is True:
                return mul(Integer(-1), res) if is_acos else add(pi, mul(Integer(-1), res))
        else:
            return _rewrite_log(node)._eval_nseries(x, n, logx, cdir)
    return res


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:atan._eval_as_leading_term
def atan_leading_term(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.complexes import im, re
    arg = node.args[0]
    x0 = _value_at_zero(arg, x, cdir)
    if isinstance(x0, NaN):
        return node._rebuilt([arg.as_leading_term(x)])
    if x0.is_zero is True:
        return arg.as_leading_term(x)
    # the branch points; an argument which is infinite with a factor
    # whose sign is not known (zoo/a for 1/(a*x), a real: atan(zoo/a) was
    # the limit of atan(1/(a*x)) at 0, and is SymPy's) goes the way of zoo
    if x0 in (mul(Integer(-1), I), I, zoo) or x0.has(zoo):
        return _rewrite_log(node)._eval_as_leading_term(x, logx, cdir).expand()
    # the points on the branch cuts (-I*oo, -I) U (I, I*oo)
    if add(Integer(1), pow(x0, Integer(2))).is_negative is True:
        side = approach_side(arg, x, cdir, re)
        fx0 = node._rebuilt([x0])
        if side == -1:
            if im(x0).is_positive is True:
                return add(fx0, mul(Integer(-1), pi))
        elif side == 1:
            if im(x0).is_negative is True:
                return add(fx0, pi)
        else:
            return _rewrite_log(node)._eval_as_leading_term(x, logx, cdir).expand()
    return node._rebuilt([x0])


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:atan._eval_nseries
def atan_nseries(node: Application, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.numbers import I
    from sympy_extras.core.series import _less
    from sympy_extras.functions.elementary.complexes import im, re
    arg0 = node.args[0].subs(x, Integer(0))
    # the branch points
    if arg0 in (I, mul(Integer(-1), I)):
        return _rewrite_log(node)._eval_nseries(x, n, logx, cdir)
    again = _expanded_series(node, x, n, logx, cdir)
    if again is not None:
        return again
    res = Application._eval_nseries(node, x, n, logx, Integer(0))
    if isinstance(arg0, ComplexInfinity):
        if _less(Integer(0), re(_ndir(node.args[0], x, cdir))):
            return add(res, mul(Integer(-1), pi))
        return res
    if isinstance(arg0, NaN) and isinstance(node.args[0].limit(x, Integer(0)), NegativeInfinity):
        # an argument of several poles (1/x - 1/x**2, nan at 0) going to -oo: the asymptotic series is
        # pi/2 - atan(1/arg) whatever the sign, and atan(1/x - 1/x**2) came out as pi/2 + x**2 + ... for
        # -pi/2 + x**2 + ... (sympy/sympy#32055 LS11)
        return add(res, mul(Integer(-1), pi))
    # the points on the branch cuts (-I*oo, -I) U (I, I*oo)
    if add(Integer(1), pow(arg0, Integer(2))).is_negative is True:
        side = approach_side(node.args[0], x, cdir, re)
        if side == -1:
            if im(arg0).is_positive is True:
                return add(res, mul(Integer(-1), pi))
        elif side == 1:
            if im(arg0).is_negative is True:
                return add(res, pi)
        else:
            return _rewrite_log(node)._eval_nseries(x, n, logx, cdir)
    return res


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:acot._eval_as_leading_term
def acot_leading_term(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.complexes import im, re
    arg = node.args[0]
    x0 = _value_at_zero(arg, x, cdir)
    if isinstance(x0, NaN):
        return node._rebuilt([arg.as_leading_term(x)])
    if x0.has(zoo):
        # an infinite argument, with a factor whose sign is not known too (zoo/a for 1/(a*x) at 0: acot(zoo/a)
        # was the limit of acot(1/(a*x)), and is 0 for every a != 0)
        return pow(arg, Integer(-1)).as_leading_term(x)
    # the branch points
    if x0 in (mul(Integer(-1), I), I, Integer(0)):
        return _rewrite_log(node)._eval_as_leading_term(x, logx, cdir).expand()
    # the points on the branch cut [-I, I]
    if x0.is_imaginary is True and add(Integer(1), pow(x0, Integer(2))).is_positive is True:
        side = approach_side(arg, x, cdir, re)
        fx0 = node._rebuilt([x0])
        if side == 1:
            if im(x0).is_positive is True:
                return add(fx0, pi)
        elif side == -1:
            if im(x0).is_negative is True:
                return add(fx0, mul(Integer(-1), pi))
        else:
            return _rewrite_log(node)._eval_as_leading_term(x, logx, cdir).expand()
    return node._rebuilt([x0])


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:acot._eval_nseries
def acot_nseries(node: Application, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.complexes import im, re
    arg0 = node.args[0].subs(x, Integer(0))
    # the branch points
    if arg0 in (I, mul(Integer(-1), I)):
        return _rewrite_log(node)._eval_nseries(x, n, logx, cdir)
    again = _expanded_series(node, x, n, logx, cdir)
    if again is not None:
        return again
    res = Application._eval_nseries(node, x, n, logx, Integer(0))
    if isinstance(arg0, ComplexInfinity):
        return res
    if arg0.is_zero is True:
        if _right_half(node.args[0], x, cdir) == -1:
            return add(res, mul(Integer(-1), pi))
        return res
    # the points on the branch cut [-I, I]
    if arg0.is_imaginary is True and add(Integer(1), pow(arg0, Integer(2))).is_positive is True:
        side = approach_side(node.args[0], x, cdir, re)
        if side == 1:
            if im(arg0).is_positive is True:
                return add(res, pi)
        elif side == -1:
            if im(arg0).is_negative is True:
                return add(res, mul(Integer(-1), pi))
        else:
            return _rewrite_log(node)._eval_nseries(x, n, logx, cdir)
    return res


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:atan._eval_aseries (and acot)
def atan_acot_aseries(node: Application, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr],
                      is_acot: bool) -> Expr:
    from sympy_extras.functions.elementary.trigonometric import atan
    if args0[0] in (Infinity(), NegativeInfinity()):
        inverse = atan(pow(node.args[0], Integer(-1)))
        e = inverse if is_acot else add(_half_pi(), mul(Integer(-1), inverse))
        return e._eval_nseries(x, n, logx, Integer(0))
    return Application._eval_aseries(node, n, args0, x, logx)


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:asin._eval_nseries (the branch points,
# shared by asin, acos, asec, acsc, asech, acsch)
def branch_point_nseries(node: Application, x: Symbol, n: int, logx: Optional[Expr],
                         cdir: Expr, at: Callable[[Expr], Expr], arg1: Expr, not_meromorphic: Optional[Expr]) -> Expr:
    """The series at a branch point: the series of ``f(at(t))`` rewritten
    with logarithms, in ``t = sqrt(arg1)``. ``not_meromorphic`` is the
    value returned (with ``O(sqrt(x))``) when ``arg1`` has no Laurent
    series; ``None`` when the class does not check it."""
    from sympy_extras.core.order import order
    from sympy_extras.core.symbol import Dummy
    t = Dummy('t', positive=True)
    ser = _rewrite_log(node._rebuilt([at(t)])).nseries(t, 0, 2 * n)
    f = arg1.as_leading_term(x)
    g = (arg1 - f) / f
    if not_meromorphic is not None and not g.is_meromorphic(x, 0):
        return order(Integer(1)) if n == 0 else not_meromorphic + order(_sqrt(x))
    res1 = _sqrt(Integer(1) + g)._eval_nseries(x, n, logx, Integer(0))
    res = (res1.removeO() * Integer(_root_sign(arg1, f, x, cdir)) * _sqrt(f)).expand()
    return ser.removeO().subs(t, res).expand().powsimp() + order(x**n, x)


def _log_lt(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr, expand: bool) -> Expr:
    lt = _rewrite_log(node)._eval_as_leading_term(x, logx, cdir)
    return lt.expand() if expand else lt


def _log_ns(node: Application, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    return _rewrite_log(node)._eval_nseries(x, n, logx, cdir)


def _tends_to_infinity(arg: Expr, x: Symbol, arg0: Expr) -> bool:
    """Whether the argument ``arg`` tends to infinity at ``x = 0``: its
    value ``arg0`` there is an infinity (``zoo`` for ``1/x``, ``I/x``,
    ``log(x)``), or ``nan`` (``1/x**2 + 1/x``) for a leading term which is
    a negative power of ``x``."""
    if isinstance(arg0, (ComplexInfinity, Infinity, NegativeInfinity)) or arg0.is_infinite is True:
        return True
    if not isinstance(arg0, NaN):
        return False
    try:
        c, p = arg.as_leading_term(x).as_coeff_exponent(x)
    except (PoleError, NotImplementedError, ValueError, TypeError):
        return False
    return not c.has(x) and p.is_negative is True


def _at_infinity_by_log(node: Application, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    """The series of ``asin``, ``acos``, ``asinh``, ``acosh`` or ``atanh``
    of an argument which tends to infinity, from the logarithmic form
    (``acosh(z) = log(z + sqrt(z + 1)*sqrt(z - 1))``, ``asin(z) =
    -I*log(I*z + sqrt(1 - z**2))``, ...), which is the principal value for
    every ``z`` and on the cuts the value the functions take there
    (``asin(1/x)`` is ``pi/2 - I*log(2/x) + ...`` for ``x > 0``, as
    ``asin(2)`` is ``pi/2 - I*acosh(2)``). The classes raised PoleError
    ("Asymptotic expansion of Acosh around [oo] is not implemented"; SymPy
    1.14 too): ``acosh(x).series(x, oo)`` is ``log(2*x) - 1/(4*x**2) + ...``
    (DLMF §4.38(i)); the logarithmic forms are DLMF §4.37(iv)."""
    return _log_ns(node, x, n, logx, cdir)


def _generic_ns(node: Application, x: Symbol, n: int, logx: Optional[Expr]) -> Expr:
    return Application._eval_nseries(node, x, n, logx, Integer(0))


def _half_rf_term(n: int) -> tuple[Expr, Expr]:
    """``R`` and ``F`` of the Taylor terms of asec, acsc, asech, acsch:
    ``rf(1/2, n//2)*n`` and ``factorial(n//2)*n//2*n//2`` (SymPy's integer
    divisions, left to right)."""
    from sympy_extras.core.numbers import Rational
    from sympy_extras.functions.combinatorial.factorials import rf
    k = n // 2
    r = rf(Rational(1, 2), Integer(k)) * Integer(n)
    fk = _factorial(k)
    if not isinstance(fk, Integer):
        raise TypeError("the factorial of %d is not an integer" % k)
    return r, Integer(((fk.p * n) // 2 * n) // 2)


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:asec.taylor_term
def asec_taylor_term(n: int, x: Expr) -> Expr:
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.exponential import log
    if n == 0:
        return I * log(Integer(2) / x)
    if n < 0 or n % 2 == 1:
        return Integer(0)
    r, f = _half_rf_term(n)
    return -I * r / f * x**n / Integer(4)


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:acsc.taylor_term
def acsc_taylor_term(n: int, x: Expr) -> Expr:
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.exponential import log
    if n == 0:
        return _half_pi() - I * log(Integer(2)) + I * log(x)
    if n < 0 or n % 2 == 1:
        return Integer(0)
    r, f = _half_rf_term(n)
    return I * r / f * x**n / Integer(4)


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:asec._eval_as_leading_term
def asec_leading_term(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.functions.elementary.complexes import im
    arg = node.args[0]
    x0 = _value_at_zero(arg, x, cdir)
    if isinstance(x0, NaN):
        return node._rebuilt([arg.as_leading_term(x)])
    if _is_number(x0, 1):
        return _sqrt(Integer(2)) * _signed_root(arg - Integer(1), x, cdir)
    if x0.is_zero is True:
        zero_side = _upper_half(arg, x, cdir)
        if zero_side is not None:
            return _asec_by_asech(zero_side, asech_leading_term(_asech_node(arg), x, logx, cdir))
    if x0 in (Integer(-1), Integer(0)):
        return _log_lt(node, x, logx, cdir, False)
    if x0.is_real is True and (Integer(1) - x0**2).is_positive is True:
        side = approach_side(arg, x, cdir, im)
        fx0 = node._rebuilt([x0])
        if side == -1:
            if x0.is_positive is True:
                return -fx0
        elif side == 1:
            if x0.is_negative is True:
                return Integer(2) * pi - fx0
        else:
            return _log_lt(node, x, logx, cdir, True)
    return node._rebuilt([x0])


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:asec._eval_nseries
def asec_nseries(node: Application, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.functions.elementary.complexes import im
    arg = node.args[0]
    arg0 = arg.subs(x, Integer(0))
    if _tends_to_infinity(arg, x, arg0):
        # asec(z) = acos(1/z), regular where 1/z goes to 0 (a PoleError, SymPy 1.14 too)
        from sympy_extras.functions.elementary.trigonometric import Acos
        return asin_acos_nseries(Acos(pow(arg, Integer(-1))), x, n, logx, cdir, True)
    if _is_number(arg0, 1):
        return branch_point_nseries(node, x, n, logx, cdir, lambda t: Integer(1) + t**2, arg - Integer(1), None)
    if _is_number(arg0, -1):
        return branch_point_nseries(node, x, n, logx, cdir, lambda t: Integer(-1) - t**2, Integer(-1) - arg, None)
    if arg0.is_zero is True:
        zero_side = _upper_half(arg, x, cdir)
        if zero_side is not None:
            return _asec_by_asech(zero_side, asech_nseries(_asech_node(arg), x, n, logx, cdir))
    again = _expanded_series(node, x, n, logx, cdir)
    if again is not None:
        return again
    res = _generic_ns(node, x, n, logx)
    if isinstance(arg0, ComplexInfinity):
        return res
    if arg0.is_real is True and (Integer(1) - arg0**2).is_positive is True:
        side = approach_side(arg, x, cdir, im)
        if side == -1:
            if arg0.is_positive is True:
                return -res
        elif side == 1:
            if arg0.is_negative is True:
                return Integer(2) * pi - res
        else:
            return _log_ns(node, x, n, logx, cdir)
    return res


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:acsc._eval_as_leading_term
def acsc_leading_term(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.functions.elementary.complexes import im
    arg = node.args[0]
    x0 = _value_at_zero(arg, x, cdir)
    if isinstance(x0, NaN):
        return node._rebuilt([arg.as_leading_term(x)])
    if x0.is_zero is True:
        zero_side = _upper_half(arg, x, cdir)
        if zero_side is not None:
            return _half_pi() - _asec_by_asech(zero_side, asech_leading_term(_asech_node(arg), x, logx, cdir))
    if x0 in (Integer(-1), Integer(1), Integer(0)):
        return _log_lt(node, x, logx, cdir, True)
    if isinstance(x0, ComplexInfinity):
        return (Integer(1) / arg).as_leading_term(x)
    if x0.is_real is True and (Integer(1) - x0**2).is_positive is True:
        side = approach_side(arg, x, cdir, im)
        fx0 = node._rebuilt([x0])
        if side == -1:
            if x0.is_positive is True:
                return pi - fx0
        elif side == 1:
            if x0.is_negative is True:
                return -pi - fx0
        else:
            return _log_lt(node, x, logx, cdir, True)
    return node._rebuilt([x0])


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:acsc._eval_nseries
def acsc_nseries(node: Application, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.functions.elementary.complexes import im
    arg = node.args[0]
    arg0 = arg.subs(x, Integer(0))
    if _tends_to_infinity(arg, x, arg0):
        # acsc(z) = asin(1/z)
        from sympy_extras.functions.elementary.trigonometric import Asin
        return asin_acos_nseries(Asin(pow(arg, Integer(-1))), x, n, logx, cdir, False)
    if _is_number(arg0, 1):
        return branch_point_nseries(node, x, n, logx, cdir, lambda t: Integer(1) + t**2, arg - Integer(1), None)
    if _is_number(arg0, -1):
        return branch_point_nseries(node, x, n, logx, cdir, lambda t: Integer(-1) - t**2, Integer(-1) - arg, None)
    if arg0.is_zero is True:
        zero_side = _upper_half(arg, x, cdir)
        if zero_side is not None:
            return _half_pi() - _asec_by_asech(zero_side, asech_nseries(_asech_node(arg), x, n, logx, cdir))
    again = _expanded_series(node, x, n, logx, cdir)
    if again is not None:
        return again
    res = _generic_ns(node, x, n, logx)
    if isinstance(arg0, ComplexInfinity):
        return res
    if arg0.is_real is True and (Integer(1) - arg0**2).is_positive is True:
        side = approach_side(arg, x, cdir, im)
        if side == -1:
            if arg0.is_positive is True:
                return pi - res
        elif side == 1:
            if arg0.is_negative is True:
                return -pi - res
        else:
            return _log_ns(node, x, n, logx, cdir)
    return res


# ---------------------------------------------------------------------
# the inverse hyperbolic functions

def _nan_leading_term(node: Application, x: Symbol) -> Expr:
    """``f(lt(arg))`` when finite, else the node (the NaN case)."""
    e = node._rebuilt([node.args[0].as_leading_term(x)])
    return e if e.is_finite is True else node


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:asinh.taylor_term
def asinh_taylor_term(n: int, x: Expr) -> Expr:
    if n < 0 or n % 2 == 0:
        return Integer(0)
    from sympy_extras.core.numbers import Rational
    from sympy_extras.functions.combinatorial.factorials import rf
    k = (n - 1) // 2
    return Integer((-1) ** k) * rf(Rational(1, 2), Integer(k)) / _factorial(k) * x**n / Integer(n)


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:acosh.taylor_term
def acosh_taylor_term(n: int, x: Expr) -> Expr:
    from sympy_extras.core.numbers import I
    if n == 0:
        return I * _half_pi()
    if n < 0 or n % 2 == 0:
        return Integer(0)
    from sympy_extras.core.numbers import Rational
    from sympy_extras.functions.combinatorial.factorials import rf
    k = (n - 1) // 2
    return -rf(Rational(1, 2), Integer(k)) / _factorial(k) * I * x**n / Integer(n)


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:atanh.taylor_term
def atanh_taylor_term(n: int, x: Expr) -> Expr:
    if n < 0 or n % 2 == 0:
        return Integer(0)
    return x**n / Integer(n)


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:acoth.taylor_term
def acoth_taylor_term(n: int, x: Expr) -> Expr:
    from sympy_extras.core.numbers import I
    if n == 0:
        return -I * _half_pi()
    if n < 0 or n % 2 == 0:
        return Integer(0)
    return x**n / Integer(n)


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:asech.taylor_term
def asech_taylor_term(n: int, x: Expr) -> Expr:
    from sympy_extras.functions.elementary.exponential import log
    if n == 0:
        return log(Integer(2) / x)
    if n < 0 or n % 2 == 1:
        return Integer(0)
    r, f = _half_rf_term(n)
    return Integer(-1) * r / f * x**n / Integer(4)


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:acsch.taylor_term
def acsch_taylor_term(n: int, x: Expr) -> Expr:
    from sympy_extras.functions.elementary.exponential import log
    if n == 0:
        return log(Integer(2) / x)
    if n < 0 or n % 2 == 1:
        return Integer(0)
    r, f = _half_rf_term(n)
    return Integer((-1) ** (n // 2 + 1)) * r / f * x**n / Integer(4)


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:asinh._eval_as_leading_term
def asinh_leading_term(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.complexes import im, re
    arg = node.args[0]
    x0 = _value_at_zero(arg, x, cdir)
    if x0.is_zero is True:
        return arg.as_leading_term(x)
    if isinstance(x0, NaN):
        return _nan_leading_term(node, x)
    if x0 in (-I, I, zoo):
        return _log_lt(node, x, logx, cdir, False)
    if (Integer(1) + x0**2).is_negative is True:
        side = approach_side(arg, x, cdir, re)
        fx0 = node._rebuilt([x0])
        if side == 1:
            if im(x0).is_negative is True:
                return -fx0 - I * pi
        elif side == -1:
            if im(x0).is_positive is True:
                return -fx0 + I * pi
        else:
            return _log_lt(node, x, logx, cdir, False)
    return node._rebuilt([x0])


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:asinh._eval_nseries
def asinh_nseries(node: Application, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.complexes import im, re
    arg = node.args[0]
    arg0 = arg.subs(x, Integer(0))
    if _tends_to_infinity(arg, x, arg0):
        return _at_infinity_by_log(node, x, n, logx, cdir)
    if arg0 in (I, -I):
        # asinh(z) = -I*asin(I*z), whose square roots at the branch points keep the side of the cut
        return _by_asin(I * arg, x, n, logx, cdir)
    again = _expanded_series(node, x, n, logx, cdir)
    if again is not None:
        return again
    res = _generic_ns(node, x, n, logx)
    if isinstance(arg0, ComplexInfinity):
        return res
    if (Integer(1) + arg0**2).is_negative is True:
        side = approach_side(arg, x, cdir, re)
        if side == 1:
            if im(arg0).is_negative is True:
                return -res - I * pi
        elif side == -1:
            if im(arg0).is_positive is True:
                return -res + I * pi
        else:
            return _log_ns(node, x, n, logx, cdir)
    return res


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:acosh._eval_as_leading_term
def acosh_leading_term(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.complexes import im
    arg = node.args[0]
    x0 = _value_at_zero(arg, x, cdir)
    if _is_number(x0, 1):
        # acosh(1 + u) = sqrt(2*u) + ... (the logarithmic form does not
        # always have a leading term: acosh(sin(x)/x))
        return _sqrt(Integer(2)) * _signed_root(arg - Integer(1), x, cdir)
    if _is_number(x0, -1):
        # the ends of the cut (-oo, -1): I*pi from above and on it, -I*pi from below
        side = approach_side(arg, x, cdir, im)
        if side is not None:
            return -I * pi if side == -1 else I * pi
    if x0 in (Integer(-1), Integer(0), zoo):
        return _log_lt(node, x, logx, cdir, False)
    if isinstance(x0, NaN):
        return _nan_leading_term(node, x)
    if (x0 - Integer(1)).is_negative is True:
        side = approach_side(arg, x, cdir, im)
        fx0 = node._rebuilt([x0])
        if side == -1:
            if (x0 + Integer(1)).is_negative is True:
                return fx0 - Integer(2) * I * pi
            return -fx0
        elif side != 1:
            return _log_lt(node, x, logx, cdir, False)
    return node._rebuilt([x0])


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:acosh._eval_nseries
def acosh_nseries(node: Application, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.complexes import im
    arg = node.args[0]
    arg0 = arg.subs(x, Integer(0))
    if _tends_to_infinity(arg, x, arg0):
        return _at_infinity_by_log(node, x, n, logx, cdir)
    if _is_number(arg0, -1):
        # acosh(z) = I*acos(z) above the real axis and on it to the left of 1, -I*acos(z) below
        side = approach_side(arg, x, cdir, im)
        if side is not None:
            from sympy_extras.functions.elementary.trigonometric import Acos
            return (Integer(-1 if side == -1 else 1) * I
                    * asin_acos_nseries(Acos(arg), x, n, logx, cdir, True)).expand()
    if arg0 in (Integer(1), Integer(-1)):
        return _log_ns(node, x, n, logx, cdir)
    again = _expanded_series(node, x, n, logx, cdir)
    if again is not None:
        return again
    res = _generic_ns(node, x, n, logx)
    if isinstance(arg0, ComplexInfinity):
        return res
    if (arg0 - Integer(1)).is_negative is True:
        side = approach_side(arg, x, cdir, im)
        if side == -1:
            if (arg0 + Integer(1)).is_negative is True:
                return res - Integer(2) * I * pi
            return -res
        elif side != 1:
            return _log_ns(node, x, n, logx, cdir)
    return res


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:atanh._eval_as_leading_term
def atanh_leading_term(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.complexes import im
    arg = node.args[0]
    x0 = _value_at_zero(arg, x, cdir)
    if x0.is_zero is True:
        return arg.as_leading_term(x)
    if isinstance(x0, NaN):
        return _nan_leading_term(node, x)
    if x0 in (Integer(-1), Integer(1), zoo):
        return _log_lt(node, x, logx, cdir, False)
    if (Integer(1) - x0**2).is_negative is True:
        side = approach_side(arg, x, cdir, im)
        fx0 = node._rebuilt([x0])
        if side == -1:
            if x0.is_negative is True:
                return fx0 - I * pi
        elif side == 1:
            if x0.is_positive is True:
                return fx0 + I * pi
        else:
            return _log_lt(node, x, logx, cdir, False)
    return node._rebuilt([x0])


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:atanh._eval_nseries
def atanh_nseries(node: Application, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.complexes import im
    arg = node.args[0]
    arg0 = arg.subs(x, Integer(0))
    if arg0 in (Integer(1), Integer(-1)) or _tends_to_infinity(arg, x, arg0):
        return _log_ns(node, x, n, logx, cdir)
    again = _expanded_series(node, x, n, logx, cdir)
    if again is not None:
        return again
    res = _generic_ns(node, x, n, logx)
    if isinstance(arg0, ComplexInfinity):
        return res
    if (Integer(1) - arg0**2).is_negative is True:
        side = approach_side(arg, x, cdir, im)
        if side == -1:
            if arg0.is_negative is True:
                return res - I * pi
        elif side == 1:
            if arg0.is_positive is True:
                return res + I * pi
        else:
            return _log_ns(node, x, n, logx, cdir)
    return res


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:acoth._eval_as_leading_term
def acoth_leading_term(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.complexes import im
    arg = node.args[0]
    x0 = _value_at_zero(arg, x, cdir)
    if isinstance(x0, ComplexInfinity):
        return (Integer(1) / arg).as_leading_term(x)
    if isinstance(x0, NaN):
        return _nan_leading_term(node, x)
    if x0 in (Integer(-1), Integer(1), Integer(0)):
        return _log_lt(node, x, logx, cdir, False)
    if x0.is_real is True and (Integer(1) - x0**2).is_positive is True:
        side = approach_side(arg, x, cdir, im)
        fx0 = node._rebuilt([x0])
        if side == -1:
            if x0.is_positive is True:
                return fx0 + I * pi
        elif side == 1:
            if x0.is_negative is True:
                return fx0 - I * pi
        else:
            return _log_lt(node, x, logx, cdir, False)
    return node._rebuilt([x0])


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:acoth._eval_nseries
def acoth_nseries(node: Application, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.complexes import im
    arg = node.args[0]
    arg0 = arg.subs(x, Integer(0))
    if _tends_to_infinity(arg, x, arg0):
        # acoth(z) = atanh(1/z), regular where 1/z goes to 0 (a PoleError, SymPy 1.14 too)
        from sympy_extras.functions.elementary.hyperbolic import Atanh
        return atanh_nseries(Atanh(pow(arg, Integer(-1))), x, n, logx, cdir)
    if arg0 in (Integer(1), Integer(-1)):
        return _log_ns(node, x, n, logx, cdir)
    again = _expanded_series(node, x, n, logx, cdir)
    if again is not None:
        return again
    res = _generic_ns(node, x, n, logx)
    if isinstance(arg0, ComplexInfinity):
        return res
    if arg0.is_zero is True:
        # the Taylor series has the value -I*pi/2 of the upper half plane (SymPy has it on both sides)
        return res if _upper_half(arg, x, cdir) == 1 else res + I * pi
    if arg0.is_real is True and (Integer(1) - arg0**2).is_positive is True:
        side = approach_side(arg, x, cdir, im)
        if side == -1:
            if arg0.is_positive is True:
                return res + I * pi
        elif side == 1:
            if arg0.is_negative is True:
                return res - I * pi
        else:
            return _log_ns(node, x, n, logx, cdir)
    return res


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:asech._eval_as_leading_term
def asech_leading_term(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.complexes import im
    arg = node.args[0]
    x0 = _value_at_zero(arg, x, cdir)
    if _is_number(x0, 1):
        # asech(1 - u) = acosh(1 + u + ...) = sqrt(2*u) + ...
        return _sqrt(Integer(2)) * _signed_root(Integer(1) - arg, x, cdir)
    if x0.is_zero is True:
        from sympy_extras.functions.elementary.exponential import log
        return log(Integer(2) / arg)._eval_as_leading_term(x, logx, cdir)
    if _is_number(x0, -1):
        # the end of the cut: -I*pi from above, I*pi from below and on it
        side = approach_side(arg, x, cdir, im)
        if side is not None:
            return -I * pi if side == 1 else I * pi
    if x0 in (Integer(-1), zoo):
        return _log_lt(node, x, logx, cdir, False)
    if isinstance(x0, NaN):
        return _nan_leading_term(node, x)
    if x0.is_negative is True or (Integer(1) - x0).is_negative is True:
        side = approach_side(arg, x, cdir, im)
        fx0 = node._rebuilt([x0])
        if side == 1:
            if x0.is_positive is True or (x0 + Integer(1)).is_negative is True:
                return -fx0
            return fx0 - Integer(2) * I * pi
        elif side != -1:
            return _log_lt(node, x, logx, cdir, False)
    return node._rebuilt([x0])


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:asech._eval_nseries
def asech_nseries(node: Application, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.complexes import im
    arg = node.args[0]
    arg0 = arg.subs(x, Integer(0))
    if _tends_to_infinity(arg, x, arg0):
        # asech(z) = acosh(1/z)
        from sympy_extras.functions.elementary.hyperbolic import Acosh
        return acosh_nseries(Acosh(pow(arg, Integer(-1))), x, n, logx, cdir)
    if _is_number(arg0, 1):
        return branch_point_nseries(node, x, n, logx, cdir, lambda t: Integer(1) - t**2, Integer(1) - arg, Integer(0))
    if _is_number(arg0, -1):
        # asech(z) = acosh(1/z) = -I*asec(z) above the real axis, I*asec(z) below it and on it (SymPy
        # expands along the cut, for t > 0, and has that value on both sides)
        side = approach_side(arg, x, cdir, im)
        if side is None:
            return _log_ns(node, x, n, logx, cdir)
        from sympy_extras.functions.elementary.trigonometric import Asec
        return (Integer(-1 if side == 1 else 1) * I * asec_nseries(Asec(arg), x, n, logx, cdir)).expand()
    again = _expanded_series(node, x, n, logx, cdir)
    if again is not None:
        return again
    res = _generic_ns(node, x, n, logx)
    if isinstance(arg0, ComplexInfinity):
        return res
    if arg0.is_negative is True or (Integer(1) - arg0).is_negative is True:
        side = approach_side(arg, x, cdir, im)
        if side == 1:
            if arg0.is_positive is True or (arg0 + Integer(1)).is_negative is True:
                return -res
            return res - Integer(2) * I * pi
        elif side != -1:
            return _log_ns(node, x, n, logx, cdir)
    return res


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:acsch._eval_as_leading_term
def acsch_leading_term(node: Application, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.complexes import im, re
    arg = node.args[0]
    x0 = _value_at_zero(arg, x, cdir)
    if x0.is_zero is True:
        # acsch(z) = log(2/z) + ... to the right of its cut, the odd function to the left (SymPy has the
        # logarithm on both sides)
        zero_side = _right_half(arg, x, cdir)
        if zero_side is not None:
            from sympy_extras.functions.elementary.exponential import log
            return Integer(zero_side) * log(Integer(2 * zero_side) / arg)._eval_as_leading_term(x, logx, cdir)
    if x0 in (-I, I, Integer(0)):
        return _log_lt(node, x, logx, cdir, False)
    if isinstance(x0, NaN):
        return _nan_leading_term(node, x)
    if isinstance(x0, ComplexInfinity):
        return (Integer(1) / arg).as_leading_term(x)
    if x0.is_imaginary is True and (Integer(1) + x0**2).is_positive is True:
        side = approach_side(arg, x, cdir, re)
        fx0 = node._rebuilt([x0])
        if side == 1:
            if im(x0).is_positive is True:
                return -fx0 - I * pi
        elif side == -1:
            if im(x0).is_negative is True:
                return -fx0 + I * pi
        else:
            return _log_lt(node, x, logx, cdir, False)
    return node._rebuilt([x0])


# PORTED FROM SYMPY: sympy/functions/elementary/hyperbolic.py:acsch._eval_nseries
def acsch_nseries(node: Application, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.complexes import im, re
    arg = node.args[0]
    arg0 = arg.subs(x, Integer(0))
    if _tends_to_infinity(arg, x, arg0):
        # acsch(z) = asinh(1/z)
        from sympy_extras.functions.elementary.hyperbolic import Asinh
        return asinh_nseries(Asinh(pow(arg, Integer(-1))), x, n, logx, cdir)
    if arg0 in (I, -I):
        # acsch(z) = asinh(1/z) = -I*asin(I/z) (SymPy expands to the right of the cut and has that series on
        # both sides: acsch(I*exp(-x)) had the wrong sign of the square roots)
        return _by_asin(I / arg, x, n, logx, cdir)
    if arg0.is_zero is True and _right_half(arg, x, cdir) == -1:
        return -acsch_nseries(_acsch_node(-arg), x, n, logx, cdir)
    again = _expanded_series(node, x, n, logx, cdir)
    if again is not None:
        return again
    res = _generic_ns(node, x, n, logx)
    if isinstance(arg0, ComplexInfinity):
        return res
    if arg0.is_imaginary is True and (Integer(1) + arg0**2).is_positive is True:
        side = approach_side(arg, x, cdir, re)
        if side == 1:
            if im(arg0).is_positive is True:
                return -res - I * pi
        elif side == -1:
            if im(arg0).is_negative is True:
                return -res + I * pi
        else:
            return _log_ns(node, x, n, logx, cdir)
    return res
