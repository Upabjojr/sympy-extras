"""The series expansions of the special functions with an ``_eval_nseries``
of their own in SymPy, as a table by class name for
:meth:`~sympy_extras.core.function.DefinedFunction._eval_nseries`.

A rule returns ``None`` where SymPy calls the generic expansion of
functions and that one is not available here (an argument going to an
infinity): the caller then falls back.

Two rules differ from SymPy on purpose (SymPy bugs, see issue #25):
``sinc`` expands in ``x`` (SymPy expands in the argument, so
``sinc(2*x)`` does not expand), and ``SingularityFunction`` expands to the
order asked (SymPy's order is the exponent of the function).
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: the _eval_nseries methods of LambertW (exponential.py),
# Abs, sign, arg (complexes.py), sinc (trigonometric.py), gamma, loggamma
# (gamma_functions.py), expint, Ei, TrigonometricIntegral, li, Li
# (error_functions.py), SingularityFunction (singularity_functions.py),
# elliptic_k, elliptic_e (elliptic_integrals.py), floor, ceiling, frac
# (integers.py), polylog (zeta_functions.py), besselj, bessely, besseli,
# besselk (bessel.py) of sympy/functions
# (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; a table of functions by class name; the rewrites are
# written out; the sinc and SingularityFunction fixes above.
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import Callable, Optional

from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import ComplexInfinity, EulerGamma, I, Integer, NaN, Rational, pi
from sympy_extras.core.symbol import Symbol

__all__ = ['rules']

Rule = Callable[[Expr, Symbol, int, Optional[Expr], Expr], Optional[Expr]]
ZERO = Integer(0)


def _e(b: Basic) -> Expr:
    assert isinstance(b, Expr)
    return b


def _arg(f: Expr, i: int = 0) -> Expr:
    return _e(f.args[i])


def _generic(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """SymPy's ``super()._eval_nseries``: the generic expansion of functions."""
    from sympy_extras.core.function import DefinedFunction, _generic_function_nseries
    assert isinstance(f, DefinedFunction)
    return _generic_function_nseries(f, x, n, logx, cdir)


def _ns(e: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr = ZERO) -> Expr:
    return e._eval_nseries(x, n, logx, cdir)


def _limit0(e: Expr, x: Symbol) -> Expr:
    from sympy_extras.core.limits import limit
    return limit(e, x, ZERO)


def _is_zero(e: Expr) -> bool:
    return e.is_zero is True


# PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:LambertW._eval_nseries
def _lambertw(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    from sympy_extras.core.add import add
    from sympy_extras.core.function import expand_multinomial
    from sympy_extras.core.order import order
    from sympy_extras.core.power import Pow
    from sympy_extras.functions.combinatorial.factorials import factorial
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.functions.elementary.integers import ceiling
    if len(f.args) != 1:
        return _lambertw_on_cut(f, _arg(f, 1), x, n, logx, cdir)
    at = _limit0(_arg(f), x)
    if at.is_zero is not True:
        # not SymPy's, which takes the series in powers of the argument here too: LambertW(x + 1) had the
        # constant term 97/24, and LambertW(x - exp(-1)) + 1 the limit 1 at 0
        if (at + exp(Integer(-1))).is_zero is True:
            return _lambertw_at_branch_point(_arg(f), x, n, logx, cdir)
        return _lambertw_on_cut(f, ZERO, x, n, logx, cdir)
    arg = _arg(f).nseries(x, n=n, logx=logx)
    lt = arg.as_leading_term(x, logx=logx)
    # not SymPy's, which takes the exponent of a power only: the leading term I*sqrt(x) (a product) counted
    # as of order 1, and LambertW(I*sqrt(x)) was I*sqrt(x) + x + O(x**3) without the terms of x**(3/2),
    # x**2 and x**(5/2)
    lte: Expr = lt.as_coeff_exponent(x)[1]
    if not (isinstance(lte, Rational) and lte > 0):
        lte = lt.exp if isinstance(lt, Pow) else Integer(1)
    top = ceiling(Integer(n) / lte)
    if not isinstance(top, Integer):
        raise TypeError('cannot determine truth value of %s >= 1' % (top,))
    s: Expr = ZERO
    if top >= 1:
        s = expand_multinomial(add(*[Integer(-1)**(k - 1) * Integer(k)**(k - 2) / factorial(Integer(k - 1)) * arg**k
                                     for k in range(1, int(top))]))
    return s + order(x**n, x)


def _factorial(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """``gamma(a + 1)`` at a pole (SymPy raises a ``PoleError``)."""
    from sympy_extras.functions.special.gamma_functions import gamma
    at = _limit0(_arg(f), x)
    if at.is_integer is True and at.is_negative is True:
        return _ns(gamma(_arg(f) + 1), x, n, logx, cdir)
    return _generic(f, x, n, logx, cdir)


def _lambertw_on_cut(f: Expr, k: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """The Taylor series at a regular point, of the branch which continues
    ``LambertW(a, k)`` from the side ``cdir`` when ``a`` starts on the cut
    (SymPy: of the branch ``k`` from both sides)."""
    from sympy_extras.functions._leading_terms import lambertw_branch
    from sympy_extras.functions.elementary.exponential import LambertW
    expanded = f.expand()
    if expanded != f:
        return _ns(expanded, x, n, logx, cdir)
    arg0 = _e(_arg(f).subs(x, ZERO))
    if k.has(x) or arg0.is_finite is False:
        return _generic(f, x, n, logx, cdir)
    branch = lambertw_branch(_arg(f), k, arg0, x, cdir)
    if branch == k:
        return _generic(f, x, n, logx, cdir)
    return _generic(LambertW(_arg(f), branch) if branch.is_zero is not True else LambertW(_arg(f)), x, n, logx, cdir)


def _lambertw_at_branch_point(a: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """The series of ``LambertW(a)`` where ``a`` tends to ``-exp(-1)``:
    ``Sum(mu_k*p**k)``, ``p = sqrt(2*(E*a + 1))`` (Corless, Gonnet, Hare,
    Jeffrey and Knuth, On the Lambert W function, 1996, eq. 4.22-4.24)."""
    from sympy_extras.core.add import add
    from sympy_extras.core.function import expand_multinomial
    from sympy_extras.core.numbers import E
    from sympy_extras.core.order import order
    from sympy_extras.core.power import sqrt
    inner = (2*(E*a + 1)).expand()
    order_of = inner.leadterm(x, logx=logx)[1]
    if not isinstance(order_of, Rational) or not order_of > 0:
        return None
    top = 1
    while top*order_of/2 < n:
        top += 1
    p = _ns(sqrt(inner), x, n + 1, logx, cdir).removeO()
    mu: list[Expr] = [Integer(-1), Integer(1)]
    alpha: list[Expr] = [Integer(2), Integer(-1)]
    for k in range(2, top + 1):
        alpha.append(add(*[mu[j]*mu[k + 1 - j] for j in range(2, k)]))
        mu.append(Rational(k - 1, k + 1)*(mu[k - 2]/2 + alpha[k - 2]/4) - alpha[k]/2 - mu[k - 1]/(k + 1))
    return expand_multinomial(add(*[mu[k]*p**k for k in range(top + 1)])) + order(x**n, x)


# PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:Abs._eval_nseries
def _abs(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    from sympy_extras.core.function import expand
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.core.traversal import preorder_traversal
    from sympy_extras.functions.elementary.complexes import Abs, sign
    from sympy_extras.functions.elementary.exponential import log
    # sign(direction)*series is the absolute value of a real argument only. Of a complex one
    # (Abs(x - a) with a symbol a of no assumption) it is sqrt(re**2 + im**2), on real x: SymPy
    # gives the first form for every argument, and so sign(y) for the limit of
    # (Abs(x + y) - Abs(x - y))/(2*x) at 0, which is re(y)/Abs(y) (sympy/sympy#31275, V211, V215)
    real_x = Dummy('x', real=True)
    on_real = _e(_arg(f).subs(x, real_x))
    if on_real.is_extended_real is not True:
        from sympy_extras.functions.elementary.complexes import Im, Re, im, re
        imaginary = im(on_real)
        # an imaginary part 0 (sin(1 + 1/x), real where it is defined) is the real case below: its
        # modulus sqrt(re**2) gives Abs(re) back on a new real x, without end
        modulus = (re(on_real)**2 + imaginary**2)**Rational(1, 2)
        parts_known = imaginary != 0 and not any(
            isinstance(node, (Re, Im)) and node.has(real_x) for node in preorder_traversal(modulus))
        if parts_known and not modulus.has(Abs):
            return _e(_ns(modulus, real_x, n, logx).subs(real_x, x))
    direction = _arg(f).leadterm(x)[0]
    if logx is not None and direction.has(log(x)):
        direction = _e(direction.subs(log(x), logx))
    s = _ns(_arg(f), x, n, logx)
    return expand(sign(direction) * s)


def _complex_sign(a: Expr, a0: Expr, x: Symbol, n: int, logx: Optional[Expr]) -> Optional[Expr]:
    """The series of ``sign(a) = a/|a|`` for an argument ``a`` which is
    not real for real ``x`` and has the finite value ``a0 != 0`` at 0, with
    ``|a| = sqrt(re(a)**2 + im(a)**2)``; ``None`` for a real argument
    (whose sign is constant near the point) or parts not known. SymPy's
    ``sign(a0)``, a constant without an order term, claimed that
    ``sign(1 + I*x)`` is 1 (sympy/sympy#32055 LS14; docs/conventions.md,
    "Branches, signs and symbolic exponents in series")."""
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.core.traversal import preorder_traversal
    from sympy_extras.functions.elementary.complexes import Im, Re, im, re
    if a0.is_finite is not True:
        return None
    real_x = Dummy('x', real=True)
    on_real = _e(a.subs(x, real_x))
    if on_real.is_extended_real is True:
        return None
    imaginary = im(on_real)
    if imaginary == 0 or imaginary.is_zero is True:
        return None
    modulus = (re(on_real)**2 + imaginary**2)**Rational(1, 2)
    if any(isinstance(node, (Re, Im)) and node.has(real_x) for node in preorder_traversal(modulus)):
        return None
    return _e(_ns(on_real / modulus, real_x, n, logx).subs(real_x, x))


# PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:sign._eval_nseries
def _sign(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    from sympy_extras.functions.elementary.complexes import re
    arg0 = _arg(f)
    x0 = _e(arg0.subs(x, ZERO))
    if x0 != 0:
        complex_series = _complex_sign(arg0, x0, x, n, logx)
        if complex_series is not None:
            return complex_series
        return _e(f._evaluated((x0,)))
    if cdir.is_extended_real is True:
        # the side of a real argument, 0 where it is 0 near the point (not SymPy's, which takes the sign of
        # arg.dir: sign(floor(x)) at 0 from the right was 1, where floor(x) is 0; sympy/sympy#32055 LF10)
        from sympy_extras.core.symbol import Dummy
        from sympy_extras.functions.elementary._series import moving_side
        t = Dummy('t', positive=True)
        moving = _e(arg0.subs(x, (Integer(1) if cdir == 0 else cdir) * t))
        side = moving_side(moving, t) if moving.is_extended_real is True else None
        if side is not None:
            return Integer(side)
    if x.is_positive is True or cdir == 1:
        # a complex argument vanishing at 0: sign(c*x**k)*sign(a/(c*x**k)), the second factor going to 1
        # (sign(x + I*x**2) was 1, sympy/sympy#32055 LS14)
        from sympy_extras.core.coreerrors import PoleError
        from sympy_extras.functions.elementary.complexes import sign
        try:
            c, k = arg0.leadterm(x, logx=logx)
        except (ValueError, NotImplementedError, PoleError):
            c, k = ZERO, ZERO
        if not c.has(x) and c.is_zero is False and k.is_extended_real is True:
            unit = _e((arg0 / (c * x**k)).expand().cancel())
            complex_series = _complex_sign(unit, Integer(1), x, n, logx)
            if complex_series is not None:
                return _e((sign(c) * complex_series).expand())
    # (SymPy's sign is 1 without a direction, for sign(-x) too)
    d = arg0.dir(x, cdir if cdir != 0 else Integer(1))
    return Integer(-1) if re(d).is_negative is True else Integer(1)


# PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:arg._eval_nseries
def _arg_rule(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    from sympy_extras.core.order import order
    if n <= 0:
        return order(Integer(1))
    return f._eval_as_leading_term(x, logx, cdir)


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:sinc._eval_nseries
def _sinc(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    from sympy_extras.functions.elementary.trigonometric import sin
    a = _arg(f)
    # SymPy rebinds x to the argument and expands in it: fixed, in x
    return _ns(sin(a) / a, x, n, logx)


# PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:gamma._eval_nseries
def _gamma(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    from sympy_extras.functions.combinatorial.factorials import rf
    from sympy_extras.functions.special.gamma_functions import gamma
    a = _arg(f)
    x0 = _limit0(a, x)
    if not (isinstance(x0, Integer) and x0 <= 0):
        return _generic(f, x, n, logx, cdir)
    t = a - x0
    return _ns(gamma(t + 1) / rf(a, -x0 + 1), x, n, logx)


# PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:loggamma._eval_nseries
def _loggamma(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    from sympy_extras.core.add import add
    from sympy_extras.functions.elementary.exponential import log
    from sympy_extras.functions.special.gamma_functions import loggamma
    z = _arg(f)
    x0 = _limit0(z, x)
    if isinstance(x0, Integer) and x0 <= 0:
        # not SymPy's, which takes log(gamma(z)) at 0 and nothing at the other poles: loggamma(z) is
        # loggamma(z + m + 1) - log(z) - ... - log(z + m) with the principal logarithms, and log(gamma(z)) is
        # another branch for a negative z (the limit of loggamma(-x) - loggamma(x) at 0 was I*pi, it is -I*pi)
        m = -int(x0)
        return _ns(loggamma(z + m + 1) - add(*[log(z + j) for j in range(m + 1)]), x, n, logx, cdir)
    return _generic(f, x, n, logx, cdir)


# own code: the recurrence of the polygamma functions (DLMF 5.5.2 and its derivatives, 5.15.5)
def _polygamma(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """``polygamma(k, z)`` at a pole ``-m`` as ``polygamma(k, z + m + 1) -
    (-1)**k*k!*sum(1/(z + j)**(k + 1), (j, 0, m))``."""
    from sympy_extras.core.add import add
    from sympy_extras.functions.combinatorial.factorials import factorial
    from sympy_extras.functions.special.gamma_functions import polygamma
    k, z = _arg(f), _arg(f, 1)
    x0 = _limit0(z, x)
    if not (isinstance(k, Integer) and k >= 0 and isinstance(x0, Integer) and x0 <= 0):
        return None
    m = -int(x0)
    poles = add(*[(z + j)**(-k - 1) for j in range(m + 1)])
    return _ns(polygamma(k, z + m + 1) - Integer(-1)**k*factorial(k)*poles, x, n, logx, cdir)


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:expint._eval_nseries
def _expint(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    from sympy_extras.core.add import add
    from sympy_extras.functions.combinatorial.factorials import factorial
    from sympy_extras.functions.elementary.complexes import unpolarify
    from sympy_extras.functions.elementary.exponential import exp, exp_polar
    from sympy_extras.functions.special.error_functions import Chi, Ei, Shi
    nu, z = _arg(f), _arg(f, 1)
    if _limit0(z, x).is_infinite is True:
        # not SymPy's: at an argument going to an infinity the expansion of the class, exp(-z)/z*sum((-1)**k
        # *(nu)_k/z**k); the rewriting below ends in Chi, which has none (PoleError for
        # expint(1, x).series(x, oo), sympy/sympy#31275 V307)
        return _generic(f, x, n, logx, cdir)
    if not nu.has(x) and _limit0(z, x).is_zero is True:
        # (at the branch point only, not SymPy's: next to the cut the rewriting is another branch, the limit of
        # expint(2, -2 + I*x) at 0 was -2.52 + 6.28*I, the function tends to -2.52 - 6.28*I)
        if nu == 1:
            # expint._eval_rewrite_as_Si
            return _ns(Shi(z) - Chi(z), x, n, logx, cdir)
        if isinstance(nu, Integer) and nu > 1:
            # expint._eval_rewrite_as_Ei, DLMF 8.19.7
            k_nu = int(nu)
            w = -unpolarify(z)
            e1 = -Ei(z * exp_polar(-I * pi)) - I * pi
            g = (w**(nu - 1) / factorial(nu - 1) * e1
                 + exp(w) / factorial(nu - 1) * add(*[factorial(Integer(k_nu - k - 2)) * w**k for k in range(k_nu - 1)]))
            return _ns(g, x, n, logx, cdir)
        if not isinstance(nu, Integer):
            return _expint_symbolic_order(nu, z, x, n, logx, cdir)
    return _generic(f, x, n, logx, cdir)


# own code: DLMF 8.19.10, expint(nu, z) = gamma(1 - nu)*z**(nu - 1) - sum((-z)**k/(k!*(1 - nu + k)))
def _expint_symbolic_order(nu: Expr, z: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    """``expint(nu, z)`` at ``z`` tending to 0 for an order which is not an
    integer. SymPy's generic expansion gave ``expint(nu, 0) - z*expint(nu
    - 1, 0) + ...`` (for ``nu = 1/3`` too), which lacks the term
    ``gamma(1 - nu)*z**(nu - 1)`` and is infinite for ``re(nu) < 1``. At
    an integer order the expansion has a logarithm at the power
    ``nu - 1``: an order not known to be no integer raises PoleError."""
    from sympy_extras.core.add import add
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.functions.combinatorial.factorials import factorial
    from sympy_extras.functions.elementary.integers import ceiling
    from sympy_extras.functions.special.gamma_functions import gamma
    if nu.is_integer is not False:
        raise PoleError('Cannot expand expint(%s, %s) around 0: an integer order has a logarithmic term' % (nu, z))
    try:
        _, ex = z.leadterm(x)
    except (ValueError, NotImplementedError):
        raise PoleError('Cannot expand expint(%s, %s) around 0' % (nu, z))
    if not (isinstance(ex, Rational) and ex > 0):
        raise PoleError('Cannot expand expint(%s, %s) around 0' % (nu, z))
    lead = z.as_leading_term(x, logx=logx, cdir=cdir)
    count = _int_of(ceiling(Integer(n) / ex)) + 1
    regular = add(*[-(-z)**k / (factorial(Integer(k)) * (1 - nu + k)) for k in range(count)])
    singular = gamma(1 - nu) * lead**(nu - 1) * _ns((z / lead)**(nu - 1), x, n, logx, cdir)
    return singular + _ns(regular, x, n, logx, cdir)


def _negative_on_the_side(z: Expr, x: Symbol, cdir: Expr) -> bool:
    """Whether ``z``, which tends to 0 with ``x``, is known to be negative
    for ``x`` near 0 on the side ``cdir``: ``-x`` from the right, with an
    ``x`` without assumptions (the limit of ``log(x) - Ei(-x) + (1 -
    exp(-x))/x`` at 0 had ``-I*pi``)."""
    from sympy_extras.core.symbol import Dummy
    if cdir.is_extended_real is not True or cdir.is_zero is not False:
        return False
    near = Dummy('h', positive=True)
    moved = _e(z.subs(x, cdir*near))
    if moved.is_extended_real is not True:
        return False
    return moved.as_leading_term(near).as_coeff_exponent(near)[0].is_negative is True


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:Ei._eval_nseries
def _ei(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    from sympy_extras.functions.special.error_functions import Chi, Shi
    z = _arg(f)
    if _is_zero(_limit0(z, x)):
        # Ei._eval_rewrite_as_Si; a polar argument is not negative here
        # (Chi takes its branch out: SymPy's -I*pi on x*exp_polar(I*pi), a
        # negative number for it, counts the branch twice and makes its
        # series of expint(2, x) complex)
        from sympy_extras.functions.elementary.complexes import PolarLift
        from sympy_extras.functions.elementary.exponential import ExpPolar
        polar = z.has(ExpPolar, PolarLift)
        c = z.as_leading_term(x, cdir=cdir).as_coeff_exponent(x)[0]
        # (not SymPy's: a real argument with a negative leading coefficient is negative near 0 too, where
        # Ei is real; Ei(sin(x)) from the left, -sin(x) on the positive dummy, had I*pi + EulerGamma +
        # log(-x) + ...)
        negative = (z.is_negative is True or (z.is_extended_real is True and c.is_negative is True)
                    or _negative_on_the_side(z, x, cdir)) and not polar
        if (not negative and not polar and c.is_extended_real is True and c.is_nonnegative is not True
                and c.is_negative is not True):
            # not SymPy's: a real coefficient whose sign is not known (a*x
            # with a real a). Ei is real on both half-lines, where Shi(z)
            # + Chi(z) has the I*pi of log(c) for a negative c: the
            # expansion is the one of a positive coefficient with Abs(c)
            # under the logarithm (the bug: the limit of Ei(a*x) - log(x)
            # at 0 was EulerGamma + log(a) for every real a, and
            # Integral((exp(a*x) - 1)/x, (x, 0, 1)) came out as Ei(a) -
            # log(a) - EulerGamma, off by I*pi for a < 0; SymPy 1.14 has
            # the same)
            from sympy_extras.functions.elementary.complexes import abs_
            from sympy_extras.functions.elementary.exponential import log
            return _ns(Shi(z) + Chi(z) - log(c) + log(abs_(c)), x, n, logx, cdir)
        g = Shi(z) + Chi(z) - I * pi if negative else Shi(z) + Chi(z)
        return _ns(g, x, n, logx, cdir)
    return _generic(f, x, n, logx, cdir)


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:TrigonometricIntegral._eval_nseries
def _trig_integral(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr,
                   trigfunc: Callable[[Expr], Expr]) -> Optional[Expr]:
    from sympy_extras.core.power import Pow
    from sympy_extras.functions.elementary.exponential import log
    if _e(_arg(f).subs(x, ZERO)) != 0:
        return _generic(f, x, n, logx, cdir)
    baseseries = _ns(trigfunc(x), x, n, logx)
    at_zero = trigfunc(ZERO) != 0
    if at_zero:
        baseseries -= 1

    def integrate_power(t: Basic, k: Basic) -> Basic:
        return _e(t)**_e(k) / _e(k)

    baseseries = _e(baseseries.replace(Pow, integrate_power, simultaneous=False))
    if at_zero:
        baseseries += EulerGamma + log(x)
    return _ns(_e(baseseries.subs(x, _arg(f))), x, n, logx, cdir)


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:li._eval_nseries
def _li(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    from sympy_extras.core.add import add
    from sympy_extras.functions.combinatorial.factorials import factorial
    from sympy_extras.functions.elementary.exponential import log
    z = _arg(f)
    # EulerGamma + log(log(z)) + sum(log(z)**k/(k*k!)) is a series in log(z):
    # its truncation is an expansion only where log(z) tends to 0. SymPy
    # returns it at any point: at z = 0, where li(z) is z/log(z) + ... and
    # has no expansion in powers of z and log(z), the function is kept.
    z0 = _limit0(z, x)
    if z0.is_Number and z0 == 1:
        # not SymPy's: as many terms as log(z) ~ x**m needs to reach x**n, and the order term of the
        # first one left out (SymPy takes n terms whatever m is: li(1 + x**(2/3)) had the term -x**2/24
        # of log(z)**2 and lacked x**2/18 of log(z)**3, with O(x**3))
        from sympy_extras.core.add import _ceiling_int
        from sympy_extras.core.order import order
        try:
            m = log(z).leadterm(x)[1]
        except (ValueError, NotImplementedError):
            return f
        if not (isinstance(m, Rational) and m > 0):
            return f
        terms = max(n, _ceiling_int(Integer(n) / m))
        s = [log(z)**k / (factorial(Integer(k)) * k) for k in range(1, terms)]
        # li(z) = Ei(log(z)) is real on (0, 1), where log(z) < 0: log(-log(z)) there (not SymPy's, which
        # had li(1 - x) = I*pi + EulerGamma + log(x) + ...)
        loglog = log(log(z))
        from sympy_extras.core.symbol import Dummy
        # (log(x) < 0 near 0 in the coefficient: li(1 + x*log(x)))
        minus_log = Dummy('L', positive=True)
        c = log(z).as_leading_term(x, cdir=cdir).subs(log(x), -minus_log).as_coeff_exponent(x)[0]
        if z.is_extended_real is True and c.is_negative is True or _negative_on_the_side(z - 1, x, cdir):
            loglog = log(-log(z))
        return _ns(EulerGamma + loglog + add(*s), x, n, logx, cdir) + order(log(z)**terms, x)
    if z0.is_finite is False and not isinstance(z0, ComplexInfinity):
        # not SymPy's (the function itself): li(z) = Ei(log(z)) at an infinite argument, on the scale of log(z)
        from sympy_extras.functions._asymptotic_rules import li_at_infinity
        found = li_at_infinity(z, z0, n, x)
        if found is not None:
            return found
    if z0.is_zero is True or z0.is_finite is not True:
        return f
    return _generic(f, x, n, logx, cdir)


# PORTED FROM SYMPY: sympy/functions/special/error_functions.py:Li._eval_nseries
def _offset_li(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    from sympy_extras.functions.special.error_functions import li
    return _ns(li(_arg(f)) - li(Integer(2)), x, n, logx)


# PORTED FROM SYMPY: sympy/functions/special/singularity_functions.py:SingularityFunction._eval_nseries
def _singularity(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    from sympy_extras.functions._leading_terms import singularity_positive
    z, a, p = _arg(f), _arg(f, 1), _arg(f, 2)
    if p.is_negative is True and p.is_integer is True:
        return ZERO
    if not singularity_positive(f, x, cdir):
        return ZERO
    # (SymPy passes the exponent as the order, its n is rebound)
    return Integer(1) if p.is_zero is True else _ns((z - a)**p, x, n, logx, cdir)


# PORTED FROM SYMPY: sympy/functions/special/elliptic_integrals.py:elliptic_k._eval_nseries and elliptic_e._eval_nseries
def _elliptic(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr, first: Rational) -> Optional[Expr]:
    from sympy_extras.functions.special.hyper import hyper
    from sympy_extras.simplify.hyperexpand import hyperexpand
    if len(f.args) != 1:
        return _generic(f, x, n, logx, cdir)
    m = _arg(f)
    g = pi / 2 * hyper([first, Rational(1, 2)], [Integer(1)], m)
    return hyperexpand(_ns(g, x, n, logx))


def _re_negative(cdir: Expr) -> bool:
    from sympy_extras.functions.elementary.complexes import re
    return re(cdir).is_negative is True


def _limit_dir(e: Expr, x: Symbol, cdir: Expr) -> Expr:
    from sympy_extras.core.limits import limit
    return limit(e, x, ZERO, '-' if _re_negative(cdir) else '+')


# PORTED FROM SYMPY: sympy/functions/elementary/integers.py:floor._eval_nseries and ceiling._eval_nseries
def _round(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr, up: bool) -> Optional[Expr]:
    from sympy_extras.core.accumbounds import AccumBounds
    from sympy_extras.core.numbers import NaN
    from sympy_extras.core.order import order
    arg = _arg(f)
    arg0 = _e(arg.subs(x, ZERO))
    r = _e(f.subs(x, ZERO))
    if isinstance(arg0, NaN):
        arg0 = _limit_dir(arg, x, cdir)
        r = _e(f._evaluated((arg0,)))
    if arg0.is_infinite is True:
        s = _ns(arg, x, n, logx, cdir)
        if n <= 0:
            return s + order(Integer(1), (x, ZERO))
        return s + (AccumBounds(ZERO, Integer(1)) if up else AccumBounds(Integer(-1), ZERO))
    if cdir.is_extended_real is True and (arg0 == r or arg0.free_symbols):
        # the side of each part of the argument (not SymPy's arg.dir, which never ends for exp(-1/x) and takes a
        # complex direction for a real sign; sympy/sympy#32055 LG21, LF15)
        from sympy_extras.functions.elementary._series import rounded_one_sided
        found = rounded_one_sided(r, arg, arg0, x, cdir, up)
        if found is None:
            raise NotImplementedError('Not sure of the side from which %s tends to %s' % (arg, arg0))
        return found
    if arg0 == r:
        ndir = arg.dir(x, cdir if cdir != 0 else Integer(1))
        if ndir.is_negative is True:
            return r if up else r - 1
        if ndir.is_positive is True:
            return r + 1 if up else r
        raise NotImplementedError('Not sure of sign of %s' % ndir)
    return r


# PORTED FROM SYMPY: sympy/functions/elementary/integers.py:frac._eval_nseries
def _frac(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    from sympy_extras.core.accumbounds import AccumBounds
    from sympy_extras.core.order import order
    arg = _arg(f)
    arg0 = _e(arg.subs(x, ZERO))
    r = _e(f.subs(x, ZERO))
    if arg0.is_infinite is True:
        if n <= 0:
            return order(Integer(1), (x, ZERO))
        return AccumBounds(ZERO, Integer(1)) + order(x**n, (x, ZERO))
    res = _ns(arg - arg0, x, n, logx, cdir)
    if r.is_zero is True:
        if cdir.is_extended_real is True:
            from sympy_extras.core.symbol import Dummy
            from sympy_extras.functions.elementary._series import moving_side
            t = Dummy('t', positive=True)
            moving = _e((arg - arg0).subs(x, (Integer(1) if cdir == 0 else cdir) * t))
            side = moving_side(moving, t) if moving.is_extended_real is True else None
            if side is not None:
                return res + (Integer(1) if side == -1 else ZERO)
        ndir = arg.dir(x, cdir if cdir != 0 else Integer(1))
        return res + (Integer(1) if ndir.is_negative is True else ZERO)
    return res + r


# PORTED FROM SYMPY: sympy/functions/special/zeta_functions.py:polylog._eval_nseries
def _polylog(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    from sympy_extras.core.add import add
    from sympy_extras.core.numbers import NaN
    from sympy_extras.core.order import order
    from sympy_extras.functions.elementary.integers import ceiling
    nu, z = _arg(f), _arg(f, 1)
    z0 = _e(z.subs(x, ZERO))
    if isinstance(z0, NaN):
        z0 = _limit_dir(z, x, cdir)
    if z0.is_zero is True:
        # for powers below 1 the number of terms is computed apart, to avoid
        # repeated calls of _eval_nseries with a wrong n
        try:
            _, ex = z.leadterm(x)
        except (ValueError, NotImplementedError):
            return f
        if ex.is_positive is True:
            newn = ceiling(Integer(n) / ex)
            assert isinstance(newn, Integer)
            o = order(x**n, x)
            r = _ns(z, x, n, logx, cdir).removeO()
            if r.is_Number and r == 0:
                return o
            term = r
            terms = [term]
            for k in range(2, int(newn)):
                term = term * r
                terms.append(term / Integer(k)**nu)
            return add(*terms) + o
    return _generic(f, x, n, logx, cdir)


# own code: DLMF 8.7.1, lowergamma(a, z) = z**a*sum((-z)**k/(k!*(a + k)))
def _lowergamma(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """``lowergamma(a, z)`` at an argument ``z`` tending to 0, ``a`` free
    of ``x`` and not a pole (SymPy's generic expansion by derivatives
    gave ``0**(a - 1)*x``, and PoleError for a number ``a``)."""
    from sympy_extras.core.add import add
    from sympy_extras.core.numbers import NaN
    from sympy_extras.functions.combinatorial.factorials import factorial
    from sympy_extras.functions.elementary.integers import ceiling
    a, z = _arg(f), _arg(f, 1)
    if a.has(x):
        return None
    z0 = _e(z.subs(x, ZERO))
    if isinstance(z0, NaN):
        z0 = _limit_dir(z, x, cdir)
    if z0.is_zero is not True:
        return None
    if a.is_integer is True and a.is_nonpositive is True:
        return None
    try:
        _, ex = z.leadterm(x)
    except (ValueError, NotImplementedError):
        return None
    if not (isinstance(ex, Rational) and ex > 0):
        return None
    # z**a = lead**a*(z/lead)**a, the second factor a power series; the
    # series of the rest to the order of the whole (for a rational a)
    lead = z.as_leading_term(x, logx=logx, cdir=cdir)
    shifted = n
    if isinstance(a, Rational):
        shifted = max(_int_of(ceiling(Integer(n) - ex * a)), 1)
    count = _int_of(ceiling(Integer(shifted) / ex)) + 1
    terms = add(*[(-z)**k / (factorial(Integer(k)) * (a + k)) for k in range(count)])
    series = lead**a * _ns((z / lead)**a * terms, x, shifted, logx, cdir)
    if isinstance(a, Rational):
        # (the order distributed and cut at x**n: the series of gamma(a) - lowergamma(a, x) lost its terms after
        # the first with the order inside the product)
        from sympy_extras.core.function import expand_mul
        from sympy_extras.core.order import order
        return expand_mul(series) + order(x**n, x)
    return series


# own code: DLMF 8.2.3 and 8.4.13, uppergamma(a, z) = gamma(a) - lowergamma(a, z),
# uppergamma(-m, z) = z**(-m)*expint(m + 1, z)
def _uppergamma(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """``uppergamma(a, z)`` at an argument ``z`` tending to 0, ``a`` free
    of ``x`` (PoleError before); ``None`` for an ``a`` which may be a
    pole of ``gamma`` without being known to be one."""
    from sympy_extras.core.numbers import NaN
    from sympy_extras.functions.special.error_functions import expint
    from sympy_extras.functions.special.gamma_functions import gamma, lowergamma
    a, z = _arg(f), _arg(f, 1)
    if a.has(x):
        return None
    z0 = _e(z.subs(x, ZERO))
    if isinstance(z0, NaN):
        z0 = _limit_dir(z, x, cdir)
    if z0.is_zero is not True:
        return None
    if isinstance(a, Integer) and a <= 0:
        return _ns(z**a * expint(1 - a, z), x, n, logx, cdir)
    if not (a.is_integer is False or a.is_positive is True):
        return None
    return _ns(gamma(a) - lowergamma(a, z), x, n, logx, cdir)


def _mexpand(e: Expr) -> Expr:
    """SymPy's ``_mexpand``: one pass of ``expand_mul(expand_multinomial(e))``."""
    from sympy_extras.core.function import expand_mul, expand_multinomial
    return expand_mul(expand_multinomial(e))


def _truncate(e: Expr, o: Expr) -> Expr:
    """``(_mexpand(e) + o).removeO()``: the terms below the order."""
    return (_mexpand(e) + o).removeO()


def _int_of(e: Expr) -> int:
    """An integer of SymPy's code (``range(nu)``, ``nu > 0``): SymPy fails
    on a symbolic one."""
    if not isinstance(e, Integer):
        raise TypeError('cannot determine truth value of Relational %s > 0' % (e,))
    return int(e)


def _bessel_head(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr
                 ) -> Optional[tuple[Expr, Expr, Expr, int]]:
    """``nu, z``, the exponent of the leading term of ``z`` and SymPy's
    ``newn``; None when the leading term is not known."""
    from sympy_extras.functions.elementary.integers import ceiling
    nu, z = _arg(f), _arg(f, 1)
    try:
        _, ex = z.leadterm(x)
    except (ValueError, NotImplementedError):
        return None
    newn = ceiling(Integer(n) / ex) if ex.is_positive is True else Integer(0)
    return nu, z, ex, _int_of(newn) if ex.is_positive is True else 0


def _is_monomial(z: Expr, x: Symbol) -> bool:
    """Whether ``z`` is its own leading term in ``x`` (``c*x**e``)."""
    from sympy_extras.core.function import expand_mul
    try:
        lead = z.as_leading_term(x)
    except (ValueError, NotImplementedError):
        return False
    return expand_mul(z - lead).is_zero is True


def _bessel_composed(f: Expr, nu: Expr, z: Expr, newn: int, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr,
                     with_log: bool) -> Expr:
    """The series of a Bessel function of an argument ``z`` which is not a
    monomial in ``x`` (``sin(x)``, ``x + x**2``): the series in the
    argument itself, in which ``z`` is put and expanded.

    SymPy puts the series of ``z/2`` truncated at ``O(x**n)`` into
    ``r**nu``, ``r**(-nu)`` and into the powers of ``t = r**2``, which
    loses the terms of ``r`` that a negative or fractional power needs:
    ``bessely(1, sin(x))`` misses ``x**3/(60*pi)`` there and
    ``bessely(2, sin(x)**2)`` is ``-4/(pi*x**4) + O(x**4*log(x))``."""
    from sympy_extras.core.function import Application
    from sympy_extras.core.order import order
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.functions.elementary.exponential import log
    assert isinstance(f, Application)
    t = Dummy('t')
    inner = _ns(f._rebuilt([nu, t]), t, newn, None, Integer(1)).removeO()
    body = _ns(_e(inner.subs(t, z)), x, n, logx, cdir).removeO()
    bound = x**n * log(x) if with_log and logx is None else x**n
    return body + order(bound, x)


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:besselj._eval_nseries and besseli._eval_nseries
def _bessel_ji(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr, modified: bool) -> Optional[Expr]:
    """The power series (functions.wolfram.com BesselJ and BesselI
    06/01/04/01/01/0003)."""
    from sympy_extras.core.add import add
    from sympy_extras.core.order import order
    from sympy_extras.functions.elementary.integers import ceiling
    from sympy_extras.functions.special.gamma_functions import gamma
    head = _bessel_head(f, x, n, logx, cdir)
    if head is None:
        return f
    nu, z, ex, newn = head
    if ex.is_positive is not True:
        return _generic(f, x, n, logx, cdir)
    if not _is_monomial(z, x):
        return _bessel_composed(f, nu, z, newn, x, n, logx, cdir, False)
    o = order(x**n, x)
    # the monomial itself, and its square, are not truncated at O(x**n) as
    # in SymPy: besselj(0, x**5) is 1 + O(x**4), not O(x**4), and a negative
    # order needs the powers of t beyond x**n
    r = z / 2
    t = _mexpand(r**2)
    term = r**nu / gamma(nu + 1)
    s = [term]
    count = (newn + 1) // 2
    if nu.is_negative is True:
        # the terms are r**(nu + 2*k): more of them lie below x**n (SymPy
        # stops at newn/2 whatever the order: besselj(-1/2, x) to O(x**4)
        # misses the term in x**(7/2) there)
        count = max(count, (_int_of(ceiling(Integer(n) / ex - nu)) + 1) // 2)
    for k in range(1, count):
        term = term * ((t if modified else -t) / (k * (nu + k)))
        term = _truncate(term, o)
        s.append(term)
    return add(*s) + o


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:bessely._eval_nseries
def _bessel_y(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """The series for an integer order (functions.wolfram.com BesselY
    06/01/04/01/02/0008)."""
    from sympy_extras.core.add import add
    from sympy_extras.core.order import order
    from sympy_extras.functions.combinatorial.factorials import factorial
    from sympy_extras.functions.elementary.exponential import log
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    from sympy_extras.functions.special.bessel import besselj
    from sympy_extras.functions.special.gamma_functions import digamma
    head = _bessel_head(f, x, n, logx, cdir)
    if head is None:
        return f
    nu, z, ex, newn = head
    if ex.is_positive is True and nu.is_integer is False:
        # (not SymPy's, which has no expansion: DLMF 10.2.3)
        both = cos(pi * nu) * besselj(nu, z) - besselj(-nu, z)
        return _ns(both / sin(pi * nu), x, n, logx, cdir)
    if ex.is_positive is True and nu.is_integer is None:
        # the node bessely(nu, 0) counted as finite: x*bessely(nu, x) tended to 0 for every nu
        raise NotImplementedError('bessely expansion is only implemented for a known kind of order')
    if not (ex.is_positive is True and nu.is_integer is True):
        return _generic(f, x, n, logx, cdir)
    if not _is_monomial(z, x):
        return _bessel_composed(f, nu, z, newn, x, n, logx, cdir, True)
    bn = besselj(nu, z)
    a = _ns((2 / pi) * log(z / 2) * bn, x, n, logx, cdir)
    b: list[Expr] = []
    c: list[Expr] = []
    o = order(x**n, x)
    # neither the monomial nor its square truncated at O(x**n) (SymPy:
    # bessely(2, x) to O(x**2) loses its term -1/pi, to O(x) all of them)
    r = z / 2
    t = _mexpand(r**2)
    k_nu = _int_of(nu)
    if k_nu > 0:
        term = r**(-nu) * factorial(nu - 1) / pi
        b.append(term)
        for k in range(1, k_nu):
            denom = (k_nu - k) * k
            term = term * (t / k if denom == 0 else t / denom)
            term = _truncate(term, o)
            b.append(term)
    p = r**nu / (pi * factorial(nu))
    term = p * (digamma(nu + 1) - EulerGamma)
    c.append(term)
    for k in range(1, (newn + 1) // 2):
        p = p * (-t / (k * (k + nu)))
        p = _truncate(p, o)
        term = p * (digamma(k + nu + 1) + digamma(Integer(k + 1)))
        c.append(term)
    return a - add(*b) - add(*c)  # the order term comes from a


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:besselk._eval_nseries
def _bessel_k(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """The series for an integer order (functions.wolfram.com BesselK
    06/01/04/01/02/0008) and a noninteger one (06/01/04/01/01/0003)."""
    from sympy_extras.core.add import add
    from sympy_extras.core.order import order
    from sympy_extras.functions.combinatorial.factorials import factorial, rf
    from sympy_extras.functions.elementary.exponential import log
    from sympy_extras.functions.elementary.integers import ceiling
    from sympy_extras.functions.special.bessel import besseli
    from sympy_extras.functions.special.gamma_functions import digamma, gamma
    head = _bessel_head(f, x, n, logx, cdir)
    if head is None:
        return f
    nu, z, ex, newn = head
    if ex.is_positive is not True:
        return _generic(f, x, n, logx, cdir)
    if not _is_monomial(z, x):
        if nu.is_integer is True or nu.is_noninteger is True:
            return _bessel_composed(f, nu, z, newn, x, n, logx, cdir, nu.is_integer is True)
        raise NotImplementedError('besselk expansion is only implemented for real order')
    r = z / 2
    o = order(x**n, x)
    if nu.is_integer is True:
        bn = besseli(nu, z)
        a = _ns(Integer(-1)**(nu - 1) * log(z / 2) * bn, x, n, logx, cdir)
        b: list[Expr] = []
        c: list[Expr] = []
        t = _mexpand(r**2)
        k_nu = _int_of(nu)
        if k_nu > 0:
            term = r**(-nu) * factorial(nu - 1) / 2
            b.append(term)
            for k in range(1, k_nu):
                term = term * (t / ((k - k_nu) * k))
                term = _truncate(term, o)
                b.append(term)
        p = r**nu * Integer(-1)**nu / (2 * factorial(nu))
        term = p * (digamma(nu + 1) - EulerGamma)
        c.append(term)
        for k in range(1, (newn + 1) // 2):
            p = p * (t / (k * (k + nu)))
            p = _truncate(p, o)
            term = p * (digamma(k + nu + 1) + digamma(Integer(k + 1)))
            c.append(term)
        return a + add(*b) + add(*c) + o
    if nu.is_noninteger is True:
        # the terms are r**(2*k - nu) and r**(2*k + nu), of the orders
        # (2*k -+ nu)*ex in x (SymPy divides nu by ex too, and loses terms
        # of besselk(5/2, x**2))
        newn_a = _int_of(ceiling(Integer(n) / ex + nu))
        newn_b = _int_of(ceiling(Integer(n) / ex - nu))
        terms_a = [_mexpand(gamma(nu) * r**(2 * k - nu) / (2 * rf(1 - nu, Integer(k)) * factorial(Integer(k))))
                   for k in range((newn_a + 1) // 2)]
        terms_b = [_mexpand(gamma(-nu) * r**(2 * k + nu) / (2 * rf(nu + 1, Integer(k)) * factorial(Integer(k))))
                   for k in range((newn_b + 1) // 2)]
        return add(*terms_a) + add(*terms_b) + o
    raise NotImplementedError('besselk expansion is only implemented for real order')


def _trig(name: str) -> Callable[[Expr], Expr]:
    from sympy_extras.functions.elementary.hyperbolic import cosh, sinh
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    table: dict[str, Callable[[Expr], Expr]] = {'SiNode': sin, 'CiNode': cos, 'ShiNode': sinh, 'ChiNode': cosh}
    return table[name]


# own code: the beta function at a pole of gamma (DLMF 5.12.1)
def _beta(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """``beta(a, b) = gamma(a)*gamma(b)/gamma(a + b)`` where ``a``, ``b`` or
    ``a + b`` tends to ``0, -1, ...`` (SymPy: PoleError, as for ``beta(x,
    2)`` at 0, which is ``1/x - 1 + ...``); ``None`` elsewhere."""
    from sympy_extras.functions._leading_terms import _at_a_pole
    from sympy_extras.functions.special.gamma_functions import gamma
    a, b = _arg(f), _arg(f, len(f.args) - 1)
    if not any(_at_a_pole(e, x, cdir) for e in (a, b, a + b)):
        return None
    from sympy_extras.core.function import expand
    found = _ns(gamma(a) * gamma(b) / gamma(a + b), x, n, logx, cdir)
    o = found.getO()
    # (the coefficients of the product of three series, expanded: x*((1 - EulerGamma)**2 - EulerGamma*(-1 +
    # EulerGamma) + EulerGamma) is x)
    return expand(found.removeO()) + (o if o is not None else Integer(0))


# own code: the Taylor series next to a branch cut, from the side whose value the function does not take on it
#: the cuts of the functions: the index of the argument, the ends of the cut (``None`` for an infinite end) and
#: the side whose value the function takes on it (1 from above, -1 from below, 0 the mean of both, which is real)
_CUTS: dict[str, tuple[tuple[int, Optional[Expr], Optional[Expr], int], ...]] = {
    'EiNode': ((0, None, ZERO, 0),), 'LiNode': ((0, None, ZERO, 1), (0, ZERO, Integer(1), 0)),
    'LogGamma': ((0, None, ZERO, 1),), 'Expint': ((1, None, ZERO, 1),), 'LowerGamma': ((1, None, ZERO, 1),),
    'UpperGamma': ((1, None, ZERO, 1),), 'CiNode': ((0, None, ZERO, 1),), 'ChiNode': ((0, None, ZERO, 1),),
    'Zeta': ((1, None, ZERO, 1),), 'PolyLog': ((1, Integer(1), None, -1),), 'LerchPhi': ((0, Integer(1), None, -1),),
}


def beside_cut(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """The series of ``f`` where its argument tends to an inner point of
    its cut from the side whose value ``f`` does not take there (``None``
    elsewhere): the generic expansion is the one of the side taken,
    through the value at the point (``Ei(-1 + I*x)`` had the constant
    ``Ei(-1)``, which is real, for ``Ei(-1) + I*pi``, ``polylog(2, 2 +
    I*x)`` that of ``polylog(2, 2 - I*x)``). By Schwarz' reflection
    ``f(conjugate(z)) = conjugate(f(z))``, the other parameters real,
    from the series of the other side; for a function which takes the
    mean of both sides (``Ei``, ``li`` on ``(0, 1)``) the jump ``I*pi``
    is added (DLMF 6.2.6, 6.2.8)."""
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.functions.elementary._series import approach_side
    from sympy_extras.functions.elementary.complexes import conjugate, im
    args = [_e(a) for a in f.args]
    for index, low, high, convention in _CUTS.get(type(f).__name__, ()):
        if index >= len(args):
            continue
        z = args[index]
        if not z.has(x) or any(a.has(x) or a.is_extended_real is not True for j, a in enumerate(args) if j != index):
            continue
        # (the value at 0 first, the limit only where it is undefined: this runs at every expansion of the
        # functions)
        z0 = _e(z.subs(x, ZERO))
        if isinstance(z0, NaN):
            z0 = _limit_dir(z, x, cdir)
        if not (z0.is_number and z0.is_extended_real is True and z0.is_finite is True
                and (low is None or (z0 - low).is_positive is True)
                and (high is None or (high - z0).is_positive is True)):
            continue
        side = approach_side(z, x, cdir, im)
        if side is None or side == 0 or side == convention:
            return None
        if convention == 0:
            mean = _generic(f, x, n, logx, cdir)
            return None if mean is None else mean + side*I*pi
        t = Dummy('t', positive=True)
        reflected_args = list(args)
        reflected_args[index] = _e(conjugate(_e(z.subs(x, t))).subs(t, x))
        series = _ns(_e(f._evaluated(tuple(reflected_args))), x, n, logx, cdir)
        o = series.getO()
        body = series.removeO()
        back: dict[Basic, Basic] = {t: x}
        moved: dict[Basic, Basic] = {x: t}
        if logx is not None:
            # (logx stands for log(x), real)
            real_log = Dummy('L', real=True)
            moved[logx] = real_log
            back[real_log] = logx
        conjugated = _e(conjugate(_e(body.subs(moved))).subs(back))
        return conjugated if o is None else conjugated + o
    return None


def _with_cuts(rule: Rule) -> Rule:
    def checked(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
        found = beside_cut(f, x, n, logx, cdir)
        return found if found is not None else rule(f, x, n, logx, cdir)
    return checked


def _no_rule(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    return None


def rules() -> dict[str, Rule]:
    """The series rules by class name."""
    found: dict[str, Rule] = {
        'LambertW': _lambertw, 'Abs': _abs, 'Sign': _sign, 'Arg': _arg_rule, 'Sinc': _sinc,
        'Factorial': _factorial, 'Gamma': _gamma, 'LogGamma': _loggamma, 'PolyGamma': _polygamma, 'Expint': _expint, 'EiNode': _ei,
        'LiNode': _li, 'OffsetLiNode': _offset_li, 'SingularityFunctionNode': _singularity,
        'EllipticK': lambda f, x, n, logx, cdir: _elliptic(f, x, n, logx, cdir, Rational(1, 2)),
        'EllipticE': lambda f, x, n, logx, cdir: _elliptic(f, x, n, logx, cdir, Rational(-1, 2)),
        'Floor': lambda f, x, n, logx, cdir: _round(f, x, n, logx, cdir, False),
        'Ceiling': lambda f, x, n, logx, cdir: _round(f, x, n, logx, cdir, True),
        'Frac': _frac, 'PolyLog': _polylog, 'LowerGamma': _lowergamma, 'UpperGamma': _uppergamma,
        'BesselJ': lambda f, x, n, logx, cdir: _bessel_ji(f, x, n, logx, cdir, False),
        'BesselI': lambda f, x, n, logx, cdir: _bessel_ji(f, x, n, logx, cdir, True),
        'BesselY': _bessel_y, 'BesselK': _bessel_k, 'Beta': _beta,
    }
    for name in ('SiNode', 'CiNode', 'ShiNode', 'ChiNode'):
        found[name] = _trig_integral_rule(_trig(name))
    for name in _CUTS:
        found[name] = _with_cuts(found.get(name, _no_rule))
    return found


def _trig_integral_rule(trigfunc: Callable[[Expr], Expr]) -> Rule:
    def rule(f: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
        return _trig_integral(f, x, n, logx, cdir, trigfunc)
    return rule
