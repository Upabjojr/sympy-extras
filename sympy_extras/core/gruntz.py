"""Limits by Gruntz's algorithm: ``gruntz``, ``limitinf``, ``mrv``.

The limit of ``e`` at infinity is found from its most rapidly varying
subexpressions (the ``mrv`` set, exponentials compared by the limits of
the quotients of their logarithms): they are rewritten as powers of a
single one ``w`` going to zero, and the leading term ``c0*w**e0`` of the
series in ``w`` decides (``e0 > 0``: the limit is 0, ``e0 < 0``: infinite
with the sign of ``c0``, ``e0 = 0``: the limit of ``c0``, recursively).
The functions are first rewritten in their tractable form (exponentials
and logarithms).

References
==========

.. [1] D. Gruntz, *On Computing Limits in a Symbolic Manipulation
       System*, PhD thesis, ETH Zurich, 1996.
.. [2] SymPy Development Team, *SymPy documentation: Gruntz algorithm*,
       https://docs.sympy.org/latest/modules/series/series.html
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/series/gruntz.py (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; SubsSet is a class with an ordered mapping rather than
# a dict subclass; sign returns an expression.
# ---------------------------------------------------------------------
from __future__ import annotations

from functools import reduce
from typing import Optional

from .add import Add
from .basic import Basic
from .cache import cacheit
from .coreerrors import NoLeadingTerm, PoleError
from .expr import Expr, as_expr, factors_of
from .function import AppliedUndef, Application, Derivative
from .intfunc import ilcm
from .mul import Mul, mul
from .numbers import I, Integer, Rational, nan, oo, pi, zoo
from .power import Pow
from .symbol import Dummy, Symbol, Wild

__all__ = ['gruntz', 'limitinf', 'mrv', 'mrv_leadterm', 'sign', 'compare', 'SubsSet']


def _exp(e: Expr) -> Expr:
    from sympy_extras.functions.elementary.exponential import exp
    return exp(e)


def _log(e: Expr) -> Expr:
    from sympy_extras.functions.elementary.exponential import log
    return log(e)


def _is_exp(e: Basic) -> bool:
    from sympy_extras.functions.elementary.exponential import Exp
    from .numbers import Exp1
    return isinstance(e, Exp) or (isinstance(e, Pow) and isinstance(e.base, Exp1))


def _exponent(e: Expr) -> Expr:
    """The exponent of ``exp(a)`` (or of ``E**a``)."""
    from sympy_extras.functions.elementary.exponential import Exp
    if isinstance(e, Exp):
        return e.args[0]
    if isinstance(e, Pow):
        return e.exp
    raise TypeError("an exponential is expected, got %s" % (e,))


def _is_number(e: Expr, value: int) -> bool:
    return e.is_Number and e == value


# PORTED FROM SYMPY: sympy/series/gruntz.py:compare
def compare(a: Expr, b: Expr, x: Symbol) -> str:
    """``'<'``, ``'='`` or ``'>'``: the growth of ``a`` against ``b`` (by
    the limit of ``log(a)/log(b)``)."""
    la = _exponent(a) if _is_exp(a) else _log(a)
    lb = _exponent(b) if _is_exp(b) else _log(b)
    c = limitinf(la / lb, x)
    if _is_number(c, 0):
        return "<"
    if c.is_infinite is True:
        return ">"
    return "="


# PORTED FROM SYMPY: sympy/series/gruntz.py:SubsSet
class SubsSet:
    """The mrv set: the most rapidly varying subexpressions, each with the
    dummy replacing it (in insertion order), and the rewrites of the
    dummies of exponentials (``rewrites``)."""

    __slots__ = ('_items', 'rewrites')

    def __init__(self) -> None:
        self._items: dict[Expr, Dummy] = {}
        self.rewrites: dict[Dummy, Expr] = {}

    def __repr__(self) -> str:
        return repr(self._items) + ', ' + repr(self.rewrites)

    def get(self, key: Expr) -> Dummy:
        """The dummy of ``key``, created when missing (SymPy's
        ``__getitem__``)."""
        if key not in self._items:
            self._items[key] = Dummy()
        return self._items[key]

    def set(self, key: Expr, var: Dummy) -> None:
        self._items[key] = var

    def items(self) -> list[tuple[Expr, Dummy]]:
        return list(self._items.items())

    def keys(self) -> list[Expr]:
        return list(self._items)

    def __contains__(self, key: Expr) -> bool:
        return key in self._items

    def __len__(self) -> int:
        return len(self._items)

    def is_empty(self) -> bool:
        return not self._items

    def do_subs(self, e: Expr) -> Expr:
        """``e`` with the dummies replaced by their expressions."""
        for expr, var in self._items.items():
            rule: dict[Basic, Basic] = {var: expr}
            e = e.xreplace(rule)
        return e

    def meets(self, s2: SubsSet) -> bool:
        """Whether the two sets have a common expression."""
        return bool(set(self._items).intersection(s2._items))

    def union(self, s2: SubsSet, exps: Optional[Expr] = None) -> tuple[SubsSet, Optional[Expr]]:
        """The union, with the dummies of ``s2`` for the common expressions
        replaced in ``exps`` and in the rewrites."""
        res = self.copy()
        tr: dict[Basic, Basic] = {}
        for expr, var in s2._items.items():
            if expr in self._items:
                if exps is not None:
                    rule: dict[Basic, Basic] = {var: res.get(expr)}
                    exps = exps.xreplace(rule)
                tr[var] = res.get(expr)
            else:
                res._items[expr] = var
        for var, rewr in s2.rewrites.items():
            res.rewrites[var] = rewr.xreplace(tr)
        return res, exps

    def copy(self) -> SubsSet:
        r = SubsSet()
        r.rewrites = dict(self.rewrites)
        for expr, var in self._items.items():
            r._items[expr] = var
        return r


def _grows_beyond_its_argument(e: Application, x: Symbol) -> bool:
    """Whether ``e`` is a function without a tractable form which, at a
    first argument going to an infinity, varies faster than any power of
    it: ``mrv`` puts a function in the comparability class of its
    argument, which is wrong for these (not SymPy's: SymPy's limit of
    ``bernoulli(2*k)/factorial(2*k)`` at ``oo`` is 0, sympy/sympy#6909;
    ``bell(k)*exp(-k)`` and ``subfactorial(k)/factorial(k)`` were 0 too,
    not ``oo`` and ``exp(-1)``). The Airy functions at an argument going
    to ``oo`` are rewritten with their helpers first; one left here has a
    complex argument. ``mrv`` raises ``PoleError`` for them, as for a
    function without an asymptotic series."""
    from sympy_extras.functions.combinatorial.factorials import Subfactorial
    from sympy_extras.functions.combinatorial.numbers import (Andre, Bell, Bernoulli, Euler, Genocchi, Lucas, Motzkin,
                                                              Partition, Tribonacci)
    from sympy_extras.functions.special.bessel import AiryAi, AiryAiPrime, AiryBi, AiryBiPrime
    fast = (Andre, Bell, Bernoulli, Euler, Genocchi, Lucas, Motzkin, Partition, Tribonacci, Subfactorial,
            AiryAi, AiryAiPrime, AiryBi, AiryBiPrime)
    if not isinstance(e, fast) or not e.args:
        return False
    first = e.args[0]
    if not isinstance(first, Expr) or not first.has(x):
        return False
    limit_of_first = limitinf(first, x)
    if isinstance(e, (AiryAi, AiryAiPrime, AiryBi, AiryBiPrime)):
        # at -oo they oscillate with a decaying amplitude, as sin and cos, which Gruntz's algorithm leaves alone
        from .numbers import Infinity
        return isinstance(limit_of_first, Infinity)
    return limit_of_first.is_infinite is True


def _limit_of_argument(argument: Basic, x: Symbol) -> Optional[Expr]:
    """The limit of an argument with ``x`` at ``oo``; ``None`` for an
    argument without ``x`` or whose limit is not found."""
    if not isinstance(argument, Expr) or not argument.has(x):
        return None
    try:
        return limitinf(argument, x)
    except (NotImplementedError, PoleError, ValueError):
        return None


def _off_its_asymptotics(e: Application, x: Symbol) -> bool:
    """Whether ``e`` is a function which, at an argument going to an
    infinity there, is not of the comparability class of the argument
    (``mrv`` puts a function without a tractable form in it): not SymPy's,
    which gave wrong limits for them (``x*exp(-x/sqrt(2))*ber(0, x)``,
    ``exp(-x)*sqrt(x)*struvel(0, x)``: 0).

    * The functions which grow or decay exponentially at a real infinite
      argument (Kelvin, modified Struve, Whittaker, parabolic cylinder,
      Mittag-Leffler, Wright, Marcum, multivariate gamma, Stieltjes
      constants, Riemann xi, double factorial; the modified Bessel
      functions, the hyperbolic integrals and the generalised exponential
      integrals which have no tractable form there), whatever argument
      goes to an infinity.
    * The functions whose expansions at infinity hold along the real axis
      only (the Bessel, Hankel, spherical Bessel, Anger, Weber, Struve
      functions, the sine, cosine and Fresnel integrals, the Airy
      functions): at an argument going to a non-real infinity
      (``besselj(0, (1 + I)*x)`` grows as ``exp(x)``), or at an order
      going to an infinity (``besselj(x, 1)`` decays as ``1/gamma(x)``).

    ``mrv`` raises ``PoleError`` for them, and the limit stays unevaluated
    (docs/conventions.md, "Limits of functions of unknown growth")."""
    from sympy_extras.functions.combinatorial.factorials import Factorial2
    from sympy_extras.functions.special.bessel import (AiryAi, AiryAiPrime, AiryBi, AiryBiPrime, BesselI, BesselJ,
                                                       BesselK, BesselY, Hankel1, Hankel2, MarcumQ, SphericalHankel1,
                                                       SphericalHankel2, SphericalJ, SphericalY)
    from sympy_extras.functions.special.error_functions import (ChiNode, CiNode, Expint, FresnelC, FresnelS, ShiNode,
                                                                SiNode)
    from sympy_extras.functions.special.foxh import MittagLeffler, WrightPhi
    from sympy_extras.functions.special.gamma_functions import MultiGamma
    from sympy_extras.functions.special.kelvin import KelvinBei, KelvinBer, KelvinKei, KelvinKer
    from sympy_extras.functions.special.parabolic_cylinder import ParabolicCylinderD, ParabolicCylinderV
    from sympy_extras.functions.special.struve import AngerJ, StruveH, StruveL, WeberE
    from sympy_extras.functions.special.whittaker import WhittakerM, WhittakerW
    from sympy_extras.functions.special.zeta_functions import RiemannXi, Stieltjes
    from .numbers import Infinity, NegativeInfinity
    exponential = (KelvinBer, KelvinBei, KelvinKer, KelvinKei, StruveL, WhittakerM, WhittakerW, ParabolicCylinderD,
                   ParabolicCylinderV, MittagLeffler, WrightPhi, MarcumQ, MultiGamma, Stieltjes, RiemannXi, ShiNode,
                   ChiNode, Expint, Factorial2, BesselI, BesselK)
    real_axis = (BesselJ, BesselY, Hankel1, Hankel2, SphericalJ, SphericalY, SphericalHankel1,
                 SphericalHankel2, AngerJ, WeberE, StruveH, SiNode, CiNode, FresnelS, FresnelC, AiryAi, AiryAiPrime,
                 AiryBi, AiryBiPrime)
    if not isinstance(e, exponential + real_axis):
        return False
    last = len(e.args) - 1
    for index, argument in enumerate(e.args):
        found = _limit_of_argument(argument, x)
        if found is None or found.is_infinite is not True:
            continue
        if isinstance(e, exponential) or index != last or not isinstance(found, (Infinity, NegativeInfinity)):
            return True
    return False


# PORTED FROM SYMPY: sympy/series/gruntz.py:mrv
def mrv(e: Expr, x: Symbol) -> tuple[SubsSet, Expr]:
    """The mrv set of ``e`` and ``e`` with its elements replaced by their
    dummies."""
    from sympy_extras.functions.elementary.exponential import Log, exp
    from sympy_extras.simplify.powsimp import powsimp
    e = powsimp(e, deep=True, combine='exp')
    if not e.has(x):
        return SubsSet(), e
    if e == x:
        s = SubsSet()
        return s, s.get(x)
    if isinstance(e, (Mul, Add)):
        i, d = e.as_independent(x)  # the terms free of x thrown away
        if type(d) is not type(e):
            s, expr = mrv(d, x)
            return s, _rebuild_assoc(e, [i, expr])
        a, b = d.as_two_terms()
        s1, e1 = mrv(a, x)
        s2, e2 = mrv(b, x)
        return mrv_max1(s1, s2, _rebuild_assoc(e, [i, e1, e2]), x)
    if isinstance(e, Pow) and not _is_exp(e):
        ep: Expr = Integer(1)
        b1: Expr = e
        while isinstance(e, Pow):
            b1 = e.base
            ep = ep * e.exp
            e = b1
        if _is_number(b1, 1):
            return SubsSet(), b1
        if ep.has(x):
            return mrv(exp(ep * _log(b1)), x)
        s, expr = mrv(b1, x)
        return s, expr**ep
    if isinstance(e, Log):
        s, expr = mrv(e.args[0], x)
        return s, _log(expr)
    if _is_exp(e):
        exponent = _exponent(e)
        if isinstance(exponent, Log):
            return mrv(exponent.args[0], x)
        li = limitinf(exponent, x)
        if any(f.is_infinite is True for f in factors_of(li)):
            s1 = SubsSet()
            e1v = s1.get(e)
            s2, e2 = mrv(exponent, x)
            su = s1.union(s2)[0]
            su.rewrites[e1v] = exp(e2)
            return mrv_max3(s1, e1v, s2, exp(e2), su, e1v, x)
        s, expr = mrv(exponent, x)
        return s, exp(expr)
    if isinstance(e, AppliedUndef):
        raise ValueError("MRV set computation for UndefinedFunction is not allowed")
    if isinstance(e, Application):
        from sympy_extras.functions.special._tractable import unbounded_order
        if _grows_beyond_its_argument(e, x) or unbounded_order(e, x) or _off_its_asymptotics(e, x):
            raise PoleError("%s varies faster than its argument" % (e,))
        found = [mrv(a, x) for a in e.args]
        nonempty = [s for (s, _) in found if not s.is_empty()]
        if len(nonempty) > 1:
            return _mrv_of_several_arguments(e, x)
        if len(nonempty) != 1:
            raise NotImplementedError("MRV set computation for functions in several variables not implemented.")
        s, ss = nonempty[0], SubsSet()
        args = [ss.do_subs(r) for _, r in found]
        return s, e._rebuilt(args)
    if e.is_Function:
        # a function of SymPy which is not an Application of the core (hyper,
        # meijerg, Piecewise): its arguments which are not expressions
        # (the parameter tuples) are free of x and kept
        found_args: list[tuple[SubsSet, Basic]] = []
        for argument in e.args:
            if isinstance(argument, Expr):
                if argument.has(x) and _is_hypergeometric(e) and limitinf(argument, x).is_finite is not True:
                    # not SymPy's: a hypergeometric function of an unbounded argument is no function of the
                    # comparability class of its argument (hyper((1,), (2,), x) grows as exp(x)/x: SymPy's
                    # limit of x*exp(-x)*hyper((1,), (2,), x) at oo is 0, and the product is 1 - exp(-x))
                    raise NotImplementedError("Don't know how to calculate the mrv of '%s'" % (e,))
                found_args.append(mrv(argument, x))
            elif argument.has(x):
                raise NotImplementedError("Don't know how to calculate the mrv of '%s'" % (e,))
            else:
                found_args.append((SubsSet(), argument))
        nonempty = [s for (s, _) in found_args if not s.is_empty()]
        if len(nonempty) != 1:
            raise NotImplementedError("MRV set computation for functions in several variables not implemented.")
        s, ss = nonempty[0], SubsSet()
        return s, as_expr(e._evaluated(tuple(ss.do_subs(r) if isinstance(r, Expr) else r for _, r in found_args)))
    if isinstance(e, Derivative):
        raise NotImplementedError("MRV set computation for derivatives not implemented yet.")
    raise NotImplementedError("Don't know how to calculate the mrv of '%s'" % (e,))


def _mrv_of_several_arguments(e: Application, x: Symbol) -> tuple[SubsSet, Expr]:
    """The mrv set of a function with several arguments which depend on
    ``x``, through its form in functions of one argument
    (sympy/sympy#30641: ``exp(x)*erf2(exp(-x), 2*exp(-x))`` is
    ``exp(x)*(erf(2*exp(-x)) - erf(exp(-x)))``). Not the maximum of the
    sets of the arguments in general: the series of a function in several
    moving arguments is not always right (that of ``lowergamma(x, x)`` gave
    the limit 0 to ``lowergamma(x, x)/gamma(x)``, which is 1/2)."""
    from sympy_extras.functions.special.beta_functions import Beta
    from sympy_extras.functions.special.error_functions import Erf2, erf
    from sympy_extras.functions.special.gamma_functions import gamma
    from .rewriting import rewrite_tractable
    a, b = (as_expr(t) for t in e.args[:2]) if len(e.args) == 2 else (Integer(0), Integer(0))
    form: Optional[Expr] = None
    if isinstance(e, Erf2):
        form = erf(b) - erf(a)
    elif isinstance(e, Beta) and len(e.args) == 2:
        form = gamma(a)*gamma(b)/gamma(a + b)
    if form is None:
        raise NotImplementedError("MRV set computation for functions in several variables not implemented.")
    # (the form in its tractable functions, as limitinf writes the expression: gamma(x)**2/gamma(2*x), whose
    # gamma functions were of the class of x, made the limit of beta(x, x)*4**x*sqrt(x) at oo oo, not 2*sqrt(pi))
    return mrv(as_expr(rewrite_tractable(form, x)), x)


def _powers_of_w_apart(f: Expr, w: Dummy) -> Expr:
    """``f`` with each power ``(w**k*r)**e`` with a symbolic exponent
    written ``w**(k*e)*r**e`` when ``r`` is finite and not zero at ``w =
    0`` (generically, for the parameters in it): ``w > 0`` and a real ``k``
    make ``w**k`` positive, and the product rule of the powers holds with a
    positive factor whatever ``r`` is. Without it ``w**(q + 1)*(1/(w*(3 -
    2*w)))**(q + 1)`` had no leading term (sympy/sympy#5172, the case ``c >
    1``); with ``r`` required positive at 0 the case of a parameter of
    unknown sign, ``r = 2/(s + 1)``, had none either."""
    from .power import pow

    def apart(e: Expr) -> tuple[Expr, list[Expr]]:
        k: Expr = Integer(0)
        rest: list[Expr] = []
        for factor in Mul.make_args(e):
            base, exponent = factor.as_base_exp()
            if base == w and exponent.is_Number:
                k = k + exponent
            else:
                rest.append(factor)
        return k, rest

    def split(t: Basic) -> Basic:
        if not (isinstance(t, Pow) and t.base.has(w) and t.exp.free_symbols and not t.exp.has(w)):
            return t
        numerator, denominator = t.base.as_numer_denom()
        kn, rn = apart(numerator)
        kd, rd = apart(denominator)
        k = kn - kd
        if k == 0:
            return t
        rest = mul(*rn) / mul(*rd)
        at = rest.subs(w, 0)
        if not (isinstance(at, Expr) and at.is_finite is not False and at.is_zero is not True
                and not at.has(nan, zoo)):
            return t
        return mul(pow(w, k*t.exp), pow(rest, t.exp))
    found = f.replace(lambda t: isinstance(t, Pow) and t.base.has(w) and bool(t.exp.free_symbols), split)
    if not isinstance(found, Expr) or found == f:
        return f
    # the powers of w multiplied out (w**(q + 1)*(w**(-q - 1)*a + w**(-q - 1)*b) is a + b)
    from .function import expand_mul
    from sympy_extras.simplify.powsimp import powsimp
    return powsimp(expand_mul(found), combine='exp')


def _is_hypergeometric(e: Expr) -> bool:
    from sympy_extras.functions.special.hyper import Hyper, MeijerG
    return isinstance(e, (Hyper, MeijerG))


def _rebuild_assoc(e: Expr, args: list[Expr]) -> Expr:
    """``e.func(*args)`` (evaluated) for a sum or a product."""
    from .add import add
    from .mul import mul
    return add(*args) if isinstance(e, Add) else mul(*args)


# PORTED FROM SYMPY: sympy/series/gruntz.py:mrv_max3
def mrv_max3(f: SubsSet, expsf: Expr, g: SubsSet, expsg: Expr, union: SubsSet, expsboth: Expr,
             x: Symbol) -> tuple[SubsSet, Expr]:
    """The maximum of the mrv sets ``f`` and ``g`` (their union when they
    are comparable) with the corresponding expression."""
    if f.is_empty():
        return g, expsg
    if g.is_empty():
        return f, expsf
    if f.meets(g):
        return union, expsboth
    c = compare(f.keys()[0], g.keys()[0], x)
    if c == ">":
        return f, expsf
    if c == "<":
        return g, expsg
    if c != "=":
        raise ValueError("c should be =")
    return union, expsboth


# PORTED FROM SYMPY: sympy/series/gruntz.py:mrv_max1
def mrv_max1(f: SubsSet, g: SubsSet, exps: Expr, x: Symbol) -> tuple[SubsSet, Expr]:
    u, b = f.union(g, exps)
    if b is None:
        raise ValueError("the union lost the expression")
    return mrv_max3(f, g.do_subs(exps), g, f.do_subs(exps), u, b, x)


def _sign_of_constant(e: Expr, found: Expr) -> Expr:
    """``found``, the sign of the constant ``e``, as a number where it did
    not evaluate: ``sign(I*(log(1 - 2*I) - log(1 + 2*I)))``, that of
    ``atan(2)`` in logarithms, by which ``limit(exp(-x*atan(2)), x, oo)``
    raised NotImplementedError (in SymPy too). The imaginary part must be 0
    or cancel to 400 bits."""
    from .evalf import numeric_value
    from .limits import hidden_zero
    from sympy_extras.functions.elementary.complexes import Im, Re, Sign
    if not found.has(Sign) or e.free_symbols or not e.is_number:
        return found
    real, imaginary = e.as_real_imag()
    if real.has(Re, Im) or imaginary.has(Re, Im) or not (imaginary.is_zero is True or hidden_zero(imaginary)) \
            or real.is_zero is True or hidden_zero(real):
        return found
    value = numeric_value(real, 120)
    if value is None or abs(value) < 1e-25:
        return found
    return Integer(1 if value.real > 0 else -1)


def _turns(exponent: Expr, x: Symbol) -> bool:
    """Whether ``exp(exponent)`` is known not to be a positive number for
    ``x`` large enough: the exponent has an imaginary part which depends on
    ``x``."""
    from sympy_extras.functions.elementary.complexes import Arg, Im, Re
    if exponent.is_extended_real is True:
        return False
    p: Symbol = x if x.is_positive is True else Dummy('p', positive=True)
    _, imaginary = as_expr(exponent.subs(x, p)).as_real_imag()
    rules: dict[Basic, Basic] = {}
    for node in imaginary.atoms(Arg):
        # (the logarithm of a real function: its sign near infinity)
        w = as_expr(node.args[0])
        if w.has(p) and w.is_extended_real is True:
            try:
                side = sign(w, p)
            except (NotImplementedError, PoleError):
                return False
            if not (_is_number(side, 1) or _is_number(side, -1)):
                return False
            rules[node] = Integer(0) if _is_number(side, 1) else pi
    if rules:
        imaginary = as_expr(imaginary._xreplace_evaluated(rules))
    if imaginary.has(Re, Im) or imaginary.is_zero is True:
        return False
    if not imaginary.has(p):
        # (exp(x + I) has the argument 1)
        return imaginary.is_number and imaginary.is_zero is False
    # (exp(exp(x) + I/x) comes to the positive axis)
    try:
        return limitinf(imaginary, p).is_zero is not True
    except (NotImplementedError, PoleError):
        return False


# PORTED FROM SYMPY: sympy/series/gruntz.py:sign
@cacheit
def sign(e: Expr, x: Symbol) -> Expr:
    """The sign of ``e`` for ``x`` large enough (``1``, ``-1``, ``0``, or
    the sign of a constant)."""
    from sympy_extras.functions.elementary.complexes import Sign, sign as _sign
    from sympy_extras.functions.elementary.exponential import Log
    if e.is_positive is True:
        return Integer(1)
    if e.is_negative is True:
        return Integer(-1)
    if e.is_zero is True:
        return Integer(0)
    if not e.has(x):
        from sympy_extras.simplify.simplify import logcombine
        return _sign_of_constant(e, _sign(logcombine(e)))
    if e == x:
        return Integer(1)
    if isinstance(e, Mul):
        constant, moving = e.as_independent(x, as_Add=False)
        # (the factors without x in one: the sign of I*(log(1 - 2*I) - log(1 + 2*I)) is known, of the factors not)
        a, b = e.as_two_terms() if constant == 1 or moving == 1 else (constant, moving)
        sa = sign(a, x)
        if _is_number(sa, 0):
            return Integer(0)
        found = sa * sign(b, x)
        if found.has(Sign) and e.has(I) and e != e.expand():
            # (the leading coefficients of the factors are imaginary constants, that of the product is real)
            c0 = mrv_leadterm(e.expand(), x)[0].factor()
            if c0 != e:
                return sign(c0, x)
        return found
    if _is_exp(e):
        if _turns(_exponent(e), x):
            # not SymPy's, for which every exponential is positive: the limit of exp(x**2 + I*x) at oo was oo
            raise NotImplementedError("%s has no sign" % (e,))
        return Integer(1)
    if isinstance(e, Pow):
        s = sign(e.base, x)
        if _is_number(s, 1):
            return Integer(1)
        if isinstance(e.exp, Integer):
            return s**e.exp
    elif isinstance(e, Log) and e.args[0].is_positive is True:
        return sign(e.args[0] - 1, x)
    c0, _ = mrv_leadterm(e, x)
    return sign(c0, x)


# PORTED FROM SYMPY: sympy/series/gruntz.py:limitinf
@cacheit
def limitinf(e: Expr, x: Symbol) -> Expr:
    """The limit of ``e`` as ``x`` goes to ``oo``."""
    from .order import Order
    from .rewriting import rewrite_tractable
    from sympy_extras.simplify.powsimp import powdenest
    old = e
    if not e.has(x):
        return e  # a constant
    e = _bound_apart(e, x)
    if e.has(Order):
        e = e.expand().removeO()
    if x.is_positive is not True or x.is_integer is True:
        # a positive variable makes the algorithm simpler
        p = Dummy('p', positive=True)
        e = e.subs(x, p)
        x = p
    rewritten = rewrite_tractable(e, x)
    if not isinstance(rewritten, Expr):
        raise TypeError("an expression is expected, got %s" % (rewritten,))
    e = powdenest(rewritten)
    from .accumbounds import AccumBounds
    if isinstance(e, AccumBounds):
        if mrv_leadterm(e.min, x) != mrv_leadterm(e.max, x):
            raise NotImplementedError
        c0, e0 = mrv_leadterm(e.min, x)
    else:
        c0, e0 = mrv_leadterm(e, x)
    sig = sign(e0, x)
    if _is_number(sig, 1):
        return Integer(0)  # e0 > 0: the limit is 0
    if _is_number(sig, -1):
        # e0 < 0: the limit is infinite, with the sign of c0
        from .limits import hidden_zero
        if hidden_zero(c0):
            raise ValueError("The coefficient %s of the leading term is 0" % (c0,))
        if any(_is_exp(key) and _turns(_exponent(key), x) for key in mrv(e, x)[0].keys()):
            # not SymPy's: the modulus tends to infinity and the argument turns (exp(x**2 + I*x), for which the
            # answer was oo; (-x)**x, whose limit is zoo)
            raise NotImplementedError("the argument of %s has no limit" % (e,))
        a = Wild("a", exclude=[I])
        if c0.match(I * a) is not None:
            if c0.has(x):
                # not SymPy's, which returned c0*oo with c0 in x: the limit of I*exp(x)*(1 - x) at oo was
                # oo*I*(1 - _p) (sympy/sympy#32055 LG8); the sign of the real factor next to oo
                s = sign((c0 / I).expand(), x)
                if not (_is_number(s, 1) or _is_number(s, -1)):
                    raise NotImplementedError("the sign of %s is not known" % (c0,))
                return I * s * oo
            return c0 * oo
        s = sign(c0, x)
        if _is_number(s, 0):
            raise ValueError("Leading term should not be 0")
        return s * oo
    if _is_number(sig, 0):
        if c0 == old:
            c0 = c0.cancel()
        return limitinf(c0, x)  # e0 = 0: the limit of c0
    raise ValueError("{} could not be evaluated".format(sig))


# PORTED FROM SYMPY: sympy/series/gruntz.py:moveup2
def _bound_apart(e: Expr, x: Symbol) -> Expr:
    """``e`` with another variable in the nodes which bind ``x``: no
    exponential is a variable of a derivative (the limit of
    ``x*Subs(Derivative(f(x), x), x, 0)`` at 0 raised ``TypeError``)."""
    from .traversal import preorder_traversal
    rules: dict[Basic, Basic] = {}
    for node in preorder_traversal(e):
        if x in node.bound_symbols and x not in node.free_symbols:
            rules[node] = node._rename_bound({x: Dummy(x.name, **x.given_assumptions)})
    return e.xreplace(rules) if rules else e


def _moved_up(e: Expr, x: Symbol) -> Expr:
    """``e`` with ``x`` replaced by ``exp(x)``, not where ``x`` is bound."""
    return _bound_apart(e, x).xreplace({x: _exp(x)})


def moveup2(s: SubsSet, x: Symbol) -> SubsSet:
    r = SubsSet()
    for expr, var in s.items():
        r.set(_moved_up(expr, x), var)
    for var, expr in s.rewrites.items():
        r.rewrites[var] = _moved_up(expr, x)
    return r


def _has_symbolic_power(f: Expr, w: Symbol) -> bool:
    """Whether ``f`` has a power of ``w`` whose exponent is not a number
    (the quotient of the exponents of two exponentials of the same
    comparability class, ``a/b`` for ``exp(a*x)`` and ``exp(b*x)``)."""
    from .traversal import preorder_traversal
    return any(isinstance(t, Pow) and t.base == w and bool(t.exp.free_symbols) for t in preorder_traversal(f))


def _has_function_of_symbolic_power(f: Expr, w: Symbol) -> bool:
    """Whether a function in ``f``, singular at ``w = 0``, is a sum with
    such a power there (``dirichlet_eta(s, w)`` is ``w**(-s) + ...``)."""
    from .function import DefinedFunction
    from .traversal import preorder_traversal
    for t in preorder_traversal(f):
        regular = t._regular_form(w) if isinstance(t, DefinedFunction) and t.has(w) else None
        if regular is not None and _has_symbolic_power(regular, w):
            return True
    return False


def _with_hidden_powers(c0: Expr, e0: Expr, logw: Expr, x: Symbol, f: Expr, w: Dummy) -> tuple[Expr, Expr]:
    """The leading term ``c0*w**e0`` with the factors ``exp(k*log(w))`` of
    ``c0``, ``k`` a number or an expression in the parameters, in the
    exponent: they vary as rapidly as ``w``. ``NotImplementedError`` when
    ``c0`` has other such exponentials, or ``f``, the function of ``w``, a
    sum with a power ``w**k``, ``k`` not rational: the terms are not in
    their order (``5*w**p + (w + 1)**p - 1`` begins with ``5*w**p`` or with
    ``p*w``).
    (With ``e0 = 0`` the algorithm goes on with ``c0``, and orders them.)

    (the bug: ``x**p`` is ``exp(p*x)`` once ``x`` is written ``exp(x)``,
    a coefficient of the powers of ``w = exp(-x)``, and
    ``exp(loggamma(x + p) - loggamma(x)) - x**p`` had the leading term
    ``p*(p - 1)/2*exp(p*x)*w`` and the limit 0 for every ``p > 0``)

    A factor ``exp(a)`` whose exponent is ``k*log(w) + r`` with ``r`` of a
    lower order (the limit ``k`` of ``a/log(w)`` finite and not zero) is
    ``w**k*exp(r)``: ``exp(1 - x)``, ``E*w`` with ``log(w) = -x``, which
    the series of ``loggamma(1 + 1/w)`` leaves in the coefficient (the
    limit of ``(x**x/gamma(x + 1))**(1/x)`` at ``oo`` was ``oo``, the
    leading term ``exp(1 - x)/w``, and is ``E``; SymPy 1.14 too)."""
    from .exprtools import factor_terms
    from sympy_extras.functions.elementary.exponential import Exp

    def power(node: Basic) -> Optional[Expr]:
        if not isinstance(node, Exp) or not node.has(x):
            return None
        ratio = (_exponent(node) / logw).cancel()
        if not ratio.has(x):
            return ratio
        try:
            k = limitinf(ratio, x)
        except (NotImplementedError, PoleError, ValueError):
            return None
        if k.has(x) or k.is_finite is not True or k.is_zero is not False:
            return None
        return k

    prefix = [part for part in Mul.make_args(f) if isinstance(part, Pow) and part.base == w]
    hidden = any(power(node) is not None for node in c0.atoms(Exp))
    if not _is_number(e0, 0) and hidden or not hidden and any(part.exp.free_symbols for part in prefix):
        if any(not isinstance(node.exp, Rational) for part in Mul.make_args(f) if part not in prefix
               for node in part.atoms(Pow) if isinstance(node, Pow) and node.base == w):
            raise NotImplementedError('the terms of %s are not ordered' % (f,))
    if _is_number(e0, 0) or not hidden:
        return c0, e0
    factors: list[Expr] = []
    for factor in Mul.make_args(factor_terms(c0)):
        k = power(factor)
        if k is None:
            factors.append(factor)
        else:
            e0 = e0 + k
            factors.append(_exp((_exponent(factor) - k * logw).expand()))
    rest = mul(*factors)
    if any(power(node) is not None for node in rest.atoms(Exp)):
        raise NotImplementedError('the terms of %s are not ordered' % (c0,))
    return rest, e0


# PORTED FROM SYMPY: sympy/series/gruntz.py:mrv_leadterm
@cacheit
def mrv_leadterm(e: Expr, x: Symbol) -> tuple[Expr, Expr]:
    """``(c0, e0)``: the leading term ``c0*w**e0`` of ``e`` in the most
    rapidly varying ``w`` going to zero."""
    from .order import order
    if not e.has(x):
        return (e, Integer(0))
    omega, exps = mrv(e, x)
    if omega.is_empty():
        return exps, Integer(0)
    if x in omega:
        # move the whole omega up (exponentiate each term)
        omega = moveup2(omega, x)
        exps = _moved_up(exps, x)
    w = Dummy("w", positive=True)
    f, logw = rewrite(exps, omega, x, w)
    replaced = f.replace(lambda t: isinstance(t, Pow) and t.has(x),
                         lambda t: _exp(_log(_pow_base(t)) * _pow_exp(t)))
    if not isinstance(replaced, Expr):
        raise TypeError("an expression is expected")
    f = _powers_of_w_apart(replaced, w)
    lt: tuple[Expr, Expr]
    try:
        lt = f.leadterm(w, logx=logw)
    except (NotImplementedError, PoleError, ValueError) as error:
        if isinstance(error, NotImplementedError) and _has_symbolic_power(f, w):
            # not SymPy's: the series below writes a power w**c with a
            # symbolic c as exp(c*log(w)), a coefficient which varies as
            # rapidly as w, and orders the terms by the other powers of w:
            # w + w**(a/b) had the leading term exp(-a*x) whatever a/b, and
            # the limit of log(n**a + n**b)/log(n) came out as b, which is
            # max(a, b) (sympy/sympy#31017, W7)
            raise
        n0 = 1
        _series: Expr = order(Integer(1))
        incr = 1
        while _series.is_Order:
            if n0 + incr > 128:
                # SymPy's loop has no end: the expansion of a function which
                # is exponentially small in w (expint(2, 1/w)) is O(w**n)
                # for every n
                raise PoleError("the expansion of %s in %s vanishes to every order" % (f, w))
            _series = f._eval_nseries(w, n0 + incr, logw, Integer(0))
            incr *= 2
        series = _series.expand().removeO()
        if isinstance(error, NotImplementedError) and _has_function_of_symbolic_power(f, w):
            # the same with the power in the expansion of a function: w*dirichlet_eta(s, w) had the
            # limit 0 for every s, its term w**(1 - s) aside
            raise
        try:
            lt = series.leadterm(w, logx=logw)
        except (NotImplementedError, PoleError, ValueError):
            lt = f.as_coeff_exponent(w)
            if lt[0].has(w):
                base = f.as_base_exp()[0].as_coeff_exponent(w)
                ex = f.as_base_exp()[1]
                lt = (base[0]**ex, base[1] * ex)
    c0 = lt[0].subs(_log(w), logw)
    if c0.has(w):
        # (-w**(-pi/4) as a coefficient: the limit had the dummy w in it)
        raise NoLeadingTerm('%s has no leading term in %s' % (f, w))
    return _with_hidden_powers(c0, lt[1], logw, x, f, w)


def _pow_base(t: Basic) -> Expr:
    if not isinstance(t, Pow):
        raise TypeError("a power is expected")
    return t.base


def _pow_exp(t: Basic) -> Expr:
    if not isinstance(t, Pow):
        raise TypeError("a power is expected")
    return t.exp


# PORTED FROM SYMPY: sympy/series/gruntz.py:build_expression_tree
def _heights(omega: list[tuple[Expr, Dummy]], rewrites: dict[Dummy, Expr]) -> dict[Dummy, int]:
    """The height of each element in the tree of the rewrites (an element
    whose rewrite contains another comes before it)."""
    before: dict[Dummy, list[Dummy]] = {v: [] for _, v in omega}
    for _, v in omega:
        if v in rewrites:
            r = rewrites[v]
            for _, v2 in omega:
                if r.has(v2):
                    before[v].append(v2)

    def ht(v: Dummy) -> int:
        return reduce(lambda a, b: a + b, [ht(u) for u in before[v]], 1)
    return {v: ht(v) for _, v in omega}


# PORTED FROM SYMPY: sympy/series/gruntz.py:rewrite
def rewrite(e: Expr, Omega: SubsSet, x: Symbol, wsym: Expr) -> tuple[Expr, Expr]:
    """``e`` rewritten in terms of the most rapidly varying ``wsym``, with
    the value of ``log(wsym)``."""
    from sympy_extras.functions.elementary.exponential import Log
    from sympy_extras.simplify.powsimp import powsimp
    from .accumbounds import AccumBounds
    from .traversal import bottom_up
    if len(Omega) == 0:
        raise ValueError("Length cannot be 0")
    for t in Omega.keys():
        if not _is_exp(t):
            raise ValueError("Value should be exp")
    rewrites = Omega.rewrites
    omega = Omega.items()
    heights = _heights(omega, rewrites)
    omega.sort(key=lambda item: heights[item[1]], reverse=True)
    # all the elements of omega must be exponentials with a known sign
    sig: Expr = Integer(0)
    g: Expr = omega[0][0]
    for g, _ in omega:
        sig = sign(_exponent(g), x)
        if not _is_number(sig, 1) and not _is_number(sig, -1) and not sig.has(AccumBounds):
            raise NotImplementedError('Result depends on the sign of %s' % sig)
    if _is_number(sig, 1):
        wsym = 1 / wsym  # g goes to oo: 1/w substituted
    g_exp = _exponent(g)
    O2: list[tuple[Dummy, Expr]] = []
    denominators: list[int] = []
    exponents: dict[Basic, Expr] = {var: _exponent(f) for f, var in omega}
    for f, var in omega:
        c = limitinf(_exponent(f) / g_exp, x)
        if isinstance(c, Rational):
            denominators.append(c.q)
        arg = _exponent(f)
        if var in rewrites:
            if not _is_exp(rewrites[var]):
                raise ValueError("Value should be exp")
            rewritten_arg = rewrites[var].args[0]
            if not isinstance(rewritten_arg, Expr):
                raise TypeError("an expression is expected")
            arg = rewritten_arg
            # not SymPy's: the logarithm of another element of omega is its exponent, a function of x, so that
            # the part c*g_exp cancels in the exponent below; left as log(v) it became log(1/w) next to the x
            # of c*g_exp, and the series took exp(x - log(1/w)), which is 1, for exp(x) times w (sympy/sympy#32055
            # LG4: the limit of x**(1 + 1/x) - x - log(x) at oo was oo, and is 0)
            logs: dict[Basic, Basic] = {node: exponents[node.args[0]] for node in arg.atoms(Log)
                                        if node.args[0] in exponents}
            if logs:
                arg = (arg.xreplace(logs) - c * g_exp).expand()
                O2.append((var, _exp(arg) * wsym**c))
                continue
        O2.append((var, _exp(arg - c * g_exp) * wsym**c))
    # the elements of omega replaced by their expressions in w (whose
    # rewrites contain other elements of omega come first: sorted above)
    f = powsimp(e, deep=True, combine='exp')
    for a, b in O2:
        rule_w: dict[Basic, Basic] = {a: b}
        f = f.xreplace(rule_w)
    for _, var in omega:
        if f.has(var):
            raise ValueError("the rewrite left %s" % (var,))
    logw = g_exp
    if _is_number(sig, 1):
        logw = -logw  # log(w) -> log(1/w) = -log(w)
    # the powers of w with rational exponents made integral
    exponent = reduce(ilcm, denominators, 1)
    f = f.subs({wsym: wsym**exponent})
    logw = logw / exponent
    normalised = bottom_up(f, lambda t: t.normal() if isinstance(t, Expr) else t)
    if not isinstance(normalised, Expr):
        raise TypeError("an expression is expected")
    return normalised, logw


def _check_orders(e: Expr, z: Symbol, z0: Expr, dir: str) -> None:
    """Raise ``NotImplementedError`` unless every Order term of ``e`` which
    depends on ``z`` is an Order in ``z`` alone at ``z0`` whose expression
    tends to 0 there: ``limitinf`` drops the Order terms, which is only
    right for those (not SymPy's: SymPy's ``gruntz(O(1/x, (x, oo)), x,
    0)`` and ``gruntz(O(1, x), x, 0)`` are 0, sympy/sympy#2865; an Order
    at another point says nothing about the function near ``z0``, and
    ``O(1)`` is any bounded function)."""
    from .order import Order
    if not e.has(Order):
        return
    for o in e.atoms(Order):
        if not isinstance(o, Order) or not o.has(z):
            continue
        if o.variables != (z,) or o.point[0] != z0:
            raise NotImplementedError("%s is not an Order at %s = %s" % (o, z, z0))
        if o.expr.has(Order) or gruntz(o.expr, z, z0, dir) != 0:
            raise NotImplementedError("%s does not tend to 0 at %s = %s" % (o, z, z0))


def _reflected_gamma_pairs(e: Expr) -> Expr:
    """``e`` with the factors ``gamma(u)**c*gamma(v)**c`` of a product,
    ``u`` and ``v`` constants which are not real and add up to an integer
    (conjugates ``1 + I*b``, ``1 - I*b``), reduced by the reflection
    formula ``gamma(z)*gamma(1 - z) = pi/sin(pi*z)`` (DLMF 5.5.3, by
    ``gammasimp``): the limit of the product of ``1 + 1/k**2`` was
    ``1/(gamma(1 - I)*gamma(1 + I))``, which is ``sinh(pi)/pi``. The
    other factors, and the gamma functions of real arguments, are left
    as they are."""
    from sympy_extras.functions.special.gamma_functions import Gamma
    from sympy_extras.simplify.gammasimp import gammasimp
    if not isinstance(e, Mul) or not e.has(Gamma):
        return e
    factors = list(Mul.make_args(e))
    done = False
    for i, first in enumerate(factors):
        base, exponent = first.as_base_exp()
        if not isinstance(base, Gamma) or not isinstance(exponent, Integer) or base.args[0].free_symbols \
                or base.args[0].is_extended_real is not False:
            continue
        u = as_expr(base.args[0])
        for j in range(i + 1, len(factors)):
            other, other_exponent = factors[j].as_base_exp()
            if not isinstance(other, Gamma) or other_exponent != exponent \
                    or not isinstance((u + as_expr(other.args[0])).expand(), Integer):
                continue
            reduced = gammasimp(base * other)
            if reduced.has(Gamma):
                continue
            factors[i] = reduced.expand()**exponent
            factors[j] = Integer(1)
            done = True
            break
    return mul(*factors) if done else e


def _without_vanishing_terms(e: Expr, x: Symbol) -> Optional[Expr]:
    """The limit at ``x = oo`` of ``e``, which the algorithm did not find,
    without its terms (in the tractable form) whose modulus tends to 0:
    0 when that of ``e`` does; ``None`` when there is no such term or the
    rest has no limit either. (``erf((1 + I)*x)`` is ``1 -
    _erfs(z)*exp(-z**2)``, whose second term turns without end and tends
    to 0.)"""
    from .add import add
    from .rewriting import rewrite_tractable
    if _vanishing_modulus(e, x):
        return Integer(0)
    rewritten = rewrite_tractable(e, x)
    if not isinstance(rewritten, Expr):
        return None
    terms = Add.make_args(rewritten.expand())
    if len(terms) < 2:
        return None
    kept = [t for t in terms if not _vanishing_modulus(t, x)]
    if len(kept) == len(terms):
        return None
    try:
        return limitinf(add(*kept), x)
    except (NotImplementedError, PoleError, ValueError):
        return None


def _vanishing_modulus(e: Expr, x: Symbol) -> bool:
    """Whether the modulus of ``e``, not known to be real, tends to 0 at
    ``x = oo``: then ``e`` does (``gamma(I*x)``, whose exponential of a
    complex exponent has no sign for the algorithm, and whose modulus is
    ``exp((loggamma(I*x) + loggamma(-I*x))/2)``)."""
    from sympy_extras.functions.elementary.complexes import Abs
    if e.is_extended_real is True:
        return False
    try:
        return _is_number(limitinf(Abs(e), x), 0)
    except (NotImplementedError, PoleError, ValueError):
        return False


# PORTED FROM SYMPY: sympy/series/gruntz.py:gruntz
def gruntz(e: Expr, z: Symbol, z0: Expr, dir: str = "+") -> Expr:
    """The limit of ``e`` as ``z`` goes to ``z0`` from ``dir`` by Gruntz's
    algorithm (``limit`` calls it when the simpler methods fail).

    Not SymPy's: an Order term in ``z`` which is not taken at ``z0``, or
    which does not tend to 0 there, raises ``NotImplementedError``
    (SymPy drops it: ``gruntz(O(1/x, (x, oo)), x, 0)`` is 0 there); a
    function which grows faster than any power of its argument and has no
    tractable form (``bernoulli``, ``bell``, ``subfactorial``, ...) raises
    ``PoleError`` at an argument going to an infinity, so that ``limit``
    leaves the limit unevaluated (docs/conventions.md, "Limits of
    functions of unknown growth"). So does a function which grows
    exponentially in its argument (Kelvin, Struve L, Whittaker, ...) or
    is taken off the rays of its asymptotic series, unless it has a
    tractable form there (incomplete gamma, Shi/Chi, Struve, the zeta
    functions of an order going to ``oo``, ``polylog`` at ``-oo``); when
    the sign of a complex exponent is unknown but the modulus goes to 0
    the limit is 0; in the result, the gamma functions of a pair of
    complex constants adding up to an integer are replaced by the
    reflection formula (docs/conventions.md, "Limits of special
    functions").

    Examples
    ========

    >>> from sympy_extras.core import Symbol, oo
    >>> from sympy_extras.core.gruntz import gruntz
    >>> from sympy_extras.functions import exp, log, sin
    >>> x = Symbol('x')
    >>> gruntz(sin(x)/x, x, 0), gruntz(exp(x)/x**100, x, oo), gruntz(log(x)/x, x, oo)
    (1, oo, 0)
    """
    from .numbers import NegativeInfinity, Infinity
    from .rewriting import rewrite_tractable
    if not isinstance(z, Symbol):
        raise NotImplementedError("Second argument must be a Symbol")
    _check_orders(e, z, z0, dir)
    e0: Expr
    ahead: Symbol = z
    if any(v is not None for v in (z.is_positive, z.is_negative, z.is_nonnegative, z.is_nonpositive)) \
            and z.is_positive is not True:
        # not SymPy's: the variable of limitinf goes to +oo, and kept the assumption of a negative z
        ahead = Dummy('z', positive=True)
    if isinstance(z0, Infinity) or z0 == I * oo:
        e0 = e.subs(z, ahead)
    elif isinstance(z0, NegativeInfinity) or z0 == -I * oo:
        e0 = e.subs(z, -ahead)
    elif dir == "-":
        e0 = e.subs(z, z0 - 1 / ahead)
    elif dir == "+":
        e0 = e.subs(z, z0 + 1 / ahead)
    else:
        raise NotImplementedError("dir must be '+' or '-'")
    try:
        r = limitinf(e0, ahead)
    except NotImplementedError:
        without = _without_vanishing_terms(e0, ahead)
        if without is None:
            raise
        r = without
    back = rewrite_tractable(r, None, intractable=True)
    if not isinstance(back, Expr):
        raise TypeError("an expression is expected")
    return _reflected_gamma_pairs(back)
