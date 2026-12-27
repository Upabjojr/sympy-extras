"""The ``rewrite`` rules of the Struve, Anger–Weber, Lommel, Kelvin,
Whittaker and parabolic cylinder functions (in terms of ``hyper``,
``meijerg`` and of each other), as a typed table for
:func:`sympy_extras.core.rewriting.rewrite`, and their ``expand_func``
rules.

Every form holds for every value of the argument on its principal branch
(a ``polar_lift`` in the argument of a G-function continues it where its
power of the argument leaves the principal sheet) and for every value of
the parameters where the function is defined, with ``Piecewise`` cases at
the isolated values where the generic form is not defined (a ``hyper``
with a lower parameter at a pole, a G-function with an upper and a lower
parameter at a positive integer distance); a case where no other form is
known keeps the node itself. The formulas, their references and their
numerical checks are in the docstrings of the modules of the functions.

Examples
========

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import angerj, whitm, MeijerG, Hyper
>>> nu, k, m, z = Symbol('nu'), Symbol('k'), Symbol('m'), Symbol('z')
>>> angerj(nu, z).rewrite(MeijerG)
z*sin(pi*nu/2)*meijerg(((0,), ()), ((0,), (-nu/2 - 1/2, nu/2 - 1/2)), z**2/4)/2 + cos(pi*nu/2)*meijerg(((0,), ()), ((0,), (-nu/2, nu/2)), z**2/4)
"""
from __future__ import annotations

from typing import Callable, Optional

from sympy_extras.core.expr import Expr
from sympy_extras.core.function import ExpandHints
from sympy_extras.core.logic import Boolean, or_
from sympy_extras.core.numbers import I, Integer, Rational, pi
from sympy_extras.core.rewriting import Rule, RuleKey, RewriteHints

from ._mb_common import Lazy, g_function, integer_condition, nonpositive_integer_condition, with_cases

__all__ = ['rules', 'expand_func_rules']

ONE = Integer(1)
HALF = Rational(1, 2)


def _args_rule(f: Callable[[tuple[Expr, ...]], Optional[Expr]]) -> Rule:
    def rule(e: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
        return f(args)
    return rule


def _node_rule(f: Callable[[Expr, tuple[Expr, ...]], Optional[Expr]]) -> Rule:
    def rule(e: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
        return f(e, args)
    return rule


def _minus_one() -> Expr:
    """``-1`` as a polar number (``exp_polar(I*pi)``)."""
    from sympy_extras.functions.elementary.exponential import exp_polar
    return exp_polar(I * pi)


def _polar(z: Expr) -> Expr:
    """``polar_lift(z)``, ``z`` itself when it is positive."""
    from sympy_extras.functions.elementary.complexes import polar_lift
    return z if z.is_positive is True else polar_lift(z)


# ---------------------------------------------------------------------
# Struve, Anger, Weber

def _struve_hyper(args: tuple[Expr, ...], modified: bool) -> Expr:
    from sympy_extras.functions.elementary.trigonometric import cos
    from sympy_extras.functions.special.bessel import besseli, besselj
    from .struve import struve_hyper_form
    nu, z = args
    # struveh(-n - 1/2, z) = (-1)**n*besselj(n + 1/2, z), struvel(-n - 1/2, z) = besseli(n + 1/2, z)
    def special() -> Expr:
        return besseli(-nu, z) if modified else cos(pi * (nu + HALF)) * besselj(-nu, z)
    return with_cases(lambda: struve_hyper_form(nu, z, modified),
                      [(special, nonpositive_integer_condition(nu + Rational(3, 2)))])


def _struve_meijerg(args: tuple[Expr, ...], modified: bool) -> Expr:
    nu, z = args
    w = z**2 / 4
    return (z / 2)**(nu + 1) * g_function([0], [], [0], [-HALF, -nu - HALF], _minus_one() * w if modified else w)


def _anger_weber_hyper(args: tuple[Expr, ...], weber: bool) -> Expr:
    """DLMF 11.10.8–11.10.11 with the integer orders as cases: there
    ``angerj`` is ``besselj`` and one of the two parts of ``webere`` has a
    vanishing coefficient and an undefined ``hyper``, the other is
    defined."""
    from .struve import anger_weber_hyper_form
    nu, z = args
    first, second = anger_weber_hyper_form(nu, z, weber)
    cases: list[tuple[Lazy, Boolean]] = []
    if weber:
        cases.append((lambda: first, integer_condition((nu - 1) / 2)))
        cases.append((lambda: second, integer_condition(nu / 2)))
    else:
        from sympy_extras.functions.special.bessel import besselj
        cases.append((lambda: besselj(nu, z), integer_condition(nu)))
    return with_cases(lambda: first + second, cases)


def _anger_weber_meijerg(args: tuple[Expr, ...], weber: bool) -> Expr:
    """``angerj = cos(nu*pi/2)*G1 + sin(nu*pi/2)*z/2*G2``, ``webere =
    sin(nu*pi/2)*G1 - cos(nu*pi/2)*z/2*G2`` (DLMF 11.10.8–11.10.11 with
    ``1F2(1; 1 - b2, 1 - b3; -w) = gamma(1 - b2)*gamma(1 - b3)*G(w | 0; 0,
    b2, b3)``)."""
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    nu, z = args
    w = z**2 / 4
    g1 = g_function([0], [], [0], [-nu / 2, nu / 2], w)
    g2 = z / 2 * g_function([0], [], [0], [-HALF - nu / 2, -HALF + nu / 2], w)
    c, s = cos(pi * nu / 2), sin(pi * nu / 2)
    if weber:
        return s * g1 - c * g2
    return c * g1 + s * g2


# ---------------------------------------------------------------------
# Lommel

def _lommel1_hyper(args: tuple[Expr, ...]) -> Expr:
    from .lommel import lommel_hyper_form
    mu, nu, z = args
    return lommel_hyper_form(mu, nu, z)


def _lommel1_meijerg(args: tuple[Expr, ...]) -> Expr:
    from sympy_extras.functions.special.gamma_functions import gamma
    mu, nu, z = args
    return z**(mu + 1) * gamma((mu - nu + 1) / 2) * gamma((mu + nu + 1) / 2) / 4 \
        * g_function([0], [], [0], [(nu - mu - 1) / 2, -(nu + mu + 1) / 2], z**2 / 4)


def _lommel1_struveh(args: tuple[Expr, ...]) -> Optional[Expr]:
    """``lommels1(nu, nu, z) = 2**(nu - 1)*sqrt(pi)*gamma(nu + 1/2)*struveh(nu, z)``
    (from DLMF 11.2.1 and 11.9.3)."""
    from sympy_extras.core.power import sqrt
    from sympy_extras.functions.special.gamma_functions import gamma
    from .struve import struveh
    mu, nu, z = args
    if mu != nu:
        return None
    return 2**(nu - 1) * sqrt(pi) * gamma(nu + HALF) * struveh(nu, z)


def _lommel2_cases(mu: Expr, nu: Expr) -> Boolean:
    """Where the G-form of ``lommels2`` is not defined: ``mu - nu`` or
    ``mu + nu`` an odd positive integer."""
    return or_(nonpositive_integer_condition((1 - mu + nu) / 2), nonpositive_integer_condition((1 - mu - nu) / 2))


def _lommel2_meijerg(e: Expr, args: tuple[Expr, ...]) -> Expr:
    from sympy_extras.functions.special.gamma_functions import gamma
    from .lommel import lommel_bessel_part, lommels1
    mu, nu, z = args
    def generic() -> Expr:
        return 2**(mu - 1) / (gamma((1 - mu + nu) / 2) * gamma((1 - mu - nu) / 2)) \
            * g_function([(mu + 1) / 2], [], [(mu + 1) / 2, nu / 2, -nu / 2], [], _polar(z)**2 / 4)
    return with_cases(generic, [(lambda: lommels1(mu, nu, z) + lommel_bessel_part(mu, nu, z), _lommel2_cases(mu, nu))])


def _lommel2_besselj(e: Expr, args: tuple[Expr, ...]) -> Expr:
    """DLMF 11.9.5, not defined where ``lommels1`` is not (``mu - nu`` or
    ``mu + nu`` an odd negative integer): the node there."""
    from .lommel import lommel_bessel_part, lommels1
    mu, nu, z = args
    undefined = or_(nonpositive_integer_condition((mu - nu + 1) / 2), nonpositive_integer_condition((mu + nu + 1) / 2))
    return with_cases(lambda: lommels1(mu, nu, z) + lommel_bessel_part(mu, nu, z), [(lambda: e, undefined)])


# ---------------------------------------------------------------------
# Kelvin

def _kelvin_hyper(args: tuple[Expr, ...], imaginary: bool) -> Expr:
    from sympy_extras.functions.elementary.trigonometric import cos
    from .kelvin import kelvin_hyper_form
    nu, x = args
    # f(-n, x) = (-1)**n*f(n, x) at the negative integers, where the hyper form is not defined
    negative = nonpositive_integer_condition(nu + 1)
    return with_cases(lambda: kelvin_hyper_form(nu, x, imaginary),
                      [(lambda: cos(pi * nu) * kelvin_hyper_form(-nu, x, imaginary), negative)])


def _kelvin_meijerg(args: tuple[Expr, ...], imaginary: bool) -> Expr:
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    nu, x = args
    w = x**4 / 256
    g1 = g_function([], [], [0], [HALF, (1 - nu) / 2, -nu / 2], w)
    g2 = (x / 4)**2 * g_function([], [], [0], [-HALF, -nu / 2, -(nu + 1) / 2], w)
    c, s = cos(3 * nu * pi / 4), sin(3 * nu * pi / 4)
    if imaginary:
        return pi * (x / 4)**nu * (s * g1 + c * g2)
    return pi * (x / 4)**nu * (c * g1 - s * g2)


def _kelvin_k_meijerg(args: tuple[Expr, ...], imaginary: bool) -> Expr:
    """``ker = G/4``, ``kei = -G'/4`` with the G-functions of the Mellin
    transforms ``4**(s - 2)*gamma(s/4 + nu/4)*gamma(s/4 + (nu + 2)/4)*
    gamma(s/4 - nu/4)*gamma(s/4 + (2 - nu)/4)/(gamma(s/4 + c)*gamma(1 -
    c - s/4))``, ``c = (nu + 1)/2`` (``nu/2`` for ``kei``)."""
    nu, x = args
    c = nu / 2 if imaginary else (nu + 1) / 2
    g = g_function([], [c], [nu / 4, (nu + 2) / 4, -nu / 4, (2 - nu) / 4], [c], _polar(x)**4 / 256)
    return -g / 4 if imaginary else g / 4


def _kelvin_k_hyper(e: Expr, args: tuple[Expr, ...], imaginary: bool) -> Expr:
    """``ker``, ``kei`` of a noninteger order by ``ber``, ``bei`` of the
    orders ``nu``, ``-nu`` (the node at the integer orders, where the
    function has logarithmic terms)."""
    nu, x = args
    return with_cases(lambda: _k_by_first(nu, x, imaginary), [(lambda: e, integer_condition(nu))])


def _k_by_first(nu: Expr, x: Expr, imaginary: bool) -> Expr:
    """The noninteger-order formula of ``ker`` (``kei``) by ``ber``, ``bei``."""
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    from .kelvin import kelvin_hyper_form
    b, i = kelvin_hyper_form(nu, x, False), kelvin_hyper_form(nu, x, True)
    if imaginary:
        return pi / (2 * sin(nu * pi)) * (kelvin_hyper_form(-nu, x, True) - cos(nu * pi) * i + sin(nu * pi) * b)
    return pi / (2 * sin(nu * pi)) * (kelvin_hyper_form(-nu, x, False) - cos(nu * pi) * b - sin(nu * pi) * i)


# ---------------------------------------------------------------------
# Whittaker

def _whitm_hyper(args: tuple[Expr, ...]) -> Expr:
    from .whittaker import whittaker_m_hyper_form
    k, m, z = args
    return whittaker_m_hyper_form(k, m, z)


def _whitm_meijerg(args: tuple[Expr, ...]) -> Expr:
    """``gamma(2*m + 1)/gamma(m + k + 1/2)*exp(z/2)*G(z | 1 - k; m + 1/2,
    1/2 - m)``; where ``m + k + 1/2`` is an integer ``<= 0``, the Kummer
    transform ``gamma(2*m + 1)/gamma(m - k + 1/2)*exp(-z/2)*z**(m +
    1/2)*G(-z | k - m + 1/2; 0, -2*m)`` (an entire G-function: its
    argument may be on any sheet)."""
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.functions.special.gamma_functions import gamma
    k, m, z = args
    def generic() -> Expr:
        return gamma(2 * m + 1) / gamma(m + k + HALF) * exp(z / 2) \
            * g_function([1 - k], [], [m + HALF], [HALF - m], z)

    def special() -> Expr:
        return gamma(2 * m + 1) / gamma(m - k + HALF) * exp(-z / 2) * z**(m + HALF) \
            * g_function([HALF - m + k], [], [0], [-2 * m], _minus_one() * z)
    return with_cases(generic, [(special, nonpositive_integer_condition(m + k + HALF))])


def _whitw_meijerg(args: tuple[Expr, ...]) -> Expr:
    from sympy_extras.functions.elementary.exponential import exp
    k, m, z = args
    return exp(z / 2) * g_function([], [1 - k], [m + HALF, HALF - m], [], z)


def _whitw_by_m(e: Expr, args: tuple[Expr, ...], hyperform: bool) -> Expr:
    from .whittaker import whittaker_w_by_m
    k, m, z = args
    return with_cases(lambda: whittaker_w_by_m(k, m, z, hyperform), [(lambda: e, integer_condition(2 * m))])


# ---------------------------------------------------------------------
# parabolic cylinder functions

def _pcfd_hyper(args: tuple[Expr, ...]) -> Expr:
    from .parabolic_cylinder import pcfd_hyper_parts
    nu, z = args
    even, odd = pcfd_hyper_parts(nu, z)
    return even + odd


def _pcfd_meijerg(args: tuple[Expr, ...]) -> Expr:
    from sympy_extras.functions.elementary.exponential import exp
    nu, z = args
    return 2**(nu / 2) * exp(z**2 / 4) * g_function([], [HALF - nu / 2], [0, HALF], [], _polar(z)**2 / 2)


def _pcfv_hyper(e: Expr, args: tuple[Expr, ...]) -> Expr:
    from .parabolic_cylinder import pcfv_hyper_form
    a, z = args
    return with_cases(lambda: pcfv_hyper_form(a, z), [(lambda: e, nonpositive_integer_condition(a + HALF))])


def _pcfv_pcfd(e: Expr, args: tuple[Expr, ...]) -> Expr:
    from sympy_extras.functions.elementary.trigonometric import sin
    from sympy_extras.functions.special.gamma_functions import gamma
    from .parabolic_cylinder import pcfd
    a, z = args
    nu = -a - HALF
    return with_cases(lambda: gamma(a + HALF) / pi * (sin(pi * a) * pcfd(nu, z) + pcfd(nu, -z)),
                      [(lambda: e, nonpositive_integer_condition(a + HALF))])


def rules() -> dict[RuleKey, Rule]:
    """The rules keyed by (the class of the node, the target class or
    SymPy name)."""
    from sympy_extras.functions.special.bessel import BesselJ
    from sympy_extras.functions.special.hyper import Hyper, MeijerG
    from . import kelvin as kv, lommel as lm, parabolic_cylinder as pc, struve as st, whittaker as wh

    def flagged(f: Callable[[tuple[Expr, ...], bool], Expr], flag: bool) -> Rule:
        return _args_rule(lambda args: f(args, flag))

    def node_flagged(f: Callable[[Expr, tuple[Expr, ...], bool], Expr], flag: bool) -> Rule:
        return _node_rule(lambda e, args: f(e, args, flag))

    return {
        (st.StruveH, Hyper): flagged(_struve_hyper, False), (st.StruveL, Hyper): flagged(_struve_hyper, True),
        (st.StruveH, MeijerG): flagged(_struve_meijerg, False), (st.StruveL, MeijerG): flagged(_struve_meijerg, True),
        (st.AngerJ, Hyper): flagged(_anger_weber_hyper, False), (st.WeberE, Hyper): flagged(_anger_weber_hyper, True),
        (st.AngerJ, MeijerG): flagged(_anger_weber_meijerg, False),
        (st.WeberE, MeijerG): flagged(_anger_weber_meijerg, True),
        (lm.LommelS1, Hyper): _args_rule(_lommel1_hyper), (lm.LommelS1, MeijerG): _args_rule(_lommel1_meijerg),
        (lm.LommelS1, st.StruveH): _args_rule(_lommel1_struveh),
        (lm.LommelS2, MeijerG): _node_rule(_lommel2_meijerg), (lm.LommelS2, BesselJ): _node_rule(_lommel2_besselj),
        (lm.LommelS2, lm.LommelS1): _node_rule(_lommel2_besselj),
        (kv.KelvinBer, Hyper): flagged(_kelvin_hyper, False), (kv.KelvinBei, Hyper): flagged(_kelvin_hyper, True),
        (kv.KelvinBer, MeijerG): flagged(_kelvin_meijerg, False),
        (kv.KelvinBei, MeijerG): flagged(_kelvin_meijerg, True),
        (kv.KelvinKer, MeijerG): flagged(_kelvin_k_meijerg, False),
        (kv.KelvinKei, MeijerG): flagged(_kelvin_k_meijerg, True),
        (kv.KelvinKer, Hyper): node_flagged(_kelvin_k_hyper, False),
        (kv.KelvinKei, Hyper): node_flagged(_kelvin_k_hyper, True),
        (wh.WhittakerM, Hyper): _args_rule(_whitm_hyper), (wh.WhittakerM, MeijerG): _args_rule(_whitm_meijerg),
        (wh.WhittakerW, MeijerG): _args_rule(_whitw_meijerg),
        (wh.WhittakerW, Hyper): node_flagged(_whitw_by_m, True),
        (wh.WhittakerW, wh.WhittakerM): node_flagged(_whitw_by_m, False),
        (pc.ParabolicCylinderD, Hyper): _args_rule(_pcfd_hyper),
        (pc.ParabolicCylinderD, MeijerG): _args_rule(_pcfd_meijerg),
        (pc.ParabolicCylinderV, Hyper): _node_rule(_pcfv_hyper),
        (pc.ParabolicCylinderV, pc.ParabolicCylinderD): _node_rule(_pcfv_pcfd),
    }


# ---------------------------------------------------------------------
# expand_func

def _pcfd_expand(node: Expr, hints: ExpandHints) -> Optional[Expr]:
    """``pcfd(-1, z) = sqrt(pi/2)*exp(z**2/4)*erfc(z/sqrt(2))`` (DLMF 12.7.5)."""
    from sympy_extras.core.power import sqrt
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.functions.special.error_functions import erfc
    nu, z = [a for a in node.args if isinstance(a, Expr)]
    if nu == Integer(-1):
        return sqrt(pi / 2) * exp(z**2 / 4) * erfc(z / sqrt(Integer(2)))
    return None


def expand_func_rules() -> dict[type, Callable[[Expr, ExpandHints], Optional[Expr]]]:
    """The ``expand_func`` rules keyed by the class of the node."""
    from . import parabolic_cylinder as pc
    return {pc.ParabolicCylinderD: _pcfd_expand}
