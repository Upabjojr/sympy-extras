"""Integral transforms through Meijer G-functions: the rules of the inverse
Laplace transform which :func:`.meijerint.meijerint_inversion` applies when
the rewriting of the transform as G-functions fails, the inverse Mellin
transform over a given strip, and the Hankel and the Fourier sine and
cosine transforms.

The inverse Laplace transform (:func:`laplace_inversion_rules`) of

* a power `C x^{-\\nu}` is `C t^{\\nu - 1}/\\Gamma(\\nu)` for
  `\\operatorname{Re} \\nu > 0` [AS]_ (29.3.7);
* a sum is the sum of the transforms of its terms, grouped by their
  exponential factors (each group a shift of its own);
* `H(x + c)` is `e^{-ct} h(t)` [AS]_ (29.2.12): a quadratic
  `a x^2 + b x + c'` is written `a (x + b/(2a))^2 + \\dots` (the square
  completed), so that `1/(x^2 + 2x + 2)` is that of `e^{-t} \\sin t`; and
  the radicands `a (x + c)` of the powers with exponents which are not
  integers are moved to `a x`, so that `1/(x (x - 1) \\sqrt{x + 3})` is
  `e^{-3t}` times the transform of a rational function of `\\sqrt{x}`;
* a polynomial in `x` with a coefficient which vanishes without being
  `0` (`1 - \\sin^2 w - \\cos^2 w`, proved zero by the structure theorem
  of :mod:`sympy_extras.simplify.structure`) is written without it first,
  and a power `(x^m)^r`, `0 < |m| \\le 2`, as `x^{mr}`, which it is on
  `\\operatorname{Re} x > 0`;
* a rational function is the sum of the transforms of its partial
  fractions;
* a quotient of gamma functions of `x` all of whose poles lie left of a
  line, `F(x) = \\int_0^1 u^{x - 1} \\varphi(u)\\, du`, is `\\varphi(e^{-t})`
  [Doetsch]_ (the substitution `u = e^{-t}`): `\\varphi` is the inverse
  Mellin transform of `F`, a G-function `G^{n,0}_{n,n}` which vanishes
  for `u > 1` [L]_ (section 5.2), and `F` decays like `x^{-\\mu}`,
  `\\operatorname{Re} \\mu > 0`, `\\mu` the excess of the lower parameters
  of the denominators over those of the numerators;
  `\\Gamma(x)/\\Gamma(x + a)` is the transform of
  `(1 - e^{-t})^{a - 1}/\\Gamma(a)`;
* a transform with logarithms or inverse tangents which vanishes at
  infinity is `-g(t)/t`, `g` the inverse transform of its derivative
  [AS]_ (29.2.15): `\\log((x + a)/(x + b))` is that of
  `(e^{-bt} - e^{-at})/t`.

The inverse Mellin transform (:func:`inverse_mellin_transform`) of a
quotient of gamma functions over a strip is a sum of G-functions; their
residue sums are taken on both sides of the contour, the poles left of it
for the small arguments and those right of it for the large ones (Slater's
theorem, [L]_ section 5.2), so that the result is a ``Piecewise`` in
`x < x_0` and `x > x_0` when the two differ (`x_0 = 1` for a G-function of
`x`).

The Hankel transform `\\int_0^\\infty f(r) J_\\nu(kr) r\\, dr` and the sine
and cosine transforms `\\sqrt{2/\\pi}\\int_0^\\infty f(t) \\sin(wt)\\, dt`
(SymPy's normalisations, under which the transforms are their own
inverses) are the integrals of products of two G-functions over
`(0, \\infty)` by :func:`.meijerint.meijerint_definite`, with their
conditions, for a positive transform variable; a negative or real one gets
the parity of the kernel (the cosine even, the sine odd, `J_\\nu` of an
integer order even or odd).

The module works on the objects of :mod:`sympy_extras.core` and imports no
SymPy.

Examples
========

>>> from sympy_extras.core import Symbol, symbols, oo, pi
>>> from sympy_extras.functions import exp, gamma, sin
>>> from sympy_extras.integrals.meijerint import meijerint_inversion
>>> from sympy_extras.integrals.meijer_transforms import inverse_mellin_transform, sine_transform
>>> x, t = symbols('x t')
>>> a = Symbol('a', positive=True)
>>> meijerint_inversion(1/(x**2 + 2*x + 2), x, t)
(exp(-t)*sin(t)*Heaviside(t), True)
>>> meijerint_inversion(gamma(x)/gamma(x + 2), x, t)
((1 - exp(-t))*Heaviside(t), True)
>>> s = Symbol('s')
>>> inverse_mellin_transform(pi/sin(pi*s), s, x, (0, 1))
(1/(x + 1), True)
>>> w = Symbol('w', positive=True)
>>> sine_transform(exp(-a*t), t, w)
(sqrt(2)*w/(sqrt(pi)*(a**2 + w**2)), True)

References
==========

.. [AS] M. Abramowitz, I. A. Stegun, *Handbook of Mathematical
   Functions*, Dover, 1965, sections 29.2 and 29.3.
.. [Doetsch] G. Doetsch, *Introduction to the Theory and Application of
   the Laplace Transformation*, Springer, 1974, chapters 2 and 5.
.. [L] Y. L. Luke, *The special functions and their approximations*,
   volume 1, Academic Press, 1969.
.. [DLMF] NIST Digital Library of Mathematical Functions, section 10.27
   (the Bessel functions of imaginary argument).
.. [PK] R. B. Paris, D. Kaminski, *Asymptotics and Mellin–Barnes
   integrals*, Cambridge University Press, 2001, section 3.1 (the
   inversion theorem: the mean of the one-sided limits at a jump).
"""
from __future__ import annotations

from typing import Callable, Optional

from sympy_extras._timeout import attempt
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import expand, expand_mul
from sympy_extras.core.logic import Boolean, and_, false, to_boolean, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, Infinity, Integer, NegativeInfinity, Rational, oo, pi, zoo
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.relational import Eq, gt, le, lt
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import abs_, re, unpolarify
from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
from sympy_extras.functions.elementary.hyperbolic import Acoth, Atanh
from sympy_extras.functions.elementary.miscellaneous import max_, min_
from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise, piecewise_fold
from sympy_extras.functions.elementary.trigonometric import Acot, Atan, Cos, Sin, cos, sin
from sympy_extras.functions.special.bessel import besselj
from sympy_extras.functions.special.delta_functions import DiracDelta, heaviside
from sympy_extras.functions.special.gamma_functions import Gamma, gamma
from sympy_extras.functions.special.hyper import MeijerG
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.settings import settings
from sympy_extras.simplify.gammasimp import gammasimp
from sympy_extras.simplify.hyperexpand import hyperexpand
from sympy_extras.simplify.powsimp import powsimp

from .meijerint import (ConditionalExpr, _check_antecedents_1, _coeff_mul, _contour_line, _flip_g, _g,
                        _get_coeff_exp, _GammaRewriteError, _inverse_mellin_meijerg, _inversion_in_the_square_root,
                        _is_false, _my_unpolarify, _my_unpolarify_cond, _rewrite_gamma, _rewrite_saxena_1,
                        _split_shift, meijerint_definite)

__all__ = ['laplace_inversion_rules', 'inverse_mellin_transform', 'hankel_transform', 'inverse_hankel_transform',
           'sine_transform', 'cosine_transform', 'inverse_sine_transform', 'inverse_cosine_transform',
           'rotate_bessel']

ZERO = Integer(0)
ONE = Integer(1)

#: the inverse Laplace transform of an expression of the variable, at the
#: time of the caller: ``(value, condition)`` or ``None``
Inverter = Callable[[Expr], Optional[ConditionalExpr]]

#: a rule of the inverse Laplace transform: the transform of ``e(x)`` at
#: ``t``, the inversion of the pieces by the inverter, or ``None``
InversionRule = Callable[[Expr, Symbol, Symbol, Inverter], Optional[ConditionalExpr]]


def _expr(b: Basic) -> Expr:
    if not isinstance(b, Expr):
        raise TypeError("an expression is expected, got %s" % (b,))
    return b


# ---------------------------------------------------------------------------
# the inverse Laplace transform

def _power_rule(e: Expr, x: Symbol, t: Symbol, invert: Inverter) -> Optional[ConditionalExpr]:
    """``C*x**(-nu)`` is the transform of ``C*t**(nu - 1)/gamma(nu)`` for
    ``re(nu) > 0`` ([AS] 29.3.7); a polynomial (``nu`` a nonpositive
    integer) is that of no function."""
    try:
        C, b = _get_coeff_exp(e, x)
    except ValueError:
        return None
    nu = -b
    if b == 0 or (nu.is_integer is True and nu.is_nonpositive is True):
        return None
    cond = _my_unpolarify_cond(gt(re(nu), 0))
    if _is_false(cond):
        return None
    return C * t**(nu - 1) / gamma(nu) * heaviside(t), cond


def _may_hide_zero(c: Expr) -> bool:
    """Whether the coefficient ``c`` may be zero without being 0: it has a
    sum and a function or a power with an exponent which is not an integer
    (a polynomial in the parameters with rational coefficients is
    expanded, and its zero is 0)."""
    from sympy_extras.core.function import Application
    if c.is_Rational:
        return False
    nodes = list(preorder_traversal(c))
    return any(isinstance(node, Add) for node in nodes) and \
        any(isinstance(node, Application) or (isinstance(node, Pow) and not node.exp.is_Integer) for node in nodes)


def _hidden_zeros_rule(e: Expr, x: Symbol, t: Symbol, invert: Inverter) -> Optional[ConditionalExpr]:
    """A polynomial in ``x`` in ``e`` with a coefficient which is zero
    without being 0 (``1 - sin(w)**2 - cos(w)**2``, proved zero by
    :func:`sympy_extras.simplify.structure.is_zero`): ``e`` with the
    coefficient removed. The square completed in ``x**2 + 2*sin(w)*x +
    1 - cos(w)**2`` leaves such a constant term ``d``, and the inverse
    transform of ``1/(x**2 + d)``, ``sin(sqrt(d)*t)/sqrt(d)``, was then a
    quotient by zero at every ``w`` (sympy/sympy#32173 LI6)."""
    from sympy_extras.polys.polytools import Poly
    from sympy_extras.simplify.structure import is_zero
    rule: dict[Basic, Basic] = {}
    for node in preorder_traversal(e):
        if not isinstance(node, Add) or node in rule or not node.has(x) or not node.is_polynomial(x):
            continue
        try:
            terms = Poly(node, x).terms()
        except (BasePolynomialError, ValueError, TypeError):
            continue
        kept: list[Expr] = []
        removed = False
        for (k,), c in terms:
            if _may_hide_zero(c) and is_zero(c) is True:
                removed = True
            else:
                kept.append(c * x**k)
        if removed:
            rule[node] = add(*kept)
    if not rule:
        return None
    simpler = _expr(e.xreplace(rule))
    # (a denominator which is zero altogether: no transform)
    if simpler == e or simpler.has(zoo, S.NaN):
        return None
    return invert(simpler)


def _nested_powers_rule(e: Expr, x: Symbol, t: Symbol, invert: Inverter) -> Optional[ConditionalExpr]:
    """``(x**m)**r`` with a rational ``m``, ``0 < |m| <= 2``, is
    ``x**(m*r)`` on the half-plane ``re(x) > 0`` (``|m*arg(x)| < pi``
    there), which determines the transform: ``sqrt(x**2)/(sqrt(x) + 1)**3``
    is that of ``x/(sqrt(x) + 1)**3`` (sympy/sympy#32173 LI7: SymPy took it
    for ``sqrt(x)/(sqrt(x) + 1)**3``). ``(x**3)**(1/2)`` has its cuts on the
    rays ``arg(x) = +-pi/3``, inside every right half-plane: no Laplace
    transform, left alone."""
    rule: dict[Basic, Basic] = {}
    for node in preorder_traversal(e):
        if isinstance(node, Pow) and isinstance(node.base, Pow) and node.base.base == x and not node.exp.has(x):
            m = node.base.exp
            if isinstance(m, Rational) and m.p != 0 and abs(m.p) <= 2 * m.q:
                rule[node] = x**(m * node.exp)
    if not rule:
        return None
    simpler = _expr(e.xreplace(rule))
    return None if simpler == e else invert(simpler)


def _invert_terms(pieces: list[Expr], invert: Inverter) -> Optional[ConditionalExpr]:
    """The sum of the inverse transforms of ``pieces``."""
    value: Expr = ZERO
    cond: Boolean = true
    for piece in pieces:
        found = invert(piece)
        if found is None:
            return None
        value = value + found[0]
        cond = and_(cond, found[1])
        if _is_false(cond):
            return None
    return value, cond


def _shift_groups(e: Expr, x: Symbol) -> Optional[list[Expr]]:
    """The terms of ``e`` (its products multiplied out) grouped by their
    exponential factors linear in ``x``, each group summed; ``None`` when
    ``e`` is not a sum."""
    expanded = expand_mul(e)
    if not isinstance(expanded, Add):
        return None
    groups: dict[Expr, list[Expr]] = {}
    for term in expanded.args:
        term_ = _expr(term)
        _, shift = _split_shift(term_, x)
        groups.setdefault(shift, []).append(term_)
    return [add(*terms) for terms in groups.values()]


def _shifts_rule(e: Expr, x: Symbol, t: Symbol, invert: Inverter) -> Optional[ConditionalExpr]:
    """A sum whose terms have different exponential factors (shifts): each
    group of the terms with one shift as a whole (``(1 - exp(-a*x))/x``
    is the transform of ``Heaviside(t) - Heaviside(t - a)``)."""
    groups = _shift_groups(e, x)
    if groups is None or len(groups) < 2:
        return None
    return _invert_terms(groups, invert)


def _terms_rule(e: Expr, x: Symbol, t: Symbol, invert: Inverter) -> Optional[ConditionalExpr]:
    """A sum term by term, when it cannot be inverted as a whole."""
    expanded = expand_mul(e)
    if not isinstance(expanded, Add):
        return None
    return _invert_terms([_expr(term) for term in expanded.args], invert)


def _quadratic_centre(base: Expr, x: Symbol) -> Optional[Expr]:
    """``b/(2*a)`` for ``base = a*x**2 + b*x + c`` (``a``, ``b``, ``c`` free
    of ``x``, ``b`` not zero); ``None`` otherwise."""
    from sympy_extras.polys.polytools import Poly
    if not base.is_polynomial(x):
        return None
    try:
        p = Poly(base, x)
    except (BasePolynomialError, ValueError, TypeError):
        return None
    if p.degree() != 2:
        return None
    a, b, _ = p.all_coeffs()
    if b == 0 or b.has(x) or a.has(x):
        return None
    return _expr(b / (2 * a))


def _completed_square_rule(e: Expr, x: Symbol, t: Symbol, invert: Inverter) -> Optional[ConditionalExpr]:
    """``H(x + c)`` is the transform of ``exp(-c*t)*h(t)`` ([AS] 29.2.12):
    when every quadratic of ``e`` (the bases of its powers, its factors) is
    ``a*(x + c)**2 + d`` with one ``c``, ``e(x - c)`` is inverted."""
    centres: set[Expr] = set()
    for node in preorder_traversal(e):
        if isinstance(node, Pow) and node.base.has(x):
            centre = _quadratic_centre(node.base, x)
            if centre is not None:
                centres.add(centre)
        elif isinstance(node, Mul):
            for factor_ in node.args:
                if isinstance(factor_, Add) and factor_.has(x):
                    centre = _quadratic_centre(factor_, x)
                    if centre is not None:
                        centres.add(centre)
    if len(centres) != 1:
        return None
    return _shifted_inversion(e, x, t, centres.pop(), invert)


def _shifted_inversion(e: Expr, x: Symbol, t: Symbol, c: Expr, invert: Inverter) -> Optional[ConditionalExpr]:
    """``exp(-c*t)*h(t)``, ``h`` the inverse transform of ``e(x - c)``
    with its polynomials in ``x`` expanded ([AS] 29.2.12)."""
    shifted = _expr(e.subs(x, x - c))
    rule: dict[Basic, Basic] = {}
    for node in preorder_traversal(shifted):
        if isinstance(node, Pow) and node.base.has(x) and node.base.is_polynomial(x):
            rule[node.base] = expand(node.base)
        elif isinstance(node, Add) and node.has(x) and node.is_polynomial(x):
            rule[node] = expand(node)
    shifted = _expr(shifted.xreplace(rule)) if rule else shifted
    if shifted == e:
        return None
    found = invert(shifted)
    if found is None:
        return None
    return exp(-c * t) * found[0], found[1]


def _linear_centre(base: Expr, x: Symbol) -> Optional[Expr]:
    """``c`` for ``base = a*(x + c)`` (``a``, ``c`` free of ``x``);
    ``None`` otherwise."""
    from sympy_extras.polys.polytools import Poly
    if not base.is_polynomial(x):
        return None
    try:
        p = Poly(base, x)
    except (BasePolynomialError, ValueError, TypeError):
        return None
    if p.degree() != 1:
        return None
    a, c = p.all_coeffs()
    if a.has(x) or c.has(x):
        return None
    return _expr(c / a)


def _radicand_shift_rule(e: Expr, x: Symbol, t: Symbol, invert: Inverter) -> Optional[ConditionalExpr]:
    """The shift ``H(x + c)`` of [AS] 29.2.12 for the radicands: when every
    power of ``e`` with an exponent which is not an integer has a base
    ``a*(x + c)``, with one ``c`` which is not 0, ``e(x - c)`` is inverted:
    ``1/(x*(x - 1)*sqrt(x + 3))`` is the transform of ``exp(-3*t)*h(t)``,
    ``h`` the inverse transform of ``1/((x - 3)*(x - 4)*sqrt(x))``, a
    rational function of ``sqrt(x)`` (sympy/sympy#32173 LI2: SymPy's
    entry for ``1/(x*(x - a)*sqrt(x))`` was applied to ``sqrt(x + b)``)."""
    centres: set[Expr] = set()
    for node in preorder_traversal(e):
        if isinstance(node, Pow) and node.base.has(x) and not node.exp.is_Integer:
            if node.exp.has(x):
                return None
            centre = _linear_centre(node.base, x)
            if centre is None:
                return None
            centres.add(centre)
    if len(centres) != 1:
        return None
    c = centres.pop()
    if c == 0:
        return None
    return _shifted_inversion(e, x, t, c, invert)


def _partial_fractions_rule(e: Expr, x: Symbol, t: Symbol, invert: Inverter) -> Optional[ConditionalExpr]:
    """A rational function term by term, by its partial fractions."""
    from sympy_extras.polys.partfrac import apart
    if not e.is_rational_function(x):
        return None
    decomposed = attempt(lambda: apart(e, x), settings.timeout, native=True)
    if decomposed is None or not isinstance(decomposed, Add):
        return None
    return _invert_terms([_expr(term) for term in decomposed.args], invert)


def _square_root_rule(e: Expr, x: Symbol, t: Symbol, invert: Inverter) -> Optional[ConditionalExpr]:
    """A proper rational function of ``sqrt(x)`` with simple poles
    (:func:`.meijerint._inversion_in_the_square_root`)."""
    return _inversion_in_the_square_root(e, x, t)


def _series_piece(expansion: Expr, z: Symbol, inside: Expr) -> Optional[Expr]:
    """The expression of ``expansion`` (a ``Piecewise`` of ``hyperexpand``
    or not) which holds at the point ``inside`` of the region where its
    series converge; ``None`` when there is none without G-functions."""
    if not isinstance(expansion, Piecewise):
        return None if expansion.has(MeijerG) else expansion
    for pair in expansion.args:
        held = pair.cond.subs(z, inside)
        if held is true and not pair.expr.has(MeijerG):
            return pair.expr
    return None


def _gamma_quotient_rule(e: Expr, x: Symbol, t: Symbol, invert: Inverter) -> Optional[ConditionalExpr]:
    """A quotient of gamma functions of ``x`` (with rational factors), all
    its poles left of a line, as the Mellin transform ``Integral(u**(x - 1)
    *phi(u), (u, 0, 1))``: the transform of ``phi(exp(-t))`` [Doetsch].

    ``phi`` is the inverse Mellin transform, ``fac*G^{0,n}_{n,n}(C/u**k |
    a; b)`` ([L] 5.2), which vanishes for ``u**k > C``: for ``t <
    -log(C)/k``. A Laplace transform needs ``C <= 1``; the Mellin
    transform of ``phi`` exists for ``re(sum(a) - sum(b)) > 0`` (``e``
    decays like a power then), the case ``p = q``, ``delta = 0`` of
    [P], section 2.24.2."""
    from sympy_extras.functions.combinatorial.factorials import FallingFactorial, RisingFactorial
    from sympy_extras.functions.special.beta_functions import Beta
    rewritten = _expr(e.rewrite(Beta, Gamma)) if e.has(Beta) else e
    if rewritten.has(RisingFactorial, FallingFactorial):
        rewritten = _expr(rewritten.rewrite(RisingFactorial, Gamma).rewrite(FallingFactorial, Gamma))
    if not any(g.has(x) for g in rewritten.atoms(Gamma)):
        return None
    # a quotient which is a rational function (gamma(x)/gamma(x + 1))
    simpler = attempt(lambda: gammasimp(rewritten), settings.timeout, native=True)
    if simpler is not None and simpler != rewritten and not any(g.has(x) for g in simpler.atoms(Gamma)):
        return invert(simpler)
    try:
        an, ap, bm, bq, C, k, fac = _rewrite_gamma(rewritten, x, None, oo)
    except (_GammaRewriteError, ValueError, TypeError, BasePolynomialError):
        return None
    if ap or bm or len(an) != len(bq) or not an or k.is_positive is not True or C.is_positive is not True:
        return None
    u = Dummy('u', positive=True)
    phi = _flip_g(_g(an, [], [], bq, C / u**k))
    expanded = attempt(lambda: hyperexpand(phi, place=ZERO), settings.timeout, native=True)
    expansion = None if expanded is None else _series_piece(expanded, u, Rational(1, 2))
    if expansion is None:
        return None
    cond = _my_unpolarify_cond(and_(gt(re(add(*an) - add(*bq)), 0), le(C, 1)))
    if _is_false(cond):
        return None
    start = _expr(-log(C) / k)
    value = fac * _expr(expansion.subs(u, exp(-t))) * heaviside(t - start)
    return _my_unpolarify(value), cond


def _logarithm_free(e: Expr) -> bool:
    return not e.has(Log, Atan, Acot, Atanh, Acoth)


def _derivative_rule(e: Expr, x: Symbol, t: Symbol, invert: Inverter) -> Optional[ConditionalExpr]:
    """``F`` with logarithms or inverse tangents, ``F(oo) = 0``: the
    transform of ``g(t)/t``, ``g`` the inverse transform of ``-F'``
    ([AS] 29.2.15, ``L[g(t)/t](s) = Integral(L[g](u), (u, s, oo))``)."""
    from sympy_extras.core.limits import Limit, limit
    from sympy_extras.polys.partfrac import apart
    from sympy_extras.polys.polytools import cancel
    if _logarithm_free(e):
        return None
    derivative = attempt(lambda: cancel(-e.diff(x)), settings.timeout, native=True)
    if derivative is None or not _logarithm_free(derivative) or derivative == 0:
        return None
    pieces: Expr = derivative
    if derivative.is_rational_function(x):
        decomposed = attempt(lambda: apart(derivative, x), settings.timeout, native=True)
        pieces = derivative if decomposed is None else decomposed
    at_infinity = attempt(lambda: limit(e, x, oo), settings.timeout, native=True)
    if at_infinity is None or at_infinity.has(Limit) or at_infinity != 0:
        return None
    found = invert(pieces)
    if found is None or found[0].has(DiracDelta):
        return None
    return found[0] / t, found[1]


def rotate_bessel(e: Expr) -> Expr:
    """``e`` with the Bessel functions ``besseli(nu, w*exp_polar(+-I*pi/2))``
    and ``besselj(nu, w*exp_polar(+-I*pi/2))`` written as
    ``exp(+-I*pi*nu/2)*besselj(nu, w)`` and ``exp(+-I*pi*nu/2)*besseli(nu,
    w)`` ([DLMF] 10.27.6: ``I_nu(z) = z**nu*g(z**2)`` and ``J_nu(z) =
    z**nu*g(-z**2)`` with one entire ``g``, so that the identities hold on
    every sheet, the power ``w**nu`` the same on both sides), which the
    expansions of the inverse transforms leave with polar arguments.

    >>> from sympy_extras.core import I, Symbol, pi
    >>> from sympy_extras.functions import besseli, exp_polar
    >>> from sympy_extras.integrals.meijer_transforms import rotate_bessel
    >>> nu, w = Symbol('nu'), Symbol('w', positive=True)
    >>> rotate_bessel(besseli(nu, w*exp_polar(I*pi/2)))
    exp(I*pi*nu/2)*besselj(nu, w)
    """
    from sympy_extras.functions.elementary.exponential import ExpPolar
    from sympy_extras.functions.special.bessel import BesselI, BesselJ, besseli

    def rotated(node: Basic) -> Optional[Expr]:
        if not isinstance(node, (BesselI, BesselJ)):
            return None
        order, argument = _expr(node.args[0]), _expr(node.args[1])
        for factor_ in Mul.make_args(argument):
            if isinstance(factor_, ExpPolar):
                turn = _expr(factor_.args[0]) / (I * pi)
                if turn in (Rational(1, 2), Rational(-1, 2)):
                    rest = _expr(argument / factor_)
                    if rest.has(ExpPolar):
                        return None
                    other = besselj(order, rest) if isinstance(node, BesselI) else besseli(order, rest)
                    return exp(turn * I * pi * order) * other
        return None

    rule: dict[Basic, Basic] = {}
    for node in preorder_traversal(e):
        if node not in rule:
            found = rotated(node)
            if found is not None:
                rule[node] = found
    if not rule:
        return e
    # the factors exp(I*pi*c) of the polar powers and of the rotation together
    combined = powsimp(_expr(e.xreplace(rule)), deep=True, combine='exp')
    exponents: dict[Basic, Basic] = {node: exp(expand_mul(_expr(node.args[0])))
                                     for node in combined.atoms(Exp) if node.args[0].has(I)}
    return _expr(combined.xreplace(exponents)) if exponents else combined


#: the rules tried before the rewriting as G-functions
_EARLY_RULES: tuple[InversionRule, ...] = (_hidden_zeros_rule, _nested_powers_rule, _power_rule, _shifts_rule)

#: the rules tried after it, in this order
_LATE_RULES: tuple[InversionRule, ...] = (_completed_square_rule, _partial_fractions_rule, _square_root_rule,
                                          _radicand_shift_rule, _gamma_quotient_rule, _terms_rule, _derivative_rule)


def laplace_inversion_rules(e: ExprLike, x: Symbol, t: Symbol, invert: Inverter,
                            before: bool = False) -> Optional[ConditionalExpr]:
    """The inverse Laplace transform of ``e`` (no exponential factor linear
    in ``x``) at ``t`` by the first rule which applies (module
    docstring): with ``before`` those tried before the rewriting as
    G-functions (a power, a sum of terms with different shifts), else
    those tried after it (a completed square, partial fractions, a
    rational function of ``sqrt(x)``, a quotient of gamma functions, a
    sum term by term, the derivative rule for logarithms). ``invert``
    inverts the pieces (it is :func:`.meijerint.meijerint_inversion`'s
    own inversion, which applies the shifts). ``None`` when no rule
    applies.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, symbols
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.meijerint import meijerint_inversion
    >>> x, t = symbols('x t')
    >>> a, nu = Symbol('a', positive=True), Symbol('nu')
    >>> meijerint_inversion(1/x**nu, x, t)
    (t**(nu - 1)*Heaviside(t)/gamma(nu), re(nu) > 0)
    >>> meijerint_inversion(log(1 + a/x), x, t)
    ((1 - exp(-a*t))*Heaviside(t)/t, True)
    """
    from sympy_extras.core.exprtools import factor_terms
    e_ = to_expr(e)
    for rule in (_EARLY_RULES if before else _LATE_RULES):
        found = rule(e_, x, t, invert)
        if found is not None:
            return factor_terms(found[0]), found[1]
    return None


# ---------------------------------------------------------------------------
# the inverse Mellin transform

def _point_of(strip: tuple[Expr, Expr]) -> Optional[Expr]:
    """A point strictly inside the strip ``(a, b)``: the middle, or one
    unit from the finite end; ``None`` for the whole plane."""
    a, b = strip
    if isinstance(a, NegativeInfinity) and isinstance(b, Infinity):
        return None
    if isinstance(a, NegativeInfinity):
        return b - 1
    if isinstance(b, Infinity):
        return a + 1
    return (a + b) / 2


def _mellin_condition(g: MeijerG, x: Symbol, s0: Expr) -> Boolean:
    """The condition under which the Mellin transform of ``g`` (a
    G-function of ``x``) converges at ``s0``: that of
    ``Integral(x**(s0 - 1)*g, (x, 0, oo))`` ([L] 5.6.1, [P] 2.24.2)."""
    C, h = _rewrite_saxena_1(ONE, x**(s0 - 1), g, x)
    return _my_unpolarify_cond(_check_antecedents_1(h, x))


#: a term ``C*x**alpha*G(c*x**b)`` of an inverse Mellin transform: ``G``, ``alpha`` and ``b``
_GTerm = tuple[MeijerG, Expr, Expr]


def _g_term(term: Expr, x: Symbol) -> Optional[_GTerm]:
    """``(G, alpha, b)`` for ``term == C*x**alpha*G(c*x**b)`` with ``b`` a
    real number of known sign; ``None`` otherwise."""
    _, factors = _coeff_mul(term, x)
    gs = [f for f in factors if isinstance(f, MeijerG)]
    if len(gs) != 1:
        return None
    alpha: Expr = ZERO
    for f in factors:
        if f is gs[0]:
            continue
        if f == x:
            alpha = alpha + 1
        elif isinstance(f, Pow) and f.base == x and not f.exp.has(x):
            alpha = alpha + f.exp
        else:
            return None
    try:
        _, b = _get_coeff_exp(gs[0].argument, x)
    except ValueError:
        return None
    if b.is_extended_real is not True or (b.is_positive is not True and b.is_negative is not True):
        return None
    return gs[0], alpha, b


def _scaled_end(scale: Expr, end: Expr) -> Expr:
    """``scale*end`` for a positive ``scale``, an infinite ``end`` kept."""
    return end if end == oo or end == -oo else scale * end


def _separation_strip(term: _GTerm) -> tuple[Expr, Expr]:
    """The strip of ``Re s`` whose vertical lines separate the poles of the
    Mellin–Barnes integrand of the term: its inverse Mellin transform over a
    strip is the term only when the strip lies inside this one.

    ``G(z) = (1/2 pi i) Integral(... Gamma(b_j - u) ... Gamma(1 - a_j + u) ... z**u, u)``
    with the poles ``b_j + k`` (``j <= m``) right of the contour and
    ``a_j - 1 - k`` (``j <= n``) left of it ([L] 5.2); for ``z = c*x**b`` the
    variable of the Mellin transform is ``s = -b*u``, moved by ``-alpha``
    for the factor ``x**alpha``."""
    g, alpha, b = term
    left = max_(*[re(a) - 1 for a in g.an]) if g.an else S.NegativeInfinity
    right = min_(*[re(c) for c in g.bm]) if g.bm else S.Infinity
    if b.is_positive is True:
        lower, upper = _scaled_end(b, -right), _scaled_end(b, -left)
    else:
        lower, upper = _scaled_end(-b, left), _scaled_end(-b, right)
    shift = re(alpha)
    return (lower if lower == -oo else lower - shift), (upper if upper == oo else upper - shift)


def _at_most(a: Expr, b: Expr) -> Boolean:
    """``a <= b`` for the ends of strips (``-oo`` and ``oo`` allowed)."""
    if b == oo or a == -oo:
        return true
    if a == oo or b == -oo:
        return false
    return to_boolean(le(a, b))


def _within(inner: tuple[Expr, Expr], outer: tuple[Expr, Expr]) -> Boolean:
    """The condition for the strip ``inner`` to lie inside ``outer``."""
    return and_(_at_most(outer[0], inner[0]), _at_most(inner[1], outer[1]))


def _term_poles(term: _GTerm, strip: tuple[Expr, Expr]) -> Optional[list[Expr]]:
    """The poles of the Mellin–Barnes integrand of the term strictly inside
    the strip (finite numbers at both ends); ``None`` when a parameter is
    not a real number."""
    from sympy_extras.functions.elementary.integers import ceiling, floor
    g, alpha, b = term
    lo, hi = strip
    found: list[Expr] = []
    # s(k) = s0 + step*k, k = 0, 1, ...: the right poles b_j + k, the left ones a_j - 1 - k
    families = [(-b * c - alpha, -b) for c in g.bm] + [(-b * (a - 1) - alpha, b) for a in g.an]
    for s0, step in families:
        if not (s0.is_number and s0.is_extended_real is True and step.is_number):
            return None
        bounds = sorted([(lo - s0) / step, (hi - s0) / step], key=lambda e: float(e))
        first, last = max(0, int(floor(bounds[0]))), int(ceiling(bounds[1]))
        for k in range(first, last + 1):
            pole = s0 + step * k
            if lt(lo, pole) is true and lt(pole, hi) is true:
                found.append(pole)
    return found


def _removable(F: Expr, s: Symbol, poles: list[Expr]) -> bool:
    """Whether ``F`` has a finite limit at each of the ``poles``."""
    from sympy_extras.core.limits import Limit, limit
    for pole in poles:
        value = attempt(lambda: limit(F, s, pole), settings.timeout, native=True)
        if value is None or value.has(Limit) or value.is_finite is not True:
            return False
    return True


def _boundary(g: MeijerG, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """The point ``x0 > 0`` at which the argument ``c*x**b`` of ``g`` has
    modulus 1, and ``b``; ``None`` when ``b`` is not a nonzero real
    number."""
    try:
        c, b = _get_coeff_exp(g.argument, x)
    except ValueError:
        return None
    if b.is_extended_real is not True or b == 0:
        return None
    return _expr(abs_(unpolarify(c))**(-1 / b)), b


def _one_sided_limit(e: Expr, x: Symbol, x0: Expr, direction: str) -> Optional[Expr]:
    from sympy_extras.core.limits import Limit, limit
    found = attempt(lambda: limit(e, x, x0, direction), settings.timeout, native=True)
    if found is None or found.has(Limit) or found.is_finite is not True:
        return None
    return found


def _expand_on_both_sides(term: Expr, x: Symbol) -> Expr:
    """``C*G`` with ``G`` a G-function of ``x`` with as many upper as lower
    parameters: the residues left of the contour for small ``x``, those
    right of it for large ``x``, as a ``Piecewise`` in ``x < x0`` and ``x >
    x0`` (one expression when they agree); at ``x0`` the mean of the
    one-sided limits ([PK] 3.1; their common value where the function is
    continuous), the G-function there when they are not found.
    ``hyperexpand`` for another ``G``."""
    from sympy_extras.polys.polytools import cancel
    C, factors = _coeff_mul(term, x)
    gs = [f for f in factors if isinstance(f, MeijerG)]
    if len(gs) != 1 or len(gs[0].ap) != len(gs[0].bq):
        return _my_unpolarify(hyperexpand(term))
    g = gs[0]
    rest = C * mul(*[f for f in factors if not isinstance(f, MeijerG)])
    found = _boundary(g, x)
    if found is None:
        return _my_unpolarify(hyperexpand(term))
    x0, b = found
    small, large = (ZERO, zoo) if b.is_positive is True else (zoo, ZERO)
    left = _series_piece(_my_unpolarify(hyperexpand(g, place=small)), x, x0 / 2)
    right = _series_piece(_my_unpolarify(hyperexpand(g, place=large)), x, 2 * x0)
    if left is None or right is None:
        return _my_unpolarify(hyperexpand(term))
    difference = attempt(lambda: cancel(left - right), settings.timeout, native=True)
    if difference is not None and difference == 0:
        return rest * left
    below = _one_sided_limit(left, x, x0, '-')
    above = _one_sided_limit(right, x, x0, '+')
    if below is not None and above is not None and cancel(below - above) == 0:
        return rest * piecewise((left, le(x, x0)), (right, true))
    at: Expr = _expr(g.subs(x, x0)) if below is None or above is None else (below + above) / 2
    return rest * piecewise((left, lt(x, x0)), (right, gt(x, x0)), (at, true))


def inverse_mellin_transform(F: ExprLike, s: Symbol, x: Symbol,
                             strip: tuple[ExprLike, ExprLike]) -> Optional[ConditionalExpr]:
    """The inverse Mellin transform
    `f(x) = \\frac{1}{2\\pi i}\\int_{c - i\\infty}^{c + i\\infty} F(s) x^{-s}\\, ds`
    of ``F``, ``c`` in the strip ``(a, b)`` (``-oo`` and ``oo`` allowed),
    for ``x > 0``, with the condition under which it holds; ``None`` when
    ``F`` is not a quotient of gamma functions (sines, cosines, tangents,
    rational and exponential factors allowed) or the strip is crossed by
    a pole.

    The value is a sum of G-functions, each written as the sum of its
    residues: those of the poles left of the contour for small ``x`` and
    those right of it for large ``x`` (Slater's theorem). When the two
    differ the value is a ``Piecewise`` in ``x < x0`` and ``x > x0`` (``x0
    = 1`` for a G-function of ``x``) with, at ``x = x0``, the mean of the
    one-sided limits (the inversion theorem, [PK] 3.1) or, when they are
    not found, the G-function there. The condition is that the strip
    separates the poles of the Mellin-Barnes integrand of each G-function
    (decided, or a condition on the parameters when a pole's side is not:
    ``1/(s - a)`` over ``(0, 1)`` with the pole put right of the strip needs
    ``re(a) >= 1``) and that its Mellin transform converges at a point of
    the strip ([L] 5.6.1): ``F`` is then the transform of ``f``. The terms
    of a sum whose poles in a finite strip cancel are inverted on one line
    of it; over an infinite strip such a sum has no inverse here.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, symbols, pi, oo
    >>> from sympy_extras.functions import gamma, sin
    >>> from sympy_extras.integrals.meijer_transforms import inverse_mellin_transform
    >>> s, x = symbols('s x')
    >>> inverse_mellin_transform(gamma(s), s, x, (0, oo))
    (exp(-x), True)
    >>> inverse_mellin_transform(gamma(s), s, x, (-1, 0))
    (-1 + exp(-x), True)
    >>> inverse_mellin_transform(1/s, s, x, (0, oo))
    (Piecewise((1, x < 1), (0, x > 1), (1/2, True)), True)
    >>> a = Symbol('a')
    >>> inverse_mellin_transform(1/(s - a), s, x, (-oo, 1))
    (Piecewise((0, x < 1), (-1/x**a, x > 1), (-1/2, True)), (1 <= re(a)) & (re(a) > 0))
    """
    F_ = to_expr(F)
    ends = (to_expr(strip[0]), to_expr(strip[1]))
    if ends[0].is_extended_real is False or ends[1].is_extended_real is False:
        return None
    if lt(ends[0], ends[1]) is false:
        return None
    xp = Dummy('x', positive=True)
    F_ = _expr(F_.subs(x, xp))
    found = attempt(lambda: _inverse_mellin_meijerg(F_, s, xp, ends), settings.timeout, native=True)
    if found is None or found.has(S.NaN, S.ComplexInfinity):
        return None
    terms: list[_GTerm] = []
    for term in Add.make_args(found):
        g_term = _g_term(term, xp)
        if g_term is None:
            return None
        terms.append(g_term)
    # each term is the inverse of its part of F over the whole strip only
    # when the strip separates the poles of its Mellin-Barnes integrand: a
    # pole whose side was not decided was put right of the strip (1/(s - a)
    # over (0, oo) gave -Heaviside(x - 1)/x**a with re(a) > 1, sympy/sympy#32173
    # MH5, MH11), and the terms of a sum were inverted with a pole inside the
    # strip on different sides ((2**s - 1)/s written as two gamma quotients
    # over (-oo, oo) gave 1 + the window, MH1)
    cond: Boolean = and_(*[_within(ends, _separation_strip(term)) for term in terms])
    s0 = _point_of(ends)
    if _is_false(cond):
        # the terms inverted on one line of a finite strip: right when F is
        # regular in the strip, the poles of the terms there cancelling
        line = _contour_line(ends)
        if line is None or not all(_within((line, line), _separation_strip(term)) is true for term in terms):
            return None
        poles: list[Expr] = []
        for entry in terms:
            inside = _term_poles(entry, ends)
            if inside is None:
                return None
            poles += inside
        if not _removable(F_, s, poles):
            return None
        cond, s0 = true, line
    value: Expr = ZERO
    for term, (g, alpha, _) in zip(Add.make_args(found), terms):
        if s0 is not None:
            cond = and_(cond, _mellin_condition(g, xp, s0 + alpha))
            if _is_false(cond):
                return None
        expanded = attempt(lambda: _expand_on_both_sides(term, xp), settings.timeout, native=True)
        if expanded is None:
            return None
        value = value + expanded
    value = piecewise_fold(value) if value.has(Piecewise) else value
    return _expr(value.subs(xp, x)), to_boolean(cond.subs(xp, x))


# ---------------------------------------------------------------------------
# the Hankel, sine and cosine transforms

def _size(e: Basic) -> int:
    return 1 + sum(_size(a) for a in e.args)


def _tidy(value: Expr) -> Expr:
    """``value`` simplified (the native ``simplify``, within the time limit)
    when that is not longer; the hyperbolic functions as exponentials
    first (``cosh(a*w) - sinh(a*w)`` is ``exp(-a*w)``)."""
    from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh
    from sympy_extras.simplify.simplify import simplify
    candidate = _expr(value.rewrite(Exp)) if value.has(Sinh, Cosh) and not value.has(Piecewise) else value
    simpler = attempt(lambda: simplify(candidate), settings.timeout, native=True)
    if simpler is None or simpler.has(S.NaN) or _size(simpler) > _size(value):
        return value
    return simpler


def _transform(f: Expr, t: Symbol, w: Expr, kernel: Callable[[Expr], Expr],
               factor_: Expr, parity: int) -> Optional[ConditionalExpr]:
    """``factor_*Integral(f(t)*kernel(w*t), (t, 0, oo))`` by
    :func:`.meijerint.meijerint_definite`, computed for a positive ``w``.

    A ``w`` without assumptions is taken positive. For a negative or a real
    ``w`` the value at ``|w|`` is reflected by the ``parity`` of the kernel
    (``1`` for the cosine, ``-1`` for the sine; ``0`` for one of no parity,
    the Bessel function of a symbolic order, whose transform is then given
    for a positive ``w`` only): the formula for ``w > 0`` is not the value at
    a negative ``w`` (the cosine transform of ``x**(-1/3)`` at a negative
    ``kn`` was ``kn**(-2/3)`` times a constant, complex where the transform
    is real, sympy/sympy#32173 MH6). At ``w = 0`` the sine transform is 0;
    the value of the cosine transform there is the limit of the formula
    when that is finite (the integral of ``f`` converges then)."""
    from sympy_extras.functions.elementary.complexes import sign
    wp = Dummy('w', positive=True)
    tp = Dummy('t', positive=True)
    integrand = _expr(f.subs(t, tp)) * kernel(wp * tp)
    found = attempt(lambda: meijerint_definite(integrand, tp, ZERO, oo), settings.timeout, native=True)
    if found is None:
        return None
    value, cond = found
    if _is_false(cond) or value.has(S.NaN):
        return None
    positive = _tidy(factor_ * value)
    if w.is_positive is True or w.is_extended_real is not True:
        return _expr(positive.subs(wp, w)), to_boolean(cond.subs(wp, w))
    if parity == 0:
        return None
    if w.is_negative is True:
        return _expr(parity * positive.subs(wp, -w)), to_boolean(cond.subs(wp, -w))
    # a real w of unknown sign: the formula itself when it has the parity
    # of the kernel, the value at |w| reflected otherwise
    direct = _expr(positive.subs(wp, w))
    reflected = attempt(lambda: expand(_expr(direct.subs(w, -w)) - parity * direct), settings.timeout, native=True)
    if reflected is not None and reflected == 0:
        result = direct
    else:
        result = _expr(positive.subs(wp, abs_(w)))
        if parity < 0:
            result = sign(w) * result
    condition = to_boolean(cond.subs(wp, abs_(w)))
    if parity < 0:
        at_zero = _expr(result.subs(w, ZERO))
        if at_zero != 0:
            result = piecewise((ZERO, Eq(w, ZERO)), (result, true))
    return result, condition


def _trigonometric_factor(f: Expr, t: Symbol) -> Optional[tuple[Expr, Expr, bool]]:
    """``(g, b, True)`` for ``f == g*sin(b*t)``, ``(g, b, False)`` for ``f ==
    g*cos(b*t)``, ``b`` a nonzero real constant; ``None`` otherwise."""
    for factor_ in Mul.make_args(f):
        if isinstance(factor_, (Sin, Cos)) and len(factor_.args) == 1:
            argument = _expr(factor_.args[0])
            b = _expr(argument.diff(t))
            if b.has(t) or expand(argument - b * t) != 0 or b == 0 or b.is_extended_real is not True:
                continue
            g = _expr(mul(*[_expr(other) for other in Mul.make_args(f) if other is not factor_]))
            return g, b, isinstance(factor_, Sin)
    return None


def _sine_or_cosine(f: Expr, t: Symbol, w: Expr, sine: bool) -> Optional[ConditionalExpr]:
    """The sine (``sine``) or cosine transform of ``f``. A factor
    ``sin(b*t)`` or ``cos(b*t)`` of ``f`` is first taken into the kernel by
    the product formulas (``sin(w*t)*cos(b*t) = (sin((w + b)*t) + sin((w -
    b)*t))/2``, ...): the transforms of the rest at the real frequencies ``w
    +- b``. The product of three functions, ``exp(-t)*cos(2*t)*sin(w*t)``,
    took the G-function integrator the whole time limit for no value
    (sympy/sympy#32173 FT10)."""
    found = _trigonometric_factor(f, t)
    if found is not None:
        g, b, factor_sine = found
        frequency = Dummy('omega', real=True)
        # sin(wt) cos(bt) = (sin((w + b)t) + sin((w - b)t))/2, sin(wt) sin(bt) = (cos((w - b)t) - cos((w + b)t))/2,
        # cos(wt) cos(bt) = (cos((w + b)t) + cos((w - b)t))/2, cos(wt) sin(bt) = (sin((w + b)t) - sin((w - b)t))/2
        parts: list[tuple[bool, Expr, int]]
        if sine and not factor_sine:
            parts = [(True, w + b, 1), (True, w - b, 1)]
        elif sine:
            parts = [(False, w - b, 1), (False, w + b, -1)]
        elif not factor_sine:
            parts = [(False, w + b, 1), (False, w - b, 1)]
        else:
            parts = [(True, w + b, 1), (True, w - b, -1)]
        transforms: dict[bool, Optional[ConditionalExpr]] = {}
        total: Expr = ZERO
        condition: Boolean = true
        for part_sine, at, sign_ in parts:
            if part_sine not in transforms:
                transforms[part_sine] = _sine_or_cosine(g, t, frequency, part_sine)
            part = transforms[part_sine]
            if part is None:
                break
            total = total + sign_ * _expr(part[0].subs(frequency, at)) / 2
            condition = and_(condition, to_boolean(part[1].subs(frequency, at)))
        else:
            if not _is_false(condition):
                return _tidy(total), condition
    kernel, parity = (sin, -1) if sine else (cos, 1)
    return _transform(f, t, w, kernel, sqrt(2 / pi), parity)


def hankel_transform(f: ExprLike, r: Symbol, k: ExprLike, nu: ExprLike) -> Optional[ConditionalExpr]:
    """The Hankel transform `\\int_0^\\infty f(r) J_\\nu(kr) r\\, dr` of
    ``f`` for ``k > 0`` (SymPy's normalisation, its own inverse for
    ``re(nu) > -1/2`` [Doetsch]), with the condition under which it
    holds; ``None`` when the integral of the two G-functions is not found.

    A ``k`` without assumptions is taken positive. For an integer order a
    negative or real ``k`` gets the parity of ``J_nu`` (``J_nu(-z) =
    (-1)**nu*J_nu(z)``); for another order the transform is given for a
    positive ``k`` only (``None`` for a negative or real one).

    Examples
    ========

    >>> from sympy_extras.core import Symbol, symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.meijer_transforms import hankel_transform
    >>> r, k = symbols('r k', positive=True)
    >>> hankel_transform(exp(-r**2), r, k, 0)
    (exp(-k**2/4)/2, True)
    >>> hankel_transform(exp(-r), r, Symbol('kn', negative=True), 1)
    (kn/(kn**2 + 1)**(3/2), True)
    """
    nu_ = to_expr(nu)
    r_ = to_expr(r)
    if not isinstance(r_, Symbol):
        raise TypeError("the variable of the transform must be a symbol")
    # J_nu is even or odd for an integer order; otherwise k is taken positive
    parity = (1 if nu_.p % 2 == 0 else -1) if isinstance(nu_, Integer) else 0
    return _transform(to_expr(f) * r_, r_, to_expr(k), lambda z: besselj(nu_, z), ONE, parity)


def inverse_hankel_transform(F: ExprLike, k: Symbol, r: ExprLike, nu: ExprLike) -> Optional[ConditionalExpr]:
    """The inverse Hankel transform `\\int_0^\\infty F(k) J_\\nu(kr) k\\, dk`
    of ``F`` for ``r > 0``: the same integral as :func:`hankel_transform`.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.meijer_transforms import inverse_hankel_transform
    >>> r, k = symbols('r k', positive=True)
    >>> inverse_hankel_transform(exp(-k**2/4)/2, k, r, 0)
    (exp(-r**2), True)
    """
    return hankel_transform(F, k, r, nu)


def sine_transform(f: ExprLike, t: Symbol, w: ExprLike) -> Optional[ConditionalExpr]:
    """The sine transform `\\sqrt{2/\\pi}\\int_0^\\infty f(t) \\sin(wt)\\, dt` of
    ``f`` for ``w > 0`` (SymPy's normalisation, under which it is its own
    inverse), with the condition under which it holds; ``None`` when the
    integral is not found.

    A ``w`` without assumptions is taken positive; the transform is odd in
    ``w``, so that a negative ``w`` gets the value at ``-w`` with the sign
    changed, and a real ``w`` the formula itself when it is odd, ``sign(w)``
    times the value at ``|w|`` otherwise (0 at ``w = 0``).

    Examples
    ========

    >>> from sympy_extras.core import Symbol, symbols, Rational
    >>> from sympy_extras.integrals.meijer_transforms import sine_transform
    >>> t, w = symbols('t w', positive=True)
    >>> sine_transform(1/t, t, w)
    (sqrt(2)*sqrt(pi)/2, True)
    >>> sine_transform(1/t, t, Symbol('wr', real=True))
    (sqrt(2)*sqrt(pi)*sign(wr)/2, True)
    """
    return _sine_or_cosine(to_expr(f), t, to_expr(w), True)


def cosine_transform(f: ExprLike, t: Symbol, w: ExprLike) -> Optional[ConditionalExpr]:
    """The cosine transform `\\sqrt{2/\\pi}\\int_0^\\infty f(t) \\cos(wt)\\, dt`
    of ``f`` for ``w > 0`` (SymPy's normalisation, under which it is its
    own inverse).

    A ``w`` without assumptions is taken positive; the transform is even in
    ``w``, so that a negative ``w`` gets the value at ``-w``, and a real
    ``w`` the formula itself when it is even, the value at ``|w|``
    otherwise.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, symbols, Rational
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.meijer_transforms import cosine_transform
    >>> t, w = symbols('t w', positive=True)
    >>> cosine_transform(exp(-t), t, w)
    (sqrt(2)/(sqrt(pi)*(w**2 + 1)), True)
    >>> cosine_transform(t**Rational(-1, 3), t, Symbol('kn', negative=True))
    (sqrt(2)*gamma(2/3)/(2*sqrt(pi)*(-kn)**(2/3)), True)
    """
    return _sine_or_cosine(to_expr(f), t, to_expr(w), False)


def inverse_sine_transform(F: ExprLike, w: Symbol, t: ExprLike) -> Optional[ConditionalExpr]:
    """The inverse sine transform of ``F``, for ``t > 0``: the sine
    transform again (the normalisation is symmetric)."""
    return sine_transform(F, w, t)


def inverse_cosine_transform(F: ExprLike, w: Symbol, t: ExprLike) -> Optional[ConditionalExpr]:
    """The inverse cosine transform of ``F``, for ``t > 0``: the cosine
    transform again (the normalisation is symmetric)."""
    return cosine_transform(F, w, t)
