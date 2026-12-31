r"""Indefinite integrals of rational functions of `x` and of the square
root of a cubic or a quartic, in Legendre's elliptic integrals.

An integrand `f = A(x) + B(x) \sqrt{P(x)}` with `A`, `B` rational and `P`
a squarefree polynomial of degree three or four with real coefficients
(or several square roots of rational functions whose product is such a
root up to a sign, `1/(\sqrt{x}\sqrt{x^2 - 1})`, `\sqrt{(1 - x^2)/(4 -
x^2)}`) is integrated in four steps:

1. **The elementary part.** `A` is integrated by the rational algorithms
   and `B \sqrt P` goes through Trager's algorithm
   (:func:`~sympy_extras.integrals.trager.trager_reduce`, within a quarter
   of the time limit): the Hermite reduction on the curve `y^2 = P` and
   the logarithms of the residue divisors which are torsion. What is
   left, `h = R(x)/\sqrt{P}`, has simple poles, and its integral is not
   elementary unless it vanishes.

2. **The roots of** `P`. Its irreducible factors over the constants of
   degree two give real roots or a complex pair; a cubic `y^3 + q` (after
   the shift) its real cube root; a quartic is split by Ferrari's method
   when its resolvent cubic has a positive rational root ([Cox]_), the
   biquadratic `y^4 + p y^2 + r` always (with parameters too). Nested
   radicals are denested when they can be ([Borodin]_). Other cubics and
   quartics (`x^3 - 3 x + 1`, whose real roots have no real expression in
   radicals, `x^4 + x + 1`) are refused.

3. **A real substitution to Legendre's normal form on each cell.** The
   integrand is real where `P > 0`: on the *cells* of the real
   projective line between consecutive real branch points (the real
   roots of `P` and, for a cubic, the point at infinity). On a cell a
   real Möbius map, chosen by the configuration of the roots [Byrd]_
   (chapter 2), [DLMF]_ (19.29), takes the differential to Legendre's
   form:

   * **an even quartic with four real roots** `\pm r_1`, `\pm r_2`, `0 <
     r_1 < r_2`, positive between `-r_1` and `r_1`: Jacobi's `x = r_1
     \sin\theta` on that cell and `x = r_2/\sin\theta` on the cell
     through infinity, `m = r_1^2/r_2^2` (Byrd–Friedman 213, 219), which
     give the classical `F(\arcsin x \mid k^2)` of `1/\sqrt{(1 - x^2)(1 -
     k^2 x^2)}`;
   * **four real branch points** otherwise (a quartic with four real
     roots, a cubic with three): the cross ratio `s = S(x)` sends the
     ends `a`, `b` of the cell to `0` and `1`, the branch point after `b`
     to `1/m` and the last one to infinity, so that `0 < m < 1`, and
     `dx/\sqrt{P} = ds/\sqrt{C s (1 - s)(1 - m s)}` with `C = S'^2 P/(S
     (1 - S)(1 - m S))` a constant (`S` increases on the cell); with `s =
     \sin^2\varphi`, `\varphi = \arcsin\sqrt{S(x)} \in (0, \pi/2)`, this
     is `(2/\sqrt C)\, d\varphi/\sqrt{1 - m \sin^2\varphi}`
     (Byrd–Friedman 230–259);
   * **two real branch points and a complex pair** `Q_2` (a cubic with
     one real root `r`, the other branch point being infinity, or a
     quartic with two real roots `r_1 < r_2`): the map `T = (B (x - r_1)
     \pm A (x - r_2))/(B (x - r_1) \mp A (x - r_2))`, `A =
     \sqrt{Q_2(r_1)}`, `B = \sqrt{Q_2(r_2)}` (for the cubic `T = (x - r
     \mp A)/(x - r \pm A)`), sends the ends of the cell to `\pm 1` and the
     complex roots to `\pm i \gamma` on the imaginary axis, so that `P\,
     dx^2 = K T'^2 (1 - T^2)(1 - m + m T^2)` with a constant `K`, `m = 1/(1
     + \gamma^2)`, and `T = \cos\theta`, `\theta = \arccos T(x) \in (0,
     \pi)` increasing on the cell (Byrd–Friedman 239–241, 259–260);
   * **two complex pairs** `Q_1`, `Q_2` (a quartic without real roots,
     positive on the line): the two degenerate members `(x - \xi_1)^2`,
     `(x - \xi_2)^2` of the pencil `Q_1 + \mu Q_2` give `T = (x -
     \xi_1)/(x - \xi_2)` (`T = x - p` for a common centre `p`), which
     sends the roots of `Q_j` to `\pm i \gamma_j`, `\gamma_1 < \gamma_2`;
     `T = \gamma_1 \tan\theta` with `m = 1 - \gamma_1^2/\gamma_2^2`
     (Byrd–Friedman 267). The amplitude is `\arctan(T/\gamma_1)` when `T`
     has no pole, the continuous `\theta = 2 \arctan(N/(\gamma_1 D +
     \sqrt{N^2 + \gamma_1^2 D^2}))` for `T = N/D` otherwise, which passes
     `\pm\pi/2` at the pole of `T` without a jump.

   The rational function `G(t) = R(X(t))` (`X` the inverse map) splits
   into its even and its odd part in `t`. The even part is a rational
   function `Q(u)` of `u = \sin^2\theta`, the odd part `t G_o(t^2)` a
   rational function of `v = t^2` times `dv/\sqrt{W(v)}` with `W`
   quadratic: its integral is elementary.

4. **Hermite reduction on the Legendre curve** `w^2 = W(u) = u (1 - u)(1
   - m u)`, `w = \sin\theta \cos\theta \sqrt{1 - m \sin^2\theta}`, with
   `d\theta/\sqrt{1 - m\sin^2\theta} = du/(2 w)`: the derivatives of
   `g(u) w`,

   .. math::

       2 w \frac{d}{du}\left(g\, w\right) = 2 g' W + g W',

   remove the poles of `Q` of order two or more, its poles at the branch
   points `0`, `1`, `1/m` and its polynomial part beyond degree one
   (Byrd–Friedman 310–336, [DLMF]_ 19.7, [Bronstein]_ 1.7); what is left
   integrates to

   .. math::

       a_0 F(\theta \mid m) + a_1 \frac{F(\theta \mid m) - E(\theta \mid m)}{m}
       - \sum_p \frac{c_p}{p} \Pi(1/p; \theta \mid m)

   for the simple poles `c_p/(u - p)`. The same reduction with a
   quadratic `W` and its elementary integrals `\int dv/\sqrt W` (a
   logarithm or an arcsine) and `\int dv/((v - p)\sqrt W)` (a logarithm,
   or an arctangent for `W(p) < 0`, [GR]_ 2.261, 2.266) integrates the
   odd part.

The amplitudes and `w` are written in `x`: `w` and `\sqrt{W(v)}` are
rational functions of `x` times the square root of the integrand, with
the sign they have on the cell. The constants of a reduction (the roots,
the radicals `A`, `B` of the maps, the modulus) are elements of the
typed fields of :func:`~sympy_extras.integrals._ellipticfractions.constant_field`,
the radicals adjoined as symbols with their squares; the signs of
constants with one parameter are decided on the interval which the
assumptions give it
(:func:`~sympy_extras.integrals._ellipticfractions.sign_on_interval`),
with several by ``ask`` on their factors. Every piece is checked by
differentiation, numerically at points of its cell and at complex points
next to it (for one sample of the parameters), and nothing is returned
when a check fails.

**Domain of validity** (see ``docs/conventions.md``). The antiderivative
of a cell is an antiderivative on that cell, real there for a real
integrand, and on a complex neighbourhood of it, where the principal
branches continue it analytically (for several square roots: of the
integrand written with `\sqrt P` times the sign of the cell; the roots
themselves may have their cuts along the cell). It is continuous on the
cell except at the poles of the integrand inside it. A third kind
`\Pi(n; \theta \mid m)` with `n > 1` passes its pole where `n
\sin^2\theta = 1`: on the cross ratio this is a pole of the integrand,
beyond which `\Pi` takes the value of its continuation (a real part plus
an imaginary constant, as ``log(x)`` for ``x < 0``); on the other maps,
where it may be a removable point of the integrand (the singularity
cancels with one of the odd part), `\Pi(n)` is written in its real form
`F - \Pi(m/n) + \log(\rho^2)/(4 p)` ([DLMF]_ 19.7.9) and the logarithms
of the odd part as logarithms of squares, so that the sum is real and
continuous there. When `P > 0` on several cells (a cubic with three real
roots, a quartic with four) the answer is a ``Piecewise`` by cell, the
last cell with the condition ``True``; for several square roots, whose
product may change its sign at infinity, the cell through infinity is cut
there into two pieces. The variable is replaced by one without
assumptions for the computation (the answer holds where the assumptions
put it). The modulus is the one of the
Möbius map: `x^4 + 1` gives `m = 12\sqrt 2 - 16`, not the `1/2` of the
quadratic substitution `x = \tan(\theta/2)`.

**Parameters** (integration round 32, task EL; see
``docs/conventions.md``). The signs which choose the substitution depend
on the parameters, which are taken for real ones (a plain symbol too).
With one parameter, its interval (the whole line, or that of the
assumptions) is cut at the points where such a sign changes or the
constant vanishes or is not defined: the real roots of the critical
polynomials of the constant in the parameter (the norms down the tower of
radicals, :func:`~sympy_extras.integrals._ellipticfractions.region_sign`,
[BPR]_ 2.2), exact algebraic numbers, and each region is integrated and
checked by itself. With several, a polynomial in the parameters whose sign
``ask`` does not decide under the conditions of the region splits it into
two (``g > 0``, ``g < 0``, kept when satisfiable), the signs of constants
with radicals reduced to those of polynomials by ``sign(u + v A) =
sign(u) sign(u**2 - v**2 A**2)`` when ``u`` and ``v`` differ in sign. The cut
points (the zero sets solved for a parameter) are cases of their own,
computed there. A cubic whose real root is the cube root of a linear
function ``alpha*c + beta`` of the parameter is integrated in that cube
root (rational in it), the regions mapped back.

The module is native: it uses the core's expressions and the typed
fields of constants of :mod:`sympy_extras.integrals._ellipticfractions`,
and imports no SymPy.

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import sqrt
>>> from sympy_extras.integrals.elliptic_indefinite import elliptic_antiderivative
>>> x = symbols('x')
>>> elliptic_antiderivative(1/sqrt(x**3 + 1), x)
3**(3/4)*elliptic_f(acos((-x - 1 + sqrt(3))/(x + 1 + sqrt(3))), sqrt(3)/4 + 1/2)/3
>>> elliptic_antiderivative(1/sqrt((1 - x**2)*(1 - 4*x**2)), x)
Piecewise((elliptic_f(asin(2*x), 1/4)/2, (x > -1/2) & (x < 1/2)), (-elliptic_f(asin(1/x), 1/4)/2, True))

References
==========

.. [Byrd] P. F. Byrd, M. D. Friedman, *Handbook of Elliptic Integrals
   for Engineers and Scientists*, 2nd ed., Springer, 1971: chapter 2
   (the substitutions 230–267) and 310–336 (the recurrences).
.. [DLMF] NIST Digital Library of Mathematical Functions, chapter 19,
   sections 19.2, 19.7 and 19.29, https://dlmf.nist.gov/19.
.. [Bronstein] M. Bronstein, *Symbolic Integration I*, 2nd ed.,
   Springer, 2005, section 1.7 (Hermite reduction); B. M. Trager,
   *Integration of Algebraic Functions*, PhD thesis, MIT, 1984.
.. [GR] I. S. Gradshteyn, I. M. Ryzhik, *Table of Integrals, Series,
   and Products*, 7th ed., sections 2.26 and 3.13–3.17.
.. [Cox] D. A. Cox, *Galois Theory*, 2nd ed., Wiley, 2012, section 13.4
   (Ferrari's method and the resolvent cubic).
.. [Borodin] A. Borodin, R. Fagin, J. E. Hopcroft, M. Tompa, Decreasing
   the nesting depth of expressions involving square roots, *J. Symbolic
   Computation* 1 (1985), 169–188.
.. [BPR] S. Basu, R. Pollack, M.-F. Roy, *Algorithms in Real Algebraic
   Geometry*, 2nd ed., Springer, 2006, section 2.2 (signs and real roots).
"""
from __future__ import annotations

import itertools
import random
from fractions import Fraction
from typing import Final, Optional, Sequence

from sympy_extras._numeric import reliable_complex
from sympy_extras._timeout import attempt
from sympy_extras.assumptions.ask import Assumptions, ask
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import expand
from sympy_extras.core.logic import And, Boolean, Or, and_, false, or_, to_boolean, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, Integer, Rational
from sympy_extras.core.power import Pow, pow, sqrt
from sympy_extras.core.relational import Gt, Lt, eq, gt, lt
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import abs_
from sympy_extras.functions.elementary.exponential import Log, log
from sympy_extras.functions.elementary.hyperbolic import Acosh, Acoth, Asinh, Atanh
from sympy_extras.functions.elementary.piecewise import piecewise
from sympy_extras.functions.elementary.trigonometric import Acos, Acot, Asin, Atan, acos, asin, atan
from sympy_extras.functions.special.elliptic_integrals import elliptic_e, elliptic_f, elliptic_pi
from sympy_extras.polys.numberfields.qqbar import Algebraic
from sympy_extras.polys.polytools import cancel, factor
from sympy_extras.settings import settings
from sympy_extras.simplify.radsimp import fraction
from sympy_extras.simplify.sqrtdenest import sqrtdenest

from ._ellipticfractions import (Bound, Fractions, PartialFractions, _coefficients, _factor_list, constant_field,
                                 rational_between, region_sign)
from .elliptic import _interval_of

__all__ = ['elliptic_antiderivative', 'elliptic_by_parts']

_COUNTER: Final = itertools.count()

_ZERO: Final = Integer(0)
_ONE: Final = Integer(1)
_TWO: Final = Integer(2)
_HALF: Final = Rational(1, 2)

#: the digits of the numerical checks and their relative tolerance
_DIGITS: Final = 30
_TOLERANCE: Final = 1e-12


def _fresh(name: str) -> Dummy:
    """A dummy with a name of its own (the typed polynomials map their
    symbols by name)."""
    return Dummy('%s%d' % (name, next(_COUNTER)))


def _budget() -> Optional[float]:
    return settings.timeout


def _replaced(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    return as_expr(e._xreplace_evaluated(rule)) if rule else e


def _product(factors: Sequence[Expr]) -> Expr:
    result: Expr = _ONE
    for factor_ in factors:
        result = result * factor_
    return result


# ---------------------------------------------------------------------------
# The integrand

class _Integrand:
    """``f == A + B*root`` with ``A``, ``B`` rational in ``x`` and ``P ==
    root**2`` a polynomial in ``x``, expanded: ``root`` is the product of
    the square roots of ``f`` times the denominators of their radicands
    (``sqrt(N/D)*D``), which is ``sqrt(P)`` up to a sign constant on each
    interval where ``P > 0``."""

    __slots__ = ('A', 'B', 'P', 'root', 'single')

    def __init__(self, A: Expr, B: Expr, P: Expr, root: Expr, single: bool) -> None:
        self.A: Final[Expr] = A
        self.B: Final[Expr] = B
        self.P: Final[Expr] = P
        self.root: Final[Expr] = root
        #: one square root of a polynomial (``root == sqrt(P)`` everywhere)
        self.single: Final[bool] = single


def _half_integer(node: Basic) -> bool:
    return isinstance(node, Pow) and isinstance(node.exp, Rational) and node.exp.q == 2


def _parse(f: Expr, x: Symbol) -> Optional[_Integrand]:
    """``f`` as ``A + B*root`` (see :class:`_Integrand`); ``None`` when
    ``f`` is not rational in ``x`` and in square roots of rational
    functions of ``x`` whose monomials hold either all the roots or none
    (each root to an odd power, or each to an even one)."""
    radicands: list[Expr] = []
    for node in f.atoms(Pow):
        if isinstance(node, Pow) and _half_integer(node) and node.base.has(x):
            if not node.base.is_rational_function(x):
                return None
            if node.base not in radicands:
                radicands.append(node.base)
    if not radicands:
        return None
    radicands.sort(key=str)
    # sqrt(N/D) = sqrt(N*D)/D up to a sign: Y stands for sqrt(N*D)
    bases: list[Expr] = []
    denominators: list[Expr] = []
    for radicand in radicands:
        N, D = fraction(cancel(radicand))
        bases.append(expand(N * D))
        denominators.append(D)
    Y = [_fresh('Y') for _ in radicands]
    rule: dict[Basic, Basic] = {}
    for node in f.atoms(Pow):
        if isinstance(node, Pow) and _half_integer(node) and node.base in radicands:
            exponent = node.exp
            if not isinstance(exponent, Rational):
                return None
            k = exponent.p
            i = radicands.index(node.base)
            rule[node] = pow(node.base, Integer((k - k % 2) // 2)) * pow(Y[i] / denominators[i], Integer(k % 2))
    g = _replaced(f, rule)
    if not g.is_rational_function(x, *Y):
        return None
    numerator, denominator = fraction(cancel(g))
    parts: list[tuple[Expr, Expr]] = []
    for side in (numerator, denominator):
        even: list[Expr] = []
        odd: list[Expr] = []
        for term in Add.make_args(expand(side)):
            powers = [0] * len(Y)
            rest: list[Expr] = []
            for factor_ in Mul.make_args(term):
                if isinstance(factor_, Dummy) and factor_ in Y:
                    powers[Y.index(factor_)] += 1
                elif isinstance(factor_, Pow) and isinstance(factor_.base, Dummy) and factor_.base in Y \
                        and isinstance(factor_.exp, Integer) and factor_.exp.p > 0:
                    powers[Y.index(factor_.base)] += factor_.exp.p
                elif factor_.has(*Y):
                    return None
                else:
                    rest.append(factor_)
            coefficient = _product(rest)
            for i, e in enumerate(powers):
                coefficient = coefficient * pow(bases[i], Integer(e // 2))
            parities = [e % 2 for e in powers]
            if all(parities):
                odd.append(coefficient)
            elif not any(parities):
                even.append(coefficient)
            else:
                return None
        parts.append((add(*even), add(*odd)))
    (n0, n1), (d0, d1) = parts
    P = expand(_product(bases))
    norm = expand(d0**2 - d1**2 * P)
    if norm == 0:
        return None
    A = cancel((n0 * d0 - n1 * d1 * P) / norm)
    B = cancel((n1 * d0 - n0 * d1) / norm)
    root = _product([sqrt(r) * d for r, d in zip(radicands, denominators)])
    single = len(radicands) == 1 and denominators[0] == 1
    return _Integrand(A, B, P, sqrt(radicands[0]) if single else root, single)


# ---------------------------------------------------------------------------
# The constants: radicals as symbols with their squares

def _denested_root(square: Expr) -> Optional[Expr]:
    """The positive square root of the positive number ``square`` written
    with radicals of rational numbers (``sqrt(3 - 2*sqrt(2)) = sqrt(2) -
    1``, [Borodin]_), checked numerically; ``None`` when it is not."""
    if square.free_symbols:
        return None
    denested = attempt(lambda: sqrtdenest(sqrt(square)), _budget(), native=True)
    if denested is None:
        return None
    root = expand(denested)
    for node in root.atoms(Pow):
        if not isinstance(node, Pow) or not isinstance(node.base, Rational):
            return None
    expected = reliable_complex(sqrt(square), 40)
    got = reliable_complex(root, 40)
    if expected is None or got is None or abs(expected - got) > 1e-30 * max(1.0, abs(expected)):
        return None
    return root


#: an open interval of the one parameter, its ends real algebraic
#: numbers (``None`` at infinity)
Region = tuple[Bound, Bound]


class _Split(Exception):
    """The sign of a constant changes on the region of the parameter, or
    the constant vanishes or is not defined at isolated points of it:
    the region is cut at these points (exact real algebraic numbers)."""

    def __init__(self, points: list[Algebraic]) -> None:
        super().__init__('the region of the parameter is cut')
        self.points: Final[list[Algebraic]] = points


class _SplitOn(Exception):
    """With several parameters: the sign of the polynomial ``factor`` in
    them is not decided under the conditions of the region; the region is
    split by it."""

    def __init__(self, factor_: Expr) -> None:
        super().__init__('the region of the parameters is split')
        self.factor: Final[Expr] = factor_


def _statements(assumptions: Assumptions) -> list[Boolean]:
    if assumptions is None:
        return []
    if isinstance(assumptions, (Basic, bool)):
        return [to_boolean(assumptions)]
    return [to_boolean(item) for item in assumptions]


def _assumed_region(parameter: Symbol, assumptions: Assumptions, plain: bool) -> Optional[Region]:
    """The open interval with rational ends to which the assumptions
    (and the flags of the symbol) restrict the real ``parameter``; with
    ``plain``, the whole line for a parameter about which nothing is
    assumed (a plain symbol, taken for a real one: the cases are written
    for real values, see :func:`elliptic_antiderivative`); ``None`` when
    the assumptions are not of this kind."""
    found = _interval_of(parameter, assumptions)
    if found is not None:
        if found[3]:
            return None
        lower, upper = found[1], found[2]
        return (None if lower is None else Algebraic.from_rational(lower),
                None if upper is None else Algebraic.from_rational(upper))
    if not plain or parameter.is_extended_real is False or parameter.is_extended_real is True:
        return None
    if any(parameter in statement.free_symbols for statement in _statements(assumptions)):
        return None
    return (None, None)


class _Constants:
    """The square roots which the maps introduce, as dummies with their
    squares (in the earlier dummies), and the decisions on the signs of
    constants: numerically at sixty digits without parameters, by
    ``ask`` under the assumptions with them."""

    def __init__(self, parameters: list[Symbol], assumptions: Assumptions, region: Optional[Region] = None,
                 splitting: bool = False) -> None:
        self.parameters: Final[list[Symbol]] = parameters
        self.assumptions: Final[Assumptions] = assumptions
        self.squares: Final[dict[Symbol, Expr]] = {}
        if region is None and len(parameters) == 1:
            region = _assumed_region(parameters[0], assumptions, False)
        #: the open interval of the one parameter (its ends real algebraic
        #: numbers) on which the signs are decided
        self.region: Final[Optional[Region]] = region
        #: whether a sign which changes on the region raises :class:`_Split`
        #: (rather than being undecided)
        self.splitting: Final[bool] = splitting

    def restore(self, e: Expr) -> Expr:
        """``e`` with the dummies written as square roots."""
        for symbol in reversed(list(self.squares)):
            if e.has(symbol):
                e = _replaced(e, {symbol: sqrt(self.restore(self.squares[symbol]))})
        return e

    def radical(self, square: Expr, name: str) -> Expr:
        """The positive square root of the positive constant ``square``: the
        number ``sqrt(square)`` for a rational one (the number fields of
        the constants know the relations between such roots), a rational
        multiple of a dummy already made when the ratio of the squares is
        the square of a rational number, a new dummy otherwise."""
        if isinstance(square, Rational):
            root = sqrt(square)
            if isinstance(root, Rational) or not self.parameters:
                return root
        else:
            denested = _denested_root(self.restore(square))
            if denested is not None:
                return denested
            exact = self._square_root(square)
            if exact is not None:
                return exact
        for symbol, known in self.squares.items():
            ratio = self.field([square, known], [_fresh('u')]).normal(square / known)
            if isinstance(ratio, Rational) and ratio > 0:
                root = sqrt(ratio)
                if isinstance(root, Rational):
                    return root * symbol
        symbol = _fresh(name)
        self.squares[symbol] = square
        return symbol

    def _square_root(self, square: Expr) -> Optional[Expr]:
        """The positive square root of ``square`` when it is a square of a
        rational function of the parameters (``k**2 + 2*k + 1``)."""
        if not square.free_symbols:
            return None
        factored = attempt(lambda: factor(square), _budget(), native=True)
        if factored is None:
            return None
        parts: list[Expr] = []
        for part in Mul.make_args(factored):
            if isinstance(part, Pow) and isinstance(part.exp, Integer) and part.exp.p % 2 == 0:
                parts.append(pow(part.base, Integer(part.exp.p // 2)))
            elif isinstance(part, Rational) and part > 0 and isinstance(sqrt(part), Rational):
                parts.append(sqrt(part))
            else:
                return None
        root = _product(parts)
        sign = self.sign(root)
        if sign is None or sign == 0:
            return None
        return root if sign > 0 else -root

    def sign(self, e: Expr) -> Optional[int]:
        """The sign of the real constant ``e`` (``None`` when it is not
        decided)."""
        value = self.restore(e)
        if not value.free_symbols:
            z = reliable_complex(value, 60)
            if z is None or abs(z.imag) > 1e-40 * max(1.0, abs(z.real)):
                return None
            if abs(z.real) < 1e-45:
                return 0 if value == 0 else None
            return 1 if z.real > 0 else -1
        if value.has(I):
            # (a constant which is not real, the image of a complex pole:
            # no sign; the factorisation over QQ(I) with parameters took
            # minutes to tell nothing)
            return None
        if self.region is not None:
            lower, upper = self.region
            sign, points = region_sign(e, self.parameters[0], lower, upper, self.needed(e))
            if points:
                if self.splitting:
                    raise _Split(points)
            elif sign in (1, -1, 0):
                return sign
        elif len(self.parameters) > 1 and any(e.has(symbol) for symbol in self.squares):
            towered = self._tower_sign(e, len(self.squares) + 1)
            if towered is not None:
                return towered
        return self._plain_sign(value)

    def _tower_sign(self, e: Expr, depth: int) -> Optional[int]:
        """The sign of ``e``, a rational function of the parameters and of
        the radicals, by the last radical ``A`` (square ``N``) in it: the
        numerator and the denominator written ``u + v A`` with ``u``, ``v``
        free of ``A``, whose sign is that of ``u`` and ``v`` when they agree
        (or one is zero), that of ``u`` times that of ``u**2 - v**2 N``
        otherwise (``A > 0``) [Basu-Pollack-Roy, 2.2], in turn down to the
        parameters, whose signs are asked (and split on)."""
        present = [symbol for symbol in self.squares if e.has(symbol)]
        if not present:
            return self._plain_sign(self.restore(e))
        if depth == 0:
            return None
        A = present[-1]
        N = self.squares[A]
        numerator, denominator = fraction(cancel(e))
        total = 1
        for part in (numerator, denominator):
            c = _coefficients(expand(part), A)
            if c is None:
                return None
            u = add(*[coefficient * N**(k // 2) for k, coefficient in c.items() if k % 2 == 0])
            v = add(*[coefficient * N**(k // 2) for k, coefficient in c.items() if k % 2 == 1])
            su = self._tower_sign(u, depth - 1) if u != 0 else 0
            sv = self._tower_sign(v, depth - 1) if v != 0 else 0
            if su is None or sv is None:
                return None
            if sv == 0 or su == sv:
                sign = su
            elif su == 0:
                sign = sv
            else:
                norm = self._tower_sign(expand(u**2 - v**2 * N), depth - 1)
                if norm is None:
                    return None
                sign = su * norm
            if sign == 0 and part is denominator:
                return None
            total *= sign
        return total

    def _plain_sign(self, value: Expr) -> Optional[int]:
        """The sign of ``value`` (without radicals of the maps) by ``ask``,
        whole or factor by factor; with several parameters and
        ``splitting``, :class:`_SplitOn` a polynomial factor whose sign
        is not decided."""
        if not value.free_symbols:
            z = reliable_complex(value, 60)
            if z is None or abs(z.imag) > 1e-40 * max(1.0, abs(z.real)):
                return None
            if abs(z.real) < 1e-45:
                return 0 if value == 0 else None
            return 1 if z.real > 0 else -1
        found = self._asked(value)
        if found is not None:
            return found
        # the product of the signs of the factors (``a**2 - b**2`` under
        # ``a < b`` is not decided whole)
        factored = attempt(lambda: factor(value), _budget(), native=True)
        if factored is None:
            return None
        total = 1
        for part in Mul.make_args(factored):
            base, exponent = (part.base, part.exp) if isinstance(part, Pow) else (part, Integer(1))
            if isinstance(exponent, Integer) and exponent.p % 2 == 0:
                sign = self._asked(base)
                if sign is None:
                    self._split_on(base)
                if sign is None or sign == 0:
                    return None
                continue
            sign = self._asked(as_expr(part))
            if sign is None:
                self._split_on(base)
                return None
            total *= sign
        return total

    def _split_on(self, factor_: Expr) -> None:
        """With several parameters and ``splitting``: :class:`_SplitOn` the
        polynomial ``factor_`` in the parameters whose sign the conditions
        do not decide."""
        if not self.splitting or self.region is not None or len(self.parameters) < 2:
            return
        if not factor_.free_symbols or not factor_.free_symbols <= set(self.parameters) \
                or not factor_.is_polynomial(*self.parameters):
            return
        raise _SplitOn(factor_)

    def _asked(self, value: Expr) -> Optional[int]:
        """The sign of ``value`` by ``ask``."""
        if isinstance(value, Rational):
            return 1 if value > 0 else -1 if value < 0 else 0
        positive = attempt(lambda: ask(gt(value, _ZERO), self.assumptions), _budget(), native=True)
        if positive is True:
            return 1
        negative = attempt(lambda: ask(lt(value, _ZERO), self.assumptions), _budget(), native=True)
        if negative is True:
            return -1
        return None

    def needed(self, e: Expr) -> list[tuple[Symbol, Expr]]:
        """The radicals of ``e`` with their squares, and those of their
        squares, in the order made (each square holds earlier radicals
        only): each radical adjoined to the field of the signs raises the
        degree of its critical polynomials, and those which ``e`` does not
        hold took minutes for nothing (``1/((x**2 + p)*sqrt(x**3 + 1))``)."""
        wanted: set[Basic] = set(e.free_symbols)
        for symbol, square in reversed(list(self.squares.items())):
            if symbol in wanted:
                wanted |= square.free_symbols
        return [(symbol, square) for symbol, square in self.squares.items() if symbol in wanted]

    def sample(self, seed: str) -> Optional[dict[Symbol, Expr]]:
        """Values of the parameters on the region (a simple rational point
        inside it), or under the assumptions (``None`` when none is
        found)."""
        if not self.parameters:
            return {}
        if self.region is not None:
            point = rational_between(*self.region)
            return {self.parameters[0]: Rational(point.numerator, point.denominator)}
        from .conditions import sample_values
        return sample_values(self.parameters, self.assumptions, random.Random(seed))

    def field(self, exprs: Sequence[Expr], variables: Sequence[Symbol]) -> Fractions:
        """The field of the constants of ``exprs`` with the radicals of the
        maps, and with the square roots of the products of two square roots
        of rational numbers among them: the core writes ``sqrt(2)*sqrt(65)``
        as ``sqrt(130)``, which the results of the field may then hold."""
        given = list(exprs)
        roots: list[Rational] = []
        for e in exprs:
            for node in e.atoms(Pow):
                if isinstance(node, Pow) and isinstance(node.base, Rational) and node.exp == _HALF \
                        and node.base not in roots:
                    roots.append(node.base)
        for i, first in enumerate(roots):
            for second in roots[i + 1:]:
                given.append(sqrt(first * second))
        return constant_field(given, list(variables), dict(self.squares), reduced=len(self.parameters) > 1)


# ---------------------------------------------------------------------------
# The radicand: its roots and the cells

class _Radicand:
    """``P == lam * prod(x - r for r in reals) * prod(pairs)`` with the real
    roots sorted and the monic quadratic factors without real roots."""

    __slots__ = ('lam', 'degree', 'reals', 'pairs')

    def __init__(self, lam: Expr, degree: int, reals: list[Expr], pairs: list[Expr]) -> None:
        self.lam: Final[Expr] = lam
        self.degree: Final[int] = degree
        self.reals: Final[list[Expr]] = reals
        self.pairs: Final[list[Expr]] = pairs


def _radicand(P: Expr, x: Symbol, constants: _Constants) -> Optional[_Radicand]:
    """The roots of the squarefree cubic or quartic ``P``, when its
    irreducible factors are of degree one or two; ``None`` otherwise or
    when a sign is not decided."""
    coefficients = _coefficients(P, x)
    if coefficients is None or not coefficients:
        return None
    degree = max(coefficients)
    if degree not in (3, 4):
        return None
    found = _factor_list(P, x)
    if found is None:
        return None
    reals: list[Expr] = []
    pairs: list[Expr] = []
    factors: list[Expr] = []
    for factor_, multiplicity in found[1]:
        if multiplicity != 1:
            return None
        split = _split(factor_, x, constants)
        if split is None:
            return None
        factors.extend(split)
    for factor_ in factors:
        c = _coefficients(factor_, x)
        if c is None or not c:
            return None
        d = max(c)
        if d == 0:
            continue
        if d == 1:
            reals.append(cancel(-c.get(0, _ZERO) / c[1]))
        elif d == 2:
            a, b, e = c[2], c.get(1, _ZERO), c.get(0, _ZERO)
            discriminant = cancel(b**2 - 4 * a * e)
            sign = constants.sign(discriminant)
            if sign is None or sign == 0:
                return None
            if sign > 0:
                root = constants.radical(discriminant, 'R')
                reals.extend([cancel((-b - root) / (2 * a)), cancel((-b + root) / (2 * a))])
            else:
                pairs.append(expand(x**2 + cancel(b / a) * x + cancel(e / a)))
        else:
            return None
    ordered = _sorted(reals, constants)
    if ordered is None:
        return None
    return _Radicand(coefficients[degree], degree, ordered, pairs)


def _split(factor_: Expr, x: Symbol, constants: _Constants) -> Optional[list[Expr]]:
    """The irreducible ``factor_`` as a product of factors of degree one or
    two (up to a constant) with real coefficients written with radicals:
    itself when it is of degree two at most; a cubic ``y**3 + q`` after
    the shift (its real root a cube root); a quartic by Ferrari's method
    when its resolvent cubic has a positive rational root ([Cox]_ 13.4,
    the cubic in ``z`` with ``y**4 + p y**2 + q y + r = (y**2 + p/2 +
    z)**2 - (2 z y**2 - q y + z**2 + p z + p**2/4 - r)``, the second a
    square); ``None`` otherwise (with parameters, or the roots of a cubic
    with three real roots, which have no real expression with
    radicals)."""
    c = _coefficients(factor_, x)
    if c is None or not c:
        return None
    degree = max(c)
    if degree <= 2:
        return [factor_]
    lead = c[degree]
    a: list[Expr] = [cancel(c.get(j, _ZERO) / lead) for j in range(degree + 1)]
    shift = cancel(a[degree - 1] / degree)
    y = x + shift
    if degree == 3:
        # y**3 + p y + q with x = y - shift
        q3 = cancel(a[0] - a[2] * a[1] / 3 + 2 * a[2]**3 / 27)
        if cancel(a[1] - a[2]**2 / 3) != 0:
            return None
        root = _cube_root(q3)
        if root is None:
            return None
        rho = -root
        return [y - rho, expand(y**2 + rho * y + rho**2)]
    if degree != 4:
        return None
    # y**4 + p y**2 + q y + r with x = y - shift
    p = cancel(a[2] - 6 * shift**2)
    q = cancel(a[1] - 2 * a[2] * shift + 8 * shift**3)
    r = cancel(a[0] - a[1] * shift + a[2] * shift**2 - 3 * shift**4)
    half = cancel(p / 2)
    if q == 0:
        # (y**2 + p/2)**2 - (p**2/4 - r)
        difference = cancel(p**2 / 4 - r)
        sign = constants.sign(difference)
        if sign == 1:
            e = constants.radical(difference, 'E')
            return [expand(y**2 + half - e), expand(y**2 + half + e)]
        if sign != -1 or constants.sign(r) != 1:
            return None
        # (y**2 + sqrt(r))**2 - (2 sqrt(r) - p) y**2, with 2 sqrt(r) > |p|
        root_r = constants.radical(r, 'E')
        k = constants.radical(_field_normal(constants, 2 * root_r - p), 'k')
        return [expand(y**2 - k * y + root_r), expand(y**2 + k * y + root_r)]
    if not (isinstance(p, Rational) and isinstance(q, Rational) and isinstance(r, Rational)):
        return None
    pf, qf, rf = Fraction(p.p, p.q), Fraction(q.p, q.q), Fraction(r.p, r.q)
    # a positive rational root of the resolvent cubic
    # 8 z**3 + 8 p z**2 + (2 p**2 - 8 r) z - q**2
    for z0 in _positive_rational_roots([8 * pf, 2 * pf**2 - 8 * rf, -qf**2], Fraction(8)):
        k = constants.radical(_rational(2 * z0), 'k')
        offset = _rational(qf / (4 * z0))
        z0_ = _rational(z0)
        return [expand(y**2 - k * y + half + z0_ + k * offset), expand(y**2 + k * y + half + z0_ - k * offset)]
    return None


def _rational(q: Fraction) -> Rational:
    return Rational(q.numerator, q.denominator)


def _positive_rational_roots(lower: list[Fraction], lead: Fraction) -> list[Fraction]:
    """The positive rational roots of ``lead z**3 + lower[0] z**2 +
    lower[1] z + lower[2]`` (by the rational root theorem on the
    polynomial with integer coefficients)."""
    coefficients = [lead] + lower
    denominator = 1
    for value in coefficients:
        denominator = denominator * value.denominator // _gcd(denominator, value.denominator)
    integers = [int(value * denominator) for value in coefficients]
    if integers[-1] == 0:
        return []
    found: list[Fraction] = []
    for numerator in _divisors(abs(integers[-1])):
        for below in _divisors(abs(integers[0])):
            candidate = Fraction(numerator, below)
            total = Fraction(0)
            for integer in integers:
                total = total * candidate + integer
            if total == 0 and candidate not in found:
                found.append(candidate)
    return sorted(found)


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return abs(a)


def _divisors(n: int) -> list[int]:
    """The positive divisors of ``n > 0`` (small enough to try them all:
    beyond ``10**12`` none, the quartic is left alone)."""
    if n > 10**12:
        return []
    result: list[int] = []
    d = 1
    while d * d <= n:
        if n % d == 0:
            result.append(d)
            if d * d != n:
                result.append(n // d)
        d += 1
    return result


def _cube_root(q: Expr) -> Optional[Expr]:
    """The real cube root of the real constant ``q``: of a rational
    number, or of ``k*g**3`` with ``k`` rational and ``g`` a rational
    function of the parameters (``cbrt(k)*g``: the real cube root is
    multiplicative); ``None`` otherwise."""
    if isinstance(q, Rational):
        return _real_cube_root(Fraction(q.p, q.q))
    factored = attempt(lambda: factor(q), _budget(), native=True)
    if factored is None:
        return None
    number: Fraction = Fraction(1)
    parts: list[Expr] = []
    for part in Mul.make_args(factored):
        if isinstance(part, Rational):
            number *= Fraction(part.p, part.q)
            continue
        base, exponent = (part.base, part.exp) if isinstance(part, Pow) else (part, Integer(1))
        if not isinstance(exponent, Integer) or exponent.p % 3 != 0 or isinstance(base, Rational):
            return None
        parts.append(pow(base, Integer(exponent.p // 3)))
    return _real_cube_root(number) * _product(parts)


def _real_cube_root(q: Fraction) -> Expr:
    """The real cube root of the rational ``q``."""
    if q < 0:
        return -pow(_rational(-q), Rational(1, 3))
    return pow(_rational(q), Rational(1, 3))


def _sorted(values: list[Expr], constants: _Constants) -> Optional[list[Expr]]:
    """The real constants in increasing order (``None`` when an order is
    not decided)."""
    result: list[Expr] = []
    for value in values:
        position = 0
        for other in result:
            sign = constants.sign(value - other)
            if sign is None or sign == 0:
                return None
            if sign > 0:
                position += 1
        result.insert(position, value)
    return result


class _Cell:
    """The arc of the real projective line from the branch point ``a`` to
    the branch point ``b`` in the increasing direction (``None`` is the
    point at infinity; ``a == b == None`` is the whole line, without real
    branch points), the branch points after ``b`` in that order, and
    whether the arc passes through infinity between two finite ends."""

    __slots__ = ('a', 'b', 'rest', 'wraps')

    def __init__(self, a: Optional[Expr], b: Optional[Expr], rest: list[Optional[Expr]], wraps: bool) -> None:
        self.a: Final[Optional[Expr]] = a
        self.b: Final[Optional[Expr]] = b
        self.rest: Final[list[Optional[Expr]]] = rest
        self.wraps: Final[bool] = wraps

    def condition(self, x: Symbol) -> Boolean:
        """The cell as a condition on a real ``x``."""
        a, b = self.a, self.b
        if a is None and b is None:
            return true
        if a is None:
            assert b is not None
            return lt(x, b)
        if b is None:
            return gt(x, a)
        if self.wraps:
            return or_(gt(x, a), lt(x, b))
        return and_(gt(x, a), lt(x, b))


def _cells(radicand: _Radicand, constants: _Constants) -> Optional[list[_Cell]]:
    """The cells where ``P > 0``, with the branch points in cyclic order
    from each; ``None`` when the sign of the leading coefficient is not
    decided."""
    sign = constants.sign(radicand.lam)
    if sign is None or sign == 0:
        return None
    points: list[Optional[Expr]] = list(radicand.reals)
    if radicand.degree == 3:
        points.append(None)
    if not points:
        return [] if sign < 0 else [_Cell(None, None, [], False)]
    n = len(points)
    cells: list[_Cell] = []
    for i in range(n):
        a, b = points[i], points[(i + 1) % n]
        # the sign of P on the arc: that of lam times (-1) to the number
        # of the real roots above a point of the arc
        if a is None:
            above = len(radicand.reals)
        elif b is None or i == n - 1:
            above = 0
        else:
            above = len(radicand.reals) - i - 1
        if sign * (-1)**above < 0:
            continue
        rest = [points[(i + j) % n] for j in range(2, n)]
        cells.append(_Cell(a, b, rest, a is not None and b is not None and i == n - 1))
    return cells


# ---------------------------------------------------------------------------
# The maps of a cell to Legendre's form

#: the kinds of maps
_SQUARE: Final = 'square'
_COSINE: Final = 'cosine'
_TANGENT: Final = 'tangent'
_JACOBI: Final = 'jacobi'


class _Map:
    """A real Möbius map ``t = T(x) = N/D`` of a cell to Legendre's form,
    with the inverse ``X(t)``, the modulus ``m``, the amplitude ``theta(x)``,
    ``u(x) = sin(theta)**2``, the rational ``w_r(x)`` with ``w = sin(theta)
    cos(theta) sqrt(1 - m sin(theta)**2) = w_r(x)*root``, the factor
    ``kappa`` of the even part (``R dx/root = kappa Q(u) dtheta/sqrt(1 - m u)``
    plus the odd part), and for the odd part (maps ``cosine`` and
    ``tangent``) its factor ``odd``, ``v(x) = T(x)**2``, ``Y_r`` with
    ``sqrt(W(v)) = Y_r(x)*root`` and the coefficients of the quadratic
    ``W`` by increasing degree. ``gamma`` is ``gamma_1**2`` of the tangent
    map (0 otherwise). ``radicals`` are the dummies of the map whose
    squares are known (for the field of the constants)."""

    __slots__ = ('kind', 'N', 'D', 'm', 'theta', 'u', 'w_r', 'kappa', 'odd', 'Y_r', 'W', 'gamma')

    def __init__(self, kind: str, N: Expr, D: Expr, m: Expr, theta: Expr, u: Expr, w_r: Expr, kappa: Expr,
                 odd: Expr, Y_r: Expr, W: list[Expr], gamma: Expr) -> None:
        self.kind: Final[str] = kind
        self.N: Final[Expr] = N
        self.D: Final[Expr] = D
        self.m: Final[Expr] = m
        self.theta: Final[Expr] = theta
        self.u: Final[Expr] = u
        self.w_r: Final[Expr] = w_r
        self.kappa: Final[Expr] = kappa
        self.odd: Final[Expr] = odd
        self.Y_r: Final[Expr] = Y_r
        self.W: Final[list[Expr]] = W
        self.gamma: Final[Expr] = gamma


def _linear(e: Expr, x: Symbol) -> tuple[Expr, Expr]:
    """``(e1, e0)`` with ``e == e1*x + e0``."""
    c = _coefficients(e, x)
    if c is None or any(k > 1 for k in c):
        raise ValueError('not linear: %s' % (e,))
    return c.get(1, _ZERO), c.get(0, _ZERO)


def _inverse(N: Expr, D: Expr, x: Symbol, t: Symbol) -> Expr:
    """``X(t)`` with ``T(X(t)) == t`` for ``T = N/D``."""
    n1, n0 = _linear(N, x)
    d1, d0 = _linear(D, x)
    return (n0 - t * d0) / (t * d1 - n1)


def _determinant(N: Expr, D: Expr, x: Symbol) -> Expr:
    """``N' D - N D'``, the numerator of ``T'``."""
    n1, n0 = _linear(N, x)
    d1, d0 = _linear(D, x)
    return expand(n1 * d0 - n0 * d1)


def _norm_at_pair(L: Expr, Q: Expr, x: Symbol) -> Expr:
    """``L(z) L(conjugate(z))`` for the linear ``L`` and the roots ``z``,
    ``conjugate(z)`` of the monic quadratic ``Q = x**2 + b x + c``."""
    l1, l0 = _linear(L, x)
    c = _coefficients(Q, x)
    assert c is not None
    b, e = c.get(1, _ZERO), c.get(0, _ZERO)
    return expand(l0**2 - b * l0 * l1 + e * l1**2)


_SAMPLE_POINTS: Final[tuple[Rational, ...]] = (
    Integer(0), Integer(1), Integer(-1), Integer(2), Integer(-2), Rational(1, 2), Integer(3), Rational(-1, 3),
    Integer(5), Rational(7, 3))


def _constant_ratio(numerator: Expr, denominator: Expr, x: Symbol, field: Fractions) -> Optional[Expr]:
    """The ratio of the rational functions ``numerator/denominator`` of
    ``x``, which is a constant, read at two points of ``x`` in the field
    (``None`` when they differ or no point is found)."""
    values: list[Expr] = []
    for point in _SAMPLE_POINTS:
        below = field.normal(_replaced(denominator, {x: point}))
        if field.is_zero(below) is not False:
            continue
        above = field.normal(_replaced(numerator, {x: point}))
        if field.is_zero(above) is not False:
            continue
        values.append(field.normal(above / below))
        if len(values) == 2:
            break
    if len(values) < 2 or field.is_zero(values[0] - values[1]) is not True:
        return None
    return values[0]


def _cross_ratio(a: Optional[Expr], b: Optional[Expr], c: Optional[Expr], d: Optional[Expr],
                 x: Symbol) -> tuple[Expr, Expr, Expr]:
    """``(N, D, m)`` with ``S = N/D`` the cross ratio sending ``a, b, d``
    to ``0, 1, oo`` and ``c`` to ``1/m`` (``None`` is the point at
    infinity, at most one of them)."""
    if a is None:
        assert b is not None and c is not None and d is not None
        return (b - d, x - d, (c - d) / (b - d))
    if b is None:
        assert c is not None and d is not None
        return (x - a, x - d, (c - d) / (c - a))
    if d is None:
        assert c is not None
        return (x - a, b - a, (b - a) / (c - a))
    if c is None:
        return ((x - a) * (b - d), (x - d) * (b - a), (b - a) / (b - d))
    return (expand((x - a) * (b - d)), expand((x - d) * (b - a)), ((c - d) * (b - a)) / ((c - a) * (b - d)))


def _square_map(cell: _Cell, P: Expr, x: Symbol, constants: _Constants) -> Optional[_Map]:
    """The cross ratio of a cell between real branch points, all four of
    them real."""
    if len(cell.rest) != 2:
        return None
    c, d = cell.rest
    N, D, m = _cross_ratio(cell.a, cell.b, c, d, x)
    N, D = expand(N), expand(D)
    determinant = _determinant(N, D, x)
    field = constants.field([N, D, m, P, determinant], [x, _fresh('u')])
    m = field.normal(m)
    determinant = field.normal(determinant)
    sigma = constants.sign(determinant)
    if sigma is None or sigma == 0:
        return None
    S = cancel(N / D)
    # C = S'**2 P/(S (1 - S)(1 - m S)) = det**2 P/(N (D - N)(D - m N) D)
    C = _constant_ratio(expand(determinant**2 * P), expand(N * (D - N) * (D - m * N) * D), x, field)
    if C is None or constants.sign(C) != 1:
        return None
    root_C = constants.radical(C, 'C')
    theta = asin(sqrt(S))
    # w = sqrt(S (1 - S)(1 - m S)) = |S'| sqrt(P)/sqrt(C)
    w_r = sigma * determinant / (D**2 * root_C)
    return _Map(_SQUARE, N, D, m, theta, S, w_r, 2 * sigma / root_C, _ZERO, _ZERO, [], _ZERO)


def _cosine_map(cell: _Cell, radicand: _Radicand, P: Expr, x: Symbol, constants: _Constants) -> Optional[_Map]:
    """The map of a cell between two real branch points with a pair of
    complex roots: the ends to ``-1``, ``1`` and the complex roots onto
    the imaginary axis."""
    Q = radicand.pairs[0]
    a, b = cell.a, cell.b
    if a is None and b is None:
        return None
    if a is None or b is None:
        # a cubic: (r, oo) or (-oo, r)
        r = b if a is None else a
        assert r is not None
        A = constants.radical(_field_normal(constants, _replaced(Q, {x: r})), 'A')
        if b is None:
            N, D = x - r - A, x - r + A
        else:
            N, D = x - r + A, x - r - A
    else:
        r1, r2 = (b, a) if cell.wraps else (a, b)
        A = constants.radical(_field_normal(constants, _replaced(Q, {x: r1})), 'A')
        B = constants.radical(_field_normal(constants, _replaced(Q, {x: r2})), 'B')
        if cell.wraps:
            N, D = B * (x - r1) - A * (x - r2), B * (x - r1) + A * (x - r2)
        else:
            N, D = B * (x - r1) + A * (x - r2), B * (x - r1) - A * (x - r2)
    N, D = expand(N), expand(D)
    # (the products of the radicals, sqrt(5)*sqrt(10) = 5*sqrt(2), are
    # constants of the field too)
    norms = [_norm_at_pair(N, Q, x), _norm_at_pair(D, Q, x)]
    determinant = _determinant(N, D, x)
    field = constants.field([N, D, P, Q, determinant] + norms, [x, _fresh('u')])
    gamma = field.normal(norms[0] / norms[1])
    if constants.sign(gamma) != 1:
        return None
    m = field.normal(1 / (1 + gamma))
    determinant = field.normal(determinant)
    sigma = constants.sign(determinant)
    if sigma is None or sigma == 0:
        return None
    if sigma > 0:
        # T decreasing, the amplitude acos(T) increasing along the cell
        N, determinant, sigma = expand(-N), field.normal(-determinant), -1
    # K = T'**2 P/((1 - T**2)(1 - m + m T**2)) = det**2 P/((D**2 - N**2)((1 - m) D**2 + m N**2))
    K = _constant_ratio(expand(determinant**2 * P), expand((D**2 - N**2) * ((1 - m) * D**2 + m * N**2)), x, field)
    if K is None or constants.sign(K) != 1:
        return None
    root_K = constants.radical(K, 'K')
    T = cancel(N / D)
    Y_r = sigma * determinant / (D**2 * root_K)
    W = [field.normal(1 - m), field.normal(2 * m - 1), field.normal(-m)]
    return _Map(_COSINE, N, D, m, acos(T), 1 - T**2, T * Y_r, -sigma / root_K, sigma / root_K, Y_r, W, _ZERO)


def _field_normal(constants: _Constants, e: Expr) -> Expr:
    """``e`` in the reduced form of the field of the constants."""
    return constants.field([e], [_fresh('u')]).normal(e)


def _jacobi_map(cell: _Cell, radicand: _Radicand, P: Expr, x: Symbol, constants: _Constants) -> Optional[_Map]:
    """Jacobi's substitution for an even quartic ``lam (x**2 - r1**2)(x**2 -
    r2**2)``, ``0 < r1 < r2``, ``lam > 0``, on its cell ``(-r1, r1)``: ``x =
    r1 sin(theta)``, ``m = r1**2/r2**2``; on the cell through infinity
    ``|x| > r2``: ``x = r2/sin(theta)`` ([Byrd]_ 213, 219). ``None`` for
    another cell or radicand (the cross ratio takes them)."""
    reals = radicand.reals
    if len(reals) != 4 or radicand.pairs:
        return None
    c = _coefficients(P, x)
    if c is None or any(k % 2 for k in c) or constants.sign(radicand.lam) != 1:
        return None
    r1, r2 = reals[2], reals[3]
    field = constants.field([P, r1, r2], [x, _fresh('u')])
    if field.is_zero(reals[0] + r2) is not True or field.is_zero(reals[1] + r1) is not True:
        return None
    m = field.normal(r1**2 / r2**2)
    root_lam = constants.radical(radicand.lam, 'L')
    W = [_ONE, field.normal(-1 - m), m]
    if cell.a == reals[1] and cell.b == r1:
        # dx/sqrt(P) = d(theta)/(sqrt(lam) r2 sqrt(1 - m sin(theta)**2))
        T = x / r1
        Y_r = 1 / (root_lam * r1 * r2)
        factor_ = 1 / (root_lam * r2)
        return _Map(_JACOBI, x, r1, m, asin(T), T**2, T * Y_r, factor_, factor_, Y_r, W, _ZERO)
    if cell.a == r2 and cell.b == reals[0] and cell.wraps:
        T = r2 / x
        Y_r = 1 / (root_lam * x**2)
        factor_ = -1 / (root_lam * r2)
        return _Map(_JACOBI, r2, x, m, asin(T), T**2, T * Y_r, factor_, factor_, Y_r, W, _ZERO)
    return None


def _tangent_map(radicand: _Radicand, P: Expr, x: Symbol, constants: _Constants) -> Optional[_Map]:
    """The map of the line for a quartic without real roots, positive:
    the roots of the two quadratic factors onto the imaginary axis."""
    if len(radicand.pairs) != 2:
        return None
    Q1, Q2 = radicand.pairs
    c1, c2 = _coefficients(Q1, x), _coefficients(Q2, x)
    if c1 is None or c2 is None:
        return None
    b1, e1 = c1.get(1, _ZERO), c1.get(0, _ZERO)
    b2, e2 = c2.get(1, _ZERO), c2.get(0, _ZERO)
    field = constants.field([P, Q1, Q2], [x, _fresh('u')])
    N: Expr
    D: Expr
    if field.is_zero(b1 - b2) is True:
        N, D = x + b1 / 2, _ONE
    else:
        # the degenerate members Q1 + mu Q2 of the pencil
        a_mu = field.normal(b2**2 - 4 * e2)
        b_mu = field.normal(2 * b1 * b2 - 4 * e1 - 4 * e2)
        c_mu = field.normal(b1**2 - 4 * e1)
        discriminant = field.normal(b_mu**2 - 4 * a_mu * c_mu)
        if constants.sign(discriminant) != 1:
            return None
        R = constants.radical(discriminant, 'M')
        field = constants.field([P, Q1, Q2, R], [x, _fresh('u')])
        xis: list[Expr] = []
        for root in (R, -R):
            mu = field.normal((-b_mu + root) / (2 * a_mu))
            xis.append(field.normal(-(b1 + mu * b2) / (2 * (1 + mu))))
        N, D = x - xis[0], x - xis[1]
        if constants.sign(xis[0] - xis[1]) == -1:
            N, D = -N, -D
    N, D = expand(N), expand(D)
    norms = [_norm_at_pair(L, Q, x) for Q in (Q1, Q2) for L in (N, D)]
    determinant = _determinant(N, D, x)
    field = constants.field([P, Q1, Q2, N, D, determinant] + norms, [x, _fresh('u')])
    gammas = [field.normal(norms[0] / norms[1]), field.normal(norms[2] / norms[3])]
    if any(constants.sign(g) != 1 for g in gammas):
        return None
    order = constants.sign(gammas[1] - gammas[0])
    if order is None or order == 0:
        return None
    if order < 0:
        gammas.reverse()
        Q1, Q2 = Q2, Q1
    g1, g2 = gammas
    m = field.normal(1 - g1 / g2)
    determinant = field.normal(determinant)
    sigma = constants.sign(determinant)
    if sigma is None or sigma == 0:
        return None
    if sigma < 0:
        # T increasing, and the amplitude with it
        N, determinant, sigma = expand(-N), field.normal(-determinant), 1
    # K = T'**2 P/((T**2 + g1)(T**2 + g2)) = det**2 P/((N**2 + g1 D**2)(N**2 + g2 D**2))
    K = _constant_ratio(expand(determinant**2 * P), expand((N**2 + g1 * D**2) * (N**2 + g2 * D**2)), x, field)
    if K is None or constants.sign(K) != 1:
        return None
    root_K = constants.radical(K, 'K')
    gamma1 = constants.radical(g1, 'G')
    gamma2 = constants.radical(g2, 'G')
    T = N / D
    if not D.has(x):
        # T = x - p has no pole: the arctangent is continuous
        theta = atan(N / (gamma1 * D))
    else:
        # N**2 + g1 D**2 vanishes at the roots of Q1: a constant times Q1
        scale = _constant_ratio(expand(N**2 + g1 * D**2), Q1, x, field)
        if scale is None or constants.sign(scale) != 1:
            return None
        theta = 2 * atan(N / (gamma1 * D + constants.radical(scale, 'S') * sqrt(Q1)))
    Y_r = sigma * determinant / (D**2 * root_K)
    w_r = g1 / gamma2 * T * Y_r / (T**2 + g1)**2
    W = [field.normal(g1 * g2), field.normal(g1 + g2), _ONE]
    return _Map(_TANGENT, N, D, m, theta, T**2 / (T**2 + g1), w_r, sigma / (gamma2 * root_K), sigma / root_K, Y_r,
                W, g1)


# ---------------------------------------------------------------------------
# Hermite reduction on y**2 = W(v)

class _Reduction:
    """``Integral(Q(v)/(2*sqrt(W(v))), v) == algebraic*sqrt(W) + sum(c*Integral(v**j/(2*sqrt(W)), v)
    for j, c in polynomial.items()) + sum(c*Integral(1/((v - p)*2*sqrt(W)), v) for p, c in poles)``,
    the polynomial of degree below ``deg(W) - 1`` and the poles simple and
    not at the roots of ``W``."""

    __slots__ = ('algebraic', 'polynomial', 'poles')

    def __init__(self, algebraic: Expr, polynomial: dict[int, Expr], poles: list[tuple[Expr, Expr]]) -> None:
        self.algebraic: Final[Expr] = algebraic
        self.polynomial: Final[dict[int, Expr]] = polynomial
        self.poles: Final[list[tuple[Expr, Expr]]] = poles


def _taylor(W: list[Expr], p: Expr, field: Fractions) -> list[Expr]:
    """The coefficients of ``W(v)`` in the powers of ``v - p``."""
    result: list[Expr] = []
    for i in range(len(W)):
        total: Expr = _ZERO
        for j in range(i, len(W)):
            total = total + _binomial(j, i) * W[j] * p**(j - i)
        result.append(field.normal(total))
    return result


def _binomial(n: int, k: int) -> int:
    result = 1
    for i in range(k):
        result = result * (n - i) // (i + 1)
    return result


def _add_to(polynomial: dict[int, Expr], c: Expr, p: Expr, e: int, field: Fractions) -> None:
    """``polynomial += c*(v - p)**e``."""
    for r in range(e + 1):
        term = field.normal(c * _binomial(e, r) * (-p)**(e - r))
        polynomial[r] = field.normal(polynomial.get(r, _ZERO) + term)


def _hermite(parts: PartialFractions, W: list[Expr], v: Symbol, field: Fractions) -> Optional[_Reduction]:
    """The Hermite reduction of ``Integral(Q(v)/(2*sqrt(W(v))), v)`` for the
    partial fractions of ``Q``: with ``2 sqrt(W) d(g sqrt(W))/dv = 2 g' W
    + g W'``, ``g = (v - p)**-j`` lowers the order of a pole ``p``
    (``sum_i (i - 2 j) W_i (v - p)**(i - j - 1)`` with ``W_i`` the
    coefficients of ``W`` at ``p``: the lowest term is ``-2 j W_0 (v -
    p)**(-j - 1)`` at an ordinary point, ``(1 - 2 j) W_1 (v - p)**-j`` at a
    root of ``W``), and ``g = v**l`` the degree of the polynomial part
    (``sum_i (2 l + i) w_i v**(l + i - 1)``)."""
    d = len(W) - 1
    polynomial: dict[int, Expr] = {j: field.normal(c) for j, c in parts.polynomial.items()}
    algebraic: list[Expr] = []
    simple: list[tuple[Expr, Expr]] = []
    for alpha, beta, powers in parts.poles:
        p = field.normal(-beta / alpha)
        coefficients: dict[int, Expr] = {k: field.normal(c / alpha**k) for k, c in powers.items()}
        taylor = _taylor(W, p, field)
        branch = field.is_zero(taylor[0])
        if branch is None:
            return None
        lowest = 1 if branch else 2
        for k in range(max(coefficients), lowest - 1, -1):
            c = coefficients.pop(k, _ZERO)
            if field.is_zero(c) is not False:
                continue
            if branch:
                j, lead, start = k, (1 - 2 * k) * taylor[1], 1
            else:
                j, lead, start = k - 1, -2 * (k - 1) * taylor[0], 0
            g = field.normal(c / lead)
            algebraic.append(g * (v - p)**(-j))
            for i in range(start + 1, d + 1):
                e = i - j - 1
                coefficient = field.normal(-g * (i - 2 * j) * taylor[i])
                if field.is_zero(coefficient) is not False:
                    continue
                if e < 0:
                    coefficients[-e] = field.normal(coefficients.get(-e, _ZERO) + coefficient)
                else:
                    _add_to(polynomial, coefficient, p, e, field)
        if not branch and 1 in coefficients and field.is_zero(coefficients[1]) is False:
            simple.append((p, coefficients[1]))
    top = max(polynomial, default=-1)
    for n in range(top, d - 2, -1):
        c = polynomial.pop(n, _ZERO)
        if field.is_zero(c) is not False:
            continue
        l = n - d + 1
        g = field.normal(c / ((2 * l + d) * W[d]))
        algebraic.append(g * v**l)
        for i in range(d):
            e = l + i - 1
            coefficient = field.normal(-g * (2 * l + i) * W[i])
            if e < 0 or field.is_zero(coefficient) is not False:
                continue
            polynomial[e] = field.normal(polynomial.get(e, _ZERO) + coefficient)
    rest = {j: c for j, c in polynomial.items() if field.is_zero(c) is False}
    return _Reduction(add(*algebraic) if algebraic else _ZERO, rest, simple)


# ---------------------------------------------------------------------------
# The integrals left after the reduction

def _legendre_terms(reduction: _Reduction, mapping: _Map, root: Expr, constants: _Constants,
                    field: Fractions) -> Optional[Expr]:
    """``a_0 F + a_1 (F - E)/m - sum(c/p Pi(1/p))`` at the amplitude of the
    map."""
    m, theta = mapping.m, mapping.theta
    a0 = reduction.polynomial.get(0, _ZERO)
    a1 = reduction.polynomial.get(1, _ZERO)
    if any(j > 1 for j in reduction.polynomial):
        return None
    terms: list[Expr] = []
    first = field.normal(a0 + a1 / m)
    second = field.normal(-a1 / m)
    if field.is_zero(first) is False:
        terms.append(first * elliptic_f(theta, m))
    if field.is_zero(second) is False:
        terms.append(second * elliptic_e(theta, m))
    for p, c in reduction.poles:
        n = field.normal(1 / p)
        terms.append(field.normal(-c / p) * _third_kind(n, mapping, root, constants, field))
    return add(*terms) if terms else _ZERO


def _third_kind(n: Expr, mapping: _Map, root: Expr, constants: _Constants, field: Fractions) -> Expr:
    """``Pi(n; theta | m)``; for a real ``n > 1`` on the maps where
    ``n sin(theta)**2 = 1`` may be a removable point of the integrand
    (where the logarithmic singularity cancels with one of the
    elementary part), its real form ([DLMF]_ 19.7.9 with ``n`` and
    ``m/n`` exchanged, the logarithm of a square):

        Pi(n) = F - Pi(m/n) + log(rho**2)/(4 p),    p = sqrt((n - 1)(n - m)/n),
        rho = ((1 - u)(1 - m u) + p**2 u + 2 p w)/((1 - n u)(1 - m u/n)),

    ``u = sin(theta)**2``, ``w = sin(theta) cos(theta) sqrt(1 - m u)``.
    Beyond its pole ``mpmath`` continues ``Pi`` with a constant imaginary
    part, which would jump at such a point inside an interval."""
    m, theta = mapping.m, mapping.theta
    if mapping.kind == _SQUARE or constants.sign(n - 1) != 1:
        return elliptic_pi(n, theta, m)
    square = field.normal((n - 1) * (n - m) / n)
    p = constants.radical(square, 'p')
    u = mapping.u
    denominator = (1 - n * u) * (1 - m * u / n)
    few = bool(constants.parameters)
    rho = _tidy(((1 - u) * (1 - m * u) + square * u) / denominator, few) + \
        _tidy(2 * p * mapping.w_r / denominator, few) * root
    return elliptic_f(theta, m) - elliptic_pi(field.normal(m / n), theta, m) + log(rho**2) / (4 * p)


def _elementary_terms(reduction: _Reduction, mapping: _Map, root: Expr, constants: _Constants,
                      field: Fractions) -> Optional[Expr]:
    """The integrals of ``1/(2 sqrt(W))`` and ``1/((v - p) 2 sqrt(W))`` for
    the quadratic ``W`` of the odd part at ``v = T(x)**2``, ``sqrt(W(v)) =
    Y`` ([GR]_ 2.261, 2.266):

        Integral(1/sqrt(W)) = log(2 sqrt(w_2) Y + W'(v))/sqrt(w_2)        (w_2 > 0)
                            = -asin(W'(v)/sqrt(w_1**2 - 4 w_2 w_0))/sqrt(-w_2)    (w_2 < 0)
        Integral(1/((v - p) sqrt(W))) = -log((2 W(p) + W'(p)(v - p) + 2 sqrt(W(p)) Y)/(v - p))/sqrt(W(p))
                            = atan((2 W(p) + W'(p)(v - p))/(2 sqrt(-W(p)) Y))/sqrt(-W(p))   (W(p) < 0)

    The argument of the logarithm of a pole changes its sign where ``v``
    passes ``p``; when ``p`` is in the range of ``v`` on the cell
    (``[0, 1]`` for the cosine map, ``[0, oo)`` for the tangent map) the
    logarithm is that of its square, real on the whole cell."""
    if any(j > 0 for j in reduction.polynomial):
        return None
    W = mapping.W
    v = (mapping.N / mapping.D)**2
    Y = mapping.Y_r * root
    w0, w1, w2 = W
    derivative = 2 * w2 * v + w1
    terms: list[Expr] = []
    a0 = reduction.polynomial.get(0, _ZERO)
    if field.is_zero(a0) is False:
        sign = constants.sign(w2)
        if sign is None or sign == 0:
            return None
        if sign > 0:
            r = sqrt(w2)
            terms.append(a0 * log(2 * r * Y + derivative) / (2 * r))
        else:
            discriminant = field.normal(w1**2 - 4 * w2 * w0)
            terms.append(-a0 * asin(derivative / sqrt(discriminant)) / (2 * sqrt(-w2)))
    for p, c in reduction.poles:
        Wp = field.normal(w0 + w1 * p + w2 * p**2)
        dWp = field.normal(w1 + 2 * w2 * p)
        sign = constants.sign(Wp)
        if sign is not None and sign < 0:
            r = sqrt(-Wp)
            terms.append(c * atan((2 * Wp + dWp * (v - p)) / (2 * r * Y)) / (2 * r))
            continue
        r = sqrt(Wp)
        few = bool(constants.parameters)
        argument = _tidy((2 * Wp + dWp * (v - p)) / (v - p), few) + _tidy(2 * r * mapping.Y_r / (v - p), few) * root
        inside = constants.sign(p) == 1 and (mapping.kind == _TANGENT or constants.sign(1 - p) == 1)
        if inside:
            terms.append(-c * log(argument**2) / (4 * r))
        else:
            terms.append(-c * log(argument) / (2 * r))
    return add(*terms) if terms else _ZERO


# ---------------------------------------------------------------------------
# A cell

def _poles(R: Expr, x: Symbol, constants: _Constants) -> Optional[list[Expr]]:
    """The poles of the rational function ``R`` in closed form (the
    roots of the linear and quadratic factors of its denominator, the
    square root of a discriminant with parameters a radical of the
    constants, times ``I`` when it is negative); ``None`` when a factor
    is of a higher degree or the sign of such a discriminant is not
    decided."""
    _, denominator = fraction(cancel(R))
    if not denominator.has(x):
        return []
    found = _factor_list(denominator, x)
    if found is None:
        return None
    result: list[Expr] = []
    for factor_, _ in found[1]:
        c = _coefficients(factor_, x)
        if c is None or not c:
            return None
        d = max(c)
        if d == 0:
            continue
        if d == 1:
            result.append(cancel(-c.get(0, _ZERO) / c[1]))
        elif d == 2:
            a, b, e = c[2], c.get(1, _ZERO), c.get(0, _ZERO)
            discriminant = cancel(b**2 - 4 * a * e)
            if discriminant.free_symbols:
                # (integration round 32, task EL: sqrt(-p) of the poles of
                # 1/(x**2 + p) was a constant outside the field)
                sign = constants.sign(discriminant)
                if sign is None or sign == 0:
                    return None
                root = constants.radical(discriminant, 'R') if sign > 0 else \
                    I * constants.radical(cancel(-discriminant), 'R')
            else:
                root = sqrt(expand(discriminant))
            result.extend([(-b - root) / (2 * a), (-b + root) / (2 * a)])
        else:
            return None
    return result


def _cell_antiderivative(R: Expr, P: Expr, root: Expr, cell: _Cell, radicand: _Radicand, x: Symbol,
                         constants: _Constants) -> Optional[tuple[Expr, Expr]]:
    """An antiderivative of ``R/root`` on the cell, ``root**2 == P``, as
    ``(F, S)`` for ``F + S*root`` with ``S`` rational in ``x`` (with the
    dummies of the constants)."""
    mapping: Optional[_Map]
    if radicand.pairs and len(radicand.pairs) == 2:
        mapping = _tangent_map(radicand, P, x, constants)
    elif radicand.pairs:
        mapping = _cosine_map(cell, radicand, P, x, constants)
    else:
        mapping = _jacobi_map(cell, radicand, P, x, constants)
        if mapping is None:
            mapping = _square_map(cell, P, x, constants)
    if mapping is None:
        return None
    poles = _poles(R, x, constants)
    if poles is None:
        return None
    t, u = _fresh('t'), _fresh('u')
    N, D = mapping.N, mapping.D
    X = _inverse(N, D, x, t)
    G = cancel(_replaced(R, {x: X}))
    T = N / D
    images: list[Expr] = []
    for pole in poles:
        image = cancel(_replaced(T, {x: pole}))
        images.append(image)
    d1, _ = _linear(D, x)
    if d1 != 0:
        n1, _ = _linear(N, x)
        images.append(cancel(n1 / d1))
    m = mapping.m
    exprs: list[Expr] = [G, m, mapping.gamma]
    exprs.extend(images)
    exprs.extend(mapping.W)
    field = constants.field(exprs, [t, u])
    if mapping.kind == _SQUARE:
        even = _replaced(G, {t: u})
        odd: Expr = _ZERO
        field.add_candidates(images + [field.normal(1 / m)])
    else:
        parts = field.cosine_parts(G, t, images)
        if parts is None:
            return None
        if mapping.kind == _COSINE:
            even = 2 * parts.even
        elif mapping.kind == _JACOBI:
            even = 2 * _replaced(parts.even, {u: 1 - u})
        else:
            g1 = mapping.gamma
            even = 2 * _replaced(parts.even, {u: 1 - g1 * u / (1 - u)})
            field.add_candidates([field.normal(tau**2 / (tau**2 + g1)) for tau in images])
        odd = 2 * _replaced(parts.odd, {u: 1 - u})
        field.add_candidates([field.normal(tau**2) for tau in images] + [field.normal(1 / m)])
    W_legendre = [_ZERO, _ONE, field.normal(-1 - m), m]
    found = field.partial_fractions(even)
    if found is None:
        return None
    reduced = _hermite(found, W_legendre, u, field)
    if reduced is None:
        return None
    transcendental = _legendre_terms(reduced, mapping, root, constants, field)
    if transcendental is None:
        return None
    algebraic = mapping.kappa * _replaced(reduced.algebraic, {u: mapping.u}) * mapping.w_r
    total = mapping.kappa * transcendental
    if odd != 0:
        found = field.partial_fractions(odd)
        if found is None:
            return None
        reduced_odd = _hermite(found, mapping.W, u, field)
        if reduced_odd is None:
            return None
        v = T**2
        elementary = _elementary_terms(reduced_odd, mapping, root, constants, field)
        if elementary is None:
            return None
        algebraic = algebraic + mapping.odd * _replaced(reduced_odd.algebraic, {u: v}) * mapping.Y_r
        total = total + mapping.odd * elementary
    return total, algebraic


# ---------------------------------------------------------------------------
# The checks

def _points(cell: _Cell, values: dict[Basic, Basic], constants: _Constants) -> Optional[list[Expr]]:
    """Real points inside the cell (the parameters at ``values``) and
    complex points next to them."""
    ends: list[Optional[float]] = []
    for end in (cell.a, cell.b):
        if end is None:
            ends.append(None)
            continue
        z = reliable_complex(_replaced(constants.restore(end), values), 20)
        if z is None:
            return None
        ends.append(z.real)
    a, b = ends
    reals: list[float]
    if a is None and b is None:
        reals = [-2.3, 0.4, 3.1]
    elif a is None:
        assert b is not None
        reals = [b - 0.3, b - 1.7, b - 5.2]
    elif b is None:
        reals = [a + 0.3, a + 1.7, a + 5.2]
    elif cell.wraps:
        reals = [a + 0.4, a + 3.3, b - 0.4, b - 3.3]
    else:
        reals = [a + (b - a) * f for f in (0.21, 0.5, 0.83)]
    points: list[Expr] = []
    for value in reals:
        q = Fraction(value).limit_denominator(1000)
        points.append(Rational(q.numerator, q.denominator))
    complexes: list[Expr] = [points[0] + I / 7, points[-1] - I / 5]
    return points + complexes


def _checked(F: Expr, f: Expr, g: Expr, x: Symbol, cell: _Cell, constants: _Constants) -> bool:
    """Whether ``F' == f`` numerically at real points of the cell and ``F'
    == g`` at complex points next to them (``g`` is ``f`` for one square
    root; for several, whose product is ``sqrt(P)`` times a sign on the
    cell only, ``g`` is that sign times the form in ``sqrt(P)``), for one
    sample of the parameters."""
    found = constants.sample(str(f))
    if found is None:
        return False
    values: dict[Basic, Basic] = {s: v for s, v in found.items()}
    points = _points(cell, values, constants)
    if points is None:
        return False
    # (the parameters replaced before the derivative, whose size with
    # them took most of the time of a region: 1/((x**2 + p)*sqrt(x**3 + 1)))
    derivative = (_replaced(F, values) if values else F).diff(x)
    f_, g_ = (_replaced(f, values), _replaced(g, values)) if values else (f, g)
    tested = 0
    for point in points:
        at: dict[Symbol, Expr] = {x: point}
        expected = reliable_complex(f_ if point.is_extended_real else g_, _DIGITS, at)
        got = reliable_complex(derivative, _DIGITS, at)
        if expected is None or got is None:
            continue
        if abs(got - expected) > _TOLERANCE * max(1.0, abs(expected)):
            return False
        tested += 1
    return tested >= 3


# ---------------------------------------------------------------------------
# The integrand on the cells

def elliptic_antiderivative(f: ExprLike, x: Symbol, assumptions: Assumptions = None) -> Optional[Expr]:
    """An antiderivative of ``f``, rational in ``x`` and in the square root
    of a squarefree cubic or quartic ``P`` (one root, or several roots of
    rational functions whose product is such a root up to a sign), in
    Legendre's elliptic integrals ``elliptic_f``, ``elliptic_e`` and
    ``elliptic_pi`` of an amplitude which is an algebraic function of
    ``x``, with the elementary part of Trager's algorithm; ``None`` when
    ``f`` is not of this kind, the roots of ``P`` are not found in real
    radicals (an irreducible cubic other than ``y**3 + q``, a quartic
    whose resolvent cubic has no positive rational root, a cubic or a
    non-biquadratic quartic with parameters), the order of the real
    roots or a sign is not decided under the ``assumptions``, ``P`` is
    negative on the whole line, or a check fails.

    The answer is an antiderivative on every interval of the real line
    where ``P > 0`` (where the integrand is real for real coefficients)
    and on complex neighbourhoods of these intervals; a ``Piecewise`` by
    interval when there are several, the last with the condition
    ``True``; the amplitude increases with ``x`` on the interval but on
    the one through infinity of Jacobi's map. See the module docstring
    and ``docs/conventions.md`` for the third kind beyond its pole.

    The parameters are taken for real ones: when the substitution depends
    on their signs, the answer is a ``Piecewise`` by region of the
    parameters, the cases of the points cut between the regions first
    (computed there), the regions in increasing order, the last with the
    condition ``True`` (the formula taken for complex values of the
    parameters, right near the real values of its region). The conditions
    on ``x`` are defined at every real value of the parameters (at those
    of the assumptions when there are some): the radicands of the ends
    which may be negative outside their region are written ``Abs(N)``, an
    end ``N/D`` is compared as ``D*x`` with ``N`` (:func:`_real_condition`,
    :func:`_restored_condition`), so that a value can be put in the
    answer. ``None`` when
    there are more than 16 regions and points, a point cut is an
    algebraic number of degree three or more, or one region or case has
    no answer.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import sqrt
    >>> from sympy_extras.integrals.elliptic_indefinite import elliptic_antiderivative
    >>> x = symbols('x')
    >>> elliptic_antiderivative(sqrt(1 - x**4), x)
    x*sqrt(1 - x**4)/3 + sqrt(2)*elliptic_f(acos(-x), 1/2)/3
    >>> elliptic_antiderivative(1/sqrt(x**3 - x), x)
    Piecewise((sqrt(2)*elliptic_f(asin(sqrt(x + 1)), 1/2), (x > -1) & (x < 0)), (sqrt(2)*elliptic_f(asin(sqrt((x - 1)/x)), 1/2), True))
    >>> elliptic_antiderivative(1/((x - 2)*sqrt(x**3 - x)), x)
    Piecewise((-sqrt(2)*elliptic_pi(1/3, asin(sqrt(x + 1)), 1/2)/3, (x > -1) & (x < 0)), (sqrt(2)*(-elliptic_f(asin(sqrt((x - 1)/x)), 1/2)/2 - elliptic_pi(2, asin(sqrt((x - 1)/x)), 1/2)/2), True))
    >>> elliptic_antiderivative(1/sqrt(x**5 + 1), x) is None
    True
    >>> a = symbols('a')
    >>> elliptic_antiderivative(1/sqrt((x**2 + 1)*(x**2 + a)), x)
    Piecewise((-x*sqrt(x**2 + 1)*log((2*sqrt(x**2 + 1) + 2)/x)/sqrt(x**2*(x**2 + 1)), Eq(a, 0)), ((x**2 + 1)*atan(x)/sqrt((x**2 + 1)**2), Eq(a, 1)), (elliptic_f(acos(sqrt(-a)/x), -1/(a - 1))/sqrt(1 - a), a < 0), (elliptic_f(atan(x/sqrt(a)), 1 - a), (a > 0) & (a < 1)), (elliptic_f(atan(x), (a - 1)/a)/sqrt(a), True))
    """
    f_ = to_expr(f)
    found = attempt(lambda: _antiderivative(f_, x, assumptions), _budget(), native=True)
    return found


def _antiderivative(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """:func:`elliptic_antiderivative` for a variable without assumptions
    (the cells and their checks reach the negative values of a positive
    ``x``; the answer holds where the assumptions put it)."""
    plain = _fresh('x')
    found = _plain_antiderivative(_replaced(f, {x: plain}), plain, assumptions)
    return None if found is None else _replaced(found, {plain: x})


def _plain_antiderivative(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    parsed = _parse(f, x)
    if parsed is None:
        return None
    parameters = sorted((s for s in f.free_symbols if isinstance(s, Symbol) and s != x), key=lambda s: s.name)
    if len(parameters) == 1:
        region = _assumed_region(parameters[0], assumptions, True)
        if region is not None:
            return _by_regions(f, x, parameters[0], region, parsed, _statements(assumptions))
    if len(parameters) > 1:
        return _by_conditions(f, x, parameters, assumptions, parsed)
    problem = _Problem(f, x, parsed)
    answer = _region_answer(problem, _Constants(parameters, assumptions))
    return None if answer is None else _assembled([], [(true, answer)], x, _statements(assumptions))


def _by_conditions(f: Expr, x: Symbol, parameters: list[Symbol], assumptions: Assumptions,
                   parsed: _Integrand) -> Optional[Expr]:
    """:func:`elliptic_antiderivative` with several real parameters: the
    regions are the conjunctions of signs of the polynomials in the
    parameters which the reduction needs and the assumptions do not
    decide (:class:`_SplitOn`), each kept when it is not empty
    (:func:`~sympy_extras.integrals.conditions.satisfiable_region`); the
    zero set of such a polynomial linear in a parameter with a numerical
    coefficient is a case of its own, the problem with that parameter
    substituted (other zero sets get no case, as in
    :mod:`sympy_extras._special_values`)."""
    from .conditions import satisfiable_region
    base = _statements(assumptions)
    if any(not isinstance(s, Symbol) or s.is_extended_real is False for s in parameters):
        return None
    problem = _Problem(f, x, parsed)
    pending: list[list[Boolean]] = [[]]
    answers: list[tuple[list[Boolean], _Answer]] = []
    cases: list[tuple[Expr, Boolean]] = []
    while pending:
        if len(answers) + len(pending) + len(cases) > _MOST_REGIONS:
            return None
        conditions = pending.pop(0)
        constants = _Constants(parameters, base + conditions, None, True)
        try:
            answer = _region_answer(problem, constants)
        except _SplitOn as split:
            factor_ = split.factor
            branches: list[list[Boolean]] = []
            for relation in (gt(factor_, _ZERO), lt(factor_, _ZERO)):
                branch = conditions + [_normalised(relation, parameters)]
                found = satisfiable_region(parameters, base + branch)
                if found is None:
                    return None
                if found:
                    branches.append(branch)
            if len(branches) < 2:
                # (the conditions decide the sign which ask did not)
                return None
            pending[0:0] = branches
            case = _on_zero_set(f, x, parameters, factor_, base, conditions)
            if case is None:
                return None
            cases.extend(case)
            continue
        if answer is None:
            return None
        answers.append((conditions, answer))
    regions = [(and_(*conditions) if conditions else true, answer) for conditions, answer in answers]
    return _assembled(cases, regions, x, base)


def _normalised(relation: Boolean, parameters: list[Symbol]) -> Boolean:
    """``g > 0`` or ``g < 0`` written ``s > v`` or ``s < v`` when ``g`` is
    linear in one parameter ``s`` with a numerical coefficient and no
    other (the form of the intervals of :func:`_assumed_region`)."""
    if not isinstance(relation, (Gt, Lt)):
        return relation
    g = relation.lhs - relation.rhs
    if len(g.free_symbols) != 1:
        return relation
    s = next(iter(parameters_ for parameters_ in parameters if parameters_ in g.free_symbols))
    c = _coefficients(g, s)
    if c is None or max(c) != 1 or not isinstance(c[1], Rational) or not isinstance(c.get(0, _ZERO), Rational):
        return relation
    value = -c.get(0, _ZERO) / c[1]
    above = isinstance(relation, Gt) == (c[1] > 0)
    return gt(s, value) if above else lt(s, value)


def _on_zero_set(f: Expr, x: Symbol, parameters: list[Symbol], factor_: Expr, base: list[Boolean],
                 conditions: list[Boolean]) -> Optional[list[tuple[Expr, Boolean]]]:
    """The case of the zero set of the polynomial ``factor_`` in the
    region of the ``conditions``: none when it is not of the form ``s =
    v(other parameters)`` (linear in ``s`` with a numerical coefficient),
    when it is empty or the problem is not defined there; ``None`` when
    the antiderivative there is not found."""
    from sympy_extras._special_values import defined_problem
    from .conditions import satisfiable_region
    for s in parameters:
        c = _coefficients(factor_, s)
        if c is None or max(c) != 1 or not isinstance(c[1], Rational):
            continue
        value = cancel(-c.get(0, _ZERO) / c[1])
        rule: dict[Basic, Basic] = {s: value}
        others = [p for p in parameters if p != s]
        assumed = [to_boolean(statement._xreplace_evaluated(rule)) for statement in base + conditions]
        assumed = [_normalised(statement, others) for statement in assumed if statement != true]
        if any(statement == false for statement in assumed):
            return []
        found = satisfiable_region(others, assumed)
        if found is None:
            return None
        if not found:
            return []
        g = _replaced(f, rule)
        if not defined_problem(g, [x]):
            return []
        computed = _plain_antiderivative(g, x, assumed)
        if computed is None:
            from .indefinite import indefinite_integral
            from .integral import is_unevaluated
            # (with the cases of the parameters left: 1/sqrt(x**2*(x - a))
            # at b = 0 has its own at a = 0)
            computed = attempt(lambda: indefinite_integral(g, x, assumed), _budget(), native=True)
            if computed is None or is_unevaluated(computed):
                return None
        condition = and_(eq(s, value), *conditions) if conditions else eq(s, value)
        return [(computed, condition)]
    return []


class _Problem:
    """The integrand split once for all the regions of the parameter, ``f
    = A + B*root``, and Trager's reduction of ``B*root``, computed when it
    is first needed."""

    def __init__(self, f: Expr, x: Symbol, parsed: _Integrand) -> None:
        self.f: Final[Expr] = f
        self.x: Final[Symbol] = x
        self.parsed: Final[_Integrand] = parsed
        # the integrand in the one square root sqrt(P) (times a sign on
        # each cell for several roots)
        self.root: Final[Expr] = parsed.root if parsed.single else sqrt(parsed.P)
        self.algebraic: Final[Expr] = parsed.B * self.root
        self._reduced: Optional[tuple[Expr, Expr, Expr]] = None
        self._reduced_done = False

    def reduced(self) -> Optional[tuple[Expr, Expr, Expr]]:
        """``(rational, elementary, R)``: the integral of ``A``, the
        elementary part of ``B*root`` and the rest ``R/root``; ``None`` when
        the rest is not of this form."""
        if not self._reduced_done:
            self._reduced_done = True
            self._reduced = self._reduce()
        return self._reduced

    def _reduce(self) -> Optional[tuple[Expr, Expr, Expr]]:
        from .risch.rationaltools import ratint
        from .trager import trager_reduce
        parsed, x, algebraic = self.parsed, self.x, self.algebraic
        rational = ratint(parsed.A, x) if parsed.A != 0 else _ZERO
        elementary: Expr = _ZERO
        rest = algebraic
        reduced = attempt(lambda: trager_reduce(algebraic, x), _quarter(), native=True)
        if reduced is not None:
            again = _parse(reduced[1], x) if reduced[1] != 0 else None
            if reduced[1] == 0 or (again is not None and again.A == 0 and expand(again.P - parsed.P) == 0):
                elementary, rest = reduced
        R: Expr = _ZERO
        if rest != 0:
            again = _parse(rest, x)
            if again is None:
                return None
            R = cancel(again.B * parsed.P)
        return rational, elementary, R


class _Answer:
    """The antiderivative on a region of the parameters: ``common`` (the
    same on every cell) plus the piece of the cell, ``pieces`` by cell
    with their conditions (that of the last cell is not used: it is the
    rest of the line)."""

    __slots__ = ('common', 'pieces')

    def __init__(self, common: Expr, pieces: list[tuple[Expr, Boolean]]) -> None:
        self.common: Final[Expr] = common
        self.pieces: Final[list[tuple[Expr, Boolean]]] = pieces

    def replaced(self, rule: dict[Basic, Basic]) -> _Answer:
        return _Answer(_replaced(self.common, rule),
                       [(_replaced(piece, rule), to_boolean(condition._xreplace_evaluated(rule)))
                        for piece, condition in self.pieces])


def _region_answer(problem: _Problem, constants: _Constants) -> Optional[_Answer]:
    """The antiderivative on the cells of the region of ``constants``
    (:class:`_Split` when a sign changes on it); ``None`` when the
    integrand is not of this kind or a check fails."""
    parsed, x, root, algebraic, f = problem.parsed, problem.x, problem.root, problem.algebraic, problem.f
    radicand = _radicand(parsed.P, x, constants)
    if radicand is None:
        return None
    cells = _cells(radicand, constants)
    if not cells:
        return None
    reduced = problem.reduced()
    if reduced is None:
        return None
    rational, elementary, R = reduced
    pieces: list[tuple[Expr, Boolean]] = []
    for cell in cells:
        piece = elementary
        if R != 0:
            found = _cell_antiderivative(R, parsed.P, root, cell, radicand, x, constants)
            if found is None:
                return None
            piece = piece + constants.restore(found[0]) + \
                _simplified(constants.restore(found[1]), bool(constants.parameters)) * root
        # several roots: their product is sqrt(P) times a sign which may
        # change at infinity (sqrt(x)*sqrt(x**3 + 1) on x > 0 and x < -1)
        parts = [cell]
        if not parsed.single and cell.wraps:
            parts = [_Cell(cell.a, None, [], False), _Cell(None, cell.b, [], False)]
        signs: list[int] = []
        for part in parts:
            sign = 1
            if not parsed.single:
                decided = _cell_sign(parsed.root, root, part, x, constants)
                if decided is None:
                    return None
                sign = decided
            signs.append(sign)
        if len(parts) == 2 and signs[0] == signs[1]:
            # (the same sign on both sides of infinity: one piece)
            parts, signs = [cell], signs[:1]
        for part, sign in zip(parts, signs):
            if not _checked(sign * piece, f - parsed.A, sign * algebraic, x, part, constants):
                return None
            pieces.append((sign * piece, _restored_condition(part, x, constants)))
    if parsed.single:
        # the elementary part is the same on every cell
        return _Answer(rational + elementary, [(piece - elementary, condition) for piece, condition in pieces])
    return _Answer(rational, pieces)


def _assembled(cases: list[tuple[Expr, Boolean]], regions: list[tuple[Boolean, _Answer]], x: Symbol,
               statements: list[Boolean]) -> Expr:
    """The ``Piecewise`` of the values at the isolated points of the
    parameter, then of the regions by cell, the last region the rest (its
    last cell with the condition ``True``); the part common to every
    cell and region written once. The ends of the cells are written by
    :func:`_real_condition`: real for every real value of the
    parameters."""
    commons = [answer.common for _, answer in regions]
    shared: Expr = commons[0] if not cases and all(c == commons[0] for c in commons) else _ZERO
    flat: list[tuple[Expr, Boolean]] = list(cases)
    for i, (condition, answer) in enumerate(regions):
        last_region = i == len(regions) - 1
        for j, (piece, cell_) in enumerate(answer.pieces):
            last_cell = j == len(answer.pieces) - 1
            cell = _real_condition(cell_, x, statements)
            value = piece + answer.common - shared
            if last_region:
                flat.append((value, true if last_cell else cell))
            else:
                flat.append((value, condition if last_cell else and_(condition, cell)))
    if len(flat) == 1:
        return shared + flat[0][0]
    return shared + piecewise(*flat)


def _real_condition(condition: Boolean, x: Symbol, statements: list[Boolean]) -> Boolean:
    """The condition of a cell, ``x`` compared with ends which are real
    in the region of the parameters, with every radicand ``N`` in the
    parameters whose positivity the ``statements`` do not imply written
    ``Abs(N)``: the same in the region (where ``N > 0``), and real
    outside it, so that the condition is defined at every real value of
    the parameters. ``x > -sqrt(-2*a - 4*sqrt(a**2/4 - 1))/2`` (a cell of
    ``1/sqrt(x**4 + a*x**2 + 1)`` for ``a < -2``) raised
    ``NonRealComparison`` when ``a = 3`` was put in the answer, by an
    evaluation which builds every condition before it drops the pairs
    whose region does not hold."""
    if isinstance(condition, And):
        return and_(*[_real_condition(arg, x, statements) for arg in condition.args if isinstance(arg, Boolean)])
    if isinstance(condition, Or):
        return or_(*[_real_condition(arg, x, statements) for arg in condition.args if isinstance(arg, Boolean)])
    if isinstance(condition, (Gt, Lt)):
        lhs, rhs = condition.lhs, condition.rhs
        if not isinstance(lhs, Expr) or not isinstance(rhs, Expr):
            return condition
        sides = (_real_form(lhs, x, statements), _real_form(rhs, x, statements))
        return gt(*sides) if isinstance(condition, Gt) else lt(*sides)
    return condition


def _real_form(e: Expr, x: Symbol, statements: list[Boolean]) -> Expr:
    """``e`` with ``Abs`` around the radicands in the parameters (see
    :func:`_real_condition`)."""
    if not e.free_symbols - {x}:
        return e
    if isinstance(e, Pow):
        base = _real_form(e.base, x, statements)
        exponent = e.exp
        if isinstance(exponent, Rational) and not isinstance(exponent, Integer) and not base.has(x) \
                and not (statements and ask(gt(base, _ZERO), statements) is True):
            return pow(abs_(base), exponent)
        return pow(base, exponent)
    if isinstance(e, Add):
        return add(*[_real_form(arg, x, statements) for arg in e.args])
    if isinstance(e, Mul):
        return mul(*[_real_form(arg, x, statements) for arg in e.args])
    return e


#: the most regions and isolated points of a parameter
_MOST_REGIONS: Final = 16


def _by_regions(f: Expr, x: Symbol, parameter: Symbol, region: Region, parsed: _Integrand,
                statements: list[Boolean]) -> Optional[Expr]:
    """:func:`elliptic_antiderivative` with one real parameter on the
    interval ``region``, which is cut where a sign which the reduction
    needs changes: a ``Piecewise`` by region of the parameter, with the
    values at the points cut first (computed there). A cubic whose real
    root is the cube root of ``alpha*parameter + beta`` is integrated in
    that cube root ``rho`` (``parameter = (rho**3 - beta)/alpha``), cut at
    ``rho = 0``."""
    substitution = _cube_root_substitution(parsed.P, x, parameter)
    answers: list[tuple[Region, _Answer]] = []
    points: list[Algebraic] = []
    if substitution is None:
        found = _regions(f, x, parameter, region, [])
        if found is None:
            return None
        answers, points = found
    else:
        alpha, beta = substitution
        if not isinstance(alpha, Rational) or not isinstance(beta, Rational) or alpha == 0:
            return None
        a, b = Fraction(alpha.p, alpha.q), Fraction(beta.p, beta.q)
        rho = _fresh('rho')
        g = _replaced(f, {parameter: (rho**3 - beta) / alpha})
        ends = [None if end is None else _real_cube(end * a + b) for end in region]
        rho_region: Region = (ends[0], ends[1]) if a > 0 else (ends[1], ends[0])
        found = _regions(g, x, rho, rho_region, [Algebraic.from_rational(0)])
        if found is None:
            return None
        L = alpha * parameter + beta
        for (lower, upper), answer in found[0]:
            positive = (lower is not None and lower.sign() >= 0)
            value = pow(L, Rational(1, 3)) if positive else -pow(-L, Rational(1, 3))
            back = [None if end is None else (end**3 - b) / a for end in (lower, upper)]
            mapped: Region = (back[0], back[1]) if a > 0 else (back[1], back[0])
            answers.append((mapped, answer.replaced({rho: value})))
        points = [(point**3 - b) / a for point in found[1]]
        answers.sort(key=lambda item: _RegionKey(item[0]))
        points = _increasing_points(points)
    cases: list[tuple[Expr, Boolean]] = []
    for point in points:
        value_ = _algebraic_expression(point)
        if value_ is None:
            return None
        computed = _at_point(f, x, parameter, value_)
        if computed is None:
            return None
        if computed[0]:
            cases.append((computed[1], eq(parameter, value_)))
    regions: list[tuple[Boolean, _Answer]] = []
    for (lower, upper), answer in answers:
        condition: Boolean = true
        for end, above in ((lower, True), (upper, False)):
            if end is None or not any(end == point for point in points):
                continue
            expressed = _algebraic_expression(end)
            if expressed is None:
                return None
            condition = and_(condition, gt(parameter, expressed) if above else lt(parameter, expressed))
        regions.append((condition, answer))
    return _assembled(cases, regions, x, statements)


def _regions(f: Expr, x: Symbol, parameter: Symbol, region: Region,
             forced: list[Algebraic]) -> Optional[tuple[list[tuple[Region, _Answer]], list[Algebraic]]]:
    """The antiderivatives on the regions into which ``region`` is cut,
    in increasing order, and the points cut (``forced`` ones among
    them); ``None`` when a region has none, or there are more than
    :data:`_MOST_REGIONS` of them."""
    parsed = _parse(f, x)
    if parsed is None:
        return None
    problem = _Problem(f, x, parsed)
    points = [point for point in forced if _inside(point, region)]
    marks: list[Bound] = [region[0]]
    marks.extend(points)
    marks.append(region[1])
    pending: list[Region] = list(zip(marks[:-1], marks[1:]))
    answers: list[tuple[Region, _Answer]] = []
    while pending:
        if len(answers) + len(pending) + len(points) > _MOST_REGIONS:
            return None
        current = pending.pop(0)
        constants = _Constants([parameter], None, current, True)
        try:
            answer = _region_answer(problem, constants)
        except _Split as split:
            inside = [point for point in split.points if _inside(point, current)]
            if not inside:
                return None
            cuts: list[Bound] = [current[0]]
            cuts.extend(inside)
            cuts.append(current[1])
            pending[0:0] = list(zip(cuts[:-1], cuts[1:]))
            points.extend(inside)
            continue
        if answer is None:
            return None
        answers.append((current, answer))
    return answers, _increasing_points(points)


def _inside(point: Algebraic, region: Region) -> bool:
    lower, upper = region
    return (lower is None or lower < point) and (upper is None or point < upper)


def _increasing_points(points: list[Algebraic]) -> list[Algebraic]:
    result: list[Algebraic] = []
    for point in points:
        if any(point == other for other in result):
            continue
        position = sum(1 for other in result if point > other)
        result.insert(position, point)
    return result


class _RegionKey:
    """Sorting key of the regions: by their lower ends (``None`` first)."""

    def __init__(self, region: Region) -> None:
        self.lower: Final[Bound] = region[0]

    def __lt__(self, other: _RegionKey) -> bool:
        if self.lower is None:
            return other.lower is not None
        return other.lower is not None and self.lower < other.lower


def _real_cube(v: Algebraic) -> Algebraic:
    """The real cube root of the real number ``v``."""
    if v.is_zero:
        return v
    if v.sign() > 0:
        return v.nth_root(3)
    return -((-v).nth_root(3))


def _algebraic_expression(v: Algebraic) -> Optional[Expr]:
    """The real algebraic number ``v`` as an expression: a rational
    number or a quadratic irrationality; ``None`` for a higher degree."""
    if v.is_rational:
        q = v.rational_value()
        return Rational(q.numerator, q.denominator)
    if v.degree != 2:
        return None
    a, b, c = v.minpoly
    root = sqrt(Integer(b * b - 4 * a * c))
    centre = Fraction(-b, 2 * a)
    return (-b + root) / (2 * a) if v > centre else (-b - root) / (2 * a)


def _cube_root_substitution(P: Expr, x: Symbol, parameter: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(alpha, beta)`` when an irreducible cubic factor of ``P`` is ``y**3
    + q`` after the shift with ``q = k*(alpha*parameter + beta)**e*g**3``
    (``k`` rational, ``e`` not a multiple of three, ``g`` a rational
    function of the parameter): its real root is a rational function of
    the real cube root of ``alpha*parameter + beta``; ``None`` otherwise."""
    found = _factor_list(P, x)
    if found is None:
        return None
    for factor_, _ in found[1]:
        c = _coefficients(factor_, x)
        if c is None or not c or max(c) != 3:
            continue
        a = [cancel(c.get(j, _ZERO) / c[3]) for j in range(4)]
        if cancel(a[1] - a[2]**2 / 3) != 0:
            return None
        q = cancel(a[0] - a[2] * a[1] / 3 + 2 * a[2]**3 / 27)
        if not q.has(parameter) or _cube_root(q) is not None:
            continue
        factored = attempt(lambda: factor(q), _budget(), native=True)
        if factored is None:
            return None
        linear: Optional[Expr] = None
        for part in Mul.make_args(factored):
            base, exponent = (part.base, part.exp) if isinstance(part, Pow) else (part, Integer(1))
            if not base.has(parameter):
                continue
            if not isinstance(exponent, Integer):
                return None
            if exponent.p % 3 == 0:
                continue
            coefficients = _coefficients(base, parameter)
            if coefficients is None or max(coefficients) != 1 or (linear is not None and expand(linear - base) != 0):
                return None
            linear = base
        if linear is None:
            return None
        coefficients = _coefficients(linear, parameter)
        if coefficients is None:
            return None
        return coefficients[1], coefficients.get(0, _ZERO)
    return None


def _at_point(f: Expr, x: Symbol, parameter: Symbol, value: Expr) -> Optional[tuple[bool, Expr]]:
    """``(defined, F)``: whether the integrand is defined at the value of
    the parameter (``False``: no case there, as for
    :func:`~sympy_extras._special_values.with_special_values`), and its
    antiderivative there: in elliptic integrals when it still is one of
    them, by :func:`~sympy_extras.integrals.indefinite.indefinite_integral`
    otherwise (a radicand with a double root); ``None`` when none is
    found."""
    from sympy_extras._special_values import defined_problem
    g = _replaced(f, {parameter: value})
    if not defined_problem(g, [x]):
        return False, _ZERO
    found = _plain_antiderivative(g, x, None)
    if found is not None:
        return True, found
    from .indefinite import indefinite_integral
    from .integral import is_unevaluated
    computed = attempt(lambda: indefinite_integral(g, x, special_values=False), _budget(), native=True)
    if computed is None or is_unevaluated(computed):
        return None
    return True, computed


def _quarter() -> Optional[float]:
    """A quarter of the time limit, for Trager's reduction: its search
    of the logarithms on a curve of genus one can take minutes in vain
    (the answer is then the elliptic form without its elementary part
    split off)."""
    return None if settings.timeout is None else settings.timeout / 4


def _simplified(e: Expr, few: bool = False) -> Expr:
    """The rational function ``e`` of ``x`` with algebraic coefficients
    in lowest terms (within :func:`_short_budget`)."""
    found = attempt(lambda: cancel(e, extension=True), _short_budget(few), native=True)
    if found is not None:
        return found
    return _tidy(e, few)


def _short_budget(few: bool) -> Optional[float]:
    """A tenth of the time limit for the cosmetic cancellations, a
    hundredth with parameters (``few``)."""
    return None if settings.timeout is None else settings.timeout / (100 if few else 10)


def _tidy(e: Expr, few: bool = False) -> Expr:
    """The rational function ``e`` cancelled, or as it is when that takes
    longer than :func:`_short_budget`, or with parameters (``few``: the
    multivariate gcds over the Gaussian rationals took minutes for
    ``1/((x**2 + p)*sqrt(x**3 + 1))``, for a cosmetic change)."""
    if few:
        return e
    found = attempt(lambda: cancel(e), _short_budget(few), native=True)
    return e if found is None else found


def _restored_condition(cell: _Cell, x: Symbol, constants: _Constants) -> Boolean:
    """The condition of the cell on ``x``, its ends restored; an end
    ``N/D`` with ``D`` in the parameters is compared as ``D*x`` with ``N``
    (the relation turned when ``D < 0`` in the region), defined at the
    values of the parameters where ``D`` vanishes (``x < 1/k`` was ``x <
    zoo`` at ``k = 0``, a cut point of ``sqrt(1 - k**2*x**2)/sqrt(1 -
    x**2)`` whose case comes first, but whose other conditions are built
    too when the value is put in)."""
    a, b = cell.a, cell.b
    if a is None and b is None:
        return true
    if a is None:
        assert b is not None
        return _end_relation(x, b, False, constants)
    if b is None:
        return _end_relation(x, a, True, constants)
    if cell.wraps:
        return or_(_end_relation(x, a, True, constants), _end_relation(x, b, False, constants))
    return and_(_end_relation(x, a, True, constants), _end_relation(x, b, False, constants))


def _end_relation(x: Symbol, end: Expr, above: bool, constants: _Constants) -> Boolean:
    """``x > end`` (``above``) or ``x < end``, ``end`` a constant of
    ``constants``, as in :func:`_restored_condition`."""
    plain = constants.restore(end)
    if not constants.parameters:
        return gt(x, plain) if above else lt(x, plain)
    numerator, denominator = fraction(cancel(end))
    if not (denominator.free_symbols & set(constants.parameters)) and \
            not any(denominator.has(symbol) for symbol in constants.squares):
        return gt(x, plain) if above else lt(x, plain)
    try:
        sign = constants.sign(denominator)
    except (_Split, _SplitOn):
        sign = None
    if sign not in (1, -1):
        return gt(x, plain) if above else lt(x, plain)
    left = mul(constants.restore(denominator), x)
    right = constants.restore(numerator)
    return gt(left, right) if above == (sign == 1) else lt(left, right)


def _cell_sign(product: Expr, root: Expr, cell: _Cell, x: Symbol, constants: _Constants) -> Optional[int]:
    """The constant sign of ``product/root`` on the cell (both square
    roots of ``P``)."""
    # (the radicands have constant signs on the cell, for every value of
    # the parameters in their region: the sign at one point is that of
    # the whole cell)
    found = constants.sample(str(product))
    if found is None:
        return None
    values: dict[Basic, Basic] = {s: v for s, v in found.items()}
    points = _points(cell, values, constants)
    if points is None:
        return None
    at: dict[Symbol, Expr] = {x: points[1]}
    for s, v in found.items():
        at[s] = v
    z1 = reliable_complex(product, _DIGITS, at)
    z2 = reliable_complex(root, _DIGITS, at)
    if z1 is None or z2 is None or abs(z2) < 1e-20:
        return None
    ratio = z1 / z2
    if abs(ratio - 1) < 1e-15:
        return 1
    if abs(ratio + 1) < 1e-15:
        return -1
    return None


#: the functions ``T`` of :func:`elliptic_by_parts`, whose derivatives are
#: algebraic
_PARTS: Final[tuple[type[Basic], ...]] = (Asin, Acos, Atan, Acot, Asinh, Acosh, Atanh, Acoth, Log)


def _is_algebraic(e: Basic, x: Symbol) -> bool:
    """Whether ``e`` is built from ``x`` and constants by sums, products
    and rational powers."""
    if not e.has(x):
        return True
    if e == x:
        return True
    if isinstance(e, (Add, Mul)):
        return all(_is_algebraic(arg, x) for arg in e.args)
    if isinstance(e, Pow):
        return isinstance(e.exp, Rational) and _is_algebraic(e.base, x)
    return False


def elliptic_by_parts(f: ExprLike, x: Symbol, assumptions: Assumptions = None) -> Optional[Expr]:
    """The antiderivative of ``A(x)*T(u(x))`` by parts, ``T`` an inverse
    trigonometric or hyperbolic function or ``log``, when ``A`` has an
    algebraic antiderivative ``G`` and ``G*T(u)'`` an elliptic one ``H``
    (:func:`elliptic_antiderivative`): ``G*T(u) - H``. ``None`` otherwise.

    ``sqrt(x)*asin(x)`` (integration round 32, task EL) is
    ``2*x**(3/2)*asin(x)/3`` minus the integral of
    ``2*x**(3/2)/(3*sqrt(1 - x**2))``, an elliptic one: the answer is a
    ``Piecewise`` by the intervals of that integral, right on each of them
    (``(0, 1)``, and ``(-oo, -1)`` where the integrand is real too), not
    on ``(-1, 0)`` and ``(1, oo)`` where it is not real (the convention of
    :func:`elliptic_antiderivative`: right where the radicand of ``H`` is
    positive). The derivative is checked at real points.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import asin, sqrt
    >>> from sympy_extras.integrals.elliptic_indefinite import elliptic_by_parts
    >>> x = symbols('x')
    >>> elliptic_by_parts(sqrt(x)*asin(x), x)
    2*x**(3/2)*asin(x)/3 - Piecewise((-4*sqrt(-x**3 + x)/9 + 2*sqrt(2)*elliptic_f(asin(sqrt(2)*sqrt(x/(x + 1))), 1/2)/9, (x > 0) & (x < 1)), (4*sqrt(-x**3 + x)/9 - 2*sqrt(2)*elliptic_f(asin(sqrt(2)*sqrt(-1/(x - 1))), 1/2)/9, True))
    """
    from sympy_extras._numeric import reliable_complex as value_of
    from .indefinite import indefinite_integral
    from .integral import is_unevaluated
    e = to_expr(f)
    factors = Mul.make_args(e)
    candidates = [part for part in factors if isinstance(part, _PARTS) and part.has(x)]
    if len(candidates) != 1:
        return None
    T = candidates[0]
    argument = T.args[0]
    if not isinstance(argument, Expr) or not _is_algebraic(argument, x):
        return None
    A = cancel(e / T)
    if not _is_algebraic(A, x):
        return None
    G = attempt(lambda: indefinite_integral(A, x, assumptions), _budget(), native=True)
    if G is None or is_unevaluated(G) or not _is_algebraic(G, x):
        return None
    rest = G * T.diff(x)
    H = elliptic_antiderivative(rest, x, assumptions)
    if H is None:
        return None
    F = G * T - H
    # the derivative checked at real points where the integrand is real
    # (G comes from another method)
    derivative = F.diff(x)
    checked = 0
    for k in range(-40, 41, 3):
        point = Rational(k, 8) + Rational(1, 53)
        expected = value_of(e, 30, {x: point})
        if expected is None or abs(expected.imag) > 1e-20 * max(1.0, abs(expected.real)):
            continue
        got = value_of(derivative, 30, {x: point})
        if got is None or abs(got - expected) > 1e-12 * max(1.0, abs(expected)):
            return None
        checked += 1
    return F if checked else None
