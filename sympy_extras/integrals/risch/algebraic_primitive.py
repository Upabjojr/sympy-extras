r"""Primitive monomials over an algebraic function field: the integrands
which are polynomials in logarithms, arc-tangents and inverse trigonometric
or hyperbolic functions of algebraic functions of `x`, with algebraic
coefficients, on a curve of any genus.

Let `E = \mathbb{Q}(x, y_1, \ldots, y_r)` be the field of the radicals of
the integrand (an algebraic function field, the field of a plane curve of
any genus), and `\theta_1, \ldots, \theta_k` functions with derivatives
`\eta_j = D\theta_j \in E`: `\log v`, `\operatorname{atan} v`,
`\operatorname{atanh} v`, `\operatorname{asin} v`, `\operatorname{acos}
v`, `\operatorname{asinh} v`, `\operatorname{acosh} v` and their
reciprocal forms (``acot``, ``acoth``, ``asec``, ``acsc``, ``asech``,
``acsch``) of algebraic functions `v` of `x`. Each `\eta_j` is a
logarithmic derivative over `E(i)`, so `\int \eta_j` is elementary. The
integrand is `f = \sum_e a_e \theta^e`, a polynomial in the `\theta_j`
with coefficients `a_e \in E`.

**The third-kind part.** The Hermite reduction on the curve with
Trager's criterion at infinity (:func:`~sympy_extras.integrals.curves.integrate_on_curve`
with ``logarithms=False``; Horowitz–Ostrogradsky for a rational `g`)
writes `g \in E` as `g = DG + r` with `r\,dx` a differential with at most
simple poles at every place of the curve (a differential of the first or
third kind), or proves `\int g` not elementary [Trager]_. This `r` is
unique: if `r_1 - r_2 = Dw`, a pole of order `k \ge 1` of `w` would give
`dw` a pole of order `k + 1 \ge 2`, so `w` is constant and `r_1 = r_2`. The
same argument gives the lemma used throughout:

    **Lemma.** If `\omega, \omega_1, \ldots, \omega_s` have at most simple
    poles and `\omega - \sum_j c_j \omega_j = dw` with constants `c_j` and
    `w \in E`, then `\omega = \sum_j c_j \omega_j`.

(The pull-back to a covering curve keeps the poles simple, so the
differentials may be computed on the curves of different subfields of
`E`.)

**The limited integration problem** [Bronstein]_ (chapter 7): given `g \in
E` and `\eta_{j_1}, \ldots, \eta_{j_s}`, find `b \in E` and constants
`c_j` with `g = Db + \sum_j c_j \eta_j`. A solution makes `\int g`
elementary, so when Trager's criterion proves `\int g` not elementary
there is none. Otherwise, with `g = DG + r` and `\eta_j = DG_j + r_j`,
the lemma says that a solution exists exactly when `r = \sum_j c_j r_j`,
a linear system over `\mathbb{Q}` (the coordinates of the `r` in a basis
of a common function field `\mathbb{Q}(x)[y]/(F)`, their numerators over
a common denominator, coefficient by coefficient), and then `b = G -
\sum_j c_j G_j`. The `\theta_j` are algebraically independent over `E`
exactly when no nontrivial combination `\sum_j c_j \eta_j` is a
derivative in `E` (Ostrowski's theorem [Rosenlicht]_), that is, when the
`r_j` are linearly independent over `\mathbb{Q}` (the lemma again): this
is checked first, and the solutions `c_j` are then unique.

**The polynomial reduction** in a primitive monomial `\theta` (`\eta =
D\theta \in E`) over `K = E(\theta_1, \ldots, \theta_{l-1})`
[Bronstein]_ (section 5.8, the primitive case): if `\int f` is
elementary for `f = \sum_{i \le m} f_i \theta^i \in K[\theta]`, then by
Liouville's theorem `f = Dq + \sum c \, Du/u` with `q = \sum_{i \le m + 1}
b_i \theta^i \in K[\theta]`, `b_{m+1}` constant and the `u` in `K` (an
irreducible factor of `\theta` in `q` or in a `u` would leave a pole: the
primitive monomials have no special polynomials). Comparing the
coefficients of `\theta^i`, for `i = m, \ldots, 1`: `f_i - (i + 1)
\beta_{i+1} \eta = D b_i + (i + 1) k_{i+1} \eta`, with `b_{i+1} =
\beta_{i+1} + k_{i+1}` and `k_{i+1}` constant: a limited integration
problem over `K`, solved recursively in the `\theta_j` of the lower
levels (each a polynomial with coefficients in `E`, the parameters `\eta`
entering only the coefficient of `\theta_j^0`); no solution proves `\int
f` not elementary. The last coefficient, `f_0 - \beta_1 \eta`, is
integrated with logarithms (the constant `k_1` is absorbed by them since
`\eta` is a logarithmic derivative) by the same recursion, and over `E` by
:func:`~.risch.risch_integrate_separate` (Trager's algorithm on the
curve): its antiderivative, or a remainder proved not elementary, which
is then one of `f`.

**Dependent radicals and irrational constants.** The curve algorithm
needs independent radicals over `\mathbb{Q}`. The class of a radical
`B^{1/q}` is the vector `e/q` of the exponents `e` of the irreducible
factors of `B`, modulo the integers (Kummer theory over
`\overline{\mathbb{Q}}(x)`); a radical whose class is a combination
`\sum m_i e_i/q_i` of those of the others (``sqrt(x**2 - 1)`` next to the
``sqrt(x - 1)*sqrt(x + 1)`` of the derivative of ``acosh(x)``;
``cbrt(2*x**2 - 2)`` next to ``cbrt(x**2 - 1)``) is written
``sigma*R*prod(B_i**(m_i/q_i))`` with ``R`` rational and ``sigma**q`` a
rational number, so that ``sigma`` is locally constant (``1`` for ``x >
1`` and ``-1`` for ``x < -1`` in the first example, ``cbrt(2)`` in the
second). The irrational constants of the integrand (``sqrt(2)``,
``2**(1/3)``, ``I``) are symbols of the same kind, ``tau**L`` rational.
The integrand is ``sum_S s**S f_S`` with the ``f_S`` over the independent
radicals and the rationals, and ``sum_S s**S F_S`` is an antiderivative
when the ``F_S`` are (``D s == 0`` wherever the radicals are analytic). A
remainder is proved nonelementary when it has one component only
(``s**S h_S`` on each region where the symbols are constant), or when the
monomials in the symbols are linearly independent over `\mathbb{Q}` for
every value they take (the characteristic polynomial of a combination of
them in the algebra `\mathbb{Q}[s]/(s_j^{q_j} - c_j)` irreducible): the
traces from `K(s)` to `K` then isolate each component, so ``sum_S s**S
h_S`` has an elementary integral only when every ``h_S`` has one
[Bronstein]_ (Liouville's theorem). Symbols whose values are rational
multiples of roots of unity of order dividing 8 or 12 (``+-1`` for
``sqrt(x**2 - 1)/(sqrt(x - 1)*sqrt(x + 1))``, the cube roots of unity for
``cbrt((x - 1)**3)/(x - 1)``) are given each value in turn and the
integrand, split over `\mathbb{Q}(\sqrt{2}, \sqrt{3}, i)`, integrated
again; ``(1 + sigma)*h``, zero where ``sigma == -1``, is not decided.

**Dependent radicals in the derivatives** (``sqrt(1 - x**2)`` of
``asin(x)`` next to the ``sqrt(x**2 - 1)`` of ``acosh(x**2)``): the
radicals of the derivatives are sorted into classes like those of the
integrand, and a derivative `\eta_j = s^{S_j} e_j`, a monomial in the
locally constant symbols times `e_j \in E`, is that of `\theta_j` while
`\theta_j' = \theta_j/s^{S_j}` has the derivative `e_j` (the symbols are
constant wherever the radicals are analytic): the tower is built on the
`\theta_j'`, the integrand rewritten with `\theta_j = s^{S_j}\theta_j'`
and the answer written back through `\theta_j' = \theta_j\,
v^{-S_j}`, `v` the values of the symbols (``sqrt(x**2 - 1)/sqrt(1 -
x**2)``, of square ``-1``: ``acosh(x**2)`` divided by it has the
derivative of ``-asin(x**2)``). A derivative with several components in
the symbols is refused (round 32, task RTL).

**Isotypic components.** The integral bases of the field of all the
radicals take minutes from degree 8 on (``sqrt(x)*acosh(x**2)``, over
``sqrt(x)``, ``sqrt(x**2 - 1)`` and ``sqrt(x**2 + 1)``). When the radicals
`y_i = B_i^{1/q_i}` are independent and their field regular, the Galois
group `\prod \mathbb{Z}/q_i` of the field over
`\overline{\mathbb{Q}}(x)` acts on the monomials `y^K` by characters, and
the Hermite reduction commutes with it: the third-kind part of `\sum_K
c_K y^K` is the sum of those of the `c_K y^K`, each a rational multiple
of `y^K`, computed on the cyclic curve `u^L = R`, `L` the order of `K`
and `y^K` a constant multiple of `u` (``x**(3/2)/(sqrt(x**2 -
1)*sqrt(x**2 + 1))`` on a curve of degree 2 instead of 8). The last
step, the integral of an algebraic function, works the same way
(:meth:`_Tower.algebraic`): the integral of `c_K y^K` is `y^K/u` (locally
constant) times that of `c_K u`, and a component without an elementary
integral leaves the sum without one. A sum over independent irrational
constants (``sqrt(2)*f + g``) is split by them first, in both steps
(:func:`_constant_parts`). The linear
algebra over `\mathbb{Q}` uses the coordinates in the monomial basis,
all multiplied by the product of the denominators (no inverse in the
field). The fields of radicals are refused only above degree
:data:`MAX_DEGREE` (256), a guard.

So ``asin(x**2)`` integrates to ``x*asin(x**2)`` plus the integral of
``-2*x**2/sqrt(1 - x**4)``, an elliptic integral of the second kind
which Trager's criterion proves not elementary, and ``log(x)/sqrt(x**3 +
1)`` is not elementary because ``1/sqrt(x**3 + 1)`` (the coefficient of
``log(x)``) is not the derivative of a function of the curve plus a
constant times ``1/x``.

**A function in a denominator** with rational coefficients
(``sqrt(x**3 + 1)/log(x)``, ``1/(x*sqrt(x**3 + 1)*(log(x)**2 + 1))``):
the Hermite reduction in that function and the residue criterion over the
others and `E`, then the polynomial reduction above for the polynomial
part (:mod:`.primitive_fractions`, round 32, task RTL).

**Radicands which mix** ``x`` with the inverse functions of one conic
(``sqrt(x + asin(x))``) and square roots dependent on the conic's through
a locally constant sign (``sqrt(x**2 - 1)`` next to ``acosh(x)``): the
integrands which are not polynomials in the functions go to
:mod:`.mixed_primitive` (the conic's parametrisation and
:mod:`.radical_tower`).

What is not done (``None``, so that the caller raises
``NotImplementedError``): integrands with ``log(x)`` or an arc in a
denominator whose coefficients are not rational numbers (``1/(x +
log(x))`` over a curve: the gcds and the normal and special parts in
`E[\theta]`), or with two functions in denominators, exponentials or
tangents (task of :mod:`.algebraic_exponential`), symbolic parameters,
irrational
constants other than radicals of rational numbers (``pi`` as a factor of
the whole integrand only), and constants in the arguments of the
functions or inside the radicands (the curves of
:mod:`sympy_extras.integrals.curves` are over `\mathbb{Q}`), arguments
which are not algebraic functions of `x` (``log(log(x))``), algebraically
dependent functions (``asin(x**2)`` with ``acos(x**2)``, ``log(x)`` with
``log(2*x)``, ``asin(x)`` with ``acosh(x)``), radicals whose class has
an order ``d`` over the others with ``d`` and the index over ``d`` not
coprime (``(x**2)**(1/4)`` alone, ``(x**2 -
1)**(1/4)`` next to ``sqrt(x - 1)*sqrt(x + 1)``: nested radicals over the
field of the others), remainders in several components of
dependent symbols other than those of :func:`_values` (``sigma**6 ==
8``), and
the curves on which the logarithmic part of the last step is not
decided.

Behaviour decisions (also in ``docs/conventions.md``): the antiderivative
is written as a polynomial in the user's functions with the algebraic
coefficients of the curve algorithm, and a proved nonelementary part is
the remainder of the last step (``x*asin(x**2)`` and the integral of
``-2*x**2/sqrt(1 - x**4)`` for ``asin(x**2)``), or the whole integrand
when a coefficient of a positive power has no solution.

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import asin, log, sqrt
>>> from sympy_extras.integrals.risch.algebraic_primitive import integrate_primitive_over_curve
>>> x = symbols('x')
>>> integrate_primitive_over_curve(asin(x**2), x)
(x*asin(x**2), Integral(-2*x**2/sqrt(1 - x**4), x))
>>> integrate_primitive_over_curve(log(x)/sqrt(x**3 + 1), x)
(0, Integral(log(x)/sqrt(x**3 + 1), x))
>>> integrate_primitive_over_curve(3*x**2*log(x)/(2*sqrt(x**3 + 1)) + sqrt(x**3 + 1)/x, x)
(sqrt(x**3 + 1)*log(x), 0)

A radical which depends on the others through a constant, and a field of
degree 8:

>>> from sympy_extras.core import Rational
>>> from sympy_extras.functions import acosh
>>> c = Rational(1, 3)
>>> integrate_primitive_over_curve(log(x)*((x**2 - 1)**c*(2*x**2 - 2)**c + 1), x)
(x*log(x) - x, Integral(2**(1/3)*(x**2 - 1)**(2/3)*log(x), x))
>>> integrate_primitive_over_curve(acosh(x**2)/sqrt(x), x)
(2*sqrt(x)*acosh(x**2), Integral(-4*x**(3/2)/(sqrt(x**2 - 1)*sqrt(x**2 + 1)), x))

References
==========

.. [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
   Functions*, 2nd edition, Springer, 2005: section 5.8 (the polynomial
   part in a primitive monomial, by limited integration problems),
   chapter 7 (the limited integration problem), section 5.1 (Liouville's
   theorem); the field of constants is any differential field, here an
   algebraic function field. Also *Integration of elementary functions*,
   J. Symb. Comp. 9 (1990), for the mixed algebraic-transcendental case.
.. [Trager] B. M. Trager, *Integration of Algebraic Functions*, PhD
   thesis, MIT, 1984: the Hermite reduction in an integral basis normal at
   infinity and the criterion which proves an integral not elementary.
.. [Davenport] J. H. Davenport, *On the Integration of Algebraic
   Functions*, LNCS 102, Springer, 1981.
.. [Rosenlicht] M. Rosenlicht, *Integration in finite terms*, Amer. Math.
   Monthly 79 (1972): Liouville's theorem and the independence of
   primitives (Ostrowski).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Final, Optional, Sequence

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.exprtools import factor_terms
from sympy_extras.core.function import diff
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, ImaginaryUnit, Integer, Rational
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Log
from sympy_extras.functions.elementary.hyperbolic import Acosh, Acoth, Acsch, Asech, Asinh, Atanh
from sympy_extras.functions.elementary.trigonometric import Acos, Acot, Acsc, Asec, Asin, Atan
from sympy_extras.polys.densearith import dup_exquo, dup_mul
from sympy_extras.polys.domains.fractionfield import FracElement
from sympy_extras.polys.domains.rationalfield import QQ
from sympy_extras.polys.euclidtools import dup_lcm
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import cancel
from sympy_extras.polys.puiseux import Number
from sympy_extras.polys.rootoftools import polynomial_coefficients
from sympy_extras.simplify.radsimp import fraction
from .risch import NonElementaryIntegral, risch_integrate_separate, smaller_first

__all__ = ['MAX_DEGREE', 'PRIMITIVES', 'integrate_primitive_over_curve', 'limited_integrate_on_curve', 'third_kind_part']

#: the functions whose derivatives are algebraic functions of an algebraic argument
PRIMITIVES: Final[tuple[type[Basic], ...]] = (Log, Atan, Acot, Atanh, Acoth, Asin, Acos, Asec, Acsc, Asinh,
                                              Acosh, Asech, Acsch)

#: the largest degree over `\mathbb{Q}(x)` of the field of the radicals: a
#: guard only (round 29 refused fields above degree 4, whose integral bases
#: took minutes; the isotypic components work on cyclic curves of the
#: order of one monomial, and ``sqrt(x)*sqrt(x + 1)*...*sqrt(x + 5)*asinh(x)``,
#: of degree 128, takes a second)
MAX_DEGREE: Final[int] = 256

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)

#: the exponents of a monomial in the functions theta_j
_Exponents = tuple[int, ...]

#: a polynomial in the functions theta_j with coefficients in E
_Polynomial = dict[_Exponents, Expr]

#: a rational function of x over the rationals: numerator and denominator, highest degree first
_RationalPair = tuple[list[Fraction], list[Fraction]]

#: an element of a function field by its coordinates over Q(x)
_Coordinates = list[_RationalPair]


class _Refused(Exception):
    """A step the module does not decide (unsupported field, parameters,
    an undecided logarithmic part)."""


# The third-kind part and the coordinates

def _radicals(e: Expr, x: Symbol) -> list[Expr]:
    """The radicals of ``e`` (powers with a fractional exponent of a base
    depending on ``x``)."""
    found: list[Expr] = []
    for node in e.atoms(Pow):
        if (isinstance(node, Pow) and isinstance(node.exp, Rational) and not isinstance(node.exp, Integer)
                and node.base.has(x)):
            found.append(node)
    return found


def _rational_third_kind(g: Expr, x: Symbol) -> tuple[Expr, Expr]:
    """``(G, r)`` with ``g == G' + r`` for a rational function ``g`` of
    ``x``: the polynomial part and the Horowitz–Ostrogradsky reduction,
    ``r`` proper with a squarefree denominator."""
    from .rationaltools import polynomial_part, ratint_ratpart
    n, d = fraction(cancel(g))
    P, remainder = polynomial_part(n, d, x)
    if remainder == _ZERO:
        return P, _ZERO
    A, B = ratint_ratpart(remainder, d, x)
    return add(P, A), B


def third_kind_part(g: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    r"""``(G, r)`` with ``g == G' + r`` and ``r dx`` a differential with at
    most simple poles on the curve of the radicals of ``g`` (unique: see
    the module docstring), or ``None`` when Trager's criterion proves the
    integral of ``g`` not elementary. Raises ``NotImplementedError`` when
    ``g`` is not an algebraic function of ``x`` over the rationals which
    the curve algorithm handles (parameters, dependent radicals).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import sqrt
    >>> from sympy_extras.integrals.risch.algebraic_primitive import third_kind_part
    >>> x = symbols('x')
    >>> third_kind_part(1/x + 3*x**2/(2*sqrt(x**3 + 1)), x)
    (sqrt(x**3 + 1), 1/x)
    >>> third_kind_part(x**2/sqrt(1 - x**4), x) is None
    True
    """
    if g == _ZERO:
        return _ZERO, _ZERO
    if g.free_symbols - {x}:
        raise NotImplementedError("parameters in %s" % (g,))
    if not _radicals(g, x):
        if g.is_rational_function(x) is not True:
            raise NotImplementedError("%s is not an algebraic function of %s" % (g, x))
        try:
            return _rational_third_kind(g, x)
        except (BasePolynomialError, ValueError, ArithmeticError) as e:
            raise NotImplementedError("the rational reduction of %s failed: %s" % (g, e)) from None
    parts = _constant_parts(g, x)
    if parts is not None:
        # g == sum_m c**m*g_m: the parts are those of the g_m (the
        # decomposition is unique and linear over the constants), and one
        # g_m without an elementary integral leaves g without one (the
        # monomials c**m are independent: see _independent)
        G = _ZERO
        r = _ZERO
        for value, part in parts:
            found = third_kind_part(part, x)
            if found is None:
                return None
            G, r = add(G, mul(value, found[0])), add(r, mul(value, found[1]))
        return G, r
    try:
        components = _isotypic_components(g, x)
    except (_Refused, ValueError, BasePolynomialError, ArithmeticError, ZeroDivisionError):
        components = None
    if components is not None:
        expected, found = _third_kind_by_components(components, x)
        if expected:
            return found
    return _whole_third_kind_part(g, x)


def _constant_parts(g: Expr, x: Symbol) -> Optional[list[tuple[Expr, Expr]]]:
    """``g`` as ``sum_m c**m*g_m``, the ``c**m`` monomials in its irrational
    constants (``sqrt(2)``, ``2**(1/3)``, ``I``) linearly independent over
    the rationals for all their values (:func:`_independent`) and the
    ``g_m`` free of constants with independent radicals of a field regular
    over the rationals (:func:`_degree`), as the pairs ``(c**m, g_m)``;
    ``None`` when ``g`` is not of this kind or has no such constant."""
    if not _irrational_constants(g):
        return None
    rule: dict[Basic, Basic] = {}
    classes: list[_RadicalClass] = []
    _constant_classes(g, rule, classes)
    if not classes or not _independent(classes):
        return None
    symbols: list[Symbol] = [c.symbol for c in classes]
    polynomial = _polynomial_in(as_expr(g._xreplace_evaluated(rule)), symbols, x)
    if polynomial is None:
        return None
    found: list[tuple[Expr, Expr]] = []
    for powers, part in _components(polynomial, 0, classes).items():
        coefficient = part.get((), _ZERO)
        if _irrational_constants(coefficient):
            return None
        value = mul(*[pow(c.value, Integer(k)) for c, k in zip(classes, powers)])
        found.append((value, coefficient))
    if _degree([part for _, part in found], x) is None:
        return None
    return found


#: a component ``c*monomial`` of an algebraic function, ``c`` rational, with
#: ``monomial`` a locally constant multiple of ``cyclic == base**(1/L)``
_Component = tuple[Expr, Expr, Expr, tuple[Expr, int]]


def _third_kind_by_components(components: Sequence[_Component],
                              x: Symbol) -> tuple[bool, Optional[tuple[Expr, Expr]]]:
    """``(True, part)``, ``part`` the :func:`third_kind_part` of the sum of
    the components, each on the cyclic curve ``u**L == base`` of its
    monomial; ``(False, None)`` when a part is not of the expected form
    (the caller works on the whole curve)."""
    G = _ZERO
    r = _ZERO
    for c, monomial, cyclic, back in components:
        if monomial == _ONE:
            part = third_kind_part(c, x)
        else:
            part = _whole_third_kind_part(mul(c, cyclic), x)
        if part is None:
            # an isotypic component without an elementary integral: the
            # sum has none either (the component is a combination of the
            # conjugates of the sum)
            return True, None
        if monomial == _ONE:
            G, r = add(G, part[0]), add(r, part[1])
            continue
        # the parts of c*cyclic are rational multiples of cyclic (they are
        # in the same isotypic component): those of c*monomial are the
        # same multiples of monomial
        a = _cyclic_multiple(part[0], back, x)
        b = _cyclic_multiple(part[1], back, x)
        if a is None or b is None:
            return False, None
        G = add(G, mul(a, monomial))
        r = add(r, mul(b, monomial))
    return True, (G, r)


def _whole_third_kind_part(g: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """:func:`third_kind_part` on the curve of all the radicals of ``g``."""
    from ..curves import integrate_on_curve
    try:
        result = integrate_on_curve(g, x, logarithms=False)
        if result.nonelementary is True:
            # a pole at infinity after the Hermite reduction in a basis
            # normal there: not elementary [Trager]
            return None
        return result.elementary_part(), result.remainder_expr()
    except (ValueError, BasePolynomialError, ArithmeticError) as e:
        raise NotImplementedError("the curve of %s is not handled: %s" % (g, e)) from None


def _integer_primitive(p: list[Fraction]) -> tuple[Fraction, list[Fraction]]:
    """``(c, q)`` with ``p == c*q``, ``q`` with coprime integer
    coefficients and a positive leading one."""
    from math import gcd, lcm
    denominator = lcm(*[c.denominator for c in p])
    integers = [int(c * denominator) for c in p]
    content = gcd(*integers)
    if integers[0] < 0:
        content = -content
    return Fraction(content, denominator), [Fraction(i // content) for i in integers]


def _isotypic_components(g: Expr, x: Symbol) -> Optional[list[_Component]]:
    r"""``g`` as ``sum_K c_K*y**K`` over its radicals ``y_i == B_i**(1/q_i)``
    (two radicands at least, independent, the field regular: the monomials
    are the isotypic components of the action of the Galois group
    ``(Z/q_1) x ... x (Z/q_m)`` of the field over
    `\overline{\mathbb{Q}}(x)`), each monomial with its cyclic radical
    ``u == R**(1/L)``, ``L`` the order of ``K``, ``R`` with integer
    coefficients and ``y**K == s*|C|**(1/L)*u``, ``s`` locally constant
    (``s**L == 1``) and ``C`` the rational content of ``prod(B_i**(K_i*L/q_i))``:
    the Hermite reduction commutes with the Galois group, so it works on
    each component on the curve ``u**L == R``, of degree ``L`` instead of
    ``prod(q_i)``. ``None`` when ``g`` is not of this kind or a denominator
    is singular."""
    from math import gcd, lcm
    bases: list[Expr] = []
    indices: dict[Expr, int] = {}
    for radical in smaller_first(_radicals(g, x)):
        if not isinstance(radical, Pow) or not isinstance(radical.exp, Rational):
            return None
        base = radical.base
        if _radicals(base, x) or base.is_rational_function(x) is not True or _irrational_constants(base):
            return None
        if base not in indices:
            bases.append(base)
            indices[base] = 1
        indices[base] = lcm(indices[base], radical.exp.q)
    if len(bases) < 2:
        return None
    product = 1
    for q in indices.values():
        product *= q
    if _degree([g], x) != product:
        return None
    algebra = _RadicalAlgebra(bases, [indices[b] for b in bases], x)
    rewritten = g
    for base, y in zip(bases, algebra.symbols):
        rewritten = _rewrite_radical(rewritten, base, y, indices[base])
    if rewritten.is_rational_function(x, *algebra.symbols) is not True:
        return None
    n, d = fraction(cancel(rewritten))
    inverse = algebra.inverse(algebra.from_polynomial(d))
    if inverse is None:
        return None
    element = algebra.multiply(algebra.from_polynomial(n), inverse)
    K = algebra.K
    components: list[_Component] = []
    for monomial, c in sorted(element.items()):
        coefficient = K.to_expr(c)
        if not any(monomial):
            components.append((coefficient, _ONE, _ONE, (_ONE, 1)))
            continue
        L = 1
        for k, q in zip(monomial, algebra.indices):
            L = lcm(L, q // gcd(k, q))
        R = K.one
        for i, (k, q) in enumerate(zip(monomial, algebra.indices)):
            R = K.mul(R, algebra.power(i, k * L // q))
        c_numerator, numerator = _integer_primitive(R.numer)
        c_denominator, denominator = _integer_primitive(R.denom)
        sign = Integer(1) if c_numerator / c_denominator > 0 else Integer(-1)
        base = mul(sign, K.ring.to_expr(numerator), pow(K.ring.to_expr(denominator), Integer(-1)))
        cyclic = pow(base, Rational(1, L))
        if not isinstance(cyclic, Pow) or cyclic.base != base:
            return None
        monomial_expr = mul(*[pow(b, Rational(k, q)) for b, k, q in zip(bases, monomial, algebra.indices) if k])
        components.append((coefficient, monomial_expr, cyclic, (base, L)))
    return components


def _cyclic_multiple(e: Expr, back: tuple[Expr, int], x: Symbol) -> Optional[Expr]:
    """The rational function ``a`` with ``e == a*base**(1/L)``, or ``None``."""
    if e == _ZERO:
        return _ZERO
    base, L = back
    try:
        algebra = _RadicalAlgebra([base], [L], x)
        u = algebra.symbols[0]
        rewritten = _rewrite_radical(e, base, u, L)
        if rewritten.is_rational_function(x, u) is not True:
            return None
        n, d = fraction(cancel(rewritten))
        inverse = algebra.inverse(algebra.from_polynomial(d))
        if inverse is None:
            return None
        element = algebra.multiply(algebra.from_polynomial(n), inverse)
    except (_Refused, ValueError, BasePolynomialError, ArithmeticError, ZeroDivisionError):
        return None
    if set(element) - {(1,)}:
        return None
    return algebra.K.to_expr(element[(1,)]) if element else _ZERO


def _back_to_monomial(e: Expr, monomial: Expr, cyclic: Expr, back: tuple[Expr, int], x: Symbol) -> Expr:
    """``e``, a function on the cyclic curve of an isotypic component, times
    the locally constant ``monomial/cyclic``: ``a*monomial`` when ``e ==
    a*cyclic``, ``a`` rational."""
    multiple = _cyclic_multiple(e, back, x)
    if multiple is not None:
        return mul(multiple, monomial)
    return mul(monomial, pow(cyclic, Integer(-1)), e)


def _rewrite_radical(e: Expr, base: Expr, symbol: Symbol, q: int) -> Expr:
    """``e`` with the powers ``base**(p/s)`` as ``symbol**(p*q/s)``: only
    those with a fractional exponent (an integer power of the radicand is
    a rational function, and the ``x**2`` of ``sqrt(x**2 - 1)`` is not to
    become ``symbol**4`` when ``base`` is ``x``)."""
    rule: dict[Basic, Basic] = {}
    for node in e.atoms(Pow):
        if (isinstance(node, Pow) and node.base == base and isinstance(node.exp, Rational)
                and not isinstance(node.exp, Integer)):
            exponent = node.exp.p * q
            if exponent % node.exp.q:
                raise _Refused("the radical %s is not a power of %s**(1/%d)" % (node, base, q))
            rule[node] = pow(symbol, Integer(exponent // node.exp.q))
    if not rule:
        return e
    return as_expr(e._xreplace_evaluated(rule))


def _fraction_pair(c: FracElement[Number]) -> _RationalPair:
    return ([n[0] if n else Fraction(0) for n in c.numer], [n[0] if n else Fraction(0) for n in c.denom])


def _rational_coordinates(e: Expr, x: Symbol) -> _RationalPair:
    n, d = fraction(cancel(e))
    pair: list[list[Fraction]] = []
    for p in (n, d):
        coefficients: list[Fraction] = []
        for c in polynomial_coefficients(p, x):
            if not isinstance(c, Rational):
                raise _Refused("the coefficient %s is not rational" % (c,))
            coefficients.append(Fraction(c.p, c.q))
        while coefficients and not coefficients[0]:
            coefficients.pop(0)
        pair.append(coefficients)
    return pair[0], pair[1]


def _coordinates(exprs: Sequence[Expr], x: Symbol) -> list[_Coordinates]:
    """The coordinates over `\\mathbb{Q}(x)` of the algebraic functions
    ``exprs``, all multiplied by one nonzero element of their field (which
    keeps the linear relations over the rationals between them): in the
    basis of the monomials in the radicals when these are independent and
    their field is regular (:class:`_RadicalAlgebra`), else in the powers
    of a primitive element of the field of all the radicals
    (:class:`~sympy_extras.integrals.curves.AlgebraicIntegrand`)."""
    radicals: list[Expr] = []
    for e in exprs:
        for r in _radicals(e, x):
            if r not in radicals:
                radicals.append(r)
    if not radicals:
        return [[_rational_coordinates(e, x)] for e in exprs]
    fast = _monomial_coordinates(exprs, radicals, x)
    if fast is not None:
        return fast
    from ..curves import AlgebraicIntegrand
    try:
        field = AlgebraicIntegrand(add(*smaller_first(radicals)), x)
    except (ValueError, BasePolynomialError, ArithmeticError) as error:
        raise _Refused("no common field for %s: %s" % (radicals, error)) from None
    symbols = [g.symbol for g in field.generators]
    result: list[_Coordinates] = []
    for e in exprs:
        rewritten = e
        for g in field.generators:
            rewritten = _rewrite_radical(rewritten, g.base, g.symbol, g.q)
        if rewritten.is_rational_function(x, *symbols) is not True:
            raise _Refused("%s is not in the field of %s" % (e, radicals))
        try:
            element = field.to_field(rewritten)
        except (ValueError, BasePolynomialError, ArithmeticError) as error:
            raise _Refused("%s is not in the field of %s: %s" % (e, radicals, error)) from None
        result.append([_fraction_pair(c) for c in element.coefficients])
    return result


#: an element of :class:`_RadicalAlgebra`: its coordinates by monomial
_AlgebraElement = dict[tuple[int, ...], FracElement[Fraction]]


class _RadicalAlgebra:
    """The algebra `\\mathbb{Q}(x)[y_1, \\ldots, y_m]/(y_i^{q_i} - B_i)`,
    the `B_i` rational functions of `x`, with the basis of the monomials
    `\\prod y_i^{k_i}`, `k_i < q_i`: the field of the radicals `B_i^{1/q_i}`
    when its degree over `\\mathbb{Q}(x)` is the product of the `q_i`
    (:func:`_degree`). No inverse is needed for the linear relations: the
    elements are multiplied by the product of the denominators."""

    def __init__(self, bases: Sequence[Expr], indices: Sequence[int], x: Symbol) -> None:
        from sympy_extras.polys.domains.fractionfield import FractionField
        from sympy_extras.polys.domains.polynomialring import PolynomialRing
        self.K: Final[FractionField[Fraction]] = FractionField(PolynomialRing(QQ, x.name))
        self.indices: Final[list[int]] = list(indices)
        self.bases: Final[list[FracElement[Fraction]]] = [self.K.from_expr(b) for b in bases]
        self.symbols: Final[list[Dummy]] = [Dummy('_radical_%d_%s' % (i, x.name)) for i in range(len(bases))]
        self.names: Final[list[str]] = [y.name for y in self.symbols]
        monomials: list[tuple[int, ...]] = [()]
        for q in indices:
            monomials = [m + (k,) for m in monomials for k in range(q)]
        self.monomials: Final[list[tuple[int, ...]]] = monomials

    def power(self, i: int, k: int) -> FracElement[Fraction]:
        K = self.K
        result = K.one
        for _ in range(k):
            result = K.mul(result, self.bases[i])
        return result

    def _term(self, monomial: Sequence[int], c: FracElement[Fraction], result: _AlgebraElement) -> None:
        """Adds ``c*prod(y_i**e_i)`` with ``y_i**q_i == B_i``."""
        K = self.K
        reduced: list[int] = []
        for i, (e, q) in enumerate(zip(monomial, self.indices)):
            if e >= q:
                c = K.mul(c, self.power(i, e // q))
            reduced.append(e % q)
        key = tuple(reduced)
        total = K.add(result.get(key, K.zero), c)
        if K.is_zero(total):
            result.pop(key, None)
        else:
            result[key] = total

    def from_polynomial(self, p: Expr) -> _AlgebraElement:
        """A polynomial in the symbols with coefficients rational in `x`."""
        from sympy_extras.polys.polyutils import dict_from_expr
        result: _AlgebraElement = {}
        for monomial, c in dict_from_expr(p, self.names, self.K).items():
            self._term(monomial, c, result)
        return result

    def multiply(self, a: _AlgebraElement, b: _AlgebraElement) -> _AlgebraElement:
        K = self.K
        result: _AlgebraElement = {}
        for m1, c1 in a.items():
            for m2, c2 in b.items():
                self._term([u + v for u, v in zip(m1, m2)], K.mul(c1, c2), result)
        return result

    def monomial_inverse(self, a: _AlgebraElement) -> Optional[_AlgebraElement]:
        """The inverse of ``c*prod(y_i**k_i)``: ``prod(y_i**(q_i - k_i))``
        over ``c*prod(B_i)`` (the ``i`` with ``k_i > 0``); ``None`` for a
        sum of monomials."""
        if len(a) != 1:
            return None
        ((monomial, c),) = a.items()
        K = self.K
        scale = c
        inverse: list[int] = []
        for i, (k, q) in enumerate(zip(monomial, self.indices)):
            if k:
                scale = K.mul(scale, self.bases[i])
                inverse.append(q - k)
            else:
                inverse.append(0)
        return {tuple(inverse): K.invert(scale)}

    def inverse(self, a: _AlgebraElement) -> Optional[_AlgebraElement]:
        """The inverse of ``a``: at once for a monomial, else by the linear
        system of the multiplication by ``a`` in the monomial basis
        (Gauss-Jordan over `\\mathbb{Q}(x)`); ``None`` when it is singular
        (the algebra is not a field, or ``a`` is zero)."""
        found = self.monomial_inverse(a)
        if found is not None or not a:
            return found
        K = self.K
        n = len(self.monomials)
        index = {m: i for i, m in enumerate(self.monomials)}
        # column j: a times the j-th monomial; the right-hand side: 1
        rows: list[list[FracElement[Fraction]]] = [[K.zero] * (n + 1) for _ in range(n)]
        for j, m in enumerate(self.monomials):
            for monomial, c in self.multiply(a, {m: K.one}).items():
                rows[index[monomial]][j] = c
        rows[index[tuple(0 for _ in self.indices)]][n] = K.one
        for column in range(n):
            pivot = next((i for i in range(column, n) if not K.is_zero(rows[i][column])), None)
            if pivot is None:
                return None
            rows[column], rows[pivot] = rows[pivot], rows[column]
            scale = K.invert(rows[column][column])
            rows[column] = [K.mul(scale, c) for c in rows[column]]
            for i in range(n):
                if i != column and not K.is_zero(rows[i][column]):
                    factor = rows[i][column]
                    rows[i] = [K.sub(c, K.mul(factor, d)) for c, d in zip(rows[i], rows[column])]
        return {m: rows[i][n] for i, m in enumerate(self.monomials) if not K.is_zero(rows[i][n])}

    def coordinates(self, a: _AlgebraElement) -> _Coordinates:
        zero: _RationalPair = ([], [Fraction(1)])
        return [(list(a[m].numer), list(a[m].denom)) if m in a else zero for m in self.monomials]


def _monomial_coordinates(exprs: Sequence[Expr], radicals: Sequence[Expr], x: Symbol) -> Optional[list[_Coordinates]]:
    """:func:`_coordinates` in :class:`_RadicalAlgebra`, ``None`` when the
    radicals are not independent radicals of rational functions over the
    rationals (nested, dependent). Radicals of rational numbers and ``I``
    (the curve algorithm writes ``(2*x**2 - 2)**(1/3)`` as ``2**(1/3)*(x**2
    - 1)**(1/3)``) are generators too, when the algebra of the constants is
    a field (:func:`_independent`): with the field of the radicals regular,
    the whole algebra is then a field."""
    from math import lcm
    bases: list[Expr] = []
    indices: dict[Expr, int] = {}
    for radical in smaller_first(radicals):
        if not isinstance(radical, Pow) or not isinstance(radical.exp, Rational):
            return None
        base = radical.base
        if _radicals(base, x) or base.is_rational_function(x) is not True or _irrational_constants(base):
            return None
        if base not in indices:
            bases.append(base)
            indices[base] = 1
        indices[base] = lcm(indices[base], radical.exp.q)
    product = 1
    for q in indices.values():
        product *= q
    if _degree(list(exprs), x) != product:
        return None
    # the constants: their bases (-1 for I) and indices
    constants: dict[Expr, int] = {}
    unit = False
    for e in exprs:
        for node in _irrational_constants(e):
            if isinstance(node, Pow) and isinstance(node.exp, Rational):
                constants[node.base] = lcm(constants.get(node.base, 1), node.exp.q)
            else:
                unit = True
    constant_bases = smaller_first(constants)
    if unit:
        constant_bases.append(Integer(-1))
        constants[Integer(-1)] = lcm(constants.get(Integer(-1), 1), 2)
    for c in constant_bases:
        if not isinstance(c, Rational):
            return None
    if constant_bases and not _independent([_RadicalClass(Dummy('tau'), c, constants[c], Fraction(c.p, c.q))
                                            for c in constant_bases if isinstance(c, Rational)]):
        return None
    try:
        algebra = _RadicalAlgebra(bases + constant_bases, [indices[b] for b in bases] +
                                  [constants[c] for c in constant_bases], x)
        numerators: list[_AlgebraElement] = []
        denominators: list[_AlgebraElement] = []
        for e in exprs:
            rewritten = e
            for base, y in zip(bases + constant_bases, algebra.symbols):
                rewritten = _rewrite_radical(rewritten, base, y, indices[base] if base in indices else constants[base])
            if unit:
                # I == (-1)**(1/2)
                tau = algebra.symbols[-1]
                rewritten = as_expr(rewritten._xreplace_evaluated({I: pow(tau, Integer(constants[Integer(-1)] // 2))}))
            if rewritten.is_rational_function(x, *algebra.symbols) is not True:
                return None
            n, d = fraction(cancel(rewritten))
            numerator = algebra.from_polynomial(n)
            denominator = algebra.from_polynomial(d)
            if not denominator:
                return None
            numerators.append(numerator)
            denominators.append(denominator)
        # the monomial denominators inverted, the others multiplied through
        # (their product is nonzero: the algebra is a field)
        inverses = [algebra.monomial_inverse(d) for d in denominators]
        result: list[_Coordinates] = []
        for k, numerator in enumerate(numerators):
            element = numerator
            inverse = inverses[k]
            if inverse is not None:
                element = algebra.multiply(element, inverse)
            for l, (other, i) in enumerate(zip(denominators, inverses)):
                if i is None and l != k:
                    element = algebra.multiply(element, other)
            result.append(algebra.coordinates(element))
        return result
    except (ValueError, BasePolynomialError, ArithmeticError, ZeroDivisionError):
        return None


def _coefficient(p: list[Fraction], k: int) -> Fraction:
    """The coefficient of `x^k` of a dense polynomial."""
    return p[len(p) - 1 - k] if k < len(p) else Fraction(0)


def _equations(target: _Coordinates, vectors: list[_Coordinates]) -> tuple[list[list[Fraction]], list[Fraction]]:
    """The linear equations over the rationals of ``target == sum_j c_j
    vectors[j]``: each coordinate over the least common multiple of the
    denominators, coefficient by coefficient."""
    rows: list[list[Fraction]] = []
    rhs: list[Fraction] = []
    for t in range(len(target)):
        pairs = [v[t] for v in vectors] + [target[t]]
        common: list[Fraction] = [Fraction(1)]
        for numerator, denominator in pairs:
            if numerator:
                common = dup_lcm(common, denominator, QQ)
        polynomials: list[list[Fraction]] = []
        for numerator, denominator in pairs:
            polynomials.append(dup_mul(numerator, dup_exquo(common, denominator, QQ), QQ) if numerator else [])
        size = max(len(p) for p in polynomials)
        for k in range(size):
            rows.append([_coefficient(p, k) for p in polynomials[:-1]])
            rhs.append(_coefficient(polynomials[-1], k))
    return rows, rhs


def _solve(rows: list[list[Fraction]], rhs: list[Fraction], n: int) -> tuple[Optional[list[Fraction]], int]:
    """A solution of the linear system over the rationals (the free
    unknowns zero), ``None`` when it is inconsistent, and the rank."""
    matrix = [list(row) + [b] for row, b in zip(rows, rhs)]
    pivots: list[int] = []
    r = 0
    for column in range(n):
        pivot = next((i for i in range(r, len(matrix)) if matrix[i][column]), None)
        if pivot is None:
            continue
        matrix[r], matrix[pivot] = matrix[pivot], matrix[r]
        inverse = 1 / matrix[r][column]
        matrix[r] = [a * inverse for a in matrix[r]]
        for i in range(len(matrix)):
            if i != r and matrix[i][column]:
                factor = matrix[i][column]
                matrix[i] = [a - factor * b for a, b in zip(matrix[i], matrix[r])]
        pivots.append(column)
        r += 1
    if any(row[n] for row in matrix[r:]):
        return None, r
    solution = [Fraction(0)] * n
    for i, column in enumerate(pivots):
        solution[column] = matrix[i][n]
    return solution, r


def _number(q: Fraction) -> Expr:
    return Rational(q.numerator, q.denominator)


def limited_integrate_on_curve(g: Expr, etas: Sequence[Expr], x: Symbol) -> Optional[tuple[Expr, list[Expr]]]:
    r"""``(b, [c_1, ..., c_s])`` with ``g == b' + sum_j c_j*etas[j]``, ``b``
    an algebraic function and the ``c_j`` rational numbers, or ``None``
    when there is none (proved: see the module docstring). The integrals
    of the ``etas`` must be elementary, and the solution is unique (up to
    a constant in ``b``) when the ``etas`` are independent modulo the
    derivatives; ``NotImplementedError`` when undecided.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import sqrt
    >>> from sympy_extras.integrals.risch.algebraic_primitive import limited_integrate_on_curve
    >>> x = symbols('x')
    >>> limited_integrate_on_curve(2/x + 3*x**2/(2*sqrt(x**3 + 1)), [1/x], x)
    (sqrt(x**3 + 1), [2])
    >>> limited_integrate_on_curve(1/sqrt(x**3 + 1), [1/x], x) is None
    True
    """
    try:
        return _limited(g, [third_kind_part(eta, x) for eta in etas], x, {})
    except _Refused as e:
        raise NotImplementedError(str(e)) from None


def _limited(g: Expr, parts: Sequence[Optional[tuple[Expr, Expr]]], x: Symbol,
             cache: dict[Expr, Optional[tuple[Expr, Expr]]]) -> Optional[tuple[Expr, list[Expr]]]:
    """The limited integration problem with the third-kind parts of the
    parameters given (those of ``g`` kept in ``cache``: the recursion asks
    for some twice, and the integral bases are the expensive part)."""
    if g in cache:
        own = cache[g]
    else:
        own = third_kind_part(g, x)
        cache[g] = own
    if own is None:
        # the integral of g is not elementary, and a solution would make it so
        return None
    G, r = own
    if r == _ZERO:
        return G, [_ZERO] * len(parts)
    if not parts:
        # r is not the derivative of a function (lemma)
        return None
    known: list[tuple[Expr, Expr]] = []
    for part in parts:
        if part is None:
            raise _Refused("a parameter without an elementary integral")
        known.append(part)
    coordinates = _coordinates([r] + [part[1] for part in known], x)
    rows, rhs = _equations(coordinates[0], coordinates[1:])
    solution, _ = _solve(rows, rhs, len(known))
    if solution is None:
        # r is not a combination of the r_j over the constants (lemma)
        return None
    constants = [_number(c) for c in solution]
    b = add(G, *[mul(Integer(-1), c, part[0]) for c, part in zip(constants, known) if c != _ZERO])
    return b, constants


# The polynomials in the functions

def _add(p: _Polynomial, q: _Polynomial) -> _Polynomial:
    result = dict(p)
    for e, c in q.items():
        s = add(result.get(e, _ZERO), c)
        if s == _ZERO:
            result.pop(e, None)
        else:
            result[e] = s
    return result


def _scaled(p: _Polynomial, c: Expr) -> _Polynomial:
    if c == _ZERO:
        return {}
    return {e: mul(c, a) for e, a in p.items()}


def _product(p: _Polynomial, q: _Polynomial) -> _Polynomial:
    result: _Polynomial = {}
    for e1, c1 in p.items():
        for e2, c2 in q.items():
            result = _add(result, {tuple(a + b for a, b in zip(e1, e2)): mul(c1, c2)})
    return result


def _shifted(p: _Polynomial, j: int, k: int) -> _Polynomial:
    """``p`` times ``theta_j**k``."""
    return {tuple(a + k if i == j else a for i, a in enumerate(e)): c for e, c in p.items()}


def _split(p: _Polynomial, j: int) -> dict[int, _Polynomial]:
    """The coefficients of the powers of ``theta_j``."""
    parts: dict[int, _Polynomial] = {}
    for e, c in p.items():
        parts.setdefault(e[j], {})[tuple(0 if i == j else a for i, a in enumerate(e))] = c
    return parts


def _polynomial_in(e: Expr, symbols: Sequence[Symbol], x: Symbol) -> Optional[_Polynomial]:
    """``e`` as a polynomial in the ``symbols`` with coefficients
    algebraic functions of ``x``, ``None`` when it is not one."""
    zero: _Exponents = (0,) * len(symbols)
    if not e.has(*symbols):
        if e.is_algebraic_expr(x) is not True:
            return None
        return {zero: e} if e != _ZERO else {}
    for i, s in enumerate(symbols):
        if e == s:
            return {tuple(1 if j == i else 0 for j in range(len(symbols))): Integer(1)}
    if isinstance(e, Add):
        total: _Polynomial = {}
        for a in e.args:
            part = _polynomial_in(as_expr(a), symbols, x)
            if part is None:
                return None
            total = _add(total, part)
        return total
    if isinstance(e, Mul):
        product: _Polynomial = {zero: Integer(1)}
        for a in e.args:
            part = _polynomial_in(as_expr(a), symbols, x)
            if part is None:
                return None
            product = _product(product, part)
        return product
    if isinstance(e, Pow) and isinstance(e.exp, Integer) and e.exp.p > 0:
        base = _polynomial_in(e.base, symbols, x)
        if base is None:
            return None
        power: _Polynomial = {zero: Integer(1)}
        for _ in range(e.exp.p):
            power = _product(power, base)
        return power
    return None


#: a polynomial over the rationals in one function, highest degree first
_Dense = list[Fraction]

#: a fraction with a denominator in one function: the numerator, the
#: denominator and the index of its function (``None`` for a denominator 1)
_Fraction = tuple[_Polynomial, _Dense, Optional[int]]


def _fraction_in(e: Expr, symbols: Sequence[Symbol], count: int, x: Symbol
                 ) -> Optional[tuple[int, _Polynomial, _Dense]]:
    """``(k, N, V)`` with ``e == N/V(theta_k)``, ``N`` a polynomial in the
    ``symbols`` (the first ``count`` the functions, the others the
    symbols of the classes) with algebraic coefficients and ``V`` a
    polynomial with rational coefficients in the function ``k``; ``None``
    when ``e`` is not of this form (two functions in denominators,
    coefficients which are not rational numbers)."""
    found = _as_fraction(e, symbols, count, x)
    if found is None or found[2] is None:
        return None
    return found[2], found[0], found[1]


def _merged(a: Optional[int], b: Optional[int]) -> tuple[bool, Optional[int]]:
    if a is None or b is None or a == b:
        return True, a if a is not None else b
    return False, None


def _dense_theta(q: _Dense, k: int, n: int) -> _Polynomial:
    degree = len(q) - 1
    return {tuple(degree - i if j == k else 0 for j in range(n)): _number(c) for i, c in enumerate(q) if c}


def _as_fraction(e: Expr, symbols: Sequence[Symbol], count: int, x: Symbol) -> Optional[_Fraction]:
    from sympy_extras.polys.densearith import dup_quo
    n = len(symbols)
    one: _Dense = [Fraction(1)]
    if not e.has(*symbols) or e in symbols:
        polynomial = _polynomial_in(e, symbols, x)
        return None if polynomial is None else (polynomial, one, None)
    if isinstance(e, Add):
        parts: list[_Fraction] = []
        k: Optional[int] = None
        for a in e.args:
            part = _as_fraction(as_expr(a), symbols, count, x)
            if part is None:
                return None
            ok, k = _merged(k, part[2])
            if not ok:
                return None
            parts.append(part)
        common: _Dense = one
        for _, d, _ in parts:
            common = dup_lcm(common, d, QQ)
        total: _Polynomial = {}
        for top, d, _ in parts:
            factor = dup_quo(common, d, QQ)
            total = _add(total, top if k is None else _product(top, _dense_theta(factor, k, n)))
        return total, common, k
    if isinstance(e, Mul):
        numerator: _Polynomial = {(0,) * n: Integer(1)}
        denominator: _Dense = one
        k = None
        for a in e.args:
            part = _as_fraction(as_expr(a), symbols, count, x)
            if part is None:
                return None
            ok, k = _merged(k, part[2])
            if not ok:
                return None
            numerator = _product(numerator, part[0])
            denominator = dup_mul(denominator, part[1], QQ)
        return numerator, denominator, k
    if isinstance(e, Pow) and isinstance(e.exp, Integer) and e.exp.p != 0:
        base = _as_fraction(e.base, symbols, count, x)
        if base is None:
            return None
        numerator, denominator, k = base
        if e.exp.p < 0:
            # the base N/d with N == c*P(theta_j), c in E and P over the
            # rationals: its inverse is (d/c)/P
            inverted = _rational_in_one(numerator, count, x)
            if inverted is None:
                return None
            j, c, P = inverted
            numerator = _scaled(_dense_theta(denominator, k, n) if k is not None else {(0,) * n: Integer(1)},
                                pow(c, Integer(-1)))
            denominator, k = P, j
        power_n: _Polynomial = {(0,) * n: Integer(1)}
        power_d: _Dense = one
        for _ in range(abs(e.exp.p)):
            power_n = _product(power_n, numerator)
            power_d = dup_mul(power_d, denominator, QQ)
        return power_n, power_d, k
    return None


def _rational_in_one(p: _Polynomial, count: int, x: Symbol) -> Optional[tuple[int, Expr, _Dense]]:
    """``(j, c, P)`` with ``p == c*P(theta_j)``, ``c`` free of the symbols
    and ``P`` of a positive degree with rational coefficients, or ``None``."""
    used = {i for e in p for i, a in enumerate(e) if a}
    if len(used) != 1:
        return None
    (j,) = used
    if j >= count:
        return None
    degree = max(e[j] for e in p)
    c = p[tuple(degree if i == j else 0 for i in range(len(next(iter(p)))))]
    P: _Dense = [Fraction(0)] * (degree + 1)
    for e, a in p.items():
        ratio = cancel(mul(a, pow(c, Integer(-1))))
        if not isinstance(ratio, Rational):
            return None
        P[degree - e[j]] = Fraction(ratio.p, ratio.q)
    return j, c, P


class _Tower:
    """The functions `\\theta_j` (as the placeholders ``symbols``), their
    derivatives and the third-kind parts of the derivatives."""

    def __init__(self, x: Symbol, nodes: list[Expr], symbols: list[Dummy], etas: list[Expr],
                 parts: list[tuple[Expr, Expr]], handle_first: str, conds: str) -> None:
        self.x: Final[Symbol] = x
        self.nodes: Final[list[Expr]] = nodes
        self.symbols: Final[list[Dummy]] = symbols
        self.etas: Final[list[Expr]] = etas
        self.parts: Final[list[tuple[Expr, Expr]]] = parts
        self.zero: Final[_Exponents] = (0,) * len(nodes)
        self.cache: Final[dict[Expr, Optional[tuple[Expr, Expr]]]] = {}
        self.handle_first: Final[str] = handle_first
        self.conds: Final[str] = conds

    def expr(self, p: _Polynomial) -> Expr:
        """The polynomial with the user's functions."""
        terms: list[Expr] = []
        for e, c in sorted(p.items(), reverse=True):
            terms.append(mul(c, *[pow(node, Integer(k)) for node, k in zip(self.nodes, e) if k]))
        return add(*terms)

    def solve(self, level: int, g: _Polynomial, parameters: list[int]) -> Optional[tuple[_Polynomial, list[Expr]]]:
        """``(b, c)`` with ``g == Db + sum_j c_j eta_{parameters[j]}``, ``b``
        and ``g`` polynomials in the first ``level`` functions, or
        ``None`` when there is none (proved)."""
        if level == 0:
            limited = _limited(g.get(self.zero, _ZERO), [self.parts[j] for j in parameters], self.x, self.cache)
            if limited is None:
                return None
            b, numbers = limited
            return ({self.zero: b} if b != _ZERO else {}), numbers
        j = level - 1
        eta = self.etas[j]
        parts = _split(g, j)
        m = max(parts, default=0)
        result: _Polynomial = {}
        beta: _Polynomial = {}
        for i in range(m, 0, -1):
            # f_i - (i + 1) beta_{i+1} eta == D b_i + (i + 1) k_{i+1} eta
            h = _add(parts.get(i, {}), _scaled(beta, mul(Integer(-i - 1), eta)))
            found = self.solve(level - 1, h, [j])
            if found is None:
                return None
            beta_i, (c,) = found
            coefficient = _add(beta, {self.zero: mul(c, Rational(1, i + 1))})
            result = _add(result, _shifted(coefficient, j, i + 1))
            beta = beta_i
        h = _add(parts.get(0, {}), _scaled(beta, mul(Integer(-1), eta)))
        found = self.solve(level - 1, h, [j] + parameters)
        if found is None:
            return None
        beta_0, constants = found
        result = _add(result, _shifted(_add(beta, {self.zero: constants[0]}), j, 1))
        return _add(result, beta_0), constants[1:]

    def algebraic(self, f: Expr) -> tuple[Expr, Expr]:
        """``(A, h)`` with ``f == A' + h``, ``f`` an algebraic function of
        ``x`` and ``h`` zero or proved to have no elementary integral. A sum
        over independent constants (:func:`_constant_parts`) or of several
        isotypic components (:func:`_isotypic_components`, also a single
        one with two radicals or more) is integrated part by part, each
        component ``c*y**K`` as ``c*u`` on the cyclic
        curve ``u**L == R`` of its monomial (of degree ``L`` instead of
        ``prod(q_i)``): its integral is ``kappa`` times that of ``c*u``,
        ``kappa == y**K/u`` locally constant, and a part without an
        elementary integral leaves the sum without one (the parts are
        combinations of the conjugates of the sum, see
        :func:`_independent` and :func:`_isotypic_components`)."""
        x = self.x
        parts = _constant_parts(f, x)
        if parts is not None and len(parts) > 1:
            A = _ZERO
            h = _ZERO
            for value, part in parts:
                a, b = self.algebraic(part)
                A, h = add(A, mul(value, a)), add(h, mul(value, b))
            return A, h
        try:
            components = _isotypic_components(f, x)
        except (_Refused, ValueError, BasePolynomialError, ArithmeticError, ZeroDivisionError):
            components = None
        if components is None or (len(components) == 1 and components[0][1] == _ONE):
            ans, nonelementary = risch_integrate_separate(f, x, None, self.handle_first, None, self.conds)
            if isinstance(nonelementary, NonElementaryIntegral):
                return ans, nonelementary.function
            return ans, _ZERO
        A = _ZERO
        h = _ZERO
        for c, monomial, cyclic, back in components:
            a, b = self.algebraic(mul(c, cyclic))
            if monomial == _ONE:
                A, h = add(A, a), add(h, b)
                continue
            if b == _ZERO:
                A = add(A, _back_to_monomial(a, monomial, cyclic, back, x))
                continue
            multiples = (_cyclic_multiple(a, back, x), _cyclic_multiple(b, back, x))
            if multiples[0] is not None and multiples[1] is not None:
                A, h = add(A, mul(multiples[0], monomial)), add(h, mul(multiples[1], monomial))
            else:
                # the reduction on the cyclic curve left other powers of u
                # (its integral basis is not made of powers of u): the
                # component stays whole in the remainder
                h = add(h, mul(c, monomial))
        if A == _ZERO:
            # (nothing integrated: the remainder as the user wrote it)
            return _ZERO, f
        return A, h

    def integrate(self, level: int, f: _Polynomial, outer: list[int]) -> tuple[_Polynomial, _Polynomial]:
        """``(q, h)`` with ``f == Dq + h``, ``h`` zero or proved to have
        no elementary integral; ``f`` is a polynomial in the first ``level``
        functions, ``q`` one in all of them, with constant coefficients for
        the ``outer`` ones."""
        if level == 0:
            f0 = f.get(self.zero, _ZERO)
            if f0 == _ZERO:
                return {}, {}
            ans, remainder = self.algebraic(f0)
            q: _Polynomial = {self.zero: ans} if ans != _ZERO else {}
            return q, ({self.zero: remainder} if remainder != _ZERO else {})
        j = level - 1
        eta = self.etas[j]
        parts = _split(f, j)
        m = max(parts, default=0)
        result: _Polynomial = {}
        beta: _Polynomial = {}
        for i in range(m, 0, -1):
            h = _add(parts.get(i, {}), _scaled(beta, mul(Integer(-i - 1), eta)))
            found = self.solve(level - 1, h, [j])
            if found is None:
                # no b_i: the integral of f is not elementary [Bronstein, 5.8]
                return {}, f
            beta_i, (c,) = found
            coefficient = _add(beta, {self.zero: mul(c, Rational(1, i + 1))})
            result = _add(result, _shifted(coefficient, j, i + 1))
            beta = beta_i
        h = _add(parts.get(0, {}), _scaled(beta, mul(Integer(-1), eta)))
        # f_0 - beta_1 eta == D b_0 + k_1 eta + (logarithms): the functions
        # themselves when no other logarithm is needed (asin(x), not
        # I*log(sqrt(1 - x**2) - I*x)), else k_1 is a logarithm of the
        # integral of the last coefficient
        try:
            found = self.solve(level - 1, h, [j] + outer)
        except (_Refused, NotImplementedError):
            found = None
        if found is not None:
            beta_0, constants = found
            result = _add(result, _shifted(_add(beta, {self.zero: constants[0]}), j, 1))
            for e, c in zip(outer, constants[1:]):
                result = _add(result, _shifted({self.zero: c}, e, 1))
            return _add(result, beta_0), {}
        result = _add(result, _shifted(beta, j, 1))
        q0, rest = self.integrate(level - 1, h, [j] + outer)
        return _add(result, q0), rest


def _tower(f: Expr, x: Symbol, handle_first: str, conds: str
           ) -> Optional[tuple[_Tower, Expr, list[_RadicalClass]]]:
    """The functions of ``f``, ``f`` with placeholders and its radicals
    dependent on the others and its irrational constants as the symbols of
    the classes (:func:`_classes`, :func:`_rescaled`), or ``None`` when
    ``f`` is not of the kind of the module."""
    nodes = smaller_first(as_expr(a) for a in f.atoms(*PRIMITIVES) if a.has(x))
    if not nodes:
        return None
    symbols: list[Dummy] = []
    etas: list[Expr] = []
    for node in nodes:
        argument = as_expr(node.args[0])
        if argument.is_algebraic_expr(x) is not True:
            return None
        eta = diff(node, x)
        if eta.is_algebraic_expr(x) is not True:
            return None
        symbols.append(Dummy('theta'))
        etas.append(eta)
    rule: dict[Basic, Basic] = {node: s for node, s in zip(nodes, symbols)}
    g = as_expr(f._xreplace_evaluated(rule))
    rewritten, classes = _classes(etas + [g], len(etas), x, False)
    nodes, etas, g = _rescaled(nodes, symbols, rewritten[:-1], rewritten[-1], classes, x)
    if _dependent_radicals(etas, x):
        # radicals of the derivatives which no class rewrote (radicands
        # which are not rational functions over the rationals, nested
        # radicals): refused before the curves of the derivatives, whose
        # common field does not exist
        raise _Refused("the radicals of the derivatives %s are dependent" % (etas,))
    parts: list[tuple[Expr, Expr]] = []
    for eta in etas:
        part = third_kind_part(eta, x)
        if part is None or part[1] == _ZERO:
            # (not possible for these functions: their integrals are
            # elementary and they are not algebraic)
            raise _Refused("the derivative %s has no logarithmic part" % (eta,))
        parts.append(part)
    if len(parts) > 1:
        coordinates = _coordinates([part[1] for part in parts], x)
        zero: _Coordinates = [([], [Fraction(1)]) for _ in coordinates[0]]
        rows, rhs = _equations(zero, coordinates)
        _, rank = _solve(rows, rhs, len(parts))
        if rank < len(parts):
            # a combination of the derivatives is a derivative in E: the
            # functions are algebraically dependent (Ostrowski)
            raise _Refused("the functions %s are algebraically dependent" % (nodes,))
    return _Tower(x, nodes, symbols, etas, parts, handle_first, conds), g, classes


def _rescaled(nodes: list[Expr], symbols: Sequence[Dummy], etas: Sequence[Expr], g: Expr,
              classes: Sequence[_RadicalClass], x: Symbol) -> tuple[list[Expr], list[Expr], Expr]:
    r"""The functions, their derivatives and the integrand ``g`` (with the
    placeholders ``symbols``) when the derivatives, written by
    :func:`_classes`, have symbols of the classes: each derivative must be
    a monomial ``s**S_j*e_j`` in them with ``e_j`` in `E` (else
    ``_Refused``), and ``theta_j`` is replaced by ``theta_j' == theta_j/s**S_j``,
    whose derivative ``e_j`` is in `E` since the symbols are locally
    constant: in ``g`` the placeholder of ``theta_j`` becomes ``s**S_j``
    times that of ``theta_j'``. The derivative of ``acosh(x**2)``,
    ``2*x/(sqrt(x**2 - 1)*sqrt(x**2 + 1))``, is ``-sigma*2*x/(sqrt(1 -
    x**2)*sqrt(x**2 + 1))`` next to ``asin(x)`` (``sigma == sqrt(x**2 -
    1)/sqrt(1 - x**2)``, ``sigma**2 == -1``), and ``acosh(x**2)/(-sigma)``
    has the derivative of ``asin(x**2)``. The functions of the answer are
    written back as ``theta_j*value**(-S_j)``, the values of the symbols."""
    sigmas = [c.symbol for c in classes]
    if not sigmas or not any(eta.has(*sigmas) for eta in etas):
        return nodes, list(etas), g
    new_nodes: list[Expr] = []
    new_etas: list[Expr] = []
    rule: dict[Basic, Basic] = {}
    for node, symbol, eta in zip(nodes, symbols, etas):
        if not eta.has(*sigmas):
            new_nodes.append(node)
            new_etas.append(eta)
            continue
        polynomial = _polynomial_in(eta, sigmas, x)
        if polynomial is None:
            raise _Refused("the derivative %s is not a polynomial in the symbols of the radicals" % (eta,))
        monomials = _components(polynomial, 0, classes)
        if len(monomials) != 1:
            raise _Refused("the derivative %s has several components" % (eta,))
        ((powers, part),) = monomials.items()
        new_etas.append(part.get((), _ZERO))
        rule[symbol] = mul(symbol, *[pow(c.symbol, Integer(k)) for c, k in zip(classes, powers) if k])
        new_nodes.append(mul(node, *[pow(c.value, Integer(-k)) for c, k in zip(classes, powers) if k]))
    return new_nodes, new_etas, as_expr(g._xreplace_evaluated(rule))


def _dependent_radicals(exprs: Sequence[Expr], x: Symbol) -> bool:
    """Whether the radicals of ``exprs``, not nested, of rational functions
    over the rationals, are dependent (:func:`_degree` below the product of
    the indices); ``False`` when they are not of that kind."""
    for e in exprs:
        for radical in _radicals(e, x):
            if not isinstance(radical, Pow) or _radicals(radical.base, x) or _irrational_constants(radical.base):
                return False
            if radical.base.is_rational_function(x) is not True:
                return False
    return _degree(list(exprs), x) is None


def integrate_primitive_over_curve(f: Expr, x: Symbol, handle_first: str = 'log',
                                   conds: str = 'piecewise') -> Optional[tuple[Expr, Expr]]:
    r"""The integral of ``f``, a polynomial in logarithms, arc-tangents and
    inverse trigonometric or hyperbolic functions of algebraic functions
    of ``x`` with algebraic coefficients, as
    :func:`~.risch.risch_integrate_separate` returns it: ``(ans, i)``,
    ``ans`` elementary and ``i`` a proved
    :class:`~.risch.NonElementaryIntegral` or ``0``; ``None`` when ``f`` is
    not such a polynomial or the integral is not decided (see the module
    docstring).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import asin, asinh, sqrt
    >>> from sympy_extras.integrals.risch.algebraic_primitive import integrate_primitive_over_curve
    >>> x = symbols('x')
    >>> ans, rest = integrate_primitive_over_curve(asin(x)*asinh(x), x)
    >>> ans
    x*asin(x)*asinh(x) + sqrt(1 - x**2)*asinh(x) - sqrt(x**2 + 1)*asin(x)
    >>> rest
    Integral(-sqrt(1 - x**2)/sqrt(x**2 + 1) + sqrt(x**2 + 1)/sqrt(1 - x**2), x)

    An integrand with the inverse functions of one conic which is not such
    a polynomial (a radicand which mixes them with ``x``, a square root
    dependent on the conic's through a locally constant sign) goes to
    :func:`~.mixed_primitive.integrate_mixed_arcs` (round 32, task RTL):

    >>> integrate_primitive_over_curve(sqrt(x + asinh(x)), x)
    (0, Integral(sqrt(x + asinh(x)), x))
    """
    found = _polynomial_integral(f, x, handle_first, conds)
    if found is None:
        from .arcs import has_arcs
        if has_arcs(f, x):
            from .mixed_primitive import integrate_mixed_arcs
            found = integrate_mixed_arcs(f, x, handle_first, None, conds)
    return found


def _polynomial_integral(f: Expr, x: Symbol, handle_first: str, conds: str) -> Optional[tuple[Expr, Expr]]:
    """:func:`integrate_primitive_over_curve` of a polynomial in the
    functions, a constant factor taken out."""
    constant, g0 = factor_terms(f).as_independent(x, as_Add=False)
    if constant == Integer(1) or constant == _ZERO or constant.free_symbols:
        return _integrate(f, x, handle_first, conds)
    # a constant factor (I, pi, sqrt(2)) out of the curves over QQ
    found_scaled = _integrate(g0, x, handle_first, conds)
    if found_scaled is None:
        return None
    ans_scaled, rest_scaled = found_scaled
    if isinstance(rest_scaled, NonElementaryIntegral):
        return (mul(constant, ans_scaled),
                NonElementaryIntegral(f if ans_scaled == _ZERO else mul(constant, rest_scaled.function), x))
    return mul(constant, ans_scaled), _ZERO


def _integrate(f: Expr, x: Symbol, handle_first: str, conds: str) -> Optional[tuple[Expr, Expr]]:
    """:func:`integrate_primitive_over_curve` without a constant factor."""
    try:
        found = _tower(f, x, handle_first, conds)
        if found is None:
            return None
        tower, g, classes = found
        degree = _degree(list(tower.etas) + [g], x)
        if degree is None:
            raise _Refused("the field of the radicals of %s may have constants other than the rationals" % (f,))
        if degree > MAX_DEGREE:
            raise _Refused("the field of the radicals of %s has degree %d" % (f, degree))
        sigmas = [c.symbol for c in classes]
        polynomial = _polynomial_in(g, tower.symbols + sigmas, x)
        fraction_of: Optional[tuple[int, _Dense]] = None
        if polynomial is None:
            # a function in a denominator with rational coefficients
            # (primitive_fractions.py, round 32, task RTL)
            found_fraction = _fraction_in(g, tower.symbols + sigmas, len(tower.symbols), x)
            if found_fraction is None:
                return None
            polynomial, fraction_of = found_fraction[1], (found_fraction[0], found_fraction[2])
        components = _components(polynomial, len(tower.symbols), classes)
        answers: list[Expr] = []
        rests: list[Expr] = []
        for powers, component in sorted(components.items()):
            factor = mul(*[pow(c.value, Integer(k)) for c, k in zip(classes, powers) if k])
            if fraction_of is not None:
                from .primitive_fractions import integrate_fraction
                A, H = integrate_fraction(tower, fraction_of[0], component, fraction_of[1])
                answers.append(_distributed(factor, A))
                if H != _ZERO:
                    rests.append(_distributed(factor, H))
                continue
            q, h = tower.integrate(len(tower.nodes), component, [])
            answers.append(_distributed(factor, tower.expr(q)))
            if h:
                rests.append(_distributed(factor, tower.expr(h)))
    except (_Refused, NotImplementedError):
        return None
    ans = add(*answers)
    if not rests:
        return ans, _ZERO
    if len(rests) > 1 and fraction_of is not None and not _independent(classes):
        # (the regions of _nonelementary_on_every_region integrate
        # polynomials only)
        return None
    if len(rests) > 1 and not _independent(classes) and not _nonelementary_on_every_region(tower, components,
                                                                                            classes):
        # s_1*h_1 + s_2*h_2 may be elementary where the locally constant
        # symbols take some of their values (sigma == -1 in (1 + sigma)*h):
        # not decided
        return None
    if ans == _ZERO:
        return _ZERO, NonElementaryIntegral(f, x)
    # one component, s**K*h with h nonelementary, or independent monomials
    # in the constants: nonelementary on every region where they are
    # constant (see _independent)
    return ans, NonElementaryIntegral(add(*rests), x)


def _distributed(factor: Expr, e: Expr) -> Expr:
    """``factor*e`` with the factor multiplied into the terms of ``e``,
    where the values of the symbols of :func:`_rescaled` cancel."""
    if factor == _ONE:
        return e
    return add(*[mul(factor, as_expr(t)) for t in Add.make_args(e)])


def _integer_root(n: int, q: int) -> Optional[int]:
    """The ``q``-th root of the integer ``n >= 0`` when it is an integer."""
    low, high = 0, 1 << (n.bit_length() // q + 1)
    while low < high:
        middle = (low + high) // 2
        if middle ** q < n:
            low = middle + 1
        else:
            high = middle
    return low if low ** q == n else None


def _rational_root(c: Fraction, q: int) -> Optional[Fraction]:
    """The positive ``r`` with ``r**q == abs(c)`` when it is rational."""
    if not c:
        return None
    p = _integer_root(abs(c.numerator), q)
    d = _integer_root(c.denominator, q)
    return Fraction(p, d) if p is not None and d is not None else None


#: an element of Q(sqrt(2), sqrt(3), I): the rational coefficients of the
#: monomials sqrt(2)**a*sqrt(3)**b*I**c, a, b, c in {0, 1}
_Cyclotomic = dict[tuple[int, int, int], Fraction]

#: the cosines of the multiples of 30 and 45 degrees from 0 to 180
_COSINES: Final[dict[int, _Cyclotomic]] = {
    0: {(0, 0, 0): Fraction(1)}, 30: {(0, 1, 0): Fraction(1, 2)}, 45: {(1, 0, 0): Fraction(1, 2)},
    60: {(0, 0, 0): Fraction(1, 2)}, 90: {}, 120: {(0, 0, 0): Fraction(-1, 2)},
    135: {(1, 0, 0): Fraction(-1, 2)}, 150: {(0, 1, 0): Fraction(-1, 2)}, 180: {(0, 0, 0): Fraction(-1)}}


def _cosine(degrees: int) -> _Cyclotomic:
    angle = degrees % 360
    return _COSINES[360 - angle if angle > 180 else angle]


def _unit_root(degrees: int) -> _Cyclotomic:
    """``exp(I*pi*degrees/180)``, ``degrees`` a multiple of 30 or 45."""
    found = dict(_cosine(degrees))
    for (a, b, _), c in _cosine(degrees - 90).items():
        found[(a, b, 1)] = c
    return found


def _cyclotomic_product(u: _Cyclotomic, v: _Cyclotomic) -> _Cyclotomic:
    found: _Cyclotomic = {}
    for (a, b, c), p in u.items():
        for (d, e, f), q in v.items():
            factor = p * q * (2 if a and d else 1) * (3 if b and e else 1) * (-1 if c and f else 1)
            key = ((a + d) % 2, (b + e) % 2, (c + f) % 2)
            found[key] = found.get(key, Fraction(0)) + factor
    return {k: c for k, c in found.items() if c}


def _values(c: _RadicalClass) -> Optional[list[_Cyclotomic]]:
    """The roots of ``s**index == power`` in Q(sqrt(2), sqrt(3), I) when
    ``power`` is ``+-r**index``, ``r`` rational, the index 2, 3, 4 or 6
    and the polynomial is reducible (``s**2 + 1``, ``s**4 + 1`` are
    irreducible: :func:`_independent` takes those), otherwise ``None``."""
    q = c.index
    r = _rational_root(c.power, q)
    if r is None or q not in (2, 3, 4, 6) or (c.power < 0 and q in (2, 4)):
        return None
    shift = 0 if c.power > 0 else 180
    return [{k: r * v for k, v in _unit_root((shift + 360 * k) // q).items()} for k in range(q)]


#: the generators sqrt(2), sqrt(3), I of Q(sqrt(2), sqrt(3), I) as classes
#: of :func:`_independent`
_CYCLOTOMIC_GENERATORS: Final[tuple[tuple[int, Fraction], ...]] = ((2, Fraction(2)), (2, Fraction(3)),
                                                                   (2, Fraction(-1)))


def _nonelementary_on_every_region(tower: _Tower, components: dict[tuple[int, ...], _Polynomial],
                                   classes: Sequence[_RadicalClass]) -> bool:
    """With remainders in two components or more and dependent symbols:
    whether the integral is proved nonelementary wherever the symbols are
    constant. The symbols whose equation ``s**q == power`` is reducible
    with roots ``r*zeta``, ``r`` rational and ``zeta`` a root of unity of
    order dividing 12 or 8 (``sigma == +-1`` for ``sqrt(x**2 -
    1)/(sqrt(x - 1)*sqrt(x + 1))``, the cube roots of unity for
    ``cbrt((x - 1)**3)/(x - 1)``) take each of their values in turn
    (a superset of those they take on the regions): the integrand is then
    a sum over the other symbols and over the monomials in ``sqrt(2)``,
    ``sqrt(3)``, ``I``, integrated again; it must leave a remainder for
    every choice, in one component or in components of independent symbols
    (:func:`_independent`). ``False`` otherwise (``(1 + sigma)*h`` is zero
    where ``sigma == -1``)."""
    from itertools import product
    regions: list[int] = []
    values: list[list[_Cyclotomic]] = []
    for j, c in enumerate(classes):
        found = _values(c)
        if found is not None:
            regions.append(j)
            values.append(found)
    count = 1
    for v in values:
        count *= len(v)
    if not regions or count > 36:
        return False
    others = [c for j, c in enumerate(classes) if j not in regions]
    for choice in product(*values):
        specialized: dict[tuple[int, ...], _Polynomial] = {}
        for powers, component in components.items():
            factor: _Cyclotomic = {(0, 0, 0): Fraction(1)}
            for j, value in zip(regions, choice):
                for _ in range(powers[j]):
                    factor = _cyclotomic_product(factor, value)
            key = tuple(k for j, k in enumerate(powers) if j not in regions)
            for monomial, coefficient in factor.items():
                specialized[key + monomial] = _add(specialized.get(key + monomial, {}),
                                                   _scaled(component, _number(coefficient)))
        left = 0
        used = [False, False, False]
        for key, part in specialized.items():
            if not part:
                continue
            try:
                _, h = tower.integrate(len(tower.nodes), part, [])
            except (_Refused, NotImplementedError):
                return False
            if h:
                left += 1
                for i in range(3):
                    used[i] = used[i] or bool(key[len(key) - 3 + i])
        generators = list(others) + [_RadicalClass(Dummy('tau'), _ONE, index, power)
                                     for (index, power), u in zip(_CYCLOTOMIC_GENERATORS, used) if u]
        if left == 0 or (left > 1 and not (generators and _independent(generators))):
            # elementary there, or not decided
            return False
    return True


def _degree(exprs: Sequence[Expr], x: Symbol) -> Optional[int]:
    r"""The degree over `\mathbb{Q}(x)` of the field of the radicals of
    ``exprs`` (not nested, rational radicands) when they are independent
    and the field has the rationals for constants, otherwise ``None``.

    By Kummer theory over `\overline{\mathbb{Q}}(x)`, which has the roots
    of unity, the degree there is the order of the group generated by the
    exponent vectors of the radicands (in their irreducible factors over
    the rationals, which have distinct roots) in `(\mathbb{Z}/N)^P`; it is
    at most the degree over `\mathbb{Q}(x)`, itself at most the product of
    the indices, and the three are equal exactly when the radicals are
    independent and the field is regular. A constant such as ``cbrt(2)``,
    the quotient of ``cbrt(2*x**2 - 2)`` and ``cbrt(x**2 - 1)``, would make
    the linear algebra over the rationals miss solutions."""
    from math import lcm
    indices: dict[Expr, int] = {}
    for e in exprs:
        for radical in _radicals(e, x):
            if not isinstance(radical, Pow) or not isinstance(radical.exp, Rational):
                return None
            if _radicals(radical.base, x) or radical.base.is_rational_function(x) is not True:
                return None
            indices[radical.base] = lcm(indices.get(radical.base, 1), radical.exp.q)
    if not indices:
        return 1
    N = 1
    for q in indices.values():
        N = lcm(N, q)
    generators: list[tuple[dict[Expr, int], int]] = []
    for base, q in indices.items():
        found = _odd_factors(base, x)
        if found is None:
            return None
        generators.append(({p: (e * (N // q)) % N for p, e in found[1].items()}, q))
    factors = sorted({p for vector, _ in generators for p in vector}, key=str)
    elements: set[tuple[int, ...]] = {tuple(0 for _ in factors)}
    degree = 1
    for vector, q in generators:
        step = tuple(vector.get(p, 0) for p in factors)
        elements = {tuple((a + k * b) % N for a, b in zip(v, step)) for v in elements for k in range(q)}
        degree *= q
    return degree if len(elements) == degree else None


class _RadicalClass:
    """A locally constant ``symbol`` standing for ``value``, with ``value**index
    == power`` a nonzero rational number: an irrational constant of the
    integrand (``2**(1/3)``, ``I``), or the ratio ``sigma`` of a radical which
    is, up to a rational function, a product of powers of the others, to
    that product (``sqrt(x**2 - 1)/(sqrt(x - 1)*sqrt(x + 1))``, which is ``1``
    for ``x > 1`` and ``-1`` for ``x < -1``)."""

    def __init__(self, symbol: Dummy, value: Expr, index: int, power: Fraction) -> None:
        self.symbol: Final[Dummy] = symbol
        self.value: Final[Expr] = value
        self.index: Final[int] = index
        self.power: Final[Fraction] = power


def _odd_factors(base: Expr, x: Symbol) -> Optional[tuple[Expr, dict[Expr, int]]]:
    """``(c, {p: e})`` with ``base == c*prod(p**e)``, ``c`` rational and
    the ``p`` irreducible over the rationals, or ``None``."""
    from sympy_extras.polys.polytools import factor_list_fraction
    try:
        c, numerator, denominator = factor_list_fraction(base, x)
    except (BasePolynomialError, ValueError, ArithmeticError):
        return None
    if not isinstance(c, Rational):
        return None
    exponents: dict[Expr, int] = {}
    for factors, sign in ((numerator, 1), (denominator, -1)):
        for p, k in factors:
            if not isinstance(k, Integer) or not p.has(x):
                return None
            exponents[p] = exponents.get(p, 0) + sign * k.p
    return c, exponents


def _irrational_constants(e: Expr) -> list[Expr]:
    """The powers of rational numbers with a fractional exponent
    (``sqrt(2)``, ``(-3)**(1/3)``) and the imaginary unit of ``e``."""
    found: list[Expr] = []
    for node in e.atoms(Pow, ImaginaryUnit):
        if isinstance(node, ImaginaryUnit):
            found.append(node)
        elif (isinstance(node, Pow) and isinstance(node.base, Rational) and isinstance(node.exp, Rational)
                and not isinstance(node.exp, Integer)):
            found.append(node)
    return found


#: the largest order of the group of the classes of the radicals (the degree
#: of their field), beyond which the radicals are not sorted into classes
_MAX_GROUP: Final[int] = 64

#: an element of the group of the classes of the radicals: the exponents of
#: the irreducible factors modulo the integers
_Class = tuple[Fraction, ...]


def _radical_classes(etas: Sequence[Expr], g: Expr, x: Symbol) -> tuple[Expr, list[_RadicalClass]]:
    r"""``g`` with the radicals dependent on the others written through them
    and its irrational constants as symbols, the radicals of the derivatives
    ``etas`` independent (``_Refused`` otherwise): :func:`_classes`."""
    rewritten, classes = _classes(list(etas) + [g], len(etas), x, True)
    return rewritten[-1], classes


def _classes(expressions: Sequence[Expr], count: int, x: Symbol, protect: bool
             ) -> tuple[list[Expr], list[_RadicalClass]]:
    r"""The ``expressions`` (the first ``count`` of them the derivatives of
    the functions, the last the integrand ``g``) with every radical which is, up to a rational function, a
    product of powers of the others written ``sigma*R*prod(B_i**(m_i/q_i))``,
    ``sigma`` a locally constant symbol, and every irrational constant
    (``2**(1/3)``, ``I``) as a symbol: the curve algorithm needs independent
    radicals over `\mathbb{Q}` (``sqrt(x**2 - 1)`` next to the ``sqrt(x -
    1)`` and ``sqrt(x + 1)`` of the derivative of ``acosh(x)``;
    ``cbrt(2*x**2 - 2)`` next to ``cbrt(x**2 - 1)``, whose ratio is the
    constant ``cbrt(2)``).

    The classes of the radicals ``B**(1/q)`` are the vectors ``e/q`` of the
    exponents ``e`` of the irreducible factors of ``B`` modulo the integers
    (Kummer theory over `\overline{\mathbb{Q}}(x)`): a radical whose class is
    a combination ``sum m_i e_i/q_i`` of those of the independent ones is
    ``sigma*R*prod(B_i**(m_i/q_i))``, ``R`` the rational function of the
    integer exponents ``e/q - sum m_i e_i/q_i``; then ``m_i*q/q_i`` is an
    integer (the independent classes generate a direct sum) and ``sigma**q
    == c/prod(c_i**(m_i*q/q_i))``, the ``c`` the rational constants of the
    radicands, so ``sigma`` is locally constant. Only the powers with a
    fractional exponent are rewritten: an integer power of a radicand is a
    rational function. The radicals of the derivatives come first, so that
    these are not rewritten (``_Refused`` when they depend on each other).
    A radical whose class has an order ``d`` with ``1 < d < q`` over the
    others, ``d`` and ``e == q/d`` coprime, is ``B**(a/d)*(B**(1/e))**b``
    with ``a*e + b*d == 1``: ``B**(1/d)`` is independent of the others and
    ``B**(1/e)`` a product of them (``(x**2 - 1)**(1/6)`` next to ``sqrt(x -
    1)`` and ``sqrt(x + 1)``). Unchanged when a radicand is not a rational
    function over the rationals, or ``d`` and ``e`` are not coprime (then
    ``B**(1/q)`` is a nested radical over the field of the others:
    ``(x**2 - 1)**(1/4)`` next to ``sqrt(x - 1)`` and ``sqrt(x + 1)``,
    refused by :func:`_degree`). With ``protect`` the radicals of the
    derivatives are kept (``_Refused`` when they depend on each other);
    otherwise those which depend on the earlier ones are rewritten too
    (``sqrt(x**2 - 1)``, ``sigma*sqrt(1 - x**2)`` with ``sigma**2 == -1``,
    in the derivative of ``acosh(x**2)`` next to ``asin(x)``: see
    :func:`_rescaled`)."""
    from math import gcd, lcm
    etas = list(expressions[:count])
    g = expressions[-1]
    unchanged: tuple[list[Expr], list[_RadicalClass]] = (list(expressions), [])
    bases: list[Expr] = []
    indices: dict[Expr, int] = {}
    for expression in expressions:
        for radical in smaller_first(_radicals(expression, x)):
            if not isinstance(radical, Pow) or not isinstance(radical.exp, Rational):
                return unchanged
            base = radical.base
            if base.is_rational_function(x) is not True or _irrational_constants(base):
                return unchanged
            if base not in indices:
                bases.append(base)
                indices[base] = 1
            indices[base] = lcm(indices[base], radical.exp.q)
    eta_bases = {radical.base for eta in etas for radical in _radicals(eta, x) if isinstance(radical, Pow)}
    data: list[tuple[Fraction, dict[Expr, int]]] = []
    factors: list[Expr] = []
    for base in bases:
        found = _odd_factors(base, x)
        if found is None or not isinstance(found[0], Rational):
            return unchanged
        content = found[0]
        data.append((Fraction(content.p, content.q), found[1]))
        for p in found[1]:
            if p not in factors:
                factors.append(p)
    rule: dict[Basic, Basic] = {}
    classes: list[_RadicalClass] = []
    # the group generated by the classes of the independent radicals, each
    # element with its coordinates m_i (0 <= m_i < q_i) over them
    independent: list[int] = []
    group: dict[_Class, tuple[int, ...]] = {tuple(Fraction(0) for _ in factors): ()}
    # the index of the radical of each independent base which generates the
    # group (the index of the base, or the part d of the split below)
    generators: dict[int, int] = {}
    for index, (base, (c, exponents)) in enumerate(zip(bases, data)):
        q = indices[base]
        vector: _Class = tuple(Fraction(exponents.get(p, 0), q) % 1 for p in factors)
        # the order d of the class over the group: q for an independent radical
        multiple = vector
        order = 1
        while multiple not in group:
            order += 1
            multiple = tuple((a + b) % 1 for a, b in zip(multiple, vector))
        # base**(1/q) == base**(a/d)*base**(b/e), q == d*e, a*e + b*d == 1
        # (principal powers: both sides are exp(log(base)/q)); base**(1/d) is
        # independent, base**(1/e) a product of the others when d and e are
        # coprime ((x**2 - 1)**(1/6) next to sqrt(x - 1) and sqrt(x + 1))
        dependent = q // order
        a = 0
        if order > 1:
            if gcd(order, dependent) != 1 or len(group) * order > _MAX_GROUP:
                return unchanged
            a = next(j for j in range(order) if j * dependent % order == 1)
            step = tuple((dependent * v) % 1 for v in vector)
            group = {tuple((u + k * w) % 1 for u, w in zip(element, step)): m + (k,)
                     for element, m in group.items() for k in range(order)}
            independent.append(index)
            generators[index] = order
            if dependent == 1:
                continue
        if protect and base in eta_bases:
            raise _Refused("the radicals of the derivatives %s are dependent" % (list(etas),))
        coordinates = group[tuple((order * v) % 1 for v in vector)]
        # base**(1/e) == sigma*R*prod(B_i**(m_i/q_i)), sigma**e == power,
        # e == dependent
        power = c
        others: list[tuple[Expr, Fraction]] = []
        for i, m in zip(independent, coordinates):
            if not m or i == index:
                continue
            ratio = Fraction(m * dependent, generators[i])
            if ratio.denominator != 1:
                raise _Refused("the radical %s**(1/%d) is not a product of the others" % (base, dependent))
            power /= data[i][0] ** ratio.numerator
            others.append((bases[i], Fraction(m, generators[i])))
        rational: list[tuple[Expr, int]] = []
        for p in factors:
            total = Fraction(exponents.get(p, 0), dependent) - sum(
                (e * data[bases.index(other)][1].get(p, 0) for other, e in others), Fraction(0))
            if total.denominator != 1:
                raise _Refused("the radical %s**(1/%d) is not a product of the others" % (base, dependent))
            if total:
                rational.append((p, total.numerator))
        R = mul(*[pow(p, Integer(e)) for p, e in rational])
        sigma = Dummy('sigma')
        if not rational and len(others) == 1 and others[0][1] == Fraction(1, dependent) and power > 0:
            # base == power*B_1 with power > 0: (power*B_1)**(1/e) ==
            # power**(1/e)*B_1**(1/e) for the principal branches
            value = pow(_number(power), Rational(1, dependent))
        else:
            value = mul(pow(base, Rational(1, dependent)), pow(R, Integer(-1)),
                        *[pow(other, _number(-e)) for other, e in others])
        classes.append(_RadicalClass(sigma, value, dependent, power))
        atoms: set[Basic] = set()
        for expression in expressions:
            atoms |= expression.atoms(Pow)
        for atom in atoms:
            # only the powers base**(k/q) with a fractional exponent: an
            # integer power of the radicand (the (x**2 - 1)**(-2) next to
            # sqrt(x**2 - 1)) is a rational function and stays as it is
            if (isinstance(atom, Pow) and atom.base == base and isinstance(atom.exp, Rational)
                    and not isinstance(atom.exp, Integer)):
                # base**(k/q) == base**(j/d)*(base**(1/e))**n with k == j*e
                # + n*d, 0 <= j < d (j == k*a mod d, as a*e == 1 mod d), and
                # sigma**n == sigma**(n % e)*power**(n // e): no negative
                # powers of sigma
                k = atom.exp.p * (q // atom.exp.q)
                j = k * a % order
                n = (k - j * dependent) // order
                rule[atom] = mul(pow(base, Rational(j, order)),
                                 pow(sigma, Integer(n % dependent)), pow(_number(power), Integer(n // dependent)),
                                 pow(R, Integer(n)), *[pow(other, _number(n * e)) for other, e in others])
    if not any(_irrational_constants(eta) for eta in etas):
        _constant_classes(g, rule, classes)
    if not rule:
        return list(expressions), []
    return [as_expr(e._xreplace_evaluated(rule)) for e in expressions], classes


def _constant_classes(g: Expr, rule: dict[Basic, Basic], classes: list[_RadicalClass]) -> None:
    """The irrational constants of ``g`` (outside its radicals of the
    variable, whose radicands are over the rationals) as symbols: ``c**(p/q)``
    as ``tau**(k % L)*c**(k // L)``, ``tau == c**(1/L)``, ``L`` the least
    common multiple of the indices of ``c`` and ``k == p*L/q`` (the
    principal powers satisfy ``c**(k/L) == (c**(1/L))**k``), and ``I`` as a
    ``tau`` with ``tau**2 == -1``."""
    from math import lcm
    constants = smaller_first(_irrational_constants(g))
    indices: dict[Expr, int] = {}
    unit = False
    for node in constants:
        if isinstance(node, Pow) and isinstance(node.exp, Rational):
            indices[node.base] = lcm(indices.get(node.base, 1), node.exp.q)
        else:
            unit = True
    for base, L in indices.items():
        if not isinstance(base, Rational):
            continue
        tau = Dummy('tau')
        classes.append(_RadicalClass(tau, pow(base, Rational(1, L)), L, Fraction(base.p, base.q)))
        for node in constants:
            if isinstance(node, Pow) and node.base == base and isinstance(node.exp, Rational):
                k = node.exp.p * (L // node.exp.q)
                rule[node] = mul(pow(tau, Integer(k % L)), pow(base, Integer(k // L)))
    if unit:
        tau = Dummy('tau')
        classes.append(_RadicalClass(tau, I, 2, Fraction(-1)))
        rule[I] = tau


def _independent(classes: Sequence[_RadicalClass]) -> bool:
    r"""Whether the monomials ``prod(s_j**k_j)``, ``0 <= k_j < index_j``,
    are linearly independent over the rationals for every choice of the
    roots ``s_j`` of ``s**index_j == power_j`` (the values the locally
    constant symbols take). Then a combination ``sum_K s**K f_K`` with the
    ``f_K`` in a field `K` regular over `\mathbb{Q}` has an elementary
    integral only when every ``f_K`` has one: the traces from
    `K(s, \ldots)` to `K` of ``s**(-J)`` times a Liouville form of the
    integral are Liouville forms (the conjugations fix `K` and commute with
    the derivation), and they isolate ``f_J`` because the monomials are a
    basis of `\mathbb{Q}(s)` [Bronstein]_ (section 5.1, Liouville's theorem).

    The algebra `A = \mathbb{Q}[s]/(s_j^{q_j} - c_j)` has dimension `D =
    \prod q_j`; every choice of the roots is a homomorphism `\phi` to
    `\mathbb{C}`. When the characteristic polynomial of the multiplication
    by ``alpha = sum t_j s_j`` is irreducible over the rationals,
    `\phi(\alpha)` has degree `D`, so `\mathbb{Q}(\phi(s))`, spanned by the
    `D` monomials, has degree `D` and they are a basis. ``False`` when it is
    not (for the first few ``t``) or `D` is above 32."""
    from sympy_extras.matrices.domainmatrix import DomainMatrix
    from sympy_extras.polys.domains.integerring import ZZ
    from sympy_extras.polys.factortools import dup_zz_irreducible_p
    sizes = [c.index for c in classes]
    D = 1
    for q in sizes:
        D *= q
    if D > 32:
        return False
    # s_j*b_j, b_j the denominator of the power: an integer power a_j*b_j**(q_j - 1)
    powers = [c.power.numerator * c.power.denominator ** (c.index - 1) for c in classes]
    monomials: list[tuple[int, ...]] = [()]
    for q in sizes:
        monomials = [m + (k,) for m in monomials for k in range(q)]
    position = {m: i for i, m in enumerate(monomials)}
    for attempt in range(3):
        weights = [(j + 1) ** (attempt + 1) + attempt for j in range(len(classes))]
        rows = [[0] * D for _ in range(D)]
        for column, m in enumerate(monomials):
            for j, (q, a, t) in enumerate(zip(sizes, powers, weights)):
                k = m[j] + 1
                factor = t
                if k == q:
                    k = 0
                    factor *= a
                rows[position[m[:j] + (k,) + m[j + 1:]]][column] += factor
        chi = DomainMatrix(rows, ZZ).charpoly()
        if dup_zz_irreducible_p(chi, ZZ):
            return True
        from sympy_extras.polys.sqfreetools import dup_sqf_p
        if dup_sqf_p(chi, ZZ):
            # reducible and squarefree: some choice of the roots gives a
            # combination of degree below D
            return False
    return False


def _components(p: _Polynomial, k: int, classes: Sequence[_RadicalClass]) -> dict[tuple[int, ...], _Polynomial]:
    """The polynomial in the functions (the first ``k`` exponents) and the
    class symbols as its components ``prod(s_j**K_j)``, ``0 <= K_j <
    index_j`` (``s_j**index_j == power_j``)."""
    components: dict[tuple[int, ...], _Polynomial] = {}
    for exponents, c in p.items():
        powers = tuple(e % cl.index for e, cl in zip(exponents[k:], classes))
        factor = mul(c, *[pow(_number(cl.power), Integer(e // cl.index)) for cl, e in zip(classes, exponents[k:])])
        part = components.setdefault(powers, {})
        merged = _add(part, {exponents[:k]: factor})
        part.clear()
        part.update(merged)
    return {powers: part for powers, part in components.items() if part}
