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

**Dependent square roots.** The curve algorithm needs independent
radicals; a square root of a rational function which is, up to a
rational function and a constant, a product of the others
(``sqrt(x**2 - 1)`` next to the ``sqrt(x - 1)*sqrt(x + 1)`` of the
derivative of ``acosh(x)``) is written ``sigma*r*prod(sqrt(B_i))`` with
``sigma = sqrt(B)/(r*prod(sqrt(B_i)))``: ``sigma**2`` is a rational
number, so ``sigma`` is locally constant (it takes the values ``+-sqrt(
sigma**2)``, ``1`` for ``x > 1`` and ``-1`` for ``x < -1`` in the
example), and the integrand is ``sum_S sigma**S f_S`` with the ``f_S``
over the independent square roots (the dependencies found by Gaussian
elimination over GF(2) on the irreducible factors of odd multiplicity).
Since ``D sigma = 0`` wherever the radicals are analytic, ``sum_S
sigma**S F_S`` is an antiderivative when the ``F_S`` are; a remainder is
proved nonelementary when it has one component only (``sigma**S h_S`` on
each region where ``sigma`` is constant), and two components or more are
not decided (``(1 + sigma)*h`` vanishes where ``sigma == -1``).

So ``asin(x**2)`` integrates to ``x*asin(x**2)`` plus the integral of
``-2*x**2/sqrt(1 - x**4)``, an elliptic integral of the second kind
which Trager's criterion proves not elementary, and ``log(x)/sqrt(x**3 +
1)`` is not elementary because ``1/sqrt(x**3 + 1)`` (the coefficient of
``log(x)``) is not the derivative of a function of the curve plus a
constant times ``1/x``.

What is not done (``None``, so that the caller raises
``NotImplementedError``): integrands with ``log(x)`` or an arc in a
denominator (the Hermite reduction and the residue criterion in
`\theta` over an algebraic base), exponentials or tangents (task of
:mod:`.algebraic_exponential`), symbolic parameters and irrational
constants (the curves of :mod:`sympy_extras.integrals.curves` are over
`\mathbb{Q}`), arguments which are not algebraic functions of `x`
(``log(log(x))``), algebraically dependent functions (``asin(x**2)``
with ``acos(x**2)``, ``log(x)`` with ``log(2*x)``), dependent radicals
other than square roots of rational functions (``cbrt(2*x**2 - 2)`` next
to ``cbrt(x**2 - 1)``: their field has the constant ``cbrt(2)``, and the
linear algebra over the rationals could miss solutions; such fields are
recognised by Kummer theory and refused), fields of radicals of degree
above :data:`MAX_DEGREE` (4) over `\mathbb{Q}(x)`, whose integral bases
take minutes, dependent square roots in the derivatives themselves, remainders with two components or more, and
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
from sympy_extras.core.numbers import Integer, Rational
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

#: the largest degree over `\mathbb{Q}(x)` of the field of the radicals:
#: the integral bases of :mod:`sympy_extras.integrals.curves` take minutes
#: on fields of degree 8 (``sqrt(x)*acosh(x**2)``, over ``sqrt(x)``,
#: ``sqrt(x**2 - 1)`` and ``sqrt(x**2 + 1)``), which ``risch_integrate``
#: refused at once before
MAX_DEGREE: Final[int] = 4

_ZERO: Final[Expr] = Integer(0)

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


def _rewrite_radical(e: Expr, base: Expr, symbol: Symbol, q: int) -> Expr:
    """``e`` with the powers ``base**(p/s)`` as ``symbol**(p*q/s)``."""
    rule: dict[Basic, Basic] = {}
    for node in e.atoms(Pow):
        if isinstance(node, Pow) and node.base == base and isinstance(node.exp, Rational):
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
    """The coordinates of the algebraic functions ``exprs`` over
    `\\mathbb{Q}(x)` in the basis of the powers of a primitive element of
    the field of all their radicals
    (:class:`~sympy_extras.integrals.curves.AlgebraicIntegrand`)."""
    radicals: list[Expr] = []
    for e in exprs:
        for r in _radicals(e, x):
            if r not in radicals:
                radicals.append(r)
    if not radicals:
        return [[_rational_coordinates(e, x)] for e in exprs]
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

    def integrate(self, level: int, f: _Polynomial, outer: list[int]) -> tuple[_Polynomial, _Polynomial]:
        """``(q, h)`` with ``f == Dq + h``, ``h`` zero or proved to have
        no elementary integral; ``f`` is a polynomial in the first ``level``
        functions, ``q`` one in all of them, with constant coefficients for
        the ``outer`` ones."""
        if level == 0:
            f0 = f.get(self.zero, _ZERO)
            if f0 == _ZERO:
                return {}, {}
            ans, nonelementary = risch_integrate_separate(f0, self.x, None, self.handle_first, None, self.conds)
            q: _Polynomial = {self.zero: ans} if ans != _ZERO else {}
            if isinstance(nonelementary, NonElementaryIntegral):
                return q, {self.zero: nonelementary.function}
            return q, {}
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


def _tower(f: Expr, x: Symbol, handle_first: str, conds: str) -> Optional[tuple[_Tower, Expr]]:
    """The functions of ``f`` and ``f`` with placeholders, or ``None``
    when ``f`` is not of the kind of the module."""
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
    return _Tower(x, nodes, symbols, etas, parts, handle_first, conds), g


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
    """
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
        tower, g = found
        g, classes = _square_root_classes(tower.etas, g, x)
        degree = _degree(list(tower.etas) + [g], x)
        if degree is None:
            raise _Refused("the field of the radicals of %s may have constants other than the rationals" % (f,))
        if degree > MAX_DEGREE:
            raise _Refused("the field of the radicals of %s has degree %d" % (f, degree))
        sigmas = [c.symbol for c in classes]
        polynomial = _polynomial_in(g, tower.symbols + sigmas, x)
        if polynomial is None:
            return None
        components = _components(polynomial, len(tower.symbols), classes)
        answers: list[Expr] = []
        rests: list[Expr] = []
        for signs, component in sorted(components.items()):
            q, h = tower.integrate(len(tower.nodes), component, [])
            factor = mul(*[c.value for c, k in zip(classes, signs) if k])
            answers.append(mul(factor, tower.expr(q)))
            if h:
                rests.append(mul(factor, tower.expr(h)))
    except (_Refused, NotImplementedError):
        return None
    ans = add(*answers)
    if not rests:
        return ans, _ZERO
    if len(rests) > 1:
        # sigma_1*h_1 + sigma_2*h_2 may be elementary where the locally
        # constant sigmas take some of their values: not decided
        return None
    if ans == _ZERO:
        return _ZERO, NonElementaryIntegral(f, x)
    return ans, NonElementaryIntegral(rests[0], x)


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


class _SquareRootClass:
    """A square root ``sqrt(B)`` of the integrand which is a product of
    others: ``sqrt(B) == sigma*r*prod(sqrt(B_i))`` with ``r`` rational and
    ``sigma`` (the ``symbol``, the expression ``value``) locally constant,
    ``sigma**2 == square`` a rational number."""

    def __init__(self, symbol: Dummy, value: Expr, square: Expr) -> None:
        self.symbol: Final[Dummy] = symbol
        self.value: Final[Expr] = value
        self.square: Final[Expr] = square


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


def _square_root_classes(etas: Sequence[Expr], g: Expr, x: Symbol) -> tuple[Expr, list[_SquareRootClass]]:
    """``g`` with every square root of a rational function which is a
    product of the others (up to a rational function and a constant)
    written ``sigma*r*prod(sqrt(B_i))``, ``sigma`` a locally constant
    symbol (``sqrt(x**2 - 1)`` next to ``sqrt(x - 1)`` and ``sqrt(x +
    1)``: the curve algorithm needs independent radicals). The square
    roots of the derivatives come first, so that these are not rewritten
    (``_Refused`` when they depend on each other). Unchanged when the
    radicals are not all square roots of rational functions."""
    bases: list[Expr] = []
    for expression in list(etas) + [g]:
        for radical in smaller_first(_radicals(expression, x)):
            if not isinstance(radical, Pow) or not isinstance(radical.exp, Rational) or radical.exp.q != 2:
                return g, []
            if radical.base.is_rational_function(x) is not True:
                return g, []
            if radical.base not in bases:
                bases.append(radical.base)
    eta_bases = {radical.base for eta in etas for radical in _radicals(eta, x) if isinstance(radical, Pow)}
    data: list[tuple[Expr, dict[Expr, int]]] = []
    for base in bases:
        found = _odd_factors(base, x)
        if found is None:
            return g, []
        data.append(found)
    # Gaussian elimination over GF(2) on the sets of the factors of odd
    # multiplicity, each pivot in its own vector only
    basis: list[tuple[Expr, set[Expr], set[int]]] = []
    independent: list[int] = []
    rule: dict[Basic, Basic] = {}
    classes: list[_SquareRootClass] = []
    for index, (base, (c, exponents)) in enumerate(zip(bases, data)):
        odd = {p for p, e in exponents.items() if e % 2}
        combination: set[int] = set()
        for pivot, vector, used in basis:
            if pivot in odd:
                odd ^= vector
                combination ^= used
        if odd:
            pivot = smaller_first(odd)[0]
            for _, vector, used in basis:
                if pivot in vector:
                    vector ^= odd
                    used ^= combination | {index}
            basis.append((pivot, odd, combination | {index}))
            independent.append(index)
            continue
        if base in eta_bases:
            raise _Refused("the square roots of the derivatives %s are dependent" % (list(etas),))
        # base == square*r**2*prod(bases[i] for i in combination)
        square: Expr = c
        rest = dict(exponents)
        for i in combination:
            square = mul(square, pow(data[i][0], Integer(-1)))
            for factor, multiplicity in data[i][1].items():
                rest[factor] = rest.get(factor, 0) - multiplicity
        r = mul(*[pow(factor, Integer(multiplicity // 2)) for factor, multiplicity in rest.items() if multiplicity])
        sigma = Dummy('sigma')
        others = [bases[i] for i in sorted(combination)]
        value = mul(pow(base, Rational(1, 2)), pow(r, Integer(-1)),
                    *[pow(b, Rational(-1, 2)) for b in others])
        classes.append(_SquareRootClass(sigma, value, square))
        for atom in g.atoms(Pow):
            # only the powers base**(k/2) with k odd: an integer power of
            # the radicand (its square (x**2 - 1)**(-2) next to sqrt(x**2 -
            # 1)) is a rational function and stays as it is (Integer is a
            # Rational: its exponent p is not a number of halves)
            if (isinstance(atom, Pow) and atom.base == base and isinstance(atom.exp, Rational)
                    and atom.exp.q == 2):
                # sigma**k == sigma**(k % 2)*square**((k - k % 2)/2): no
                # negative powers of sigma
                k = atom.exp.p
                rule[atom] = mul(pow(sigma, Integer(k % 2)), pow(square, Integer((k - k % 2) // 2)),
                                 pow(r, Integer(k)), *[pow(b, Rational(k, 2)) for b in others])
    if not rule:
        return g, []
    return as_expr(g._xreplace_evaluated(rule)), classes


def _components(p: _Polynomial, k: int, classes: Sequence[_SquareRootClass]) -> dict[tuple[int, ...], _Polynomial]:
    """The polynomial in the functions (the first ``k`` exponents) and the
    sigmas as its components ``sigma**S``, ``S`` a vector of zeros and
    ones (``sigma**2 == square``)."""
    components: dict[tuple[int, ...], _Polynomial] = {}
    for exponents, c in p.items():
        signs = tuple(e % 2 for e in exponents[k:])
        factor = mul(c, *[pow(cl.square, Integer(e // 2)) for cl, e in zip(classes, exponents[k:])])
        part = components.setdefault(signs, {})
        merged = _add(part, {exponents[:k]: factor})
        part.clear()
        part.update(merged)
    return {signs: part for signs, part in components.items() if part}
