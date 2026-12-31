r"""Integration in elementary functions and dilogarithms over a tower of
logarithms of rational functions: Baddoura's theorem as a decision
procedure.

The theorem
===========

Let ``F`` be a differential field of characteristic zero and ``E`` a
*transcendental dilogarithmic-elementary* extension of ``F`` with the same
constants: a tower of exponentials, logarithms and dilogarithms
``Li2(g)`` (``Li2(g)' == -log(1 - g)*g'/g``, with ``log(1 - g)`` in the
field below), none of them algebraic over the field below.  Baddoura
[Baddoura]_ proved that an antiderivative in ``E`` of an element of ``F``
has the form ``w + Sum(c_i*D(g_i)) + Sum(s_j*log(v_j))``; Kaur and
Srinivasan [KS]_ (Theorem 1.1) made it a criterion: ``f`` in ``F`` has an
antiderivative in such an ``E`` if and only if

.. math::

    f = \sum_i r_i \frac{g_i'}{g_i} + w', \qquad
    r_i' = c_i \frac{(1 - g_i)'}{1 - g_i} + \sum_j c_{ij} \frac{g_j'}{g_j}

with ``r_i, w`` in ``F``, ``g_i`` in ``F \ {0, 1}`` and constants ``c_i``,
``c_ij == c_ji``; the antiderivative is then ``w - Sum(c_i*Li2(g_i)) +
Sum(c_ij*log(g_i)*log(g_j))/2 + Sum(e_i*log(g_i))``.

The tower handled here
======================

``F == C(x)(t_1, ..., t_n)`` where every ``t_k`` is a logarithm
``log(a_k)``, an arc-tangent ``atan(b_k)``, ``acot(b_k)``, or an inverse
hyperbolic tangent ``atanh(b_k)``, ``acoth(b_k)`` of a rational function
of ``x`` (so that ``eta_k == t_k'`` is a rational function with simple
poles, vanishing at infinity: a combination of logarithmic derivatives
over the algebraic closure ``C`` of the coefficients), the ``eta_k``
linearly independent (then the ``t_k`` are algebraically independent and
add no constant, by the theorem of Kolchin and Ostrowski), and an integrand
``f`` *polynomial* in the ``t_k``.  Then, with ``V0`` the space of the
rational functions with simple poles which vanish at infinity:

1. every ``r_i`` of the criterion is ``Sum(d_ik*t_k) + e_i`` with constants
   ``d_ik, e_i`` (``r_i'`` is a sum of logarithmic derivatives: it has no
   pole at a polynomial of positive degree in the ``t_k``, none of which
   divides its derivative, so ``r_i`` is a polynomial whose derivative lies
   in ``C(x)``, and the ``t_k`` are independent);
2. ``w`` is a polynomial in the ``t_k`` (a pole of order ``m`` of ``w`` at
   an irreducible polynomial ``p`` would give ``w'`` a pole of order ``m +
   1``, which ``f`` and the ``r_i*g_i'/g_i`` do not have) and ``Sum(r_i*g_i'/g_i)``
   is ``Sum(t_k*G_k) + G_0`` with ``G_k, G_0`` in ``V0`` (an irreducible
   factor of positive degree of a ``g_i`` must divide an affine form with
   constant coefficients);
3. conversely every ``t_k*G_k`` with ``G_k`` in ``V0`` has an
   antiderivative in logarithms and dilogarithms over ``C`` (partial
   fractions and ``Li2``, below).

So ``f`` has an antiderivative in elementary functions and dilogarithms if
and only if there is a polynomial ``w`` in the ``t_k`` with ``f - w'`` of
degree at most 1 in the ``t_k``, with coefficients in ``V0`` (those of
degree 1) and ``C(x)`` (degree 0, which every rational function is, up to a
derivative).  With ``d`` the degree of ``f``, ``w`` has degree at most ``d
+ 1``, its coefficients of degree ``d + 1`` are constants, and for every
monomial ``T**m`` of degree ``s >= 2`` the coefficient of ``w'``

.. math::

    w_m' + \sum_k (m_k + 1)\, w_{m + e_k}\, \eta_k = f_m

must hold exactly: ``f_m - Sum((m_k + 1)*w_{m + e_k}*eta_k)`` must have a
rational antiderivative, that is no residue.  The ``w`` of degree ``s +
1`` are known up to constants, and the residues are linear in them:
degree by degree from ``d`` down to 2 a linear system over the field of the
coefficients decides whether the constants exist (:func:`dilog_integrate`
says which degree fails: the integral then needs a polylogarithm of
higher order, ``Li3(x)`` for ``log(1 - x)**2/x``).  The coefficients of
degree 1 and 0 are Hermite reductions: the simple parts are the ``G_k``
and ``G_0``.

The weight-one part
===================

``Integral(t_k*G_k)`` is written by partial fractions of ``G_k`` over the
field of the coefficients, ``t_k`` as a combination of logarithms
(``atan(b) == I*(log(1 - I*b) - log(1 + I*b))/2``, ``atanh(b) ==
(log(1 + b) - log(1 - b))/2``, ``acot(b) == atan(1/b)``, ``acoth(b) ==
atanh(1/b)``, identities of the principal branches) and, for a logarithm
``log(A)`` and a part ``lambda*g'/g`` of ``G_k``:

* ``log(c)*Integral(G) - lambda*Li2(1 - A/c)`` when ``A - c`` is a
  constant multiple of a power of ``g`` for a positive constant ``c``
  (``-Li2(-x**2)/2`` for ``log(x**2 + 1)/x``, ``log(A) == log(c) +
  log(A/c)`` exactly for ``c > 0``);
* for a pole ``beta`` and a linear ``A`` with ``c == A(beta)``:
  ``log(A)**2/2`` (``c == 0``), ``log(c)*log(x - beta) - Li2(1 - A/c)``
  (``c > 0``), ``log(A)*log(1 - A/c) + Li2(A/c)`` (otherwise);
* otherwise by parts with the linear factors ``(x - alpha)**e`` of ``A``:
  ``log(A)*log(x - beta) - Sum(e*Integral(log(x - beta)/(x - alpha)))``.

Each of these is an identity between derivatives at every point where the
functions are analytic (``Li2(u)' == -log(1 - u)*u'/u`` with the same
principal ``log(1 - u)`` as the formula's): no branch is chosen.  The
logarithms ``log(1 - I*X)`` and ``log(1 + I*X)`` of the arc-tangents are
put back together as ``log(1 + X**2)`` and ``atan(X)`` and the
dilogarithms ``Li2(I*X) + Li2(-I*X)`` as ``Li2(-X**2)/2`` (identities of
the principal branches on the whole plane).  Every answer is checked
numerically (its derivative at real points of both signs and at complex
points) before it is returned.

Behaviour decisions (also in ``docs/conventions.md``): an answer is
returned only when the roots it needs are found in radicals (degree 2,
binomials); otherwise :func:`dilog_integrate` says that an antiderivative
*exists* (``expressible == True``) without giving it.  A proof that none
exists is given only for rational coefficients: with parameters, radicals
or other constants (``pi``, ``log(2)``) the linear system is solved over a
field where they are independent indeterminates (a relation between
radicals may be missed), and its verdict is only generic; such inputs are
``expressible == None`` when the system fails.  The proof is the theorem above, for *transcendental*
extensions (Hebisch [Hebisch]_ extends Baddoura's principle to algebraic
ones, with arguments algebraic over ``F``, which this module does not
decide).  The integrand must be a polynomial in the functions; logarithms
of logarithms, exponentials and radicals are refused (``None``).

This module is original code (no part of it is ported from SymPy).

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import log, atan
>>> from sympy_extras.integrals.risch.polylogarithms import dilog_antiderivative, dilog_integrate
>>> x = symbols('x')
>>> dilog_antiderivative(log(x)/(1 - x), x)
polylog(2, 1 - x)
>>> dilog_antiderivative(log(x**2 + 1)/x, x)
-polylog(2, -x**2)/2
>>> dilog_antiderivative(atan(x)/x, x)
I*polylog(2, -I*x)/2 - I*polylog(2, I*x)/2
>>> decision = dilog_integrate(log(1 - x)**2/x, x)
>>> decision.expressible
False

References
==========

.. [Baddoura] J. Baddoura, "Integration in finite terms with elementary
   functions and dilogarithms", J. Symbolic Comput. 41 (2006), 909-942
   (and his MIT thesis, 1994): the structure theorem, p. 933.
.. [KS] Y. Kaur, V. R. Srinivasan, "Integration in finite terms:
   dilogarithmic integrals", arXiv:2104.12504 (2021), Theorem 1.1 (the
   criterion used here, and Theorem 3.3 for a model of the proofs).
.. [Hebisch] W. Hebisch, "Integration in terms of polylogarithm",
   arXiv:1810.05865 (2019), Theorem 3.3 (algebraic extensions).
.. [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
   Functions*, 2nd edition, Springer, 2005: Section 5.3 (Hermite
   reduction), Theorem 5.1.1 and Lemma 4.4.2 (primitive monomials, normal
   polynomials and the orders of the poles of a derivative).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Optional, Sequence

from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import count_ops, diff, expand
from sympy_extras.core.mul import Mul
from sympy_extras.core.numbers import Float, I, ImaginaryUnit, Integer, Number, Rational
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Log, log
from sympy_extras.functions.elementary.hyperbolic import Acoth, Atanh
from sympy_extras.functions.elementary.trigonometric import Acot, Atan, atan
from sympy_extras.functions.special.zeta_functions import PolyLog, polylog
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly, cancel, factor_list
from sympy_extras.simplify.radsimp import fraction, radsimp
from .rationaltools import polynomial_part, ratint, ratint_ratpart

__all__ = ['DilogDecision', 'dilog_integrate', 'dilog_antiderivative', 'PolylogDecision', 'polylog_integrate',
           'polylog_antiderivative']

#: an exponent vector of a monomial in the functions ``t_k``
Monomial = tuple[int, ...]

#: the functions of the tower: logarithms and inverse tangents of rational functions
_FUNCTIONS: Final[tuple[type[Basic], ...]] = (Log, Atan, Acot, Atanh, Acoth)

#: the largest number of operations of a root written out in radicals
_MAX_ROOT_OPS: Final[int] = 40

#: the tolerance of the numerical check, relative to the size of the integrand
_TOLERANCE: Final[float] = 1e-9

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)
_HALF: Final[Expr] = Rational(1, 2)


@dataclass(frozen=True)
class DilogDecision:
    """The decision of :func:`dilog_integrate`.

    ``expressible`` is ``True`` when ``f`` has an antiderivative in
    elementary functions and dilogarithms (``antiderivative`` is one, or
    ``None`` when the roots it needs are not written out), ``False`` when it
    is proved that it has none (``reason`` names the theorem and the
    obstruction), ``None`` when the integrand is outside the class decided
    here (``reason`` says why)."""
    antiderivative: Optional[Expr]
    expressible: Optional[bool]
    reason: str


class _OutOfScope(Exception):
    """The integrand is not in the class of the module (the message says why)."""


@dataclass(frozen=True)
class _Generator:
    """A function ``t`` of the tower: its node in the integrand, the dummy
    standing for it, its derivative (a rational function of ``x``) and its
    expression ``Sum(sigma*log(A))`` as logarithms."""
    node: Expr
    symbol: Symbol
    derivative: Expr
    logarithms: tuple[tuple[Expr, Expr], ...]


@dataclass(frozen=True)
class _Reduction:
    """``f == w' + Sum(t_k*G_k) + G_0``: ``w`` by the coefficients of its
    monomials (rational functions), the simple parts ``G_k`` and ``G_0``."""
    w: dict[Monomial, Expr]
    weights: list[Expr]
    remainder: Expr


@dataclass(frozen=True)
class _Obstruction:
    """No polynomial ``w`` exists: the coefficients of the degree ``level``
    of ``w'`` cannot all be derivatives of rational functions."""
    level: int
    monomials: list[Monomial]


# ---------------------------------------------------------------------
# the tower

def _argument(node: Expr) -> Expr:
    argument = node.args[0]
    if not isinstance(argument, Expr):
        raise _OutOfScope('the argument of %s is not an expression' % node)
    return argument


def _logarithms(node: Expr, a: Expr) -> tuple[tuple[Expr, Expr], ...]:
    """``node`` as ``Sum(sigma*log(A))``: identities of the principal
    branches (``atan(z) == I*(log(1 - I*z) - log(1 + I*z))/2``, ``atanh(z)
    == (log(1 + z) - log(1 - z))/2``, ``acot(z) == atan(1/z)``, ``acoth(z)
    == atanh(1/z)``)."""
    if isinstance(node, Log):
        return ((_ONE, a),)
    if isinstance(node, (Atan, Acot)):
        b = a if isinstance(node, Atan) else 1 / a
        return ((I / 2, cancel(1 - I * b)), (-I / 2, cancel(1 + I * b)))
    b = a if isinstance(node, Atanh) else 1 / a
    return ((_HALF, cancel(1 + b)), (-_HALF, cancel(1 - b)))


def _generators(f: Expr, x: Symbol) -> list[_Generator]:
    """The functions of the tower in ``f``, in a fixed order."""
    nodes: list[Expr] = []
    for node in preorder_traversal(f):
        if isinstance(node, _FUNCTIONS) and isinstance(node, Expr) and node.has(x) and node not in nodes:
            nodes.append(node)
    generators: list[_Generator] = []
    for index, node in enumerate(nodes):
        a = _argument(node)
        if not a.is_rational_function(x) or a.has(*_FUNCTIONS):
            raise _OutOfScope('%s is not a function of a rational function of %s' % (node, x))
        derivative = cancel(diff(node, x))
        if not derivative.is_rational_function(x):
            raise _OutOfScope('the derivative of %s is not rational' % node)
        generators.append(_Generator(node, Dummy('t%d' % index), derivative, _logarithms(node, a)))
    return generators


def _polynomial(f: Expr, x: Symbol, generators: Sequence[_Generator]) -> dict[Monomial, Expr]:
    """``f`` as a polynomial in the dummies of the generators, with
    rational functions of ``x`` as coefficients."""
    replaced = f.xreplace({g.node: g.symbol for g in generators})
    symbols = [g.symbol for g in generators]
    if not replaced.is_polynomial(*symbols):
        raise _OutOfScope('the integrand is not a polynomial in %s' % ', '.join(str(g.node) for g in generators))
    try:
        p = Poly(expand(replaced), *symbols)
    except (BasePolynomialError, ValueError, TypeError) as error:
        raise _OutOfScope('the integrand is not a polynomial in the functions (%s)' % error)
    coefficients: dict[Monomial, Expr] = {}
    for monomial, coefficient in p.terms():
        c = cancel(coefficient)
        if not c.is_rational_function(x):
            raise _OutOfScope('the coefficient %s is not a rational function of %s' % (c, x))
        if c != 0:
            coefficients[tuple(monomial)] = c
    return coefficients


def _rational(e: Basic, x: Symbol) -> bool:
    """Whether ``e`` is a rational function of ``x`` with rational
    coefficients: a linear system over ``QQ(x)`` is solved exactly by
    :func:`cancel`, which may miss a relation between radicals (a pivot
    which is zero), so only these systems give proofs."""
    for node in preorder_traversal(e):
        if isinstance(node, Rational) or node == x or isinstance(node, (Add, Mul)):
            continue
        if isinstance(node, Pow) and isinstance(node.exp, Integer):
            continue
        return False
    return True


# ---------------------------------------------------------------------
# rational functions over the field of the coefficients

def _hermite(h: Expr, x: Symbol) -> tuple[Expr, Expr]:
    """``h == R' + B``: ``R`` rational, ``B`` proper with a square-free
    denominator (Hermite's reduction [Bronstein]_ 2.2, the polynomial part
    integrated)."""
    h = cancel(h)
    if h == 0:
        return _ZERO, _ZERO
    numerator, denominator = fraction(h)
    if not denominator.has(x):
        integral, _ = polynomial_part(numerator, denominator, x)
        return integral, _ZERO
    integral, remainder = polynomial_part(numerator, denominator, x)
    if remainder == 0:
        return integral, _ZERO
    A, B = ratint_ratpart(remainder, denominator, x)
    return cancel(integral + A), cancel(B)


def _common_numerators(fs: Sequence[Expr], x: Symbol) -> list[list[Expr]]:
    """The coefficient lists (lowest degree first) of the numerators of the
    ``fs`` over a common denominator."""
    pairs = [fraction(cancel(f)) for f in fs]
    denominator = Poly(_ONE, x)
    for _, d in pairs:
        denominator = denominator.lcm(Poly(d, x))
    common = denominator.as_expr()
    numerators: list[list[Expr]] = []
    for n, d in pairs:
        p = Poly(cancel(n * common / d), x)
        numerators.append(list(reversed(p.all_coeffs())))
    return numerators


def _solve(rows: list[list[Expr]], rhs: list[Expr], unknowns: int) -> Optional[list[Expr]]:
    """A solution of ``Sum(rows[i][j]*u_j) == rhs[i]`` over the field of the
    coefficients (the free unknowns 0), ``None`` when there is none."""
    matrix = [[cancel(c) for c in row] + [cancel(b)] for row, b in zip(rows, rhs)]
    pivots: list[int] = []
    r = 0
    for column in range(unknowns):
        pivot = next((i for i in range(r, len(matrix)) if matrix[i][column] != 0), None)
        if pivot is None:
            continue
        matrix[r], matrix[pivot] = matrix[pivot], matrix[r]
        lead = matrix[r][column]
        matrix[r] = [cancel(c / lead) for c in matrix[r]]
        for i in range(len(matrix)):
            if i != r and matrix[i][column] != 0:
                factor = matrix[i][column]
                matrix[i] = [cancel(c - factor * p) for c, p in zip(matrix[i], matrix[r])]
        pivots.append(column)
        r += 1
    if any(row[-1] != 0 for row in matrix[r:]):
        return None
    solution = [_ZERO] * unknowns
    for i, column in enumerate(pivots):
        solution[column] = matrix[i][-1]
    return solution


def _independent(derivatives: Sequence[Expr], x: Symbol) -> bool:
    """Whether the rational functions are linearly independent over the
    constants."""
    numerators = _common_numerators(derivatives, x)
    size = max(len(n) for n in numerators)
    # the vectors of coefficients, reduced one after the other against the
    # earlier ones: a vector reduced to zero is a combination of them
    basis: list[tuple[int, list[Expr]]] = []
    for n in numerators:
        vector = [cancel(c) for c in n + [_ZERO] * (size - len(n))]
        for column, reduced in basis:
            if vector[column] != 0:
                factor = cancel(vector[column] / reduced[column])
                vector = [cancel(c - factor * r) for c, r in zip(vector, reduced)]
        pivot = next((j for j, c in enumerate(vector) if c != 0), None)
        if pivot is None:
            return False
        basis.append((pivot, vector))
    return True


# ---------------------------------------------------------------------
# the reduction of the polynomial part

def _monomials(n: int, degree: int) -> list[Monomial]:
    """The exponent vectors of ``n`` variables of total degree ``degree``."""
    if n == 1:
        return [(degree,)]
    found: list[Monomial] = []
    for first in range(degree, -1, -1):
        for rest in _monomials(n - 1, degree - first):
            found.append((first,) + rest)
    return found


def _shifted(m: Monomial, k: int) -> Monomial:
    return tuple(e + 1 if i == k else e for i, e in enumerate(m))


def _reduce(f: dict[Monomial, Expr], derivatives: Sequence[Expr], x: Symbol) -> _Reduction | _Obstruction:
    """The polynomial ``w`` of the module docstring, degree by degree from the
    top, or the degree at which the constants of integration have no value."""
    n = len(derivatives)
    d = max(sum(m) for m in f)
    w: dict[Monomial, Expr] = {}
    for s in range(d, 1, -1):
        upper = _monomials(n, s + 1)
        index = {m: i for i, m in enumerate(upper)}
        rows: list[list[Expr]] = []
        rhs: list[Expr] = []
        rational: dict[Monomial, Expr] = {}
        for m in _monomials(n, s):
            h = f.get(m, _ZERO)
            for k in range(n):
                h = h - (m[k] + 1) * w.get(_shifted(m, k), _ZERO) * derivatives[k]
            R, B = _hermite(h, x)
            rational[m] = R
            # B - Sum((m_k + 1)*nu_{m + e_k}*eta_k) == 0, coefficient by coefficient
            numerators = _common_numerators([B] + list(derivatives), x)
            size = max(len(c) for c in numerators)
            for j in range(size):
                row = [_ZERO] * len(upper)
                for k in range(n):
                    coefficients = numerators[k + 1]
                    if j < len(coefficients):
                        row[index[_shifted(m, k)]] = row[index[_shifted(m, k)]] + (m[k] + 1) * coefficients[j]
                rows.append(row)
                rhs.append(numerators[0][j] if j < len(numerators[0]) else _ZERO)
        solution = _solve(rows, rhs, len(upper))
        if solution is None:
            return _Obstruction(s, _monomials(n, s))
        for m, value in zip(upper, solution):
            if value != 0:
                w[m] = cancel(w.get(m, _ZERO) + value)
        for m, R in rational.items():
            if R != 0:
                w[m] = R
    weights: list[Expr] = []
    for k in range(n):
        m = tuple(1 if i == k else 0 for i in range(n))
        h = f.get(m, _ZERO)
        for j in range(n):
            h = h - (m[j] + 1) * w.get(_shifted(m, j), _ZERO) * derivatives[j]
        R, B = _hermite(h, x)
        if R != 0:
            w[m] = R
        weights.append(B)
    zero = tuple(0 for _ in range(n))
    h = f.get(zero, _ZERO)
    for k in range(n):
        h = h - w.get(tuple(1 if i == k else 0 for i in range(n)), _ZERO) * derivatives[k]
    R, B = _hermite(h, x)
    if R != 0:
        w[zero] = R
    return _Reduction(w, weights, B)


# ---------------------------------------------------------------------
# the weight-one part: Integral(log(A)*G) for G with simple poles

def _number(c: Expr) -> Expr:
    """An algebraic number in a simpler form."""
    c = expand(c)
    if c.has(Pow):
        c = expand(radsimp(c))
    return cancel(c)


def _at(e: Expr, x: Symbol, point: Expr) -> Expr:
    return _number(e.xreplace({x: point}))


def _without_i(e: Expr) -> tuple[Expr, Symbol]:
    """``e`` with ``I`` replaced by a dummy (the polynomials of the core have
    no domain of Gaussian numbers), and the dummy."""
    i = Dummy('i')
    rule: dict[Expr, Expr] = {I: i}
    return e.xreplace(rule), i


def _degree(e: Expr, x: Symbol) -> Optional[int]:
    """The degree in ``x`` of a polynomial whose coefficients may have
    ``I``; ``None`` for a non-polynomial."""
    plain, _ = _without_i(cancel(e))
    if not plain.is_polynomial(x):
        return None
    try:
        return Poly(expand(plain), x).degree()
    except (BasePolynomialError, ValueError, TypeError):
        return None


def _roots(q: Expr, x: Symbol) -> Optional[list[Expr]]:
    """The roots of the square-free polynomial ``q`` written in radicals,
    ``None`` when they are not found or too large."""
    try:
        p = Poly(q, x)
    except (BasePolynomialError, ValueError, TypeError):
        return None
    if p.degree() == 1:
        coefficients = p.all_coeffs()
        return [cancel(-coefficients[1] / coefficients[0])]
    try:
        found = roots(p)
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
        return None
    if not isinstance(found, dict) or sum(found.values()) != p.degree():
        return None
    values = [_number(r) for r in found]
    for r in values:
        size = count_ops(r)
        if not isinstance(size, Integer) or int(size) > _MAX_ROOT_OPS:
            return None
    return values


def _polynomial_roots(P: Expr, x: Symbol) -> Optional[list[tuple[Expr, int]]]:
    """The roots of the polynomial ``P`` (whose coefficients may have ``I``)
    with their multiplicities, ``None`` when one is not found: a polynomial
    with ``I`` through the real ``P*conjugate(P)``, whose roots are tried."""
    if not P.has(x):
        return []
    found: list[tuple[Expr, int]] = []
    conjugation: dict[Expr, Expr] = {I: -I}
    plain = P if not P.has(I) else expand(P * P.xreplace(conjugation))
    _, factors = factor_list(plain, x)
    for factor, power in factors:
        if not factor.has(x) or not isinstance(power, Integer):
            continue
        multiplicity = int(power)
        values = _roots(factor, x)
        if values is None:
            return None
        for alpha in values:
            if not P.has(I):
                found.append((alpha, multiplicity))
                continue
            order = 0
            derivative = P
            while _at(derivative, x, alpha) == 0:
                order += 1
                derivative = diff(derivative, x)
            if order:
                found.append((alpha, order))
    return found


def _linear_factors(A: Expr, x: Symbol) -> Optional[list[tuple[Expr, int]]]:
    """The roots ``alpha`` of ``A`` and its poles with their orders ``e``
    (negative for poles): ``A == lambda*Product((x - alpha)**e)``; ``None``
    when a root is not found."""
    numerator, denominator = fraction(cancel(A))
    zeros = _polynomial_roots(numerator, x)
    poles = _polynomial_roots(denominator, x)
    if zeros is None or poles is None:
        return None
    return zeros + [(alpha, -e) for alpha, e in poles]


def _affine(k: Expr, m: Expr, x: Symbol) -> Expr:
    """``k*x + m`` with the numbers simplified."""
    return _number(k) * x + _number(m)


def _integral_log_linear(beta: Expr, alpha: Expr, x: Symbol) -> Expr:
    """``Integral(log(x - beta)/(x - alpha), x)`` (by the identity of
    :func:`_pole`, ``L == x - beta`` linear)."""
    if _number(alpha - beta) == 0:
        return log(x - beta)**2 / 2
    k = _number(1 / (alpha - beta))
    u = _affine(k, -beta * k, x)
    return log(x - beta) * log(_affine(-k, 1 + beta * k, x)) + polylog(2, u)


def _pole(A: Expr, beta: Expr, x: Symbol) -> Optional[Expr]:
    """``Integral(log(A)/(x - beta), x)``, an identity of derivatives at every
    point where the functions are analytic; ``None`` when ``A`` is not
    linear and its roots are not found."""
    c = _at(A, x, beta)
    degree = _degree(A, x)
    if degree == 1:
        if c == 0:
            return log(A)**2 / 2
        slope, constant = _number(diff(A, x)), _at(A, x, _ZERO)
        if c.is_positive is True:
            # log(A) == log(c) + log(A/c) for c > 0, and
            # Li2(1 - A/c)' == -log(A/c)/(x - beta)
            return log(c) * log(x - beta) - polylog(2, _affine(-slope / c, 1 - constant / c, x))
        # L == A, u == A/c, 1 - u == -(A - c)/c: the first and the last terms
        # of the derivative cancel, the middle one is log(A)/(x - beta)
        return log(A) * log(_affine(-slope / c, 1 - constant / c, x)) + polylog(2, _affine(slope / c, constant / c, x))
    if degree is not None and c != 0 and c.is_positive is True:
        # A - c == kappa*(x - beta)**n: log(c)*log(x - beta) - Li2(1 - A/c)/n
        n = degree
        if cancel(diff(A, x) * (x - beta) - n * (A - c)) == 0:
            return log(c) * log(x - beta) - polylog(2, cancel(1 - A / c)) / n
    factors = _linear_factors(A, x)
    if factors is None:
        return None
    # by parts: log(A)*log(x - beta) - Sum(e*Integral(log(x - beta)/(x - alpha)))
    total: Expr = log(A) * log(x - beta)
    for alpha, e in factors:
        total = total - e * _integral_log_linear(beta, alpha, x)
    return total


def _at_infinity(A: Expr, x: Symbol) -> Optional[Expr]:
    """The finite value of the rational function ``A`` at infinity, ``None``
    when it has a pole there."""
    numerator, denominator = fraction(cancel(A))
    p, q = _degree(numerator, x), _degree(denominator, x)
    if p is None or q is None or p > q:
        return None
    if p < q:
        return _ZERO
    return _number(_leading(numerator, x, p) / _leading(denominator, x, q))


def _leading(P: Expr, x: Symbol, degree: int) -> Expr:
    """The coefficient of ``x**degree`` in the polynomial ``P``."""
    for _ in range(degree):
        P = diff(P, x)
    total: Expr = P
    for k in range(2, degree + 1):
        total = total / k
    return _number(total)


def _orbit(A: Expr, numerator: Expr, q: Expr, x: Symbol) -> Optional[Expr]:
    """``Integral(log(A)*numerator/q, x)`` for an irreducible ``q`` when
    ``numerator/q == lambda*(A - c)'/(A - c)`` with a positive constant
    ``c``: ``log(c)*Integral(numerator/q) - lambda*Li2(1 - A/c)``, as
    ``Li2(1 - A/c)' == -log(A/c)*(A - c)'/(A - c)`` and ``log(A) == log(c) +
    log(A/c)``. The candidates for ``c`` are the value of ``A`` at the roots
    of ``q`` (when it is one constant) and at infinity."""
    candidates: list[Expr] = []
    if _degree(q, x) == 1:
        beta = _roots(q, x)
        if beta is not None and not _number(fraction(cancel(A))[1].xreplace({x: beta[0]})) == 0:
            candidates.append(_at(A, x, beta[0]))
    elif _degree(A, x) is not None:
        plain, i = _without_i(cancel(A))
        try:
            remainder = Poly(expand(plain), x).rem(Poly(q, x)).as_expr()
        except (BasePolynomialError, ValueError, TypeError):
            remainder = x
        if not remainder.has(x):
            candidates.append(_number(remainder.xreplace({i: I})))
    infinity = _at_infinity(A, x)
    if infinity is not None:
        candidates.append(infinity)
    G = cancel(numerator / q)
    dA = diff(A, x)
    for c in candidates:
        if c == 0 or c.is_positive is not True:
            continue
        ratio = cancel(G * (A - c) / dA)
        if ratio.has(x):
            continue
        return log(c) * ratint(G, x) - ratio * polylog(2, cancel(1 - A / c))
    return None


def _weight_one(A: Expr, G: Expr, x: Symbol) -> Optional[Expr]:
    """``Integral(log(A)*G, x)`` for ``G`` with simple poles, vanishing at
    infinity; ``None`` when a root is not found."""
    from sympy_extras.integrals.logarithmic import partial_fraction_terms
    terms = partial_fraction_terms(G, x)
    if terms is None:
        return None
    total: Expr = _ZERO
    for numerator, q, k in terms:
        if k != 1:
            return None
        nice = _orbit(A, numerator, q, x)
        if nice is not None:
            total = total + nice
            continue
        betas = _roots(q, x)
        if betas is None:
            return None
        dq = diff(q, x)
        for beta in betas:
            residue = _number(numerator.xreplace({x: beta}) / dq.xreplace({x: beta}))
            piece = _pole(A, beta, x)
            if piece is None:
                return None
            total = total + residue * piece
    return total


# ---------------------------------------------------------------------
# real forms

def _split_i(e: Expr) -> Optional[tuple[Expr, Expr]]:
    """``e == r + I*s`` with ``r, s`` free of ``I`` (``e`` linear in ``I``)."""
    rule: dict[Expr, Expr] = {I: _ZERO}
    r = e.xreplace(rule)
    s = cancel((e - r) / I)
    if r.has(I) or s.has(I):
        return None
    return cancel(r), s


def _real_forms(F: Expr) -> Expr:
    """``c1*R*log(1 - I*X) + c2*R*log(1 + I*X)`` as ``(c1 + c2)/2*R*log(1 +
    X**2) - I*(c1 - c2)*R*atan(X)`` and ``c1*Li2(I*X) + c2*Li2(-I*X)`` as
    ``(c1 + c2)/4*Li2(-X**2) + (c1 - c2)/2*(Li2(I*X) - Li2(-I*X))``:
    identities of the principal branches at every point (the arguments of
    ``1 - I*X`` and ``1 + I*X`` add up to one in ``(-pi, pi)``, and ``Li2(z) +
    Li2(-z) == Li2(z**2)/2`` off the cuts of the three, a connected set)."""
    logs: dict[tuple[Expr, Expr], list[Expr]] = {}
    dilogs: dict[Expr, list[Expr]] = {}
    rest: list[Expr] = []
    for term in Add.make_args(expand(F)):
        factors = Mul.make_args(term)
        coefficient: Expr = _ONE
        others: Expr = _ONE
        logarithm: Optional[tuple[Expr, int]] = None
        dilogarithm: Optional[tuple[Expr, int]] = None
        for factor in factors:
            if isinstance(factor, (Number, ImaginaryUnit)):
                coefficient = coefficient * factor
                continue
            if isinstance(factor, Log) and logarithm is None and dilogarithm is None:
                parts = _split_i(_argument(factor))
                if parts is not None and parts[0] == 1 and parts[1] != 0:
                    X = cancel(-parts[1])
                    sign = 1
                    if X.could_extract_minus_sign():
                        X, sign = cancel(-X), -1
                    logarithm = (X, sign)
                    continue
            if isinstance(factor, PolyLog) and factor.args[0] == 2 and logarithm is None and dilogarithm is None:
                z = factor.args[1]
                if isinstance(z, Expr):
                    parts = _split_i(z)
                    if parts is not None and parts[0] == 0 and parts[1] != 0:
                        X = parts[1]
                        sign = 1
                        if X.could_extract_minus_sign():
                            X, sign = cancel(-X), -1
                        dilogarithm = (X, sign)
                        continue
            others = others * factor
        if logarithm is not None and dilogarithm is None:
            pair = logs.setdefault((logarithm[0], others), [_ZERO, _ZERO])
            pair[0 if logarithm[1] == 1 else 1] += coefficient
        elif dilogarithm is not None and logarithm is None and others == 1:
            pair = dilogs.setdefault(dilogarithm[0], [_ZERO, _ZERO])
            pair[0 if dilogarithm[1] == 1 else 1] += coefficient
        else:
            rest.append(term)
    total: Expr = Add(*rest) if rest else _ZERO
    for (X, R), (c1, c2) in logs.items():
        # c1 multiplies log(1 - I*X), c2 log(1 + I*X)
        total = total + cancel((c1 + c2) / 2) * R * log(1 + X**2) - cancel(I * (c1 - c2)) * R * atan(X)
    for X, (c1, c2) in dilogs.items():
        # c1 multiplies Li2(I*X), c2 Li2(-I*X)
        k = cancel((c1 - c2) / 2)
        total = total + cancel((c1 + c2) / 4) * polylog(2, -X**2) + k * polylog(2, I * X) - k * polylog(2, -I * X)
    return total


# ---------------------------------------------------------------------
# the numerical check

#: the points of the numerical check: real ones of both signs first, then complex ones
_POINTS: Final[tuple[Expr, ...]] = (Rational(7, 5), Rational(-13, 4), Rational(3, 11), Rational(-5, 7),
                                     Rational(29, 6), Rational(2, 3) + Rational(5, 7) * I,
                                     Rational(-3, 4) + Rational(1, 3) * I, Rational(1, 5) - Rational(9, 4) * I)


def _parameter_values(e: Expr, x: Symbol, choice: int) -> dict[Symbol, Expr]:
    """Values of the parameters of ``e`` (its symbols but ``x``) for the
    numerical check, of the sign their assumptions give."""
    values: dict[Symbol, Expr] = {}
    for index, symbol in enumerate(sorted((s for s in e.free_symbols if isinstance(s, Symbol) and s != x),
                                          key=lambda s: s.name)):
        magnitude = Rational(5 + 2 * index + choice, 7 + 3 * index)
        if symbol.is_negative is True:
            values[symbol] = -magnitude
        elif symbol.is_positive is True or symbol.is_nonnegative is True or choice == 0:
            values[symbol] = magnitude
        else:
            values[symbol] = -magnitude
    return values


def _checked(F: Expr, f: Expr, x: Symbol) -> bool:
    """Whether ``F' - f`` vanishes at the points where it has a reliable
    value: two real points (of both signs when they have values) and a
    complex one, for one choice of the values of the parameters, two when
    there are parameters."""
    from sympy_extras._numeric import reliable_complex
    difference = diff(F, x) - f
    parameters = any(isinstance(s, Symbol) and s != x for s in (F + f).free_symbols)
    for choice in ((0, 1) if parameters else (0,)):
        values = _parameter_values(F + f, x, choice)
        real, complex_ = 0, 0
        for point in _POINTS:
            if point.has(I) and complex_ >= 1 or not point.has(I) and real >= 2:
                continue
            at = dict(values)
            at[x] = point
            value = reliable_complex(difference, 15, at)
            scale = reliable_complex(f, 15, at)
            if value is None or scale is None:
                continue
            if abs(value) > _TOLERANCE * (1 + abs(scale)):
                return False
            if point.has(I):
                complex_ += 1
            else:
                real += 1
        if real == 0 or complex_ == 0:
            return False
    return True


# ---------------------------------------------------------------------
# the decision

def _power(generators: Sequence[_Generator], m: Monomial) -> Expr:
    total: Expr = _ONE
    for g, e in zip(generators, m):
        if e:
            total = total * g.node**e
    return total


def _names(generators: Sequence[_Generator], m: Monomial) -> str:
    return str(_power(generators, m))


def _obstruction_reason(obstruction: _Obstruction, generators: Sequence[_Generator], degree: int) -> str:
    level = obstruction.level
    functions = ', '.join(str(g.node) for g in generators)
    monomials = ', '.join(_names(generators, m) for m in obstruction.monomials)
    return ('no antiderivative in elementary functions and dilogarithms (Baddoura 2006; Kaur and Srinivasan, '
            'Theorem 1.1, for transcendental dilogarithmic-elementary extensions): over the tower of %s it '
            'would be w plus the integral of a polynomial of degree at most 1 in them with coefficients '
            'with simple poles, w a polynomial of degree at most %d in them; the coefficients of %s in w\' '
            'must be derivatives of rational functions, and no choice of the constants of degree %d of w '
            'makes their residues vanish (the rest has weight %d, as the polylogarithm of order %d)'
            % (functions, degree + 1, monomials, level + 1, level + 1, level + 1))


def dilog_integrate(f: Expr, x: Symbol) -> DilogDecision:
    """Decide whether ``f`` has an antiderivative in elementary functions and
    dilogarithms, and give one when it has.

    ``f`` must be a polynomial in logarithms, arc-tangents and inverse
    hyperbolic tangents of rational functions of ``x`` (``log(x)``,
    ``atan(x**2 + 1)``, ``atanh(1/x)``), with rational functions of ``x``
    as coefficients; other integrands give ``expressible == None``. The
    algorithm and the theorem behind it are in the module docstring.

    Parameters
    ==========

    f : Expr
        The integrand.
    x : Symbol
        The variable of integration.

    Returns
    =======

    DilogDecision
        ``expressible`` ``True`` with an ``antiderivative`` (``None`` when
        its roots are not written out), ``False`` with the obstruction in
        ``reason``, ``None`` (outside the class, or a verdict which would
        hold only for generic values of parameters).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.risch.polylogarithms import dilog_integrate
    >>> x = symbols('x')
    >>> dilog_integrate(log(x)/(x**2 - 1), x).antiderivative
    -log(x)*log(x + 1)/2 - polylog(2, -x)/2 - polylog(2, 1 - x)/2
    >>> d = dilog_integrate(log(x)*log(1 - x)/x, x)
    >>> d.expressible, d.antiderivative
    (False, None)
    >>> dilog_integrate(log(x)**2/x, x).antiderivative
    log(x)**3/3
    """
    try:
        generators = _generators(f, x)
        if not generators:
            return DilogDecision(None, None, 'no logarithm or inverse tangent of %s' % x)
        if f.has(I) or f.has(Float):
            return DilogDecision(None, None, 'complex or floating-point coefficients are not handled')
        coefficients = _polynomial(f, x, generators)
    except _OutOfScope as error:
        return DilogDecision(None, None, str(error))
    if not coefficients:
        return DilogDecision(_ZERO, True, 'the integrand is zero')
    derivatives = [g.derivative for g in generators]
    if not _independent(derivatives, x):
        return DilogDecision(None, None, 'the functions %s are not algebraically independent'
                             % ', '.join(str(g.node) for g in generators))
    reduced = _reduce(coefficients, derivatives, x)
    if isinstance(reduced, _Obstruction):
        degree = max(sum(m) for m in coefficients)
        if all(_rational(c, x) for c in coefficients.values()) and \
                all(_rational(_argument(g.node), x) for g in generators):
            return DilogDecision(None, False, _obstruction_reason(reduced, generators, degree))
        return DilogDecision(None, None, 'for generic values of the parameters or constants: '
                             + _obstruction_reason(reduced, generators, degree))
    total: Expr = _ZERO
    for m, coefficient in reduced.w.items():
        total = total + coefficient * _power(generators, m)
    for g, G in zip(generators, reduced.weights):
        if G == 0:
            continue
        for sigma, A in g.logarithms:
            piece = _weight_one(A, G, x)
            if piece is None:
                return DilogDecision(None, True, 'an antiderivative exists (the integrand reduces to degree 1 in '
                                     'the functions), but the roots of a denominator are not written in radicals')
            total = total + sigma * piece
    if reduced.remainder != 0:
        total = total + ratint(reduced.remainder, x)
    if total.has(I):
        real = _real_forms(total)
        if _checked(real, f, x):
            return DilogDecision(real, True, 'found')
    if not _checked(total, f, x):
        return DilogDecision(None, None, 'the antiderivative found did not pass the numerical check')
    return DilogDecision(total, True, 'found')


def dilog_antiderivative(f: Expr, x: Symbol) -> Optional[Expr]:
    """An antiderivative of ``f`` in elementary functions and dilogarithms,
    ``None`` when there is none or it is not found (see
    :func:`dilog_integrate`, which tells these apart).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.risch.polylogarithms import dilog_antiderivative
    >>> x = symbols('x')
    >>> dilog_antiderivative(log(1 + x)/x, x)
    -polylog(2, -x)
    >>> dilog_antiderivative(log(1 - x)**2/x, x) is None
    True
    """
    return dilog_integrate(f, x).antiderivative


@dataclass(frozen=True)
class PolylogDecision:
    """The result of :func:`polylog_integrate`: an ``antiderivative`` in
    logarithms and polylogarithms (``None`` when none is found) and its
    ``weight``; ``dilogarithmic`` is the verdict of :func:`dilog_integrate`
    (``False`` proves that no antiderivative in elementary functions and
    dilogarithms exists, so that one found has the weight 3 at least);
    ``reason`` says what was found or what failed."""
    antiderivative: Optional[Expr]
    weight: Optional[int]
    dilogarithmic: Optional[bool]
    reason: str


def polylog_integrate(f: Expr, x: Symbol) -> PolylogDecision:
    """An antiderivative of ``f`` in elementary functions and polylogarithms:
    Baddoura's decision procedure for the dilogarithms
    (:func:`dilog_integrate`) first, then, when it proves that the weight 2
    is not enough or the integrand is outside its class (polylogarithms in
    the integrand), the search of
    :func:`~.higher_polylogarithms.higher_polylog_integrate` among the
    polylogarithms of any order of the cross-ratios of the letters.

    No verdict is given beyond the weight 2: no Liouville theorem for the
    polylogarithms of order 3 and more is known over towers of logarithms
    (Hebisch, arXiv:1810.05865, proves one for the dilogarithm and only the
    descent through exponentials for the higher orders), so an integrand
    with ``dilogarithmic == False`` and no antiderivative found is left
    undecided (see ``docs/conventions.md``).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import log, polylog
    >>> from sympy_extras.integrals.risch.polylogarithms import polylog_integrate
    >>> x = symbols('x')
    >>> d = polylog_integrate(log(x)*log(1 - x)/x, x)
    >>> d.dilogarithmic, d.weight, d.antiderivative
    (False, 3, -log(x)*polylog(2, x) + polylog(3, x))
    >>> polylog_integrate(polylog(2, x)/(1 - x), x).weight
    3
    """
    from .higher_polylogarithms import higher_polylog_integrate
    decision = dilog_integrate(f, x)
    if decision.antiderivative is not None:
        return PolylogDecision(decision.antiderivative, 2 if decision.antiderivative.has(PolyLog) else 1, True,
                               decision.reason)
    if decision.expressible is True:
        return PolylogDecision(None, None, True, decision.reason)
    higher = higher_polylog_integrate(f, x)
    if higher.antiderivative is not None:
        return PolylogDecision(higher.antiderivative, higher.weight, decision.expressible, higher.reason)
    return PolylogDecision(None, None, decision.expressible, '%s; %s' % (decision.reason, higher.reason))


def polylog_antiderivative(f: Expr, x: Symbol) -> Optional[Expr]:
    """The antiderivative of :func:`polylog_integrate`, ``None`` when none
    is found.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import log, atan
    >>> from sympy_extras.integrals.risch.polylogarithms import polylog_antiderivative
    >>> x = symbols('x')
    >>> polylog_antiderivative(log(x)**2*log(1 - x)/x, x)
    -log(x)**2*polylog(2, x) + 2*log(x)*polylog(3, x) - 2*polylog(4, x)
    """
    return polylog_integrate(f, x).antiderivative
