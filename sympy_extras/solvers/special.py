"""Second order linear equations solved by special functions: Bessel,
Whittaker (confluent hypergeometric) and Gauss hypergeometric equations
recognised through the invariant of the normal form.

The normal form `z'' = r(x) z` of `y'' + p y' + q y = 0` (`r = p^2/4 +
p'/2 - q`, `y = z e^{-\\int p/2}`) is invariant under changes of the
dependent variable; a change of the independent variable `t = \\phi(x)`
turns `z'' = R(t) z` into `w'' = [\\phi'^2 R(\\phi) - \\tfrac12 \\{\\phi, x\\}] w`
for `w(x) = z(\\phi(x)) \\phi'(x)^{-1/2}` (`\\{\\phi, x\\}` the Schwarzian
derivative). For `\\phi = a (x - c)^k` the Schwarzian is `(1 - k^2)/(2 (x -
c)^2)`, so the invariants of

* the **Bessel** equation, `R(t) = (\\nu^2 - 1/4)/t^2 - 1`, become
  `r = (k^2 \\nu^2 - 1/4)/(x - c)^2 - a^2 k^2 (x - c)^{2k - 2}`;
* the **Whittaker** equation, `R(t) = 1/4 - \\kappa/t + (\\mu^2 - 1/4)/t^2`,
  become `r = a^2 k^2/4\\, (x - c)^{2k-2} - a k^2 \\kappa\\, (x - c)^{k-2} +
  (k^2 \\mu^2 - 1/4)/(x - c)^2`;

and a rational `r` whose expansion in powers of `x - c` has exponents of
those shapes is matched to the family, `c, k, a` and the parameters read
off, and the solutions written with ``besselj``, ``bessely`` (or
``besseli``, ``besselk``) and with Whittaker's functions: `M_{\\kappa,
\\pm\\mu}` written with ``hyper`` (``1F1``; generic in a symbolic `\\mu`),
and, when `2\\mu` is a known integer, `M_{\\kappa, \\mu}` and `W_{\\kappa,
\\mu}(t) = e^{t/2} G^{2,0}_{1,2}(t \\mid 1 - \\kappa; \\mu + 1/2, 1/2 - \\mu)`
(a Meijer G-function, defined for all the parameters), replaced by `W_{-\\kappa,
\\mu}(-t)` where `\\kappa - \\mu - 1/2` is a nonnegative integer, the
values at which `W_{\\kappa, \\mu}` is a multiple of `M_{\\kappa, \\mu}`
(DLMF §13.14, the Wronskians: that of `W_{\\kappa, \\mu}(t)` and `W_{-\\kappa,
\\mu}(-t)` never vanishes). Airy's equation is the case `k = 3/2`. The
parabolic cylinder (Weber, Hermite) equations, `k = 2` and `\\mu = 1/4`,
are written with the Hermite function ``hermite(nu, s)`` of `s = \\sqrt{a}
(x - c)` and, for the second solution, the even ``1F1(-nu/2; 1/2; s**2)``,
or the odd ``s*1F1((1 - nu)/2; 3/2; s**2)`` where `\\nu` is an even
nonnegative integer (where ``hermite(nu, s)`` is the even one).

For `\\phi` a Möbius transformation (Schwarzian zero) sending the three
singular points of a Fuchsian `r` (poles of order two at most, `r =
O(x^{-2})` at infinity) to `0, 1, \\infty`, the invariant of **Riemann's
equation** `(1 - \\lambda^2)/(4 z^2) + (1 - \\mu^2)/(4 (z - 1)^2) +
(\\lambda^2 + \\mu^2 - \\nu^2 - 1)/(4 z (z - 1))` gives the exponent
differences and the solutions `z^\\alpha (1 - z)^\\beta {}_2F_1(a, b; c;
z)`. The two solutions are taken at a singular point whose exponent
difference is not known to be an integer; where it is one (a logarithmic
point: the elliptic integrals, Legendre's equation at `\\pm 1`), the
solution of the larger exponent there and one at another singular point
(Kummer's connection: they are independent unless the monodromy is
reducible, where Kovacic's algorithm finds elementary solutions). When
the exponent difference `\\lambda` of that other point is a symbolic
polynomial, its solution of exponent `(1 + \\lambda)/2` is replaced by the
one of exponent `(1 - \\lambda)/2` where `1 + \\lambda` is a nonpositive
integer (a ``Piecewise`` on ``Contains(-1 - lambda, Naturals0)``): there
its ``2F1`` is not defined, and its limit is the first solution
(Legendre's equation at `n = -1, -2, \\ldots`, where the solution at
infinity of exponent `n + 1` is the polynomial ``legendre(-n - 1, x)``). An
invariant symmetric about a point `c`, `r(c + u) = r(c - u)`, with more
than three singular points is reduced by the quadratic transformation `t =
(x - c)^2` first, which halves them (the complete elliptic integrals,
``elliptic_k(x**2)`` and ``elliptic_k(1 - x**2)``). The ``2F1`` are then
written with the named functions where they are such: ``2F1(-n, n + alpha
+ beta + 1; alpha + 1; (1 - u)/2)`` with ``legendre``, ``chebyshevt``,
``chebyshevu``, ``gegenbauer`` or ``jacobi`` of degree ``n`` (for
symbolic parameters, or for ``legendre`` and Chebyshev's functions), and
those which the native ``hyperexpand`` writes with the complete elliptic
integrals.

The solution is assembled as a product of powers of the linear factors
at the singular points (`c - x` at the positive points `c`, `x - c` at the
others, so that they are positive between the largest point below 0 and
the smallest above), an exponential and the special function; the factor
`e^{-\\int p/2}` is computed from the partial fractions of `p`, so that the
powers of the same factor are added and cancel. Of the two forms of a
solution of Riemann's equation related by Euler's transformation (the
two exponents at the point sent to 1), the shorter after the naming is
taken.

This is the role played by Mellin transforms in Mathematica's ``DSolve``
(solutions in terms of special functions); SymPy's ``dsolve`` has hints
for a few of these equations in their standard forms only.

Choices (see ``docs/conventions.md``, *Special function solutions of
linear equations*): a symbolic exponent difference is generic
(``2F1(a, b; c; x)`` and ``x**(1 - c)*2F1(...)`` for a symbolic ``c``,
which coincide or are undefined at the integers ``c``, as in Mathematica;
``M_{kappa, mu}`` and ``M_{kappa, -mu}``); where the exponent difference is
a known integer, the cases of the lattice of the other parameter where
the two solutions would coincide are part of the answer (Laguerre's and
Hermite's equations of symbolic index).

The module works on the objects of the core and imports no SymPy (its
face on SymPy objects is :mod:`sympy_extras.solvers.special_sympy`): the
special functions are those of :mod:`sympy_extras.functions`; the factor
``exp(-Integral(p)/2)`` comes from the partial fractions of ``p`` and the
native indefinite integration of the rest
(:func:`~sympy_extras.integrals.indefinite.closed_antiderivative`).

References
==========

.. [DLMF] NIST Digital Library of Mathematical Functions, 13.14 (Whittaker
   functions), 15.10 (the hypergeometric equation), 15.8 (transformations),
   18.5 table 2 (the classical polynomials as ``2F1``), 19.5.1 (``K``, ``E``).
.. [Kamke] E. Kamke, Differentialgleichungen: Lösungsmethoden und
   Lösungen, I, 2.1 (Bessel, Whittaker, Riemann's P-function).

Examples
========

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.solvers.special import bessel_solutions
>>> x = Symbol('x')
>>> bessel_solutions(-x, x)   # Airy
[sqrt(x)*besselj(1/3, 2*x**(3/2)/3), sqrt(x)*besselj(-1/3, 2*x**(3/2)/3)]
"""
from __future__ import annotations

from typing import Final, Optional

from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef, expand
from sympy_extras.core.logic import Boolean, false, true
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import exp
from sympy_extras.functions.elementary.piecewise import ExprCondPair, Piecewise, piecewise
from sympy_extras.functions.special.bessel import besseli, besselj, besselk, bessely
from sympy_extras.functions.special.hyper import Hyper, hyper, meijerg
from sympy_extras.functions.special.polynomials import chebyshevt, chebyshevu, gegenbauer, hermite, jacobi, legendre
from sympy_extras.polys.polytools import factor, sqf_list
from sympy_extras.sets.fancysets import Naturals0
from sympy_extras.sets.sets import contains
from sympy_extras.simplify.powsimp import powsimp

from .kovacic import normal_form
from .linear_ode import _FAILURES, LinearOperator, UPoly, _normal, _replaced, _root_multiplicities

__all__ = ['special_solutions', 'bessel_solutions', 'whittaker_solutions', 'hypergeometric_solutions',
           'whittaker_m', 'whittaker_w']

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)
_HALF: Final[Expr] = Rational(1, 2)
_QUARTER: Final[Expr] = Rational(1, 4)


def whittaker_m(kappa: Expr, mu: Expr, t: Expr) -> Expr:
    """Whittaker's function ``M_{kappa, mu}(t) = exp(-t/2) t**(mu + 1/2)
    1F1(mu - kappa + 1/2; 1 + 2 mu; t)``.

    >>> from sympy_extras.core import Integer, Rational, Symbol
    >>> from sympy_extras.solvers.special import whittaker_m
    >>> t = Symbol('t')
    >>> whittaker_m(Integer(0), Rational(1, 2), t)
    t*exp(-t/2)*hyper((1,), (2,), t)
    """
    return exp(-t/2)*t**(mu + _HALF)*_hyper([mu - kappa + _HALF], [1 + 2*mu], t)


def whittaker_w(kappa: Expr, mu: Expr, t: Expr) -> Expr:
    """Whittaker's function ``W_{kappa, mu}(t) = exp(t/2) G^{2,0}_{1,2}(t |
    1 - kappa; mu + 1/2, 1/2 - mu)`` (the Mellin–Barnes integral of DLMF
    §13.16; checked against mpmath's ``whitw``), with the ``meijerg`` which
    SymPy has too (``whitw`` has no SymPy counterpart): defined for all
    the parameters, unlike Kummer's ``U`` written with ``1F1``.

    >>> from sympy_extras.core import Rational, Symbol
    >>> from sympy_extras.solvers.special import whittaker_w
    >>> t = Symbol('t')
    >>> whittaker_w(Rational(1, 3), Rational(1, 2), t)
    exp(t/2)*meijerg(((), (2/3,)), ((0, 1), ()), t)
    """
    return exp(t/2)*meijerg([], [1 - kappa], [mu + _HALF, _HALF - mu], [], t)


def _hyper(ap: list[Expr], bq: list[Expr], z: Expr) -> Expr:
    """``hyper(ap, bq, z)``, ``1`` when an upper parameter is zero (the
    series is its first term for every lower parameter: the node
    ``hyper((0,), (3/2 - k/2,), z)`` became ``hyper((), (), z) = exp(z)``
    at ``k = 3``, where the equal parameters cancel, and the Riccati
    solution made of it did not solve its equation there)."""
    if any(a == _ZERO for a in ap):
        return _ONE
    return hyper(ap, bq, z)


# ---------------------------------------------------------------------------
# solutions as products of powers of linear factors, an exponential and a function

class _Solution:
    """``prod (x - c)**e * exp(exponent) * function`` (the powers keyed by
    the point ``c``)."""

    def __init__(self, powers: dict[Expr, Expr], exponent: Expr, function: Expr) -> None:
        self.powers: Final[dict[Expr, Expr]] = powers
        self.exponent: Final[Expr] = exponent
        self.function: Final[Expr] = function
        #: another form of the same solution (Euler's transformation)
        self.alternative: Optional[_Solution] = None

    def times(self, powers: dict[Expr, Expr], exponent: Expr) -> _Solution:
        merged = dict(self.powers)
        for c, e in powers.items():
            merged[c] = merged.get(c, _ZERO) + e
        result = _Solution(merged, self.exponent + exponent, self.function)
        if self.alternative is not None:
            result.alternative = self.alternative.times(powers, exponent)
        return result


def _point_key(c: Expr) -> tuple[int, int, str]:
    from sympy_extras.core.sorting import default_sort_key
    return (0 if c == _ZERO else 1, 0 if c.is_positive is True else 1, str(default_sort_key(c)))


def _linear_factor(c: Expr, x: Symbol) -> Expr:
    """The base of the powers at the singular point ``c``."""
    return c - x if c.is_positive is True else x - c


def _cases(special: _Solution, generic: _Solution, condition: Boolean, x: Symbol) -> _Solution:
    """One solution, ``special`` where ``condition`` holds and ``generic``
    elsewhere: the powers and exponential of ``generic`` outside, those of
    ``special`` relative to them inside a ``Piecewise``."""
    relative: Expr = special.function
    for c in sorted(set(special.powers) | set(generic.powers), key=_point_key):
        e = _normal(special.powers.get(c, _ZERO) - generic.powers.get(c, _ZERO))
        if e != _ZERO:
            relative = relative*_linear_factor(c, x)**e
    exponent = _normal(expand(special.exponent - generic.exponent))
    if exponent != _ZERO:
        relative = relative*exp(exponent)
    found = _Solution(dict(generic.powers), generic.exponent, piecewise((relative, condition), (generic.function, true)))
    if special.alternative is not None and generic.alternative is not None:
        found.alternative = _cases(special.alternative, generic.alternative, condition, x)
    return found


def _assembled(s: _Solution, x: Symbol) -> Expr:
    """The expression of a solution: the bases ``c - x`` at the positive
    points, ``x - c`` at the others (positive between the largest point
    below ``0`` and the smallest above, so real there for real data),
    constants dropped; a ``Piecewise`` function folded."""
    from sympy_extras.functions.elementary.piecewise import piecewise_fold
    powers = {c: _normal(e) for c, e in s.powers.items()}
    powers = {c: e for c, e in powers.items() if e != _ZERO}
    value: Expr = s.function
    for c in sorted(powers, key=_point_key):
        value = value*_linear_factor(c, x)**powers[c]
    exponent = _normal(expand(s.exponent))
    if exponent != _ZERO:
        value = value*exp(exponent)
    try:
        value = piecewise_fold(value)
    except _FAILURES:
        pass
    if isinstance(value, Piecewise):
        # each branch on its own: powsimp does not enter a Piecewise
        pairs = [(_without_constant(_tidy(pair.expr), x), pair.cond) for pair in value.args
                 if isinstance(pair, ExprCondPair)]
        if len(pairs) == len(value.args):
            return piecewise(*pairs)
    return _without_constant(_tidy(value), x)


def _prefactor(p: Expr, x: Symbol) -> Optional[tuple[dict[Expr, Expr], Expr]]:
    """``exp(-Integral(p)/2)`` up to a constant as ``(powers, exponent)``:
    ``prod (x - c)**(-res_c/2) exp(exponent)``, the residues ``res_c`` of
    ``p`` at its poles and the rest integrated (a rational function, or
    what the native integration gives); ``None`` when it fails."""
    from sympy_extras.integrals.indefinite import closed_antiderivative
    num, den = _normal(p).as_numer_denom()
    powers: dict[Expr, Expr] = {}
    rest = p
    try:
        den_poly = UPoly.of(den, x)
        UPoly.of(num, x)
    except ValueError:
        den_poly = None
    if den_poly is not None and den_poly.degree() > 0:
        found = _root_multiplicities(den_poly)
        if sum(found.values()) == den_poly.degree():
            logarithmic: list[Expr] = []
            for c, m in found.items():
                residue = _residue(p, c, m, x)
                if residue is None:
                    logarithmic = []
                    powers = {}
                    break
                if residue != _ZERO:
                    powers[c] = -residue/2
                    logarithmic.append(residue/(x - c))
            rest = _normal(p - Add(*logarithmic)) if logarithmic else p
    if rest == _ZERO:
        return powers, _ZERO
    integral = closed_antiderivative(rest, x)
    if integral is None:
        return None
    return powers, -integral/2


def _residue(p: Expr, c: Expr, m: int, x: Symbol) -> Optional[Expr]:
    """The residue of the rational function ``p`` at its pole ``c`` of
    order ``m``."""
    from sympy_extras.functions.combinatorial.factorials import factorial
    try:
        g = _normal(p*(x - c)**m)
        for _ in range(m - 1):
            g = _normal(g.diff(x))
        value = _normal(_replaced(g, {x: c}))
    except _FAILURES:
        return None
    if value.has(x):
        return None
    return value/factorial(Integer(m - 1))


def _shifted_terms(r: Expr, c: Expr, x: Symbol) -> Optional[dict[int, Expr]]:
    """The coefficients of ``(x - c)**e`` in ``r`` when ``r`` is a
    Laurent polynomial in ``x - c`` (poles only at ``c``)."""
    s = Dummy('s')
    shifted = _normal(_replaced(r, {x: c + s}))
    num, den = shifted.as_numer_denom()
    try:
        den_poly = UPoly.of(den, s)
        num_poly = UPoly.of(num, s)
    except ValueError:
        return None
    if len(den_poly.terms_) != 1:
        return None
    j = den_poly.degree()
    lead = den_poly.LC()
    result: dict[int, Expr] = {}
    for e, coefficient in sorted(num_poly.terms_.items(), reverse=True):
        result[e - j] = coefficient/lead
    return result


def _candidates(r: Expr, x: Symbol) -> list[Expr]:
    """Shifts ``c`` around which ``r`` may be a Laurent polynomial."""
    num, den = _normal(r).as_numer_denom()
    try:
        den_poly = UPoly.of(den, x)
        num_poly = UPoly.of(num, x)
    except ValueError:
        return []
    if den_poly.degree() > 0:
        found = _root_multiplicities(den_poly)
        if sum(found.values()) != den_poly.degree() or len(found) != 1:
            return []
        return list(found)
    if num_poly.is_zero:
        # r = 0: the equation is z'' = 0, with no singular point to
        # centre a Bessel or Whittaker form on (sympy-extras#42); its
        # degree would be -oo and its coefficient list [0]
        return []
    m = num_poly.degree()
    if m == 0:
        return [_ZERO]
    coefficients = num_poly.all_coeffs()
    centre = -coefficients[1]/(m*coefficients[0])
    return [centre] if m > 1 else [centre, _ZERO]


class _Family:
    """A normal-form equation ``z'' = r z`` matched to a family."""

    def __init__(self, c: Expr, k: Rational, a: Expr, parameters: dict[str, Expr]) -> None:
        self.c: Final[Expr] = c
        self.k: Final[Rational] = k
        self.a: Final[Expr] = a
        self.parameters: Final[dict[str, Expr]] = parameters


def _match_bessel(terms: dict[int, Expr], c: Expr) -> Optional[_Family]:
    others = {e: v for e, v in terms.items() if e != -2}
    if len(others) != 1:
        return None
    (m, B), = others.items()
    k = Rational(m + 2, 2)
    if k == _ZERO:
        return None
    A = terms.get(-2, _ZERO)
    # the equation depends on a**2 only: a perfect square is taken out
    a = _sqrt_parameter(-B)/k
    nu2 = (A + _QUARTER)/k**2
    return _Family(c, k, a, {'nu2': nu2, 'B': B})


def _match_whittaker(terms: dict[int, Expr], c: Expr) -> Optional[_Family]:
    others = sorted(e for e in terms if e != -2)
    if len(others) != 2:
        return None
    e1, e2 = others
    if e2 != 2*e1 + 2:
        return None
    k = Rational(e1 + 2, 1)
    if k == _ZERO:
        return None
    C, D, E = terms[e2], terms[e1], terms.get(-2, _ZERO)
    # (the sign of a is that of kappa: either is a solution)
    a = 2*_sqrt_parameter(C)/k
    kappa = -D/(a*k**2)
    mu2 = (E + _QUARTER)/k**2
    return _Family(c, k, a, {'kappa': kappa, 'mu2': mu2, 'C': C})


def _sqrt_parameter(value2: Expr) -> Expr:
    """``sqrt(value2)`` with perfect squares recognised: the parameters
    are exponent differences, which may be taken with either sign."""
    try:
        factored = factor(value2)
    except _FAILURES:
        factored = value2
    if factored.is_number:
        return sqrt(factored)
    symbols = sorted((v for v in factored.free_symbols if isinstance(v, Symbol)), key=lambda v: v.name)
    if factored.is_polynomial(*symbols):
        try:
            constant, factors = sqf_list(factored, *symbols)
        except _FAILURES:
            return sqrt(factored)
        multiplicities = [m for _, m in factors]
        if all(isinstance(m, Integer) and int(m) % 2 == 0 for m in multiplicities):
            root: Expr = sqrt(constant)
            for f, m in factors:
                if isinstance(m, Integer):
                    root = root*f**(int(m)//2)
            if root.could_extract_minus_sign():
                root = -root
            return root
    return sqrt(factored)


def _without_constant(e: Expr, x: Symbol) -> Expr:
    """``e`` without its constant factor (and the rational content of a
    sum)."""
    constant, rest = e.as_independent(x, as_Add=False)
    e = rest if constant != _ZERO and rest != _ZERO else e
    if isinstance(e, Add):
        content, primitive = e.primitive()
        if content != _ZERO:
            return primitive
    return e


def _tidy(e: Expr) -> Expr:
    """A light simplification which does not choke on hypergeometric
    parameters with radicals."""
    try:
        return powsimp(e, combine='exp')
    except _FAILURES:
        return e


def _is_integer(e: Expr) -> bool:
    return e.is_integer is True


# ---------------------------------------------------------------------------
# Bessel

def _bessel(r: Expr, x: Symbol) -> Optional[list[_Solution]]:
    for c in _candidates(r, x):
        terms = _shifted_terms(r, c, x)
        if terms is None:
            continue
        family = _match_bessel(terms, c)
        if family is None:
            continue
        k, a = family.k, family.a
        nu = _sqrt_parameter(family.parameters['nu2'])
        u = x - c
        B = family.parameters['B']
        if B.is_positive:
            # a is imaginary: modified Bessel functions of sqrt(B)/k u**k
            t = sqrt(B)/k*u**k
            first, second = besseli(nu, t), besselk(nu, t)
        else:
            t = a*u**k
            first, second = besselj(nu, t), bessely(nu, t)
            if nu.is_integer is False:
                second = besselj(-nu, t)
        return [_Solution({c: _HALF}, _ZERO, first), _Solution({c: _HALF}, _ZERO, second)]
    return None


def bessel_solutions(r: Expr, x: Symbol) -> Optional[list[Expr]]:
    """Solutions of ``z'' = r z`` in Bessel functions, or ``None``.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.solvers.special import bessel_solutions
    >>> x = Symbol('x')
    >>> bessel_solutions(-x, x)   # Airy
    [sqrt(x)*besselj(1/3, 2*x**(3/2)/3), sqrt(x)*besselj(-1/3, 2*x**(3/2)/3)]
    """
    found = _bessel(r, x)
    return None if found is None else [_assembled(s, x) for s in found]


# ---------------------------------------------------------------------------
# Whittaker, Kummer, parabolic cylinder

def _whittaker_second(kappa: Expr, mu: Expr, t: Expr) -> Expr:
    """``W_{kappa, mu}(t)``, and ``W_{-kappa, mu}(-t)`` where ``kappa - mu
    - 1/2`` is a nonnegative integer (where ``W_{kappa, mu}`` is a
    multiple of ``M_{kappa, mu}``)."""
    polynomial = contains(_normal(kappa - mu - _HALF), Naturals0)
    return piecewise((whittaker_w(-kappa, mu, -t), polynomial), (whittaker_w(kappa, mu, t), true))


def _hermite(family: _Family, x: Symbol) -> list[_Solution]:
    """The parabolic cylinder equation ``z'' = (a**2 u**2 - 4 a kappa) z``,
    ``u = x - c``: ``exp(-s**2/2) hermite(nu, s)`` with ``s = sqrt(a) u``,
    ``nu = 2 kappa - 1/2``, and the even (or, for an even nonnegative
    integer ``nu``, odd) ``1F1`` times ``exp(-s**2/2)``."""
    c, a = family.c, family.a
    nu = _normal(2*family.parameters['kappa'] - _HALF)
    s = sqrt(a)*(x - c)
    s2 = _normal(expand(s**2))
    even = _hyper([-nu/2], [_HALF], s2)
    odd = s*_hyper([(1 - nu)/2], [Rational(3, 2)], s2)
    second = piecewise((odd, contains(_normal(nu/2), Naturals0)), (even, true))
    return [_Solution({}, -s2/2, hermite(nu, s)), _Solution({}, -s2/2, second)]


def _whittaker(r: Expr, x: Symbol) -> Optional[list[_Solution]]:
    for c in _candidates(r, x):
        terms = _shifted_terms(r, c, x)
        if terms is None:
            continue
        family = _match_whittaker(terms, c)
        if family is None:
            continue
        k, a = family.k, family.a
        kappa = family.parameters['kappa']
        mu2 = family.parameters['mu2']
        if k == 2 and _normal(mu2 - Rational(1, 16)) == _ZERO:
            return _hermite(family, x)
        mu = _sqrt_parameter(mu2)
        u = x - c
        t = a*u**k
        # w = z(t) phi'**(-1/2), phi' = a k u**(k-1): the constant is dropped;
        # M_{kappa, mu}(t) = exp(-t/2) t**(mu + 1/2) 1F1(mu - kappa + 1/2; 2 mu + 1; t)
        base = (1 - k)/2
        first = _Solution({c: base + k*(mu + _HALF)}, -t/2, _hyper([mu - kappa + _HALF], [1 + 2*mu], t))
        if (2*mu).is_integer is not True:
            # generic in mu, as the solutions of Riemann's equation: at
            # the integers 2*mu the 1F1 is not defined
            second = _Solution({c: base + k*(_HALF - mu)}, -t/2, _hyper([_HALF - mu - kappa], [1 - 2*mu], t))
        else:
            second = _Solution({c: base}, _ZERO, _whittaker_second(kappa, mu, t))
        return [first, second]
    return None


def whittaker_solutions(r: Expr, x: Symbol) -> Optional[list[Expr]]:
    """Solutions of ``z'' = r z`` in Whittaker functions (``M`` through
    ``1F1``, ``W`` through ``meijerg``), or Hermite functions for the
    parabolic cylinder equation, or ``None``.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.special import whittaker_solutions
    >>> x, a = symbols('x a')
    >>> found = whittaker_solutions(x**2 + a, x)
    >>> found[0]
    exp(-x**2/2)*hermite(-a/2 - 1/2, x)
    """
    found = _whittaker(r, x)
    return None if found is None else [_assembled(s, x) for s in found]


# ---------------------------------------------------------------------------
# Riemann's equation: three regular singular points

#: a singular point, ``None`` for infinity
_Point = Optional[Expr]


def _fuchsian_points(r: Expr, x: Symbol) -> Optional[list[tuple[_Point, Expr]]]:
    """The singular points of ``z'' = r z`` with the squares of their
    exponent differences (``1 + 4 A``, ``A`` the coefficient of ``1/(x -
    c)**2``, or of ``1/x**2`` at infinity), ``None`` unless ``r`` is
    Fuchsian with its poles found."""
    num, den = _normal(r).as_numer_denom()
    try:
        den_poly = UPoly.of(den, x)
        num_poly = UPoly.of(num, x)
    except ValueError:
        return None
    if num_poly.is_zero:
        return None
    found = _root_multiplicities(den_poly)
    if sum(found.values()) != den_poly.degree() or any(m > 2 for m in found.values()):
        return None
    order_at_infinity = den_poly.degree() - num_poly.degree()
    if order_at_infinity < 2:
        return None
    points: list[tuple[_Point, Expr]] = []
    for c, m in found.items():
        A = _normal(_replaced(_normal(r*(x - c)**2), {x: c})) if m == 2 else _ZERO
        points.append((c, 1 + 4*A))
    if order_at_infinity < 4:
        A_inf = _normal(num_poly.LC()/den_poly.LC()) if order_at_infinity == 2 else _ZERO
        points.append((None, 1 + 4*A_inf))
    return points


def _moebius(c1: _Point, c2: _Point, c3: _Point, x: Symbol) -> Expr:
    """``phi`` sending ``c1, c2, c3`` to ``0, 1, oo`` (``None`` is infinity)."""
    if c1 is None:
        if c2 is None or c3 is None:
            raise ValueError("two points at infinity")
        return (c2 - c3)/(x - c3)
    if c2 is None:
        if c3 is None:
            raise ValueError("two points at infinity")
        return (x - c1)/(x - c3)
    if c3 is None:
        return (x - c1)/(c2 - c1)
    return (x - c1)*(c2 - c3)/((x - c3)*(c2 - c1))


def _riemann_local(points: list[tuple[_Point, Expr]], i: int, j: int, l_: int, lam: Expr, x: Symbol,
                   outer: dict[Expr, Expr]) -> _Solution:
    """The solution of exponent ``(1 + lam)/2`` at the point ``i`` (sent to
    0), the points ``j``, ``l_`` sent to ``1``, ``oo``: ``phi**alpha (1 -
    phi)**beta 2F1(a, b; 1 + lam; phi) / sqrt(phi')``, written as powers of
    linear factors (``1/sqrt(phi')`` is ``x - c3`` up to a constant). The
    exponent ``beta = (1 +- mu)/2`` at ``j`` is the one which the powers
    ``outer`` of the factor ``exp(-Integral(p)/2)`` cancel, when there is
    one (the ``2F1`` is then the one of the polynomial families, not its
    Euler transform)."""
    c1, c2, c3 = points[i][0], points[j][0], points[l_][0]
    mu = _sqrt_parameter(points[j][1])
    if c2 is not None and _normal(outer.get(c2, _ZERO) + (1 + mu)/2) != _ZERO \
            and _normal(outer.get(c2, _ZERO) + (1 - mu)/2) == _ZERO:
        mu = -mu
    nu = _sqrt_parameter(points[l_][1])
    phi = _normal(_moebius(c1, c2, c3, x))
    numerator, denominator = phi.as_numer_denom()
    if numerator.could_extract_minus_sign():
        # 1/(1 - x), not -1/(x - 1)
        phi = (-numerator)/expand(-denominator)

    def local(mu: Expr) -> _Solution:
        alpha = (1 + lam)/2
        beta = (1 + mu)/2
        a1 = (1 + lam + mu + nu)/2
        b1 = (1 + lam + mu - nu)/2
        powers: dict[Expr, Expr] = {c: _ZERO for c, _ in points if c is not None}

        def add(c: _Point, e: Expr) -> None:
            if c is not None:
                powers[c] = powers.get(c, _ZERO) + e
        # phi = (x - c1)/(x - c3), 1 - phi = (x - c2)/(x - c3) up to constants
        add(c1, alpha)
        add(c2, beta)
        add(c3, 1 - alpha - beta)
        return _Solution(powers, _ZERO, _hyper([a1, b1], [1 + lam], phi))
    found = local(mu)
    if any(e.free_symbols for e in (lam, mu, nu)) and mu != _ZERO:
        # Euler's transformation: the same solution with the other exponent
        # at j, which may be the named function when this one is not
        found.alternative = local(-mu)
    return found


def _riemann(points: list[tuple[_Point, Expr]], x: Symbol, outer: dict[Expr, Expr]) -> Optional[list[_Solution]]:
    """Two independent solutions of Riemann's equation with these three
    singular points (see the module docstring for the choice); one only
    when the three exponent differences are integers of odd sum (a
    reducible equation, whose solutions of the larger exponents may
    coincide). ``outer`` are the powers of ``exp(-Integral(p)/2)``: the
    solution of exponent 0 in ``y`` at the first point comes first."""
    if len(points) != 3:
        return None
    order = sorted(range(3), key=lambda i: (1, 0, 0, '') if points[i][0] is None else (0,) + _point_key(
        _expr_point(points[i][0])))
    lams = [_sqrt_parameter(points[i][1]) for i in range(3)]

    def local(i: int, sign: int) -> _Solution:
        others = [j for j in order if j != i]
        return _riemann_local(points, i, others[0], others[1], sign*lams[i], x, outer)

    first = order[0]
    if not _is_integer(lams[first]):
        signs = [1, -1]
        c1 = points[first][0]
        if c1 is not None and _normal(outer.get(c1, _ZERO) + (1 - lams[first])/2) == _ZERO:
            signs = [-1, 1]
        return [local(first, signs[0]), local(first, signs[1])]
    # a logarithmic point: its solution of the larger exponent, and one at
    # another point (one whose exponent difference is not an integer when
    # there is one)
    for i in range(3):
        if _is_integer(lams[i]) and lams[i].is_negative is True:
            lams[i] = -lams[i]
    if all(_is_integer(lam) for lam in lams):
        total = _normal(lams[0] + lams[1] + lams[2])
        if isinstance(total, Integer) and int(total) % 2:
            return [local(first, 1)]
    others = [i for i in order[1:] if not _is_integer(lams[i])] or order[1:]
    j = others[0]
    second = local(j, 1)
    lam = lams[j]
    if lam.free_symbols and not _principal_root(lam):
        # where 1 + lam is a nonpositive integer the 2F1 of exponent
        # (1 + lam)/2 is not defined, and where it is the limit, it is the
        # first solution (Legendre's equation at n = -1, -2, ...: the
        # solution at infinity of exponent n + 1 is the polynomial
        # legendre(-n - 1, x)); there it is the one of exponent (1 - lam)/2
        lower = contains(_normal(-1 - lam), Naturals0)
        if lower is not false:
            second = _cases(local(j, -1), second, lower, x)
    return [local(first, 1), second]


def _principal_root(e: Expr) -> bool:
    """Whether ``e`` is a square root (never a negative number)."""
    return isinstance(e, Pow) and e.exp == _HALF


def _expr_point(c: _Point) -> Expr:
    if c is None:
        raise ValueError("infinity")
    return c


def _hypergeometric(r: Expr, x: Symbol, outer: dict[Expr, Expr]) -> Optional[list[_Solution]]:
    points = _fuchsian_points(r, x)
    if points is None:
        return None
    if len(points) == 3:
        return _riemann(points, x, outer)
    if len(points) > 3:
        return _quadratic(r, points, x)
    return None


def _even_part(r: Expr, c: Expr, x: Symbol) -> Optional[Expr]:
    """``rho(t)`` with ``r(c + u) = rho(u**2)``, ``None`` unless ``r`` is
    symmetric about ``c``."""
    u, t = Dummy('u'), Dummy('t')
    shifted = _normal(_replaced(r, {x: c + u}))
    if _normal(shifted - _replaced(shifted, {u: -u})) != _ZERO:
        return None
    num, den = shifted.as_numer_denom()
    try:
        num_poly = UPoly.of(num, u)
        den_poly = UPoly.of(den, u)
    except ValueError:
        return None
    if any(k % 2 for k in num_poly.terms_) or any(k % 2 for k in den_poly.terms_):
        return None
    numerator = UPoly({k//2: v for k, v in num_poly.terms_.items()}, t).as_expr()
    denominator = UPoly({k//2: v for k, v in den_poly.terms_.items()}, t).as_expr()
    return _replaced(numerator/denominator, {t: x})


def _quadratic(r: Expr, points: list[tuple[_Point, Expr]], x: Symbol) -> Optional[list[_Solution]]:
    """Riemann's equation after ``t = (x - c)**2`` for an invariant
    symmetric about ``c``: ``R(t) = (rho(t) - 3/(4 t))/(4 t)`` (the
    Schwarzian of ``u**2`` is ``-3/(2 u**2)``) and ``z(x) = Z((x -
    c)**2)/sqrt(x - c)``."""
    finite = [c for c, _ in points if c is not None]
    if not finite:
        return None
    centre = _normal(Add(*finite)/len(finite))
    rho = _even_part(r, centre, x)
    if rho is None:
        return None
    R = _normal((rho - Rational(3, 4)/x)/(4*x))
    inner_points = _fuchsian_points(R, x)
    if inner_points is None or len(inner_points) != 3:
        return None
    inner = _riemann(inner_points, x, {})
    if inner is None:
        return None
    t = Dummy('t')
    square = (x - centre)**2
    found: list[_Solution] = []
    for s in inner:
        powers: dict[Expr, Expr] = {centre: -_HALF}
        for d, e in s.powers.items():
            # t - d = (x - c - sqrt(d)) (x - c + sqrt(d))
            if d == _ZERO:
                powers[centre] = powers[centre] + 2*e
                continue
            root = sqrt(d)
            for point in (centre + root, centre - root):
                powers[point] = powers.get(point, _ZERO) + e
        function = _replaced(_replaced(s.function, {x: t}), {t: square})
        exponent = _replaced(_replaced(s.exponent, {x: t}), {t: square})
        found.append(_Solution(powers, exponent, function))
    return found


def hypergeometric_solutions(r: Expr, x: Symbol) -> Optional[list[Expr]]:
    """Solutions of ``z'' = r z`` through Gauss's hypergeometric function
    when ``r`` has three regular singular points (counting infinity), or
    is symmetric about a point and has three after ``t = (x - c)**2``,
    or ``None``.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.solvers.special import hypergeometric_solutions
    >>> x = Symbol('x')
    >>> hypergeometric_solutions(-1/(4*x**2) - 1/(4*(x - 1)**2) + 1/(x*(x - 1)), x)[0]
    sqrt(x)*sqrt(1 - x)*hyper((1/2 - sqrt(3)/2, 1/2 + sqrt(3)/2), (1,), x)
    """
    found = _hypergeometric(r, x, {})
    return None if found is None else [_assembled(s, x) for s in found]


# ---------------------------------------------------------------------------
# the named functions

def _named_hyper(h: Hyper, x: Symbol) -> Optional[Expr]:
    """A ``2F1`` which the native ``hyperexpand`` writes with the complete
    elliptic integrals, or one of argument ``(1 - u)/2`` (``u`` simpler
    than the argument) as a Legendre, Chebyshev, Gegenbauer or Jacobi
    function of ``u`` (up to a constant factor)."""
    ap, bq, w = list(h.ap), list(h.bq), h.argument
    if len(ap) != 2 or len(bq) != 1:
        return None
    symbolic = any(p.free_symbols for p in ap + bq)
    if not symbolic:
        from sympy_extras.functions.special.elliptic_integrals import EllipticE, EllipticK
        from sympy_extras.simplify.hyperexpand import hyperexpand
        from sympy_extras._timeout import attempt
        expanded = attempt(lambda: hyperexpand(h), 2.0, native=True)
        if isinstance(expanded, Expr) and expanded.has(EllipticK, EllipticE) and not expanded.has(Hyper):
            return expanded
    u = _normal(expand(1 - 2*w))
    try:
        linear = UPoly.of(u, x).degree() == 1
    except ValueError:
        linear = False
    if not linear or len(str(u)) >= len(str(w)):
        return None
    A, B = ap
    if A.could_extract_minus_sign() is False and B.could_extract_minus_sign():
        A, B = B, A
    C = bq[0]
    n = _normal(-A)
    alpha = _normal(C - 1)
    beta = _normal(A + B - C)
    if alpha == _ZERO and beta == _ZERO:
        return legendre(n, u)
    if alpha == beta == -_HALF:
        return chebyshevt(n, u)
    if alpha == beta == _HALF:
        return chebyshevu(n, u)
    if symbolic and _normal(alpha - beta) == _ZERO:
        return gegenbauer(n, alpha + _HALF, u)
    if symbolic:
        return jacobi(n, alpha, beta, u)
    return None


def _named(e: Expr, x: Symbol) -> Expr:
    """``e`` with its ``2F1`` written with named functions where they are
    such (:func:`_named_hyper`), the rational factors cancelled."""
    rule: dict[Basic, Basic] = {}
    for node in preorder_traversal(e):
        if isinstance(node, Hyper) and node not in rule:
            named = _named_hyper(node, x)
            if named is not None:
                rule[node] = named
    if not rule:
        return e
    replaced = _without_constant(_tidy(_replaced(e, rule)), x)
    cancelled = _without_constant(_normal(replaced), x)
    return cancelled if len(str(cancelled)) <= len(str(replaced)) else replaced


def special_solutions(equation: Basic, f: AppliedUndef) -> Optional[list[Expr]]:
    """Solutions of a second order linear equation with rational
    coefficients in Bessel, Whittaker, Hermite or hypergeometric
    functions, or ``None`` when the equation is not recognised.

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol, symbols
    >>> from sympy_extras.solvers.special import special_solutions
    >>> x, n = symbols('x n')
    >>> y = Function('y')(x)
    >>> special_solutions(y.diff(x, 2) + x*y, y)
    [sqrt(x)*besselj(1/3, 2*x**(3/2)/3), sqrt(x)*besselj(-1/3, 2*x**(3/2)/3)]
    >>> special_solutions((1 - x**2)*y.diff(x, 2) - 2*x*y.diff(x) + n*(n + 1)*y, y)[0]
    legendre(n, x)
    >>> special_solutions(x*(1 - x**2)*y.diff(x, 2) + (1 - 3*x**2)*y.diff(x) - x*y, y)
    [elliptic_k(x**2), elliptic_k(1 - x**2)]
    """
    L = LinearOperator.from_equation(equation, f)
    x_ = f.args[0]
    if not isinstance(x_, Symbol) or L.order != 2:
        return None
    x = x_
    a2, a1, a0 = L.coefficients[2], L.coefficients[1], L.coefficients[0]
    p = _normal(a1/a2)
    q = _normal(a0/a2)
    r = normal_form(p, q, x)
    prefactor = _prefactor(p, x)
    if prefactor is None:
        return None
    powers, exponent = prefactor
    found = _bessel(r, x) or _whittaker(r, x) or _hypergeometric(r, x, powers)
    if not found:
        # Bessel and Whittaker functions of a rational argument or of its
        # square root, then Gauss's function of a rational function of
        # degree at most 6 (integration round 31, tasks D1 and D2)
        from .hypergeometric_pullbacks import hypergeometric_pullback_solutions
        from .special_pullbacks import pullback_solutions
        return pullback_solutions(a2, a1, a0, x) or hypergeometric_pullback_solutions(a2, a1, a0, x, seconds=10)
    solutions: list[Expr] = []
    for z in found:
        moved = z.times(powers, exponent)
        forms = [_named(_assembled(w, x), x) for w in [moved] + ([moved.alternative] if moved.alternative else [])]
        # the shorter form: a named function rather than a 2F1
        solution = min(forms, key=lambda e: len(str(e)))
        if any(not _normal(solution/s).has(x) for s in solutions):
            # (two solutions of the larger exponents at two logarithmic points coincide)
            continue
        solutions.append(solution)
    return solutions
