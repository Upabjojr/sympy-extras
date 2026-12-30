r"""
The constants of the Risch algorithm: which numbers of the field are
linearly independent over ``QQ``.

The structure theorems (Section 9.3 of Bronstein's book) and the
parametric logarithmic derivative problem (Section 7.3) ask for the
*rational* solutions ``c`` of linear systems whose coefficients are
constants of the field: numbers such as ``log(2)``, ``pi``, ``E``,
``sqrt(2)``, ``I`` and the parameters of the integrand.  Splitting
``Sum(a_j*c_j) == b`` into equations over ``QQ`` needs a basis over ``QQ``
of the numbers involved, and whether given numbers are linearly
independent over ``QQ`` is in general an open problem (nobody knows
whether ``pi/E`` is rational, nor whether Euler's constant is).  This
module decides it exactly where a theorem does, and refuses
(``NotImplementedError``) elsewhere.

The numbers
===========

The constants of a :class:`~sympy_extras.integrals.risch.tower.RationalFunction`
are polynomials over ``QQ(I, sqrt(2), sqrt(3), ...)`` in *kernels*, which
are first written in a normal form by :func:`normalize_constants`:

* ``log(q)`` for a rational ``q`` (also ``log`` of a product of powers of
  positive rationals with rational exponents, times ``-1``, ``I`` or
  ``-I``) is the sum ``Sum(e_p*log(p)) + a*I*pi`` over the primes ``p``
  (unique factorisation; ``a*I*pi`` is the principal argument of the
  unit): ``log(4) == 2*log(2)``, ``log(6) == log(2) + log(3)``,
  ``log(-3) == log(3) + I*pi``.  The *logarithmic atoms* are ``pi`` and the
  ``log(p)``.
* ``exp(beta)`` for algebraic numbers ``beta`` of ``QQ(I, sqrt(2), ...)``
  (``E``, ``exp(1/2)``, ``exp(sqrt(2))``, ``exp(I)``) are written as
  products of integer powers of ``exp(gamma_1), ..., exp(gamma_r)``, the
  ``gamma_i`` a basis of the lattice ``ZZ*beta_1 + ... + ZZ*beta_s`` (its
  Hermite normal form): ``E == exp(1/2)**2`` when both occur.  These are
  the *exponential atoms*; ``exp(beta)`` is the exponential atom
  monomial of ``beta``.
* ``exp(p + beta)`` with ``p`` a nonconstant polynomial in the parameters
  (``exp(y)``, ``exp(2*y + 1)``) joins the same lattice, its parameter
  coordinates first: ``exp(2*y + 1) == exp(y)**2*E``.  The exponentials
  whose lattice vector has a parameter coordinate are *generic*, like the
  parameters.
* Any other kernel is *opaque*: with a parameter in it (``log(y)``,
  ``sin(y)``) it is generic when it is the only such kernel; without
  (``EulerGamma``, ``2**sqrt(2)``) it is a number about which little is
  known.

The theorems
============

After the normalization a constant is a sum of terms ``P*A*K``: ``P`` a
monomial in the parameters and the generic kernels, ``A`` a product of
``I`` and square roots of primes (a basis of the number field over ``QQ``)
and ``K`` a monomial in the exponential, logarithmic and opaque atoms.
Grouping the terms by ``P*A*K`` gives equations over ``QQ`` which are
equivalent to the original one exactly when the monomials ``K`` which
occur are linearly independent over the algebraic numbers
``QQbar`` (the parameters are generic: transcendental and algebraically
independent over the numbers, the convention of the whole Risch
algorithm).  That is decided by :func:`independence_obstacle`:

* *Lindemann--Weierstrass*: ``exp(beta_1), ..., exp(beta_m)`` for
  distinct algebraic ``beta_i`` are linearly independent over ``QQbar``.
  Monomials ``K == exp(beta)*L`` with one common ``L`` (a nonzero number)
  are independent.
* *Baker* (1966): if ``log(alpha_1), ..., log(alpha_n)`` (algebraic
  ``alpha_i``, any branches) are linearly independent over ``QQ``, then
  ``1, log(alpha_1), ..., log(alpha_n)`` are linearly independent over
  ``QQbar``.  The ``log(p)`` (``p`` prime) and ``I*pi == log(-1)`` are
  linearly independent over ``QQ`` (unique factorisation; ``I*pi`` is
  imaginary), so ``1``, the ``log(p)`` and ``pi`` are linearly independent
  over ``QQbar``.  Monomials ``K == exp(beta)*g*L`` with one common
  ``exp(beta)``, one common monomial ``g`` and ``L`` equal to ``1`` or to
  one logarithmic atom are independent.
* *Lindemann* and *Hermite--Lindemann*: ``pi`` and ``log(q)`` (``q`` a
  rational, ``q != 1``) are transcendental, so the powers of one
  logarithmic atom are independent; *Gelfond--Schneider*: ``a**b`` for
  algebraic ``a != 0, 1`` and an algebraic irrational ``b``, and
  ``exp(pi*alpha) == (-1)**(-I*alpha)`` for an algebraic ``alpha`` with
  ``-I*alpha`` irrational, are transcendental, so the powers of one such
  opaque atom are independent.

Other configurations are not known to be decidable: ``1, E, pi``
(whether ``E/pi`` is rational is open), ``pi**2, log(2)``, ``log(2)**2,
log(3)``, Euler's constant (not known to be irrational).  They raise
``NotImplementedError`` with the reason when ``settings.assume_schanuel``
is off.

Schanuel's conjecture (on by default)
=====================================

``settings.assume_schanuel`` is on by default since 2026-12-30 (OpenAI
published a proof of the conjecture on 12 December 2026, checked in Lean
and not yet reviewed by mathematicians then; ``assume_schanuel=False``
restores the refusals). The open configurations are decided by
Schanuel's conjecture: if ``z_1, ..., z_n`` are linearly independent over
``QQ``, then ``QQ(z_1, ..., z_n, exp(z_1), ..., exp(z_n))`` has
transcendence degree at least ``n``.  Its consequence used here: the
exponential atoms, ``pi``, the ``log(p)`` (``p`` prime) and ``log(pi)``
are algebraically independent over ``QQbar`` (see
:func:`_schanuel_independent`), so distinct monomials in them are linearly
independent over ``QQbar``.  Euler's and Catalan's constants, which
Schanuel's conjecture does not cover, are taken for new indeterminates,
algebraically independent of those atoms and of each other, only when
``settings.assume_gamma_catalan`` is on too (off by default: the
integrands whose answer depends on them are refused).  Each decision
taken that way increments ``schanuel_uses``: the verdicts "nonelementary"
which follow hold only if the conjecture does, and the antiderivatives are
checked by differentiation (:func:`check_under_schanuel`).

Hidden relations
================

The field of the Risch algorithm (:mod:`.tower`) takes its kernels for
independent generators, which they are not when ``E`` and ``exp(1/2)``,
``log(4)`` and ``log(2)``, or the golden ratio and ``sqrt(5)`` occur
together: ``(t - exp(1/2))*(t**2 - E)`` would be square-free.
:func:`constant_relations` gives the rewriting of the integrand into the
normal form above, with the exponential atoms as symbols
(:class:`ExponentialAtom`: the core merges ``exp(1/2)**2`` back into
``E``), and :func:`normalize_constants` does it for elements of the field;
:func:`~sympy_extras.integrals.risch.logderivative.normal_tower` applies it
to a tower before the in-field algorithms factor in it.

What is assumed
===============

The arithmetic of the field (the eliminations of ``ConstantSystem``, the
gcds) treats the atoms as independent indeterminates.  After the
normalization above this is a theorem for the exponential atoms
(Lindemann--Weierstrass: the ``exp(gamma_i)`` are algebraically
independent) and for one logarithmic atom; for several logarithmic atoms
(``log(2)``, ``log(3)``, ``pi``) it is Schanuel's conjecture, which is
used only through pivots of degree two or more in them (the pivots of
degree one are nonzero by Baker's theorem).  The verdicts on the rational
coefficients themselves use only the theorems above.

This module is original code (no part of it is ported from SymPy).

References
==========

.. [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
   Functions*, 2nd edition, Springer, 2005: Section 9.3 (the structure
   theorems, and the remark that they need a basis of the constants).
.. [Baker] A. Baker, *Transcendental Number Theory*, Cambridge University
   Press, 1975: Theorem 2.1 (linear forms in logarithms), Theorem 1.4
   (Lindemann--Weierstrass), Theorem 2.? (Gelfond--Schneider).

Examples
========

>>> from sympy_extras.core import symbols, pi, E, I
>>> from sympy_extras.functions import log, exp
>>> from sympy_extras.integrals.risch.tower import RationalFunction
>>> from sympy_extras.integrals.risch.constants import normalize_constants, rational_equations
>>> R = RationalFunction.from_expr
>>> normalize_constants([R(log(4)), R(log(-6))])
[2*log(2), log(2) + log(3) + I*pi]

``log(3) == c*log(2)`` has no rational solution (Baker), ``log(4) ==
c*log(2)`` the solution ``c == 2``:

>>> rational_equations([R(log(2))], R(log(3)))
[([Fraction(1, 1)], Fraction(0, 1)), ([Fraction(0, 1)], Fraction(1, 1))]
>>> rational_equations([R(log(2))], R(log(4)))
[([Fraction(1, 1)], Fraction(2, 1))]
"""
from __future__ import annotations

from fractions import Fraction
from itertools import count
from math import lcm as ilcm
from typing import Final, Optional, Sequence

from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.exprtools import decompose_power
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Catalan, E, EulerGamma, GoldenRatio, I, ImaginaryUnit, Integer, Rational, pi
from sympy_extras.core.power import Pow, pow, sqrt
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
from sympy_extras.settings import settings
from .tower import RationalFunction, UnsupportedConstant

__all__ = ['is_algebraic_generator', 'is_parameter', 'normalize_constants', 'independence_obstacle',
           'generic_obstacle', 'rational_equations', 'ExponentialAtom', 'constant_value', 'constant_relations',
           'check_under_schanuel']

QVector = tuple[Fraction, ...]
#: a monomial of a RationalFunction as the set of its (generator, exponent)
MonomialKey = frozenset[tuple[Expr, int]]

_ONE = RationalFunction.from_int(1)
_ZERO = RationalFunction.from_int(0)


# ---------------------------------------------------------------------
# the kinds of the generators

def is_algebraic_generator(g: Expr) -> bool:
    """``I`` or the square root of an integer: the algebraic generators of
    the field (see :mod:`~sympy_extras.integrals.risch.tower`)."""
    return isinstance(g, ImaginaryUnit) or (isinstance(g, Pow) and isinstance(g.base, Integer)
        and g.exp == Rational(1, 2))


def is_parameter(g: Expr) -> bool:
    """A parameter: a symbol not known to be rational (generic,
    transcendental over the numbers), other than an
    :class:`ExponentialAtom` (a number)."""
    return isinstance(g, Symbol) and g.is_rational is not True and not isinstance(g, ExponentialAtom)


_ATOM_NUMBERS = count()


class ExponentialAtom(Dummy):
    """
    The number ``exp(exponent)``, ``exponent`` a nonzero algebraic number of
    ``QQ(I, sqrt(2), ...)``, as a symbol: the exponential atoms of the
    integrands whose exponentials of algebraic numbers are related
    (:func:`constant_relations`; ``E == exp(1/2)**2``), which the core would
    write back as one kernel (``exp(1/2)**2`` is ``E``).

    >>> from sympy_extras.core import Rational
    >>> from sympy_extras.integrals.risch.constants import ExponentialAtom, constant_value
    >>> s = ExponentialAtom(Rational(1, 2))
    >>> s.exponent, constant_value(s**2), s.is_positive
    (1/2, E, True)
    """

    __slots__ = ('exponent',)

    def __init__(self, exponent: Expr, dummy_index: Optional[int] = None) -> None:
        self.exponent: Final[Expr] = exponent
        # (positive for a real exponent: exp(beta) > 0)
        real = not exponent.has(I)
        if real:
            Dummy.__init__(self, 'exp_atom_%d' % next(_ATOM_NUMBERS), dummy_index, positive=True)
        else:
            Dummy.__init__(self, 'exp_atom_%d' % next(_ATOM_NUMBERS), dummy_index, nonzero=True)


def constant_value(e: Expr) -> Expr:
    """``e`` with its :class:`ExponentialAtom` written as exponentials."""
    atoms = [s for s in e.free_symbols if isinstance(s, ExponentialAtom)]
    if not atoms:
        return e
    rule: dict[Basic, Basic] = {a: exp(a.exponent) for a in atoms}
    return as_expr(e._xreplace_evaluated(rule))


def _algebraic_number(e: Expr) -> Optional[RationalFunction]:
    """``e`` as an element of ``QQ(I, sqrt(2), ...)``, or ``None``."""
    if e.free_symbols:
        return None
    try:
        r = RationalFunction.from_expr(e)
    except UnsupportedConstant:
        return None
    if all(is_algebraic_generator(g) for g in r.gens):
        return r
    return None


def _algebraic_coordinates(a: RationalFunction) -> Optional[dict[MonomialKey, Fraction]]:
    """The coordinates of an element of ``QQ(I, sqrt(2), ...)`` in the
    basis of the products of distinct algebraic generators (the
    denominator of the canonical form is rational)."""
    dq = a.denominator().as_fraction()
    if dq is None:
        return None
    out: dict[MonomialKey, Fraction] = {}
    for m, c in a.numer.terms.items():
        key = frozenset((a.gens[i], k) for i, k in enumerate(m) if k)
        out[key] = out.get(key, Fraction(0)) + Fraction(c)/dq
    return {k: v for k, v in out.items() if v}


def _basis_element(key: MonomialKey) -> Expr:
    return mul(*[g if k == 1 else pow(g, Integer(k)) for g, k in key])


# ---------------------------------------------------------------------
# logarithms of rational numbers

def _primes(n: int) -> dict[int, int]:
    from sympy_extras.ntheory.factor_ import factorint
    return factorint(n) if n > 1 else {}


#: the key of log(pi) among the primes of a logarithmic form
_PI_KEY = 0


def _log_form(a: Expr) -> Optional[tuple[dict[int, Fraction], Fraction]]:
    """``log(a) == Sum(e_p*log(p)) + s*I*pi`` (principal branch) as
    ``({p: e_p}, s)`` for ``a`` a product of powers of positive rationals
    and of ``pi`` with rational exponents and of a unit ``1, I, -1, -I``
    (``log(pi)`` under the key ``0``); ``None`` otherwise."""
    primes: dict[int, Fraction] = {}
    unit = 0          # the unit is I**unit

    def add_rational(q: Rational, power: Fraction) -> None:
        for p, k in _primes(q.p).items():
            primes[p] = primes.get(p, Fraction(0)) + power*k
        for p, k in _primes(q.q).items():
            primes[p] = primes.get(p, Fraction(0)) - power*k

    for factor in Mul.make_args(a):
        if isinstance(factor, ImaginaryUnit):
            unit += 1
        elif isinstance(factor, Rational):
            if factor.p == 0:
                return None
            if factor.p < 0:
                unit += 2
            add_rational(Rational(abs(factor.p), factor.q), Fraction(1))
        elif isinstance(factor, Pow) and isinstance(factor.base, Rational) and isinstance(factor.exp, Rational) \
                and factor.base.p > 0:
            add_rational(factor.base, Fraction(factor.exp.p, factor.exp.q))
        elif factor == pi:
            # (pi > 0: log(q*pi) == log(q) + log(pi) on the principal branch)
            primes[_PI_KEY] = primes.get(_PI_KEY, Fraction(0)) + 1
        elif isinstance(factor, Pow) and factor.base == pi and isinstance(factor.exp, Rational):
            primes[_PI_KEY] = primes.get(_PI_KEY, Fraction(0)) + Fraction(factor.exp.p, factor.exp.q)
        else:
            return None
    # the principal argument of I**unit
    s = {0: Fraction(0), 1: Fraction(1, 2), 2: Fraction(1), 3: Fraction(-1, 2)}[unit % 4]
    return ({p: e for p, e in primes.items() if e}, s)


def _log_value(form: tuple[dict[int, Fraction], Fraction]) -> RationalFunction:
    primes, s = form
    total = _ZERO
    for p in sorted(primes):
        atom = log(pi) if p == _PI_KEY else log(Integer(p))
        total = total + RationalFunction.generator(atom)*RationalFunction.from_fraction(primes[p])
    if s:
        total = total + RationalFunction.from_expr(mul(Rational(s.numerator, s.denominator), I, pi))
    return total


# ---------------------------------------------------------------------
# exponentials: the lattice of the exponents

def _exponent_vector(beta: Expr, params: Sequence[Symbol]
                     ) -> Optional[dict[tuple[tuple[int, ...], MonomialKey], Fraction]]:
    """The coordinates of the exponent ``beta`` over ``QQ``: the
    coefficients of the monomials in the parameters times the algebraic
    basis elements; ``None`` when ``beta`` is not a polynomial in the
    parameters with algebraic coefficients."""
    try:
        r = RationalFunction.from_expr(beta)
    except UnsupportedConstant:
        return None
    dq = r.denominator().as_fraction()
    if dq is None:
        return None
    out: dict[tuple[tuple[int, ...], MonomialKey], Fraction] = {}
    for m, c in r.numer.terms.items():
        pmono = [0]*len(params)
        alg: list[tuple[Expr, int]] = []
        for i, k in enumerate(m):
            if not k:
                continue
            g = r.gens[i]
            if g in params:
                pmono[params.index(g)] = k
            elif is_algebraic_generator(g):
                alg.append((g, k))
            else:
                return None
        key = (tuple(pmono), frozenset(alg))
        out[key] = out.get(key, Fraction(0)) + Fraction(c)/dq
    return {k: v for k, v in out.items() if v}


def _lattice(vectors: Sequence[Sequence[Fraction]]) -> tuple[list[list[Fraction]], list[list[int]]]:
    """A basis of the lattice spanned over ``ZZ`` by the rational
    ``vectors`` (its Hermite normal form) and the integer coordinates of
    each vector in it."""
    if not vectors:
        return [], []
    d = len(vectors[0])
    L = 1
    for vec in vectors:
        for entry in vec:
            L = ilcm(L, entry.denominator)
    rows: list[list[int]] = [[int(entry*L) for entry in vec] for vec in vectors]
    rows = [row for row in rows if any(row)]
    basis: list[list[int]] = []
    pivots: list[int] = []
    for col in range(d):
        if not rows:
            break
        nonzero = [row for row in rows if row[col]]
        rest = [row for row in rows if not row[col]]
        while len(nonzero) > 1:
            nonzero.sort(key=lambda row: abs(row[col]))
            first = nonzero[0]
            reduced = [first]
            for row in nonzero[1:]:
                k = row[col]//first[col]
                row2 = [a - k*b for a, b in zip(row, first)]
                if row2[col]:
                    reduced.append(row2)
                elif any(row2):
                    rest.append(row2)
            nonzero = reduced
        if nonzero:
            pivot_row = nonzero[0]
            if pivot_row[col] < 0:
                pivot_row = [-a for a in pivot_row]
            basis.append(pivot_row)
            pivots.append(col)
        rows = [row for row in rest if any(row)]
    # the entries above the pivots reduced (the Hermite normal form)
    for i, col in enumerate(pivots):
        for j in range(i):
            k = basis[j][col]//basis[i][col]
            if k:
                basis[j] = [a - k*b for a, b in zip(basis[j], basis[i])]
    coordinates: list[list[int]] = []
    for vec in vectors:
        w = [int(entry*L) for entry in vec]
        coords: list[int] = []
        for pivot_row, col in zip(basis, pivots):
            k, remainder = divmod(w[col], pivot_row[col])
            if remainder:
                raise ValueError('a vector is not in the lattice of its basis')
            coords.append(k)
            if k:
                w = [a - k*c for a, c in zip(w, pivot_row)]
        if any(w):
            raise ValueError('a vector is not in the lattice of its basis')
        coordinates.append(coords)
    return [[Fraction(a, L) for a in pivot_row] for pivot_row in basis], coordinates


# ---------------------------------------------------------------------
# the normalization

def _constant_gens(elements: Sequence[RationalFunction], tower: Sequence[Expr]) -> list[Expr]:
    found: list[Expr] = []
    seen: set[Expr] = set()
    for e in elements:
        for g in e.gens:
            if g not in seen:
                seen.add(g)
                if g not in tower:
                    found.append(g)
    return found


def _exp_exponent(g: Expr) -> Optional[Expr]:
    """The exponent ``beta`` of a kernel ``exp(beta)`` (``1`` for ``E``, the
    exponent of an :class:`ExponentialAtom`)."""
    if g == E:
        return Integer(1)
    if isinstance(g, ExponentialAtom):
        return g.exponent
    if isinstance(g, Exp):
        arg = g.args[0]
        if isinstance(arg, Expr):
            return arg
    return None


def normalize_constants(elements: Sequence[RationalFunction], tower: Sequence[Expr] = ()
                        ) -> list[RationalFunction]:
    """
    The ``elements`` with their numerical kernels in the normal form of
    the module docstring: the logarithms of rational numbers as sums of
    ``log(p)`` (``p`` prime) and ``I*pi``, the exponentials of algebraic
    numbers and of polynomials in the parameters as products of powers of
    the exponentials of one basis of the lattice of their exponents.
    ``tower`` are the generators which are not constants (``x``, ``t0``,
    ...).  The normalization is joint: it is the same for all the
    elements.

    >>> from sympy_extras.core import symbols, E, Rational
    >>> from sympy_extras.functions import exp, log
    >>> from sympy_extras.integrals.risch.tower import RationalFunction
    >>> from sympy_extras.integrals.risch.constants import normalize_constants
    >>> x, y = symbols('x y')
    >>> R = RationalFunction.from_expr
    >>> [e.gens for e in normalize_constants([R(E*x), R(exp(Rational(1, 2)))], (x,))]
    [(x, exp(1/2)), (exp(1/2),)]
    >>> [e.gens for e in normalize_constants([R(exp(2*y + 1)), R(exp(y))])]
    [(E, exp(y)), (exp(y),)]
    """
    gens = _constant_gens(elements, tower)
    symbols_found: set[Symbol] = set()
    for g in gens:
        symbols_found.update(s for s in g.free_symbols if isinstance(s, Symbol))
    params = sorted((s for s in symbols_found if is_parameter(s) and s not in tower), key=str)
    rule: dict[Expr, RationalFunction] = {}
    # logarithms of rational numbers
    for g in gens:
        if isinstance(g, Log) and not g.free_symbols:
            arg = g.args[0]
            if not isinstance(arg, Expr):
                continue
            form = _log_form(arg)
            if form is None:
                continue
            value = _log_value(form)
            if value != RationalFunction.generator(g):
                rule[g] = value
    # exponentials: the lattice of their exponents, the parameter
    # coordinates first
    exps: list[tuple[Expr, dict[tuple[tuple[int, ...], MonomialKey], Fraction]]] = []
    for g in gens:
        beta = _exp_exponent(g)
        if beta is None:
            continue
        if beta.free_symbols and not set(beta.free_symbols) <= set(params):
            continue
        vec = _exponent_vector(beta, params)
        if vec:
            exps.append((g, vec))
    if len(exps) > 1:
        keys = sorted({k for _, v in exps for k in v}, key=lambda k: (-sum(k[0]), k[0], str(_basis_element(k[1]))))
        vectors = [[v.get(k, Fraction(0)) for k in keys] for _, v in exps]
        basis, coordinates = _lattice(vectors)
        atoms: list[RationalFunction] = []
        for b in basis:
            # (an ExponentialAtom of the integrand which is a basis element
            # stays: the caller's elements are written with it)
            kept = [g for (g, _), vec in zip(exps, vectors) if isinstance(g, ExponentialAtom) and vec == b]
            if kept:
                atoms.append(RationalFunction.generator(kept[0]))
                continue
            gamma = add(*[mul(Rational(q.numerator, q.denominator),
                              *[pow(params[i], Integer(k)) for i, k in enumerate(keys[j][0]) if k],
                              _basis_element(keys[j][1]))
                          for j, q in enumerate(b) if q])
            atoms.append(RationalFunction.from_expr(exp(gamma)))
        for (g, _), coords in zip(exps, coordinates):
            value = _ONE
            for atom, k in zip(atoms, coords):
                if k:
                    value = value*atom**k
            if value != RationalFunction.generator(g):
                rule[g] = value
    # the golden ratio is the algebraic number (1 + sqrt(5))/2
    if GoldenRatio in gens:
        rule[GoldenRatio] = RationalFunction.from_expr((1 + sqrt(Integer(5)))/2)
    if not rule:
        return list(elements)
    return [e.xreplace({g: v for g, v in rule.items() if g in e.gens}) for e in elements]


# ---------------------------------------------------------------------
# the hidden relations of the constants of an integrand

def _constant_kernels(exprs: Sequence[Expr], elements: Sequence[RationalFunction]) -> list[Expr]:
    """The numerical kernels of ``exprs`` and of the generators of
    ``elements`` which may be related: the logarithms and the
    exponentials of numbers, ``E``, ``pi``, the golden ratio and the
    :class:`ExponentialAtom`."""
    found: dict[Expr, None] = {}

    def candidate(g: Expr) -> bool:
        if isinstance(g, ExponentialAtom) or g == E or g == pi or g == GoldenRatio:
            return True
        return isinstance(g, (Exp, Log)) and not g.free_symbols

    for e in exprs:
        for a in e.atoms(Exp, Log):
            if isinstance(a, Expr) and candidate(a):
                found[a] = None
        for c in (E, pi, GoldenRatio):
            if e.has(c):
                found[c] = None
        for s in e.free_symbols:
            if isinstance(s, ExponentialAtom):
                found[s] = None
    for r in elements:
        for g in r.gens:
            if candidate(g):
                found[g] = None
    return list(found)


def _log_relations(kernels: Sequence[Expr]) -> Optional[dict[Expr, Expr]]:
    """The logarithms of rational numbers (times powers of ``pi`` and a
    unit) among ``kernels`` in their normal form, when they are related
    (linearly dependent over ``QQ``, or one with an imaginary part ``I*pi``
    next to ``pi``); ``None`` when they are not."""
    logs: list[tuple[Expr, tuple[dict[int, Fraction], Fraction]]] = []
    for g in kernels:
        if isinstance(g, Log):
            arg = g.args[0]
            form = _log_form(arg) if isinstance(arg, Expr) else None
            if form is not None and (form[0] or form[1]):
                logs.append((g, form))
    has_pi = pi in kernels
    related = has_pi and any(form[1] for _, form in logs)
    if not related and len(logs) > 1:
        keys = sorted({p for _, (primes, _) in logs for p in primes})
        vectors = [[primes.get(p, Fraction(0)) for p in keys] + [unit] for _, (primes, unit) in logs]
        related = len(_lattice(vectors)[0]) < len(logs)
    if not related:
        return None
    rule: dict[Expr, Expr] = {}
    for g, form in logs:
        value = _log_value(form).as_expr()
        if value != g:
            rule[g] = value
    return rule


def _exp_relations(kernels: Sequence[Expr]) -> dict[Expr, Expr]:
    """The exponentials of algebraic numbers among ``kernels`` as products
    of powers of :class:`ExponentialAtom` (the exponentials of a basis of
    the lattice of their exponents, the atoms among ``kernels`` kept where
    they are basis elements) when the generators of the field they make
    (``exp(3/2)`` is ``exp(1/2)**3`` there) are related; empty otherwise."""
    exps: list[tuple[Expr, dict[tuple[tuple[int, ...], MonomialKey], Fraction]]] = []
    generators: dict[Expr, dict[tuple[tuple[int, ...], MonomialKey], Fraction]] = {}
    for g in kernels:
        beta = _exp_exponent(g)
        if beta is None or beta.free_symbols:
            continue
        a = _algebraic_number(beta)
        vec = _exponent_vector(beta, [])
        if a is None or a.is_zero or not vec:
            continue
        exps.append((g, vec))
        base = g if isinstance(g, ExponentialAtom) else decompose_power(g)[0]
        gamma = _exp_exponent(base)
        gvec = _exponent_vector(gamma, []) if gamma is not None else None
        generators[base] = gvec if gvec else vec
    if len(exps) < 2:
        return {}
    keys = sorted({k for _, v in exps for k in v} | {k for v in generators.values() for k in v},
                  key=lambda k: (-sum(k[0]), k[0], str(_basis_element(k[1]))))

    def dense(v: dict[tuple[tuple[int, ...], MonomialKey], Fraction]) -> list[Fraction]:
        return [v.get(k, Fraction(0)) for k in keys]

    if len(_lattice([dense(v) for v in generators.values()])[0]) == len(generators):
        # the generators are the exponentials of linearly independent
        # algebraic numbers: algebraically independent (Lindemann--Weierstrass)
        return {}
    basis, coordinates = _lattice([dense(v) for _, v in exps])
    atoms: list[Expr] = []
    for b in basis:
        reused = [g for g, v in exps if isinstance(g, ExponentialAtom) and dense(v) == b]
        if reused:
            atoms.append(reused[0])
            continue
        gamma = add(*[mul(Rational(q.numerator, q.denominator), _basis_element(keys[j][1]))
                      for j, q in enumerate(b) if q])
        atoms.append(ExponentialAtom(gamma))
    rule: dict[Expr, Expr] = {}
    for (g, _), coords in zip(exps, coordinates):
        value = mul(*[pow(atom, Integer(k)) for atom, k in zip(atoms, coords) if k])
        if value != g:
            rule[g] = value
    return rule


def _splits(exprs: Sequence[Expr], tower: Sequence[Expr]) -> tuple[list[tuple[Expr, Expr, Expr]],
                                                                   list[tuple[Expr, Rational, Expr]]]:
    """The exponentials ``exp(beta + v)`` of the tower with a nonzero
    algebraic constant part ``beta``, as ``(exp(beta + v), beta, v)``, and
    the logarithms ``log(c*u)`` with a rational content ``c != 1`` (positive)
    of their argument, as ``(log(c*u), c, u)``: the constants which the
    construction of the tower takes out of them (``exp(x + 1/2)`` is
    ``exp(1/2)*exp(x)``, ``log(4*x)`` is ``log(4) + log(x)``)."""
    exps: list[tuple[Expr, Expr, Expr]] = []
    logs: list[tuple[Expr, Rational, Expr]] = []
    if not tower:
        return exps, logs
    for e in exprs:
        for a in e.atoms(Exp, Log):
            if not isinstance(a, Expr):
                continue
            arg = a.args[0]
            if not isinstance(arg, Expr) or not any(arg.has(v) for v in tower):
                continue
            if isinstance(a, Exp):
                beta, v = arg.as_independent(*tower, as_Add=True)
                number = _algebraic_number(beta)
                if number is not None and not number.is_zero:
                    exps.append((a, beta, v))
                continue
            try:
                r = RationalFunction.from_expr(arg)
            except UnsupportedConstant:
                continue
            cn, _ = r.numer.primitive()
            cd, _ = r.denom.primitive()
            c = Rational(abs(cn), abs(cd)) if cn and cd else Integer(1)
            if c != Integer(1):
                logs.append((a, c, mul(arg, pow(c, Integer(-1)))))
    return exps, logs


def constant_relations(exprs: Sequence[Expr], elements: Sequence[RationalFunction] = (),
                       tower: Sequence[Expr] = ()) -> dict[Expr, Expr]:
    """
    The rewriting of the numerical constants of an integrand (the
    expressions ``exprs`` and the generators of ``elements``) which removes
    their hidden algebraic relations: the field of the Risch algorithm
    takes its generators for independent, and ``E`` next to ``exp(1/2)``, or
    ``log(4)`` next to ``log(2)``, would make ``(t - exp(1/2))*(t**2 - E)``
    square-free.  Empty when there is no relation (nothing is rewritten
    then):

    * related logarithms of rational numbers (and of powers of ``pi``)
      become sums of ``log(p)``, ``log(pi)`` and ``I*pi``
      (:func:`normalize_constants`);
    * related exponentials of algebraic numbers become products of powers
      of :class:`ExponentialAtom` (symbols, since the core would merge
      ``exp(1/2)**2`` back into ``E``), the exponentials of a basis of the
      lattice of their exponents;
    * the golden ratio next to ``sqrt(5)`` becomes ``(1 + sqrt(5))/2``.

    With the generators ``tower`` of the tower (``x``, ``t0``, ...), the
    constants which its construction takes out of the exponentials and
    logarithms (``exp(x + 1/2) == exp(1/2)*exp(x)``, ``log(4*x) == log(4) +
    log(x)``, exact) take part too: those functions are split when their
    constant is related to others.  The caller restores the atoms on
    backsubstitution (:func:`constant_value`).

    >>> from sympy_extras.core import symbols, E, Rational
    >>> from sympy_extras.functions import exp, log
    >>> from sympy_extras.integrals.risch.constants import constant_relations
    >>> x = symbols('x')
    >>> constant_relations([1/(x*(log(x) - log(4))*(log(x) - 2*log(2)))])
    {log(4): 2*log(2)}
    >>> rule = constant_relations([exp(x)/((exp(x) - exp(Rational(1, 2)))*(exp(2*x) - E))])
    >>> sorted((str(k), v.as_base_exp()[1]) for k, v in rule.items())
    [('E', 2), ('exp(1/2)', 1)]
    >>> constant_relations([exp(x)/(exp(x) - E)])
    {}
    >>> constant_relations([1/(x*(log(4*x) - 2*log(2))*log(x))], tower=[x])
    {log(4): 2*log(2), log(4*x): log(x) + 2*log(2)}
    """
    kernels = _constant_kernels(exprs, elements)
    exp_splits, log_splits = _splits(exprs, tower)
    log_rule = _log_relations(kernels + [log(c) for _, c, _ in log_splits])
    rule: dict[Expr, Expr] = {}
    if log_rule is not None:
        rule.update(log_rule)
        for node, c, u in log_splits:
            lc = log(c)
            rule[node] = add(log_rule.get(lc, lc), log(u))
    exp_rule = _exp_relations(kernels + [exp(beta) for _, beta, _ in exp_splits])
    rule.update(exp_rule)
    for node, beta, v in exp_splits:
        eb = exp(beta)
        if eb in exp_rule:
            rule[node] = mul(exp_rule[eb], exp(v))
    if GoldenRatio in kernels and any(e.has(sqrt(Integer(5))) for e in exprs):
        rule[GoldenRatio] = (1 + sqrt(Integer(5)))/2
    return rule


# ---------------------------------------------------------------------
# linear independence of the monomials of the atoms

def _kind(g: Expr) -> str:
    """The kind of a constant generator after the normalization:
    'parameter', 'algebraic', 'generic' (a kernel with a parameter in
    it), 'exp' (the exponential of an algebraic number), 'log' (``pi`` or
    ``log(p)``) or 'opaque' (another number).  An
    :class:`ExponentialAtom` is 'exp', and a kernel with atoms in it is the
    kernel of their values."""
    if is_algebraic_generator(g):
        return 'algebraic'
    if isinstance(g, ExponentialAtom):
        return 'exp'
    if isinstance(g, Symbol):
        return 'parameter' if is_parameter(g) else 'opaque'
    g = constant_value(g)
    if g.free_symbols:
        return 'generic'
    if g == pi:
        return 'log'
    if isinstance(g, Log):
        arg = g.args[0]
        if isinstance(arg, Integer) and arg.p > 1 and _primes(arg.p) == {arg.p: 1}:
            return 'log'
        return 'opaque'
    beta = _exp_exponent(g)
    if beta is not None:
        a = _algebraic_number(beta)
        if a is not None and not a.is_zero:
            return 'exp'
    return 'opaque'


def _known_transcendental(g: Expr) -> bool:
    """An opaque number known to be transcendental: ``a**b`` with ``a``
    algebraic (``a != 0, 1``) and ``b`` algebraic irrational
    (Gelfond--Schneider), ``exp(pi*alpha)`` with ``alpha`` algebraic and
    ``-I*alpha`` irrational (Gelfond--Schneider for ``(-1)**(-I*alpha)``),
    ``log(a)`` for an algebraic ``a != 0, 1`` (Hermite--Lindemann)."""
    g = constant_value(g)
    if isinstance(g, Pow):
        a, b = _algebraic_number(g.base), _algebraic_number(g.exp)
        return a is not None and b is not None and not a.is_zero and not a.is_one and b.as_fraction() is None
    if isinstance(g, Log):
        arg = g.args[0]
        a = _algebraic_number(arg) if isinstance(arg, Expr) else None
        return a is not None and not a.is_zero and not a.is_one
    beta = _exp_exponent(g)
    if beta is not None:
        alpha = _algebraic_number(mul(beta, pow(pi, Integer(-1))))
        return alpha is not None and not alpha.is_zero and \
            (alpha*RationalFunction.from_expr(-I)).as_fraction() is None
    return False


def independence_obstacle(monomials: Sequence[MonomialKey]) -> Optional[str]:
    """
    ``None`` when the numbers ``monomials`` (monomials in the exponential,
    logarithmic and opaque atoms of the normal form, each given as the set
    of its ``(atom, exponent)``) are proved linearly independent over the
    algebraic numbers (by Schanuel's conjecture too, under
    ``settings.assume_schanuel``, on by default), otherwise the reason why
    that is not known.

    >>> from sympy_extras.core import pi, E, Rational
    >>> from sympy_extras.functions import log, exp
    >>> from sympy_extras.integrals.risch.constants import independence_obstacle
    >>> independence_obstacle([frozenset(), frozenset({(log(2), 1)}), frozenset({(pi, 1)})]) is None
    True
    >>> independence_obstacle([frozenset({(E, 1)}), frozenset({(exp(Rational(1, 3)), 1)})]) is None
    True
    >>> print(independence_obstacle([frozenset(), frozenset({(E, 1)}), frozenset({(pi, 1)})]))
    None
    >>> from sympy_extras.settings import configure
    >>> with configure(assume_schanuel=False):
    ...     print(independence_obstacle([frozenset(), frozenset({(E, 1)}), frozenset({(pi, 1)})]))
    the linear independence of 1, E, pi over QQ is not known (no theorem covers exponentials and logarithms together)
    """
    ms = list(dict.fromkeys(monomials))
    if len(ms) <= 1:
        return None
    obstacle = _proved_obstacle(ms)
    if obstacle is None or not settings.assume_schanuel:
        return obstacle
    if _schanuel_independent(ms):
        global schanuel_uses
        schanuel_uses += 1
        return None
    return obstacle


#: the number of the decisions taken by Schanuel's conjecture under
#: ``settings.assume_schanuel`` (and by the assumption on EulerGamma and
#: Catalan under ``settings.assume_gamma_catalan``)
#: since the module was loaded: a caller compares it before and after a
#: computation to know whether its verdicts depend on the conjecture
schanuel_uses = 0


def check_under_schanuel(f: Expr, x: Symbol, uses_before: int, elementary: Expr, nonelementary: Expr) -> None:
    """
    The check of an answer ``elementary + nonelementary`` of the Risch
    algorithm for the integral of ``f`` found with Schanuel's conjecture
    (``schanuel_uses`` grew from ``uses_before``): the elementary part must
    differentiate to ``f`` minus the integrand of the nonelementary part
    (:func:`~sympy_extras.integrals.indefinite.is_antiderivative`), so that
    the antiderivatives returned do not depend on the conjecture, only the
    verdicts "nonelementary" do.  ``NotImplementedError`` when the check
    fails or decides nothing; nothing to do when the conjecture was not
    used.

    >>> from sympy_extras.core import symbols, E, Integer, pi
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.risch.constants import check_under_schanuel
    >>> x = symbols('x')
    >>> check_under_schanuel(exp(pi*x) + exp(E*x), x, -1, exp(pi*x)/pi + exp(E*x)/E, Integer(0))
    >>> check_under_schanuel(exp(pi*x), x, -1, exp(pi*x), Integer(0))
    Traceback (most recent call last):
    ...
    NotImplementedError: The antiderivative exp(pi*x) of exp(pi*x), found with Schanuel's conjecture, failed the check by differentiation.
    """
    if schanuel_uses == uses_before:
        return
    from sympy_extras.integrals.indefinite import is_antiderivative
    from .risch import NonElementaryIntegral
    remainder: Expr = Integer(0)
    if isinstance(nonelementary, NonElementaryIntegral):
        remainder = nonelementary.function
    elif not (isinstance(nonelementary, Integer) and nonelementary.p == 0):
        raise NotImplementedError("The nonelementary part %s was not understood." % (nonelementary,))
    if is_antiderivative(elementary, add(f, mul(Integer(-1), remainder)), x) is not True:
        raise NotImplementedError("The antiderivative %s of %s, found with Schanuel's conjecture, failed the "
                                  "check by differentiation." % (elementary, add(f, mul(Integer(-1), remainder))))


def _assumed_transcendental(g: Expr) -> bool:
    """``EulerGamma`` and ``Catalan`` when ``settings.assume_gamma_catalan``
    is on: transcendental numbers algebraically independent of all the
    other constants (an assumption of its own, beyond Schanuel's
    conjecture; off by default, and then they are no atom of the
    conjecture, so the monomials with them are not decided)."""
    return settings.assume_gamma_catalan and (g == EulerGamma or g == Catalan)


def _schanuel_atom(g: Expr) -> bool:
    """The atoms which Schanuel's conjecture makes algebraically independent
    over the algebraic numbers: the exponential atoms (the exponentials of
    a basis over ``ZZ`` of the lattice of the algebraic exponents), ``pi``,
    the ``log(p)`` for the primes ``p``, and ``log(pi)``."""
    return _kind(g) in ('exp', 'log') or g == log(pi)


def _schanuel_independent(ms: Sequence[MonomialKey]) -> bool:
    """Whether the distinct monomials ``ms`` are linearly independent over
    the algebraic numbers under Schanuel's conjecture and the assumption
    on ``EulerGamma`` and ``Catalan``.

    Schanuel's conjecture: if ``z_1, ..., z_n`` are linearly independent over
    ``QQ``, then ``QQ(z_1, ..., z_n, exp(z_1), ..., exp(z_n))`` has
    transcendence degree at least ``n``.  Take the ``z`` the exponents
    ``gamma_i`` of the exponential atoms (algebraic, a lattice basis), the
    ``log(p)``, ``I*pi`` and ``log(pi)``: they are linearly independent over
    ``QQ`` (Baker's theorem for the first three kinds; a relation with
    ``log(pi)`` would make ``pi`` algebraic over ``QQ(exp(gamma))`` for an
    algebraic ``gamma``, which the conjecture for ``gamma, I*pi`` excludes),
    and the field is ``QQbar(exp(gamma_i), log(p), pi, log(pi))``: these
    are then algebraically independent, so their distinct monomials are
    linearly independent over ``QQbar``.  ``EulerGamma`` and ``Catalan`` are
    taken to be independent of everything: the monomials are grouped by
    their powers of them, each group decided apart.
    """
    assumed = {g for m in ms for g, _ in m if _assumed_transcendental(g)}
    if assumed:
        groups: dict[MonomialKey, list[MonomialKey]] = {}
        for m in ms:
            key = frozenset((g, k) for g, k in m if g in assumed)
            groups.setdefault(key, []).append(frozenset((g, k) for g, k in m if g not in assumed))
        for rest in groups.values():
            if len(rest) > 1 and _proved_obstacle(rest) is not None and not _schanuel_independent(rest):
                return False
        return True
    return all(_schanuel_atom(g) for m in ms for g, _ in m)


def _proved_obstacle(ms: Sequence[MonomialKey]) -> Optional[str]:
    """:func:`independence_obstacle` by the theorems only (the distinct
    monomials ``ms``, at least two)."""
    def names() -> str:
        return ', '.join(sorted(str(constant_value(_basis_element(m))) for m in ms))

    opaque = {g for m in ms for g, _ in m if _kind(g) == 'opaque'}
    if opaque:
        others = {g for m in ms for g, _ in m} - opaque
        if len(opaque) == 1 and not others:
            (g,) = opaque
            if _known_transcendental(g):
                # the powers of a transcendental number
                return None
            return 'the irrationality of %s is not known' % g
        return 'the linear independence of %s over QQ is not known' % names()
    exp_parts = {frozenset((g, k) for g, k in m if _kind(g) == 'exp') for m in ms}
    log_parts = [frozenset((g, k) for g, k in m if _kind(g) == 'log') for m in ms]
    if len(set(log_parts)) == 1:
        # Lindemann--Weierstrass: distinct exponents (the exponential
        # atoms are the exponentials of a basis of a lattice), one common
        # nonzero factor
        return None
    if len(exp_parts) == 1:
        atoms = {g for part in log_parts for g, _ in part}
        if len(atoms) == 1:
            # the powers of pi or of log(p) (Lindemann, Hermite--Lindemann)
            return None
        common: dict[Expr, int] = {}
        for g in atoms:
            common[g] = min(dict(part).get(g, 0) for part in log_parts)
        if all(sum(k - common[g] for g, k in part) <= 1 for part in log_parts):
            # Baker: 1, pi and the log(p) are linearly independent over QQbar
            return None
        return ('the linear independence of %s over QQ is not known (Baker\'s theorem covers linear forms in '
                'logarithms only)' % names())
    return ('the linear independence of %s over QQ is not known (no theorem covers exponentials and logarithms '
            'together)' % names())


def _is_generic_exp(g: Expr) -> bool:
    """An exponential of a polynomial in the parameters (the exponential
    atoms of the lattice of :func:`normalize_constants` with a parameter
    coordinate)."""
    beta = _exp_exponent(g)
    if beta is None or not beta.free_symbols:
        return False
    params = sorted((s for s in beta.free_symbols if isinstance(s, Symbol) and is_parameter(s)), key=str)
    return len(params) == len(beta.free_symbols) and _exponent_vector(beta, params) is not None


def generic_obstacle(gens: Sequence[Expr]) -> Optional[str]:
    """``None`` when the kernels of ``gens`` with a parameter in them are
    algebraically independent over the numbers and the parameters (as
    functions of generic parameters), otherwise the reason why that is
    not known: the exponentials of polynomials in the parameters,
    normalized (a lattice basis of their exponents, Ax's theorem), and at
    most one other kernel, a logarithm or alone (``sin(y)`` and
    ``exp(I*y)`` are algebraically dependent, ``log(y)`` and ``log(2*y)``
    too).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp, log, sin
    >>> from sympy_extras.integrals.risch.constants import generic_obstacle
    >>> y = symbols('y')
    >>> generic_obstacle([exp(y), log(y)]) is None
    True
    >>> print(generic_obstacle([log(y), log(2*y)]))
    the functions log(y), log(2*y) of the parameters may be algebraically dependent
    """
    kernels = list(dict.fromkeys(g for g in gens if _kind(g) == 'generic'))
    others = [g for g in kernels if not _is_generic_exp(g)]
    if not others or (len(others) == 1 and (isinstance(others[0], Log) or len(kernels) == 1)):
        return None
    return 'the functions %s of the parameters may be algebraically dependent' % ', '.join(str(g) for g in others)


def _common_factor(polys: Sequence[RationalFunction]) -> Optional[RationalFunction]:
    """The gcd of the polynomials ``polys`` (elements whose denominators
    are rational) over ``QQ(I, sqrt(2), ...)``, when it is not a number;
    ``None`` otherwise or when it cannot be computed."""
    from sympy_extras.polys.numberfieldpolys import ext_gcd_expr
    from sympy_extras.polys.polyerrors import CoercionFailed, PolynomialError
    from sympy_extras.polys.polytools import gcd
    exprs = [p.numerator().as_expr() for p in polys]
    if len(exprs) < 2:
        return None
    algebraic = sorted({g for p in polys for g in p.gens if is_algebraic_generator(g)}, key=str)
    G = exprs[0]
    try:
        for e in exprs[1:]:
            G = ext_gcd_expr(G, e, (), algebraic, True) if algebraic else gcd(G, e)
        r = RationalFunction.from_expr(G)
    except (CoercionFailed, PolynomialError, UnsupportedConstant):
        return None
    if r.is_zero or all(is_algebraic_generator(g) for g in r.gens):
        return None
    return r


def rational_equations(row: Sequence[RationalFunction], rhs: RationalFunction
                       ) -> list[tuple[list[Fraction], Fraction]]:
    """The equations over ``QQ`` equivalent to ``Sum(row[j]*c_j) == rhs``
    for rational ``c_j``, the entries constants: the coefficients of the
    monomials of the constants in their normal form, once the denominators
    are cleared, when those monomials are proved linearly independent
    (:func:`independence_obstacle`); ``NotImplementedError`` otherwise.

    >>> from sympy_extras.core import symbols, sqrt, pi, E
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.risch.tower import RationalFunction
    >>> from sympy_extras.integrals.risch.constants import rational_equations
    >>> y = symbols('y')
    >>> R = RationalFunction.from_expr
    >>> sorted(rational_equations([R(1 + y), R(sqrt(2))], R(3 + 2*y)))
    [([Fraction(0, 1), Fraction(1, 1)], Fraction(0, 1)), ([Fraction(1, 1), Fraction(0, 1)], Fraction(2, 1)), ([Fraction(1, 1), Fraction(0, 1)], Fraction(3, 1))]
    >>> rational_equations([R(pi)], R(E))
    [([Fraction(1, 1)], Fraction(0, 1)), ([Fraction(0, 1)], Fraction(1, 1))]
    >>> from sympy_extras.settings import configure
    >>> with configure(assume_schanuel=False):
    ...     rational_equations([R(pi)], R(E))
    Traceback (most recent call last):
    ...
    NotImplementedError: Deciding whether the constants E, pi are linearly dependent over QQ: the linear independence of E, pi over QQ is not known (no theorem covers exponentials and logarithms together).
    """
    n = len(row)
    entries = normalize_constants(list(row) + [rhs])
    D = _ONE
    for e in entries:
        if e.is_zero:
            continue
        s = e*D
        if not s.denominator().is_rational:
            D = D*s.denominator()
    # the common factor of the numerators divided out: the canonical form
    # rationalizes the denominators (c*(log(2) + I*pi) == log(2) is given as
    # c == log(2)*(log(2) - I*pi)/(log(2)**2 + pi**2)), which would raise the
    # degree of the monomials
    G = _common_factor([e*D for e in entries if not e.is_zero])
    if G is not None:
        D = D/G
    groups: dict[MonomialKey, list[Fraction]] = {}
    for j, e in enumerate(entries):
        if e.is_zero:
            continue
        s = e*D
        dq = s.denominator().as_fraction()
        if dq is None:
            # D*e is a polynomial by construction (its denominator is a
            # rational number): this cannot happen
            raise ValueError('a common denominator of the constants was not found')
        for m, c in s.numer.terms.items():
            key = frozenset((s.gens[i], k) for i, k in enumerate(m) if k)
            vec = groups.get(key)
            if vec is None:
                vec = [Fraction(0)]*(n + 1)
                groups[key] = vec
            vec[j] += Fraction(c)/dq
    kernel_parts = [frozenset((g, k) for g, k in key if _kind(g) in ('exp', 'log', 'opaque'))
                    for key, vec in groups.items() if any(vec)]
    obstacle = generic_obstacle([g for key, vec in groups.items() if any(vec) for g, _ in key]) or \
        independence_obstacle(kernel_parts)
    if obstacle is not None:
        kernels = sorted({str(constant_value(g)) for part in kernel_parts for g, _ in part})
        raise NotImplementedError('Deciding whether the constants %s are linearly dependent over QQ: %s.'
                                  % (', '.join(kernels), obstacle))
    return [(vec[:n], vec[n]) for vec in groups.values() if any(vec)]
