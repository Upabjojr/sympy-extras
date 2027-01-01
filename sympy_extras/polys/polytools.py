"""SymPy's ``Poly`` on the typed core: polynomials in generators with
coefficients in ``ZZ``, ``QQ``, ``ZZ[a, b, ...]``, ``QQ[a, b, ...]``, the
fraction fields ``ZZ(a, b, ...)``, ``QQ(a, b, ...)`` or ``EX``.

Ported from SymPy's ``sympy.polys.polytools`` and the expression
conversion of ``sympy.polys.polyutils``: the expression is expanded and
cut into terms; with explicit generators the factors free of them are
coefficients, without generators every factor which is not a number
(``I`` aside) becomes a generator (``sqrt(2)``, ``sin(z)``), sorted as
SymPy sorts them (``x, y, z`` first, then ``p`` to ``w``, then ``a`` to
``o``, then the rest by name); the domain is SymPy's ``construct_domain``
for coefficients which are polynomials in symbols or in transcendental
numbers and functions (``ZZ[pi]``, ``ZZ[sin(1)]``, ``QQ[exp(y)]``),
``ZZ(a, b)`` (or ``QQ(a, b)``) when a denominator is not a number
(``x/y``, the numerators and denominators of ``as_numer_denom`` deciding
between ``ZZ`` and ``QQ``), and ``EX`` for algebraic numbers (``sqrt(2)``,
``CRootOf``) or generators which share a symbol (``y`` and ``sin(y)``),
whose coefficients are expressions with SymPy's zero test (the normal form
of :mod:`~sympy_extras.polys.domains.expressiondomain`: a relation such as
the minimal polynomial of a ``CRootOf`` is not used); a domain can be named
(``Poly(x, x, domain='ZZ(y)')``, ``domain='EX'``). The
representation is a sparse polynomial over ``QQ`` in the generators
followed by the symbols of the domain; over a fraction field the
polynomial is ``rep/den``, ``den`` a polynomial in the symbols of the
domain (reduced: integer coefficients, no common factor, a positive
leading coefficient), and the operations run on the numerators (the gcd
made monic, the division by pseudo-division, the factorisation over
``ZZ[a]``, SymPy's ``dmp_cancel`` clearing the denominators), every
coefficient printed as SymPy prints its element of the field; the gcd and the resultant run on the typed
recursive gcd (:mod:`~sympy_extras.polys.domains.sparsepolynomialring`),
the factorisation and the square-free decomposition of univariate
polynomials over ``ZZ`` and ``QQ`` on the typed dense layer. Printed as
SymPy prints ``Poly``.

Over ``EX`` the arithmetic, ``div``, ``exquo``, ``gcd`` (monic, SymPy's
``dup_ff_prs_gcd``), ``lcm``, ``cancel``, ``resultant``, ``discriminant``
and ``sqf_list`` (one generator) are SymPy's; ``factor_list`` gives the
polynomial itself (SymPy's ``DomainError``); the representation
(:attr:`Poly.rep`) is over ``QQ`` only, :attr:`Poly.ex_rep` is over ``EX``.

With the option ``extension`` (``True`` or algebraic numbers built from
``I`` and radicals of rationals) the domain is the number field
``QQ<alpha>`` which they and the algebraic numbers of the coefficients
generate (:mod:`~sympy_extras.polys.numberfieldpolys`; ``ZZ``/``QQ``
for ``extension=True`` and rational coefficients, as in SymPy): the
representation (:attr:`Poly.alg_rep`) is a sparse polynomial over the
typed :class:`~sympy_extras.polys.domains.algebraicfield.AlgebraicField`,
the arithmetic, ``div``, ``exquo``, ``gcd`` and ``lcm`` (monic),
``cancel``, ``resultant``, ``discriminant``, ``sqf_list``, ``monic`` and
``factor_list`` (Trager's algorithm, monic factors) run over it. Unlike
SymPy, a polynomial over ``QQ`` equals the same polynomial over
``QQ<alpha>``, and a number of another field joins the fields
(``Poly(x, x, extension=sqrt(2)) + sqrt(3)`` is over ``QQ<sqrt(2) +
sqrt(3)>``, SymPy goes to ``EX``); a coefficient which is not a number
(a parameter ``y``) is refused (``CoercionFailed``, as in SymPy) and
the sum with a polynomial in ``y`` is over ``EX`` (SymPy:
``QQ<alpha>[y]``, not ported); the domain cannot be named by a string
``'QQ<sqrt(2)>'``.

The division: ``div`` (SymPy's ``dmp_ff_div`` in several generators over
``ZZ[a]``, ``QQ[a]``, ``ZZ(a)`` and ``EX``; ``auto=False`` is SymPy's
``dmp_rr_div`` in the ring), the pseudo-division ``pdiv``, ``prem``,
``pquo`` and ``pexquo`` (fraction-free, in the first generator), and the
functions :func:`div`, :func:`quo`, :func:`rem`, :func:`exquo`,
:func:`pdiv`, :func:`prem`, :func:`pquo`, :func:`pexquo`,
:func:`reduced` and :func:`groebner` (:class:`GroebnerBasis`, cleared of
denominators over ``ZZ``, ``ZZ[a]`` and ``QQ[a]`` as SymPy's) on
expressions. The answers are generic in the parameters, as SymPy's:
``cases=True`` gives the cases where a leading coefficient vanishes
(:mod:`~sympy_extras.polys.divisioncases`).

Not ported yet (``CoercionFailed`` or ``OperationNotSupported``): the
domains ``RR`` and ``ZZ_I`` in ``Poly``, polynomial rings over a number field (``factor`` without generators factors over ``ZZ_I``/``QQ_I``,
:mod:`~sympy_extras.polys.gaussianfactor`, and ``RR``);
``monic`` over ``ZZ[a]`` with a numerical leading coefficient stays in
``QQ[a]`` (SymPy goes to ``ZZ(a)``). The functions ``gcd``, ``lcm`` and
``resultant`` of expressions with algebraic coefficients (``I``;
``sqrt(2)`` with explicit generators), and ``gcd``, ``lcm``, ``cancel``,
``factor`` and ``factor_list`` with the option ``extension``, compute over
the number field of :mod:`~sympy_extras.polys.numberfieldpolys`.
``cancel``, ``factor`` and ``invert`` of expressions which need such a
domain are computed natively all the same: ``cancel`` over ``CC`` (the gcd
over the exact ``QQ_I``, as SymPy's inexact domains do), over ``EX``
(numbers such as ``zoo`` among the coefficients) and with generators over
a composite domain (the other factors taken as elements of ``EX``);
``factor`` with generators over ``ZZ_I``/``QQ_I``/``RR`` by the
factorisation in every symbol, over ``CC`` and ``EX`` leaving the
polynomial as it is (SymPy's ``DomainError``); ``invert`` of numbers in
``ZZ_I``, ``QQ_I`` and ``RR`` by SymPy's ``Domain.invert``. The module
does not load SymPy.

Examples
========

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import sqrt, sin
>>> from sympy_extras.polys.polytools import Poly
>>> x, y, z, a, b = (Symbol(s) for s in 'xyzab')
>>> Poly(x**2*y + 2*y + 1, x, y)
Poly(x**2*y + 2*y + 1, x, y, domain='ZZ')
>>> Poly(x**2/2 + a*x + b, x)
Poly(1/2*x**2 + a*x + b, x, domain='QQ[a,b]')
>>> Poly(y*x + sin(z) + sqrt(2))
Poly(x*y + (sin(z)) + (sqrt(2)), x, y, sin(z), sqrt(2), domain='ZZ')
>>> f, g = Poly((x + 1)*(x - 2)**2, x), Poly((x - 2)*(x + 3), x)
>>> f.gcd(g), f.degree(), f.LC(), f.resultant(g)
(Poly(x - 2, x, domain='ZZ'), 3, 1, 0)
>>> p, q = Poly(x**2/y - 1/(y + 1), x), Poly(x/y + 1, x)
>>> p
Poly(1/y*x**2 - 1/(y + 1), x, domain='ZZ(y)')
>>> p.div(q)
(Poly(x - y, x, domain='ZZ(y)'), Poly((y**2 + y - 1)/(y + 1), x, domain='ZZ(y)'))
>>> p.cancel(q), p.eval(x, 2)
((1/(y + 1), Poly((y + 1)*x**2 - y, x, domain='ZZ(y)'), Poly(x + y, x, domain='ZZ(y)')), (3*y + 4)/(y**2 + y))
>>> Poly(x**2 - y**2, x, domain='ZZ(y)').gcd(Poly(y*x + y**2, x))
Poly(x + y, x, domain='ZZ(y)')
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/polys/polytools.py (Poly), sympy/polys/polyutils.py
# (_sort_gens, _parallel_dict_from_expr),
# sympy/polys/constructor.py (construct_domain, the polynomial-ring and
# fraction-field cases), sympy/polys/domains/domain.py (unify_composite),
# sympy/polys/euclidtools.py (dmp_cancel), sympy/polys/densetools.py
# (dmp_ground_content, dmp_ground_monic), sympy/printing/str.py (_print_Poly)
# (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: a typed sparse representation over QQ with the domain label
# kept beside it, over a fraction field a numerator and a common
# denominator, over EX a sparse polynomial over the expression domain;
# the domains RR, ZZ_I and algebraic extensions not ported yet.
# ---------------------------------------------------------------------

from __future__ import annotations

import re
from fractions import Fraction
from math import gcd as integer_gcd
from typing import Callable, Final, Generic, Iterator, Literal, Optional, Sequence, TypeVar, Union, overload

import mpmath

from sympy_extras.core.parameters import evaluating
from sympy_extras.core._precision import working_precision

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic, TextSink
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.exprtools import decompose_power
from sympy_extras.core.function import expand
from sympy_extras.core.logic import Boolean
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, Integer, Number, Rational, number_from_fraction
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.symbol import Symbol

from builtins import pow as builtins_pow

from . import densearith, densebasic, densetools, euclidtools, factortools, sqfreetools
from .algebraicfactor import AlgebraicPolynomialRing, ext_factor_list, ext_gcd
from .domains import QQ, ZZ
from .domains.algebraicfield import AlgebraicField
from .domains.domain import Domain
from .domains.expressiondomain import EX
from .domains.gaussiandomains import QQ_I, ZZ_I, GaussianInteger, GaussianRational
from .domains.sparsefractionfield import SparseFracElement, SparseFractionField
from .domains.sparsepolynomialring import (IntegerPolynomialRing, IteratedPolynomialRing, RationalPolynomialRing,
                                           SparsePolynomialRing)
from .orderings import MonomialOrder, as_order
from .polyerrors import (CoercionFailed, ComputationFailed, GeneratorsError, GeneratorsNeeded, OperationNotSupported,
                         OptionError, PolynomialDivisionFailed, PolynomialError)
from .polyutils import dict_from_expr
from .rings import Monomial, PolyElement, PolyRing, monomial_div, monomial_divides, monomial_mul

__all__ = ['Poly', 'poly', 'degree', 'LC', 'gcd', 'lcm', 'gcd_list', 'lcm_list', 'resultant', 'discriminant', 'factor_list', 'sqf_list', 'cancel',
           'cancel_fraction', 'factor', 'factor_list_fraction', 'sqf', 'sqf_list_fraction', 'div', 'quo', 'rem', 'exquo',
           'pdiv', 'prem', 'pquo', 'pexquo', 'reduced', 'groebner', 'GroebnerBasis']

PolyLike = Union['Poly', ExprLike]
#: a monomial order or its name (``'lex'``, ``'grlex'``, ``'grevlex'``)
OrderLike = Union[str, MonomialOrder]
#: the option ``extension`` of SymPy's polynomial functions: ``True`` (the
#: algebraic numbers of the coefficients), an algebraic number or several
#: (:mod:`~sympy_extras.polys.numberfieldpolys`)
Extension = Union[None, bool, ExprLike, Sequence[ExprLike]]

# ---------------------------------------------------------------------
# the generators

# PORTED FROM SYMPY: sympy/polys/polyutils.py:_gens_order
_GENS_ORDER: dict[str, int] = {
    'a': 301, 'b': 302, 'c': 303, 'd': 304, 'e': 305, 'f': 306, 'g': 307, 'h': 308, 'i': 309, 'j': 310, 'k': 311,
    'l': 312, 'm': 313, 'n': 314, 'o': 315, 'p': 216, 'q': 217, 'r': 218, 's': 219, 't': 220, 'u': 221, 'v': 222,
    'w': 223, 'x': 124, 'y': 125, 'z': 126}
_MAX_ORDER = 1000
_RE_GEN = re.compile(r'^(.*?)(\d*)$')


# PORTED FROM SYMPY: sympy/polys/polyutils.py:_sort_gens
def _gen_key(gen: Expr) -> tuple[int, str, int, int]:
    match = _RE_GEN.match(str(gen))
    name, index = (match.group(1), match.group(2)) if match else (str(gen), '')
    # SymPy's dummies print with their number (Dummy_34), ours do not: the
    # creation index orders them as SymPy's names do
    from sympy_extras.core.symbol import Dummy
    created = gen.dummy_index if isinstance(gen, Dummy) else -1
    return (_GENS_ORDER.get(name, _MAX_ORDER), name, int(index) if index else 0, created)


def sort_gens(gens: Sequence[Expr]) -> tuple[Expr, ...]:
    """The generators in SymPy's order (``_sort_gens``)."""
    return tuple(sorted(gens, key=_gen_key))


def _expanded(e: Expr) -> Expr:
    """SymPy's ``_dict_from_expr`` expansion: ``expand()`` with its
    default hints (products, powers and logarithms)."""
    return expand(e)


def _factors(e: Expr) -> tuple[Expr, ...]:
    return e.args if isinstance(e, Mul) else (e,)


def _terms_of(e: Expr) -> tuple[Expr, ...]:
    return e.args if isinstance(e, Add) else (e,)


Decomposed = dict[Monomial, list[Expr]]


def _contains_generator(factor: Expr, g: Expr) -> bool:
    """Whether ``factor`` depends on the generator ``g``: a symbol only
    when it is free (SymPy's ``has`` also sees the bound variable of a
    ``CRootOf``, sympy-extras#25), another generator as a subtree."""
    return g in factor.free_symbols if isinstance(g, Symbol) else factor.has(g)


def _rational_power(e: Expr) -> tuple[Expr, Fraction]:
    """``(b, r)`` with ``e = b**r``, ``r`` the rational exponent."""
    if isinstance(e, Pow) and isinstance(e.exp, Rational):
        return e.base, Fraction(e.exp.p, e.exp.q)
    return e, Fraction(1)


def _power_generators(gens: Sequence[Expr]) -> dict[Expr, tuple[int, Fraction]]:
    """The generators ``b**r``, ``r`` a positive rational number: ``b ->
    (index, r)``. The other powers of ``b`` are powers of the generator
    (``x**4`` of ``x**2``) or no polynomials in it, never coefficients."""
    result: dict[Expr, tuple[int, Fraction]] = {}
    shared: set[Expr] = set()
    for i, g in enumerate(gens):
        base, r = _rational_power(g)
        if isinstance(g, Pow) and r > 0 and not base.is_number and base not in gens:
            if base in result:
                shared.add(base)
            result[base] = (i, r)
    # sqrt(x) and x**(1/3) together are not independent: left alone
    return {base: found for base, found in result.items() if base not in shared}


def _evaluated_number(factor: Expr) -> Expr:
    """An integer power of a rational number written unevaluated (``3/2``
    built under ``evaluate(False)`` is ``3*2**(-1)``) as the number, which
    is a coefficient; any other factor as it is. Known bugs, batch 31:
    ``2**(-1)`` was taken for a generator ``1/2``, and the gcd of ``2*x**2
    + 2*x + 3`` and ``x**2 + x + 3/2`` was 1."""
    if isinstance(factor, Pow) and isinstance(factor.base, Rational) and isinstance(factor.exp, Integer):
        return pow(factor.base, factor.exp)
    return factor


# PORTED FROM SYMPY: sympy/polys/polyutils.py:_parallel_dict_from_expr_if_gens (a generator x**2 added)
def _decompose_with_gens(e: Expr, gens: Sequence[Expr]) -> Decomposed:
    index = {g: i for i, g in enumerate(gens)}
    powers = _power_generators(gens)
    result: Decomposed = {}
    for term in _terms_of(_expanded(e)):
        coefficient: list[Expr] = []
        monomial = [0] * len(gens)
        for factor in _factors(term):
            factor = _evaluated_number(factor)
            if isinstance(factor, Number):
                coefficient.append(factor)
                continue
            base, exponent = decompose_power(factor)
            if exponent < 0:
                exponent, base = -exponent, pow(base, Integer(-1))
            if base in index:
                # (added up: x*x built under evaluate(False) was the polynomial x)
                monomial[index[base]] += exponent
                continue
            root, power = _rational_power(factor)
            if root in powers:
                position, unit = powers[root]
                quotient = power / unit
                if quotient.denominator != 1 or quotient < 0:
                    raise PolynomialError('%s is not a power of the generator %s' % (factor, gens[position]))
                monomial[position] += int(quotient)
            elif not any(_contains_generator(factor, g) for g in gens):
                coefficient.append(factor)
            else:
                raise PolynomialError('%s contains an element of the set of generators.' % (factor,))
        result.setdefault(tuple(monomial), []).append(mul(*coefficient))
    return result


# PORTED FROM SYMPY: sympy/polys/polyutils.py:_parallel_dict_from_expr_no_gens
def _decompose_without_gens_many(exprs: Sequence[Expr], expand: bool = True
                                 ) -> tuple[list[Decomposed], tuple[Expr, ...]]:
    found: set[Expr] = set()
    raws: list[list[tuple[list[Expr], dict[Expr, int]]]] = []
    for e in exprs:
        raw: list[tuple[list[Expr], dict[Expr, int]]] = []
        for term in _terms_of(_expanded(e) if expand else e):
            coefficient: list[Expr] = []
            elements: dict[Expr, int] = {}
            for factor in _factors(term):
                factor = _evaluated_number(factor)
                if isinstance(factor, Number) or factor == I:
                    coefficient.append(factor)
                    continue
                base, exponent = decompose_power(factor)
                if exponent < 0:
                    exponent, base = -exponent, pow(base, Integer(-1))
                elements[base] = elements.get(base, 0) + exponent
                found.add(base)
            raw.append((coefficient, elements))
        raws.append(raw)
    gens = sort_gens(list(found))
    index = {g: i for i, g in enumerate(gens)}
    results: list[Decomposed] = []
    for raw in raws:
        result: Decomposed = {}
        for coefficient, elements in raw:
            monomial = [0] * len(gens)
            for base, exponent in elements.items():
                monomial[index[base]] = exponent
            result.setdefault(tuple(monomial), []).append(mul(*coefficient))
        results.append(result)
    return results, gens


def _decompose_without_gens(e: Expr) -> tuple[Decomposed, tuple[Expr, ...]]:
    decomposed, gens = _decompose_without_gens_many([e])
    return decomposed[0], gens


# ---------------------------------------------------------------------
# the domain

class _Domain:
    """SymPy's domain of a ``Poly`` restricted to ``ZZ``, ``QQ``,
    ``ZZ[params]``, ``QQ[params]``, the fraction fields ``ZZ(params)``,
    ``QQ(params)`` and ``EX``: integral or rational coefficients,
    polynomial (or rational, ``fraction``) in the generators ``params`` of
    the domain (symbols, or transcendental numbers and functions as in
    ``ZZ[pi]``, ``ZZ[sin(1)]``, ``ZZ[exp(x)]``); with ``ex`` the
    coefficients are any expressions (SymPy's ``EX``); with ``algebraic``
    they are the elements of that number field ``QQ<alpha>``, generated
    by the algebraic atoms ``atoms`` (SymPy's ``AlgebraicField``, the
    option ``extension``)."""

    __slots__ = ('integral', 'params', 'fraction', 'ex', 'algebraic', 'atoms')

    def __init__(self, integral: bool, params: tuple[Expr, ...], fraction: bool = False, ex: bool = False,
                 algebraic: Optional[AlgebraicField] = None, atoms: tuple[Expr, ...] = ()) -> None:
        plain = ex or algebraic is not None
        self.integral: Final[bool] = integral and not plain
        self.params: Final[tuple[Expr, ...]] = () if plain else params
        self.fraction: Final[bool] = fraction and bool(params) and not plain
        self.ex: Final[bool] = ex
        self.algebraic: Final[Optional[AlgebraicField]] = None if ex else algebraic
        self.atoms: Final[tuple[Expr, ...]] = atoms if self.algebraic is not None else ()

    @property
    def name(self) -> str:
        if self.ex:
            return 'EX'
        if self.algebraic is not None:
            return self.algebraic.name
        ground = 'ZZ' if self.integral else 'QQ'
        if not self.params:
            return ground
        template = '%s(%s)' if self.fraction else '%s[%s]'
        return template % (ground, ','.join(str(p) for p in self.params))

    def __eq__(self, other: object) -> bool:
        return (isinstance(other, _Domain) and other.integral == self.integral and other.params == self.params
                and other.fraction == self.fraction and other.ex == self.ex and other.algebraic == self.algebraic)

    def __hash__(self) -> int:
        return hash(('_Domain', self.integral, self.params, self.fraction, self.ex, self.algebraic))

    def to_field(self) -> _Domain:
        """The fraction field of a polynomial domain (``ZZ[y]`` to
        ``ZZ(y)``; ``ZZ`` to ``QQ``), the domain itself for a field."""
        if self.ex or self.algebraic is not None:
            return self
        if not self.params:
            return _Domain(False, ())
        return _Domain(self.integral, self.params, True)


#: SymPy's ``EX``
_EX_DOMAIN: Final = _Domain(False, (), ex=True)

_DOMAIN_NAME = re.compile(r'^\s*(ZZ|QQ)\s*(?:\[([^\]]*)\]|\(([^)]*)\))?\s*$')


def _parse_domain(name: str, symbols: set[Basic]) -> _Domain:
    """The domain named ``ZZ``, ``QQ``, ``ZZ[a,b]``, ``QQ[a]``, ``ZZ(a,b)``,
    ``QQ(a)`` or ``EX``; the parameters are the symbols of ``symbols`` with
    those names (new symbols otherwise)."""
    if name.strip() == 'EX':
        return _EX_DOMAIN
    match = _DOMAIN_NAME.match(name)
    if match is None:
        raise OptionError('the domain %s is not ported (ZZ, QQ, ZZ[...], QQ[...], ZZ(...), QQ(...), EX)' % (name,))
    ground, ring, field = match.group(1), match.group(2), match.group(3)
    names = [n.strip() for n in (ring if ring is not None else field or '').split(',') if n.strip()]
    if (ring is not None or field is not None) and not names:
        raise OptionError('the domain %s has no generators' % (name,))
    by_name = {s.name: s for s in symbols if isinstance(s, Symbol)}
    params = tuple(by_name.get(n, Symbol(n)) for n in names)
    if len(set(params)) != len(params):
        raise OptionError('duplicated generators in the domain %s' % (name,))
    return _Domain(ground == 'ZZ', params, field is not None)


# PORTED FROM SYMPY: sympy/polys/domains/domain.py:Domain.unify_composite
def _unify_domains(a: _Domain, b: _Domain) -> _Domain:
    if a.ex or b.ex:
        return _EX_DOMAIN
    params = sort_gens(list(dict.fromkeys(a.params + b.params)))
    integral = a.integral and b.integral
    if a.fraction != b.fraction and (a.params if b.fraction else b.params) and not (
            not a.integral and not b.integral):
        # ZZ[x] and QQ(x), QQ[x] and ZZ(x): ZZ(x)
        integral = True
    return _Domain(integral, params, a.fraction or b.fraction)


def _terms_in(e: Expr, params: Sequence[Expr]) -> dict[Monomial, Fraction]:
    """:func:`~sympy_extras.polys.polyutils.dict_from_expr` in the
    parameters, which may have the same name: ``x + p - q`` was the
    polynomial ``x`` in ``x`` for two dummies named ``s``. Parameters
    which are not symbols (``pi``, ``sin(1)``, ``sqrt(x)``) are taken as
    the generators of :func:`_decompose_with_gens` (``x`` is ``sqrt(x)**2``);
    ``ValueError`` when ``e`` is no polynomial with rational coefficients
    in them."""
    symbols = [p for p in params if isinstance(p, Symbol)]
    if len(symbols) < len(params):
        try:
            decomposed = _decompose_with_gens(e, params)
        except PolynomialError as error:
            raise ValueError(str(error)) from None
        terms: dict[Monomial, Fraction] = {}
        for m, cs in decomposed.items():
            c = add(*cs)
            if not isinstance(c, Rational):
                raise ValueError('%s is not a polynomial in %s' % (e, ', '.join(str(p) for p in params)))
            if c.p:
                terms[m] = c.as_fraction()
        return terms
    names = [p.name for p in symbols]
    if len(set(names)) == len(names):
        return dict_from_expr(e, names, QQ)
    names = ['_p%d' % i for i in range(len(params))]
    rule: dict[Basic, Basic] = {p: Symbol(name) for p, name in zip(params, names)}
    return dict_from_expr(as_expr(e.xreplace(rule)), names, QQ)


def _coefficient_dicts(c: Expr, params: Sequence[Expr]
                       ) -> Optional[tuple[dict[Monomial, Fraction], dict[Monomial, Fraction]]]:
    """The numerator and the denominator of a coefficient as polynomials in
    the parameters ``params`` (``as_numer_denom``), ``None`` when they
    are not polynomials."""
    numer, denom = c.as_numer_denom()
    try:
        return _terms_in(_expanded(numer), params), _terms_in(_expanded(denom), params)
    except (ValueError, CoercionFailed):
        return None


def _not_ported(c: Expr) -> Optional[str]:
    """The name of SymPy's domain for a number which no ported domain
    takes: ``RR`` for a float, ``ZZ_I`` for a Gaussian number (``None``
    for the others)."""
    from sympy_extras.core.numbers import Float
    if isinstance(c, Float):
        return 'RR'
    if c.has(I):
        return 'ZZ_I'
    return None


# PORTED FROM SYMPY: sympy/polys/constructor.py:construct_domain, _construct_simple (without extension),
# _construct_composite, _construct_expression
def _construct_domain(coefficients: Sequence[Expr]) -> _Domain:
    """SymPy's ``construct_domain`` without the option ``extension``:
    ``ZZ``/``QQ`` for rational numbers; otherwise the generators of the
    numerators and denominators (SymPy's ``parallel_dict_from_basic``)
    make a polynomial ring or a fraction field over ``ZZ``/``QQ``, unless
    one of them is an algebraic number (``sqrt(2)``, ``CRootOf``) or two
    of them share a symbol (``x`` and ``sin(x)``): then ``EX``. Floats
    (``RR``) and ``I`` (``ZZ_I``) are not ported (``CoercionFailed``)."""
    if all(isinstance(c, Rational) for c in coefficients):
        integral = all(isinstance(c, Integer) for c in coefficients)
        return _Domain(integral, ())
    for c in coefficients:
        if c.is_number:
            unported = _not_ported(c)
            if unported is not None:
                raise CoercionFailed('the domain %s of %s is not ported yet' % (unported, c))
    numers: list[Expr] = []
    denoms: list[Expr] = []
    for c in coefficients:
        numer, denom = c.as_numer_denom()
        numers.append(numer)
        denoms.append(denom)
    decomposed, gens = _decompose_without_gens_many(numers + denoms)
    if not gens:
        return _EX_DOMAIN
    if any(g.is_number and g.is_algebraic for g in gens):
        # number-like generators: SymPy's EX
        return _EX_DOMAIN
    seen: set[Basic] = set()
    for g in gens:
        symbols = g.free_symbols
        if seen & symbols:
            # there could be algebraic relations between the generators
            return _EX_DOMAIN
        seen |= symbols
    values: list[Expr] = [v for terms in decomposed for cs in terms.values() for v in cs]
    for v in values:
        unported = _not_ported(v)
        if unported is not None:
            raise CoercionFailed('the domain %s[...] of %s is not ported yet' % (unported, v))
        if not isinstance(v, Rational):
            return _EX_DOMAIN
    k = len(coefficients)
    zeros = tuple(0 for _ in gens)
    fraction = any(len(d) > 1 or zeros not in d for d in decomposed[k:])
    integral = True
    if fraction:
        for terms in decomposed:
            for cs in terms.values():
                if not isinstance(add(*cs), Integer):
                    integral = False
    else:
        for numer_terms, denom_terms in zip(decomposed[:k], decomposed[k:]):
            d = add(*denom_terms[zeros])
            for cs in numer_terms.values():
                if not isinstance(mul(add(*cs), pow(d, Integer(-1))), Integer):
                    integral = False
    return _Domain(integral, gens, fraction)


# ---------------------------------------------------------------------
# Poly

def _internal_names(n_gens: int, n_params: int) -> list[str]:
    return ['_g%d' % i for i in range(n_gens)] + ['_p%d' % i for i in range(n_params)]


T = TypeVar('T')


def _multivariate_division(f: Sequence[tuple[Monomial, Expr]], g: Sequence[tuple[Monomial, Expr]], K: Domain[T],
                           convert: Callable[[Expr], T], to_expr: Callable[[T], Expr]
                           ) -> tuple[list[tuple[Monomial, Expr]], list[tuple[Monomial, Expr]]]:
    """The terms of the quotient and of the remainder of the recursive
    division over the field ``K`` (:func:`_recursive_division`)."""
    quotient, remainder = _recursive_division({m: convert(c) for m, c in f}, {m: convert(c) for m, c in g}, K)
    return [(m, to_expr(c)) for m, c in quotient.items()], [(m, to_expr(c)) for m, c in remainder.items()]


# PORTED FROM SYMPY: sympy/polys/densearith.py:dmp_ff_div, dmp_rr_div (on dictionaries of monomials)
def _recursive_division(f: dict[Monomial, T], g: dict[Monomial, T], K: Domain[T]
                        ) -> tuple[dict[Monomial, T], dict[Monomial, T]]:
    """Division in the first variable, whose leading coefficients are
    divided in the same way in the others: it stops at the first one
    which is not divisible, and what is left is the remainder (which may
    have terms divisible by the leading term of ``g``). Over a ring which
    is not a field (``ZZ``: SymPy's ``dmp_rr_div``) a constant which the
    constant of ``g`` does not divide exactly is not divisible."""
    if not f:
        return {}, {}
    if () in f:
        if not K.is_field:
            quotient_, rest_ = K.divmod(f[()], g[()])
            if not K.is_zero(rest_):
                return {}, dict(f)
            return {(): quotient_}, {}
        return {(): K.quo(f[()], g[()])}, {}
    remainder = dict(f)
    quotient: dict[Monomial, T] = {}
    n = max(m[0] for m in g)
    lead = {m[1:]: c for m, c in g.items() if m[0] == n}
    while remainder:
        top = max(m[0] for m in remainder)
        if top < n:
            break
        factor_, rest = _recursive_division({m[1:]: c for m, c in remainder.items() if m[0] == top}, lead, K)
        if rest:
            break
        for shift, c in factor_.items():
            quotient[(top - n,) + shift] = c
            for m, d in g.items():
                place = tuple(i + j for i, j in zip(m, (top - n,) + shift))
                value = K.sub(remainder.get(place, K.zero), K.mul(c, d))
                if K.is_zero(value):
                    remainder.pop(place, None)
                else:
                    remainder[place] = value
    return quotient, remainder


def _leading_in_first(f: PolyElement[T]) -> PolyElement[T]:
    """The leading coefficient of ``f`` in its first variable, a
    polynomial in the others (of the same ring)."""
    d = f.degree_in(0)
    return PolyElement({(0,) + m[1:]: c for m, c in f.terms.items() if m[0] == d}, f.ring)


# PORTED FROM SYMPY: sympy/polys/densearith.py:dmp_pdiv (on sparse polynomials, the first variable the main one)
def _pseudo_division(f: PolyElement[T], g: PolyElement[T]) -> tuple[PolyElement[T], PolyElement[T]]:
    """The pseudo-quotient and the pseudo-remainder in the first variable:
    ``lc(g)**(deg(f) - deg(g) + 1)*f = q*g + r`` with ``deg(r) < deg(g)``,
    the degrees and the leading coefficient ``lc(g)`` (a polynomial in the
    other variables) in the first variable; ``(0, f)`` when ``deg(f) <
    deg(g)``. Only the operations of the ring are used: the results have
    coefficients in the domain of ``f`` and ``g`` (fraction-free)."""
    ring = f.ring
    dg = g.degree_in(0)
    df = f.degree_in(0)
    if df < dg:
        return ring.zero, f
    lc_g = _leading_in_first(g)
    q, r, dr = ring.zero, f, df
    n = df - dg + 1
    while True:
        lc_r = _leading_in_first(r)
        n -= 1
        shift = (dr - dg,) + tuple(0 for _ in range(ring.ngens - 1))
        q = q * lc_g + lc_r.mul_monom(shift)
        r = r * lc_g - (g * lc_r).mul_monom(shift)
        previous, dr = dr, r.degree_in(0)
        if dr < dg:
            break
        if not dr < previous:
            raise PolynomialDivisionFailed('the pseudo-division of %s by %s does not end' % (f, g))
    c = lc_g ** n
    return q * c, r * c


def _ex_monic(f: PolyElement[Expr]) -> PolyElement[Expr]:
    """``f`` over ``EX`` divided by its leading coefficient (lex,
    SymPy's ``dmp_ground_monic``)."""
    if not f.terms:
        return f
    lc = f.terms[max(f.terms)]
    if EX.is_one(lc):
        return f
    return f.ring.from_dict({m: EX.quo(c, lc) for m, c in f.terms.items()})


def _ex_exquo(f: PolyElement[Expr], g: PolyElement[Expr]) -> PolyElement[Expr]:
    """The exact quotient over ``EX`` by the recursive division
    (``ExactQuotientFailed`` when the remainder is not zero)."""
    q, r = _recursive_division(dict(f.terms), dict(g.terms), EX)
    if r:
        from .polyerrors import ExactQuotientFailed
        raise ExactQuotientFailed('%s does not divide %s' % (g, f))
    return f.ring.from_dict(q)


# PORTED FROM SYMPY: sympy/polys/euclidtools.py:dup_ff_prs_gcd, dmp_ff_prs_gcd (over EX)
def _ex_gcd(f: PolyElement[Expr], g: PolyElement[Expr]) -> PolyElement[Expr]:
    """The monic gcd over ``EX``: in one generator the last subresultant
    made monic, in several the gcd of the sparse ring over ``EX`` made
    monic."""
    ring = f.ring
    if not f.terms:
        return _ex_monic(g)
    if not g.terms:
        return _ex_monic(f)
    if ring.ngens == 1:
        df = densebasic.dup_from_dict({m[0]: c for m, c in f.terms.items()}, EX)
        dg = densebasic.dup_from_dict({m[0]: c for m, c in g.terms.items()}, EX)
        h = densetools.dup_monic(euclidtools.dup_subresultants(df, dg, EX)[-1], EX)
        d = len(h) - 1
        return ring.from_dict({(d - i,): c for i, c in enumerate(h)})
    R = SparsePolynomialRing(EX, ring.names)
    return _ex_monic(ring.from_dict(dict(R.gcd(R.ring.from_dict(dict(f.terms)), R.ring.from_dict(dict(g.terms))).terms)))


def _ex_resultant_first(f: PolyElement[Expr], g: PolyElement[Expr]) -> PolyElement[Expr]:
    """The resultant over ``EX`` in the first variable, as a polynomial
    of the ring constant in it."""
    ring = f.ring
    names = ring.names
    if len(names) == 1:
        rf = densebasic.dup_from_dict({m[0]: c for m, c in f.terms.items()}, EX)
        rg = densebasic.dup_from_dict({m[0]: c for m, c in g.terms.items()}, EX)
        return ring.from_dict({(0,): euclidtools.dup_resultant(rf, rg, EX)})
    R = SparsePolynomialRing(EX, names)
    inner = SparsePolynomialRing(EX, names[1:])
    value = euclidtools.dup_prs_resultant(R.to_univariate(R.ring.from_dict(dict(f.terms)), inner),
                                          R.to_univariate(R.ring.from_dict(dict(g.terms)), inner), inner)
    return ring.from_dict({(0,) + m: c for m, c in value.terms.items()})


def _ex_from_coefficients(coefficients: dict[Monomial, Expr], gens: tuple[Expr, ...]) -> PolyElement[Expr]:
    """The representation over ``EX`` of the coefficients (a coefficient
    whose normal form is zero dropped)."""
    ring = PolyRing(EX, _internal_names(len(gens), 0))
    return ring.from_dict({m: EX.from_expr(c) for m, c in coefficients.items()})


# PORTED FROM SYMPY: sympy/polys/polytools.py:Poly
class Poly:
    """A polynomial in ``gens`` with coefficients in a domain (``ZZ``,
    ``QQ``, ``ZZ[a, b]``, ``QQ[a, b]``, ``ZZ(a, b)``, ``QQ(a, b)``, the
    generators of the domain symbols or transcendental numbers such as
    ``pi``, or ``EX``; the domain named by ``domain`` when it is given;
    the number field ``QQ<alpha>`` of the option ``extension``).

    >>> from sympy_extras.core import Symbol, pi, sqrt
    >>> x = Symbol('x')
    >>> Poly(x - pi, x), Poly(x**2 - sqrt(2), x)
    (Poly(x - pi, x, domain='ZZ[pi]'), Poly(x**2 - sqrt(2), x, domain='EX'))
    >>> Poly(x**2 - 2, x, domain='EX').div(Poly(x - sqrt(2), x))
    (Poly(x + sqrt(2), x, domain='EX'), Poly(0, x, domain='EX'))
    >>> p = Poly(x**2 - 2, x, extension=sqrt(2))
    >>> p, p.factor_list()
    (Poly(x**2 - 2, x, domain='QQ<sqrt(2)>'), (1, [(Poly(x - sqrt(2), x, domain='QQ<sqrt(2)>'), 1), (Poly(x + sqrt(2), x, domain='QQ<sqrt(2)>'), 1)]))

    Over a fraction field the polynomial is ``rep/den``: ``rep`` a
    polynomial in the generators and the parameters, ``den`` one in the
    parameters only, both with integer coefficients, without common factor
    and the leading coefficient of ``den`` positive."""

    __slots__ = ('_qrep', '_gens', '_domain', '_den', '_ex', '_alg')

    def __init__(self, expr: PolyLike, *gens: ExprLike, domain: Optional[str] = None,
                 extension: Extension = None) -> None:
        if extension is not None and extension is not False:
            if domain is not None:
                raise OptionError("the options 'domain' and 'extension' are exclusive")
            if isinstance(expr, Poly):
                gens = gens or expr.gens
                expr = expr.as_expr()
            found = _algebraic_polys([to_expr(expr)], tuple(to_expr(g) for g in gens), extension)
            if found is not None:
                converted = found[0]
                self._qrep: PolyElement[Fraction] = converted._qrep
                self._gens: tuple[Expr, ...] = converted._gens
                self._domain: _Domain = converted._domain
                self._den: Optional[PolyElement[Fraction]] = None
                self._ex: Optional[PolyElement[Expr]] = None
                self._alg: Optional[PolyElement[list[Fraction]]] = converted._alg
                return
        if isinstance(expr, Poly):
            if gens and tuple(to_expr(g) for g in gens) != expr.gens:
                if expr._alg is not None and domain is None:
                    # other generators over the same number field
                    try:
                        regenerated = _algebraic_polys([expr.as_expr()], tuple(to_expr(g) for g in gens),
                                                       list(expr._domain.atoms))
                    except CoercionFailed:
                        # a generator became a coefficient: EX, as for a sum with a parameter
                        regenerated = None
                    if regenerated is not None:
                        self._qrep, self._gens = regenerated[0]._qrep, regenerated[0]._gens
                        self._domain, self._den, self._ex = regenerated[0]._domain, None, None
                        self._alg = regenerated[0]._alg
                        return
                expr = expr.as_expr()
            else:
                source = expr
                if domain is not None:
                    source = expr._set_domain(_parse_domain(domain, expr.free_symbols))
                self._qrep = source._qrep
                self._gens = source._gens
                self._domain = source._domain
                self._den = source._den
                self._ex = source._ex
                self._alg = source._alg
                return
        e = to_expr(expr)
        if e.is_commutative is False:
            raise PolynomialError('non-commutative expressions are not supported')
        self._alg = None
        if gens:
            generators = tuple(to_expr(g) for g in gens)
            if len(set(generators)) != len(generators):
                raise GeneratorsError('duplicated generators: %s' % (generators,))
            decomposed = _decompose_with_gens(e, generators)
        else:
            decomposed, generators = _decompose_without_gens(e)
            if not generators:
                raise GeneratorsNeeded('specify generators to give %s a polynomial representation' % (e,))
        coefficients = {m: add(*cs) for m, cs in decomposed.items()}
        natural = _construct_domain(list(coefficients.values()))
        self._gens = generators
        self._domain = natural
        self._ex = None
        if natural.ex:
            self._qrep = PolyRing(QQ, _internal_names(len(generators), 0)).zero
            self._den = None
            self._ex = _ex_from_coefficients(coefficients, generators)
        elif natural.fraction:
            self._qrep, self._den = _fraction_from_coefficients(coefficients, generators, natural)
        else:
            self._qrep = _rep_from_coefficients(coefficients, generators, natural)
            self._den = None
        if domain is not None:
            converted = self._set_domain(_parse_domain(domain, set(e.free_symbols)))
            self._qrep, self._domain, self._den = converted._qrep, converted._domain, converted._den
            self._ex = converted._ex

    @classmethod
    def _new(cls, rep: PolyElement[Fraction], gens: tuple[Expr, ...], domain: _Domain,
             den: Optional[PolyElement[Fraction]] = None) -> Poly:
        """The polynomial of a representation (its ring having the
        internal names of ``gens`` and the domain's parameters); over a
        fraction field ``rep/den`` (``den`` one when it is not given),
        which must be reduced (:func:`_reduce_fraction`)."""
        obj = cls.__new__(cls)
        obj._qrep = rep
        obj._gens = gens
        obj._domain = domain
        obj._den = (den if den is not None else rep.ring.one) if domain.fraction else None
        obj._ex = None
        obj._alg = None
        return obj

    @classmethod
    def _new_ex(cls, rep: PolyElement[Expr], gens: tuple[Expr, ...]) -> Poly:
        """The polynomial over ``EX`` of a representation over
        :data:`~sympy_extras.polys.domains.expressiondomain.EX` (its ring
        having the internal names of ``gens``)."""
        obj = cls.__new__(cls)
        obj._qrep = PolyRing(QQ, _internal_names(len(gens), 0)).zero
        obj._gens = gens
        obj._domain = _EX_DOMAIN
        obj._den = None
        obj._ex = rep
        obj._alg = None
        return obj

    @classmethod
    def _new_alg(cls, rep: PolyElement[list[Fraction]], gens: tuple[Expr, ...], domain: _Domain) -> Poly:
        """The polynomial over the number field of ``domain`` of a
        representation over its
        :class:`~sympy_extras.polys.domains.algebraicfield.AlgebraicField`
        (its ring having the internal names of ``gens``)."""
        obj = cls.__new__(cls)
        obj._qrep = PolyRing(QQ, _internal_names(len(gens), 0)).zero
        obj._gens = gens
        obj._domain = domain
        obj._den = None
        obj._ex = None
        obj._alg = rep
        return obj

    @property
    def _rep(self) -> PolyElement[Fraction]:
        """The rational representation; ``CoercionFailed`` over ``EX``,
        whose methods use :attr:`_ex` (no method can take the placeholder
        for the polynomial; a caller which falls back on the error of a
        domain which is not ported keeps doing so)."""
        if self._ex is not None:
            raise CoercionFailed('this operation is not ported over EX (%s)' % (self,))
        if self._alg is not None:
            raise CoercionFailed('this operation is not ported over %s (%s)' % (self._domain.name, self))
        return self._qrep

    def _fraction(self, rep: PolyElement[Fraction], den: PolyElement[Fraction],
                  domain: Optional[_Domain] = None) -> Poly:
        """``rep/den`` reduced, over the fraction field of the domain (or
        over ``domain``)."""
        target = domain if domain is not None else self._domain.to_field()
        p, q = _reduce_fraction(rep, den)
        return Poly._new(p, self._gens, target, q)

    @property
    def den(self) -> PolyElement[Fraction]:
        """The denominator of the representation, a polynomial in the
        parameters of a fraction field (``1`` over the other domains)."""
        return self._den if self._den is not None else self._rep.ring.one

    def _numerator(self) -> Poly:
        """``rep`` as a polynomial over ``ZZ[params]`` (``self`` times the
        denominator of a fraction field)."""
        return Poly._new(self._rep, self._gens, _Domain(True, self._domain.params))

    def _set_domain(self, domain: _Domain) -> Poly:
        """The polynomial over ``domain``, which must contain its domain
        (SymPy's ``Poly(..., domain=...)``; ``CoercionFailed`` otherwise)."""
        if domain == self._domain:
            return self
        if domain.ex:
            return self._to_ex()
        if domain.algebraic is not None or self._alg is not None:
            return self._algebraic_converted(domain)
        if self._domain.ex:
            # SymPy's conversion from EX: each coefficient into the domain
            natural = Poly(self.as_expr(), *self._gens)
            if natural._domain.ex:
                raise CoercionFailed('cannot convert %s into %s' % (self, domain.name))
            return natural._set_domain(domain)
        own = self._domain
        if (not set(own.params) <= set(domain.params) or (own.fraction and not domain.fraction)
                or (domain.integral and not domain.fraction and not own.integral)):
            raise CoercionFailed('cannot convert %s into %s' % (self, domain.name))
        return self._converted(domain)

    @classmethod
    def from_dict(cls, terms: dict[Monomial, Union[int, Fraction]], *gens: ExprLike) -> Poly:
        """The polynomial with the rational coefficients ``terms`` (a
        monomial in ``gens`` to its coefficient) over ``ZZ`` when they are
        integers, ``QQ`` otherwise (SymPy's ``Poly.from_dict``)."""
        generators = tuple(to_expr(g) for g in gens)
        if not generators:
            raise GeneratorsNeeded("generators are needed to build a polynomial from a dictionary")
        if len(set(generators)) != len(generators):
            raise GeneratorsError('duplicated generators: %s' % (generators,))
        values: dict[Monomial, Fraction] = {}
        for m, c in terms.items():
            if len(m) != len(generators):
                raise PolynomialError('the monomial %s does not match the generators %s' % (m, generators))
            if c:
                values[m] = values.get(m, Fraction(0)) + Fraction(c)
        ring = PolyRing(QQ, _internal_names(len(generators), 0))
        integral = all(c.denominator == 1 for c in values.values())
        return cls._new(ring.from_dict(values), generators, _Domain(integral, ()))

    @property
    def rep(self) -> PolyElement[Fraction]:
        """The representation: a sparse polynomial over ``QQ`` in the
        generators followed by the parameters of the domain (internal
        variable names); over a fraction field the numerator, the
        polynomial being ``rep/den``. ``CoercionFailed`` over ``EX``
        (:attr:`ex_rep`)."""
        return self._rep

    @property
    def ex_rep(self) -> PolyElement[Expr]:
        """The representation over ``EX``: a sparse polynomial in the
        generators (internal variable names) over
        :data:`~sympy_extras.polys.domains.expressiondomain.EX`; the
        polynomial converted to ``EX`` over the other domains."""
        ex = self._to_ex()._ex
        if ex is None:
            raise OperationNotSupported('no representation over EX')
        return ex

    @property
    def is_ex(self) -> bool:
        """Whether the domain is ``EX``."""
        return self._ex is not None

    @property
    def is_algebraic(self) -> bool:
        """Whether the domain is a number field ``QQ<alpha>`` (the option
        ``extension``)."""
        return self._alg is not None

    @property
    def alg_rep(self) -> PolyElement[list[Fraction]]:
        """The representation over a number field ``QQ<alpha>``: a sparse
        polynomial in the generators (internal variable names) over the
        :class:`~sympy_extras.polys.domains.algebraicfield.AlgebraicField`;
        ``CoercionFailed`` over the other domains."""
        if self._alg is None:
            raise CoercionFailed('%s is not over an algebraic field' % (self,))
        return self._alg

    @property
    def is_fraction_field(self) -> bool:
        """Whether the domain is a fraction field ``ZZ(params)`` or
        ``QQ(params)``."""
        return self._domain.fraction

    @property
    def is_integral(self) -> bool:
        """Whether the domain is ``ZZ`` or ``ZZ[params]``."""
        return self._domain.integral

    # -- structure

    @property
    def gens(self) -> tuple[Expr, ...]:
        return self._gens

    @property
    def gen(self) -> Expr:
        return self._gens[0]

    @property
    def domain(self) -> str:
        """The name of the domain (SymPy's ``Poly.domain``, printed)."""
        return self._domain.name

    def get_domain(self) -> str:
        return self._domain.name

    @property
    def free_symbols(self) -> set[Basic]:
        symbols: set[Basic] = set()
        for g in self._gens:
            symbols |= g.free_symbols
        for p in self._domain.params:
            symbols |= p.free_symbols
        if self._ex is not None:
            for c in self._ex.terms.values():
                symbols |= c.free_symbols
        return symbols

    @property
    def is_univariate(self) -> bool:
        return len(self._gens) == 1

    @property
    def is_multivariate(self) -> bool:
        return len(self._gens) > 1

    def _split(self) -> dict[Monomial, dict[Monomial, Fraction]]:
        """The terms grouped by the monomial in the generators, each with
        its coefficient as terms in the domain's parameters."""
        n = len(self._gens)
        grouped: dict[Monomial, dict[Monomial, Fraction]] = {}
        for m, c in self._rep.terms.items():
            grouped.setdefault(m[:n], {})[m[n:]] = c
        return grouped

    def _coefficient_expr(self, terms: dict[Monomial, Fraction]) -> Expr:
        parts: list[Expr] = []
        for m, c in terms.items():
            factors: list[Expr] = [number_from_fraction(c)]
            for p, k in zip(self._domain.params, m):
                if k:
                    factors.append(pow(p, Integer(k)))
            parts.append(mul(*factors))
        return add(*parts)

    def _param_terms(self, f: PolyElement[Fraction]) -> dict[Monomial, Fraction]:
        """The terms of a polynomial of the ring which is free of the
        generators, as terms in the parameters."""
        n = len(self._gens)
        return {m[n:]: c for m, c in f.terms.items()}

    # PORTED FROM SYMPY: sympy/polys/fields.py:FracElement.as_expr (in lowest terms by PolyElement.cancel)
    def _fraction_expr(self, numer: dict[Monomial, Fraction], denom: dict[Monomial, Fraction]) -> Expr:
        """``numer/denom`` (terms in the parameters) in lowest terms, as
        SymPy writes an element of ``ZZ(params)``: ``p/q`` with integer
        polynomials, the leading coefficient of ``q`` positive."""
        if not numer:
            return Integer(0)
        if len(denom) == 1 and not any(next(iter(denom))):
            d = next(iter(denom.values()))
            if d == 1:
                return self._coefficient_expr(numer)
        Z = IntegerPolynomialRing(['_p%d' % i for i in range(len(self._domain.params))])
        scale = _denominators_lcm_of(list(numer.values()) + list(denom.values()))
        p, q = Z.cancel(Z.ring.from_dict({m: int(c * scale) for m, c in numer.items()}),
                        Z.ring.from_dict({m: int(c * scale) for m, c in denom.items()}))
        numer_expr = self._coefficient_expr({m: Fraction(c) for m, c in p.terms.items()})
        if Z.is_one(q):
            return numer_expr
        return mul(numer_expr, pow(self._coefficient_expr({m: Fraction(c) for m, c in q.terms.items()}), Integer(-1)))

    def terms(self) -> list[tuple[Monomial, Expr]]:
        """The terms ``(monomial, coefficient)`` in lex order, the
        coefficients as expressions."""
        if self._ex is not None:
            ex = self._ex
            return [(m, ex.terms[m]) for m in sorted(ex.terms, reverse=True)]
        if self._alg is not None:
            alg = self._alg
            return [(m, self._alg_expr(alg.terms[m])) for m in sorted(alg.terms, reverse=True)]
        grouped = self._split()
        if self._den is not None:
            denom = self._param_terms(self._den)
            return [(m, self._fraction_expr(grouped[m], denom)) for m in sorted(grouped, reverse=True)]
        return [(m, self._coefficient_expr(grouped[m])) for m in sorted(grouped, reverse=True)]

    def monoms(self) -> list[Monomial]:
        return [m for m, _ in self.terms()] or [tuple(0 for _ in self._gens)]

    def coeffs(self) -> list[Expr]:
        return [c for _, c in self.terms()] or [Integer(0)]

    def as_dict(self) -> dict[Monomial, Expr]:
        return dict(self.terms())

    def as_expr(self) -> Expr:
        parts: list[Expr] = []
        for m, c in self.terms():
            factors = [c] + [pow(g, Integer(k)) for g, k in zip(self._gens, m) if k]
            parts.append(mul(*factors))
        return add(*parts)

    def LC(self) -> Expr:
        return self.coeffs()[0]

    def LM(self) -> Monomial:
        return self.monoms()[0]

    def LT(self) -> tuple[Monomial, Expr]:
        return (self.LM(), self.LC())

    def TC(self) -> Expr:
        coefficients = self.as_dict()
        return coefficients.get(tuple(0 for _ in self._gens), Integer(0))

    def coeff_monomial(self, monomial: Monomial) -> Expr:
        return self.as_dict().get(monomial, Integer(0))

    def nth(self, *exponents: int) -> Expr:
        return self.coeff_monomial(tuple(exponents))

    def all_coeffs(self) -> list[Expr]:
        """The coefficients of a univariate polynomial, from the leading one
        down to the constant, zeros included."""
        if len(self._gens) != 1:
            raise PolynomialError('multivariate polynomials not supported')
        coefficients = self.as_dict()
        n = self.degree()
        if n < 0:
            return [Integer(0)]
        return [coefficients.get((n - i,), Integer(0)) for i in range(n + 1)]

    def _gen_index(self, gen: Union[int, ExprLike]) -> int:
        if isinstance(gen, int):
            if not -len(self._gens) <= gen < len(self._gens):
                raise PolynomialError('-%s <= gen < %s expected, got %s' % (len(self._gens), len(self._gens), gen))
            return gen % len(self._gens)
        g = to_expr(gen)
        if g in self._gens:
            return self._gens.index(g)
        raise PolynomialError('a valid generator expected, got %s' % (g,))

    def degree(self, gen: Union[int, ExprLike] = 0) -> int:
        """The degree in ``gen`` (``-1`` for the zero polynomial; SymPy
        gives ``-oo``)."""
        i = self._gen_index(gen)
        monomials = self._monomials()
        if not monomials:
            return -1
        return max(m[i] for m in monomials)

    def _monomials(self) -> list[Monomial]:
        """The monomials in the generators of the representation (with
        repetitions over a polynomial domain)."""
        if self._ex is not None:
            return list(self._ex.terms)
        if self._alg is not None:
            return list(self._alg.terms)
        n = len(self._gens)
        return [m[:n] for m in self._rep.terms]

    def degree_list(self) -> tuple[int, ...]:
        return tuple(self.degree(i) for i in range(len(self._gens)))

    def total_degree(self) -> int:
        monomials = self._monomials()
        if not monomials:
            return -1
        return max(sum(m) for m in monomials)

    def length(self) -> int:
        return len(set(self._monomials()))

    @property
    def is_zero(self) -> bool:
        if self._ex is not None:
            return not self._ex.terms
        if self._alg is not None:
            return not self._alg.terms
        return not self._rep.terms

    @property
    def is_one(self) -> bool:
        if self._ex is not None:
            return self._ex == self._ex.ring.one
        if self._alg is not None:
            return self._alg == self._alg.ring.one
        return self._rep == self._rep.ring.one and (self._den is None or self._den == self._rep.ring.one)

    @property
    def is_ground(self) -> bool:
        return all(not any(m) for m in self._monomials())

    @property
    def is_monic(self) -> bool:
        return self.LC() == Integer(1)

    @property
    def is_linear(self) -> bool:
        return all(sum(m) <= 1 for m in self._monomials())

    @property
    def is_quadratic(self) -> bool:
        return all(sum(m) <= 2 for m in self._monomials())

    # -- printing

    def _repr_latex_(self) -> Optional[str]:
        """What a notebook shows: the LaTeX of the polynomial (see
        :mod:`sympy_extras.printing.interactive`)."""
        from sympy_extras.printing.interactive import repr_latex
        return repr_latex(self)

    def _repr_pretty_(self, p: TextSink, cycle: bool) -> None:
        """What IPython shows as text: the pretty form of the polynomial
        once ``init_printing`` was called, its string form before."""
        from sympy_extras.printing.interactive import repr_pretty
        repr_pretty(self, p, cycle)

    # PORTED FROM SYMPY: sympy/printing/str.py:StrPrinter._print_Poly
    def _srepr_atom(self) -> str:
        """The constructor call which :func:`~sympy_extras.core.srepr` gives."""
        from sympy_extras.core.printing import srepr
        return 'Poly(%s, %s, domain=%r)' % (srepr(self.as_expr()), ', '.join(srepr(g) for g in self.gens),
                                            str(self.domain))

    def __str__(self) -> str:
        def atom(e: Expr) -> str:
            text = str(e)
            return text if isinstance(e, (Symbol, Number)) else '(%s)' % text
        gens = [atom(g) for g in self._gens]
        pieces: list[str] = []
        for monomial, coefficient in self.terms():
            monomial_text = '*'.join(gens[i] if e == 1 else '%s**%d' % (gens[i], e)
                                     for i, e in enumerate(monomial) if e > 0)
            if isinstance(coefficient, Add):
                text = '(%s)' % coefficient if monomial_text else str(coefficient)
            else:
                if monomial_text and coefficient == Integer(1):
                    pieces.extend(['+', monomial_text])
                    continue
                if monomial_text and coefficient == Integer(-1):
                    pieces.extend(['-', monomial_text])
                    continue
                text = _print_coefficient(coefficient)
            term = text + '*' + monomial_text if monomial_text else text
            if term.startswith('-'):
                pieces.extend(['-', term[1:]])
            else:
                pieces.extend(['+', term])
        if not pieces:
            pieces = ['+', '0']
        if pieces[0] in ('-', '+'):
            sign = pieces.pop(0)
            if sign == '-':
                pieces[0] = '-' + pieces[0]
        names = [g[1:-1] if len(g) > 2 and g.startswith('(') and g.endswith(')') else g for g in gens]
        return "Poly(%s, %s, domain='%s')" % (' '.join(pieces), ', '.join(names), self._domain.name)

    __repr__ = __str__

    # -- comparison

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Poly):
            if self._gens != other._gens:
                return False
            if self._ex is not None or other._ex is not None:
                return (self._to_ex() - other._to_ex()).is_zero
            if self._alg is not None or other._alg is not None:
                try:
                    return (self - other).is_zero
                except (CoercionFailed, PolynomialError):
                    return self.as_expr() == other.as_expr()
            if self._domain.params == other._domain.params:
                # one ring: the representations are equal exactly when the
                # polynomials are (whatever ZZ or QQ says; the fractions
                # reduced)
                if self._den is None and other._den is None:
                    return self._rep.terms == other._rep.terms
                a = self if self._den is not None else self._converted(self._domain.to_field())
                b = other if other._den is not None else other._converted(other._domain.to_field())
                return a._rep.terms == b._rep.terms and a.den.terms == b.den.terms
            return self.as_expr() == other.as_expr()
        return NotImplemented

    def __hash__(self) -> int:
        # the monomials in the generators which have a nonzero
        # coefficient, whatever the parameters of the domain
        return hash(('Poly', self._gens, frozenset(self._monomials())))

    # -- arithmetic

    def _unified(self, other: PolyLike) -> tuple[Poly, Poly]:
        """``self`` and ``other`` over the same generators and domain."""
        if not isinstance(other, Poly):
            other = self._poly_like(to_expr(other), self._gens)
        if (self._alg is not None or other._alg is not None) and (other._domain != self._domain
                                                                  or other._gens != self._gens):
            return self._algebraic_unified(other)
        if other._gens != self._gens:
            gens = tuple(dict.fromkeys(self._gens + other._gens))
            # (the domains are unified too: x + 1 times a*y + 1 was x*y + x + y + 1)
            return Poly(self.as_expr(), *gens)._unified(Poly(other.as_expr(), *gens))
        if other._domain == self._domain:
            return self, other
        domain = _unify_domains(self._domain, other._domain)
        return self._converted(domain), other._converted(domain)

    def _converted(self, domain: _Domain) -> Poly:
        """The polynomial over a larger domain (more parameters, ``QQ`` for
        ``ZZ``, the fraction field of a polynomial ring, ``EX``)."""
        if domain.ex:
            return self._to_ex()
        if domain.algebraic is not None or self._alg is not None:
            return self._algebraic_converted(domain)
        n = len(self._gens)
        position = {p: i for i, p in enumerate(domain.params)}
        ring = PolyRing(QQ, _internal_names(n, len(domain.params)))
        if domain.params == self._domain.params:
            rep, den = self._rep, self._den
        else:
            def moved(f: PolyElement[Fraction]) -> PolyElement[Fraction]:
                terms: dict[Monomial, Fraction] = {}
                for m, c in f.terms.items():
                    exponents = [0] * len(domain.params)
                    for p, k in zip(self._domain.params, m[n:]):
                        exponents[position[p]] = k
                    terms[m[:n] + tuple(exponents)] = c
                return ring.from_dict(terms)
            rep = moved(self._rep)
            den = moved(self._den) if self._den is not None else None
        if not domain.fraction:
            return Poly._new(rep, self._gens, domain)
        if den is not None:
            return Poly._new(rep, self._gens, domain, den)
        p, q = _reduce_fraction(rep, rep.ring.one)
        return Poly._new(p, self._gens, domain, q)

    def _same_ring(self, rep: PolyElement[Fraction], integral: Optional[bool] = None) -> Poly:
        """A polynomial over the domain of ``self`` (or its ``ZZ``/``QQ``
        variant); over a fraction field the polynomial ``rep`` itself."""
        domain = self._domain if integral is None else _Domain(integral, self._domain.params, self._domain.fraction)
        if domain.fraction:
            p, q = _reduce_fraction(rep, rep.ring.one)
            return Poly._new(p, self._gens, domain, q)
        return Poly._new(rep, self._gens, domain)

    def __neg__(self) -> Poly:
        if self._ex is not None:
            return Poly._new_ex(-self._ex, self._gens)
        if self._alg is not None:
            return self._with_alg(-self._alg)
        if self._den is not None:
            return Poly._new(-self._rep, self._gens, self._domain, self._den)
        return self._same_ring(-self._rep)

    def __add__(self, other: PolyLike) -> Poly:
        a, b = self._unified(other)
        if a._ex is not None and b._ex is not None:
            return Poly._new_ex(a._ex + b._ex, a._gens)
        if a._alg is not None and b._alg is not None:
            return a._with_alg(a._alg + b._alg)
        if a._den is not None and b._den is not None:
            if a._den == b._den:
                return a._fraction(a._rep + b._rep, a._den)
            return a._fraction(a._rep * b._den + b._rep * a._den, a._den * b._den)
        return a._same_ring(a._rep + b._rep)

    def __radd__(self, other: PolyLike) -> Poly:
        return self.__add__(other)

    def __sub__(self, other: PolyLike) -> Poly:
        a, b = self._unified(other)
        if a._ex is not None and b._ex is not None:
            return Poly._new_ex(a._ex - b._ex, a._gens)
        if a._alg is not None and b._alg is not None:
            return a._with_alg(a._alg - b._alg)
        if a._den is not None:
            return a.__add__(-b)
        return a._same_ring(a._rep - b._rep)

    def __rsub__(self, other: PolyLike) -> Poly:
        return (-self).__add__(other)

    def __mul__(self, other: PolyLike) -> Poly:
        a, b = self._unified(other)
        if a._ex is not None and b._ex is not None:
            return Poly._new_ex(a._ex * b._ex, a._gens)
        if a._alg is not None and b._alg is not None:
            return a._with_alg(a._alg * b._alg)
        if a._den is not None and b._den is not None:
            return a._fraction(a._rep * b._rep, a._den * b._den)
        return a._same_ring(a._rep * b._rep)

    def __rmul__(self, other: PolyLike) -> Poly:
        return self.__mul__(other)

    def __pow__(self, n: int) -> Poly:
        if n < 0:
            raise PolynomialError('negative powers of a polynomial')
        if self._ex is not None:
            return Poly._new_ex(self._ex ** n, self._gens)
        if self._alg is not None:
            return self._with_alg(self._alg ** n)
        if self._den is not None:
            # the powers of a reduced fraction are reduced
            return Poly._new(self._rep ** n, self._gens, self._domain, self._den ** n)
        return self._same_ring(self._rep ** n)

    def diff(self, gen: Union[int, ExprLike] = 0) -> Poly:
        if self._ex is not None:
            return Poly._new_ex(self._ex.diff(self._gen_index(gen)), self._gens)
        if self._alg is not None:
            return self._with_alg(self._alg.diff(self._gen_index(gen)))
        if self._den is not None:
            return self._fraction(self._rep.diff(self._gen_index(gen)), self._den)
        return self._same_ring(self._rep.diff(self._gen_index(gen)))

    def eval(self, gen: Union[int, ExprLike], value: ExprLike) -> Union[Poly, Expr]:
        """The polynomial with ``gen`` set to ``value``: a polynomial in the
        other generators, or an expression when none is left."""
        i = self._gen_index(gen)
        point = to_expr(value)
        values = [point if j == i else g for j, g in enumerate(self._gens)]
        from sympy_extras.core.basic import Basic as _Basic
        substitution: dict[_Basic, _Basic] = {g: v for g, v in zip(self._gens, values) if g != v}
        result = self.as_expr()._xreplace_evaluated(substitution)
        if not isinstance(result, Expr):
            raise TypeError("an expression is expected")
        rest = self._gens[:i] + self._gens[i + 1:]
        result = _expanded(result)
        if self._den is not None:
            # SymPy evaluates in the fraction field: an element of it, a
            # polynomial over it
            if not rest:
                return self._domain_element_expr(result)
            evaluated = Poly(result, *rest)
            try:
                return evaluated._set_domain(self._domain)
            except CoercionFailed:
                return evaluated
        if self._ex is not None:
            # SymPy evaluates over EX: an element of it, a polynomial over it
            if not rest:
                return result
            return Poly(result, *rest)._to_ex()
        if self._alg is not None:
            # over the number field (that of the value too when it is not
            # in it): an element of it, a polynomial over it
            if not rest:
                return self._field_number(result)
            return self._poly_like(result, rest)
        if not rest:
            return result
        return Poly(result, *rest)

    def _domain_element_expr(self, e: Expr) -> Expr:
        """A rational function of the parameters in lowest terms, as SymPy
        writes the element of the fraction field (``e`` itself when it is
        not one)."""
        parts = _coefficient_dicts(e, self._domain.params)
        if parts is None:
            return e
        numer, denom = parts
        return self._fraction_expr(numer, denom)

    # -- the domain EX

    def _to_ex(self) -> Poly:
        """The polynomial over ``EX``."""
        if self._ex is not None:
            return self
        ring = PolyRing(EX, _internal_names(len(self._gens), 0))
        return Poly._new_ex(ring.from_dict({m: EX.from_expr(c) for m, c in self.terms()}), self._gens)

    def _ex_pair(self, other: PolyLike) -> Optional[tuple[PolyElement[Expr], PolyElement[Expr]]]:
        """The representations over ``EX`` of ``self`` and ``other`` when
        their common domain is ``EX`` (``None`` otherwise), with the
        generators of :meth:`_unified`."""
        a, b = self._unified(other)
        if a._ex is None or b._ex is None:
            return None
        return a._ex, b._ex

    def _with_ex(self, rep: PolyElement[Expr]) -> Poly:
        return Poly._new_ex(rep, self._gens)

    # -- a number field QQ<alpha> (the option extension)

    def _alg_field(self) -> AlgebraicField:
        K = self._domain.algebraic
        if K is None:
            raise CoercionFailed('%s is not over an algebraic field' % (self,))
        return K

    def _alg_expr(self, c: list[Fraction]) -> Expr:
        """An element of the number field as an expression in the atoms
        of the field (``sqrt(2) + sqrt(3)`` expanded in its powers)."""
        from .numberfieldpolys import number_field
        return number_field(self._domain.atoms).expr(c)

    def _with_alg(self, rep: PolyElement[list[Fraction]]) -> Poly:
        return Poly._new_alg(rep, self._gens, self._domain)

    def _poly_like(self, e: Expr, gens: tuple[Expr, ...]) -> Poly:
        """``e`` as a polynomial in ``gens``: over the number field of
        ``self`` when there is one (or over the field which the
        coefficients of ``e`` add to it; ``Poly(e, *gens)`` when they are
        not numbers)."""
        if self._alg is not None:
            try:
                found = _algebraic_polys([e], gens, list(self._domain.atoms))
            except (CoercionFailed, GeneratorsNeeded):
                found = None
            if found is not None:
                return found[0]
        return Poly(e, *gens)

    def _algebraic_unified(self, other: Poly) -> tuple[Poly, Poly]:
        """``self`` and ``other``, one of them over a number field, over
        one number field (that of the atoms of both): over ``EX`` when a
        coefficient is not a number (a parameter of a polynomial domain;
        SymPy goes to ``QQ<alpha>[y]``, not ported)."""
        gens = self._gens if other._gens == self._gens else tuple(dict.fromkeys(self._gens + other._gens))
        atoms = list(dict.fromkeys(self._domain.atoms + other._domain.atoms))
        exprs = [self.as_expr(), other.as_expr()]
        try:
            found = _algebraic_polys(exprs, gens, atoms)
        except CoercionFailed:
            found = None
        if found is not None and found[0]._domain == found[1]._domain:
            return found[0], found[1]
        return Poly(exprs[0], *gens)._to_ex(), Poly(exprs[1], *gens)._to_ex()

    def _algebraic_converted(self, domain: _Domain) -> Poly:
        """The polynomial over ``domain``, ``self`` or ``domain`` being
        over a number field (``CoercionFailed`` when a coefficient is not
        in it)."""
        if domain.algebraic is not None:
            found = _algebraic_polys([self.as_expr()], self._gens, list(domain.atoms))
            if found is None or found[0]._domain != domain:
                raise CoercionFailed('cannot convert %s into %s' % (self, domain.name))
            return found[0]
        natural = Poly(self.as_expr(), *self._gens)
        if natural._alg is not None or natural._domain.ex:
            raise CoercionFailed('cannot convert %s into %s' % (self, domain.name))
        return natural._set_domain(domain)

    def _field_number(self, e: Expr) -> Expr:
        """A number written as an element of the number field (``e``
        itself when it is not in it)."""
        from .numberfieldpolys import number_field
        F = number_field(self._domain.atoms)
        try:
            return F.expr(F.element(e))
        except (ValueError, ArithmeticError):
            return e

    def _alg_after_first_gen(self, value: PolyElement[list[Fraction]]) -> Union[Poly, Expr]:
        """:meth:`_after_first_gen` over the number field."""
        n = len(self._gens)
        K = self._alg_field()
        if n == 1:
            return self._alg_expr(value.terms.get((0,), K.zero))
        ring = PolyRing(K, _internal_names(n - 1, 0))
        return Poly._new_alg(ring.from_dict({m[1:]: c for m, c in value.terms.items()}), self._gens[1:], self._domain)

    # PORTED FROM SYMPY: sympy/polys/sqfreetools.py:dup_sqf_list (over an algebraic field)
    def _alg_sqf_list(self) -> tuple[Expr, list[tuple[Poly, int]]]:
        """The square-free decomposition over the number field: the
        leading coefficient and monic factors; in several generators the
        irreducible factors of each multiplicity multiplied together."""
        f = self._alg
        if f is None:
            raise CoercionFailed('not over an algebraic field')
        K = self._alg_field()
        if not f.terms:
            return (Integer(0), [])
        if len(self._gens) == 1:
            dense = densebasic.dup_from_dict({m[0]: c for m, c in f.terms.items()}, K)
            coefficient, factors = sqfreetools.dup_sqf_list(dense, K)
            result: list[tuple[Poly, int]] = []
            for g, k in factors:
                d = len(g) - 1
                result.append((self._with_alg(f.ring.from_dict({(d - i,): c for i, c in enumerate(g) if c})), k))
            return (self._alg_expr(coefficient), result)
        lc, irreducible = ext_factor_list(f)
        grouped: dict[int, PolyElement[list[Fraction]]] = {}
        for irreducible_factor, k in irreducible:
            grouped[k] = grouped[k] * irreducible_factor if k in grouped else irreducible_factor
        return (self._alg_expr(lc), [(self._with_alg(grouped[k]), k) for k in sorted(grouped)])

    # -- algorithms on the representation

    def _integer_rep(self, R: SparsePolynomialRing[int]) -> PolyElement[int]:
        return R.ring.from_dict({m: int(c) for m, c in self._rep.terms.items()})

    def _rational_rep(self, R: SparsePolynomialRing[Fraction]) -> PolyElement[Fraction]:
        return R.ring.from_dict(dict(self._rep.terms))

    def _from_integers(self, f: PolyElement[int]) -> Poly:
        return self._same_ring(self._rep.ring.from_dict({m: Fraction(c) for m, c in f.terms.items()}))

    def _from_rationals(self, f: PolyElement[Fraction]) -> Poly:
        return self._same_ring(self._rep.ring.from_dict(dict(f.terms)))

    def _integer_ring(self) -> SparsePolynomialRing[int]:
        names = _internal_names(len(self._gens), len(self._domain.params))
        if not self._domain.params:
            return IntegerPolynomialRing(names)
        return IteratedPolynomialRing(IntegerPolynomialRing(names[len(self._gens):]), names[:len(self._gens)])

    def _rational_ring(self) -> SparsePolynomialRing[Fraction]:
        names = _internal_names(len(self._gens), len(self._domain.params))
        if not self._domain.params:
            return RationalPolynomialRing(names)
        return IteratedPolynomialRing(RationalPolynomialRing(names[len(self._gens):]), names[:len(self._gens)])

    # PORTED FROM SYMPY: sympy/polys/euclidtools.py:dmp_inner_gcd (the domains ZZ, QQ, ZZ[y], QQ[y])
    def gcd(self, other: PolyLike) -> Poly:
        """SymPy's gcd: positive leading coefficient over ``ZZ``, monic over
        ``QQ``, ``dmp_rr_prs_gcd`` over ``ZZ[y]`` and ``QQ[y]`` (contents
        by the gcd of the parameter ring), monic (``dmp_ff_prs_gcd``) over
        a fraction field."""
        a, b = self._unified(other)
        if a._ex is not None and b._ex is not None:
            return a._with_ex(_ex_gcd(a._ex, b._ex))
        if a._alg is not None and b._alg is not None:
            return a._with_alg(ext_gcd(a._alg, b._alg))
        if a._den is not None:
            return a._ground_monic(a._numerator().gcd(b._numerator())._rep)
        if a._domain.integral:
            Z = a._integer_ring()
            return a._from_integers(Z.gcd(a._integer_rep(Z), b._integer_rep(Z)))
        Q = a._rational_ring()
        g = Q.gcd(a._rational_rep(Q), b._rational_rep(Q))
        if not a._domain.params and g.terms:
            g = g.exquo_ground(g.LC)
        return a._from_rationals(g)

    # PORTED FROM SYMPY: sympy/polys/euclidtools.py:dup_rr_lcm, dmp_rr_lcm, dup_ff_lcm, dmp_ff_lcm
    def lcm(self, other: PolyLike) -> Poly:
        a, b = self._unified(other)
        if a._ex is not None and b._ex is not None:
            # dmp_ff_lcm: the monic product over the gcd
            if a.is_zero or b.is_zero:
                return a._with_ex(a._ex.ring.zero)
            return a._with_ex(_ex_monic((a._ex * b._ex).exquo(_ex_gcd(a._ex, b._ex))))
        if a._alg is not None and b._alg is not None:
            # the monic product over the gcd, as over EX
            if a.is_zero or b.is_zero:
                return a._with_alg(a._alg.ring.zero)
            return a._with_alg((a._alg * b._alg).exquo(ext_gcd(a._alg, b._alg)).monic())
        if a.is_zero or b.is_zero:
            return a._same_ring(a._rep.ring.zero)
        if a._den is not None:
            return a._ground_monic(a._numerator().lcm(b._numerator())._rep)
        if a._domain.params:
            if a._domain.integral:
                Z = a._integer_ring()
                return a._from_integers(Z.lcm(a._integer_rep(Z), b._integer_rep(Z)))
            Q = a._rational_ring()
            return a._from_rationals(Q.lcm(a._rational_rep(Q), b._rational_rep(Q)))
        if not a._domain.integral:
            h = (a._rep * b._rep).exquo(a.gcd(b)._rep)
            return a._same_ring(h.exquo_ground(h.LC))
        fc, gc = _terms_gcd(list(a._rep.terms.values())), _terms_gcd(list(b._rep.terms.values()))
        f, g = a._rep.exquo_ground(Fraction(fc)), b._rep.exquo_ground(Fraction(gc))
        c = Fraction(fc * gc // integer_gcd(fc, gc))
        h = (f * g).exquo(a._same_ring(f).gcd(a._same_ring(g))._rep)
        if h.LC < 0:
            # SymPy normalises the sign for one generator only
            c = -c
        return a._same_ring(h.mul_ground(c))

    def cofactors(self, other: PolyLike) -> tuple[Poly, Poly, Poly]:
        a, b = self._unified(other)
        g = a.gcd(b)
        if g.is_zero:
            return g, a, b
        if a._ex is not None and b._ex is not None and g._ex is not None:
            return g, a._with_ex(_ex_exquo(a._ex, g._ex)), b._with_ex(_ex_exquo(b._ex, g._ex))
        if a._alg is not None and b._alg is not None and g._alg is not None:
            return g, a._with_alg(a._alg.exquo(g._alg)), b._with_alg(b._alg.exquo(g._alg))
        if a._den is not None:
            return g, a.exquo(g), b.exquo(g)
        return g, a._same_ring(a._rep.exquo(g._rep)), b._same_ring(b._rep.exquo(g._rep))

    def _ground_LC_rep(self, f: PolyElement[Fraction]) -> PolyElement[Fraction]:
        """The leading coefficient of ``f`` in the generators (lex, SymPy's
        ``dmp_ground_LC``) as a polynomial of the ring in the parameters."""
        n = len(self._gens)
        top = max(m[:n] for m in f.terms)
        zeros = tuple(0 for _ in range(n))
        return f.ring.from_dict({zeros + m[n:]: c for m, c in f.terms.items() if m[:n] == top})

    # PORTED FROM SYMPY: sympy/polys/densetools.py:dmp_ground_monic (over a fraction field)
    def _ground_monic(self, f: PolyElement[Fraction]) -> Poly:
        """``f`` divided by its leading coefficient in the generators, over
        the fraction field of the domain."""
        if not f.terms:
            return self._fraction(f, f.ring.one)
        return self._fraction(f, self._ground_LC_rep(f))

    def monic(self) -> Poly:
        """The polynomial divided by its leading coefficient: over the
        fraction field when that is not a number (SymPy's ``to_field``).

        Over ``ZZ[a]`` (or ``QQ[a]``) with a numeric leading coefficient the
        result stays in the polynomial ring: ``QQ[a]`` (``ZZ[a]`` when the
        polynomial is already monic), the smallest domain of the result.
        SymPy always goes to the fraction field, ``ZZ(a)``; the polynomial
        is the same (``==`` holds). For SymPy's domain build the polynomial
        over the fraction field first (``domain='ZZ(a)'``).

        Examples
        ========

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.polys.polytools import Poly
        >>> a, x = Symbol('a'), Symbol('x')
        >>> Poly(2*x + 2*a, x, domain='ZZ[a]').monic(), Poly(a*x + 1, x, domain='ZZ[a]').monic()
        (Poly(x + a, x, domain='QQ[a]'), Poly(x + 1/a, x, domain='ZZ(a)'))
        >>> Poly(2*x + 2*a, x, domain='ZZ(a)').monic()
        Poly(x + a, x, domain='ZZ(a)')
        """
        if self.is_zero:
            return self
        if self._ex is not None:
            return self._with_ex(_ex_monic(self._ex))
        if self._alg is not None:
            return self._with_alg(self._alg.monic())
        if self._den is not None:
            return self._ground_monic(self._rep)
        lc = self._rep.LC
        if self._domain.params:
            lead = self._split()[max(self._split())]
            if list(lead) != [tuple(0 for _ in self._domain.params)]:
                return self._ground_monic(self._rep)
        return self._same_ring(self._rep.exquo_ground(lc), integral=False if lc != 1 else None)

    def content(self) -> Expr:
        """The gcd of the coefficients (over a fraction field the gcd of
        their numerators over the lcm of their denominators, SymPy's
        ``Field.gcd``; over ``EX``, whose gcd is ``1``, one)."""
        if self._ex is not None or self._alg is not None:
            return Integer(0) if self.is_zero else Integer(1)
        if self._den is not None:
            if self.is_zero:
                return Integer(0)
            numer, denom = self._field_content()
            return self._ratio_expr(numer, denom)
        if self._domain.params:
            raise OperationNotSupported('the content over a polynomial domain is not ported yet')
        values = list(self._rep.terms.values())
        if not values:
            return Integer(0)
        if self._domain.integral:
            return Integer(_terms_gcd(values))
        return Integer(1) if values else Integer(0)

    def _ground_content_rep(self) -> PolyElement[Fraction]:
        """The content of ``rep`` (integer coefficients) in ``ZZ[params]``,
        with a positive leading coefficient, as a polynomial of the ring."""
        n = len(self._gens)
        names = self._rep.ring.names
        Z = IteratedPolynomialRing(IntegerPolynomialRing(names[n:]), names[:n])
        content = Z.ground_content(Z.ring.from_dict({m: int(c) for m, c in self._rep.terms.items()}))
        if content.terms and content.LC < 0:
            content = -content
        zeros = tuple(0 for _ in range(n))
        return self._rep.ring.from_dict({zeros + m: Fraction(c) for m, c in content.terms.items()})

    # -- the elements of SymPy's FracField: ZZ(params) and QQ(params), whose gcd
    # and lcm are those of ZZ[params] and QQ[params]

    def _embedded(self, f: PolyElement[Fraction]) -> PolyElement[Fraction]:
        """A polynomial in the parameters as one of the ring of ``rep``."""
        zeros = tuple(0 for _ in self._gens)
        return self._rep.ring.from_dict({zeros + m: c for m, c in f.terms.items()})

    def _ratio_expr(self, numer: dict[Monomial, Fraction], denom: dict[Monomial, Fraction]) -> Expr:
        """SymPy's ``FracElement.as_expr`` of an element in its normal form:
        ``numer/denom``."""
        numer_expr = self._coefficient_expr(numer)
        if denom == {tuple(0 for _ in self._domain.params): Fraction(1)}:
            return numer_expr
        return mul(numer_expr, pow(self._coefficient_expr(denom), Integer(-1)))

    def _field_content(self) -> tuple[dict[Monomial, Fraction], dict[Monomial, Fraction]]:
        """The content over the fraction field, as SymPy computes it
        (:func:`_folded_field_content`): its numerator and denominator as
        terms in the parameters."""
        names = _internal_names(0, len(self._domain.params))
        den = self._param_terms(self.den)
        if self._domain.integral:
            FZ = SparseFractionField(IntegerPolynomialRing(names))
            dz = FZ.ring.ring.from_dict({m: int(c) for m, c in den.items()})
            cz = _folded_field_content(FZ, {m: FZ.new(FZ.ring.ring.from_dict({k: int(v) for k, v in terms.items()}), dz)
                                            for m, terms in self._split().items()})
            return ({m: Fraction(c) for m, c in cz.numer.terms.items()},
                    {m: Fraction(c) for m, c in cz.denom.terms.items()})
        FQ = SparseFractionField(RationalPolynomialRing(names))
        dq = FQ.ring.ring.from_dict(den)
        cq = _folded_field_content(FQ, {m: FQ.new(FQ.ring.ring.from_dict(terms), dq)
                                        for m, terms in self._split().items()})
        return dict(cq.numer.terms), dict(cq.denom.terms)

    def primitive(self) -> tuple[Expr, Poly]:
        if self._ex is not None or self._alg is not None:
            return self.content(), self
        if self._den is not None:
            if self.is_zero:
                return Integer(0), self
            numer, denom = self._field_content()
            if numer == denom:
                return Integer(1), self
            ring = PolyRing(QQ, _internal_names(0, len(self._domain.params)))
            return (self._ratio_expr(numer, denom),
                    self._fraction(self._rep * self._embedded(ring.from_dict(denom)),
                                   self.den * self._embedded(ring.from_dict(numer)), self._domain))
        value = self.content()
        if not isinstance(value, Rational) or value.p in (0, 1):
            return value, self
        return value, self._same_ring(self._rep.exquo_ground(value.as_fraction()))

    def _univariate_rational(self) -> list[Fraction]:
        if len(self._gens) != 1 or self._domain.params:
            raise OperationNotSupported('only univariate polynomials over ZZ or QQ (not yet %s)' % (self,))
        return densebasic.dup_from_dict({m[0]: c for m, c in self._rep.terms.items()}, QQ)

    def _from_univariate(self, f: Sequence[Fraction], integral: Optional[bool] = None) -> Poly:
        n = len(f) - 1
        return self._same_ring(self._rep.ring.from_dict({(n - i,): c for i, c in enumerate(f) if c}), integral)

    def div(self, other: PolyLike, auto: bool = True) -> tuple[Poly, Poly]:
        """Division with remainder (SymPy's
        ``div(auto=True)``: over ``QQ`` when the coefficients are integers;
        over a polynomial domain ``ZZ[a]`` over itself when the leading
        coefficient of the divisor is a number, over the fraction field
        ``ZZ(a)`` otherwise, the results brought back to ``ZZ[a]`` when
        they are polynomials there).

        In several generators the division is SymPy's recursive one
        (``dmp_ff_div``): in the first generator, each leading coefficient
        divided in the same way in the others, stopping at the first which
        is not divisible; :func:`reduced` is the division algorithm of a
        monomial order. With parameters the quotient and the remainder are
        computed over the field of rational functions in them: they are the
        answer for the values of the parameters at which no leading
        coefficient met vanishes (the generic answer, as SymPy's);
        ``div(f, g, cases=True)`` gives the others.

        With ``auto=False`` a domain which is not a field (``ZZ``,
        ``ZZ[a]``, ``QQ[a]``) is kept: the division stops at the first
        leading coefficient which that of the divisor does not divide
        exactly there (SymPy's ``dmp_rr_div``), fraction-free.

        >>> from sympy_extras.core import symbols
        >>> from sympy_extras.polys.polytools import Poly
        >>> a, x, y = symbols('a x y')
        >>> Poly(x**2 + 1, x).div(Poly(2*x - 4, x))
        (Poly(1/2*x + 1, x, domain='QQ'), Poly(5, x, domain='QQ'))
        >>> Poly(x**2 + 1, x).div(Poly(2*x - 4, x), auto=False)
        (Poly(0, x, domain='ZZ'), Poly(x**2 + 1, x, domain='ZZ'))
        >>> Poly(x**2*y + a*x + y, x, y).div(Poly(a*x + y, x, y))
        (Poly(1/a*x*y - 1/a**2*y**2 + 1, x, y, domain='ZZ(a)'), Poly(a**(-2)*y**3, x, y, domain='ZZ(a)'))
        """
        a, b = self._unified(other)
        if b.is_zero:
            raise ZeroDivisionError('polynomial division by zero')
        if a._ex is not None and b._ex is not None:
            q_ex, r_ex = _recursive_division(dict(a._ex.terms), dict(b._ex.terms), EX)
            return a._with_ex(a._ex.ring.from_dict(q_ex)), a._with_ex(a._ex.ring.from_dict(r_ex))
        if a._alg is not None and b._alg is not None:
            q_alg, r_alg = _recursive_division(dict(a._alg.terms), dict(b._alg.terms), a._alg_field())
            return a._with_alg(a._alg.ring.from_dict(q_alg)), a._with_alg(a._alg.ring.from_dict(r_alg))
        if not auto and a._den is None and (a._domain.integral or a._domain.params):
            return a._ring_division(b)
        if len(a._gens) > 1:
            return a._div_multivariate(b)
        if a._den is not None:
            return a._div_fraction(b)
        if a._domain.params:
            if len(a._gens) == 1:
                lead = b._split()[(b.degree(),)]
                if list(lead) != [tuple(0 for _ in a._domain.params)]:
                    field = a._domain.to_field()
                    fq, fr = a._converted(field)._div_fraction(b._converted(field))
                    q_ring, r_ring = fq._retracted(a._domain), fr._retracted(a._domain)
                    if q_ring is not None and r_ring is not None:
                        return q_ring, r_ring
                    return fq, fr
            return a._div_over_parameters(b)
        q, r = densearith.dup_div(a._univariate_rational(), b._univariate_rational(), QQ)
        integral = a._domain.integral and all(c.denominator == 1 for c in q + r)
        return a._from_univariate(q, integral), a._from_univariate(r, integral)

    # PORTED FROM SYMPY: sympy/polys/densearith.py:dmp_rr_div (SymPy's div(auto=False))
    def _ring_division(self, b: Poly) -> tuple[Poly, Poly]:
        """The division over ``ZZ``, ``ZZ[params]`` or ``QQ[params]`` itself:
        recursive in the generators and then in the parameters (a leading
        coefficient in ``ZZ[params]`` divides another exactly when the
        recursive division in the parameters leaves no remainder), the
        constants divided in ``ZZ`` only when the division is exact."""
        ring = self._rep.ring
        if self._domain.integral:
            qz, rz = _recursive_division({m: int(c) for m, c in self._rep.terms.items()},
                                         {m: int(c) for m, c in b._rep.terms.items()}, ZZ)
            q = ring.from_dict({m: Fraction(c) for m, c in qz.items()})
            r = ring.from_dict({m: Fraction(c) for m, c in rz.items()})
        else:
            qq, rq = _recursive_division(dict(self._rep.terms), dict(b._rep.terms), QQ)
            q, r = ring.from_dict(qq), ring.from_dict(rq)
        return self._same_ring(q), self._same_ring(r)

    # PORTED FROM SYMPY: sympy/polys/polytools.py:Poly.pdiv, sympy/polys/densearith.py:dmp_pdiv
    def pdiv(self, other: PolyLike) -> tuple[Poly, Poly]:
        """The pseudo-division in the first generator (SymPy's
        ``Poly.pdiv``): ``(q, r)`` with ``lc(g)**(m - n + 1)*f = q*g + r``
        and ``deg(r) < n``, where ``m`` and ``n`` are the degrees of ``f``
        and ``g`` in the first generator and ``lc(g)`` is the leading
        coefficient of ``g`` in it (a polynomial in the other generators);
        ``(0, f)`` when ``m < n``. Fraction-free: no coefficient is divided,
        the results stay in the domain (``ZZ``, ``ZZ[a]``), and they hold
        for every value of the parameters. Over a fraction field
        ``f = P/D``, ``g = B/E`` they are those of the numerators divided
        by ``E**(m - n)*D`` and ``E**(m - n + 1)*D``.

        >>> from sympy_extras.core import symbols
        >>> from sympy_extras.polys.polytools import Poly
        >>> a, x, y = symbols('a x y')
        >>> Poly(x**2*y + a*x + y, x, y).pdiv(Poly(a*x + y, x, y))
        (Poly(a*x*y - y**2 + a**2, x, y, domain='ZZ[a]'), Poly(y**3, x, y, domain='ZZ[a]'))
        >>> Poly(x**2 + 1, x).pdiv(Poly(2*x - 4, x))
        (Poly(2*x + 4, x, domain='ZZ'), Poly(20, x, domain='ZZ'))
        """
        a, b = self._unified(other)
        if b.is_zero:
            raise ZeroDivisionError('polynomial division by zero')
        if a._ex is not None and b._ex is not None:
            q_ex, r_ex = _pseudo_division(a._ex, b._ex)
            return a._with_ex(q_ex), a._with_ex(r_ex)
        if a._alg is not None and b._alg is not None:
            q_alg, r_alg = _pseudo_division(a._alg, b._alg)
            return a._with_alg(q_alg), a._with_alg(r_alg)
        q, r = _pseudo_division(a._rep, b._rep)
        if a._den is None:
            return a._same_ring(q), a._same_ring(r)
        n = a.degree() - b.degree() + 1
        if n <= 0:
            return a._fraction(q, q.ring.one, a._domain), a
        # lc(B/E)**n*P/D = q*B/E + r with q = Q/(E**(n - 1)*D), r = R/(E**n*D)
        return a._fraction(q, b.den ** (n - 1) * a.den, a._domain), a._fraction(r, b.den ** n * a.den, a._domain)

    def prem(self, other: PolyLike) -> Poly:
        """The pseudo-remainder (:meth:`pdiv`)."""
        return self.pdiv(other)[1]

    def pquo(self, other: PolyLike) -> Poly:
        """The pseudo-quotient (:meth:`pdiv`)."""
        return self.pdiv(other)[0]

    def pexquo(self, other: PolyLike) -> Poly:
        """The pseudo-quotient when the pseudo-remainder is zero
        (:meth:`pdiv`), ``ExactQuotientFailed`` otherwise."""
        q, r = self.pdiv(other)
        if not r.is_zero:
            from .polyerrors import ExactQuotientFailed
            raise ExactQuotientFailed('%s does not divide %s' % (other, self))
        return q

    def _div_multivariate(self, b: Poly) -> tuple[Poly, Poly]:
        """Division in several variables, recursive in them as SymPy's
        ``div(auto=True)``, over the field of the coefficients (``QQ``,
        ``ZZ(a)``), the results brought back to the domain when both are
        over it."""
        params = self._domain.params
        names = _internal_names(0, len(params))
        if not names:
            quotient, remainder = _multivariate_division(self.terms(), b.terms(), QQ, QQ.from_expr, QQ.to_expr)
        else:
            R = RationalPolynomialRing(names)
            K = SparseFractionField(R)
            back: dict[Basic, Basic] = {Symbol(name): p for name, p in zip(names, params)}

            def convert(c: Expr) -> SparseFracElement[Fraction]:
                parts = _coefficient_dicts(c, params)
                if parts is None:
                    raise CoercionFailed('cannot convert %s into %s' % (c, self._domain.name))
                return K.new(R.ring.from_dict(parts[0]), R.ring.from_dict(parts[1]))
            quotient, remainder = _multivariate_division(
                self.terms(), b.terms(), K, convert, lambda c: as_expr(K.to_expr(c).xreplace(back)))
        parts = [add(*[mul(c, *[pow(g, Integer(e)) for g, e in zip(self._gens, m)]) for m, c in part])
                 for part in (quotient, remainder)]
        for domain in (self._domain, self._domain.to_field() if names else _Domain(False, ())):
            try:
                q, r = (Poly(part, *self._gens)._set_domain(domain) for part in parts)
            except (CoercionFailed, PolynomialError):
                continue
            return q, r
        raise OperationNotSupported('division of %s by %s' % (self, b))

    def _retracted(self, ring: _Domain) -> Optional[Poly]:
        """The polynomial over the polynomial domain ``ring`` (SymPy's
        ``to_ring``), ``None`` when its coefficients are not in it."""
        den = self.den
        if any(any(m) for m in den.terms):
            return None
        d = den.LC
        if ring.integral and d != 1:
            return None
        return Poly._new(self._rep.exquo_ground(d), self._gens, ring)

    # PORTED FROM SYMPY: sympy/polys/densearith.py:dup_pdiv (the division over a fraction field by the
    # pseudo-division of the numerators)
    def _div_fraction(self, b: Poly) -> tuple[Poly, Poly]:
        """``self = q b + r`` over the fraction field: ``lc^k P = Q B + R``
        on the numerators, ``q = Q den(b)/(lc^k den)``, ``r = R/(lc^k den)``."""
        if len(self._gens) != 1:
            raise OperationNotSupported('division of multivariate polynomials is not ported yet')
        ring = self._rep.ring
        P, B = self._rep, b._rep
        m = b.degree()
        n = self.degree()
        if n < m:
            return self._fraction(ring.zero, ring.one, self._domain), self
        lc = self._ground_LC_rep(B)
        Q, R = ring.zero, P
        k = n - m + 1
        while R.terms and R.degree_in(0) >= m:
            d = R.degree_in(0)
            lr = ring.from_dict({(0,) + mm[1:]: c for mm, c in R.terms.items() if mm[0] == d})
            shift = tuple(d - m if i == 0 else 0 for i in range(ring.ngens))
            Q = Q * lc + lr.mul_monom(shift)
            R = R * lc - (lr * B).mul_monom(shift)
            k -= 1
        scale = lc ** k
        Q, R = Q * scale, R * scale
        factor = lc ** (n - m + 1) * self.den
        return (self._fraction(Q * b.den, factor, self._domain), self._fraction(R, factor, self._domain))

    def _div_over_parameters(self, b: Poly) -> tuple[Poly, Poly]:
        if len(self._gens) != 1:
            raise OperationNotSupported('division of multivariate polynomials is not ported yet')
        divisor = b._split()
        top = max(m[0] for m in divisor)
        lead = divisor[(top,)]
        if list(lead) != [tuple(0 for _ in self._domain.params)]:
            raise CoercionFailed('division by %s needs the fraction field (not ported yet)' % (b,))
        lc = lead[tuple(0 for _ in self._domain.params)]
        remainder = {m[0]: dict(c) for m, c in self._split().items()}
        quotient: dict[int, dict[Monomial, Fraction]] = {}
        while remainder and max(remainder) >= top:
            d = max(remainder)
            factor_terms = {pm: c / lc for pm, c in remainder[d].items()}
            quotient[d - top] = factor_terms
            for (e,), coefficients in divisor.items():
                target = remainder.setdefault(e + d - top, {})
                for pm, c in coefficients.items():
                    for qm, qc in factor_terms.items():
                        key = tuple(i + j for i, j in zip(pm, qm))
                        target[key] = target.get(key, Fraction(0)) - c * qc
                        if not target[key]:
                            del target[key]
                if not target:
                    del remainder[e + d - top]
        integral = self._domain.integral and all(c.denominator == 1 for cs in list(quotient.values()) +
                                                 list(remainder.values()) for c in cs.values())
        return (self._from_grouped(quotient, integral), self._from_grouped(remainder, integral))

    def _from_grouped(self, grouped: dict[int, dict[Monomial, Fraction]], integral: bool) -> Poly:
        terms: dict[Monomial, Fraction] = {}
        for d, coefficients in grouped.items():
            for pm, c in coefficients.items():
                if c:
                    terms[(d,) + pm] = c
        return self._same_ring(self._rep.ring.from_dict(terms), integral)

    # PORTED FROM SYMPY: sympy/polys/euclidtools.py:dmp_cancel, sympy/polys/polytools.py:Poly.cancel
    def cancel(self, other: PolyLike) -> tuple[Expr, Poly, Poly]:
        """``(c, p, q)`` with ``self/other = c p/q`` in lowest terms (SymPy's
        ``Poly.cancel``): over ``QQ`` the denominators are cleared into the
        constant ``c``; the signs of the ground leading coefficients of
        ``p`` and ``q`` are made positive, a single minus sign going into
        ``c``."""
        a, b = self._unified(other)
        if b.is_zero:
            raise ZeroDivisionError('cancel by a zero polynomial')
        if a._ex is not None and b._ex is not None:
            p_ex, q_ex = _cancel_ex(dict(a._ex.terms), dict(b._ex.terms), len(a._gens))
            return Integer(1), a._with_ex(a._ex.ring.from_dict(p_ex)), a._with_ex(a._ex.ring.from_dict(q_ex))
        if a._alg is not None and b._alg is not None:
            # SymPy's dmp_cancel over a field: the cofactors of the monic
            # gcd, not normalised further
            if a.is_zero:
                return Integer(1), a, b._with_alg(b._alg.ring.one)
            common_alg = ext_gcd(a._alg, b._alg)
            return Integer(1), a._with_alg(a._alg.exquo(common_alg)), a._with_alg(b._alg.exquo(common_alg))
        if a._den is not None:
            return a._cancel_fraction(b)
        cp, cq = 1, 1
        f, g = a, b
        if not a._domain.integral and not a._domain.params:
            cq = _denominators_lcm(a._rep)
            cp = _denominators_lcm(b._rep)
            f = a._same_ring(a._rep.mul_ground(Fraction(cq)), True)
            g = b._same_ring(b._rep.mul_ground(Fraction(cp)), True)
        h = f.gcd(g)
        p = f._same_ring(f._rep.exquo(h._rep), a._domain.integral)
        q = g._same_ring(g._rep.exquo(h._rep), a._domain.integral)
        common = integer_gcd(cp, cq)
        cp, cq = cp // common, cq // common
        p_neg, q_neg = p._ground_negative(), q._ground_negative()
        if p_neg and q_neg:
            p, q = -p, -q
        elif p_neg:
            cp, p = -cp, -p
        elif q_neg:
            cp, q = -cp, -q
        return (number_from_fraction(Fraction(cp, cq)), p, q)

    # PORTED FROM SYMPY: sympy/polys/euclidtools.py:dmp_cancel (a fraction field: the denominators cleared
    # into ZZ[params])
    def _cancel_fraction(self, b: Poly) -> tuple[Expr, Poly, Poly]:
        """``self = P/D``, ``b = B/E``: ``P/B`` cancelled over
        ``ZZ[params]``, the constant ``E/D`` in lowest terms, the sign of
        the ground leading coefficients going into it."""
        if not self._domain.integral:
            return self._cancel_rational_field(b)
        c, p, q = self._numerator().cancel(b._numerator())
        Z = IntegerPolynomialRing(self._rep.ring.names)
        cp, cq = Z.cancel(Z.ring.from_dict({m: int(v) for m, v in b.den.terms.items()}),
                          Z.ring.from_dict({m: int(v) for m, v in self.den.terms.items()}))
        if c == Integer(-1):
            cp = -cp
        numer = self._coefficient_expr({m[len(self._gens):]: Fraction(v) for m, v in cp.terms.items()})
        denom = self._coefficient_expr({m[len(self._gens):]: Fraction(v) for m, v in cq.terms.items()})
        coefficient = numer if Z.is_one(cq) else mul(numer, pow(denom, Integer(-1)))
        one = self._rep.ring.one
        return (coefficient, Poly._new(p._rep, self._gens, self._domain, one),
                Poly._new(q._rep, self._gens, self._domain, one))

    # PORTED FROM SYMPY: sympy/polys/euclidtools.py:dmp_cancel, sympy/polys/densetools.py:dmp_clear_denoms
    # (QQ(params): the denominators cleared into QQ[params])
    def _cancel_rational_field(self, b: Poly) -> tuple[Expr, Poly, Poly]:
        R = RationalPolynomialRing(_internal_names(0, len(self._domain.params)))
        ring_domain = _Domain(False, self._domain.params)

        def cleared(f: Poly) -> tuple[PolyElement[Fraction], Poly]:
            # the lcm of the denominators in QQ[params], in the dense order
            F = SparseFractionField(R)
            den = R.ring.from_dict(f._param_terms(f.den))
            coefficients = {m: F.new(R.ring.from_dict(terms), den) for m, terms in f._split().items()}
            common = R.one
            for m in sorted(coefficients, reverse=True):
                common = R.lcm(common, coefficients[m].denom)
            # f*common: the numerator times common/den
            scaled = f._rep * f._embedded(common)
            return common, Poly._new(scaled.exquo(f.den), f._gens, ring_domain)
        cq, f = cleared(self)
        cp, g = cleared(b)
        c, p, q = f.cancel(g)
        h = R.gcd(cp, cq)
        cp, cq = cp.exquo(h), cq.exquo(h)
        if c == Integer(-1):
            cp = -cp
        numer = self._coefficient_expr(dict(cp.terms))
        coefficient = numer if R.is_one(cq) else mul(numer, pow(self._coefficient_expr(dict(cq.terms)), Integer(-1)))
        return coefficient, p._converted(self._domain), q._converted(self._domain)

    def _ground_negative(self) -> bool:
        """Whether the ground leading coefficient (lex in all the variables,
        SymPy's ``dmp_ground_LC``) is negative."""
        return bool(self._rep.terms) and self._rep.LC < 0

    def quo(self, other: PolyLike, auto: bool = True) -> Poly:
        """The quotient of :meth:`div`."""
        return self.div(other, auto)[0]

    def rem(self, other: PolyLike, auto: bool = True) -> Poly:
        """The remainder of :meth:`div`."""
        return self.div(other, auto)[1]

    def exquo(self, other: PolyLike) -> Poly:
        a, b = self._unified(other)
        if (a._ex is not None and b._ex is not None) or (a._alg is not None and b._alg is not None):
            if b.is_zero:
                raise ZeroDivisionError('polynomial division by zero')
            q, r = a.div(b)
            if not r.is_zero:
                from .polyerrors import ExactQuotientFailed
                raise ExactQuotientFailed('%s does not divide %s' % (b, a))
            return q
        if a._den is not None:
            # over a fraction field: by the primitive part of the divisor
            # (Gauss's lemma), the content going into the denominator
            if b.is_zero:
                raise ZeroDivisionError('polynomial division by zero')
            content = b._ground_content_rep()
            try:
                quotient = a._rep.exquo(b._rep.exquo(content))
            except ValueError:
                from .polyerrors import ExactQuotientFailed
                raise ExactQuotientFailed('%s does not divide %s' % (b, a))
            return a._fraction(quotient * b.den, a.den * content, a._domain)
        try:
            quotient = a._rep.exquo(b._rep)
        except ValueError:
            from .polyerrors import ExactQuotientFailed
            raise ExactQuotientFailed('%s does not divide %s' % (b, a))
        # x/2 is a polynomial over QQ (SymPy's exquo(auto=True))
        return a._same_ring(quotient, a._domain.integral and all(c.denominator == 1 for c in quotient.terms.values()))

    def resultant(self, other: PolyLike) -> Union[Poly, Expr]:
        """The resultant in the first generator: an expression for a
        univariate polynomial, a polynomial in the other generators
        otherwise; over a fraction field ``Res(P/D, B/E) = Res(P, B)/(D**deg(b)
        E**deg(a))``."""
        a, b = self._unified(other)
        n = len(a._gens)
        if a._ex is not None and b._ex is not None:
            return a._ex_after_first_gen(_ex_resultant_first(a._ex, b._ex))
        if a._alg is not None and b._alg is not None:
            return a._alg_after_first_gen(_alg_resultant_first(a._alg, b._alg))
        names = _internal_names(n, len(a._domain.params))
        value = _resultant_first(a._rep, b._rep, names, a._domain.integral or a._den is not None)
        den: Optional[PolyElement[Fraction]] = None
        if a._den is not None:
            if a.is_zero or b.is_zero:
                den = a._rep.ring.one
            else:
                den = a.den ** max(b.degree(), 0) * b.den ** max(a.degree(), 0)
        return a._after_first_gen(value, den)

    def _ex_after_first_gen(self, value: PolyElement[Expr]) -> Union[Poly, Expr]:
        """:meth:`_after_first_gen` over ``EX``."""
        n = len(self._gens)
        if n == 1:
            return value.terms.get((0,), Integer(0))
        ring = PolyRing(EX, _internal_names(n - 1, 0))
        return Poly._new_ex(ring.from_dict({m[1:]: c for m, c in value.terms.items()}), self._gens[1:])

    def _after_first_gen(self, value: PolyElement[Fraction], den: Optional[PolyElement[Fraction]]
                         ) -> Union[Poly, Expr]:
        """A polynomial of the ring which is free of the first generator
        (``value/den`` over a fraction field): an expression for a
        univariate polynomial, a polynomial in the other generators
        otherwise."""
        n = len(self._gens)
        numer = {m[1:]: c for m, c in value.terms.items()}
        if n == 1:
            if den is None:
                return self._coefficient_expr(numer)
            return self._fraction_expr(numer, {m[1:]: c for m, c in den.terms.items()})
        ring = PolyRing(QQ, _internal_names(n - 1, len(self._domain.params)))
        if den is None:
            return Poly._new(ring.from_dict(numer), self._gens[1:], self._domain)
        p, q = _reduce_fraction(ring.from_dict(numer), ring.from_dict({m[1:]: c for m, c in den.terms.items()}))
        return Poly._new(p, self._gens[1:], self._domain, q)

    def discriminant(self) -> Union[Poly, Expr]:
        """``(-1)**(n (n - 1)/2) Res(f, f')/lc(f)`` in the first generator,
        the division exact on the representation (the leading coefficient
        may be a polynomial in the other generators); over a fraction field
        ``disc(P/D) = disc(P)/D**(2 n - 2)``."""
        n = self.degree()
        if n < 1:
            return Integer(0)
        if self._ex is not None:
            f = self._ex
            value_ex = _ex_resultant_first(f, f.diff(0))
            value_ex = _ex_exquo(value_ex, f.ring.from_dict({(0,) + m[1:]: c for m, c in f.terms.items() if m[0] == n}))
            if (n * (n - 1) // 2) % 2:
                value_ex = -value_ex
            return self._ex_after_first_gen(value_ex)
        if self._alg is not None:
            f_alg = self._alg
            value_alg = _alg_resultant_first(f_alg, f_alg.diff(0))
            value_alg = value_alg.exquo(f_alg.ring.from_dict({(0,) + m[1:]: c for m, c in f_alg.terms.items()
                                                              if m[0] == n}))
            if (n * (n - 1) // 2) % 2:
                value_alg = -value_alg
            return self._alg_after_first_gen(value_alg)
        k = len(self._gens)
        names = _internal_names(k, len(self._domain.params))
        if len(names) > 1 and n <= _GENERIC_DISCRIMINANT_DEGREE:
            # the coefficients are polynomials: the generic discriminant
            # with the coefficients put in (sympy/sympy#30517)
            value = _discriminant_by_substitution(self._rep, n)
        else:
            value = _resultant_first(self._rep, self._rep.diff(0), names,
                                     self._domain.integral or self._den is not None)
            lc = self._rep.ring.from_dict({(0,) + m[1:]: c for m, c in self._rep.terms.items() if m[0] == n})
            value = value.exquo(lc)
            if (n * (n - 1) // 2) % 2:
                value = -value
        return self._after_first_gen(value, None if self._den is None else self._den ** (2 * n - 2))

    # PORTED FROM SYMPY: sympy/polys/sqfreetools.py:dup_sqf_list, dmp_sqf_list
    def sqf_list(self) -> tuple[Expr, list[tuple[Poly, int]]]:
        """The square-free decomposition ``(coeff, [(g, k)])`` (SymPy's
        ``Poly.sqf_list``): over ``QQ`` the leading coefficient comes out,
        over ``ZZ`` and a polynomial domain the content with the sign, over
        a fraction field the leading coefficient and monic factors. Over
        ``QQ[a]`` the factors are those over ``ZZ[a]`` (integer
        coefficients, primitive, a positive leading coefficient) and the
        constant takes the denominators: ``Poly((x + 1)*(x - a)**2/2,
        x).sqf_list()`` is ``(1/2, [(x + 1, 1), (x - a, 2)])`` (SymPy's
        factors keep rational units which its constant does not account
        for, see docs/conventions.md)."""
        from .multisqf import IntegerSqfDomain, ParameterSqfDomain, RationalSqfDomain, sqf_list
        if self._ex is not None:
            return self._ex_sqf_list()
        if self._alg is not None:
            return self._alg_sqf_list()
        if self._den is not None:
            if self.is_zero:
                return (Integer(0), [])
            _, numerator_factors = self._numerator().sqf_list()
            return (self.LC(), [(self._ground_monic(g._rep), k) for g, k in numerator_factors
                                if g.total_degree() > 0])
        n = len(self._gens)
        names = self._rep.ring.names
        if not self._domain.params and n == 1:
            f = self._univariate_rational()
            if self._domain.integral:
                ints = [int(c) for c in f]
                coefficient, factors = sqfreetools.dup_sqf_list(ints, ZZ)
                return (Integer(coefficient), [(self._from_univariate([Fraction(c) for c in g], True), k)
                                               for g, k in factors])
            rational, factors_q = sqfreetools.dup_sqf_list(f, QQ)
            return (number_from_fraction(rational), [(self._from_univariate(g, False), k) for g, k in factors_q])
        if self._domain.integral or self._domain.params:
            # over QQ[a] the denominators are cleared and the decomposition
            # taken over ZZ[a]: Yun's loop over a ring takes its units to be
            # +-1, and the rational units of QQ[a] left in the factors were
            # lost (sympy/sympy#32061 FZ1: (x + 1)*(x - y)**2 gave
            # (1, [(x/2 + 1/2, 1), (x - y, 2)]))
            scale = _denominators_lcm(self._rep)
            DZ = (IntegerSqfDomain(names) if not self._domain.params
                  else ParameterSqfDomain(IntegerPolynomialRing(names[n:]), names[:n]))
            cz, fz = sqf_list(DZ.ring.from_dict({m: int(c * scale) for m, c in self._rep.terms.items()}), DZ)
            return (self._coefficient_expr({m[n:]: Fraction(c, scale) for m, c in cz.terms.items()}),
                    [(self._same_ring(self._rep.ring.from_dict({m: Fraction(c) for m, c in g.terms.items()})), k)
                     for g, k in fz])
        DQ = RationalSqfDomain(names)
        cq, fq = sqf_list(DQ.ring.from_dict(dict(self._rep.terms)), DQ)
        return (self._coefficient_expr({m[n:]: c for m, c in cq.terms.items()}),
                [(self._same_ring(self._rep.ring.from_dict(dict(g.terms))), k) for g, k in fq])

    # PORTED FROM SYMPY: sympy/polys/factortools.py:dup_factor_list, dmp_factor_list
    # (the domains ZZ, QQ, ZZ[a], QQ[a]), sympy/polys/polyutils.py:_sort_factors
    def factor_list(self) -> tuple[Expr, list[tuple[Poly, int]]]:
        """The irreducible factors over the domain with their
        multiplicities and the leading constant: the monomial of the
        generators split off, the content and the denominators taken out,
        multivariate polynomials factored by Wang's algorithm
        (:mod:`~sympy_extras.polys.multifactor`), a polynomial domain
        ``ZZ[a]`` by factoring in all the variables; the factors sorted as
        SymPy sorts them; over a fraction field the factors of the
        numerator over ``ZZ[a]``, the denominator going into the constant."""
        if self.is_zero:
            return (Integer(0), [])
        if self._ex is not None:
            # SymPy: no factorisation over EX (DomainError), the polynomial
            # itself
            return (Integer(1), [(self, 1)])
        if self._alg is not None:
            # Trager's algorithm: the leading coefficient and monic factors
            lc, alg_factors = ext_factor_list(self._alg)
            return (self._alg_expr(lc), [(self._with_alg(g), k) for g, k in alg_factors])
        if self._den is not None:
            c, numerator_factors = self._numerator().factor_list()
            # the constant c (a polynomial in the parameters) over the
            # denominator: SymPy's coeff/denom of dmp_factor_list
            parts = _coefficient_dicts(c, self._domain.params)
            if parts is None or len(parts[1]) != 1 or any(next(iter(parts[1]))):
                raise CoercionFailed('the content %s is not in %s' % (c, self._domain.name))
            numer, (d,) = parts[0], parts[1].values()
            constant = self._fraction_expr(numer, {m: v * d for m, v in self._param_terms(self._den).items()})
            return (constant, [(self._same_ring(g._rep), k) for g, k in numerator_factors])
        if not self._domain.params:
            coefficient, factors = _factor_all(self._rep)
            return (number_from_fraction(coefficient),
                    [(self._same_ring(self._rep.ring.from_dict({m: Fraction(c) for m, c in f.terms.items()})), k)
                     for f, k in factors])
        n = len(self._gens)
        exponents = [min(m[i] for m in self._rep.terms) for i in range(n)]
        shift = tuple(exponents) + tuple(0 for _ in self._domain.params)
        f = self._rep.ring.from_dict({tuple(e - s for e, s in zip(m, shift)): c for m, c in self._rep.terms.items()})
        if self._domain.integral:
            Z = self._integer_ring()
            fz = Z.ring.from_dict({m: int(c) for m, c in f.terms.items()})
            content_z = Z.ground_content(fz) if isinstance(Z, IteratedPolynomialRing) else Z.one
            if not Z.is_one(content_z) and isinstance(Z, IteratedPolynomialRing):
                fz = fz.exquo(Z._embed_params(content_z))
            f = self._rep.ring.from_dict({m: Fraction(c) for m, c in fz.terms.items()})
            content = self._param_expr({m: Fraction(c) for m, c in content_z.terms.items()})
        else:
            Q = self._rational_ring()
            fq = Q.ring.from_dict(dict(f.terms))
            content_q = Q.ground_content(fq) if isinstance(Q, IteratedPolynomialRing) else Q.one
            if not Q.is_one(content_q) and isinstance(Q, IteratedPolynomialRing):
                fq = fq.exquo(Q._embed_params(content_q))
            f = self._rep.ring.from_dict(dict(fq.terms))
            content = self._param_expr(dict(content_q.terms))
        coefficient, factors = _factor_all(f)
        result: list[tuple[PolyElement[int], int]] = list(factors)
        ring_z = PolyRing(ZZ, self._rep.ring.names)
        for i in reversed(range(n)):
            if exponents[i]:
                monomial = tuple(1 if k == i else 0 for k in range(ring_z.ngens))
                result.insert(0, (ring_z.from_dict({monomial: 1}), exponents[i]))
        result.sort(key=lambda item: (_first_degree(item[0]) + 1, item[1], _domain_key(item[0], n)))
        return (mul(number_from_fraction(coefficient), content),
                [(self._same_ring(self._rep.ring.from_dict({m: Fraction(c) for m, c in g.terms.items()})), k)
                 for g, k in result])

    def _param_expr(self, terms: dict[Monomial, Fraction]) -> Expr:
        return self._coefficient_expr(terms)

    # PORTED FROM SYMPY: sympy/polys/sqfreetools.py:dup_sqf_list (over the field EX)
    def _ex_sqf_list(self) -> tuple[Expr, list[tuple[Poly, int]]]:
        """The square-free decomposition over ``EX``: the leading
        coefficient and monic factors, in one generator (in several
        ``CoercionFailed``: not ported)."""
        f = self._ex
        if f is None:
            raise CoercionFailed('not over EX')
        if not f.terms:
            return (Integer(0), [])
        if len(self._gens) != 1:
            raise CoercionFailed('the square-free decomposition over EX in several generators is not ported')
        dense = densebasic.dup_from_dict({m[0]: c for m, c in f.terms.items()}, EX)
        coefficient, factors = sqfreetools.dup_sqf_list(dense, EX)
        ring = f.ring
        result: list[tuple[Poly, int]] = []
        for g, k in factors:
            d = len(g) - 1
            result.append((self._with_ex(ring.from_dict({(d - i,): c for i, c in enumerate(g)})), k))
        return (coefficient, result)


ParamKey = tuple[int, list[tuple[Monomial, int]]]
DomainKey = Union[ParamKey, tuple['DomainKey', ...]]


def _first_degree(f: PolyElement[int]) -> int:
    return max((m[0] for m in f.terms), default=-1)


def _domain_key(f: PolyElement[int], n: int) -> DomainKey:
    """SymPy's sort key of a dense polynomial in ``n`` generators over a
    polynomial domain: nested tuples over the generators, the coefficients
    compared as ``PolyElement.sort_key`` (the number of terms, then the
    terms in decreasing lex order)."""
    return _domain_key_level(dict(f.terms), 0, n)


def _domain_key_level(terms: dict[Monomial, int], i: int, n: int) -> DomainKey:
    if i == n:
        ordered = sorted(((m[n:], c) for m, c in terms.items()), reverse=True)
        return (len(ordered), ordered)
    if not terms:
        return ()
    by_degree: dict[int, dict[Monomial, int]] = {}
    for m, c in terms.items():
        by_degree.setdefault(m[i], {})[m] = c
    top = max(by_degree)
    return tuple(_domain_key_level(by_degree.get(d, {}), i + 1, n) for d in range(top, -1, -1))


def _factor_all(f: PolyElement[Fraction]) -> tuple[Fraction, list[tuple[PolyElement[int], int]]]:
    """SymPy's ``dup_factor_list``/``dmp_factor_list`` over ``ZZ`` or ``QQ``
    in all the variables of the ring of ``f``: the coefficient and the
    integer primitive factors (positive leading coefficients), sorted."""
    from .multifactor import _sorted, zz_factor
    names = f.ring.names
    n = len(names)
    exponents = [min(m[i] for m in f.terms) for i in range(n)]
    shifted = {tuple(e - s for e, s in zip(m, exponents)): c for m, c in f.terms.items()}
    content = Fraction(0)
    for c in shifted.values():
        content = Fraction(integer_gcd(content.numerator, c.numerator),
                           content.denominator * c.denominator // integer_gcd(content.denominator, c.denominator))
    ints = {m: int(c / content) for m, c in shifted.items()}
    ring = PolyRing(ZZ, names)
    if n == 1:
        dense = densebasic.dup_from_dict({m[0]: c for m, c in ints.items()}, ZZ)
        coefficient, dense_factors = factortools.dup_zz_factor(dense, ZZ)
        result = [(ring.from_dict({(len(g) - 1 - i,): c for i, c in enumerate(g) if c}), k) for g, k in dense_factors]
        if exponents[0]:
            result.insert(0, (ring.from_dict({(1,): 1}), exponents[0]))
        result.sort(key=lambda item: (_first_degree(item[0]) + 1, item[1], _dense_ints(item[0])))
        return (Fraction(coefficient) * content, result)
    used = [i for i in range(n) if any(m[i] for m in ints)]
    if not used:
        coefficient = ints.get(tuple(0 for _ in names), 0)
        factors: list[tuple[PolyElement[int], int]] = []
    else:
        sub = PolyRing(ZZ, [names[i] for i in used])
        g = sub.from_dict({tuple(m[i] for i in used): c for m, c in ints.items()})
        coefficient, sub_factors = zz_factor(g)
        factors = []
        for h, k in sub_factors:
            terms: dict[Monomial, int] = {}
            for m, value in h.terms.items():
                full = [0] * n
                for position, e in zip(used, m):
                    full[position] = e
                terms[tuple(full)] = value
            factors.append((ring.from_dict(terms), k))
    for i in reversed(range(n)):
        if exponents[i]:
            monomial = tuple(1 if k == i else 0 for k in range(n))
            factors.insert(0, (ring.from_dict({monomial: 1}), exponents[i]))
    return (Fraction(coefficient) * content, _sorted(factors))


def _dense_ints(f: PolyElement[int]) -> list[int]:
    return densebasic.dup_from_dict({m[0]: c for m, c in f.terms.items()}, ZZ)


def _terms_gcd(values: Sequence[Fraction]) -> int:
    result = 0
    for v in values:
        result = integer_gcd(result, int(v))
    return result


def _resultant_first(f: PolyElement[Fraction], g: PolyElement[Fraction], names: list[str],
                     integral: bool) -> PolyElement[Fraction]:
    """The resultant in the first variable, as a polynomial in all the
    variables (constant in the first)."""
    if len(names) == 1:
        rf = densebasic.dup_from_dict({m[0]: c for m, c in f.terms.items()}, QQ)
        rg = densebasic.dup_from_dict({m[0]: c for m, c in g.terms.items()}, QQ)
        value = euclidtools.dup_resultant(rf, rg, QQ)
        return f.ring.from_dict({(0,): value})
    if integral:
        RZ = SparsePolynomialRing(ZZ, names)
        inner_z = SparsePolynomialRing(ZZ, names[1:])
        fz = RZ.ring.from_dict({m: int(c) for m, c in f.terms.items()})
        gz = RZ.ring.from_dict({m: int(c) for m, c in g.terms.items()})
        rz = euclidtools.dup_prs_resultant(RZ.to_univariate(fz, inner_z), RZ.to_univariate(gz, inner_z), inner_z)
        return f.ring.from_dict({(0,) + m: Fraction(c) for m, c in rz.terms.items()})
    RQ = SparsePolynomialRing(QQ, names)
    inner_q = SparsePolynomialRing(QQ, names[1:])
    rq = euclidtools.dup_prs_resultant(RQ.to_univariate(RQ.ring.from_dict(f.terms), inner_q),
                                   RQ.to_univariate(RQ.ring.from_dict(g.terms), inner_q), inner_q)
    return f.ring.from_dict({(0,) + m: c for m, c in rq.terms.items()})


# The degree up to which a discriminant over a polynomial ring is the
# generic one with the coefficients put in: its number of terms grows as
# 2, 5, 16, 59, 246 for the degrees 2 to 6.
_GENERIC_DISCRIMINANT_DEGREE: Final = 5
_generic_discriminants: dict[int, dict[Monomial, int]] = {}


def _generic_discriminant(n: int) -> dict[Monomial, int]:
    """The discriminant of ``a_0 + a_1 t + ... + a_n t**n`` as terms in
    ``a_0, ..., a_n`` (integer coefficients)."""
    known = _generic_discriminants.get(n)
    if known is not None:
        return known
    names = ['t'] + ['a%d' % i for i in range(n + 1)]
    ring = PolyRing(QQ, names)
    f = ring.from_dict({(i,) + tuple(1 if j == i else 0 for j in range(n + 1)): Fraction(1) for i in range(n + 1)})
    value = _resultant_first(f, f.diff(0), names, True)
    value = value.exquo(ring.from_dict({(0,) + tuple(1 if j == n else 0 for j in range(n + 1)): Fraction(1)}))
    sign = -1 if (n * (n - 1) // 2) % 2 else 1
    terms = {m[1:]: sign * int(c) for m, c in value.terms.items()}
    _generic_discriminants[n] = terms
    return terms


def _discriminant_by_substitution(f: PolyElement[Fraction], n: int) -> PolyElement[Fraction]:
    """The discriminant in the first variable of ``f`` (of degree ``n``
    in it), as a polynomial of the ring constant in that variable: the
    generic discriminant (:func:`_generic_discriminant`) evaluated at the
    coefficients. The subresultant sequence multiplies the coefficients
    by each other again at every pseudo-division, where the generic
    formula forms each product once (sympy/sympy#30517). The terms which
    contain a zero coefficient are skipped."""
    ring = f.ring
    grouped: dict[int, dict[Monomial, Fraction]] = {}
    for m, c in f.terms.items():
        grouped.setdefault(m[0], {})[(0,) + m[1:]] = c
    coefficients = [ring.from_dict(grouped[i]) if i in grouped else ring.zero for i in range(n + 1)]
    powers: dict[tuple[int, int], PolyElement[Fraction]] = {}

    def power(i: int, e: int) -> PolyElement[Fraction]:
        known = powers.get((i, e))
        if known is None:
            known = coefficients[i] if e == 1 else power(i, e - 1) * coefficients[i]
            powers[(i, e)] = known
        return known

    result: dict[Monomial, Fraction] = {}
    for m, k in _generic_discriminant(n).items():
        if any(e and not coefficients[i].terms for i, e in enumerate(m)):
            continue
        # the largest factors last: the partial products stay small
        factors = sorted(((i, e) for i, e in enumerate(m) if e), key=lambda ie: len(power(*ie).terms))
        product = ring.ground(Fraction(k))
        for i, e in factors:
            product = product * power(i, e)
        for mono, v in product.terms.items():
            s = result.get(mono, Fraction(0)) + v
            if s:
                result[mono] = s
            else:
                del result[mono]
    return ring.from_dict(result)


def _print_coefficient(c: Expr) -> str:
    """A coefficient as SymPy's ``_print_Poly`` prints it: a rational as
    ``p/q`` (``1/2*x``), anything else by the printer."""
    if isinstance(c, Rational) and c.q != 1:
        return '%d/%d' % (c.p, c.q)
    return str(c)


def _algebraic_polys(exprs: Sequence[Expr], gens: tuple[Expr, ...], extension: Extension) -> Optional[list[Poly]]:
    """The expressions as polynomials in ``gens`` (all their generators
    which are not algebraic numbers when none are given) over the number
    field generated by ``extension`` and the algebraic numbers among
    their coefficients (:func:`~sympy_extras.polys.numberfieldpolys.ext_polys`);
    ``None`` when there is none (``extension=True`` and rational
    coefficients: SymPy's ``ZZ`` or ``QQ``). ``CoercionFailed`` when a
    coefficient is not a number (``x + y`` in ``x``: SymPy's
    ``QQ<alpha>[y]``, not ported), ``OptionError`` for an extension which
    is not built from ``I`` and radicals of rational numbers."""
    from .numberfieldpolys import ext_polys, extension_atoms
    try:
        atoms = extension_atoms(extension)
    except ValueError as error:
        raise OptionError(str(error)) from None
    found = ext_polys(list(exprs), gens, atoms, True)
    if found is None:
        return None
    F, generators, polys = found
    if not generators:
        raise GeneratorsNeeded('specify generators to give %s a polynomial representation' % (exprs[0],))
    domain = _Domain(False, (), algebraic=F.field, atoms=F.atoms)
    return [Poly._new_alg(f, generators, domain) for f in polys]


def _alg_resultant_first(f: PolyElement[list[Fraction]], g: PolyElement[list[Fraction]]
                         ) -> PolyElement[list[Fraction]]:
    """The resultant over a number field in the first variable, as a
    polynomial of the ring constant in it (SymPy's ``dmp_resultant`` over
    an algebraic field: the subresultant PRS)."""
    ring = f.ring
    K = ring.domain
    if not isinstance(K, AlgebraicField):
        raise CoercionFailed('a polynomial over an algebraic field is expected')
    names = ring.names
    if len(names) == 1:
        df = densebasic.dup_from_dict({m[0]: c for m, c in f.terms.items()}, K)
        dg = densebasic.dup_from_dict({m[0]: c for m, c in g.terms.items()}, K)
        value = euclidtools.dup_resultant(df, dg, K)
        return ring.from_dict({(0,): value} if value else {})
    R = AlgebraicPolynomialRing(K, names)
    inner = AlgebraicPolynomialRing(K, names[1:])
    r = euclidtools.dup_prs_resultant(R.to_univariate(R.ring.from_dict(dict(f.terms)), inner),
                                      R.to_univariate(R.ring.from_dict(dict(g.terms)), inner), inner)
    return ring.from_dict({(0,) + m: c for m, c in r.terms.items()})


def _rep_from_coefficients(coefficients: dict[Monomial, Expr], gens: tuple[Expr, ...],
                           domain: _Domain) -> PolyElement[Fraction]:
    ring = PolyRing(QQ, _internal_names(len(gens), len(domain.params)))
    terms: dict[Monomial, Fraction] = {}
    for m, c in coefficients.items():
        if domain.params:
            for pm, value in _terms_in(c, domain.params).items():
                if value:
                    terms[m + pm] = terms.get(m + pm, Fraction(0)) + value
        elif isinstance(c, Rational):
            if c.p:
                terms[m] = terms.get(m, Fraction(0)) + c.as_fraction()
        else:
            raise CoercionFailed('cannot convert %s into %s' % (c, domain.name))
    return ring.from_dict({m: c for m, c in terms.items() if c})


FieldGround = TypeVar('FieldGround')


# PORTED FROM SYMPY: sympy/polys/densetools.py:dmp_ground_content, dup_content, sympy/polys/domains/field.py:Field.gcd
def _folded_field_content(F: SparseFractionField[FieldGround],
                          coefficients: dict[Monomial, SparseFracElement[FieldGround]]) -> SparseFracElement[FieldGround]:
    """The content over a fraction field as SymPy folds it over the dense
    coefficients (zeros included, stopping at ``1``): ``Field.gcd`` is the
    gcd of the numerators over the lcm of the denominators in the ring,
    which is not associative (``-x + 1/y`` has the content ``1``, the
    first coefficient deciding)."""
    R = F.ring

    def gcd(u: SparseFracElement[FieldGround], v: SparseFracElement[FieldGround]) -> SparseFracElement[FieldGround]:
        return F.new(R.gcd(u.numer, v.numer), R.lcm(u.denom, v.denom))

    def content(terms: dict[Monomial, SparseFracElement[FieldGround]]) -> SparseFracElement[FieldGround]:
        if not terms:
            return F.zero
        grouped: dict[int, dict[Monomial, SparseFracElement[FieldGround]]] = {}
        for m, c in terms.items():
            grouped.setdefault(m[0], {})[m[1:]] = c
        result = F.zero
        for d in range(max(grouped), -1, -1):
            part = grouped.get(d, {})
            if not part:
                value = F.zero
            elif () in part:
                value = part[()]
            else:
                value = content(part)
            result = gcd(result, value)
            if F.is_one(result):
                break
        return result
    return content(coefficients)


def _denominators_lcm_of(values: Sequence[Fraction]) -> int:
    result = 1
    for c in values:
        result = result * c.denominator // integer_gcd(result, c.denominator)
    return result


# PORTED FROM SYMPY: sympy/polys/rings.py:PolyElement.cancel (over ZZ, the fraction rep/den of a Poly over ZZ(params))
def _reduce_fraction(rep: PolyElement[Fraction], den: PolyElement[Fraction]
                     ) -> tuple[PolyElement[Fraction], PolyElement[Fraction]]:
    """``rep/den`` in lowest terms (``den`` free of the generators): both
    with integer coefficients, without a common factor in ``ZZ[params]``
    (integers included), the leading coefficient of ``den`` positive."""
    ring = rep.ring
    if not den.terms:
        raise ZeroDivisionError('a zero denominator')
    if not rep.terms:
        return ring.zero, ring.one
    scale = _denominators_lcm_of(list(rep.terms.values()) + list(den.terms.values()))
    numer = {m: int(c * scale) for m, c in rep.terms.items()}
    denom = {m: int(c * scale) for m, c in den.terms.items()}
    if len(denom) == 1 and not any(next(iter(denom))):
        # a number as the denominator: the integer content only
        common = 0
        for v in list(numer.values()) + list(denom.values()):
            common = integer_gcd(common, v)
        if next(iter(denom.values())) < 0:
            common = -common
        return (ring.from_dict({m: Fraction(v // common) for m, v in numer.items()}),
                ring.from_dict({m: Fraction(v // common) for m, v in denom.items()}))
    Z = IntegerPolynomialRing(ring.names)
    p, q = Z.cancel(Z.ring.from_dict(numer), Z.ring.from_dict(denom))
    return (ring.from_dict({m: Fraction(v) for m, v in p.terms.items()}),
            ring.from_dict({m: Fraction(v) for m, v in q.terms.items()}))


# PORTED FROM SYMPY: sympy/polys/constructor.py:_construct_composite (the fractions of a fraction field)
def _fraction_from_coefficients(coefficients: dict[Monomial, Expr], gens: tuple[Expr, ...], domain: _Domain
                                ) -> tuple[PolyElement[Fraction], PolyElement[Fraction]]:
    """``rep/den`` of the coefficients (rational functions of the
    parameters): ``den`` the lcm of their denominators, reduced."""
    n, n_params = len(gens), len(domain.params)
    ring = PolyRing(QQ, _internal_names(n, n_params))
    Z = IntegerPolynomialRing(_internal_names(0, n_params))
    parts: list[tuple[Monomial, PolyElement[int], PolyElement[int]]] = []
    common = Z.one
    for m, c in coefficients.items():
        found = _coefficient_dicts(c, domain.params)
        if found is None:
            raise CoercionFailed('cannot convert %s into %s' % (c, domain.name))
        numer, denom = found
        if not numer:
            continue
        scale = _denominators_lcm_of(list(numer.values()) + list(denom.values()))
        d = Z.ring.from_dict({k: int(v * scale) for k, v in denom.items()})
        parts.append((m, Z.ring.from_dict({k: int(v * scale) for k, v in numer.items()}), d))
        common = Z.lcm(common, d)
    terms: dict[Monomial, Fraction] = {}
    for m, numerator, d in parts:
        for pm, v in (numerator * common.exquo(d)).terms.items():
            terms[m + pm] = terms.get(m + pm, Fraction(0)) + v
    zeros = tuple(0 for _ in range(n))
    rep = ring.from_dict({k: v for k, v in terms.items() if v})
    return _reduce_fraction(rep, ring.from_dict({zeros + pm: Fraction(v) for pm, v in common.terms.items()}))


# ---------------------------------------------------------------------
# the functions

def poly(expr: ExprLike, *gens: ExprLike) -> Poly:
    """``Poly(expr, *gens)``."""
    return Poly(expr, *gens)


def _as_poly(f: PolyLike, gens: Sequence[ExprLike]) -> Poly:
    return f if isinstance(f, Poly) and not gens else Poly(f, *gens)


def degree(f: PolyLike, gen: Union[int, ExprLike] = 0) -> int:
    """The degree of ``f`` in ``gen`` (``-1`` for zero)."""
    if isinstance(f, Poly):
        return f.degree(gen)
    if isinstance(gen, int):
        return Poly(f).degree(gen)
    return Poly(f, gen).degree()


def LC(f: PolyLike, *gens: ExprLike) -> Expr:
    return _as_poly(f, gens).LC()


def _numbers_only(f: PolyLike, g: PolyLike, gens: Sequence[ExprLike]) -> Optional[tuple[Expr, Expr]]:
    """``(f, g)`` as expressions when there are no generators (numbers)."""
    if gens or isinstance(f, Poly) or isinstance(g, Poly):
        return None
    ef, eg = to_expr(f), to_expr(g)
    if _common_gens(ef, eg):
        return None
    return ef, eg


def _extension_option(extension: Extension, gaussian: bool) -> Optional[list[Expr]]:
    """The algebraic atoms of the options ``extension`` and ``gaussian``
    (``None`` when neither asks for an extension: the domain is then
    constructed from the coefficients); ``OptionError`` for an extension
    which is not built from ``I`` and radicals of rational numbers."""
    from .numberfieldpolys import extension_atoms
    if extension is None or extension is False:
        return [I] if gaussian else None
    try:
        atoms = extension_atoms(extension)
    except (ValueError, TypeError) as error:
        raise OptionError(str(error)) from None
    if gaussian and I not in atoms:
        atoms.append(I)
    return atoms


def _ext_gens(exprs: Sequence[Expr], gens: Sequence[ExprLike]) -> tuple[Expr, ...]:
    """The generators given followed by the other symbols of the
    expressions (the parameters of the coefficients, which a number field
    cannot hold); none when none are given."""
    if not gens:
        return ()
    generators = tuple(to_expr(g) for g in gens)
    taken: set[Expr] = set()
    for g in generators:
        taken |= g.free_symbols
    others: set[Expr] = set()
    for e in exprs:
        others |= {s for s in e.free_symbols if s not in taken}
    return generators + sort_gens(list(others))


def _as_plain(f: PolyLike) -> Expr:
    return f.as_expr() if isinstance(f, Poly) else to_expr(f)


def _gens_of(f: PolyLike, g: PolyLike, gens: Sequence[ExprLike]) -> Sequence[ExprLike]:
    if gens:
        return gens
    if isinstance(f, Poly):
        return f.gens
    if isinstance(g, Poly):
        return g.gens
    return ()


def _ext_gcd_or_lcm(lcm: bool, f: PolyLike, g: PolyLike, gens: Sequence[ExprLike], atoms: Sequence[Expr]
                    ) -> Optional[Expr]:
    """The gcd (the lcm) over the number field of ``atoms`` and of the
    algebraic numbers of the coefficients
    (:mod:`~sympy_extras.polys.numberfieldpolys`); ``None`` when there is
    none or a coefficient is not in it."""
    from .numberfieldpolys import ext_gcd_expr, ext_lcm_expr
    ef, eg = _as_plain(f), _as_plain(g)
    generators = _ext_gens([ef, eg], _gens_of(f, g, gens))
    try:
        if lcm:
            return ext_lcm_expr(ef, eg, generators, atoms, True)
        return ext_gcd_expr(ef, eg, generators, atoms, True)
    except (CoercionFailed, PolynomialError):
        return None


@evaluating
def gcd(f: PolyLike, g: PolyLike, *gens: ExprLike, extension: Extension = None, gaussian: bool = False) -> Expr:
    """The gcd of two polynomial expressions, as an expression (of two
    rationals, the gcd of the numerators over the lcm of the denominators;
    of other numbers, 1).

    Coefficients with ``I`` are taken in ``ZZ_I`` (or ``QQ_I``); other
    algebraic numbers (``sqrt(2)``) are generators unless ``extension``
    is given (``True`` or the algebraic numbers to adjoin; ``gaussian``
    adjoins ``I``) or the generators are: the gcd is then the monic gcd
    over the number field (:mod:`~sympy_extras.polys.numberfieldpolys`).

    The gcd with 0 keeps the integer content, SymPy's convention:
    ``gcd(2*x, 0)`` is ``2*x``, where :meth:`Poly.gcd` over ``QQ`` gives
    the monic ``x``.

    >>> from sympy_extras.core import Symbol, I, sqrt
    >>> x = Symbol('x')
    >>> gcd(x**2 + 1, x - I), gcd(x**2 - 2, x - sqrt(2)), gcd(x**2 - 2, x - sqrt(2), extension=True)
    (x - I, 1, x - sqrt(2))
    """
    atoms = _extension_option(extension, gaussian)
    if atoms is not None:
        found = _ext_gcd_or_lcm(False, f, g, gens, atoms)
        if found is not None:
            return found
    numbers = _numbers_only(f, g, gens)
    if numbers is not None:
        na, nb = numbers
        if isinstance(na, Rational) and isinstance(nb, Rational):
            from math import lcm as integer_lcm
            return number_from_fraction(Fraction(integer_gcd(na.p, nb.p), integer_lcm(na.q, nb.q)))
        return Integer(1)
    try:
        pf = _as_poly(f, gens) if gens or isinstance(f, Poly) else Poly(to_expr(f), *_common_gens(f, g))
        result = pf.gcd(g)
    except CoercionFailed:
        found = _ext_gcd_or_lcm(False, f, g, gens, [])
        if found is None:
            raise
        return found
    if result.is_ex:
        # algebraic coefficients: over their number field when there is one
        # (exact zero tests), over EX otherwise
        found = _ext_gcd_or_lcm(False, f, g, gens, [])
        if found is not None:
            return found
    return result.as_expr()


@evaluating
def lcm(f: PolyLike, g: PolyLike, *gens: ExprLike, extension: Extension = None, gaussian: bool = False) -> Expr:
    """The lcm of two polynomial expressions, as an expression (of two
    rationals, the lcm of the numerators over the gcd of the
    denominators; of other numbers, their product); algebraic
    coefficients as in :func:`gcd`.

    >>> from sympy_extras.core import Symbol, I
    >>> x = Symbol('x')
    >>> lcm(x**2 + 1, x - I), lcm(I*x + 1, x + 2)
    (x**2 + 1, x**2 + x*(2 - I) - 2*I)
    """
    atoms = _extension_option(extension, gaussian)
    if atoms is not None:
        found = _ext_gcd_or_lcm(True, f, g, gens, atoms)
        if found is not None:
            return found
    numbers = _numbers_only(f, g, gens)
    if numbers is not None:
        na, nb = numbers
        if isinstance(na, Rational) and isinstance(nb, Rational):
            from math import lcm as integer_lcm
            return number_from_fraction(Fraction(integer_lcm(na.p, nb.p), integer_gcd(na.q, nb.q)))
        return mul(na, nb)
    try:
        pf = _as_poly(f, gens) if gens or isinstance(f, Poly) else Poly(to_expr(f), *_common_gens(f, g))
        result = pf.lcm(g)
    except CoercionFailed:
        found = _ext_gcd_or_lcm(True, f, g, gens, [])
        if found is None:
            raise
        return found
    if result.is_ex:
        found = _ext_gcd_or_lcm(True, f, g, gens, [])
        if found is not None:
            return found
    return result.as_expr()


# PORTED FROM SYMPY: sympy/polys/polytools.py:gcd_list (the API; computed by folding gcd)
@evaluating
def gcd_list(seq: Sequence[PolyLike], *gens: ExprLike) -> Expr:
    """The gcd of a list of polynomial expressions (``0`` of an empty
    list), folding :func:`gcd`: SymPy's results, with its primitive and
    sign conventions. The gcd of one element ``a`` is ``gcd(a, a)``
    (``gcd_list([-2])`` is 2; SymPy returns ``a`` itself, see
    docs/conventions.md).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.polys.polytools import gcd_list
    >>> n = symbols('n')
    >>> gcd_list([2*n + 2, 4*n**2 - 4]), gcd_list([n**2 - 1, n + 1, 3*n + 3])
    (2*n + 2, n + 1)
    """
    if not seq:
        return Integer(0)
    if len(seq) == 1:
        # normalised as gcd(a, a): SymPy returns the element as it is
        # (sympy/sympy#32061 FE8: gcd_list([-2]) was -2, gcd_list([-2, -2]) 2)
        return gcd(seq[0], seq[0], *gens)
    first = seq[0]
    result = first.as_expr() if isinstance(first, Poly) else to_expr(first)
    for g in seq[1:]:
        result = gcd(result, g, *gens)
    return result


# PORTED FROM SYMPY: sympy/polys/polytools.py:lcm_list (the API; computed by folding lcm)
@evaluating
def lcm_list(seq: Sequence[PolyLike], *gens: ExprLike) -> Expr:
    """The lcm of a list of polynomial expressions (``1`` of an empty
    list), folding :func:`lcm`; of one element ``a`` it is ``lcm(a, a)``
    (``lcm_list([-x])`` is ``x``).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.polys.polytools import lcm_list
    >>> n = symbols('n')
    >>> lcm_list([n**2 - 1, n + 1, 3*n + 3])
    3*n**2 - 3
    """
    if not seq:
        return Integer(1)
    if len(seq) == 1:
        # normalised as lcm(a, a) (sympy/sympy#32061 FE8: lcm_list([-x]) was -x)
        return lcm(seq[0], seq[0], *gens)
    first = seq[0]
    result = first.as_expr() if isinstance(first, Poly) else to_expr(first)
    for g in seq[1:]:
        result = lcm(result, g, *gens)
    return result


def _common_gens(f: PolyLike, g: PolyLike) -> tuple[Expr, ...]:
    """The generators of ``f`` and ``g`` together (SymPy's
    ``parallel_poly_from_expr``)."""
    ef = f.as_expr() if isinstance(f, Poly) else to_expr(f)
    eg = g.as_expr() if isinstance(g, Poly) else to_expr(g)
    _, gens = _decompose_without_gens_many([ef, eg])
    return gens


def _denominators_lcm(f: PolyElement[Fraction]) -> int:
    result = 1
    for c in f.terms.values():
        result = result * c.denominator // integer_gcd(result, c.denominator)
    return result


@evaluating
def resultant(f: PolyLike, g: PolyLike, *gens: ExprLike) -> Expr:
    """The resultant in the first generator; algebraic coefficients
    (``I``, ``sqrt(2)`` with the generators given) over their number
    field.

    >>> from sympy_extras.core import Symbol, I
    >>> x, a = Symbol('x'), Symbol('a')
    >>> resultant(x**2 + 1, x - 2*I), resultant(x**2 + 1, x - I*a, x)
    (-3, 1 - a**2)
    """
    from .numberfieldpolys import ext_resultant
    pair: Optional[tuple[Poly, Poly]] = None
    try:
        pf = _as_poly(f, gens)
        pair = pf._unified(g if isinstance(g, Poly) else Poly(g, *(gens or pf.gens)))
    except CoercionFailed:
        pass
    if pair is None or pair[0].is_ex:
        # algebraic coefficients: over their number field when there is one
        # (exact zero tests), over EX otherwise
        ef, eg = _as_plain(f), _as_plain(g)
        generators = _gens_of(f, g, gens) or _common_gens(ef, eg)
        try:
            return ext_resultant(ef, eg, _ext_gens([ef, eg], generators), [])
        except (CoercionFailed, PolynomialError):
            if pair is None:
                raise CoercionFailed('the coefficients of %s and %s are not ported yet' % (ef, eg)) from None
    if pair is None:
        raise CoercionFailed('the coefficients of %s and %s are not ported yet' % (f, g))
    r = pair[0].resultant(pair[1])
    return r.as_expr() if isinstance(r, Poly) else r


@evaluating
def discriminant(f: PolyLike, *gens: ExprLike) -> Expr:
    d = _as_poly(f, gens).discriminant()
    return d.as_expr() if isinstance(d, Poly) else d


# ---------------------------------------------------------------------
# division: div, the pseudo-division, reduced and groebner

def _parallel_polys(exprs: Sequence[PolyLike], gens: Sequence[ExprLike], domain: Optional[str], name: str
                    ) -> list[Poly]:
    """The polynomials in the same generators over one domain (SymPy's
    ``parallel_poly_from_expr``): in the generators given, in those of the
    polynomials when all are ``Poly``, otherwise in those of all the
    expressions together (``ComputationFailed`` when there are none); over
    the domain named by ``domain``, or the one of all the coefficients."""
    polys: list[Poly]
    if gens:
        polys = [Poly(f, *gens) for f in exprs]
    elif exprs and all(isinstance(f, Poly) for f in exprs):
        polys = [f for f in exprs if isinstance(f, Poly)]
    else:
        plain = [_as_plain(f) for f in exprs]
        _, generators = _decompose_without_gens_many(plain)
        if not generators:
            raise ComputationFailed('%s(%s) failed without generators' % (name, ', '.join(str(e) for e in plain)))
        polys = [Poly(e, *generators) for e in plain]
    if not polys:
        return []
    common = polys[0]
    for p in polys[1:]:
        common = common._unified(p)[0]
    polys = [common._unified(p)[1] for p in polys]
    if domain is not None:
        symbols: set[Basic] = set()
        for p in polys:
            symbols |= p.free_symbols
        target = _parse_domain(domain, symbols)
        polys = [p._set_domain(target) for p in polys]
    return polys


def _no_options_with_cases(domain: Optional[str], auto: Optional[bool]) -> None:
    """The cases are those of the fraction field of the parameters:
    ``OptionError`` for the options ``domain`` and ``auto``."""
    if domain is not None or auto is not None:
        raise OptionError("the options 'domain' and 'auto' do not go with cases=True")


def _auto(auto: Optional[bool], domain: Optional[str]) -> bool:
    """SymPy's option ``auto``: a ring goes to its fraction field unless
    ``auto=False`` or a domain is named."""
    return auto if auto is not None else domain is None


@overload
def div(f: PolyLike, g: PolyLike, *gens: ExprLike, domain: Optional[str] = None, auto: Optional[bool] = None,
        cases: Literal[False] = False) -> tuple[Expr, Expr]: ...


@overload
def div(f: PolyLike, g: PolyLike, *gens: ExprLike, domain: Optional[str] = None, auto: Optional[bool] = None,
        cases: Literal[True]) -> list[tuple[Boolean, tuple[Expr, Expr]]]: ...


# PORTED FROM SYMPY: sympy/polys/polytools.py:div
@evaluating
def div(f: PolyLike, g: PolyLike, *gens: ExprLike, domain: Optional[str] = None, auto: Optional[bool] = None,
        cases: bool = False) -> Union[tuple[Expr, Expr], list[tuple[Boolean, tuple[Expr, Expr]]]]:
    """The quotient and the remainder of ``f`` divided by ``g``
    (:meth:`Poly.div`), as expressions: SymPy's ``div``, which gives
    polynomials when ``f`` and ``g`` are ``Poly`` (here the method
    :meth:`Poly.div` does: one return type). The generators are those
    given, those of a ``Poly`` argument, or all those of ``f`` and ``g``; over a ring (``ZZ``,
    ``ZZ[a]``) the division is over its fraction field, the results
    brought back to the ring when they are in it, unless ``auto=False``
    or a domain is named (the division in the ring, SymPy's
    ``dmp_rr_div``). With parameters the answer is the generic one (it
    holds where no leading coefficient met vanishes);
    ``div(f, g, x, cases=True)`` gives all of them
    (:func:`~sympy_extras.polys.divisioncases.division_cases`).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.polys.polytools import div
    >>> a, x, y = symbols('a x y')
    >>> div(x**2 + 1, 2*x - 4), div(x**2 + 1, 2*x - 4, domain='ZZ')
    ((x/2 + 1, 5), (0, x**2 + 1))
    >>> div(x**2 + a*x + 1, a*x + 1, x)
    (x/a + (a**2 - 1)/a**2, a**(-2))
    """
    if cases:
        _no_options_with_cases(domain, auto)
        from .divisioncases import division_cases
        return division_cases(f, g, *gens)
    F, G = _parallel_polys([f, g], gens, domain, 'div')
    q, r = F.div(G, _auto(auto, domain))
    return q.as_expr(), r.as_expr()


# PORTED FROM SYMPY: sympy/polys/polytools.py:quo
@evaluating
def quo(f: PolyLike, g: PolyLike, *gens: ExprLike, domain: Optional[str] = None, auto: Optional[bool] = None) -> Expr:
    """The quotient of :func:`div`."""
    return div(f, g, *gens, domain=domain, auto=auto)[0]


# PORTED FROM SYMPY: sympy/polys/polytools.py:rem
@evaluating
def rem(f: PolyLike, g: PolyLike, *gens: ExprLike, domain: Optional[str] = None, auto: Optional[bool] = None) -> Expr:
    """The remainder of :func:`div`."""
    return div(f, g, *gens, domain=domain, auto=auto)[1]


# PORTED FROM SYMPY: sympy/polys/polytools.py:exquo
@evaluating
def exquo(f: PolyLike, g: PolyLike, *gens: ExprLike, domain: Optional[str] = None) -> Expr:
    """The exact quotient of ``f`` by ``g`` (:meth:`Poly.exquo`),
    ``ExactQuotientFailed`` when ``g`` does not divide ``f``.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.polys.polytools import exquo
    >>> a, x = symbols('a x')
    >>> exquo(x**2 - a**2, x - a, x)
    a + x
    """
    F, G = _parallel_polys([f, g], gens, domain, 'exquo')
    return F.exquo(G).as_expr()


# PORTED FROM SYMPY: sympy/polys/polytools.py:pdiv
@evaluating
def pdiv(f: PolyLike, g: PolyLike, *gens: ExprLike, domain: Optional[str] = None) -> tuple[Expr, Expr]:
    """The pseudo-quotient and the pseudo-remainder in the first
    generator (:meth:`Poly.pdiv`), as expressions: fraction-free, they
    hold for every value of the parameters.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.polys.polytools import pdiv
    >>> a, x = symbols('a x')
    >>> pdiv(x**2 + a, a*x + 1, x)
    (a*x - 1, a**3 + 1)
    """
    F, G = _parallel_polys([f, g], gens, domain, 'pdiv')
    q, r = F.pdiv(G)
    return q.as_expr(), r.as_expr()


# PORTED FROM SYMPY: sympy/polys/polytools.py:prem
@evaluating
def prem(f: PolyLike, g: PolyLike, *gens: ExprLike, domain: Optional[str] = None) -> Expr:
    """The pseudo-remainder of :func:`pdiv`."""
    return pdiv(f, g, *gens, domain=domain)[1]


# PORTED FROM SYMPY: sympy/polys/polytools.py:pquo
@evaluating
def pquo(f: PolyLike, g: PolyLike, *gens: ExprLike, domain: Optional[str] = None) -> Expr:
    """The pseudo-quotient of :func:`pdiv`."""
    return pdiv(f, g, *gens, domain=domain)[0]


# PORTED FROM SYMPY: sympy/polys/polytools.py:pexquo
@evaluating
def pexquo(f: PolyLike, g: PolyLike, *gens: ExprLike, domain: Optional[str] = None) -> Expr:
    """The pseudo-quotient of :func:`pdiv` when the pseudo-remainder is
    zero, ``ExactQuotientFailed`` otherwise."""
    F, G = _parallel_polys([f, g], gens, domain, 'pexquo')
    return F.pexquo(G).as_expr()


class _FieldImage(Generic[T]):
    """The polynomials of one domain as elements of a polynomial ring over
    a field (the domain, or its fraction field) with a monomial order:
    ``image`` and ``preimage`` (a polynomial over the field of the
    domain)."""

    def __init__(self, ring: PolyRing[T], image: Callable[[Poly], PolyElement[T]],
                 preimage: Callable[[PolyElement[T]], Poly]) -> None:
        self.ring: Final[PolyRing[T]] = ring
        self.image: Final[Callable[[Poly], PolyElement[T]]] = image
        self.preimage: Final[Callable[[PolyElement[T]], Poly]] = preimage


def _rational_image(template: Poly, order: MonomialOrder) -> _FieldImage[Fraction]:
    """``ZZ`` and ``QQ``: the polynomials over ``QQ``."""
    names = _internal_names(len(template._gens), 0)
    ring = PolyRing(QQ, names, order)
    plain = PolyRing(QQ, names)
    rational = _Domain(False, ())

    def image(p: Poly) -> PolyElement[Fraction]:
        return ring.from_dict(dict(p._rep.terms))

    def preimage(e: PolyElement[Fraction]) -> Poly:
        return Poly._new(plain.from_dict(dict(e.terms)), template._gens, rational)
    return _FieldImage(ring, image, preimage)


def _rational_function_image(template: Poly, order: MonomialOrder,
                             field: Optional[Domain[SparseFracElement[Fraction]]] = None
                             ) -> _FieldImage[SparseFracElement[Fraction]]:
    """``ZZ[a]``, ``QQ[a]``, ``ZZ(a)``, ``QQ(a)``: the polynomials over the
    field of rational functions ``QQ(a)`` (or over ``field``, a domain with
    the same elements: the one of :mod:`~sympy_extras.polys.divisioncases`
    which records the zero tests), brought back over the fraction field of
    the domain with a common denominator."""
    n, k = len(template._gens), len(template._domain.params)
    R = RationalPolynomialRing(_internal_names(0, k))
    K = SparseFractionField(R)
    ring = PolyRing(field if field is not None else K, _internal_names(n, 0), order)
    plain = PolyRing(QQ, _internal_names(n, k))
    fraction_domain = template._domain.to_field()
    zeros = tuple(0 for _ in range(n))

    def image(p: Poly) -> PolyElement[SparseFracElement[Fraction]]:
        den = R.ring.from_dict(p._param_terms(p.den))
        return ring.from_dict({m: K.new(R.ring.from_dict(terms), den) for m, terms in p._split().items()})

    def preimage(e: PolyElement[SparseFracElement[Fraction]]) -> Poly:
        common = R.one
        for c in e.terms.values():
            common = R.lcm(common, c.denom)
        terms: dict[Monomial, Fraction] = {}
        for m, c in e.terms.items():
            for pm, v in (c.numer * common.exquo(c.denom)).terms.items():
                terms[m + pm] = v
        rep = plain.from_dict(terms)
        den = plain.from_dict({zeros + pm: v for pm, v in common.terms.items()})
        p, q = _reduce_fraction(rep, den)
        return Poly._new(p, template._gens, fraction_domain, q)
    return _FieldImage(ring, image, preimage)


def _ex_image(template: Poly, order: MonomialOrder) -> _FieldImage[Expr]:
    """``EX``: the polynomials over the expression domain."""
    names = _internal_names(len(template._gens), 0)
    ring = PolyRing(EX, names, order)
    plain = PolyRing(EX, names)

    def image(p: Poly) -> PolyElement[Expr]:
        return ring.from_dict(dict(p.ex_rep.terms))

    def preimage(e: PolyElement[Expr]) -> Poly:
        return Poly._new_ex(plain.from_dict(dict(e.terms)), template._gens)
    return _FieldImage(ring, image, preimage)


def _algebraic_image(template: Poly, order: MonomialOrder) -> _FieldImage[list[Fraction]]:
    """A number field ``QQ<alpha>``: the polynomials over it."""
    K = template._alg_field()
    names = _internal_names(len(template._gens), 0)
    ring = PolyRing(K, names, order)
    plain = PolyRing(K, names)

    def image(p: Poly) -> PolyElement[list[Fraction]]:
        return ring.from_dict(dict(p.alg_rep.terms))

    def preimage(e: PolyElement[list[Fraction]]) -> Poly:
        return Poly._new_alg(plain.from_dict(dict(e.terms)), template._gens, template._domain)
    return _FieldImage(ring, image, preimage)


def _reduced_in(image: _FieldImage[T], f: Poly, divisors: Sequence[Poly]) -> tuple[list[Poly], Poly]:
    quotients, remainder = image.image(f).div([image.image(g) for g in divisors])
    return [image.preimage(q) for q in quotients], image.preimage(remainder)


# PORTED FROM SYMPY: sympy/polys/rings.py:PolyElement.div (a ring: the term division when exact only)
def _ring_reduction(f: dict[Monomial, T], divisors: Sequence[dict[Monomial, T]], K: Domain[T], order: MonomialOrder
                    ) -> tuple[list[dict[Monomial, T]], dict[Monomial, T]]:
    """The division algorithm of ``order`` over a ring which is not a
    field: a term is divided by the first divisor whose leading term
    divides it, the coefficients included (SymPy's ``PolyElement.div``
    over ``ZZ`` or ``ZZ[a]``); otherwise it goes to the remainder."""
    key = order.key
    leading = [max(g, key=key) for g in divisors]
    quotients: list[dict[Monomial, T]] = [{} for _ in divisors]
    remainder: dict[Monomial, T] = {}
    p = dict(f)
    while p:
        m = max(p, key=key)
        c = p[m]
        for i, g in enumerate(divisors):
            lm = leading[i]
            if not monomial_divides(lm, m):
                continue
            try:
                q_coefficient = K.exquo(c, g[lm])
            except ValueError:
                continue
            q_monomial = monomial_div(m, lm)
            quotients[i][q_monomial] = K.add(quotients[i].get(q_monomial, K.zero), q_coefficient)
            for mg, cg in g.items():
                place = monomial_mul(mg, q_monomial)
                value = K.sub(p.get(place, K.zero), K.mul(cg, q_coefficient))
                if K.is_zero(value):
                    p.pop(place, None)
                else:
                    p[place] = value
            break
        else:
            remainder[m] = c
            del p[m]
    return quotients, remainder


def _ring_reduced(f: Poly, divisors: Sequence[Poly], order: MonomialOrder) -> tuple[list[Poly], Poly]:
    """:func:`_ring_reduction` over ``ZZ``, ``ZZ[a]`` or ``QQ[a]``: the
    coefficients in the ring of the parameters (``ZZ[a]``, ``QQ[a]``) or
    in ``ZZ``."""
    params = f._domain.params
    plain = f._rep.ring
    if not params:
        qz, rz = _ring_reduction({m: int(c) for m, c in f._rep.terms.items()},
                                 [{m: int(c) for m, c in g._rep.terms.items()} for g in divisors], ZZ, order)
        return ([f._same_ring(plain.from_dict({m: Fraction(c) for m, c in q.items()})) for q in qz],
                f._same_ring(plain.from_dict({m: Fraction(c) for m, c in rz.items()})))
    names = _internal_names(0, len(params))

    def split_terms(p: Poly) -> dict[Monomial, dict[Monomial, Fraction]]:
        return {m: terms for m, terms in p._split().items()}

    def joined(terms: dict[Monomial, dict[Monomial, Fraction]]) -> Poly:
        return f._same_ring(plain.from_dict({m + pm: v for m, c in terms.items() for pm, v in c.items()}))
    if f._domain.integral:
        Z = IntegerPolynomialRing(names)
        qi, ri = _ring_reduction(
            {m: Z.ring.from_dict({pm: int(v) for pm, v in c.items()}) for m, c in split_terms(f).items()},
            [{m: Z.ring.from_dict({pm: int(v) for pm, v in c.items()}) for m, c in split_terms(g).items()}
             for g in divisors], Z, order)
        return ([joined({m: {pm: Fraction(v) for pm, v in c.terms.items()} for m, c in q.items()}) for q in qi],
                joined({m: {pm: Fraction(v) for pm, v in c.terms.items()} for m, c in ri.items()}))
    Q = RationalPolynomialRing(names)
    qq, rq = _ring_reduction({m: Q.ring.from_dict(c) for m, c in split_terms(f).items()},
                             [{m: Q.ring.from_dict(c) for m, c in split_terms(g).items()} for g in divisors], Q, order)
    return ([joined({m: dict(c.terms) for m, c in q.items()}) for q in qq], joined({m: dict(c.terms) for m, c in rq.items()}))


def _retracted_all(polys: Sequence[Poly], domain: _Domain) -> Optional[list[Poly]]:
    """The polynomials over the ring ``domain`` (``ZZ``, ``ZZ[a]``,
    ``QQ[a]``), ``None`` when one of them is not over it (SymPy's
    ``to_ring`` of them all)."""
    found: list[Poly] = []
    for p in polys:
        if p._ex is not None or p._alg is not None:
            return None
        if not domain.params:
            if domain.integral and any(c.denominator != 1 for c in p._rep.terms.values()):
                return None
            found.append(Poly._new(p._rep, p._gens, domain))
            continue
        retracted = p._retracted(domain)
        if retracted is None:
            return None
        found.append(retracted)
    return found


def _is_ring(domain: _Domain) -> bool:
    """Whether the domain is a ring which is not a field: ``ZZ``,
    ``ZZ[a]``, ``QQ[a]``."""
    return not domain.ex and domain.algebraic is None and not domain.fraction and (
        domain.integral or bool(domain.params))


def _reduced_polys(f: Poly, divisors: Sequence[Poly], order: MonomialOrder, auto: bool = True
                   ) -> tuple[list[Poly], Poly]:
    """SymPy's ``reduced`` on polynomials of one domain: the division
    algorithm over its field (the results brought back to a ring when
    they are all in it), or over the ring itself with ``auto=False``."""
    if any(g.is_zero for g in divisors):
        raise ZeroDivisionError('polynomial division')
    domain = f._domain
    if _is_ring(domain) and not auto:
        return _ring_reduced(f, divisors, order)
    quotients: list[Poly]
    remainder: Poly
    if f._ex is not None:
        quotients, remainder = _reduced_in(_ex_image(f, order), f, divisors)
    elif f._alg is not None:
        quotients, remainder = _reduced_in(_algebraic_image(f, order), f, divisors)
    elif domain.params:
        quotients, remainder = _reduced_in(_rational_function_image(f, order), f, divisors)
    else:
        quotients, remainder = _reduced_in(_rational_image(f, order), f, divisors)
    if _is_ring(domain):
        retracted = _retracted_all(quotients + [remainder], domain)
        if retracted is not None:
            return retracted[:-1], retracted[-1]
    return quotients, remainder


@overload
def reduced(f: PolyLike, G: Sequence[PolyLike], *gens: ExprLike, order: OrderLike = 'lex',
            domain: Optional[str] = None, auto: Optional[bool] = None,
            cases: Literal[False] = False) -> tuple[list[Expr], Expr]: ...


@overload
def reduced(f: PolyLike, G: Sequence[PolyLike], *gens: ExprLike, order: OrderLike = 'lex',
            domain: Optional[str] = None, auto: Optional[bool] = None,
            cases: Literal[True]) -> list[tuple[Boolean, tuple[list[Expr], Expr]]]: ...


# PORTED FROM SYMPY: sympy/polys/polytools.py:reduced
@evaluating
def reduced(f: PolyLike, G: Sequence[PolyLike], *gens: ExprLike, order: OrderLike = 'lex',
            domain: Optional[str] = None, auto: Optional[bool] = None, cases: bool = False
            ) -> Union[tuple[list[Expr], Expr], list[tuple[Boolean, tuple[list[Expr], Expr]]]]:
    """The reduction of ``f`` modulo the polynomials ``G`` (SymPy's
    ``reduced``): ``(Q, r)`` with ``f = sum(q*g for q, g in zip(Q, G)) +
    r``, no term of ``r`` divisible by the leading term of an element of
    ``G`` in the monomial ``order`` (``'lex'``, ``'grlex'``,
    ``'grevlex'``). The division algorithm: the leading term of what is
    left is divided by the leading term of the first ``g`` whose leading
    monomial divides it, or goes to the remainder.

    Over a ring (``ZZ``, ``ZZ[a]``) the division is over its fraction
    field, the results brought back to the ring when they all are in it,
    unless ``auto=False`` or a domain is named: the division in the ring
    (a term is divided only when its coefficient is divisible there). With
    parameters the answer is the generic one: it holds where no leading
    coefficient of ``G`` in the order vanishes (and the coefficients are
    defined), as SymPy's; ``reduced(f, G, x, y, cases=True)`` gives the
    others (:func:`~sympy_extras.polys.divisioncases.reduction_cases`).
    The reduction of ``0`` has the quotients ``0`` (SymPy returns an empty
    list), and the answers are expressions also for ``Poly`` arguments
    (SymPy's are then ``Poly``: one return type).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.polys.polytools import reduced
    >>> a, x, y = symbols('a x y')
    >>> reduced(2*x**4 + y**2 - x**2 + y**3, [x**3 - x, y**3 - y], x, y)
    ([2*x, 1], x**2 + y**2 + y)
    >>> reduced(x**3*y + a*x, [a*x**2 + y, x*y - a], x, y)
    ([x*y/a, -y/a], a*x - y)
    """
    if cases:
        _no_options_with_cases(domain, auto)
        from .divisioncases import reduction_cases
        return reduction_cases(f, G, *gens, order=order)
    polys = _parallel_polys([f] + list(G), gens, domain, 'reduced')
    Q, r = _reduced_polys(polys[0], polys[1:], as_order(order), _auto(auto, domain))
    return [q.as_expr() for q in Q], r.as_expr()


def _groebner_in(image: _FieldImage[T], polys: Sequence[Poly]) -> list[Poly]:
    from .ideals import groebner as field_groebner
    basis = field_groebner([image.image(p) for p in polys if not p.is_zero], image.ring)
    return [image.preimage(g) for g in basis]


# PORTED FROM SYMPY: sympy/polys/polytools.py:Poly.clear_denoms (as GroebnerBasis._new uses it)
def _cleared(p: Poly, domain: _Domain) -> Poly:
    """A monic element of a Gröbner basis over the field of a ring
    ``domain`` brought back to it, as SymPy's ``clear_denoms``: over ``ZZ``
    and ``ZZ[a]`` the primitive polynomial with a positive leading
    coefficient, over ``QQ[a]`` the one whose leading coefficient is the
    monic lcm of the denominators."""
    if not domain.params:
        scale = _denominators_lcm(p._rep)
        return Poly._new(p._rep.mul_ground(Fraction(scale)), p._gens, domain)
    if domain.integral:
        return Poly._new(p._rep, p._gens, domain)
    return Poly._new(p._rep.exquo_ground(p.den.LC), p._gens, domain)


def _field_basis(polys: Sequence[Poly], order: MonomialOrder) -> list[Poly]:
    """The reduced Gröbner basis (monic) over the field of the domain of
    the polynomials."""
    nonzero = [p for p in polys if not p.is_zero]
    if not nonzero:
        return []
    f = nonzero[0]
    if f._ex is not None:
        return _groebner_in(_ex_image(f, order), nonzero)
    if f._alg is not None:
        return _groebner_in(_algebraic_image(f, order), nonzero)
    if f._domain.params:
        return _groebner_in(_rational_function_image(f, order), nonzero)
    return _groebner_in(_rational_image(f, order), nonzero)


def _basis_over(polys: Sequence[Poly], order: MonomialOrder, domain: _Domain) -> list[Poly]:
    """The reduced Gröbner basis of SymPy's ``groebner`` over ``domain``:
    monic over a field, fraction-free over a ring (:func:`_cleared`)."""
    basis = _field_basis(polys, order)
    if _is_ring(domain):
        return [_cleared(g, domain) for g in basis]
    return basis


# PORTED FROM SYMPY: sympy/polys/polytools.py:GroebnerBasis
class GroebnerBasis:
    """A reduced Gröbner basis (SymPy's ``GroebnerBasis``): the polynomials,
    their generators, the domain and the monomial order, built by
    :func:`groebner`.

    The basis is computed over the field of the domain, where it is monic;
    over a ring (``ZZ``, ``ZZ[a]``, ``QQ[a]``) each element is then brought
    back to it fraction-free, as SymPy's: over ``ZZ`` and ``ZZ[a]`` the
    primitive polynomial with a positive leading coefficient, over
    ``QQ[a]`` the polynomial whose leading coefficient is the monic lcm of
    the denominators. With parameters the basis is the generic one.
    """

    __slots__ = ('_polys', '_gens', '_domain', '_order')

    def __init__(self, polys: Sequence[Poly], gens: tuple[Expr, ...], domain: _Domain, order: MonomialOrder) -> None:
        self._polys: Final[tuple[Poly, ...]] = tuple(polys)
        self._gens: Final[tuple[Expr, ...]] = gens
        self._domain: Final[_Domain] = domain
        self._order: Final[MonomialOrder] = order

    @property
    def exprs(self) -> list[Expr]:
        return [p.as_expr() for p in self._polys]

    @property
    def polys(self) -> list[Poly]:
        return list(self._polys)

    @property
    def gens(self) -> tuple[Expr, ...]:
        return self._gens

    @property
    def domain(self) -> str:
        """The name of the domain (``'ZZ[a]'``)."""
        return self._domain.name

    @property
    def order(self) -> str:
        """The name of the monomial order (``'lex'``)."""
        return self._order.name

    def __len__(self) -> int:
        return len(self._polys)

    def __iter__(self) -> Iterator[Expr]:
        return iter(self.exprs)

    def __getitem__(self, i: int) -> Expr:
        return self._polys[i].as_expr()

    def __eq__(self, other: object) -> bool:
        if isinstance(other, GroebnerBasis):
            return (self._gens == other._gens and self._order.name == other._order.name
                    and self._domain == other._domain and self._polys == other._polys)
        if isinstance(other, (list, tuple)):
            return len(other) == len(self._polys) and all(
                (isinstance(o, Poly) and o == p) or (isinstance(o, Expr) and o == p.as_expr())
                for o, p in zip(other, self._polys))
        return NotImplemented

    def __hash__(self) -> int:
        return hash(('GroebnerBasis', tuple(self.exprs), self._gens, self._order.name))

    # PORTED FROM SYMPY: sympy/printing/str.py:StrPrinter._print_GroebnerBasis, StrPrinter._print_Add
    def __str__(self) -> str:
        """SymPy's form: the terms of each element in the monomial order of
        the basis, each term printed in the printing order (a coefficient
        ``2 - 4*a`` as SymPy writes it)."""
        from sympy_extras.core.printing import printed_terms, sstr

        def element(e: Expr) -> str:
            if not isinstance(e, Add):
                return sstr(e)
            words: list[str] = []
            for term in printed_terms(e.args, self._order.name):
                t = sstr(term)
                if t.startswith('-'):
                    words.extend(['-', t[1:]])
                else:
                    words.extend(['+', t])
            sign = words.pop(0)
            return ('' if sign == '+' else sign) + ' '.join(words)
        return 'GroebnerBasis([%s], %s, domain=%r, order=%r)' % (
            ', '.join(element(e) for e in self.exprs), ', '.join(str(g) for g in self._gens),
            self.domain, self._order.name)

    __repr__ = __str__

    def _leading_monomial(self, p: Poly) -> Monomial:
        return max((m for m, _ in p.terms()), key=self._order.key)

    @property
    def is_zero_dimensional(self) -> bool:
        """Whether the ideal has finitely many zeros: every generator has a
        pure power among the leading monomials (SymPy's
        ``is_zero_dimensional``)."""
        seen = [False for _ in self._gens]
        for p in self._polys:
            m = self._leading_monomial(p)
            if sum(1 for e in m if e) == 1:
                seen[next(i for i, e in enumerate(m) if e)] = True
        return all(seen)

    def reduce(self, expr: PolyLike, auto: bool = True) -> tuple[list[Expr], Expr]:
        """The reduction of ``expr`` modulo the basis (:func:`reduced` in
        the order of the basis): ``(Q, r)``, ``r`` the normal form."""
        polys = _parallel_polys([expr] + list(self._polys), self._gens, None, 'reduce')
        Q, r = _reduced_polys(polys[0], polys[1:], self._order, auto)
        return [q.as_expr() for q in Q], r.as_expr()

    def contains(self, poly: PolyLike) -> bool:
        """Whether ``poly`` is in the ideal: its normal form is zero."""
        return self.reduce(poly)[1] == Integer(0)

    def fglm(self, order: OrderLike) -> GroebnerBasis:
        """The reduced Gröbner basis of the same zero-dimensional ideal for
        another ``order`` (SymPy's ``fglm``: ``NotImplementedError`` for an
        ideal of positive dimension), by
        :func:`~sympy_extras.polys.fglm.fglm`."""
        target = as_order(order)
        if target.name == self._order.name:
            return self
        if not self.is_zero_dimensional:
            raise NotImplementedError('Cannot convert Groebner bases of ideals with positive dimension')
        basis = _fglm_polys(list(self._polys), self._order, target)
        if _is_ring(self._domain):
            basis = [_cleared(g, self._domain) for g in basis]
        return GroebnerBasis(basis, self._gens, self._domain, target)


def _fglm_in(image: _FieldImage[T], polys: Sequence[Poly], target: MonomialOrder) -> list[Poly]:
    from .fglm import fglm as matrix_fglm
    basis = [image.image(p) for p in polys]
    return [image.preimage(g) for g in matrix_fglm([b.monic() for b in basis], image.ring, target)]


def _fglm_polys(polys: Sequence[Poly], order: MonomialOrder, target: MonomialOrder) -> list[Poly]:
    f = polys[0]
    if f._ex is not None:
        return _fglm_in(_ex_image(f, order), polys, target)
    if f._alg is not None:
        return _fglm_in(_algebraic_image(f, order), polys, target)
    if f._domain.params:
        return _fglm_in(_rational_function_image(f, order), polys, target)
    return _fglm_in(_rational_image(f, order), polys, target)


@overload
def groebner(F: Sequence[PolyLike], *gens: ExprLike, order: OrderLike = 'lex', domain: Optional[str] = None,
             method: Optional[str] = None, cases: Literal[False] = False) -> GroebnerBasis: ...


@overload
def groebner(F: Sequence[PolyLike], *gens: ExprLike, order: OrderLike = 'lex', domain: Optional[str] = None,
             method: Optional[str] = None, cases: Literal[True]) -> list[tuple[Boolean, GroebnerBasis]]: ...


# PORTED FROM SYMPY: sympy/polys/polytools.py:groebner
@evaluating
def groebner(F: Sequence[PolyLike], *gens: ExprLike, order: OrderLike = 'lex', domain: Optional[str] = None,
             method: Optional[str] = None, cases: bool = False
             ) -> Union[GroebnerBasis, list[tuple[Boolean, GroebnerBasis]]]:
    """The reduced Gröbner basis of the ideal generated by ``F`` (SymPy's
    ``groebner``), in the monomial ``order`` (``'lex'``, ``'grlex'``,
    ``'grevlex'``), computed by F4 or, with ``method='buchberger'``,
    Buchberger's algorithm (:func:`~sympy_extras.polys.ideals.groebner`).

    Over a field (``QQ``, ``ZZ(a)``, ``QQ(a)``, ``EX``) the basis is
    monic. Over a ring (``ZZ``, ``ZZ[a]``, ``QQ[a]``) it is computed over
    its fraction field and brought back to the ring fraction-free, as
    SymPy's ``clear_denoms``: over ``ZZ`` and ``ZZ[a]`` each element is
    primitive with a positive leading coefficient, over ``QQ[a]`` its
    leading coefficient is the monic lcm of the denominators. With
    parameters the basis is the generic one, the reduced Gröbner basis
    over the field of rational functions in them: it specialises to the
    reduced Gröbner basis of the specialised polynomials except at the
    zeros of finitely many polynomials in the parameters (a leading
    coefficient, a pivot of the computation); ``groebner(F, x, y,
    cases=True)`` gives the bases there
    (:func:`~sympy_extras.polys.divisioncases.groebner_cases`).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.polys.polytools import groebner
    >>> a, x, y = symbols('a x y')
    >>> groebner([a*x**2 + y, x*y - a], x, y)
    GroebnerBasis([a**2*x + y**2, a**3 + y**3], x, y, domain='ZZ[a]', order='lex')
    >>> G = groebner([x**2/a + y, x*y - a], x, y)
    >>> G, G.contains(x + y**2)
    (GroebnerBasis([x + y**2, a + y**3], x, y, domain='ZZ(a)', order='lex'), True)
    """
    if cases:
        _no_options_with_cases(domain, None)
        from .divisioncases import groebner_cases
        if method is not None:
            from sympy_extras.settings import configure
            with configure(groebner_algorithm=method):
                return groebner_cases(F, *gens, order=order)
        return groebner_cases(F, *gens, order=order)
    target = as_order(order)
    polys = _parallel_polys(list(F), gens, domain, 'groebner')
    if not polys:
        if not gens:
            raise ComputationFailed('groebner() failed without generators')
        return GroebnerBasis([], tuple(to_expr(g) for g in gens), _Domain(True, ()), target)
    if method is not None:
        from sympy_extras.settings import configure
        with configure(groebner_algorithm=method):
            basis = _basis_over(polys, target, polys[0]._domain)
    else:
        basis = _basis_over(polys, target, polys[0]._domain)
    return GroebnerBasis(basis, polys[0]._gens, polys[0]._domain, target)


# ---------------------------------------------------------------------
# rational functions

def _joint_rings(exprs: Sequence[Expr], expand: bool = True) -> tuple[tuple[Expr, ...], list[dict[Monomial, Fraction]]]:
    """SymPy's ``sring`` of several expressions without generators: every
    factor which is not a number is a generator (the generators of all the
    expressions together, sorted), the coefficients rational (``ZZ`` or
    ``QQ``; ``I`` and floats are not ported yet)."""
    decomposed, gens = _decompose_without_gens_many(exprs, expand)
    result: list[dict[Monomial, Fraction]] = []
    if not gens:
        return gens, [{} for _ in exprs]
    for terms in decomposed:
        rep: dict[Monomial, Fraction] = {}
        for m, cs in terms.items():
            c = add(*cs)
            if not isinstance(c, Rational):
                raise CoercionFailed('the domain of %s (ZZ_I, RR, EX) is not ported yet' % (c,))
            value = rep.get(m, Fraction(0)) + c.as_fraction()
            if value:
                rep[m] = value
            else:
                rep.pop(m, None)
        result.append(rep)
    return gens, result


def _joint_rings_gaussian(exprs: Sequence[Expr], expand: bool = True
                          ) -> tuple[tuple[Expr, ...], list[dict[Monomial, GaussianRational]]]:
    """:func:`_joint_rings` with Gaussian coefficients ``a + b*I`` (SymPy's
    ``ZZ_I`` and ``QQ_I``); ``CoercionFailed`` for other coefficients."""
    decomposed, gens = _decompose_without_gens_many(exprs, expand)
    result: list[dict[Monomial, GaussianRational]] = []
    if not gens:
        return gens, [{} for _ in exprs]
    for terms in decomposed:
        rep: dict[Monomial, GaussianRational] = {}
        for m, cs in terms.items():
            try:
                c = QQ_I.from_expr(add(*cs))
            except ValueError:
                raise CoercionFailed('the domain of %s (RR, EX) is not ported yet' % (add(*cs),))
            value = QQ_I.add(rep.get(m, QQ_I.zero), c)
            if value:
                rep[m] = value
            else:
                rep.pop(m, None)
        result.append(rep)
    return gens, result


# PORTED FROM SYMPY: sympy/polys/rings.py:PolyElement.cancel (the domains ZZ_I and QQ_I)
def _cancel_gaussian(f: dict[Monomial, GaussianRational], g: dict[Monomial, GaussianRational], n: int
                     ) -> tuple[dict[Monomial, GaussianRational], dict[Monomial, GaussianRational]]:
    """``f/g`` in lowest terms over ``ZZ_I`` (the denominators of ``QQ_I``
    cleared), made canonical with respect to the quadrant of the leading
    coefficient of the denominator."""
    names = _internal_names(n, 0)
    R = SparsePolynomialRing(ZZ_I, names)
    if not f:
        return {}, {(0,) * n: QQ_I.one}

    def cleared(h: dict[Monomial, GaussianRational]) -> tuple[GaussianInteger, PolyElement[GaussianInteger]]:
        # SymPy's clear_denoms over QQ_I: the lcm of the denominators over ZZ_I
        common = ZZ_I.one
        for c in h.values():
            common = ZZ_I.lcm(common, ZZ_I.denom_of(c))
        k = QQ_I.convert(common, ZZ_I)
        return common, R.ring.from_dict({m: ZZ_I.convert(QQ_I.mul(c, k), QQ_I) for m, c in h.items()})

    cq, F = cleared(f)
    cp, G = cleared(g)
    h = R.gcd(F, G)
    P, Q = F.exquo(h), G.exquo(h)
    common = ZZ_I.gcd(cp, cq)
    cp, cq = ZZ_I.quo(cp, common), ZZ_I.quo(cq, common)
    p = {m: QQ_I.mul(QQ_I.convert(c, ZZ_I), QQ_I.convert(cp, ZZ_I)) for m, c in P.terms.items()}
    q = {m: QQ_I.mul(QQ_I.convert(c, ZZ_I), QQ_I.convert(cq, ZZ_I)) for m, c in Q.terms.items()}
    # canonical with respect to the quadrant of the leading coefficient
    lead = max(q, key=R.ring.order.key)
    u = QQ_I.canonical_unit(q[lead])
    if u != QQ_I.one:
        p = {m: QQ_I.mul(c, u) for m, c in p.items()}
        q = {m: QQ_I.mul(c, u) for m, c in q.items()}
    return p, q


def _gaussian_expr_of(f: dict[Monomial, GaussianRational], gens: tuple[Expr, ...]) -> Expr:
    parts: list[Expr] = []
    for m in sorted(f, reverse=True):
        factors: list[Expr] = [QQ_I.to_expr(f[m])]
        factors += [pow(g, Integer(k)) for g, k in zip(gens, m) if k]
        parts.append(mul(*factors))
    return add(*parts)


# PORTED FROM SYMPY: sympy/polys/domains/realfield.py:to_rational
def real_to_rational(value: Fraction, max_denom: int, limit: bool = True) -> Fraction:
    """The rational of a float (its exact value) with the denominator at most
    ``max_denom``: the closer of the two last convergents of the continued
    fraction (SymPy's ``RealField.to_rational``)."""
    p, q = value.numerator, value.denominator
    if not limit or q <= max_denom:
        return value
    p0, q0, p1, q1 = 0, 1, 1, 0
    n, d = p, q
    while True:
        a = n // d
        q2 = q0 + a*q1
        if q2 > max_denom:
            break
        p0, q0, p1, q1 = p1, q1, p0 + a*p1, q2
        n, d = d, n - a*d
    k = (max_denom - q0) // q1
    bound1 = Fraction(p0 + k*p1, q0 + k*q1)
    bound2 = Fraction(p1, q1)
    if not bound2 or not bound1:
        return value
    if abs(bound2 - value) <= abs(bound1 - value):
        return bound2
    return bound1


def _joint_rings_real(exprs: Sequence[Expr], expand: bool = True
                      ) -> tuple[tuple[Expr, ...], list[dict[Monomial, Fraction]], int]:
    """:func:`_joint_rings` over SymPy's ``RR`` (some coefficients are
    floats): the coefficients summed, at the largest precision of the
    floats (their exact binary values); with that precision."""
    from sympy_extras.core.numbers import Float, _round_to_prec
    decomposed, gens = _decompose_without_gens_many(exprs, expand)
    prec = 0
    sums: list[dict[Monomial, Union[Float, Rational]]] = []
    for terms in decomposed:
        summed: dict[Monomial, Union[Float, Rational]] = {}
        for m, cs in terms.items():
            c = add(*cs)
            if not isinstance(c, (Float, Rational)):
                raise CoercionFailed('the domain of %s (CC, EX) is not ported yet' % (c,))
            if isinstance(c, Float):
                prec = max(prec, c._prec)
            summed[m] = c
        sums.append(summed)
    if prec == 0:
        raise CoercionFailed('no float coefficient')
    result: list[dict[Monomial, Fraction]] = []
    for summed in sums:
        rep: dict[Monomial, Fraction] = {}
        for m, c in summed.items():
            # RR.from_sympy: the value at the precision (exact dyadic)
            exact = c._value if isinstance(c, Float) else c.as_fraction()
            value = _round_to_prec(exact, prec)
            if value:
                rep[m] = value
        result.append(rep)
    return gens, result, prec


# PORTED FROM SYMPY: sympy/polys/rings.py:PolyElement.cancel and cofactors (over RR)
def _cancel_real(f: dict[Monomial, Fraction], g: dict[Monomial, Fraction], n: int, prec: int
                 ) -> tuple[dict[Monomial, Fraction], dict[Monomial, Fraction]]:
    """``f/g`` over ``RR`` (the values are the exact binary values of the
    floats): a term divides out its monomial gcd with the floats kept
    (``RR.gcd`` is ``1``); otherwise the cofactors of the monic gcd over
    ``QQ`` (the floats made rational by ``RealField.to_rational``) are
    rounded back; the leading coefficient of the denominator positive."""
    from sympy_extras.core.numbers import _round_to_prec
    Z = IntegerPolynomialRing(_internal_names(n, 0))
    if not f:
        return {}, {(0,) * n: Fraction(1)}
    P: dict[Monomial, Fraction]
    Q: dict[Monomial, Fraction]
    if len(f) == 1 or len(g) == 1:
        # PORTED FROM SYMPY: PolyElement._gcd_monom (the ground gcd of RR is 1)
        term, other = (f, g) if len(f) == 1 else (g, f)
        (mt, ct), = term.items()
        common = mt
        for m in other:
            common = tuple(min(a, b) for a, b in zip(common, m))
        reduced_term = {tuple(a - b for a, b in zip(mt, common)): ct}
        reduced_other = {tuple(a - b for a, b in zip(m, common)): c for m, c in other.items()}
        P, Q = (reduced_term, reduced_other) if len(f) == 1 else (reduced_other, reduced_term)
    else:
        max_denom = max(2**prec // 200, 99)
        fq = {m: real_to_rational(c, max_denom) for m, c in f.items()}
        gq = {m: real_to_rational(c, max_denom) for m, c in g.items()}

        def denominators(h: dict[Monomial, Fraction]) -> int:
            d = 1
            for c in h.values():
                d = d * c.denominator // integer_gcd(d, c.denominator)
            return d

        cf, cg = denominators(fq), denominators(gq)
        F = Z.ring.from_dict({m: int(c * cf) for m, c in fq.items() if c})
        G = Z.ring.from_dict({m: int(c * cg) for m, c in gq.items() if c})
        h = Z.gcd(F, G)
        lc = Fraction(h.LC)
        # the cofactors over QQ rounded to RR
        P = {m: _round_to_prec(Fraction(c) * lc / cf, prec) for m, c in F.exquo(h).terms.items()}
        Q = {m: _round_to_prec(Fraction(c) * lc / cg, prec) for m, c in G.exquo(h).terms.items()}
    lead = max(Q, key=Z.ring.order.key)
    if Q[lead] < 0:
        P = {m: -c for m, c in P.items()}
        Q = {m: -c for m, c in Q.items()}
    return P, Q


def _real_expr_of(f: dict[Monomial, Fraction], gens: tuple[Expr, ...], prec: int) -> Expr:
    """The polynomial with float coefficients of the precision (SymPy's
    ``RR.to_sympy``)."""
    from sympy_extras.core.numbers import Float
    parts: list[Expr] = []
    for m in sorted(f, reverse=True):
        factors: list[Expr] = [Float(number_from_fraction(f[m]), precision=prec)]
        factors += [pow(g, Integer(k)) for g, k in zip(gens, m) if k]
        parts.append(mul(*factors))
    return add(*parts) if parts else Float(Integer(0), precision=prec)


#: a coefficient of ``CC``: the exact binary values of the real and imaginary parts
ComplexPair = tuple[Fraction, Fraction]


def _float_or_rational(e: Expr) -> Optional[tuple[Fraction, int]]:
    """The exact value of a float or a rational and the precision of the
    float (``0`` for a rational); ``None`` for any other number."""
    from sympy_extras.core.numbers import Float
    if isinstance(e, Float):
        return e._value, e._prec
    if isinstance(e, Rational):
        return e.as_fraction(), 0
    return None


def _joint_rings_complex(exprs: Sequence[Expr]) -> tuple[tuple[Expr, ...], list[dict[Monomial, ComplexPair]], int]:
    """:func:`_joint_rings` over SymPy's ``CC`` (coefficients ``a + b*I``
    with float or rational parts, some float): the parts at the largest
    precision of the floats (their exact binary values); with that
    precision. ``CoercionFailed`` for other coefficients (``EX``)."""
    from sympy_extras.core.numbers import _round_to_prec
    from .domains.gaussiandomains import _gaussian_parts
    decomposed, gens = _decompose_without_gens_many(exprs)
    prec = 0
    sums: list[dict[Monomial, ComplexPair]] = []
    for terms in decomposed:
        summed: dict[Monomial, ComplexPair] = {}
        for m, cs in terms.items():
            c = add(*cs)
            try:
                re, im = _gaussian_parts(c)
            except ValueError:
                raise CoercionFailed('the domain of %s (EX) is not ported yet' % (c,)) from None
            vre, vim = _float_or_rational(re), _float_or_rational(im)
            if vre is None or vim is None:
                raise CoercionFailed('the domain of %s (EX) is not ported yet' % (c,))
            prec = max(prec, vre[1], vim[1])
            summed[m] = (vre[0], vim[0])
        sums.append(summed)
    if prec == 0:
        raise CoercionFailed('no float coefficient')
    result: list[dict[Monomial, ComplexPair]] = []
    for summed in sums:
        rep: dict[Monomial, ComplexPair] = {}
        for m, (a, b) in summed.items():
            # CC.from_sympy: the parts at the precision of the domain
            value = (_round_to_prec(a, prec), _round_to_prec(b, prec))
            if value[0] or value[1]:
                rep[m] = value
        result.append(rep)
    return gens, result, prec


# PORTED FROM SYMPY: sympy/polys/rings.py:PolyElement.cancel and cofactors (over CC)
def _cancel_complex(f: dict[Monomial, ComplexPair], g: dict[Monomial, ComplexPair], n: int, prec: int
                    ) -> tuple[dict[Monomial, ComplexPair], dict[Monomial, ComplexPair]]:
    """``f/g`` over ``CC`` (SymPy's ``PolyElement.cancel``): a term divides
    out its monomial gcd with the floats kept (``CC.gcd`` is ``1``);
    otherwise the gcd is computed over the exact domain ``QQ_I``
    (``dmp_inner_gcd`` of an inexact domain: each part rounded to a float
    of ``RealField()`` and made rational by ``RealField.to_rational``), and
    the cofactors of the monic gcd are rounded back to the precision. The
    canonical unit of ``CC`` is ``1`` (no element is negative): no sign
    is changed."""
    from sympy_extras.core.numbers import _round_to_prec
    if not f:
        return {}, {(0,) * n: (Fraction(1), Fraction(0))}
    if len(f) == 1 or len(g) == 1:
        # PORTED FROM SYMPY: PolyElement._gcd_monom (the ground gcd of CC is 1)
        term, other = (f, g) if len(f) == 1 else (g, f)
        (mt, ct), = term.items()
        common = mt
        for m in other:
            common = tuple(min(a, b) for a, b in zip(common, m))
        reduced_term = {tuple(a - b for a, b in zip(mt, common)): ct}
        reduced_other = {tuple(a - b for a, b in zip(m, common)): c for m, c in other.items()}
        return (reduced_term, reduced_other) if len(f) == 1 else (reduced_other, reduced_term)
    max_denom = max(2**53 // 200, 99)

    def exact(c: ComplexPair) -> GaussianRational:
        # QQ_I.from_ComplexField: QQ.convert of each part, through RealField()
        return GaussianRational(real_to_rational(_round_to_prec(c[0], 53), max_denom),
                                real_to_rational(_round_to_prec(c[1], 53), max_denom))

    R = SparsePolynomialRing(ZZ_I, _internal_names(n, 0))

    def cleared(h: dict[Monomial, ComplexPair]) -> tuple[GaussianRational, PolyElement[GaussianInteger]]:
        values = {m: exact(c) for m, c in h.items()}
        common = ZZ_I.one
        for c in values.values():
            common = ZZ_I.lcm(common, ZZ_I.denom_of(c))
        k = QQ_I.convert(common, ZZ_I)
        terms = {m: ZZ_I.convert(QQ_I.mul(c, k), QQ_I) for m, c in values.items()}
        return k, R.ring.from_dict({m: c for m, c in terms.items() if c})

    cf, F = cleared(f)
    cg, G = cleared(g)
    h = R.gcd(F, G)
    lc = QQ_I.convert(h.LC, ZZ_I)

    def cofactor(H: PolyElement[GaussianInteger], c: GaussianRational) -> dict[Monomial, ComplexPair]:
        found: dict[Monomial, ComplexPair] = {}
        for m, v in H.exquo(h).terms.items():
            value = QQ_I.exquo(QQ_I.mul(QQ_I.convert(v, ZZ_I), lc), c)
            found[m] = (_round_to_prec(value.x, prec), _round_to_prec(value.y, prec))
        return found

    return cofactor(F, cf), cofactor(G, cg)


def _complex_expr_of(f: dict[Monomial, ComplexPair], gens: tuple[Expr, ...], prec: int) -> Expr:
    """The polynomial with complex float coefficients of the precision
    (SymPy's ``CC.to_sympy``: ``Float(re) + I*Float(im)``)."""
    from sympy_extras.core.numbers import Float
    parts: list[Expr] = []
    for m in sorted(f, reverse=True):
        re, im = f[m]
        value = add(Float(number_from_fraction(re), precision=prec),
                    mul(I, Float(number_from_fraction(im), precision=prec)))
        factors: list[Expr] = [value]
        factors += [pow(g, Integer(k)) for g, k in zip(gens, m) if k]
        parts.append(mul(*factors))
    return add(*parts) if parts else Float(Integer(0), precision=prec)


def _joint_rings_ex(exprs: Sequence[Expr]) -> tuple[tuple[Expr, ...], list[dict[Monomial, Expr]]]:
    """:func:`_joint_rings` over SymPy's ``EX``: the coefficients are the
    numbers which no other domain takes (``zoo``, ``oo``, ``nan`` among
    rationals, floats and ``I``), kept as expressions."""
    from .domains.expressiondomain import EX
    decomposed, gens = _decompose_without_gens_many(exprs)
    result: list[dict[Monomial, Expr]] = []
    for terms in decomposed:
        rep: dict[Monomial, Expr] = {}
        for m, cs in terms.items():
            c = add(*cs)
            if not EX.is_zero(c):
                rep[m] = c
        result.append(rep)
    return gens, result


# PORTED FROM SYMPY: sympy/polys/rings.py:PolyElement.cancel, cofactors, _gcd_monom (over EX)
def _cancel_ex(f: dict[Monomial, Expr], g: dict[Monomial, Expr], n: int
               ) -> tuple[dict[Monomial, Expr], dict[Monomial, Expr]]:
    """``f/g`` over ``EX`` (SymPy's ``PolyElement.cancel``): a term divides
    out its monomial gcd (``EX.gcd`` is ``1``); otherwise the cofactors of
    the monic gcd, by dense division in one generator (``dmp_inner_gcd``
    over a field), and in several by the gcd of the sparse ring when every
    coefficient is finite (with ``zoo``, ``oo`` or ``nan`` a division need
    not end: no common factor is taken out, where SymPy's result is
    meaningless anyway); the denominator's leading coefficient without a
    minus sign it could extract (the canonical unit of ``EX``)."""
    from .domains.expressiondomain import EX
    if not f:
        return {}, {(0,) * n: Integer(1)}
    P: dict[Monomial, Expr]
    Q: dict[Monomial, Expr]
    if len(f) == 1 or len(g) == 1:
        term, other = (f, g) if len(f) == 1 else (g, f)
        (mt, ct), = term.items()
        common = mt
        for m in other:
            common = tuple(min(a, b) for a, b in zip(common, m))
        reduced_term = {tuple(a - b for a, b in zip(mt, common)): ct}
        reduced_other = {tuple(a - b for a, b in zip(m, common)): c for m, c in other.items()}
        P, Q = (reduced_term, reduced_other) if len(f) == 1 else (reduced_other, reduced_term)
    elif n == 1:
        df = densebasic.dup_from_dict({m[0]: c for m, c in f.items()}, EX)
        dg = densebasic.dup_from_dict({m[0]: c for m, c in g.items()}, EX)
        # dup_ff_prs_gcd: the last subresultant made monic
        h = densetools.dup_monic(euclidtools.dup_subresultants(df, dg, EX)[-1], EX)

        def sparse(d: list[Expr]) -> dict[Monomial, Expr]:
            k = len(d) - 1
            return {(k - i,): c for i, c in enumerate(d) if not EX.is_zero(c)}
        P, Q = sparse(densearith.dup_quo(df, h, EX)), sparse(densearith.dup_quo(dg, h, EX))
    elif all(c.is_finite is True for c in list(f.values()) + list(g.values())):
        R = SparsePolynomialRing(EX, _internal_names(n, 0))
        F, G = R.ring.from_dict(f), R.ring.from_dict(g)
        H = R.gcd(F, G)
        P, Q = dict(F.exquo(H).terms), dict(G.exquo(H).terms)
    else:
        P, Q = dict(f), dict(g)
    lead = max(Q)
    if EX.is_negative(Q[lead]):
        P = {m: EX.neg(c) for m, c in P.items()}
        Q = {m: EX.neg(c) for m, c in Q.items()}
    return P, Q


def _ex_expr_of(f: dict[Monomial, Expr], gens: tuple[Expr, ...]) -> Expr:
    parts: list[Expr] = []
    for m in sorted(f, reverse=True):
        factors: list[Expr] = [f[m]]
        factors += [pow(g, Integer(k)) for g, k in zip(gens, m) if k]
        parts.append(mul(*factors))
    return add(*parts)


# PORTED FROM SYMPY: sympy/polys/factortools.py:dmp_factor_list (an inexact domain)
def _real_factor_list(base: Expr) -> tuple[Expr, list[tuple[Expr, int]]]:
    """The factorisation over ``RR``: the floats made rational
    (``RealField.to_rational``), the polynomial factored over ``QQ``, each
    factor divided by its largest coefficient in absolute value (moved
    into the coefficient), the factors and the coefficient rounded back
    to floats; the powers of the generators dividing every term are the
    factors ``1.0*x``."""
    from sympy_extras.core.numbers import Float, _round_to_prec
    gens, (rep,), prec = _joint_rings_real([base])
    n = len(gens)
    # dmp_terms_gcd
    J = [min(m[i] for m in rep) for i in range(n)] if rep else [0] * n
    shifted = {tuple(a - j for a, j in zip(m, J)): c for m, c in rep.items()}
    max_denom = max(2**prec // 200, 99)
    exact = add(*[mul(number_from_fraction(real_to_rational(c, max_denom)),
                      *[pow(g, Integer(k)) for g, k in zip(gens, m) if k]) for m, c in shifted.items()])
    coeff = Fraction(1)
    factors: list[tuple[dict[Monomial, Fraction], int]] = []
    if exact.has(*gens):
        c, poly_factors = Poly(exact, *gens).factor_list()
        if not isinstance(c, Rational):
            raise CoercionFailed('the coefficient %s is not rational' % (c,))
        coeff = c.as_fraction()
        for g, k in poly_factors:
            terms: dict[Monomial, Fraction] = {}
            for m, value in g.terms():
                if not isinstance(value, Rational):
                    raise CoercionFailed('the coefficient %s is not rational' % (value,))
                terms[m] = value.as_fraction()
            # dmp_max_norm: the factor divided by it, moved into the coefficient
            max_norm = max(abs(v) for v in terms.values())
            factors.append(({m: _round_to_prec(v / max_norm, prec) for m, v in terms.items()}, k))
            coeff *= max_norm**k
    else:
        coeff = exact.as_fraction() if isinstance(exact, Rational) else Fraction(1)
    for i in range(n - 1, -1, -1):
        if J[i]:
            factors.insert(0, ({tuple(1 if t == i else 0 for t in range(n)): Fraction(1)}, J[i]))

    def expr_of(terms: dict[Monomial, Fraction]) -> Expr:
        return add(*[mul(Float(number_from_fraction(c), precision=prec),
                         *[pow(g, Integer(k)) for g, k in zip(gens, m) if k]) for m, c in terms.items()])

    return Float(number_from_fraction(_round_to_prec(coeff, prec)), precision=prec), \
        [(expr_of(terms), k) for terms, k in factors]


# PORTED FROM SYMPY: sympy/polys/factortools.py:dup_factor_list, dup_zz_i_factor, dup_qq_i_factor
def _gaussian_factor_list(base: Expr) -> tuple[Expr, list[tuple[Expr, int]]]:
    """The factorisation of a polynomial with Gaussian coefficients over
    ``ZZ_I`` (or ``QQ_I``): over ``QQ<I>`` by Trager's algorithm, the
    contents of the factors made Gaussian integers as SymPy does (several
    generators: :mod:`~sympy_extras.polys.gaussianfactor`);
    ``CoercionFailed`` for other coefficients."""
    from fractions import Fraction as _Fraction
    from .domains.algebraicfield import AlgebraicField
    from .factortools import dup_ext_factor
    gens, (rep,) = _joint_rings_gaussian([base])
    if not gens:
        raise CoercionFailed('no generator')
    integral = all(c.x.denominator == 1 and c.y.denominator == 1 for c in rep.values())
    if len(gens) > 1:
        from .gaussianfactor import gaussian_factor_list
        ring = PolyRing(QQ_I, _internal_names(len(gens), 0))
        coefficient, multivariate = gaussian_factor_list(ring.from_dict(rep), integral)
        return QQ_I.to_expr(coefficient), [(_gaussian_expr_of(dict(g.terms), gens), k) for g, k in multivariate]
    degree = max(m[0] for m in rep)
    dense: list[GaussianRational] = [rep.get((degree - i,), QQ_I.zero) for i in range(degree + 1)]
    # dup_terms_gcd
    j = 0
    while dense and not dense[-1]:
        dense.pop()
        j += 1
    # dup_primitive (the content over ZZ_I, 1 over the field QQ_I)
    cont = QQ_I.one
    if integral:
        content = ZZ_I.zero
        for c in dense:
            content = ZZ_I.gcd(content, ZZ_I.convert(c, QQ_I))
            if content == ZZ_I.one:
                break
        cont = QQ_I.convert(content, ZZ_I)
        dense = [QQ_I.exquo(c, cont) for c in dense]
    # dup_qq_i_factor: the factorisation over QQ<I>
    K1 = AlgebraicField([_Fraction(1), _Fraction(0), _Fraction(1)], I)
    lc, ext_factors = dup_ext_factor([K1.from_expr(QQ_I.to_expr(c)) for c in dense], K1)
    coeff = QQ_I.from_expr(K1.to_expr(lc))
    found: list[tuple[list[GaussianRational], int]] = [
        ([QQ_I.from_expr(K1.to_expr(c)) for c in fac], k) for fac, k in ext_factors]
    if integral:
        # dup_zz_i_factor: the denominators and the contents of the factors
        # over ZZ_I moved into the coefficient
        new_found: list[tuple[list[GaussianRational], int]] = []
        for fac, k in found:
            fac_denom = ZZ_I.one
            for c in fac:
                fac_denom = ZZ_I.lcm(fac_denom, ZZ_I.denom_of(c))
            d = QQ_I.convert(fac_denom, ZZ_I)
            numerators = [ZZ_I.convert(QQ_I.mul(c, d), QQ_I) for c in fac]
            content = ZZ_I.zero
            for nc in numerators:
                content = ZZ_I.gcd(content, nc)
                if content == ZZ_I.one:
                    break
            primitive = [QQ_I.convert(ZZ_I.exquo(nc, content), ZZ_I) for nc in numerators]
            coeff = QQ_I.exquo(QQ_I.mul(coeff, QQ_I.pow(QQ_I.convert(content, ZZ_I), k)), QQ_I.pow(d, k))
            new_found.append((primitive, k))
        found = new_found
    if j:
        found.insert(0, ([QQ_I.one, QQ_I.zero], j))
    # _sort_factors (multiple): by length, multiplicity, coefficients (SymPy
    # compares Gaussian numbers by their imaginary parts first)
    found.sort(key=lambda item: (len(item[0]), item[1], [(c.y, c.x) for c in item[0]]))
    x = gens[0]

    def expr_of(fac: list[GaussianRational]) -> Expr:
        n = len(fac) - 1
        return add(*[mul(QQ_I.to_expr(c), pow(x, Integer(n - i))) for i, c in enumerate(fac) if c])

    return QQ_I.to_expr(QQ_I.mul(coeff, cont)), [(expr_of(fac), k) for fac, k in found]


# PORTED FROM SYMPY: sympy/polys/rings.py:PolyElement.cancel (the domains ZZ and QQ)
def _cancel_reps(f: dict[Monomial, Fraction], g: dict[Monomial, Fraction], n: int
                 ) -> tuple[PolyElement[int], PolyElement[int], SparsePolynomialRing[int]]:
    """``f/g`` in lowest terms over ``ZZ``: ``(p, q)`` with ``f/g = p/q``,
    the integer denominators cleared and their gcd removed, the leading
    coefficient of ``q`` positive."""
    Z = IntegerPolynomialRing(_internal_names(n, 0))
    if not f:
        return Z.zero, Z.one, Z
    cq = 1
    for c in f.values():
        cq = cq * c.denominator // integer_gcd(cq, c.denominator)
    cp = 1
    for c in g.values():
        cp = cp * c.denominator // integer_gcd(cp, c.denominator)
    F = Z.ring.from_dict({m: int(c * cq) for m, c in f.items()})
    G = Z.ring.from_dict({m: int(c * cp) for m, c in g.items()})
    h = Z.gcd(F, G)
    p, q = F.exquo(h), G.exquo(h)
    common = integer_gcd(cp, cq)
    p, q = p.mul_ground(cp // common), q.mul_ground(cq // common)
    if q.LC < 0:
        p, q = -p, -q
    return p, q, Z


def _expr_of(f: PolyElement[int], gens: tuple[Expr, ...]) -> Expr:
    parts: list[Expr] = []
    for m in sorted(f.terms, reverse=True):
        factors: list[Expr] = [Integer(f.terms[m])]
        factors += [pow(g, Integer(k)) for g, k in zip(gens, m) if k]
        parts.append(mul(*factors))
    return add(*parts)


# PORTED FROM SYMPY: sympy/polys/polytools.py:invert (univariate over QQ, two integers)
def invert(f: ExprLike, g: ExprLike) -> Expr:
    """The inverse of ``f`` modulo ``g``: for two integers the modular
    inverse, for univariate polynomials the polynomial ``s`` of degree
    below ``g``'s with ``s*f = 1 (mod g)`` over ``QQ`` (``NotInvertible``
    when they are not coprime); ``ValueError`` for several generators, as
    in SymPy. Numbers other than rationals are inverted in their domain
    (``ZZ_I``, ``QQ_I``, ``RR``) as SymPy's ``Domain.invert`` does.

    >>> from sympy_extras.core import Symbol
    >>> x = Symbol('x')
    >>> invert(x**2 - 1, 2*x - 1), invert(3, 7)
    (-4/3, 5)
    """
    from .polyerrors import NotInvertible
    a, b = to_expr(f), to_expr(g)
    if isinstance(a, Integer) and isinstance(b, Integer):
        try:
            return Integer(builtins_pow(a.p, -1, b.p))
        except ValueError:
            raise NotInvertible('zero divisor') from None
    gens, (pf, pg) = _joint_rings([a, b])
    if len(gens) > 1:
        # SymPy's DMP.invert: an inverse modulo a polynomial in several variables is not defined
        raise ValueError('univariate polynomial expected')
    if not gens:
        if not (isinstance(a, Rational) and isinstance(b, Rational)):
            return _invert_numbers(a, b)
        fa, fb = a.as_fraction(), b.as_fraction()
        if fa.denominator == 1 and fb.denominator == 1:
            try:
                return Integer(builtins_pow(fa.numerator, -1, fb.numerator))
            except ValueError:
                raise NotInvertible('zero divisor') from None
        # SymPy's QQ.invert: gcdex(a, b) over QQ gives the gcd
        # gcd(numerators)/lcm(denominators), never 1 when a denominator
        # is not 1 (a prime of that denominator divides the gcd of the
        # numerators, but not the numerator it belongs to)
        raise NotInvertible('zero divisor')
    def dense(terms: dict[Monomial, Fraction]) -> list[Fraction]:
        n = max((m[0] for m in terms), default=0)
        return [terms.get((k,), Fraction(0)) for k in range(n, -1, -1)]
    try:
        h = euclidtools.dup_invert(dense(pf), dense(pg), QQ)
    except (ValueError, ZeroDivisionError):
        raise NotInvertible('zero divisor') from None
    n = len(h) - 1
    return add(*[mul(number_from_fraction(c), pow(gens[0], Integer(n - i))) for i, c in enumerate(h) if c])


# PORTED FROM SYMPY: sympy/polys/polytools.py:invert (construct_domain and Domain.invert of two numbers)
def _invert_numbers(a: Expr, b: Expr) -> Expr:
    """SymPy's ``invert`` of two numbers which are not both rational, in
    the domain ``construct_domain`` gives them: over ``ZZ_I`` the extended
    Euclidean algorithm (``s % b`` when the gcd is ``1``); over ``QQ_I`` no
    inverse (``Field.gcdex``: the gcd ``gcd(numerators)/lcm(denominators)``
    is never ``1`` for an element which is not a Gaussian integer); over
    ``RR`` ``(1/a) % b`` (the gcd of ``RR`` is ``1``); over ``CC`` the
    ``TypeError`` of ``mpc % mpc``. An infinity or ``nan`` is a generator
    for SymPy (the inverse modulo a constant is ``0``)."""
    from sympy_extras.core.numbers import Float, _round_to_prec
    from sympy_extras.core.symbol import Dummy
    from .domains.gaussiandomains import _gaussian_parts
    from .polyerrors import NotInvertible
    infinite = [n for n in (a, b) if n.is_finite is not True]
    if infinite:
        forward: dict[Basic, Basic] = {}
        back: dict[Basic, Basic] = {}
        for n in infinite:
            d = Dummy('g')
            forward[n] = d
            back[d] = n
        found = invert(_expr_of_basic(a._xreplace_evaluated(forward)), _expr_of_basic(b._xreplace_evaluated(forward)))
        return _expr_of_basic(found._xreplace_evaluated(back))
    try:
        ga, gb = QQ_I.from_expr(a), QQ_I.from_expr(b)
    except ValueError:
        pass
    else:
        if all(v.denominator == 1 for v in (ga.x, ga.y, gb.x, gb.y)):
            za, zb = ZZ_I.convert(ga, QQ_I), ZZ_I.convert(gb, QQ_I)
            inverse, _, h = ZZ_I.gcdex(za, zb)
            if h != ZZ_I.one:
                raise NotInvertible('zero divisor')
            return ZZ_I.to_expr(ZZ_I.rem(inverse, zb))
        raise NotInvertible('zero divisor')
    values: list[tuple[Fraction, int]] = []
    for n in (a, b):
        v = _float_or_rational(n)
        if v is None:
            try:
                re, im = _gaussian_parts(n)
            except ValueError:
                raise NotImplementedError('the domain of %s is not supported' % (n,)) from None
            if _float_or_rational(re) is None or _float_or_rational(im) is None:
                raise NotImplementedError('the domain of %s is not supported' % (n,))
            raise TypeError("unsupported operand type(s) for %: 'mpc' and 'mpc'")
        values.append(v)
    prec = max(p for _, p in values)
    fa, fb = _round_to_prec(values[0][0], prec), _round_to_prec(values[1][0], prec)
    if not fb:
        raise ZeroDivisionError('integer modulo by zero')
    with working_precision(prec):
        ma = mpmath.mpf(fa.numerator)/fa.denominator
        mb = mpmath.mpf(fb.numerator)/fb.denominator
        result = mpmath.mpf(0) % mb if not fa else (1/ma) % mb
        exact = _mpf_fraction(result)
    return Float(number_from_fraction(exact), precision=prec)


def _mpf_fraction(value: mpmath.mpf) -> Fraction:
    """The exact value of a binary float."""
    man, exp = value.man, value.exp
    m = int(man)
    e = int(exp)
    return Fraction(m * 2**e) if e >= 0 else Fraction(m, 2**-e)


# PORTED FROM SYMPY: sympy/polys/polytools.py:cancel (a pair)
def cancel_fraction(p: ExprLike, q: ExprLike) -> tuple[Expr, Expr]:
    """``p/q`` in lowest terms as a pair ``(P, Q)`` of expanded
    polynomials in the generators of ``p`` and ``q``, the leading
    coefficient of ``Q`` positive (SymPy's ``cancel((p, q))`` with the
    constant folded into ``P``)."""
    gens, (f, g) = _joint_rings([_expanded(to_expr(p)), _expanded(to_expr(q))])
    if not gens:
        return _expanded(mul(to_expr(p), pow(to_expr(q), Integer(-1)))), Integer(1)
    if not g:
        raise ZeroDivisionError('cancel of %s/0' % (p,))
    P, Q, _ = _cancel_reps(f, g, len(gens))
    return _expr_of(P, gens), _expr_of(Q, gens)


# PORTED FROM SYMPY: sympy/polys/polytools.py:cancel
@evaluating
def cancel(f: ExprLike, *gens: Expr, extension: Extension = None, gaussian: bool = False) -> Expr:
    """A rational function in lowest terms, ``P/Q`` with ``P`` and ``Q``
    expanded polynomials without common factors, the leading coefficient
    of ``Q`` positive; the generators are every non-numeric factor of the
    numerator and the denominator (``sin(x)``, ``sqrt(2)``), or ``gens``
    with the other factors in the coefficients (``cancel((x*y + x)/(y + 1),
    x)`` is ``x``; the coefficients stay polynomials of their own:
    ``x*(y + 1)``). Expressions with a ``Piecewise`` are cancelled argument
    by argument.

    >>> from sympy_extras.core import Symbol
    >>> x, y = Symbol('x'), Symbol('y')
    >>> cancel((x**2 - 1)/(x - 1))
    x + 1
    >>> cancel((2*x**2 - 2)/(1 - x**2*y) + 1/x)
    (-2*x**3 + x**2*y + 2*x - 1)/(x**3*y - x)
    >>> cancel((-x*y - y)/(x*y + x), x), cancel(x/y + 1, x)
    ((-x*y - y)/(x*(y + 1)), (x + y)/y)

    Gaussian coefficients are cancelled over ``ZZ_I``, floats over ``RR``
    and ``CC``, other numbers (``zoo``) over ``EX``. With ``extension``
    (``True`` or algebraic numbers; ``gaussian`` for ``I``) the
    fraction is cancelled over the number field generated by them and the
    algebraic numbers of the coefficients, the denominator monic:

    >>> from sympy_extras.core import sqrt
    >>> cancel((x**2 - 2)/(x - sqrt(2))), cancel((x**2 - 2)/(x - sqrt(2)), extension=True)
    ((x**2 - 2)/(x - sqrt(2)), x + sqrt(2))
    """
    from sympy_extras.simplify.signsimp import signsimp
    e = signsimp(to_expr(f))
    if isinstance(e, Number) or e.is_commutative is False:
        return e
    atoms = _extension_option(extension, gaussian)
    if atoms is not None:
        from .numberfieldpolys import ext_cancel
        from .rationaltools import together
        numer, denom = together(e).as_numer_denom()
        try:
            return ext_cancel(_expanded(numer), _expanded(denom), _ext_gens([numer, denom], gens), atoms)
        except (CoercionFailed, PolynomialError):
            pass
    from sympy_extras.functions.elementary.piecewise import Piecewise
    if e.has(Piecewise):
        rebuilt = e._evaluated(tuple(cancel(a, *gens) if isinstance(a, Expr) else a for a in e.args))
        if not isinstance(rebuilt, Expr):
            raise TypeError('an expression is expected')
        return rebuilt
    from sympy_extras.core.exprtools import factor_terms
    factored = factor_terms(e, radical=True)
    p, q = factored.as_numer_denom()
    if gens:
        try:
            return _cancel_with_gens(_expanded(p), _expanded(q), e, factored, gens)
        except PolynomialError:
            if not _power_generators(gens):
                raise
            # x**3 + x is no polynomial in the generator x**2: in lowest terms in x
    return _cancel_expanded(_expanded(p), _expanded(q), e, factored)


# PORTED FROM SYMPY: sympy/polys/polytools.py:cancel (sring with gens over ZZ[params], QQ[params])
def _cancel_with_gens(p: Expr, q: Expr, e: Expr, factored: Expr, gens: tuple[Expr, ...]) -> Expr:
    """``cancel(f, *gens)``: the polynomials in ``gens`` over the polynomial
    ring of the other generators (the gcd over ``ZZ[params][gens]`` is the
    one over ``ZZ[gens, params]``, the leading coefficient of the
    denominator made positive in the order of ``gens`` first), each
    coefficient printed as a polynomial of its own."""
    try:
        joint, (fp, fq) = _joint_rings([p, q])
    except CoercionFailed:
        # coefficients in a domain other than ZZ[...] and QQ[...] (ZZ_I[y],
        # RR[y], EX): the polynomials in gens over EX
        return _cancel_gens_ex(p, q, gens)
    joint_symbols: set[Symbol] = set()
    for j in joint:
        joint_symbols |= j.free_symbols
    if any(g not in joint and g.free_symbols & joint_symbols for g in gens):
        # a generator which is not one of the factors (x**2 for x): the
        # other factors are coefficients, over EX
        return _cancel_gens_ex(p, q, gens)
    if not joint:
        return _expanded(factored)
    P, Q, Z = _cancel_reps(fp, fq, len(joint))
    gen_index = [joint.index(g) if g in joint else -1 for g in gens]
    param_index = [i for i, g in enumerate(joint) if g not in gens]

    def split(m: Monomial) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return (tuple(m[i] if i >= 0 else 0 for i in gen_index), tuple(m[i] for i in param_index))

    # the canonical unit of ZZ[params]: the sign of the leading coefficient
    # in the order of gens first
    lead = max(Q.terms, key=split)
    if Q.terms[lead] < 0:
        P, Q = -P, -Q

    def expr_of(f: PolyElement[int]) -> Expr:
        grouped: dict[tuple[int, ...], list[Expr]] = {}
        for m, c in f.terms.items():
            gm, pm = split(m)
            grouped.setdefault(gm, []).append(
                mul(Integer(c), *[pow(joint[i], Integer(k)) for i, k in zip(param_index, pm) if k]))
        parts: list[Expr] = []
        for gm, cs in grouped.items():
            parts.append(mul(add(*cs), *[pow(g, Integer(k)) for g, k in zip(gens, gm) if k]))
        return add(*parts)

    return mul(expr_of(P), pow(expr_of(Q), Integer(-1)))


def _cancel_gens_ex(p: Expr, q: Expr, gens: tuple[Expr, ...]) -> Expr:
    """``cancel(p/q, *gens)`` with the coefficients (everything which is
    not a power of a generator) taken as elements of ``EX``, where SymPy
    takes the polynomial ring of the composite domain: the same rational
    function, the coefficients as ``EX`` normalises them."""
    from .domains.expressiondomain import EX

    def ex_rep(h: Expr) -> dict[Monomial, Expr]:
        rep: dict[Monomial, Expr] = {}
        for m, cs in _decompose_with_gens(h, gens).items():
            c = EX.normal(add(*cs))
            if not EX.is_zero(c):
                rep[m] = c
        return rep
    fp, fq = ex_rep(p), ex_rep(q)
    if not fq:
        raise ZeroDivisionError('cancel of %s/0' % (p,))
    try:
        P, Q = _cancel_ex(fp, fq, len(gens))
    except PolynomialDivisionFailed:
        return mul(p, pow(q, Integer(-1)))
    return mul(_ex_expr_of(P, gens), pow(_ex_expr_of(Q, gens), Integer(-1)))


def _cancel_expanded(p: Expr, q: Expr, e: Expr, factored: Expr) -> Expr:
    """The cancellation of ``p/q``, numerator and denominator expanded (the
    preprocessing of ``cancel`` done once, as SymPy does)."""
    try:
        gens, (fp, fq) = _joint_rings([p, q])
    except CoercionFailed:
        try:
            ggens, (gp, gq) = _joint_rings_gaussian([p, q])
        except CoercionFailed:
            try:
                rgens, (rp, rq), prec = _joint_rings_real([p, q])
            except CoercionFailed:
                return _cancel_complex_or_ex(p, q, factored)
            if not rgens:
                return _expanded(factored)
            RP, RQ = _cancel_real(rp, rq, len(rgens), prec)
            return mul(_real_expr_of(RP, rgens, prec), pow(_real_expr_of(RQ, rgens, prec), Integer(-1)))
        if not ggens:
            return _expanded(factored)
        GP, GQ = _cancel_gaussian(gp, gq, len(ggens))
        return mul(_gaussian_expr_of(GP, ggens), pow(_gaussian_expr_of(GQ, ggens), Integer(-1)))
    if not gens:
        return _expanded(factored)
    P, Q, _ = _cancel_reps(fp, fq, len(gens))
    return mul(_expr_of(P, gens), pow(_expr_of(Q, gens), Integer(-1)))


def _cancel_complex_or_ex(p: Expr, q: Expr, factored: Expr) -> Expr:
    """The cancellation over ``CC`` (complex floats), else over ``EX``."""
    try:
        cgens, (cp, cq), prec = _joint_rings_complex([p, q])
    except CoercionFailed:
        egens, (ep, eq) = _joint_rings_ex([p, q])
        if not egens:
            return _expanded(factored)
        try:
            EP, EQ = _cancel_ex(ep, eq, len(egens))
        except PolynomialDivisionFailed:
            # a zero EX does not detect (oo - oo): nothing is cancelled
            # (SymPy's cancel raises, unless its factor_terms took the
            # infinity out first)
            return mul(p, pow(q, Integer(-1)))
        return mul(_ex_expr_of(EP, egens), pow(_ex_expr_of(EQ, egens), Integer(-1)))
    if not cgens:
        return _expanded(factored)
    CP, CQ = _cancel_complex(cp, cq, len(cgens), prec)
    return mul(_complex_expr_of(CP, cgens, prec), pow(_complex_expr_of(CQ, cgens, prec), Integer(-1)))


def _expr_of_basic(b: Basic) -> Expr:
    if not isinstance(b, Expr):
        raise TypeError('an expression is expected')
    return b


# ---------------------------------------------------------------------
# factorisation of expressions

FactorBase = Union[Poly, Expr]
SymbolicFactors = list[tuple[FactorBase, Expr]]


# PORTED FROM SYMPY: sympy/core/evalf.py:pure_complex
def _pure_complex(v: Expr) -> bool:
    """Whether ``v`` is ``a + b*I`` with numbers ``a``, ``b`` (``b != 0``)."""
    _, t = v.as_coeff_Add()
    if isinstance(t, Number) and t == 0:
        return False
    _, i = t.as_coeff_Mul()
    return i == I


def _base_expr(f: FactorBase) -> Expr:
    return f.as_expr() if isinstance(f, Poly) else f


Method = Literal['factor', 'sqf']


# PORTED FROM SYMPY: sympy/polys/polytools.py:_symbolic_factor_list
def _symbolic_factor_list(expr: Expr, gens: Sequence[ExprLike], method: Method = 'factor'
                          ) -> tuple[Expr, SymbolicFactors]:
    coefficient: Expr = Integer(1)
    factors: SymbolicFactors = []
    for arg in (expr.args if isinstance(expr, Mul) else (expr,)):
        if not isinstance(arg, Expr):
            raise TypeError('an expression is expected')
        if isinstance(arg, Number) or _pure_complex(arg):
            coefficient = mul(coefficient, arg)
            continue
        if isinstance(arg, Pow):
            base, exponent = arg.base, arg.exp
            if isinstance(base, Number) and isinstance(exponent, Number):
                coefficient = mul(coefficient, arg)
                continue
            if isinstance(base, Number):
                factors.append((base, exponent))
                continue
        else:
            base, exponent = arg, Integer(1)
        found: SymbolicFactors
        try:
            p = Poly(base, *gens)
            if p.is_ex and method == 'factor':
                # no factorisation over EX: the polynomial as it is expanded
                # (or its factors over ZZ[zoo] with infinities) below
                raise CoercionFailed('no factorisation over EX')
        except GeneratorsNeeded:
            factors.append((_expanded(base), exponent))
            continue
        except CoercionFailed:
            # Gaussian coefficients: SymPy's factorisation over ZZ_I and
            # QQ_I through QQ<I>; with generators, over ZZ_I[params] (the
            # irreducible factors in every symbol are the same)
            if method != 'factor':
                raise
            try:
                c, gaussian = _gaussian_factor_list(base)
            except CoercionFailed:
                try:
                    # float coefficients: SymPy's factorisation over RR
                    c, gaussian = _real_factor_list(base)
                except CoercionFailed:
                    c, gaussian = _infinite_factor_list(base, gens)
            found = [(g, Integer(k)) for g, k in gaussian]
        else:
            c, poly_factors = p.factor_list() if method == 'factor' else p.sqf_list()
            found = [(g, Integer(k)) for g, k in poly_factors]
        if not (isinstance(c, Integer) and c.p == 1):
            if isinstance(exponent, Integer):
                coefficient = mul(coefficient, pow(c, exponent))
            elif c.is_positive is True:
                factors.append((c, exponent))
            else:
                found.append((c, Integer(1)))
        if isinstance(exponent, Integer) and exponent.p == 1:
            factors.extend(found)
        elif exponent.is_integer is True:
            factors.extend([(g, mul(k, exponent)) for g, k in found])
        else:
            other: SymbolicFactors = []
            for g, k in found:
                if _base_expr(g).is_positive is True:
                    factors.append((g, mul(k, exponent)))
                else:
                    other.append((g, k))
            factors.append((_factors_product(other), exponent))
    if method == 'sqf':
        unit, factors = _sqf_merged(factors)
        coefficient = mul(coefficient, unit)
    collected: dict[FactorBase, Expr] = {}
    for g, k in factors:
        collected[g] = add(collected[g], k) if g in collected else k
    return coefficient, list(collected.items())


def _product_of(bases: Sequence[FactorBase]) -> FactorBase:
    """SymPy's ``reduce(mul, bases)``: a polynomial when they all are."""
    result = bases[0]
    for b in bases[1:]:
        if isinstance(result, Poly) and isinstance(b, Poly):
            result = result * b
        else:
            result = mul(_base_expr(result), _base_expr(b))
    return result


def _coprime_pieces(pieces: list[tuple[Poly, int]], p: Poly, j: int) -> tuple[Expr, list[tuple[Poly, int]]]:
    """The square-free ``p`` with the multiplicity ``j`` added to the
    pairwise coprime square-free ``pieces``: a common factor ``d = gcd(h,
    p)`` becomes a piece of multiplicity ``m + j``, ``h/d`` and what is left
    of ``p`` keep theirs; with the constant (a unit left over by the
    divisions, raised to its multiplicity) by which the product of the
    pieces must be multiplied."""
    unit: Expr = Integer(1)
    result: list[tuple[Poly, int]] = []
    for h, m in pieces:
        if p.is_ground:
            result.append((h, m))
            continue
        d = h.gcd(p)
        if d.is_ground:
            result.append((h, m))
            continue
        rest = h.exquo(d)
        p = p.exquo(d)
        if rest.is_ground:
            unit = mul(unit, pow(rest.as_expr(), Integer(m)))
        else:
            result.append((rest, m))
        result.append((d, m + j))
    if p.is_ground:
        unit = mul(unit, pow(p.as_expr(), Integer(j)))
    else:
        result.append((p, j))
    return unit, result


def _sqf_merged(factors: SymbolicFactors) -> tuple[Expr, SymbolicFactors]:
    """SymPy's last step of ``sqf_list`` of a product: the square-free
    factors of its arguments merged by multiplicity, with the constant by
    which the result must be multiplied. The polynomials of positive
    integer multiplicities are first split into pairwise coprime pieces
    (a factor shared by two arguments takes the sum of their
    multiplicities: ``(x**2 - 1)*(x - 1)`` is ``(x + 1)*(x - 1)**2``,
    sympy/sympy#32061 FZ5, SymPy merged it into the factor ``x**3 - x**2
    - x + 1`` of multiplicity 1); bases with another multiplicity are merged
    only when it is an integer, as ``a**k*b**k = (a*b)**k`` holds only then
    (``sqrt(x - 1)*sqrt(x - 2)`` keeps its two factors, FZ2: SymPy's
    ``sqrt((x - 2)*(x - 1))`` has the other sign at ``x = 0``)."""
    unit: Expr = Integer(1)
    pieces: list[tuple[Poly, int]] = []
    merged: SymbolicFactors = []
    for g, k in factors:
        if isinstance(g, Poly) and isinstance(k, Integer) and k.p > 0:
            extra, pieces = _coprime_pieces(pieces, g, k.p)
            unit = mul(unit, extra)
        else:
            merged.append((g, k))
    merged.extend((g, Integer(k)) for g, k in pieces)
    result: SymbolicFactors = []
    for k in sorted(dict.fromkeys(k for _, k in merged), key=_exponent_key):
        bases = [g for g, m in merged if m == k]
        if k.is_integer is True:
            result.append((_product_of(bases), k))
        else:
            result.extend((g, k) for g in bases)
    return unit, result


# PORTED FROM SYMPY: sympy/polys/polytools.py:_factors_product
def _factors_product(factors: SymbolicFactors) -> Expr:
    return mul(*[pow(_base_expr(g), k) for g, k in factors])


RepKey = Union[Fraction, str, tuple[int, list[tuple[Monomial, Fraction]]], tuple['RepKey', ...]]


def _rep_key(p: Poly) -> RepKey:
    """``poly.rep.to_list()`` as SymPy compares it: nested over the
    generators, the coefficients numbers or, over a polynomial domain,
    ``PolyElement.sort_key``."""
    n = len(p.gens)
    if p.is_ex:
        # over EX the coefficients by their printed forms (the factors of
        # one domain are compared with each other only)
        return tuple(str(c) for c in p.coeffs()) + tuple(str(m) for m in p.monoms())
    return _rep_level(dict(p._rep.terms), 0, n, bool(p._domain.params))


def _rep_level(terms: dict[Monomial, Fraction], i: int, n: int, params: bool) -> RepKey:
    if i == n:
        if params:
            ordered = sorted(((m[n:], c) for m, c in terms.items()), reverse=True)
            return (len(ordered), ordered)
        return sum(terms.values(), Fraction(0))
    if not terms:
        return ()
    by_degree: dict[int, dict[Monomial, Fraction]] = {}
    for m, c in terms.items():
        by_degree.setdefault(m[i], {})[m] = c
    top = max(by_degree)
    if i == n - 1 and not params:
        return tuple(sum(by_degree.get(d, {}).values(), Fraction(0)) for d in range(top, -1, -1))
    return tuple(_rep_level(by_degree.get(d, {}), i + 1, n, params) for d in range(top, -1, -1))


ExponentKey = tuple[int, Fraction, str]


def _exponent_key(k: Expr) -> ExponentKey:
    if isinstance(k, Rational):
        return (0, k.as_fraction(), '')
    return (1, Fraction(0), str(k))


def _rep_length(p: Poly) -> int:
    return max(p.degree(), 0) + 1 if not p.is_zero else 0


# PORTED FROM SYMPY: sympy/polys/polytools.py:_sorted_factors
def _sorted_factors(factors: list[tuple[Poly, Expr]], method: Method = 'factor') -> list[tuple[Poly, Expr]]:
    if method == 'sqf':
        return sorted(factors, key=lambda item: (_exponent_key(item[1]), _rep_length(item[0]), len(item[0].gens),
                                                 item[0].domain, _rep_key(item[0])))
    return sorted(factors, key=lambda item: (_rep_length(item[0]), len(item[0].gens), _exponent_key(item[1]),
                                             item[0].domain, _rep_key(item[0])))


def _factor_lists(f: ExprLike, gens: Sequence[ExprLike], method: Method = 'factor'
                  ) -> tuple[Expr, list[tuple[Poly, Expr]], list[tuple[Poly, Expr]]]:
    from .rationaltools import together
    numer, denom = together(to_expr(f)).as_numer_denom()
    cp, fp = _symbolic_factor_list(numer, gens, method)
    cq, fq = _symbolic_factor_list(denom, gens, method)
    polys_p = [(g if isinstance(g, Poly) else Poly(g, *gens), k) for g, k in fp]
    polys_q = [(g if isinstance(g, Poly) else Poly(g, *gens), k) for g, k in fq]
    return mul(cp, pow(cq, Integer(-1))), _sorted_factors(polys_p, method), _sorted_factors(polys_q, method)


# PORTED FROM SYMPY: sympy/polys/polytools.py:factor_list, _generic_factor_list
@evaluating
def factor_list(f: PolyLike, *gens: ExprLike, extension: Extension = None, gaussian: bool = False
                ) -> tuple[Expr, list[tuple[Expr, Expr]]]:
    """The constant and the irreducible factors with their multiplicities
    of a polynomial expression, sorted as SymPy sorts them; a ``Poly`` is
    factored over its domain. With ``extension`` (``True`` or algebraic
    numbers; ``gaussian`` for ``I``) the factors are the monic irreducible
    factors over the number field which they and the algebraic numbers of
    the coefficients generate.

    >>> from sympy_extras.core import Symbol, sqrt
    >>> x, y = Symbol('x'), Symbol('y')
    >>> factor_list(2*x**3*y - 2*x*y**3)
    (2, [(x, 1), (y, 1), (x - y, 1), (x + y, 1)])
    >>> factor_list(2*x**2 - 4, extension=sqrt(2))
    (2, [(x - sqrt(2), 1), (x + sqrt(2), 1)])
    """
    atoms = _extension_option(extension, gaussian)
    if atoms is not None:
        from .numberfieldpolys import ext_factor_list_expr
        try:
            c, ext_factors = ext_factor_list_expr(_expanded(_as_plain(f)), [to_expr(g) for g in gens], atoms)
            return c, [(g, Integer(k)) for g, k in ext_factors]
        except CoercionFailed:
            pass
    if isinstance(f, Poly):
        c, factors = f.factor_list()
        return c, [(g.as_expr(), Integer(k)) for g, k in factors]
    coefficient, fp, fq = _factor_lists(f, gens)
    if fq:
        raise PolynomialError('a polynomial expected, got %s' % (f,))
    return coefficient, [(g.as_expr(), k) for g, k in fp]


def factor_list_fraction(f: ExprLike, *gens: ExprLike) -> tuple[Expr, list[tuple[Expr, Expr]], list[tuple[Expr, Expr]]]:
    """SymPy's ``factor_list(f, frac=True)``: the constant and the factors
    of the numerator and of the denominator."""
    coefficient, fp, fq = _factor_lists(f, gens)
    return coefficient, [(g.as_expr(), k) for g, k in fp], [(g.as_expr(), k) for g, k in fq]


# PORTED FROM SYMPY: sympy/polys/polytools.py:factor, _generic_factor, _symbolic_factor
@evaluating
def factor(f: ExprLike, *gens: ExprLike, deep: bool = False, fraction: bool = True, extension: Extension = None,
           gaussian: bool = False) -> Expr:
    """The expression as a product of irreducible factors over ``ZZ``/``QQ``
    (rational expressions over a common denominator first, see
    :func:`~sympy_extras.polys.rationaltools.together`); with ``deep`` the
    subexpressions too. With ``extension`` (``True`` or algebraic numbers;
    ``gaussian`` for ``I``) over the number field generated by them and the
    algebraic numbers of the coefficients.

    >>> from sympy_extras.core import Symbol, I, sqrt
    >>> x, y = Symbol('x'), Symbol('y')
    >>> factor(x**2*y - y**3), factor((x**2 - 1)/(x**2 + 2*x + 1)), factor(x**2 + 1)
    (y*(x - y)*(x + y), (x - 1)/(x + 1), x**2 + 1)
    >>> factor(x**2 + 1, extension=I), factor(x**2 - 2*y**2, extension=sqrt(2))
    ((x - I)*(x + I), (x - sqrt(2)*y)*(x + sqrt(2)*y))
    """
    e = to_expr(f)
    atoms = _extension_option(extension, gaussian)
    if atoms is not None and not deep and e.is_commutative is not False:
        from .numberfieldpolys import ext_factor_expr
        from .rationaltools import together
        try:
            return ext_factor_expr(together(e), [to_expr(g) for g in gens], atoms)
        except (CoercionFailed, PolynomialError):
            pass
    if deep:
        from sympy_extras.core.traversal import bottom_up

        def attempt(b: Basic) -> Basic:
            if not isinstance(b, Expr):
                return b
            factored = factor(b, *gens)
            return factored if isinstance(factored, (Mul, Pow)) else b
        result = bottom_up(e, attempt)
        partials: dict[Basic, Basic] = {}
        for node in result.atoms(Mul, Add):
            if isinstance(node, Expr):
                factored = factor(node, *gens)
                if isinstance(factored, (Mul, Pow)) and factored != node:
                    partials[node] = factored
        replaced = result._xreplace_evaluated(partials) if partials else result
        if not isinstance(replaced, Expr):
            raise TypeError('an expression is expected')
        return replaced
    if e.is_commutative is False:
        from sympy_extras.core.exprtools import factor_nc
        return factor_nc(e)
    return _symbolic_factor(e, gens, fraction)


def _infinite_factor_list(base: Expr, gens: Sequence[ExprLike]) -> tuple[Expr, list[tuple[Expr, int]]]:
    """The factors of a polynomial over ``CC`` or ``EX``: with ``zoo``,
    ``oo`` or ``nan`` among the coefficients (``zoo - 1`` already ``zoo``)
    those are generators of the coefficient domain for SymPy (``ZZ[zoo]``),
    factored as symbols and put back; otherwise SymPy's ``dmp_factor_list``
    raises ``DomainError`` and ``Poly.factor_list`` keeps the polynomial as
    it is."""
    from sympy_extras.core.symbol import Dummy
    expanded = _expanded(base)
    infinities = [a for a in expanded.atoms(Number) if isinstance(a, Number) and a.is_finite is not True]
    if not infinities:
        return Integer(1), [(expanded, 1)]
    forward: dict[Basic, Basic] = {}
    back: dict[Basic, Basic] = {}
    for a in infinities:
        d = Dummy('g')
        forward[a] = d
        back[d] = a
    replaced = _expr_of_basic(expanded._xreplace_evaluated(forward))
    try:
        c, factors = _symbolic_factor_list(replaced, gens)
    except CoercionFailed:
        return Integer(1), [(expanded, 1)]
    found: list[tuple[Expr, int]] = []
    for g, k in factors:
        if not isinstance(k, Integer):
            return Integer(1), [(expanded, 1)]
        found.append((_expr_of_basic(_base_expr(g)._xreplace_evaluated(back)), k.p))
    return _expr_of_basic(c._xreplace_evaluated(back)), found


def _symbolic_factor(e: Expr, gens: Sequence[ExprLike], fraction: bool, method: Method = 'factor') -> Expr:
    from sympy_extras.core.mul import _keep_coeff
    from .rationaltools import together
    coefficient, factors = _symbolic_factor_list(together(e, fraction=fraction), gens, method)
    return _keep_coeff(coefficient, _factors_product(factors))


# PORTED FROM SYMPY: sympy/polys/polytools.py:sqf_list
@evaluating
def sqf_list(f: PolyLike, *gens: ExprLike) -> tuple[Expr, list[tuple[Expr, Expr]]]:
    """The constant and the square-free factors with their
    multiplicities, sorted by multiplicity (SymPy's ``sqf_list``).

    The factors of the arguments of a product are merged by multiplicity
    as SymPy does, but a factor shared by two arguments first becomes a
    factor of its own with the sum of their multiplicities, so that the
    result is a square-free decomposition (``(x**2 - 1)*(x - 1)`` gives
    ``(x + 1)*(x - 1)**2``, as the expanded polynomial); bases with the
    same multiplicity are merged only when it is an integer
    (``sqrt(x - 1)*sqrt(x - 2)`` keeps two factors: ``sqrt((x - 1)*(x -
    2))`` has the other sign at ``x = 0``). See docs/conventions.md.

    >>> from sympy_extras.core import Symbol
    >>> x, y = Symbol('x'), Symbol('y')
    >>> sqf_list(2*x**5 + 16*x**4 + 50*x**3 + 76*x**2 + 56*x + 16)
    (2, [(x + 1, 2), (x + 2, 3)])
    """
    if isinstance(f, Poly):
        c, factors = f.sqf_list()
        return c, [(g.as_expr(), Integer(k)) for g, k in factors]
    coefficient, fp, fq = _factor_lists(f, gens, 'sqf')
    if fq:
        raise PolynomialError('a polynomial expected, got %s' % (f,))
    return coefficient, [(g.as_expr(), k) for g, k in fp]


def sqf_list_fraction(f: ExprLike, *gens: ExprLike) -> tuple[Expr, list[tuple[Expr, Expr]], list[tuple[Expr, Expr]]]:
    """SymPy's ``sqf_list(f, frac=True)``."""
    coefficient, fp, fq = _factor_lists(f, gens, 'sqf')
    return coefficient, [(g.as_expr(), k) for g, k in fp], [(g.as_expr(), k) for g, k in fq]


# PORTED FROM SYMPY: sympy/polys/polytools.py:sqf
@evaluating
def sqf(f: ExprLike, *gens: ExprLike, fraction: bool = True) -> Expr:
    """The square-free factorisation of an expression (SymPy's ``sqf``).

    >>> from sympy_extras.core import Symbol
    >>> x = Symbol('x')
    >>> sqf(2*x**5 + 16*x**4 + 50*x**3 + 76*x**2 + 56*x + 16)
    2*(x + 1)**2*(x + 2)**3
    """
    return _symbolic_factor(to_expr(f), gens, fraction, 'sqf')
