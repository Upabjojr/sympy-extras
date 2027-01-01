"""``roots``: the roots of a univariate polynomial in radicals, with
their multiplicities.

Ported from SymPy's ``sympy.polys.polyroots``: the power of the variable
and the content come out, a common scale of the coefficients (``x**2 -
a**2`` is ``a**2 (y**2 - 1)``) and an integer basis are removed
(``preprocess_roots``); then the polynomial is factored (over ``ZZ`` in
all its symbols) and each factor solved by the formulas: linear,
quadratic, binomial (``a x**n + b``, the ``n``-th roots by
``exp(2 k pi I/n)`` expanded), cyclotomic, or after a functional
decomposition ``f = g(h)``. Over a polynomial domain (``x**2 - a``) the
roots are factored.

>>> from sympy_extras.core import Symbol
>>> x, a = Symbol('x'), Symbol('a')
>>> roots(x**2 - 3*x + 2, x), roots(x**2 - a**2, x), roots(x**3 - 1, x)
({2: 1, 1: 1}, {-a: 1, a: 1}, {1: 1, -1/2 - sqrt(3)*I/2: 1, -1/2 + sqrt(3)*I/2: 1})
>>> roots(x**4 - 2*x**2 + 1, x), roots(x**2 + 1, x, multiple=True)
({1: 2, -1: 2}, [I, -I])

Irreducible cubics and quartics are solved by Cardano's and Ferrari's
formulas (Euler's resolvent when it has a rational root). Gaussian
coefficients (SymPy's ``ZZ_I``) are factored over ``QQ(I)`` and the
factors of degree one to four and the binomials solved (the cubics and
quartics by the formulas computed in the number field); other
coefficients (SymPy's ``EX``: ``sqrt(2)``, ``pi``, with the generator
given) by the formulas of :func:`ex_roots`, the factorisation over the
number field of algebraic coefficients when they fail; when some roots
are still missing, ``CoercionFailed`` as before:

>>> from sympy_extras.core import I
>>> roots(x**2 - 2*I*x - 1, x), roots(x**3 - I, x)
({I: 2}, {-I: 1, -sqrt(3)/2 + I/2: 1, sqrt(3)/2 + I/2: 1})

With parameters, Cardano's and Ferrari's formulas are ``0/0`` on the
zeros of the coefficient of degree one of the depressed cubic or quartic
(for one branch of their square roots), where the polynomial itself is
like any other: ``roots`` keeps SymPy's generic formulas, and
:func:`roots_cases` gives the roots by cases, with the form of the
formulas on those zeros (:func:`formula_degeneracies` gives the
polynomials of the cases):

>>> [str(case.condition) for case in roots_cases(x**4 + 2*a*x - 3, x)]
['Eq(a, 0)', 'Ne(a, 0)']

Not ported yet: quintics, numerical coefficients (``nroots``), the
cubic and quartic factors over ``EX`` with coefficients which are not
algebraic numbers (SymPy's ``simplify`` and ``to_rational_coeffs``), the
``trig`` option.
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/polys/polyroots.py (roots, roots_linear, roots_quadratic,
# roots_binomial, roots_cubic, roots_quartic, _roots_quartic_euler, roots_cyclotomic,
# _inv_totient_estimate, preprocess_roots,
# _integer_basis), sympy/polys/densetools.py (dup_decompose), sympy/polys/factortools.py
# (dup_cyclotomic_p), sympy/core/mul.py (expand_2arg), sympy/core/add.py
# (_unevaluated_Add) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; Poly over ZZ, QQ, ZZ[a], QQ[a] only (the fraction field
# ZZ(a) of SymPy's to_field is implicit in the expression arithmetic).
# ---------------------------------------------------------------------
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Final, Optional, Sequence, Union

import mpmath

from sympy_extras.core.parameters import evaluating
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.exprtools import factor_terms
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import expand
from sympy_extras.core.intfunc import integer_nthroot
from sympy_extras.core.logic import Boolean
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, Integer, Number, Rational, pi
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.sorting import compare_key, ordered
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.trigonometric import Cos
from sympy_extras.ntheory.factor_ import factorint
from sympy_extras.ntheory.generate import nextprime
from sympy_extras.ntheory.primetest import isprime

from . import densebasic, factortools, sqfreetools
from .domains import QQ, ZZ
from .domains.rationalfield import RationalField
from .polyerrors import CoercionFailed, GeneratorsNeeded, PolynomialError
from .numberfieldpolys import NumberField
from .polytools import Poly, cancel, factor

__all__ = ['roots', 'roots_cases', 'RootsCase', 'generic_roots', 'formula_degeneracies', 'formula_degeneracies_in',
           'roots_linear', 'roots_quadratic', 'roots_binomial', 'roots_cyclotomic', 'preprocess_roots']

RootFilter = Callable[[Expr], bool]


def _divisors(n: int) -> list[int]:
    result = [1]
    for p, e in factorint(n).items():
        result = [d * p**k for d in result for k in range(e + 1)]
    return sorted(result)


def _numerical(f: Poly) -> bool:
    """SymPy's ``dom.is_Numerical``: ``ZZ`` or ``QQ`` (a polynomial domain
    is ``Composite``, ``EX`` is not numerical)."""
    return not f._domain.params and not f.is_ex


# PORTED FROM SYMPY: sympy/core/add.py:_unevaluated_Add
def _unevaluated_add(args: Sequence[Expr]) -> Expr:
    pending = list(args)
    rest: list[Expr] = []
    number: Expr = Integer(0)
    while pending:
        a = pending.pop()
        if isinstance(a, Add):
            pending.extend(a.args)
        elif isinstance(a, Number):
            number = add(number, a)
        else:
            rest.append(a)
    rest.sort(key=compare_key)
    if not (isinstance(number, Number) and number == 0):
        rest.insert(0, number)
    return Add(*rest) if len(rest) != 1 else rest[0]


# PORTED FROM SYMPY: sympy/core/mul.py:expand_2arg
def _expand_2arg(e: Expr) -> Expr:
    """A number times a sum distributed, bottom up, the sum unevaluated."""
    if not e.args:
        return e
    rebuilt = e._evaluated(tuple(_expand_2arg(a) if isinstance(a, Expr) else a for a in e.args))
    if not isinstance(rebuilt, Expr):
        return e
    if isinstance(rebuilt, Mul):
        c, r = rebuilt.as_coeff_Mul()
        if isinstance(r, Add) and not (isinstance(c, Integer) and c.p == 1):
            return _unevaluated_add([mul(c, t) for t in r.args])
    return rebuilt


# PORTED FROM SYMPY: sympy/polys/polyroots.py:roots_linear
def roots_linear(f: Poly) -> list[Expr]:
    r = mul(Integer(-1), f.nth(0), pow(f.nth(1), Integer(-1)))
    if not _numerical(f):
        r = factor(r)
    return [r]


def _sqrt(d: Expr) -> Expr:
    """``sqrt(d)`` with the even powers of the factors taken out."""
    from sympy_extras.functions import sqrt
    taken: list[Expr] = []
    other: list[Expr] = []
    for di in (d.args if isinstance(d, Mul) else (d,)):
        if not isinstance(di, Expr):
            continue
        if isinstance(di, Pow) and isinstance(di.exp, Integer) and di.exp.p % 2 == 0:
            taken.append(pow(di.base, Integer(di.exp.p // 2)))
        else:
            other.append(di)
    if taken:
        return mul(mul(*taken), sqrt(mul(*other)))
    return sqrt(d)


# PORTED FROM SYMPY: sympy/polys/polyroots.py:roots_quadratic
def roots_quadratic(f: Poly) -> list[Expr]:
    a, b, c = f.all_coeffs()
    return _quadratic(a, b, c, _numerical(f))


def _quadratic(a: Expr, b: Expr, c: Expr, numerical: bool) -> list[Expr]:
    """:func:`roots_quadratic` of ``a x**2 + b x + c`` from its
    coefficients (``numerical``: their domain is ``ZZ`` or ``QQ``), for
    the coefficients of SymPy's domain ``EX``, which the native ``Poly``
    does not take."""

    def simplified(e: Expr) -> Expr:
        return e if numerical else factor(e)

    if isinstance(c, Integer) and c.p == 0:
        r0: Expr = Integer(0)
        r1 = mul(Integer(-1), b, pow(a, Integer(-1)))
        if not numerical:
            r1 = simplified(r1)
        elif r1.is_negative is True:
            r0, r1 = r1, r0
    elif isinstance(b, Integer) and b.p == 0:
        r = simplified(mul(Integer(-1), c, pow(a, Integer(-1))))
        R = _sqrt(r)
        r0, r1 = mul(Integer(-1), R), R
    else:
        d = add(pow(b, Integer(2)), mul(Integer(-4), a, c))
        A = mul(Integer(2), a)
        B = mul(Integer(-1), b, pow(A, Integer(-1)))
        if not numerical:
            d, B = simplified(d), simplified(B)
        D = factor_terms(mul(_sqrt(d), pow(A, Integer(-1))))
        r0, r1 = add(B, mul(Integer(-1), D)), add(B, D)
        if a.is_negative is True:
            r0, r1 = r1, r0
        elif not numerical:
            r0, r1 = _expand_2arg(r0), _expand_2arg(r1)
    return [r0, r1]


# PORTED FROM SYMPY: sympy/polys/polyroots.py:roots_binomial
def roots_binomial(f: Poly) -> list[Expr]:
    n = f.degree()
    return _binomial(n, f.nth(n), f.nth(0))


def _binomial(n: int, a: Expr, b: Expr) -> list[Expr]:
    """The roots of ``a x**n + b``."""
    from sympy_extras.functions import exp, root
    base = mul(Integer(-1), cancel(mul(b, pow(a, Integer(-1)))))
    alpha = root(base, Integer(n))
    if alpha.is_number:
        alpha = expand(alpha, complex=True)
    neg = base.is_negative is True
    even = n % 2 == 0
    ks: list[int] = []
    imax = n // 2
    if even:
        ks.append(imax)
        imax -= 1
    if not neg:
        ks.append(0)
    for i in range(imax, 0, -1):
        ks.extend([i, -i] if neg else [-i, i])
    if neg:
        ks.append(0)
    result: list[Expr] = []
    d = mul(Integer(2), I, pi, Rational(1, n) if n != 1 else Integer(1))
    for k in ks:
        zeta = expand(exp(mul(Integer(k), d)), complex=True)
        result.append(expand(mul(alpha, zeta), power_base=False))
    return result


# PORTED FROM SYMPY: sympy/polys/polyroots.py:_inv_totient_estimate
def _inv_totient_estimate(m: int) -> tuple[int, int]:
    primes = [d + 1 for d in _divisors(m) if isprime(d + 1)]
    a, b = 1, 1
    for p in primes:
        a *= p
        b *= p - 1
    L = m
    U = int(math.ceil(m * (float(a) / b)))
    P = p = 2
    found: list[int] = []
    while P <= U:
        p = nextprime(p)
        found.append(p)
        P *= p
    P //= p
    b = 1
    for p in found[:-1]:
        b *= p - 1
    U = int(math.ceil(m * (float(P) / b)))
    return L, U


# PORTED FROM SYMPY: sympy/polys/polyroots.py:roots_cyclotomic
def roots_cyclotomic(f: Poly) -> list[Expr]:
    from sympy_extras.functions import exp
    L, U = _inv_totient_estimate(f.degree())
    coefficients = [int(_rational(c)) for c in f.all_coeffs()]
    for n in range(L, U + 1):
        if factortools.dup_zz_cyclotomic_poly(n) == coefficients:
            break
    else:
        raise RuntimeError('failed to find index of a cyclotomic polynomial')
    h = n // 2
    ks = [i for i in range(1, n + 1) if math.gcd(i, n) == 1]
    ks.sort(key=lambda k: (k, -1) if k <= h else (abs(k - n), 1))
    d = mul(Integer(2), I, pi, Rational(1, n) if n != 1 else Integer(1))
    return [expand(exp(mul(Integer(k), d)), complex=True) for k in reversed(ks)]


def _rational(c: Expr) -> Fraction:
    if not isinstance(c, Rational):
        raise CoercionFailed('%s is not rational' % (c,))
    return c.as_fraction()


# PORTED FROM SYMPY: sympy/polys/factortools.py:dup_cyclotomic_p
def _is_cyclotomic(f: Poly) -> bool:
    if f._domain.params or f.is_ex or len(f.gens) != 1:
        return False
    fractions = [_rational(c) for c in f.all_coeffs()]
    if any(c.denominator != 1 for c in fractions):
        return False
    return _dup_cyclotomic_p([int(c) for c in fractions])


def _dup_cyclotomic_p(f: list[int]) -> bool:
    if f[0] != 1 or f[-1] not in (-1, 1):
        return False
    coeff, factors = factortools.dup_zz_factor(f, ZZ)
    if coeff != 1 or factors != [(f, 1)]:
        return False
    return _dup_cyclotomic_p_irreducible(f)


def _dup_cyclotomic_p_irreducible(f: list[int]) -> bool:
    from .densearith import dup_mul, dup_neg, dup_sub
    from .densetools import dup_mirror
    n = len(f) - 1
    g = [f[i] for i in range(n % 2, n + 1, 2)]
    h = [f[i] for i in range((n - 1) % 2, n, 2)] if n >= 1 else []
    g = densebasic.dup_strip(list(reversed(list(reversed(g)))), ZZ)
    g2 = dup_mul(g, g, ZZ)
    h2 = dup_mul(h, h, ZZ)
    F = dup_sub(g2, h2 + [0], ZZ)
    if F and F[0] < 0:
        F = dup_neg(F, ZZ)
    if F == f:
        return True
    m = dup_mirror(f, ZZ)
    if m and m[0] < 0:
        m = dup_neg(m, ZZ)
    if F == m and _dup_cyclotomic_p(m):
        return True
    G = sqfreetools.dup_sqf_part(F, ZZ)
    if dup_mul(G, G, ZZ) == F and _dup_cyclotomic_p(G):
        return True
    return False


# PORTED FROM SYMPY: sympy/polys/polyroots.py:_integer_basis
def _integer_basis(f: Poly) -> Optional[int]:
    terms = f.terms()
    monoms = [m[0] for m, _ in terms]
    coeffs = [abs(int(_rational(c))) for _, c in terms]
    if coeffs[0] < coeffs[-1]:
        coeffs = list(reversed(coeffs))
        n = monoms[0]
        monoms = [n - i for i in reversed(monoms)]
    else:
        return None
    monoms, coeffs = monoms[:-1], coeffs[:-1]
    if len(monoms) == 1:
        r, exact = integer_nthroot(coeffs[0], monoms[0])
        return r if exact else None
    g = 0
    for c in coeffs:
        g = math.gcd(g, c)
    for div in reversed(_divisors(g)[1:]):
        if all(c % div**m == 0 for m, c in zip(monoms, coeffs)):
            return div
    return None


# PORTED FROM SYMPY: sympy/polys/polyroots.py:preprocess_roots
def preprocess_roots(f: Poly) -> tuple[Expr, Poly]:
    """``(coeff, g)``: the roots of ``f`` are ``coeff`` times those of
    ``g`` (denominators and content removed, a common power of a parameter
    and an integer basis taken out)."""
    coeff: Expr = Integer(1)
    if f.is_ex:
        # (no content nor integer basis over EX: the polynomial itself)
        return coeff, f
    x = f.gen
    expr = _cleared_primitive(f)
    poly = Poly(expr, x)
    params = list(poly._domain.params)
    if params and all(_is_term(c) for c in poly.coeffs()):
        injected = Poly(poly.as_expr(), x, *params)
        monoms = injected.monoms()
        strips = list(zip(*monoms))
        base, others = strips[0], strips[1:]
        remaining = list(params)
        for gen, strip0 in zip(list(params), others):
            strip = list(strip0)
            reverse = False
            if strip[0] < strip[-1]:
                strip = list(reversed(strip))
                reverse = True
            ratio: Optional[int] = None
            ok = True
            for a, b in zip(base, strip):
                if not a and not b:
                    continue
                if not a or not b or b % a != 0:
                    ok = False
                    break
                current = b // a
                if ratio is None:
                    ratio = current
                elif ratio != current:
                    ok = False
                    break
            if ok and ratio is not None:
                if reverse:
                    ratio = -ratio
                evaluated = injected.eval(gen, Integer(1))
                injected = evaluated if isinstance(evaluated, Poly) else Poly(evaluated, x)
                coeff = mul(coeff, pow(gen, Integer(-ratio)))
                remaining.remove(gen)
        poly = Poly(injected.as_expr(), x)
    if not poly._domain.params and len(poly.gens) == 1 and poly._domain.integral:
        basis = _integer_basis(poly)
        if basis is not None:
            n = poly.degree()
            poly = Poly(add(*[mul(Integer(int(_rational(c)) // basis**(n - m[0])), pow(x, Integer(m[0])))
                              for m, c in poly.terms()]), x)
            coeff = mul(coeff, Integer(basis))
    return coeff, poly


def _is_term(c: Expr) -> bool:
    """SymPy's ``PolyElement.is_term``: a single term."""
    return not isinstance(c, Add)


def _cleared_primitive(f: Poly) -> Expr:
    """``f`` with the denominators cleared and the content divided out
    (scalings which keep the roots)."""
    from math import lcm
    d = 1
    for c in f._rep.terms.values():
        d = lcm(d, c.denominator)
    scaled = {m: c * d for m, c in f._rep.terms.items()}
    g = 0
    for c in scaled.values():
        g = math.gcd(g, int(c))
    g = g or 1
    rep = f._rep.ring.from_dict({m: c / g for m, c in scaled.items()})
    content_expr: Expr = Integer(1)
    if f._domain.params:
        # the content in the parameters (SymPy's primitive over ZZ[a])
        p = Poly._new(rep, f.gens, f._domain)
        content, _ = _parameter_content(p)
        content_expr = content
    expr = Poly._new(rep, f.gens, f._domain).as_expr()
    if not (isinstance(content_expr, Integer) and content_expr.p == 1):
        expr = cancel(mul(expr, pow(content_expr, Integer(-1))))
    return expr


def _parameter_content(p: Poly) -> tuple[Expr, Poly]:
    from .domains.sparsepolynomialring import IntegerPolynomialRing, IteratedPolynomialRing
    n = len(p.gens)
    names = p._rep.ring.names
    R = IteratedPolynomialRing(IntegerPolynomialRing(names[n:]), names[:n])
    element = R.ring.from_dict({m: int(c) for m, c in p._rep.terms.items()})
    content = R.ground_content(element)
    return p._coefficient_expr({m: Fraction(c) for m, c in content.terms.items()}), p


# PORTED FROM SYMPY: sympy/polys/densetools.py:dup_decompose, _dup_right_decompose, _dup_left_decompose
def _decompose(f: Poly) -> list[Poly]:
    """``[g1, ..., gn]`` with ``f = g1(g2(...gn))`` (over ``QQ``; a
    polynomial domain and ``EX`` are not decomposed)."""
    if f._domain.params or f.is_ex:
        return [f]
    x = f.gen
    dense = [_rational(c) for c in f.all_coeffs()]
    parts: list[list[Fraction]] = []
    while True:
        found = _decompose_once(dense)
        if found is None:
            break
        dense, h = found
        parts.insert(0, h)
    return [Poly(_from_dense(p, x), x) for p in [dense] + parts]


def _from_dense(f: Sequence[Fraction], x: Expr) -> Expr:
    from sympy_extras.core.numbers import number_from_fraction
    n = len(f) - 1
    return add(*[mul(number_from_fraction(c), pow(x, Integer(n - i))) for i, c in enumerate(f) if c])


def _decompose_once(f: list[Fraction]) -> Optional[tuple[list[Fraction], list[Fraction]]]:
    df = len(f) - 1
    for s in range(2, df):
        if df % s:
            continue
        h = _right_decompose(f, s)
        if h is not None:
            g = _left_decompose(f, h)
            if g is not None:
                return g, h
    return None


def _right_decompose(f: list[Fraction], s: int) -> Optional[list[Fraction]]:
    n = len(f) - 1
    lc = f[0]
    raw = {n - i: c for i, c in enumerate(f) if c}
    g: dict[int, Fraction] = {s: Fraction(1)}
    r = n // s
    for i in range(1, s):
        coeff = Fraction(0)
        for j in range(0, i):
            if n + j - i not in raw or s - j not in g:
                continue
            coeff += (i - r * j) * raw[n + j - i] * g[s - j]
        g[s - i] = coeff / (i * r * lc)
    return densebasic.dup_strip([g.get(k, Fraction(0)) for k in range(s, -1, -1)], _QQ())


def _left_decompose(f: list[Fraction], h: list[Fraction]) -> Optional[list[Fraction]]:
    from .densearith import dup_div
    K = _QQ()
    g: dict[int, Fraction] = {}
    i = 0
    while f:
        q, r = dup_div(f, h, K)
        if len(r) - 1 > 0:
            return None
        g[i] = r[0] if r else Fraction(0)
        f, i = q, i + 1
    top = max(g) if g else 0
    return densebasic.dup_strip([g.get(k, Fraction(0)) for k in range(top, -1, -1)], K)


def _QQ() -> RationalField:
    return QQ


def _roots_of_coefficients(coefficients: Sequence[Expr], cubics: bool = True) -> list[Expr]:
    """SymPy's ``roots([c_n, ..., c_0], multiple=True)``: the roots of the
    polynomial with these coefficients in a dummy variable."""
    x = Dummy('x')
    n = len(coefficients) - 1
    f = Poly(add(*[mul(c, pow(x, Integer(n - i))) for i, c in enumerate(coefficients)]), x)
    result = _roots(f, (), cubics, True, None, None, from_list=True)
    listed: list[Expr] = []
    for zero in ordered(list(result)):
        if isinstance(zero, Expr):
            listed.extend([zero] * result[zero])
    return listed


def _mexpand(e: Expr) -> Expr:
    """SymPy's ``_mexpand``: ``expand_mul(expand_multinomial(e))``."""
    from sympy_extras.core.function import expand_mul, expand_multinomial
    return expand_mul(expand_multinomial(e))


def _is_zero_number(e: Expr) -> bool:
    return isinstance(e, Integer) and e.p == 0


def _is_zero_coefficient(e: Expr) -> bool:
    """A coefficient written 0, or a number which is zero without being
    written so (``r**3 - r - 1`` for a root ``r`` of ``y**3 - y - 1``,
    decided exactly by ``EX``): not a leading coefficient for the
    formulas."""
    return _is_zero_number(e) or (not e.free_symbols and _ex_zero(e))


def _q(n: int, d: int) -> Expr:
    return Rational(n, d) if d != 1 else Integer(n)


class _FormulaRecord:
    """What the formulas of Cardano and Ferrari met during one computation
    of :func:`roots_cases`: the expressions in the parameters whose zeros
    make the generic formula fail (``met``, with ``'cubic'`` or
    ``'quartic'``), and those on whose zeros the formulas are asked for
    their degenerate form (``forced``)."""

    def __init__(self, forced: frozenset[Expr]) -> None:
        self.forced: Final[frozenset[Expr]] = forced
        self.met: list[tuple[Expr, str]] = []
        # (the generic roots given by the cubic formula for each expression met)
        self.generic: dict[Expr, list[Expr]] = {}
        # (inside the resolvent of Euler's method, whose roots are not roots of the polynomial)
        self.paused = 0


class _FormulaRecords(threading.local):
    """The records of the computations of :func:`roots_cases` under way in
    a thread, the innermost last."""

    def __init__(self) -> None:
        self.stack: list[_FormulaRecord] = []


_formula_records = _FormulaRecords()

#: the nodes of the generic formulas which vanish on their degenerate
#: values (Cardano's cube root ``C``, Ferrari's square root
#: ``sqrt(e + 2*y)``) in the roots computed so far, with the coefficient
#: whose zeros those values are and the kind of the formula; the oldest
#: are forgotten past :data:`_MAX_DEGENERATE_NODES`
_degenerate_nodes: dict[Expr, tuple[Expr, str]] = {}
_MAX_DEGENERATE_NODES = 4096


def _register_degenerate(node: Expr, delta: Expr, kind: str) -> None:
    if not delta.free_symbols or node in _degenerate_nodes:
        return
    if len(_degenerate_nodes) >= _MAX_DEGENERATE_NODES:
        del _degenerate_nodes[next(iter(_degenerate_nodes))]
    _degenerate_nodes[node] = (delta, kind)


def _degenerate(delta: Expr, kind: str) -> bool:
    """Whether a formula is asked for its form on the zeros of ``delta``
    (a coefficient in the parameters at whose zeros its generic form may
    be ``0/0``); ``delta`` is recorded otherwise. Outside
    :func:`roots_cases` the generic form is always taken."""
    if not _formula_records.stack:
        return False
    record = _formula_records.stack[-1]
    if record.paused or not delta.free_symbols:
        return False
    if delta in record.forced:
        return True
    if cancel(delta) == 0:
        # zero, but not written 0 (SymPy's formula is nan wherever the square root cancels D1: the roots
        # of (x - a - 1)**3 - 2 were nan for every real a, the coefficient of x**2 being -3*a - 3 and that of
        # x 3*a**2 + 6*a + 3, whose p = 3*a**2 + 6*a + 3 - (-3*a - 3)**2/3 is not expanded)
        return True
    if all(d != delta for d, _ in record.met):
        record.met.append((delta, kind))
    return False


# PORTED FROM SYMPY: sympy/polys/polyroots.py:roots_cubic (trig=False)
def roots_cubic(f: Poly) -> list[Expr]:
    from sympy_extras.functions import root, sqrt
    _, a, b, c = f.monic().all_coeffs()
    if _is_zero_number(c):
        x1, x2 = _roots_of_coefficients([Integer(1), a, b])
        return [x1, Integer(0), x2]
    p = add(b, mul(Integer(-1), pow(a, Integer(2)), _q(1, 3)))
    q = add(c, mul(Integer(-1), a, b, _q(1, 3)), mul(_q(2, 27), pow(a, Integer(3))))
    pon3 = mul(p, _q(1, 3))
    aon3 = mul(a, _q(1, 3))
    u1: Optional[Expr] = None
    if _is_zero_number(p):
        if _is_zero_number(q):
            return [mul(Integer(-1), aon3)] * 3
        u1 = mul(Integer(-1), root(q, Integer(3))) if q.is_positive is True else root(mul(Integer(-1), q), Integer(3))
    elif _is_zero_number(q):
        y1, y2 = _roots_of_coefficients([Integer(1), Integer(0), p])
        return [add(t, mul(Integer(-1), aon3)) for t in [y1, Integer(0), y2]]
    elif q.is_real is True and q.is_negative is True:
        inner = add(mul(Integer(-1), q, _q(1, 2)), sqrt(add(mul(pow(q, Integer(2)), _q(1, 4)), pow(pon3, Integer(3)))))
        u1 = mul(Integer(-1), root(inner, Integer(3)))
    coeff = mul(I, sqrt(Integer(3)), _q(1, 2))
    if u1 is None:
        units = [Integer(1), add(_q(-1, 2), coeff), add(_q(-1, 2), mul(Integer(-1), coeff))]
        if _degenerate(p, 'cubic'):
            # p = 0: the depressed cubic is t**3 + q, whose roots are the three cube roots of -q (Cardano's
            # form is 0/0 where its cube root C vanishes, at p = 0 for one branch of its square root: the
            # roots of x**3 + (2 - a - b)*x + 5 - 3*a + 2*b were nan at a = 4, b = -2, where they are those
            # of x**3 - 11)
            t = root(mul(Integer(-1), q), Integer(3))
            return [add(mul(uk, t), mul(Integer(-1), aon3)) for uk in units]
        bb, cc, dd = a, b, c
        D0 = add(pow(bb, Integer(2)), mul(Integer(-3), cc))
        D1 = add(mul(Integer(2), pow(bb, Integer(3))), mul(Integer(-9), bb, cc), mul(Integer(27), dd))
        C = root(mul(add(D1, sqrt(add(pow(D1, Integer(2)), mul(Integer(-4), pow(D0, Integer(3)))))), _q(1, 2)),
                 Integer(3))
        _register_degenerate(C, p, 'cubic')
        generic = [mul(Integer(-1), add(bb, mul(uk, C), mul(D0, pow(C, Integer(-1)), pow(uk, Integer(-1)))), _q(1, 3))
                   for uk in units]
        if _formula_records.stack and p.free_symbols:
            _formula_records.stack[-1].generic.setdefault(p, []).extend(generic)
        return generic
    u2 = mul(u1, add(_q(-1, 2), coeff))
    u3 = mul(u1, add(_q(-1, 2), mul(Integer(-1), coeff)))
    minus_aon3 = mul(Integer(-1), aon3)
    if _is_zero_number(p):
        return [add(u, minus_aon3) for u in (u1, u2, u3)]
    return [add(mul(Integer(-1), u), mul(pon3, pow(u, Integer(-1))), minus_aon3) for u in (u1, u2, u3)]


# PORTED FROM SYMPY: sympy/polys/polyroots.py:_roots_quartic_euler
def _roots_quartic_euler(p: Expr, q: Expr, r: Expr, a: Expr) -> Optional[list[Expr]]:
    from sympy_extras.functions import sqrt
    x = Dummy('x')
    eq = add(mul(Integer(64), pow(x, Integer(3))), mul(Integer(32), p, pow(x, Integer(2))),
             mul(add(mul(Integer(4), pow(p, Integer(2))), mul(Integer(-16), r)), x), mul(Integer(-1), pow(q, Integer(2))))
    found = _roots(Poly(eq, x), (), False, True, None, None)
    candidates = [s for s in found if s.is_rational is True and s.is_nonzero is True]
    if not candidates:
        return None
    R = max(candidates, key=lambda s: _rational(s))
    c1 = sqrt(R)
    B = mul(Integer(-1), q, c1, pow(mul(Integer(4), R), Integer(-1)))
    A = add(mul(Integer(-1), R), mul(Integer(-1), p, _q(1, 2)))
    c2 = sqrt(add(A, B))
    c3 = sqrt(add(A, mul(Integer(-1), B)))
    minus_a = mul(Integer(-1), a)
    return [add(c1, mul(Integer(-1), c2), minus_a), add(mul(Integer(-1), c1), mul(Integer(-1), c3), minus_a),
            add(mul(Integer(-1), c1), c3, minus_a), add(c1, c2, minus_a)]


# PORTED FROM SYMPY: sympy/polys/polyroots.py:roots_quartic
def roots_quartic(f: Poly) -> list[Expr]:
    from sympy_extras.core.relational import Eq
    from sympy_extras.functions import Piecewise, sqrt
    _, a, b, c, d = f.monic().all_coeffs()
    if _is_zero_number(d):
        return [Integer(0)] + _roots_of_coefficients([Integer(1), a, b, c])
    if pow(mul(c, pow(a, Integer(-1))), Integer(2)) == d if not _is_zero_number(a) else False:
        x = f.gen
        m = mul(c, pow(a, Integer(-1)))
        gq = Poly(add(pow(x, Integer(2)), mul(a, x), b, mul(Integer(-2), m)), x)
        z1, z2 = roots_quadratic(gq)
        # SymPy's Poly(x**2 - z1*x + m) is over EX when z1 is irrational, which the native Poly does
        # not take (CoercionFailed on -5*x**4 + 5*x**3 - 2*x**2 + 5*x - 5): the formula on the
        # coefficients, with EX's non-numerical simplification
        numerical = isinstance(z1, Rational) and isinstance(z2, Rational) and isinstance(m, Rational)
        return _quadratic(Integer(1), mul(Integer(-1), z1), m, numerical) + \
            _quadratic(Integer(1), mul(Integer(-1), z2), m, numerical)
    a2 = pow(a, Integer(2))
    e = add(b, mul(Integer(-3), a2, _q(1, 8)))
    ff = _mexpand(add(c, mul(a, add(mul(a2, _q(1, 8)), mul(Integer(-1), b, _q(1, 2))))))
    aon4 = mul(a, _q(1, 4))
    g = _mexpand(add(d, mul(Integer(-1), aon4, add(mul(a, add(mul(Integer(3), a2, _q(1, 64)),
                                                               mul(Integer(-1), b, _q(1, 4)))), c))))
    minus_aon4 = mul(Integer(-1), aon4)
    if ff.is_zero is True:
        y1, y2 = [sqrt(t) for t in _roots_of_coefficients([Integer(1), e, g])]
        return [add(t, minus_aon4) for t in [mul(Integer(-1), y1), mul(Integer(-1), y2), y1, y2]]
    if g.is_zero is True:
        ys = [Integer(0)] + _roots_of_coefficients([Integer(1), Integer(0), e, ff])
        return [add(t, minus_aon4) for t in ys]
    if _formula_records.stack:
        _formula_records.stack[-1].paused += 1
    try:
        solutions = _roots_quartic_euler(e, ff, g, aon4)
    finally:
        if _formula_records.stack:
            _formula_records.stack[-1].paused -= 1
    if solutions:
        return solutions
    if _degenerate(ff, 'quartic'):
        # ff = 0: the depressed quartic is biquadratic (Ferrari's form divides 0 by the square root
        # sqrt(e + 2*y), which vanishes there for one root y of the resolvent: the roots of x**4 + 2*a*x - 3
        # were nan at a = 0)
        y1, y2 = [sqrt(t) for t in _roots_of_coefficients([Integer(1), e, g])]
        return [add(t, minus_aon4) for t in [mul(Integer(-1), y1), mul(Integer(-1), y2), y1, y2]]
    p = add(mul(Integer(-1), pow(e, Integer(2)), _q(1, 12)), mul(Integer(-1), g))
    q = add(mul(Integer(-1), pow(e, Integer(3)), _q(1, 108)), mul(e, g, _q(1, 3)), mul(Integer(-1), pow(ff, Integer(2)), _q(1, 8)))
    TH = _q(1, 3)

    def answers(y: Expr) -> list[Expr]:
        w = sqrt(add(e, mul(Integer(2), y)))
        _register_degenerate(w, ff, 'quartic')
        arg1 = add(mul(Integer(3), e), mul(Integer(2), y))
        arg2 = mul(Integer(2), ff, pow(w, Integer(-1)))
        result: list[Expr] = []
        for s in (-1, 1):
            r0 = sqrt(mul(Integer(-1), add(arg1, mul(Integer(s), arg2))))
            for t in (-1, 1):
                result.append(add(mul(add(mul(Integer(s), w), mul(Integer(-t), r0)), _q(1, 2)), minus_aon4))
        return result

    p = _mexpand(p)
    y1 = add(mul(e, _q(-5, 6)), mul(Integer(-1), pow(q, TH)))
    if p.is_zero is True:
        return answers(y1)
    r_root = sqrt(add(mul(pow(q, Integer(2)), _q(1, 4)), mul(pow(p, Integer(3)), _q(1, 27))))
    r = add(mul(Integer(-1), q, _q(1, 2)), r_root)
    u = pow(r, TH)
    y2 = add(mul(e, _q(-5, 6)), u, mul(Integer(-1), p, pow(u, Integer(-1)), _q(1, 3)))
    if p.is_zero is False:
        return answers(y2)
    return [Piecewise((a1, Eq(p, Integer(0))), (b2, True)) for a1, b2 in zip(answers(y1), answers(y2))]


RootsResult = dict[Expr, int]


# PORTED FROM SYMPY: sympy/polys/polyroots.py:roots
@evaluating
def roots(f: Union[Poly, ExprLike], *gens: ExprLike, cubics: bool = True, quartics: bool = True,
          multiple: bool = False, filter: Optional[str] = None,
          predicate: Optional[RootFilter] = None) -> Union[RootsResult, list[Expr]]:
    """The roots of ``f`` with their multiplicities (a list with each root
    repeated when ``multiple``); ``filter`` is ``'Z'``, ``'Q'``, ``'R'``,
    ``'I'`` or ``'C'``.

    Coefficients over ``EX`` (``sqrt(2)``, ``CRootOf``) or over a domain
    with generators such as ``pi`` or ``exp(3)`` (``ZZ[pi]``, ``ZZ[E]``)
    are solved over the number field of the algebraic ones and by the
    formulas over ``EX`` first, whose roots are simplified, and over the
    composite domain when those do not find all of them; SymPy factors
    the roots over ``ZZ[E]`` (docs/conventions.md):

    >>> from sympy_extras.core import Symbol, pi
    >>> from sympy_extras.functions import exp
    >>> x = Symbol('x')
    >>> roots(2*x + 1 - exp(3), x)
    {-1/2 + exp(3)/2: 1}
    >>> len(roots(x**3 - pi*x + 1, x))
    3
    """
    result = _roots(f, gens, cubics, quartics, filter, predicate)
    if not multiple:
        return result
    listed: list[Expr] = []
    for zero in ordered(list(result)):
        if isinstance(zero, Expr):
            listed.extend([zero] * result[zero])
    return listed


#: the values of some parameters, ``{a: 0}``
RootsPoint = dict[Symbol, Expr]


@dataclass(frozen=True)
class RootsCase:
    """A case of :func:`roots_cases`: the roots, with their
    multiplicities, for the values of the parameters where ``condition``
    holds, and the values it fixes (``{a: 0}`` for ``Eq(a, 0)``; ``None``
    for a condition which fixes none, ``Eq(a**2 - 3*b, 0)``, and for the
    generic case)."""
    condition: Boolean
    roots: RootsResult
    point: Optional[RootsPoint]


def _recorded(f: Union[Poly, ExprLike], gens: Sequence[ExprLike], cubics: bool, quartics: bool,
              forced: frozenset[Expr]) -> tuple[RootsResult, list[tuple[Expr, str]]]:
    """The roots of ``f``, the formulas taking their degenerate form on
    the zeros of ``forced``, and the expressions which they met."""
    record = _FormulaRecord(forced)
    _formula_records.stack.append(record)
    try:
        result = _roots(f, gens, cubics, quartics, None, None)
    finally:
        _formula_records.stack.pop()
    return result, record.met


def _degeneracy_factors(delta: Expr) -> list[Expr]:
    """The irreducible factors in the parameters of the numerator of
    ``delta``."""
    numerator = cancel(delta).as_numer_denom()[0]
    found: list[Expr] = []
    for g in Mul.make_args(factor(numerator)):
        while isinstance(g, Pow) and isinstance(g.exp, Integer) and g.exp.p > 0:
            g = _as_expr(g.base)
        if g.could_extract_minus_sign():
            g = mul(Integer(-1), g)
        if g.free_symbols and g not in found:
            found.append(g)
    return found


def generic_roots(f: Union[Poly, ExprLike], *gens: ExprLike, cubics: bool = True,
                  quartics: bool = True) -> RootsResult:
    """The roots of ``f`` as :func:`roots` gives them, but for a cubic or
    a quartic factor whose coefficient of degree one, once depressed, is
    zero without being written ``0``, which takes the form of the
    formulas for a zero coefficient: SymPy's ``roots`` takes the generic
    form there, ``0/0`` for every value of the parameters (the roots of
    ``(x - a - 1)**3 - 2``). The generic case of :func:`roots_cases`.

    >>> from sympy_extras.core import Integer, expand, symbols
    >>> from sympy_extras.polys.polyroots import generic_roots, roots
    >>> x, a = symbols('x a')
    >>> f = expand((x - a - 1)**3 - 2)
    >>> [r.subs(a, Integer(2)) for r in roots(f, x)][0]
    nan
    >>> sorted(str(r.subs(a, Integer(2))) for r in generic_roots(f, x))[0]
    2**(1/3) + 3
    """
    found, _ = _recorded(f, gens, cubics, quartics, frozenset())
    return found


def formula_degeneracies(f: Union[Poly, ExprLike], *gens: ExprLike, cubics: bool = True,
                         quartics: bool = True) -> list[Expr]:
    """The polynomials in the parameters on whose zeros the formulas of
    Cardano and Ferrari which :func:`roots` uses for ``f`` take the form
    ``0/0`` (for one branch of their square roots), where ``f`` itself is
    a polynomial like any other: the coefficient ``p`` of the depressed
    cubic ``t**3 + p*t + q``, the coefficient of degree one of the
    depressed quartic. Their irreducible factors, ``[]`` when the roots
    need no such formula.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.polys.polyroots import formula_degeneracies
    >>> x, a, b = symbols('x a b')
    >>> formula_degeneracies(x**3 + (2 - a - b)*x + 5 - 3*a + 2*b, x), formula_degeneracies(x**4 + 2*a*x - 3, x)
    ([a + b - 2], [a])
    """
    _, met = _recorded(f, gens, cubics, quartics, frozenset())
    found: list[Expr] = []
    for delta, _kind in met:
        for g in _degeneracy_factors(delta):
            if g not in found:
                found.append(g)
    return found


def formula_degeneracies_in(e: Basic) -> list[tuple[Expr, str]]:
    """The polynomials in the parameters on whose zeros the roots by the
    formulas of Cardano and Ferrari which occur in ``e`` (computed by
    :func:`roots` in this session: their cube or square root which may
    vanish is recognised) may be ``0/0``, as :func:`formula_degeneracies`
    gives them, each with ``'cubic'`` or ``'quartic'``: on the zeros of a
    cubic's the formula is ``nan`` wherever it fails at a value of all the
    parameters, on those of a quartic's it may give finite wrong values
    (its ``0/0`` hidden in radicals which are not simplified). The
    callers which give the isolated values of the parameters their cases
    (:mod:`sympy_extras._special_values`) take them as candidates.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.polys.polyroots import formula_degeneracies_in, roots
    >>> x, a = symbols('x a')
    >>> formula_degeneracies_in(list(roots(x**4 + 2*a*x - 3, x))[0])
    [(a, 'quartic')]
    """
    from sympy_extras.core.basic import preorder_traversal
    found: list[tuple[Expr, str]] = []
    if not _degenerate_nodes:
        return found
    for node in preorder_traversal(e):
        if not isinstance(node, Pow):
            continue
        entry = _degenerate_nodes.get(node)
        if entry is None:
            continue
        delta, kind = entry
        for g in _degeneracy_factors(delta):
            if (g, kind) not in found:
                found.append((g, kind))
    return found


class _Locus:
    """One irreducible factor of a degenerate coefficient ``delta``: the
    condition that it vanishes, its negation, and the values of the
    parameters which the condition fixes."""

    def __init__(self, delta: Expr, kind: str, condition: Boolean, excluded: Boolean,
                 point: Optional[RootsPoint]) -> None:
        self.delta: Final = delta
        self.kind: Final = kind
        self.condition: Final = condition
        self.excluded: Final = excluded
        self.point: Final = point


def _loci(delta: Expr, kind: str) -> list[_Locus]:
    """The zeros of ``delta`` factor by factor: ``p = v`` for a factor
    linear in a parameter ``p`` with a numerical coefficient, the roots of
    a factor of degree two in its only parameter, ``Eq(g, 0)`` for another
    factor ``g``."""
    from sympy_extras.core.logic import BooleanFalse
    from sympy_extras.core.relational import eq, ne
    found: list[_Locus] = []
    for g in _degeneracy_factors(delta):
        parameters = sorted((s for s in g.free_symbols if isinstance(s, Symbol)), key=lambda s: s.name)
        points: list[RootsPoint] = []
        for p in parameters:
            try:
                P = Poly(g, p)
            except (PolynomialError, CoercionFailed):
                continue
            coefficients = P.all_coeffs()
            if P.degree() == 1 and not coefficients[0].free_symbols:
                points = [{p: cancel(mul(Integer(-1), coefficients[1], pow(coefficients[0], Integer(-1))))}]
                break
            if P.degree() == 2 and len(parameters) == 1:
                listed = _roots(P, (), True, True, None, None)
                if sum(listed.values()) == 2:
                    points = [{p: r} for r in listed]
        if not points:
            found.append(_Locus(delta, kind, eq(g, Integer(0)), ne(g, Integer(0)), None))
            continue
        for point in points:
            ((p, v),) = point.items()
            condition = eq(p, v)
            if not isinstance(condition, BooleanFalse):
                found.append(_Locus(delta, kind, condition, ne(p, v), point))
    return found


def _at_point(result: RootsResult, point: RootsPoint) -> RootsResult:
    at: RootsResult = {}
    for r, m in result.items():
        v = _as_expr(r._xreplace_evaluated(dict(point.items())))
        at[v] = at.get(v, 0) + m
    return at


def _fails_at(result: Sequence[Expr], point: RootsPoint) -> bool:
    """Whether the generic roots ``result`` of a cubic are ``nan`` or
    infinite at a rational point which fixes all their parameters;
    ``True`` when this is not sure (a point which leaves parameters, an
    irrational value: the nan of Cardano's ``0/0`` shows only where its
    square root is evaluated)."""
    from sympy_extras.core.numbers import ComplexInfinity, NaN
    if not result or not all(isinstance(v, Rational) for v in point.values()):
        return True
    at = [_as_expr(r._xreplace_evaluated(dict(point.items()))) for r in result]
    if any(r.free_symbols for r in at):
        return True
    return any(r.has(NaN, ComplexInfinity) for r in at)


#: the most combinations of degenerate loci of several factors which get a case
_MAX_COMBINED = 15


def roots_cases(f: Union[Poly, ExprLike], *gens: ExprLike, cubics: bool = True,
                quartics: bool = True) -> list[RootsCase]:
    """The roots of ``f`` (as :func:`roots`) by cases of the parameters,
    where the formulas of Cardano and Ferrari fail at values of the
    parameters at which ``f`` is a polynomial like any other
    (:func:`formula_degeneracies`): on the zeros of the coefficient ``p``
    of the depressed cubic ``t**3 + p*t + q`` Cardano's cube root may
    vanish (``0/0``), and the roots are the cube roots of ``-q``; on those
    of the coefficient of degree one of the depressed quartic, Ferrari's
    square root may vanish, and the quartic is biquadratic. Each case
    (:class:`RootsCase`) holds on the whole of its condition, ``Eq(a,
    v)`` for a factor linear in a parameter, ``Eq(g, 0)`` for another
    factor ``g``; the cases with more equations come first, and the
    generic one, which is :func:`roots` under the inequations of all the
    others, last. A value of all the parameters at which the generic form
    is not ``0/0`` (a cubic whose cube root is not zero there) gets no
    case. One case, the generic one with the condition ``True``, when no
    formula can fail.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.polys.polyroots import roots_cases
    >>> x, a = symbols('x a')
    >>> for case in roots_cases(x**4 + 2*a*x - 3, x)[:1]:
    ...     print(case.condition, case.roots)
    Eq(a, 0) {-3**(1/4): 1, -3**(1/4)*I: 1, 3**(1/4): 1, 3**(1/4)*I: 1}
    >>> case = roots_cases(x**3 - 3*a*x + 1, x)[0]
    >>> case.condition, len(case.roots)
    (True, 3)
    """
    from sympy_extras.core.logic import and_, true
    record = _FormulaRecord(frozenset())
    _formula_records.stack.append(record)
    try:
        generic = _roots(f, gens, cubics, quartics, None, None)
    finally:
        _formula_records.stack.pop()
    if not record.met:
        return [RootsCase(true, generic, None)]
    groups: list[list[_Locus]] = []
    for delta, kind in record.met:
        formula = record.generic.get(delta, [])
        kept = [locus for locus in _loci(delta, kind)
                if not (kind == 'cubic' and locus.point is not None and not _fails_at(formula, locus.point))]
        if kept:
            groups.append(kept)
    combinations: list[list[_Locus]] = [[]]
    for group in groups:
        combinations = combinations + [c + [locus] for c in combinations for locus in group]
    chosen = [c for c in combinations if c]
    if len(chosen) > _MAX_COMBINED:
        chosen = [[locus] for group in groups for locus in group]
    chosen.sort(key=lambda c: -len(c))
    cases: list[RootsCase] = []
    for combination in chosen:
        forced = frozenset(locus.delta for locus in combination)
        found, _ = _recorded(f, gens, cubics, quartics, forced)
        point = combination[0].point if len(combination) == 1 else None
        if point is not None:
            found = _at_point(found, point)
        cases.append(RootsCase(and_(*[locus.condition for locus in combination]), found, point))
    excluded = and_(*[locus.excluded for group in groups for locus in group])
    cases.append(RootsCase(excluded, generic, None))
    return cases


def _roots(f0: Union[Poly, ExprLike], gens: Sequence[ExprLike], cubics: bool, quartics: bool,
           filter: Optional[str], predicate: Optional[RootFilter], from_list: bool = False) -> RootsResult:
    try:
        f = f0 if isinstance(f0, Poly) and not gens else Poly(f0 if not isinstance(f0, Poly) else f0.as_expr(), *gens)
        if f.is_ex:
            # algebraic coefficients (sqrt(2), CRootOf): their number field
            raise CoercionFailed('the coefficients of %s are in EX' % (f,))
    except GeneratorsNeeded:
        return {}
    except CoercionFailed:
        found = _algebraic_roots(f0.as_expr() if isinstance(f0, Poly) else to_expr(f0), gens)
        if found is None:
            raise
        return _filtered(found, filter, predicate)
    if any(not isinstance(p, Symbol) for p in f._domain.params):
        # coefficients with pi, E, sin(1) (ZZ[pi], ...): the formulas over
        # EX first, as before those domains were ported (their roots are
        # simplified, not factored: -1/2 + exp(3)/2, not (-1 + E)*(1 + E +
        # exp(2))/2); the composite domain when they do not find them all
        # (a cubic)
        found_ex = _algebraic_roots(f0.as_expr() if isinstance(f0, Poly) else to_expr(f0), gens)
        if found_ex is not None:
            return _filtered(found_ex, filter, predicate)
    if not isinstance(f0, Poly) and not isinstance(f.gen, Symbol):
        raise PolynomialError('generator must be a Symbol')
    n = f.degree()
    if not from_list and f.length() == 2 and n > 2:
        rescaled = _rescaled_binomial(f, cubics, quartics, filter, predicate)
        if rescaled is not None:
            return rescaled
    if len(f.gens) > 1:
        raise PolynomialError('multivariate polynomials are not supported')
    # SymPy renames the generator to Dummy('x0') (printed _x0, sorted after
    # the parameters when the polynomial is factored in all its symbols)
    x = Dummy('x0')
    renamed: dict[Basic, Basic] = {f.gen: x}
    f = Poly(_as_expr(f.as_expr()._xreplace_evaluated(renamed)), x)
    if f.is_zero:
        # as SymPy (the crash: an IndexError in the integer basis, for 0
        # and for coefficients which cancel when they are evaluated)
        return {}
    k = min(m[0] for m in f.monoms())
    if k:
        f = Poly(cancel(mul(f.as_expr(), pow(x, Integer(-k)))), x)
    zeros: RootsResult = {Integer(0): k} if k else {}
    coeff, f = preprocess_roots(f)
    result: RootsResult = {}

    def update(r: Expr, multiplicity: int) -> None:
        if isinstance(r, Integer) and r.p == 0:
            zeros[Integer(0)] = zeros.get(Integer(0), 0) + multiplicity
        result[r] = result.get(r, 0) + multiplicity

    if not f.is_ground:
        if f.degree() == 1:
            update(roots_linear(f)[0], 1)
        elif f.length() == 2:
            for r in (roots_quadratic(f) if f.degree() == 2 else roots_binomial(f)):
                update(r, 1)
        else:
            _, factors = Poly(f.as_expr()).factor_list()
            if len(factors) == 1 and f.degree() == 2:
                for r in roots_quadratic(f):
                    update(r, 1)
            elif len(factors) == 1 and factors[0][1] == 1:
                for r in _try_decompose(f, cubics, quartics):
                    update(r, 1)
            else:
                for g, m in factors:
                    # a factor of degree five or more is decomposed, as a single
                    # one is (the bug: roots(expand((x**6 + 6*x**4 + 9*x**2 + 1)*(x**2
                    # - 2))) had only the roots of x**2 - 2)
                    gx = Poly(g.as_expr(), x)
                    decomposed = gx.degree() > 4 and gx.length() > 2 and not _is_cyclotomic(gx)
                    factor_roots = (_try_decompose(gx, cubics, quartics) if decomposed
                                    else _try_heuristics(gx, cubics, quartics))
                    for r in factor_roots:
                        update(r, m)
    proved = _counted_on_axis(result, f, filter == 'I') if filter in ('R', 'I') else set()
    if not (isinstance(coeff, Integer) and coeff.p == 1):
        proved = {mul(coeff, r) for r in proved}
        result = {mul(coeff, r): m for r, m in result.items()}
    result = _filtered(result, filter, predicate, proved)
    # the zero roots are filtered too (SymPy adds them after the filter:
    # roots(x**3 + x, filter='I') had the root 0, which is not imaginary)
    result.update(_filtered(zeros, filter, predicate))
    return result


def _is_real(r: Expr) -> bool:
    return all(a.is_real is True for a in r.as_numer_denom())


def _is_imaginary(r: Expr) -> bool:
    return r.is_imaginary is True


def _on_axis_count(dense: list[Fraction], imaginary: bool) -> int:
    """The number of roots, with multiplicities, of the polynomial with
    the rational coefficients ``dense`` (highest degree first, no root 0)
    on the real axis, or with ``imaginary`` on the imaginary axis: the
    real roots of ``gcd(A, B)`` for ``f(i y) = A(y) + i B(y)``."""
    from .euclidtools import dup_qq_gcd
    from .rootisolation import dup_isolate_real_roots
    g = dense
    if imaginary:
        n = len(dense) - 1
        real_part: list[Fraction] = []
        imaginary_part: list[Fraction] = []
        for i, c in enumerate(dense):
            k = n - i
            # the coefficient times i**k: 1, i, -1, -i
            unit = c if k % 4 in (0, 1) else -c
            real_part.append(unit if k % 2 == 0 else Fraction(0))
            imaginary_part.append(unit if k % 2 == 1 else Fraction(0))
        g = dup_qq_gcd(densebasic.dup_strip(real_part, QQ), densebasic.dup_strip(imaginary_part, QQ))
    if len(g) < 2:
        return 0
    return sum(k for _, k in dup_isolate_real_roots(g))


def _counted_on_axis(result: RootsResult, f: Poly, imaginary: bool) -> set[Expr]:
    """The roots of ``result`` which the assumptions do not know to be
    real (with ``imaginary``: imaginary), as the cubic formula in the
    casus irreducibilis gives them (radicals of complex numbers), proved
    so by counting: when ``result`` holds all the roots of ``f``, which
    has rational coefficients, and the roots known to be on the axis with
    those numerically on it are as many as the roots of ``f`` on the axis
    (Sturm), the latter are on it, the others being clearly away from it.
    Empty when this is not so (SymPy keeps only the roots known to be on
    the axis: roots(x**3 - 3*x + 1, filter='R') was empty)."""
    from sympy_extras.core.evalf import numeric_value
    known_on_axis = _is_imaginary if imaginary else _is_real
    open_roots = [r for r in result if not known_on_axis(r)]
    if not open_roots or sum(result.values()) != f.degree():
        return set()
    dense: list[Fraction] = []
    for c in f.all_coeffs():
        if not isinstance(c, Rational):
            return set()
        dense.append(c.as_fraction())
    if not dense[-1]:
        return set()
    on_axis = _on_axis_count(dense, imaginary)
    known = sum(m for r, m in result.items() if known_on_axis(r))
    small, large = mpmath.mpf(2)**-100, mpmath.mpf(2)**-40
    found: set[Expr] = set()
    count = 0
    for r in open_roots:
        value = numeric_value(r, 128)
        if value is None:
            return set()
        distance = abs(value.real if imaginary else value.imag)
        scale = max(abs(value), 1)
        if distance <= small*scale:
            found.add(r)
            count += result[r]
        elif distance < large*scale:
            return set()
    return found if known + count == on_axis else set()


def _filtered(result: RootsResult, filter: Optional[str], predicate: Optional[RootFilter],
              proved: Optional[set[Expr]] = None) -> RootsResult:
    """The roots kept by ``filter`` and ``predicate`` (``proved``: roots
    proved real, or imaginary, otherwise, kept by the filter ``'R'``, or
    ``'I'``)."""
    if filter not in (None, 'C'):
        on_axis = proved if proved is not None else set()
        handlers: dict[str, RootFilter] = {
            'Z': lambda r: isinstance(r, Integer),
            'Q': lambda r: isinstance(r, Rational),
            'R': lambda r: r in on_axis or _is_real(r),
            'I': lambda r: r in on_axis or _is_imaginary(r),
        }
        if filter not in handlers:
            raise ValueError('Invalid filter: %s' % filter)
        query = handlers[filter]
        result = {r: m for r, m in result.items() if query(r)}
    if predicate is not None:
        result = {r: m for r, m in result.items() if predicate(r)}
    return result


def _algebraic_roots(e: Expr, gens: Sequence[ExprLike]) -> Optional[RootsResult]:
    """The roots of a polynomial in one symbol whose coefficients are not
    in ``ZZ``, ``QQ`` or a polynomial ring over them, when all of them are
    found: with Gaussian coefficients (SymPy's ``ZZ_I``) from the
    factorisation over ``QQ(I)`` (:func:`_number_field_roots`), with other
    coefficients (SymPy's ``EX``) by the formulas of :func:`ex_roots`,
    each followed by the other when it fails (a parameter beside ``I``, a
    factor of degree three or four over ``EX`` which splits over the number
    field). ``None`` when there is no single symbol or some roots are
    missing (the caller keeps its ``CoercionFailed``)."""
    from .numberfieldpolys import algebraic_atoms
    from .polytools import _decompose_with_gens
    if len(gens) > 1:
        return None
    if gens:
        x = to_expr(gens[0])
    else:
        symbols = list(e.free_symbols)
        if len(symbols) != 1:
            return None
        x = symbols[0]
    if not isinstance(x, Symbol):
        return None
    try:
        terms = _decompose_with_gens(e, [x])
    except PolynomialError:
        return None
    degrees = [m[0] for m, cs in terms.items() if not _is_zero_coefficient(add(*cs))]
    if not degrees:
        return None
    n = max(degrees)
    methods = [_number_field_roots, _ex_roots_counted]
    if algebraic_atoms(e) != [I]:
        methods.reverse()
    for method in methods:
        found = method(e, x)
        if found is not None and sum(found.values()) == n:
            return found
    return None


def _ex_roots_counted(e: Expr, x: Symbol) -> Optional[RootsResult]:
    """:func:`ex_roots` with multiplicities; ``None`` without a formula."""
    try:
        listed = ex_roots(e, x)
    except (NotImplementedError, CoercionFailed, PolynomialError, ValueError):
        return None
    result: RootsResult = {}
    for r in listed:
        result[r] = result.get(r, 0) + 1
    return result


def _number_field_roots(e: Expr, x: Symbol) -> Optional[RootsResult]:
    """The roots from the factorisation over the number field of the
    algebraic coefficients
    (:func:`~sympy_extras.polys.numberfieldpolys.ext_univariate_factors`):
    the factors of degree one or two by the formulas, the binomials by
    :func:`_binomial`, none from the other factors; ``None`` when a
    coefficient is not an algebraic number."""
    from .numberfieldpolys import ext_univariate_factors
    try:
        found = ext_univariate_factors(e, x, [])
    except (CoercionFailed, PolynomialError):
        return None
    if found is None:
        return None
    F, factors = found
    result: RootsResult = {}
    half = Rational(1, 2)
    for g, k in factors:
        n = len(g) - 1
        found_roots: list[Expr] = []
        if n == 1:
            found_roots = [F.expr(F.field.neg(g[1]))] if g[1] else [Integer(0)]
        elif all(not c for c in g[1:-1]):
            found_roots = _binomial(n, Integer(1), F.expr(g[-1]))
        elif n == 2:
            K = F.field
            b, c = g[1], g[2]
            d = K.sub(K.mul(b, b), K.mul(K.from_int(4), c))
            minus_half_b = mul(Integer(-1), half, F.expr(b))
            root = mul(half, _sqrt(F.expr(d)))
            found_roots = [add(minus_half_b, mul(Integer(-1), root)), add(minus_half_b, root)]
        elif n == 3:
            found_roots = _field_cubic(F, g)
        elif n == 4:
            found_roots = _field_quartic(F, g)
        for r in found_roots:
            result[r] = result.get(r, 0) + k
    return result


def _field_cubic(F: NumberField, g: list[list[Fraction]]) -> list[Expr]:
    """The roots of the monic cubic ``g = x**3 + b x**2 + c x + d`` over
    the number field of ``F`` (an irreducible factor with ``I`` or
    radicals in its coefficients, which ``roots_cubic`` does not take:
    its ``Poly`` has no such domain) by Cardano's formula ``-(b + u C +
    D0/(u C))/3``, ``D0 = b**2 - 3 c``, ``D1 = 2 b**3 - 9 b c + 27 d``,
    ``C`` a cube root of ``(D1 + sqrt(D1**2 - 4 D0**3))/2`` and ``u`` the
    cube roots of 1. ``D0`` and ``D1`` are computed in the field, so
    that their zero tests are exact; the formula holds for every choice
    of the square root and of the cube root as long as ``C`` is not 0,
    which it is only for ``D0 = 0`` (``C`` is then a cube root of
    ``D1``)."""
    from sympy_extras.functions import root, sqrt
    K = F.field
    b, c, d = g[1], g[2], g[3]
    bb = K.mul(b, b)
    D0 = K.sub(bb, K.mul(K.from_int(3), c))
    D1 = K.add(K.sub(K.mul(K.from_int(2), K.mul(bb, b)), K.mul(K.from_int(9), K.mul(b, c))),
               K.mul(K.from_int(27), d))
    b_expr = F.expr(b)
    third = Rational(1, 3)
    if K.is_zero(D0):
        if K.is_zero(D1):
            return [mul(Integer(-1), third, b_expr)] * 3
        C = root(F.expr(D1), Integer(3))
    else:
        discriminant = K.sub(K.mul(D1, D1), K.mul(K.from_int(4), K.mul(D0, K.mul(D0, D0))))
        C = root(mul(Rational(1, 2), add(F.expr(D1), sqrt(F.expr(discriminant)))), Integer(3))
    D0_expr = F.expr(D0)
    turn = mul(Rational(1, 2), sqrt(Integer(3)), I)
    units: list[Expr] = [Integer(1), add(Rational(-1, 2), turn), add(Rational(-1, 2), mul(Integer(-1), turn))]
    found: list[Expr] = []
    for u in units:
        uC = mul(u, C)
        found.append(mul(Integer(-1), third, add(b_expr, uC, mul(D0_expr, pow(uC, Integer(-1))))))
    return found


def _field_quartic(F: NumberField, g: list[list[Fraction]]) -> list[Expr]:
    """The roots of the monic quartic ``g = x**4 + b x**3 + c x**2 + d x +
    e`` over the number field of ``F`` (see :func:`_field_cubic`) by
    Ferrari's method: with ``x = y - b/4`` it is ``y**4 + p y**2 + q y +
    r``; for ``q = 0`` a quadratic in ``y**2``, otherwise, for a root
    ``m`` of the resolvent ``m**3 + p m**2 + (p**2/4 - r) m - q**2/8``
    (not 0: their product is ``q**2/8``) and ``s = sqrt(2 m)``, the
    product of ``y**2 - s y + p/2 + m + q/(2 s)`` and ``y**2 + s y + p/2 +
    m - q/(2 s)``. Every choice of ``m`` and of the square roots gives the
    four roots; ``m`` is the first whose roots have reliable numerical
    values among the positive roots of the resolvent written with real
    radicals when the field is real (:func:`_real_resolvent_roots`), then
    its roots by :func:`roots`, the simplest first (one in the field when
    it has one), or by Cardano's formula when that fails."""
    from sympy_extras.functions import sqrt
    K = F.field
    b, c, d, e = g[1], g[2], g[3], g[4]

    def scaled(n: int, k: int, a: list[Fraction]) -> list[Fraction]:
        return K.mul(K.from_rational(Fraction(n, k)), a)

    bb = K.mul(b, b)
    p = K.sub(c, scaled(3, 8, bb))
    q = K.add(K.sub(d, scaled(1, 2, K.mul(b, c))), scaled(1, 8, K.mul(bb, b)))
    r = K.sub(K.add(K.sub(e, scaled(1, 4, K.mul(b, d))), scaled(1, 16, K.mul(bb, c))), scaled(3, 256, K.mul(bb, bb)))
    shift = mul(Rational(-1, 4), F.expr(b))
    p_expr = F.expr(p)
    if K.is_zero(q):
        inner = sqrt(F.expr(K.sub(K.mul(p, p), K.mul(K.from_int(4), r))))
        found: list[Expr] = []
        for z in (add(mul(Integer(-1), p_expr), inner), add(mul(Integer(-1), p_expr), mul(Integer(-1), inner))):
            y = sqrt(mul(Rational(1, 2), z))
            found.extend([add(y, shift), add(mul(Integer(-1), y), shift)])
        return found
    resolvent = [K.one, p, K.sub(scaled(1, 4, K.mul(p, p)), r), K.neg(scaled(1, 8, K.mul(q, q)))]
    z = Dummy('z')
    candidates: list[Expr] = []
    try:
        found_roots = _roots(add(*[mul(F.expr(k), pow(z, Integer(3 - i))) for i, k in enumerate(resolvent)]),
                             (z,), True, True, None, None)
        if sum(found_roots.values()) == 3:
            candidates = sorted(found_roots, key=lambda u: (len(str(u)), compare_key(u)))
    except (CoercionFailed, PolynomialError, NotImplementedError):
        pass
    if not candidates:
        candidates = _field_cubic(F, resolvent)
    real = _real_resolvent_roots(F, resolvent)
    if real:
        candidates = real + candidates
    q_expr = F.expr(q)
    half = Rational(1, 2)

    def ferrari(m: Expr) -> list[Expr]:
        s = sqrt(mul(Integer(2), m))
        base = add(mul(Integer(-2), m), mul(Integer(-2), p_expr))
        twisted = mul(Integer(2), q_expr, pow(s, Integer(-1)))
        plus = sqrt(add(base, mul(Integer(-1), twisted)))
        minus = sqrt(add(base, twisted))
        return [add(mul(half, add(s, plus)), shift), add(mul(half, add(s, mul(Integer(-1), plus))), shift),
                add(mul(half, add(mul(Integer(-1), s), minus)), shift),
                add(mul(half, add(mul(Integer(-1), s), mul(Integer(-1), minus))), shift)]

    # every root m gives the roots exactly; the first whose roots have a
    # reliable numerical value (a root m with a rounding error in the
    # imaginary part of a real value puts the square roots of the formula
    # on their cut when the coefficients are real: x**4 + (3 - sqrt(2))*x**3
    # + (3 - 2*sqrt(2))*x - sqrt(3) + 3)
    for m in candidates:
        found = ferrari(m)
        if _evaluable_roots(F, g, found):
            return found
    return ferrari(candidates[0])


def _real_resolvent_roots(F: NumberField, cubic: list[list[Fraction]]) -> list[Expr]:
    """The positive roots of a monic cubic over a real number field (the
    resolvent of :func:`_field_quartic`, which has one) written with real
    radicals, without the rounding errors in the imaginary part that
    Cardano's formula leaves in a real root: with ``m = t - a/3`` the
    cubic is ``t**3 + P t + Q``; for ``Q**2/4 + P**3/27 < 0`` (three real
    roots) ``t = 2 sqrt(-P/3) cos(acos(3 Q/(2 P) sqrt(-3/P))/3 - 2 pi
    k/3)``, otherwise ``t = u + v`` with the real cube roots ``u, v`` of
    ``-Q/2 +- sqrt(Q**2/4 + P**3/27)``. Nothing for a field which is not
    real."""
    from sympy_extras._numeric import reliable_complex
    from sympy_extras.functions import acos, cos, sqrt
    if any(atom.is_extended_real is not True for atom in F.atoms):
        return []
    K = F.field
    a, b, c = cubic[1], cubic[2], cubic[3]
    aa = K.mul(a, a)
    third = K.from_rational(Fraction(1, 3))
    P = K.sub(b, K.mul(third, aa))
    Q = K.add(K.sub(K.mul(K.from_rational(Fraction(2, 27)), K.mul(aa, a)), K.mul(third, K.mul(a, b))), c)
    delta = K.add(K.mul(K.from_rational(Fraction(1, 4)), K.mul(Q, Q)),
                  K.mul(K.from_rational(Fraction(1, 27)), K.mul(P, K.mul(P, P))))
    sign = reliable_complex(F.expr(delta), 30)
    if sign is None:
        return []
    P_expr, Q_expr = F.expr(P), F.expr(Q)
    ts: list[Expr] = []
    if not K.is_zero(delta) and sign.real < 0:
        # (P < 0 then)
        rho = mul(Integer(2), sqrt(mul(Rational(-1, 3), P_expr)))
        angle = acos(mul(Rational(3, 2), Q_expr, pow(P_expr, Integer(-1)), sqrt(mul(Integer(-3), pow(P_expr, Integer(-1))))))
        for k in range(3):
            ts.append(mul(rho, cos(add(mul(Rational(1, 3), angle), mul(Rational(-2*k, 3), pi)))))
    else:
        root_delta = sqrt(F.expr(delta))
        half_q = mul(Rational(-1, 2), Q_expr)
        t: Expr = Integer(0)
        for v in (add(half_q, root_delta), add(half_q, mul(Integer(-1), root_delta))):
            value = reliable_complex(v, 30)
            if value is None:
                return []
            if value.real > 0:
                t = add(t, pow(v, Rational(1, 3)))
            elif value.real < 0:
                t = add(t, mul(Integer(-1), pow(mul(Integer(-1), v), Rational(1, 3))))
        ts.append(t)
    shift = mul(Rational(-1, 3), F.expr(a))
    found: list[Expr] = []
    for t in ts:
        m = add(t, shift)
        value = reliable_complex(m, 30)
        if value is not None and value.real > 0:
            found.append(m)
    return found


def _evaluable_roots(F: NumberField, g: list[list[Fraction]], found: Sequence[Expr]) -> bool:
    """Whether the roots ``found`` of ``g`` (over the number field of
    ``F``) have reliable numerical values (30 digits) which are roots of
    ``g`` and are different from each other."""
    from sympy_extras._numeric import reliable_complex
    coefficients: list[complex] = []
    for element in g:
        number = reliable_complex(F.expr(element), 30)
        if number is None:
            return False
        coefficients.append(number)
    scale = max(1.0, max(abs(k) for k in coefficients))
    values: list[complex] = []
    for r in found:
        value = reliable_complex(r, 30)
        if value is None:
            return False
        residual = 0j
        for k in coefficients:
            residual = residual*value + k
        if abs(residual) > 1e-9*scale*max(1.0, abs(value))**(len(coefficients) - 1):
            return False
        values.append(value)
    size = max(1.0, max(abs(v) for v in values))
    return all(abs(u - v) > 1e-9*size for i, u in enumerate(values) for v in values[i + 1:])


def _rescaled_binomial(f: Poly, cubics: bool, quartics: bool, filter: Optional[str],
                       predicate: Optional[RootFilter]) -> Optional[RootsResult]:
    """SymPy's check for ``c*gen**m - foo**n``: integer powers of sums in
    the constant replaced by positive dummies."""
    con, dep = f.as_expr().as_independent(*f.gens)
    fcon = mul(Integer(-1), factor(mul(Integer(-1), con)))
    if fcon == con:
        return None
    bases: list[tuple[Expr, Dummy]] = []
    for i in (fcon.args if isinstance(fcon, Mul) else (fcon,)):
        if isinstance(i, Pow):
            b, e = i.as_base_exp()
            if isinstance(e, Integer) and isinstance(b, Add):
                bases.append((b, Dummy(positive=True)))
    if not bases:
        return None
    rule: dict[Basic, Basic] = {b: d for b, d in bases}
    replaced = _as_expr(add(dep, fcon)._xreplace_evaluated(rule))
    inner = _roots(Poly(replaced, *f.gens), (), cubics, quartics, filter, predicate)
    back: dict[Basic, Basic] = {d: b for b, d in bases}
    return {_as_expr(factor_terms(r._xreplace_evaluated(back))): m for r, m in inner.items()}


def _as_expr(b: Basic) -> Expr:
    if not isinstance(b, Expr):
        raise TypeError('an expression is expected')
    return b


def _trigonometric_cubic(f: Poly) -> Optional[list[Expr]]:
    """The roots of a cubic with rational coefficients and three
    distinct real roots (the casus irreducibilis) as cosines,
    ``2*sqrt(-P/3)*cos(acos(3*Q/(2*P)*sqrt(-3/P))/3 - 2*pi*k/3) - b/(3*a)``
    for the depressed cubic ``t**3 + P*t + Q``: real expressions, whose
    radicals keep reliable values (Cardano's complex cube roots, real
    only up to a rounding error, put the square root of a negative root
    on its cut); ``None`` for another cubic."""
    from sympy_extras.functions import acos, cos, sqrt
    if f.degree() != 3 or f._domain.params:
        return None
    coefficients = f.all_coeffs()
    if not all(isinstance(c, Rational) for c in coefficients):
        return None
    a, b, c, d = [_rational(k) for k in coefficients]
    P = (3*a*c - b*b)/(3*a*a)
    Q = (2*b**3 - 9*a*b*c + 27*a*a*d)/(27*a**3)
    if 4*P**3 + 27*Q*Q >= 0:
        return None
    rho = mul(Integer(2), sqrt(_q(-P.numerator, 3*P.denominator)))
    angle = acos(mul(_q(3*Q.numerator*P.denominator, 2*P.numerator*Q.denominator),
                     sqrt(_q(-3*P.denominator, P.numerator))))
    shift = _q(-b.numerator*a.denominator, 3*a.numerator*b.denominator)
    return [add(mul(rho, cos(add(mul(Rational(1, 3), angle), mul(Rational(-2*k, 3), pi)))), shift)
            for k in range(3)]


def _try_decompose(f: Poly, cubics: bool, quartics: bool) -> list[Expr]:
    parts = _decompose(f)
    trigonometric = _trigonometric_cubic(parts[0]) if len(parts) > 1 and cubics else None
    found = trigonometric if trigonometric is not None else _try_heuristics(parts[0], cubics, quartics)
    for g in parts[1:]:
        previous, found = found, []
        for r in previous:
            shifted = add(g.as_expr(), mul(Integer(-1), r))
            try:
                h = Poly(shifted, f.gen)
                if h.is_ex:
                    # an algebraic root r: its number field below
                    raise CoercionFailed('the coefficients of %s are in EX' % (h,))
            except CoercionFailed:
                # a root of a cubic with I (Cardano's complex roots) or a cosine
                # (the casus irreducibilis) under a binomial: its n-th roots
                # directly (the roots of a quadratic keep the path below, which
                # denests sqrt(1/2 + sqrt(3)*I/2) for x**4 - x**2 + 1)
                direct = _binomial_shifted(g, r) if parts[0].degree() >= 3 and r.has(I, Cos) else None
                if direct is not None:
                    found.extend(direct)
                    continue
                # an irrational or complex root r of the outer part: the
                # roots of h - r over the number field of r (the bug: a
                # NotImplementedError for a cubic h, x**6 + 2*x**4 + 2*x**3 +
                # x**2 + 2*x - 1 = (x**3 + x + 1)**2 - 2), the formulas over
                # EX when r is not an algebraic number
                algebraic = _algebraic_roots(shifted, (f.gen,)) if isinstance(f.gen, Symbol) else None
                if algebraic is not None:
                    for r2, k in algebraic.items():
                        found.extend([r2] * k)
                else:
                    found.extend(_ex_heuristics(shifted, f.gen))
                continue
            found.extend(_try_heuristics(h, cubics, quartics))
    return found


def _binomial_shifted(g: Poly, r: Expr) -> Optional[list[Expr]]:
    """The roots of ``g - r`` for a binomial ``g = a x**n + c`` and a root
    ``r`` of the outer part of a decomposition which is not rational: the
    principal ``n``-th root of ``(r - c)/a`` times the ``n``-th roots of
    unity, without the expansion of that root in real and imaginary parts
    of :func:`_binomial` (``roots(x**6 + 6*x**4 + 9*x**2 + 1)`` took 25 s
    for the real and imaginary parts of the square roots of the roots of
    its cubic in ``x**2``); ``None`` for another ``g`` or a rational
    ``r``."""
    from sympy_extras._numeric import reliable_complex
    from sympy_extras.functions import exp, root
    n = g.degree()
    if isinstance(r, Rational) or n < 2 or any(m[0] not in (0, n) for m in g.monoms()):
        return None
    radicand = mul(add(r, mul(Integer(-1), g.nth(0))), pow(g.nth(n), Integer(-1)))
    # a negative real radicand (the trigonometric roots of a cubic) is not
    # put on the cut of the root: |radicand|**(1/n) times the n-th roots of -1
    value = reliable_complex(radicand, 30) if radicand.is_extended_real is True else None
    negative = value is not None and value.real < 0
    alpha = root(mul(Integer(-1), radicand) if negative else radicand, Integer(n))
    result: list[Expr] = []
    for k in range(n):
        if negative:
            zeta = expand(exp(mul(Integer(2 * k + 1), I, pi, Rational(1, n))), complex=True)
        else:
            zeta = expand(exp(mul(Integer(2 * k), I, pi, Rational(1, n))), complex=True)
        # the radicand is not expanded: an expanded copy of a real radicand
        # written with complex cube roots evaluated with an imaginary part
        # of the other sign, and its square root on the other branch
        result.append(mul(alpha, zeta))
    return result


def _ex_heuristics(e: Expr, x: Expr) -> list[Expr]:
    """SymPy's ``_try_heuristics`` over the domain ``EX`` (algebraic
    coefficients) for the shapes which need no ``simplify``: monomials and
    binomials of degree at least two."""
    from .polytools import _decompose_with_gens
    coefficients = {m[0]: add(*cs) for m, cs in _decompose_with_gens(e, [x]).items()}
    coefficients = {k: c for k, c in coefficients.items() if not _is_zero_coefficient(c)}
    if not coefficients:
        return []
    n = max(coefficients)
    if n <= 0:
        return []
    if len(coefficients) == 1:
        return [Integer(0)] * n
    if len(coefficients) == 2 and 0 in coefficients and n >= 2:
        return _binomial(n, coefficients[n], coefficients[0])
    return _ex_formulas([coefficients.get(k, Integer(0)) for k in range(n, -1, -1)])


def ex_roots(e: Expr, x: Symbol) -> list[Expr]:
    """The roots, with repetitions, of a polynomial in ``x`` whose
    coefficients are expressions of any kind (SymPy's ``roots`` over ``EX``
    or a composite domain): a monomial, a binomial, and by the formulas of
    :func:`_ex_formulas` (``NotImplementedError`` for a cubic or a quartic,
    nothing from a degree five or more).

    >>> from sympy_extras.core import Symbol, pi
    >>> from sympy_extras.polys.polyroots import ex_roots
    >>> x = Symbol('x')
    >>> ex_roots(x**2 - pi, x), ex_roots(pi*x - 1, x)
    ([-sqrt(pi), sqrt(pi)], [1/pi])
    """
    return _ex_heuristics(e, x)


def _ex_zero(e: Expr) -> bool:
    from .domains.expressiondomain import EX
    return EX.is_zero(EX.normal(e))


# PORTED FROM SYMPY: sympy/polys/polyroots.py:roots._try_heuristics, roots_linear, roots_quadratic (over EX)
def _ex_formulas(c: list[Expr]) -> list[Expr]:
    """The roots by the formulas of SymPy's ``_try_heuristics`` over ``EX``
    (coefficients ``c``, highest degree first): a root ``-1`` or ``1``
    divided out, then a linear or a quadratic factor (``simplify`` and
    ``cancel`` of the formulas, as for a domain which is not numerical),
    nothing more from a factor of degree five or more (no quintics);
    ``NotImplementedError`` for a cubic or a quartic over ``EX``, whose
    formulas are not ported for it."""
    from sympy_extras.simplify.simplify import simplify
    from .domains.expressiondomain import EX
    result: list[Expr] = []
    for i in (-1, 1):
        value = add(*[mul(ci, pow(Integer(i), Integer(len(c) - 1 - k))) for k, ci in enumerate(c)])
        if _ex_zero(value):
            # the synthetic division by x - i
            quotient: list[Expr] = []
            carry: Expr = Integer(0)
            for ci in c[:-1]:
                carry = EX.normal(add(ci, mul(Integer(i), carry)))
                quotient.append(carry)
            c = quotient
            result.append(Integer(i))
            break
    n = len(c) - 1
    if n == 1:
        a, b = c
        return result + [cancel(mul(Integer(-1), b, pow(a, Integer(-1))))]
    if n >= 5 or n <= 0:
        # no quintics by default, and is_cyclotomic is False over EX
        return result
    if n != 2:
        raise NotImplementedError('the formulas of degree %d over EX are not ported' % n)
    a, b, cc = c
    if _ex_zero(cc):
        r0: Expr = Integer(0)
        r1 = simplify(mul(Integer(-1), b, pow(a, Integer(-1))))
    elif _ex_zero(b):
        R = _sqrt(simplify(mul(Integer(-1), cc, pow(a, Integer(-1)))))
        r0, r1 = mul(Integer(-1), R), R
    else:
        d = simplify(add(pow(b, Integer(2)), mul(Integer(-4), a, cc)))
        A = mul(Integer(2), a)
        B = simplify(mul(Integer(-1), b, pow(A, Integer(-1))))
        D = factor_terms(mul(_sqrt(d), pow(A, Integer(-1))))
        r0, r1 = add(B, mul(Integer(-1), D)), add(B, D)
        if a.is_negative is True:
            r0, r1 = r1, r0
        else:
            r0, r1 = _expand_2arg(r0), _expand_2arg(r1)
    return result + [cancel(r0), cancel(r1)]


def _try_heuristics(f: Poly, cubics: bool, quartics: bool) -> list[Expr]:
    if f.is_ground:
        return []
    if f.length() == 1:
        return [Integer(0)] * f.degree()
    if f.length() == 2:
        if f.degree() == 1:
            return [cancel(r) for r in roots_linear(f)]
        return roots_binomial(f)
    result: list[Expr] = []
    x = f.gen
    for i in (-1, 1):
        value = f.eval(x, Integer(i))
        if isinstance(value, Expr) and isinstance(value, Integer) and value.p == 0:
            f = f.exquo(Poly(add(x, Integer(-i)), x))
            result.append(Integer(i))
            break
    n = f.degree()
    if n == 1:
        result += [cancel(r) for r in roots_linear(f)]
    elif n == 2:
        result += [cancel(r) for r in roots_quadratic(f)]
    elif _is_cyclotomic(f):
        result += roots_cyclotomic(f)
    elif n == 3 and cubics:
        result += roots_cubic(f)
    elif n == 4 and quartics:
        result += roots_quartic(f)
    return result
