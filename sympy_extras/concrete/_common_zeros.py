"""The common real zeros of polynomial conditions on the parameters of a
sum or a product, as cases.

An infinite sum or product of a rational function of the index which
does not converge for the generic values of its parameters may converge
where some coefficients vanish: the sum of ``(a*k + b)/(k*(k + 1))``
where ``a = 0``, that of ``((a - b)*k + 1)/(k**2 + 1)`` on the line ``a =
b``, the product of ``(k + a)*(k + b)/(k*(k + 1))`` on ``a + b = 1``. The
callers state the coefficients (:func:`sum_convergence_conditions`,
the conditions of :func:`~sympy_extras.concrete.products.infinite_rational_product`),
and :func:`common_zeros` describes the real points where they all
vanish: the curves of their greatest common divisor (a factor linear in a
parameter, ``Eq(a, b)`` or ``Eq(a*b - 1, 0)``; a positive definite form,
the point where its parameters are 0; the roots of a factor in one
parameter) and the isolated common zeros of the rest, for at most two
parameters. Each comes with a substitution under which the problem is
solved again by the caller.

The module imports no SymPy.
"""
from __future__ import annotations

from typing import Optional, Sequence

from sympy_extras.core.add import Add, add
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.logic import Boolean, and_
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.relational import eq
from sympy_extras.core.symbol import Symbol

__all__ = ['CommonZero', 'common_zeros', 'sum_convergence_conditions']

#: a set of common zeros: the condition which describes it and the
#: substitution of parameters which puts the problem on it
CommonZero = tuple[Boolean, dict[Symbol, Expr]]

#: the most sets returned
_MAX_ZEROS = 8

#: the time limit of a factorisation, a gcd or a resultant
_SECONDS = 2.0


def _polynomial_in(e: Expr, parameters: Sequence[Symbol]) -> bool:
    return e.is_polynomial(*parameters) is True


def _degree_in(e: Expr, p: Symbol) -> Optional[dict[int, Expr]]:
    """The coefficients of ``e`` as a polynomial in ``p``, by degree,
    ``None`` when it is not one."""
    found: dict[int, list[Expr]] = {}
    for t in Add.make_args(expand(e)):
        c, k = t.as_coeff_exponent(p)
        if c.has(p) or not isinstance(k, Integer) or k.p < 0:
            return None
        found.setdefault(int(k.p), []).append(c)
    result: dict[int, Expr] = {}
    for d, cs in found.items():
        total = add(*cs)
        if total != 0:
            result[d] = total
    return result


def _definite(g: Expr, symbols: Sequence[Symbol]) -> bool:
    """Whether ``g`` is a sum of terms with numerical coefficients of one
    sign and even powers of each symbol, a pure power of each among them,
    without a constant term: zero at the origin only, over the reals."""
    terms = Add.make_args(expand(g))
    signs: set[bool] = set()
    pure: set[Symbol] = set()
    for t in terms:
        rest = t
        powers: list[Symbol] = []
        for s in symbols:
            c, k = rest.as_coeff_exponent(s)
            if c.has(s) or not isinstance(k, Integer) or k.p < 0 or k.p % 2:
                return False
            if k.p:
                powers.append(s)
            rest = c
        if len(powers) == 1:
            pure.add(powers[0])
        if rest == t or not isinstance(rest, Rational):
            # (a constant term, or a coefficient which is not a number)
            return False
        signs.add(rest.is_positive is True)
    # (a pure power of each parameter: a**2*b**2 + b**4 is zero on the line b = 0)
    return len(signs) == 1 and pure == set(symbols)


def _real_roots(g: Expr, p: Symbol) -> list[Expr]:
    """The explicit real roots of a polynomial in one parameter."""
    from sympy_extras._timeout import attempt
    from sympy_extras.polys.polyroots import roots
    found = attempt(lambda: roots(g, p), _SECONDS, native=True)
    if not isinstance(found, dict):
        return []
    return sorted((r for r in found if not r.free_symbols and r.is_real is True), key=str)


def _curve(h: Expr, parameters: Sequence[Symbol]) -> list[CommonZero]:
    """The real zeros of an irreducible factor ``h``: the roots of a
    polynomial in one parameter, the solution in a parameter in which it
    is linear (a numerical coefficient first: ``Eq(a, b)``; otherwise
    ``Eq(h, 0)``, the coefficient nonzero on the curve, ``h`` being
    irreducible), the origin of a positive definite form."""
    symbols = [p for p in parameters if h.has(p)]
    if not symbols:
        return []
    if len(symbols) == 1:
        p = symbols[0]
        return [(eq(p, r), {p: r}) for r in _real_roots(h, p)]
    coefficients: list[tuple[Symbol, dict[int, Expr]]] = []
    for p in symbols:
        c = _degree_in(h, p)
        if c is None:
            return []
        coefficients.append((p, c))
    for numerical in (True, False):
        for p, c in coefficients:
            if max(c, default=0) != 1 or (numerical and c[1].free_symbols):
                continue
            value = -c.get(0, Integer(0))/c[1]
            return [(eq(p, value) if numerical else eq(h, 0), {p: value})]
    if _definite(h, symbols):
        return [(and_(*[eq(p, 0) for p in symbols]), {p: Integer(0) for p in symbols})]
    return []


def _points(polynomials: Sequence[Expr], parameters: Sequence[Symbol]) -> list[dict[Symbol, Expr]]:
    """The isolated common real zeros, with explicit coordinates, of
    polynomials in two parameters without a common factor: the roots in
    the first parameter of a resultant in the second, then the common
    roots in the second."""
    from sympy_extras._timeout import attempt
    from sympy_extras.polys.polytools import gcd, resultant
    if len(parameters) != 2 or len(polynomials) < 2:
        return []
    a, b = parameters
    eliminant: Optional[Expr] = None
    for i in range(len(polynomials)):
        for j in range(i + 1, len(polynomials)):
            first, second = polynomials[i], polynomials[j]
            r = attempt(lambda: resultant(first, second, b), _SECONDS, native=True)
            if r is not None and r != 0:
                eliminant = r
                break
        if eliminant is not None:
            break
    if eliminant is None or not eliminant.has(a):
        return []
    found: list[dict[Symbol, Expr]] = []
    for u in _real_roots(eliminant, a):
        common: Expr = Integer(0)
        for p in polynomials:
            replaced = p._xreplace_evaluated({a: u})
            assert isinstance(replaced, Expr)
            at = expand(replaced)
            accumulated = common
            g = attempt(lambda: gcd(accumulated, at, b), _SECONDS, native=True)
            if g is None:
                return []
            common = g
        if common.is_number:
            continue
        for v in _real_roots(common, b):
            found.append({a: u, b: v})
    return found


def common_zeros(conditions: Sequence[Expr], parameters: Sequence[Symbol]) -> list[CommonZero]:
    """The real points where all ``conditions`` (polynomials in the
    ``parameters``, at most two of them in the conditions) vanish, as
    conditions with a substitution: the isolated points first, then the
    curves of the common factor (see the module). A condition which is
    not a polynomial in the parameters, or a nonzero constant, gives
    none; so does a set which is not written so (``a**2 + b**2 = 1``).

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.concrete._common_zeros import common_zeros
    >>> a, b = Symbol('a'), Symbol('b')
    >>> common_zeros([a - b], [a, b])
    [(Eq(a, b), {a: b})]
    >>> common_zeros([a*b - 1], [a, b])
    [(Eq(a*b - 1, 0), {a: 1/b})]
    >>> common_zeros([a, b - 1], [a, b])
    [(Eq(a, 0) & Eq(b, 1), {a: 0, b: 1})]
    """
    from sympy_extras._timeout import attempt
    from sympy_extras.polys.polytools import cancel, factor_list, gcd
    polynomials: list[Expr] = []
    for c in conditions:
        numerator = expand(c.as_numer_denom()[0])
        if numerator == 0:
            continue
        if not _polynomial_in(numerator, parameters) or numerator.free_symbols - set(parameters):
            return []
        if numerator.is_number:
            return []
        if numerator not in polynomials:
            polynomials.append(numerator)
    used = [p for p in parameters if any(q.has(p) for q in polynomials)]
    if not polynomials or len(used) > 2:
        return []
    common: Expr = Integer(0)
    for q in polynomials:
        accumulated = common
        g = attempt(lambda: gcd(accumulated, q, *used), _SECONDS, native=True)
        if g is None:
            return []
        common = g
    found: list[CommonZero] = []
    rest: list[Expr] = []
    for q in polynomials:
        quotient = attempt(lambda: cancel(q/common), _SECONDS, native=True)
        if quotient is None:
            return []
        if quotient.is_number:
            # (a condition which is the common factor: no isolated point beside its curves)
            rest = []
            break
        rest.append(quotient)
    for point in _points(rest, used)[:_MAX_ZEROS]:
        replaced = common._xreplace_evaluated({p: v for p, v in point.items()})
        if isinstance(replaced, Expr) and expand(replaced) != 0:
            condition = and_(*[eq(p, v) for p, v in sorted(point.items(), key=lambda item: item[0].name)])
            found.append((condition, point))
    if common.free_symbols:
        factored = attempt(lambda: factor_list(common, *used), _SECONDS, native=True)
        if factored is None:
            return found
        for h, _ in factored[1]:
            for zero in _curve(h, used):
                if zero not in found:
                    found.append(zero)
    return found[:_MAX_ZEROS]


def sum_convergence_conditions(term: Expr, k: Symbol, parameters: Sequence[Symbol]) -> Optional[list[Expr]]:
    """The coefficients which must vanish for the sum of ``term``, a
    rational function of ``k``, to infinity to converge: those of the
    numerator in the degrees from that of the denominator less one on
    (the term is then ``O(1/k**2)``). ``None`` when the term is not such
    a function with a denominator whose leading coefficient is a nonzero
    number (its degree the same for every value of the parameters), or
    when no coefficient depends on the parameters.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.concrete._common_zeros import sum_convergence_conditions
    >>> a, b, k = Symbol('a'), Symbol('b'), Symbol('k')
    >>> sum_convergence_conditions(((a - b)*k + 1)/(k**2 + 1), k, [a, b])
    [a - b]

    A sum of such functions times powers ``r**k`` of numbers (``exp(k)``
    too) converges where the coefficients of each part with ``|r| > 1``
    vanish, those of the numerator in the degrees from that of the
    denominator on for ``|r| = 1``, ``r != 1``, and the conditions above
    for ``r = 1`` (the sum of ``(a - b)*2**k`` diverged for every value,
    0 at ``a = b`` was missing):

    >>> sum_convergence_conditions((a - b)*2**k + (a - 1)/k**2, k, [a, b])
    [a - b]
    """
    from sympy_extras._timeout import attempt
    from sympy_extras.polys.polytools import cancel
    if term.has(k) and not term.is_rational_function(k):
        return _exponential_conditions(term, k, parameters)
    reduced = attempt(lambda: cancel(term), _SECONDS, native=True)
    if reduced is None:
        return None
    numerator, denominator = reduced.as_numer_denom()
    top = _degree_in(numerator, k)
    bottom = _degree_in(denominator, k)
    if top is None or bottom is None or not bottom:
        return None
    degree = max(bottom)
    if not bottom[degree].is_number or bottom[degree] == 0:
        return None
    conditions = [c for d, c in sorted(top.items(), reverse=True) if d >= degree - 1]
    if not conditions or any(c.is_number for c in conditions):
        # (no coefficient to vanish, or one which never does: no point of convergence)
        return None
    if any(not set(parameters) & c.free_symbols for c in conditions):
        return None
    return conditions


def _geometric_parts(term: Expr, k: Symbol) -> Optional[dict[Expr, Expr]]:
    """``term`` as the sum of ``r**k*R_r(k)`` for numbers ``r`` (bases of
    powers and exponentials whose exponents are linear in ``k``, with
    numerical slopes) and rational functions ``R_r``, by ``r``; ``None``
    when it is not so written."""
    from sympy_extras.core.mul import Mul, mul
    from sympy_extras.core.numbers import E
    from sympy_extras.core.power import Pow, pow
    from sympy_extras.functions.elementary.exponential import Exp
    parts: dict[Expr, list[Expr]] = {}
    for t in Add.make_args(expand(term)):
        ratio: Expr = Integer(1)
        rest: list[Expr] = []
        for factor in Mul.make_args(t):
            base: Optional[Expr] = None
            exponent: Expr = Integer(0)
            if isinstance(factor, Exp) and factor.args[0].has(k):
                base, exponent = E, factor.args[0]
            elif isinstance(factor, Pow) and factor.exp.has(k):
                base, exponent = factor.base, factor.exp
            if base is None:
                if not factor.is_rational_function(k):
                    return None
                rest.append(factor)
                continue
            slope = _degree_in(exponent, k)
            if not base.is_number or slope is None or set(slope) - {0, 1} or not slope[1].is_number:
                return None
            ratio = ratio*pow(base, slope[1])
            rest.append(pow(base, slope.get(0, Integer(0))))
        parts.setdefault(ratio, []).append(mul(*rest))
    return {r: add(*ts) for r, ts in parts.items()}


def _exponential_conditions(term: Expr, k: Symbol, parameters: Sequence[Symbol]) -> Optional[list[Expr]]:
    """:func:`sum_convergence_conditions` for a sum of rational functions
    of ``k`` times powers of numbers."""
    from sympy_extras._numeric import reliable_complex
    from sympy_extras._timeout import attempt
    from sympy_extras.functions.elementary.complexes import abs_
    from sympy_extras.polys.polytools import cancel
    parts = _geometric_parts(term, k)
    if parts is None:
        return None
    conditions: list[Expr] = []
    for r, rational in parts.items():
        if r == 1:
            shift: Optional[int] = 1
        else:
            value = reliable_complex(r, 30)
            if value is None:
                return None
            modulus = abs(value)
            if abs(modulus - 1) < 1e-12:
                if abs_(r) != 1:
                    return None
                shift = 0
            elif modulus > 1:
                shift = None
            else:
                continue
        reduced = attempt(lambda: cancel(rational), _SECONDS, native=True)
        if reduced is None:
            return None
        found = _rational_conditions(reduced, k, shift)
        if found is None:
            return None
        conditions.extend(found)
    if not conditions or any(c.is_number for c in conditions):
        return None
    if any(not set(parameters) & c.free_symbols for c in conditions):
        return None
    return conditions


def _rational_conditions(rational: Expr, k: Symbol, shift: Optional[int]) -> Optional[list[Expr]]:
    """The coefficients of the numerator of ``rational`` (in lowest terms)
    in the degrees from that of the denominator less ``shift`` on, all of
    them for ``shift`` ``None``."""
    numerator, denominator = rational.as_numer_denom()
    top = _degree_in(numerator, k)
    bottom = _degree_in(denominator, k)
    if top is None or bottom is None or not bottom:
        return None
    degree = max(bottom)
    if not bottom[degree].is_number or bottom[degree] == 0:
        return None
    return [c for d, c in sorted(top.items(), reverse=True) if shift is None or d >= degree - shift]
