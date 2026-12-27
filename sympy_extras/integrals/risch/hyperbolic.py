r"""The hyperbolic functions in the transcendental Risch algorithm: their
exponential forms, which the tower is built from, and the rewriting of an
antiderivative back through them.

The Risch algorithm works in towers of exponentials, logarithms, tangents
and arc-tangents [Bronstein]_. A hyperbolic function of ``u`` is a rational
function of ``exp(u)``,

.. math::

    \sinh u = \frac{e^u - e^{-u}}{2}, \quad
    \cosh u = \frac{e^u + e^{-u}}{2}, \quad
    \tanh u = \frac{e^u - e^{-u}}{e^u + e^{-u}}, \ldots

and these are identities between meromorphic functions of ``u``, true at
every complex point: the integrand is rewritten through them before the
tower is built (:func:`hyperbolic_exp_form`), without the imaginary unit
the trigonometric functions need. The answer, a function of ``exp(u)``, is
rewritten back by :func:`exp_to_hyperbolic`: with ``theta = exp(g)`` (``g``
the argument of the user's functions, divided by the least common
denominator of the multiples of it in the exponentials), a rational
function ``A(theta)/B(theta)`` is multiplied above and below by the power
of ``theta`` which centres the exponents of ``B``, and the terms
``c_k theta**k + c_-k theta**-k`` are paired into
``(c_k + c_-k) cosh(k g) + (c_k - c_-k) sinh(k g)``; a quotient by a
single hyperbolic term is distributed, and ``sinh/cosh`` becomes ``tanh``.
Each step is an identity, so the rewritten antiderivative is one too.
In an antiderivative, a logarithm ``c*log(P(theta))`` with ``c`` constant
is moreover written ``c*m*g + c*log(theta**-m*P(theta))`` (``m`` the centre
of the exponents of ``P``), with the constant factors of the argument
dropped: the two differ by a locally constant function (multiples of
``2*pi*I``), which an antiderivative may (as for the trigonometric
functions, :meth:`DifferentialExtension.restore_sincos`). Each form is kept
only if it has fewer operations than the exponential one (ties go to the
hyperbolic form): ``exp(x)*cosh(x)`` integrates to ``x/2 + exp(2*x)/4``,
not to ``x/2 + sinh(2*x)/4 + cosh(2*x)/4``.

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import exp, log, tanh
>>> from sympy_extras.integrals.risch.hyperbolic import exp_to_hyperbolic, hyperbolic_exp_form
>>> x = symbols('x')
>>> hyperbolic_exp_form(tanh(x))
(exp(x) - exp(-x))/(exp(x) + exp(-x))
>>> exp_to_hyperbolic((x - 1)*exp(x)/2 + (x + 1)*exp(-x)/2, [x], x, True)
x*cosh(x) - sinh(x)
>>> exp_to_hyperbolic(log(exp(2*x) + 1) - x, [x], x, True)
log(cosh(x))

References
==========

.. [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
   Functions*, 2nd edition, Springer, 2005 (Section 5.1: the elementary
   functions as towers of exponentials and logarithms).
"""
from __future__ import annotations

from fractions import Fraction
from math import lcm as integer_lcm
from typing import Iterable, Optional

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.exprtools import factor_terms
from sympy_extras.core.function import Lambda, count_ops, expand, expand_mul
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
from sympy_extras.functions.elementary.hyperbolic import (Cosh, Coth, Csch, Sech, Sinh, Tanh, cosh, coth, sinh,
                                                          tanh)
from sympy_extras.polys.polyerrors import PolynomialError
from .tower import RationalFunction, TowerPoly, UnsupportedConstant

__all__ = ['HYPERBOLIC', 'hyperbolic_exp_form', 'exp_to_hyperbolic']

#: the hyperbolic functions which the tower is built through exponentials from
HYPERBOLIC: tuple[type[Basic], ...] = (Sinh, Cosh, Tanh, Coth, Sech, Csch)

_ONE = Integer(1)
_MINUS_ONE = Integer(-1)


def _arg(e: Basic) -> Expr:
    return as_expr(e.args[0])


def hyperbolic_exp_form(e: Expr) -> Expr:
    """The hyperbolic function ``e`` of ``u`` as a rational function of
    ``exp(u)`` and ``exp(-u)``, an identity at every complex point.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import cosh, csch
    >>> from sympy_extras.integrals.risch.hyperbolic import hyperbolic_exp_form
    >>> x = symbols('x')
    >>> hyperbolic_exp_form(cosh(2*x)), hyperbolic_exp_form(csch(x))
    (exp(2*x)/2 + exp(-2*x)/2, 2/(exp(x) - exp(-x)))
    """
    u = _arg(e)
    p = exp(u)
    m = exp(mul(_MINUS_ONE, u))
    plus = add(p, m)
    minus = add(p, mul(_MINUS_ONE, m))
    if isinstance(e, Sinh):
        return mul(Rational(1, 2), minus)
    if isinstance(e, Cosh):
        return mul(Rational(1, 2), plus)
    if isinstance(e, Tanh):
        return mul(minus, pow(plus, _MINUS_ONE))
    if isinstance(e, Coth):
        return mul(plus, pow(minus, _MINUS_ONE))
    if isinstance(e, Sech):
        return mul(Integer(2), pow(plus, _MINUS_ONE))
    if isinstance(e, Csch):
        return mul(Integer(2), pow(minus, _MINUS_ONE))
    raise TypeError('a hyperbolic function is expected, got %s' % (e,))


def _ops(e: Expr) -> int:
    n = count_ops(e)
    return n.p if isinstance(n, Integer) else 0


def _ratio(a: Expr, b: Expr) -> Optional[Fraction]:
    """``a/b`` when it is a rational number."""
    try:
        q = RationalFunction.from_expr(a) / RationalFunction.from_expr(b)
    except (UnsupportedConstant, ZeroDivisionError):
        return None
    return q.as_fraction()


def _directions(args: Iterable[Expr], x: Symbol) -> list[Expr]:
    """The arguments ``u`` of the user's hyperbolic functions, one for each
    class of arguments whose parts in ``x`` are rational multiples of one
    another (the one with the fewest operations)."""
    reps: list[Expr] = []
    for u in sorted(args, key=lambda e: (_ops(e), default_sort_key(e))):
        v = u.as_independent(x, as_Add=True)[1]
        if not any(_ratio(v, r.as_independent(x, as_Add=True)[1]) is not None for r in reps):
            reps.append(u)
    return reps


def _tanh_pairs(e: Expr) -> Expr:
    """The powers ``sinh(a)**p*cosh(a)**q`` with ``p*q < 0`` of a product as
    powers of ``tanh(a)`` or ``coth(a)``: ``tanh == sinh/cosh`` identically."""
    factors = Mul.make_args(e)
    powers: dict[Expr, list[int]] = {}
    rest: list[Expr] = []
    for f in factors:
        base: Expr = as_expr(f)
        k = 1
        if isinstance(f, Pow) and isinstance(f.exp, Integer):
            base = f.base
            k = f.exp.p
        if isinstance(base, (Sinh, Cosh)):
            pair = powers.setdefault(_arg(base), [0, 0])
            pair[0 if isinstance(base, Sinh) else 1] += k
        else:
            rest.append(as_expr(f))
    if not any(p*q < 0 for p, q in powers.values()):
        return e
    out = list(rest)
    for a, (p, q) in powers.items():
        if p > 0 > q:
            k = min(p, -q)
            out.append(pow(tanh(a), Integer(k)))
            p, q = p - k, q + k
        elif q > 0 > p:
            k = min(-p, q)
            out.append(pow(coth(a), Integer(k)))
            p, q = p + k, q - k
        out.append(pow(sinh(a), Integer(p)))
        out.append(pow(cosh(a), Integer(q)))
    return mul(*out)


class _Direction:
    """The rewriting of the rational functions of ``theta == exp(u/n)``
    (``u`` the argument of the user's functions) through ``cosh`` and
    ``sinh`` of the multiples of ``u/(2*n)``."""

    def __init__(self, theta: Dummy, u: Expr, n: int, x: Symbol) -> None:
        self.theta = theta
        self.u = u
        self.n = n
        self.x = x
        self.back: dict[Basic, Basic] = {theta: exp(mul(Rational(1, n), u))}

    def exp_form(self, e: Expr) -> Expr:
        return as_expr(e._xreplace_evaluated(self.back))

    def angle(self, k: int) -> Expr:
        """The argument of the hyperbolic functions of the doubled
        exponent ``k``: ``theta**(k/2) == exp(angle(k))``."""
        return mul(Rational(k, 2*self.n), self.u)

    def pairs(self, coefficients: dict[int, RationalFunction], shortest: bool = False) -> list[Expr]:
        """The terms of the Laurent polynomial ``Sum(c_k*theta**(k/2))``
        (doubled exponents ``k``) paired through ``cosh`` and ``sinh``:
        ``c_k*theta**(k/2) + c_-k*theta**(-k/2)`` is
        ``(c_k + c_-k)*cosh(angle(k)) + (c_k - c_-k)*sinh(angle(k))``
        (or, if ``shortest``, the exponential form when it is shorter)."""
        terms: list[Expr] = []
        zero = RationalFunction.from_int(0)
        done: set[int] = set()
        for k in sorted(coefficients, key=abs):
            if abs(k) in done:
                continue
            done.add(abs(k))
            if k == 0:
                terms.append(coefficients[0].as_expr())
                continue
            a = abs(k)
            cp = coefficients.get(a, zero)
            cm = coefficients.get(-a, zero)
            form = add(mul((cp + cm).as_expr(), cosh(self.angle(a))), mul((cp - cm).as_expr(), sinh(self.angle(a))))
            if shortest:
                plain = add(mul(cp.as_expr(), exp(self.angle(a))), mul(cm.as_expr(), exp(self.angle(-a))))
                if _ops(plain) < _ops(form):
                    form = plain
            terms.append(form)
        return terms

    def balanced(self, coefficients: dict[int, RationalFunction]) -> Expr:
        """The Laurent polynomial ``Sum(c_k*theta**(k/2))`` (doubled
        exponents ``k``) through ``cosh`` and ``sinh``."""
        return add(*self.pairs(coefficients))

    def _poly(self, e: RationalFunction) -> TowerPoly:
        return TowerPoly.from_expr(e.as_expr(), self.theta)

    def fraction(self, e: Expr) -> tuple[Expr, Expr]:
        """The rational function ``e`` of theta as a quotient of two
        hyperbolic forms: each square-free factor of the denominator is
        centred, its constant factor moved to the numerator, and the
        numerator is shifted by the sum of the centres."""
        fe = RationalFunction.from_expr(e)
        num = self._poly(fe.numerator())
        den = self._poly(fe.denominator())
        centre = 0
        factors: list[Expr] = []
        content: Expr = _ONE
        for q, m in den.sqf_list_include():
            terms = q.terms()
            c = terms[0][0] + terms[-1][0]
            centre += m*c
            k, h = self.balanced({2*j - c: a for j, a in terms}).primitive()
            content = mul(content, pow(k, Integer(m)))
            factors.append(pow(h, Integer(m)))
        nc = {2*k - centre: c_ for k, c_ in num.terms()}
        return mul(self.balanced(nc), pow(content, _MINUS_ONE)), mul(*factors)

    def laurent(self, e: Expr) -> Optional[dict[int, RationalFunction]]:
        """The coefficients of ``e`` by doubled exponent if it is a Laurent
        polynomial in theta, else ``None``."""
        fe = RationalFunction.from_expr(e)
        den = self._poly(fe.denominator())
        if not den.is_monomial:
            return None
        l, c = den.terms()[0]
        num = self._poly(fe.numerator())
        return {2*(k - l): a / c for k, a in num.terms()}

    def rational(self, e: Expr, top: bool = False) -> Expr:
        """The shorter of the exponential and the hyperbolic forms of the
        rational function ``e`` of theta (constant terms dropped if ``top``,
        ``e`` then being a part of an antiderivative)."""
        original = self.exp_form(e)
        try:
            laurent = self.laurent(e)
            if laurent is not None:
                # a Laurent polynomial: the shorter form of each pair
                form = add(*self.pairs(laurent, shortest=True))
                if top:
                    form = self.dropconst(form)
                    original = self.dropconst(original)
                return form if _ops(form) <= _ops(original) else original
            num, den = self.fraction(e)
        except (UnsupportedConstant, PolynomialError, ZeroDivisionError):
            return original
        inv = pow(den, _MINUS_ONE)
        if any(isinstance(f, Add) for f in Mul.make_args(den)):
            form = _tanh_pairs(mul(num, inv))
        else:
            form = add(*[_tanh_pairs(mul(as_expr(t), inv)) for t in Add.make_args(expand(num))])
        if top:
            form = self.dropconst(form)
            original = self.dropconst(original)
        return form if _ops(form) <= _ops(original) else original

    def dropconst(self, e: Expr) -> Expr:
        return add(*[as_expr(i) for i in Add.make_args(e) if i.has(self.x)])

    def rw(self, e: Expr) -> Expr:
        """``e`` with its maximal rational subexpressions in theta rewritten
        (an identity)."""
        th = self.theta
        if not e.has(th):
            return e
        if e.is_rational_function(th) is True:
            return self.rational(e)
        if isinstance(e, (Add, Mul)):
            rat: list[Expr] = []
            rest: list[Expr] = []
            for i in e.args:
                ie = as_expr(i)
                if ie.has(th) and ie.is_rational_function(th) is True:
                    rat.append(ie)
                else:
                    rest.append(self.rw(ie))
            if rat:
                rest.append(self.rational(add(*rat) if isinstance(e, Add) else mul(*rat)))
            return add(*rest) if isinstance(e, Add) else mul(*rest)
        return as_expr(e._evaluated(tuple(self.rw_arg(i) for i in e.args)))

    def rw_arg(self, b: Basic) -> Basic:
        if not b.has(self.theta):
            return b
        if isinstance(b, Lambda):
            return Lambda(b.variables, self.rw(b.expr))
        if isinstance(b, Expr):
            return self.rw(b)
        # (the pairs of a Piecewise)
        return b._evaluated(tuple(self.rw_arg(i) for i in b.args))

    def log_forms(self, p: Expr) -> Optional[tuple[Expr, Expr]]:
        """``log(p)`` for ``p`` rational in theta as ``(c, h)`` with
        ``log(p) == c + log(h)`` up to a locally constant function: ``c``
        a multiple of ``u`` and ``h`` a hyperbolic form free of constant
        factors."""
        try:
            fp = RationalFunction.from_expr(p)
            num = self._poly(fp.numerator())
            den = self._poly(fp.denominator())
        except (UnsupportedConstant, PolynomialError, ZeroDivisionError):
            return None
        shift: Expr = Integer(0)
        parts: list[Expr] = []
        for q, sign in ((num, 1), (den, -1)):
            terms = q.terms()
            centre = terms[0][0] + terms[-1][0]
            shift = add(shift, mul(Integer(sign), self.angle(centre)))
            h = self.balanced({2*k - centre: c for k, c in terms})
            parts.append(pow(_stripped(h, self.x), Integer(sign)))
        return shift, _tanh_pairs(mul(*parts))

    def converted_logs(self, logs: list[tuple[Expr, Expr]], combine: bool) -> Optional[list[Expr]]:
        """The terms ``c*log(p)`` centred (:meth:`log_forms`), one by one or
        (``combine``) the logarithms with commensurable coefficients as
        one; ``None`` if a form fails."""
        groups: list[tuple[Expr, list[tuple[Fraction, Expr]]]] = []
        for c, p in logs:
            for group in groups:
                ratio = _ratio(c, group[0]) if combine else None
                if ratio is not None:
                    group[1].append((ratio, p))
                    break
            else:
                if c.could_extract_minus_sign():
                    groups.append((mul(_MINUS_ONE, c), [(Fraction(-1), p)]))
                else:
                    groups.append((c, [(Fraction(1), p)]))
        out: list[Expr] = []
        for r, items in groups:
            l_ = 1
            for q, _ in items:
                l_ = integer_lcm(l_, q.denominator)
            prod = mul(*[pow(p, Integer(int(q*l_))) for q, p in items])
            forms = self.log_forms(prod)
            if forms is None:
                return None
            shift, h = forms
            n, d = h.as_numer_denom()
            lg = mul(_MINUS_ONE, log(d)) if n == _ONE else log(h)
            k = mul(r, Rational(1, l_))
            out.append(add(expand_mul(mul(k, shift)), mul(k, lg)))
        return out

    def top_level(self, e: Expr) -> Expr:
        """``e``, an antiderivative, rewritten: the rational part, then the
        logarithms with constant coefficients (one by one, or combined) if
        that shortens the whole."""
        th = self.theta
        rat: list[Expr] = []
        logs: list[tuple[Expr, Expr]] = []
        rest: list[Expr] = []
        # (a constant times a sum with logarithms distributed, so that
        # (log(...) - x)/2 shows its logarithm)
        terms: list[Expr] = []
        for i in Add.make_args(e):
            ie = as_expr(i)
            coeff, rest_ = ie.as_independent(self.x, th, as_Add=False)
            if isinstance(rest_, Add) and rest_.has(Log) and coeff != _ONE:
                terms.extend(mul(coeff, as_expr(t)) for t in Add.make_args(rest_))
            else:
                terms.append(ie)
        for i in terms:
            ie = as_expr(i)
            coeff, lg = ie.as_independent(th, as_Add=False)
            if not ie.has(th):
                rest.append(ie)
            elif ie.is_rational_function(th) is True:
                rat.append(ie)
            elif isinstance(lg, Log) and not coeff.has(self.x) and _arg(lg).is_rational_function(th) is True:
                logs.append((coeff, _arg(lg)))
            else:
                rest.append(self.rw(ie))
        if rat:
            rest.append(self.rational(add(*rat), top=True))
        best = self.dropconst(add(*rest, *[mul(c, log(self.exp_form(p))) for c, p in logs]))
        if not logs:
            return best
        for combine in (False, True):
            converted = self.converted_logs(logs, combine)
            if converted is None:
                continue
            candidate = self.dropconst(add(*rest, *converted))
            if _ops(candidate) <= _ops(best):
                best = candidate
        return best


def _stripped(h: Expr, x: Symbol) -> Expr:
    """``h`` without its constant factors (and sign)."""
    n, d = h.as_numer_denom()
    n = factor_terms(n).as_independent(x, as_Add=False)[1]
    d = factor_terms(d).as_independent(x, as_Add=False)[1]
    if n.could_extract_minus_sign():
        n = mul(_MINUS_ONE, n)
    return mul(n, pow(d, _MINUS_ONE))


def _restore_direction(expr: Expr, u: Expr, x: Symbol, antiderivative: bool) -> Expr:
    c0, v0 = u.as_independent(x, as_Add=True)
    matches: dict[Basic, tuple[Fraction, Expr]] = {}
    for a in expr.atoms(Exp):
        if not a.has(x):
            continue
        c, v = _arg(a).as_independent(x, as_Add=True)
        q = _ratio(v, v0)
        if q is None or q == 0:
            continue
        matches[a] = (q, add(c, mul(Rational(-q.numerator, q.denominator), c0)))
    if not matches:
        return expr
    n = 1
    for q, _ in matches.values():
        n = integer_lcm(n, q.denominator)
    theta = Dummy('theta')
    rule: dict[Basic, Basic] = {a: mul(exp(c), pow(theta, Integer(int(q*n)))) for a, (q, c) in matches.items()}
    e = as_expr(expr._xreplace_evaluated(rule))
    d = _Direction(theta, u, n, x)
    found = d.top_level(e) if antiderivative else d.rw(e)
    if found.has(theta):
        # a node the rewriting does not enter
        return expr
    return found


def exp_to_hyperbolic(expr: Expr, args: Iterable[Expr], x: Symbol, antiderivative: bool) -> Expr:
    """``expr`` with its exponentials of the multiples of the arguments
    ``args`` of the user's hyperbolic functions written through ``cosh``,
    ``sinh`` and ``tanh`` wherever that is shorter.

    If ``antiderivative`` is true, ``expr`` is an antiderivative with
    respect to ``x``, which may change by a locally constant function:
    its additive constants are dropped, and its logarithms with constant
    coefficients of rational functions of the exponential are centred
    (``log(exp(2*x) + 1) - x`` is ``log(cosh(x))``). Otherwise the
    rewriting is an identity.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.risch.hyperbolic import exp_to_hyperbolic
    >>> x = symbols('x')
    >>> exp_to_hyperbolic(x + 2/(exp(2*x) + 1), [x], x, True)
    x - tanh(x)
    >>> exp_to_hyperbolic(x/2 + exp(2*x)/4, [x], x, True)
    x/2 + exp(2*x)/4
    """
    for u in _directions(args, x):
        expr = _restore_direction(expr, u, x, antiderivative)
    return expr
