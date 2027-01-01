"""Proofs that a definite integral diverges.

:func:`integral_divergence` proves that ``Integral(f, (x, a, b))`` does not
converge and says why: a non-integrable singularity at a point of the range,
growth at an infinite end, or an oscillation which does not decay there. It
gives ``None`` when it cannot prove it, never a verdict for an integral which
converges, conditionally convergent integrals (``sin(x)/x`` over ``(0, oo)``)
included. The integral is the improper Riemann integral (the Lebesgue
integral where the integrand is absolutely integrable): it converges when
the integrals over the pieces between the singular points and the ends
converge on their own, so that one piece which diverges makes the whole
integral diverge, and a principal value is not a value.

The method
==========

Every local question is moved to a tail `\\int^\\infty g(u)\\, du`: the end
`+\\infty` by `x = u`, the end `-\\infty` by `x = -u`, and a finite point `p`
approached from the side `\\sigma = \\pm 1` along the direction `d` of the
range by `x = p + \\sigma d / u`, `g(u) = f(p + \\sigma d/u)/u^2` (a constant
factor `d` changes nothing). The sines, cosines, hyperbolic functions and
exponentials of arguments linear in `u` are written as exponentials, and
`g` as a finite sum

.. math:: g(u) = \\sum_j e^{\\lambda_j u} R_j(u)

with distinct constants `\\lambda_j` and `R_j` free of exponentials of
linear arguments, each with a leading term
`R_j(u) = c_j u^{\\alpha_j} (\\log u)^{k_j} (1 + o(1))`, `c_j \\ne 0`,
`k_j` an integer (from the leading term of `R_j(1/h)` at `h = 0^+`). Call a
term **bad** when

* `\\operatorname{Re} \\lambda_j > 0`; or
* `\\operatorname{Re} \\lambda_j = 0`, `\\lambda_j \\ne 0` and
  `(\\operatorname{Re}\\alpha_j, k_j) \\ge (0, 0)` lexicographically; or
* `\\lambda_j = 0` and `\\operatorname{Re}\\alpha_j > -1`, or
  `\\operatorname{Re}\\alpha_j = -1` and `k_j \\ge 0`, or `\\alpha_j = -1` and
  `k_j = -1`.

**Theorem.** If some term is bad, `\\int^\\infty g` diverges.

*Proof.* Call a term *strong* when `\\operatorname{Re}\\lambda > 0`, or
`\\operatorname{Re}\\lambda = 0` and `(\\operatorname{Re}\\alpha, k) \\ge (0, 0)`.
If a strong term exists, let `D` be the terms with the largest
`(\\operatorname{Re}\\lambda, \\operatorname{Re}\\alpha, k)` (all strong, of
distinct imaginary parts `\\mu_j` of `\\lambda_j`); for a fixed `t > 0`,

.. math::

    \\int_X^{X+t} g = e^{\\sigma X} X^{\\operatorname{Re}\\alpha} (\\log X)^k
    \\Bigl(\\sum_{j \\in D} c_j \\frac{e^{\\lambda_j t} - 1}{\\lambda_j}
    e^{i(\\mu_j X + \\operatorname{Im}\\alpha_j \\log X)} + o(1)\\Bigr),

the quotient being `t` for `\\lambda_j = 0` (the terms outside `D` are
smaller by a power of `X`, of `\\log X` or an exponential, and
`R_j(x)/R_j(X) \\to 1` uniformly on `[X, X + t]`). The prefactor is bounded
below; the sum of exponentials with distinct frequencies and slowly varying
phases has a mean square `\\sum |c_j (e^{\\lambda_j t} - 1)/\\lambda_j|^2 > 0`
over long windows (choose `t` with `\\lambda_j t \\notin 2\\pi i \\mathbb{Z}`),
so the increments do not tend to `0`, and Cauchy's criterion fails. If no
term is strong, the bad term is the one with `\\lambda = 0`, whose integral
diverges (a power `u^{\\alpha}` with `\\operatorname{Re}\\alpha > -1`;
`u^{-1 + i\\beta} (\\log u)^k` is `e^{i\\beta s} s^k` in `s = \\log u`,
divergent for `k \\ge 0`; `1/(u \\log u)` gives `\\log\\log u`), while the
others converge: absolutely for `\\operatorname{Re}\\lambda < 0`, by
Dirichlet's test (integration by parts, twice where the amplitude has an
imaginary exponent) for `\\operatorname{Re}\\lambda = 0`, `\\lambda \\ne 0` and
an amplitude which tends to `0`. Hence the sum diverges.

The theorem is the exact criterion: with no bad term the integral
converges. With parameters the verdict carries the condition where it
holds: the disjunction of "`c_j \\ne 0` and term `j` is bad", in
`re` and `im` of the parameters, together with `\\lambda_i \\ne \\lambda_j`
where that is not known (two terms which merge may cancel) and, for a term
whose dependence on `u` has parameters in it, the statements under which
its leading term is the one computed (its numerator and denominator not
`0`). A term `c\\, S(u)` with `S` free of parameters vanishes exactly where
`c` does.

Two other proofs are tried where the sum does not apply:

* **periodic integrands** at an infinite end: if `f(x + T) = f(x)` (the
  period of :func:`~sympy_extras.calculus.util.periodicity`, checked by
  substitution) and `f` is not zero almost everywhere (a value proved not
  zero at two points), then `F(X) = \\int_a^X f` satisfies `F(X + T) - F(X)
  = M`: for `M \\ne 0` it is unbounded, for `M = 0` it is periodic and not
  constant (a non-integrable singularity of `f` in a period recurs in the
  range, where the integral diverges anyway). The integral diverges
  (``atan(tan(x))``, ``sqrt((sin(x) + 1)*(cos(x) + 1))`` over ``(0, oo)``);
  this route is used for integrands without parameters only;
* **comparison with** `1/u` and `1/(u \\log u)` for `g` itself (a limit
  `L` of `u g(u)` or `u \\log(u) g(u)` which is a number not zero or one
  of `\\pm\\infty`, `\\pm i\\infty`: the part of `g` along the part of `L`
  which is not zero keeps a sign and is at least `c/u` or `c/(u \\log
  u)`), then for the real and the
  imaginary part `P` of `g`: if `u P(u)` or `u \\log(u) P(u)` tends to a
  nonzero number or to a signed infinity (Gruntz's algorithm,
  :func:`~sympy_extras.core.limits.limit`), then `P` keeps a sign and is
  at least `c/u` (`c/(u \\log u)`) in absolute value on a tail, so that its
  integral, and that of `g`, diverge (``sinh(sqrt(x))`` over ``(0, oo)``,
  ``exp(1/x)`` near ``0``); used where the limit is a number free of
  parameters.

The candidate points are the ends of the range and the real singularities
of :func:`~sympy_extras.integrals.antiderivative.singularities` proved to
lie strictly inside it. The verdict needs one point only: the search need
not be complete for the verdict to be proved, and a point which is not
found only means that the integral may be left without a verdict.

The leading terms are those of the core's series (``leadterm``), except
for powers with exponents in the parameters, which are taken factor by
factor (`(c (1 + o(1)))^n = c^n (1 + o(1))` for `c > 0`). Each leading term
without parameters is checked numerically at two points of the tail when
the numerical checks are on (:mod:`sympy_extras.settings`).

The module works on the objects of :mod:`sympy_extras.core` and imports no
SymPy.

Examples
========

>>> from sympy_extras.core import symbols, oo
>>> from sympy_extras.functions import cos, sin
>>> from sympy_extras.integrals.divergence import integral_divergence
>>> x, a, b = symbols('x a b')
>>> integral_divergence(1/x, (x, -1, 1))
Divergence(singularity at 0 from the right: the integrand is asymptotic to 1/x)
>>> integral_divergence(cos(x), (x, 0, oo)).kind
oscillation
>>> integral_divergence(a*sin(x) + b*cos(x), (x, -oo, 1)).condition
Ne(a, 0) | Ne(b, 0)
>>> integral_divergence(sin(x)/x, (x, 0, oo)) is None
True
"""
from __future__ import annotations

import decimal
import math
from fractions import Fraction
from typing import Final, Optional, Sequence

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras._timeout import attempt, clock
from sympy_extras.assumptions.ask import Assumptions, ask
from sympy_extras.assumptions.facts import element
from sympy_extras.calculus.util import periodicity
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.coreerrors import PoleError
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import diff, expand, expand_log
from sympy_extras.core.limits import limit
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue, and_, or_, false, to_boolean, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.numbers import Float, I, Integer, Rational, nan, number_from_fraction, oo, pi, zoo
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import Relational, eq, ge, gt, le, lt, ne
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import re
from sympy_extras.functions.elementary.exponential import Exp, exp, log
from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan
from sympy_extras.functions.special.delta_functions import DiracDelta
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly
from sympy_extras.polys.rationaltools import together
from sympy_extras.sets import Reals
from sympy_extras.settings import settings

__all__ = ['Divergence', 'integral_divergence', 'divergences', 'local_divergence', 'divergence_condition']

#: the kinds of divergence
KINDS: Final = ('singularity', 'growth', 'oscillation')


class Divergence:
    """A proof that an integral diverges.

    ``point`` is where: a finite point of the range or ``oo``, ``-oo``;
    ``side`` the side from which the range reaches it (``'+'`` from above,
    the piece ``(point, point + delta)``; ``'-'`` from below; for a range
    which is a segment of the complex plane, along it and against it);
    ``kind`` one of ``'singularity'`` (a point of the range at which the
    integrand is not integrable), ``'growth'`` (an infinite end at which it
    does not decay fast enough, without oscillating) and ``'oscillation'``
    (an infinite end at which it oscillates without decaying);
    ``condition`` the statement on the parameters under which the proof
    holds (``true`` when it holds under the assumptions given); ``reason``
    the leading behaviour which proves it, in words.
    """

    __slots__ = ('point', 'side', 'kind', 'condition', 'reason')

    def __init__(self, point: Expr, side: str, kind: str, condition: Boolean, reason: str) -> None:
        if side not in ('+', '-'):
            raise ValueError("side must be '+' or '-', got %r" % (side,))
        if kind not in KINDS:
            raise ValueError('kind must be one of %s, got %r' % (KINDS, kind))
        self.point: Final[Expr] = point
        self.side: Final[str] = side
        self.kind: Final[str] = kind
        self.condition: Final[Boolean] = condition
        self.reason: Final[str] = reason

    def __repr__(self) -> str:
        if self.point in (oo, -oo):
            where = '%s at %s' % (self.kind, self.point)
        else:
            where = '%s at %s from the %s' % (self.kind, self.point, 'right' if self.side == '+' else 'left')
        if isinstance(self.condition, BooleanTrue):
            return 'Divergence(%s: %s)' % (where, self.reason)
        return 'Divergence(%s: %s; where %s)' % (where, self.reason, self.condition)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Divergence) and (self.point, self.side, self.kind, self.condition, self.reason) \
            == (other.point, other.side, other.kind, other.condition, other.reason)

    def __hash__(self) -> int:
        return hash((self.point, self.side, self.kind, self.condition, self.reason))


class _Term:
    """A term ``c*exp(lam*u)*u**alpha*log(u)**k`` of the leading behaviour of
    a tail, with the statements under which it is that term (``valid``)."""

    __slots__ = ('lam', 'coefficient', 'alpha', 'k', 'valid')

    def __init__(self, lam: Expr, coefficient: Expr, alpha: Expr, k: int, valid: Boolean) -> None:
        self.lam: Final[Expr] = lam
        self.coefficient: Final[Expr] = coefficient
        self.alpha: Final[Expr] = alpha
        self.k: Final[int] = k
        self.valid: Final[Boolean] = valid


class _Verdict:
    """The divergence of a tail: the condition, the kind, and the terms
    which diverge (or the reason in words for the other proofs)."""

    __slots__ = ('condition', 'kind', 'terms', 'reason')

    def __init__(self, condition: Boolean, kind: str, terms: Sequence[_Term], reason: str) -> None:
        self.condition: Final[Boolean] = condition
        self.kind: Final[str] = kind
        self.terms: Final[tuple[_Term, ...]] = tuple(terms)
        self.reason: Final[str] = reason


def _replaced(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    """``e`` with the replacements made and the rebuilt nodes evaluated."""
    return as_expr(e._xreplace_evaluated(rule))


def _replaced_boolean(b: Boolean, rule: dict[Basic, Basic]) -> Boolean:
    return to_boolean(b._xreplace_evaluated(rule))


def _budget(share: float) -> Optional[float]:
    return None if settings.timeout is None else settings.timeout * share


def _ask(statement: Boolean, assumptions: Assumptions) -> Optional[bool]:
    if isinstance(statement, BooleanTrue):
        return True
    if isinstance(statement, BooleanFalse):
        return False
    return attempt(lambda: ask(statement, assumptions), _budget(0.05), native=True)


def _is_true(statement: Boolean, assumptions: Assumptions) -> bool:
    return _ask(statement, assumptions) is True


# ---------------------------------------------------------------------------
# leading terms at h = 0+


def _symbolic_powers(e: Expr, h: Symbol) -> bool:
    """Whether ``e`` has a power of a base in ``h`` whose exponent is not a
    number (the core's series would have to know its sign)."""
    for node in e.atoms(Pow):
        if isinstance(node, Pow) and node.base.has(h) and not node.exp.is_number:
            return True
    return False


def _proved_positive(c: Expr, assumptions: Assumptions) -> bool:
    if c.is_number:
        value = reliable_complex(c, 20)
        return value is not None and value.imag == 0 and value.real > 0
    return _is_true(gt(c, 0), assumptions)


def _off_the_cut(c: Expr) -> bool:
    """Whether the number ``c`` is not on the cut ``(-oo, 0]`` of the
    principal powers: then ``(c*(1 + o(1)))**n = c**n*(1 + o(1))``."""
    if not c.is_number:
        return False
    value = reliable_complex(c, 20)
    return value is not None and (value.imag != 0 or value.real > 0)


def _log_polynomial(coefficient: Expr, h: Symbol) -> Optional[tuple[Expr, int]]:
    """The top term ``c*log(h)**k`` of a coefficient of a leading term,
    a polynomial in ``log(h)`` (``-2*log(h) + I*pi`` gives ``(-2, 1)``)."""
    if not coefficient.has(h):
        return coefficient, 0
    expanded = expand_log(coefficient, force=True)
    marker = Dummy('L')
    replaced = _replaced(expanded, {log(h): marker})
    if replaced.has(h) or replaced.has(AccumBounds):
        return None
    numerator, denominator = together(replaced).as_numer_denom()
    try:
        above, below = Poly(expand(numerator), marker), Poly(expand(denominator), marker)
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
        return None
    if above.degree() < 0 or below.degree() < 0:
        return None
    top = above.LC() / below.LC()
    if top.has(h) or top == S.Zero:
        return None
    return top, above.degree() - below.degree()


def _core_leading(e: Expr, h: Symbol) -> Optional[tuple[Expr, Expr, int]]:
    try:
        found = attempt(lambda: e.leadterm(h), _budget(0.1), native=True)
    except (PoleError, ValueError, NotImplementedError, TypeError, ZeroDivisionError):
        return None
    if found is None:
        return None
    coefficient, exponent = found
    if exponent.has(h) or not exponent.is_number or exponent.is_extended_real is not True:
        return None
    if coefficient.has(AccumBounds, nan, zoo, oo, -oo):
        return None
    top = _log_polynomial(coefficient, h)
    if top is None:
        return None
    return top[0], exponent, top[1]


def _leading(e: Expr, h: Symbol, assumptions: Assumptions) -> Optional[tuple[Expr, Expr, int]]:
    """``(c, p, k)`` with ``e = c*h**p*log(h)**k*(1 + o(1))`` as ``h -> 0+``,
    ``c`` free of ``h``; ``None`` when not found. Powers with an exponent in
    the parameters are taken factor by factor: ``(b*(1 + o(1)))**n`` is
    ``b**n*(1 + o(1))`` when ``b = c*h**p`` has ``c > 0``."""
    if not e.has(h):
        return e, S.Zero, 0
    if isinstance(e, Mul) and _symbolic_powers(e, h):
        c: Expr = S.One
        p: Expr = S.Zero
        k = 0
        for factor in e.args:
            found = _leading(factor, h, assumptions)
            if found is None:
                return None
            c, p, k = c * found[0], p + found[1], k + found[2]
        return c, p, k
    if isinstance(e, Pow) and not e.exp.has(h) and _symbolic_powers(e, h):
        base = _leading(e.base, h, assumptions)
        if base is None:
            return None
        n = e.exp
        if isinstance(n, Integer):
            return base[0]**n, base[1] * n, base[2] * int(n)
        if base[2] != 0 or not (_off_the_cut(base[0]) or _proved_positive(base[0], assumptions)):
            return None
        return base[0]**n, base[1] * n, 0
    if _symbolic_powers(e, h):
        return None
    return _core_leading(e, h)


def _checked_leading(e: Expr, h: Symbol, found: tuple[Expr, Expr, int]) -> bool:
    """Whether ``e/(c*h**p*log(h)**k)`` is near 1 at ``h = 10**-8`` and
    ``10**-16`` (an expression without parameters; ``True`` when the
    numerical checks are off or the values cannot be computed)."""
    if not settings.numerical_checks or (e.free_symbols - {h}):
        return True
    c, p, k = found
    ratio = e / (c * h**p * log(h)**k)
    for power in (8, 16):
        value = reliable_complex(ratio, 15, {h: Rational(1, 10**power)})
        if value is None:
            return True
        if power == 16 and abs(value - 1) > 0.5:
            return False
    return True


# ---------------------------------------------------------------------------
# the exponential terms of a tail


def _linear_slope(argument: Expr, u: Symbol) -> Optional[Expr]:
    slope = diff(argument, u)
    if slope.has(u) or slope == S.Zero:
        return None
    return slope


def _as_exponentials(g: Expr, u: Symbol) -> Expr:
    """``g`` with its sines, cosines and hyperbolic functions of arguments
    linear in ``u`` written as exponentials."""
    rule: dict[Basic, Basic] = {}
    for node in g.atoms(Sin, Cos, Sinh, Cosh):
        if not isinstance(node, (Sin, Cos, Sinh, Cosh)):
            continue
        argument = node.args[0]
        if not isinstance(argument, Expr) or not argument.has(u) or _linear_slope(argument, u) is None:
            continue
        if isinstance(node, Sin):
            rule[node] = (exp(I * argument) - exp(-I * argument)) / (2 * I)
        elif isinstance(node, Cos):
            rule[node] = (exp(I * argument) + exp(-I * argument)) / 2
        elif isinstance(node, Sinh):
            rule[node] = (exp(argument) - exp(-argument)) / 2
        else:
            rule[node] = (exp(argument) + exp(-argument)) / 2
    return _replaced(g, rule) if rule else g


def _exponential_terms(g: Expr, u: Symbol) -> Optional[list[tuple[Expr, Expr]]]:
    """``g`` as ``sum(exp(lam*u)*R)`` over distinct ``lam`` (as expressions),
    each ``R`` free of exponentials of arguments linear in ``u``; ``None``
    when such an exponential is not a factor of a term of the expanded sum
    (``1/cosh(u)``, ``log(1 + exp(u))``). The exponentials are placeholders
    during the expansion, which would otherwise multiply out denominators
    with exponentials in them."""
    written = _as_exponentials(g, u)
    placeholders: dict[Basic, Basic] = {}
    data: dict[Expr, tuple[Expr, Expr]] = {}
    for node in written.atoms(Exp):
        if not isinstance(node, Exp) or not node.has(u):
            continue
        argument = node.args[0]
        slope = _linear_slope(argument, u)
        if slope is None:
            continue
        offset = expand(argument - slope * u)
        if offset.has(u):
            continue
        marker = Dummy('E')
        placeholders[node] = marker
        data[marker] = (slope, offset)
    expanded = expand(_replaced(written, placeholders))
    groups: dict[Expr, list[Expr]] = {}
    order: list[Expr] = []
    for term in Add.make_args(expanded):
        lam: Expr = S.Zero
        rest: list[Expr] = []
        for factor in Mul.make_args(term):
            if factor in data:
                slope, offset = data[factor]
                lam, rest = lam + slope, rest + [exp(offset)]
            elif isinstance(factor, Pow) and factor.base in data and isinstance(factor.exp, Integer) \
                    and factor.exp.p > 0:
                slope, offset = data[factor.base]
                lam, rest = lam + slope * factor.exp, rest + [exp(offset * factor.exp)]
            elif any(factor.has(marker) for marker in data):
                return None
            else:
                rest.append(factor)
        lam = expand(lam)
        if lam not in groups:
            groups[lam] = []
            order.append(lam)
        groups[lam].append(mul(*rest))
    terms: list[tuple[Expr, Expr]] = []
    for lam in order:
        total = add(*groups[lam])
        if total != S.Zero:
            terms.append((lam, total))
    return terms


def _not_zero(e: Expr) -> Boolean:
    """``Ne(e, 0)`` without the factors which are never zero: numbers proved
    not zero, exponentials, and powers of such numbers (``2**n``); a factor
    with an integer exponent becomes its base (``Ne(b, 0)`` for ``1/b``,
    where the term is not defined); ``false`` when a factor is a number not
    proved to be different from 0, since ``Ne`` would decide it by a
    numerical value."""
    statements: list[Boolean] = []
    for factor in Mul.make_args(e):
        base = factor
        while isinstance(base, Pow) and isinstance(base.exp, Integer) and base.exp != S.Zero:
            # a negative power: zero nowhere, infinite where its base is 0
            base = base.base
        if isinstance(base, Exp):
            continue
        number = base.base if isinstance(base, Pow) and base.base.is_number else base
        if number.is_number:
            value = reliable_complex(number, 20)
            if value is None or value == 0:
                # a number not proved to be zero or not: the statement is
                # not trusted (false keeps every use of it on the safe side)
                return false
            continue
        statements.append(ne(base, 0))
    return and_(*statements)


def _amplitude(lam: Expr, R: Expr, u: Symbol, assumptions: Assumptions) -> Optional[_Term]:
    """The leading term of ``R`` at ``u = oo``, with the statements under
    which it is the leading term."""
    h = Dummy('h', positive=True)
    constant, varying = R.as_independent(u, as_Add=False)
    if not (varying.free_symbols - {u}):
        # R = constant*S(u) with S free of parameters: R vanishes exactly
        # where the constant does
        inverted = _replaced(varying, {u: 1 / h})
        found = _leading(inverted, h, assumptions)
        if found is None or not _checked_leading(inverted, h, found):
            return None
        value = reliable_complex(found[0], 20)
        if value is None or value == 0:
            return None
        valid: Boolean = true
        coefficient = constant * found[0]
    else:
        inverted = _replaced(R, {u: 1 / h})
        found = _leading(inverted, h, assumptions)
        if found is None:
            return None
        coefficient = found[0]
        numerator, denominator = together(coefficient).as_numer_denom()
        # the leading term computed is the leading term where neither its
        # numerator nor its denominator vanishes, and its exponent is defined
        exponent_denominator = together(found[1]).as_numer_denom()[1]
        valid = and_(_not_zero(numerator), _not_zero(denominator), _not_zero(exponent_denominator))
    c, p, k = coefficient, found[1], found[2]
    if p.is_number and not isinstance(re(p), Rational):
        # an exponent whose real part is not a rational number: its
        # comparisons with 0 and -1 would rest on a numerical value
        return None
    # R(u) = c*h**p*log(h)**k with h = 1/u: c*(-1)**k*u**(-p)*log(u)**k
    return _Term(lam, c * Integer(-1)**k, -p, k, valid)


def _decided_numbers(amplitudes: Sequence[_Term]) -> Optional[list[_Term]]:
    """The terms with their numerical data proved: a coefficient which is a
    number proved not zero (a term proved zero is dropped), the real part
    of a numerical ``lam`` either structurally ``0`` or of a proved sign,
    and two numerical ``lam`` proved different; ``None`` when a hidden
    zero could decide the verdict (``sin(1)**2 + cos(1)**2 - 1``)."""
    kept: list[_Term] = []
    for term in amplitudes:
        if term.coefficient.is_number:
            value = reliable_complex(term.coefficient, 20)
            if value is None:
                return None
            if value == 0:
                continue
        if term.lam.is_number:
            real = re(term.lam)
            if real != S.Zero and not isinstance(real, Rational):
                value = reliable_complex(real, 20)
                if value is None or value == 0:
                    return None
        kept.append(term)
    for i, first in enumerate(kept):
        for second in kept[i + 1:]:
            difference = expand(first.lam - second.lam)
            if difference.is_number:
                value = reliable_complex(difference, 20)
                if value is None or value == 0:
                    return None
    return kept


def _strong(term: _Term) -> Boolean:
    """``(re(alpha), k) >= (0, 0)``."""
    alpha = re(term.alpha)
    if term.k >= 0:
        return ge(alpha, 0)
    return gt(alpha, 0)


def _bad(term: _Term) -> Boolean:
    """The statement that the term is bad (see the module docstring)."""
    lam_real = re(term.lam)
    alpha_real = re(term.alpha)
    oscillating = _strong(term)
    if term.k >= 0:
        level = ge(alpha_real, -1)
    elif term.k == -1:
        level = or_(gt(alpha_real, -1), eq(term.alpha, -1))
    else:
        level = gt(alpha_real, -1)
    if isinstance(oscillating, BooleanTrue):
        # every term with re(lam) = 0 is bad (lam = 0 included: level holds too)
        return ge(lam_real, 0)
    if isinstance(level, BooleanFalse):
        return gt(lam_real, 0)
    if isinstance(level, BooleanTrue) and isinstance(oscillating, BooleanFalse):
        return or_(gt(lam_real, 0), eq(term.lam, 0))
    return or_(gt(lam_real, 0), and_(eq(lam_real, 0), oscillating), and_(eq(term.lam, 0), level))


_RELATIONS: Final = {'==': eq, '!=': ne, '<': lt, '<=': le, '>': gt, '>=': ge}
_FLIPPED: Final = {'==': '==', '!=': '!=', '<': '>', '<=': '>=', '>': '<', '>=': '<='}


def _tidy(condition: Boolean) -> Boolean:
    """The relations of a condition written with the numbers on the right
    and no leading minus sign: ``re(v) <= 7`` for ``re(v) - 7 <= 0``."""
    rule: dict[Basic, Basic] = {}
    for node in condition.atoms(Relational):
        if not isinstance(node, Relational):
            continue
        difference = expand(node.lhs - node.rhs)
        number, rest = difference.as_coeff_Add()
        constant: Expr = number
        if rest == S.Zero:
            continue
        op = node.rel_op
        if rest.could_extract_minus_sign():
            rest, constant, op = -rest, -constant, _FLIPPED[op]
        rule[node] = _RELATIONS[op](rest, -constant)
    return _replaced_boolean(condition, rule) if rule else condition


def _simplified(condition: Boolean, assumptions: Assumptions) -> Optional[Boolean]:
    """The condition decided or simplified under the assumptions: ``true``,
    ``None`` for ``false``, or the simplest form found."""
    if isinstance(condition, BooleanFalse):
        return None
    decided = _ask(condition, assumptions)
    if decided is False:
        return None
    if decided is True:
        return true
    from sympy_extras.assumptions.refine import simplify
    simpler = attempt(lambda: simplify(condition), _budget(0.05), native=True)
    if isinstance(simpler, Boolean) and not isinstance(simpler, BooleanTrue):
        if isinstance(simpler, BooleanFalse):
            return None
        return _tidy(simpler)
    return _tidy(condition)


def _nonzero(coefficients: Sequence[Expr]) -> Optional[Boolean]:
    """The statement that some coefficient is not zero: ``true`` when a
    number among them is proved not zero (``None`` when a number is not
    decided), ``Ne(p, 0)`` for one of the parameters when the coefficients
    are linear forms in them with numerical coefficients of full rank
    (their only common zero is the origin: ``b + I*a`` and ``b - I*a``),
    the disjunction of the ``Ne(c, 0)`` otherwise."""
    symbolic: list[Expr] = []
    for c in coefficients:
        if c.is_number:
            value = reliable_complex(c, 20)
            if value is None:
                return None
            if value != 0:
                return true
        else:
            symbolic.append(c)
    coefficients = symbolic
    if not coefficients:
        return None
    parameters = sorted({s for c in coefficients for s in c.free_symbols if isinstance(s, Symbol)},
                        key=lambda symbol: symbol.name)
    direct = or_(*[ne(c, 0) for c in coefficients])
    if not parameters or len(coefficients) < len(parameters):
        return direct
    zeros: dict[Basic, Basic] = {p: S.Zero for p in parameters}
    entries: list[Expr] = []
    for c in coefficients:
        if _replaced(c, zeros) != S.Zero:
            return direct
        row = [diff(c, p) for p in parameters]
        if not all(entry.is_number for entry in row):
            return direct
        entries.extend(row)
    from sympy_extras.matrices.dense import ExprMatrix
    rank = attempt(lambda: ExprMatrix(len(coefficients), len(parameters), entries).rank(), _budget(0.02),
                   native=True)
    if rank != len(parameters):
        return direct
    return or_(*[ne(p, 0) for p in parameters])


def _trigonometric_condition(g: Expr, u: Symbol, terms: Sequence[tuple[Expr, Expr]]) -> Optional[Boolean]:
    """For a trigonometric polynomial with constant coefficients (every
    ``lam`` imaginary, every ``R`` free of ``u``), whose integral diverges
    exactly where it is not identically zero: that statement, factor by
    factor (a product of trigonometric polynomials vanishes identically
    only where one of them does). ``None`` for other tails."""
    for lam, R in terms:
        if R.has(u) or not lam.is_number or not isinstance(eq(re(lam), 0), BooleanTrue):
            return None
    statements: list[Boolean] = []
    for factor in Mul.make_args(g):
        base = factor.base if isinstance(factor, Pow) and isinstance(factor.exp, Integer) \
            and factor.exp.p > 0 else factor
        if not base.has(u):
            constant = _nonzero([base])
            if constant is None:
                return None
            statements.append(constant)
            continue
        parts = _exponential_terms(base, u)
        if parts is None or any(R.has(u) for _, R in parts):
            return None
        statement = _nonzero([R for _, R in parts])
        if statement is None:
            return None
        statements.append(statement)
    return and_(*statements)


def _exponential_verdict(g: Expr, u: Symbol, assumptions: Assumptions,
                         restore: dict[Basic, Basic]) -> Optional[_Verdict]:
    """The verdict of the theorem of the module docstring on ``int^oo g``;
    ``restore`` maps the dummies of the parameters known real back to them."""
    terms = attempt(lambda: _exponential_terms(g, u), _budget(0.1), native=True)
    if not terms:
        return None
    amplitudes: list[_Term] = []
    for lam, R in terms:
        if R.has(Piecewise, DiracDelta):
            return None
        term = _amplitude(lam, R, u, assumptions)
        if term is None:
            return None
        amplitudes.append(term)
    decided = _decided_numbers(amplitudes)
    if not decided:
        return None
    amplitudes = decided
    statements: list[Boolean] = []
    for i, first in enumerate(amplitudes):
        for second in amplitudes[i + 1:]:
            difference = expand(first.lam - second.lam)
            if difference.is_number and difference != S.Zero:
                continue
            statements.append(ne(difference, 0))
    statements.extend(term.valid for term in amplitudes)
    bad = [_replaced_boolean(and_(_not_zero(term.coefficient), _bad(term)), restore) for term in amplitudes]
    trigonometric = _trigonometric_condition(g, u, terms)
    if trigonometric is not None:
        condition = _simplified(_replaced_boolean(trigonometric, restore), assumptions)
    else:
        condition = _simplified(_replaced_boolean(and_(*statements, or_(*bad)), restore), assumptions)
    if condition is None:
        return None
    culprits = [term for term, statement in zip(amplitudes, bad) if _ask(statement, assumptions) is not False]
    if not culprits:
        return None
    oscillating = all(isinstance(eq(re(term.lam), 0), BooleanTrue) and isinstance(ne(term.lam, 0), BooleanTrue)
                      for term in culprits)
    return _Verdict(condition, 'oscillation' if oscillating else 'growth', culprits, '')


def _numeric_sign(e: Expr, u: Symbol, value: Expr) -> Optional[float]:
    found = reliable_complex(e, 15, {u: value})
    if found is None or found.imag != 0 or found.real == 0:
        return None
    return found.real


def _direct_comparison(g: Expr, u: Symbol) -> tuple[Optional[_Verdict], bool]:
    """``w*g(u) -> L`` for the weights ``w = u`` and ``u*log(u)``, with ``L`` a
    number not zero or one of ``oo``, ``-oo``, ``I*oo``, ``-I*oo``: the real
    (or imaginary) part of ``w*g`` has then eventually the sign of that of
    ``L`` and is at least half of it (or tends to infinity), so that part
    of ``g`` is of one sign and at least of the order of ``1/w``, whose
    integral diverges. The flag says that ``u*log(u)*g(u) -> 0``: the
    real and imaginary parts then tend to 0 too, and their comparisons
    can give nothing."""
    for weight, text in ((u, 'u'), (u * log(u), 'u*log(u)')):
        weighted = weight * g
        found = attempt(lambda: limit(weighted, u, oo), _budget(0.05), native=True)
        if found is None or found.free_symbols or found.has(AccumBounds, nan, zoo):
            return None, False
        if found == S.Zero:
            continue
        expected: Optional[complex] = None
        if found in (oo, -oo):
            expected = 1.0 if found == oo else -1.0
        elif found in (I * oo, -I * oo):
            expected = 1j if found == I * oo else -1j
        elif found.is_number and not found.has(oo, -oo):
            value = reliable_complex(found, 20)
            if value is None or value == 0:
                return None, False
            expected = complex(value)
        if expected is None:
            return None, False
        if settings.numerical_checks:
            sample = reliable_complex(weighted, 15, {u: Integer(10**12)})
            if sample is not None:
                # the part of L which is not zero has the sign of L's at the
                # sample point (a failed limit would show here)
                if expected.real != 0 and sample.real * expected.real < 0:
                    return None, False
                if expected.real == 0 and sample.imag * expected.imag < 0:
                    return None, False
        return _Verdict(true, 'growth', (), '%s*g(u) -> %s as u -> oo' % (text, found)), False
    return None, True


def _comparison_verdict(g: Expr, u: Symbol) -> Optional[_Verdict]:
    """Comparison of ``g``, then of its real and imaginary parts, with ``1/u``
    and ``1/(u*log(u))`` by Gruntz's limits, for ``g`` without
    parameters."""
    if g.free_symbols - {u}:
        return None
    direct, vanishing = _direct_comparison(g, u)
    if direct is not None or vanishing:
        return direct
    parts = attempt(lambda: g.as_real_imag(), _budget(0.05), native=True)
    if parts is None:
        return None
    for name, part in zip(('re', 'im'), parts):
        if part == S.Zero or part.has(AccumBounds):
            continue
        for weight, text in ((u, 'u'), (u * log(u), 'u*log(u)')):
            weighted = weight * part
            found = attempt(lambda: limit(weighted, u, oo), _budget(0.05), native=True)
            if found is None or found.free_symbols or found.has(AccumBounds, nan, zoo):
                # no limit (or none found): the weight log(u) does not help
                break
            if found == S.Zero:
                continue
            if found in (oo, -oo):
                sign = 1.0 if found == oo else -1.0
            else:
                value = reliable_complex(found, 20)
                if value is None or value.imag != 0 or value.real == 0:
                    continue
                sign = 1.0 if value.real > 0 else -1.0
            if settings.numerical_checks:
                sample = _numeric_sign(weighted, u, Integer(10**12))
                if sample is not None and sample * sign < 0:
                    continue
            return _Verdict(true, 'growth', (), '%s*%s(g(u)) -> %s as u -> oo' % (text, name, found))
    return None


def _tail_verdict(g: Expr, u: Symbol, assumptions: Assumptions, restore: dict[Basic, Basic]) -> Optional[_Verdict]:
    found = _exponential_verdict(g, u, assumptions, restore)
    if found is not None:
        return found
    return _comparison_verdict(g, u)


# ---------------------------------------------------------------------------
# the points of the range


def _periodic_verdict(f: Expr, x: Symbol) -> Optional[_Verdict]:
    """A periodic integrand without parameters, not zero almost everywhere."""
    if f.free_symbols != {x} or f.has(Piecewise, DiracDelta):
        return None
    period = attempt(lambda: periodicity(f, x, check=True), _budget(0.1), native=True)
    if period is None or period == S.Zero or not period.is_number:
        return None
    from sympy_extras.simplify.simplify import simplify
    shifted = attempt(lambda: simplify(_replaced(f, {x: x + period}) - f), _budget(0.05), native=True)
    if shifted is None or shifted != S.Zero:
        return None
    for point in (Rational(3, 7), Rational(5, 11)):
        value = reliable_complex(f, 20, {x: point * period})
        if value is None or value == 0 or not math.isfinite(abs(value)):
            return None
    return _Verdict(true, 'oscillation', (), 'the integrand is periodic with period %s and not zero' % (period,))


def _tail_of(f: Expr, x: Symbol, point: Expr, side: str, direction: Expr, u: Symbol) -> Expr:
    """``g(u)`` with ``int f(x) dx`` near the point the tail ``int^oo g(u) du``
    (up to a constant factor)."""
    if point == oo:
        return _replaced(f, {x: u})
    if point == -oo:
        return _replaced(f, {x: -u})
    sign = 1 if side == '+' else -1
    return _replaced(f, {x: point + sign * direction / u}) / u**2


def _substitution_text(x: Symbol, point: Expr, side: str, direction: Expr) -> str:
    if point == oo:
        return 'u = %s' % (x,)
    if point == -oo:
        return 'u = %s' % (-x,)
    sign = 1 if side == '+' else -1
    return 'u = %s' % (sign * direction / (x - point),)


def _asymptotic_form(term: _Term, x: Symbol, point: Expr, side: str, direction: Expr,
                     restore: dict[Basic, Basic]) -> Expr:
    """The term ``c*exp(lam*u)*u**alpha*log(u)**k`` of ``g`` as a function of
    ``x``: that of ``f`` itself, ``f(x) = g(u)*u**2`` at a finite point."""
    if point in (oo, -oo):
        u: Expr = x if point == oo else -x
        form = term.coefficient * exp(term.lam * u) * u**term.alpha * log(u)**term.k
    else:
        sign = 1 if side == '+' else -1
        s = sign * (x - point) / direction
        form = term.coefficient * exp(term.lam / s) * s**(-term.alpha - 2) * (-log(s))**term.k
    return _replaced(form, restore)


def _reason(x: Symbol, point: Expr, side: str, direction: Expr, verdict: _Verdict,
            restore: dict[Basic, Basic]) -> str:
    if verdict.terms:
        forms = [_asymptotic_form(term, x, point, side, direction, restore) for term in verdict.terms]
        if point in (oo, -oo) and len(forms) > 1:
            return 'the integrand is asymptotic to %s' % (add(*forms),)
        if len(forms) > 1:
            return 'the integrand is asymptotic to one of %s' % (', '.join(str(form) for form in forms),)
        return 'the integrand is asymptotic to %s' % (forms[0],)
    if verdict.reason.startswith('the integrand is periodic'):
        return verdict.reason
    return 'with %s and g(u) du the integrand, %s' % (_substitution_text(x, point, side, direction), verdict.reason)


def _real_parameters(f: Expr, x: Symbol, assumptions: Assumptions) -> tuple[dict[Basic, Basic], dict[Basic, Basic]]:
    """Dummies for the parameters known real under the assumptions, with
    their signs where known, and the map back."""
    forward: dict[Basic, Basic] = {}
    restore: dict[Basic, Basic] = {}
    for s in sorted(f.free_symbols - {x}, key=lambda symbol: symbol.name if isinstance(symbol, Symbol) else ''):
        if not isinstance(s, Symbol) or s.is_extended_real is True:
            continue
        if not _is_true(element(s, Reals), assumptions):
            continue
        if _is_true(gt(s, 0), assumptions):
            dummy = Dummy(s.name, positive=True)
        elif _is_true(gt(0, s), assumptions):
            dummy = Dummy(s.name, negative=True)
        else:
            dummy = Dummy(s.name, real=True)
        forward[s] = dummy
        restore[dummy] = s
    return forward, restore


def local_divergence(f: ExprLike, x: Symbol, point: ExprLike, side: str, assumptions: Assumptions = None,
                     direction: ExprLike = 1) -> Optional[Divergence]:
    """A proof that the integral of ``f`` diverges at ``point``, approached
    from ``side`` (``'+'``: the piece ``(point, point + delta)``; ``'-'``:
    ``(point - delta, point)``; along ``direction`` for a segment of the
    complex plane), or ``None``. ``oo`` is approached from ``'-'``, ``-oo``
    from ``'+'``.

    >>> from sympy_extras.core import symbols, oo
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.divergence import local_divergence
    >>> x, c = symbols('x c')
    >>> local_divergence(exp(-c/x), x, 0, '+').condition
    re(c) < 0
    >>> local_divergence(exp(-c/x), x, 0, '+', [c > 0]) is None
    True
    """
    f_, point_, direction_ = to_expr(f), to_expr(point), to_expr(direction)
    if side not in ('+', '-'):
        raise ValueError("side must be '+' or '-', got %r" % (side,))
    if (point_ == oo and side != '-') or (point_ == -oo and side != '+'):
        raise ValueError('oo is approached from below, -oo from above')
    forward, restore = _real_parameters(f_, x, assumptions)
    u = Dummy('u', positive=True)
    g = _tail_of(_replaced(f_, forward), x, _replaced(point_, forward), side, _replaced(direction_, forward), u)
    verdict: Optional[_Verdict] = None
    if point_ in (oo, -oo):
        verdict = _periodic_verdict(f_, x)
    else:
        pole = _root_object_pole(f_, x, point_)
        if pole is not None:
            # f = c*(x - p)**(-m)*(1 + o(1)), so g(u) = c*(sign*d)**(-m)*u**(m - 2)*(1 + o(1)): a bad term
            c, m = pole
            sign = 1 if side == '+' else -1
            term = _Term(S.Zero, c * (sign * direction_)**(-m), Integer(m - 2), 0, true)
            verdict = _Verdict(true, 'singularity', (term,), '')
    if verdict is None:
        verdict = attempt(lambda: _tail_verdict(g, u, assumptions, restore), _budget(0.4), native=True)
    if verdict is None:
        return None
    kind = verdict.kind if point_ in (oo, -oo) else 'singularity'
    return Divergence(point_, side, kind, verdict.condition,
                      _reason(x, point_, side, direction_, verdict, restore))


def _root_object_pole(f: Expr, x: Symbol, point: Expr) -> Optional[tuple[Expr, int]]:
    """``(c, m)`` with ``f`` asymptotic to ``c*(x - point)**(-m)``, ``m >=
    1``, when ``f`` is a rational function of ``x`` with rational
    coefficients and ``point`` a root object (``CRootOf``, ``IndexedRoot``)
    at which it has a pole; ``None`` otherwise. The value of ``f`` there is
    the reciprocal of a hidden zero, which evaluates to a large finite
    number, and the series there does not see the zero ``M(point)`` of the
    minimal polynomial ``M`` of the point (known bugs, batch 39: the
    divergent integral of ``1/(x**3 - 3*x + 1)`` over ``(0, 1)`` had no
    proof). Exactly: with ``f = N/D`` in lowest terms and ``D = M**m*R``,
    ``M`` not dividing ``R``, ``c = N(point)/(M'(point)**m*R(point))``, not
    zero."""
    from sympy_extras.polys.polytools import cancel
    from sympy_extras.polys.roots import polynomial_root
    if f.free_symbols != {x} or not point.is_number:
        return None
    found = polynomial_root(point)
    if found is None:
        return None
    minimal = found[0]
    try:
        numerator, denominator = cancel(f).as_numer_denom()
        N, D = Poly(numerator, x), Poly(denominator, x)
        M = Poly(minimal.as_expr().xreplace({minimal.gen: x}), x)
        if N.domain not in ('ZZ', 'QQ') or D.domain not in ('ZZ', 'QQ') or M.degree() < 1:
            return None
        m = 0
        while D.rem(M).is_zero:
            D = D.quo(M)
            m += 1
        if m == 0:
            return None
        values: list[Expr] = []
        for polynomial in (N, M.diff(x), D):
            at = polynomial.eval(x, point)
            if not isinstance(at, Expr):
                return None
            values.append(at)
        c = values[0] / (values[1]**m * values[2])
    except (BasePolynomialError, ValueError, TypeError, ZeroDivisionError):
        return None
    value = reliable_complex(c, 15)
    if value is None or value == 0:
        return None
    return c, m


def _finite_at(f: Expr, x: Symbol, point: Expr) -> bool:
    """Whether ``f`` has a finite value at ``point`` (a point where it is
    continuous: no proof of divergence is looked for there). A pole at a
    root object is seen exactly (:func:`_root_object_pole`)."""
    if _root_object_pole(f, x, point) is not None:
        return False
    value = attempt(lambda: _replaced(f, {x: point}), _budget(0.02), native=True)
    return value is not None and not value.has(nan, zoo, oo, -oo, AccumBounds) and value.is_finite is True


def _inside(p: Expr, a: Expr, b: Expr, assumptions: Assumptions) -> bool:
    """Whether ``p`` lies strictly inside the range from ``a`` to ``b``."""
    if a == -oo and b == oo:
        return _is_true(element(p, Reals), assumptions)
    if a == -oo:
        return _is_true(and_(element(p, Reals), gt(b - p, 0)), assumptions)
    if b == oo:
        return _is_true(and_(element(p, Reals), gt(p - a, 0)), assumptions)
    t = together((p - a) / (b - a))
    return _is_true(and_(element(t, Reals), gt(t, 0), gt(1 - t, 0)), assumptions)


def _exact_guess(value: Fraction) -> Optional[Expr]:
    """An exact number (rational, radical, multiple of ``pi``) equal to
    ``value`` to 25 digits, ``None`` when none is found. A guess only: the
    local analysis at the point is the proof."""
    from sympy_extras.simplify.simplify import nsimplify
    # (a context of its own, not an assignment to the precision of the
    # current one: test_precision_threads forbids those outside the core)
    context = decimal.Context(prec=40)
    digits = str(context.divide(decimal.Decimal(value.numerator), decimal.Decimal(value.denominator)))
    guess = attempt(lambda: nsimplify(Float(digits, 35), (pi,), tolerance=1e-25), _budget(0.02), native=True)
    if guess is None or guess.has(Float) or not guess.is_number:
        return None
    exact = reliable_complex(guess, 20)
    approximate = float(value)
    if exact is None or abs(exact - approximate) > 1e-12 * max(1.0, abs(approximate)):
        return None
    return guess


def _sign_changes(base: Expr, x: Symbol, lower: float, upper: float) -> list[Expr]:
    """Exact guesses of the zeros of a real function without parameters
    at which it changes sign in ``(lower, upper)``: brackets on a grid,
    bisection on exact rationals evaluated at 128 bits, :func:`_exact_guess`."""
    count = 96

    def value_at(point: Fraction, bits: int) -> Optional[float]:
        found = numeric_value(_replaced(base, {x: number_from_fraction(point)}), bits)
        if found is None or not math.isfinite(abs(complex(found))) \
                or abs(mpmath.im(found)) > 1e-12 * (1 + abs(found)):
            return None
        return float(mpmath.sign(mpmath.re(found)))

    span = Fraction(upper) - Fraction(lower)
    points = [Fraction(lower) + span * (2 * i + 1) / (2 * count) for i in range(count)]
    signs = [value_at(point, 64) for point in points]
    guesses: list[Expr] = []
    for i in range(count - 1):
        left, right = signs[i], signs[i + 1]
        if left is None or right is None or left * right >= 0:
            continue
        lo, hi = points[i], points[i + 1]
        for _ in range(96):
            middle = (lo + hi) / 2
            sign = value_at(middle, 128)
            if sign is None:
                break
            if sign == left:
                lo = middle
            else:
                hi = middle
        guess = _exact_guess((lo + hi) / 2)
        if guess is not None and guess not in guesses:
            guesses.append(guess)
    return guesses


def _pole_guesses(f: Expr, x: Symbol, a: Expr, b: Expr) -> list[Expr]:
    """Exact guesses of the poles of ``f`` without parameters inside a
    finite range: the sign changes of the bases of its negative powers,
    the trigonometric functions written in sines and cosines."""
    if f.free_symbols != {x} or not (a.is_number and b.is_number):
        return []
    ends = [reliable_complex(end, 15) for end in (a, b)]
    if any(end is None or end.imag != 0 for end in ends):
        return []
    lower, upper = sorted(end.real for end in ends if end is not None)
    written = f.rewrite(Sec, Csc, Cot, Tan, Cos)
    guesses: list[Expr] = []
    for node in written.atoms(Pow):
        if not isinstance(node, Pow) or not node.base.has(x) or not (node.exp.is_number and node.exp.is_negative):
            continue
        for guess in _sign_changes(node.base, x, lower, upper):
            if guess not in guesses:
                guesses.append(guess)
    return guesses


def _interior_points(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions) -> list[Expr]:
    """Points strictly inside the range where ``f`` may not be integrable:
    the singularities of :func:`.antiderivative.singularities` (floats
    among them replaced by exact guesses) and the poles guessed
    numerically. Whether ``f`` diverges there is for the local analysis
    to prove."""
    from .antiderivative import singularities
    facts: list[Boolean] = _listed(assumptions)
    if a.is_extended_real and b.is_extended_real:
        lower, upper = (a, b) if _is_true(gt(b, a), assumptions) else (b, a)
        if lower != -oo:
            facts.append(gt(x, lower))
        if upper != oo:
            facts.append(gt(upper, x))
    found = attempt(lambda: singularities(f, x, facts), _budget(0.05), native=True)
    candidates: list[Expr] = []
    for p in found or []:
        if p.has(x):
            continue
        if p.has(Float):
            # a root found numerically: an exact guess at its digits
            from sympy_extras.simplify.simplify import nsimplify
            point = p
            guess = attempt(lambda: nsimplify(point, (pi,)), _budget(0.02), native=True)
            if guess is None or guess.has(Float) or not guess.is_number:
                continue
            p = guess
        if p not in candidates:
            candidates.append(p)
    if found is None:
        for p in attempt(lambda: _pole_guesses(f, x, a, b), _budget(0.05), native=True) or []:
            if p not in candidates:
                candidates.append(p)
    inside = [p for p in candidates if _inside(p, a, b, assumptions)]
    # the numbers in increasing order (the order of singularities is that of
    # its sets), the others as found
    numbers = [(value.real, p) for p in inside if p.is_number
               for value in [reliable_complex(p, 15)] if value is not None and value.imag == 0]
    return [p for _, p in sorted(numbers, key=lambda pair: pair[0])] \
        + [p for p in inside if p not in [q for _, q in numbers]]


def _listed(assumptions: Assumptions) -> list[Boolean]:
    if assumptions is None:
        return []
    if isinstance(assumptions, (bool, Boolean)):
        return [to_boolean(assumptions)]
    return [to_boolean(statement) for statement in assumptions]


def _real_range(a: Expr, b: Expr, assumptions: Assumptions) -> bool:
    return all(end in (oo, -oo) or _is_true(element(end, Reals), assumptions) for end in (a, b))


def _points(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions) -> list[tuple[Expr, str, Expr]]:
    """The candidate points with the side from which the range reaches
    them and the direction of the range there: the infinite ends, the
    finite ends where ``f`` is not finite, then the singularities inside."""
    finite = a not in (oo, -oo) and b not in (oo, -oo)
    real = _real_range(a, b, assumptions)
    if not finite and not real:
        # a ray from a point which may not be real: not the real tail
        return []
    segment = finite and not real
    direction: Expr = S.One
    if segment:
        # a segment of the complex plane, x = a + t*(b - a) for 0 < t < 1
        direction = expand(b - a)
        if direction.is_number and direction.is_extended_real is True:
            direction = S.One if direction.is_extended_positive else S.NegativeOne
    lower, upper = a, b
    if a == oo or b == -oo or (finite and not segment and _is_true(gt(a, b), assumptions)):
        lower, upper = b, a
    if not segment and not (lower == -oo or upper == oo or _is_true(gt(upper, lower), assumptions)):
        # a real range whose orientation is not known: the sides are not known
        return []
    points: list[tuple[Expr, str, Expr]] = []
    if upper == oo:
        points.append((oo, '-', S.One))
    if lower == -oo:
        points.append((-oo, '+', S.One))
    if lower != -oo and not _finite_at(f, x, lower):
        points.append((lower, '+', direction))
    if upper != oo and not _finite_at(f, x, upper):
        points.append((upper, '-', direction))
    for p in _interior_points(f, x, lower, upper, assumptions):
        points.extend([(p, '+', direction), (p, '-', direction)])
    return points


def _collect(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions, first: bool) -> list[Divergence]:
    """The proofs found point by point, within half the time limit; with
    ``first``, up to the first one without a condition."""
    if a == b or f == S.Zero:
        return []
    found: list[Divergence] = []
    started = clock()
    total = _budget(0.5)
    for point, side, direction in _points(f, x, a, b, assumptions):
        if total is not None and clock() - started > total:
            break
        verdict = local_divergence(f, x, point, side, assumptions, direction)
        if verdict is None:
            continue
        found.append(verdict)
        if first and isinstance(verdict.condition, BooleanTrue):
            break
    return found


def divergences(f: ExprLike, limits: tuple[Symbol, ExprLike, ExprLike],
                assumptions: Assumptions = None) -> list[Divergence]:
    """The proofs found that ``Integral(f, limits)`` diverges, one for each
    point of the range at which it diverges (see the module docstring),
    each with the condition on the parameters under which it holds.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.divergence import divergences
    >>> x = symbols('x')
    >>> [(d.point, d.side) for d in divergences(1/((x - 1)*(x - 2)), (x, 0, 3))]
    [(1, '+'), (1, '-'), (2, '+'), (2, '-')]
    """
    return _collect(to_expr(f), limits[0], to_expr(limits[1]), to_expr(limits[2]), assumptions, False)


def integral_divergence(f: ExprLike, limits: tuple[Symbol, ExprLike, ExprLike],
                        assumptions: Assumptions = None) -> Optional[Divergence]:
    """A proof that ``Integral(f, limits)`` diverges under the assumptions,
    or ``None`` (it converges, or no proof was found).

    The verdict returned holds without a condition where one is found;
    otherwise it is the first one found, whose ``condition`` says where it
    holds (``a*sin(x) + b*cos(x)`` over ``(0, oo)`` diverges unless ``a =
    b = 0``); :func:`divergence_condition` joins the conditions of all the
    points.

    >>> from sympy_extras.core import symbols, oo, I
    >>> from sympy_extras.functions import exp, log, sin, cosh
    >>> from sympy_extras.integrals.divergence import integral_divergence
    >>> x, v = symbols('x v')
    >>> integral_divergence(log(x)**2, (x, -oo, oo)).kind
    growth
    >>> integral_divergence(exp(I*x)*sin(x)/x, (x, -oo, oo)).point
    oo
    >>> integral_divergence(exp(-v*x)*cosh(7*x), (x, 0, oo)).condition
    re(v) <= 7
    >>> integral_divergence(exp(-v*x)*cosh(7*x), (x, 0, oo), [v > 7]) is None
    True
    """
    found = _collect(to_expr(f), limits[0], to_expr(limits[1]), to_expr(limits[2]), assumptions, True)
    for verdict in found:
        if isinstance(verdict.condition, BooleanTrue):
            return verdict
    return found[0] if found else None


def divergence_condition(f: ExprLike, limits: tuple[Symbol, ExprLike, ExprLike],
                         assumptions: Assumptions = None) -> Boolean:
    """The statement on the parameters under which ``Integral(f, limits)``
    is proved to diverge: the disjunction of the conditions of
    :func:`divergences` (``false`` when none is found; the integral may
    diverge elsewhere too).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import sin, cos
    >>> from sympy_extras.integrals.divergence import divergence_condition
    >>> x, a, b = symbols('x a b')
    >>> divergence_condition(a*sin(5*x) + b*cos(7*x), (x, -oo, 1))
    Ne(a, 0) | Ne(b, 0)
    """
    found = divergences(f, limits, assumptions)
    return or_(*[verdict.condition for verdict in found])
