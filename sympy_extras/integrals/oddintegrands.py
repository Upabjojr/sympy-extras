r"""Odd rational integrands over a range symmetric about 0.

For an odd integrand, `f(-x) = -f(x)`, over `(-c, c)` or `(-\infty,
\infty)`, the integral is `0` wherever it converges: the two halves are
mirror images of each other, `\int_{-c}^0 f = -\int_0^c f`, and converge
or diverge together. It converges when both halves converge separately
(an integral which diverges on both sides of a pole, `x/(x^2 - 1)` over
the real line, is not its principal value `0`: it is left unevaluated).

For a rational integrand `f = p/q` (common factors cancelled) the
condition of convergence is exact: `q` has no zero on the closed range
(a pole of a rational function is never integrable) and, over the real
line, `\deg q - \deg p \ge 2`, the leading coefficient of `q` not zero.
Since `f` is odd and `p`, `q` are coprime, `q(-x) = \pm q(x)`: an odd `q`
vanishes at `0`, inside the range (the integral diverges for every value
of the parameters, and nothing is returned), and an even one is `Q(x^2)`,
whose zeros on the range are the roots `y` of `Q` in `[0, c^2]` (in
`[0, \infty)` for the line). With parameters in the coefficients, written
as polynomials in symbols (each constant which is not a polynomial in
symbols, ``sin(a)``, ``sqrt(b)``, being one: the placeholders of
:mod:`.residues`), every symbol `g` which is not known to be real is
`u + i v` with real `u` and `v`, `Q = 0` is the pair of real equations
`\operatorname{Re} Q = \operatorname{Im} Q = 0`, and the quantifier
elimination of :mod:`sympy_extras.polys.cad.qe` turns `\exists y`
(`0 \le y \le c^2`, `Q(y) = 0`) into a formula in the `u` and `v`; the
integral converges where it fails, written with `\operatorname{re} g`
and `\operatorname{im} g`. The formula holds for every value of the
symbols, so the relations between them (``sin(a)`` and ``cos(a)`` are
taken as independent) do not matter.

For ``-2*x*sin(a)/((x**2 - 2*x*sin(a) + 1)*(x**2 + 2*x*sin(a) + 1))`` over
the real line, `Q = y^2 + (2 - 4 s^2) y + 1` with `s = \sin a = u + i v`
has a root in `[0, \infty)` exactly when `v = 0` and `u^2 \ge 1`: the
integral is `0` unless `\sin a` is real with `|\sin a| \ge 1` (`a` on
the lines `\operatorname{Re} a = \pi/2 + k\pi`), where a pole lies on the
real line; at `\sin a = 0` the integrand vanishes.

The rule is not applied (``None``) to other integrands, nor when the
quantifier elimination does not end within its time limit or the
coefficients are not of the form above: the convergence is then left
undecided and the other methods take the integral.

The module is native: SymPy is not imported.

Examples
========

>>> from sympy_extras.core import symbols, oo
>>> from sympy_extras.integrals.oddintegrands import odd_rational_integral
>>> x, b = symbols('x b')
>>> odd_rational_integral(x/(x**4 + 1), x, -oo, oo)
ConditionalValue(0)
>>> odd_rational_integral(x/(x**4 + b), x, -oo, oo)
ConditionalValue(0, (re(b) > 0) | Ne(im(b), 0))
>>> odd_rational_integral(x/(x**2 + 1), x, -oo, oo) is None
True
"""
from __future__ import annotations

from typing import Final, Optional

from sympy_extras._timeout import attempt
from sympy_extras.assumptions.ask import Assumptions, ask
from sympy_extras.assumptions.facts import element
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import expand
from sympy_extras.core.mul import Mul
from sympy_extras.core.logic import And, Boolean, BooleanAtom, Not, Or, and_, false, not_, or_, to_boolean
from sympy_extras.core.numbers import I, Infinity, NegativeInfinity, Rational, nan, zoo
from sympy_extras.core.relational import Relational, eq, ge, le, ne
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import Im, Re, im, re
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import cancel
from sympy_extras.sets.sets import Reals
from sympy_extras.settings import settings

from .conditions import ConditionalValue, decide
from .residues import _coefficients, _Placeholders

__all__ = ['odd_rational_integral']

#: the share of the time limit of the settings given to the quantifier elimination
_QE_SHARE: Final = 8


def _qe_budget() -> Optional[float]:
    return None if settings.timeout is None else settings.timeout / _QE_SHARE


def _symmetric_end(a: Expr, b: Expr, assumptions: Assumptions) -> Optional[Expr]:
    """``c`` (``oo`` for the line) when the range ``(a, b)`` is ``(-c, c)``
    or ``(c, -c)`` with a real ``c``; ``None`` otherwise."""
    if isinstance(a, NegativeInfinity) and isinstance(b, Infinity):
        return b
    if isinstance(a, (Infinity, NegativeInfinity)) or isinstance(b, (Infinity, NegativeInfinity)):
        return None
    if a.has(nan, zoo) or b.has(nan, zoo) or expand(a + b) != 0 or b == 0:
        return None
    if b.is_extended_real is True or ask(element(b, Reals), assumptions) is True:
        return b
    return None


def _reflected(e: Expr, x: Symbol) -> Expr:
    return expand(as_expr(e._xreplace_evaluated({x: -x})))


def _negated(formula: Boolean) -> Boolean:
    """The negation of a formula of relations, pushed down to them."""
    if isinstance(formula, BooleanAtom):
        return not_(formula)
    if isinstance(formula, Relational):
        return formula.negated
    if isinstance(formula, And):
        return or_(*[_negated(to_boolean(arg)) for arg in formula.args])
    if isinstance(formula, Or):
        return and_(*[_negated(to_boolean(arg)) for arg in formula.args])
    if isinstance(formula, Not):
        return to_boolean(formula.args[0])
    return not_(formula)


def _real_and_imaginary(e: Expr, variables: list[Dummy]) -> Optional[tuple[Expr, Expr]]:
    """The real and imaginary parts of a polynomial in real ``variables``
    with Gaussian rational coefficients; ``None`` for other coefficients."""
    real: list[Expr] = []
    imaginary: list[Expr] = []
    for term in Add.make_args(expand(e)):
        if term == 0:
            continue
        coefficient: Expr = S.One
        monomial: Expr = S.One
        for factor_ in Mul.make_args(term):
            if factor_.is_number:
                coefficient = coefficient * factor_
            elif factor_.free_symbols <= set(variables):
                monomial = monomial * factor_
            else:
                return None
        real_part, imaginary_part = re(coefficient), im(coefficient)
        if not isinstance(real_part, Rational) or not isinstance(imaginary_part, Rational):
            return None
        real.append(real_part * monomial)
        imaginary.append(imaginary_part * monomial)
    return add(*real), add(*imaginary)


def odd_rational_integral(f: Expr, x: Symbol, a: Expr, b: Expr,
                          assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``0`` with the exact condition under which ``Integral(f, (x, a, b))``
    converges, for a rational integrand ``f`` odd in ``x`` over ``(-c, c)``
    (``c`` real) or the real line; ``None`` when the rule does not apply,
    the integral diverges for every value of the parameters (a pole at
    ``0``, or the degrees), or the condition is not found. See the module
    documentation.

    Examples
    ========

    >>> from sympy_extras.core import symbols, oo, Integer
    >>> from sympy_extras.functions import sin
    >>> from sympy_extras.integrals.oddintegrands import odd_rational_integral
    >>> x, a, b = symbols('x a b')
    >>> odd_rational_integral(x**3/(x**2 + b), x, Integer(-1), Integer(1))
    ConditionalValue(0, (re(b) > 0) | (re(b) < -1) | Ne(im(b), 0))
    >>> odd_rational_integral(x*sin(a)/(x**4 + 1), x, -oo, oo)
    ConditionalValue(0)
    """
    if a.has(x) or b.has(x) or not f.has(x) or f.is_rational_function(x) is not True:
        return None
    c = _symmetric_end(a, b, assumptions)
    if c is None:
        return None
    hidden = _Placeholders(x, gaussian=True)
    try:
        reduced = cancel(hidden.hide(f))
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError):
        return None
    p, q = reduced.as_numer_denom()
    if p == 0 or not q.has(x) and not p.has(x):
        return None
    # odd: p(-x) q(x) = -p(x) q(-x)
    if expand(_reflected(p, x) * q + p * _reflected(q, x)) != 0:
        return None
    if expand(_reflected(q, x) - q) != 0:
        # q odd (or the common factors not all cancelled): a pole at 0
        return None
    p_coefficients, q_coefficients = _coefficients(p, x), _coefficients(q, x)
    if p_coefficients is None or q_coefficients is None or not q_coefficients:
        return None
    degree_p, degree_q = max(p_coefficients, default=-1), max(q_coefficients)
    infinite = isinstance(c, Infinity)
    if infinite and degree_q - degree_p < 2:
        return None
    y = Dummy('y', real=True)
    Q = add(*[coefficient * y**(degree // 2) for degree, coefficient in q_coefficients.items()])
    bound: Optional[Expr] = None if infinite else expand(hidden.hide(c)**2)
    generators = sorted((Q.free_symbols | (set() if bound is None else bound.free_symbols)) - {y},
                        key=lambda s: s.name)
    real_variables: list[Dummy] = []
    rule: dict[Basic, Basic] = {}
    back: dict[Basic, Basic] = {}
    for g in generators:
        original = as_expr(hidden.back.get(g, g))
        u = Dummy('u', real=True)
        real_variables.append(u)
        if original.is_extended_real is True or ask(element(original, Reals), assumptions) is True:
            rule[g] = u
            back[u] = original
            continue
        if bound is not None and g in bound.free_symbols:
            # (the end of the range is real, its symbols are taken as such)
            return None
        v = Dummy('v', real=True)
        real_variables.append(v)
        rule[g] = u + I * v
        back[u], back[v] = Re(original), Im(original)
    parts = _real_and_imaginary(as_expr(Q._xreplace_evaluated(rule)), [y] + real_variables)
    if parts is None:
        return None
    statements: list[Boolean] = [ge(y, 0)]
    if bound is not None:
        bound_parts = _real_and_imaginary(as_expr(bound._xreplace_evaluated(rule)), real_variables)
        if bound_parts is None or bound_parts[1] != 0:
            return None
        statements.append(le(y, bound_parts[0]))
    statements += [eq(part, 0) for part in parts if part != 0]
    from sympy_extras.polys.cad.qe import quantifier_elimination
    formula = and_(*statements)
    free = [u for u in real_variables if formula.has(u)]
    try:
        pole = attempt(lambda: quantifier_elimination(formula, [('exists', y)], free=free), _qe_budget(),
                       native=True)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    if pole is None:
        return None
    converges = _negated(pole)
    if converges == false:
        return None
    condition = to_boolean(converges._xreplace_evaluated(back)) if back else converges
    leading = as_expr(hidden.restore(q_coefficients[degree_q]))
    if leading.free_symbols:
        condition = and_(condition, ne(leading, S.Zero))
    decided = decide(condition, assumptions)
    if decided is None:
        return None
    return ConditionalValue(S.Zero, decided)
