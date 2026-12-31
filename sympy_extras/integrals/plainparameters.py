r"""Definite integrals with plain (complex) parameters, under the exact
conditions of convergence.

A *plain* parameter is one which is not known to be real: it ranges over
the complex numbers, and the condition under which an integral converges
is a region of the complex parameters, typically a half-plane
`\operatorname{Re} v > 7`. The methods of :mod:`.definite` work on real
parameters and give their conditions as they come out of the Mellin
strips and the theorems on G-functions (``Abs(arg(v - 7)) < pi/2``,
``I*v > -1`` for a strip `\operatorname{Re}(i v) > -1`, sufficient conditions
in a region of the real parameters, or no value at all for a complex
parameter). This module has three rules which give the value together
with the region where the integral converges absolutely, written with
``re`` and ``im`` of the parameters:

1. **Exponential polynomials** over `(0, \infty)`: a sum of terms
   `C x^\alpha \log^m x\, e^{\beta x}` (``sinh``, ``cosh``, ``sin`` and
   ``cos`` of linear arguments rewritten as exponentials, ``log(a*x)`` as
   ``log(a) + log(x)``, which holds for `x > 0`), the Laplace transforms
   of Maxima's tests:

   .. math::

       \int_0^\infty x^\alpha e^{\beta x}\, dx = \Gamma(\alpha + 1)
       (-\beta)^{-\alpha - 1}, \qquad \operatorname{Re} \beta < 0,\
       \operatorname{Re} \alpha > -1,

   with the principal power (both sides are analytic in `\alpha` and
   `\beta` on that region and agree for real values), and its `m`-th
   derivative in `\alpha` for a factor `\log^m x`. At infinity the terms
   cannot cancel (exponentials of distinct rates are linearly independent
   with polynomial coefficients, and the mean of the square of an
   almost periodic sum is the sum of the squares of its amplitudes): the
   integral converges absolutely exactly when every
   `\operatorname{Re} \beta < 0`. At `0` the terms whose exponents differ
   by integers are expanded together, and the condition is that on the
   first power with a nonzero coefficient
   (`(e^{-a x} - e^{-b x})/x` converges at `0`), the value being the limit
   of the sum at the poles of the gamma functions which cancel. Over
   `(c, \infty)` and `(-\infty, c)` the same for a polynomial times
   exponentials, by the shift `x = c \pm y`; over `(c, \infty)` with
   `c > 0` and no logarithm, `\int_c^\infty x^\alpha e^{\beta x} dx =
   (-\beta)^{-\alpha - 1} \Gamma(\alpha + 1, -\beta c)` (the incomplete
   gamma function is entire in `\alpha` and analytic in `\beta` off its
   cut, which `\operatorname{Re} \beta < 0` avoids). An exponential of
   ``log(x)`` is a power. Exponentials of exponentials,
   ``exp(-a*exp(u) - v*u)`` over `(c, \infty)` or the real line, are taken
   by `w = e^u` to a sum of this kind over `(e^c, \infty)` or `(0, \infty)`.

2. **Gaussians** `P(x) e^{-A x^2 + B x + C}` with a polynomial `P` over
   `(c, \infty)`, `(-\infty, c)` and the real line (sums of them, ``sin``,
   ``cos``, ``sinh`` and ``cosh`` of linear arguments as exponentials,
   each exponent on its own): completing the
   square, `x_0 = B/(2A)`,

   .. math::

       \int_z^\infty y^n e^{-A y^2} dy = \frac{z^{n-1} e^{-A z^2}}{2A} +
       \frac{n-1}{2A} \int_z^\infty y^{n-2} e^{-A y^2} dy, \qquad
       \int_z^\infty e^{-A y^2} dy = \frac{\sqrt\pi}{2\sqrt A}
       \operatorname{erfc}(\sqrt A z),

   at `z = c - x_0` for the Taylor coefficients of `P` at `x_0`, all
   entire in `z` and analytic in `A` for `\operatorname{Re} A > 0`, which is
   the condition of convergence (with the principal square root).

3. **Continuation from real values**: an integrand
   `h(x) \exp(\sum_j p_j g_j(x))` in which the plain parameters `p_j`
   occur only linearly in one exponent, with `g_j` real and `h` of one sign
   on the range. With `p_j = \sigma_j q_j`, `q_j > 0` (the sign
   `\sigma_j` makes the exponent decay where `g_j` grows), the integral is
   computed for positive `q_j` by the other methods: a value `F(q)` under
   a condition which is a conjunction of linear inequalities in the `q_j`,
   a convex open set `R`. Since `|h \exp(\sum_j p_j g_j)|` is the
   integrand at the real point `\operatorname{Re} q`, the integral
   converges absolutely on the tube `T = \{q : \operatorname{Re} q \in R\}`
   and is analytic there (dominated convergence on compact sets, by the
   convexity of the exponential); when `F` is proved analytic on `T` (each
   function of a branch cut has an argument whose real part is positive
   on `T`, each denominator has no zero in `T`), the identity theorem
   gives `I = F` on the whole tube, which is connected, from their
   agreement on `R`. ``exp(-t*cosh(x))`` over `(0, \infty)` is
   ``besselk(0, t)`` for `\operatorname{Re} t > 0` from the value for
   `t > 0`. The tube lies in the orthant of the signs of decay, and the
   region where the integral converges may be larger: this rule is tried
   after the other methods of :mod:`.definite`, when they have no value.

The conditions of rules 1 and 2 are those of absolute convergence (rule
3 gives a region where the integral converges) and are open: on their
boundary, where an integral may converge conditionally (``exp(-t*cosh(x))``
for an imaginary `t`), the integral is left unevaluated; at the isolated
values of the parameters where a coefficient vanishes the region may be
larger than the one given. See ``docs/conventions.md``. The rules apply
only when a plain parameter occurs in the exponents (otherwise the methods
of :mod:`.definite` decide the cases of the real parameters) and return
``None`` for any other integrand.

The module is native: SymPy is not imported.

Examples
========

>>> from sympy_extras.core import symbols, oo
>>> from sympy_extras.functions import exp, cosh, log
>>> from sympy_extras.integrals.plainparameters import exponential_polynomial_integral, gaussian_integral
>>> u, v, x, mu = symbols('u v x mu')
>>> exponential_polynomial_integral(exp(-u*v)*cosh(7*u), u, 0, oo)
ConditionalValue(v/(v**2 - 49), re(v) > 7)
>>> exponential_polynomial_integral(exp(-u*v)*log(u), u, 0, oo)
ConditionalValue(-(log(v) + EulerGamma)/v, re(v) > 0)
>>> gaussian_integral(exp(-(x - mu)**2), x, -oo, oo)
ConditionalValue(sqrt(pi))
"""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Final, Optional, Sequence

import mpmath

from sympy_extras._timeout import attempt
from sympy_extras.assumptions.ask import Assumptions, ask
from sympy_extras.assumptions.facts import element
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import to_float
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.exprtools import factor_terms
from sympy_extras.core.function import count_ops, diff, expand
from sympy_extras.core.limits import Limit, limit
from sympy_extras.core.logic import And, Boolean, BooleanFalse, BooleanTrue, and_, false, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer, Rational, nan, oo, pi, zoo
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.relational import Gt, Lt, Relational, gt, lt
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.combinatorial.factorials import factorial
from sympy_extras.functions.elementary.complexes import Im, Re, re
from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.elementary.trigonometric import Cos, Sin
from sympy_extras.functions.special.bessel import BesselI, BesselJ, BesselK, BesselY
from sympy_extras.functions.special.error_functions import Erf, Erfc, Erfi, Expint, erf
from sympy_extras.functions.special.gamma_functions import Gamma, LowerGamma, PolyGamma, UpperGamma, gamma, uppergamma
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, cancel, factor_list
from sympy_extras.sets.sets import Reals
from sympy_extras.settings import settings

from .conditions import ConditionalValue, _real_part, decide
from .integral import Integral

__all__ = ['plain_parameters', 'positive_real_parts', 'exponential_polynomial_integral', 'gaussian_integral',
           'exponential_substitution_integral', 'analytic_on_tube', 'continued_integral', 'plain_parameter_integral',
           'continued_plain_integral', 'divergent_exponential_polynomial']

#: the errors of the polynomial and evaluation routines on an expression
#: they cannot take
_FAILURES: Final = (BasePolynomialError, ValueError, TypeError, NotImplementedError, ZeroDivisionError,
                    ArithmeticError)
#: the most powers of ``x`` beyond the lowest one of a class of terms
#: which are looked at for a nonzero coefficient at 0
_MAX_ORDER: Final = 8
#: the largest degree of the polynomial factor of a Gaussian
_MAX_DEGREE: Final = 8
#: a linear inequality ``sum(c*X) + c0 > 0`` on real atoms ``X`` (``re(p)``,
#: ``im(p)``, a real symbol)
Linear = tuple[dict[Expr, Rational], Rational]
#: an integral computed by the other methods: integrand, variable, ends,
#: assumptions
Integrator = Callable[[Expr, Symbol, Expr, Expr, Assumptions], Optional[ConditionalValue]]


def _items(assumptions: Assumptions) -> list[Boolean]:
    if assumptions is None:
        return []
    if isinstance(assumptions, (Boolean, bool)):
        return [true if assumptions is True else false if assumptions is False else assumptions]
    found: list[Boolean] = []
    for item in assumptions:
        found.append(true if item is True else false if item is False else item if isinstance(item, Boolean)
                     else true)
    return found


def _is_real(e: Expr, assumptions: Assumptions) -> bool:
    return e.is_extended_real is True or ask(element(e, Reals), assumptions) is True


def plain_parameters(e: Expr, x: Symbol, assumptions: Assumptions = None) -> list[Symbol]:
    """The symbols of ``e`` other than ``x`` which are not known to be
    real, by their flags or under the assumptions, sorted by name.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.plainparameters import plain_parameters
    >>> x, a, b = symbols('x a b')
    >>> plain_parameters(a*x + b, x, b > 0)
    [a]
    """
    found: list[Symbol] = []
    for p in sorted(e.free_symbols - {x}, key=lambda s: s.name):
        if isinstance(p, Symbol) and not _is_real(p, assumptions):
            found.append(p)
    return found


# -- conditions -------------------------------------------------------------

def _is_atom(e: Expr) -> bool:
    """A real variable of a linear form: ``re(p)``, ``im(p)`` of a symbol,
    or a symbol (which ``re`` gave back: a real one)."""
    if isinstance(e, (Re, Im)):
        return isinstance(e.args[0], Symbol)
    return isinstance(e, Symbol)


def _rational(e: Expr) -> Rational:
    """``e``, a rational number by construction."""
    if not isinstance(e, Rational):
        raise TypeError("expected a rational number, got %s" % (e,))
    return e


def _integer(e: Expr) -> Optional[int]:
    e_ = expand(e)
    return int(e_.p) if isinstance(e_, Integer) else None


def _size(e: Basic) -> int:
    n = count_ops(e, visual=False)
    return int(n.p) if isinstance(n, Integer) else 0


def _linear_form(r: Expr) -> Optional[Linear]:
    """``r`` as ``sum(c*X) + c0`` with rational ``c`` and real atoms
    ``X``, or ``None``."""
    coefficients: dict[Expr, Rational] = {}
    constant: Rational = Integer(0)
    for term in Add.make_args(expand(r)):
        term_ = as_expr(term)
        if isinstance(term_, Rational):
            constant = _rational(add(constant, term_))
            continue
        c, rest = term_.as_coeff_Mul()
        if not isinstance(c, Rational) or not _is_atom(rest):
            return None
        coefficients[rest] = _rational(add(coefficients.get(rest, Integer(0)), c))
    return {atom: c for atom, c in coefficients.items() if c != 0}, constant


def _atom_key(atom: Expr) -> tuple[int, str]:
    if isinstance(atom, Re):
        return (0, str(atom.args[0]))
    if isinstance(atom, Im):
        return (2, str(atom.args[0]))
    return (1, str(atom))


def _normalized(form: Linear) -> Linear:
    """The form divided by the largest absolute value of its coefficients
    (the same half-space compares equal)."""
    coefficients, constant = form
    if not coefficients:
        return form
    largest = max(Fraction(abs(int(c.p)), int(c.q)) for c in coefficients.values())
    scale = Rational(largest.numerator, largest.denominator)
    return {atom: _rational(c / scale) for atom, c in coefficients.items()}, _rational(constant / scale)


def _written(form: Linear, counts: dict[Expr, int]) -> Boolean:
    """``sum(c*X) + c0 > 0`` with one atom alone on the left: the one with
    a positive coefficient which occurs in the most conditions."""
    coefficients, constant = form
    if not coefficients:
        return true if constant > 0 else false
    atoms = sorted(coefficients, key=lambda atom: (coefficients[atom].p < 0, -counts.get(atom, 0),
                                                    abs(coefficients[atom].p / coefficients[atom].q), _atom_key(atom)))
    lead = atoms[0]
    c = coefficients[lead]
    rest = add(*[mul(coefficients[atom], atom) for atom in atoms[1:]], constant)
    bound = expand(mul(Integer(-1), rest) / c)
    return gt(lead, bound) if c > 0 else lt(lead, bound)


def _primitive(e: Expr) -> Expr:
    """``e`` without a positive rational factor."""
    c, rest = e.as_coeff_Mul()
    if isinstance(c, Rational) and c > 0:
        return rest
    return e


def _dummies(forms: Sequence[Linear]) -> tuple[dict[Expr, Dummy], dict[Basic, Basic]]:
    atoms: dict[Expr, Dummy] = {}
    for coefficients, _ in forms:
        for atom in coefficients:
            if atom not in atoms:
                atoms[atom] = Dummy('r', real=True)
    return atoms, {d: atom for atom, d in atoms.items()}


def _relation(form: Linear, atoms: dict[Expr, Dummy]) -> Boolean:
    coefficients, constant = form
    return gt(add(*[mul(c, atoms[atom]) for atom, c in coefficients.items()], constant), 0)


def positive_real_parts(expressions: Sequence[Expr], assumptions: Assumptions = None) -> Boolean:
    """The conjunction of ``re(e) > 0`` for the expressions ``e``, the real
    parts taken with the parameters the assumptions make real, the
    conditions which are linear in the real and imaginary parts written
    with one of them alone on a side, without repetitions and without
    those which follow from the others.

    >>> from sympy_extras.core import symbols, I
    >>> from sympy_extras.integrals.plainparameters import positive_real_parts
    >>> s, a, v = symbols('s a v')
    >>> positive_real_parts([s - 2*a, s, s + 2*a])
    (re(s) > -2*re(a)) & (re(s) > 2*re(a))
    >>> positive_real_parts([I*v + 1])
    im(v) < 1
    """
    forms: list[Linear] = []
    others: list[Boolean] = []
    for e in expressions:
        e_ = _primitive(expand(e))
        r = _real_part(e_, assumptions)
        form = _linear_form(r)
        if form is not None:
            normalized = _normalized(form)
            if not normalized[0]:
                if normalized[1] > 0:
                    continue
                return false
            if normalized not in forms:
                forms.append(normalized)
            continue
        if _size(r) <= _size(e_) + 2:
            statement = gt(r, 0)
        else:
            # (re(1/n) > -1 rather than re(1/n + 1) > 0, and the real
            # part unevaluated: re(n)/(re(n)**2 + im(n)**2) > -1 is longer)
            constant, moving = e_.as_independent(*e_.free_symbols, as_Add=True)
            statement = gt(Re(moving), mul(Integer(-1), constant)) if constant.is_extended_real is True \
                else gt(Re(e_), 0)
        if isinstance(statement, BooleanFalse):
            return false
        if not isinstance(statement, BooleanTrue) and statement not in others:
            others.append(statement)
    if len(forms) > 1:
        atoms, _ = _dummies(forms)
        kept = list(forms)
        for form in forms:
            rest = [other for other in kept if other is not form]
            if not rest:
                break
            query = _relation(form, atoms)
            known = [_relation(other, atoms) for other in rest]
            if attempt(lambda: ask(query, known), 2.0, native=True) is True:
                kept = rest
        forms = kept
    counts: dict[Expr, int] = {}
    for coefficients, _ in forms:
        for atom in coefficients:
            counts[atom] = counts.get(atom, 0) + 1
    return and_(*[_written(form, counts) for form in forms], *others)


# -- exponential polynomials ------------------------------------------------

class _Term:
    """``coefficient * x**alpha * log(x)**logs * exp(rate*x)``."""

    __slots__ = ('coefficient', 'alpha', 'logs', 'rate')

    def __init__(self, coefficient: Expr, alpha: Expr, logs: int, rate: Expr) -> None:
        self.coefficient: Final[Expr] = coefficient
        self.alpha: Final[Expr] = alpha
        self.logs: Final[int] = logs
        self.rate: Final[Expr] = rate


def _affine(e: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(slope, intercept)`` of ``e`` affine in ``x``, or ``None``."""
    slope = diff(e, x)
    if slope.has(x):
        return None
    intercept = expand(e - slope * x)
    if intercept.has(x):
        return None
    return slope, intercept


def _exponent_parts(e: Expr, x: Symbol) -> Optional[tuple[Expr, Expr, Expr]]:
    """``e = kappa*x + lam*log(x) + gamma`` (``exp(e)`` is
    ``x**lam*exp(gamma)*exp(kappa*x)`` for ``x > 0``): ``(kappa, lam,
    gamma)``, or ``None``."""
    kappa: Expr = S.Zero
    lam: Expr = S.Zero
    gamma_: Expr = S.Zero
    for term_ in Add.make_args(expand(e)):
        term = as_expr(term_)
        if not term.has(x):
            gamma_ = add(gamma_, term)
            continue
        c, rest = term.as_independent(x, as_Add=False)
        if rest == x:
            kappa = add(kappa, c)
        elif isinstance(rest, Log) and rest.args[0] == x:
            lam = add(lam, c)
        else:
            return None
    return kappa, lam, gamma_


def _term(term: Expr, x: Symbol) -> Optional[_Term]:
    coefficient: Expr = S.One
    alpha: Expr = S.Zero
    rate: Expr = S.Zero
    logs = 0
    for factor_ in Mul.make_args(term):
        factor = as_expr(factor_)
        if not factor.has(x):
            coefficient = mul(coefficient, factor)
        elif factor == x:
            alpha = add(alpha, 1)
        elif isinstance(factor, Exp):
            parts = _exponent_parts(as_expr(factor.args[0]), x)
            if parts is None:
                return None
            rate, alpha = add(rate, parts[0]), add(alpha, parts[1])
            coefficient = mul(coefficient, exp(parts[2]))
        elif isinstance(factor, Log) and factor.args[0] == x:
            logs += 1
        elif isinstance(factor, Pow):
            base, exponent = factor.base, factor.exp
            if base == x and not exponent.has(x):
                alpha = add(alpha, exponent)
            elif isinstance(base, Exp) and isinstance(exponent, Integer):
                found = _affine(as_expr(base.args[0]), x)
                if found is None:
                    return None
                rate = add(rate, mul(exponent, found[0]))
                coefficient = mul(coefficient, exp(mul(exponent, found[1])))
            elif isinstance(base, Log) and base.args[0] == x and isinstance(exponent, Integer) and exponent.p > 0:
                logs += int(exponent.p)
            else:
                return None
        else:
            return None
    return _Term(coefficient, expand(alpha), logs, expand(rate))


_REWRITTEN: Final = (Sinh, Cosh, Sin, Cos)


def _exponential_terms(f: Expr, x: Symbol) -> Optional[list[_Term]]:
    """``f`` as a sum of terms ``C*x**alpha*log(x)**m*exp(beta*x)`` with
    distinct ``(alpha, beta, m)`` and nonzero ``C``, for a positive ``x``;
    ``None`` when it is not of that form."""
    def rewritten(node: Basic) -> bool:
        return isinstance(node, _REWRITTEN) and node.has(x) and _affine(as_expr(node.args[0]), x) is not None

    try:
        g = expand(as_expr(f.replace(rewritten, lambda node: as_expr(node).rewrite(Exp))))
    except _FAILURES:
        return None
    merged: dict[tuple[Expr, Expr, int], Expr] = {}
    for term in Add.make_args(g):
        parsed = _term(as_expr(term), x)
        if parsed is None:
            return None
        key = (parsed.alpha, parsed.rate, parsed.logs)
        merged[key] = add(merged.get(key, S.Zero), parsed.coefficient)
    terms: list[_Term] = []
    for (alpha, rate, logs), coefficient in merged.items():
        c = expand(coefficient)
        if c == 0:
            continue
        terms.append(_Term(c, alpha, logs, rate))
    return terms


def _vanishes(e: Expr) -> bool:
    if expand(e) == 0:
        return True
    try:
        return cancel(e) == 0
    except _FAILURES:
        return False


def _classes(terms: Sequence[_Term]) -> list[tuple[Expr, list[tuple[_Term, int]]]]:
    """The terms in classes of exponents which differ by integers: the
    lowest exponent of each and its terms with their offsets."""
    classes: list[list[_Term]] = []
    for term in terms:
        for group in classes:
            if isinstance(expand(term.alpha - group[0].alpha), Integer):
                group.append(term)
                break
        else:
            classes.append([term])
    found: list[tuple[Expr, list[tuple[_Term, int]]]] = []
    for group in classes:
        offsets = [_integer(term.alpha - group[0].alpha) for term in group]
        lowest = min(o for o in offsets if o is not None)
        base = expand(group[0].alpha + lowest)
        found.append((base, [(term, offset - lowest) for term, offset in zip(group, offsets) if offset is not None]))
    return found


def _leading_order(members: Sequence[tuple[_Term, int]]) -> Optional[int]:
    """The first ``j`` at which the expansion at ``0`` of the terms of a
    class has a nonzero coefficient of ``x**(alpha + j)*log(x)**m`` for
    some ``m``."""
    logs = sorted({term.logs for term, _ in members})
    for j in range(_MAX_ORDER):
        for m in logs:
            coefficient: Expr = S.Zero
            for term, offset in members:
                n = j - offset
                if term.logs == m and n >= 0:
                    coefficient = add(coefficient, mul(term.coefficient, term.rate**n / factorial(n)))
            if not _vanishes(coefficient):
                return j
    return None


def _term_value(term: _Term, alpha: Expr) -> Expr:
    """``Integral(x**alpha*log(x)**m*exp(beta*x), (x, 0, oo))`` times the
    coefficient: the ``m``-th derivative in ``alpha`` of
    ``gamma(alpha + 1)*(-beta)**(-alpha - 1)``."""
    w = expand(-term.rate)
    if term.logs == 0:
        return mul(term.coefficient, gamma(alpha + 1), w**(-alpha - 1))
    s = Dummy('s')
    e = mul(gamma(s + 1), w**(-s - 1))
    for _ in range(term.logs):
        e = diff(e, s)
    return mul(term.coefficient, e.subs(s, alpha))


def _at_pole(alpha: Expr) -> bool:
    """Whether ``gamma(alpha + 1)`` has a pole: ``alpha`` a negative
    integer."""
    return isinstance(alpha, Integer) and alpha.p < 0


def _class_value(members: Sequence[tuple[_Term, int]]) -> Optional[Expr]:
    """The integral of the terms of a class: their values summed, or the
    limit of the sum when some of them are at a pole of the gamma
    function which the others cancel."""
    if not any(_at_pole(term.alpha) for term, _ in members):
        return add(*[_term_value(term, term.alpha) for term, _ in members])
    epsilon = Dummy('epsilon')
    total = add(*[_term_value(term, term.alpha + epsilon) for term, _ in members])
    found = attempt(lambda: limit(total, epsilon, S.Zero), None if settings.timeout is None else settings.timeout / 8,
                    native=True)
    if found is None or found.has(Limit, nan, zoo, oo, -oo) or found.has(epsilon):
        return None
    return found


def _tidied(value: Expr, terms: Sequence[_Term]) -> Expr:
    """A rational value cancelled, another with its common factors
    pulled out."""
    try:
        if all(isinstance(term.alpha, Integer) and term.logs == 0 for term in terms):
            return cancel(value)
        return factor_terms(value)
    except _FAILURES:
        return value


def _real_end(end: Expr, assumptions: Assumptions) -> bool:
    return end.is_finite is True and _is_real(end, assumptions) and not end.has(Integral)


def _upper_tail_terms(terms: Sequence[_Term], c: Expr) -> Optional[tuple[Expr, list[Expr]]]:
    """The integral of the terms over ``(c, oo)``, ``c > 0``, as upper
    incomplete gamma functions, ``(-beta)**(-alpha - 1)*uppergamma(alpha +
    1, -beta*c)``, and the expressions with a positive real part under
    which it converges: the ``-beta``."""
    if any(term.logs for term in terms):
        return None
    total = add(*[mul(term.coefficient, expand(-term.rate)**(-term.alpha - 1),
                      uppergamma(term.alpha + 1, expand(-term.rate * c))) for term in terms])
    return total, [expand(-term.rate) for term in terms]


def exponential_polynomial_integral(f_: ExprLike, x: Symbol, a_: ExprLike, b_: ExprLike,
                                    assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(f, (x, a, b))`` for a sum of terms
    ``C*x**alpha*log(x)**m*exp(beta*x)`` over ``(0, oo)`` (over ``(c, oo)``
    with ``c > 0`` and ``m = 0`` in incomplete gamma functions; a
    polynomial times exponentials over ``(c, oo)`` and ``(-oo, c)``), with
    a plain parameter in some ``alpha`` or ``beta``: rule 1 of the module,
    under the exact condition of absolute convergence; ``None`` for
    another integrand.

    >>> from sympy_extras.core import symbols, oo
    >>> from sympy_extras.functions import exp, sinh
    >>> from sympy_extras.integrals.plainparameters import exponential_polynomial_integral
    >>> t, s, n = symbols('t s n')
    >>> exponential_polynomial_integral(exp(-s*t)*sinh(t)**3, t, 0, oo)
    ConditionalValue(6/(s**4 - 10*s**2 + 9), re(s) > 3)
    >>> exponential_polynomial_integral(t**(1/n)*exp(-s*t), t, 0, oo)
    ConditionalValue(s**(-1 - 1/n)*gamma(1 + 1/n), (re(s) > 0) & (re(1/n) > -1))
    """
    f, a, b = to_expr(f_), to_expr(a_), to_expr(b_)
    plain = set(plain_parameters(f, x, assumptions))
    if not plain:
        return None
    y = Dummy('y', positive=True)
    shifted = False
    tail = False
    if a == 0 and b == oo:
        g = f.subs(x, y)
    elif b == oo and _real_end(a, assumptions):
        g, shifted = expand(f.subs(x, a + y)), True
    elif a == -oo and _real_end(b, assumptions):
        g, shifted = expand(f.subs(x, b - y)), True
    else:
        return None
    terms = _exponential_terms(g, y)
    if shifted and (terms is None or any(not (isinstance(term.alpha, Integer) and term.alpha.p >= 0) or term.logs
                                         for term in terms)):
        # (powers of x - c which are no polynomial: over (c, oo) with c > 0,
        # the variable itself is positive and the tails are incomplete gamma
        # functions)
        terms = None
        if b == oo and (a.is_extended_positive is True or ask(a > 0, assumptions) is True):
            terms = _exponential_terms(f.subs(x, y), y)
            tail = True
    if not terms:
        return None
    if not any(term.alpha.free_symbols & plain or term.rate.free_symbols & plain for term in terms):
        return None
    expressions: list[Expr] = [expand(-term.rate) for term in terms]
    total: Expr = S.Zero
    if tail:
        found = _upper_tail_terms(terms, a)
        if found is None:
            return None
        total, expressions = found
    else:
        for alpha, members in _classes(terms):
            order = _leading_order(members)
            if order is None:
                return None
            expressions.append(expand(alpha + order + 1))
            value = _class_value(members)
            if value is None:
                return None
            total = add(total, value)
    condition = decide(positive_real_parts(expressions, assumptions), assumptions)
    if condition is None or condition is false or total.has(nan, zoo):
        return None
    return ConditionalValue(_tidied(total, terms), condition)


def _nested_exponential(f: Expr, x: Symbol) -> bool:
    """Whether an exponential of ``x`` has another one in its argument."""
    for node in f.atoms(Exp):
        if isinstance(node, Exp) and any(isinstance(inner, Exp) and inner.has(x) for inner in node.args[0].atoms(Exp)):
            return True
    return False


def exponential_substitution_integral(f_: ExprLike, x: Symbol, a_: ExprLike, b_: ExprLike,
                                      assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(f, (x, a, b))`` over ``(c, oo)`` or the real line for an
    integrand with exponentials of exponentials of ``x``: ``w = exp(x)``
    makes it ``f(log(w))/w`` over ``(exp(c), oo)`` or ``(0, oo)``, taken by
    :func:`exponential_polynomial_integral` (``exp(-a*exp(u) - v*u)`` is
    ``w**(-v - 1)*exp(-a*w)``); ``None`` otherwise.

    >>> from sympy_extras.core import symbols, oo
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.plainparameters import exponential_substitution_integral
    >>> u, a, v = symbols('u a v')
    >>> exponential_substitution_integral(exp(-a*exp(u))*exp(-u*v), u, 0, oo)
    ConditionalValue(a**v*uppergamma(-v, a), re(a) > 0)
    """
    f, a, b = to_expr(f_), to_expr(a_), to_expr(b_)
    if b != oo or not _nested_exponential(f, x) or not (a == -oo or _real_end(a, assumptions)):
        return None
    w = Dummy('w', positive=True)
    rewritten = f.replace(lambda node: isinstance(node, _REWRITTEN[:2]) and node.has(x),
                          lambda node: as_expr(node).rewrite(Exp))
    g = mul(as_expr(rewritten).subs(x, log(w)), 1 / w)
    if g.has(x):
        return None
    return exponential_polynomial_integral(g, w, S.Zero if a == -oo else exp(a), oo, assumptions)


def _sign_of_real_part(e: Expr) -> Optional[int]:
    """The sign of the real part of a number: ``1``, ``0``, ``-1``, or
    ``None`` when it is not decided."""
    r = re(e)
    if r.is_zero is True:
        return 0
    if r.is_extended_positive is True:
        return 1
    if r.is_extended_negative is True:
        return -1
    return None


def _diverges_at_infinity(terms: Sequence[_Term]) -> bool:
    """Whether a sum of terms with nonzero coefficients, merged by
    exponents, has no limit of its integral at infinity: a term which
    grows exponentially, a constant rate with a power ``x**alpha``,
    ``re(alpha) >= -1``, or an oscillation ``exp(I*w*x)`` with
    ``re(alpha) >= 0`` (exponentials of distinct rates are linearly
    independent, and the terms of the largest order of a rate cannot
    cancel)."""
    for term in terms:
        sign = _sign_of_real_part(term.rate)
        if sign == 1:
            return True
        if sign == 0:
            power = _sign_of_real_part(add(term.alpha, 1 if term.rate == 0 else 0))
            if power is not None and power >= 0:
                return True
    return False


def _diverges_at_zero(terms: Sequence[_Term]) -> bool:
    """Whether the integral of a sum of terms has no limit at ``0``: the
    first power with a nonzero coefficient of a class of exponents,
    ``x**(alpha + j)``, has ``re(alpha + j) <= -1`` (powers of distinct
    classes, or with distinct powers of the logarithm, cannot cancel)."""
    for alpha, members in _classes(terms):
        logs = sorted({term.logs for term, _ in members})
        for j in range(_MAX_ORDER):
            nonzero = False
            for m in logs:
                coefficient: Expr = S.Zero
                for term, offset in members:
                    n = j - offset
                    if term.logs == m and n >= 0:
                        coefficient = add(coefficient, mul(term.coefficient, term.rate**n / factorial(n)))
                zero = expand(coefficient).is_zero
                if zero is None:
                    return False
                nonzero = nonzero or zero is False
            if nonzero:
                sign = _sign_of_real_part(add(alpha, j + 1))
                if sign is not None and sign <= 0:
                    return True
                break
    return False


def divergent_exponential_polynomial(f_: ExprLike, x: Symbol, a_: ExprLike, b_: ExprLike) -> bool:
    """Whether ``Integral(f, (x, 0, oo))`` is proved to diverge, ``f`` a
    sum of terms ``C*x**alpha*log(x)**m*exp(beta*x)`` with numbers for
    all of them, at ``0`` or at infinity; ``False`` when it is not
    decided. :func:`.definite.definite_integral` skips such points among
    the candidates of the cases of a value of rule 1, which converges
    exactly where its condition holds.

    >>> from sympy_extras.core import symbols, oo
    >>> from sympy_extras.functions import exp, cosh
    >>> from sympy_extras.integrals.plainparameters import divergent_exponential_polynomial
    >>> u = symbols('u')
    >>> divergent_exponential_polynomial(exp(-7*u)*cosh(7*u), u, 0, oo)
    True
    >>> divergent_exponential_polynomial(exp(-8*u)*cosh(7*u), u, 0, oo)
    False
    """
    f, a, b = to_expr(f_), to_expr(a_), to_expr(b_)
    if a != 0 or b != oo or f.free_symbols != {x}:
        return False
    y = Dummy('y', positive=True)
    found = _exponential_terms(f.subs(x, y), y)
    if not found:
        return False
    merged: list[_Term] = []
    for term in found:
        for i, other in enumerate(merged):
            if other.logs == term.logs and expand(other.rate - term.rate) == 0 \
                    and expand(other.alpha - term.alpha) == 0:
                merged[i] = _Term(add(other.coefficient, term.coefficient), other.alpha, other.logs, other.rate)
                break
        else:
            merged.append(term)
    terms: list[_Term] = []
    for term in merged:
        zero = expand(term.coefficient).is_zero
        if zero is None:
            return False
        if zero is False:
            terms.append(term)
    return bool(terms) and (_diverges_at_infinity(terms) or _diverges_at_zero(terms))


# -- Gaussians --------------------------------------------------------------

def _upper_tail(n: int, z: Expr, A: Expr, s: Expr) -> Expr:
    """``Integral(y**n*exp(-A*y**2), (y, z, oo))`` for ``re(A) > 0``,
    ``s = sqrt(A)``."""
    if n == 0:
        # (erfc(s*z) as 1 - erf(s*z): erf is odd, and 1 + erf(s*mu) reads
        # better than 2 - erfc(s*mu))
        return sqrt(pi) / (2 * s) * (1 - erf(s * z))
    if n == 1:
        return exp(-A * z**2) / (2 * A)
    return z**(n - 1) * exp(-A * z**2) / (2 * A) + Rational(n - 1) / (2 * A) * _upper_tail(n - 2, z, A, s)


def _whole_line(n: int, s: Expr) -> Expr:
    """``Integral(y**n*exp(-A*y**2), (y, -oo, oo))``, ``s = sqrt(A)``."""
    if n % 2:
        return S.Zero
    return gamma(Rational(n + 1, 2)) / s**(n + 1)


def _gaussian_terms(f: Expr, x: Symbol) -> Optional[dict[Expr, Expr]]:
    """``f`` as a sum of polynomials times exponentials of quadratic
    polynomials in ``x``, by exponent (``sin``, ``cos``, ``sinh``, ``cosh`` of
    affine arguments as exponentials); ``None`` for another integrand."""
    def rewritten(node: Basic) -> bool:
        return isinstance(node, _REWRITTEN) and node.has(x) and _affine(as_expr(node.args[0]), x) is not None

    try:
        g = expand(as_expr(f.replace(rewritten, lambda node: as_expr(node).rewrite(Exp))))
    except _FAILURES:
        return None
    grouped: dict[Expr, Expr] = {}
    for term in Add.make_args(g):
        polynomial: Expr = S.One
        exponent: Expr = S.Zero
        for factor_ in Mul.make_args(term):
            factor = as_expr(factor_)
            if isinstance(factor, Exp) and factor.has(x):
                exponent = add(exponent, as_expr(factor.args[0]))
            elif isinstance(factor, Pow) and isinstance(factor.base, Exp) and isinstance(factor.exp, Integer) \
                    and factor.has(x):
                exponent = add(exponent, mul(factor.exp, as_expr(factor.base.args[0])))
            else:
                polynomial = mul(polynomial, factor)
        if polynomial.is_polynomial(x) is not True:
            return None
        key = expand(exponent)
        grouped[key] = add(grouped.get(key, S.Zero), polynomial)
    return grouped


def _cancelled(e: Expr) -> Expr:
    """``cancel(e)``, or ``e`` where the polynomial layer cannot take it
    (coefficients in ``ZZ_I``)."""
    try:
        return cancel(e)
    except _FAILURES:
        return expand(e)


def _polynomial_coefficients(e: Expr, x: Symbol, degree: int) -> Optional[list[Expr]]:
    """The coefficients of ``x**0``, ..., ``x**degree`` of a polynomial
    of degree at most ``degree`` (by derivatives at 0: the polynomial layer
    does not take every coefficient domain), or ``None``."""
    found: list[Expr] = []
    derivative = expand(e)
    for k in range(degree + 1):
        found.append(expand(derivative.subs(x, 0) / factorial(k)))
        derivative = expand(diff(derivative, x))
    return found if derivative == 0 else None


def _gaussian_term(polynomial: Expr, exponent: Expr, x: Symbol, a: Expr, b: Expr
                   ) -> Optional[tuple[Expr, Expr, Expr, Expr]]:
    """The integral of ``polynomial*exp(exponent)`` for a quadratic exponent
    ``-A*x**2 + B*x + C``: ``(value, A, B, C)``."""
    q = _polynomial_coefficients(exponent, x, 2)
    p = _polynomial_coefficients(polynomial, x, _MAX_DEGREE)
    if q is None or p is None or q[2] == 0:
        return None
    q0, q1, q2 = q
    A, B = expand(-q2), q1
    x0 = _cancelled(B / (2 * A))
    shift = _cancelled(q0 + B**2 / (4 * A))
    taylor = _polynomial_coefficients(add(*[mul(c, (x + x0)**k) for k, c in enumerate(p)]), x, _MAX_DEGREE)
    if taylor is None:
        return None
    s = sqrt(A)
    total: Expr = S.Zero
    for n, c in enumerate(taylor):
        if c == 0:
            continue
        if a == -oo and b == oo:
            part = _whole_line(n, s)
        elif b == oo:
            part = _upper_tail(n, expand(a - x0), A, s)
        else:
            part = (-1)**n * _upper_tail(n, expand(x0 - b), A, s)
        total = add(total, mul(c, part))
    return mul(exp(shift), total), A, B, q0


def gaussian_integral(f_: ExprLike, x: Symbol, a_: ExprLike, b_: ExprLike,
                      assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(P(x)*exp(-A*x**2 + B*x + C), (x, a, b))`` for a polynomial
    ``P`` over ``(c, oo)``, ``(-oo, c)`` or the real line (a sum of such,
    with ``sin``, ``cos``, ``sinh`` and ``cosh`` of affine arguments as
    exponentials), with a plain parameter in some ``A`` or ``B``: rule 2 of
    the module, under the condition that every ``re(A) > 0``; ``None`` for
    another integrand.

    >>> from sympy_extras.core import symbols, oo
    >>> from sympy_extras.functions import exp, cos
    >>> from sympy_extras.integrals.plainparameters import gaussian_integral
    >>> x, a, b = symbols('x a b')
    >>> gaussian_integral(x**2*exp(-a*x**2), x, -oo, oo)
    ConditionalValue(sqrt(pi)/(2*a**(3/2)), re(a) > 0)
    >>> gaussian_integral(exp(-x**2 + b*x), x, 0, oo)
    ConditionalValue(sqrt(pi)*(erf(b/2) + 1)*exp(b**2/4)/2)
    >>> gaussian_integral(exp(-a*x**2)*cos(b*x), x, -oo, oo)
    ConditionalValue(sqrt(pi)*exp(-b**2/(4*a))/sqrt(a), re(a) > 0)
    """
    f, a, b = to_expr(f_), to_expr(a_), to_expr(b_)
    if a != -oo and b != oo:
        return None
    if a == oo or b == -oo or not all(end in (oo, -oo) or _real_end(end, assumptions) for end in (a, b)):
        return None
    plain = set(plain_parameters(f, x, assumptions))
    if not plain:
        return None
    grouped = _gaussian_terms(f, x)
    if not grouped:
        return None
    total: Expr = S.Zero
    scales: list[Expr] = []
    parametric = False
    for exponent, polynomial in grouped.items():
        if polynomial == 0:
            continue
        found = _gaussian_term(polynomial, exponent, x, a, b)
        if found is None:
            return None
        value, A, B, _ = found
        parametric = parametric or bool(A.free_symbols & plain or B.free_symbols & plain)
        total = add(total, value)
        if A not in scales:
            scales.append(A)
    if not parametric or not scales:
        return None
    condition = decide(positive_real_parts(scales, assumptions), assumptions)
    if condition is None or condition is false or total.has(nan, zoo):
        return None
    try:
        total = factor_terms(total)
    except _FAILURES:
        pass
    return ConditionalValue(total, condition)


# -- continuation from real values ------------------------------------------

class _Tube:
    """The tube ``{q : re(q) in R}`` over the open polyhedron ``R`` of the
    real parts of the variables, given by strict linear inequalities
    ``sum(c*re(q)) + c0 > 0`` with rational coefficients and a real
    number ``c0``."""

    __slots__ = ('variables', 'inequalities', 'reals')

    def __init__(self, variables: Sequence[Symbol], inequalities: Sequence[tuple[dict[Symbol, Rational], Expr]]
                 ) -> None:
        self.variables: Final[tuple[Symbol, ...]] = tuple(variables)
        self.inequalities: Final[tuple[tuple[dict[Symbol, Rational], Expr], ...]] = tuple(inequalities)
        #: a real symbol for the real part of each variable
        self.reals: Final[dict[Symbol, Dummy]] = {q: Dummy('r', real=True) for q in variables}

    def statements(self) -> list[Boolean]:
        return [gt(add(*[mul(c, self.reals[q]) for q, c in coefficients.items()], constant), 0)
                for coefficients, constant in self.inequalities]

    def implies(self, coefficients: dict[Symbol, Rational], constant: Expr) -> bool:
        """Whether ``sum(c*re(q)) + c0 > 0`` on the whole tube."""
        if not coefficients:
            return constant.is_extended_positive is True
        for known, c0 in self.inequalities:
            # (a positive multiple of one of the inequalities, at least as large)
            if set(known) == set(coefficients):
                ratios = {coefficients[q] / known[q] for q in known}
                if len(ratios) == 1:
                    ratio = next(iter(ratios))
                    if ratio > 0 and expand(constant - ratio * c0).is_extended_nonnegative is True:
                        return True
        query = gt(add(*[mul(c, self.reals[q]) for q, c in coefficients.items()], constant), 0)
        return attempt(lambda: ask(query, self.statements()), 2.0, native=True) is True

    def interval(self, q: Symbol) -> Optional[tuple[float, float]]:
        """The bounds of ``re(q)`` on a tube whose inequalities have one
        variable each, ``None`` otherwise."""
        low, high = -float('inf'), float('inf')
        for coefficients, constant in self.inequalities:
            if len(coefficients) != 1:
                return None
            (variable, c), = coefficients.items()
            if variable != q:
                continue
            try:
                bound = to_float(mul(Integer(-1), constant) / c)
            except _FAILURES:
                return None
            if c > 0:
                low = max(low, bound)
            else:
                high = min(high, bound)
        return low, high


def _real_affine(e: Expr, variables: Sequence[Symbol]) -> Optional[tuple[dict[Symbol, Rational], Expr]]:
    """``e`` as ``sum(c*q) + c0`` with rational ``c`` and a number ``c0``:
    the coefficients and ``re(c0)``; ``None`` otherwise."""
    coefficients: dict[Symbol, Rational] = {}
    rest = expand(e)
    for q in variables:
        c = diff(rest, q)
        if c == 0:
            continue
        if not isinstance(c, Rational):
            return None
        coefficients[q] = c
    constant = expand(rest - add(*[mul(c, q) for q, c in coefficients.items()]))
    if constant.free_symbols or constant.is_number is not True:
        return None
    real = _real_part(constant, None)
    if real.is_extended_real is not True:
        return None
    return coefficients, real


def _right_half_plane(e: Expr, tube: _Tube) -> bool:
    """Whether ``re(e) > 0`` on the tube, for ``e`` affine in the
    variables with real coefficients."""
    found = _real_affine(e, tube.variables)
    return found is not None and tube.implies(found[0], found[1])


def _left_half_plane(e: Expr, tube: _Tube) -> bool:
    found = _real_affine(e, tube.variables)
    if found is None:
        return False
    return tube.implies({q: _rational(-c) for q, c in found[0].items()}, -found[1])


def _no_zero(e: Expr, tube: _Tube) -> bool:
    """Whether ``e`` has no zero on the tube: a product of factors affine
    in the variables with real coefficients, each with a real part of one
    sign, or of polynomials in one variable whose roots have their real
    parts off the interval of that variable."""
    if not e.has(*tube.variables):
        return e.is_nonzero is True or (e.is_number and e != 0)
    if isinstance(e, Pow) and isinstance(e.exp, Integer):
        return _no_zero(e.base, tube)
    if isinstance(e, Mul):
        return all(_no_zero(as_expr(factor), tube) for factor in e.args)
    if _right_half_plane(e, tube) or _left_half_plane(e, tube):
        return True
    variables = [q for q in tube.variables if e.has(q)]
    if len(variables) != 1:
        return False
    q = variables[0]
    interval = tube.interval(q)
    try:
        _, factors = factor_list(e, q)
    except _FAILURES:
        return False
    for factor_, _ in factors:
        try:
            factor = Poly(factor_, q)
        except _FAILURES:
            return False
        if factor.degree() == 1:
            if not (_right_half_plane(factor.as_expr(), tube) or _left_half_plane(factor.as_expr(), tube)):
                return False
            continue
        if interval is None:
            return False
        try:
            coefficients = [to_float(c) for c in factor.all_coeffs()]
            roots = mpmath.polyroots(coefficients, maxsteps=100, extraprec=60)
        except (mpmath.libmp.libhyper.NoConvergence, *_FAILURES):
            return False
        for root in roots:
            real = float(mpmath.re(root))
            if interval[0] - 1e-9 < real < interval[1] + 1e-9:
                return False
    return True


def _off_the_cut(e: Expr, tube: _Tube) -> bool:
    """Whether ``e`` stays off ``(-oo, 0]`` on the tube (its real part
    positive there)."""
    if not e.has(*tube.variables):
        return e.is_extended_positive is True or (e.is_number and e.is_extended_nonpositive is False and e != 0)
    return _right_half_plane(e, tube)


def _constant_argument(e: Expr, tube: _Tube) -> bool:
    return not e.has(*tube.variables)


def analytic_on_tube(e: Expr, tube: _Tube) -> bool:
    """Whether ``e``, an expression in the variables of the tube, is proved
    analytic on it: built from the variables by sums, products, entire
    functions, powers with integer exponents of factors without zeros
    there, and functions with a branch cut on ``(-oo, 0]`` (logarithms,
    powers, ``besselk``, ``uppergamma``, ...) of arguments whose real part
    is positive there; ``gamma`` of an argument with a positive real part.
    ``False`` when it cannot be proved."""
    if not e.has(*tube.variables) or e in tube.variables:
        return True
    if isinstance(e, (Add, Mul)):
        return all(analytic_on_tube(as_expr(argument), tube) for argument in e.args)
    if isinstance(e, Pow):
        base, exponent = e.base, e.exp
        if isinstance(exponent, Integer):
            return analytic_on_tube(base, tube) and (exponent.p >= 0 or _no_zero(base, tube))
        if not analytic_on_tube(exponent, tube):
            return False
        return analytic_on_tube(base, tube) and _off_the_cut(base, tube)
    arguments = [as_expr(argument) for argument in e.args]
    if isinstance(e, (Exp, Sin, Cos, Sinh, Cosh, Erf, Erfc, Erfi)):
        return analytic_on_tube(arguments[0], tube)
    if isinstance(e, Log):
        return analytic_on_tube(arguments[0], tube) and _off_the_cut(arguments[0], tube)
    if isinstance(e, Gamma):
        return analytic_on_tube(arguments[0], tube) and _right_half_plane(arguments[0], tube)
    if isinstance(e, PolyGamma):
        return _constant_argument(arguments[0], tube) and isinstance(arguments[0], Integer) \
            and analytic_on_tube(arguments[1], tube) and _right_half_plane(arguments[1], tube)
    if isinstance(e, (BesselK, BesselY)):
        return _constant_argument(arguments[0], tube) and analytic_on_tube(arguments[1], tube) \
            and _off_the_cut(arguments[1], tube)
    if isinstance(e, (BesselJ, BesselI)):
        if not _constant_argument(arguments[0], tube) or not analytic_on_tube(arguments[1], tube):
            return False
        return isinstance(arguments[0], Integer) or _off_the_cut(arguments[1], tube)
    if isinstance(e, (UpperGamma, Expint)):
        # (entire in the order, analytic in the argument off the cut)
        return analytic_on_tube(arguments[0], tube) and analytic_on_tube(arguments[1], tube) \
            and _off_the_cut(arguments[1], tube)
    if isinstance(e, LowerGamma):
        # gamma(s)*z**s*(an entire function of s and z): poles of gamma(s)
        return analytic_on_tube(arguments[0], tube) and _right_half_plane(arguments[0], tube) \
            and analytic_on_tube(arguments[1], tube) and _off_the_cut(arguments[1], tube)
    return False


def _linear_inequalities(condition: Boolean, variables: Sequence[Symbol]
                         ) -> Optional[list[tuple[dict[Symbol, Rational], Expr]]]:
    """A conjunction of strict inequalities linear in the variables with
    rational coefficients, as ``(coefficients, constant)`` for ``> 0``;
    ``None`` for another condition."""
    if isinstance(condition, BooleanTrue):
        return []
    parts = list(condition.args) if isinstance(condition, And) else [condition]
    found: list[tuple[dict[Symbol, Rational], Expr]] = []
    for part in parts:
        if not isinstance(part, (Gt, Lt)) or not isinstance(part, Relational):
            return None
        difference = expand(part.lhs - part.rhs) if isinstance(part, Gt) else expand(part.rhs - part.lhs)
        coefficients: dict[Symbol, Rational] = {}
        for q in variables:
            c = diff(difference, q)
            if c == 0:
                continue
            if not isinstance(c, Rational):
                return None
            coefficients[q] = c
        constant = expand(difference - add(*[mul(c, q) for q, c in coefficients.items()]))
        if constant.free_symbols or constant.is_extended_real is not True:
            return None
        found.append((coefficients, constant))
    return found


def _direction(g: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[int]:
    """The sign ``sigma`` which makes ``sigma*q*g`` decay to ``-oo`` at an
    infinite end of the range: ``-1`` where ``g`` grows to ``oo``, ``1``
    where it goes to ``-oo``."""
    budget = None if settings.timeout is None else settings.timeout / 16
    for end, side in ((b, '-'), (a, '+')):
        if end not in (oo, -oo):
            continue
        found = attempt(lambda: limit(g, x, end, side), budget, native=True)
        if found == oo:
            return -1
        if found == -oo:
            return 1
    return None


def _split(f: Expr, x: Symbol, plain: Sequence[Symbol], assumptions: Assumptions,
           positive_variable: bool) -> Optional[tuple[Expr, Expr]]:
    """``f = h*exp(E)`` with the plain parameters in ``E`` alone: ``(h,
    E)``; a power ``u**e`` with the parameters in ``e`` and ``u`` positive
    on the range is ``exp(e*log(u))``."""
    h: Expr = S.One
    exponent: Expr = S.Zero
    for factor_ in Mul.make_args(f):
        factor = as_expr(factor_)
        if not factor.has(*plain):
            h = mul(h, factor)
        elif isinstance(factor, Exp):
            exponent = add(exponent, as_expr(factor.args[0]))
        elif isinstance(factor, Pow) and factor.base == x and positive_variable:
            # (x**e = exp(e*log(x)) for x > 0)
            exponent = add(exponent, mul(factor.exp, Log(x)))
        else:
            return None
    return h, exponent


def continued_integral(f_: ExprLike, x: Symbol, a_: ExprLike, b_: ExprLike, assumptions: Assumptions,
                       integrate: Integrator) -> Optional[ConditionalValue]:
    """``Integral(f, (x, a, b))`` for an integrand ``h(x)*exp(sum(p*g(x)))``
    in which the plain parameters ``p`` occur only linearly in the
    exponent, ``g`` real and ``h`` of one sign on the range: rule 3 of the
    module, the value computed by ``integrate`` for positive parameters
    (``p = sigma*q``, ``q > 0``) and continued to the tube of the complex
    parameters on which it is proved analytic; ``None`` otherwise.

    >>> from sympy_extras.core import symbols, oo
    >>> from sympy_extras.functions import exp, cosh
    >>> from sympy_extras.integrals.definite import conditional_integral
    >>> from sympy_extras.integrals.plainparameters import continued_integral
    >>> x, t = symbols('x t')
    >>> continued_integral(exp(-t*cosh(x)), x, 0, oo, None, lambda g, y, c, d, at: conditional_integral(g, y, c, d, at))
    ConditionalValue(besselk(0, t), re(t) > 0)
    """
    f, a, b = to_expr(f_), to_expr(a_), to_expr(b_)
    plain = plain_parameters(f, x, assumptions)
    if not plain or a.has(*plain) or b.has(*plain):
        return None
    positive_variable = a.is_extended_nonnegative is True or ask(a >= 0, assumptions) is True
    split = _split(f, x, plain, assumptions, positive_variable)
    if split is None:
        return None
    h, exponent = split
    exponent = expand(exponent)
    slopes: dict[Symbol, Expr] = {}
    for p in plain:
        g = diff(exponent, p)
        if g.has(*plain) or not g.has(x):
            return None
        slopes[p] = g
    rest = expand(exponent - add(*[mul(p, g) for p, g in slopes.items()]))
    if rest.has(*plain):
        return None
    on_range: list[Boolean] = _items(assumptions)
    if a != -oo:
        on_range.append(gt(x, a))
    if b != oo:
        on_range.append(lt(x, b))
    budget = None if settings.timeout is None else settings.timeout / 8
    for g in slopes.values():
        if attempt(lambda: _is_real(g, on_range), budget, native=True) is not True:
            return None
    weight = mul(h, exp(rest))
    if attempt(lambda: ask(weight >= 0, on_range) is True or ask(weight <= 0, on_range) is True, budget,
               native=True) is not True:
        return None
    signs: dict[Symbol, int] = {}
    for p, g in slopes.items():
        sign = _direction(g, x, a, b)
        if sign is None:
            return None
        signs[p] = sign
    variables: dict[Symbol, Symbol] = {p: Dummy(p.name, positive=True) for p in plain}
    forward: dict[Basic, Basic] = {p: signs[p] * q for p, q in variables.items()}
    g_ = f.subs(forward)
    known: list[Boolean] = _items(assumptions)
    found = integrate(g_, x, a, b, known)
    if found is None:
        return None
    value = found.value
    if value.has(Integral, Piecewise, nan, zoo, oo, -oo) or value.free_symbols & set(plain):
        return None
    qs = list(variables.values())
    inequalities = _linear_inequalities(found.condition, qs)
    if inequalities is None:
        return None
    orthant: list[tuple[dict[Symbol, Rational], Expr]] = [({q: Integer(1)}, S.Zero) for q in qs]
    inequalities = orthant + inequalities
    tube = _Tube(qs, inequalities)
    if attempt(lambda: analytic_on_tube(value, tube), budget, native=True) is not True:
        return None
    back: dict[Symbol, Expr] = {q: signs[p] * p for p, q in variables.items()}
    backward: dict[Basic, Basic] = {q: e for q, e in back.items()}
    expressions = [add(*[mul(c, back[q]) for q, c in coefficients.items()], constant)
                   for coefficients, constant in inequalities]
    condition = decide(positive_real_parts(expressions, assumptions), assumptions)
    if condition is None or condition is false:
        return None
    return ConditionalValue(value.subs(backward), condition)


def plain_parameter_integral(f: Expr, x: Symbol, a: Expr, b: Expr,
                             assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """The exact rules of the module in turn (exponential polynomials,
    Gaussians, exponentials of exponentials): ``Integral(f, (x, a, b))``
    with plain parameters under the exact condition of absolute
    convergence, or ``None``. :func:`.definite.conditional_integral` tries
    them before its other methods."""
    if not plain_parameters(f, x, assumptions):
        return None
    for rule in (exponential_polynomial_integral, gaussian_integral, exponential_substitution_integral):
        found = rule(f, x, a, b, assumptions)
        if found is not None:
            return found
    return None


def continued_plain_integral(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions,
                             integrate: Integrator) -> Optional[ConditionalValue]:
    """:func:`continued_integral` under a quarter of the time limit, or
    ``None``. :func:`.definite.conditional_integral` tries it after its
    other methods, when they have no value: the region it gives lies in
    the orthant of the signs of decay, and may be smaller than the one of
    another method (``x**p*exp(-x**2)`` over ``(0, oo)`` would be taken for
    ``-1 < re(p) < 0`` only)."""
    if not plain_parameters(f, x, assumptions):
        return None
    budget = None if settings.timeout is None else settings.timeout / 4
    return attempt(lambda: continued_integral(f, x, a, b, assumptions, integrate), budget, native=True)
