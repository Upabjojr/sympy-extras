"""The Marichev–Adamchik method: definite integrals over `(0, \\infty)`,
`(0, 1)` and `(1, \\infty)` through Mellin transforms.

An integrand `x^\\alpha \\log^n x\\, f(\\beta_1 x^{\\gamma_1})\\, g(\\beta_2 x^{\\gamma_2})`
whose factors `f` and `g` are in the table of :mod:`.mellin` is
integrated over `(0, \\infty)` as follows [Marichev]_, [Adamchik]_:

* with one factor, the integral is the Mellin transform of `f` at
  `s = \\alpha + 1`, valid when `\\alpha + 1` lies in the strip of the
  transform (the condition under which the integral converges at `0` and
  at `\\infty`);
* with two factors, Parseval's formula for the Mellin transform,

  .. math::

      \\int_0^\\infty x^\\alpha f(x) g(x)\\, dx =
      \\frac{1}{2\\pi i} \\int_{c - i\\infty}^{c + i\\infty} F(t)\\, G(\\alpha + 1 - t)\\, dt,

  valid on a line `\\operatorname{Re} t = c` inside both strips, turns the
  integral into a Mellin–Barnes integral of a quotient of gamma functions,
  that is a Meijer G-function evaluated at the ratio of the scales
  (:func:`.slater.mellin_barnes`), which Slater's theorem writes as
  hypergeometric functions (:func:`.slater.expand_meijerg`);
* a logarithm `\\log^n x` is a derivative with respect to `\\alpha`: the
  integral is computed with a symbolic exponent and differentiated.

A finite range `(0, 1)` is the range `(0, \\infty)` with the step function
`\\theta(1 - x)` as one more factor (its transform is `1/s`), or with the
factor `(1 - x)^{b-1}` of a Beta integral when the integrand has one;
`(1, \\infty)` likewise with `\\theta(x - 1)`.

The conditions of validity -- the strip of each transform, the
convergence of the Mellin–Barnes integral, the parameters of the kernels
-- are inequalities on the parameters; they are returned with the value
as a :class:`~.conditions.ConditionalValue` and decided against the
assumptions by the caller (:func:`~sympy_extras.integrals.definite.definite_integral`).

The module works on the objects of the core (:mod:`sympy_extras.core`, the
functions of :mod:`sympy_extras.functions`) with the native ``ask``,
``refine``, ``hyperexpand``, ``simplify`` and limits, and imports no
SymPy: :mod:`sympy_extras.integrals.marichev_sympy` is its face on SymPy
objects, used by the integrators which are still written on SymPy.

Examples
========

>>> from sympy_extras.core import Symbol, symbols
>>> from sympy_extras.functions import exp, log, sin
>>> from sympy_extras.integrals.marichev import mellin_integrate
>>> x, k = symbols('x k')
>>> a, b = symbols('a b', positive=True)
>>> mellin_integrate(exp(-a*x)*sin(b*x), x)
ConditionalValue(b/(a**2 + b**2))
>>> mellin_integrate(x**k/(x + 3), x)
ConditionalValue(-3**k*pi/sin(pi*k), (k > -1) & (k < 0))
>>> mellin_integrate(exp(-x**2)*log(x), x)
ConditionalValue(sqrt(pi)*(-log(4) - EulerGamma)/4)
>>> mellin_integrate(x**(b - 1)*(1 - x)**(a - 1), x, cutoff='lower')
ConditionalValue(gamma(a)*gamma(b)/gamma(a + b))

References
==========

.. [Marichev] O. I. Marichev, *Handbook of integral transforms of higher
   transcendental functions: theory and algorithmic tables*, Ellis
   Horwood, 1983, chapter 3.
.. [Adamchik] V. S. Adamchik, O. I. Marichev, *The algorithm for
   calculating integrals of hypergeometric type functions and its
   realization in REDUCE system*, ISSAC 1990, pp. 212-224.
"""
from __future__ import annotations

from typing import Callable, Final, Optional, Sequence

from sympy_extras._numeric import reliable_complex
from sympy_extras._timeout import attempt, clock
from sympy_extras.assumptions.ask import Assumptions, ask
from sympy_extras.assumptions.facts import element
from sympy_extras.assumptions.refine import refine
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.coreerrors import PoleError
from sympy_extras.core.evalf import evalf
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.exprtools import factor_terms
from sympy_extras.core.function import DefinedFunction, Derivative, Subs, count_ops, expand, expand_complex, expand_func
from sympy_extras.core.limits import Limit, limit
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue, and_, to_boolean, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Float, I, Integer, Rational, pi
from sympy_extras.core.power import Pow, pow as pow_
from sympy_extras.core.relational import Relational, lt, ne
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.combinatorial.factorials import factorial, rf
from sympy_extras.functions.elementary.complexes import Abs, Im, PolarLift, PrincipalBranch, Re, re, unpolarify
from sympy_extras.functions.elementary.exponential import Exp, ExpPolar, Log, exp, log
from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh
from sympy_extras.functions.elementary.integers import ceiling
from sympy_extras.functions.elementary.trigonometric import Asin, Atan, Cos, Sin, asin, atan, sin
from sympy_extras.functions.special.bessel import BesselI, besseli, besselk
from sympy_extras.functions.special.elliptic_integrals import EllipticE, EllipticF, EllipticK, EllipticPi
from sympy_extras.functions.special.gamma_functions import LowerGamma, PolyGamma
from sympy_extras.functions.special.hyper import Hyper, MeijerG as MeijerGFunction, hyper
from sympy_extras.functions.special.zeta_functions import DirichletEta, LerchPhi, PolyLog, polylog
from sympy_extras.polys.complexrootof import ComplexRootOf
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import cancel, factor, factor_list
from sympy_extras.sets.sets import Reals
from sympy_extras.settings import settings
from sympy_extras.simplify.gammasimp import gammasimp
from sympy_extras.simplify.hyperexpand import hyperexpand
from sympy_extras.simplify.simplify import simplify
from .conditions import ConditionalValue, decide, numerical_verdict
from .mellin import BETA_LOWER, GammaQuotient, Match, Product, _beta_kernel, decompose_integrand, monomial
from .slater import expand_meijerg, line_conditions, mellin_barnes

__all__ = ['mellin_integrate', 'integrate_product', 'evaluate_quotient', 'tidy', 'checked_tidy', 'SharedTime', 'takes_time',
           'real_logarithms',
           'polar_elliptic', 'polar_lowergamma', 'projected_sums', 'real_constant', 'right_half_plane_powers', 'bessel_k_forms', 'exponential_form',
           'reduce_positive_powers']


def _xreplace(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    """``e`` with the keys of ``rule`` replaced, evaluated (SymPy's ``xreplace``)."""
    replaced = e._xreplace_evaluated(rule)
    if not isinstance(replaced, Expr):
        raise TypeError("an expression is expected, got %s" % (replaced,))
    return replaced


def _expr(b: Basic) -> Expr:
    if not isinstance(b, Expr):
        raise TypeError("an expression is expected, got %s" % (b,))
    return b


def _has_infinity(e: Expr) -> bool:
    """``e.has(nan, zoo, oo)``."""
    return e.has(S.NaN, S.ComplexInfinity, S.Infinity)


def evaluate_quotient(quotient: GammaQuotient, point: Expr) -> Optional[Expr]:
    """The value of the quotient at ``point``, by a limit when a pole of
    the numerator meets a zero of the denominator (``sin(x)/x`` at
    ``s = 0``); ``None`` when the limit is not found.

    >>> from sympy_extras.core import Integer
    >>> from sympy_extras.integrals.mellin import GammaQuotient
    >>> from sympy_extras.integrals.marichev import evaluate_quotient
    >>> evaluate_quotient(GammaQuotient(1, [], [(0, 1)], [(1, 1)], 0), Integer(2))
    1/2
    """
    value = quotient.as_expr(point)
    if not _has_infinity(value):
        return value
    s = Dummy('s')
    found = attempt(lambda: limit(quotient.as_expr(s), s, point), settings.timeout, native=True)
    if found is None or _has_infinity(found) or found.has(Limit):
        return None
    return found


#: the relations of a condition beyond which it is not given to the solvers
_FACT_RELATIONS: Final = 8


def _facts(assumptions: Assumptions, condition: Boolean) -> list[Boolean]:
    """The condition and the assumptions as a list of statements. A
    condition of more than ``_FACT_RELATIONS`` relations, the union of
    many regions of the parameters, settles no sign and is left out (the
    bug: the cases of ``t*sqrt((a + t)*(t + 1))/(b + t)`` over ``(1, 2)``
    ran out of memory in the normal form of one)."""
    large = len(condition.atoms(Relational)) > _FACT_RELATIONS
    facts: list[Boolean] = [] if isinstance(condition, BooleanTrue) or large else [condition]
    if isinstance(assumptions, (Basic, bool)):
        facts.append(to_boolean(assumptions))
    elif assumptions is not None:
        facts.extend(to_boolean(a) for a in assumptions)
    return facts


class SharedTime:
    """The time which the cases of one value share for their last step
    (:func:`checked_tidy`): ``seconds`` in all, in the units of the
    settings, divided among the ``cases`` which are still to come, so
    that what a case does not use is left to the ones after it. Each
    simplification of a case runs within what is left of its share (the
    bug: the cases of ``Integral(1/sqrt(t**3 - a), (t, 1, oo))`` were
    tidied one after the other for eleven seconds, each step of each
    under a quarter of the time limit, after the twenty which finding
    them took of a limit of thirty).

    >>> from sympy_extras.integrals.marichev import SharedTime
    >>> shared = SharedTime(8.0, 2)
    >>> shared.next_case()
    >>> 3.9 < shared.left() <= 4.0
    True
    """

    def __init__(self, seconds: float, cases: int) -> None:
        self._end: Final[float] = clock() + seconds * settings.time_scale
        self._cases: int = max(cases, 1)
        self._case_end: float = self._end

    def next_case(self) -> None:
        """The share of the next case: what is left, divided among the
        cases to come."""
        now = clock()
        self._case_end = now + max(self._end - now, 0.0) / self._cases
        self._cases = max(self._cases - 1, 1)

    def left(self) -> float:
        """The seconds left of the share of the current case."""
        return max(self._case_end - clock(), 0.0) / settings.time_scale


def _step_time(shared: Optional[SharedTime]) -> Optional[float]:
    """The time of one simplification: a quarter of the time limit of
    the settings, within what is left of the time the cases share."""
    budget = None if settings.timeout is None else settings.timeout / 4
    if shared is None:
        return budget
    return shared.left() if budget is None else min(budget, shared.left())


def tidy(value: Expr, assumptions: Assumptions = None, condition: Boolean = true,
         shared: Optional[SharedTime] = None) -> Expr:
    """The value with polar numbers removed and simplified, under the
    time limit of the settings; ``refine`` uses the assumptions and the
    condition under which the value holds. With ``shared`` every
    simplification runs within what is left of that time too, and is
    skipped once it is spent (the rewritings which take no time are
    always done).

    >>> from sympy_extras.core import Symbol, sqrt
    >>> from sympy_extras.functions import gamma
    >>> from sympy_extras.integrals.marichev import tidy
    >>> a = Symbol('a')
    >>> tidy(gamma(a + 1)/gamma(a) + sqrt(a**2), a > 0)
    2*a
    """
    if _legendre_reduction(value) or _logarithms_at_roots(value):
        return value
    if _collected_radicals(value):
        return _with_factored_arguments(value)

    def within(compute: Callable[[], Expr]) -> Optional[Expr]:
        # a quarter of the budget for each simplification: ``trigsimp`` of a
        # sine of a complex argument factors over Q(i) for half a minute
        budget = _step_time(shared)
        if budget is not None and budget <= 0:
            return None
        return attempt(compute, budget, native=True)

    result = value
    if result.has(LowerGamma) and result.has(ExpPolar):
        result = polar_lowergamma(result)
    if result.has(ExpPolar) and result.has(EllipticK, EllipticE, EllipticF, EllipticPi):
        result = polar_elliptic(result)
    if result.has(PolarLift, ExpPolar):
        result = projected_sums(result)
    if result.has(ExpPolar, PolarLift, PrincipalBranch):
        current = result
        unpolar = within(lambda: unpolarify(current))
        if unpolar is not None:
            result = unpolar
    if result.has(PolyLog) and result.has(ExpPolar, PolarLift):
        result = principal_polylogarithms(result)
    if result.has(MeijerGFunction):
        return result
    if result.has(BesselI):
        result = bessel_k_forms(result)
    if result.has(PolyGamma):
        current = result
        expanded = within(lambda: expand_func(current))
        if expanded is not None and _size(expanded) < _size(result):
            result = expanded
    if result.has(LerchPhi, DirichletEta):
        # the Dirichlet functions at integers are logarithms and constants
        current = result
        expanded = within(lambda: simplify(expand_func(current)))
        if expanded is not None and not expanded.has(LerchPhi, DirichletEta):
            result = expanded
    if result.has(Hyper):
        # (a sum of hypergeometric functions of one argument which is one)
        current = result
        combined = within(lambda: combined_hypergeometric(current))
        if combined is not None:
            result = combined
    current = result
    simpler = within(lambda: simplify(gammasimp(current)))
    if simpler is not None and _size(simpler) <= _size(result) \
            and not _new_poles(result, simpler, assumptions, condition):
        # (the reflection formula writes 1/gamma(-a/2) with sin(pi*a/2): a
        # quotient with removable poles at the integers, shorter than the
        # value once the scale of cos(b*x) is (b**2)**(-s/2), integration
        # round 32, task MG1; the size alone kept it out before)
        result = simpler
    current = result
    factored = within(lambda: factor_terms(factor(current)))
    if factored is not None and _size(factored) < _size(result):
        result = factored
    facts = _facts(assumptions, condition)
    if result.has(Log):
        current = result
        with_real = within(lambda: real_logarithms(current, facts))
        if with_real is not None:
            result = with_real
    if result.has(I):
        result = right_half_plane_powers(result, facts)
    if not result.free_symbols and _has_complex_unit(result):
        current = result
        real = within(lambda: real_constant(current))
        if real is not None:
            result = real
    if facts:
        current = result
        refined = within(lambda: _expr(refine(current, facts)))
        if refined is not None and _size(refined) <= _size(result):
            result = refined
    if result.has(LowerGamma) and result.has(ExpPolar):
        # simplify's hyperexpand brings the polar form back
        result = polar_lowergamma(result)
    if not result.free_symbols:
        factored = _factored_radicands(result)
        if factored is not result:
            current = factored
            simpler = within(lambda: simplify(current))
            if simpler is not None and _size(simpler) < _size(result):
                result = simpler
    return result


def _factored_radicands(value: Expr) -> Expr:
    """``value`` with the constant radicands of its roots factored, when
    that changes them: ``sqrt(exp(2) - 2*E + 1)`` is ``E - 1`` (the real form
    of ``I*log(sqrt(1 - log(x)**2) - I*log(x))`` over ``(1, E)``, which is
    ``pi/2``, was ``-2*atan(sqrt(-2*E + 1 + exp(2))/(1 - E))``; neither
    ``simplify`` here nor SymPy's factors a radicand). ``value`` itself
    when no radicand changes.

    >>> from sympy_extras.core import E, sqrt
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.marichev import _factored_radicands
    >>> _factored_radicands(sqrt(exp(2) - 2*E + 1))
    -1 + E
    """
    rule: dict[Basic, Basic] = {}
    for node in value.atoms(Pow):
        if not isinstance(node, Pow) or not isinstance(node.base, Add) or not isinstance(node.exp, Rational) \
                or node.free_symbols:
            continue
        base = _expr(node.base)
        factored = factor(base)
        if factored != base:
            replaced = pow_(factored, _expr(node.exp))
            if replaced != node:
                rule[node] = replaced
    return _expr(value.xreplace(rule)) if rule else value


#: the size (:func:`_size`) from which a value in Legendre's elliptic
#: integrals is left as the reduction wrote it
_LEGENDRE_SIZE: Final = 100


def takes_time(value: Expr) -> bool:
    """Whether :func:`tidy` runs its simplifications on ``value``: not
    on a number or a symbol, nor on a large value of Legendre's
    reduction or in square roots and logarithms, which it leaves nearly
    as it is. (The cases which take no time
    get no share of the time the cases have together,
    :class:`SharedTime`.)

    >>> from sympy_extras.core import Integer, Symbol
    >>> from sympy_extras.integrals.marichev import takes_time
    >>> takes_time(Integer(2)), takes_time(Symbol('a')**2 + 1)
    (False, True)
    """
    return bool(value.args) and not _legendre_reduction(value) and not _collected_radicals(value) \
        and not _logarithms_at_roots(value)


#: the size from which a value in square roots, logarithms and inverse
#: trigonometric functions is not given to the simplifications
_RADICALS_SIZE: Final = 40


def _with_factored_arguments(value: Expr) -> Expr:
    """``value`` with the common factors of the arguments of its
    functions, and of its terms, taken out (the numbers of those of the
    logarithms as logarithms of their own): ``atan((a + 2)/sqrt(a))``
    for ``atan((2*a + 4)/(2*sqrt(a)))``, in no time."""
    rule: dict[Basic, Basic] = {}
    for node in value.atoms(Atan, Asin, Log):
        argument = _expr(factor_terms(_expr(node.args[0])))
        if isinstance(node, Log):
            # (log(2*u) - log(u) is a number)
            content, rest = argument.as_coeff_Mul()
            if isinstance(content, Rational) and content.p > 0 and content != 1:
                rule[node] = log(content) + log(rest)
            continue
        if argument != node.args[0]:
            rule[node] = atan(argument) if isinstance(node, Atan) else asin(argument)
    changed = _expr(value.xreplace(rule)) if rule else value
    factored = _expr(factor_terms(changed))
    return min((value, changed, factored), key=_size)


def _collected_radicals(value: Expr) -> bool:
    """Whether ``value`` is a large sum of logarithms and inverse
    trigonometric functions with square roots of the parameters, as the
    reduction of the square root of a quadratic writes it
    (:mod:`sympy_extras.integrals.quadraticradicals`), one coefficient
    in lowest terms for each. The simplifications have little for it
    and took what was left of the time limit, whatever it was (the bug:
    the cases of ``t*sqrt((a + t)*(t + 1))/(b + t)`` over ``(1, 2)``,
    found in seven seconds, were tidied for twenty-three, the large ones
    without any change)."""
    if not value.has(Log, Atan, Asin) or _size(value) < _RADICALS_SIZE:
        return False
    if any(not isinstance(node, (Log, Atan, Asin, Abs)) for node in value.atoms(DefinedFunction)):
        return False
    powers = [node for node in value.atoms(Pow) if isinstance(node, Pow) and not isinstance(node.exp, Integer)]
    return any(node.free_symbols for node in powers) \
        and all(isinstance(node.exp, Rational) and node.exp.q == 2 for node in powers)


def _logarithms_at_roots(value: Expr) -> bool:
    """Whether ``value`` is a constant in logarithms at ``CRootOf``
    numbers, as the partial fractions of a rational function whose
    roots have no handy radicals write it
    (:func:`~.residues.finite_rational_integral`). The simplifications
    have nothing for it and spent seconds on each ``CRootOf`` (the bug:
    the integral of ``1/(x**4 + 2*I*x + 1)`` over ``(0, 1)``, found in a
    fraction of a second, was tidied for sixteen)."""
    if value.free_symbols or not value.has(ComplexRootOf) or not value.has(Log):
        return False
    return all(isinstance(node, (Log, Atan, Abs)) for node in value.atoms(DefinedFunction))


def _legendre_reduction(value: Expr) -> bool:
    """Whether ``value`` is a large value in Legendre's elliptic
    integrals, as their reduction writes it
    (:mod:`sympy_extras.integrals.elliptic`): a sum of products of the
    integrals with coefficients in the field of the constants, which are
    in their reduced forms. The simplifications have nothing for it and
    do not end within their limits, a quarter of the time limit each
    and for every case of the parameters (the bug: the four cases of
    ``t/sqrt(t**3 + t + a)`` over ``(0, 1)``, found in sixteen seconds,
    were tidied for fifty-five, against a time limit of thirty), and
    what the factorisation and the refinement did within theirs changed
    with the load of the machine."""
    return value.has(EllipticF, EllipticPi, EllipticE, EllipticK) and _size(value) >= _LEGENDRE_SIZE


#: the highest power of the argument which a coefficient of a combined hypergeometric function may have
_MAX_ARGUMENT_POWER: Final = 4


def _series_term(ap: Sequence[Expr], bq: Sequence[Expr], k: Expr) -> Expr:
    """The coefficient of ``z**k`` in ``hyper(ap, bq, z)``."""
    return mul(*[rf(a, k) for a in ap]) / mul(*[rf(b, k) for b in bq]) / factorial(k)


def combined_hypergeometric(value: Expr) -> Expr:
    """``value``, a sum of hypergeometric functions of one argument ``z``
    times constants and powers of ``z`` (and of such powers alone), as one
    hypergeometric function when the series of the sum is one: its
    coefficient of ``z**k`` is a hypergeometric term in ``k``, the sum of
    those of the parts, which differ from one of them by rational factors
    (parameters which differ by integers). The parameters of the sum come
    from the linear factors of that rational function; the coefficients of
    the first powers, where the parts begin, are compared exactly. The
    function is then expanded by :func:`~sympy_extras.simplify.hyperexpand.hyperexpand`.
    ``value`` itself otherwise (known bugs, batch 30: the integral of
    ``sin(a*sqrt(x**2 + b**2))/sqrt(x**2 + b**2)`` over ``(0, oo)`` came as
    ``pi*(2*1F2(-1/2; 1/2, 1; -a**2*b**2/4) - a**2*b**2*1F2(1/2; 3/2, 2;
    -a**2*b**2/4))/4``, which is ``pi*besselj(0, a*b)/2``).

    >>> from sympy_extras.core import Rational, Symbol
    >>> from sympy_extras.functions import hyper
    >>> from sympy_extras.integrals.marichev import combined_hypergeometric
    >>> w = Symbol('w', positive=True)
    >>> h = Rational(1, 2)
    >>> combined_hypergeometric(2*hyper([-h], [h, 1], -w**2/4) - w**2*hyper([h], [3*h, 2], -w**2/4))
    2*besselj(0, w)
    """
    nodes = [node for node in value.atoms(Hyper) if isinstance(node, Hyper)]
    if len(nodes) < 2:
        return value
    z = nodes[0].argument
    if not z.free_symbols or any(node.argument != z for node in nodes):
        return value
    # the parts: (constant, power of z, parameters or None for a power of z alone)
    parts: list[tuple[Expr, int, Optional[tuple[tuple[Expr, ...], tuple[Expr, ...]]]]] = []
    for term in Add.make_args(expand(value)):
        found = [f for f in Mul.make_args(term) if isinstance(f, Hyper)]
        if len(found) > 1 or any(f.has(Hyper) for f in Mul.make_args(term) if not isinstance(f, Hyper)):
            return value
        coefficient = term / found[0] if found else term
        for j in range(_MAX_ARGUMENT_POWER + 1):
            constant = cancel(coefficient / z**j)
            if not constant.free_symbols & z.free_symbols:
                break
        else:
            return value
        parts.append((constant, j, (found[0].ap, found[0].bq) if found else None))
    series = [(c, j, params) for c, j, params in parts if params is not None]
    if not series:
        return value
    lowest = min(j for _, j, _ in parts)
    reference = min(series, key=lambda part: part[1])
    if reference[1] != lowest:
        return value
    k = Dummy('k', integer=True, nonnegative=True)
    ap, bq = reference[2] if reference[2] is not None else ((), ())
    t_reference = _series_term(ap, bq, k)
    # the coefficient of z**(k + lowest) over that of the reference, for k beyond the powers alone
    ratio: Expr = Integer(0)
    for c, j, params in series:
        if params is None:
            continue
        shifted = _series_term(params[0], params[1], k - (j - lowest))
        quotient = gammasimp(shifted / t_reference)
        if not quotient.is_rational_function(k):
            return value
        ratio = ratio + c*quotient
    ratio = cancel(ratio)
    if ratio == 0:
        return value
    numerator, denominator = ratio.as_numer_denom()
    upper, lower = list(ap), list(bq)
    scale: Expr = Integer(1)
    for polynomial, into_upper in ((numerator, True), (denominator, False)):
        try:
            leading, factors = factor_list(polynomial, k)
        except (BasePolynomialError, ValueError, NotImplementedError):
            return value
        scale = scale*leading if into_upper else scale/leading
        for factor_, multiplicity in factors:
            slope = factor_.diff(k)
            if slope.has(k) or slope == 0:
                return value
            root = cancel(factor_/slope - k)
            if root.has(k) or root.is_zero is not False or (root.is_integer is True and root.is_nonpositive is True):
                return value
            if not isinstance(multiplicity, Integer):
                return value
            for _ in range(int(multiplicity)):
                # k + r = r*(r + 1)_k/(r)_k
                scale = scale*slope*root if into_upper else scale/(slope*root)
                (upper if into_upper else lower).append(root + 1)
                (lower if into_upper else upper).append(root)
    for e in list(upper):
        if e in lower:
            upper.remove(e)
            lower.remove(e)
    # the coefficients from z**lowest on: the formula against the parts added up
    highest = max(j for _, j, _ in parts)
    for m in range(highest - lowest + 3):
        direct = add(*[c*_series_term(params[0], params[1], Integer(m - (j - lowest))) if params is not None
                       else c for c, j, params in parts
                       if m - (j - lowest) >= 0 and (params is not None or m == j - lowest)])
        formula = scale*_series_term(upper, lower, Integer(m))
        if cancel(direct - formula) != 0:
            return value
    combined = scale*z**lowest*hyper(upper, lower, z)
    expanded = attempt(lambda: hyperexpand(combined), None if settings.timeout is None else settings.timeout / 8,
                       native=True)
    return combined if expanded is None else expanded


def checked_tidy(value: Expr, assumptions: Assumptions = None, condition: Boolean = true,
                 shared: Optional[SharedTime] = None) -> Expr:
    """:func:`tidy` with a safety net: the tidied value when it cannot be
    told from ``value`` numerically, ``value`` itself when the two differ
    at values of the parameters satisfying the assumptions and the
    condition (:func:`~.conditions.numerical_verdict`).

    The simplifications of :func:`tidy` (``unpolarify``, ``simplify``,
    ``refine``, the rewriting of logarithms and powers) move values across
    branch cuts when they go wrong, and they come after the value was
    checked against a quadrature: this is the check of that last step.
    Only a difference which was seen rejects the tidied form; when nothing
    could be compared, or not within a quarter of the time limit of the
    settings, it is kept, and so it is when the numerical checks of the
    settings are off. With ``shared`` (the time the cases of a value
    have together, :class:`SharedTime`) the simplifications run within
    it; the check keeps its own limit, so that a form is neither kept
    unchecked nor dropped for want of time (it takes a fraction of a
    second where the simplifications take seconds).

    Examples
    ========

    >>> from sympy_extras.core import Integer, Symbol, sqrt
    >>> from sympy_extras.functions import exp_polar, log
    >>> from sympy_extras.integrals.marichev import checked_tidy
    >>> a = Symbol('a')
    >>> checked_tidy(sqrt(a**2) + log(a*exp_polar(Integer(0))), a > 0)
    a + log(a)
    """
    tidied = tidy(value, assumptions, condition, shared)
    if tidied == value:
        return tidied
    if _new_poles(value, tidied, assumptions, condition):
        return value
    if not settings.numerical_checks:
        return tidied
    # under a time limit, as the simplifications are: the sampling asks
    # the solver for an instance of the assumptions and the condition
    # (the check is not within the time the cases share: a form which was
    # not compared is not to be kept for want of time, nor dropped)
    budget = None if settings.timeout is None else settings.timeout / 4
    verdict = attempt(lambda: numerical_verdict(value, tidied, assumptions, condition), budget, native=True)
    if verdict is False:
        return value
    return tidied


#: the values of one parameter at which a tidied form is compared with the
#: value: the half-integers from -2 to 6, where the reflection formulas of
#: the gamma functions put their poles
_LATTICE: Final = tuple(Rational(k, 2) for k in range(-4, 13))


def _new_poles(value: Expr, tidied: Expr, assumptions: Assumptions, condition: Boolean) -> bool:
    """Whether ``tidied`` is undefined (``nan`` or ``zoo``) at a value of
    one parameter on the lattice :data:`_LATTICE` at which ``value`` is
    defined, the value not excluded by the assumptions nor by the
    condition. The simplifications write ``1/gamma(-a/2)`` with ``sin(pi*a/2)``
    by the reflection formula, an entire function as a quotient with
    poles: the bug, the integral of ``x**(a - 1)*exp(-x)*cos(b*x)`` over
    ``(0, oo)`` came out with ``sin(pi*a/2)*cos(pi*a/2)*gamma(1 - a)`` in
    the denominator, ``nan`` at every integer ``a``, where the value of the
    Mellin method is defined."""
    def undefined(e: Expr) -> bool:
        return e.has(S.NaN, S.ComplexInfinity)

    for p in sorted(tidied.free_symbols & value.free_symbols, key=lambda s: s.name):
        if not isinstance(p, Symbol):
            continue
        for v in _LATTICE:
            rule: dict[Basic, Basic] = {p: v}
            try:
                if not undefined(_expr(tidied._xreplace_evaluated(rule))) \
                        or undefined(_expr(value._xreplace_evaluated(rule))):
                    continue
                held = condition._xreplace_evaluated(rule)
            except (TypeError, ValueError, ZeroDivisionError, ArithmeticError):
                continue
            if isinstance(held, BooleanFalse) or ask(ne(p, v), assumptions) is True:
                continue
            return True
    return False


def principal_polylogarithms(value: Expr) -> Expr:
    """The polylogarithms of an argument written on the Riemann surface
    of the logarithm with its projection on the complex plane as the
    argument: ``-polylog(2, a)`` for ``-polylog(2,
    -a*exp_polar(I*pi))``, the value of ``Integral(log(1 - a*t)/t, (t,
    0, 1))`` by Slater's theorem. The polar factors record the path of
    the continuation and ``unpolarify`` keeps them in a function with a
    branch cut; the numerical value of the function, which the checks
    compare with the quadrature, is that of the projection, and
    :func:`checked_tidy` compares the two forms once more.

    >>> from sympy_extras.core import I, Symbol, pi
    >>> from sympy_extras.functions import exp_polar, polylog
    >>> from sympy_extras.integrals.marichev import principal_polylogarithms
    >>> a = Symbol('a')
    >>> principal_polylogarithms(-polylog(2, -a*exp_polar(I*pi)))
    -polylog(2, a)
    """
    rule: dict[Basic, Basic] = {}
    for node in value.atoms(PolyLog):
        order, argument = _expr(node.args[0]), _expr(node.args[1])
        if not argument.has(ExpPolar, PolarLift) or order.has(ExpPolar, PolarLift):
            continue
        projected = _projected(argument)
        if not projected.has(ExpPolar, PolarLift):
            rule[node] = polylog(order, projected)
    return _expr(value.xreplace(rule)) if rule else value


def _projected(e: Expr) -> Expr:
    """A summand with its polar factors replaced by their projections on
    the complex plane (the projection of a product is the product of the
    projections, of an integer power the power of the projection)."""
    if isinstance(e, PolarLift):
        return _projected(_expr(e.args[0]))
    if isinstance(e, ExpPolar):
        return exp(_projected(_expr(e.args[0])))
    if isinstance(e, Mul):
        return mul(*[_projected(f) for f in Mul.make_args(e)])
    if isinstance(e, Pow) and e.exp.is_integer:
        return _projected(e.base)**e.exp
    return e


def _is_polar_sum(node: Basic) -> bool:
    return isinstance(node, Add) and node.has(PolarLift, ExpPolar)


def _project_sum(node: Basic) -> Basic:
    if not isinstance(node, Add):
        return node
    return add(*[_projected(t) for t in Add.make_args(node)])


def projected_sums(value: Expr) -> Expr:
    """The polar numbers in the terms of sums replaced by their projections:
    a sum is an ordinary number, which depends on the projections of its
    terms only, so that ``1 - polar_lift(w)`` is ``1 - w``, but
    ``unpolarify`` leaves the polar number in the base of a power
    (``hyperexpand`` writes ``1/sqrt(1 - polar_lift(3/25 - 4*I/25))`` for
    ``1F0(1/2;; 3/25 - 4*I/25)``, which the Marichev–Adamchik value of
    ``exp(-x)*cos(2*x)*besselj(0, x)`` over ``(0, oo)`` has; the value was
    refused as a branch which could not be resolved).

    >>> from sympy_extras.core import I, Rational, sqrt
    >>> from sympy_extras.functions import polar_lift
    >>> from sympy_extras.integrals.marichev import projected_sums
    >>> projected_sums(1/sqrt(1 - polar_lift(Rational(3, 25) - 4*I/25)))
    1/sqrt(22/25 + 4*I/25)
    """
    return _expr(value.replace(_is_polar_sum, _project_sum))


def _split_polar(m: Expr) -> tuple[Expr, Expr]:
    """``m.as_independent(exp_polar, as_Add=False)``: the factors free of
    ``exp_polar`` and the others."""
    factors = Mul.make_args(m)
    free = [f for f in factors if not f.has(ExpPolar)]
    dependent = [f for f in factors if f.has(ExpPolar)]
    return mul(*free), mul(*dependent)


def _is_polar_minus_one(e: Expr) -> bool:
    """Whether ``e`` is ``exp_polar(I*pi)``."""
    return isinstance(e, ExpPolar) and e.args[0] == I * pi


def polar_elliptic(value: Expr) -> Expr:
    """The parameter ``m*exp_polar(I*pi)`` of a Legendre elliptic function
    (``hyperexpand`` writes ``elliptic_k(4*exp_polar(I*pi)/a**2)`` for the
    Laplace transform of ``J_0(x)**2``) written ``-m``: the functions are
    analytic in the parameter off ``[1, oo)``, so the negative axis needs
    no branch.

    >>> from sympy_extras.core import I, Symbol, pi
    >>> from sympy_extras.functions import elliptic_k, exp_polar
    >>> from sympy_extras.integrals.marichev import polar_elliptic
    >>> a = Symbol('a', positive=True)
    >>> polar_elliptic(elliptic_k(4*exp_polar(I*pi)/a**2))
    elliptic_k(-4/a**2)
    """
    replacement: dict[Basic, Basic] = {}
    for node in value.atoms(EllipticK, EllipticE, EllipticF, EllipticPi):
        m = _expr(node.args[-1])
        polar, rest = _split_polar(m)
        if _is_polar_minus_one(rest) and polar.is_extended_real:
            replacement[m] = -polar
    if not replacement:
        return value
    return _xreplace(value, replacement)


def polar_lowergamma(value: Expr) -> Expr:
    """``lowergamma(a, w*exp_polar(I*pi))``, which ``hyperexpand`` writes
    for ``1F1(1; a + 1; -w)`` and no branch resolves, as the real form
    ``(-1)**a * w**a * hyper((a,), (a + 1,), w) / a`` (the series of the
    incomplete gamma function, DLMF 8.7.1, at the polar argument; the
    phase ``(-1)**a`` combines with the one of the coefficient).

    >>> from sympy_extras.core import I, Rational, Symbol, pi
    >>> from sympy_extras.functions import exp_polar, lowergamma
    >>> from sympy_extras.integrals.marichev import polar_lowergamma
    >>> w = Symbol('w', positive=True)
    >>> polar_lowergamma(lowergamma(Rational(1, 3), w*exp_polar(I*pi)))
    3*(-1)**(1/3)*w**(1/3)*hyper((1/3,), (4/3,), w)
    """
    replacement: dict[Basic, Basic] = {}
    for node in value.atoms(LowerGamma):
        a, argument = _expr(node.args[0]), _expr(node.args[1])
        # SymPy's as_independent(exp_polar): the free factors first
        polar, w = _split_polar(argument)
        if _is_polar_minus_one(polar) and w.is_positive:
            replacement[node] = Integer(-1)**a * w**a * hyper([a], [a + 1], w) / a
        elif _is_polar_minus_one(w) and polar.is_positive:
            replacement[node] = Integer(-1)**a * polar**a * hyper([a], [a + 1], polar) / a
    if not replacement:
        return value
    return _xreplace(value, replacement)


def right_half_plane_powers(value: Expr, assumptions: Assumptions = None) -> Expr:
    """``(w**2)**p`` with ``w`` a non-real number of positive real part
    under the assumptions written ``w**(2*p)`` (``sqrt((a + I*b)**2)`` is
    ``a + I*b`` for ``a > 0``): the principal argument of ``w**2`` is
    twice the one of ``w`` when ``|arg w| < pi/2``.

    >>> from sympy_extras.core import I, sqrt, symbols
    >>> from sympy_extras.integrals.marichev import right_half_plane_powers
    >>> a, b = symbols('a b', positive=True)
    >>> right_half_plane_powers(sqrt((a + I*b)**2)/(a + I*b))
    1
    """
    replacement: dict[Basic, Basic] = {}
    for node in value.atoms(Pow):
        if not isinstance(node, Pow):
            continue
        base, exponent = node.base, node.exp
        if not (isinstance(base, Pow) and base.exp == 2) or exponent.is_integer:
            continue
        w = base.base
        if w.is_extended_real or ask(element(w, Reals), assumptions):
            continue
        real_part = re(w)
        if real_part.has(Re, Im):
            continue
        if ask(real_part > 0, assumptions) is True:
            replacement[node] = w**(2 * exponent)
    if not replacement:
        return value
    return _xreplace(value, replacement)


def _order_derivative_at_zero(node: Basic) -> bool:
    """``Subs(Derivative(besseli(nu, z), nu), nu, 0)``."""
    if not isinstance(node, Subs) or node.point != (S.Zero,):
        return False
    derivative = node.expr
    if not isinstance(derivative, Derivative) or not isinstance(derivative.expr, BesselI):
        return False
    variables = derivative.variables
    return len(variables) == 1 and variables[0] == derivative.expr.args[0] and node.variables == (variables[0],)


def _minus_k0(node: Basic) -> Basic:
    """``-besselk(0, z)`` for ``Subs(Derivative(besseli(nu, z), nu), nu, 0)``."""
    if not isinstance(node, Subs) or not isinstance(node.expr, Derivative):
        return node
    return -besselk(0, _expr(node.expr.expr.args[1]))


def bessel_k_forms(value: Expr) -> Expr:
    """``besseli(-n, z)`` written as ``besseli(n, z) + 2*sin(pi*n)*besselk(n, z)/pi``
    where ``besseli(n, z)`` occurs too (the definition of the modified
    Bessel function of the second kind for a non-integer order), so that
    the ``sin(pi*n)`` of the Mellin method's value cancels: the value is then right at integer orders
    too, where the difference is `0/0` (the bug: the census's numerical
    check of `t**(n - 1)*exp(-a/t - s*t)` over `(0, oo)` divided by
    ``sin(pi*n)`` at an integer sample of ``n``).

    >>> from sympy_extras.core import pi, symbols
    >>> from sympy_extras.functions import besseli, sin
    >>> from sympy_extras.integrals.marichev import bessel_k_forms
    >>> n, z = symbols('n z')
    >>> bessel_k_forms(pi*(besseli(-n, z) - besseli(n, z))/sin(pi*n))
    2*besselk(n, z)
    """
    # the derivative in the order at 0, which the limit of the logarithmic
    # case of Slater's theorem leaves: d/dnu I_nu(z) at nu = 0 is -K_0(z)
    # (DLMF 10.38.6); exp(-k**2/(4*t) - s*t)/t over (0, oo) is 2*K_0(k*sqrt(s))
    value = _expr(value.replace(_order_derivative_at_zero, _minus_k0))
    nodes = [node for node in value.atoms(BesselI)]
    orders = {(_expr(node.args[0]), _expr(node.args[1])) for node in nodes}
    replacement: dict[Basic, Basic] = {}
    for node in nodes:
        order, argument = _expr(node.args[0]), _expr(node.args[1])
        if (-order, argument) in orders and order.could_extract_minus_sign():
            # I_{-nu} = I_nu + (2/pi) sin(nu pi) K_nu for the order written
            # with the minus sign
            replacement[node] = besseli(-order, argument) + 2 * sin(-pi * order) * besselk(-order, argument) / pi
    if not replacement:
        return value
    rewritten = cancel(_xreplace(value, replacement))
    simpler = attempt(lambda: simplify(gammasimp(rewritten)), settings.timeout, native=True)
    return rewritten if simpler is None else simpler


def real_logarithms(value: Expr, assumptions: Assumptions = None) -> Expr:
    """``log(u)`` with ``u`` negative under the assumptions written
    ``log(-u) + I*pi``, so that the imaginary parts of a real value cancel
    (the bug: ``I*c**2*(log(c**2) - log(-c**2))``, SymPy's value of the
    area of a disc of radius ``-c``, was left as it was and then refined
    to 0 under ``c < 0``).

    >>> from sympy_extras.core import I, Symbol
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.marichev import real_logarithms
    >>> c = Symbol('c')
    >>> real_logarithms(I*c**2*(log(c**2) - log(-c**2)), c < 0)
    pi*c**2
    """
    replacement: dict[Basic, Basic] = {}
    for node in value.atoms(Log):
        argument = _expr(node.args[0])
        if argument.is_extended_real is False:
            # a complex argument, 1 + 43*sqrt(771)*I/2313 (the crash: the
            # relation argument < 0 cannot be formed)
            continue
        if not argument.free_symbols:
            # a number: its sign numerically (the relation expands an
            # algebraic number with thousands of digits, and ran out of memory)
            numeric = attempt(lambda: evalf(argument, 50), settings.timeout, native=True)
            if (numeric is not None and isinstance(numeric, Float)
                    and isinstance(lt(numeric, Float(-1e-40)), BooleanTrue)):
                replacement[node] = log(-argument) + I * pi
            continue
        try:
            negative = ask(argument < 0, assumptions)
        except TypeError:
            continue
        if negative is True:
            replacement[node] = log(-argument) + I * pi
    if not replacement:
        return value
    rewritten = _xreplace(value, replacement)
    simpler = attempt(lambda: simplify(rewritten), settings.timeout, native=True)
    return rewritten if simpler is None else simpler


def _is_root_of_minus_one(node: Basic) -> bool:
    """``(-1)**q`` for a non-integer ``q``."""
    return isinstance(node, Pow) and node.base == -1 and node.exp.is_integer is not True


def _has_complex_unit(e: Expr) -> bool:
    return e.has(I) or bool(e.find(_is_root_of_minus_one))


def real_constant(value: Expr) -> Expr:
    """A constant written with ``I`` or roots of ``-1`` in real terms, by
    its real and imaginary parts simplified, when that removes them and
    is not longer; ``value`` itself otherwise (the Marichev–Adamchik value
    of ``cbrt(x)/(1 + x)`` over ``(0, 1)``, through the polar numbers of
    ``hyperexpand`` projected by :func:`projected_sums`, is
    ``-log(2) + 3 - (-1)**(2/3)*log(1 - (-1)**(1/3)) + (-1)**(1/3)*log(1 + (-1)**(2/3))``).

    >>> from sympy_extras.core import Integer, Rational
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.marichev import real_constant
    >>> w = Integer(-1)**Rational(1, 3)
    >>> real_constant(3 - log(2) - w**2*log(1 - w) + w*log(1 + w**2))
    -sqrt(3)*pi/3 - log(2) + 3
    """
    if value.free_symbols or not _has_complex_unit(value):
        return value
    z = reliable_complex(value, 15)
    if z is not None and abs(z.imag) > 1e-6 * max(1.0, abs(z.real)):
        # not a real number: no real form to find (the value of 1/(x**2 +
        # I) over (0, 1) spent seconds in the simplification)
        return value
    candidate = simplify(expand_complex(value))
    if _has_complex_unit(candidate) or _size(candidate) > _size(value):
        return value
    return candidate


def _size(e: Expr) -> int:
    n = count_ops(e, visual=False)
    return int(n) if isinstance(n, Integer) else 0


def _one_kernel(product: Product, assumptions: Assumptions) -> Optional[ConditionalValue]:
    quotient = product.matches[0].quotient(assumptions)
    point = product.alpha + 1
    value = evaluate_quotient(quotient, point)
    if value is None:
        return None
    return ConditionalValue(product.constant * value, and_(quotient.strip_condition(point), quotient.condition))


def _two_kernels(product: Product, assumptions: Assumptions) -> Optional[ConditionalValue]:
    first = product.matches[0].quotient(assumptions)
    second = product.matches[1].quotient(assumptions)
    if not first.is_gamma_quotient() or not second.is_gamma_quotient():
        return None
    point = product.alpha + 1
    # Parseval: (1/2 pi i) Integral(F(t) G(alpha + 1 - t), t) on a line in both strips
    integrand = first.times(second.compose(point, -1)).cancelled()
    nonempty: Boolean = true
    if integrand.lower != -S.Infinity and integrand.upper != S.Infinity:
        nonempty = integrand.lower < integrand.upper
        if isinstance(nonempty, BooleanFalse):
            return None
    g = mellin_barnes(integrand)
    if g is None:
        return None
    line = line_conditions(g, integrand.lower, integrand.upper)
    if line is None:
        return None
    expanded = expand_meijerg(g, assumptions)
    if expanded is None:
        return None
    return ConditionalValue(product.constant * expanded.value,
                            and_(nonempty, integrand.condition, line, expanded.condition))


def integrate_product(product: Product, assumptions: Assumptions = None,
                      regularize: bool = False) -> Optional[ConditionalValue]:
    """``Integral(product, (x, 0, oo))`` for a decomposed integrand, see
    the module documentation; ``None`` when the method does not apply.
    With ``regularize`` the strip conditions are dropped (the analytic
    continuation of the value).

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.mellin import decompose_integrand
    >>> from sympy_extras.integrals.marichev import integrate_product
    >>> x = Symbol('x')
    >>> integrate_product(decompose_integrand(x**2*exp(-x), x))
    ConditionalValue(2)
    """
    if not product.matches:
        return None
    if product.one_minus_power > 0:
        # log(1 - x)**m is the m-th derivative of (1 - x)**(b - 1) in b:
        # the Beta kernel's parameter made a symbol, the integral
        # differentiated, the parameter put back (t**2*(1 - t)**2*log(t)**2
        # *log(1 - t)**2 over (0, 1), Maxima's rtestint 206)
        beta = Dummy('beta', positive=True)
        matches: list[Match] = []
        parameter: Optional[Expr] = None
        # the condition of the kernel with its own parameter: the positive
        # symbol of the derivative drops it (the bug: (1 - t)**(b - 1)*
        # log(1 - t) over (0, 1) was -1/b**2 for every b, also for b <= 0,
        # where the integral diverges)
        kernel_condition: Boolean = true
        for m in product.matches:
            if m.kernel.name == BETA_LOWER and parameter is None:
                parameter = m.kernel.parameters[0]
                kernel_condition = m.quotient(assumptions).condition
                matches.append(Match(_beta_kernel(beta), m.beta, m.gamma, m.constant, m.cutoff))
            else:
                matches.append(m)
        if parameter is None:
            return None
        shifted = Product(product.constant, product.alpha, product.log_power, matches)
        found = integrate_product(shifted, assumptions, regularize)
        if found is None:
            return None
        value = found.value
        for _ in range(product.one_minus_power):
            value = value.diff(beta)
        return ConditionalValue(value.subs(beta, parameter),
                                and_(to_boolean(found.condition.subs(beta, parameter)), kernel_condition))
    if product.log_power > 0:
        alpha = Dummy('alpha', real=True)
        shifted = Product(product.constant, alpha, 0, product.matches, product.one_minus_power)
        found = integrate_product(shifted, assumptions, regularize)
        if found is None:
            return None
        value = found.value
        for _ in range(product.log_power):
            value = value.diff(alpha)
        return ConditionalValue(value.subs(alpha, product.alpha),
                                to_boolean(found.condition.subs(alpha, product.alpha)))
    if len(product.matches) == 1:
        found = _one_kernel(product, assumptions)
    else:
        found = _two_kernels(product, assumptions)
    if found is None or not regularize:
        return found
    # keep the conditions on the parameters of the kernels, drop the strips
    kept = [m.quotient(assumptions).condition for m in product.matches]
    return ConditionalValue(found.value, and_(*kept))


def exponential_form(term: Expr, x: Symbol) -> Expr:
    """The trigonometric and hyperbolic factors of ``term`` written as
    exponentials, so that a product of three kernels (``exp(-a x) sin(b x)
    J_0(c x)``) becomes a sum of products of two (the exponential with
    the complex scale ``a - I b``, whose condition ``Re(a - I b) > 0`` is
    decided by the real part). The exponentials of one term are combined
    into one (``exp(-a x)*exp(I b x)`` is ``exp((-a + I b) x)``).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import cosh, exp
    >>> from sympy_extras.integrals.marichev import exponential_form
    >>> x, a = symbols('x a')
    >>> exponential_form(exp(-x)*cosh(a*x), x)
    exp(x*(a - 1))/2 + exp(-x*(a + 1))/2
    """
    factors = list(Mul.make_args(term))
    sums: list[Expr] = []
    others: list[Expr] = []
    for piece in factors:
        if piece.has(x) and isinstance(piece, (Sin, Cos, Sinh, Cosh)):
            sums.append(_expr(piece.rewrite(Exp)))
        else:
            others.append(piece)
    if not sums:
        return term
    rest = mul(*others)
    summands = Add.make_args(mul(*sums).expand())
    return add(*[_combine_linear_exponentials(u * rest, x) for u in summands])


def _combine_linear_exponentials(term: Expr, x: Symbol) -> Expr:
    """The exponentials of ``term`` whose arguments are linear in ``x``
    combined into one (``exp(-a x)*exp(I b x)`` is ``exp((-a + I b) x)``),
    the others (``exp(-x**2)``, a kernel of its own) left alone.

    >>> from sympy_extras.core import I, symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.marichev import _combine_linear_exponentials
    >>> x, a, b = symbols('x a b')
    >>> _combine_linear_exponentials(exp(-a*x)*exp(I*b*x)*exp(-x**2), x)
    exp(-x**2)*exp(x*(-a + I*b))
    """
    linear: list[Expr] = []
    others: list[Expr] = []
    for factor_ in Mul.make_args(term):
        if isinstance(factor_, Exp) and factor_.has(x) and _expr(factor_.args[0]).diff(x).has(x) is False:
            linear.append(_expr(factor_.args[0]))
        else:
            others.append(factor_)
    if len(linear) < 2:
        return term
    argument = factor_terms(add(*linear))
    return mul(*others) * exp(argument)


def reduce_positive_powers(f: Expr, x: Symbol) -> Expr:
    """``(1 + b*x**g)**e`` with a positive non-integer ``e``, which has no
    Mellin transform, written as ``(1 + b*x**g)**(e - n) * (1 + b*x**g)**n``
    with ``n = ceiling(e)`` and the polynomial expanded, so that every
    term has the kernel ``(1 + b*x**g)**(e - n)`` of the table.

    >>> from sympy_extras.core import Symbol, sqrt
    >>> from sympy_extras.integrals.marichev import reduce_positive_powers
    >>> x = Symbol('x')
    >>> reduce_positive_powers(sqrt(1 + x), x)
    x/sqrt(x + 1) + 1/sqrt(x + 1)
    """
    def rewrite(node: Expr) -> Expr:
        if not isinstance(node, Pow) or not isinstance(node.base, Add):
            return node
        exponent = node.exp
        if not exponent.is_positive or exponent.is_integer is not False or exponent.has(x):
            return node
        constant, rest = node.base.as_independent(x, as_Add=True)
        if constant == 0 or monomial(rest, x) is None:
            return node
        n = ceiling(exponent)
        if not isinstance(n, Integer):
            return node
        expanded = (node.base**n).expand()
        # term by term, so that the powers of the base are not merged back
        return add(*[term * node.base**(exponent - n) for term in Add.make_args(expanded)])

    result = f
    for node in f.atoms(Pow):
        replacement = rewrite(_expr(node))
        if replacement != node:
            result = _xreplace(result, {node: replacement})
    if result == f:
        return f
    return result.expand(mul=True, multinomial=False, power_exp=False, log=False)


def mellin_integrate(f: ExprLike, x: Symbol, assumptions: Assumptions = None,
                     cutoff: Optional[str] = None, regularize: bool = False) -> Optional[ConditionalValue]:
    """``Integral(f, (x, 0, oo))`` by the Marichev–Adamchik method, or
    over ``(0, 1)`` with ``cutoff='lower'`` and over ``(1, oo)`` with
    ``cutoff='upper'``.

    Parameters
    ==========

    f : Expr
        The integrand: a sum of terms, each a constant times a power of
        ``x``, a power of ``log(x)`` and at most two kernels of the
        table of :mod:`.mellin` with arguments ``beta * x**gamma``.
    x : Symbol
    assumptions : Boolean or list of Booleans, optional
        Assumptions on the parameters, used to decide the conditions and
        to simplify the result.
    cutoff : ``'lower'``, ``'upper'`` or None
    regularize : bool
        Analytic (Riesz) regularisation: the value of the formula, which
        is analytic in the exponents, is returned beyond the strips of
        convergence too (the integral diverges there, and the value is
        its analytic continuation, e.g. ``Integral(x**(-3/2)*exp(-x),
        (x, 0, oo))`` is ``gamma(-1/2)``); the conditions on the
        parameters of the kernels are kept.

    Returns
    =======

    A :class:`~.conditions.ConditionalValue` with the value and the
    condition on the parameters (what the assumptions do not settle), or
    ``None`` when a term of the integrand is not of the form above or
    the conditions are refuted by the assumptions.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import besselk, cos, exp, log
    >>> from sympy_extras.integrals.marichev import mellin_integrate
    >>> x, s = symbols('x s')
    >>> a, nu = symbols('a nu', positive=True)
    >>> mellin_integrate(exp(-s*x)*cos(a*x), x, s > 0)
    ConditionalValue(s/(a**2 + s**2))
    >>> mellin_integrate(x**(2*nu)*besselk(nu, x), x)
    ConditionalValue(2**(2*nu)*gamma((nu + 1)/2)*gamma((3*nu + 1)/2)/2)
    >>> mellin_integrate(log(x)**2, x, cutoff='lower')
    ConditionalValue(2)
    """
    g = _distributed(to_expr(f))
    found = _mellin_integrate(to_expr(f), x, assumptions, cutoff, regularize)
    if found is None and g != f:
        # x**(a - 1)*(x/(1 + x)**2 - exp(-x)): a product with a sum,
        # distributed over its terms (expand writes (1 + x)**2 out, which
        # the table does not read; the integral was left unevaluated)
        found = _mellin_integrate(g, x, assumptions, cutoff, regularize)
    if regularize or (found is not None and found.condition is true):
        return found
    widened = _widened_strip(g, x, assumptions, cutoff)
    return found if widened is None else widened


def _distributed(f: Expr) -> Expr:
    """The products of ``f`` with a sum among their factors distributed
    over its terms, one level deep, the exponentials of each term
    combined (``exp(-b*t)*exp(-s*t)`` is ``exp(-t*(b + s))``, one kernel
    of the table, not a product of two)."""
    from sympy_extras.core.function import expand_mul
    from sympy_extras.simplify.powsimp import powsimp
    if not any(isinstance(term, Mul) and any(isinstance(factor_, Add) for factor_ in term.args)
               for term in Add.make_args(f)):
        return f
    return add(*[powsimp(term, combine='exp') for term in Add.make_args(expand_mul(f, deep=False))])


def _mellin_integrate(f: Expr, x: Symbol, assumptions: Assumptions, cutoff: Optional[str],
                      regularize: bool) -> Optional[ConditionalValue]:
    """:func:`mellin_integrate` term by term, each term in its own
    strip."""
    terms = list(Add.make_args(reduce_positive_powers(f, x)))
    total: Optional[ConditionalValue] = None
    for term in terms:
        pieces = [term]
        if decompose_integrand(term, x, cutoff) is None:
            # three kernels with trigonometric or hyperbolic factors:
            # exponentials with complex scales, two kernels per piece
            pieces = list(Add.make_args(exponential_form(term, x)))
        for piece in pieces:
            product = decompose_integrand(piece, x, cutoff)
            if product is None:
                return None
            found = integrate_product(product, assumptions, regularize)
            if found is None:
                return None
            total = found if total is None else total.add(found)
    if total is None:
        return None
    condition = decide(total.condition, assumptions)
    if condition is None:
        return None
    value = tidy(total.value, assumptions, condition)
    if value.has(ExpPolar, PolarLift, PrincipalBranch, Limit):
        # a branch which could not be resolved: not an answer
        return None
    return ConditionalValue(value, condition)


def _widened_strip(f: Expr, x: Symbol, assumptions: Assumptions, cutoff: Optional[str]) -> Optional[ConditionalValue]:
    """The value of ``x**alpha * h(x)``, ``h`` a sum free of the
    parameters, on the whole strip of convergence of the integral rather
    than on the intersection of the strips of the terms of ``h`` (the
    bug: ``x**(a - 1)*(exp(-x) - exp(-2*x))`` over ``(0, oo)`` had the
    value ``gamma(a) - gamma(a)/2**a`` for ``a > 0`` alone, where each
    exponential converges, and neither the values for ``-1 < a < 0`` nor
    the isolated value ``log(2)`` at ``a = 0``). The sum of the Mellin
    transforms of the terms, continued analytically, is meromorphic and
    agrees with the transform of ``h`` on the common strip of the terms
    when there is one, hence on the whole strip of ``h`` (the order of
    ``h`` at 0 and its decay at infinity), the poles there cancelling:
    the points at which the formula is undefined are the isolated values
    which the callers give their own cases. When the strips of the terms
    have nothing in common (``x**(a - 1)*(log(1 + x) - x)``, whose terms
    converge nowhere together but whose sum converges for ``-2 < a <
    -1``), the same holds on the range ``(0, oo)``: the transform of
    each term, a gamma quotient, is the sum of the continuations of its
    integrals over ``(0, 1)`` and ``(1, oo)``, and these add up to the
    integrals of ``h`` on its strip; a term ``c*x**p`` has the
    continuations ``c/(s + p)`` and ``-c/(s + p)``, and adds nothing.
    ``None`` when the integrand is not of that form or the orders are not
    found."""
    # each term x**alpha_i * h_i, the exponents differing by numbers
    alpha: Optional[Expr] = None
    parts: list[Expr] = []
    for term in Add.make_args(f):
        exponent: Expr = S.Zero
        rest: list[Expr] = []
        for factor_ in Mul.make_args(term):
            if isinstance(factor_, Pow) and factor_.base == x and not factor_.exp.has(x):
                exponent = exponent + factor_.exp
            elif factor_ == x:
                exponent = exponent + 1
            else:
                rest.append(factor_)
        if alpha is None:
            alpha = exponent
        shift = exponent - alpha
        if shift.free_symbols:
            return None
        parts.append(mul(pow_(x, shift), *rest))
    if alpha is None:
        return None
    h = add(*parts)
    parameters = alpha.free_symbols - {x}
    if not parameters or h.free_symbols != {x} or len(Add.make_args(h)) < 2:
        return None
    generic = _mellin_integrate(f, x, None, cutoff, False)
    if generic is None and expand(f) != f:
        generic = _mellin_integrate(expand(f), x, None, cutoff, False)
    from sympy_extras.assumptions.sat import satisfiable
    if (generic is None or satisfiable(generic.condition) is False) and cutoff is None:
        # the strips of the terms have no common point: the sum of the
        # continuations of the transforms of the terms with a kernel
        generic = _continued_terms(f, x)
    elif generic is not None and generic.condition is true:
        return None
    if generic is None or generic.value.has(ExpPolar, PolarLift, PrincipalBranch):
        return None
    strip: list[Boolean] = []
    # (on the exponent itself, as the strips of the terms are written)
    exponent = alpha + 1
    if cutoff != 'upper':
        try:
            lead = attempt(lambda: h.leadterm(x), settings.timeout, native=True)
        except (PoleError, ValueError, NotImplementedError, ArithmeticError):
            return None
        if lead is None or not isinstance(lead[1], Rational):
            return None
        strip.append(lt(-lead[1], exponent))
    if cutoff != 'lower':
        decay = _decay(h, x)
        if decay is None:
            return None
        if decay != S.Infinity:
            strip.append(lt(exponent, decay))
    condition = decide(and_(*strip), assumptions)
    if condition is None or isinstance(condition, BooleanFalse):
        return None
    value = tidy(generic.value, assumptions, condition)
    if value.has(ExpPolar, PolarLift, PrincipalBranch, Limit):
        return None
    return ConditionalValue(value, condition)


def _continued_terms(f: Expr, x: Symbol) -> Optional[ConditionalValue]:
    """The sum of the analytic continuations of the Mellin transforms of
    the terms of ``f`` over ``(0, oo)``, the terms ``c*x**p`` left out
    (their continuation is 0); ``None`` when a term is not read by the
    table or the sum is only of powers."""
    kept: list[Expr] = []
    for term in Add.make_args(f):
        rest = term.as_independent(x, as_Add=False)[1]
        if not all(factor_ == x or (isinstance(factor_, Pow) and factor_.base == x and not factor_.exp.has(x))
                   for factor_ in Mul.make_args(rest)):
            kept.append(term)
    if not kept or len(kept) == len(Add.make_args(f)) == 1:
        return None
    continued = _mellin_integrate(add(*kept), x, None, None, True)
    if continued is None or continued.condition is not true:
        # (a condition on the kernels, which carry no parameter here)
        return None
    return continued


def _decay(h: Expr, x: Symbol) -> Optional[Expr]:
    """The order of decay of ``h`` at infinity (``h ~ x**(-e)``, or the
    bound of convergence of an oscillation, ``oo`` for an exponential
    decay) as a number or ``oo``; for a sum whose order is not found as a
    whole the least order of its terms, a bound which cancellations
    between them can only raise. ``None`` when an order is not found."""
    from .brackets import _order_at_infinity
    whole = _order_at_infinity(h, x)
    if whole is not None and (isinstance(whole, Rational) or whole == S.Infinity):
        return whole
    if not isinstance(h, Add):
        return None
    least: Expr = S.Infinity
    for term in h.args:
        if not isinstance(term, Expr):
            return None
        order = _order_at_infinity(term, x)
        if order is None or not (isinstance(order, Rational) or order == S.Infinity):
            return None
        if order != S.Infinity and (least == S.Infinity or (order - least).is_negative is True):
            least = order
    return least
