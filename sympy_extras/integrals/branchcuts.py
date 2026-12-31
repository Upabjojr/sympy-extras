"""Definite integrals over a real range of functions with complex values,
by an antiderivative made continuous along the range.

The fundamental theorem of calculus, ``Integral(f, (x, a, b)) = F(b) -
F(a)``, needs an antiderivative ``F`` continuous on the closed range. An
antiderivative of a function with complex coefficients is built from
logarithms, fractional powers and inverse functions of complex
arguments; as ``x`` moves along the real range such an argument may cross
the branch cut of its function, where the principal branch jumps, and so
does ``F``: ``x*log(I*x - 1) - x + I*log(x + I)`` for ``log(I*x - 1)``
is continuous, but ``-2*I*(I*x - 1)**(3/2)/3`` for ``sqrt(I*x - 1)``
jumps by ``4/3`` at ``x = 0``, where ``I*x - 1`` crosses the negative real
axis. Jeffrey's rectifying method [Jeffrey93]_ (and [JeffreyRich94]_ for
the trigonometric substitutions) makes ``F`` continuous by adding the
jumps; for a definite integral the same is done by cutting the range at
every point where ``F`` may jump and adding the one-sided limits:

.. math::

    \\int_a^b f\\, dx = \\sum_i \\left( \\lim_{x \\to c_{i+1}^-} F(x) - \\lim_{x \\to c_i^+} F(x) \\right),

with `a = c_0 < c_1 < \\ldots < c_n = b`. A point which is not a jump
contributes nothing (its two limits cancel), so what is needed is an
exact *finite superset* of the jumps: :func:`cut_points`.

**The points.** Every function of ``F`` with a branch cut is reduced to a
*cut argument* ``u``, an expression with the property that the function
is analytic wherever its argument ``v`` is finite and ``u`` is off the
closed negative real axis: ``u = v`` for ``log(v)``, ``v**c`` (``c`` not
an integer), ``Ei(v)``, ``Ci(v)``, ``Chi(v)``, ``arg(v)``; ``u = 1 - v**2``
for ``asin``, ``acos``, ``atanh`` (cut on the reals outside ``(-1, 1)``);
``u = 1 + v**2`` for ``atan``, ``asinh`` (cut on the imaginary axis
outside ``(-I, I)``); ``u = v - 1`` for ``acosh`` (cut ``(-oo, 1]``);
``u = 1 - 1/v**2`` for ``acoth``, ``asec``, ``acsc``; ``u = 1 + 1/v**2``
for ``acot`` and ``acsch``; ``u = 1/v - 1`` for ``asech``; ``u = 1 - v``
for ``polylog(s, v)``. The poles of the meromorphic functions (``tan``,
``sec``, ``cot``, ..., and the negative integer powers) are the zeros of
an expression (``cos(v)``, the base), the *zero targets*; the entire
functions (``exp``, ``sin``, ``erf``, ``Si``, ...) and the continuous ones
(``re``, ``im``, ``conjugate``, ``Abs``) give no point. Other functions
are refused.

The points of a cut argument ``u`` which is an algebraic function of
``x`` (radicals and rational operations with Gaussian rational
coefficients) are found exactly by elimination: the radicals ``y_k =
b_k**(1/q_k)`` and the imaginary unit ``i`` (a root of ``i**2 + 1``) are
eliminated by resultants from ``T*den(u) - num(u)``, which gives a
polynomial ``S(x, T)`` with *rational* coefficients (the elimination of
``i`` multiplies by the conjugate) vanishing at ``T = u(x)``. On an
interval of the real line where ``lc_T(S)``, ``S(x, 0)`` and the
discriminant of each factor of ``S`` in ``T`` do not vanish, the roots of
``S(x, .)`` are distinct, finite and nonzero, and a real root stays real
(the roots of a real polynomial leave the real axis in conjugate pairs,
through a double root). By induction on the depth of the nodes ``u`` is
analytic there, so it follows one root of one factor (the real-analytic
functions on an interval form an integral domain): it is either never
real, and keeps the sign of its imaginary part, or real of one sign. In
both cases its function does not jump on the interval (on the cut itself
the principal branch is continuous along the cut). The real roots of
those polynomials of ``x`` inside the range are therefore a finite
superset of the jumps. Other cut arguments are solved for the zeros of
their imaginary part on the range by the native solver (``x`` real), and
all of ``u`` when it is real. The candidates at which the cut argument
is clearly off the cut (a numerical value at 60 digits whose imaginary
part, or positive real part, is far above the precision) are dropped
when the numerical checks are on: the function is analytic there.

**The values.** The integral is the sum of the one-sided limits of ``F``
at the ends of the pieces (:func:`~.antiderivative.one_sided_limit`,
the native limits); an infinite limit is a divergence, which is left to
the divergence verdicts (``None``). With the numerical checks on
(:data:`sympy_extras.settings.settings`), each limit is compared with
``F`` near the point on its side, and the value with mpmath's quadrature
of ``f`` split at the points.

The module works on the objects of :mod:`sympy_extras.core` and imports
no SymPy.

Examples
========

>>> from sympy_extras.core import Symbol, I, S
>>> from sympy_extras.functions import log, sqrt
>>> from sympy_extras.integrals.branchcuts import cut_points, continuous_definite_integral
>>> x = Symbol('x')
>>> cut_points(-2*I*(I*x - 1)**(S(3)/2)/3, x, -S.One, S.One)
[0]
>>> continuous_definite_integral(sqrt(I*x - 1), x, -S.One, S.One)
4/3 + 2*I*(-1 - I)**(3/2)/3 - 2*I*(-1 + I)**(3/2)/3

References
==========

.. [Jeffrey93] D. J. Jeffrey, *Integration to obtain expressions valid on
   domains of maximum extent*, Proceedings of ISSAC 1993, ACM, 34–41.
.. [JeffreyRich94] D. J. Jeffrey, A. D. Rich, *The evaluation of
   trigonometric integrals avoiding spurious discontinuities*, ACM
   Transactions on Mathematical Software 20 (1994) 124–135.
.. [Kahan] W. Kahan, *Branch cuts for complex elementary functions, or
   much ado about nothing's sign bit*, in The State of the Art in
   Numerical Analysis, Clarendon Press, 1987 (the cuts of the principal
   branches).
"""
from __future__ import annotations

import itertools
from typing import Callable, Final, Iterable, Optional, Sequence

import mpmath

from sympy_extras._numeric import proved_zero
from sympy_extras._timeout import attempt
from sympy_extras.assumptions.ask import Assumptions
from sympy_extras.assumptions.solve import solve
from sympy_extras.core._precision import working_digits
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic, NonRealComparison
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import DefinedFunction, expand
from sympy_extras.core.logic import Boolean
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, ImaginaryUnit, Integer, Rational, nan, oo, pi, zoo
from sympy_extras.core.power import Pow
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import Abs, Arg, Conjugate, Im, Re, Sign, im
from sympy_extras.functions.elementary.exponential import Exp, Log
from sympy_extras.functions.elementary.hyperbolic import (Acosh, Acoth, Acsch, Asech, Asinh, Atanh, Cosh, Coth, Csch,
                                                          Sech, Sinh, Tanh, cosh, sinh)
from sympy_extras.functions.elementary.trigonometric import (Acos, Acot, Acsc, Asec, Asin, Atan, Cos, Cot, Csc, Sec,
                                                             Sin, Tan, cos, sin)
from sympy_extras.functions.special.delta_functions import Heaviside
from sympy_extras.functions.special.error_functions import (ChiNode, CiNode, EiNode, Erf, Erfc, Erfi, FresnelC,
                                                            FresnelS, ShiNode, SiNode)
from sympy_extras.functions.special.zeta_functions import PolyLog
from sympy_extras.polys.complexrootof import real_roots
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, factor_list
from sympy_extras.polys.rationaltools import together
from sympy_extras.sets import Reals
from sympy_extras.settings import settings

__all__ = ['cut_arguments', 'cut_points', 'side_limit', 'continuous_definite_integral', 'complex_valued']


#: a rule giving the cut arguments of a function of one argument ``v``
_CutRule = Callable[[Expr], list[Expr]]

#: the cut arguments ``u`` of the functions with branch cuts: the function
#: of ``v`` is analytic where ``v`` is finite and ``u`` is off ``(-oo, 0]``
#: (the principal branches of [Kahan]_, those of mpmath)
_CUTS: Final[dict[type[Basic], _CutRule]] = {
    Log: lambda v: [v],
    Arg: lambda v: [v],
    EiNode: lambda v: [v],
    CiNode: lambda v: [v],
    ChiNode: lambda v: [v],
    Asin: lambda v: [1 - v**2],
    Acos: lambda v: [1 - v**2],
    Atanh: lambda v: [1 - v**2],
    Atan: lambda v: [1 + v**2],
    Asinh: lambda v: [1 + v**2],
    Acosh: lambda v: [v - 1],
    Acoth: lambda v: [1 - 1/v**2],
    Asec: lambda v: [1 - 1/v**2],
    Acsc: lambda v: [1 - 1/v**2],
    Acot: lambda v: [1 + 1/v**2],
    Acsch: lambda v: [1 + 1/v**2],
    Asech: lambda v: [1/v - 1],
}

#: the meromorphic functions, with the expression whose zeros are their poles
_POLES: Final[dict[type[Basic], Callable[[Expr], Expr]]] = {
    Tan: cos, Sec: cos, Cot: sin, Csc: sin, Tanh: cosh, Sech: cosh, Coth: sinh, Csch: sinh,
}

#: the functions continuous on the whole plane (entire, or ``re``, ``im``,
#: ``Abs``, ``conjugate``)
_CONTINUOUS: Final[tuple[type[Basic], ...]] = (
    Exp, Sin, Cos, Sinh, Cosh, Erf, Erfc, Erfi, SiNode, ShiNode, FresnelS, FresnelC, Re, Im, Abs, Conjugate)

#: the functions with jumps at the zeros of their argument
_STEPS: Final[tuple[type[Basic], ...]] = (Sign, Heaviside)

#: the largest degree in ``T`` of an eliminated relation, and the largest
#: degree of a polynomial whose real roots are taken
_MAX_DEGREE: Final = 48
_MAX_ROOT_DEGREE: Final = 160

#: the digits of the numerical decisions (which candidates are off a cut,
#: the order of the points) and the margin below which a part is a zero
_DIGITS: Final = 60
_MARGIN: Final = mpmath.mpf(10) ** -40

_COUNTER: Final = itertools.count()


def _fresh(name: str) -> Dummy:
    """A dummy with a name of its own: the typed polynomials map their
    symbols by name."""
    return Dummy('%s_%d' % (name, next(_COUNTER)))


def cut_arguments(F: Expr, x: Symbol) -> Optional[tuple[list[Expr], list[Expr]]]:
    """The cut arguments of the functions of ``F`` with branch cuts (each
    function analytic where its argument is finite and the cut argument
    is off ``(-oo, 0]``) and the zero targets (the poles of the
    meromorphic functions and of the negative powers, the jumps of
    ``sign`` and ``Heaviside`` are among their real zeros), for the nodes
    which contain ``x``; ``None`` when ``F`` has a function of ``x``
    which is not covered (``floor``, ``gamma``, ``Piecewise``, ...).

    >>> from sympy_extras.core import Symbol, I
    >>> from sympy_extras.functions import log, atan, tan, sqrt
    >>> from sympy_extras.integrals.branchcuts import cut_arguments
    >>> x = Symbol('x')
    >>> cut_arguments(log(x + I) + atan(x)/x + tan(x) + sqrt(x - I), x)
    ([x - I, x**2 + 1, x + I], [x, cos(x)])
    """
    cuts: list[Expr] = []
    zeros: list[Expr] = []

    def note(target: list[Expr], items: Sequence[Expr]) -> None:
        for item in items:
            if item not in target:
                target.append(item)

    def walk(e: Expr) -> bool:
        if not e.has(x) or e == x:
            return True
        if isinstance(e, (Add, Mul)):
            return all(walk(as_expr(arg)) for arg in e.args)
        if isinstance(e, Pow):
            base, exponent = e.base, e.exp
            if not walk(base) or not walk(exponent):
                return False
            if not base.has(x):
                # c**g(x) = exp(g(x)*log(c)): entire in g
                return True
            if isinstance(exponent, Integer):
                if exponent.is_negative:
                    note(zeros, [base])
                return True
            note(cuts, [base])
            return True
        if not isinstance(e, DefinedFunction):
            return False
        if isinstance(e, PolyLog):
            order, argument = as_expr(e.args[0]), as_expr(e.args[1])
            if order.has(x) or not walk(argument):
                return False
            note(cuts, [1 - argument])
            return True
        if len(e.args) != 1:
            return False
        v = as_expr(e.args[0])
        if not walk(v):
            return False
        if isinstance(e, _CONTINUOUS):
            return True
        rule = _CUTS.get(type(e))
        if rule is not None:
            note(cuts, rule(v))
            return True
        pole = _POLES.get(type(e))
        if pole is not None:
            note(zeros, [pole(v)])
            return True
        if isinstance(e, _STEPS):
            note(zeros, [v])
            return True
        return False

    if not walk(F):
        return None
    return cuts, zeros


class _Elimination:
    """The radicals of an algebraic expression in ``x`` written as new
    variables ``y`` with their relations ``y**q*den(b) - num(b)``, and the
    imaginary unit as a variable ``i`` with ``i**2 + 1``."""

    def __init__(self, x: Symbol) -> None:
        self.x = x
        self.i = _fresh('i')
        self.used_i = False
        self.radicals: list[tuple[Dummy, Expr]] = []
        self.known: dict[tuple[Expr, int], Dummy] = {}

    def walk(self, e: Expr) -> Optional[Expr]:
        """``e`` as a rational function of ``x``, ``i`` and the ``y``;
        ``None`` when it is not algebraic over the Gaussian rationals."""
        if e == self.x or isinstance(e, Rational):
            return e
        if isinstance(e, ImaginaryUnit):
            self.used_i = True
            return self.i
        if isinstance(e, (Add, Mul)):
            parts: list[Expr] = []
            for arg in e.args:
                walked = self.walk(as_expr(arg))
                if walked is None:
                    return None
                parts.append(walked)
            return add(*parts) if isinstance(e, Add) else mul(*parts)
        if isinstance(e, Pow):
            exponent = e.exp
            if not isinstance(exponent, Rational):
                return None
            base = self.walk(e.base)
            if base is None:
                return None
            if isinstance(exponent, Integer):
                return base**exponent
            p, q = exponent.p, exponent.q
            key = (e.base, q)
            y = self.known.get(key)
            if y is None:
                y = _fresh('y')
                numerator, denominator = together(base).as_numer_denom()
                self.radicals.append((y, expand(y**q * denominator - numerator)))
                self.known[key] = y
            return y**p
        return None

    def relation(self, u: Expr, T: Dummy) -> Optional[Expr]:
        """A polynomial ``S(x, T)`` with rational coefficients, not zero,
        which vanishes at ``T = u(x)``; ``None`` when ``u`` is not
        algebraic or the elimination degenerates."""
        walked = self.walk(u)
        if walked is None:
            return None
        numerator, denominator = together(walked).as_numer_denom()
        R = expand(T * denominator - numerator)
        steps = [(y, rel) for y, rel in reversed(self.radicals)]
        if self.used_i:
            steps.append((self.i, self.i**2 + 1))
        for v, rel in steps:
            if not R.has(v):
                continue
            others = _sorted_symbols((R.free_symbols | rel.free_symbols) - {v})
            eliminated = Poly(R, v, *others).resultant(Poly(rel, v, *others))
            R = expand(eliminated.as_expr() if isinstance(eliminated, Poly) else eliminated)
            if R == 0 or not R.has(T):
                return None
            if Poly(R, T, *_sorted_symbols(R.free_symbols - {T})).degree(T) > _MAX_DEGREE:
                return None
        if R.free_symbols - {self.x, T}:
            return None
        return R


def _sorted_symbols(symbols: Iterable[Basic]) -> list[Symbol]:
    return sorted((s for s in symbols if isinstance(s, Symbol)), key=lambda s: s.name)


def _real_roots_inside(p: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[list[Expr]]:
    """The distinct real roots of the polynomial ``p`` in ``x`` strictly
    inside ``(a, b)``; ``None`` when they cannot be had."""
    if not p.has(x):
        return []
    _, factors = factor_list(p, x)
    found: list[Expr] = []
    for factor, _ in factors:
        if not factor.has(x):
            continue
        if Poly(factor, x).degree(x) > _MAX_ROOT_DEGREE:
            return None
        for root in real_roots(factor, x):
            if root not in found and _inside(root, a, b):
                found.append(root)
    return found


def _number(e: Expr) -> Optional[mpmath.mpc]:
    """``e`` at :data:`_DIGITS` digits, ``None`` when it has no finite
    value."""
    with working_digits(_DIGITS):
        value = numeric_value(e, mpmath.mp.prec)
        if value is None or not mpmath.isfinite(value):
            return None
        return mpmath.mpc(value)


def _inside(p: Expr, a: Expr, b: Expr) -> bool:
    """Whether the real number ``p`` lies strictly between ``a`` and ``b``
    (a point too close to an end to be told from it by its value is
    taken as inside: the limits there are taken, and cancel)."""
    value = _number(p)
    if value is None:
        return True
    for end, below in ((a, True), (b, False)):
        if end in (oo, -oo):
            continue
        if p == end:
            return False
        bound = _number(end)
        if bound is None:
            return True
        difference = mpmath.re(value) - mpmath.re(bound)
        if abs(difference) < _MARGIN:
            return not proved_zero(p - end)
        if (difference < 0) == below:
            return False
    return True


def _algebraic_points(u: Expr, x: Symbol, a: Expr, b: Expr, zero: bool) -> Optional[list[Expr]]:
    """The points of ``(a, b)`` outside which the algebraic ``u`` does not
    meet ``(-oo, 0]`` from a side (or, with ``zero``, does not vanish),
    by the polynomial relation of :class:`_Elimination`; ``None`` when ``u``
    is not algebraic."""
    T = _fresh('T')
    S_ = _Elimination(x).relation(u, T)
    if S_ is None:
        return None
    _, factors = factor_list(S_, T, x)
    targets: list[Expr] = []
    for factor, _ in factors:
        if not factor.has(T):
            # the values of x at which the relation says nothing
            targets.append(factor)
            continue
        P = Poly(factor, T, x)
        degree = P.degree(T)
        leading: list[Expr] = []
        constant: list[Expr] = []
        for (power_T, power_x), coefficient in P.terms():
            if power_T == degree:
                leading.append(coefficient * x**power_x)
            if power_T == 0:
                constant.append(coefficient * x**power_x)
        targets.append(add(*leading))
        targets.append(add(*constant))
        if not zero and degree > 1:
            discriminant = P.discriminant()
            targets.append(discriminant.as_expr() if isinstance(discriminant, Poly) else discriminant)
    points: list[Expr] = []
    for target in targets:
        if not target.has(x):
            continue
        found = _real_roots_inside(target, x, a, b)
        if found is None:
            return None
        points.extend(p for p in found if p not in points)
    return points


def _facts(r: Symbol, a: Expr, b: Expr) -> list[Boolean]:
    facts: list[Boolean] = []
    if a != -oo:
        facts.append(r > a)
    if b != oo:
        facts.append(r < b)
    return facts


def _solved_zeros(w: Expr, r: Symbol, a: Expr, b: Expr) -> Optional[list[Expr]]:
    """The real zeros of ``w`` in ``r`` inside ``(a, b)`` by the native
    solver; ``None`` when they are not a finite set."""
    from .antiderivative import real_candidates
    zeros = attempt(lambda: solve(w, r, _facts(r, a, b), domain=Reals), settings.timeout, native=True)
    if zeros is None:
        return None
    found = real_candidates(zeros, r)
    if found is None:
        return None
    return [p for p in found if not p.has(r) and not p.free_symbols and _real_number(p) and _inside(p, a, b)]


def _real_number(p: Expr) -> bool:
    value = _number(p)
    return value is not None and abs(mpmath.im(value)) < _MARGIN


def _transcendental_points(u: Expr, x: Symbol, a: Expr, b: Expr, zero: bool) -> Optional[list[Expr]]:
    """The points of ``(a, b)`` outside which ``u`` does not meet ``(-oo,
    0]`` from a side (or, with ``zero``, does not vanish): the zeros of
    its imaginary part for a real ``x``, those of ``u`` itself when it is
    real, and its singularities; ``None`` when they are not found."""
    from .antiderivative import singularities
    r = Dummy('r', real=True)
    U = as_expr(u.xreplace({x: r}))
    points: list[Expr] = []
    if zero:
        targets = [U]
    else:
        imaginary = im(U)
        if imaginary.has(Re, Im, Arg):
            return None
        targets = [U] if imaginary == 0 else [imaginary]
    for target in targets:
        found = _solved_zeros(target, r, a, b)
        if found is None:
            return None
        points.extend(p for p in found if p not in points)
    singular = attempt(lambda: singularities(U, r, _facts(r, a, b)), settings.timeout, native=True)
    if singular is None:
        return None
    points.extend(p for p in singular if not p.free_symbols and p not in points and _real_number(p)
                  and _inside(p, a, b))
    return points


def _off_the_cut(u: Expr, x: Symbol, point: Expr, zero: bool) -> bool:
    """Whether ``u`` at the point is clearly off ``(-oo, 0]`` (or, with
    ``zero``, clearly not zero): its value at :data:`_DIGITS` digits has an
    imaginary part or a positive real part far above the precision."""
    value = _number(as_expr(u.xreplace({x: point})))
    if value is None:
        return False
    if zero:
        return abs(value) > _MARGIN
    return abs(mpmath.im(value)) > _MARGIN or mpmath.re(value) > _MARGIN


def cut_points(F: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[list[Expr]]:
    """The points of the real range ``(a, b)``, sorted, outside which the
    functions of ``F`` with branch cuts, poles or steps neither jump nor
    are singular, as ``x`` moves along the range: a finite superset of the
    discontinuities of ``F``, found exactly (see the module docstring).
    With the numerical checks on, the candidates at which no function is
    near its cut are dropped. ``None`` when a function is not covered or
    the points are not found. ``F`` has no parameter.

    >>> from sympy_extras.core import Symbol, I, S
    >>> from sympy_extras.functions import log, sqrt, acot
    >>> from sympy_extras.integrals.branchcuts import cut_points
    >>> x = Symbol('x')
    >>> cut_points(log(2*x + 2*sqrt(x**2 + I*x - 3) + I), x, -S.One, S.One)
    [0]
    >>> cut_points(acot(x - 1) + log(x**2 - 1/S(4)), x, S.Zero, S(2))
    [1/2, 1]
    """
    if F.free_symbols - {x}:
        return None
    found = cut_arguments(F, x)
    if found is None:
        return None
    cuts, targets_of_zeros = found
    zeros: list[Expr] = []
    for w in targets_of_zeros:
        zeros.extend(v for v in _zero_factors(w, x) if v not in zeros)
    points: list[Expr] = []
    for targets, zero in ((cuts, False), (zeros, True)):
        for u in targets:
            located: Optional[list[Expr]]
            try:
                located = _algebraic_points(u, x, a, b, zero)
            except BasePolynomialError:
                located = None
            if located is None:
                located = _transcendental_points(u, x, a, b, zero)
            if located is None:
                return None
            for p in located:
                if p in points:
                    continue
                if settings.numerical_checks and _off_the_cut(u, x, p, zero):
                    continue
                points.append(p)
    # (a point dropped for one function may be kept for another: drop it
    # only when every function is off its cut there)
    kept: list[Expr] = []
    for p in points:
        if settings.numerical_checks and all(_off_the_cut(u, x, p, False) for u in cuts) \
                and all(_off_the_cut(w, x, p, True) for w in zeros):
            continue
        kept.append(p)
    return _sorted_points(kept)


def _zero_factors(w: Expr, x: Symbol) -> list[Expr]:
    """Expressions whose real zeros include those of ``w``: the factors of
    a product, the bases of positive powers, ``sin(v)`` for ``tan(v)``, none
    for the functions which never vanish (``exp``, ``sec``, ``csc``,
    ``sech``, ``csch``: the solver spent ten seconds on ``sec(z - 1) = 0``)."""
    if not w.has(x):
        return []
    if isinstance(w, Mul):
        found: list[Expr] = []
        for factor in w.args:
            found.extend(v for v in _zero_factors(as_expr(factor), x) if v not in found)
        return found
    if isinstance(w, Pow) and not w.exp.has(x):
        return _zero_factors(w.base, x) if w.exp.is_positive is True else [] if w.exp.is_negative is True else [w]
    if isinstance(w, (Exp, Sec, Csc, Sech, Csch)):
        return []
    if isinstance(w, (Tan, Cot, Tanh, Coth)):
        v = as_expr(w.args[0])
        return [{Tan: sin, Cot: cos, Tanh: sinh, Coth: cosh}[type(w)](v)]
    return [w]


def _sorted_points(points: list[Expr]) -> Optional[list[Expr]]:
    """The real numbers sorted by their values, equal ones once; ``None``
    when two of them cannot be told apart."""
    valued: list[tuple[mpmath.mpf, Expr]] = []
    for p in points:
        value = _number(p)
        if value is None:
            return None
        valued.append((mpmath.re(value), p))
    valued.sort(key=lambda pair: pair[0])
    result: list[tuple[mpmath.mpf, Expr]] = []
    for value, p in valued:
        if result and abs(value - result[-1][0]) < _MARGIN:
            if proved_zero(p - result[-1][1]):
                continue
            return None
        result.append((value, p))
    return [p for _, p in result]


# ---------------------------------------------------------------------------
# One-sided limits node by node

#: the digits at which a node is evaluated next to a point, the step
#: towards the point (and the distance far out on an infinite range): an
#: argument at a branch point of a nested radical moves by a root of the step
_SIDE_DIGITS: Final = 90
_NEAR: Final = mpmath.mpf(10) ** -64
_FAR: Final = mpmath.mpf(10) ** 64

#: the limits at infinity of the functions which have one there whatever
#: the direction (``0`` for ``acoth``, an infinity, ``zoo``, for ``log``),
#: and the candidates of those whose limit depends on the direction
#: (``atan`` tends to ``pi/2`` or ``-pi/2``)
_AT_INFINITY: Final[dict[type[Basic], Expr]] = {
    Log: zoo, Asinh: zoo, Acosh: zoo, Asin: zoo, Acos: zoo, Acoth: S.Zero, Acot: S.Zero, Acsc: S.Zero,
    Acsch: S.Zero, Asec: pi / 2, Asech: zoo,
}
_DIRECTIONS_AT_INFINITY: Final[dict[type[Basic], tuple[Expr, ...]]] = {
    Atan: (pi / 2, -pi / 2), Atanh: (I * pi / 2, -I * pi / 2),
}

#: the limits of the functions of ``1/v`` as ``v`` tends to 0 (their cut
#: arguments tend to infinity), or their candidates
_AT_ZERO: Final[dict[type[Basic], tuple[Expr, ...]]] = {
    Acoth: (I * pi / 2, -I * pi / 2), Acot: (pi / 2, -pi / 2), Asec: (zoo,), Acsc: (zoo,), Acsch: (zoo,),
    Asech: (zoo,),
}

#: the functions with a branch cut whose singularities are logarithmic
#: (they grow like the logarithm of an algebraic argument)
_LOGARITHMIC: Final[tuple[type[Basic], ...]] = (
    Log, Asin, Acos, Atan, Acot, Asec, Acsc, Asinh, Acosh, Atanh, Acoth, Asech, Acsch)


def _infinite(value: Expr) -> bool:
    return value.has(oo, -oo, zoo)


#: the functions which are infinite at every branch point of their cut
#: argument (``log(0)``, ``atan(I)``, ``atanh(1)``, ``acoth(1)``,
#: ``acot(I)``, ``Ei(0)``, ``Ci(0)``, ``Chi(0)``); ``asin(1)``,
#: ``asinh(I)``, ``acosh(1)``, ``asec(1)``, ... are finite
_INFINITE_AT_BRANCH_POINTS: Final[tuple[type[Basic], ...]] = (Log, Atan, Acot, Atanh, Acoth, EiNode, CiNode, ChiNode)


def _infinite_at_branch_points(e: Expr) -> bool:
    """Whether ``e`` is infinite where its cut argument vanishes: the
    functions of :data:`_INFINITE_AT_BRANCH_POINTS`, the powers whose
    exponent has a negative real part, ``polylog(s, 1)`` for ``s <= 1``;
    ``True`` when undecided (the limit is then refused)."""
    if isinstance(e, _INFINITE_AT_BRANCH_POINTS):
        return True
    if isinstance(e, Pow):
        return as_expr(e.exp).is_extended_real is not True or as_expr(e.exp).is_positive is not True
    if isinstance(e, PolyLog):
        order = as_expr(e.args[0])
        return not (order.is_extended_real is True and (order - 1).is_positive is True)
    return False


class _SideLimit:
    """The limit of an expression as ``x`` tends to ``point`` from one side
    (``side`` ``1`` from above, ``-1`` from below), computed node by node
    from the limits of the arguments: a function continuous at the limit
    of its argument takes its value there; a function with a branch cut
    whose cut argument (:data:`_CUTS`) tends to a point of the open
    negative axis takes the value of one side of the cut, which is one of
    a few exact candidates (the principal value ``P``, ``conjugate(P)``,
    ``-conjugate(P)``, ``P`` plus a multiple of ``I*pi``, ``P*exp(2*pi*I*c)``
    for a power with exponent ``c``) told apart by the value of the node
    next to the point (they differ by the jump, the node by the step
    taken); a node whose argument tends to infinity, or a sum or a product
    whose parts' limits do not combine (``0*oo``, ``oo - oo``), falls back
    to the native limit (:func:`~.antiderivative.one_sided_limit`) of that
    node alone, whose expression is smaller than ``F``. The values are
    exact numbers, ``oo``, ``-oo`` or ``zoo`` (an infinity whose direction
    is not kept); ``None`` when a limit is not found."""

    def __init__(self, x: Symbol, point: Expr, side: int, assumptions: Assumptions) -> None:
        self.x = x
        self.point = point
        self.side = side
        self.assumptions = assumptions
        self.direction = '+' if side > 0 else '-'
        self.known: dict[Expr, Optional[Expr]] = {}
        self.near: Optional[mpmath.mpc] = None
        with working_digits(_SIDE_DIGITS):
            if point == oo:
                self.near = mpmath.mpc(_FAR)
            elif point == -oo:
                self.near = mpmath.mpc(-_FAR)
            else:
                centre = numeric_value(point, mpmath.mp.prec)
                if centre is not None:
                    self.near = mpmath.mpc(mpmath.re(centre) + side * _NEAR)

    def limit(self, e: Expr) -> Optional[Expr]:
        if e in self.known:
            return self.known[e]
        value = self._limit(e)
        if value is not None and value.has(nan):
            value = None
        self.known[e] = value
        return value

    def _fallback(self, e: Expr) -> Optional[Expr]:
        """The native limit of ``e`` alone; ``zoo`` for an infinity."""
        from .antiderivative import one_sided_limit
        value = one_sided_limit(e, self.x, self.point, self.direction, self.assumptions)
        return value

    def _limit(self, e: Expr) -> Optional[Expr]:
        x = self.x
        if not e.has(x):
            return e
        if e == x:
            return self.point
        if isinstance(e, Add):
            # the terms with a finite limit apart, the native limit of the
            # sum of the others (two logarithms of arguments tending to 0
            # whose difference has a limit)
            finite: list[Expr] = []
            trouble: list[Expr] = []
            for arg in e.args:
                value = self.limit(as_expr(arg))
                if value is None or _infinite(value):
                    trouble.append(as_expr(arg))
                else:
                    finite.append(value)
            if len(trouble) == 1:
                rest = self.limit(trouble[0])
            elif trouble:
                rest = self._logarithm_sum(trouble)
                if rest is None:
                    rest = self._fallback(add(*trouble))
            else:
                rest = S.Zero
            if rest is None:
                return None
            combined = add(*finite, rest)
            return None if combined.has(nan) else combined
        if isinstance(e, Mul):
            values: list[Expr] = []
            for arg in e.args:
                value = self.limit(as_expr(arg))
                if value is None:
                    return self._fallback(e)
                values.append(value)
            product = mul(*values)
            if not product.has(nan):
                return product
            if all((value == 0 and self._algebraic(as_expr(arg))) or not _infinite(value) and value != 0
                   or (_infinite(value) and self._logarithmic(as_expr(arg))) for arg, value in zip(e.args, values)):
                # an algebraic function tending to 0, which does so like a
                # power of the distance to the point, times functions of
                # logarithmic growth (a logarithm of an algebraic function,
                # which grows at most like a power): 0
                return S.Zero
            return self._fallback(e)
        if isinstance(e, Pow):
            if e.exp.has(x):
                return self._fallback(e)
            base = self.limit(e.base)
            if base is None:
                return self._fallback(e)
            if isinstance(e.exp, Integer):
                value = base**e.exp
                return self._fallback(e) if value.has(nan) else value
            return self._branch(e, base)
        if not isinstance(e, DefinedFunction):
            return self._fallback(e)
        if isinstance(e, PolyLog):
            if e.args[0].has(x):
                return self._fallback(e)
            argument = as_expr(e.args[1])
        elif len(e.args) == 1:
            argument = as_expr(e.args[0])
        else:
            return self._fallback(e)
        inner = self.limit(argument)
        if inner is None:
            return self._fallback(e)
        if type(e) in _CUTS or isinstance(e, PolyLog):
            return self._branch(e, inner)
        if _infinite(inner):
            return self._fallback(e)
        if isinstance(e, _STEPS) and proved_zero(inner):
            return self._fallback(e)
        if isinstance(e, _CONTINUOUS) or type(e) in _POLES or isinstance(e, _STEPS):
            value = _applied(e, inner)
            return self._fallback(e) if value.has(nan) else value
        return self._fallback(e)

    def _algebraic(self, e: Expr) -> bool:
        """Whether ``e`` is an algebraic function of ``x`` (radicals of
        Gaussian rational functions)."""
        return _Elimination(self.x).walk(e) is not None

    def _logarithmic(self, e: Expr) -> bool:
        """Whether ``e``, whose limit is infinite, grows at most like a power
        of the logarithm of the distance to the point: a function of
        logarithmic growth (``log``, ``asinh``, ``acosh``, ``asin``,
        ``acos``) of an algebraic argument, its positive integer powers,
        sums and products with terms and factors of finite limit."""
        if isinstance(e, _LOGARITHMIC):
            return self._algebraic(as_expr(e.args[0]))
        if isinstance(e, (EiNode, CiNode, ChiNode)):
            # (at 0: at infinity Ei and Chi grow exponentially)
            inner = self.limit(as_expr(e.args[0]))
            return inner is not None and not _infinite(inner) and self._algebraic(as_expr(e.args[0]))
        if isinstance(e, Pow):
            return isinstance(e.exp, Integer) and e.exp.is_positive is True and self._logarithmic(e.base)
        if isinstance(e, (Add, Mul)):
            for arg in e.args:
                value = self.limit(as_expr(arg))
                if value is None:
                    return False
                if _infinite(value) and not self._logarithmic(as_expr(arg)):
                    return False
                if isinstance(e, Mul) and value == 0:
                    return False
            return True
        return False

    def _logarithm_sum(self, terms: Sequence[Expr]) -> Optional[Expr]:
        """The limit of a sum of logarithms ``c*n_j*log(A_j)`` (``c`` a
        number, the ``n_j`` integers, the ``A_j`` algebraic) whose terms
        are infinite: ``c*(log(L) + 2*pi*I*k)`` with ``L`` the limit of
        ``prod(A_j**n_j)`` and the integer ``k`` (``|k|`` at most the sum of
        the ``|n_j|``, the principal arguments being in ``(-pi, pi]``) read
        from the value of the sum next to the point; ``None`` otherwise."""
        from sympy_extras.functions.elementary.exponential import log
        common: Optional[Expr] = None
        powers: list[tuple[Expr, int]] = []
        for term in terms:
            coefficient, rest = term.as_independent(self.x, as_Add=False)
            if not isinstance(rest, Log) or not self._algebraic(as_expr(rest.args[0])):
                return None
            if common is None:
                common = coefficient
            ratio = coefficient / common
            if not isinstance(ratio, Integer):
                return None
            powers.append((as_expr(rest.args[0]), int(ratio)))
        if common is None:
            return None
        product = together(mul(*(A**n for A, n in powers)))
        L = self.limit(product)
        if L is None or _infinite(L) or proved_zero(L):
            return None
        turns = sum(abs(n) for _, n in powers)
        candidates = [common * (log(L) + 2 * k * pi * I) for k in range(-turns, turns + 1)]
        return self._nearest(add(*terms), candidates)

    def _branch(self, e: Expr, inner: Expr) -> Optional[Expr]:
        """The limit of a function with a branch cut whose argument tends to
        ``inner``."""
        if _infinite(inner):
            if isinstance(e, Pow):
                if e.exp.is_extended_real is True:
                    return zoo if e.exp.is_positive is True else S.Zero
                return self._fallback(e)
            at_infinity = _AT_INFINITY.get(type(e))
            if at_infinity is not None:
                return at_infinity
            directions = _DIRECTIONS_AT_INFINITY.get(type(e))
            picked = None if directions is None else self._nearest(e, directions)
            return self._fallback(e) if picked is None else picked
        principal = _applied(e, inner)
        if principal.has(nan):
            return self._fallback(e)
        arguments = _cut_arguments_of(e, inner)
        if arguments is None:
            return self._fallback(e)
        on_the_cut = False
        for u in arguments:
            value = _number(u)
            if value is None:
                # the cut argument is infinite: the argument of acoth(v),
                # acot(v), ... tends to 0
                at_zero = _AT_ZERO.get(type(e))
                if at_zero is None:
                    return self._fallback(e)
                if len(at_zero) == 1:
                    return at_zero[0]
                picked = self._nearest(e, at_zero)
                return self._fallback(e) if picked is None else picked
            if abs(value) < _MARGIN:
                # a branch point: the value there, finite or not, is the
                # limit from every direction; the logarithmic ones are
                # infinite even where the principal value is not seen to
                # be (atan(sqrt(1 - I)/sqrt(-1 + I)) is atan(I): the
                # integral of z/((z - 1)*sqrt(1 - I*z)) over (0, 1) came
                # out finite without the numerical checks)
                return zoo if _infinite(principal) or _infinite_at_branch_points(e) else principal
            if abs(mpmath.im(value)) <= _MARGIN and mpmath.re(value) < 0:
                on_the_cut = True
        if not on_the_cut:
            return principal
        if _infinite(principal):
            return self._fallback(e)
        picked = self._side_of_the_cut(e, principal)
        return self._fallback(e) if picked is None else picked

    def _side_of_the_cut(self, e: Expr, principal: Expr) -> Optional[Expr]:
        """The value of the side of the cut which ``e`` comes from: the
        candidate nearest to the value of ``e`` next to the point, when it
        is near and the others are not."""
        from sympy_extras.functions.elementary.complexes import conjugate
        from sympy_extras.functions.elementary.exponential import exp
        candidates: list[Expr] = [principal]
        if isinstance(e, Pow):
            turn = exp(2 * pi * I * e.exp)
            candidates += [principal / turn, principal * turn]
        elif isinstance(e, Arg):
            candidates += [principal - 2 * pi, principal + 2 * pi]
        else:
            conjugated = conjugate(principal)
            candidates += [conjugated, -conjugated]
            candidates += [principal + k * pi * I for k in (-2, 2, -1, 1)]
        return self._nearest(e, candidates)

    def _nearest(self, e: Expr, candidates: Sequence[Expr]) -> Optional[Expr]:
        """The candidate nearest to the value of ``e`` next to the point,
        when it is near and the others are not."""
        if self.near is None:
            return None
        with working_digits(_SIDE_DIGITS):
            try:
                target = _compiled(e, self.x)(self.near)
            except (ValueError, ZeroDivisionError, OverflowError):
                return None
            if not mpmath.isfinite(target):
                return None
            scale = 1 + abs(target)
            close: list[tuple[mpmath.mpf, Expr]] = []
            for candidate in candidates:
                value = numeric_value(candidate, mpmath.mp.prec)
                if value is None:
                    continue
                close.append((abs(mpmath.mpc(value) - target), candidate))
        close.sort(key=lambda pair: pair[0])
        # the nearest candidate, near, and every other value far beside it
        # (a candidate at the distance of the nearest is the same number)
        if not close or close[0][0] > mpmath.mpf(10) ** -8 * scale:
            return None
        best = close[0][0]
        for distance, _ in close[1:]:
            if distance <= best + mpmath.mpf(10) ** -40 * scale:
                continue
            if distance <= 10**4 * best:
                return None
        return close[0][1]


def _applied(e: Expr, argument: Expr) -> Expr:
    """The function (or power) of ``e`` applied to ``argument`` in place
    of its argument depending on ``x``, evaluated."""
    if isinstance(e, Pow):
        return argument**e.exp
    if isinstance(e, PolyLog):
        return PolyLog.apply(as_expr(e.args[0]), argument)
    assert isinstance(e, DefinedFunction)
    return type(e).apply(argument)


def _cut_arguments_of(e: Expr, argument: Expr) -> Optional[list[Expr]]:
    """The cut arguments of the function of ``e`` at ``argument``."""
    if isinstance(e, Pow):
        return [argument]
    if isinstance(e, PolyLog):
        return [1 - argument]
    rule = _CUTS.get(type(e))
    return None if rule is None else rule(argument)


def side_limit(F: Expr, x: Symbol, point: Expr, side: int, assumptions: Assumptions = None) -> Optional[Expr]:
    """``lim F(x)`` as ``x`` tends to ``point`` from above (``side = 1``) or
    from below (``side = -1``), node by node (:class:`_SideLimit`): an
    exact number, ``oo``, ``-oo`` or ``zoo`` for an infinite limit, ``None``
    when it is not found. The side of a branch cut is told by the
    value of the node next to the point among exact candidates.

    >>> from sympy_extras.core import Symbol, I, S
    >>> from sympy_extras.functions import sqrt, log
    >>> from sympy_extras.integrals.branchcuts import side_limit
    >>> x = Symbol('x')
    >>> side_limit(sqrt(I*x - 1), x, S.Zero, 1), side_limit(sqrt(I*x - 1), x, S.Zero, -1)
    (I, -I)
    >>> side_limit(x*log(x), x, S.Zero, 1)
    0
    """
    return _SideLimit(x, point, side, assumptions).limit(F)


# ---------------------------------------------------------------------------
# Numerical checks

#: a function of one complex variable evaluated by mpmath
_Numeric = Callable[[mpmath.mpc], mpmath.mpc]


def _compiled(e: Expr, x: Symbol) -> _Numeric:
    """``e`` as a function of ``x`` evaluated by mpmath at its working
    precision by the numerical rules of the nodes; ``ValueError`` for a
    node without one."""
    if e == x:
        return lambda z: z
    if not e.has(x):
        value = numeric_value(e, mpmath.mp.prec)
        if value is None:
            raise ValueError("%s has no numerical value" % (e,))
        constant = mpmath.mpc(value)
        return lambda z: constant
    if isinstance(e, (Add, Mul)):
        parts = [_compiled(as_expr(arg), x) for arg in e.args]
        if isinstance(e, Add):
            return lambda z: mpmath.fsum(part(z) for part in parts)
        return lambda z: mpmath.fprod(part(z) for part in parts)
    if isinstance(e, Pow):
        base, exponent = _compiled(e.base, x), _compiled(e.exp, x)
        return lambda z: mpmath.power(base(z), exponent(z))
    if isinstance(e, DefinedFunction):
        node = e
        arguments = [_compiled(as_expr(arg), x) for arg in e.args]

        def evaluate(z: mpmath.mpc) -> mpmath.mpc:
            value = node.numeric([argument(z) for argument in arguments])
            if value is None:
                raise ValueError("%s is undefined at %s" % (node, z))
            return mpmath.mpc(value)
        return evaluate
    raise ValueError("%s has no numerical rule" % (e,))


#: the steps towards a finite point (and the values far out on an infinite
#: range) at which a limit is compared with the function
_STEPS_TOWARDS: Final = (mpmath.mpf(10) ** -12, mpmath.mpf(10) ** -24)
_FAR_OUT: Final = (mpmath.mpf(10) ** 12, mpmath.mpf(10) ** 24)


def _limit_agrees(F: _Numeric, point: Expr, side: int, value: Expr) -> bool:
    """Whether ``F`` near ``point`` on the ``side`` (``1`` above, ``-1``
    below) tends to ``value``: its distance to it at two steps is small
    and does not grow."""
    with working_digits(_DIGITS):
        target = numeric_value(value, mpmath.mp.prec)
        if target is None:
            return False
        if point in (oo, -oo):
            sign = 1 if point == oo else -1
            nodes = [mpmath.mpc(sign * far) for far in _FAR_OUT]
        else:
            centre = numeric_value(point, mpmath.mp.prec)
            if centre is None:
                return False
            nodes = [mpmath.mpc(mpmath.re(centre) + side * step) for step in _STEPS_TOWARDS]
        distances: list[mpmath.mpf] = []
        for z in nodes:
            try:
                distances.append(abs(F(z) - target))
            except (ValueError, ZeroDivisionError, OverflowError):
                return False
        scale = 1 + abs(target)
        return bool(distances[-1] <= mpmath.mpf(10) ** -6 * scale and distances[-1] <= distances[0] + _MARGIN)


def _quadrature_agrees(f: Expr, x: Symbol, bounds: Sequence[Expr], value: Expr) -> Optional[bool]:
    """Whether ``value`` agrees with mpmath's quadrature of ``f`` over the
    pieces between the ``bounds``: ``None`` when the quadrature is not
    accurate enough to tell."""
    with working_digits(30):
        try:
            g = _compiled(f, x)
        except ValueError:
            return None
        nodes: list[mpmath.mpf] = []
        for bound in bounds:
            if bound == oo:
                nodes.append(mpmath.inf)
            elif bound == -oo:
                nodes.append(-mpmath.inf)
            else:
                number = numeric_value(bound, mpmath.mp.prec)
                if number is None:
                    return None
                nodes.append(mpmath.re(number))
        expected = numeric_value(value, mpmath.mp.prec)
        if expected is None:
            return None

        def h(t: mpmath.mpf) -> mpmath.mpc:
            return g(mpmath.mpc(t))
        try:
            total, error = mpmath.quad(h, nodes, error=True, maxdegree=8)
        except (ValueError, ZeroDivisionError, OverflowError):
            return None
        scale = 1 + abs(total)
        if not mpmath.isfinite(total) or error > mpmath.mpf(10) ** -12 * scale:
            return None
        return bool(abs(total - expected) <= mpmath.mpf(10) ** -10 * scale)


# ---------------------------------------------------------------------------
# The integral


def complex_valued(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike) -> bool:
    """Whether the integrand ``f`` without parameters has values which are
    not real on the finite real range ``(a, b)``: ``I`` in ``f``, or a value
    with an imaginary part at one of three inner points (``acoth(x)`` on
    ``(0, 1)``). ``False`` for an infinite range without ``I``, and when the
    values are not found; a test for :func:`continuous_definite_integral`
    to be tried first.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, I, S
    >>> from sympy_extras.functions import acoth, log
    >>> from sympy_extras.integrals.branchcuts import complex_valued
    >>> x = Symbol('x')
    >>> complex_valued(log(I*x - 1), x, -S.One, S.One), complex_valued(acoth(x), x, S.Zero, S.One)
    (True, True)
    >>> complex_valued(acoth(x), x, S(2), S(3))
    False
    """
    f_, a_, b_ = to_expr(f), to_expr(a), to_expr(b)
    if f_.free_symbols - {x} or a_.free_symbols or b_.free_symbols:
        return False
    if f_.has(ImaginaryUnit):
        return True
    if a_ in (oo, -oo) or b_ in (oo, -oo):
        return False
    for t in (Rational(2371, 10000), Rational(1, 2), Rational(7713, 10000)):
        value = _number(as_expr(f_.xreplace({x: a_ + (b_ - a_) * t})))
        if value is not None and abs(mpmath.im(value)) > _MARGIN * (1 + abs(value)):
            return True
    return False


def continuous_definite_integral(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                                 antiderivative: Optional[Expr] = None,
                                 assumptions: Assumptions = None) -> Optional[Expr]:
    """``Integral(f, (x, a, b))`` over a real range for an integrand
    without parameters (complex coefficients allowed), from an
    antiderivative made continuous along the range: the range is cut at
    the :func:`cut_points` of the antiderivative and the one-sided limits
    (:func:`side_limit`) at the ends of the pieces are added (Jeffrey's
    rectification, see the module docstring). The ``antiderivative`` is
    computed by :func:`~.antiderivative.antiderivative` unless given; when
    there is none for a sum, the terms are integrated one by one. The value
    is expanded or simplified when that makes it smaller.

    ``None`` when there is no antiderivative, a point or a limit is not
    found, a limit is infinite (the integral diverges: the divergence is
    not claimed here, :mod:`.divergence` proves it), or, with the
    numerical checks on, a limit or the value disagrees with the numbers
    (each limit with the antiderivative next to its point, the value with
    mpmath's quadrature over the pieces).

    Examples
    ========

    >>> from sympy_extras.core import Symbol, I, S
    >>> from sympy_extras.functions import log, sqrt
    >>> from sympy_extras.integrals.branchcuts import continuous_definite_integral
    >>> z = Symbol('z')
    >>> continuous_definite_integral(log(I*z - 1), z, -S.One, S.One)
    -2 + log(2) + pi/2

    The antiderivative ``log(2*z + 2*sqrt(z**2 + I*z - 1) + I)`` of
    ``1/sqrt(z**2 + I*z - 1)`` jumps at ``z = 0``, where the radicand
    crosses the negative axis:

    >>> continuous_definite_integral(1/sqrt(z**2 + I*z - 1), z, -S.One, S.One)
    -log(3) - I*pi + log(2 + I + 2*sqrt(I)) - log(-2 + 2*sqrt(-I) + I)
    """
    f_, a_, b_ = to_expr(f), to_expr(a), to_expr(b)
    if f_.free_symbols - {x} or a_.free_symbols or b_.free_symbols:
        return None
    for end in (a_, b_):
        if end not in (oo, -oo) and not _real_number(end):
            return None
    order = _order(a_, b_)
    if order is None:
        return None
    if order == 0:
        return S.Zero
    if order < 0:
        reversed_ = continuous_definite_integral(f_, x, b_, a_, antiderivative, assumptions)
        return None if reversed_ is None else -reversed_
    budget = None if settings.timeout is None else settings.timeout / 20
    if attempt(lambda: _has_a_pole(f_, x, a_, b_, assumptions), budget, native=True) is True:
        # divergent: refused at once, before the antiderivative
        return None
    if antiderivative is None:
        pieces = _without_absolute_values(f_, x, a_, b_)
        if pieces is not None:
            # |u| of a real polynomial u written u or -u between its zeros
            # (log(Abs(z - 1)) + 1/sqrt(z**2 + I*z - 1) over (-1, 1))
            total: Expr = S.Zero
            for g, lower, upper in pieces:
                part = continuous_definite_integral(g, x, lower, upper, None, assumptions)
                if part is None:
                    return None
                total = total + part
            return _tidied(total)
    found = _integral(f_, x, a_, b_, antiderivative, assumptions)
    if found is None and antiderivative is None and isinstance(f_, Add):
        # the terms one by one: an antiderivative of each, where the sum
        # had none (sqrt(z**2 - I*z - 2) + cos(z - 1))
        found = S.Zero
        for term in f_.args:
            part = _integral(as_expr(term), x, a_, b_, None, assumptions)
            if part is None:
                return None
            found = found + part
    return None if found is None else _tidied(found)


def _without_absolute_values(f: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[list[tuple[Expr, Expr, Expr]]]:
    """The pieces of ``(a, b)`` between the zeros of the arguments of the
    absolute values in ``f``, real polynomials in ``x``, with ``f`` written
    on each piece without them (``|u| = u`` or ``-u`` by the sign of ``u``
    inside the piece, where it has no zero); ``None`` when ``f`` has no
    such absolute value, or another one."""
    nodes = [node for node in f.atoms(Abs) if node.has(x)]
    if not nodes:
        return None
    zeros: list[Expr] = []
    for node in nodes:
        u = as_expr(node.args[0])
        if u.free_symbols != {x} or u.has(ImaginaryUnit) or u.is_polynomial(x) is not True:
            return None
        found = _real_roots_inside(u, x, a, b)
        if found is None:
            return None
        zeros.extend(p for p in found if p not in zeros)
    inside = _sorted_points(zeros)
    if inside is None:
        return None
    bounds = [a, *inside, b]
    pieces: list[tuple[Expr, Expr, Expr]] = []
    for lower, upper in zip(bounds[:-1], bounds[1:]):
        if lower == -oo:
            sample = upper - 1
        elif upper == oo:
            sample = lower + 1
        else:
            sample = (lower + upper) / 2
        rule: dict[Basic, Basic] = {}
        for node in nodes:
            u = as_expr(node.args[0])
            value = _number(as_expr(u.xreplace({x: sample})))
            if value is None or abs(mpmath.re(value)) < _MARGIN:
                return None
            rule[node] = u if mpmath.re(value) > 0 else -u
        pieces.append((as_expr(f.xreplace(rule)), lower, upper))
    return pieces


def _has_a_pole(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions) -> bool:
    """Whether ``f`` has a pole of order one at a finite point ``c`` of
    ``[a, b]``: ``(x - c)*f`` with a finite nonzero limit from a side of
    ``c`` inside the range (the real or the imaginary part of ``f`` is then
    of one sign and of the order of ``1/(x - c)`` there, and the integral
    diverges). The candidates are the :func:`cut_points` of ``f`` and the
    finite ends."""
    points = cut_points(f, x, a, b)
    if points is None:
        return False
    for c in [*points, a, b]:
        if c in (oo, -oo):
            continue
        for side in (-1, 1):
            if (c == a and side < 0) or (c == b and side > 0):
                continue
            value = side_limit((x - c) * f, x, c, side, assumptions)
            if value is None or _infinite(value) or value.has(nan):
                continue
            number = _number(value)
            if number is not None and abs(number) > _MARGIN:
                return True
    return False


def _order(a: Expr, b: Expr) -> Optional[int]:
    """The sign of ``b - a`` for real ends (``None`` when undecided)."""
    if a == b:
        return 0
    if a == -oo or b == oo:
        return 1
    if a == oo or b == -oo:
        return -1
    lower, upper = _number(a), _number(b)
    if lower is None or upper is None:
        return None
    difference = mpmath.re(upper) - mpmath.re(lower)
    if abs(difference) < _MARGIN:
        return 0 if proved_zero(b - a) else None
    return 1 if difference > 0 else -1


def _integral(f: Expr, x: Symbol, a: Expr, b: Expr, antiderivative: Optional[Expr],
              assumptions: Assumptions) -> Optional[Expr]:
    """:func:`continuous_definite_integral` over ``a < b``, without the
    terms one by one and the tidying."""
    if not f.has(x):
        if a in (oo, -oo) or b in (oo, -oo):
            return None
        return f * (b - a)
    F = antiderivative if antiderivative is not None else _antiderivative(f, x, assumptions)
    if F is None or F.free_symbols - {x}:
        return None
    points = cut_points(F, x, a, b)
    if points is None:
        return None
    bounds = [a, *points, b]
    compiled: Optional[_Numeric] = None
    if settings.numerical_checks:
        try:
            with working_digits(_DIGITS):
                compiled = _compiled(F, x)
        except ValueError:
            return None
    total: Expr = S.Zero
    for lower, upper in zip(bounds[:-1], bounds[1:]):
        for point, side, sign in ((upper, -1, 1), (lower, 1, -1)):
            value = side_limit(F, x, point, side, assumptions)
            if value is None or value.has(oo, -oo, zoo, nan):
                return None
            if compiled is not None and not _limit_agrees(compiled, point, side, value):
                return None
            total = total + sign * value
    if settings.numerical_checks:
        # (the jumps of the integrand, nodes of the quadrature)
        budget = None if settings.timeout is None else settings.timeout / 10
        quadrature_points = attempt(lambda: cut_points(f, x, a, b), budget, native=True)
        nodes = bounds if quadrature_points is None else \
            [a, *(_sorted_points(list(dict.fromkeys(points + quadrature_points))) or points), b]
        if _quadrature_agrees(f, x, nodes, total) is not True:
            return None
    return total


def _antiderivative(f: Expr, x: Symbol, assumptions: Assumptions, parts: bool = True) -> Optional[Expr]:
    """An antiderivative of ``f`` by :func:`~.antiderivative.antiderivative`;
    by the exact methods of :mod:`.indefinite` when its first step, the
    table of quadratic radicals, refuses a complex radicand by an exception
    (``NonRealComparison`` on ``1/sqrt(z**2 - I)``, whose antiderivative
    ``log(2*z + 2*sqrt(z**2 - I))`` the rules have), under an eighth of the
    time limit; with ``parts``, by parts (:func:`_by_parts`) when there is
    none."""
    from .antiderivative import _METHODS
    from .antiderivative import antiderivative as find_antiderivative
    from .indefinite import verified_antiderivative
    found: Optional[Expr] = None
    try:
        found = find_antiderivative(f, x, assumptions, False)
    except NonRealComparison:
        budget = None if settings.timeout is None else settings.timeout / 8
        verified = attempt(lambda: verified_antiderivative(f, x, assumptions, list(_METHODS)), budget, native=True)
        found = None if verified is None else verified[0]
    if found is None and parts:
        found = _by_parts(f, x, assumptions)
    return found


def _by_parts(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """An antiderivative of ``L*A`` for an inverse function or a logarithm
    ``L`` of an algebraic argument and an algebraic ``A``, by parts:
    ``L*W - Integral(W*L')`` with ``W`` an antiderivative of ``A`` (both
    antiderivatives verified by :func:`_antiderivative`, so the result is
    right by construction). ``acoth(1/sqrt(z**2 - z + 1))`` and
    ``atan(z)/(z*sqrt(z*(z + 1)))`` have one so, where the methods of
    :mod:`.indefinite` find none."""
    factors = f.args if isinstance(f, Mul) else (f,)
    inverse = [as_expr(g) for g in factors if isinstance(g, _LOGARITHMIC) and g.has(x)]
    if len(inverse) != 1:
        return None
    L = inverse[0]
    A = f / L
    if A.has(L) or any(g.has(x) for g in A.atoms(DefinedFunction)) or \
            any(g.has(x) for g in L.args[0].atoms(DefinedFunction)):
        return None
    W = _antiderivative(A, x, assumptions, False)
    if W is None or W.has(L):
        return None
    G = _antiderivative(together(W * L.diff(x)), x, assumptions, False)
    if G is None:
        return None
    return L * W - G


def _tidied(value: Expr) -> Expr:
    """``value`` expanded when that makes it smaller, then simplified when
    that halves it at least (``log(-1 + sqrt(2)) + log(1 + sqrt(2))`` is
    ``0``; a sum of logarithms is not turned into the logarithm of a
    quotient of powers), each under a twentieth of the time limit; the
    numbers of the forms compared when the numerical checks are on."""
    from sympy_extras.simplify.simplify import simplify
    best = value
    budget = None if settings.timeout is None else settings.timeout / 20
    reference = _number(value) if settings.numerical_checks else None
    for compute, ratio in ((expand, 1.0), (simplify, 0.5)):
        size = _ops(best)
        current = best
        form = attempt(lambda: compute(current), budget, native=True)
        if form is None or form.has(nan, zoo, oo, -oo) or _ops(form) > ratio * size or _ops(form) == size:
            continue
        if settings.numerical_checks:
            number = _number(form)
            if reference is None or number is None or abs(number - reference) > _MARGIN * (1 + abs(reference)):
                continue
        best = form
    return best


def _ops(e: Expr) -> int:
    from sympy_extras.core.function import count_ops
    return int(as_expr(count_ops(e)))
