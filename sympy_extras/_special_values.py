"""The isolated values of the parameters at which a closed form fails.

A closed form computed for generic values of the parameters may be
undefined at isolated values of them where the problem itself is not:
the integral of ``y**x`` over ``(0, 2)`` is ``(y**2 - 1)/log(y)``, which
is ``0/0`` at ``y = 1``, where the integral is ``2``; the integral of
``exp(k*x)`` over ``(0, 1)`` is ``(exp(k) - 1)/k``, undefined at ``k =
0``, where the integral is ``1``. The results of the package carry such
values as cases of their own, before the generic one, as SymPy's
``integrate`` does for ``x**n`` at ``n = -1``:
``Piecewise((2, Eq(y, 1)), ((y**2 - 1)/log(y), True))``.

The mechanism is independent of the problem (:func:`with_special_values`):

1. **The candidates** are the zeros, in the parameters, of what makes the
   generic formula undefined: the bases of powers with a negative or a
   symbolic exponent (the denominators, ``0**0``), the arguments of
   logarithms and of the functions with a logarithmic singularity
   (``Ei``, ``Ci``, ``Chi``, ``expint`` at 0, ``li`` at 1), ``s - 1``
   for ``zeta(s)`` (:func:`special_points`). Each
   is factored, and a factor gives a set of points which is described
   by equations ``Eq(p, v)`` with one parameter ``p`` solved for: a
   factor linear in a parameter with a numerical coefficient (``a - b``
   gives ``a = b``, a hyperplane), or with a coefficient ``c1`` in the
   other parameters (``b**2 - 4*a*c`` gives ``a = b**2/(4*c)``, and
   the points where ``c1`` and the rest vanish together, ``b = c =
   0``), a factor of degree two in a parameter whose discriminant is a
   positive number times a square (``b**2 - 12*k**2`` gives ``b =
   2*sqrt(3)*k`` and ``b = -2*sqrt(3)*k``), the real roots of a polynomial in one
   parameter (explicit ones: of degree two, or rational), the finite
   real solution sets of a transcendental factor in one parameter
   (``log(y)`` gives ``y = 1``, ``exp(k) - 1`` gives ``k = 0``), a
   definite form in several parameters (``a**2 + b**2``, zero over the
   reals where they all are 0) the point ``a = b = 0``. A factor
   whose zeros are not of this form (``a**2 + b**2 - 1``, ``sin(a)``,
   zero at infinitely many points) gives none: those values are not listed,
   except the zeros of a periodic factor inside the bounded interval of
   the parameter which the condition of the branch or the assumptions
   state (``sin(pi*a)`` in ``pi*a/sin(pi*a)`` for ``-1 < a < 1``: ``a =
   0``). An infinity times factors with parameters (``oo*a``) gives
   their zeros (``0*oo``).
   Real values are listed (the conditions of the package are written for
   real parameters), and only those the assumptions and the flags of the
   symbols allow. With ``settings.complex_special_values`` (the
   ``complex_points`` argument), the parameters not known to be real, by
   their flags or by the assumptions, get complex values too, in a limited
   form (decision of 2027-01-01, ``docs/conventions.md``, "Complex
   isolated values of the parameters"): the exact non-real numbers which
   are roots of the linear and quadratic factors in one parameter (``a =
   I`` and ``a = -I`` of ``a**2 + 1``, ``a = (1 + I)/2``, ``a = -I`` of
   ``a + I``) and the singular points of ``atan`` and ``acot``, where
   their argument is ``I`` or ``-I`` (``atan(a) - log(a**2 + 1)/(2*a)``,
   the integral of ``atan(a*x)`` over ``(0, 1)``, is ``zoo`` at ``a =
   I``, where the integral is ``I*log(2)``); not the complex roots of
   factors of degree three or more, the complex zeros of transcendental
   factors, nor the complex hyperplanes ``a = I*b`` of ``a**2 + b**2``. A
   complex point gets a case only where the branch taken there is
   undefined (not where the value falls to the fallback of the caller),
   after the real points, within the same budget and the same number of
   points.
   A caller may add candidates where the
   formula is defined but degenerate (``degenerate``): the zeros of the
   Wronskian of the fundamental system in a general solution of an ODE,
   ``C1*exp(a*x) + C2*exp(b*x)`` at ``a = b``
   (:mod:`sympy_extras.solvers._special_values`); they are kept when the
   branch taken there is the degenerate one.

2. **A candidate is kept** when the branch of the value taken there is
   undefined at it: its conditions are evaluated at the point in turn
   (a branch whose condition is false there is skipped, so that ``n =
   -1`` is no special value of ``Piecewise((1/(n + 1), n > -1), ...)``
   when another branch covers it), and the value of the first which may
   hold is ``nan``, ``zoo`` or infinite there, or is the unevaluated
   fallback of the caller (the point lies between the cases, as ``c =
   0`` between ``c < 0`` and ``0 < c < 1`` for ``log(Abs(x - c))`` over
   ``(0, 1)``), and the problem itself is defined there. A point of the
   fallback, or of an undefined branch whose condition the point leaves
   undecided, is listed only when the problem there has a finite closed
   form: otherwise it lies on the boundary of a region of divergence
   (``1/x`` over ``(p, q)`` at ``p = 0``) rather than between cases.

3. **The problem is solved again** at the point, by the caller's
   ``compute`` with the point substituted: the value there, which may
   differ from the limit of the generic formula (the limit is only a
   fallback of the callers, checked numerically). The recursion is the
   caller's: a public function which applies this mechanism to its own
   results applies it to the problem at the point as well, whose
   parameters are fewer by one, so that ``sin(a*x)*sin(b*x)`` gets the
   case ``a = b`` and, inside it, ``b = 0``. The cases are flattened
   into one ``Piecewise``: the conditions ``Eq(a, b) & Eq(b, 0)`` become
   ``Eq(a, 0) & Eq(b, 0)``, and the cases with more equations come first.

4. **A point where the problem is not defined gets no case**: the
   caller's ``defined`` tells, and :func:`defined_problem` is the rule of
   the integrals: the integrand at the point must be a function of the
   variable on a set of positive measure, so a point which leaves in it
   ``nan``, ``zoo``, a power ``0**e`` which SymPy leaves unevaluated (the
   sign of ``e`` unknown: ``a**(b*z)`` at ``a = 0`` is ``0`` or ``zoo``
   according to the sign of ``b*z``, ``e**(1/x)`` at ``e = 0`` is not
   defined for ``x < 0``) or a ``DiracDelta`` of a constant
   (``DiracDelta(a*u)`` at ``a = 0``) is left out, and so is the problem
   which would be solved again there. A caller may also refuse the cases
   whose value at the point is unevaluated (``keep_unevaluated``): the
   antiderivatives do, an unevaluated ``Integral`` in a case making the
   whole answer unevaluated for a value of the parameters of no interest
   to most users, while a definite integral keeps it, the honest value of
   a problem which is defined there.

The costs are bounded, the cases being an addition to a result already
found: at most ``_MAX_POINTS`` points per value, and the whole work (the
candidates, their factorisations and solutions, the problems at the
points) done within a budget of its own, ``_BUDGET_SHARE`` of the time
limit of the settings and at most ``_REMAINING_SHARE`` of what is left of
an enclosing time limit (:func:`~sympy_extras._timeout.remaining_time`),
so that the cases never make a solved problem miss its time limit; the
points not reached in time, and those whose problem is not solved in
time, are not listed. A candidate which is a parameter itself (``1/k``)
or linear in one is read off without factorisation.

The module works on the objects of the core and imports no SymPy:
:mod:`sympy_extras._special_values_sympy` is its face on SymPy objects
(the integrators and the sums written on SymPy use it). The candidates
are found by the native factorisation, roots and transcendental solver
(:func:`~sympy_extras.polys.polytools.factor`,
:func:`~sympy_extras.polys.polyroots.roots`,
:func:`~sympy_extras.solvers.transcendental.solve_transcendental`) and
the assumptions at a point decided by the native
:func:`~sympy_extras.assumptions.sat.satisfiable`; the real roots of a
polynomial whose coefficients are not rational (``a**2 - pi``) by the
formulas over ``EX`` of :func:`~sympy_extras.polys.polyroots.ex_roots`.
The solutions of a transcendental factor which the native solver does not
reduce are those of the native port of SymPy's ``solveset``
(:func:`~sympy_extras.solvers.solveset.solveset`).

Examples
========

>>> from sympy_extras.core import symbols, Integer
>>> from sympy_extras.functions import log
>>> from sympy_extras._special_values import special_points, with_special_values
>>> y, k, x = symbols('y k x')
>>> special_points((y**2 - 1)/log(y), [y])
[{y: 0}, {y: 1}]
>>> with_special_values((y**2 - 1)/log(y), [y], None, lambda point, assumptions: Integer(2))
Piecewise((2, Eq(y, 1)), ((y**2 - 1)/log(y), True))
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Callable, Iterator, Mapping, Optional, Sequence

from sympy_extras._timeout import attempt, clock, remaining_time
from sympy_extras.assumptions.ask import Assumptions
from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import DefinedFunction, count_ops, expand
from sympy_extras.core.logic import And, Boolean, BooleanFalse, BooleanTrue, Or, and_, false, or_, to_boolean, true
from sympy_extras.core.mul import Mul
from sympy_extras.core.numbers import I, Integer, NegativeInfinity, Rational, nan, oo, zoo
from sympy_extras.core.power import Pow
from sympy_extras.core.evalf import to_float
from sympy_extras.core.relational import Eq, Ge, Gt, Le, Lt, Ne, Relational, eq, ne
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import Abs, Re
from sympy_extras.functions.elementary.exponential import Log
from sympy_extras.functions.elementary.hyperbolic import Acoth, Atanh
from sympy_extras.functions.elementary.miscellaneous import Max, Min
from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
from sympy_extras.functions.elementary.trigonometric import Acot, Atan
from sympy_extras.functions.special.delta_functions import DiracDelta
from sympy_extras.functions.special.error_functions import ChiNode, CiNode, EiNode, Expint, LiNode
from sympy_extras.functions.special.gamma_functions import Gamma, LowerGamma
from sympy_extras.functions.special.hyper import Hyper
from sympy_extras.functions.special.zeta_functions import Zeta
from sympy_extras.integrals.integral import Integral
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polyroots import formula_degeneracies_in, roots
from sympy_extras.polys.polytools import cancel, factor
from sympy_extras.sets.fancysets import ImageSet, Integers
from sympy_extras.sets.sets import EmptySetClass, FiniteSet, Reals, Set, Union
from sympy_extras.settings import settings

__all__ = ['Point', 'Compute', 'special_points', 'with_special_values', 'with_kernel_values', 'point_condition', 'condition_point',
           'point_assumptions', 'undefined_at', 'equality_points', 'defined_problem', 'CasesIncomplete',
           'complex_point']

#: the values of some parameters, ``{a: b, b: 0}``
Point = dict[Symbol, Expr]

#: closed intervals of the parameters, ``{a: (-1.0, 1.0)}``
Windows = Mapping[Symbol, tuple[float, float]]

#: a problem solved at a point, under the assumptions at the point: its
#: value, or ``None`` when it cannot be computed
Compute = Callable[[Point, Assumptions], Optional[Expr]]

#: the most points listed for one value
_MAX_POINTS = 4
#: the seconds given to the factorisation or the solution of one candidate
_CANDIDATE_SECONDS = 2.0
#: the share of ``settings.timeout`` given to the special values of one
#: value (the candidates and the problems at the points together)
_BUDGET_SHARE = 0.1
#: the largest share of what is left of an enclosing time limit they take
_REMAINING_SHARE = 0.5
#: the largest degree of a polynomial in one parameter whose irrational
#: real roots are listed (explicit square roots)
_MAX_RADICAL_DEGREE = 2
#: the most operations of a real root in radicals of a polynomial of a
#: higher degree which is listed (``-3*2**(1/3)/2``, the root of the
#: discriminant ``4*a**3 + 27`` of ``x**3 + a*x + 1``, has 4; Cardano's
#: forms of the roots of a general cubic have 15 and more)
_MAX_RADICAL_OPS = 8
#: the names of the unevaluated integrals, sums and products of SymPy
#: (wrapped in nodes of the core), which are not looked into
_UNEVALUATED_FOREIGN = ('Integral', 'Sum', 'Product')


class CasesIncomplete(Exception):
    """Raised by :func:`with_special_values` with ``complete=True`` when its
    budget ran out before every candidate point was found and decided: the
    value may be wrong at a point it did not get to."""


class _Deadline:
    """The end of a budget of seconds (in the units of the settings, like
    the time limits), or no end for ``None``."""

    def __init__(self, seconds: Optional[float]) -> None:
        self.end: Optional[float] = None if seconds is None else clock() + seconds * settings.time_scale

    def left(self, cap: Optional[float] = None) -> Optional[float]:
        """The seconds left, at most ``cap``; ``None`` for no limit at all
        (no end and no cap). A value which is not positive means that the
        time is up (a non-positive limit means no limit to
        :func:`~sympy_extras._timeout.attempt`, so the callers stop
        instead)."""
        if self.end is None:
            return cap
        left = (self.end - clock()) / settings.time_scale
        return left if cap is None else min(cap, left)

    def up(self) -> bool:
        left = self.left()
        return left is not None and left <= 0


# ---------------------------------------------------------------------------
# helpers on the objects of the core

def _expr(b: Basic) -> Expr:
    if not isinstance(b, Expr):
        raise TypeError("an expression is expected, got %s" % (b,))
    return b


def _boolean(b: Basic) -> Boolean:
    if not isinstance(b, Boolean):
        raise TypeError("a Boolean is expected, got %s" % (b,))
    return b


def _replaced(e: Expr, point: Point) -> Expr:
    """``e`` with the point substituted, evaluated (SymPy's ``xreplace``);
    at an algebraic value of degree three or more which is no radical
    (:func:`algebraic_value`) the polynomials in its parameter reduced
    first by its minimal polynomial, so that the polynomials which vanish
    there are 0."""
    for p, v in point.items():
        if algebraic_value(v):
            e = _reduced_at(e, p, v)
    rule: dict[Basic, Basic] = {p: v for p, v in point.items()}
    return _expr(e._xreplace_evaluated(rule))


def replaced_at_point(e: Expr, point: Point) -> Expr:
    """``e`` at the point, the polynomials in a parameter reduced by the
    minimal polynomial of its value when that is an algebraic number
    written as a ``CRootOf`` or by cosines: ``a**3 - 3*a + 1`` at ``a =
    2*cos(2*pi/9)`` is 0 (substituted, it is a sum of cosines which is
    not known to vanish). The callers of :func:`with_special_values`
    with ``algebraic_points`` substitute the points with it.

    >>> from sympy_extras.core import Symbol, pi
    >>> from sympy_extras.functions import cos, exp
    >>> from sympy_extras._special_values import replaced_at_point
    >>> a, x = Symbol('a'), Symbol('x')
    >>> replaced_at_point(exp((a**3 - 3*a + 1)*x), {a: 2*cos(2*pi/9)})
    1
    """
    return _replaced(e, point)


def algebraic_value(v: Expr) -> bool:
    """Whether ``v`` is a number written with a ``CRootOf`` or with
    trigonometric functions: a point of :func:`_algebraic_real_roots`
    (or another number), whose polynomials do not vanish by themselves."""
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    from sympy_extras.polys.complexrootof import ComplexRootOf
    return not v.free_symbols and v.has(ComplexRootOf, Cos, Sin)


#: the minimal polynomials of the algebraic values, by value
_MINIMAL_POLYNOMIALS: dict[Expr, Optional[dict[int, Expr]]] = {}


def _minimal_coefficients(v: Expr, p: Symbol) -> Optional[dict[int, Expr]]:
    """The coefficients of the minimal polynomial of ``v`` in ``p``, by
    degree; ``None`` when ``v`` is not found algebraic."""
    if v not in _MINIMAL_POLYNOMIALS:
        from sympy_extras.polys.numberfields.minpoly import minimal_polynomial
        u = Dummy('u')
        try:
            found: Optional[dict[int, Expr]] = _coefficients(minimal_polynomial(v, u), u)
        except (NotImplementedError, ValueError, TypeError, ArithmeticError, BasePolynomialError):
            found = None
        _MINIMAL_POLYNOMIALS[v] = found
    known = _MINIMAL_POLYNOMIALS[v]
    if known is None:
        return None
    return dict(known)


def _reduced_at(e: Expr, p: Symbol, v: Expr) -> Expr:
    """``e`` with its polynomials in ``p`` (the sums, products and powers
    polynomial in ``p``) written as their remainders by the minimal
    polynomial of ``v``, collected in ``p``."""
    m = _minimal_coefficients(v, p)
    if m is None or not m:
        return e
    d = max(m)
    lead = m[d]

    def remainder(c: dict[int, Expr]) -> Expr:
        while c and max(c) >= d:
            k = max(c)
            top = c.pop(k)
            for j, mj in m.items():
                if j == d:
                    continue
                c[k - d + j] = expand(c.get(k - d + j, Integer(0)) - top * mj / lead)
            c = {j: cj for j, cj in c.items() if cj != 0}
        return add(*[cj * p**j for j, cj in c.items()])

    def reduced(node: Expr) -> Expr:
        if p not in node.free_symbols:
            # (a CRootOf of a polynomial in p has p bound)
            return node
        args = [reduced(a) if isinstance(a, Expr) else a for a in node.args]
        rebuilt = node if all(a is b for a, b in zip(args, node.args)) else _expr(node._evaluated(tuple(args)))
        if isinstance(rebuilt, (Add, Mul, Pow)) and p in rebuilt.free_symbols:
            coefficients = _coefficients(rebuilt, p)
            if coefficients is not None and (isinstance(rebuilt, Add) or max(coefficients, default=0) >= d):
                return remainder(coefficients)
        return rebuilt

    return reduced(e)


def _replaced_boolean(b: Boolean, point: Point) -> Boolean:
    rule: dict[Basic, Basic] = {p: v for p, v in point.items()}
    at = _boolean(b._xreplace_evaluated(rule))
    if not isinstance(at, (BooleanTrue, BooleanFalse)) and any(v.has(I) for v in point.values()):
        # the equations between numbers at a complex point decided expanded: the powers of complex sums stay
        # unexpanded (the case Eq(2*a**2 - 2*a, -1) of the sum of (2*a**2 - 2*a + 2)**k was undecided at a = 1/2 +
        # I/2, 2*(1/2 + I/2)**2 - 1 - I, and the point got a second case of the same value)
        decided: dict[Basic, Basic] = {}
        for atom in at.atoms(Eq, Ne):
            if isinstance(atom, (Eq, Ne)) and not atom.free_symbols:
                difference = expand(atom.lhs - atom.rhs)
                if difference.is_zero is not None:
                    decided[atom] = true if difference.is_zero == isinstance(atom, Eq) else false
        if decided:
            at = _boolean(at._xreplace_evaluated(decided))
    return at


def _symbols(e: Basic) -> set[Symbol]:
    """The free symbols of ``e`` which are plain symbols."""
    return {s for s in e.free_symbols if isinstance(s, Symbol)}


def _sorted(symbols: set[Symbol]) -> list[Symbol]:
    return sorted(symbols, key=lambda s: s.name)


def _infinite(e: Expr) -> bool:
    return e.has(oo, NegativeInfinity())


def _coefficients(e: Expr, p: Symbol) -> Optional[dict[int, Expr]]:
    """The nonzero coefficients of ``e`` as a polynomial in ``p``, by
    degree (SymPy's ``Poly(e, p)``, whose coefficients may be any
    expression free of ``p``), ``None`` when it is not one."""
    gathered: dict[int, list[Expr]] = {}
    for t in Add.make_args(expand(e)):
        c, k = t.as_coeff_exponent(p)
        if c.has(p) or not isinstance(k, Integer) or k.p < 0:
            return None
        gathered.setdefault(int(k.p), []).append(c)
    result: dict[int, Expr] = {}
    for degree, cs in gathered.items():
        coefficient = add(*cs)
        if coefficient != 0:
            result[degree] = coefficient
    return result


def _total_degree(e: Expr, symbols: Sequence[Symbol]) -> Optional[int]:
    """The total degree of ``e`` in the ``symbols`` (SymPy's
    ``Poly(e, *symbols).total_degree()``), ``None`` when it is not a
    polynomial in them."""
    degree = 0
    for t in Add.make_args(expand(e)):
        rest = t
        d = 0
        for s in symbols:
            c, k = rest.as_coeff_exponent(s)
            if c.has(s) or not isinstance(k, Integer) or k.p < 0:
                return None
            d += int(k.p)
            rest = c
        if rest != 0:
            degree = max(degree, d)
    return degree


def _unevaluated(e: Expr) -> bool:
    """Whether ``e`` has an unevaluated sum or product, or an unevaluated
    integral (of SymPy, wrapped in a node of the core). Each different
    subexpression is looked at once (an expression in radicals repeats a
    few large ones many times)."""
    seen: set[Basic] = set()
    stack: list[Basic] = [e]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if _not_looked_into(node):
            return True
        stack.extend(node.args)
    return False


def _not_looked_into(node: Basic) -> bool:
    if isinstance(node, (Sum, Product, Integral)):
        return True
    return node._is_foreign_node() and node._compare_name() in _UNEVALUATED_FOREIGN


# ---------------------------------------------------------------------------
# the candidates

def special_points(value: Expr, parameters: Sequence[Symbol], assumptions: Assumptions = None,
                   seconds: Optional[float] = None, complex_points: Optional[bool] = None) -> list[Point]:
    """The candidate special values of the ``parameters`` for ``value``:
    the points where a denominator, the argument of a logarithm or
    ``s - 1`` for ``zeta(s)`` vanishes, when they are described by
    equations in one parameter each (see the module documentation);
    real values, those the assumptions and the flags of the symbols
    refute left out, and with ``complex_points``
    (``settings.complex_special_values`` for ``None``) the complex roots of
    the linear and quadratic factors for the parameters not known to be
    real, after the real points. With ``seconds``, the candidates found
    within that many seconds (those not reached are left out).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp, sin
    >>> from sympy_extras._special_values import special_points
    >>> a, b, k = symbols('a b k')
    >>> special_points((exp(k) - 1)/k, [k])
    [{k: 0}]
    >>> special_points(1/(a**2 - b**2), [a, b])
    [{a: -b}, {a: b}]
    >>> special_points(1/(a**2 + 1), [a]), special_points(1/sin(a), [a])
    ([{a: -I}, {a: I}], [])
    >>> special_points(1/(a**2 + 1), [a], complex_points=False)
    []
    """
    deadline = _Deadline(seconds)
    complex_ = _complex_parameters(parameters, assumptions, complex_points, deadline)
    return _special_points(value, parameters, assumptions, deadline, None, complex_)


def points_of_inner_sums(value: Expr, parameters: Sequence[Symbol], seconds: Optional[float] = None) -> list[Point]:
    """The isolated values of the ``parameters`` at which the terms of an
    unevaluated sum or product in ``value`` are undefined, whatever the
    index: :func:`special_points` does not look into them, and a factor
    which vanishes at the point hides the undefined terms.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.concrete.summations import Sum
    >>> from sympy_extras._special_values import points_of_inner_sums
    >>> j, n, z = symbols('j n z')
    >>> points_of_inner_sums(z**n*Sum(z**(-j)/(z - 1), (j, 1, n)), [z])
    [{z: 0}, {z: 1}]
    >>> points_of_inner_sums(Sum(z**j/(z + j), (j, 1, n)), [z])
    []
    """
    points: list[Point] = []
    for point, bound in _inner_points(value, parameters, _Deadline(seconds)):
        if point not in points and not _symbols_of_point(point) & bound:
            points.append(point)
    return points


def poles_moving_with_the_index(value: Expr, parameters: Sequence[Symbol], seconds: Optional[float] = None) -> bool:
    """Whether the terms of an unevaluated sum or product in ``value`` are
    undefined at values of the ``parameters`` which depend on the index:
    no finite number of cases describes them.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.concrete.summations import Sum
    >>> from sympy_extras._special_values import poles_moving_with_the_index
    >>> j, n, z = symbols('j n z')
    >>> poles_moving_with_the_index(Sum(1/(j*z - 1), (j, 1, n)), [z])
    True
    >>> poles_moving_with_the_index(Sum(z**(-j)/(z - 1), (j, 1, n)), [z])
    False
    """
    return any(_symbols_of_point(point) & bound and _symbols_of_point(point) - bound
               for point, bound in _inner_points(value, parameters, _Deadline(seconds)))


def _symbols_of_point(point: Point) -> set[Symbol]:
    """The symbols of the equations of a point."""
    return set(point).union(*[_symbols(v) for v in point.values()])


def _inner_points(value: Expr, parameters: Sequence[Symbol], deadline: _Deadline) -> list[tuple[Point, set[Symbol]]]:
    """The points at which the terms of an unevaluated sum or product in
    ``value`` are undefined, with the indices of that sum, which count as
    parameters here (``{z: 1/j}`` for ``1/(j*z - 1)``)."""
    found: list[tuple[Point, set[Symbol]]] = []
    inner_sums = [node for node in value.atoms(Sum, Product) if isinstance(node, (Sum, Product))]
    for inner in sorted(inner_sums, key=str):
        function = inner.function
        bound = {limit[0] for limit in inner.limits}
        wanted = [p for p in parameters if p not in bound] + _sorted(bound)
        for point in _points_of(_undefined_parts(function, set(wanted)), wanted, None, deadline):
            if undefined_at(function, point):
                found.append((point, bound))
    return found


def _special_points(value: Expr, parameters: Sequence[Symbol], assumptions: Assumptions,
                    deadline: _Deadline, windows: Optional[Windows] = None,
                    complex_: frozenset[Symbol] = frozenset()) -> list[Point]:
    return _points_of(_undefined_parts(value, set(parameters), bool(complex_)), parameters, assumptions, deadline,
                      windows, complex_)


def _points_of(parts: Sequence[Expr], parameters: Sequence[Symbol], assumptions: Assumptions,
               deadline: _Deadline, windows: Optional[Windows] = None,
               complex_: frozenset[Symbol] = frozenset()) -> list[Point]:
    """The zeros of the ``parts`` in the ``parameters`` which are points
    (see :func:`_zeros`), those the assumptions refute left out; the
    complex points of the parameters ``complex_`` after the real ones."""
    wanted = set(parameters)
    found: list[Point] = []
    for part in parts:
        if deadline.up():
            break
        for point in _zeros(part, wanted, deadline, windows, complex_):
            if point not in found and _point_assumptions(point, assumptions, deadline) is not None:
                found.append(point)
    if complex_:
        return sorted(found, key=lambda point: (complex_point(point), str(sorted(point.items(), key=str))))
    return sorted(found, key=lambda point: str(sorted(point.items(), key=str)))


def _undefined_parts(e: Expr, parameters: set[Symbol], complex_: bool = False) -> list[Expr]:
    """The expressions of ``e`` whose zeros may leave it undefined: the
    bases of powers with a negative or a symbolic exponent, the arguments
    of logarithms and of ``Ei``, ``Ci``, ``Chi``, ``expint`` (``li``: its
    argument less 1), ``s - 1`` for ``zeta(s)``, the factors of a product
    with an infinity; with ``complex_``, the argument of ``atan`` and
    ``acot`` less ``I`` and plus ``I`` (their logarithmic singularities,
    complex points); the unevaluated integrals, sums and products are not
    looked into."""
    parts: list[Expr] = []
    # (each different subexpression is walked once: the parts which a
    # repeated one gives are listed at its first occurrence, the order of
    # the parts is that of the walk of the whole tree)
    seen: set[Basic] = set()

    def add(u: Expr) -> None:
        if _symbols(u) & parameters and u not in parts:
            parts.append(u)

    def walk(node: Basic) -> None:
        if node in seen:
            return
        seen.add(node)
        if _not_looked_into(node):
            return
        if isinstance(node, Pow):
            exponent = node.exp
            if exponent.is_negative or (_symbols(exponent) & parameters and exponent.is_nonnegative is not True):
                add(node.base)
        elif isinstance(node, Log):
            add(_expr(node.args[0]))
        elif isinstance(node, Zeta) and len(node.args) == 1:
            add(_expr(node.args[0]) - 1)
        elif isinstance(node, (EiNode, CiNode, ChiNode)):
            # the logarithmic singularity at 0 (the bug: Ei(a) - Ei(2*a) +
            # log(2), the value of Integral((exp(a*t) - exp(2*a*t))/t, (t,
            # 0, 1)), had no case at a = 0, where it is nan)
            add(_expr(node.args[0]))
        elif isinstance(node, Expint):
            add(_expr(node.args[1]))
        elif isinstance(node, Gamma) and _symbols(node.args[0]) & parameters:
            # the first poles, at 0, -1, -2 (the bug: gamma(a) - gamma(a)/2**a, the integral of
            # x**(a - 1)*(exp(-x) - exp(-2*x)) over (0, oo) for a > -1, had no case at a = 0, where it is
            # nan and the integral log(2))
            for shift in range(3):
                add(_expr(node.args[0]) + shift)
        elif isinstance(node, LowerGamma):
            # (the first poles in the order, at 0, -1, -2: E*(a - 1)*lowergamma(a - 1, 1), in the sum of
            # 1/RisingFactorial(a, k) from 0 to n, had no case at a = 1)
            for shift in range(3):
                add(_expr(node.args[0]) + shift)
        elif isinstance(node, Hyper):
            # (the first poles in the lower parameters, at 0, -1, -2: b**n*hyper((n/2 + 1,), (n + 1,), z)/gamma(n + 1),
            # an integral of besselj(n, b*x), was 0 at n = -1, -2, where hyper is not defined)
            for parameter in node.bq:
                for shift in range(3):
                    add(parameter + shift)
        elif isinstance(node, (Atanh, Acoth)):
            # (the logarithmic singularities at 1 and -1: 4*x*(3/(2*x) + (3*x - 3)*atanh(sqrt(x))/(2*x**(3/2)))/3, the
            # sum of x**k/(k**2 - 1/4) from 1 for |x| <= 1, had no case at x = 1, where it is nan)
            add(_expr(node.args[0]) - 1)
            add(_expr(node.args[0]) + 1)
        elif isinstance(node, LiNode):
            add(_expr(node.args[0]) - 1)
        elif complex_ and isinstance(node, (Atan, Acot)):
            # (the logarithmic singularities at I and -I: atan(a) - log(a**2 + 1)/(2*a), the integral of
            # atan(a*x) over (0, 1), is zoo at a = I, where the integral is I*log(2))
            add(_expr(node.args[0]) - I)
            add(_expr(node.args[0]) + I)
        elif isinstance(node, Mul) and any(f in (oo, NegativeInfinity(), zoo) for f in node.args):
            # an infinity times factors with parameters: 0*oo at their zeros
            # (the bug: oo*a, the integral of a*exp(1/x) over (0, 1), was
            # nan at a = 0, where the integral is 0)
            for f in node.args:
                if f not in (oo, NegativeInfinity(), zoo):
                    add(_expr(f))
        for argument in node.args:
            walk(argument)

    walk(e)
    return parts


def _condition_parts(condition: Boolean, parameters: set[Symbol]) -> list[Expr]:
    """The expressions whose zeros may leave a condition undefined or
    false at an isolated point: the parts of the sides of its relations
    whose zeros leave them undefined (:func:`_undefined_parts`), and the
    difference of the sides of an inequation ``Ne(lhs, rhs)``."""
    parts: list[Expr] = []
    for atom in condition.atoms(Relational):
        if not isinstance(atom, Relational):
            continue
        found = _undefined_parts(atom.lhs, parameters) + _undefined_parts(atom.rhs, parameters)
        if isinstance(atom, Ne):
            found.append(atom.lhs - atom.rhs)
        for part in found:
            if _symbols(part) & parameters and part not in parts:
                parts.append(part)
    return parts


def _boundary_parts(condition: Boolean, parameters: set[Symbol]) -> list[Expr]:
    """The differences of the sides of the strict inequalities of a
    condition which are polynomials in the parameters: their zeros are the
    ends of the region of the branch which it leaves out (``c = 0`` of ``c
    > 0``), where the value may fall to the fallback between two open
    cases (known bugs, batch 31: the integral of ``atan(1/(x - c))`` over
    ``(0, 1)`` for a real ``c`` had the cases ``c < 0 | c > 1``, ``0 < c <
    1``, ``Eq(c, 1)`` and the unevaluated integral at ``c = 0``)."""
    parts: list[Expr] = []
    for atom in condition.atoms(Relational):
        if not isinstance(atom, (Lt, Gt)):
            continue
        part = atom.lhs - atom.rhs
        found = _symbols(part) & parameters
        if found and part.is_polynomial(*_sorted(found)) is True and part not in parts:
            parts.append(part)
    return parts


def _between_cases(branches: Sequence[tuple[Expr, Boolean]], point: Point) -> bool:
    """Whether the condition of every evaluated branch is false at the
    point: it lies between the cases, and the value there is the
    fallback's."""
    for e, condition in branches:
        if _unevaluated(e):
            continue
        try:
            at = _replaced_boolean(condition, point)
        except TypeError:
            return False
        if not isinstance(at, BooleanFalse):
            return False
    return True


def _same_point(first: Point, second: Point) -> bool:
    """Whether two points of the same parameters have the same numerical
    values (``CRootOf(a**3 - 3*a + 1, 1)`` and ``2*cos(2*pi/9)``); points
    with symbols in their values only when they are equal."""
    from sympy_extras._numeric import reliable_complex
    if set(first) != set(second):
        return False
    for p, v in first.items():
        w = second[p]
        if v == w:
            continue
        if v.free_symbols or w.free_symbols:
            return False
        x, y = reliable_complex(v, 20), reliable_complex(w, 20)
        if x is None or y is None or abs(x - y) > 1e-12*max(1.0, abs(x)):
            return False
    return True


#: the key of the zeros of a part: the part, the parameters, the windows,
#: the parameters which get complex points
_ZerosKey = tuple[Expr, frozenset[Symbol], tuple[tuple[Symbol, tuple[float, float]], ...], frozenset[Symbol]]

#: the zeros found inside :func:`shared_zeros`, ``None`` outside
_shared_zeros: list[Optional[dict[_ZerosKey, list[Point]]]] = [None]


@contextmanager
def shared_zeros() -> Iterator[None]:
    """Inside, the zeros of each part of the candidates are computed once
    for all the calls of :func:`with_special_values`: for the entries of
    a function of a matrix, whose denominators (the differences of the
    eigenvalues, in radicals) are the same in every entry (the bug: the
    exponential of ``[[0, 1, 1], [2, 1, 0], [-1, 2, 1 - a]]`` solved them
    again for each of its nine entries). Zeros found when the time was up
    are not kept.

    >>> from sympy_extras.core import symbols, Integer
    >>> from sympy_extras._special_values import shared_zeros, with_special_values
    >>> k = symbols('k')
    >>> with shared_zeros():
    ...     [with_special_values(e/k, [k], None, lambda point, assumptions: Integer(0)) for e in (Integer(1), Integer(2))]
    [Piecewise((0, Eq(k, 0)), (1/k, True)), Piecewise((0, Eq(k, 0)), (2/k, True))]
    """
    outer = _shared_zeros[0]
    if outer is None:
        _shared_zeros[0] = {}
    try:
        yield
    finally:
        _shared_zeros[0] = outer


def _zeros(part: Expr, parameters: set[Symbol], deadline: _Deadline,
           windows: Optional[Windows] = None, complex_: frozenset[Symbol] = frozenset()) -> list[Point]:
    """The zeros of ``part`` in the parameters which are points of the
    form of the module documentation, factor by factor; a factor with
    another symbol (the variable of integration) gives none. A part
    which is a parameter, or is linear in the parameters, is not
    factored (the factorisation of every candidate made the cases cost
    more than the integrals of the census). The parameters ``complex_``
    get the complex roots of the linear and quadratic factors as well.
    Inside :func:`shared_zeros` the zeros of a part are computed once."""
    memo = _shared_zeros[0]
    if memo is None:
        return _part_zeros(part, parameters, deadline, windows, complex_)
    key: _ZerosKey = (part, frozenset(parameters),
                      tuple(sorted(windows.items(), key=lambda item: item[0].name)) if windows else (), complex_)
    found = memo.get(key)
    if found is None:
        found = _part_zeros(part, parameters, deadline, windows, complex_)
        if deadline.up():
            return found
        memo[key] = found
    return [dict(point) for point in found]


def _part_zeros(part: Expr, parameters: set[Symbol], deadline: _Deadline,
                windows: Optional[Windows] = None, complex_: frozenset[Symbol] = frozenset()) -> list[Point]:
    symbols = _symbols(part)
    if not symbols & parameters:
        return []
    if isinstance(part, Symbol):
        return [{part: Integer(0)}]
    factors: list[Expr] = []
    if symbols <= parameters and part.is_polynomial(*_sorted(symbols)) is True \
            and _total_degree(part, _sorted(symbols)) == 1:
        factors = [part]
    else:
        seconds = deadline.left(_CANDIDATE_SECONDS)
        if seconds is not None and seconds <= 0:
            return []
        factored = attempt(lambda: factor(part), seconds, native=True)
        factors = list(Mul.make_args(part if factored is None else factored))
    points: list[Point] = []
    for factor_ in factors:
        g = factor_
        fractional = False
        while isinstance(g, Pow) and g.exp.is_positive:
            fractional = fractional or not isinstance(g.exp, Integer)
            g = g.base
        g_symbols = _sorted(_symbols(g))
        if not g_symbols or set(g_symbols) - parameters:
            continue
        if isinstance(g, Abs):
            # |u| vanishes where u does, whose factors are looked into (the period 2*pi/Abs(a*b) of
            # sin(a*b*x) had no case at a = 0 nor at b = 0)
            for point in _part_zeros(_expr(g.args[0]), parameters, deadline, windows, complex_):
                if point not in points:
                    points.append(point)
            continue
        # the base of a root is not factored by factor (the bug: the Wronskian sqrt(b**2 - 4*k**2) of the
        # general solution of y'' + b*y' + k**2*y = exp(x/2) gave no case at b = 2*k, b = -2*k)
        zeros = _part_zeros(g, parameters, deadline, windows, complex_) if fractional \
            else _factor_zeros(g, g_symbols, deadline, windows, complex_)
        for found in zeros:
            point = _tidied(found)
            if (_real_for_real_parameters(list(point.values())[0]) or _complex_allowed(point, complex_)) \
                    and point not in points:
                points.append(point)
    return points


def _tidied(point: Point) -> Point:
    """``point`` with its values which have ``I`` cancelled, so that the
    filters of the real and the complex points read them simplified: ``a =
    (1 - I)*(b + I*b)/2``, the solution of ``a - b + I*(a - b) = 0``, is
    ``a = b``, a real point which was left out; ``(1 - I)*(1 + I)/2`` is
    ``1``. A value whose cancellation is not done in time is kept as
    found."""
    if not any(v.has(I) for v in point.values()):
        return point

    def tidy(v: Expr) -> Expr:
        if not v.has(I):
            return v
        done = attempt(lambda: cancel(v), _CANDIDATE_SECONDS, native=True)
        return v if done is None else done

    return {p: tidy(v) for p, v in point.items()}


def _factor_zeros(g: Expr, symbols: list[Symbol], deadline: _Deadline,
                  windows: Optional[Windows] = None, complex_: frozenset[Symbol] = frozenset()) -> list[Point]:
    """The zeros of an irreducible factor: ``p = v`` for the first
    parameter ``p`` in which it is linear (with a numerical coefficient
    first, then with any), the real roots of a polynomial in one
    parameter, or the finite real solution set in the first parameter
    which has one; of an infinite solution set (``sin(pi*a)``), the
    solutions inside the bounded window of the parameter, when there is
    one (:func:`_windows`). For a parameter of ``complex_`` the complex
    roots of a polynomial of degree two in it alone as well (``a = I`` and
    ``a = -I`` of ``a**2 + 1``)."""
    if g.is_polynomial(*symbols) is True:
        polynomials: list[tuple[Symbol, dict[int, Expr]]] = []
        for p in symbols:
            coefficients = _coefficients(g, p)
            if coefficients is None:
                return []
            polynomials.append((p, coefficients))
        for constant in (True, False):
            for p, coefficients in polynomials:
                if max(coefficients, default=0) == 1 and (not constant or not _symbols(coefficients[1])):
                    solved: Point = {p: _expr(-coefficients.get(0, Integer(0)) / coefficients[1])}
                    if constant:
                        return [solved]
                    return [solved] + _vanishing_coefficient_points(coefficients, symbols, deadline, complex_)
        if len(symbols) != 1:
            if _definite_form(g, symbols):
                return [{p: Integer(0) for p in symbols}]
            return _split_quadratic(polynomials, deadline)
        p, coefficients = polynomials[0]
        seconds = deadline.left(_CANDIDATE_SECONDS)
        if seconds is not None and seconds <= 0:
            return []
        found = attempt(lambda: _real_roots(g, p), seconds, native=True) or []
        degree = max(coefficients, default=0)
        # (a small real radical of a higher degree too: the bug was that 1/(x**3 + a*x + 1) had no case at
        # the double root of the denominator, a = -3*2**(1/3)/2, where the RootSum of its antiderivative
        # degenerates, its leading coefficient 4*a**3 + 27 zero)
        listed = [{p: r} for r in found
                  if degree <= _MAX_RADICAL_DEGREE or r.is_rational or _operations(r) <= _MAX_RADICAL_OPS]
        if not listed and degree > _MAX_RADICAL_DEGREE:
            # the real roots which are no small radicals (those of a**3 - 3*a + 1 are complex radicals,
            # casus irreducibilis: the integral of exp((a**3 - 3*a + 1)*x) over (0, 1) had no case)
            listed = [{p: r} for r in _algebraic_real_roots(coefficients, p)]
        elif len(listed) < len(found) and degree > _MAX_RADICAL_DEGREE:
            # some roots small, the others not: a reducible polynomial (its factorisation not reached in
            # time, or not asked for), each irreducible factor by itself (the bug: those of (a - 2)*(a**3 -
            # 3*a + 1) were the point a = 2 alone, its casus irreducibilis factor gave none)
            listed = _real_roots_by_factors(g, p, deadline)
        if p in complex_ and degree == 2:
            listed.extend({p: r} for r in _complex_roots(g, p) if {p: r} not in listed)
        return listed
    for p in symbols:
        seconds = deadline.left(_CANDIDATE_SECONDS)
        if seconds is not None and seconds <= 0:
            return []
        variable = p
        solutions = attempt(lambda: _real_solutions(g, variable), seconds, native=True)
        if isinstance(solutions, FiniteSet) and 0 < len(solutions) <= _MAX_POINTS:
            return [{p: v} for v in solutions]
        window = None if windows is None else windows.get(p)
        if window is not None and solutions is not None:
            inside = _solutions_inside(solutions, window)
            if inside:
                return [{p: v} for v in inside]
    return []


def _real_roots_by_factors(g: Expr, p: Symbol, deadline: _Deadline) -> list[Point]:
    """The real roots of a polynomial ``g`` in one parameter ``p``, as
    points, factor by factor: the small radicals of :func:`_real_roots`
    when all those of the factor are, otherwise those of
    :func:`_algebraic_real_roots`."""
    from sympy_extras.polys.polytools import factor_list
    seconds = deadline.left(_CANDIDATE_SECONDS)
    if seconds is not None and seconds <= 0:
        return []
    factored = attempt(lambda: factor_list(g), seconds, native=True)
    if factored is None:
        return []
    listed: list[Point] = []
    for h, _ in factored[1]:
        coefficients = _coefficients(h, p)
        if coefficients is None:
            continue
        degree = max(coefficients, default=0)
        found = _real_roots(h, p)
        small = [r for r in found
                 if degree <= _MAX_RADICAL_DEGREE or r.is_rational or _operations(r) <= _MAX_RADICAL_OPS]
        values = small if len(small) == len(found) else _algebraic_real_roots(coefficients, p)
        for v in values:
            if {p: v} not in listed:
                listed.append({p: v})
    return listed


def _split_quadratic(polynomials: Sequence[tuple[Symbol, dict[int, Expr]]], deadline: _Deadline) -> list[Point]:
    """The zeros of an irreducible polynomial in several parameters which
    is of degree two in one of them, ``A p**2 + B p + C`` with a
    numerical ``A``, whose discriminant is a positive number times a
    square: the two hyperplanes ``p = (-B +- sqrt(B**2 - 4 A C))/(2 A)``
    over a real quadratic field (the bug: the double characteristic root
    of ``3*y'' + b*y' + k**2*y = x**3 - 3`` at ``b**2 = 12*k**2``, ``b =
    2*sqrt(3)*k`` and ``b = -2*sqrt(3)*k``, had no case). ``[]`` for
    another polynomial (the complex hyperplanes ``a = I*b`` and ``a =
    -I*b`` of ``a**2 + b**2`` are no isolated complex values: not listed
    with ``complex_special_values`` either)."""
    for p, coefficients in polynomials:
        if max(coefficients, default=0) != 2 or _symbols(coefficients[2]):
            continue
        seconds = deadline.left(_CANDIDATE_SECONDS)
        if seconds is not None and seconds <= 0:
            return []
        A = coefficients[2]
        B = coefficients.get(1, Integer(0))
        C = coefficients.get(0, Integer(0))
        discriminant = expand(B**2 - 4*A*C)
        factored = attempt(lambda: factor(discriminant), seconds, native=True)
        if factored is None:
            continue
        number: Expr = Integer(1)
        root: Expr = Integer(1)
        square = True
        for f in Mul.make_args(factored):
            if not _symbols(f):
                number = number*f
            elif isinstance(f, Pow) and isinstance(f.exp, Integer) and int(f.exp) % 2 == 0:
                root = root*f.base**(int(f.exp)//2)
            else:
                square = False
        if not square or not isinstance(number, Rational) or not number.is_positive:
            continue
        from sympy_extras.core.power import sqrt
        half = sqrt(number)*root
        return [{p: _expr(expand((-B + half)/(2*A)))}, {p: _expr(expand((-B - half)/(2*A)))}]
    return []


def _vanishing_coefficient_points(coefficients: dict[int, Expr], symbols: list[Symbol],
                                  deadline: _Deadline, complex_: frozenset[Symbol] = frozenset()) -> list[Point]:
    """The zeros of ``c1*p + c0`` (the ``coefficients``) which the solution
    ``p = -c0/c1`` misses: those where ``c1`` and ``c0`` both vanish, a
    point of ``c1 = 0`` completed by a zero of ``c0`` there (the
    discriminant ``b**2 - 4*a*c`` is ``a = b**2/(4*c)`` and also ``b = c
    = 0``; the bug was that ``a*y'' + b*y' + c*y = 0`` had no case at
    ``b = c = 0``, where its general solution ``C1*exp(r1*x) +
    C2*exp(r2*x)`` collapses to ``(C1 + C2)``)."""
    lead = coefficients[1]
    rest = coefficients.get(0, Integer(0))
    others = set(symbols)
    found: list[Point] = []
    for point in _part_zeros(lead, others, deadline, complex_=complex_):
        if deadline.up():
            break
        remainder = expand(_replaced(rest, point))
        if remainder == 0:
            completed: list[Point] = [point]
        else:
            free = others - _symbols_of_point(point)
            completed = []
            for zero in _part_zeros(remainder, free, deadline, complex_=complex_):
                merged: Point = {s: _expr(expand(_replaced(v, zero))) for s, v in point.items()}
                merged.update(zero)
                completed.append(merged)
        for merged in completed:
            if merged not in found and (all(_real_for_real_parameters(v) for v in merged.values())
                                        or _complex_allowed(merged, complex_)):
                found.append(merged)
    if complex_:
        # (the real points first: the complex ones never take their places)
        found = [point for point in found if not complex_point(point)] + [point for point in found
                                                                            if complex_point(point)]
    return found[:_MAX_POINTS]


def _definite_form(g: Expr, symbols: list[Symbol]) -> bool:
    """Whether ``g``, a polynomial in two or more parameters, is a sum of
    terms with numerical coefficients of one sign and even powers of every
    parameter, a pure power of each among them, without a constant term
    (``a**2 + b**2``, ``-a**2 - a**2*b**2 - b**4``): over the reals it
    vanishes where all its parameters are 0 only, an isolated point (the sum of ``1/(k*(k + a**2 + b**2))`` had no
    case at ``a = b = 0``, where it is ``pi**2/6``)."""
    terms = Add.make_args(expand(g))
    signs: set[bool] = set()
    if not terms:
        return False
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


#: the largest degree of an irreducible polynomial whose real roots are
#: listed as ``CRootOf`` (or cosines)
_MAX_ALGEBRAIC_DEGREE = 6


def _algebraic_real_roots(coefficients: dict[int, Expr], p: Symbol) -> list[Expr]:
    """The real roots of an irreducible polynomial with rational
    coefficients of degree three to :data:`_MAX_ALGEBRAIC_DEGREE`: those
    of a cubic with three real roots by cosines when the angle is a
    rational multiple of ``pi`` (``2*cos(2*pi/9)`` for ``a**3 - 3*a +
    1``, DLMF 1.11.iii), the others as ``CRootOf``."""
    from sympy_extras.core.numbers import Rational, pi
    from sympy_extras.functions.elementary.trigonometric import Acos, acos, cos
    from sympy_extras.core.power import sqrt
    from sympy_extras.polys.complexrootof import real_roots
    degree = max(coefficients, default=0)
    if degree > _MAX_ALGEBRAIC_DEGREE or not all(isinstance(c, Rational) for c in coefficients.values()):
        return []
    if degree == 3:
        c3, c2, c1, c0 = (coefficients.get(k, Integer(0)) for k in (3, 2, 1, 0))
        shift = c2 / (3 * c3)
        P = (3 * c3 * c1 - c2**2) / (3 * c3**2)
        Q = (2 * c2**3 - 9 * c3 * c2 * c1 + 27 * c3**2 * c0) / (27 * c3**3)
        if isinstance(P, Rational) and isinstance(Q, Rational) and 4 * P**3 + 27 * Q**2 < 0:
            angle = acos(3 * Q / (2 * P) * sqrt(-3 / P))
            if not angle.has(Acos):
                scale = 2 * sqrt(-P / 3)
                found = [_expr(scale * cos(angle / 3 - 2 * pi * k / 3) - shift) for k in range(3)]
                return sorted(found, key=lambda r: to_float(r))
    polynomial = add(*[c * p**k for k, c in coefficients.items()])
    return real_roots(polynomial, p, radicals=True)


def _operations(e: Expr) -> int:
    """The number of operations of ``e`` (SymPy's ``count_ops``)."""
    n = count_ops(e)
    return int(n.p) if isinstance(n, Integer) else _MAX_RADICAL_OPS + 1


def _windows(conditions: Sequence[Boolean], parameters: Sequence[Symbol]) -> Windows:
    """The bounded intervals of the parameters which the conjunctions of
    ``conditions`` state (``(a > -1) & (a < 1)``, ``Max(0, a) < Min(1, a +
    1)``: ``a`` in ``[-1, 1]``), closed whatever the relations (the
    condition at a point decides); the relations read are those between
    sides whose difference is linear in one parameter, with numerical
    coefficients. ``re(a)`` counts as ``a``: the windows only pick the real
    zeros of the factors, at which ``re(a) = a`` (known bugs, batch 39: the
    condition ``Max(0, re(a)) < Min(1, re(a) + 1)`` of the integral of
    ``x**a/((x + 1)*(x + 2))`` over ``(0, oo)`` for a complex ``a`` had no
    window, and the value ``pi*(2**a - 1)/sin(pi*a)`` no case ``a = 0``, nan
    there for ``log(2)``)."""
    lower: dict[Symbol, float] = {}
    upper: dict[Symbol, float] = {}
    for condition in conditions:
        conjuncts = list(condition.args) if isinstance(condition, And) else [condition]
        for c in conjuncts:
            if not isinstance(c, (Gt, Ge, Lt, Le)):
                continue
            # small - big < 0, for each pair of a Max on the small side and
            # a Min on the big one
            small, big = (c.rhs, c.lhs) if isinstance(c, (Gt, Ge)) else (c.lhs, c.rhs)
            smalls = [_expr(t) for t in small.args] if isinstance(small, Max) else [small]
            bigs = [_expr(t) for t in big.args] if isinstance(big, Min) else [big]
            for u in smalls:
                for v in bigs:
                    difference = u - v
                    real_parts: dict[Basic, Basic] = {
                        node: node.args[0] for node in preorder_traversal(difference)
                        if isinstance(node, Re) and node.args[0] in parameters}
                    if real_parts:
                        difference = _expr(difference._xreplace_evaluated(real_parts))
                    difference = expand(difference)
                    symbols = _sorted(_symbols(difference))
                    if len(symbols) != 1 or symbols[0] not in parameters:
                        continue
                    p = symbols[0]
                    coefficients = _coefficients(difference, p)
                    if coefficients is None or max(coefficients, default=0) != 1 \
                            or any(_symbols(t) for t in coefficients.values()):
                        continue
                    try:
                        c1 = to_float(coefficients[1])
                        bound = -to_float(coefficients.get(0, Integer(0))) / c1
                    except (TypeError, ValueError, ZeroDivisionError):
                        continue
                    if not math.isfinite(bound):
                        continue
                    # c1*p + c0 < 0: p < bound for c1 > 0, p > bound for c1 < 0
                    if c1 > 0:
                        upper[p] = min(bound, upper.get(p, bound))
                    else:
                        lower[p] = max(bound, lower.get(p, bound))
    return {p: (lower[p], upper[p]) for p in lower if p in upper and lower[p] <= upper[p]}


def _solutions_inside(solutions: Set, window: tuple[float, float]) -> Optional[list[Expr]]:
    """The elements in the closed ``window`` of a union of images of the
    integers under linear maps ``c1*k + c0`` (the zeros of ``sin(pi*a)``,
    which the solvers may write as ``Integers`` itself, the image of
    ``k -> k``), at most ``_MAX_POINTS`` of them; ``None`` for a set of
    another form."""
    parts = list(solutions.args) if isinstance(solutions, Union) else [solutions]
    lo, hi = window
    found: list[Expr] = []
    for part in parts:
        if isinstance(part, FiniteSet):
            members = [v for v in part.args if isinstance(v, Expr)]
        elif part == Integers or (isinstance(part, ImageSet) and len(part.variables) == 1
                                  and part.base_sets == (Integers,) and isinstance(part.image, Expr)):
            k: Symbol = Dummy('k')
            image: Expr = k
            if isinstance(part, ImageSet) and isinstance(part.image, Expr):
                k, image = part.variables[0], expand(part.image)
            coefficients = _coefficients(image, k)
            if coefficients is None or max(coefficients, default=0) != 1 \
                    or any(c.free_symbols for c in coefficients.values()):
                return None
            c1 = to_float(coefficients[1])
            c0 = to_float(coefficients.get(0, Integer(0)))
            if c1 == 0:
                return None
            ends = sorted(((lo - c0) / c1, (hi - c0) / c1))
            first, last = math.floor(ends[0]) - 1, math.ceil(ends[1]) + 1
            if last - first > 4 * _MAX_POINTS + 2:
                return None
            members = [expand(image.subs({k: Integer(j)})) for j in range(first, last + 1)]
        else:
            return None
        for v in members:
            if v.free_symbols:
                return None
            value = to_float(v)
            if lo - 1e-12 <= value <= hi + 1e-12 and v not in found:
                found.append(v)
    if len(found) > _MAX_POINTS:
        return None
    return sorted(found, key=to_float)


def _real_roots(g: Expr, p: Symbol) -> list[Expr]:
    """The real roots of a polynomial in ``p`` with constant coefficients
    (SymPy's ``roots(g, filter='R')``): by the native roots, for
    coefficients the native domains do not take (``pi``) by the formulas
    over ``EX`` (none when they are not ported: a cubic or a quartic)."""
    try:
        found = roots(g, p, filter='R')
    except BasePolynomialError:
        from sympy_extras.polys.polyroots import ex_roots
        try:
            listed = ex_roots(g, p)
        except NotImplementedError:
            return []
        return [r for r in listed if all(a.is_real for a in r.as_numer_denom())]
    return [r for r in found if isinstance(r, Expr)]


def _real_solutions(g: Expr, p: Symbol) -> Optional[Set]:
    """The real solutions of ``g = 0`` in ``p`` (SymPy's ``solveset(g, p,
    S.Reals)``): by the native transcendental solver, by the native port
    of SymPy's solveset when it does not reduce the equation."""
    from sympy_extras.solvers.transcendental import solve_transcendental
    found = solve_transcendental(Eq(g, Integer(0)), p)
    if found is not None:
        return found
    from sympy_extras.solvers.solveset import solveset
    return solveset(Eq(g, Integer(0)), p, Reals)


def _real_for_real_parameters(v: Expr) -> bool:
    """Whether ``v`` is real for real nonzero values of its symbols (``1/b``
    is, ``sqrt(b)`` is not known to be)."""
    replacement: Point = {s: Dummy(s.name, real=True, nonzero=True) for s in _sorted(_symbols(v))}
    # the numerator and the denominator apart: (1 - 2*k)/(k - 1) is real wherever it is defined (the
    # bug: it was not known real, k - 1 may vanish, and a*x**2*y'' + 2*k*x*y' - k*y = x**k had no case at
    # a = (1 - 2*k)/(k - 1), where its particular solution x**k/(k*(a*k - a + 2*k - 1)) divides by zero)
    return all(_replaced(part, replacement).is_extended_real is True for part in v.as_numer_denom())


def _complex_allowed(point: Point, complex_: frozenset[Symbol]) -> bool:
    """Whether ``point`` is a complex point which the parameters
    ``complex_`` may take: each value which is not real for real values of
    its symbols is that of a parameter of ``complex_``, and is an explicit
    number (``I``, ``1/2 + I/2``: no ``CRootOf``, no infinity or ``nan``,
    and no symbol: ``a = I*b`` is no isolated value, and the problems on
    such hyperplanes, tried in the first measurements, were mostly
    divergent and cost seconds each)."""
    from sympy_extras.polys.complexrootof import ComplexRootOf
    if not complex_:
        return False
    for p, v in point.items():
        if _real_for_real_parameters(v):
            continue
        if p not in complex_ or v.free_symbols or v.has(ComplexRootOf, nan, zoo, oo, NegativeInfinity()) \
                or not _plain_radicals(v):
            return False
    return True


def _plain_radicals(v: Expr) -> bool:
    """Whether the roots in the number ``v`` are square roots of real
    numbers without roots of their own (``1 + sqrt(2)*I`` is such, not
    ``2**(1/4)*sqrt(1/2 - sqrt(2)/4) + ...``, a root of ``(1 + I)*a**2 +
    2``: the complex points are kept to the simplest)."""
    for node in preorder_traversal(v):
        if isinstance(node, Pow) and not isinstance(node.exp, Integer):
            if node.exp not in (Rational(1, 2), Rational(-1, 2)) or node.base.has(I) \
                    or node.base.is_extended_real is not True \
                    or any(isinstance(inner, Pow) and not isinstance(inner.exp, Integer)
                           for inner in preorder_traversal(node.base)):
                return False
    return True


def complex_point(point: Point) -> bool:
    """Whether a value of ``point`` is not known to be real for real
    values of its symbols (``a = I``, ``a = I*b``): a complex point, which
    only the parameters not known to be real get, with
    ``settings.complex_special_values``. The callers which take a number
    of points put these after the real ones.

    >>> from sympy_extras.core import I, Integer, symbols
    >>> from sympy_extras._special_values import complex_point
    >>> a, b = symbols('a b')
    >>> complex_point({a: I}), complex_point({a: (1 + I)/2}), complex_point({a: Integer(2), b: a + 1})
    (True, True, False)
    """
    return not all(_real_for_real_parameters(v) for v in point.values())


def _complex_roots(g: Expr, p: Symbol) -> list[Expr]:
    """The roots of the polynomial ``g`` in ``p`` with constant
    coefficients (of degree two) which are not real, explicit: by the
    native roots, for coefficients the native domains do not take
    (``pi``) by the formulas over ``EX``."""
    try:
        found: list[Expr] = [r for r in roots(g, p) if isinstance(r, Expr)]
    except BasePolynomialError:
        from sympy_extras.polys.polyroots import ex_roots
        try:
            found = ex_roots(g, p)
        except NotImplementedError:
            return []
    return [r for r in found if r.is_extended_real is False and not r.free_symbols]


def _complex_parameters(parameters: Sequence[Symbol], assumptions: Assumptions,
                        enabled: Optional[bool], deadline: _Deadline) -> frozenset[Symbol]:
    """The ``parameters`` which get complex special points: none unless
    ``enabled`` (``settings.complex_special_values`` for ``None``), else
    those not known to be real, by the flags of the symbol (``real``,
    ``positive``, ``integer`` ...) or by the assumptions (``a > 0``,
    ``element(a, Reals)``: the question is asked within the budget, at
    most ``_CANDIDATE_SECONDS``, and a parameter whose answer does not
    come in time gets no complex point)."""
    if not (settings.complex_special_values if enabled is None else enabled):
        return frozenset()
    items = _assumption_items(assumptions)
    found: set[Symbol] = set()
    for p in parameters:
        if p.is_extended_real is True:
            continue
        if any(p in item.free_symbols for item in items):
            from sympy_extras.assumptions.ask import ask
            from sympy_extras.core.ask import Q
            parameter = p
            seconds = deadline.left(_CANDIDATE_SECONDS)
            if seconds is not None and seconds <= 0:
                continue
            answer = attempt(lambda: (ask(Q.real(parameter), items),), seconds, native=True)
            if answer is None or answer[0] is True:
                continue
        found.add(p)
    return frozenset(found)


def _point_size(point: Point) -> tuple[int, float]:
    """The operations of the values of a point and their largest
    magnitude (their modulus, for complex values): the simpler points are
    tried first (``a = 0`` before ``a = -1``, the budget of the cases
    running out after one or two)."""
    from sympy_extras.core.evalf import numeric_value
    operations = sum(_operations(v) for v in point.values())
    magnitude = 0.0
    for v in point.values():
        if v.free_symbols:
            continue
        try:
            magnitude = max(magnitude, abs(to_float(v)))
        except (TypeError, ValueError, OverflowError):
            z = numeric_value(v, 53)
            if z is not None:
                magnitude = max(magnitude, float(abs(complex(z))))
    return (operations, magnitude)


# ---------------------------------------------------------------------------
# points and conditions

def point_condition(point: Point) -> Boolean:
    """``Eq(p, v)`` for every parameter of the point.

    >>> from sympy_extras.core import symbols, Integer
    >>> from sympy_extras._special_values import point_condition
    >>> a, b = symbols('a b')
    >>> point_condition({a: Integer(0), b: Integer(0)})
    Eq(a, 0) & Eq(b, 0)
    """
    return and_(*[eq(p, v) for p, v in sorted(point.items(), key=lambda item: item[0].name)])


def _assumption_items(assumptions: Assumptions) -> list[Boolean]:
    if assumptions is None:
        return []
    if isinstance(assumptions, (Boolean, bool)):
        return [to_boolean(assumptions)]
    return [to_boolean(a) for a in assumptions]


def point_assumptions(point: Point, assumptions: Assumptions) -> Optional[list[Boolean]]:
    """The assumptions with the point substituted, those which become true
    dropped; ``None`` when one becomes false, or when the flags of a
    symbol refute the point (``Eq(y, 0)`` for a positive ``y``).

    >>> from sympy_extras.core import symbols, Integer
    >>> from sympy_extras._special_values import point_assumptions
    >>> a, b = symbols('a b')
    >>> point_assumptions({a: b}, [a > 0, b < 2])
    [b > 0, b < 2]
    >>> point_assumptions({a: Integer(0)}, a > 0) is None
    True
    """
    return _point_assumptions(point, assumptions, _Deadline(None))


def _point_assumptions(point: Point, assumptions: Assumptions, deadline: _Deadline) -> Optional[list[Boolean]]:
    if any(isinstance(eq(p, v), BooleanFalse) for p, v in point.items()):
        return None
    substituted: list[Boolean] = []
    for item in _assumption_items(assumptions):
        try:
            at = _replaced_boolean(item, point)
        except TypeError:
            # a comparison which cannot be made at the point: kept unsubstituted
            substituted.append(item)
            continue
        if isinstance(at, BooleanFalse):
            return None
        if not isinstance(at, BooleanTrue):
            substituted.append(at)
    seconds = deadline.left(_CANDIDATE_SECONDS)
    if substituted and (seconds is None or seconds > 0):
        from sympy_extras.assumptions.sat import satisfiable
        if attempt(lambda: satisfiable(and_(*substituted)), seconds, native=True) is False:
            # (s > s under k = s, for s > k: the relations of plain symbols do
            # not evaluate)
            return None
    return substituted


def undefined_at(e: Expr, point: Point) -> bool:
    """Whether ``e`` is undefined at the point: ``nan``, ``zoo`` or an
    infinity it did not have appears when the point is substituted.

    >>> from sympy_extras.core import symbols, Integer
    >>> from sympy_extras.functions import sin
    >>> from sympy_extras._special_values import undefined_at
    >>> a = symbols('a')
    >>> undefined_at(sin(a)/a, {a: Integer(0)}), undefined_at(sin(a)/a, {a: Integer(1)})
    (True, False)
    """
    try:
        at = _replaced(e, point)
    except (TypeError, ValueError, ZeroDivisionError, RecursionError):
        return True
    if at.has(nan, zoo):
        return True
    # (and at irrational values: the bug was that the resonance n = -1/2 + sqrt(21)/2 of -x**2*y''/2 +
    # 3*x*y' - n*(n + 1)*y = x**2, where the particular solution -x**2/(n**2 + n - 5) divides by
    # (-1/2 + sqrt(21)/2)**2 + sqrt(21)/2 - 11/2, zero but not until expanded, had no case)
    if any(_symbols(v) or not isinstance(v, Rational) for v in point.values()) and _vanishing_denominator(e, point):
        return True
    return (_infinite(at) and not _infinite(e)) or lower_gamma_pole(e, point) or hypergeometric_pole(e, point)


def lower_gamma_pole(e: Expr, point: Point) -> bool:
    """Whether the point is a pole ``lowergamma(-m, x)``, ``m`` a
    nonnegative integer and ``x`` not zero, of an incomplete gamma function
    of ``e``: it stays unevaluated for a symbolic ``x``, which may be 0
    (where it is 0), and a factor which vanishes there hides it (the bug:
    ``-x**(-n - 2)*x**(n + 1)*(n + 2)*exp(x)*lowergamma(n + 2, x)/(n + 2)! +
    exp(x)/x``, the sum of ``x**k/(k + 1)!`` from -2 to ``n``, was
    ``exp(x)/x`` at ``n = -2``, where the sum is 0)."""
    for node in preorder_traversal(e):
        if isinstance(node, LowerGamma) and _symbols(node.args[0]) & set(point):
            order = _replaced(_expr(node.args[0]), point)
            if isinstance(order, Integer) and order.p <= 0 and _replaced(_expr(node.args[1]), point).is_zero is not True:
                return True
    return False


def hypergeometric_pole(e: Expr, point: Point) -> bool:
    """Whether a lower parameter of a hypergeometric function of ``e`` is a
    nonpositive integer ``-m`` at the point, where its terms are divided by
    zero from the one of index ``m + 1`` on, and no upper parameter
    ``-j``, ``j <= m``, ends the series before it: the function stays
    unevaluated there, and a factor which vanishes, ``1/gamma(-m)``, hides
    it.

    >>> from sympy_extras.core import symbols, Integer
    >>> from sympy_extras.functions import gamma, hyper
    >>> from sympy_extras._special_values import hypergeometric_pole
    >>> n, z = symbols('n z')
    >>> e = hyper([2], [n + 1], z)/gamma(n + 1)
    >>> e.subs(n, -2), hypergeometric_pole(e, {n: Integer(-2)}), hypergeometric_pole(e, {n: Integer(2)})
    (0, True, False)
    """
    for node in preorder_traversal(e):
        if not isinstance(node, Hyper) or not any(_symbols(q) & set(point) for q in node.bq):
            continue
        lower = [q for q in (_replaced(q, point) for q in node.bq) if isinstance(q, Integer) and q.p <= 0]
        if not lower:
            continue
        first = min(-q.p for q in lower)
        upper = [_replaced(a, point) for a in node.ap]
        if not any(isinstance(a, Integer) and -first <= a.p <= 0 for a in upper):
            return True
    return False


def _vanishing_denominator(e: Expr, point: Point) -> bool:
    """Whether the base of a negative power in ``e``, or the argument of a
    logarithm, vanishes identically at a point whose values are symbolic:
    substituted it is not zero until expanded (the bug: the particular
    solution ``a*exp(2*x)/(a**2 + a*b - 4*a - 2*b + 4)`` was taken for
    defined at ``a = 2 - b``)."""
    def vanishes(node: Basic) -> bool:
        if _not_looked_into(node):
            return False
        base: Optional[Expr] = None
        if isinstance(node, Pow) and node.exp.is_negative is True:
            base = node.base
        elif isinstance(node, Log):
            base = _expr(node.args[0])
        if base is not None and _symbols(base) & set(point):
            substituted = expand(_replaced(base, point))
            if substituted == 0 or _cancels(substituted):
                return True
        return any(vanishes(argument) for argument in node.args)

    return vanishes(e)


def _cancels(e: Expr) -> bool:
    """Whether ``e``, a rational function of the parameters, is zero in
    lowest terms (the bug: the base ``a*k - a + 2*k - 1`` at ``a = (1 -
    2*k)/(k - 1)``, zero, was not found zero by ``expand`` alone)."""
    if not e.is_rational_function():
        return False
    try:
        return cancel(e) == 0
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError):
        return False


def _branches(value: Expr) -> list[tuple[Expr, Boolean]]:
    if isinstance(value, Piecewise):
        return [(pair.expr, pair.cond) for pair in value.args]
    return [(value, true)]


def _taken_undefined(branches: Sequence[tuple[Expr, Boolean]], point: Point) -> Optional[str]:
    """How the branch taken at the point fails there: ``'undefined'``
    when its value is undefined at the point and its condition holds
    there, ``'undecided'`` for an undefined branch whose condition the
    point leaves undecided, ``'fallback'`` when it is the unevaluated
    fallback of the caller, ``None`` when it is defined.
    The conditions are evaluated at the point in turn, a branch whose
    condition is false is skipped, and the first whose condition may
    hold decides (one whose condition is undecided and whose value is
    defined leaves the decision to the next)."""
    for e, condition in branches:
        try:
            at = _replaced_boolean(condition, point)
        except TypeError:
            at = condition
        if isinstance(at, BooleanFalse):
            continue
        failing = 'fallback' if _unevaluated(e) else 'undefined' if undefined_at(e, point) else None
        if failing == 'undefined' and not isinstance(at, BooleanTrue) and not _inside_region(condition, at, point):
            # a branch which may not be taken there: the point may lie on
            # the boundary of its region (1/(x**2 - 1) over (p, q) at p = 1)
            failing = 'undecided'
        if failing is not None or isinstance(at, BooleanTrue):
            return failing
    return None


#: the distance of the neighbours of a point at which :func:`_inside_region` evaluates a condition
_NEIGHBOUR_DISTANCE = Rational(1, 1000)


def _inside_region(condition: Boolean, at: Boolean, point: Point) -> bool:
    """Whether a point of one parameter at a rational value lies inside
    the region of ``condition`` in that parameter, for every value of the
    other parameters: the condition there (``at``) no longer has the
    parameter, and is the same at both neighbours of the point. The
    point is then no boundary of the region, and a branch undefined there
    under a condition on the other parameters is undefined at the point
    (the bug: the case a = 0 of the integral of sin(x)*x**(a - 1)*exp(-b*x)
    over (0, oo), whose value for b > 0 and a > -1 has gamma(a), was left
    to the fallback as a point of the boundary of b > 0, and was nan)."""
    if len(point) != 1:
        return False
    ((p, v),) = point.items()
    if not isinstance(v, Rational) or p in at.free_symbols or not at.free_symbols:
        return False
    if any(s.is_integer is True for s in at.free_symbols):
        # a condition on an integer parameter (m >= 0 of a sum to m + 1):
        # its isolated values are joint points of their own (the sum of
        # (-1)**k*binomial(m, k)/binomial(a + k, k) from 2 to m + 1 at
        # a = -1 is 0 at m = 0 alone, which the case a = -1 with the
        # unevaluated sum lost)
        return False
    for shift in (-_NEIGHBOUR_DISTANCE, _NEIGHBOUR_DISTANCE):
        try:
            near = _replaced_boolean(condition, {p: add(v, shift)})
        except TypeError:
            return False
        if near != at:
            return False
    return True


def _taken_branch(branches: Sequence[tuple[Expr, Boolean]], point: Point) -> Optional[int]:
    """The index of the branch taken at the point: the first whose
    condition is not false there, when it is true there; ``None`` when
    the point leaves it undecided."""
    for index, (_, condition) in enumerate(branches):
        try:
            at = _replaced_boolean(condition, point)
        except TypeError:
            return None
        if isinstance(at, BooleanFalse):
            continue
        return index if isinstance(at, BooleanTrue) else None
    return None


def _disjuncts(condition: Boolean) -> list[Boolean]:
    if isinstance(condition, Or):
        return [_boolean(c) for c in condition.args]
    return [condition]


def _contradictory(condition: Boolean) -> bool:
    """Whether ``condition`` is a conjunction with two equations giving a
    symbol different numbers (``Eq(b, -3/2) & Eq(b, 1)``)."""
    parts = condition.args if isinstance(condition, And) else (condition,)
    values: dict[Symbol, Expr] = {}
    for part in parts:
        if not isinstance(part, Eq):
            continue
        lhs, rhs = part.lhs, part.rhs
        if isinstance(rhs, Symbol) and lhs.is_number:
            lhs, rhs = rhs, lhs
        if not (isinstance(lhs, Symbol) and rhs.is_number):
            continue
        if lhs in values and isinstance(eq(values[lhs], rhs), BooleanFalse):
            return True
        values[lhs] = rhs
    return False


def _flattened(special: Expr, point: Point) -> list[tuple[Expr, Boolean, int]]:
    """The value at the point as cases ``(value, condition, equations)``:
    the branches of a ``Piecewise`` under the point's equations and their
    own conditions, an inner point ``Eq(b, 0)`` composed with the outer
    ``Eq(a, b)`` into ``Eq(a, 0) & Eq(b, 0)``."""
    cases: list[tuple[Expr, Boolean, int]] = []
    for e, condition in _branches(special):
        if all(_contradictory(c) for c in _disjuncts(condition)):
            # (a branch which never holds: piecewise_fold of the cases of
            # two components, Eq(b, -3/2) & Eq(b, 1))
            continue
        inners = [condition_point(c) for c in _disjuncts(condition)]
        found = [inner for inner in inners if inner is not None]
        if len(found) == len(inners):
            for inner in found:
                composed: Point = {p: _replaced(v, inner) for p, v in point.items()}
                composed.update(inner)
                cases.append((e, point_condition(composed), len(composed)))
        else:
            cases.append((e, and_(point_condition(point), condition), len(point)))
    # the cases are sorted by their number of equations, and the order of
    # the branches of the value at the point must survive it: a branch
    # counts at least as many as those after it (the bug: the free values
    # y(0), y(1) of a recurrence at a = 0, b = 0, under a condition which
    # is no point, Eq(b, 0) & Eq(a, -2*b) & (Eq(n, 0) | Eq(n, 1)), were
    # put after the branch of n >= 2, which then took them)
    for i in range(len(cases) - 2, -1, -1):
        if cases[i][2] < cases[i + 1][2]:
            cases[i] = (cases[i][0], cases[i][1], cases[i + 1][2])
    return cases


def equality_points(value: Expr, parameters: Sequence[Symbol]) -> list[Point]:
    """The points of the branches of a ``Piecewise`` value whose
    conditions are equations (or disjunctions of conjunctions of
    equations) in the ``parameters``: the isolated values, which the
    numerical checks sampling the regions of the branches never reach.

    >>> from sympy_extras.core import symbols, Eq, Integer
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.functions.elementary.piecewise import piecewise
    >>> from sympy_extras._special_values import equality_points
    >>> y, c = symbols('y c')
    >>> equality_points(piecewise((Integer(2), Eq(y, 1)), ((y**2 - 1)/log(y), True)), [y])
    [{y: 1}]
    >>> equality_points(piecewise((Integer(-1), Eq(c, 0) | Eq(c, 1)), (c, c > 1)), [c])
    [{c: 0}, {c: 1}]
    """
    points: list[Point] = []
    wanted = set(parameters)
    for _, condition in _branches(value):
        for disjunct in _disjuncts(condition):
            point = condition_point(disjunct)
            if point and set(point) <= wanted and point not in points:
                points.append(point)
    return points


def condition_point(condition: Boolean) -> Optional[Point]:
    """The point of a condition which is ``true`` or a conjunction of
    equations ``Eq(p, v)`` with a symbol ``p`` not in ``v``, the
    equations solved; ``None`` for another condition.

    >>> from sympy_extras.core import symbols, Eq
    >>> from sympy_extras._special_values import condition_point
    >>> a, b = symbols('a b')
    >>> condition_point(Eq(a, b) & Eq(b, 0)), condition_point(a > 0)
    ({a: 0, b: 0}, None)
    """
    if isinstance(condition, BooleanTrue):
        return {}
    parts = condition.args if isinstance(condition, And) else (condition,)
    point: Point = {}
    for part in parts:
        if not isinstance(part, Eq):
            return None
        lhs, rhs = part.lhs, part.rhs
        # (by the free symbols: CRootOf(s**3 - 4*s + 1, 0) has s, bound)
        if isinstance(lhs, Symbol) and lhs not in rhs.free_symbols:
            symbol, value = lhs, rhs
        elif isinstance(rhs, Symbol) and rhs not in lhs.free_symbols:
            symbol, value = rhs, lhs
        else:
            return None
        if symbol in point and point[symbol] != value:
            # two values for one symbol (the bug: Eq(b, -3/2) & Eq(b, 1),
            # which piecewise_fold makes of two Piecewise in b, was the
            # point b = 1): no point, or one this does not solve for
            return None
        point[symbol] = value
    # the equations solved: Eq(a, b) & Eq(b, 0) is a = 0, b = 0
    for _ in range(len(point)):
        solved = point
        point = {p: _replaced(v, solved) for p, v in solved.items()}
    if any(_symbols(v) & set(point) for v in point.values()):
        return None
    return point


def defined_problem(integrand: Expr, variables: Sequence[Symbol]) -> bool:
    """Whether ``integrand``, a problem with a point of the parameters
    substituted, is still defined as a function of the ``variables`` (the
    variables of integration) on a set of positive measure (the rule of
    the module documentation): not when ``nan`` or ``zoo`` appears
    (``log(0)``, a division by zero), when a power ``0**e`` stays
    unevaluated (a power of zero is evaluated for an exponent of known
    sign, so that its value, ``0``, ``1`` or ``zoo``, depends on the sign
    of an ``e`` which is not known: ``a**(b*z)`` at ``a = 0``), or when a
    ``DiracDelta`` of an expression free of the variables remains (the
    delta of a constant, ``DiracDelta(a*u)`` at ``a = 0``, is no
    function).

    >>> from sympy_extras.core import symbols, Integer
    >>> from sympy_extras.functions import DiracDelta
    >>> from sympy_extras._special_values import defined_problem
    >>> a, b, z = symbols('a b z')
    >>> defined_problem((a**(b*z)/z).subs(a, 0), [z]), defined_problem((a**(b*z)/z).subs(a, 1), [z])
    (False, True)
    >>> defined_problem(DiracDelta(a*z).subs(a, 0), [z]), defined_problem(Integer(0)**2*z, [z])
    (False, True)
    """
    if integrand.has(nan, zoo):
        return False
    wanted = set(variables)
    for node in preorder_traversal(integrand):
        if isinstance(node, Pow) and node.base.is_zero:
            return False
        if isinstance(node, DiracDelta) and not _symbols(node.args[0]) & wanted:
            return False
    return True


# ---------------------------------------------------------------------------
# the cases

def _same_point_value(v: Expr, w: Expr) -> bool:
    """Whether the numbers ``v`` and ``w`` are equal, one written as a
    ``CRootOf`` and the other as cosines or radicals (``CRootOf(a**3 -
    3*a + 1, 1)`` and ``2*cos(4*pi/9)``): the same minimal polynomial and
    the same numerical value."""
    if v == w:
        return True
    if v.free_symbols or w.free_symbols or not (algebraic_value(v) or algebraic_value(w)):
        return False
    u = Dummy('u')
    mv, mw = _minimal_coefficients(v, u), _minimal_coefficients(w, u)
    if mv is None or mw is None or mv != mw:
        return False
    try:
        return abs(to_float(v) - to_float(w)) < 1e-9
    except (TypeError, ValueError, ArithmeticError):
        return False


def _covered_values(cases: Sequence[tuple[Expr, Boolean, int]]) -> list[tuple[Symbol, Expr]]:
    """The points of one parameter of the cases (``Eq(a, v)``, or a
    disjunction of such)."""
    covered: list[tuple[Symbol, Expr]] = []
    for _, condition, _ in cases:
        for c in _disjuncts(condition):
            point = condition_point(c)
            if point is not None and len(point) == 1:
                ((symbol, v),) = point.items()
                if not v.free_symbols:
                    covered.append((symbol, v))
    return covered


def _off_the_points(condition: Boolean, symbol: Symbol, values: Sequence[Expr]) -> bool:
    """Whether ``condition``, a formula of comparisons of the real
    ``symbol`` with numbers, holds wherever ``symbol`` is none of the
    ``values`` (the condition ``a`` is no root of ``a**3 - 3*a + 1``
    written with inequalities with its CRootOf): it is sampled between
    and beyond all the numbers it compares with."""
    from sympy_extras.core.numbers import Rational
    if symbol.is_extended_real is not True:
        return False
    numbers: list[Expr] = list(values)
    for atom in preorder_traversal(condition):
        if isinstance(atom, Relational):
            lhs, rhs = atom.args[0], atom.args[1]
            if not (isinstance(lhs, Expr) and isinstance(rhs, Expr)):
                return False
            if lhs == symbol and not rhs.free_symbols:
                numbers.append(rhs)
            elif rhs == symbol and not lhs.free_symbols:
                numbers.append(lhs)
            else:
                return False
    if condition.free_symbols != {symbol}:
        return False
    try:
        floats = sorted(to_float(v) for v in numbers)
    except (TypeError, ValueError, ArithmeticError):
        return False
    if any(math.isnan(f) or math.isinf(f) for f in floats):
        return False
    samples = [floats[0] - 1, floats[-1] + 1] + [(f + g)/2 for f, g in zip(floats, floats[1:]) if g - f > 1e-12]
    uncovered = [v for v in numbers if not any(_same_point_value(v, w) for w in values)]
    try:
        points: list[Expr] = [Rational(*f.as_integer_ratio()) for f in samples]
    except (OverflowError, ValueError):
        return False
    for point in points + uncovered:
        if condition._xreplace_evaluated({symbol: point}) != true:
            return False
    return True


def _pruned_branches(branches: Sequence[tuple[Expr, Boolean]],
                     cases: Sequence[tuple[Expr, Boolean, int]]) -> list[tuple[Expr, Boolean]]:
    """The branches of the value after the cases, without those which the
    cases already take: a branch at points of the cases in another form
    (``Eq(a, CRootOf(a**3 - 3*a + 1, 0))`` after ``Eq(a, -2*cos(pi/9))``)
    is dropped, and a branch whose condition only excludes the points of
    the cases holds wherever it is reached, so that its condition is
    ``True`` and the branches after it are dropped (the bug: the integral
    of ``exp((a**3 - 3*a + 1)*x)`` over ``(0, 1)`` had a generic branch
    under four disjunctions of inequalities with the roots, then three
    unreachable unevaluated integrals at them)."""
    covered = _covered_values(cases)
    if not covered:
        return list(branches)
    kept: list[tuple[Expr, Boolean]] = []
    for e, condition in branches:
        disjuncts = _disjuncts(condition)
        inners = [condition_point(c) for c in disjuncts]
        if condition != true and all(inner is not None and len(inner) == 1 for inner in inners):
            if all(any(symbol in inner and _same_point_value(inner[symbol], v) for symbol, v in covered)
                   for inner in inners if inner is not None):
                continue
        symbols = list(condition.free_symbols)
        if condition != true and len(symbols) == 1 and isinstance(symbols[0], Symbol):
            symbol = symbols[0]
            values = [v for s, v in covered if s == symbol]
            if values and _off_the_points(condition, symbol, values):
                kept.append((e, true))
                return kept
        kept.append((e, condition))
    return kept


def _fixes_all(e: Expr, point: Point, parameters: Sequence[Symbol]) -> bool:
    """Whether ``point`` gives rational values to all the parameters of
    ``e``."""
    return all(isinstance(v, Rational) for v in point.values()) and \
        not (_symbols(e) & set(parameters)) - set(point)


def with_special_values(value: Expr, parameters: Sequence[Symbol], assumptions: Assumptions,
                        compute: Compute, defined: Optional[Callable[[Point], bool]] = None,
                        sympy_style: bool = False, budget: Optional[float] = None,
                        keep_unevaluated: bool = True,
                        degenerate: Optional[Callable[[Expr], list[Expr]]] = None,
                        condition_points: bool = False,
                        settled: Sequence[Boolean] = (), max_points: int = _MAX_POINTS,
                        algebraic_points: bool = False, complete: bool = False,
                        complex_points: Optional[bool] = None) -> Expr:
    """``value`` with a case for each isolated value of the ``parameters``
    at which the branch it takes there is undefined (see the module
    documentation), computed by ``compute(point, assumptions at the
    point)``; ``defined(point)`` tells whether the problem itself is
    defined at the point (points where it is not are left out, and so
    are those where ``compute`` gives ``nan`` or ``zoo``, and, unless
    ``keep_unevaluated``, those where it leaves an unevaluated
    ``Integral``, ``Sum`` or ``Product``).

    The cases come first, as ``(value at the point, Eq(p, v))``, the
    branches of ``value`` after them; with ``sympy_style`` a single case
    for a value which is not a ``Piecewise`` is written the way SymPy's
    ``integrate`` writes it, ``Piecewise((generic, Ne(p, v)), (special,
    True))``. ``budget`` bounds the seconds spent on the whole (the
    candidates and the problems at the points); when ``None``,
    ``_BUDGET_SHARE`` of the time limit of the settings, and never more
    than ``_REMAINING_SHARE`` of what is left of an enclosing time limit.
    The points not reached in time, those whose problem takes longer and
    those which ``compute`` cannot solve are left out; with ``complete``
    :class:`CasesIncomplete` is raised instead when the budget runs out
    before the candidates are all found and every point where the branch
    taken is (or may be) undefined is decided, so that the caller does not
    return a value which is wrong at a point not reached (known bugs, batch
    31: the solution of a recurrence was ``0*zoo`` at ``a = -1``, the budget
    spent on the points before it).

    ``degenerate(e)``, for a branch ``e`` of ``value``, gives expressions
    whose zeros in the parameters are points where ``e`` is defined but
    is not the value of the problem (the Wronskian of the fundamental
    system of a general solution of an ODE, which vanishes where two
    characteristic roots coincide): those points are candidates too, and
    are kept when the branch taken there is ``e``.

    With ``condition_points`` the isolated values at which the
    *condition* of a branch is undefined or excludes a point (a zero of
    the base of a negative power in it, ``a**(-2) > 0`` at ``a = 0``;
    the point of ``Ne(a, 0)``; the end of a strict inequality, ``c = 0``
    of ``c > 0``, between two open cases, when every evaluated branch
    leaves it out and it is no other candidate in another form) are
    candidates as well: the value is left to the fallback there, and the
    problem at the point decides.

    ``settled`` are the conditions of branches whose points the caller
    has found: they are not looked into. At most ``max_points`` points
    get cases.

    With ``algebraic_points`` the real roots of irreducible polynomials of
    degree three and more which are no small radicals are candidates too,
    as ``CRootOf`` or cosines (:func:`replaced_at_point`, which the
    caller's ``compute`` and ``defined`` must substitute them with: a
    plain substitution leaves the polynomials which vanish there
    unsimplified).

    With ``complex_points`` (``settings.complex_special_values`` for
    ``None``, on by default) the parameters not known to be real, by
    their flags or by the assumptions, get complex points too: the exact
    non-real numbers which are roots of the linear and quadratic factors
    in one parameter of the candidates (``a = I`` and ``a = -I`` of
    ``log(a**2 + 1)``, ``a = (1 + I)/2`` of ``2*a**2 - 2*a + 1``) and the
    singular points of ``atan`` and ``acot``, where their argument is
    ``I`` or ``-I``; not the complex roots of factors of degree three or
    more (no ``CRootOf`` cases), the complex zeros of transcendental
    factors (``exp(a) - 1`` at ``a = 2*I*pi``), nor complex hyperplanes
    (``a = I*b`` of ``a**2 + b**2``). A complex point is kept only where
    the branch taken there is undefined (or degenerate), not where the
    value is the unevaluated fallback or the condition is undecided
    there. They are tried after the real points, within the same budget
    and the same ``max_points``, and their cases come after those of the
    real points with as many equations; ``complete`` is about the real
    points only (the value is not made wrong at a complex point which is
    not reached: without the setting it is never looked at).

    >>> from sympy_extras.core import symbols, Integer
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras._special_values import with_special_values
    >>> k = symbols('k')
    >>> with_special_values((exp(k) - 1)/k, [k], None, lambda point, assumptions: Integer(1))
    Piecewise((1, Eq(k, 0)), ((exp(k) - 1)/k, True))
    >>> with_special_values(exp(k)/k, [k], None, lambda point, assumptions: Integer(1), sympy_style=True)
    Piecewise((exp(k)/k, Ne(k, 0)), (1, True))
    >>> with_special_values(1/(k**2 + 1), [k], None, lambda point, assumptions: Integer(0), complex_points=True)
    Piecewise((0, Eq(k, I) | Eq(k, -I)), (1/(k**2 + 1), True))
    """
    if not parameters:
        return value
    limit = budget
    if limit is None and settings.timeout is not None:
        limit = _BUDGET_SHARE * settings.timeout
    enclosing = remaining_time()
    if enclosing is not None:
        limit = _REMAINING_SHARE * enclosing if limit is None else min(limit, _REMAINING_SHARE * enclosing)
    deadline = _Deadline(limit)
    complex_ = _complex_parameters(parameters, assumptions, complex_points, deadline)
    branches = _branches(value)
    points: list[Point] = []
    # the points where a branch is degenerate, with the index of the branch
    degenerate_at: list[tuple[Point, int]] = []
    for index, (e, holds) in enumerate(branches):
        if _unevaluated(e) or holds in settled:
            continue
        # the bounded window of a parameter in which the branch holds: the
        # zeros of a periodic factor inside it are candidates (the bug:
        # pi*a/sin(pi*a), the integral of x**a/(1 + x)**2 over (0, oo) for
        # -1 < a < 1, was nan at a = 0, where the integral is 1)
        windows = _windows([holds] + _assumption_items(assumptions), parameters)
        for point in _special_points(e, parameters, assumptions, deadline, windows, complex_):
            if point not in points:
                points.append(point)
        if condition_points:
            for point in _points_of(_condition_parts(holds, set(parameters)), parameters, assumptions, deadline,
                                    complex_=complex_):
                if point not in points:
                    points.append(point)
            for point in _points_of(_boundary_parts(holds, set(parameters)), parameters, assumptions, deadline):
                # (only a point which every case leaves out, and not again in another form: the end q = 0 of q > 0
                # in the cases of Abs(x) over (p, q), which p <= 0 and p >= 0 cover, was a case of its own, and
                # a = CRootOf(a**3 - 3*a + 1, 1) repeated a = 2*cos(2*pi/9))
                if point not in points and _between_cases(branches, point) \
                        and not any(_same_point(point, other) for other in points):
                    points.append(point)
        # the zeros of the coefficients on which the roots by the formulas of Cardano and Ferrari in the branch
        # may be 0/0 (the bug: the general solution of y(4) + 2*a*y(1) - 3*y = 0 by the Ferrari roots of its
        # characteristic polynomial was nan at a = 0, with no case); kept as degenerate points (the problem
        # is solved there) unless the nan of the branch shows at the point: a rational point of a cubic which
        # fixes all the parameters
        for g, kind in formula_degeneracies_in(e):
            for point in _points_of([g], parameters, assumptions, deadline, complex_=complex_):
                if kind == 'quartic' or not _fixes_all(e, point, parameters):
                    degenerate_at.append((point, index))
                if point not in points:
                    points.append(point)
        seconds = deadline.left(_CANDIDATE_SECONDS)
        if degenerate is None or (seconds is not None and seconds <= 0):
            continue
        branch = e
        callback = degenerate
        parts = attempt(lambda: callback(branch), seconds, native=True)
        for point in _points_of(parts or [], parameters, assumptions, deadline, complex_=complex_):
            degenerate_at.append((point, index))
            if point not in points:
                points.append(point)
    if complete and deadline.up():
        raise CasesIncomplete("the candidates of the special values were not all found in time")
    if not algebraic_points:
        points = [point for point in points if not any(algebraic_value(v) for v in point.values())]
    # (the complex points after the real ones, which they never delay; complete is about the real points)
    complex_at: list[Point] = [point for point in points if complex_point(point)] if complex_ else []
    if complex_at:
        points = [point for point in points if point not in complex_at] + complex_at
    # the points where the branch taken is undefined first, those left to
    # the fallback after them (the bug: x**(a - 1)*(exp(-x) - 1/(1 + x))
    # over (0, oo) had no case a = 0, where the formula of -2 < a < 1 is
    # 0*zoo: its budget went to a = -2, on the boundary of the strip, whose
    # integral diverges)
    # (the cases keep the order of the points, whatever the order they are tried in)
    sorted_points: list[tuple[Point, Optional[list[Boolean]], str, int]] = []
    for index, point in enumerate(points):
        if deadline.up():
            if complete and point not in complex_at:
                raise CasesIncomplete("the special values were not all decided in time")
            break
        at = _point_assumptions(point, assumptions, deadline)
        failing = None if at is None else _taken_undefined(branches, point)
        if failing is None and at is not None and (point, _taken_branch(branches, point)) in degenerate_at:
            failing = 'undefined'
        if failing is not None and (failing == 'undefined' or point not in complex_at):
            # (a complex point only where the branch taken is undefined: at a = I*v the integral of
            # exp(-u*v)*sin(a*u) over (0, oo) was left to the fallback by its condition, and solved again there
            # in vain, 20 s)
            sorted_points.append((point, at, failing, index))
    sorted_points.sort(key=lambda item: (item[0] in complex_at, item[2] != 'undefined', _point_size(item[0])))
    cases: list[tuple[Expr, Boolean, int]] = []
    places: list[int] = []
    listed = 0
    for place, (point, at, failing, index) in enumerate(sorted_points):
        if listed >= max_points or deadline.up():
            if complete and deadline.up() and any(item[2] != 'fallback' and item[0] not in complex_at
                                                  for item in sorted_points[place:]):
                raise CasesIncomplete("the special values were not all decided in time")
            break
        if defined is not None and not defined(point):
            continue
        remaining = deadline.left()
        if remaining is not None and remaining <= 0:
            if complete and any(item[2] != 'fallback' and item[0] not in complex_at for item in sorted_points[place:]):
                raise CasesIncomplete("the special values were not all decided in time")
            break
        at_point = point
        special = attempt(lambda: compute(at_point, at), remaining, native=True)
        if special is None and complete and failing != 'fallback' and deadline.up() and point not in complex_at:
            # (the problem at the point not solved in time, not proved to have no value)
            raise CasesIncomplete("the problem at a special value was not solved in time")
        if special is None or special.has(nan, zoo):
            # (the problem at the point has no value either: the sum of
            # 1/((k + a)*(k + a + 1)) from k = 0 has the term 1/0 at a = 0)
            continue
        if failing == 'undecided' and isinstance(special, Piecewise) and _unevaluated(special):
            # the cases with a value of an undefined branch whose region the point may meet (the bug:
            # 1/((x - a)*(x - b)) over (0, 1) was nan at a = b = 2, with no case Eq(a, b))
            valued = [(e, condition) for e, condition in _branches(special) if not _unevaluated(e) and not _infinite(e)]
            if valued:
                special = Piecewise(*valued)
        if failing != 'undefined' and (_unevaluated(special) or _infinite(special)):
            # a point where the value was left to the fallback, and which
            # the problem at the point does not settle either, or where it
            # diverges: on the boundary of a region of divergence (1/x over
            # (p, q) at p = 0) rather than isolated
            continue
        if not keep_unevaluated and _unevaluated(special):
            continue
        listed += 1
        for case in _flattened(special, point):
            if all(case[1] != other[1] for other in cases):
                cases.append(case)
                places.append(index)
    if not cases:
        return value
    placed = sorted(zip(cases, places), key=lambda item: (-item[0][2], item[1]))
    cases = [case for case, _ in placed]
    single = condition_point(cases[0][1]) if sympy_style and len(cases) == 1 and not isinstance(value, Piecewise) else None
    if single:
        generic = or_(*[ne(p, v) for p, v in sorted(single.items(), key=lambda item: item[0].name)])
        return piecewise((value, generic), (cases[0][0], true))
    # consecutive cases with one value are joined here, as a disjunction of
    # points: piecewise would join them in conjunctive form (SymPy's
    # distribute_and_over_or), Eq(b, -1) & (Eq(b, -1) | Eq(k, -1/2)) & ...
    # for the two points b = -1, k = -1/2 and b = -1, k = 1/2
    joined: list[tuple[Expr, Boolean]] = []
    for e, condition, _ in cases:
        if joined and joined[-1][0] == e:
            joined[-1] = (e, or_(joined[-1][1], condition))
        else:
            joined.append((e, condition))
    return piecewise(*joined, *_pruned_branches(branches, cases))


#: a problem at a value of a function of the parameters: its expressions there, and the assumptions
KernelCompute = Callable[[Sequence[Expr], Assumptions], Optional[Expr]]


def with_kernel_values(value: Expr, problem: Sequence[Expr], parameters: Sequence[Symbol], assumptions: Assumptions,
                       compute: KernelCompute, defined: Callable[[Sequence[Expr]], bool], sympy_style: bool = False,
                       budget: Optional[float] = None, keep_unevaluated: bool = True) -> Expr:
    """``value``, that of the ``problem`` (the integrand and the bounds),
    with a case for each value of a *function* of the ``parameters`` at
    which it is undefined, when the values of the parameters themselves
    are no finite list: ``sin(a) = 0`` for ``exp(x*sin(a))/sin(a)``,
    ``log(a) = -a - 1`` for ``exp(x*(a + log(a) + 1))/(a + log(a) + 1)``.
    The function is a parameter of its own in the value and in the
    problem, whose special values are those of :func:`with_special_values`;
    the problem is solved again there by ``compute(expressions,
    assumptions)`` (the bug: the integral of ``exp(x)*exp(x*sin(a))`` had
    no case for ``sin(a) = -1``, ``a = 7*pi/2``, where its value is
    ``zoo``; sympy/sympy#31287).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp, sin
    >>> from sympy_extras._special_values import with_kernel_values
    >>> a, x = symbols('a x')
    >>> with_kernel_values(exp(x*sin(a))/sin(a), [exp(x*sin(a))], [a], None, lambda at, assumptions: x,
    ...                    lambda at: True)
    Piecewise((x, Eq(sin(a), 0)), (exp(x*sin(a))/sin(a), True))
    """
    limit = budget
    if limit is None and settings.timeout is not None:
        limit = _BUDGET_SHARE * settings.timeout
    enclosing = remaining_time()
    if enclosing is not None:
        limit = _REMAINING_SHARE * enclosing if limit is None else min(limit, _REMAINING_SHARE * enclosing)
    deadline = _Deadline(limit)
    for kernel in _kernels_without_points(value, parameters, assumptions, deadline):
        if deadline.up():
            break
        w = Dummy('w', real=True) if kernel.is_extended_real is True else Dummy('w')
        forth: dict[Basic, Basic] = {kernel: w}
        inside = [_expr(e._xreplace_evaluated(forth)) for e in problem]
        if not any(e.has(w) for e in inside):
            continue
        generic = _expr(value._xreplace_evaluated(forth))
        back: dict[Basic, Basic] = {w: kernel}

        def at_point(point: Point, at: Assumptions) -> Optional[Expr]:
            return compute([_replaced(e, point) for e in inside], at)

        def known(point: Point) -> bool:
            if w not in _symbols_of_point(point) or not _attainable(kernel, w, point):
                return False
            return defined([_replaced(e, point) for e in inside])

        others = [p for p in parameters if p in generic.free_symbols]
        # (real points only: the complex values of a function of the parameters are left out of the limited
        # form of the complex points)
        found = with_special_values(generic, [w] + others, assumptions, at_point, known, sympy_style=sympy_style,
                                    budget=deadline.left(), keep_unevaluated=keep_unevaluated, complex_points=False)
        if found != generic:
            value = _expr(found._xreplace_evaluated(back))
    return value


def _attainable(kernel: Expr, w: Symbol, point: Point) -> bool:
    """Whether the function ``kernel`` may take its value at the point: not
    ``exp(a) = 0``, nor ``sin(a) = 2`` for a real ``a``."""
    if set(point) != {w}:
        return True
    v = point[w]
    if v.free_symbols:
        return True
    parameters = _sorted(_symbols(kernel))
    if isinstance(eq(kernel, v), BooleanFalse):
        return False
    if len(parameters) != 1:
        return True
    solutions = attempt(lambda: _real_solutions(kernel - v, parameters[0]), _CANDIDATE_SECONDS, native=True)
    return not isinstance(solutions, EmptySetClass)


def _kernels_without_points(value: Expr, parameters: Sequence[Symbol], assumptions: Assumptions,
                            deadline: _Deadline) -> list[Expr]:
    """The functions of the parameters alone (``sin(a)``, ``log(a)``) in
    the parts of the branches of ``value`` whose zeros may leave it
    undefined, for the parts whose zeros are no list of points."""
    wanted = set(parameters)
    kernels: list[Expr] = []
    for branch, _ in _branches(value):
        if _unevaluated(branch):
            continue
        for part in _undefined_parts(branch, wanted):
            if deadline.up():
                return kernels
            if not _symbols(part) <= wanted:
                continue
            functions = [node for node in part.atoms(DefinedFunction) if isinstance(node, Expr)
                         and _symbols(node) and not isinstance(node, (Abs, Max, Min))]
            # (the outermost ones: sin(sin(a)) and not sin(a))
            outer = [g for g in functions if not any(g is not h and h.has(g) for h in functions)]
            if not outer:
                continue
            # (a point where the part is not found zero gave no case: a = LambertW(exp(-1)) for a + log(a) + 1)
            points = _zeros(part, wanted, deadline)
            if points and all(expand(_replaced(part, point)) == 0 for point in points):
                continue
            kernels.extend(g for g in sorted(outer, key=str) if g not in kernels)
    return kernels
