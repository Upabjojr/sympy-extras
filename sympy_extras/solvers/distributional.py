"""Functions with jumps and point masses on the real line: the quadratures
and the checks of linear ODEs with discontinuous or distributional
right-hand sides.

A right-hand side built from ``Heaviside``, ``DiracDelta`` (and its
derivatives), ``sign``, ``Abs``, ``Min``, ``Max`` and ``Piecewise`` with
conditions in the variable ``x`` is, on the real line, a *step form*
(:class:`StepForm`): sorted points `p_1 < \\dots < p_m`, a smooth expression
`P_k` on each open interval `(p_k, p_{k+1})` and point masses
`c\\, \\delta^{(j)}(x - q)` with constant weights,

.. math:: f = P_0 + \\sum_k \\theta(x - p_k) (P_k - P_{k-1})
    + \\sum c\\, \\delta^{(j)}(x - q).

:func:`step_form` builds it bottom-up: the sums, products and functions of
step forms piece by piece on the common refinement of their points, the
points of ``Heaviside(u)``, ``sign(u)``, ``Abs(u)``, ``Min``, ``Max`` and of
the conditions of a ``Piecewise`` the real roots of the arguments (the
differences of the sides of the relations) inside each interval, their
values decided at a sample point of each interval; a delta of a linear
argument is a point mass, ``delta^(j)(c (x - q)) = c^-j |c|^-1
delta^(j)(x - q)``, and the product of a smooth ``g`` with a point mass is
`g\\, \\delta^{(j)}(x - q) = \\sum_i (-1)^i \\binom{j}{i} g^{(i)}(q)
\\delta^{(j-i)}(x - q)` [Gelfand]_ (chapter 1). The points must be
ordered: numbers, or symbols whose order the assumptions decide (one
symbolic point is always ordered).

The antiderivative of a step form (:func:`step_antiderivative`) is the
distributional one: an antiderivative `E_k` of each piece, the constants
chosen so that it is continuous at every point, a jump `c` at a mass
`c\\, \\delta(x - q)`, and `c\\, \\delta^{(j-1)}` for `c\\, \\delta^{(j)}`. So
variation of parameters, whose particular solution
`\\sum_j y_j \\int g\\, C_j / (a_n W)` is made of such antiderivatives,
gives the solution of the equation in the sense of distributions [Kanwal]_
(chapter 4): `y, \\dots, y^{(n-2)}` continuous and `y^{(n-1)}` jumping by
`c/a_n(q)` at a mass `c\\, \\delta(x - q)` of the right-hand side (Green's
function). The answer is written in the family of the right-hand side
(:func:`in_family`): ``Heaviside`` (and ``DiracDelta``) for a right-hand
side with them; ``Abs`` for one with only ``sign`` and ``Abs`` when every
jump can be written so (the solution is `A + \\sum_k \\operatorname{sign}(x -
p_k) B_k`, and ``sign(x - p) B(x)`` is ``B(p + Abs(x - p))`` for ``B`` odd
about ``p``, ``Abs(x - p) B(x)/(x - p)`` when ``x - p`` divides ``B``);
``Piecewise`` otherwise.

:func:`distributional_check` decides whether an explicit solution solves an
equation with steps in the sense of distributions: the solution is
written with ``Heaviside`` functions, differentiated (the derivative of a
jump is a delta), substituted, and the residual brought to a step form,
whose pieces and point masses must all vanish. A ``Piecewise`` solution
which jumps where the equation does not allow it (``y = C1*exp(-x) +
Piecewise((1, x < 1), (0, True))`` for ``y' + y = Piecewise((1, x < 1),
(0, True))``) solves the equation on each interval but not on the line,
and is rejected.

The variable ``x`` is taken real: these functions of ``x`` have no other
meaning as distributions. The value at a jump (``Heaviside(0) = 1/2``) is
not part of a step form, whose functions are defined almost everywhere.

The module works on the objects of the core and imports no SymPy: the
antiderivatives of the pieces by the native
:func:`~sympy_extras.integrals.indefinite.closed_antiderivative`, the
real roots by :func:`~sympy_extras.polys.complexrootof.real_roots`, the
zero tests by :func:`~sympy_extras.solvers._special_values.proved_identically_zero`
and :func:`~sympy_extras._numeric.reliable_complex`.

References
==========

.. [Gelfand] I. M. Gel'fand, G. E. Shilov, *Generalized functions*,
   volume 1, Academic Press, 1964.
.. [Kanwal] R. P. Kanwal, *Generalized functions: theory and
   applications*, 3rd edition, Birkhäuser, 2004.

Examples
========

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import DiracDelta, Heaviside, cos, sign, Abs
>>> from sympy_extras.solvers.distributional import step_antiderivative
>>> x = Symbol('x')
>>> step_antiderivative(cos(x)*DiracDelta(x - 1), x)
cos(1)*Heaviside(x - 1)
>>> step_antiderivative(sign(x), x)
Abs(x)
>>> step_antiderivative(Abs(x), x)
x*Abs(x)/2
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from math import comb
from typing import Callable, Final, Optional, Sequence

from sympy_extras._timeout import attempt
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef, Derivative, diff, expand
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer, Rational, nan, oo, zoo
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import Lt, Relational
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import Abs, Sign, abs_
from sympy_extras.functions.elementary.miscellaneous import Max, Min
from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
from sympy_extras.functions.special.delta_functions import DiracDelta, Heaviside, dirac_delta, heaviside
from sympy_extras.settings import settings

__all__ = ['StepForm', 'Mass', 'has_steps', 'step_form', 'step_antiderivative', 'in_family',
           'distributional_check', 'family']

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)

#: what the polynomial routines and the evaluations raise on what they
#: cannot take
_FAILURES = (ValueError, TypeError, ZeroDivisionError, NotImplementedError, ArithmeticError)


@dataclass(frozen=True)
class Mass:
    """The point mass ``weight * DiracDelta(x - point, order)``, the weight
    free of ``x``."""
    point: Expr
    order: int
    weight: Expr


@dataclass(frozen=True)
class StepForm:
    """A function of the real ``x`` smooth between its sorted ``points``:
    ``pieces[k]`` on ``(points[k - 1], points[k])`` (``pieces[0]`` left of
    the first point, ``pieces[-1]`` right of the last one), plus the point
    ``masses``."""
    x: Symbol
    points: tuple[Expr, ...]
    pieces: tuple[Expr, ...]
    masses: tuple[Mass, ...]

    def as_heaviside(self) -> Expr:
        """``P_0 + sum Heaviside(x - p_k) (P_k - P_{k-1}) + masses``."""
        terms: list[Expr] = [self.pieces[0]]
        for k, p in enumerate(self.points):
            difference = _tidy(self.pieces[k + 1] - self.pieces[k])
            if difference != _ZERO:
                terms.append(mul(difference, heaviside(self.x - p)))
        return add(*terms, *self._mass_terms())

    def as_piecewise(self) -> Expr:
        """``Piecewise((P_0, x < p_1), ..., (P_m, True)) + masses``, with
        the equal neighbouring pieces joined."""
        pairs: list[tuple[Expr, Boolean]] = []
        for k, piece in enumerate(self.pieces):
            if pairs and _zero(piece - pairs[-1][0]):
                if k < len(self.points):
                    pairs[-1] = (pairs[-1][0], Lt(self.x, self.points[k]))
                else:
                    pairs[-1] = (pairs[-1][0], true)
                continue
            pairs.append((piece, Lt(self.x, self.points[k]) if k < len(self.points) else true))
        value = pairs[0][0] if len(pairs) == 1 else piecewise(*pairs)
        return add(value, *self._mass_terms())

    def _mass_terms(self) -> list[Expr]:
        return [mul(m.weight, dirac_delta(self.x - m.point, m.order) if m.order else dirac_delta(self.x - m.point))
                for m in self.masses if m.weight != _ZERO]


# ---------------------------------------------------------------------------
# helpers

def _expr(e: Basic) -> Expr:
    if not isinstance(e, Expr):
        raise TypeError("%s is not an expression" % (e,))
    return e


def _at(e: Expr, x: Symbol, value: Expr) -> Expr:
    return _expr(e._xreplace_evaluated({x: value}))


def _tidy(e: Expr) -> Expr:
    """``e`` simplified within the time limit (a tenth of it)."""
    from sympy_extras.simplify.simplify import simplify
    if e == _ZERO:
        return e
    limit = None if settings.timeout is None else settings.timeout/10
    found = attempt(lambda: simplify(e), limit, native=True)
    return e if found is None else found


def _zero(e: Expr) -> bool:
    """Whether ``e`` is proved zero (cheaply)."""
    if e == _ZERO:
        return True
    try:
        if expand(e) == _ZERO:
            return True
    except _FAILURES:
        return False
    from ._special_values import proved_identically_zero
    return proved_identically_zero(e, 1.0)


def _compare(p: Expr, q: Expr) -> Optional[int]:
    """The sign of ``p - q`` (``None`` when it is not decided)."""
    if p == q:
        return 0
    try:
        d = expand(p - q)
    except _FAILURES:
        return None
    if d == _ZERO or d.is_zero is True:
        return 0
    if d.is_positive is True:
        return 1
    if d.is_negative is True:
        return -1
    if not d.free_symbols:
        from sympy_extras._numeric import reliable_complex
        z = reliable_complex(d, 30)
        if z is not None and z.imag == 0:
            return 0 if z.real == 0 else (1 if z.real > 0 else -1)
    return None


def _merged(*point_lists: Sequence[Expr]) -> Optional[tuple[Expr, ...]]:
    """The union of sorted point lists, sorted; ``None`` when two points
    are not ordered."""
    result: list[Expr] = []
    for points in point_lists:
        for p in points:
            position = 0
            known = False
            while position < len(result):
                c = _compare(p, result[position])
                if c is None:
                    return None
                if c == 0:
                    known = True
                    break
                if c < 0:
                    break
                position += 1
            if not known:
                result.insert(position, p)
    return tuple(result)


def _refined(form: StepForm, points: tuple[Expr, ...]) -> StepForm:
    """``form`` on the finer ``points`` (a sorted superset of its own)."""
    if form.points == points:
        return form
    pieces: list[Expr] = []
    j = 0
    for i in range(len(points) + 1):
        pieces.append(form.pieces[j])
        if i < len(points) and j < len(form.points) and _compare(points[i], form.points[j]) == 0:
            j += 1
    return StepForm(form.x, points, tuple(pieces), form.masses)


def _sample(points: tuple[Expr, ...], i: int) -> Expr:
    """A point inside the ``i``-th interval."""
    if not points:
        return _ZERO
    if i == 0:
        return points[0] - 1
    if i == len(points):
        return points[-1] + 1
    return (points[i - 1] + points[i])/2


def _sign(e: Expr) -> Optional[int]:
    """The sign of the real ``e`` free of ``x``, ``None`` when it is not
    decided or ``e`` is not real."""
    return _compare(e, _ZERO)


def _inside(r: Expr, points: tuple[Expr, ...], i: int) -> Optional[bool]:
    """Whether ``r`` is inside the open ``i``-th interval."""
    if i > 0:
        c = _compare(r, points[i - 1])
        if c is None:
            return None
        if c <= 0:
            return False
    if i < len(points):
        c = _compare(r, points[i])
        if c is None:
            return None
        if c >= 0:
            return False
    return True


def _real_roots(u: Expr, x: Symbol) -> Optional[list[Expr]]:
    """The real points where the rational function ``u`` of ``x`` may
    change its sign (the real roots of its numerator and denominator);
    ``None`` for another ``u`` or roots not found."""
    from sympy_extras.polys.polytools import cancel
    from .kovacic import _coefficients
    try:
        numerator, denominator = cancel(u).as_numer_denom()
    except _FAILURES:
        return None
    found: list[Expr] = []
    for part in (numerator, denominator):
        if not part.has(x):
            continue
        try:
            coefficients = _coefficients(part, x)
        except ValueError:
            return None
        degree = max(coefficients)
        if degree == 1:
            found.append(_expr(-coefficients.get(0, _ZERO)/coefficients[1]))
            continue
        if any(c.free_symbols for c in coefficients.values()):
            return None
        from sympy_extras.polys.complexrootof import real_roots
        try:
            found.extend(real_roots(part, x))
        except _FAILURES:
            return None
    return found


def _with_roots(forms: Sequence[StepForm], arguments: Sequence[Expr], x: Symbol
                ) -> Optional[tuple[tuple[Expr, ...], list[StepForm]]]:
    """The common refinement of the ``forms`` by the real roots of the
    pieces of each step form of ``arguments`` inside their intervals:
    the points and the refined forms (``forms`` first, then those of the
    arguments)."""
    argument_forms: list[StepForm] = []
    for a in arguments:
        found = step_form(a, x)
        if found is None or found.masses:
            return None
        argument_forms.append(found)
    points = _merged(*[f.points for f in forms], *[f.points for f in argument_forms])
    if points is None:
        return None
    refined_arguments = [_refined(f, points) for f in argument_forms]
    extra: list[Expr] = []
    for f in refined_arguments:
        for i, piece in enumerate(f.pieces):
            if not piece.has(x):
                continue
            roots = _real_roots(piece, x)
            if roots is None:
                return None
            for r in roots:
                inside = _inside(r, points, i)
                if inside is None:
                    return None
                if inside:
                    extra.append(r)
    final = _merged(points, extra)
    if final is None:
        return None
    return final, [_refined(f, final) for f in list(forms) + argument_forms]


def _masses(masses: Sequence[Mass]) -> tuple[Mass, ...]:
    """The masses at the same point and of the same order added."""
    result: list[Mass] = []
    for m in masses:
        for i, n in enumerate(result):
            if n.order == m.order and _compare(n.point, m.point) == 0:
                result[i] = Mass(n.point, n.order, n.weight + m.weight)
                break
        else:
            result.append(m)
    return tuple(m for m in result if not _zero(m.weight))


def _times_mass(g: StepForm, m: Mass) -> Optional[list[Mass]]:
    """``g * m``: ``g`` must be smooth enough at the point of the mass
    (its derivatives up to the order of the mass continuous there)."""
    x = g.x
    index = 0
    on_point = False
    while index < len(g.points):
        c = _compare(m.point, g.points[index])
        if c is None:
            return None
        if c == 0:
            on_point = True
            break
        if c < 0:
            break
        index += 1
    piece = g.pieces[index]
    if on_point:
        right = g.pieces[index + 1]
        for j in range(m.order + 1):
            jump = _at(diff(right - piece, x, j) if j else right - piece, x, m.point)
            if not _zero(jump):
                return None
    if g.masses:
        return None
    result: list[Mass] = []
    for i in range(m.order + 1):
        derivative = diff(piece, x, i) if i else piece
        value = _at(derivative, x, m.point)
        if value.has(nan, zoo, oo):
            return None
        weight = mul(Integer((-1)**i*comb(m.order, i)), value, m.weight)
        result.append(Mass(m.point, m.order - i, weight))
    return result


# ---------------------------------------------------------------------------
# the step forms

_STEPS: Final = (Heaviside, DiracDelta, Sign, Abs, Max, Min)


def has_steps(e: Basic, x: Symbol) -> bool:
    """Whether ``e`` has a step in ``x``: a ``Heaviside``, ``DiracDelta``,
    ``sign``, ``Abs``, ``Min`` or ``Max`` of an argument with ``x``, or a
    ``Piecewise`` with ``x`` in a condition.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import Heaviside, Abs
    >>> from sympy_extras.solvers.distributional import has_steps
    >>> x, a = Symbol('x'), Symbol('a')
    >>> has_steps(Heaviside(x - 1), x), has_steps(Abs(a)*x, x)
    (True, False)
    """
    for node in preorder_traversal(e):
        if isinstance(node, _STEPS) and node.has(x):
            return True
        if isinstance(node, Piecewise) and any(pair.cond.has(x) for pair in node.args):
            return True
    return False


def _smooth(e: Expr, x: Symbol) -> StepForm:
    return StepForm(x, (), (e,), ())


def _combined(forms: Sequence[StepForm], x: Symbol, rebuild: Callable[[tuple[Expr, ...]], Expr]
              ) -> Optional[StepForm]:
    """The forms (without masses) combined piece by piece."""
    points = _merged(*[f.points for f in forms])
    if points is None:
        return None
    refined = [_refined(f, points) for f in forms]
    pieces = tuple(rebuild(tuple(f.pieces[i] for f in refined)) for i in range(len(points) + 1))
    return StepForm(x, points, pieces, ())


def _decided(points: tuple[Expr, ...], forms: list[StepForm], x: Symbol,
             choose: Callable[[tuple[Expr, ...], Expr], Optional[Expr]]) -> Optional[StepForm]:
    """The form whose piece on each interval is ``choose`` of the pieces of
    ``forms`` there and a sample point of the interval."""
    pieces: list[Expr] = []
    for i in range(len(points) + 1):
        found = choose(tuple(f.pieces[i] for f in forms), _sample(points, i))
        if found is None:
            return None
        pieces.append(found)
    return StepForm(x, points, tuple(pieces), ())


def _heaviside_form(e: Expr, x: Symbol) -> Optional[StepForm]:
    """``Heaviside``, ``sign`` and ``Abs`` of an argument with ``x``."""
    u = _expr(e.args[0])
    refined = _with_roots([], [u], x)
    if refined is None:
        return None
    points, (form,) = refined

    def choose(values: tuple[Expr, ...], at: Expr) -> Optional[Expr]:
        value = values[0]
        s = 0 if _zero(value) else _sign(_at(value, x, at))
        if s is None:
            return None
        if isinstance(e, Heaviside):
            return _expr(e.args[1]) if s == 0 else Integer(1 if s > 0 else 0)
        if isinstance(e, Sign):
            return Integer(s)
        return mul(Integer(s), value) if s else _ZERO

    return _decided(points, [form], x, choose)


def _extremum_form(e: Expr, x: Symbol) -> Optional[StepForm]:
    """``Max`` and ``Min``: the largest (smallest) argument on each
    interval, decided at a sample point."""
    arguments = [_expr(a) for a in e.args]
    differences = [p - q for i, p in enumerate(arguments) for q in arguments[i + 1:]]
    forms: list[StepForm] = []
    for a in arguments:
        found = step_form(a, x)
        if found is None or found.masses:
            return None
        forms.append(found)
    refined = _with_roots(forms, differences, x)
    if refined is None:
        return None
    points, refined_forms = refined
    largest = isinstance(e, Max)

    def choose(values: tuple[Expr, ...], at: Expr) -> Optional[Expr]:
        best = values[0]
        for value in values[1:len(arguments)]:
            s = _sign(_at(value - best, x, at))
            if s is None:
                return None
            if (s > 0) == largest and s != 0:
                best = value
        return best

    return _decided(points, refined_forms, x, choose)


def _relations(condition: Boolean) -> Optional[list[Relational]]:
    """The relations of a condition made of relations and connectives."""
    from sympy_extras.core.logic import And, Not, Or
    found: list[Relational] = []
    stack: list[Basic] = [condition]
    while stack:
        node = stack.pop()
        if isinstance(node, Relational):
            found.append(node)
        elif isinstance(node, (And, Or, Not)):
            stack.extend(node.args)
        elif not isinstance(node, (BooleanTrue, BooleanFalse)):
            return None
    return found


def _piecewise_form(e: Piecewise, x: Symbol) -> Optional[StepForm]:
    """A ``Piecewise``: with ``x`` in a condition, the first branch whose
    condition holds at a sample point of each interval (the points the
    roots of the differences of the relations); with conditions free of
    ``x`` (cases of the parameters), the same cases on each piece."""
    branches: list[StepForm] = []
    for pair in e.args:
        found = step_form(pair.expr, x)
        if found is None or found.masses:
            return None
        branches.append(found)
    conditions = [pair.cond for pair in e.args]
    if not any(c.has(x) for c in conditions):
        combined = _combined(branches, x, lambda values: piecewise(*zip(values, conditions)))
        return combined
    differences: list[Expr] = []
    for c in conditions:
        relations = _relations(c)
        if relations is None:
            return None
        differences.extend(r.lhs - r.rhs for r in relations if r.has(x))
    refined = _with_roots(branches, differences, x)
    if refined is None:
        return None
    points, refined_forms = refined

    def choose(values: tuple[Expr, ...], at: Expr) -> Optional[Expr]:
        for value, condition in zip(values, conditions):
            holds = condition._xreplace_evaluated({x: at})
            if isinstance(holds, BooleanTrue):
                return value
            if not isinstance(holds, BooleanFalse):
                return None
        return None

    return _decided(points, refined_forms, x, choose)


def _delta_form(e: DiracDelta, x: Symbol) -> Optional[StepForm]:
    """A delta of an argument linear in ``x`` (a point mass), or of a
    polynomial one by its simple real roots."""
    u = _expr(e.args[0])
    order_ = e.args[1] if len(e.args) > 1 else _ZERO
    if not isinstance(order_, Integer):
        return None
    order = int(order_)
    slope = diff(u, x)
    if slope.has(x):
        if order:
            return None
        from sympy_extras.integrals.deltafunctions import expand_diracdelta
        expanded = expand_diracdelta(e, x)
        if expanded == e:
            return None
        return step_form(expanded, x)
    if slope == _ZERO:
        return None
    point = _expr(expand(-(u - slope*x)/slope))
    weight = _expr(_ONE/(slope**order*abs_(slope)))
    return StepForm(x, (), (_ZERO,), (Mass(point, order, weight),))


def _product_form(factors: Sequence[Expr], x: Symbol) -> Optional[StepForm]:
    """A product: the regular parts piece by piece, the point masses of
    one factor times the value of the others at their points."""
    forms: list[StepForm] = []
    for factor_ in factors:
        found = step_form(factor_, x)
        if found is None:
            return None
        forms.append(found)
    with_masses = [f for f in forms if f.masses]
    if len(with_masses) > 1:
        return None
    if not with_masses:
        return _combined(forms, x, lambda values: mul(*values))
    massive = with_masses[0]
    others = [f for f in forms if f is not massive]
    rest = _combined(others, x, lambda values: mul(*values)) if others else _smooth(_ONE, x)
    if rest is None:
        return None
    regular = _combined([StepForm(x, massive.points, massive.pieces, ()), rest], x, lambda values: mul(*values))
    if regular is None:
        return None
    masses: list[Mass] = []
    for m in massive.masses:
        found_masses = _times_mass(rest, m)
        if found_masses is None:
            return None
        masses.extend(found_masses)
    return StepForm(x, regular.points, regular.pieces, _masses(masses))


def step_form(e: Expr, x: Symbol) -> Optional[StepForm]:
    """The step form of ``e`` on the real line (see the module), ``None``
    when its points are not found or not ordered, or when it has a
    product of point masses, a mass inside a function or where another
    factor jumps.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import Heaviside, DiracDelta, Max, exp
    >>> from sympy_extras.solvers.distributional import step_form
    >>> x = Symbol('x')
    >>> F = step_form(Max(x, 0) + exp(x)*DiracDelta(2*x - 2), x)
    >>> F.points, F.pieces, F.masses
    ((0,), (0, x), (Mass(point=1, order=0, weight=E/2),))
    """
    if not has_steps(e, x):
        return _smooth(e, x)
    if isinstance(e, Add):
        forms: list[StepForm] = []
        for a in e.args:
            found = step_form(a, x)
            if found is None:
                return None
            forms.append(found)
        regular = _combined([StepForm(x, f.points, f.pieces, ()) for f in forms], x, lambda values: add(*values))
        if regular is None:
            return None
        return StepForm(x, regular.points, regular.pieces, _masses([m for f in forms for m in f.masses]))
    if isinstance(e, Mul):
        return _product_form([_expr(a) for a in e.args], x)
    if isinstance(e, DiracDelta):
        return _delta_form(e, x)
    if isinstance(e, (Heaviside, Sign, Abs)):
        return _heaviside_form(e, x)
    if isinstance(e, (Max, Min)):
        return _extremum_form(e, x)
    if isinstance(e, Piecewise):
        return _piecewise_form(e, x)
    from sympy_extras.integrals.integral import Integral
    if isinstance(e, (Derivative, AppliedUndef, Integral)) or e.bound_symbols or e._is_foreign_node() or not e.args:
        # (an integral or a sum of a step form is no function of its pieces)
        return None
    if isinstance(e, Pow) and isinstance(e.exp, Integer) and int(e.exp) == 1:
        return step_form(e.base, x)
    # a function of step forms: piece by piece
    arguments = list(e.args)
    if not all(isinstance(a, Expr) for a in arguments):
        return None
    forms = []
    for argument in arguments:
        found = step_form(_expr(argument), x)
        if found is None or found.masses:
            return None
        forms.append(found)
    return _combined(forms, x, lambda values: _expr(e._evaluated(values)))


# ---------------------------------------------------------------------------
# antiderivatives

def _piece_antiderivative(piece: Expr, x: Symbol) -> Optional[Expr]:
    from sympy_extras.integrals.indefinite import closed_antiderivative
    if not piece.has(x):
        return mul(piece, x)
    return closed_antiderivative(piece, x, closed=True)


def form_antiderivative(form: StepForm) -> Optional[StepForm]:
    """The distributional antiderivative of a step form: continuous at its
    points, jumping by ``c`` at a mass ``c*DiracDelta(x - q)``, and
    ``c*DiracDelta(x - q, j - 1)`` for ``c*DiracDelta(x - q, j)``;
    ``None`` when a piece has no closed antiderivative or one which is
    infinite at an end of its interval."""
    x = form.x
    points = _merged(form.points, [m.point for m in form.masses])
    if points is None:
        return None
    refined = _refined(form, points)
    antiderivatives: list[Expr] = []
    for piece in refined.pieces:
        found = _piece_antiderivative(piece, x)
        if found is None:
            return None
        antiderivatives.append(found)
    constants: list[Expr] = [_ZERO]
    for k, p in enumerate(points):
        left = _at(antiderivatives[k], x, p)
        right = _at(antiderivatives[k + 1], x, p)
        if left.has(nan, zoo, oo) or right.has(nan, zoo, oo) or left.has(x) or right.has(x):
            return None
        jump = add(*[m.weight for m in form.masses if m.order == 0 and _compare(m.point, p) == 0])
        constants.append(_tidy(constants[-1] + left - right + jump))
    pieces = tuple(add(E, c) for E, c in zip(antiderivatives, constants))
    masses = tuple(Mass(m.point, m.order - 1, m.weight) for m in form.masses if m.order > 0)
    return StepForm(x, points, pieces, masses)


def family(e: Expr, x: Symbol) -> str:
    """The family in which the solutions of an equation with the
    right-hand side ``e`` are written: ``'heaviside'`` (``e`` has a
    ``Heaviside`` or a ``DiracDelta``), ``'abs'`` (only ``sign`` and
    ``Abs``) or ``'piecewise'``."""
    kinds: set[str] = set()
    for node in preorder_traversal(e):
        if isinstance(node, (Heaviside, DiracDelta)) and node.has(x):
            kinds.add('heaviside')
        elif isinstance(node, (Sign, Abs)) and node.has(x):
            kinds.add('abs')
        elif isinstance(node, (Max, Min)) and node.has(x):
            kinds.add('piecewise')
        elif isinstance(node, Piecewise) and any(pair.cond.has(x) for pair in node.args):
            kinds.add('piecewise')
    if 'heaviside' in kinds:
        return 'heaviside'
    if kinds == {'abs'}:
        return 'abs'
    return 'piecewise'


def _odd_about(b: Expr, x: Symbol, p: Expr) -> bool:
    t = Dummy('t')
    return _zero(add(_at(b, x, p + t), _at(b, x, p - t)))


def _sign_term(b: Expr, x: Symbol, p: Expr) -> Optional[Expr]:
    """``sign(x - p)*b`` as ``b(p + Abs(x - p))`` for ``b`` odd about
    ``p``, as ``Abs(x - p)*b/(x - p)`` when ``x - p`` divides ``b``;
    ``None`` otherwise."""
    from sympy_extras.polys.polytools import cancel
    distance = abs_(x - p)
    if _odd_about(b, x, p):
        return _tidy(_at(b, x, p + distance))
    try:
        quotient = cancel(b/(x - p))
    except _FAILURES:
        return None
    if _zero(_at(quotient.as_numer_denom()[1], x, p)) or _at(quotient, x, p).has(nan, zoo, oo):
        return None
    return mul(_tidy(quotient), distance)


def as_abs(form: StepForm) -> Optional[Expr]:
    """``P_0 + sum (P_k - P_{k-1})/2 + sum sign(x - p_k) (P_k - P_{k-1})/2``
    with every sign term written with ``Abs`` (:func:`_sign_term`); ``None``
    when one of them is not."""
    x = form.x
    smooth: list[Expr] = [form.pieces[0]]
    terms: list[Expr] = []
    for k, p in enumerate(form.points):
        half = _tidy((form.pieces[k + 1] - form.pieces[k])/2)
        if half == _ZERO:
            continue
        smooth.append(half)
        term = _sign_term(half, x, p)
        if term is None:
            return None
        terms.append(term)
    terms.extend(form._mass_terms())
    return add(_tidy(add(*smooth)), *terms)


def _tidied(form: StepForm) -> StepForm:
    return StepForm(form.x, form.points, tuple(_tidy(p) for p in form.pieces), form.masses)


def _written(form: StepForm, kind: str) -> Expr:
    if kind == 'heaviside':
        return form.as_heaviside()
    if kind == 'abs':
        found = as_abs(form)
        if found is not None:
            return found
    return form.as_piecewise()


def step_antiderivative(e: Expr, x: Symbol) -> Optional[Expr]:
    """A distributional antiderivative of ``e`` (see the module), written
    in the family of ``e`` (``Heaviside``, ``Abs`` or ``Piecewise``, see
    :func:`family`); ``None`` when ``e`` has no step form or a piece has
    no closed antiderivative.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import Heaviside, DiracDelta, Piecewise, exp, sin
    >>> from sympy_extras.solvers.distributional import step_antiderivative
    >>> x = Symbol('x')
    >>> step_antiderivative(exp(x)*Piecewise((1, x < 1), (0, True)), x)
    Piecewise((exp(x), x < 1), (E, True))
    >>> step_antiderivative(sin(x)*DiracDelta(x - 2, 1), x)
    sin(2)*DiracDelta(x - 2) - cos(2)*Heaviside(x - 2)
    """
    form = step_form(e, x)
    if form is None:
        return None
    found = form_antiderivative(form)
    if found is None:
        return None
    return _written(_tidied(found), family(e, x))


def in_family(e: Expr, x: Symbol, like: Expr) -> Optional[Expr]:
    """``e`` with its pieces simplified, written in the family of ``like``
    (:func:`family`); ``None`` when ``e`` has no step form.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import Heaviside, sign, cos
    >>> from sympy_extras.solvers.distributional import in_family
    >>> x = Symbol('x')
    >>> in_family((1 - cos(x - 1))*Heaviside(x - 1), x, sign(x - 1))
    Piecewise((0, x < 1), (1 - cos(x - 1), True))
    >>> in_family(x**3*Heaviside(x) - x**3*Heaviside(-x), x, sign(x))
    Abs(x)**3
    """
    form = step_form(e, x)
    if form is None:
        return None
    return _written(_tidied(form), family(like, x))


# ---------------------------------------------------------------------------
# the check

def _nonzero(e: Expr, x: Symbol, at: Expr) -> bool:
    """Whether ``e`` has a reliable nonzero value at ``x = at`` with
    random values of its other symbols."""
    from sympy_extras._numeric import reliable_complex
    if not settings.numerical_checks:
        return False
    generator = random.Random(17)
    for _ in range(2):
        values: dict[Symbol, Expr] = {}
        point = at
        for s in sorted(e.free_symbols | at.free_symbols, key=lambda s: s.name):
            if isinstance(s, Symbol) and s != x:
                values[s] = Rational(generator.randint(3, 19), generator.randint(2, 7))
        if values:
            rule: dict[Basic, Basic] = {k: v for k, v in values.items()}
            point = _expr(at._xreplace_evaluated(rule))
        values[x] = point
        try:
            z = reliable_complex(e, 15, values)
        except _FAILURES:
            z = None
        if z is not None and abs(z) > 1e-10*max(1.0, abs(z)):
            return True
    return False


def distributional_check(equation: Expr, solution: Expr, f: AppliedUndef, after: Optional[Expr] = None
                         ) -> Optional[bool]:
    """Whether ``f = solution`` solves ``equation = 0`` in the sense of
    distributions on the real line (see the module), or on ``x > after``
    when ``after`` is given (the solutions of
    :func:`~sympy_extras.solvers.laplace_ode.dsolve_laplace` hold for
    ``t > 0``): ``True`` when every piece and every point mass of the
    residual is proved zero, ``False`` when one of them has a reliable
    nonzero value, ``None`` when neither is shown, or when the solution or
    the residual has no step form.

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.functions import Piecewise, exp
    >>> from sympy_extras.solvers.distributional import distributional_check
    >>> x, C1 = Symbol('x'), Symbol('C1')
    >>> y = Function('y')(x)
    >>> P = Piecewise((1, x < 1), (0, True))
    >>> distributional_check(y.diff(x) + y - P, C1*exp(-x) + P, y)
    False
    >>> distributional_check(y.diff(x) + y - P, C1*exp(-x) + Piecewise((1, x < 1), (exp(1 - x), True)), y)
    True
    """
    if len(f.args) != 1 or not isinstance(f.args[0], Symbol):
        return None
    x = f.args[0]
    if any(isinstance(node, _STEPS) and node.has(f) for node in preorder_traversal(equation)):
        # a step of the unknown function: a nonlinear equation, not one with steps in x
        return None
    form = step_form(solution, x)
    if form is None:
        return None
    value = form.as_heaviside()
    rule: dict[Basic, Basic] = {f: value}
    for d in equation.atoms(Derivative):
        if isinstance(d, Derivative) and d.expr == f:
            rule[d] = diff(value, *d.variable_count)
    try:
        residual = _expr(equation._xreplace_evaluated(rule))
    except _FAILURES:
        return None
    if residual.has(f):
        return None
    reduced = step_form(residual, x)
    if reduced is None:
        return None
    points = reduced.points
    undecided = False
    for i, piece in enumerate(reduced.pieces):
        if after is not None and i < len(points):
            right = _compare(points[i], after)
            if right is None:
                return None
            if right <= 0:
                continue
        if _zero(piece):
            continue
        if _nonzero(piece, x, _sample(points, i)):
            return False
        undecided = True
    for m in reduced.masses:
        if after is not None:
            position = _compare(m.point, after)
            if position is None:
                return None
            if position <= 0:
                continue
        if _zero(m.weight):
            continue
        if _nonzero(m.weight, x, m.point):
            return False
        undecided = True
    return None if undecided else True
