"""The Laplace transform method for linear ordinary differential equations
and systems with constant coefficients, whose right-hand sides may jump
or have point masses.

For `\\sum_i p_i y^{(i)}(t) = b(t)` the transform
`Y(s) = \\int_{0^-}^\\infty y e^{-st}\\, dt` satisfies [Doetsch]_ (chapter 14)

.. math:: P(s) Y(s) = B(s) + \\sum_{i} p_i \\sum_{j < i} s^{i-1-j} y^{(j)}(0^-),
    \\qquad P(s) = \\sum_i p_i s^i,

and a system `\\sum_f A_{ef}(D) y_f = b_e` the linear system
`A(s) Y = B(s) + (\\text{initial terms})`, solved over the field of
rational functions in ``s``. The right-hand side on `t > 0` is a step
form of :mod:`~sympy_extras.solvers.distributional`: its pieces are
shifted to the origin, `\\mathcal{L}[g(t - a) \\theta(t - a)] = e^{-as}
\\mathcal{L}[g]`, and a mass `c\\, \\delta^{(j)}(t - a)` has the transform
`c s^j e^{-as}`. The transforms of the pieces which are exponential
polynomials `t^k e^{\\sigma t} \\cos(\\omega t + \\varphi)` are written
down (`k! \\operatorname{Re}[e^{i\\varphi}(s - \\sigma + i\\omega)^{k+1}] /
((s - \\sigma)^2 + \\omega^2)^{k+1}`), the others are asked of
:func:`~sympy_extras.integrals.laplace.laplace_rules` (they must be
rational in ``s``). So `Y = \\sum_a e^{-as} R_a(s)` with rational `R_a`,
and

.. math:: y(t) = r_0(t) + \\sum_{a > 0} r_a(t - a)\\, \\theta(t - a),

where `r = \\mathcal{L}^{-1}[R]` (:func:`inverse_laplace_rational`): the
polynomial part `\\sum q_k s^k` of `R = N/Q` gives `\\sum q_k \\delta^{(k)}`,
and the proper part `r_p/Q` is the solution of `Q(D) r = 0` whose initial
values `r^{(l)}(0)` are the coefficients of `s^{-l-1}` in the expansion of
`r_p/Q` at infinity (the basis of `Q(D) r = 0` by
:func:`~sympy_extras.solvers.dsolve.linear_basis`: no partial fractions,
real forms for the complex roots).

**Conventions.** The initial values are those at `0^-`
(``y(0)``, ``Subs(Derivative(y(t), t), t, 0)``, ... in ``ics``; the
constants ``C1, C2, ...`` are `y(0^-), y'(0^-), \\dots` when not given),
so that a delta at `t = 0` acts on them, and the solution is the one of
`t > 0` (at `t = 0` too when the right-hand side has no mass there). It
is written in the family of the right-hand side
(:func:`~sympy_extras.solvers.distributional.family`). The solution is
the generic one in the parameters, as SymPy's ``inverse_laplace_transform``
gives it, with a case of its own, first, at each isolated real value of
the parameters where it is undefined, solved again there (``a = 0`` in
``y'' + a**2*y = Heaviside(t - 1)``). A mass ``DiracDelta(t - a)`` of the
solution is not cut by the step ``Heaviside(t - a)`` of its smooth part.

The module works on the objects of the core and imports no SymPy.

References
==========

.. [Doetsch] G. Doetsch, *Introduction to the Theory and Application of
   the Laplace Transformation*, Springer, 1974, chapters 14 and 19.

Examples
========

>>> from sympy_extras.core import Function, Symbol
>>> from sympy_extras.functions import Heaviside, DiracDelta
>>> from sympy_extras.solvers.laplace_ode import dsolve_laplace
>>> t = Symbol('t')
>>> y = Function('y')(t)
>>> dsolve_laplace(y.diff(t, 2) + y - Heaviside(t - 1), y, {y.subs(t, 0): 0, y.diff(t).subs(t, 0): 0})
Eq(y(t), (1 - cos(t - 1))*Heaviside(t - 1))
>>> dsolve_laplace(y.diff(t, 2) + 3*y.diff(t) + 2*y - DiracDelta(t - 1), y)
Eq(y(t), C1*(2*exp(t) - 1)*exp(-2*t) + C2*(exp(t) - 1)*exp(-2*t) + (exp(t) - E)*exp(1 - 2*t)*Heaviside(t - 1))
"""
from __future__ import annotations

from math import factorial
from typing import Callable, Final, Mapping, Optional, Sequence, Union

from sympy_extras._timeout import attempt
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import AppliedUndef, Derivative, diff, expand
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import I, Integer
from sympy_extras.core.logic import Boolean, true
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.trigonometric import cos, sin
from sympy_extras.functions.special.delta_functions import DiracDelta, dirac_delta, heaviside
from sympy_extras.settings import settings

from .distributional import Mass, StepForm, family, step_form, _compare, _tidy, _written

__all__ = ['dsolve_laplace', 'dsolve_laplace_system', 'laplace_transform_steps', 'inverse_laplace_rational']

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)

_FAILURES = (ValueError, TypeError, ZeroDivisionError, NotImplementedError, ArithmeticError)

#: ``e^{-a s} R(s)`` as ``(a, R)``
Shifted = tuple[Expr, Expr]


def _expr(e: Basic) -> Expr:
    if not isinstance(e, Expr):
        raise TypeError("%s is not an expression" % (e,))
    return e


def _cancel(e: Expr) -> Expr:
    from sympy_extras.polys.polytools import cancel
    try:
        return cancel(e)
    except _FAILURES:
        return e


# ---------------------------------------------------------------------------
# the forward transform

def _exponential_polynomial_transform(g: Expr, t: Symbol, s: Symbol) -> Optional[Expr]:
    """The transform of a sum of ``c t**k exp(sigma t) cos(w t + phi)``
    (or ``sin``), written down; ``None`` for another ``g``."""
    from .dsolve import _forcing_term
    from sympy_extras.core.exprtools import factor_terms
    parts: list[Expr] = []
    for term in Add.make_args(expand(g)):
        if not term.has(t):
            parts.append(term/s)
            continue
        found = _forcing_term(factor_terms(term), t, False)
        if found is None:
            return None
        c, k, sigma, w, phi, is_sin = found
        z = s - sigma
        if w == _ZERO:
            parts.append(c*Integer(factorial(k))/z**(k + 1))
            continue
        # k! Re[e^{i phi} (z + i w)^{k+1}] / (z**2 + w**2)**(k+1), and Re[-i ...] for the sine
        numerator = expand((cos(phi) + I*sin(phi))*(z + I*w)**(k + 1))
        imaginary = numerator.coeff(I)
        real = expand(numerator - I*imaginary)
        if real.has(I) or imaginary.has(I):
            return None
        parts.append(c*Integer(factorial(k))*(imaginary if is_sin else real)/(z**2 + w**2)**(k + 1))
    return _cancel(add(*parts)) if parts else _ZERO


def _piece_transform(g: Expr, t: Symbol, s: Symbol) -> Optional[Expr]:
    """``L[g](s)``, rational in ``s``: written down for an exponential
    polynomial, by :func:`~sympy_extras.integrals.laplace.laplace_rules`
    otherwise; ``None`` when not found or not rational in ``s``."""
    found = _exponential_polynomial_transform(g, t, s)
    if found is not None:
        return found
    from sympy_extras.integrals.laplace import laplace_rules
    positive = Dummy('s', positive=True)
    value = attempt(lambda: laplace_rules(g, t, positive), settings.timeout, native=True)
    if value is None:
        return None
    transformed = _cancel(_expr(value.value._xreplace_evaluated({positive: s})))
    if not _rational(transformed, s):
        return None
    return transformed


def _rational(e: Expr, s: Symbol) -> bool:
    from .kovacic import _coefficients
    numerator, denominator = e.as_numer_denom()
    try:
        _coefficients(numerator, s)
        _coefficients(denominator, s)
    except ValueError:
        return False
    return True


def _restricted(form: StepForm) -> Optional[StepForm]:
    """The step form on ``t > 0`` (and the masses at ``0``): the points
    which are not positive dropped."""
    start = 0
    while start < len(form.points):
        c = _compare(form.points[start], _ZERO)
        if c is None:
            return None
        if c > 0:
            break
        start += 1
    masses: list[Mass] = []
    for m in form.masses:
        c = _compare(m.point, _ZERO)
        if c is None:
            return None
        if c >= 0:
            masses.append(m)
    return StepForm(form.x, form.points[start:], form.pieces[start:], tuple(masses))


def laplace_transform_steps(e: Expr, t: Symbol, s: Symbol) -> Optional[list[Shifted]]:
    """The Laplace transform (from ``0^-``) of ``e`` on ``t > 0`` as a sum
    ``sum exp(-a s) R_a(s)``: the pairs ``(a, R_a)`` with rational ``R_a``;
    ``None`` when ``e`` has no step form on ``t > 0`` or a piece has no
    rational transform.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import Heaviside, DiracDelta, sin
    >>> from sympy_extras.solvers.laplace_ode import laplace_transform_steps
    >>> t, s = Symbol('t'), Symbol('s')
    >>> laplace_transform_steps(Heaviside(t - 1)*t + DiracDelta(t - 2, 1) + sin(t), t, s)
    [(0, 1/(s**2 + 1)), (1, (s + 1)/s**2), (2, s)]
    """
    whole = step_form(e, t)
    if whole is None:
        return None
    form = _restricted(whole)
    if form is None:
        return None
    terms: list[Shifted] = []

    def put(a: Expr, value: Expr) -> None:
        for i, (b, R) in enumerate(terms):
            if _compare(a, b) == 0:
                terms[i] = (b, _cancel(R + value))
                return
        terms.append((a, value))

    first = _piece_transform(form.pieces[0], t, s)
    if first is None:
        return None
    put(_ZERO, first)
    for k, a in enumerate(form.points):
        difference = form.pieces[k + 1] - form.pieces[k]
        shifted = _expr(difference._xreplace_evaluated({t: t + a}))
        transformed = _piece_transform(shifted, t, s)
        if transformed is None:
            return None
        put(a, transformed)
    for m in form.masses:
        put(m.point, mul(m.weight, s**m.order) if m.order else m.weight)
    return [(a, R) for a, R in terms if R != _ZERO]


# ---------------------------------------------------------------------------
# the inverse transform

def inverse_laplace_rational(R: Expr, s: Symbol, t: Symbol) -> Optional[Expr]:
    """The inverse Laplace transform of the rational function ``R`` of
    ``s`` on ``t > 0``: ``sum q_k DiracDelta(t, k)`` for its polynomial
    part, the solution of ``Q(D) r = 0`` with the initial values read from
    the expansion at infinity for the proper part (see the module);
    ``None`` when the roots of the denominator are not found.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.solvers.laplace_ode import inverse_laplace_rational
    >>> t, s = Symbol('t'), Symbol('s')
    >>> inverse_laplace_rational((s + 3)/((s + 1)*(s**2 + 1)), s, t)
    2*sin(t) - cos(t) + exp(-t)
    """
    from .dsolve import linear_basis, _placeholders
    from .kovacic import _coefficients
    from .linsolve import solve_linear_unique
    numerator, denominator = _cancel(R).as_numer_denom()
    try:
        N = _coefficients(numerator, s)
        Q = _coefficients(denominator, s)
    except ValueError:
        return None
    m = max(Q) if Q else 0
    terms: list[Expr] = []
    # the polynomial part, by the division N = q Q + r
    remainder = {k: v for k, v in N.items()}
    leading = Q.get(m, _ZERO)
    if leading == _ZERO:
        return None
    for degree in range(max(remainder, default=-1), m - 1, -1):
        c = remainder.get(degree, _ZERO)
        if c == _ZERO:
            continue
        q = _cancel(c/leading)
        k = degree - m
        terms.append(mul(q, dirac_delta(t, k) if k else dirac_delta(t)))
        for i, qi in Q.items():
            remainder[i + k] = _cancel(remainder.get(i + k, _ZERO) - q*qi)
    if m == 0 or all(v == _ZERO for v in remainder.values()):
        return add(*terms)
    # the initial values: r_{m-1-k} = sum_{l <= k} q_{m-k+l} rho_l
    rho: list[Expr] = []
    for k in range(m):
        value = remainder.get(m - 1 - k, _ZERO)
        for l_ in range(k):
            value = value - Q.get(m - k + l_, _ZERO)*rho[l_]
        rho.append(_cancel(value/leading))
    basis = linear_basis([Q.get(i, _ZERO) for i in range(m + 1)], t, general=False)
    if basis is None or len(basis) != m:
        return None
    unknowns = [Dummy('c%d' % i) for i in range(m)]
    equations: list[Expr] = []
    for l_ in range(m):
        row = [_expr((diff(b, t, l_) if l_ else b)._xreplace_evaluated({t: _ZERO})) for b in basis]
        equations.append(add(*[mul(c, v) for c, v in zip(unknowns, row)]) - rho[l_])
    generic, back = _placeholders(equations, set(unknowns))
    try:
        solution = solve_linear_unique(generic, unknowns)
    except _FAILURES:
        return None
    if solution is None:
        return None
    for c, b in zip(solution, basis):
        value = _cancel(_expr(c._xreplace_evaluated(back)))
        if value != _ZERO:
            terms.append(mul(value, b))
    return add(*terms)


def _inverse(terms: Sequence[Shifted], s: Symbol, t: Symbol) -> Optional[Expr]:
    """``sum exp(-a s) R_a(s)`` inverted: ``r_0(t) + sum r_a(t - a)
    Heaviside(t - a)``."""
    parts: list[Expr] = []
    for a, R in terms:
        r = inverse_laplace_rational(R, s, t)
        if r is None:
            return None
        if a == _ZERO:
            parts.append(r)
            continue
        # (a mass delta^(k)(t - a) is not cut by the step at its own point: the bug, the transform s*exp(-s)/(s + 1)
        # gave DiracDelta(t - 1)*Heaviside(t - 1), for DiracDelta(t - 1) - exp(1 - t)*Heaviside(t - 1))
        masses: list[Expr] = []
        smooth: list[Expr] = []
        for term in Add.make_args(r):
            if not isinstance(term, Expr):
                return None
            shifted = _expr(term._xreplace_evaluated({t: t - a}))
            (masses if term.has(DiracDelta) else smooth).append(shifted)
        parts.extend(masses)
        if smooth:
            parts.append(mul(add(*smooth), heaviside(t - a)))
    return add(*parts)


# ---------------------------------------------------------------------------
# the equations

def _initial_key(f: AppliedUndef, t: Symbol, j: int) -> Expr:
    return f.subs(t, _ZERO) if j == 0 else f.diff(t, j).subs(t, _ZERO)


def _constant_names(taken: set[str], n: int) -> list[Symbol]:
    found: list[Symbol] = []
    k = 1
    while len(found) < n:
        name = 'C%d' % k
        if name not in taken:
            found.append(Symbol(name))
        k += 1
    return found


def _linear_parts(e: Expr, functions: Sequence[AppliedUndef], t: Symbol
                  ) -> Optional[tuple[list[dict[int, Expr]], Expr]]:
    """For each function, ``{i: p_i}`` with ``p_i`` the constant coefficient
    of its ``i``-th derivative in ``e``, and the rest of ``e`` (``-b``);
    ``None`` when ``e`` is not linear with constant coefficients."""
    jets: dict[Basic, Basic] = {}
    symbols_: list[list[Symbol]] = []
    for f in functions:
        order = 0
        for d in e.atoms(Derivative):
            if isinstance(d, Derivative) and d.expr == f:
                order = max(order, sum(int(c) for v, c in d.variable_count if v == t))
        row: list[Symbol] = [Dummy('j%d' % i) for i in range(order + 1)]
        symbols_.append(row)
        for i in range(order, 0, -1):
            jets[Derivative(f, (t, i))] = row[i]
        jets[f] = row[0]
    replaced = expand(_expr(e._xreplace_evaluated(jets)))
    rest = replaced
    coefficients: list[dict[int, Expr]] = []
    for row in symbols_:
        found: dict[int, Expr] = {}
        for i, j in enumerate(row):
            c = rest.coeff(j)
            if c != _ZERO:
                if c.has(t) or any(c.has(k) for r in symbols_ for k in r):
                    return None
                found[i] = c
                rest = expand(rest - c*j)
        coefficients.append(found)
    if any(rest.has(k) for r in symbols_ for k in r) or any(rest.has(f) for f in functions):
        return None
    return coefficients, rest


def _initial_values(functions: Sequence[AppliedUndef], orders: Sequence[int], t: Symbol,
                    ics: Optional[Mapping[Basic, ExprLike]], taken: set[str]) -> list[list[Expr]]:
    given: dict[Basic, Expr] = {key: to_expr(value) for key, value in ics.items()} if ics is not None else {}
    missing = sum(1 for f, n in zip(functions, orders) for j in range(n) if _initial_key(f, t, j) not in given)
    constants = iter(_constant_names(taken, missing))
    values: list[list[Expr]] = []
    for f, n in zip(functions, orders):
        row: list[Expr] = []
        for j in range(n):
            key = _initial_key(f, t, j)
            row.append(given[key] if key in given else next(constants))
        values.append(row)
    return values


def _solved_system(equations: Sequence[Expr], functions: Sequence[AppliedUndef], t: Symbol,
                   ics: Optional[Mapping[Basic, ExprLike]]) -> Optional[list[Expr]]:
    """The solutions on ``t > 0`` of the linear system with constant
    coefficients, in the order of ``functions``."""
    from .dsolve import _placeholders
    from .linsolve import solve_linear_unique
    from .kovacic import _coefficients
    s = Dummy('s')
    parsed: list[tuple[list[dict[int, Expr]], Expr]] = []
    for e in equations:
        found = _linear_parts(e, functions, t)
        if found is None:
            return None
        parsed.append(found)
    orders = [max((max(p[0][i], default=0) for p in parsed), default=0) for i in range(len(functions))]
    taken = {str(sym) for e in equations for sym in e.free_symbols}
    if ics is not None:
        taken |= {str(sym) for v in ics.values() for sym in to_expr(v).free_symbols}
    initial = _initial_values(functions, orders, t, ics, taken)
    # the shifts of the right-hand sides, and the matrix A(s)
    shifted: dict[int, list[Shifted]] = {}
    for row_index, (coefficients, rest) in enumerate(parsed):
        found_terms = laplace_transform_steps(-rest, t, s) if rest != _ZERO else []
        if found_terms is None:
            return None
        shifted[row_index] = found_terms
    shifts: list[Expr] = []
    for found_terms in shifted.values():
        for a, _ in found_terms:
            if not any(_compare(a, b) == 0 for b in shifts):
                shifts.append(a)
    if not any(a == _ZERO for a in shifts):
        shifts.insert(0, _ZERO)
    unknowns = [Dummy('Y%d' % i) for i in range(len(functions))]
    matrix: list[list[Expr]] = []
    initial_terms: list[Expr] = []
    for coefficients, _ in parsed:
        row: list[Expr] = []
        extra: list[Expr] = []
        for f_index, by_order in enumerate(coefficients):
            row.append(add(*[mul(p, s**i) if i else p for i, p in by_order.items()]))
            for i, p in by_order.items():
                for j in range(i):
                    extra.append(mul(p, s**(i - 1 - j), initial[f_index][j]))
        matrix.append(row)
        initial_terms.append(add(*extra))
    # a normal system: the degree of det A(s) is the number of initial values
    from ._special_values import determinant
    det = _cancel(determinant(matrix))
    try:
        degree = max(_coefficients(det, s), default=-1)
    except ValueError:
        return None
    if degree != sum(orders):
        return None
    per_function: list[list[Shifted]] = [[] for _ in functions]
    for a in shifts:
        vector: list[Expr] = []
        for row_index in range(len(equations)):
            value = add(*[R for b, R in shifted[row_index] if _compare(a, b) == 0])
            if a == _ZERO:
                value = value + initial_terms[row_index]
            vector.append(value)
        if all(v == _ZERO for v in vector):
            continue
        system = [add(*[mul(c, u) for c, u in zip(matrix[r], unknowns)]) - vector[r] for r in range(len(equations))]
        generic, back = _placeholders(system, set(unknowns) | {s})
        try:
            solution = solve_linear_unique(generic, unknowns)
        except _FAILURES:
            return None
        if solution is None:
            return None
        for index, value in enumerate(solution):
            restored = _cancel(_expr(value._xreplace_evaluated(back)))
            if restored != _ZERO:
                per_function[index].append((a, restored))
    results: list[Expr] = []
    for terms in per_function:
        found_inverse = _inverse(terms, s, t)
        if found_inverse is None:
            return None
        results.append(found_inverse)
    return results


def _collected(e: Expr, constants: Sequence[Symbol]) -> Expr:
    """``e``, linear in the ``constants``, as ``sum C_i*tidy(c_i) +
    tidy(rest)``."""
    expanded = expand(e)
    rest = expanded
    terms: list[Expr] = []
    for c in constants:
        coefficient = expanded.coeff(c)
        if coefficient == _ZERO or coefficient.has(*constants):
            continue
        terms.append(mul(c, _tidy(coefficient)))
        rest = rest - mul(c, coefficient)
    if not terms:
        return _tidy(e)
    return add(*terms, _tidy(expand(rest)))


def _presented(value: Expr, t: Symbol, like: Expr, constants: Sequence[Symbol]) -> Expr:
    """The solution with its pieces simplified (the terms of each initial
    value apart), in the family of ``like``."""
    form = step_form(value, t)
    if form is None:
        return _collected(value, constants)
    kind = family(like, t) if like != _ZERO else 'heaviside'
    tidied = StepForm(t, form.points, tuple(_collected(p, constants) for p in form.pieces), form.masses)
    return _written(tidied, kind)


def _new_constants(values: Sequence[Expr], before: set[str]) -> list[Symbol]:
    return sorted({c for v in values for c in v.free_symbols
                   if isinstance(c, Symbol) and c.name not in before and c.name.startswith('C')},
                  key=lambda c: c.name)


def _equation(e: Basic) -> Expr:
    if isinstance(e, Eq):
        return _expr(e.lhs) - _expr(e.rhs)
    return _expr(e)


def dsolve_laplace(equation: Basic, f: AppliedUndef, ics: Optional[Mapping[Basic, ExprLike]] = None) -> Optional[Eq]:
    """The solution on ``t > 0`` of a linear ODE with constant coefficients
    by the Laplace transform (see the module), ``None`` when the equation
    is not such or a transform is not found.

    Parameters
    ==========

    equation : Eq or Expr
        The equation, an expression being equated to zero.
    f : AppliedUndef
        The unknown function ``y(t)``.
    ics : dict, optional
        Initial values at ``0^-``: ``{y(0): ..., Subs(Derivative(y(t), t),
        t, 0): ...}`` (``y.subs(t, 0)``, ``y.diff(t).subs(t, 0)``); the
        missing ones are the constants ``C1, C2, ...`` in the order of the
        derivatives.

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol, pi
    >>> from sympy_extras.functions import Piecewise, sin
    >>> from sympy_extras.solvers.laplace_ode import dsolve_laplace
    >>> t = Symbol('t')
    >>> y = Function('y')(t)
    >>> dsolve_laplace(y.diff(t) + y - Piecewise((1, t < 1), (0, True)), y, {y.subs(t, 0): 0})
    Eq(y(t), Piecewise((1 - exp(-t), t < 1), (-(1 - E)*exp(-t), True)))
    """
    if len(f.args) != 1 or not isinstance(f.args[0], Symbol):
        raise ValueError("%s is not a function of one symbol" % (f,))
    t = f.args[0]
    e = _equation(equation)
    found = _solved_system([e], [f], t, ics)
    if found is None:
        return None
    parsed = _linear_parts(e, [f], t)
    like = _ZERO if parsed is None else -parsed[1]
    constants = _new_constants(found, {s.name for s in e.free_symbols if isinstance(s, Symbol)})
    value = _presented(found[0], t, like, constants)
    cased = _parameter_cases([value], [e], ics, t, constants,
                             lambda es, at_ics: _values_of(dsolve_laplace(es[0], f, at_ics)))
    return Eq(f, cased[0])


def _values_of(found: Union[Eq, list[Eq], None]) -> Optional[list[Expr]]:
    """The right-hand sides of a solution or of a family."""
    if found is None:
        return None
    equations = found if isinstance(found, list) else [found]
    if not all(isinstance(q.rhs, Expr) for q in equations):
        return None
    return [_expr(q.rhs) for q in equations]


def _parameter_cases(values: list[Expr], equations: Sequence[Expr], ics: Optional[Mapping[Basic, ExprLike]],
                     t: Symbol, constants: Sequence[Symbol],
                     again: Callable[[list[Expr], Optional[dict[Basic, ExprLike]]], Optional[list[Expr]]]
                     ) -> list[Expr]:
    """The solution with a case of its own, first, for each isolated real
    value of the parameters (of the equations and of the initial values)
    where it is undefined (``(1 - cos(a*(t - 1)))/a**2`` at ``a = 0``),
    solved again there (:func:`~sympy_extras._special_values.special_points`);
    the generic solution alone when there is none, or when a case is not
    solved. With ``settings.complex_special_values`` the complex points
    of the parameters not known to be real too, each left out where the
    problem there is not solved."""
    from sympy_extras._special_values import complex_point, point_condition, special_points, undefined_at
    from sympy_extras.functions.elementary.piecewise import piecewise
    names = {c.name for c in constants}
    symbols: set[Symbol] = set()
    for e in equations:
        symbols |= {s for s in e.free_symbols if isinstance(s, Symbol)}
    for value in (ics or {}).values():
        symbols |= {s for s in to_expr(value).free_symbols if isinstance(s, Symbol)}
    parameters = sorted((s for s in symbols if s != t and s.name not in names), key=lambda s: s.name)
    if not parameters:
        return values
    points: list[dict[Symbol, Expr]] = []
    for value in values:
        for point in special_points(value, parameters, seconds=settings.timeout/10 if settings.timeout else None):
            if any(v.has(t) for v in point.values()) or point in points:
                continue
            if undefined_at(value, point):
                points.append(dict(point))
    if not points:
        return values
    cases: list[tuple[list[Expr], Boolean]] = []
    for point in points:
        rule: dict[Basic, Basic] = {k: v for k, v in point.items()}
        at_equations = [_expr(e._xreplace_evaluated(rule)) for e in equations]
        at_ics: Optional[dict[Basic, ExprLike]] = None
        if ics is not None:
            at_ics = {k: _expr(to_expr(v)._xreplace_evaluated(rule)) for k, v in ics.items()}
        found = again(at_equations, at_ics)
        if found is None or len(found) != len(values):
            if complex_point(point):
                # (a complex point of settings.complex_special_values not solved: no case, the real ones kept)
                continue
            return values
        cases.append((found, point_condition(point)))
    out: list[Expr] = []
    for j, value in enumerate(values):
        pairs: list[tuple[Expr, Boolean]] = [(found[j], condition) for found, condition in cases]
        pairs.append((value, true))
        out.append(piecewise(*pairs))
    return out


def dsolve_laplace_system(equations: Sequence[Basic], functions: Sequence[AppliedUndef],
                          ics: Optional[Mapping[Basic, ExprLike]] = None) -> Optional[list[Eq]]:
    """The solutions on ``t > 0`` of a linear system of ODEs with constant
    coefficients by the Laplace transform (see the module): a list of
    ``Eq(f, ...)`` in the order of ``functions``, ``None`` when the system
    is not such, not normal (the degree of ``det A(s)`` less than the
    number of initial values) or a transform is not found. ``ics`` as in
    :func:`dsolve_laplace`, for every function.

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.functions import Heaviside
    >>> from sympy_extras.solvers.laplace_ode import dsolve_laplace_system
    >>> t = Symbol('t')
    >>> u, v = Function('u')(t), Function('v')(t)
    >>> dsolve_laplace_system([u.diff(t) - v, v.diff(t) + u - Heaviside(t - 1)], [u, v],
    ...                       {u.subs(t, 0): 0, v.subs(t, 0): 0})
    [Eq(u(t), (1 - cos(t - 1))*Heaviside(t - 1)), Eq(v(t), sin(t - 1)*Heaviside(t - 1))]
    """
    if not functions:
        return None
    t0 = functions[0].args[0] if functions[0].args else None
    if not isinstance(t0, Symbol) or any(len(f.args) != 1 or f.args[0] != t0 for f in functions):
        raise ValueError("the functions must be of one and the same symbol")
    t = t0
    es = [_equation(e) for e in equations]
    if len(es) != len(functions):
        return None
    found = _solved_system(es, functions, t, ics)
    if found is None:
        return None
    rests: list[Expr] = []
    for e in es:
        parsed = _linear_parts(e, functions, t)
        if parsed is not None:
            rests.append(-parsed[1])
    like = add(*rests)
    constants = _new_constants(found, {s.name for e in es for s in e.free_symbols if isinstance(s, Symbol)})
    values = [_presented(value, t, like, constants) for value in found]
    cased = _parameter_cases(values, es, ics, t, constants,
                             lambda at, at_ics: _values_of(dsolve_laplace_system(at, functions, at_ics)))
    return [Eq(f, value) for f, value in zip(functions, cased)]
