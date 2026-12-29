r"""Recurrence equations: SymPy's ``rsolve`` and beyond.

:func:`rsolve` takes a recurrence in ``y(n + i)`` as SymPy's ``rsolve``
does and solves it by the first method which applies:

* a **linear** recurrence with rational (or ``c**n``) coefficients:
  :func:`~sympy_extras.solvers.recurr.rsolve_linear` (polynomial,
  hypergeometric and d'Alembertian solutions, cases for the parameters);
* a **multiplicative** recurrence ``y(n + m) = c*y(n)**e_0*...*y(n + m -
  1)**e_(m-1)`` with integer exponents and ``c`` free of ``n``
  (:func:`rsolve_multiplicative`): the solution is ``y(0)**E_0(n)*...*y(m
  - 1)**E_(m-1)(n)*c**W(n)``, the exponents solving the linear recurrence
  ``E(n + m) = e_0*E(n) + ... + e_(m-1)*E(n + m - 1)`` (``W`` with the
  right-hand side 1) from the initial values ``E_j(i) = [i = j]``, ``W(i)
  = 0``; no logarithm is taken, so that the values need not be positive;
* a **Riccati** (homographic) recurrence ``y(n + 1) = (a*y(n) + b)/(c*y(n)
  + d)``, the coefficients functions of ``n`` (:func:`rsolve_riccati`):
  ``c(n)*y(n) + d(n) = u(n + 1)/u(n)`` turns it into the linear recurrence
  ``u(n + 2) - (d(n + 1) + a(n)*c(n + 1)/c(n))*u(n + 1) - c(n + 1)/c(n)*(b(n)*c(n)
  - a(n)*d(n))*u(n) = 0``, with ``u(0) = 1``, ``u(1) = c(0)*y(0) + d(0)``.

:func:`rsolve_system` solves the systems of linear recurrences with
coefficients rational in ``n`` (the right-hand sides sums of hypergeometric
terms) by :mod:`sympy_extras.solvers.recurrence_systems`: a singular
leading matrix is made regular by the shuffle algorithm, each component
satisfies a scalar recurrence found with a cyclic vector, solved by
``rsolve_linear`` from initial values computed by running the system from
``X(0)``, so that the constants of the components agree.

Behaviour decisions (also in ``docs/conventions.md``):

* without initial values the free values are the constants ``C0, C1,
  ...``: the values ``y(0), ..., y(m - 1)`` of a multiplicative recurrence,
  ``y(0)`` of a Riccati one, the components of ``X(0)`` (the values
  ``y_j(0), ..., y_j(m_j - 1)`` in the order of the functions) which no
  constraint of a system determines; ``init`` takes a dictionary ``{y(0): ...}`` or ``{0: ...}``, or a
  list of the first values;
* the nonlinear recurrences hold for ``n >= 0`` with their least shift
  ``y(n)`` (a negative least shift moves the index up, as for the linear
  ones); a least shift above ``y(n)`` gives ``None``;
* ``None`` when no method applies or the linear recurrence met is not
  solved (as SymPy's ``rsolve``), never a partial answer.

Examples
========

>>> from sympy_extras.core import Function, Symbol, Eq
>>> from sympy_extras.solvers.rsolve import rsolve, rsolve_system
>>> n = Symbol('n')
>>> y, z = Function('y'), Function('z')
>>> rsolve(y(n + 2) - y(n + 1) - y(n), y(n), {y(0): 0, y(1): 1})
-sqrt(5)*(1/2 - sqrt(5)/2)**n/5 + sqrt(5)*(1/2 + sqrt(5)/2)**n/5
>>> rsolve(Eq(y(n + 1), 3*y(n)**2), y(n), {y(0): 2})
2**(2**n)*3**(2**n - 1)
>>> rsolve(Eq(y(n + 1), y(n)/(y(n) + 1)), y(n), {y(0): 1})
1/(n + 1)
>>> rsolve_system([Eq(y(n + 1), y(n) + z(n)), Eq(z(n + 1), z(n))], [y(n), z(n)], {y(0): 0, z(0): 1})
{y(n): n, z(n): 1}
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Optional, Sequence, Union

from sympy_extras.core.parameters import evaluating
from sympy_extras.core.add import add
from sympy_extras.core.expr import Expr, to_expr
from sympy_extras.core.function import AppliedUndef, Function, diff, expand
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Integer
from sympy_extras.core.power import pow as power
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, cancel
from sympy_extras.polys.rationaltools import together
from sympy_extras.simplify.powsimp import powsimp
from sympy_extras.simplify.radsimp import denom, numer
from sympy_extras.solvers.recurr import rsolve_linear
from sympy_extras.solvers.recurrence_systems import rsolve_bivariate, rsolve_linear_system

__all__ = ['rsolve', 'rsolve_multiplicative', 'rsolve_riccati', 'rsolve_system']

ZERO = Integer(0)
ONE = Integer(1)

#: the initial values as given: ``{y(0): ...}``, ``{0: ...}`` or a list
InitLike = Union[Mapping[AppliedUndef, Union[Expr, int]], Mapping[int, Union[Expr, int]], Sequence[Union[Expr, int]]]
Equation = Union[Expr, Eq]


def _difference(equation: Equation) -> Expr:
    return add(equation.lhs, mul(Integer(-1), equation.rhs)) if isinstance(equation, Eq) else equation


def _index(y: AppliedUndef) -> Symbol:
    argument = y.args[0] if len(y.args) == 1 else None
    if not isinstance(argument, Symbol):
        raise ValueError("%s is not a function of one symbol" % (y,))
    return argument


def _shifts(expr: Expr, y: AppliedUndef, n: Symbol) -> list[int]:
    """The shifts ``i`` of the applications ``y(n + i)`` in ``expr``."""
    shifts: list[int] = []
    for t in expr.atoms(AppliedUndef):
        if isinstance(t, AppliedUndef) and t.func == y.func:
            point = t.args[0] if len(t.args) == 1 else None
            offset = expand(point - n) if isinstance(point, Expr) else None
            if not isinstance(offset, Integer):
                raise ValueError("%s is not a shift of %s by an integer" % (t, y))
            shifts.append(offset.p)
    if not shifts:
        raise ValueError("no %s in the equation" % (y,))
    return sorted(set(shifts))


def _init_values(init: Optional[InitLike], y: AppliedUndef) -> dict[int, Expr]:
    """The initial values by index."""
    values: dict[int, Expr] = {}
    if init is None:
        return values
    if isinstance(init, Mapping):
        for key, value in init.items():
            if isinstance(key, int):
                values[key] = to_expr(value)
                continue
            point = key.args[0] if isinstance(key, AppliedUndef) and len(key.args) == 1 else None
            if not isinstance(key, AppliedUndef) or key.func != y.func or not isinstance(point, Integer):
                raise ValueError("%s is not a value of %s at an integer" % (key, y))
            values[point.p] = to_expr(value)
        return values
    for i, value in enumerate(init):
        values[i] = to_expr(value)
    return values


def _at(y: AppliedUndef, point: Expr) -> AppliedUndef:
    """The application of the function of ``y`` at ``point``."""
    value = y.func(point)
    if not isinstance(value, AppliedUndef):
        raise TypeError('%s is not an undefined function' % (y.func,))
    return value


def _applied(name: str, n: Symbol) -> AppliedUndef:
    """``name(n)`` for a new undefined function."""
    value = Function(name)(n)
    if not isinstance(value, AppliedUndef):
        raise TypeError(name)
    return value


def _constant(i: int) -> Symbol:
    return Symbol('C%d' % i)


@evaluating
def rsolve(equation: Equation, y: AppliedUndef, init: Optional[InitLike] = None) -> Optional[Expr]:
    """The solution of a recurrence in ``y(n + i)`` (SymPy's ``rsolve``):
    linear (:func:`~sympy_extras.solvers.recurr.rsolve_linear`),
    multiplicative (:func:`rsolve_multiplicative`) or Riccati
    (:func:`rsolve_riccati`); ``None`` when none of them solves it. A
    function of two indices ``a(n, k)`` with constant coefficients goes to
    :func:`~sympy_extras.solvers.recurrence_systems.rsolve_bivariate`,
    ``init`` giving its boundary values.

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.solvers.rsolve import rsolve
    >>> n = Symbol('n')
    >>> y = Function('y')
    >>> rsolve(y(n + 1) - 2*y(n) - 1, y(n), [0])
    2**n - 1
    >>> rsolve(y(n + 2) - y(n + 1)*y(n), y(n), {0: 1, 1: 2})
    2**(-sqrt(5)*(1/2 - sqrt(5)/2)**n/5 + sqrt(5)*(1/2 + sqrt(5)/2)**n/5)
    """
    if len(y.args) == 2:
        # task RC: recurrences in two indices, init the boundary values
        boundary = {key: value for key, value in (init.items() if isinstance(init, Mapping) else [])
                    if isinstance(key, AppliedUndef)}
        if init is not None and len(boundary) != len(init):
            raise ValueError('the boundary values of %s are given as {%s(0, k): ...}' % (y, y.func))
        return rsolve_bivariate(equation, y, boundary)
    values = _init_values(init, y)
    expr = _difference(equation)
    if _is_linear(expr, y):
        start: dict[AppliedUndef, Union[Expr, int]] = {_at(y, Integer(k)): v for k, v in values.items()}
        return rsolve_linear(expr, y, start or None)
    solution = rsolve_multiplicative(expr, y, values)
    if solution is not None:
        return solution
    return rsolve_riccati(expr, y, values)


def _unknowns(expr: Expr, y: AppliedUndef, n: Symbol, shifts: Sequence[int]) -> tuple[Expr, list[Dummy]]:
    """``expr`` with ``y(n + s)`` replaced by dummies, one for each shift."""
    unknowns = [Dummy('u%d' % i) for i in range(len(shifts))]
    replaced = to_expr(expr.subs({y.func(add(n, Integer(s))): u for s, u in zip(shifts, unknowns)}))
    return replaced, unknowns


def _is_linear(expr: Expr, y: AppliedUndef) -> bool:
    """Whether ``expr`` is linear in the applications of ``y`` (after its
    denominators free of them are cleared)."""
    n = _index(y)
    shifts = _shifts(expr, y, n)
    replaced, unknowns = _unknowns(expr, y, n, shifts)
    if any(denom(together(replaced)).has(u) for u in unknowns):
        return False
    # linear: no unknown left in the first derivatives; no Poly over the
    # coefficients (the bug, sympy/sympy#32025 RH1: Poly of Gaussian
    # coefficients raised CoercionFailed, ZZ_I not ported, so that
    # y(n + 2) - 2*(1 + I)*y(n + 1) + 2*I*y(n) was taken for nonlinear: None)
    numerator = numer(together(replaced))
    if not numerator.is_polynomial(*unknowns):
        return False
    return all(not diff(numerator, u).has(*unknowns) for u in unknowns)


def _normalised(expr: Expr, y: AppliedUndef) -> Optional[tuple[Expr, int, Symbol]]:
    """``(expr, order, n)`` with the least shift moved to ``y(n)``;
    ``None`` for a least shift above ``y(n)``."""
    n = _index(y)
    shifts = _shifts(expr, y, n)
    least = shifts[0]
    if least > 0:
        return None
    shifted = to_expr(expr.subs(n, add(n, Integer(-least)))) if least else expr
    return shifted, shifts[-1] - least, n


def rsolve_multiplicative(equation: Equation, y: AppliedUndef, init: Optional[InitLike] = None) -> Optional[Expr]:
    """The solution of ``y(n + m) = c*y(n)**e_0*...*y(n + m - 1)**e_(m-1)``
    with integer exponents and ``c`` free of ``n``: ``y(0)**E_0(n)*...*c**W(n)``
    with the exponents found by
    :func:`~sympy_extras.solvers.recurr.rsolve_linear`; ``None`` for
    another equation.

    Examples
    ========

    >>> from sympy_extras.core import Eq, Function, Symbol
    >>> from sympy_extras.solvers.rsolve import rsolve_multiplicative
    >>> n, c = Symbol('n'), Symbol('c')
    >>> y = Function('y')
    >>> rsolve_multiplicative(Eq(y(n + 1), c*y(n)**3), y(n))
    C0**(3**n)*c**(3**n/2 - 1/2)
    >>> rsolve_multiplicative(Eq(y(n + 1), y(n)**2), y(n), {y(0): -1})
    (-1)**(2**n)
    """
    values = _init_values(init, y)
    normalised = _normalised(_difference(equation), y)
    if normalised is None:
        return None
    expr, m, n = normalised
    if m < 1:
        return None
    replaced, unknowns = _unknowns(expr, y, n, list(range(m + 1)))
    top = unknowns[m]
    try:
        poly = Poly(numer(together(replaced)), top)
    except BasePolynomialError:
        return None
    if poly.degree() != 1 or denom(together(replaced)).has(top):
        return None
    a, b = poly.all_coeffs()
    right = cancel(mul(Integer(-1), b, power(a, -1)))
    num, den = numer(right), denom(right)
    try:
        pn, pd = Poly(num, *unknowns[:m]), Poly(den, *unknowns[:m])
    except BasePolynomialError:
        return None
    if len(pn.terms()) != 1 or len(pd.terms()) != 1:
        return None
    (mn, cn), = pn.terms()
    (md, cd), = pd.terms()
    exponents = [mn[i] - md[i] for i in range(m)]
    c = cancel(mul(cn, power(cd, -1)))
    if c.has(n) or c == ZERO or exponents == [0]*(m - 1) + [1]:
        return None
    z = _applied('_e', n)
    operator = add(_at(z, add(n, Integer(m))),
                   *[mul(Integer(-e), _at(z, add(n, Integer(i)))) for i, e in enumerate(exponents)])
    factors: list[Expr] = []
    for j in range(m):
        start: dict[AppliedUndef, Union[Expr, int]] = {_at(z, Integer(i)): Integer(int(i == j)) for i in range(m)}
        exponent = rsolve_linear(operator, z, start)
        if exponent is None:
            return None
        factors.append(power(values.get(j, _constant(j)), exponent))
    if c != ONE:
        zeros: dict[AppliedUndef, Union[Expr, int]] = {_at(z, Integer(i)): ZERO for i in range(m)}
        exponent = rsolve_linear(add(operator, Integer(-1)), z, zeros)
        if exponent is None:
            return None
        factors.append(power(c, exponent))
    return mul(*factors)


def rsolve_riccati(equation: Equation, y: AppliedUndef, init: Optional[InitLike] = None) -> Optional[Expr]:
    """The solution of ``y(n + 1) = (a*y(n) + b)/(c*y(n) + d)``, ``c != 0``,
    the coefficients functions of ``n``, by the linear recurrence of
    ``u`` with ``c(n)*y(n) + d(n) = u(n + 1)/u(n)`` (see the module
    docstring); ``None`` for another equation, or when the linear
    recurrence is not solved.

    Examples
    ========

    >>> from sympy_extras.core import Eq, Function, Symbol
    >>> from sympy_extras.solvers.rsolve import rsolve_riccati
    >>> n = Symbol('n')
    >>> y = Function('y')
    >>> rsolve_riccati(Eq(y(n + 1), (2*y(n) + 1)/(y(n) + 2)), y(n), {y(0): 0})
    (3**n - 1)/(3**n + 1)
    """
    values = _init_values(init, y)
    normalised = _normalised(_difference(equation), y)
    if normalised is None:
        return None
    expr, m, n = normalised
    if m != 1:
        return None
    replaced, (u0, u1) = _unknowns(expr, y, n, [0, 1])
    try:
        poly = Poly(numer(together(replaced)), u0, u1)
    except BasePolynomialError:
        return None
    if any(e0 > 1 or e1 > 1 for (e0, e1), _ in poly.terms()):
        return None
    alpha, beta = poly.coeff_monomial((1, 1)), poly.coeff_monomial((0, 1))
    gamma, delta = poly.coeff_monomial((1, 0)), poly.coeff_monomial((0, 0))
    if alpha == ZERO or any(e.has(u0, u1) for e in (alpha, beta, gamma, delta)):
        return None
    # y(n + 1) = (a*y + b)/(c*y + d)
    a, b, c, d = mul(Integer(-1), gamma), mul(Integer(-1), delta), alpha, beta
    if cancel(add(mul(a, d), mul(Integer(-1), b, c))) == ZERO:
        return None

    def at(e: Expr, k: int) -> Expr:
        return to_expr(e.subs(n, add(n, Integer(k))))

    ratio = cancel(mul(at(c, 1), power(c, -1)))
    un = _at(_applied('_u', n), n)
    linear = add(_at(un, add(n, Integer(2))),
                 mul(Integer(-1), add(at(d, 1), mul(a, ratio)), _at(un, add(n, ONE))),
                 mul(Integer(-1), ratio, add(mul(b, c), mul(Integer(-1), a, d)), un))
    y0 = values.get(0, _constant(0))
    start: dict[AppliedUndef, Union[Expr, int]] = {
        _at(un, ZERO): ONE, _at(un, ONE): expand(add(mul(to_expr(c.subs(n, ZERO)), y0), to_expr(d.subs(n, ZERO))))}
    solution = rsolve_linear(cancel(linear), un, start)
    if solution is None:
        return None
    following = to_expr(solution.subs(n, add(n, ONE)))
    result = mul(add(mul(following, power(solution, -1)), mul(Integer(-1), d)), power(c, -1))
    return _tidy(result)


def _tidy(e: Expr) -> Expr:
    """A quotient of exponential sums brought to one fraction, the powers
    of a base combined."""
    combined = powsimp(expand(together(e)))
    return cancel(together(combined)) if not combined.has(Symbol('C0')) else together(combined)


def rsolve_system(equations: Sequence[Equation], functions: Sequence[AppliedUndef],
                  init: Optional[Mapping[AppliedUndef, Union[Expr, int]]] = None) -> Optional[dict[AppliedUndef, Expr]]:
    """The solution of a system of linear recurrences in the functions
    ``y_j(n)`` (as many equations as functions), with coefficients
    rational in ``n`` and right-hand sides sums of hypergeometric terms:
    a dictionary ``{y_j(n): solution}``, the free values ``C0, C1, ...``
    (see the module docstring), cases for the values of the parameters at
    which the structure of the system changes; ``None`` when the system
    is not of this form or a component is not solved. It is
    :func:`~sympy_extras.solvers.recurrence_systems.rsolve_linear_system`
    (task RC: the shuffle of a singular leading matrix, uncoupling by
    cyclic vectors).

    Examples
    ========

    >>> from sympy_extras.core import Eq, Function, Symbol
    >>> from sympy_extras.solvers.rsolve import rsolve_system
    >>> n = Symbol('n')
    >>> x, y = Function('x'), Function('y')
    >>> s = rsolve_system([Eq(x(n + 1), x(n) + 2*y(n)), Eq(y(n + 1), 2*x(n) + y(n))], [x(n), y(n)],
    ...                   {x(0): 1, y(0): 0})
    >>> s[x(n)], s[y(n)]
    ((-1)**n/2 + 3**n/2, -(-1)**n/2 + 3**n/2)
    >>> s = rsolve_system([Eq(x(n + 1), (n + 1)*x(n) + y(n)), Eq(y(n + 1), (n + 1)*y(n))], [x(n), y(n)],
    ...                   {x(0): 0, y(0): 1})
    >>> s[x(n)], s[y(n)]
    (factorial(n)*harmonic(n), factorial(n))
    """
    return rsolve_linear_system(equations, functions, init)
