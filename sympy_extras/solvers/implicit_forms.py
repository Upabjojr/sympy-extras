"""Explicit forms of the implicit solutions of first order ordinary
differential equations.

A first order solver often ends with a relation ``F(x, y) = C1``: the
separable ``y' = cos(y)**2`` with ``tan(y) = C1 + x``, Chini's
``y' = exp(-x)*y**2 + y + exp(x)`` with ``atan(y*exp(-x)) = C1 + x``,
``y' = y/(x*(1 + y))`` with ``y + log(y) = C1 + log(x)``. The relation is
solved for ``y`` (the native port of SymPy's ``solve``,
:func:`~sympy_extras.solvers.solvers.solve_equation`, which gives every
branch it knows: both signs of a square root, ``asin(v)`` and ``pi -
asin(v)``, Lambert's function), the constants are tidied (``exp(C1)``
becomes ``C1``) and the explicit solutions replace the relation **only
when every branch solves the equation wherever it is defined**:

* each branch is substituted into the equation at real sample points of
  the variable, the constant and the parameters, of both signs and not
  only in the principal range of the inverse functions used (twelve real
  values of the branch, at least three): a real value at which the
  residual is reliably not zero
  (:func:`~sympy_extras._numeric.reliable_complex`) refuses the
  inversion. ``asin(y) = C1 + x`` from ``y' = sqrt(1 - y**2)`` stays
  implicit: ``sin(C1 + x)`` solves the equation only where ``cos(C1 +
  x) >= 0``, and the relation says so while the formula would not;
* each branch must not be refuted by
  :func:`~sympy_extras.solvers.ode.check_ode_solution_locally` within a
  tenth of the time limit (two seconds at least): a proof is not
  required, as the proofs of ``LambertW`` forms take minutes.

The inversion is a numerical decision: with ``settings.numerical_checks``
off, the relations stay as they are. Solving the relation takes a
sixth of the time limit at most, the whole inversion of a relation a
third of it.

The branches of Lambert's function: when a branch has the principal
``LambertW(z)``, the branch ``LambertW(z, -1)`` is a solution too where
``-1/e < z < 0`` (``y = -x - 1 - LambertW(C1*exp(-x))`` for ``y' = 1/(x +
y)``: the relation ``log(x + y + 1) - y = C1`` holds on both), and it is
listed when it passes the same checks (on up to 240 sample points, as it
is real on a narrow region only); when it fails at a real point it is no
solution and the principal branch is listed alone, and when fewer than
three sample points make it real it was not checked and the relation
stays implicit. The translates of a branch by the
period of a periodic function are not listed: ``tan(y) = C1 + x`` gives
``y = atan(C1 + x)``, whose translates ``atan(C1 + x) + k*pi`` solve the
equation as well, as SymPy's ``solve`` gives the principal branch of
``atan`` alone. A relation polynomial in ``y`` of degree three or more
stays implicit (the formulas of its roots are longer than it). The
decision is written in ``docs/conventions.md`` ("Implicit solutions made
explicit").

The module works on the objects of the core and imports no SymPy.

Examples
========

>>> from sympy_extras.core import Eq, Function, Symbol
>>> from sympy_extras.functions import asin, atan, cos, sqrt, tan
>>> from sympy_extras.solvers.implicit_forms import explicit_forms
>>> x, C1 = Symbol('x'), Symbol('C1')
>>> y = Function('y')(x)
>>> explicit_forms(y.diff(x) - cos(y)**2, [Eq(tan(y), C1 + x)], y)
[Eq(y(x), atan(C1 + x))]
>>> explicit_forms(y.diff(x) - sqrt(1 - y**2), [Eq(asin(y), C1 + x)], y)
[Eq(asin(y(x)), C1 + x)]
"""
from __future__ import annotations

import random
from typing import Final, Optional, Sequence

from sympy_extras._numeric import reliable_complex
from sympy_extras._timeout import attempt
from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef, Derivative, count_ops, diff
from sympy_extras.core.numbers import Integer, Number, Rational, nan, zoo
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Exp, LambertW, exp, log
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import cancel
from sympy_extras.settings import settings

from ._names import is_constant_name

__all__ = ['explicit_forms', 'explicit_branches', 'holds_wherever_real', 'real_verdict']

_ZERO: Final[Expr] = Integer(0)

#: what the polynomial routines raise on coefficients they cannot take
_FAILURES = (BasePolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError)
#: the failures of a numerical evaluation
_EVALUATION_FAILURES = _FAILURES + (ArithmeticError, RecursionError, OverflowError)
#: the sample points of the numerical check of a branch at most, how many of them must be real, and
#: how many real ones are enough
_SAMPLES = 60
_REAL_SAMPLES = 3
_ENOUGH = 12
#: the sample points at most of the branch -1 of Lambert's function, real on a narrow region only
_LOWER_SAMPLES = 240
#: the least seconds of the symbolic check of a branch
_CHECK_SECONDS = 2.0
#: the digits of the numerical check
_DIGITS = 20


def _share(divisor: int) -> Optional[float]:
    """A share of the time limit of the settings (``None`` without one)."""
    return None if settings.timeout is None else settings.timeout/divisor


def _replaced(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    value = e._xreplace_evaluated(rule)
    if not isinstance(value, Expr):
        raise TypeError("%s is not an expression" % (value,))
    return value


def _as_zero(equation: Basic) -> Expr:
    if isinstance(equation, Eq):
        lhs, rhs = equation.lhs, equation.rhs
        if not isinstance(lhs, Expr) or not isinstance(rhs, Expr):
            raise TypeError("%s is not an equation" % (equation,))
        return lhs - rhs
    if not isinstance(equation, Expr):
        raise TypeError("%s is not an equation" % (equation,))
    return equation


def _normal(e: Expr) -> Expr:
    try:
        return cancel(e)
    except _FAILURES:
        return e


def _order_one(equation: Expr, f: AppliedUndef) -> bool:
    """Whether ``f'`` is the highest derivative of ``f`` in ``equation``."""
    orders = [sum(int(n) for _, n in d.variable_count) for d in equation.atoms(Derivative)
              if isinstance(d, Derivative) and d.expr == f]
    return bool(orders) and max(orders) == 1


def _constants(relation: Expr, equation: Expr) -> list[Symbol]:
    """The constants ``C1, C2, ...`` of a solution which the equation does
    not have."""
    taken = {s.name for s in equation.free_symbols if isinstance(s, Symbol)}
    return sorted((s for s in relation.free_symbols if isinstance(s, Symbol) and is_constant_name(s.name)
                   and s.name not in taken), key=lambda s: s.name)


def _ops(e: Expr) -> int:
    ops = count_ops(e)
    return int(ops) if isinstance(ops, Integer) else 0


def _absorbed(g: Expr, C: Symbol) -> Expr:
    """``g`` with the exponentials of the constant ``C`` absorbed into it:
    ``exp(A)`` with ``A = k*C + B`` (or ``k*log(C) + B``) is ``exp(k*C)*exp(B)``
    (``C**k*exp(B)``), and when ``C`` is then only in ``exp(k*C)`` for one
    ``k``, ``exp(k*C)`` becomes ``C`` (``LambertW(x*exp(C1))`` is
    ``LambertW(C1*x)``); the sign of ``C`` is changed when that makes
    ``g`` shorter. The caller checks the result: the new family has the
    members ``C <= 0`` too."""
    rule: dict[Basic, Basic] = {}
    for node in preorder_traversal(g):
        if not isinstance(node, Exp) or node in rule:
            continue
        A = node.args[0]
        if not isinstance(A, Expr) or not A.has(C):
            continue
        slope = _normal(diff(A, C))
        if isinstance(slope, Number) and slope != _ZERO:
            rest = _normal(A - slope*C)
            if not rest.has(C):
                rule[node] = exp(slope*C)*exp(rest)
            continue
        power = _normal(slope*C)
        if isinstance(power, Number) and power != _ZERO:
            rest = _normal(A - power*log(C))
            if not rest.has(C):
                rule[node] = C**power*exp(rest)
    if rule:
        g = _replaced(g, rule)
    # the exponentials exp(k*C) themselves (exp(1 - LambertW(x*exp(C1))) holds one inside)
    exponentials = {node for node in preorder_traversal(g) if isinstance(node, Exp) and node.args[0].has(C)
                    and isinstance(node.args[0], Expr) and isinstance(_normal(node.args[0]/C), Number)}
    if len(exponentials) == 1:
        [node] = exponentials
        T = Dummy('T')
        replaced = _replaced(g, {node: T})
        if not replaced.has(C):
            g = _replaced(replaced, {T: C})
    flipped = _replaced(g, {C: -C})
    if _ops(flipped) < _ops(g):
        g = flipped
    return g


def _lower_branches(g: Expr) -> Optional[Expr]:
    """``g`` with its principal ``LambertW(z)`` replaced by the branch
    ``LambertW(z, -1)``, ``None`` when it has none."""
    principal = [node for node in preorder_traversal(g) if isinstance(node, LambertW) and len(node.args) == 1]
    if not principal:
        return None
    rule: dict[Basic, Basic] = {}
    for node in principal:
        argument = node.args[0]
        if isinstance(argument, Expr):
            rule[node] = LambertW(argument, Integer(-1))
    return _replaced(g, rule)


def _residual(equation: Expr, f: AppliedUndef, g: Expr) -> Expr:
    """``equation`` with ``f = g`` and ``f' = g'``."""
    x = f.args[0]
    if not isinstance(x, Symbol):
        raise ValueError("the function must depend on a symbol")
    rule: dict[Basic, Basic] = {}
    for d in equation.atoms(Derivative):
        if isinstance(d, Derivative) and d.expr == f:
            rule[d] = diff(g, *d.variable_count)
    with_derivatives = _replaced(equation, rule)
    return _replaced(with_derivatives, {f: g})


def _real(z: complex) -> bool:
    return abs(z.imag) <= 1e-12*(1 + abs(z.real))


def _sample(s: Symbol, rng: random.Random) -> Expr:
    """A real value of ``s`` respecting its sign (for the parameters
    declared positive)."""
    value = Rational(rng.randint(1, 20), rng.randint(1, 20))
    if s.is_positive is True or s.is_nonnegative is True:
        return value
    if s.is_negative is True or s.is_nonpositive is True:
        return -value
    return value if rng.random() < 0.5 else -value


def holds_wherever_real(equation: Basic, f: AppliedUndef, g: Expr, samples: int = _SAMPLES) -> bool:
    """Whether ``f = g`` solves ``equation`` at every real sample point
    (the variable, the constants and the parameters real, of both signs
    unless declared otherwise, twelve points at most) where ``g`` is
    real and the values reliable; ``False`` when it fails at one, or when fewer than
    three points are real (a branch which is complex for real values
    tells nothing).

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.functions import atan, cos, sin, sqrt
    >>> from sympy_extras.solvers.implicit_forms import holds_wherever_real
    >>> x, C1 = Symbol('x'), Symbol('C1')
    >>> y = Function('y')(x)
    >>> holds_wherever_real(y.diff(x) - cos(y)**2, y, atan(C1 + x))
    True
    >>> holds_wherever_real(y.diff(x) - sqrt(1 - y**2), y, sin(C1 + x))
    False
    """
    return real_verdict(equation, f, g, samples) is True


def real_verdict(equation: Basic, f: AppliedUndef, g: Expr, samples: int = _SAMPLES) -> Optional[bool]:
    """:func:`holds_wherever_real` with three answers: ``True`` when ``f =
    g`` solves ``equation`` at the real sample points (three at least),
    ``False`` when it fails at one of them (or cannot be substituted, or
    numerical checks are off), ``None`` when fewer than three of the
    ``samples`` points are real: the branch was not checked.

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.functions import LambertW, sqrt
    >>> from sympy_extras.solvers.implicit_forms import real_verdict
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> real_verdict(y.diff(x) - y/(x*(1 + y)), y, LambertW(x - 1000, -1)) is None
    True
    """
    x = f.args[0]
    if not isinstance(x, Symbol) or not settings.numerical_checks:
        return False
    try:
        residual = _residual(_as_zero(equation), f, g)
    except _FAILURES:
        return False
    if residual.has(Derivative) or any(isinstance(a, AppliedUndef) for a in preorder_traversal(residual)):
        return False
    terms = list(Add.make_args(residual))
    symbols = sorted((s for s in residual.free_symbols | g.free_symbols if isinstance(s, Symbol)),
                     key=lambda s: s.name)
    rng = random.Random(str(g))
    real = 0
    for _ in range(samples):
        point: dict[Symbol, Expr] = {s: _sample(s, rng) for s in symbols}
        try:
            value = reliable_complex(g, _DIGITS, point)
            if value is None or not _real(value):
                continue
            sizes = [reliable_complex(t, _DIGITS, point) for t in terms]
        except _EVALUATION_FAILURES:
            continue
        values = [z for z in sizes if z is not None]
        if len(values) < len(sizes):
            continue
        real += 1
        # (the terms at 20 digits: their sum is the residual to 15 at least, enough for the tolerance)
        if abs(sum(values)) > 1e-12*max([1.0, abs(value)] + [abs(z) for z in values]):
            return False
        if real >= _ENOUGH:
            break
    return True if real >= _REAL_SAMPLES else None


def _not_refuted(equation: Expr, f: AppliedUndef, g: Expr) -> bool:
    """Whether :func:`~sympy_extras.solvers.ode.check_ode_solution_locally`
    does not refute ``f = g`` within a tenth of the time limit (its
    proofs of branches of Lambert's function take minutes, and the branch
    comes from a relation already checked)."""
    from .ode import check_ode_solution_locally
    limit = None if settings.timeout is None else max(_CHECK_SECONDS, settings.timeout/10)
    return check_ode_solution_locally(equation, Eq(f, g), f, limit) is not False


def _degree_in(e: Expr, u: Symbol) -> Optional[int]:
    """The total degree of the numerator of ``e`` as a polynomial in ``u``
    and the radicals of expressions in ``u`` in it (``(x - 2*s)*(x + s)**2``
    with ``s = sqrt(x**2 + u)`` has degree three), ``None`` when it is no
    such polynomial (``u**(3/2)`` is none)."""
    from .kovacic import _coefficients
    radicals = sorted({node for node in preorder_traversal(e) if isinstance(node, Pow) and node.base.has(u)
                       and node.base != u and isinstance(node.exp, Rational) and not node.exp.is_integer},
                      key=str)
    rule: dict[Basic, Basic] = {}
    T = Dummy('T')
    for radical in radicals:
        if isinstance(radical, Pow) and isinstance(radical.exp, Rational):
            # the radical r = b**(p/q) is a power of b**(1/q), a polynomial of degree p in it
            rule[radical] = T**int(radical.exp.p) if radical.exp.p > 0 else 1/T**int(-radical.exp.p)
    replaced = _replaced(e, rule) if rule else e
    numerator, _ = _normal(replaced).as_numer_denom()
    total = 0
    for v in ([u, T] if rule else [u]):
        try:
            terms = _coefficients(numerator, v)
        except ValueError:
            return None
        total += max(terms) if terms else 0
    return total


def explicit_branches(relation: Expr, equation: Basic, f: AppliedUndef) -> Optional[list[Expr]]:
    """The explicit solutions ``f = g_i`` of the first order ``equation``
    equivalent to the implicit solution ``relation = 0``, or ``None`` when
    the relation is not solved for ``f`` with branches which solve the
    equation wherever they are defined (see the module).

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.solvers.implicit_forms import explicit_branches
    >>> x, C1 = Symbol('x'), Symbol('C1')
    >>> y = Function('y')(x)
    >>> explicit_branches(y + log(y) - C1 - log(x), y.diff(x) - y/(x*(1 + y)), y)
    [LambertW(C1*x), LambertW(C1*x, -1)]
    """
    from .solvers import solve_equation
    e = _as_zero(equation)
    if relation.has(Derivative) or relation.has(Piecewise) or not relation.has(f):
        return None
    u = Dummy('y')
    value = _replaced(relation, {f: u})
    if value.has(f):
        return None
    degree = _degree_in(value, u)
    if degree is not None and degree >= 3:
        return None
    found = attempt(lambda: solve_equation(value, u, cases=False), _share(6), native=True)
    if not found:
        return None
    constants = _constants(relation, e)
    branches: list[Expr] = []
    for candidate in found:
        if candidate.has(u) or candidate.has(nan, zoo) or candidate.has(Piecewise):
            return None
        g = _replaced(candidate, {u: f})
        if g.has(f):
            return None
        tidy = g
        for C in constants:
            tidy = _absorbed(tidy, C)
        chosen: Optional[Expr] = None
        for form in ([tidy, g] if tidy != g else [g]):
            if holds_wherever_real(e, f, form) and _not_refuted(e, f, form):
                chosen = form
                break
        if chosen is None:
            return None
        if chosen not in branches:
            branches.append(chosen)
    for branch in list(branches):
        lower = _lower_branches(branch)
        if lower is None or lower in branches:
            continue
        verdict = real_verdict(e, f, lower, _LOWER_SAMPLES)
        if verdict is None:
            # a branch which may be a real family but was not checked: the principal one alone would
            # not be the general solution, the relation stays
            return None
        if verdict and _not_refuted(e, f, lower):
            branches.append(lower)
    return branches


def explicit_forms(equation: Basic, solutions: Sequence[Eq], f: AppliedUndef) -> list[Eq]:
    """``solutions`` of the first order ``equation`` with each implicit
    one replaced by its explicit branches when :func:`explicit_branches`
    finds them, in place (the solutions of an equation of another order,
    and those already explicit, as they are).

    >>> from sympy_extras.core import Eq, Function, Symbol
    >>> from sympy_extras.functions import atan, exp
    >>> from sympy_extras.solvers.implicit_forms import explicit_forms
    >>> x, C1 = Symbol('x'), Symbol('C1')
    >>> y = Function('y')(x)
    >>> explicit_forms(y.diff(x) - exp(-x)*y**2 - y - exp(x), [Eq(atan(y*exp(-x)), C1 + x)], y)
    [Eq(y(x), exp(x)*tan(C1 + x))]
    """
    e = _as_zero(equation)
    if not _order_one(e, f):
        return list(solutions)
    result: list[Eq] = []
    for solution in solutions:
        lhs, rhs = solution.lhs, solution.rhs
        explicit = lhs == f and isinstance(rhs, Expr) and not rhs.has(f)
        branches: Optional[list[Expr]] = None
        if not explicit and isinstance(lhs, Expr) and isinstance(rhs, Expr):
            relation = lhs - rhs
            branches = attempt(lambda: explicit_branches(relation, e, f), _share(3), native=True)
        if not branches:
            if solution not in result:
                result.append(solution)
            continue
        for branch in branches:
            new = Eq(f, branch)
            if new not in result:
                result.append(new)
    return result
