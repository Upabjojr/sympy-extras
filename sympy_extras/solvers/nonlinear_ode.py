"""Nonlinear ordinary differential equations of order two and higher
reduced by their form.

An equation `F(x, y, y', \\dots, y^{(n)}) = 0` of order `n \\ge 2` which is
not linear is reduced to one of lower order by the classical
substitutions of the textbooks, in this order:

* **the dependent variable missing.** When `y, y', \\dots, y^{(k-1)}` do
  not occur, `p = y^{(k)}` satisfies an equation of order `n - k`; its
  solution is integrated `k` times ([Kamke]_ 4.4, [Murphy]_ A.2).
* **exact equations and integrating factors.** `F` is the total
  derivative `D G` of an expression of order `n - 1` exactly when its
  Euler operator vanishes; `G` is built from the top down: `F` is then
  linear in `y^{(n)}`, `F = A y^{(n)} + B`, the part `P = \\int A\\,
  dy^{(n-1)}` of `G` is subtracted (`F - D P` has order `n - 1`) and the
  step repeated down to a function of `x` alone, which is integrated.
  `G = C_1` is the first integral ([Kamke]_ 4.1, [Polyanin]_ 0.2.6).
  The multipliers `1/x, 1/x^2, x, 1/y^2, 1/y'^2, \\dots` are tried
  (a first integral which is a sum of logarithms is exponentiated), and
  for `n = 2` the
  integrating factors `\\mu(x, y)` and `\\mu(y')` of Cheb-Terrab and Roche
  (:func:`~sympy_extras.solvers.second_order.integrating_factor_xy`,
  :func:`~sympy_extras.solvers.second_order.integrating_factor_p`), which
  cover Liouville's equations `y'' + g(y) y'^2 + f(x) y' = 0`.
* **the independent variable missing** (autonomous equations). `y' =
  p(y)` takes `y^{(k)}` to `(p\\, d/dy)^{k-1} p`, an equation of order
  `n - 1` for `p(y)`; then `x = \\int dy/p(y) + C` is a quadrature, made
  explicit when the native ``solve`` inverts it ([Kamke]_ 4.3).
* **the inversion** `x = 1/t, y = u/t`, when it makes the equation
  autonomous (the projective symmetry `x^2 \\partial_x + x y
  \\partial_y`: `y'' = A x^n y^m` with `n + m + 3 = 0`, [Polyanin]_
  2.3.1).
* **scale invariance.** When the equation is invariant under `x \\to
  \\lambda x, y \\to \\lambda^b y` (equidimensional equations for `b = 0`,
  the Emden--Fowler and Lane--Emden equations which have the symmetry),
  `x = e^t, y = e^{b t} u(t)` makes it autonomous; under `x \\to \\lambda x,
  y \\to y + c \\log \\lambda` (`e^y` terms, Liouville--Bratu--Gelfand),
  `y = u(t) + c t`; under `y \\to \\lambda y` alone, `w = y'/y` lowers the
  order by one and `y = C e^{\\int w\\, dx}` ([Kamke]_ 4.5-4.7,
  [Hydon]_ 4.1).

Each reduced equation is solved by
:func:`~sympy_extras.solvers.ode.solve_ode`'s chain of methods (the
classical hints, the first order solvers, these reductions again, the
point symmetries), and every solution is substituted into the equation
before it is returned. An equation with no closed form (the Painlevé
equations, Blasius' equation) is left unsolved.

The choices (``docs/conventions.md``, "Nonlinear ODEs of order two and
more"): the first reduction which gives a solution is taken, and among
the first integrals those whose equation is linear come first; the
singular solutions (`y' = 0` in `y' = p(y)`) are not returned; a
quadrature without an elementary antiderivative is left as an
``Integral`` in an implicit relation; a root of an inverted relation is
kept only when it solves the relation at a quarter at least of the real
sample points where it is real; the constants of an explicit solution
under a root of constants alone are renamed `-C`, `C^2`, `-C^2`, those
in exponentials only `\\log C`, when the solution gets shorter.

The module works on the objects of the core and imports no SymPy: the
quadratures come from the native indefinite integration
(:func:`~sympy_extras.integrals.indefinite.closed_antiderivative`), an
unevaluated :class:`~sympy_extras.integrals.integral.Integral` being left
in an implicit solution when there is none in closed form; the
inversions are those of the native ``solve``.

References
==========

.. [Kamke] E. Kamke, Differentialgleichungen: Lösungsmethoden und
   Lösungen I, Teubner 1977, Teil A, Kapitel 4 (equations of order n).
.. [Polyanin] A. D. Polyanin, V. F. Zaitsev, Handbook of Exact Solutions
   for Ordinary Differential Equations, 2nd ed., Chapman & Hall/CRC
   2003, sections 0.2, 2.3 (Emden--Fowler) and 2.9 (Liouville).
.. [Murphy] G. M. Murphy, Ordinary Differential Equations and Their
   Solutions, Van Nostrand 1960, part A, chapter 2.
.. [Hydon] P. E. Hydon, Symmetry Methods for Differential Equations,
   Cambridge University Press 2000, section 4.1.

Examples
========

>>> import sympy_extras.interop  # the routes of the native solvers which reach SymPy, if any
>>> from sympy_extras.core import Function, Symbol
>>> from sympy_extras.solvers.nonlinear_ode import dsolve_nonlinear
>>> x = Symbol('x')
>>> y = Function('y')(x)
>>> dsolve_nonlinear(y.diff(x, 2) - y.diff(x)**2 - 1, y)
[Eq(y(x), C2 - log(cos(C1 + x)))]
"""
from __future__ import annotations

import random
from fractions import Fraction
from typing import Callable, Final, Iterator, Optional, TypeVar

from sympy_extras._numeric import reliable_complex
from sympy_extras._timeout import attempt
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.exprtools import factor_terms
from sympy_extras.core.function import AppliedUndef, Derivative, Function, diff
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.core.function import DefinedFunction
from sympy_extras.functions.elementary.exponential import Log, exp, log
from sympy_extras.functions.elementary.hyperbolic import Acosh, Asinh, Atanh, cosh, sinh, tanh
from sympy_extras.functions.elementary.trigonometric import Acos, Asin, Atan, cos, sin, tan
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import cancel
from sympy_extras.settings import settings
from sympy_extras.simplify.simplify import simplify

from ._names import Aside, free_name, is_constant_name, names_in
from ._special_values import ode_order, solution_cases

__all__ = ['dsolve_nonlinear', 'total_antiderivative', 'scaling_symmetry', 'Scaling']

T = TypeVar('T')

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)

#: what the polynomial routines and the integrator raise on what they cannot take
_FAILURES = (BasePolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError,
             ArithmeticError, RecursionError)
#: the deepest nesting of reductions (each lowers the order, or makes the
#: equation autonomous)
_MAX_DEPTH: Final[int] = 4
#: the random points at which the weights of a scaling are guessed
_SCALING_POINTS: Final[int] = 3
#: the random points at which a root of a relation is tested
_ROOT_SAMPLES: Final[int] = 24
#: the value of the antiderivative in the inversion of a quadrature
_INVERTED: Final[Dummy] = Dummy('s')
#: the seconds spent on the inversion of a relation by solve, with no time limit
_INVERSION_TIME: Final[float] = 30.0


def _expr(e: Basic) -> Expr:
    if not isinstance(e, Expr):
        raise TypeError("expected an expression, got %s" % (e,))
    return e


def _as_zero(equation: Basic) -> Expr:
    if isinstance(equation, Eq):
        return _expr(equation.lhs) - _expr(equation.rhs)
    return _expr(equation)


def _replaced(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    """``e`` with the keys of ``rule`` replaced, the rebuilt nodes evaluated."""
    return _expr(e._xreplace_evaluated(rule))


def _normal(e: Expr) -> Expr:
    """``e`` in lowest terms (``e`` itself when ``cancel`` cannot take it)."""
    try:
        return cancel(e)
    except _FAILURES:
        return e


def _within(f: Callable[[], T], timeout: Optional[float]) -> Optional[T]:
    return attempt(f, timeout, native=True)


class _Jets:
    """The jet coordinates `y_0 = y, y_1 = y', \\dots` of one unknown
    ``f(x)``, dummies made as they are needed."""

    def __init__(self, f: AppliedUndef, x: Symbol) -> None:
        self.f: Final[AppliedUndef] = f
        self.x: Final[Symbol] = x
        self._y: Final[list[Dummy]] = []

    def __getitem__(self, k: int) -> Dummy:
        while len(self._y) <= k:
            self._y.append(Dummy('y%d' % len(self._y)))
        return self._y[k]

    def forward(self, e: Expr) -> Optional[Expr]:
        """``e`` with ``f`` and its derivatives replaced by the jets
        (``None`` when ``f`` occurs otherwise, under an integral or with
        another argument)."""
        rule: dict[Basic, Basic] = {}
        for d in e.atoms(Derivative):
            if not isinstance(d, Derivative):
                continue
            if d.expr != self.f:
                rule[d] = d.doit()
        if rule:
            e = _replaced(e, rule)
            rule = {}
        for d in e.atoms(Derivative):
            if not isinstance(d, Derivative):
                continue
            if d.expr != self.f or any(v != self.x for v, _ in d.variable_count):
                return None
            rule[d] = self[sum(int(n) for _, n in d.variable_count)]
        rule[self.f] = self[0]
        replaced = _replaced(e, rule)
        if replaced.has(self.f):
            return None
        return replaced

    def back(self, e: Expr) -> Expr:
        """The jets of ``e`` replaced by ``f`` and its derivatives."""
        rule: dict[Basic, Basic] = {}
        for k, s in enumerate(self._y):
            rule[s] = diff(self.f, self.x, k) if k else self.f
        return _replaced(e, rule)

    def order(self, e: Expr) -> int:
        """The highest order of a jet in ``e`` (-1 for none)."""
        symbols = e.free_symbols
        return max((k for k, s in enumerate(self._y) if s in symbols), default=-1)

    def lowest(self, e: Expr) -> int:
        """The lowest order of a jet in ``e`` (-1 for none)."""
        symbols = e.free_symbols
        return min((k for k, s in enumerate(self._y) if s in symbols), default=-1)

    def total(self, e: Expr) -> Expr:
        """The total derivative `D_x e`."""
        result = diff(e, self.x)
        top = self.order(e)
        for k in range(top + 1):
            partial = diff(e, self[k])
            if partial != 0:
                result = result + self[k + 1]*partial
        return result


# ---------------------------------------------------------------------------
# the steps handed to the other solvers

def _antiderivative(e: Expr, v: Symbol, timeout: Optional[float], closed: bool = False) -> Optional[Expr]:
    """An antiderivative of ``e`` in ``v`` (the generic one, without the
    cases of the parameters; with ``closed`` none with a ``Piecewise``),
    ``None`` when none is found in time."""
    from sympy_extras.integrals.indefinite import closed_antiderivative
    if e == 0:
        return _ZERO
    found = _within(lambda: closed_antiderivative(e, v, cases=False, closed=closed), timeout)
    return found


def _quadrature(e: Expr, v: Symbol, timeout: Optional[float]) -> Expr:
    """An antiderivative, or the unevaluated ``Integral``."""
    found = _antiderivative(e, v, timeout)
    if found is not None:
        return found
    from sympy_extras.integrals.integral import Integral
    return Integral(e, v)


def _solved(relation: Expr, target: Symbol, timeout: Optional[float]) -> list[Expr]:
    """The solutions of ``relation = 0`` for ``target`` by the native
    ``solve``. When the relation is not solved as it is, it is divided by
    the common factor of its terms in ``target`` (``c*(log(t - a) -
    log(t + a)) = x`` with a symbolic ``c``), an inverse function of its
    only term in ``target`` is taken off (``log(g(t)) = k`` is ``g(t) =
    exp(k)``) and its parts free of ``target`` are replaced by symbols
    (:func:`_abstracted`). The roots which squaring introduces are left
    out (:func:`_holds_somewhere`)."""
    from .solvers import solve_equation
    forms = [relation]
    current = _divided(relation, target)
    if current != relation:
        forms.append(current)
    for _ in range(3):
        peeled = _peeled(current, target)
        if peeled is None:
            break
        current = _divided(peeled, target)
        forms.append(current)
    exponentiated = _exponentiated(current, target)
    if exponentiated is not None:
        forms.append(exponentiated)
    rule: dict[Basic, Basic] = {}
    abstracted = _abstracted(current, target, rule)
    if rule:
        forms.append(abstracted)
    back: dict[Basic, Basic] = {v: k for k, v in rule.items()}

    def first_solved() -> list[Expr]:
        for form in forms:
            found = _within(lambda: solve_equation(form, target, cases=False), limit)
            if found:
                return [_replaced(v, back) for v in found if not v.has(target)]
        return []
    # the forms share a quarter of the time limit (_INVERSION_TIME seconds
    # without one): the relation is kept when no form is inverted, and
    # y'' = 1/sqrt(y) spent 215 seconds on the cubic in sqrt(y) of x =
    # Q(y) with the whole limit for each form; the inversion of y'' =
    # exp(y) takes 9 seconds (on a loaded machine)
    limit = _INVERSION_TIME if timeout is None or timeout <= 0 else timeout/4
    values = _within(first_solved, limit) or []
    return [v for v in values if _holds_somewhere(relation, target, v)]


def _divided(relation: Expr, target: Symbol) -> Expr:
    """The relation divided by the common factor of its terms in
    ``target``."""
    terms = Add.make_args(relation)
    dependent = [t for t in terms if t.has(target)]
    if not dependent:
        return relation
    common = factor_terms(add(*dependent))
    factors = [g for g in Mul.make_args(common) if not g.has(target)]
    c = mul(*factors)
    if c == 1 or c == 0:
        return relation
    return add(*[t/c for t in terms])


#: the inverse functions taken off a relation ``F(g(t)) = k``, with their inverses
_INVERSES: Final[tuple[tuple[type[DefinedFunction], Callable[[Expr], Expr]], ...]] = (
    (Log, exp), (Asin, sin), (Acos, cos), (Atan, tan), (Asinh, sinh), (Acosh, cosh), (Atanh, tanh))


def _peeled(relation: Expr, target: Symbol) -> Optional[Expr]:
    """``g(t) - F^{-1}(k)`` for a relation ``c*F(g(t)) - k`` with an
    inverse function ``F`` of :data:`_INVERSES`, ``None`` for another one."""
    terms = Add.make_args(relation)
    dependent = [t for t in terms if t.has(target)]
    if len(dependent) != 1:
        return None
    [term] = dependent
    rest = -(relation - term)
    inner = [g for g in Mul.make_args(term) if g.has(target)]
    if len(inner) != 1:
        return None
    [h] = inner
    c = _normal(term/h)
    for cls, inverse in _INVERSES:
        if isinstance(h, cls):
            return _expr(h.args[0]) - inverse(rest/c)
    return None


def _exponentiated(relation: Expr, target: Symbol) -> Optional[Expr]:
    """``exp`` of the part of the relation in ``target`` less ``exp`` of
    the rest, when that part is a sum of rational multiples of logarithms
    and of other terms (``t - log(a + exp(t)) = k`` is ``exp(t)/(a +
    exp(t)) = exp(k)``), ``None`` when it has no logarithm."""
    terms = Add.make_args(relation)
    dependent = [t for t in terms if t.has(target)]
    rest = add(*[t for t in terms if not t.has(target)])
    factors: list[Expr] = []
    logarithms = False
    for term in dependent:
        c, h = term.as_coeff_Mul()
        if isinstance(h, Log) and isinstance(c, Rational):
            factors.append(_expr(h.args[0])**c)
            logarithms = True
        else:
            factors.append(exp(term))
    if not logarithms or len(dependent) < 2:
        return None
    return mul(*factors) - exp(-rest)


def _holds_somewhere(relation: Expr, target: Symbol, value: Expr) -> bool:
    """Whether ``value`` solves ``relation = 0`` at a quarter at least of
    the sample points at which the value and the relation are real (or no
    such point is found): the test which leaves out a root introduced by
    squaring, ``-X/sqrt(1 - X**2)`` for ``t/sqrt(1 + t**2) = X``, which
    solves the relation off the real line and at ``X = 0`` only. The roots
    of a relation which holds on a part of the real line (``t = X**2`` for
    ``sqrt(t) = X``) are kept. Every root is kept when the numerical
    checks are off."""
    if not settings.numerical_checks:
        return True
    residual = _replaced(relation, {target: value})
    terms = Add.make_args(residual)
    symbols = sorted((s for s in residual.free_symbols if isinstance(s, Symbol)), key=lambda s: s.name)
    rng = random.Random(str(residual))
    real = holds = 0
    for _ in range(_ROOT_SAMPLES):
        point: dict[Symbol, Expr] = {s: Rational(rng.randint(-24, 24), rng.randint(7, 17)) for s in symbols}
        try:
            v = reliable_complex(value, 20, point)
            r = reliable_complex(residual, 20, point)
            sizes = [reliable_complex(t, 20, point) for t in terms]
        except _FAILURES:
            continue
        if v is None or r is None or any(z is None for z in sizes):
            continue
        if abs(v.imag) > 1e-10*(1 + abs(v)):
            continue
        scale = 1 + max(abs(z) for z in sizes if z is not None)
        if abs(r.imag) > 1e-10*scale:
            continue
        real += 1
        if abs(r) < 1e-10*scale:
            holds += 1
    return 4*holds >= real


def _abstracted(e: Expr, target: Symbol, rule: dict[Basic, Basic]) -> Expr:
    """``e`` with its largest subexpressions free of ``target`` (the
    terms of a sum and the factors of a product taken together) replaced
    by dummies, recorded in ``rule``: the native ``solve`` inverts
    ``c*log(t + a) - c*log(t + b) = k`` with symbols ``a, b, c, k`` where it
    does not with the expressions they stand for."""
    if not e.has(target):
        if e.is_number:
            return e
        if e not in rule:
            rule[e] = Dummy('k')
        return _expr(rule[e])
    if isinstance(e, (Add, Mul)):
        combine = add if isinstance(e, Add) else mul
        free = [a for a in e.args if isinstance(a, Expr) and not a.has(target)]
        parts = [_abstracted(a, target, rule) for a in e.args if isinstance(a, Expr) and a.has(target)]
        if free:
            parts.append(_abstracted(combine(*free), target, rule))
        return combine(*parts)
    if not e.args:
        return e
    replaced: dict[Basic, Basic] = {}
    for a in e.args:
        if isinstance(a, Expr):
            replaced[a] = _abstracted(a, target, rule)
    return _replaced(e, replaced)


def _values(solution: Eq, g: AppliedUndef, timeout: Optional[float]) -> list[Expr]:
    """The explicit values of ``g`` from a solution, explicit or implicit
    (solved by the native ``solve``); none when it cannot be inverted."""
    lhs, rhs = _expr(solution.lhs), _expr(solution.rhs)
    if lhs == g and not rhs.has(g):
        return [rhs]
    if rhs == g and not lhs.has(g):
        return [lhs]
    relation = lhs - rhs
    if relation.atoms(Derivative):
        return []
    t = Dummy('t')
    moved = _replaced(relation, {g: t})
    if moved.has(g):
        return []
    return [_replaced(v, {t: g}) for v in _solved(moved, t, timeout)]


def _tidy(e: Expr, timeout: Optional[float]) -> Expr:
    """``e`` with each constant ``C`` of the solution which occurs under a
    root (``sqrt(-1/C1)``) replaced by ``-C``, ``C**2`` or ``-C**2``, and
    each which occurs in exponentials only (``exp(C1)``) by ``log(C)``,
    when the simplified result is shorter: the constants are arbitrary,
    ``-C1/tan(C1*(C2 + x))`` is the same family as the exponentials in
    ``sqrt(-1/C1)`` which the inversion of a logarithm gives, and
    ``C1**2*exp(x/C1)/4 + exp(-x/C1)`` the same as
    ``(exp(2*(C1*exp(C1) + x)*exp(-C1)) + 4)*exp(-x*exp(-C1))/4``."""
    for C in sorted((s for s in e.free_symbols if isinstance(s, Symbol) and is_constant_name(s.name)),
                    key=lambda s: s.name):
        P = Symbol(C.name, positive=True)
        renames: list[Expr] = []
        if _under_root(e, C):
            renames += [P, -P, P**2, -P**2]
        if _in_exponentials(e, C):
            renames.append(log(P))
        best, size = e, _size(e)
        for g in renames:
            candidate = _within(lambda: simplify(_replaced(e, {C: g})), _fraction_of(timeout))
            if candidate is None:
                continue
            candidate = _replaced(candidate, {P: C})
            if _size(candidate) < size:
                best, size = candidate, _size(candidate)
        e = best
    return e


def _in_exponentials(e: Expr, C: Symbol) -> bool:
    """Whether ``C`` occurs in ``e`` in the arguments of exponentials only."""
    from sympy_extras.functions.elementary.exponential import Exp
    powers: dict[Basic, Basic] = {node: _ONE for node in e.atoms(Exp) if node.has(C)}
    return bool(powers) and not _replaced(e, powers).has(C)


def _under_root(e: Expr, C: Symbol) -> bool:
    """Whether ``C`` occurs in the base of a power with a fractional
    exponent, a base of constants alone (``sqrt(-1/C1)``, not
    ``sqrt(C1 + x)``)."""
    from sympy_extras.core.basic import preorder_traversal
    from sympy_extras.core.power import Pow
    for node in preorder_traversal(e):
        if isinstance(node, Pow) and node.base.has(C) and isinstance(node.exp, Rational) and node.exp.q != 1 \
                and all(isinstance(s, Symbol) and is_constant_name(s.name) for s in node.base.free_symbols):
            return True
    return False


def _size(e: Expr) -> int:
    from sympy_extras.core.function import count_ops
    ops = count_ops(e)
    return ops.p if isinstance(ops, Integer) else 10**6


def _explicit_in(solution: Eq, g: AppliedUndef) -> bool:
    """Whether the solution is ``Eq(g, value)`` with ``g`` not in the value."""
    return solution.lhs == g and not solution.rhs.has(g)


def _constants(taken: set[str], n: int) -> list[Symbol]:
    """``n`` constants ``C1, C2, ...`` whose names are not taken."""
    found: list[Symbol] = []
    k = 1
    while len(found) < n:
        name = 'C%d' % k
        if name not in taken:
            found.append(Symbol(name))
        k += 1
    return found


def _inner(equation: Expr, g: AppliedUndef, check: bool, timeout: Optional[float], depth: int) -> list[Eq]:
    """The solutions of a reduced equation by the chain of
    :func:`~sympy_extras.solvers.ode.solve_ode` (no cases of the
    parameters: the constants of the reduction are among them)."""
    from .ode import _solve_ode
    found = _within(lambda: _solve_ode(equation, g, 2, check, timeout, depth + 1),
                    timeout)
    return found or []


def _verified(ode: Expr, candidate: Eq, f: AppliedUndef, check: bool, timeout: Optional[float],
              fallback: Optional[Expr] = None) -> bool:
    """Whether ``candidate`` is proved to solve ``ode`` or, failing that,
    the equation ``fallback``."""
    if not check:
        return True
    from .ode import check_ode_solution_locally
    if check_ode_solution_locally(ode, candidate, f, timeout) is True:
        return True
    return fallback is not None and check_ode_solution_locally(fallback, candidate, f, timeout) is True


def _add(found: list[Eq], candidate: Eq) -> None:
    if candidate not in found:
        found.append(candidate)


# ---------------------------------------------------------------------------
# exact equations

def total_antiderivative(expression: Basic, f: AppliedUndef, timeout: Optional[float] = None) -> Optional[Expr]:
    """An expression `G` of order `n - 1` in ``f`` whose total derivative
    is the expression of order `n` given, `D_x G = F`, or ``None`` when
    `F` is not exact (or an integration in the construction fails).

    `F` is exact only if it is linear in its highest derivative, `F = A
    y^{(n)} + B`; `P = \\int A\\, dy^{(n-1)}` is the part of `G` with
    `y^{(n-1)}`, and `F - D_x P` is exact of order `n - 1`. The last
    remainder must be a function of `x` alone.

    Examples
    ========

    >>> import sympy_extras.interop  # the routes of the native integration which reach SymPy, if any
    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.solvers.nonlinear_ode import total_antiderivative
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> total_antiderivative(y*y.diff(x, 2) + y.diff(x)**2 - 1, y)
    -x + y(x)*Derivative(y(x), x)
    >>> print(total_antiderivative(y*y.diff(x, 2) - y.diff(x)**2, y))
    None
    """
    x = f.args[0]
    if not isinstance(x, Symbol):
        raise ValueError("the unknown must be a function of a symbol, not %s" % (f,))
    jets = _Jets(f, x)
    F = jets.forward(_as_zero(expression))
    if F is None:
        return None
    G = _potential(F, jets, timeout)
    return None if G is None else jets.back(G)


def _potential(F: Expr, jets: _Jets, timeout: Optional[float]) -> Optional[Expr]:
    """`G` in the jets with `D_x G = F`, or ``None``."""
    R = _normal(F)
    G = _ZERO
    for m in range(jets.order(R), 0, -1):
        if jets.order(R) < m:
            continue
        A = _normal(diff(R, jets[m]))
        if jets[m] in A.free_symbols:
            return None
        P = _antiderivative(A, jets[m - 1], timeout)
        if P is None:
            return None
        G = G + P
        R = _normal(R - jets.total(P))
        if jets[m] in R.free_symbols:
            simplified = _within(lambda: simplify(R), timeout)
            if simplified is None or jets[m] in simplified.free_symbols:
                return None
            R = simplified
    if jets.order(R) >= 0:
        simplified = _within(lambda: simplify(R), timeout)
        if simplified is None or jets.order(simplified) >= 0:
            return None
        R = simplified
    Q = _antiderivative(R, jets.x, timeout)
    if Q is None:
        return None
    return G + Q


def _multipliers(F: Expr, jets: _Jets) -> list[Expr]:
    """The integrating factors tried for an equation of order `n`: `1`,
    `1/x`, `1/x^2`, `x`, then `1/y_k^2`, `1/y_k` for `k = n - 1, 0, 1` (the
    exact forms of `(x y')' + (y^2/2)'`, `(y''/y')'`, `(y'/y)'`,
    `(y''/y)'`, ...)."""
    n = jets.order(F)
    found: list[Expr] = [_ONE]
    if jets.x in F.free_symbols:
        found += [1/jets.x, jets.x**-2, jets.x]
    for k in (n - 1, 0, 1):
        if k < n and jets[k] in F.free_symbols:
            for e in (-2, -1):
                m = jets[k]**e
                if m not in found:
                    found.append(m)
    return found


def _first_integrals(F: Expr, jets: _Jets, timeout: Optional[float]) -> Iterator[Expr]:
    """First integrals `G` (in the jets, of order `n - 1`) with `D_x G =
    \\mu F` for the multipliers tried; for the second order, those of the
    integrating factors `\\mu(x, y)` and `\\mu(y')` when none of the
    multipliers gives one."""
    n = jets.order(F)
    simple = False
    for mu in _multipliers(F, jets):
        G = _potential(_normal(mu*F), jets, timeout)
        if G is not None and jets.order(G) == n - 1:
            simple = True
            yield G
    if n != 2 or simple:
        return
    from .second_order import integrating_factor_p, integrating_factor_xy
    A = diff(F, jets[2])
    if A == 0 or jets[2] in A.free_symbols:
        return
    Phi = _normal(-(F - A*jets[2])/A)
    if jets[2] in Phi.free_symbols:
        return
    x, y0, y1 = jets.x, jets[0], jets[1]
    for method in (integrating_factor_xy, integrating_factor_p):
        found = _within(lambda: method(Phi, x, y0, y1), timeout)
        if found is not None and jets.order(found.integral) == 1:
            yield found.integral


# ---------------------------------------------------------------------------
# the reductions

def _missing_dependent(ode: Expr, F: Expr, jets: _Jets, check: bool, timeout: Optional[float],
                       depth: int) -> list[Eq]:
    """`p = y^{(k)}` when `y, \\dots, y^{(k-1)}` are missing: the reduced
    equation solved, its solution integrated `k` times."""
    k = jets.lowest(F)
    n = jets.order(F)
    if k < 1 or n - k < 1:
        return []
    x, f = jets.x, jets.f
    taken = names_in([ode, f])
    p = Function(free_name('p', taken))(x)
    rule: dict[Basic, Basic] = {jets[i]: (diff(p, x, i - k) if i > k else p) for i in range(k, n + 1)}
    reduced = _replaced(F, rule)
    found: list[Eq] = []
    for solution in _inner(reduced, p, check, timeout, depth):
        for P in _values(solution, p, timeout):
            names = taken | names_in([P])
            constants = _constants(names, k)
            Y = P
            for _ in range(k):
                Y = _quadrature(Y, x, timeout)
            Y = Y + add(*[c*x**j for j, c in enumerate(reversed(constants))])
            candidate = Eq(f, Y)
            # (y^(k) = P: what the quadratures must give)
            if _verified(diff(f, x, k) - P, candidate, f, check, timeout, ode):
                _add(found, candidate)
    return found


def _without_logarithms(G: Expr) -> Expr:
    """``exp(G)`` as a product of powers when ``G`` is a sum of rational
    multiples of logarithms (``log(x) + log(sin(y)) + log(y')`` is ``x
    sin(y) y'``: ``G = C`` and ``exp(G) = C`` are the same first integral,
    the second the separable equation the first order solvers know),
    ``G`` otherwise."""
    factors: list[Expr] = []
    for term in Add.make_args(G):
        c, h = term.as_coeff_Mul()
        if not isinstance(h, Log) or not isinstance(c, Rational):
            return G
        factors.append(_expr(h.args[0])**c)
    return mul(*factors) if len(factors) > 1 else G


def _exact(ode: Expr, F: Expr, jets: _Jets, check: bool, timeout: Optional[float], depth: int) -> list[Eq]:
    """A first integral `G = C` of the equation (an integrating factor
    applied) solved as an equation of order `n - 1`."""
    from .dsolve import linear_coefficients
    f = jets.f
    taken = names_in([ode, f])
    reductions: list[Expr] = []
    for G in _first_integrals(F, jets, timeout):
        [C] = _constants(taken | names_in([G]), 1)
        reduced = jets.back(_without_logarithms(G)) - C
        if reduced not in reductions:
            reductions.append(reduced)
    # the linear first integrals first (y''/y = C1 rather than y y'' - y'^2 = C1
    # for y y''' = y' y''), then the shorter ones
    reductions.sort(key=lambda r: (linear_coefficients(r, f) is None, _size(r)))
    for reduced in reductions:
        found: list[Eq] = []
        for solution in _inner(reduced, f, check, timeout, depth):
            # the solutions of G = C solve the equation, D G being mu F: the
            # inner chain checked them (an explicit form found here is
            # checked on G = C)
            if _explicit_in(solution, f):
                _add(found, solution)
                continue
            explicit = [Eq(f, v) for v in _values(solution, f, timeout)]
            explicit = [e for e in explicit if _verified(reduced, e, f, check, timeout)]
            for candidate in explicit or [solution]:
                _add(found, candidate)
        if found:
            return found
    return []


def _autonomous(ode: Expr, F: Expr, jets: _Jets, check: bool, timeout: Optional[float], depth: int) -> list[Eq]:
    """`y' = p(y)` for an equation without `x`: the equation of order
    `n - 1` for `p` solved, then the quadrature `x = \\int dy/p + C`."""
    x, f = jets.x, jets.f
    if x in F.free_symbols:
        return []
    n = jets.order(F)
    taken = names_in([ode, f])
    u = Symbol(free_name('u', taken))
    p = Function(free_name('p', taken | {u.name}))(u)
    W: list[Expr] = [u, p]
    for _ in range(2, n + 1):
        W.append(p*diff(W[-1], u))
    rule: dict[Basic, Basic] = {jets[i]: W[i] for i in range(n + 1)}
    reduced = _replaced(F, rule)
    found: list[Eq] = []
    inversions: dict[Expr, list[Expr]] = {}
    for solution in _inner(reduced, p, check, timeout, depth):
        for P in _values(solution, p, timeout):
            if P == 0 or not P.has(u) and not any(is_constant_name(s.name) for s in P.free_symbols
                                                   if isinstance(s, Symbol)):
                continue
            [C] = _constants(taken | names_in([P]), 1)
            first = diff(f, x) - _replaced(P, {u: f})
            explicit, implicit = _quadrature_solutions(_normal(1/P), u, x + C, f, timeout, inversions)
            # the solutions of y' = P(y) solve the equation (the implicit
            # relation when no explicit form is proved); checked on the
            # equation first, in which no root of a square is left to
            # choose a branch: y' = sqrt(2 exp(y) + 2 C**2) took 27 seconds
            # to be found not proved for y = log(2 C**2/(1 - cos(sqrt(2) C
            # (x + C2)))), y'' = exp(y) is proved at once
            verified = [c for c in explicit if _verified(ode, c, f, check, timeout, first)]
            for candidate in verified or ([implicit] if _verified(ode, implicit, f, check, timeout, first) else []):
                _add(found, candidate)
    return found


def _quadrature_solutions(integrand: Expr, u: Symbol, value: Expr, f: AppliedUndef, timeout: Optional[float],
                          inversions: Optional[dict[Expr, list[Expr]]] = None) -> tuple[list[Eq], Eq]:
    """The solutions of `\\int integrand\\, du = value` at `u = f`: the
    explicit ones when the antiderivative is found and inverted, and the
    implicit relation (with the unevaluated ``Integral`` when there is no
    antiderivative). The inversions of `Q(u) = s` are kept in
    ``inversions`` (by `Q`, the values in `s`): the branch `-Q` of `y' =
    -P(y)` is inverted once with `Q` (`y'' = 1/\\sqrt y` spent the time
    limit on each of two cubics)."""
    Q = _antiderivative(integrand, u, timeout, closed=True)
    if Q is None:
        from sympy_extras.integrals.integral import Integral
        return [], Eq(_expr(Integral(integrand, u).subs(u, f)), value)
    implicit = Eq(_replaced(Q, {u: f}), value)
    inversions = {} if inversions is None else inversions
    s = _INVERTED
    key, negated = _normal(Q), _normal(-Q)
    if key in inversions:
        roots = [_replaced(r, {s: value}) for r in inversions[key]]
    elif negated in inversions:
        roots = [_replaced(r, {s: -value}) for r in inversions[negated]]
    else:
        inversions[key] = _solved(Q - s, u, timeout)
        roots = [_replaced(r, {s: value}) for r in inversions[key]]
    return [Eq(f, v) for v in roots], implicit


class Scaling:
    """A scaling symmetry of an ordinary differential equation.

    ``kind`` is ``'power'`` for `x \\to \\lambda x, y \\to \\lambda^w y`,
    ``'log'`` for `x \\to \\lambda x, y \\to y + w \\log \\lambda` and
    ``'dependent'`` for `y \\to \\lambda y` (``weight`` 1).
    """

    def __init__(self, kind: str, weight: Rational) -> None:
        self.kind: Final[str] = kind
        self.weight: Final[Rational] = weight

    def __repr__(self) -> str:
        return "Scaling(%r, %s)" % (self.kind, self.weight)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Scaling) and (self.kind, self.weight) == (other.kind, other.weight)

    def __hash__(self) -> int:
        return hash((self.kind, self.weight))


def scaling_symmetry(ode: Basic, f: AppliedUndef) -> Optional[Scaling]:
    """A scaling symmetry of the equation: `x \\to \\lambda x, y \\to
    \\lambda^w y` (``Scaling('power', w)``), `x \\to \\lambda x, y \\to y +
    w \\log\\lambda` (``Scaling('log', w)``) or `y \\to \\lambda y`
    (``Scaling('dependent', 1)``) under which the equation is multiplied
    by a power of `\\lambda`; ``None`` when there is none (the weight is
    guessed at random points and proved symbolically).

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.solvers.nonlinear_ode import scaling_symmetry
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> scaling_symmetry(y.diff(x, 2) + 2*y.diff(x)/x + y**5, y)
    Scaling('power', -1/2)
    >>> scaling_symmetry(y.diff(x, 2) + y.diff(x)/x + exp(y), y)
    Scaling('log', -2)
    >>> scaling_symmetry(y*y.diff(x, 2) - y.diff(x)**2 - x*y**2, y)
    Scaling('dependent', 1)
    """
    x = f.args[0]
    if not isinstance(x, Symbol):
        raise ValueError("the unknown must be a function of a symbol, not %s" % (f,))
    jets = _Jets(f, x)
    F = jets.forward(_as_zero(ode))
    if F is None:
        return None
    return _scaling(F, jets)


def _scaling(F: Expr, jets: _Jets) -> Optional[Scaling]:
    n = jets.order(F)
    if n < 1:
        return None
    x = jets.x
    ys = [jets[k] for k in range(n + 1)]
    partials = [diff(F, s) for s in ys]
    Q = add(*[s*d for s, d in zip(ys, partials)])
    P = x*diff(F, x) - add(*[k*ys[k]*partials[k] for k in range(n + 1)])
    # X F = m F for X = x d/dx + w y d/dy (prolonged), X = x d/dx + w d/dy, X = y d/dy
    for kind, base, direction in (('power', P, Q), ('log', P, partials[0]), ('dependent', _ZERO, Q)):
        if kind != 'dependent' and x not in F.free_symbols:
            continue
        weight = _weight(F, base, direction, x, ys, kind == 'dependent')
        if weight is not None:
            return Scaling(kind, weight)
    return None


def _weight(F: Expr, P: Expr, Q: Expr, x: Symbol, ys: list[Dummy], fixed: bool) -> Optional[Rational]:
    """The rational `w` (1 when ``fixed``) with `P + w Q = m F` for a
    rational `m`: guessed at random points, proved by ``cancel``."""
    rng = random.Random(str(F))
    rows: list[tuple[complex, complex, complex]] = []
    variables = [x] + list(ys)
    for _ in range(_SCALING_POINTS*3):
        point: dict[Symbol, Expr] = {v: Rational(rng.randint(5, 29), rng.randint(3, 11)) for v in variables}
        try:
            values = [reliable_complex(e, 20, point) for e in (P, Q, F)]
        except _FAILURES:
            continue
        a, b, c = values
        if a is None or b is None or c is None or abs(c) < 1e-8:
            continue
        rows.append((a, b, c))
        if len(rows) == _SCALING_POINTS:
            break
    if len(rows) < 2:
        return None
    candidates: list[tuple[Fraction, Fraction]] = []
    if fixed:
        a, b, c = rows[0]
        candidates.append((Fraction(1), _fraction((a + b)/c)))
    else:
        (a1, b1, c1), (a2, b2, c2) = rows[0], rows[1]
        # a + w b = m c at both points
        det = -b1*c2 + b2*c1
        if abs(det) < 1e-12:
            return None
        guess = (a1*c2 - a2*c1)/det
        candidates.append((_fraction(guess), _fraction((a1 + guess*b1)/c1)))
    for w, m in candidates:
        W, M = Rational(w.numerator, w.denominator), Rational(m.numerator, m.denominator)
        if _normal(P + W*Q - M*F) == 0:
            return W
    return None


def _fraction(z: complex) -> Fraction:
    return Fraction(z.real).limit_denominator(60)


def _scaled(ode: Expr, F: Expr, jets: _Jets, check: bool, timeout: Optional[float], depth: int) -> list[Eq]:
    """The reduction by a scaling symmetry: to an autonomous equation in
    `t = \\log x` (``'power'``, ``'log'``), or of the order by `w = y'/y`
    (``'dependent'``)."""
    scaling = _scaling(F, jets)
    if scaling is None:
        return []
    x, f = jets.x, jets.f
    n = jets.order(F)
    taken = names_in([ode, f])
    found: list[Eq] = []
    if scaling.kind == 'dependent':
        w = Function(free_name('w', taken))(x)
        Z: list[Expr] = [_ONE]
        for _ in range(n):
            Z.append(diff(Z[-1], x) + w*Z[-1])
        reduced = _replaced(F, {jets[k]: Z[k] for k in range(n + 1)})
        for solution in _inner(reduced, w, check, timeout, depth):
            for V in _values(solution, w, timeout):
                [C] = _constants(taken | names_in([V]), 1)
                candidate = Eq(f, C*exp(_quadrature(V, x, timeout)))
                # (y'/y = w)
                if _verified(diff(f, x) - V*f, candidate, f, check, timeout, ode):
                    _add(found, candidate)
        return found
    t = Symbol(free_name('t', taken))
    u = Function(free_name('u', taken | {t.name}))(t)
    b = scaling.weight
    # y_k = x**(b - k) W_k(u) ('power'), x**(-k) W_k ('log'), with x = exp(t)
    W: list[Expr] = [u if scaling.kind == 'power' else u + b*t]
    for k in range(n):
        shift = (b - k) if scaling.kind == 'power' else Integer(-k)
        W.append(diff(W[-1], t) + shift*W[-1])
    rule: dict[Basic, Basic] = {jets[k]: W[k] for k in range(1, n + 1)}
    rule[jets[0]] = u
    rule[x] = _ONE
    reduced = _replaced(F, rule)
    # (the scaling made the equation autonomous: t occurs in u(t) only)
    unknowns: dict[Basic, Basic] = {d: Dummy('d') for d in reduced.atoms(Derivative)}
    unknowns[u] = Dummy('u')
    if t in _replaced(reduced, unknowns).free_symbols:
        return []
    back_u = f*x**(-b) if scaling.kind == 'power' else f - b*log(x)
    for solution in _inner(reduced, u, check, timeout, depth):
        # the inner chain checked the solutions in t, the change of variables
        # is exact: an explicit u = V(t) is y = x**b V(log x) (or V(log x) +
        # b log x) unchecked again (the check of y = acos(-C1*(C2 + log(x)))
        # on y'' + cot(y) y'^2 + y'/x = 0 does not conclude, cot(acos(z))
        # being left unevaluated by the core); an inverted relation is
        # checked (a root of a square may be spurious)
        if _explicit_in(solution, u):
            V = _replaced(_expr(solution.rhs), {t: log(x)})
            _add(found, Eq(f, x**b*V if scaling.kind == 'power' else V + b*log(x)))
            continue
        relation = _in_x(_expr(solution.lhs) - _expr(solution.rhs), u, t, back_u, x)
        if relation is None:
            continue
        explicit: list[Expr] = []
        if not relation.atoms(Derivative):
            s = Dummy('s')
            explicit = _solved(_replaced(relation, {f: s}), s, timeout)
        verified = [Eq(f, v) for v in explicit if _verified(ode, Eq(f, v), f, check, timeout)]
        for candidate in verified or [Eq(relation, _ZERO)]:
            _add(found, candidate)
    return found


def _in_x(e: Expr, u: AppliedUndef, t: Symbol, U: Expr, x: Symbol, T: Optional[Expr] = None) -> Optional[Expr]:
    """``e``, an expression in ``t`` and ``u(t)``, at ``t = T(x)`` (``log(x)``
    by default), ``u = U(x)``: the derivatives in ``t`` are ``1/T'(x)
    d/dx``, an integral in ``t`` one in ``x`` (``dt = T'(x) dx``); ``None``
    for an integral of another kind."""
    from sympy_extras.integrals.integral import Integral
    T = log(x) if T is None else T
    dT = diff(T, x)
    rule: dict[Basic, Basic] = {}
    for node in e.atoms(Integral):
        if not isinstance(node, Integral):
            continue
        if node.bounds is not None or node.variable != t:
            if node.has(t) or node.has(u):
                return None
            continue
        inner = _in_x(node.function, u, t, U, x, T)
        if inner is None:
            return None
        rule[node] = Integral(_normal(inner*dT), x)
    for d in e.atoms(Derivative):
        if isinstance(d, Derivative) and d.expr == u:
            V = U
            for _ in range(sum(int(n) for _, n in d.variable_count)):
                V = _normal(diff(V, x)/dT)
            rule[d] = V
    rule[u] = U
    rule[t] = T
    return _replaced(e, rule)


def _inverted(ode: Expr, F: Expr, jets: _Jets, check: bool, timeout: Optional[float], depth: int) -> list[Eq]:
    """The inversion `x = 1/t, y = u/t` (the projective symmetry `x^2
    \\partial_x + x y \\partial_y`) when it makes the equation autonomous:
    `y'' = A x^n y^m` with `n + m + 3 = 0` becomes `u'' = A u^m`
    ([Polyanin]_ 2.3.1-2), `y'' = y^2/x^5` becomes `u'' = u^2`. The
    derivatives are `y^{(k)} = (-t^2 d/dt)^k (u/t)`."""
    x, f = jets.x, jets.f
    if x not in F.free_symbols:
        return []
    n = jets.order(F)
    taken = names_in([ode, f])
    t = Symbol(free_name('t', taken))
    u = Function(free_name('u', taken | {t.name}))(t)
    W: list[Expr] = [u/t]
    for _ in range(n):
        W.append(_normal(-t**2*diff(W[-1], t)))
    rule: dict[Basic, Basic] = {jets[k]: W[k] for k in range(n + 1)}
    rule[x] = 1/t
    transformed = _replaced(F, rule)
    # autonomous up to a factor h(t): the quotient by its value at t = 1
    # is free of u and its derivatives
    unknowns: dict[Basic, Basic] = {d: Dummy('d') for d in transformed.atoms(Derivative)}
    unknowns[u] = Dummy('u')
    E = _replaced(transformed, unknowns)
    G = _normal(_replaced(E, {t: _ONE}))
    if G == 0 or G.has(t) or not any(G.has(v) for v in unknowns.values()):
        return []
    quotient = _within(lambda: cancel(E/G), _fraction_of(timeout))
    if quotient is None or any(quotient.has(v) for v in unknowns.values()):
        return []
    back = {v: k for k, v in unknowns.items()}
    reduced = _replaced(G, back)
    found: list[Eq] = []
    for solution in _inner(reduced, u, check, timeout, depth):
        # u = y/x, t = 1/x; the inner chain checked the solutions in t
        if _explicit_in(solution, u):
            _add(found, Eq(f, x*_replaced(_expr(solution.rhs), {t: 1/x})))
            continue
        relation = _in_x(_expr(solution.lhs) - _expr(solution.rhs), u, t, f/x, x, 1/x)
        if relation is None:
            continue
        explicit: list[Expr] = []
        if not relation.atoms(Derivative):
            s = Dummy('s')
            explicit = _solved(_replaced(relation, {f: s}), s, timeout)
        verified = [Eq(f, v) for v in explicit if _verified(ode, Eq(f, v), f, check, timeout)]
        for candidate in verified or [Eq(relation, _ZERO)]:
            _add(found, candidate)
    return found


_METHODS: Final = (_missing_dependent, _exact, _autonomous, _inverted, _scaled)


def reduced_solutions(ode: Basic, f: AppliedUndef, check: bool, timeout: Optional[float], depth: int = 0) -> list[Eq]:
    """The solutions of a nonlinear equation of order two or more by the
    first reduction of the module which gives some (the step of
    :func:`~sympy_extras.solvers.ode.solve_ode`; no cases)."""
    if depth > _MAX_DEPTH:
        return []
    x = f.args[0]
    if not isinstance(x, Symbol):
        return []
    equation = _as_zero(ode)
    if ode_order(equation, f) < 2:
        return []
    from .dsolve import linear_coefficients
    if linear_coefficients(equation, f) is not None:
        return []
    jets = _Jets(f, x)
    F = jets.forward(equation)
    if F is None:
        return []
    for method in _METHODS:
        found = method(equation, F, jets, check, timeout, depth)
        if found:
            if depth:
                return found
            tidied: list[Eq] = []
            for s in found:
                _add(tidied, _tidied(equation, s, f, check, timeout))
            return tidied
    return []


def _tidied(ode: Expr, solution: Eq, f: AppliedUndef, check: bool, timeout: Optional[float]) -> Eq:
    """An explicit solution with its constants tidied (:func:`_tidy`),
    when the new form is checked; the solution as it is otherwise."""
    if solution.lhs != f:
        return solution
    rhs = _expr(solution.rhs)
    tidy = _tidy(rhs, timeout)
    if tidy == rhs:
        return solution
    candidate = Eq(f, tidy)
    return candidate if _verified(ode, candidate, f, True, _fraction_of(timeout)) else solution


def _fraction_of(timeout: Optional[float]) -> Optional[float]:
    """The time limit of the tidying of a solution: a tenth of a step's."""
    return None if timeout is None else timeout/10


def dsolve_nonlinear(ode: Basic, f: AppliedUndef, check: bool = True, timeout: Optional[float] = -1.0,
                     special_values: bool = True) -> list[Eq]:
    """Solutions of a nonlinear ordinary differential equation of order
    two or more by the reductions of the module (see the module
    docstring): the dependent variable missing, an exact equation or one
    with an integrating factor, the independent variable missing, a
    scaling symmetry; ``[]`` when none of them gives a solution.

    Explicit solutions ``Eq(f, ...)`` are returned when the quadratures
    and the inversions are elementary, implicit ones (with an unevaluated
    integral when a quadrature has no closed form) otherwise. With
    ``check`` only the solutions verified by
    :func:`~sympy_extras.solvers.ode.check_ode_solution` are returned;
    every step is abandoned after ``timeout`` seconds (by default the
    ``timeout`` of :data:`sympy_extras.settings.settings`). With
    ``special_values`` explicit solutions get cases for the isolated
    values of the parameters, as in
    :func:`~sympy_extras.solvers.ode.solve_ode`.

    Examples
    ========

    >>> import sympy_extras.interop  # the routes of the native solvers which reach SymPy, if any
    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.solvers.nonlinear_ode import dsolve_nonlinear
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> dsolve_nonlinear(y*y.diff(x, 2) + y.diff(x)**2 - 1, y)
    [Eq(y(x), sqrt(2*C1*x + 2*C2 + x**2)), Eq(y(x), -sqrt(2*C1*x + 2*C2 + x**2))]
    """
    aside = Aside([ode, f])
    if aside.clashing:
        return aside.back(dsolve_nonlinear(aside.out(ode), aside.out(f), check, timeout, special_values))
    limit = settings.timeout if timeout == -1.0 else timeout
    found = reduced_solutions(ode, f, check, limit)
    if special_values:
        cased = solution_cases(found, ode, f, lambda at: reduced_solutions(at, f, check, limit))
        if cased is not None:
            return cased
    return found
