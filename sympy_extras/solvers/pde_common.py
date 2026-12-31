"""The steps which the solvers of partial differential equations share.

An equation in an unknown `u(x_1, \\ldots, x_n)` (the arguments distinct
symbols) is written with symbols for `u` and its derivatives
(:class:`JetEquation`); the arbitrary functions of a general solution get
names which the equation does not use (:func:`arbitrary_functions`); a
solution is checked by substitution (:func:`check_explicit`, through
:func:`~sympy_extras.solvers.pde.check_pde_solution`, and
:func:`check_implicit` for a relation `G(x, u) = 0` of a first order
equation, by implicit differentiation).

The module imports no SymPy: every step runs on the core
(:mod:`sympy_extras.core`), the simplifications by the native
:func:`~sympy_extras.simplify.simplify.simplify` under the time limit of
the settings, the partial derivatives of the arbitrary functions written
in one form by :class:`~sympy_extras.solvers.undefinedpartials.UndefinedPartials`.
"""
from __future__ import annotations

from typing import Final, Optional

from sympy_extras._timeout import attempt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef, Derivative, Function, UndefinedFunction
from sympy_extras.core.numbers import Integer
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.settings import settings
from sympy_extras.simplify.simplify import simplify

from ._names import free_name, names_in
from .undefinedpartials import UndefinedPartials

__all__ = ['as_zero', 'JetEquation', 'arbitrary_functions', 'check_explicit', 'check_implicit',
           'is_zero', 'replaced', 'MultiIndex', 'has_function', 'isolated_root']

#: the orders of differentiation in the independent variables
MultiIndex = tuple[int, ...]


def as_zero(equation: Basic) -> Expr:
    """``lhs - rhs`` of an equation, or the expression itself."""
    if isinstance(equation, Eq):
        return equation.lhs - equation.rhs
    if not isinstance(equation, Expr):
        raise TypeError("an equation or an expression is expected, got %s" % (equation,))
    return equation


def replaced(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    """``e`` with the keys of ``rule`` replaced, the rebuilt nodes
    evaluated (SymPy's ``xreplace``)."""
    if not rule:
        return e
    result = e._xreplace_evaluated(rule)
    if not isinstance(result, Expr):
        raise TypeError("expected an expression, got %s" % (result,))
    return result


def is_zero(e: Expr, timeout: Optional[float] = None) -> bool:
    """Whether ``e`` is proved zero: by the native ``simplify`` within the
    time limit (the derivatives of undefined functions at compound
    arguments written in one form first); ``False`` when not proved."""
    if e == 0:
        return True
    partials = UndefinedPartials()
    seconds = settings.timeout if timeout is None else timeout
    result = attempt(lambda: simplify(partials.forward(e)), seconds, native=True)
    return result is not None and result == 0


class JetEquation:
    """An equation in ``u(x_1, ..., x_n)`` with symbols for ``u`` and its
    derivatives.

    Attributes
    ==========

    u : AppliedUndef
        The unknown.
    variables : tuple of Symbol
        Its arguments, the independent variables.
    expression : Expr
        The equation (``= 0``) with ``u`` and every derivative of ``u``
        replaced by the symbols of :attr:`jets`.
    jets : dict
        The multi-index of each derivative (``(0, ..., 0)`` for ``u``) to
        its symbol.
    order : int
        The order of the equation.

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.solvers.pde_common import JetEquation
    >>> x, y = symbols('x y')
    >>> u = Function('u')(x, y)
    >>> e = JetEquation(u.diff(x, 2) + x*u.diff(y) - u, u)
    >>> e.order, sorted(e.jets)
    (2, [(0, 0), (0, 1), (2, 0)])
    """

    def __init__(self, equation: Basic, u: AppliedUndef) -> None:
        args = u.args
        if not args or not all(isinstance(a, Symbol) for a in args) or len(set(args)) != len(args):
            raise ValueError("the unknown must be a function of distinct symbols, got %s" % (u,))
        variables: list[Symbol] = []
        for a in args:
            assert isinstance(a, Symbol)
            variables.append(a)
        self.u: Final[AppliedUndef] = u
        self.variables: Final[tuple[Symbol, ...]] = tuple(variables)
        e = as_zero(equation)
        taken = names_in([e, u])
        jets: dict[MultiIndex, Dummy] = {}
        rule: dict[Basic, Basic] = {}
        n = len(variables)
        for d in e.atoms(Derivative):
            if not isinstance(d, Derivative) or d.expr != u:
                continue
            counts = [0]*n
            for v, m in d.variable_count:
                if v not in variables:
                    raise ValueError("a derivative by %s, which is no argument of %s" % (v, u))
                counts[variables.index(v)] += m
            index = tuple(counts)
            if index not in jets:
                jets[index] = Dummy(free_name('u_' + ''.join(str(c) for c in index), taken))
            rule[d] = jets[index]
        zero = tuple([0]*n)
        jets[zero] = Dummy(free_name('U', taken))
        rule[u] = jets[zero]
        expression = replaced(e, rule)
        if has_function(expression, u):
            raise ValueError("the unknown occurs at other arguments or under a derivative of a compound "
                             "expression in %s" % (e,))
        self.expression: Final[Expr] = expression
        self.jets: Final[dict[MultiIndex, Dummy]] = jets
        self.order: Final[int] = max(sum(index) for index in jets)

    def jet(self, index: MultiIndex) -> Optional[Dummy]:
        """The symbol of a derivative (``None`` when it does not occur)."""
        return self.jets.get(index)

    @property
    def U(self) -> Dummy:
        """The symbol of the unknown."""
        return self.jets[tuple([0]*len(self.variables))]

    def derivative_symbols(self) -> list[Dummy]:
        """The symbols of the derivatives of positive order."""
        return [s for index, s in sorted(self.jets.items()) if sum(index) > 0]

    def back(self, e: Expr) -> Expr:
        """``e`` with the symbols written as ``u`` and its derivatives."""
        rule: dict[Basic, Basic] = {}
        for index, s in self.jets.items():
            if sum(index) == 0:
                rule[s] = self.u
            else:
                counts = [(v, m) for v, m in zip(self.variables, index) if m]
                rule[s] = Derivative(self.u, *counts)
        return replaced(e, rule)


def arbitrary_functions(taken: set[str], count: int) -> list[UndefinedFunction]:
    """``count`` undefined functions named ``F, G, H, ...``, with names
    not in ``taken`` (then ``F1, F2, ...``); the names are added to
    ``taken``.

    >>> from sympy_extras.solvers.pde_common import arbitrary_functions
    >>> taken = {'G'}
    >>> arbitrary_functions(taken, 3), arbitrary_functions(taken, 1)
    ([F, H, K], [L])
    """
    letters = 'FGHKLMNPQRSTVW'
    result: list[UndefinedFunction] = []
    for _ in range(count):
        name = next((c for c in letters if c not in taken), None)
        if name is None:
            name = free_name('F', taken)
        taken.add(name)
        result.append(Function(name))
    return result


def check_explicit(equation: Basic, u: AppliedUndef, value: Expr, timeout: Optional[float] = None) -> bool:
    """Whether ``u = value`` solves the equation (proved by substitution
    and the native ``simplify``)."""
    from .pde import check_pde_solution
    seconds = settings.timeout if timeout is None else timeout
    return check_pde_solution(as_zero(equation), u, value, seconds)


def check_implicit(equation: Basic, u: AppliedUndef, relation: Expr, timeout: Optional[float] = None) -> bool:
    """Whether the relation ``G(x, u) = 0`` (``relation`` is ``G``, an
    expression in ``u`` and the variables) defines solutions of a first
    order equation: the derivatives `u_{x_i} = -G_{x_i}/G_u` are
    substituted, and the numerator proved zero.

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.solvers.pde_common import check_implicit
    >>> x, y = symbols('x y')
    >>> u = Function('u')(x, y)
    >>> F = Function('F')
    >>> check_implicit(u*u.diff(x) + u.diff(y), u, u - F(x - u*y))
    True
    >>> check_implicit(u*u.diff(x) + u.diff(y), u, u - F(x + u*y))
    False
    """
    jet = JetEquation(equation, u)
    if jet.order != 1:
        raise ValueError("an implicit solution is checked for first order equations only")
    U = jet.U
    G = replaced(relation, {u: U})
    if has_function(G, u):
        raise ValueError("the unknown occurs at other arguments in %s" % (relation,))
    partials = UndefinedPartials()
    G = partials.forward(G)
    G_u = partials.derivative(G, U)
    if is_zero(G_u, timeout):
        return False
    rule: dict[Basic, Basic] = {}
    n = len(jet.variables)
    for i, v in enumerate(jet.variables):
        index = tuple(1 if j == i else 0 for j in range(n))
        s = jet.jet(index)
        if s is not None:
            rule[s] = -partials.derivative(G, v)/G_u
    residual = replaced(jet.expression, rule)*G_u
    return is_zero(partials.forward(residual), timeout)


def isolated_root(e: Expr, v: Symbol, injective: bool = False) -> Optional[Expr]:
    """The root of ``e = 0`` for ``v`` when ``v`` occurs in one term, under
    a chain of invertible functions (a constant factor, a power with an
    exponent free of ``v``, an exponential, a logarithm), with the
    principal branch of each inverse (``None`` otherwise). A candidate:
    the callers verify what they make of it. With ``injective``, only
    when the root is the only one, or the only real one: every step is a
    logarithm, an exponential, a power `1/n` (whose inverse is the power
    `n`), never a power `n` with its `n` roots.

    >>> from sympy_extras.core import symbols, Rational
    >>> from sympy_extras.solvers.pde_common import isolated_root
    >>> x, y, s = symbols('x y s')
    >>> isolated_root(x + 4*(-y)**Rational(3, 2)/3 - s, y)
    -(3*s/4 - 3*x/4)**(2/3)
    """
    from sympy_extras.core.add import Add
    from sympy_extras.core.mul import Mul
    from sympy_extras.core.power import Pow
    from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
    lhs: Expr = e
    rhs: Expr = Integer(0)
    for _ in range(20):
        if lhs == v:
            return rhs
        if isinstance(lhs, Add):
            dependent = [t for t in lhs.args if isinstance(t, Expr) and t.has(v)]
            if len(dependent) != 1:
                return None
            rest = lhs - dependent[0]
            lhs, rhs = dependent[0], rhs - rest
        elif isinstance(lhs, Mul):
            c, dependent_part = lhs.as_independent(v, as_Add=False)
            if c == 1 or c == 0:
                return None
            lhs, rhs = dependent_part, rhs/c
        elif isinstance(lhs, Pow):
            base, exponent = lhs.base, lhs.exp
            if not exponent.has(v):
                if injective and not _odd_power(exponent):
                    return None
                lhs, rhs = base, rhs**(1/exponent)
            elif not base.has(v):
                lhs, rhs = exponent, log(rhs)/log(base)
            else:
                return None
        elif isinstance(lhs, Exp):
            argument = lhs.args[0]
            assert isinstance(argument, Expr)
            lhs, rhs = argument, log(rhs)
        elif isinstance(lhs, Log):
            argument = lhs.args[0]
            assert isinstance(argument, Expr)
            lhs, rhs = argument, exp(rhs)
        else:
            return None
    return None


def _odd_power(e: Expr) -> bool:
    """Whether solving `x^e = r` loses no root: `e = \\pm 1/n` (the
    principal root `x^{1/n}` is one to one, `x = r^n`), not `x^3 = r` with
    its three cube roots."""
    from sympy_extras.core.numbers import Rational
    if not isinstance(e, Rational):
        return False
    return e.p in (1, -1)


def has_function(e: Basic, u: AppliedUndef) -> bool:
    """Whether the function of ``u`` occurs in ``e`` (at any arguments)."""
    return any(isinstance(a, AppliedUndef) and a.function == u.function for a in e.atoms(AppliedUndef))
