"""Separation of variables for partial differential equations.

*Multiplicative separation* (:func:`separate_variables`): the ansatz `u =
X(x) V(y, \\ldots)` turns a linear homogeneous equation divided by `u` into
`\\sum c_{ij} (X^{(i)}/X)(V_j/V)`; it separates when there are no mixed
derivatives and a multiplier `m` (one over the coefficient of a
derivative, or 1) makes the coefficients of the `X` terms depend on `x`
alone, those of the `V` terms on the other variables alone and the
coefficient of `u` a sum of such parts (checked by differentiation). With
the separation constant `\\lambda`, the separated equations are

.. math:: \\sum_i m c_{i0} X^{(i)} + (f_0 + \\lambda) X = 0, \\qquad
          \\sum_j m c_{0j} V_j + (g_0 - \\lambda) V = 0,

and the second is separated again for more variables. *Additive
separation* (``kind='sum'``), `u = X(x) + V(y, \\ldots)`, applies to
equations (also nonlinear) which become `f(x, X', \\ldots) + g(y, V_y,
\\ldots) = 0`.

:func:`product_solutions` solves the separated ordinary differential
equations with :func:`~sympy_extras.solvers.ode.solve_ode` (generic in
`\\lambda`, with the cases of its isolated values, `\\lambda = 0` for `X'' +
\\lambda X = 0`, as the ODE solver gives them) and returns the products.
No series of eigenfunctions is formed: that needs boundary data.

SymPy's ``pde_separate`` (``sympy/solvers/pde.py``) returns the two sides
of a separated equation; here the separated equations themselves, with
the constant, are returned. The module imports no SymPy.
"""
from __future__ import annotations

from typing import Final, Optional

from sympy_extras._timeout import attempt
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef, Derivative, Function, diff, expand
from sympy_extras.core.numbers import Integer
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.settings import settings
from sympy_extras.simplify.simplify import simplify

from ._names import free_name, is_constant_name, names_in
from .pde_common import JetEquation, as_zero, check_explicit, has_function, is_zero, replaced

__all__ = ['Separation', 'separate_variables', 'product_solutions']


def _simplified(e: Expr) -> Expr:
    result = attempt(lambda: simplify(e), settings.timeout, native=True)
    return result if result is not None else e


class Separation:
    """A separation of variables.

    Attributes
    ==========

    kind : str
        ``'product'`` or ``'sum'``.
    functions : list of AppliedUndef
        The factors (or terms) of the ansatz, one per variable.
    constants : list of Symbol
        The separation constants, one less than the functions.
    equations : list of Expr
        The separated ordinary differential equations (``= 0``), the
        `k`-th in ``functions[k]``.
    ansatz : Expr
        The product (or the sum) of the functions.
    """

    def __init__(self, kind: str, functions: list[AppliedUndef], constants: list[Symbol], equations: list[Expr],
                 ) -> None:
        self.kind: Final[str] = kind
        self.functions: Final[list[AppliedUndef]] = functions
        self.constants: Final[list[Symbol]] = constants
        self.equations: Final[list[Expr]] = equations
        ansatz: Expr = Integer(1) if kind == 'product' else Integer(0)
        for f in functions:
            ansatz = ansatz*f if kind == 'product' else ansatz + f
        self.ansatz: Final[Expr] = ansatz

    def __repr__(self) -> str:
        return 'Separation(%s, %s, %s)' % (self.ansatz, self.constants, self.equations)


def _capital(name: str, default: str, taken: set[str]) -> str:
    """The name of the function of a variable: the name capitalized
    (``R`` for ``r``, ``Theta`` for ``theta``), ``default`` when that is
    taken or no different."""
    capital = name[:1].upper() + name[1:]
    return capital if capital != name and capital not in taken else default


def _derivative(f: AppliedUndef, v: Symbol, m: int) -> Expr:
    return f if m == 0 else Derivative(f, (v, m))


def _split_terms(e: Expr, first: set[Symbol], rest: set[Symbol]) -> Optional[tuple[Expr, Expr]]:
    """``e = f(first) + g(rest)`` by its terms (constants to ``f``)."""
    f_terms: list[Expr] = []
    g_terms: list[Expr] = []
    expanded = expand(e)
    for term in (expanded.args if isinstance(expanded, Add) else (expanded,)):
        assert isinstance(term, Expr)
        symbols_ = term.free_symbols
        if not symbols_ & rest:
            f_terms.append(term)
        elif not symbols_ & first:
            g_terms.append(term)
        else:
            return None
    return add(*f_terms), add(*g_terms)


def _separate_product(equation: Expr, u: AppliedUndef, taken: set[str]
                      ) -> Optional[tuple[AppliedUndef, AppliedUndef, Symbol, Expr, Expr]]:
    """``u = X(x) V(rest)``: the two functions, the constant and the two
    separated equations."""
    jet = JetEquation(equation, u)
    x = jet.variables[0]
    rest = jet.variables[1:]
    E = expand(jet.expression)
    symbols_ = list(jet.jets.values())
    # linear and homogeneous
    if replaced(E, {s: Integer(0) for s in symbols_}) != 0:
        return None
    coefficients: dict[tuple[int, ...], Expr] = {}
    for index, s in jet.jets.items():
        c = diff(E, s)
        if c.has(*symbols_):
            return None
        if c != 0:
            coefficients[index] = c
    # no mixed derivatives between x and the rest
    for index in coefficients:
        if index[0] and any(index[1:]):
            return None
    x_terms = {index: c for index, c in coefficients.items() if index[0]}
    rest_terms = {index: c for index, c in coefficients.items() if any(index[1:])}
    if not x_terms or not rest_terms:
        return None
    zero = tuple([0]*len(jet.variables))
    c0 = coefficients.get(zero, Integer(0))
    highest = max(x_terms, key=lambda index: index[0])
    candidates: list[Expr] = [1/x_terms[highest]] + [1/c for c in rest_terms.values()] + \
        [1/c for i, c in x_terms.items() if i != highest] + [Integer(1)]
    restset = set(rest)
    for m in candidates:
        scaled_x = {index: _simplified(m*c) for index, c in x_terms.items()}
        scaled_rest = {index: _simplified(m*c) for index, c in rest_terms.items()}
        if any(c.free_symbols & restset for c in scaled_x.values()):
            continue
        if any(x in c.free_symbols for c in scaled_rest.values()):
            continue
        split = _split_terms(_simplified(m*c0), {x}, restset)
        if split is None:
            continue
        f0, g0 = split
        X = Function(free_name(_capital(x.name, 'X', taken), taken))(x)
        taken.add(X.name)
        lam = Symbol(free_name('lambda', taken))
        taken.add(lam.name)
        x_equation = add(*[c*_derivative(X, x, index[0]) for index, c in scaled_x.items()]) + (f0 + lam)*X
        if len(rest) == 1:
            V = Function(free_name(_capital(rest[0].name, 'T', taken), taken))(
                rest[0])
        else:
            V = Function(free_name('V', taken))(*rest)
        taken.add(V.name)
        rest_equation = add(*[c*Derivative(V, *[(v, k) for v, k in zip(rest, index[1:]) if k])
                              for index, c in scaled_rest.items()]) + (g0 - lam)*V
        return X, V, lam, x_equation, rest_equation
    return None


def _separate_sum(equation: Expr, u: AppliedUndef, taken: set[str]
                  ) -> Optional[tuple[AppliedUndef, AppliedUndef, Symbol, Expr, Expr]]:
    """``u = X(x) + V(rest)``."""
    jet = JetEquation(equation, u)
    x = jet.variables[0]
    rest = jet.variables[1:]
    E = jet.expression
    if any(index[0] and any(index[1:]) for index in jet.jets):
        return None
    if jet.jets.get(tuple([0]*len(jet.variables))) is not None and E.has(jet.U):
        return None
    x_part: list[Expr] = []
    rest_part: list[Expr] = []
    x_symbols = {s for index, s in jet.jets.items() if index[0]}
    rest_symbols = {s for index, s in jet.jets.items() if any(index[1:])}
    split = _split_terms(E, {x} | x_symbols, set(rest) | rest_symbols)
    if split is None:
        return None
    f, g = split
    if not f.free_symbols & x_symbols or not g.free_symbols & rest_symbols:
        return None
    del x_part, rest_part
    X = Function(free_name(_capital(x.name, 'X', taken), taken))(x)
    taken.add(X.name)
    V = Function(free_name(_capital(rest[0].name, 'V', taken) if len(rest) == 1 else 'V',
                           taken))(*rest)
    taken.add(V.name)
    lam = Symbol(free_name('lambda', taken))
    taken.add(lam.name)
    rule_x: dict[Basic, Basic] = {}
    rule_rest: dict[Basic, Basic] = {}
    for index, s in jet.jets.items():
        if index[0]:
            rule_x[s] = _derivative(X, x, index[0])
        elif any(index[1:]):
            rule_rest[s] = Derivative(V, *[(v, k) for v, k in zip(rest, index[1:]) if k])
    return X, V, lam, replaced(f, rule_x) + lam, replaced(g, rule_rest) - lam


def separate_variables(equation: Basic, u: AppliedUndef, kind: str = 'product') -> Optional[Separation]:
    """The separation of the variables of a partial differential equation
    into ordinary differential equations, ``None`` when it does not
    separate (see the module).

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.solvers.pde_separation import separate_variables
    >>> x, t, k = symbols('x t k')
    >>> u = Function('u')(x, t)
    >>> s = separate_variables(u.diff(t) - k*u.diff(x, 2), u)
    >>> s.ansatz, s.equations
    (T(t)*X(x), [lambda*X(x) + Derivative(X(x), (x, 2)), -lambda*T(t) - Derivative(T(t), t)/k])
    >>> r, th = symbols('r theta')
    >>> v = Function('v')(r, th)
    >>> s = separate_variables(v.diff(r, 2) + v.diff(r)/r + v.diff(th, 2)/r**2, v)
    >>> s.equations
    [lambda*R(r) + r**2*Derivative(R(r), (r, 2)) + r*Derivative(R(r), r), -lambda*Theta(theta) + Derivative(Theta(theta), (theta, 2))]
    >>> separate_variables(u.diff(x)**2 + u.diff(t), u, kind='sum').equations
    [lambda + Derivative(X(x), x)**2, -lambda + Derivative(T(t), t)]
    """
    if kind not in ('product', 'sum'):
        raise ValueError("kind must be 'product' or 'sum'")
    e = as_zero(equation)
    taken = names_in([e, u])
    functions: list[AppliedUndef] = []
    constants: list[Symbol] = []
    equations: list[Expr] = []
    current_equation, current = e, u
    while True:
        found = (_separate_product if kind == 'product' else _separate_sum)(current_equation, current, taken)
        if found is None:
            return None
        X, V, lam, x_equation, rest_equation = found
        functions.append(X)
        constants.append(lam)
        equations.append(x_equation)
        if len(V.args) == 1:
            functions.append(V)
            equations.append(rest_equation)
            break
        current_equation, current = rest_equation, V
    return Separation(kind, functions, constants, equations)


def product_solutions(equation: Basic, u: AppliedUndef) -> list[Eq]:
    """The product solutions of a separable linear equation: the separated
    ordinary differential equations solved (with the cases of the isolated
    values of the separation constants) and multiplied, verified by
    substitution; ``[]`` when the equation does not separate or an
    ordinary differential equation is not solved.

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.solvers.pde_separation import product_solutions
    >>> x, y = symbols('x y')
    >>> u = Function('u')(x, y)
    >>> product_solutions(u.diff(x, 2) + u.diff(y, 2), u)
    [Eq(u(x, y), Piecewise((C1 + C2*x, Eq(lambda, 0)), (C1*exp(-x*sqrt(-lambda)) + C2*exp(x*sqrt(-lambda)), True))*Piecewise((C3 + C4*y, Eq(lambda, 0)), (C3*exp(-sqrt(lambda)*y) + C4*exp(sqrt(lambda)*y), True)))]
    """
    separation = separate_variables(equation, u)
    if separation is None:
        return []
    from .ode import check_ode_solution, solve_ode
    taken = names_in([as_zero(equation), u])
    factors: list[Expr] = []
    count = 0
    for f, ode in zip(separation.functions, separation.equations):
        found = attempt(lambda: solve_ode(ode, f), settings.timeout, native=True)
        if not found:
            return []
        solution = found[0]
        if solution.lhs != f or has_function(solution.rhs, f):
            return []
        constants = sorted((c for c in solution.rhs.free_symbols if is_constant_name(c.name)),
                           key=lambda c: int(c.name[1:]))
        rename: dict[Basic, Basic] = {}
        dummies: list[Dummy] = []
        for c in constants:
            d = Dummy(c.name)
            dummies.append(d)
            rename[c] = d
        value = replaced(solution.rhs, rename)
        final: dict[Basic, Basic] = {}
        for d in dummies:
            count += 1
            name = free_name('C%d' % count, taken)
            taken.add(name)
            final[d] = Symbol(name)
        factors.append(replaced(value, final))
    product: Expr = Integer(1)
    for factor in factors:
        product = product*factor
    if check_explicit(equation, u, product):
        return [Eq(u, product)]
    # (a product of cases, r**sqrt(-lambda) in one, which the substitution
    # does not simplify to zero: the separation itself is checked, and each
    # factor in its own equation)
    if not _separation_holds(as_zero(equation), u, separation):
        return []
    for f, ode, factor in zip(separation.functions, separation.equations, factors):
        if check_ode_solution(ode, Eq(f, factor), f) is not True:
            return []
    return [Eq(u, product)]


def _separation_holds(equation: Expr, u: AppliedUndef, separation: Separation) -> bool:
    """Whether the equation at ``u = X(x) V(y) ...`` vanishes once the
    highest derivative of each function is replaced by its value from its
    separated equation (an exact check of the separation)."""
    substituted = equation
    rule: dict[Basic, Basic] = {u: separation.ansatz}
    for d in equation.atoms(Derivative):
        if isinstance(d, Derivative) and d.expr == u:
            rule[d] = diff(separation.ansatz, *[(v, m) for v, m in d.variable_count])
    substituted = replaced(substituted, rule)
    for f, ode in zip(separation.functions, separation.equations):
        variable = f.args[0]
        assert isinstance(variable, Symbol)
        orders = [sum(m for _, m in d.variable_count) for d in ode.atoms(Derivative)
                  if isinstance(d, Derivative) and d.expr == f]
        if not orders:
            return False
        highest = Derivative(f, (variable, max(orders)))
        h = Dummy('h')
        linear = replaced(ode, {highest: h})
        coefficient = diff(linear, h)
        if coefficient == 0 or coefficient.has(h):
            return False
        value = -replaced(linear, {h: Integer(0)})/coefficient
        substituted = replaced(substituted, {highest: value})
    return is_zero(substituted)

