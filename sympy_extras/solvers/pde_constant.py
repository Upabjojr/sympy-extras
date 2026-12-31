"""Linear partial differential equations with constant coefficients.

An equation `P(\\partial) u = f` with constant coefficients has the symbol
`P(\\xi_1, \\ldots, \\xi_n)` (``u_xy`` is `\\xi_1 \\xi_2`). Here:

* the *exponential solutions* `e^{k \\cdot x}` of the homogeneous equation,
  `P(k) = 0`, as families in parameters (:func:`exponential_solutions`;
  `e^{k x + k^2 t}` for the heat equation);
* the *factorisation* of the operator into first order factors
  `a \\cdot \\nabla + c` (:func:`linear_factors`): the irreducible factors
  of the symbol over the field of its coefficients split into linear
  factors when the roots in one of the `\\xi_j` are affine in the others;
* the *general solution* of a homogeneous equation whose symbol is a
  product of linear factors (:func:`pdsolve_constant`): the kernel of
  `(a \\cdot \\nabla + c)^m` is `e^{-c x_j/a_j} \\sum_{r < m} x_j^r F_r(\\eta)`
  with `\\eta` the `n - 1` linear invariants `x_i - a_i x_j/a_j` of the
  factor, and the kernel of a product of distinct factors is the sum of
  their kernels: they commute, and each acts on the kernel of another as a
  first order operator in the invariants plus a constant, or as a nonzero
  constant plus a nilpotent part for a parallel factor, which is onto
  (Hörmander, *The analysis of linear partial differential operators*
  II, 10.2; d'Alembert's `F(x + c t) + G(x - c t)` for the wave
  equation);
* a *particular solution* of `P(\\partial) u = f` for a right side which is
  a sum of polynomials times exponentials and sines or cosines of linear
  forms, by undetermined coefficients: with `\\alpha + i \\beta` a zero of
  order `r` of `P`, the ansatz `e^{\\alpha \\cdot x}(A(x) \\cos \\beta \\cdot x
  + B(x) \\sin \\beta \\cdot x)` with polynomials of degree `\\deg f + r`
  always has a solution (the lowest homogeneous part of
  `P(\\alpha + i\\beta + \\xi)` maps the polynomials of degree `d + r` onto
  those of degree `d`); for other right sides, when the symbol splits,
  the first order factors are inverted one after the other along their
  characteristics.

Every solution is verified by substitution.

The module imports no SymPy: the factorisation is the native
:func:`~sympy_extras.polys.polytools.factor_list` and
:func:`~sympy_extras.polys.polyroots.roots`, the linear systems are solved
by :func:`~sympy_extras.matrices.linalg.linear_solve`.
"""
from __future__ import annotations

from itertools import combinations_with_replacement
from typing import Final, Optional, Sequence

from sympy_extras._timeout import attempt
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef, diff, expand
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, Integer
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Exp, exp
from sympy_extras.functions.elementary.trigonometric import Cos, Sin, cos, sin
from sympy_extras.matrices.dense import ExprMatrix
from sympy_extras.matrices.linalg import linear_solve
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly, factor_list
from sympy_extras.polys.rationaltools import together
from sympy_extras.settings import settings
from sympy_extras.simplify.radsimp import fraction
from sympy_extras.simplify.simplify import simplify

from ._names import free_name, names_in
from .pde_common import JetEquation, arbitrary_functions, as_zero, check_explicit, replaced

__all__ = ['ConstantCoefficientEquation', 'constant_coefficient_equation', 'LinearFactor', 'linear_factors',
           'exponential_solutions', 'particular_solution', 'pdsolve_constant']


class ConstantCoefficientEquation:
    """A linear equation `P(\\partial) u = f` with constant coefficients.

    Attributes
    ==========

    u : AppliedUndef
        The unknown.
    variables : tuple of Symbol
        The independent variables `x_i`.
    xi : tuple of Dummy
        The variables `\\xi_i` of the symbol.
    symbol : Expr
        `P(\\xi)`, a polynomial.
    rhs : Expr
        `f(x)`.
    """

    def __init__(self, u: AppliedUndef, variables: tuple[Symbol, ...], xi: tuple[Dummy, ...], symbol: Expr,
                 rhs: Expr) -> None:
        self.u: Final[AppliedUndef] = u
        self.variables: Final[tuple[Symbol, ...]] = variables
        self.xi: Final[tuple[Dummy, ...]] = xi
        self.symbol: Final[Expr] = symbol
        self.rhs: Final[Expr] = rhs

    def apply(self, value: Expr) -> Expr:
        """`P(\\partial)` applied to ``value``."""
        poly = Poly(self.symbol, *self.xi)
        terms: list[Expr] = []
        for monomial, coefficient in poly.terms():
            counts = [(v, m) for v, m in zip(self.variables, monomial) if m]
            term = value
            for v, m in counts:
                term = diff(term, v, m)
            terms.append(coefficient*term)
        return add(*terms)

    def equation(self) -> Expr:
        """The equation `P(\\partial) u - f`."""
        return self.apply(self.u) - self.rhs


def constant_coefficient_equation(equation: Basic, u: AppliedUndef) -> Optional[ConstantCoefficientEquation]:
    """The symbol and the right side of a linear equation with constant
    coefficients (``None`` for any other equation).

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.solvers.pde_constant import constant_coefficient_equation
    >>> x, t = symbols('x t')
    >>> u = Function('u')(x, t)
    >>> e = constant_coefficient_equation(u.diff(t) - u.diff(x, 2) - x, u)
    >>> e.symbol.subs(dict(zip(e.xi, symbols('xi tau')))), e.rhs
    (tau - xi**2, x)
    """
    jet = JetEquation(equation, u)
    variables = jet.variables
    E = expand(jet.expression)
    symbols_ = list(jet.jets.values())
    xi = tuple(Dummy('xi_%s' % v.name) for v in variables)
    terms: list[Expr] = []
    for index, s in jet.jets.items():
        c = diff(E, s)
        if c.has(*symbols_) or c.free_symbols & set(variables):
            return None
        if c != 0:
            terms.append(c*mul(*[pow(z, Integer(m)) for z, m in zip(xi, index)]))
    rest = replaced(E, {s: Integer(0) for s in symbols_})
    if not terms:
        return None
    return ConstantCoefficientEquation(u, variables, xi, add(*terms), -rest)


class LinearFactor:
    """A first order factor `a \\cdot \\nabla + c` of an operator, with its
    multiplicity.

    The coefficients are normalized so that the first nonzero `a_j` is 1.
    """

    def __init__(self, a: tuple[Expr, ...], c: Expr, multiplicity: int) -> None:
        self.a: Final[tuple[Expr, ...]] = a
        self.c: Final[Expr] = c
        self.multiplicity: Final[int] = multiplicity

    def __repr__(self) -> str:
        return 'LinearFactor(%s, %s, %d)' % (list(self.a), self.c, self.multiplicity)

    def key(self) -> tuple[Expr, ...]:
        return self.a + (self.c,)


def _affine(e: Expr, xi: Sequence[Symbol]) -> Optional[tuple[list[Expr], Expr]]:
    """The coefficients and the constant of ``e``, affine in ``xi`` (by
    differentiation: the coefficients may be complex, which the native
    ``Poly`` does not take)."""
    e = expand(e)
    coefficients: list[Expr] = []
    for z in xi:
        c = diff(e, z)
        if c.has(*xi):
            return None
        coefficients.append(c)
    constant = replaced(e, {z: Integer(0) for z in xi})
    if expand(e - add(*[c*z for c, z in zip(coefficients, xi)]) - constant) != 0:
        return None
    return coefficients, constant


def _normalized(a: list[Expr], c: Expr) -> Optional[tuple[tuple[Expr, ...], Expr]]:
    """``(a, c)`` divided by the first nonzero `a_j`, simplified."""
    lead = next((e for e in a if e != 0), None)
    if lead is None:
        return None
    return tuple(_simplified(e/lead) for e in a), _simplified(c/lead)


def _simplified(e: Expr) -> Expr:
    result = attempt(lambda: simplify(e), settings.timeout, native=True)
    return result if result is not None else e


def linear_factors(symbol: Expr, xi: Sequence[Symbol]) -> Optional[list[LinearFactor]]:
    """The symbol as a product of first order factors (and a constant),
    ``None`` when it does not split so.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.pde_constant import linear_factors
    >>> p, q, c = symbols('p q c')
    >>> linear_factors(p**2 - c**2*q**2, [p, q])
    [LinearFactor([1, -c], 0, 1), LinearFactor([1, c], 0, 1)]
    >>> linear_factors(p**2 + q**2, [p, q])
    [LinearFactor([1, I], 0, 1), LinearFactor([1, -I], 0, 1)]
    >>> linear_factors(q - p**2, [p, q]) is None
    True
    """
    found = attempt(lambda: factor_list(expand(symbol), *xi), settings.timeout, native=True)
    if found is None:
        return None
    _, factors = found
    result: dict[tuple[Expr, ...], int] = {}
    for f, m in factors:
        assert isinstance(m, Integer)
        pieces = _split(f, xi)
        if pieces is None:
            return None
        for a, c in pieces:
            normalized = _normalized(a, c)
            if normalized is None:
                continue
            key = normalized[0] + (normalized[1],)
            result[key] = result.get(key, 0) + m.p
    n = len(xi)
    return [LinearFactor(key[:n], key[n], m) for key, m in result.items()]


def _split(f: Expr, xi: Sequence[Symbol]) -> Optional[list[tuple[list[Expr], Expr]]]:
    """The linear factors of an irreducible factor of the symbol."""
    if not f.has(*xi):
        return []
    affine = _affine(f, xi)
    if affine is not None:
        return [affine]
    try:
        p = Poly(f, *xi)
    except BasePolynomialError:
        return None
    degree = p.total_degree()
    for j, z in enumerate(xi):
        try:
            pz = Poly(f, z)
        except BasePolynomialError:
            continue
        if pz.degree() != degree:
            continue
        others = [w for k, w in enumerate(xi) if k != j]
        found = attempt(lambda: roots(pz), settings.timeout, native=True)
        if not isinstance(found, dict) or sum(found.values()) != degree:
            continue
        pieces: list[tuple[list[Expr], Expr]] = []
        for root, multiplicity in found.items():
            assert isinstance(root, Expr)
            shape = _affine(root, others)
            if shape is None:
                pieces = []
                break
            coefficients, constant = shape
            a: list[Expr] = []
            it = iter(coefficients)
            for k in range(len(xi)):
                a.append(Integer(1) if k == j else -next(it))
            for _ in range(multiplicity):
                pieces.append((a, -constant))
        if pieces:
            return pieces
    return None


def _invariants(a: Sequence[Expr], x: Sequence[Symbol]) -> tuple[int, list[Expr]]:
    """The index ``j`` of the variable along a factor and the `n - 1`
    linear invariants `x_i - a_i x_j / a_j`."""
    candidates = [k for k, e in enumerate(a) if e != 0]
    # (the simplest coefficient: 1 or a number)
    j = min(candidates, key=lambda k: (a[k] != 1 and a[k] != -1, not a[k].is_number, k))
    invariants: list[Expr] = []
    for i, v in enumerate(x):
        if i != j:
            invariants.append(_primitive_form(expand(v - a[i]*x[j]/a[j]), x))
    return j, invariants


def _primitive_form(e: Expr, x: Sequence[Symbol]) -> Expr:
    """A linear form without denominators free of the variables, the
    coefficient of the first variable positive (``x + c*t`` for ``t +
    x/c``)."""
    numerator, denominator = fraction(together(e))
    if not denominator.free_symbols & set(x):
        e = expand(numerator)
    for v in x:
        c = diff(e, v)
        if c != 0:
            if c == I or c == -I:
                e = expand(-c*e)
            elif _negative_form(c):
                e = expand(-e)
            break
    return add(*[_simplified(diff(e, v))*v for v in x])


def _kernel(factor: LinearFactor, x: Sequence[Symbol], taken: set[str]) -> Expr:
    """The general solution of `(a \\cdot \\nabla + c)^m u = 0`."""
    j, invariants = _invariants(factor.a, x)
    functions = arbitrary_functions(taken, factor.multiplicity)
    terms = [pow(x[j], Integer(r))*F(*invariants) for r, F in enumerate(functions)]
    weight = exp(expand(-factor.c*x[j]/factor.a[j])) if factor.c != 0 else Integer(1)
    return weight*add(*terms)


def exponential_solutions(equation: Basic, u: AppliedUndef) -> list[Eq]:
    """The exponential solutions `u = e^{k \\cdot x}` of a homogeneous linear
    equation with constant coefficients, as families in parameters named
    ``k``, ``k1``, ...: the root of `P(k) = 0` in the variable of the lowest
    degree.

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.solvers.pde_constant import exponential_solutions
    >>> x, t = symbols('x t')
    >>> u = Function('u')(x, t)
    >>> exponential_solutions(u.diff(t) - u.diff(x, 2), u)
    [Eq(u(x, t), exp(k**2*t + k*x))]
    >>> exponential_solutions(u.diff(t, 2) - u.diff(x, 2) + u, u)
    [Eq(u(x, t), exp(k*t - x*sqrt(k**2 + 1))), Eq(u(x, t), exp(k*t + x*sqrt(k**2 + 1)))]
    """
    e = constant_coefficient_equation(equation, u)
    if e is None:
        raise ValueError("a linear equation with constant coefficients is expected")
    if e.rhs != 0:
        raise ValueError("the equation is not homogeneous")
    taken = names_in([as_zero(equation), u])
    poly = Poly(e.symbol, *e.xi)
    degrees = [(poly.degree(z), j) for j, z in enumerate(e.xi) if poly.degree(z) > 0]
    if not degrees:
        return []
    _, j = min(degrees)
    parameters: list[Symbol] = []
    for k in range(len(e.xi) - 1):
        name = free_name('k', taken)
        taken.add(name)
        parameters.append(Symbol(name))
    others = [z for k, z in enumerate(e.xi) if k != j]
    rule: dict[Basic, Basic] = dict(zip(others, parameters))
    in_j = replaced(e.symbol, rule)
    found = roots(Poly(in_j, e.xi[j]))
    if not isinstance(found, dict):
        return []
    results: list[Eq] = []
    for root in sorted(found, key=str):
        assert isinstance(root, Expr)
        values: list[Expr] = []
        it = iter(parameters)
        for k in range(len(e.xi)):
            values.append(root if k == j else next(it))
        exponent = expand(add(*[k*v for k, v in zip(values, e.variables)]))
        solution = exp(exponent)
        if check_explicit(e.equation(), u, solution):
            results.append(Eq(u, solution))
    return results


# ---------------------------------------------------------------------------
# particular solutions

class _Term:
    """``coefficient * exp(alpha . x) * {1, cos, sin}(beta . x)`` with a
    polynomial coefficient."""

    def __init__(self, expr: Expr, polynomial: Expr, alpha: Expr, beta: Expr) -> None:
        self.expr: Final[Expr] = expr
        self.polynomial: Final[Expr] = polynomial
        self.alpha: Final[Expr] = alpha
        self.beta: Final[Expr] = beta


def _linear_in(e: Expr, x: Sequence[Symbol]) -> bool:
    shape = _affine(e, x)
    return shape is not None and shape[1] == 0


def _terms(f: Expr, x: Sequence[Symbol]) -> Optional[list[_Term]]:
    """The right side as polynomials times exponentials and trigonometric
    functions of linear forms (``None`` for another right side)."""
    expanded = expand(f)
    result: list[_Term] = []
    for term in (expanded.args if isinstance(expanded, Add) else (expanded,)):
        assert isinstance(term, Expr)
        polynomial: list[Expr] = []
        alpha: list[Expr] = []
        trig: list[Expr] = []
        for factor in (term.args if isinstance(term, Mul) else (term,)):
            assert isinstance(factor, Expr)
            if not factor.free_symbols & set(x):
                polynomial.append(factor)
            elif isinstance(factor, Exp) and _linear_in(factor.args[0], x):
                alpha.append(factor.args[0])
            elif isinstance(factor, Pow) and isinstance(factor.base, Exp) and isinstance(factor.exp, Integer) \
                    and _linear_in(factor.base.args[0], x):
                alpha.append(factor.exp*factor.base.args[0])
            elif isinstance(factor, (Sin, Cos)) and _linear_in(factor.args[0], x):
                trig.append(factor)
            else:
                try:
                    p = Poly(factor, *x)
                except BasePolynomialError:
                    return None
                if not all(not c.free_symbols & set(x) for c in p.coeffs()):
                    return None
                polynomial.append(factor)
        if len(trig) > 1:
            return None
        beta: Expr = Integer(0)
        if trig:
            argument = trig[0].args[0]
            assert isinstance(argument, Expr)
            beta = argument
        result.append(_Term(term, mul(*polynomial), add(*alpha), beta))
    return result


def _vanishing_order(symbol: Expr, xi: Sequence[Symbol], point: Sequence[Expr]) -> int:
    """The order of the zero of the symbol at ``point`` (0 when it does
    not vanish there): the lowest power of `s` in `P(point + s \\xi)`."""
    s = Dummy('s')
    shifted = expand(replaced(symbol, {z: p + s*z for z, p in zip(xi, point)}))
    g = shifted
    order = 0
    while True:
        value = expand(replaced(g, {s: Integer(0)}))
        if _simplified(value) != 0:
            return order
        if not g.has(s):
            return order
        g = diff(g, s)
        order += 1


def _monomials(x: Sequence[Symbol], degree: int) -> list[Expr]:
    result: list[Expr] = [Integer(1)]
    for d in range(1, degree + 1):
        for combination in combinations_with_replacement(x, d):
            result.append(mul(*combination))
    return result


def particular_solution(equation: Basic, u: AppliedUndef) -> Optional[Expr]:
    """A particular solution of `P(\\partial) u = f` with constant
    coefficients and a right side made of polynomials, exponentials,
    sines and cosines of linear forms, by undetermined coefficients
    (``None`` for another right side).

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.functions import sin, exp
    >>> from sympy_extras.solvers.pde_constant import particular_solution
    >>> x, t = symbols('x t')
    >>> u = Function('u')(x, t)
    >>> particular_solution(u.diff(t, 2) - 4*u.diff(x, 2) - sin(x), u)
    sin(x)/4
    >>> particular_solution(u.diff(t) - u.diff(x, 2) - exp(x + t), u)
    -x*exp(t)*exp(x)/2
    """
    e = constant_coefficient_equation(equation, u)
    if e is None:
        return None
    if e.rhs == 0:
        return Integer(0)
    terms = _terms(e.rhs, e.variables)
    if terms is None:
        return None
    groups: dict[tuple[Expr, Expr], list[_Term]] = {}
    for term in terms:
        beta = term.beta
        # (cos(-b) and sin(-b) in the group of b: the ansatz has both)
        if beta != 0 and _negative_form(beta):
            beta = expand(-beta)
        groups.setdefault((expand(term.alpha), beta), []).append(term)
    pieces: list[Expr] = []
    for (alpha, beta), group in groups.items():
        piece = _group_particular(e, alpha, beta, group)
        if piece is None:
            return None
        pieces.append(piece)
    result = add(*pieces)
    return result


def _negative_form(e: Expr) -> bool:
    c, _ = e.as_coeff_Mul()
    return bool(c.is_negative)


def _group_particular(e: ConstantCoefficientEquation, alpha: Expr, beta: Expr, group: list[_Term]
                      ) -> Optional[Expr]:
    x = e.variables
    rhs = add(*[t.expr for t in group])
    degree = 0
    for t in group:
        try:
            degree = max(degree, Poly(t.polynomial, *x).total_degree())
        except BasePolynomialError:
            return None
    alpha_shape = _affine(alpha, x) if alpha != 0 else ([Integer(0)]*len(x), Integer(0))
    beta_shape = _affine(beta, x) if beta != 0 else ([Integer(0)]*len(x), Integer(0))
    if alpha_shape is None or beta_shape is None:
        return None
    point = [a + I*b for a, b in zip(alpha_shape[0], beta_shape[0])]
    r = _vanishing_order(e.symbol, e.xi, point)
    monomials = _monomials(x, degree + r)
    unknowns_a = [Dummy('a%d' % i) for i in range(len(monomials))]
    unknowns_b = [Dummy('b%d' % i) for i in range(len(monomials))] if beta != 0 else []
    A = add(*[c*m for c, m in zip(unknowns_a, monomials)])
    weight = exp(alpha) if alpha != 0 else Integer(1)
    if beta != 0:
        B = add(*[c*m for c, m in zip(unknowns_b, monomials)])
        ansatz = weight*(A*cos(beta) + B*sin(beta))
    else:
        ansatz = weight*A
    residual = e.apply(ansatz) - rhs
    # divided by the exponential, the trigonometric functions as symbols
    C, S = Dummy('C'), Dummy('S')
    reduced = expand(residual/weight) if alpha != 0 else expand(residual)
    reduced = replaced(reduced, {cos(beta): C, sin(beta): S}) if beta != 0 else reduced
    reduced = expand(reduced)
    generators: list[Expr] = [v for v in x]
    if beta != 0:
        generators += [C, S]
    unknowns = unknowns_a + unknowns_b
    try:
        p = Poly(reduced, *generators)
    except BasePolynomialError:
        return None
    rows: list[list[Expr]] = []
    rhs_column: list[Expr] = []
    for coefficient in p.coeffs():
        row = [diff(coefficient, c) for c in unknowns]
        if any(entry.has(*unknowns) for entry in row) or any(entry.has(*generators) for entry in row):
            return None
        constant = replaced(coefficient, {c: Integer(0) for c in unknowns})
        if constant.has(*generators):
            return None
        rows.append(row)
        rhs_column.append(-constant)
    solution = attempt(lambda: linear_solve(ExprMatrix.from_rows(rows), ExprMatrix.column(rhs_column)),
                       settings.timeout, native=True)
    if solution is None:
        return None
    values: dict[Basic, Basic] = {c: solution.particular[i, 0] for i, c in enumerate(unknowns)}
    return expand(replaced(ansatz, values))


def pdsolve_constant(equation: Basic, u: AppliedUndef) -> list[Eq]:
    """The general solution of a linear equation with constant
    coefficients whose symbol is a product of first order factors (``[]``
    otherwise): the sum of the kernels of the factors, plus a particular
    solution of the right side.

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> x, t, c = symbols('x t c', positive=True)
    >>> from sympy_extras.solvers.pde_constant import pdsolve_constant
    >>> u = Function('u')(x, t)
    >>> pdsolve_constant(u.diff(t, 2) - c**2*u.diff(x, 2), u)
    [Eq(u(x, t), F(c*t + x) + G(-c*t + x))]
    >>> pdsolve_constant(u.diff(x, t) + u.diff(x), u)
    [Eq(u(x, t), F(x)*exp(-t) + G(t))]
    """
    e = constant_coefficient_equation(equation, u)
    if e is None:
        return []
    factors = linear_factors(e.symbol, e.xi)
    if factors is None:
        return []
    taken = names_in([as_zero(equation), u])
    kernels = [_kernel(f, e.variables, taken) for f in factors]
    particular = particular_solution(equation, u)
    if particular is None:
        particular = _sequential_particular(e, factors)
    if particular is None:
        return []
    solution = add(*kernels) + particular
    if not check_explicit(e.equation(), u, solution):
        return []
    return [Eq(u, solution)]


def _sequential_particular(e: ConstantCoefficientEquation, factors: list[LinearFactor]) -> Optional[Expr]:
    """A particular solution by inverting the first order factors one
    after the other along their characteristics."""
    from .pde_first_order import pdsolve_first_order
    from sympy_extras.core.function import Function
    value = e.rhs
    w = Function(free_name('w', names_in([e.rhs, e.u])))(*e.variables)
    for f in factors:
        for _ in range(f.multiplicity):
            operator = add(*[a*diff(w, v) for a, v in zip(f.a, e.variables)]) + f.c*w - value
            solutions = pdsolve_first_order(operator, w)
            if not solutions or solutions[0].lhs != w:
                return None
            general = solutions[0].rhs
            functions = [g for g in general.atoms(AppliedUndef) if isinstance(g, AppliedUndef) and g.function != w.function]
            value = replaced(general, {g: Integer(0) for g in functions})
    return value
