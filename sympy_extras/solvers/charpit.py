"""Complete integrals of first order partial differential equations
`F(x, y, u, p, q) = 0` (`p = u_x`, `q = u_y`) by Charpit's method.

A *complete integral* is a solution `u = \\phi(x, y, a, b)` with two
arbitrary constants; every solution (the general integral and the
singular ones) is obtained from it by envelopes. Charpit's method looks
for a second relation `G(x, y, u, p, q) = a` which is a first integral
of the characteristic system

.. math::

    \\frac{dx}{F_p} = \\frac{dy}{F_q} = \\frac{du}{p F_p + q F_q}
    = \\frac{dp}{-(F_x + p F_u)} = \\frac{dq}{-(F_y + q F_u)},

solves `F = 0, G = a` for `p, q` and integrates the exact differential
`du = p\\,dx + q\\,dy`. The standard forms have well-known first
integrals:

* `F(p, q) = 0`: `p = a`, so `u = a x + f(a) y + b`;
* `F(u, p, q) = 0`: `q = a p`, so `u` is found from `\\int du/\\phi(u, a) = x + a y + b`;
* `F(x, p) = G(y, q)` (separable): `F(x, p) = a = G(y, q)`;
* `u = p x + q y + f(p, q)` (Clairaut): `u = a x + b y + f(a, b)`;

and otherwise the first integrals `p = a` or `q = a` are tried (they are
first integrals when `F_x + p F_u = 0` or `F_y + q F_u = 0`
respectively), a first integral of the characteristic system restricted
to `F = 0`, and last the polynomial first integrals of degree one and two
of the whole system (`p + q - x/2` for `p^2 + x q = u`), with `du = p\\,dx +
q\\,dy` integrated through the radicand `w` of `p, q` when `dw` is a
function of `w` times an exact differential. Every complete integral
returned is verified by substitution.

SymPy's ``pdsolve`` solves first order **linear** equations only.

The module imports no SymPy: the equation is an expression of the core
(:mod:`sympy_extras.core`) in an applied undefined function and its
first derivatives; the equations polynomial in the unknown are solved by
the native :func:`~sympy_extras.polys.polyroots.roots` (the others by
the native port of SymPy's ``solve``,
:func:`~sympy_extras.solvers.solvers.solve_equation`), the polynomials
in a variable are integrated term by term and the other integrands by
the native :func:`~sympy_extras.integrals.indefinite.closed_antiderivative`,
and the checks use the native
:func:`~sympy_extras.simplify.simplify.simplify`.
:mod:`sympy_extras.solvers.charpit_sympy` keeps the old API on SymPy
objects.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Final, Optional

from sympy_extras._timeout import attempt
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.exprtools import factor_terms
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef, Derivative, diff, expand, expand_power_base
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.relational import Eq
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import log
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly
from sympy_extras.polys.rationaltools import together
from sympy_extras.settings import settings
from sympy_extras.simplify.radsimp import fraction
from sympy_extras.simplify.simplify import simplify

from ._names import free_name, names_in

__all__ = ['complete_integral', 'check_complete_integral']


class _Equation:
    """``F`` with ``u``, ``p``, ``q`` replaced by symbols."""

    def __init__(self, F: Expr, x: Symbol, y: Symbol, u: Symbol, p: Symbol, q: Symbol) -> None:
        self.F: Final[Expr] = F
        self.x: Final[Symbol] = x
        self.y: Final[Symbol] = y
        self.u: Final[Symbol] = u
        self.p: Final[Symbol] = p
        self.q: Final[Symbol] = q


def _difference(equation: Basic) -> Expr:
    """``lhs - rhs`` of an equation, or the expression itself."""
    if isinstance(equation, Eq):
        return equation.lhs - equation.rhs
    if not isinstance(equation, Expr):
        raise TypeError("an equation or an expression is expected, got %s" % (equation,))
    return equation


def _replaced(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    """``e`` with the keys of ``rule`` replaced and the rebuilt nodes
    evaluated (SymPy's ``xreplace``; the core's does not evaluate)."""
    result = e._xreplace_evaluated(rule)
    if not isinstance(result, Expr):
        raise TypeError("expected an expression, got %s" % (result,))
    return result


def _as_symbols(equation: Basic, f: AppliedUndef) -> _Equation:
    """``F`` with ``u``, ``p``, ``q`` as symbols."""
    if len(f.args) != 2 or not all(isinstance(a, Symbol) for a in f.args):
        raise ValueError("a function of two symbols is expected, got %s" % (f,))
    x, y = f.args
    assert isinstance(x, Symbol) and isinstance(y, Symbol)
    lhs = _difference(equation)
    u, p, q = Dummy('u'), Dummy('p'), Dummy('q')
    derivatives: dict[Basic, Basic] = {diff(f, x): p, diff(f, y): q}
    function: dict[Basic, Basic] = {f: u}
    # the other derivatives are looked for before f is replaced (a
    # derivative of the symbol u would evaluate to 0)
    replaced = _replaced(lhs, derivatives)
    if replaced.has(Derivative):
        raise ValueError("only first order derivatives of %s are allowed" % (f,))
    replaced = _replaced(replaced, function)
    if replaced.has(f):
        raise ValueError("only first order derivatives of %s are allowed" % (f,))
    return _Equation(replaced, x, y, u, p, q)


def check_complete_integral(equation: Basic, f: AppliedUndef, solution: Basic) -> bool:
    """Whether ``solution`` (an equation ``f == expression`` or the
    expression) satisfies the partial differential equation.

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols, Eq
    >>> from sympy_extras.solvers.charpit import check_complete_integral
    >>> x, y, a, b = symbols('x y a b')
    >>> u = Function('u')(x, y)
    >>> check_complete_integral(u.diff(x)*u.diff(y) - 1, u, Eq(u, a*x + y/a + b))
    True
    >>> check_complete_integral(u.diff(x)*u.diff(y) - 1, u, a*x + y + b)
    False
    """
    expression = solution.rhs if isinstance(solution, Eq) else solution
    if not isinstance(expression, Expr):
        raise TypeError("an equation or an expression is expected, got %s" % (solution,))
    return _satisfies(_as_symbols(equation, f), expression)


def _satisfies(e: _Equation, expression: Expr) -> bool:
    value = _replaced(_replaced(e.F, {e.p: diff(expression, e.x), e.q: diff(expression, e.y)}), {e.u: expression})
    return simplify(value) == 0


def _first_integral(e: _Equation, a: Symbol, b: Symbol) -> Optional[Expr]:
    """A complete integral through the standard first integrals."""
    F, x, y, u, p, q = e.F, e.x, e.y, e.u, e.p, e.q
    candidates: list[Expr] = []
    # Clairaut: u = p x + q y + g(p, q)
    if _is_clairaut(F, e):
        candidates.append(a*x + b*y + _clairaut_term(F, e, a, b))
    # F(p, q) = 0
    if not F.has(x, y, u):
        for q_value in _solutions(_replaced(F, {p: a}), q):
            candidates.append(a*x + q_value*y + b)
    # F(u, p, q) = 0: q = a p
    if not F.has(x, y) and F.has(u):
        for p_value in _solutions(_replaced(F, {q: a*p}), p):
            if p_value == 0:
                continue
            integral = _antiderivative(1/p_value, u)
            if integral is None:
                continue
            # integral(u) = x + a y + b: solve for u when possible
            for u_value in _solutions(integral - x - a*y - b, u):
                candidates.append(u_value)
    # separable F = A(x, p) - B(y, q)
    parts = _separable(F, e)
    if parts is not None:
        A, B = parts
        for p_value in _solutions(A - a, p):
            for q_value in _solutions(B - a, q):
                if p_value.has(y, q, u) or q_value.has(x, p, u):
                    continue
                first = _antiderivative(p_value, x)
                second = _antiderivative(q_value, y)
                if first is None or second is None:
                    continue
                candidates.append(first + second + b)
    # p = a or q = a as a first integral
    for variable, other in ((p, q), (q, p)):
        derivative = diff(F, x if variable == p else y) + variable*diff(F, u)
        if simplify(derivative) != 0:
            continue
        for other_value in _solutions(_replaced(F, {variable: a}), other):
            p_value, q_value = (a, other_value) if variable == p else (other_value, a)
            solution = _integrate_exact(p_value, q_value, e, b)
            if solution is not None:
                candidates.append(solution)
            else:
                candidates.extend(_mayer(p_value, q_value, e, b))
    for candidate in candidates:
        if _satisfies(e, candidate):
            return candidate
    # Charpit's general method: a first integral of the characteristic
    # system on F = 0 which involves p (or q)
    for candidate in _charpit_candidates(e, a, b):
        if _satisfies(e, candidate):
            return candidate
    # a polynomial first integral of the whole characteristic system (p + q - x/2 for p**2 + x*q = u)
    for candidate in _polynomial_charpit_candidates(e, a, b):
        if _satisfies(e, candidate):
            return candidate
    return None


def _polynomial_charpit_candidates(e: _Equation, a: Symbol, b: Symbol) -> list[Expr]:
    """Complete integrals from the polynomial first integrals `G` of
    degree one or two of Charpit's system in the five variables `x, y, u,
    p, q` (:func:`~sympy_extras.solvers.pde_first_order.polynomial_first_integrals`)
    which involve `p` or `q` and are not functions of `F`: `F = 0` and `G = a`
    solved for `p, q`, and `du = p\\,dx + q\\,dy` integrated (as a total
    differential, by the substitution of :func:`_by_substitution` when `p,
    q` depend on `u`, or by Mayer's method)."""
    from .pde_first_order import polynomial_first_integrals
    F, x, y, u, p, q = e.F, e.x, e.y, e.u, e.p, e.q
    if not _polynomial_in(F, [x, y, u, p, q]):
        return []
    Fp, Fq, Fx, Fy, Fu = diff(F, p), diff(F, q), diff(F, x), diff(F, y), diff(F, u)
    field = [Fp, Fq, p*Fp + q*Fq, -(Fx + p*Fu), -(Fy + q*Fu)]
    candidates: list[Expr] = []
    for degree in (1, 2):
        integrals = attempt(lambda: polynomial_first_integrals(field, [x, y, u, p, q], degree=degree),
                            settings.timeout, native=True)
        for G in integrals or []:
            if not G.has(p, q) or _function_of_F(G, F, e):
                continue
            for eliminated, kept in ((q, p), (p, q)):
                if not F.has(eliminated):
                    continue
                for value in _solutions(F, eliminated):
                    if value.has(eliminated):
                        continue
                    reduced = _replaced(G, {eliminated: value})
                    if not reduced.has(kept):
                        continue
                    for kept_value in _solutions(reduced - a, kept):
                        if kept_value.has(kept):
                            continue
                        other_value = simplify(_replaced(value, {kept: kept_value}))
                        p_value, q_value = (kept_value, other_value) if kept == p else (other_value, kept_value)
                        exact = _integrate_exact(p_value, q_value, e, b)
                        if exact is not None:
                            candidates.append(exact)
                            continue
                        candidates.extend(_by_substitution(p_value, q_value, e, b))
                if candidates:
                    return candidates
    return candidates


def _polynomial_in(F: Expr, variables: list[Symbol]) -> bool:
    try:
        Poly(F, *variables)
    except BasePolynomialError:
        return False
    return True


def _function_of_F(G: Expr, F: Expr, e: _Equation) -> bool:
    """Whether the first integral ``G`` is a function of ``F`` (its
    gradient proportional to that of ``F`` in the five variables): such a
    ``G = a`` says nothing beyond ``F = 0``."""
    from .pde_common import is_zero
    variables = [e.x, e.y, e.u, e.p, e.q]
    gradient_G = [diff(G, v) for v in variables]
    gradient_F = [diff(F, v) for v in variables]
    for i in range(len(variables)):
        for j in range(i + 1, len(variables)):
            if not is_zero(expand(gradient_G[i]*gradient_F[j] - gradient_G[j]*gradient_F[i])):
                return False
    return True


def _by_substitution(P: Expr, Q: Expr, e: _Equation, b: Symbol) -> list[Expr]:
    """The solutions of `du = P\\,dx + Q\\,dy` when `P, Q` depend on `u`
    through a radicand `w = \\alpha u + \\beta(x, y)` (`\\alpha` a constant)
    only and `dw = f(w)\\,(r\\,dx + s\\,dy)` with `r\\,dx + s\\,dy = dg`
    exact: then `\\int dw/f(w) = g(x, y) + b`, solved for `w` (through `w =
    t**d` when `w` occurs in its roots of index `d` only), and `u = (w -
    \\beta)/\\alpha` (candidates: the caller verifies them). For `p**2 + x q =
    u` and the first integral `p + q - x/2 = a`, `w = 4u - x**2 - 4a x` and
    `dw = (\\pm 2\\sqrt{w} - 4a)(dx - dy)`."""
    from math import gcd
    from sympy_extras.core.numbers import ComplexInfinity, Infinity, NaN
    x, y, u = e.x, e.y, e.u
    radicands: list[Expr] = []
    for atom in (P.atoms(Pow) | Q.atoms(Pow)):
        assert isinstance(atom, Pow)
        if atom.base.has(u) and isinstance(atom.exp, Rational) and not isinstance(atom.exp, Integer) \
                and atom.base not in radicands:
            radicands.append(atom.base)
    results: list[Expr] = []
    for phi in radicands:
        alpha = diff(phi, u)
        if alpha.free_symbols or alpha == 0:
            continue
        beta = expand(phi - alpha*u)
        if beta.has(u):
            continue
        w = Dummy('w')
        back: dict[Basic, Basic] = {u: (w - beta)/alpha}
        R = simplify(_replaced(diff(phi, x) + alpha*P, back))
        S = simplify(_replaced(diff(phi, y) + alpha*Q, back))
        # f(w): R at a point where it is finite and depends on w
        f: Optional[Expr] = None
        for point in ((0, 0), (1, 1), (2, 3), (3, 2)):
            at = simplify(_replaced(R, {x: Integer(point[0]), y: Integer(point[1])}))
            if at.has(w) and not at.has(Infinity, ComplexInfinity, NaN) and at != 0:
                f = at
                break
        if f is None:
            continue
        r, s = simplify(R/f), simplify(S/f)
        if r.has(w) or s.has(w) or simplify(diff(r, y) - diff(s, x)) != 0:
            continue
        first = _antiderivative(r, x)
        if first is None:
            continue
        second = _antiderivative(simplify(s - diff(first, y)), y)
        H = _antiderivative(1/f, w)
        if second is None or H is None:
            continue
        g = first + second
        index = 1
        for atom in H.atoms(Pow):
            assert isinstance(atom, Pow)
            if atom.base == w and isinstance(atom.exp, Rational):
                index = index*atom.exp.q//gcd(index, atom.exp.q)
        t = Dummy('t', positive=True)
        relation = _replaced(H, {w: t**index}) - g - b if index > 1 else H - g - b
        variable = t if index > 1 else w
        for value in _solutions(relation, variable):
            if value.has(variable):
                continue
            w_value = value**index if index > 1 else value
            found = expand((w_value - beta)/alpha)
            results.extend(_with_plain_constant(found, e, b))
    return results


def _with_plain_constant(found: Expr, e: _Equation, b: Symbol) -> list[Expr]:
    """``found``, preceded by the same solution with the argument `z =
    C(b) e^{\\alpha x + \\beta y}` of each Lambert function written
    `b e^{\\alpha x + \\beta y}` (the constant `C(b)` is arbitrary with `b`;
    `-\\sqrt{e^{b/a} e^{x/a} e^{-y/a}}/(2 a e)` becomes `b e^{(x - y)/(2 a)}`) when
    that is a solution too (checked here)."""
    from sympy_extras.functions.elementary.exponential import LambertW, exp, lambertw
    x, y = e.x, e.y
    rule: dict[Basic, Basic] = {}
    for atom in found.atoms(LambertW):
        assert isinstance(atom, LambertW)
        z = atom.args[0]
        assert isinstance(z, Expr)
        if not z.has(b) or not z.has(x, y):
            continue
        rates = [simplify(diff(z, v)/z) for v in (x, y)]
        if any(r.has(x, y, b) for r in rates):
            return [found]
        rule[atom] = lambertw(b*exp(expand(rates[0]*x + rates[1]*y)))
    if not rule:
        return [found]
    plain = expand(_replaced(found, rule))
    return [plain, found] if _satisfies(e, plain) else [found]


def _charpit_candidates(e: _Equation, a: Symbol, b: Symbol) -> list[Expr]:
    """Complete integrals from a first integral `G` of Charpit's system
    with ``q`` (or ``p``) eliminated by `F = 0`: `G = a` and `F = 0` solved
    for `p, q`, and `du = p\\,dx + q\\,dy` integrated (as a total
    differential, or by Mayer's method when `p, q` depend on `u`)."""
    from .pde_first_order import some_first_integrals
    F, x, y, u, p, q = e.F, e.x, e.y, e.u, e.p, e.q
    Fp, Fq, Fx, Fy, Fu = diff(F, p), diff(F, q), diff(F, x), diff(F, y), diff(F, u)
    field = [Fp, Fq, p*Fp + q*Fq, -(Fx + p*Fu), -(Fy + q*Fu)]
    coordinates = [x, y, u, p, q]
    candidates: list[Expr] = []
    for eliminated, kept in ((q, p), (p, q)):
        if not F.has(eliminated):
            continue
        for value in _solutions(F, eliminated):
            if value.has(eliminated):
                continue
            rule: dict[Basic, Basic] = {eliminated: value}
            index = coordinates.index(eliminated)
            reduced = [_replaced(f, rule) for i, f in enumerate(field) if i != index]
            variables = [c for i, c in enumerate(coordinates) if i != index]
            integrals = attempt(lambda: some_first_integrals(reduced, variables, stop_after=2), settings.timeout,
                                native=True)
            for G in integrals or []:
                if not G.has(kept):
                    continue
                for kept_value in _solutions(G - a, kept):
                    if kept_value.has(kept):
                        continue
                    other_value = simplify(_replaced(value, {kept: kept_value}))
                    p_value, q_value = (kept_value, other_value) if kept == p else (other_value, kept_value)
                    exact = _integrate_exact(p_value, q_value, e, b)
                    if exact is not None:
                        candidates.append(exact)
                        continue
                    candidates.extend(_mayer(p_value, q_value, e, b))
            if candidates:
                return candidates
    return candidates


def _free_of(e: Expr, x: Symbol) -> Optional[Expr]:
    """``e`` written without ``x`` when its derivative in ``x`` is proved
    zero (its value at the first of ``x = 1, 2, 3`` where it is finite),
    ``None`` otherwise."""
    from sympy_extras.core.numbers import ComplexInfinity, NaN
    from .pde_common import is_zero
    if not is_zero(diff(e, x)):
        return None
    for point in (1, 2, 3):
        value = simplify(_replaced(e, {x: Integer(point)}))
        if not value.has(ComplexInfinity, NaN):
            return value
    return None


def _mayer(P: Expr, Q: Expr, e: _Equation, b: Symbol) -> list[Expr]:
    """The solutions of the completely integrable `du = P\\,dx + Q\\,dy` by
    Mayer's method: `du/dx = P` with `y` a parameter gives `u = \\phi(x, y,
    C)`, and `C(y)` solves `\\phi_y + \\phi_C C' = Q`, an ordinary differential
    equation in `y` when the integrability holds (candidates: the caller
    verifies them)."""
    from sympy_extras.core.function import Function
    from ._names import is_constant_name
    from .dsolve import dsolve
    x, y, u = e.x, e.y, e.u
    U = Function('U_')(x)
    found = attempt(lambda: dsolve(Eq(diff(U, x), _replaced(P, {u: U})), U), settings.timeout, native=True)
    results: list[Expr] = []
    for solution in found or []:
        if solution.lhs != U or solution.rhs.has(U):
            continue
        constants = [c for c in solution.rhs.free_symbols if is_constant_name(c.name) and c not in e.F.free_symbols]
        if len(constants) != 1:
            continue
        # (the constant renamed: the second solution has a C1 of its own)
        C = Dummy('K')
        phi = _replaced(solution.rhs, {constants[0]: C})
        derivative = diff(phi, C)
        if derivative == 0:
            continue
        rate = simplify((_replaced(Q, {u: phi}) - diff(phi, y))/derivative)
        if rate.has(x):
            # (free of x though not so written, sqrt((C - a - x + x)/y)): its
            # value at a point where it is defined (the candidate is verified)
            rate_found = _free_of(rate, x)
            if rate_found is None:
                continue
            rate = rate_found
        Cy = Function('C_')(y)
        # (the powers of products split as well, sqrt((C - a)/y) as sqrt(C - a)*sqrt(1/y): not an identity
        # everywhere, a way to a separable equation; the candidate is verified)
        rates = [rate]
        split = expand_power_base(rate, force=True)
        if split != rate:
            rates.append(split)
        for r in rates:
            ode = Eq(diff(Cy, y), _replaced(r, {C: Cy}))
            solved = attempt(lambda: dsolve(ode, Cy), settings.timeout, native=True)
            for c_solution in solved or []:
                values: list[Expr] = []
                if c_solution.lhs == Cy and not c_solution.rhs.has(Cy):
                    values = [c_solution.rhs]
                else:
                    Z = Dummy('Z')
                    implicit = _replaced(c_solution.lhs - c_solution.rhs, {Cy: Z})
                    if not implicit.has(Cy):
                        values = [v for v in _solutions(implicit, Z) if not v.has(Z)]
                for value in values:
                    new = [k for k in value.free_symbols if is_constant_name(k.name) and k not in e.F.free_symbols]
                    if len(new) != 1:
                        continue
                    results.append(_replaced(phi, {C: _replaced(value, {new[0]: b})}))
            if results:
                break
    return results


def _integrate_exact(p_value: Expr, q_value: Expr, e: _Equation, b: Symbol) -> Optional[Expr]:
    """``u`` with ``du = p dx + q dy`` when ``p, q`` do not depend on
    ``u`` (a total differential)."""
    x, y, u = e.x, e.y, e.u
    if p_value.has(u) or q_value.has(u):
        return None
    if simplify(diff(p_value, y) - diff(q_value, x)) != 0:
        return None
    first = _antiderivative(p_value, x)
    if first is None:
        return None
    rest = simplify(q_value - diff(first, y))
    second = _antiderivative(rest, y)
    if second is None:
        return None
    return first + second + b


def _antiderivative(e: Expr, x: Symbol) -> Optional[Expr]:
    """An antiderivative of ``e`` in ``x``, ``None`` when none is found:
    term by term for a sum of terms ``c*x**n`` (``c`` free of ``x``, ``n``
    rational), from the native
    :func:`~sympy_extras.integrals.indefinite.closed_antiderivative`
    otherwise (the generic antiderivative: a complete integral is generic
    in its constants, and it is checked by substitution)."""
    native = _power_antiderivative(e, x)
    if native is not None:
        return native
    from sympy_extras.integrals.indefinite import closed_antiderivative
    return closed_antiderivative(e, x)


def _power_antiderivative(e: Expr, x: Symbol) -> Optional[Expr]:
    """``e`` integrated term by term when it is a sum of terms ``c*x**n``
    (``c`` free of ``x``, ``n`` rational), ``None`` otherwise."""
    if not e.has(x):
        return mul(e, x)
    # the constant factor stays out, as with SymPy's integrate: SymPy's
    # solve finds no root of a*log(u) + log(u) - 1 (it does of
    # (a + 1)*log(u) - 1)
    constant, e = e.as_independent(x, as_Add=False)
    expanded = expand(e)
    pieces: list[Expr] = []
    for term in (expanded.args if isinstance(expanded, Add) else (expanded,)):
        assert isinstance(term, Expr)
        c, dependent = term.as_independent(x, as_Add=False)
        n = Fraction(0)
        for factor in (dependent.args if isinstance(dependent, Mul) else (dependent,)):
            if factor == x:
                n += 1
            elif isinstance(factor, Pow) and factor.base == x and isinstance(factor.exp, Rational):
                n += Fraction(factor.exp.p, factor.exp.q)
            elif not (isinstance(factor, Integer) and factor.p == 1):
                return None
        if n == -1:
            pieces.append(mul(c, log(x)))
        else:
            m = Rational(n.numerator + n.denominator, n.denominator)
            pieces.append(mul(c, pow(x, m), pow(m, Integer(-1))))
    return mul(constant, add(*pieces))


def _solutions(expression: Expr, variable: Symbol) -> list[Expr]:
    """The solutions of ``expression = 0`` for ``variable``: the roots of
    the numerator when it is a polynomial in ``variable`` whose roots are
    all found, the native port of SymPy's ``solve`` otherwise."""
    native = attempt(lambda: _polynomial_solutions(expression, variable), settings.timeout, native=True)
    if native is not None:
        return native
    # (the variable once, under one to one functions: its only real root, at once; the native solve took
    # a minute and a half on log(u)*sqrt(a**2 + 1) = x + a*y + b)
    from .pde_common import isolated_root
    single = isolated_root(expression, variable, injective=True)
    if single is not None and not single.has(variable):
        return [single]
    from .solvers import solve_equation
    # (candidates: a root which holds under a condition on the parameters is tried as it is, the
    # complete integral made of it is verified)
    return attempt(lambda: solve_equation(expression, variable, cases=False), settings.timeout, native=True) or []


def _polynomial_solutions(expression: Expr, variable: Symbol) -> Optional[list[Expr]]:
    """The roots (simplified when there are at most two, in the order of
    SymPy's ``solve``) of the numerator of ``expression`` which do not
    cancel its denominator, when the numerator is a polynomial in
    ``variable`` with all its roots found; ``None`` otherwise."""
    numerator, denominator = fraction(together(expression))
    if not numerator.has(variable):
        return None
    try:
        polynomial = Poly(numerator, variable)
    except BasePolynomialError:
        return None
    if polynomial.degree() < 1 or any(c.has(variable) for c in polynomial.all_coeffs()):
        return None
    found = roots(polynomial)
    if not isinstance(found, dict) or sum(found.values()) != polynomial.degree():
        return None
    values: list[Expr] = []
    for root in found:
        assert isinstance(root, Expr)
        if denominator.has(variable) and simplify(_replaced(denominator, {variable: root})) == 0:
            continue
        # as SymPy's solve: more than two roots are not simplified
        value = simplify(root) if len(found) <= 2 else root
        if value not in values:
            values.append(value)
    return sorted(values, key=default_sort_key)


def _is_clairaut(F: Expr, e: _Equation) -> bool:
    x, y, u, p, q = e.x, e.y, e.u, e.p, e.q
    linear = expand(F)
    coefficient = diff(linear, u)
    return (not coefficient.free_symbols & {x, y, u, p, q} and simplify(diff(linear, x) + coefficient*p) == 0
            and simplify(diff(linear, y) + coefficient*q) == 0 and coefficient != 0)


def _clairaut_term(F: Expr, e: _Equation, a: Symbol, b: Symbol) -> Expr:
    """``f(a, b)`` with ``F = c*(u - p x - q y - f(p, q))``."""
    x, y, u, p, q = e.x, e.y, e.u, e.p, e.q
    c = diff(expand(F), u)
    rest = expand(F/c - u + p*x + q*y)
    return -_replaced(rest, {p: a, q: b})


def _separable(F: Expr, e: _Equation) -> Optional[tuple[Expr, Expr]]:
    """``(A(x, p), B(y, q))`` with ``F = A - B``."""
    x, y, u, p, q = e.x, e.y, e.u, e.p, e.q
    if F.has(u):
        return None
    A_terms: list[Expr] = []
    B_terms: list[Expr] = []
    expanded = expand(F)
    for term in (expanded.args if isinstance(expanded, Add) else (expanded,)):
        assert isinstance(term, Expr)
        if not term.has(y, q):
            A_terms.append(term)
        elif not term.has(x, p):
            B_terms.append(-term)
        else:
            return None
    if not A_terms or not B_terms:
        return None
    return add(*A_terms), add(*B_terms)


def complete_integral(equation: Basic, f: AppliedUndef, constants: tuple[Symbol, Symbol] = (Symbol('a'), Symbol('b'))
                      ) -> Optional[Eq]:
    """A complete integral ``Eq(f, phi(x, y, a, b))`` of a first order
    partial differential equation in ``f(x, y)`` (an expression, ``= 0``,
    or an equation), or ``None``.

    A complete integral which needs Lambert's function is written with its
    principal branch, the constant factor of its argument taken as ``b``
    (``p**2 + x*q = u``; the branch ``-1`` gives another complete
    integral, not returned: docs/conventions.md, "Complete integrals with
    Lambert's function").

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols, Eq
    >>> from sympy_extras.solvers.charpit import complete_integral
    >>> x, y = symbols('x y')
    >>> u = Function('u')(x, y)
    >>> p, q = u.diff(x), u.diff(y)
    >>> complete_integral(p*q - 1, u)
    Eq(u(x, y), a*x + b + y/a)
    >>> complete_integral(Eq(u, p*x + q*y + p*q), u)
    Eq(u(x, y), a*b + a*x + b*y)
    >>> complete_integral(p**2 + q**2 - 1, u)
    Eq(u(x, y), a*x + b - y*sqrt(1 - a**2))
    >>> complete_integral(p**2 - q, u)
    Eq(u(x, y), a**2*y + a*x + b)

    A constant whose name occurs in the equation gets another one:

    >>> complete_integral(p*q - symbols('a'), u)
    Eq(u(x, y), a*y/a1 + a1*x + b)
    """
    e = _as_symbols(equation, f)
    # (a symbol of the equation is no constant of the solution: a*u_x + u_y
    # = 0 has a parameter a)
    taken = names_in([equation, f])
    first = constants[0] if constants[0].name not in taken else Symbol(free_name(constants[0].name, taken))
    taken.add(first.name)
    second = constants[1] if constants[1].name not in taken else Symbol(free_name(constants[1].name, taken))
    a, b = first, second
    solution = _first_integral(e, a, b)
    if solution is None:
        return None
    # common factors taken out (Charpit's method gives (a**2 + 1)*(a*y + b + x)**2/(-2*a**2 - 2)**2 for
    # p**2 + q**2 = u, which is (a*y + b + x)**2/(4*(a**2 + 1))); the value is the same
    return Eq(f, factor_terms(solution))
