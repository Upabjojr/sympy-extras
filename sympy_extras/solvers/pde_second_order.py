"""Second order partial differential equations: classification, canonical
forms and general solutions in two variables.

An equation `A u_{xx} + B u_{xy} + C u_{yy} + \\Phi(x, y, u, u_x, u_y) = 0`
is *hyperbolic* where the discriminant `\\Delta = B^2 - 4AC` is positive,
*parabolic* where it vanishes and *elliptic* where it is negative
(:func:`classify_pde`; the regions are simplified by the native quantifier
elimination over the reals, so that `u_{xx} + x u_{yy}` is elliptic for
`x > 0`, parabolic on `x = 0` and hyperbolic for `x < 0`). In `n`
variables with constant coefficients the type is that of the signature of
the symmetric matrix of the principal part, counted exactly by Descartes'
rule of signs on its characteristic polynomial (whose roots are real).

The *canonical form* (:func:`canonical_form`) comes from the
characteristics, the first integrals `\\xi, \\eta` of
`A\\,dy^2 - B\\,dx\\,dy + C\\,dx^2 = 0`, that is `dy/dx = (B \\pm
\\sqrt{\\Delta})/(2A)`:

* hyperbolic: `v_{\\xi\\eta} + \\ldots = 0` with the two families;
* parabolic: `v_{\\eta\\eta} + \\ldots = 0` with the one family `\\xi` and
  `\\eta = x` (or `y`);
* elliptic: `v_{\\alpha\\alpha} + v_{\\beta\\beta} + \\ldots = 0` with `\\alpha,
  \\beta` the real and imaginary parts of a complex first integral, for
  constant coefficients;

computed by the chain rule and written in the new variables when the
change of variables is inverted (verified by substitution); otherwise the
coefficients stay in `x, y` (``inverted`` is false). See Zauderer,
*Partial differential equations of applied mathematics*, ch. 3, and
Tikhonov–Samarskii, ch. I.

*General solutions* (:func:`pdsolve_second_order`) of linear hyperbolic
equations come from the Laplace invariants of the canonical form
`v_{\\xi\\eta} + a v_\\xi + b v_\\eta + c v = 0`: when `h = a_\\xi + ab - c`
vanishes the operator is `(\\partial_\\xi + b)(\\partial_\\eta + a)`, when `k
= b_\\eta + ab - c` vanishes it is `(\\partial_\\eta + a)(\\partial_\\xi + b)`,
and the equation is integrated twice (Darboux, *Leçons sur la théorie
générale des surfaces* II, ch. II; Forsyth, *Theory of differential
equations* VI). The integral of an arbitrary function is an arbitrary
function only when the factor under it depends on the variable of
integration alone: otherwise nothing is returned. A parabolic canonical
form without `v_\\xi` is an ordinary differential equation in `\\eta` whose
constants become arbitrary functions of `\\xi`. Every general solution is
verified by substitution in the given equation.

The module imports no SymPy: the characteristics are integrated by
:func:`~sympy_extras.solvers.pde_first_order.first_integrals`, the
conditions simplified by :func:`~sympy_extras.assumptions.refine.simplify`
(quantifier elimination), the ordinary differential equations solved by
the native :func:`~sympy_extras.solvers.dsolve.dsolve`.
"""
from __future__ import annotations

from typing import Final, Optional, Sequence

from sympy_extras._timeout import attempt
from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef, Derivative, Function, UndefinedFunction, diff, expand
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import I, Integer
from sympy_extras.core.power import pow
from sympy_extras.core.relational import Eq, Gt, Lt
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import exp
from sympy_extras.core.power import sqrt
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, factor_list
from sympy_extras.settings import settings
from sympy_extras.simplify.simplify import simplify

from ._names import free_name, names_in
from .pde_common import JetEquation, arbitrary_functions, as_zero, check_explicit, replaced

__all__ = ['Classification', 'classify_pde', 'CanonicalForm', 'canonical_form', 'pdsolve_second_order']


def _simplified(e: Expr) -> Expr:
    result = attempt(lambda: simplify(e), settings.timeout, native=True)
    return result if result is not None else e


class Classification:
    """The type of a second order equation.

    Attributes
    ==========

    discriminant : Expr or None
        `B^2 - 4AC` for two variables (``None`` in more).
    regions : list of (str, Boolean)
        The types (``'hyperbolic'``, ``'parabolic'``, ``'elliptic'``, and
        in more variables ``'ultrahyperbolic'`` and ``'degenerate'``) with
        the conditions where the equation has them; the conditions which
        cannot hold are left out.
    """

    def __init__(self, discriminant: Optional[Expr], regions: list[tuple[str, Boolean]]) -> None:
        self.discriminant: Final[Optional[Expr]] = discriminant
        self.regions: Final[list[tuple[str, Boolean]]] = regions

    def __repr__(self) -> str:
        return 'Classification(%s)' % ', '.join('%s: %s' % (k, c) for k, c in self.regions)

    def kind(self) -> Optional[str]:
        """The type when it is the same everywhere, else ``None``."""
        if len(self.regions) == 1 and isinstance(self.regions[0][1], BooleanTrue):
            return self.regions[0][0]
        return None


class _SecondOrder:
    """The principal part `A, B, C` (two variables) or the symmetric matrix
    (more) and the rest of a second order equation."""

    def __init__(self, jet: JetEquation, matrix: list[list[Expr]], rest: Expr) -> None:
        self.jet: Final[JetEquation] = jet
        self.matrix: Final[list[list[Expr]]] = matrix
        self.rest: Final[Expr] = rest


def _second_order(equation: Basic, u: AppliedUndef) -> Optional[_SecondOrder]:
    """The equation as `\\sum a_{ij} u_{x_i x_j} + \\Phi` with `\\Phi` free of
    the second derivatives (``None`` for another equation)."""
    jet = JetEquation(equation, u)
    if jet.order != 2:
        return None
    n = len(jet.variables)
    E = jet.expression
    second = {index: s for index, s in jet.jets.items() if sum(index) == 2}
    matrix: list[list[Expr]] = [[Integer(0)]*n for _ in range(n)]
    for index, s in second.items():
        c = diff(E, s)
        if c.has(*second.values()):
            return None
        positions = [i for i, m in enumerate(index) for _ in range(m)]
        i, j = positions
        if i == j:
            matrix[i][i] = c
        else:
            matrix[i][j] = c/2
            matrix[j][i] = c/2
    rest = replaced(E, {s: Integer(0) for s in second.values()})
    return _SecondOrder(jet, matrix, rest)


def _back(e: Expr, jet: JetEquation) -> Expr:
    """An expression of the coefficients with ``u`` and its first
    derivatives written back."""
    return jet.back(e)


def _condition(relation: Boolean) -> Boolean:
    """A condition simplified over the reals (by quantifier elimination
    when it is polynomial; as it is otherwise)."""
    from sympy_extras.assumptions.refine import simplify as simplify_assuming
    from sympy_extras.sets import Reals
    result = attempt(lambda: simplify_assuming(relation, domain=Reals), settings.timeout, native=True)
    return result if isinstance(result, Boolean) else relation


def classify_pde(equation: Basic, u: AppliedUndef) -> Classification:
    """The type of a second order equation, by regions in two variables
    (the coefficients may depend on the variables; with ``u`` or its first
    derivatives in them, the conditions are on the solution), and for
    constant coefficients in more variables.

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.solvers.pde_second_order import classify_pde
    >>> x, y, z, t = symbols('x y z t')
    >>> u = Function('u')(x, y)
    >>> classify_pde(u.diff(x, 2) + x*u.diff(y, 2), u)
    Classification(hyperbolic: x < 0, parabolic: Eq(x, 0), elliptic: x > 0)
    >>> print(classify_pde(u.diff(x, 2) + 4*u.diff(x, y) + 4*u.diff(y, 2) + u.diff(x), u).kind())
    parabolic
    >>> v = Function('v')(x, y, z, t)
    >>> print(classify_pde(v.diff(t, 2) - v.diff(x, 2) - v.diff(y, 2) - v.diff(z, 2), v).kind())
    hyperbolic
    """
    parts = _second_order(equation, u)
    if parts is None:
        raise ValueError("a second order equation linear in the second derivatives is expected")
    jet = parts.jet
    M = parts.matrix
    n = len(jet.variables)
    if n == 2:
        A, B, C = M[0][0], 2*M[0][1], M[1][1]
        delta = _simplified(expand(B**2 - 4*A*C))
        regions: list[tuple[str, Boolean]] = []
        for kind, relation in (('hyperbolic', Gt(delta, 0)), ('parabolic', Eq(delta, 0)),
                               ('elliptic', Lt(delta, 0))):
            condition = _condition(relation)
            if isinstance(condition, BooleanFalse):
                continue
            regions.append((kind, _back_boolean(condition, jet)))
        return Classification(_back(delta, jet), regions)
    if any(e.free_symbols for row in M for e in row):
        raise NotImplementedError("the classification in more than two variables needs constant coefficients")
    return Classification(None, [(_signature_type(M), BooleanTrue())])


def _back_boolean(condition: Boolean, jet: JetEquation) -> Boolean:
    rule: dict[Basic, Basic] = {}
    for index, s in jet.jets.items():
        if sum(index) == 0:
            rule[s] = jet.u
        else:
            counts = [(v, m) for v, m in zip(jet.variables, index) if m]
            rule[s] = Derivative(jet.u, *counts)
    result = condition._xreplace_evaluated(rule) if rule else condition
    return result if isinstance(result, Boolean) else condition


def _signature_type(M: list[list[Expr]]) -> str:
    """The type of a constant symmetric matrix from its signature: the
    numbers of positive, negative and zero eigenvalues by Descartes' rule
    of signs (exact for a polynomial with real roots only)."""
    n = len(M)
    lam = Dummy('lambda')
    rows: list[list[Expr]] = [[M[i][j] - (lam if i == j else Integer(0)) for j in range(n)] for i in range(n)]
    from sympy_extras.matrices.dense import ExprMatrix
    p = Poly(expand(ExprMatrix.from_rows(rows).det()), lam)
    coefficients = p.all_coeffs()
    zero = 0
    while coefficients and coefficients[-1] == 0:
        coefficients.pop()
        zero += 1
    positive = _sign_changes(coefficients)
    negative = _sign_changes([c*(-1)**(len(coefficients) - 1 - i) for i, c in enumerate(coefficients)])
    if zero == 0:
        if positive == n or negative == n:
            return 'elliptic'
        if positive == 1 or negative == 1:
            return 'hyperbolic'
        return 'ultrahyperbolic'
    if zero == 1 and (positive == n - 1 or negative == n - 1):
        return 'parabolic'
    return 'degenerate'


def _sign_changes(coefficients: Sequence[Expr]) -> int:
    signs: list[int] = []
    for c in coefficients:
        if c == 0:
            continue
        if c.is_positive:
            signs.append(1)
        elif c.is_negative:
            signs.append(-1)
        else:
            raise NotImplementedError("the sign of %s is not known" % (c,))
    return sum(1 for a, b in zip(signs, signs[1:]) if a != b)


# ---------------------------------------------------------------------------
# canonical forms

class CanonicalForm:
    """A second order equation in two variables in canonical form.

    Attributes
    ==========

    kind : str
        ``'hyperbolic'``, ``'parabolic'`` or ``'elliptic'``.
    xi, eta : Expr
        The new variables in terms of the old ones.
    variables : tuple of Symbol
        The symbols standing for ``xi`` and ``eta``.
    v : AppliedUndef
        The unknown in the new variables.
    equation : Expr
        The equation (``= 0``) in ``v``, divided by the coefficient of its
        leading term (`v_{\\xi\\eta}`, `v_{\\eta\\eta}`, `v_{\\xi\\xi}`).
    inverted : bool
        Whether the coefficients are written in the new variables (the
        change of variables was inverted); in `x, y` otherwise.
    """

    def __init__(self, kind: str, xi: Expr, eta: Expr, variables: tuple[Symbol, Symbol], v: AppliedUndef,
                 equation: Expr, inverted: bool) -> None:
        self.kind: Final[str] = kind
        self.xi: Final[Expr] = xi
        self.eta: Final[Expr] = eta
        self.variables: Final[tuple[Symbol, Symbol]] = variables
        self.v: Final[AppliedUndef] = v
        self.equation: Final[Expr] = equation
        self.inverted: Final[bool] = inverted

    def __repr__(self) -> str:
        return 'CanonicalForm(%s, xi=%s, eta=%s, %s)' % (self.kind, self.xi, self.eta, self.equation)


def _square_root(delta: Expr) -> Expr:
    """A square root of ``delta`` (either sign: both are used), the square
    factors taken out."""
    found = attempt(lambda: factor_list(delta), settings.timeout, native=True)
    if found is None:
        return sqrt(delta)
    c, factors = found
    outside: list[Expr] = []
    inside: list[Expr] = [c]
    for f, m in factors:
        assert isinstance(m, Integer)
        outside.append(pow(f, Integer(m.p // 2)))
        if m.p % 2:
            inside.append(f)
    return mul(*outside)*sqrt(mul(*inside))


def _characteristic(slope: Expr, x: Symbol, y: Symbol) -> Optional[Expr]:
    """A first integral of `dy/dx = slope`."""
    from .pde_first_order import first_integrals
    found = first_integrals([Integer(1), slope], [x, y])
    if not found:
        return None
    return found[0]


def _characteristics(A: Expr, B: Expr, C: Expr, delta: Expr, kind: str, x: Symbol, y: Symbol
                     ) -> Optional[tuple[Expr, Expr]]:
    """The new variables of the canonical form."""
    if kind == 'hyperbolic':
        if A == 0 and C == 0:
            return x, y
        root = _square_root(delta)
        if A != 0:
            first = _characteristic(_simplified((B + root)/(2*A)), x, y)
            second = _characteristic(_simplified((B - root)/(2*A)), x, y)
        else:
            # A = 0: dx/dy = (B +- B)/(2C): x = const and dx/dy = B/C
            first = x
            other = _characteristic(_simplified(B/C), y, x)
            second = other
        if first is None or second is None:
            return None
        return first, second
    if kind == 'parabolic':
        if A != 0:
            xi = _characteristic(_simplified(B/(2*A)), x, y)
        elif C != 0:
            xi = _characteristic(_simplified(B/(2*C)), y, x)
        else:
            return None
        if xi is None:
            return None
        eta: Expr = x if diff(xi, y) != 0 else y
        return xi, eta
    # elliptic, constant coefficients: the real and imaginary parts of a
    # complex linear first integral
    if any(e.free_symbols & {x, y} for e in (A, B, C)) or A == 0:
        return None
    lam = _simplified((B + I*sqrt(-delta))/(2*A))
    re, im = _simplified((lam + lam.conjugate())/2), _simplified((lam - lam.conjugate())/(2*I))
    return expand(y - re*x), expand(-im*x)


def _transformed(parts: _SecondOrder, xi: Expr, eta: Expr, V: dict[tuple[int, int], Dummy]) -> Expr:
    """The equation with `u(x, y) = v(\\xi, \\eta)`, by the chain rule, in the
    symbols ``V`` of `v` and its derivatives (coefficients in `x, y`)."""
    jet = parts.jet
    x, y = jet.variables
    xi_x, xi_y, eta_x, eta_y = diff(xi, x), diff(xi, y), diff(eta, x), diff(eta, y)
    v, v1, v2 = V[(0, 0)], V[(1, 0)], V[(0, 1)]
    v11, v12, v22 = V[(2, 0)], V[(1, 1)], V[(0, 2)]
    values: dict[tuple[int, int], Expr] = {
        (0, 0): v,
        (1, 0): v1*xi_x + v2*eta_x,
        (0, 1): v1*xi_y + v2*eta_y,
        (2, 0): v11*xi_x**2 + 2*v12*xi_x*eta_x + v22*eta_x**2 + v1*diff(xi, x, 2) + v2*diff(eta, x, 2),
        (1, 1): v11*xi_x*xi_y + v12*(xi_x*eta_y + xi_y*eta_x) + v22*eta_x*eta_y + v1*diff(xi, x, y)
        + v2*diff(eta, x, y),
        (0, 2): v11*xi_y**2 + 2*v12*xi_y*eta_y + v22*eta_y**2 + v1*diff(xi, y, 2) + v2*diff(eta, y, 2),
    }
    rule: dict[Basic, Basic] = {}
    for index, s in jet.jets.items():
        rule[s] = values[(index[0], index[1])]
    return expand(replaced(jet.expression, rule))


def _inverse(xi: Expr, eta: Expr, x: Symbol, y: Symbol, s: Symbol, w: Symbol
             ) -> Optional[dict[Basic, Basic]]:
    """`x, y` in terms of `\\xi = s, \\eta = w`, verified (``None`` when not
    found within the time limit)."""
    seconds = settings.timeout
    found = attempt(lambda: _inverse_search(xi, eta, x, y, s, w), seconds, native=True)
    return found


def _linear_in(e: Expr, v: Symbol) -> bool:
    d = diff(e, v)
    return d != 0 and not d.has(v)


def _inverse_search(xi: Expr, eta: Expr, x: Symbol, y: Symbol, s: Symbol, w: Symbol
                    ) -> Optional[dict[Basic, Basic]]:
    from .pde_first_order import _solve_for
    # (the variable in which xi is linear first: its root is immediate)
    orders = [(y, x), (x, y)]
    orders.sort(key=lambda pair: not _linear_in(xi, pair[0]))
    for target, other in orders:
        for first in _solve_for(xi - s, target, settings.timeout, one=True):
            if first.has(target):
                continue
            reduced = _simplified(replaced(eta, {target: first}))
            for second in _solve_for(reduced - w, other, settings.timeout, one=True):
                if second.has(other) or second.has(target):
                    continue
                values: dict[Basic, Basic] = {other: second, target: replaced(first, {other: second})}
                if _simplified(replaced(xi, values) - s) == 0 and _simplified(replaced(eta, values) - w) == 0:
                    return values
    return None


def _default_kind(classification: Classification) -> str:
    """The type of the equation, or of its open region when the other
    one is the parabolic set `\\Delta = 0` (lower dimensional: `\\Delta` is
    not identically zero when it has another type somewhere); a
    ``ValueError`` when it is hyperbolic somewhere and elliptic elsewhere."""
    kinds = [k for k, _ in classification.regions]
    open_kinds = [k for k in kinds if k != 'parabolic']
    if len(open_kinds) == 1:
        return open_kinds[0]
    if not open_kinds and kinds:
        return 'parabolic'
    raise ValueError("the equation is hyperbolic and elliptic in different regions: give the kind of the region")


def canonical_form(equation: Basic, u: AppliedUndef, kind: Optional[str] = None,
                   names: tuple[str, str] = ('xi', 'eta')) -> CanonicalForm:
    """The canonical form of a second order equation in two variables,
    linear in the second derivatives, of one type (``kind``: for
    coefficients depending on the variables, the type of the region of
    interest). By default it is the type of the equation, or of its open
    region when the other one is the set where it is parabolic
    (`x^2 u_{xx} - y^2 u_{yy}` is hyperbolic off the axes); a
    ``ValueError`` when it is hyperbolic in one region and elliptic in
    another (Tricomi's `y u_{xx} + u_{yy}`), where the kind must be given.

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.solvers.pde_second_order import canonical_form
    >>> x, y = symbols('x y')
    >>> u = Function('u')(x, y)
    >>> c = canonical_form(u.diff(x, 2) - 2*u.diff(x, y) - 3*u.diff(y, 2) + u.diff(y), u)
    >>> c.kind, c.xi, c.eta
    ('hyperbolic', -x + y, 3*x + y)
    >>> c.equation
    -Derivative(v(xi, eta), eta)/16 - Derivative(v(xi, eta), xi)/16 + Derivative(v(xi, eta), xi, eta)
    >>> c = canonical_form(x**2*u.diff(x, 2) - y**2*u.diff(y, 2), u)
    >>> c.xi, c.eta, c.equation
    (y/x, x*y, Derivative(v(xi, eta), xi, eta) - Derivative(v(xi, eta), xi)/(2*eta))
    """
    parts = _second_order(equation, u)
    if parts is None or len(parts.jet.variables) != 2:
        raise ValueError("a second order equation in two variables, linear in the second derivatives, is expected")
    jet = parts.jet
    x, y = jet.variables
    M = parts.matrix
    A, B, C = M[0][0], _simplified(2*M[0][1]), M[1][1]
    if any(e.has(*jet.jets.values()) for e in (A, B, C)):
        raise NotImplementedError("the coefficients of the second derivatives depend on the unknown")
    delta = _simplified(expand(B**2 - 4*A*C))
    if kind is None:
        kind = _default_kind(classify_pde(equation, u))
    if kind not in ('hyperbolic', 'parabolic', 'elliptic'):
        raise ValueError("unknown kind %s" % kind)
    new = _characteristics(A, B, C, delta, kind, x, y)
    if new is None:
        raise NotImplementedError("the characteristics of %s are not integrated" % (as_zero(equation),))
    xi, eta = new
    taken = names_in([as_zero(equation), u])
    s, w = Symbol(free_name(names[0], taken)), Symbol(free_name(names[1], taken))
    taken |= {s.name, w.name}
    v = Function(free_name('v', taken))(s, w)
    V = {index: Dummy('v%d%d' % index) for index in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))}
    transformed = _transformed(parts, xi, eta, V)
    leading = {'hyperbolic': V[(1, 1)], 'parabolic': V[(0, 2)], 'elliptic': V[(2, 0)]}[kind]
    lead = diff(transformed, leading)
    if lead == 0:
        raise NotImplementedError("the leading coefficient of the canonical form vanishes")
    inverse = _inverse(xi, eta, x, y, s, w)
    terms: list[Expr] = []
    try:
        poly = Poly(transformed, *V.values())
    except BasePolynomialError:
        poly = None
    if poly is None or poly.total_degree() > 1:
        # (a nonlinear lower order part: divided as a whole)
        normalized = _simplified(transformed/lead)
        if inverse is not None:
            normalized = _simplified(replaced(normalized, inverse))
        terms = [normalized]
    else:
        constant = replaced(transformed, {d: Integer(0) for d in V.values()})
        for d in list(V.values()) + [None]:
            c = diff(transformed, d) if d is not None else constant
            c = _simplified(c/lead)
            if inverse is not None:
                c = _simplified(replaced(c, inverse))
            if c != 0:
                terms.append(c*d if d is not None else c)
    canonical = add(*terms)
    derivative_of: dict[Basic, Basic] = {
        V[(0, 0)]: v, V[(1, 0)]: Derivative(v, s), V[(0, 1)]: Derivative(v, w),
        V[(2, 0)]: Derivative(v, (s, 2)), V[(1, 1)]: Derivative(v, s, w), V[(0, 2)]: Derivative(v, (w, 2)),
    }
    return CanonicalForm(kind, xi, eta, (s, w), v, replaced(canonical, derivative_of), inverse is not None)


# ---------------------------------------------------------------------------
# general solutions

def _closed(e: Expr, v: Symbol) -> Optional[Expr]:
    """An antiderivative in closed form."""
    from sympy_extras.integrals.indefinite import closed_antiderivative
    if not e.has(v):
        return e*v
    return attempt(lambda: closed_antiderivative(e, v), settings.timeout, native=True)


def _separated(e: Expr, s: Symbol, w: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``e = P(s) Q(w)`` (``None`` when it does not factor so)."""
    e = _simplified(e)
    if not e.has(w):
        return e, Integer(1)
    if not e.has(s):
        return Integer(1), e
    at = Integer(1)
    P = _simplified(e/replaced(e, {s: at})) if replaced(e, {s: at}) != 0 else None
    if P is None or P.has(w):
        return None
    Q = _simplified(e/P)
    if Q.has(s):
        return None
    return P, Q


def _laplace_solution(a: Expr, b: Expr, g: Expr, s: Symbol, w: Symbol, F: UndefinedFunction, G: UndefinedFunction,
                      ) -> Optional[Expr]:
    """The general solution of `(\\partial_s + b)(\\partial_w + a) v = g`."""
    # w1 = v_w + a v solves (d_s + b) w1 = g
    B = _closed(b, s)
    A = _closed(a, w)
    if B is None or A is None:
        return None
    # w1 = exp(-B) (int g exp(B) ds + G(w))
    if g != 0:
        inner = _closed(_simplified(g*exp(B)), s)
        if inner is None:
            return None
    else:
        inner = Integer(0)
    # v = exp(-A) (int w1 exp(A) dw + F(s)): the arbitrary part
    # int G(w) exp(A - B) dw is an arbitrary function when exp(A - B)
    # separates as P(s) Q(w)
    split = _separated(_simplified(exp(A - B)), s, w)
    if split is None:
        return None
    P, _ = split
    particular: Expr = Integer(0)
    if inner != 0:
        integrand = _simplified(exp(-B)*inner*exp(A))
        found = _closed(integrand, w)
        if found is None:
            return None
        particular = found
    return _simplified(exp(-A))*(particular + P*G(w) + F(s))


def pdsolve_second_order(equation: Basic, u: AppliedUndef) -> list[Eq]:
    """The general solution of a linear second order equation in two
    variables (with variable coefficients) when its canonical form is
    factorable (a Laplace invariant zero) or, parabolic, an ordinary
    differential equation in one of the variables; ``[]`` otherwise.

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.solvers.pde_second_order import pdsolve_second_order
    >>> x, y = symbols('x y')
    >>> u = Function('u')(x, y)
    >>> pdsolve_second_order(x**2*u.diff(x, 2) - y**2*u.diff(y, 2), u)
    [Eq(u(x, y), sqrt(x*y)*(F(y/x) + G(x*y)))]
    """
    parts = _second_order(equation, u)
    if parts is None or len(parts.jet.variables) != 2:
        return []
    jet = parts.jet
    x, y = jet.variables
    if any(diff(e, d, 2) != 0 for e in [jet.expression] for d in jet.jets.values()):
        return []
    if any(diff(jet.expression, d).has(*jet.jets.values()) for d in jet.jets.values()):
        return []
    classification = classify_pde(equation, u)
    kinds = [k for k, c in classification.regions]
    results: list[Eq] = []
    for kind in ('hyperbolic', 'parabolic'):
        if kind not in kinds:
            continue
        try:
            form = canonical_form(equation, u, kind)
        except (NotImplementedError, ValueError):
            continue
        if not form.inverted:
            continue
        solution = _solve_canonical(form, equation, u)
        if solution is None:
            continue
        back = replaced(solution, {form.variables[0]: form.xi, form.variables[1]: form.eta})
        back = _tidy(back)
        if check_explicit(equation, u, back):
            results.append(Eq(u, back))
            break
    return results


def _tidy(e: Expr) -> Expr:
    return _simplified(e)


def _solve_canonical(form: CanonicalForm, equation: Basic, u: AppliedUndef) -> Optional[Expr]:
    s, w = form.variables
    v = form.v
    jet = JetEquation(form.equation, v)
    E = jet.expression
    taken = names_in([as_zero(equation), u, form.equation])
    F, G = arbitrary_functions(taken, 2)
    coefficient: dict[tuple[int, int], Expr] = {}
    for index, d in jet.jets.items():
        coefficient[(index[0], index[1])] = diff(E, d)
    rest = replaced(E, {d: Integer(0) for d in jet.jets.values()})
    a = coefficient.get((1, 0), Integer(0))
    b = coefficient.get((0, 1), Integer(0))
    c = coefficient.get((0, 0), Integer(0))
    g = -rest
    if form.kind == 'hyperbolic':
        h = _simplified(diff(a, s) + a*b - c)
        if h == 0:
            return _laplace_solution(a, b, g, s, w, F, G)
        k = _simplified(diff(b, w) + a*b - c)
        if k == 0:
            # (d_w + a)(d_s + b): the roles of the variables exchanged
            return _laplace_solution(b, a, g, w, s, G, F)
        return None
    if form.kind == 'parabolic':
        if a != 0 or coefficient.get((2, 0), Integer(0)) != 0 or coefficient.get((1, 1), Integer(0)) != 0:
            return None
        # an ordinary differential equation in w, s a parameter
        from .dsolve import dsolve
        Y = Function(free_name('Y', taken))(w)
        ode = _ode_in(form, Y, s, w)
        solutions = attempt(lambda: dsolve(ode, Y), settings.timeout, native=True)
        if not solutions:
            return None
        for solution in solutions:
            if solution.lhs != Y or solution.rhs.has(Y):
                continue
            from ._names import is_constant_name
            constants = sorted((q for q in solution.rhs.free_symbols if is_constant_name(q.name)),
                               key=lambda q: q.name)
            if len(constants) != 2:
                continue
            return replaced(solution.rhs, {constants[0]: F(s), constants[1]: G(s)})
        return None
    return None


def _ode_in(form: CanonicalForm, Y: AppliedUndef, s: Symbol, w: Symbol) -> Expr:
    """The canonical form as an ordinary differential equation in ``w``."""
    v = form.v
    rule: dict[Basic, Basic] = {}
    for d in form.equation.atoms(Derivative):
        if isinstance(d, Derivative) and d.expr == v:
            order = sum(m for q, m in d.variable_count if q == w)
            rule[d] = diff(Y, w, order)
    rule[v] = Y
    return replaced(form.equation, rule)

