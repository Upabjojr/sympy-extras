r"""
Exponentials and tangents over an algebraic base: the Risch algorithm in
the towers `E(\theta_1, \ldots, \theta_r)` of exponentials (and of one
tangent) of algebraic functions over the function field `E = C(x, y)` of
an algebraic curve, `y` a primitive element of the radicals of the
integrand: `x e^{\sqrt{x^3 + 1}}`, `e^{\sqrt x}/\sqrt{x^3 + 1}`,
`e^{x^{1/3} + \sqrt x}`, `\sin(\sqrt{x^3 + 1})`, `\tan(\sqrt{x^3 + 1})`.

**The exponential case.** Let the integrand be

.. math::

    f = a_0 + \sum_{V} a_V e^{V},

a finite sum over pairwise distinct exponents `V \in E` which are not
constant (products of the exponentials of the integrand, their arguments
algebraic functions written in the radicals of `E`), with coefficients
`a_V, a_0 \in E`. A nonconstant `V \in E` gives a monomial `e^V` over
`E`: if `n\,DV = Dv/v` for an integer `n \ne 0` and `v \in E`, the
differential `n\,dV` would have simple poles only, while `dV` has a pole
of order two or more at every pole of `V` (an exact differential has no
residue) and `V` has a pole somewhere; so `e^V` is transcendental over
`E` and adds no constant ([Bronstein]_ Theorem 5.1.2; [Risch]_). The same
holds for every `\mathbb{Z}`-combination of exponents which is not
constant, so the exponentials generate a tower `E(e^{w_1}, \ldots,
e^{w_r})` of hyperexponential monomials (`w` a basis of the module of the
exponents modulo the constants), in which `f` is a Laurent polynomial. By
Liouville's theorem and the structure of the integrals of Laurent
polynomials in a hyperexponential monomial ([Bronstein]_ section 5.9, the
theorem behind ``IntegrateHyperexponentialPolynomial``, applied from the
top of the tower down), **`\int f` is elementary if and only if every
Risch differential equation**

.. math::

    D b_V + (D V)\, b_V = a_V

**has a solution `b_V \in E`, and `\int a_0` is elementary over `E`**;
then `\int f = \sum_V b_V e^V + \int a_0`. Exponents which differ by a
nonzero constant `c` (a rational number here) are kept apart: their
coefficients are multiplied by `e^c`, and the numbers `e^c` for distinct
rational `c` are linearly independent over the algebraic numbers
(Lindemann–Weierstrass), so the equation of the component splits into
one equation per exponent, with coefficients in `E`. The solution `b_V`
is unique: the homogeneous equation has the solutions `c e^{-V}`, none
algebraic.

**The Risch differential equation on the curve.** Let `v = V` and `\nu_P`
the order at a place `P` of `E` (ramification index `e_P`). Written with
differentials the equation is `db + b\,dv = a\,dx`, and `dv` has order
`\ge 0` at the places where `v` is regular and `\le -2` at its poles. At a
finite place where `v` is regular, a pole of order `m` of `b` gives
`\nu_P(db) = -m - 1 < \nu_P(b\,dv)`, so that `\nu_P(b) \ge \min(0,
\nu_P(a) + e_P)`; at a pole of `v`, `\nu_P(b\,dv) < \nu_P(db)`, so that
`\nu_P(b) = \nu_P(a) + \nu_P(dx) - \nu_P(dv) \ge \nu_P(a) + e_P + 1`.
Hence `Q b` is integral for `Q = \gcd(d_a, d_a')`, `d_a` the denominator
of `a` in an integral basis. Above `x = \infty`, `\nu_P(dx) = -e_P - 1`
and the same comparison gives `\nu_P(b) \ge \min(0, \nu_P(a) - e_P)`:
the pole order of `b` at infinity (in units of the degree in `x`) is at
most `M = \max(0, k_a + 1)`, `k_a` that of `a`. In an integral basis `w`
normal at infinity with pole orders `k_i`
(:meth:`~sympy_extras.polys.functionfields.FunctionField.normal_basis`),
every solution is therefore

.. math::

    b = \frac{1}{Q} \sum_i B_i w_i, \qquad \deg B_i \le M + \deg Q - k_i,

and the equation is a linear system over the constants for the
coefficients of the polynomials `B_i` (no cancellation case: `dv` never
has a simple pole). No solution of the system proves that `\int f` is not
elementary. This is the Risch differential equation on an algebraic curve
of [Risch]_ and [Davenport]_ in the special case where the coefficient is
an exact differential, for which the bounds are explicit.

**The tangent case.** For `\theta = \tan V`, `V \in E` nonconstant
(`D\theta = DV (1 + \theta^2)`; a monomial over `E` by the same argument
with `2\sqrt{-1}\,n\,dV = dv/v`, [Bronstein]_ Theorem 5.10.1), a
polynomial `p = \sum_{i \le m} a_i \theta^i` with `a_i \in E` is reduced
by the polynomial reduction of [Bronstein]_ section 5.4 (`\deg_\theta
D\theta = 2`: the term `a_m \theta^{m-1}/((m - 1) DV)` removes the leading
term, no differential equation) to `r_1 \theta + r_0`; by the theorem
behind ``IntegrateHypertangentPolynomial`` ([Bronstein]_ section 5.10)
the integral is elementary only if `c = r_1/(2 DV)` is a constant, and
then `\int p = q + c \log(1 + \theta^2) + \int r_0`, `r_0 \in E`.
A proper part `N/(1 + \theta^2)^m` (the only special polynomial is `1 +
\theta^2`: `\cos^2 V = 1/(1 + \tan^2 V)`) is reduced as in
``IntegrateHypertangentReduced`` ([Bronstein]_ section 5.10): the
coefficient `\alpha = N(\sqrt{-1})/(2\sqrt{-1})^j` of `(\theta -
\sqrt{-1})^{-j}` can only come from `D(c\,(\theta - \sqrt{-1})^{-j})`,
whose coefficient is `Dc - 2\sqrt{-1}\,j\,DV c` (the logarithm of `\theta \mp
\sqrt{-1}` has no pole there), so the integral is elementary only if each
equation `Dc - 2\sqrt{-1}\,j\,(DV) c = \alpha` has a solution in
`E(\sqrt{-1})`, `j = m, \ldots, 1`; the solution and its conjugate
remove the poles at both roots. **Other denominators** in `\theta`
(`\cot V = 1/\theta`, `1/(1 + \tan V)`) are normal (coprime to their
derivative and to `1 + \theta^2`): the partial fractions against the
special part, then the Hermite reduction of [Bronstein]_ section 5.3
(Mack's linear version) in `E[\theta]`, leave a simple part `a/d`, `d`
squarefree; by the residue criterion (Rothstein, Trager; [Bronstein]_
Theorem 5.6.1, ``ResidueReduce``) its integral is elementary only if the
roots of `R(z) = \operatorname{res}_\theta(d, a - z\,Dd) \in E[z]` are
constants, and then it is `\sum_{R(\alpha) = 0} \alpha \log \gcd(d, a
- \alpha Dd)` plus the integral of a polynomial of degree one, which goes
to the polynomial part. `R` is interpolated from its values at `z = 0,
\ldots, \deg d` (resultants over the field `E` by the Euclidean
algorithm); roots which are constant but not rational are not written
(``None``).

**A tangent with exponentials.** For real exponents `W`, `e^W` is a
monomial over `E(\theta)`, `\theta = \tan V` (`W - 2\sqrt{-1}\,rV`
is not constant), so that the theorem above holds over `E(\theta)`: each
`Db + W'b = a_W` needs a solution `b \in E(\theta)`. For `a_W` a
polynomial in `\theta` the solutions are polynomials of degree `\deg
a_W - 1` (or in `E` when `a_W \in E`; none when `\deg a_W = 1`): the
coefficient of `\theta^k` of `Db + W'b` is `b_k' + W'b_k + (k + 1) V'
b_{k+1} + (k - 1) V' b_{k-1}`, which gives `b_n, \ldots, b_1` without
solving anything, one condition, and one Risch differential equation on
the curve for `b_0` ([Bronstein]_ section 6.5, the polynomial case over a
hypertangent monomial). The coefficient without exponential is a rational
function of `\theta`, integrated as above.

**Logarithms in the coefficients.** Logarithms `t_i = \log u_i` of
rational functions `u_i` whose orders at the irreducible factors are
linearly independent are independent primitive monomials over `E`
(Kolchin–Ostrowski, with traces down to `\mathbb{Q}(x)`), and `e^W` stays
a monomial over `E(t_1, \ldots, t_k)`; for coefficients `a_W` polynomial
in the `t_i` the solutions of `Db + W'b = a_W` are polynomials of total
degree at most that of `a_W`, each coefficient `b_\beta` (from the top
degree down) the solution of a Risch differential equation on the curve
with the right-hand side `a_\beta - \sum_i (\beta_i + 1) Dt_i
b_{\beta + e_i}`. The coefficient without exponential, a polynomial in
logarithms over the curve, goes to :func:`~.risch.risch_integrate_separate`.

**Parameters.** With symbolic parameters `a, b, \ldots` the field of
constants is `C = \mathbb{Q}(a, b, \ldots)` (the curve of
:class:`~sympy_extras.integrals.curves_parametric.ParametricIntegrand`),
and the theorem holds over it (a solution with constants algebraic over
`C` gives one over `C`: the equations are linear over `C`). The answers
are for generic values of the parameters, as in the Risch algorithm and
on the curves with parameters: the elementary part is an antiderivative
where it is defined, and a verdict *not elementary* holds for all values
but those where a polynomial in the parameters vanishes
(`e^{a\sqrt{x^3 + 1}}` is `1` at `a = 0`). Real exponentials only
(``exp``, ``sinh``, ``cosh``), without tangents or logarithms.

**Sines and cosines** of algebraic functions are written through
`e^{\pm \sqrt{-1}\, V}`, with the constants `\mathbb{Q}(\sqrt{-1})`; for a
real integrand the coefficients of conjugate exponents are conjugate and
the answer is written back with `\cos` and `\sin`.

**Radicals hidden in transcendental functions.** `e^{q L(u)}` for a
rational `q`, `u` algebraic and `L` one of `\operatorname{atanh}`,
`\operatorname{acoth}` is an algebraic function (`e^{2 L(u)}` is `(1 +
u)/(1 - u)`, `(u + 1)/(u - 1)`), which the differential extension of
:mod:`.risch` refuses ("Cannot integrate over algebraic extensions").
With one `L(u)`, `u` rational, the integrand is a rational function of `x`
and of `w = e^{2 L(u)/n}`, a root of `y^n = R`, `R = e^{2 L(u)}`: it is
integrated with the principal root `R^{1/n}` in the place of `w`, and when
`y^n - R` is irreducible over `\overline{\mathbb{Q}}(x)` the two are
conjugate, so that the answer (rational in `x` and the root, with
logarithms and arc tangents) holds with `w`, written back in its place
(`\int e^{\operatorname{atanh}(x)/2} dx` is written with
`e^{\operatorname{atanh}(x)/2}`). Otherwise `e^{q L(u)}` is the product
`(1 + v)^{q/2} (1 - v)^{-q/2}` of principal powers (`v = u`, or `1/u` for
``acoth``), the same function at every point. `\tan(k \arctan(u)/2)`,
`k` odd, is a rational function of `\tan(\arctan(u)/2) = u/(1 + \sqrt{1 +
u^2})` and `e^{\sqrt{-1}\,k \arctan u} = ((1 + \sqrt{-1}\,u)/\sqrt{1 +
u^2})^k`, both off the cuts of the arc tangent.

**The component `a_0`** (and the remainders `r_0`) is a purely algebraic
integrand, which :func:`~.risch.risch_integrate_separate` integrates (the
changes of variable of :mod:`.algebraic`, Trager's algorithm of
:mod:`sympy_extras.integrals.curves` and :mod:`sympy_extras.integrals.trager`).

The answers are exact: `b_V` is checked to solve its equation in `E`, and
an element of `E` written in the radicals of the integrand is the same
function, the radicals being principal roots on which the derivation of
`E` acts as the derivative does. A ``NonElementaryIntegral`` in the
result holds the components proved not elementary (the theorem above).
What is not done (``None``, the caller then raises
``NotImplementedError``): constants other than rational numbers (and
`\sqrt{-1}` from the trigonometric functions), parameters with sines,
cosines, tangents or logarithms, exponentials
inside radicals or of transcendental functions, logarithms of algebraic
functions which are not rational, or dependent, or in the denominators,
denominators which are not monomials in the exponentials, residues of the
tangent which are constant but not rational, a tangent together with
sines and cosines, with another tangent, or with exponentials whose
coefficients have denominators in it, and several constant exponents of
which two or more are not elementary.

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import exp, sqrt, tan
>>> from sympy_extras.integrals.risch.algebraic_exponential import integrate_algebraic_exponential
>>> x = symbols('x')
>>> integrate_algebraic_exponential(3*x**2*exp(sqrt(x**3 + 1))/(2*sqrt(x**3 + 1)), x)
(exp(sqrt(x**3 + 1)), 0)
>>> integrate_algebraic_exponential(x*exp(sqrt(x**3 + 1)), x)
(0, Integral(x*exp(sqrt(x**3 + 1)), x))

References
==========

.. [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
   Functions*, 2nd edition, Springer, 2005, sections 5.1 (Liouville's
   theorem, monomials), 5.4 (polynomial reduction), 5.9
   (hyperexponential case) and 5.10 (hypertangent case).
.. [Risch] R. H. Risch, *The problem of integration in finite terms*,
   Trans. AMS 139 (1969), 167–189; *The solution of the problem of
   integration in finite terms*, Bull. AMS 76 (1970), 605–608.
.. [Davenport] J. H. Davenport, *The Risch differential equation
   problem*, SIAM J. Comput. 15 (1986), 903–918; *On the Integration of
   Algebraic Functions*, LNCS 102, Springer, 1981.
"""
from __future__ import annotations

from fractions import Fraction
from math import gcd, lcm
from typing import Callable, Final, Literal, Optional, TypeVar

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import expand, expand_trig
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Exp1, I, ImaginaryUnit, Integer, Rational
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
from sympy_extras.functions.elementary.hyperbolic import Acoth, Atanh, Cosh, Sinh, cosh, sinh
from sympy_extras.functions.elementary.trigonometric import Atan, Cos, Cot, Sin, Tan, cos, cot, sin, tan
from sympy_extras.integrals.curves_parametric import Constant, ParametricIntegrand
from sympy_extras.polys import densebasic
from sympy_extras.polys.domains.algebraicfield import AlgebraicField
from sympy_extras.polys.domains.domain import Domain
from sympy_extras.polys.domains.fractionfield import FracElement
from sympy_extras.polys.domains.rationalfield import QQ
from sympy_extras.polys.domains.sparsefractionfield import SparseFractionField
from sympy_extras.polys.functionfields import Element, FunctionField
from sympy_extras.polys.polytools import cancel
from sympy_extras.polys.puiseux import RATIONALS, Number
from sympy_extras.simplify.radsimp import fraction
from .risch import NonElementaryIntegral, risch_integrate_separate, unique_dummy

__all__ = ['integrate_algebraic_exponential', 'solve_rde_on_curve', 'GAUSSIAN_RATIONALS']

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)

#: where :func:`integrate_algebraic_exponential` is called from
Stage = Literal['first', 'last', 'any']

#: the field `\mathbb{Q}(\sqrt{-1})` of the constants of the trigonometric
#: integrands
GAUSSIAN_RATIONALS: Final[AlgebraicField] = AlgebraicField([Fraction(1), Fraction(0), Fraction(1)], I)

#: a polynomial in `x` over a number field, highest degree first
KPoly = list[Number]

#: the elements of the field of constants of a function field
T = TypeVar('T')

#: an element of `K(x)`
Fraction_ = FracElement[Number]


def _xrep(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    """``xreplace`` with the rebuilt nodes evaluated."""
    return as_expr(e._xreplace_evaluated(rule))


# The Risch differential equation on the curve

def _degree(p: list[T]) -> int:
    return densebasic.dup_degree(p)


def _coefficient(p: list[T], k: int, K: Domain[T]) -> T:
    """The coefficient of `x^k` of the dense polynomial ``p``."""
    n = len(p) - 1
    return p[n - k] if 0 <= k <= n else K.zero


def solve_rde_on_curve(E: FunctionField[T], basis: list[Element[T]], orders: list[int],
                       g: Element[T], a: Element[T]) -> Optional[Element[T]]:
    r"""The solution `b \in E` of `b' + g b = a`, where `g = v'` for a
    nonconstant `v \in E`, or ``None`` when there is none (then `a e^v`
    has no elementary integral).

    ``basis`` is an integral basis of ``E`` normal at infinity with the
    pole orders ``orders`` there; the solutions lie in the space of the
    bounds of the module docstring, where the equation is a linear system
    over the constants (a number field, or a field of rational functions
    of parameters). ``NotImplementedError`` when the solution of the
    system does not solve the equation (an internal inconsistency).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.polys.functionfields import function_field
    >>> from sympy_extras.polys.puiseux import RATIONALS
    >>> from sympy_extras.integrals.risch.algebraic_exponential import solve_rde_on_curve
    >>> x, y = symbols('x y')
    >>> E = function_field(y**2 - x, x, y, RATIONALS)
    >>> basis = E.normal_basis()
    >>> orders = E.pole_orders_at_infinity(basis)
    >>> v = E.element(y)
    >>> solve_rde_on_curve(E, basis, orders, v.derivative(), E.one())  # (2 sqrt(x) - 2) exp(sqrt(x))
    Element(2*y - 2)
    >>> solve_rde_on_curve(E, basis, orders, E.element(x).derivative(), E.element(y)) is None
    True
    """
    if a.is_zero():
        return E.zero()
    K = E.K
    R = E.R
    Kx = E.Kx
    n = E.n
    coordinates = E.coordinates(a, basis)
    d_a = R.one
    for c in coordinates:
        if c.numer:
            d_a = R.lcm(d_a, c.denom)
    # the poles of Q b are bounded by those of a less one: Q = gcd(d_a, d_a')
    Q = R.gcd(d_a, R.diff(d_a))
    degree_Q = _degree(Q)
    # the pole order of a at infinity by the normality of the basis
    k_a = max(_degree(R.exquo(R.mul(c.numer, d_a), c.denom)) + k
              for c, k in zip(coordinates, orders) if c.numer) - _degree(d_a)
    M = max(0, k_a + 1)
    # the columns: x^j w_i / Q, j <= M + deg Q - k_i
    columns: list[tuple[int, int]] = []
    for i, k in enumerate(orders):
        for j in range(M + degree_Q - k + 1):
            columns.append((i, j))
    if not columns:
        return None
    Q2 = R.mul(Q, Q)
    dQ = R.diff(Q)
    # L(w_i)/Q = (w_i' + g w_i)/Q and w_i, by their coordinates in the powers of Y
    used = sorted({i for i, _ in columns})
    U: dict[int, list[FracElement[T]]] = {}
    W: dict[int, list[FracElement[T]]] = {}
    inverse_Q = Kx.new(R.one, Q)
    for i in used:
        w = basis[i]
        U[i] = list((w.derivative() + g * w).scaled(inverse_Q).coefficients)
        W[i] = list(w.coefficients)
    x_poly: list[T] = [K.one, K.zero]
    rows: list[list[T]] = []
    a_coefficients = a.coefficients
    for l in range(n):
        # the common denominator of the coordinate l of every column and of a
        common = R.one
        for i in used:
            if U[i][l].numer:
                common = R.lcm(common, U[i][l].denom)
            if W[i][l].numer:
                common = R.lcm(common, R.mul(W[i][l].denom, Q2))
        if a_coefficients[l].numer:
            common = R.lcm(common, a_coefficients[l].denom)
        numerators: list[list[T]] = []
        for i, j in columns:
            u = U[i][l]
            w_l = W[i][l]
            total: list[T] = R.zero
            power = R.pow(x_poly, j)
            if u.numer:
                total = R.add(total, R.mul(power, R.mul(u.numer, R.exquo(common, u.denom))))
            if w_l.numer:
                # D(x^j/Q) = (j x^(j-1) Q - x^j Q')/Q^2
                derivative = R.mul(power, R.neg(dQ))
                if j:
                    derivative = R.add(derivative, R.mul(R.mul(R.pow(x_poly, j - 1), R.from_int(j)), Q))
                scale = R.exquo(common, R.mul(w_l.denom, Q2))
                total = R.add(total, R.mul(derivative, R.mul(w_l.numer, scale)))
            numerators.append(total)
        rhs: list[T] = R.zero
        if a_coefficients[l].numer:
            rhs = R.mul(a_coefficients[l].numer, R.exquo(common, a_coefficients[l].denom))
        top = max([_degree(p) for p in numerators] + [_degree(rhs)])
        for k in range(top + 1):
            row = [_coefficient(p, k, K) for p in numerators] + [K.neg(_coefficient(rhs, k, K))]
            if any(not K.is_zero(c) for c in row):
                rows.append(row)
    size = len(columns)
    kernel = K.nullspace(rows, size + 1)
    solution: Optional[list[T]] = None
    for vector in kernel:
        if not K.is_zero(vector[size]):
            scale_ = K.invert(vector[size])
            solution = [K.mul(c, scale_) for c in vector[:size]]
            break
    if solution is None:
        return None
    b = E.zero()
    for (i, j), value in zip(columns, solution):
        if not K.is_zero(value):
            b = b + basis[i].scaled(Kx.new(R.mul([value], R.pow(x_poly, j)), Q))
    if not (b.derivative() + g * b - a).is_zero():
        raise NotImplementedError("the solution of the linear system does not solve the differential equation")
    return b


# The function field of the radicals

def _rewrite_radical(expr: Expr, base: Expr, symbol: Symbol, q: int) -> Expr:
    """``expr`` with every power ``base**(p/r)`` replaced by
    ``symbol**(p*q/r)`` (the generator ``symbol`` standing for
    ``base**(1/q)``)."""
    rule: dict[Basic, Basic] = {}
    for node in expr.atoms(Pow):
        if isinstance(node, Pow) and node.base == base and isinstance(node.exp, Rational):
            rule[node] = pow(symbol, Integer(node.exp.p * q // node.exp.q))
    return _xrep(expr, rule) if rule else expr


def _lifted(p: list[Fraction]) -> KPoly:
    """A polynomial over the plain rationals as one over a number field."""
    return [[c] if c else [] for c in p]


class _Field:
    """The function field `E` of the radicals of the integrand over the
    constants ``K`` (the rationals, or `\\mathbb{Q}(\\sqrt{-1})`), with an
    integral basis normal at infinity: the expressions in `x` and the
    radicals (free of `\\sqrt{-1}`) as elements, the elements as
    expressions in the same radicals. ``ValueError`` when the radicals
    have no such field (dependent radicals, other constants)."""

    def __init__(self, radicals: Expr, x: Symbol, K: AlgebraicField, same: Optional[_Field] = None) -> None:
        from sympy_extras.integrals.curves import AlgebraicIntegrand
        integrand = AlgebraicIntegrand(radicals, x) if same is None else same.integrand
        plain = integrand.field
        self.integrand: Final[AlgebraicIntegrand] = integrand
        self.K: Final[AlgebraicField] = K
        self.E: Final[FunctionField[Number]] = plain if K is RATIONALS else \
            FunctionField(plain.curve, plain.x, plain.y, K)
        orders: list[int]
        lifted: list[Element[Number]]
        if same is not None:
            # the basis of the same curve over other constants
            orders = same.orders
            lifted = [Element(self.E, list(w.coefficients)) for w in same.basis]
        else:
            # the basis computed over the plain rationals (the arithmetic on
            # lists of one rational is slower) and lifted
            rational: FunctionField[Fraction] = FunctionField(
                [[c[0] if c else Fraction(0) for c in p] for p in plain.curve], plain.x, plain.y, QQ)
            basis = rational.normal_basis()
            orders = rational.pole_orders_at_infinity(basis)
            lifted = [Element(self.E, [FracElement(_lifted(c.numer), _lifted(c.denom)) for c in w.coefficients])
                      for w in basis]
        self.orders: Final[list[int]] = orders
        self.basis: Final[list[Element[Number]]] = lifted

    def over(self, K: AlgebraicField) -> _Field:
        """The same curve over the constants ``K`` (a field containing those
        of this one)."""
        return self if K is self.K else _Field(self.integrand.original, self.integrand.x, K, self)

    def embed(self, e: Element[Number]) -> Element[Number]:
        """An element of the field over the rationals in ``E`` (the
        rationals are elements of every number field as they are)."""
        return e if e.field is self.E else Element(self.E, list(e.coefficients))

    def element(self, expr: Expr) -> Element[Number]:
        """The element of an expression rational in `x` and the radicals."""
        rewritten = expr
        for g in self.integrand.generators:
            rewritten = _rewrite_radical(rewritten, g.base, g.symbol, g.q)
        return self.embed(self.integrand.to_field(rewritten))

    def constant(self, c: Number) -> Element[Number]:
        return Element(self.E, [self.E.Kx.from_ring([c] if not self.K.is_zero(c) else [])])

    def expr(self, e: Element[Number]) -> Expr:
        """The element written in the radicals of the integrand."""
        Kx = self.E.Kx
        unit = Kx.from_ring(self.E.unit)
        coordinates: list[Fraction_] = []
        scale = Kx.one
        for c in e.coefficients:
            coordinates.append(Kx.mul(c, scale))
            scale = Kx.mul(scale, unit)
        theta: Expr = I if self.K is GAUSSIAN_RATIONALS else _ZERO
        return self.integrand.radicals_expr(coordinates, self.K, theta)

    def is_constant(self, e: Element[Number]) -> bool:
        return e.derivative().is_zero()

    def constant_value(self, e: Element[Number]) -> Number:
        """The value of a constant element."""
        c = e.coefficients[0]
        return c.numer[0] if c.numer else self.K.zero


def _real_expr(field: _Field, e: Element[Number]) -> Optional[Expr]:
    """The expression of a real element (``None`` when it is not real)."""
    if field.K is RATIONALS:
        return field.expr(e)
    re, im = _real_imaginary(e)
    return field.expr(re) if im.is_zero() else None


def _conjugate_number(c: Number) -> Number:
    """The complex conjugate of an element `a \\sqrt{-1} + b` of
    `\\mathbb{Q}(\\sqrt{-1})`."""
    return [-c[0], c[1]] if len(c) == 2 else list(c)


def _conjugate(e: Element[Number]) -> Element[Number]:
    """The complex conjugate of an element over `\\mathbb{Q}(\\sqrt{-1})`
    (of a curve over the rationals)."""
    return Element(e.field, [FracElement([_conjugate_number(a) for a in c.numer],
                                         [_conjugate_number(a) for a in c.denom]) for c in e.coefficients])


def _real_imaginary(e: Element[Number]) -> tuple[Element[Number], Element[Number]]:
    """The real and imaginary parts of an element over `\\mathbb{Q}(\\sqrt{-1})`."""
    Kx = e.field.Kx
    conjugate = _conjugate(e)
    half = Kx.from_ring([[Fraction(1, 2)]])
    minus_half_i = Kx.from_ring([[Fraction(-1, 2), Fraction(0)]])
    return (e + conjugate).scaled(half), (e - conjugate).scaled(minus_half_i)


# The integrand as a Laurent polynomial in exponentials

class _Exponential:
    """The exponential `e^{a + \\sqrt{-1}\\,b}` a symbol of the expanded
    integrand stands for (``b`` zero for a real exponential), with ``atom``
    the function as the result writes it; ``hyperbolic`` when the integrand
    has it through ``sinh`` and ``cosh`` only (the result is then written
    with them)."""

    __slots__ = ('symbol', 'real', 'imaginary', 'atom', 'hyperbolic')

    def __init__(self, symbol: Symbol, real: Expr, imaginary: Expr, atom: Expr, hyperbolic: bool) -> None:
        self.symbol: Final[Symbol] = symbol
        self.real: Final[Expr] = real
        self.imaginary: Final[Expr] = imaginary
        self.atom: Final[Expr] = atom
        self.hyperbolic: bool = hyperbolic


class _Group:
    """The coefficient of one product of powers of the exponentials, by its
    real and imaginary parts (expressions in `x` and the radicals)."""

    __slots__ = ('vector', 'real', 'imaginary')

    def __init__(self, vector: tuple[int, ...], real: Expr, imaginary: Expr) -> None:
        self.vector: Final[tuple[int, ...]] = vector
        self.real: Final[Expr] = real
        self.imaginary: Final[Expr] = imaginary


#: a Laurent polynomial in the symbols of the exponentials: the coefficient
#: of each vector of exponents
Laurent = dict[tuple[int, ...], Expr]


def _times(a: Laurent, b: Laurent) -> Laurent:
    product: Laurent = {}
    for u, c in a.items():
        for v, d in b.items():
            key = tuple(i + j for i, j in zip(u, v))
            term = mul(c, d)
            product[key] = add(product[key], term) if key in product else term
    return product


def _laurent(e: Expr, index: dict[Symbol, int]) -> Optional[Laurent]:
    """``e`` as a Laurent polynomial in the symbols of ``index`` with
    coefficients free of them, without expanding the coefficients (``None``
    when it is not one: a symbol in a denominator which is not a monomial,
    or under a function or a radical)."""
    m = len(index)
    zero = (0,) * m
    if not any(e.has(s) for s in index):
        return {zero: e}
    if isinstance(e, Symbol) and e in index:
        return {tuple(1 if j == index[e] else 0 for j in range(m)): _ONE}
    if isinstance(e, Add):
        total: Laurent = {}
        for a in e.args:
            part = _laurent(as_expr(a), index)
            if part is None:
                return None
            for key, c in part.items():
                total[key] = add(total[key], c) if key in total else c
        return total
    if isinstance(e, Mul):
        product: Laurent = {zero: _ONE}
        for a in e.args:
            part = _laurent(as_expr(a), index)
            if part is None:
                return None
            product = _times(product, part)
        return product
    if isinstance(e, Pow) and isinstance(e.exp, Integer):
        base = _laurent(e.base, index)
        if base is None:
            return None
        k = e.exp.p
        if k < 0:
            if len(base) != 1:
                return None
            ((vector, c),) = base.items()
            return {tuple(k * i for i in vector): pow(c, Integer(k))}
        result: Laurent = {zero: _ONE}
        for _ in range(k):
            result = _times(result, base)
        return result
    return None


def _complex_parts(e: Expr) -> Optional[tuple[Expr, Expr]]:
    """``(a, b)`` with ``e == a + I*b``, ``a`` and ``b`` free of ``I``
    (``None`` when ``I`` is not a factor of the terms of the expansion)."""
    real: list[Expr] = []
    imaginary: list[Expr] = []
    for term in Add.make_args(expand(e)):
        factors = Mul.make_args(term)
        units = [a for a in factors if isinstance(a, ImaginaryUnit)]
        rest = [a for a in factors if not isinstance(a, ImaginaryUnit)]
        if any(a.has(I) for a in rest) or len(units) > 1:
            return None
        (imaginary if units else real).append(mul(*rest))
    return add(*real), add(*imaginary)


def _radicals_of(f: Expr, x: Symbol) -> list[Expr]:
    """The roots ``g**(p/q)`` (``q > 1``, ``g`` depending on ``x``) of ``f``."""
    found: list[Expr] = []
    for node in f.atoms(Pow):
        if isinstance(node, Pow) and isinstance(node.exp, Rational) and not isinstance(node.exp, Integer) \
                and node.base.has(x):
            found.append(node)
    return sorted(found, key=default_sort_key)


_TRANSCENDENTAL: Final = (Exp, Sin, Cos, Sinh, Cosh, Tan)


def _is_algebraic(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` is an algebraic function of ``x`` with rational
    constants (radicals of rational functions, nested)."""
    return not e.atoms(*_TRANSCENDENTAL) and e.is_algebraic_expr(x) and not e.has(I)


class _Expansion:
    """The integrand as `\\sum_k c_k \\prod_j T_j^{k_j}`, the `T_j` the
    exponentials (real and imaginary) of algebraic arguments."""

    def __init__(self, exponentials: list[_Exponential], groups: dict[tuple[int, ...], _Group]) -> None:
        self.exponentials: Final[list[_Exponential]] = exponentials
        self.groups: Final[dict[tuple[int, ...], _Group]] = groups


def _expansion(f: Expr, x: Symbol) -> Optional[_Expansion]:
    """The exponentials of ``f`` (``exp``, and ``sin``, ``cos``, ``sinh``,
    ``cosh`` through them) and the coefficients of the products of their
    powers, or ``None`` when ``f`` is not a Laurent polynomial in them
    with algebraic coefficients."""
    nodes = sorted({as_expr(a) for a in f.atoms(Exp, Sin, Cos, Sinh, Cosh) if a.has(x)}, key=default_sort_key)
    if not nodes:
        return None
    # the exponentials of constants (exp(sqrt(x) + 1) is expanded to
    # E*exp(sqrt(x)) on the way): exponents of their own, so that the
    # numbers exp(c) do not enter the field of the coefficients
    nodes.extend(sorted({as_expr(a) for a in f.atoms(Exp, Exp1) if not a.has(x)}, key=default_sort_key))
    exponentials: list[_Exponential] = []
    by_argument: dict[tuple[Expr, Expr], Symbol] = {}

    def symbol_of(real: Expr, imaginary: Expr, hyperbolic: bool = False) -> Symbol:
        key = (real, imaginary)
        found = by_argument.get(key)
        if found is None:
            found = unique_dummy('E')
            by_argument[key] = found
            exponentials.append(_Exponential(found, real, imaginary, exp(add(real, mul(I, imaginary))), hyperbolic))
        elif not hyperbolic:
            for e in exponentials:
                if e.symbol == found:
                    e.hyperbolic = False
        return found

    rule: dict[Basic, Basic] = {}
    for node in nodes:
        argument = _ONE if isinstance(node, Exp1) else as_expr(node.args[0])
        parts = _complex_parts(argument)
        if parts is None:
            return None
        a, b = parts
        if not (_is_algebraic(a, x) and _is_algebraic(b, x)):
            return None
        if isinstance(node, (Exp, Exp1)):
            rule[node] = symbol_of(a, b)
            continue
        if b != _ZERO:
            return None
        if isinstance(node, (Sinh, Cosh)):
            T = symbol_of(a, _ZERO, True)
            sign = Integer(-1) if isinstance(node, Sinh) else _ONE
            rule[node] = mul(Rational(1, 2), add(T, mul(sign, pow(T, Integer(-1)))))
            continue
        S = symbol_of(_ZERO, a)
        if isinstance(node, Sin):
            rule[node] = mul(Rational(-1, 2), I, add(S, mul(Integer(-1), pow(S, Integer(-1)))))
        else:
            rule[node] = mul(Rational(1, 2), add(S, pow(S, Integer(-1))))
    g = _xrep(f, rule)
    symbols = [e.symbol for e in exponentials]
    index = {s: i for i, s in enumerate(symbols)}
    # the radicals must not contain the exponentials
    for radical in g.atoms(Pow):
        if isinstance(radical, Pow) and not isinstance(radical.exp, Integer) and \
                any(radical.has(s) for s in symbols):
            return None
    laurent = _laurent(g, index)
    if laurent is None:
        return None
    groups: dict[tuple[int, ...], _Group] = {}
    for key, coefficient in laurent.items():
        parts = _complex_parts(coefficient)
        if parts is None:
            return None
        real, imaginary = parts
        if not (_is_algebraic(real, x) and _is_algebraic(imaginary, x)):
            return None
        if real != _ZERO or imaginary != _ZERO:
            groups[key] = _Group(key, real, imaginary)
    return _Expansion(exponentials, groups)


# The integration

class _Undecided(Exception):
    """An integral of an algebraic function which is not decided."""


def _integrate_algebraic_part(e: Expr, x: Symbol) -> tuple[Expr, Expr]:
    """``(A, N)`` with ``A`` elementary and ``N`` a proved nonelementary
    integral or zero, for the algebraic function ``e`` (by
    :func:`~.risch.risch_integrate_separate`: the changes of variable and
    Trager's algorithm); :class:`_Undecided` when it is not decided."""
    if e == _ZERO:
        return _ZERO, _ZERO
    try:
        A, N = risch_integrate_separate(e, x)
    except NotImplementedError:
        raise _Undecided() from None
    if isinstance(N, NonElementaryIntegral):
        return A, N.function
    return A, _ZERO


def _scalar_expr(c: Number, K: AlgebraicField) -> tuple[Expr, Expr]:
    """The real and imaginary parts of a constant of ``K``."""
    if K is GAUSSIAN_RATIONALS and len(c) == 2:
        return Rational(c[1].numerator, c[1].denominator), Rational(c[0].numerator, c[0].denominator)
    if not c:
        return _ZERO, _ZERO
    return Rational(c[-1].numerator, c[-1].denominator), _ZERO


class _Class:
    """The terms of the integrand with one exponent `V \\in E`."""

    __slots__ = ('V', 'vector', 'a', 'b')

    def __init__(self, V: Element[Number], vector: tuple[int, ...], a: Element[Number]) -> None:
        self.V: Final[Element[Number]] = V
        self.vector: Final[tuple[int, ...]] = vector
        self.a: Element[Number] = a
        self.b: Optional[Element[Number]] = None


def _integrate_exponentials(f: Expr, x: Symbol, expansion: _Expansion) -> Optional[tuple[Expr, Expr]]:
    exponentials = expansion.exponentials
    complex_ = any(e.imaginary != _ZERO for e in exponentials) or \
        any(g.imaginary != _ZERO for g in expansion.groups.values())
    K = GAUSSIAN_RATIONALS if complex_ else RATIONALS
    radicals = _radicals_of(f, x)
    if not radicals:
        return None
    try:
        field = _Field(add(*radicals), x, K)
        i_unit = field.constant([Fraction(1), Fraction(0)]) if complex_ else field.E.zero()
        exponents: list[Element[Number]] = []
        for e in exponentials:
            V = field.element(e.real)
            if e.imaginary != _ZERO:
                V = V + i_unit * field.element(e.imaginary)
            exponents.append(V)
        classes: list[_Class] = []
        for vector, group in expansion.groups.items():
            V = field.E.zero()
            for k, W in zip(vector, exponents):
                if k:
                    V = V + W.scaled(field.E.Kx.from_int(k))
            a = field.element(group.real)
            if group.imaginary != _ZERO:
                a = a + i_unit * field.element(group.imaginary)
            for c in classes:
                if c.V == V:
                    c.a = c.a + a
                    break
            else:
                classes.append(_Class(V, vector, a))
    except (ValueError, ZeroDivisionError):
        # radicals without a field over the rationals (dependent,
        # irrational constants), or not rational in them
        return None
    classes = [c for c in classes if not c.a.is_zero()]
    constant_classes = [c for c in classes if field.is_constant(c.V)]
    moving = [c for c in classes if not field.is_constant(c.V)]
    if not moving:
        return None
    E = field.E
    failed: list[_Class] = []
    for c in moving:
        c.b = solve_rde_on_curve(E, field.basis, field.orders, c.V.derivative(), c.a)
        if c.b is None:
            failed.append(c)
    real = not f.has(I)

    def conjugate_class(c: _Class, pool: list[_Class]) -> Optional[_Class]:
        target = _conjugate(c.V)
        for d in pool:
            if d.V == target:
                return d
        return None

    def real_atoms(vector: tuple[int, ...]) -> tuple[Expr, Expr]:
        """``exp`` of the real part of the exponent (as the integrand writes
        the exponentials) and the imaginary part."""
        factors: list[Expr] = []
        angle: list[Expr] = []
        for k, e in zip(vector, exponentials):
            if not k:
                continue
            if e.real != _ZERO:
                factors.append(pow(exp(e.real), Integer(k)))
            if e.imaginary != _ZERO:
                angle.append(mul(Integer(k), e.imaginary))
        return mul(*factors), add(*angle)

    def written(pool: list[_Class], coefficient_of: dict[int, Element[Number]]) -> Optional[list[Expr]]:
        """The terms ``coefficient*exp(V)`` of the classes, in the real form
        for a real integrand (``None`` when the coefficients of conjugate
        exponents are not conjugate)."""
        terms: list[Expr] = []
        done: set[int] = set()
        for c in pool:
            if id(c) in done:
                continue
            done.add(id(c))
            coefficient = coefficient_of[id(c)]
            hyperbolic = [e for k, e in zip(c.vector, exponentials) if k]
            if real and hyperbolic and all(e.hyperbolic for e in hyperbolic):
                # b e^V + b' e^-V = (b + b') cosh V + (b - b') sinh V
                opposite = -c.V
                partner = next((d for d in pool if id(d) not in done and d.V == opposite), None)
                if partner is not None:
                    other = coefficient_of[id(partner)]
                    even = _real_expr(field, coefficient + other)
                    odd = _real_expr(field, coefficient - other)
                    if even is not None and odd is not None:
                        done.add(id(partner))
                        argument = add(*[mul(Integer(k), e.real) for k, e in zip(c.vector, exponentials) if k])
                        terms.append(add(mul(even, cosh(argument)), mul(odd, sinh(argument))))
                        continue
            if not real or K is RATIONALS:
                factors = [pow(e.atom, Integer(k)) for k, e in zip(c.vector, exponentials) if k]
                terms.append(mul(field.expr(coefficient), *factors))
                continue
            d = conjugate_class(c, pool)
            if d is None:
                return None
            growth, angle = real_atoms(c.vector)
            re, im = _real_imaginary(coefficient)
            if d is c:
                if not im.is_zero():
                    return None
                terms.append(mul(field.expr(re), growth))
                continue
            done.add(id(d))
            if not (coefficient_of[id(d)] == _conjugate(coefficient)):
                return None
            terms.append(mul(Integer(2), growth, add(mul(field.expr(re), cos(angle)),
                                                     mul(Integer(-1), field.expr(im), sin(angle)))))
        return terms

    solved = [c for c in moving if c.b is not None]
    b_of: dict[int, Element[Number]] = {}
    for c in solved:
        if c.b is not None:
            b_of[id(c)] = c.b
    a_of = {id(c): c.a for c in classes}
    elementary = written(solved, b_of)
    rest = written(failed, a_of)
    if elementary is None or rest is None:
        return None
    # the component without exponential: pieces kappa*alpha, kappa constant
    pieces: list[tuple[Expr, Expr]] = []
    done: set[int] = set()
    for c in constant_classes:
        if id(c) in done:
            continue
        done.add(id(c))
        value = field.constant_value(c.V)
        re_c, im_c = _scalar_expr(value, K)
        if not real or K is RATIONALS:
            pieces.append((exp(add(re_c, mul(I, im_c))), field.expr(c.a)))
            continue
        re, im = _real_imaginary(c.a)
        if im_c == _ZERO:
            if not im.is_zero():
                return None
            pieces.append((exp(re_c), field.expr(re)))
            continue
        d = conjugate_class(c, constant_classes)
        if d is None or not (d.a == _conjugate(c.a)):
            return None
        done.add(id(d))
        pieces.append((mul(Integer(2), exp(re_c), cos(im_c)), field.expr(re)))
        pieces.append((mul(Integer(-2), exp(re_c), sin(im_c)), field.expr(im)))
    pieces = [(kappa, alpha) for kappa, alpha in pieces if alpha != _ZERO]
    integrals: list[tuple[Expr, Expr]] = []
    undecided = False
    for kappa, alpha in pieces:
        try:
            A, N = _integrate_algebraic_part(alpha, x)
        except _Undecided:
            undecided = True
            break
        integrals.append((mul(kappa, A), mul(kappa, N)))
    if not undecided and sum(1 for _, N in integrals if N != _ZERO) > 1:
        # several pieces not elementary, with transcendental constants
        # kappa: that their combination is not elementary is not proved
        # (with one such piece it is: the others are elementary, and
        # kappa is not zero)
        undecided = True
    if undecided:
        if not failed:
            return None
        # the component of a failed exponent is not elementary whatever the
        # algebraic component is: the whole of it is left
        rest.extend(mul(kappa, alpha) for kappa, alpha in pieces)
    else:
        for A, N in integrals:
            elementary.append(A)
            if N != _ZERO:
                rest.append(N)
    answer = add(*elementary)
    if answer == _ZERO:
        return _ZERO, NonElementaryIntegral(f, x)
    if not rest:
        return answer, _ZERO
    return answer, NonElementaryIntegral(add(*rest), x)


#: a polynomial in the tangent with coefficients in the field, by degree
TanPoly = dict[int, Element[Number]]


def _cleaned(p: TanPoly) -> TanPoly:
    return {k: c for k, c in p.items() if not c.is_zero()}


def _poly_add(p: TanPoly, q: TanPoly, sign: int = 1) -> TanPoly:
    result = dict(p)
    for k, c in q.items():
        term = c if sign == 1 else -c
        result[k] = result[k] + term if k in result else term
    return _cleaned(result)


def _poly_scaled(p: TanPoly, c: Element[Number], shift: int = 0) -> TanPoly:
    """``c t^shift p``."""
    return _cleaned({k + shift: c * e for k, e in p.items()})


def _poly_derivative(p: TanPoly, DV: Element[Number]) -> TanPoly:
    """`D \\sum_k p_k t^k` for `Dt = V' (1 + t^2)`."""
    result: TanPoly = {}
    for k, c in p.items():
        result = _poly_add(result, {k: c.derivative()})
        if k:
            term = c * DV.scaled(DV.field.Kx.from_int(k))
            result = _poly_add(result, {k - 1: term, k + 1: term})
    return result


def _poly_divmod(p: TanPoly, m: int, E: FunctionField[Number]) -> tuple[TanPoly, TanPoly]:
    """Quotient and remainder of ``p`` by `(1 + t^2)^m`."""
    divisor: dict[int, int] = {}
    binomial = 1
    for j in range(m + 1):
        divisor[2 * j] = binomial
        binomial = binomial * (m - j) // (j + 1)
    quotient: TanPoly = {}
    rest = dict(p)
    while rest and max(rest) >= 2 * m:
        top = max(rest)
        c = rest[top]
        quotient[top - 2 * m] = c
        rest = _poly_add(rest, {top - 2 * m + k: c.scaled(E.Kx.from_int(b)) for k, b in divisor.items()}, -1)
    return quotient, rest


def _poly_expr(p: TanPoly, field: _Field, t: Expr) -> Expr:
    return add(*[mul(field.expr(c), pow(t, Integer(k))) for k, c in sorted(p.items())])


def _real_polynomial(field: _Field, p: TanPoly) -> Optional[TanPoly]:
    """The polynomial when its coefficients are real (``None`` otherwise)."""
    if field.K is RATIONALS:
        return p
    for c in p.values():
        if not _real_imaginary(c)[1].is_zero():
            return None
    return p


def _poly_product(p: TanPoly, q: TanPoly) -> TanPoly:
    result: TanPoly = {}
    for i, a in p.items():
        for j, b in q.items():
            result = _poly_add(result, {i + j: a * b})
    return result


def _special_power(k: int, E: FunctionField[Number]) -> TanPoly:
    """`(1 + t^2)^k`."""
    result: TanPoly = {}
    binomial = 1
    for j in range(k + 1):
        result[2 * j] = E.one().scaled(E.Kx.from_int(binomial))
        binomial = binomial * (k - j) // (j + 1)
    return result


#: `N/(1 + t^2)^m`: the numerator and ``m``
_TanFraction = tuple[TanPoly, int]


def _normalized(r: _TanFraction, E: FunctionField[Number]) -> _TanFraction:
    numerator, m = r
    while m and numerator:
        quotient, remainder = _poly_divmod(numerator, 1, E)
        if remainder:
            break
        numerator, m = quotient, m - 1
    return numerator, m


def _fraction_sum(r: _TanFraction, s: _TanFraction, E: FunctionField[Number]) -> _TanFraction:
    m = max(r[1], s[1])
    return _normalized((_poly_add(_poly_product(r[0], _special_power(m - r[1], E)),
                                  _poly_product(s[0], _special_power(m - s[1], E))), m), E)


def _fraction_product(r: _TanFraction, s: _TanFraction, E: FunctionField[Number]) -> _TanFraction:
    return _normalized((_poly_product(r[0], s[0]), r[1] + s[1]), E)


def _fraction_inverse(r: _TanFraction, E: FunctionField[Number]) -> Optional[_TanFraction]:
    """The inverse when the numerator is `c (1 + t^2)^j` (``None``
    otherwise: a denominator which is not special)."""
    numerator, m = r
    if not numerator or max(numerator) % 2:
        return None
    j = max(numerator) // 2
    quotient, remainder = _poly_divmod(numerator, j, E)
    if remainder or set(quotient) != {0}:
        return None
    inverse = quotient[0].inverse()
    if m >= j:
        return _poly_scaled(_special_power(m - j, E), inverse), 0
    return {0: inverse}, j - m


def _tan_fraction(e: Expr, theta: Symbol, x: Symbol, field: _Field,
                  memo: dict[Expr, Optional[_TanFraction]]) -> Optional[_TanFraction]:
    """``e`` as `N/(1 + \\theta^2)^m`, `N` a polynomial in ``theta`` over
    the field, built along the expression (no common denominator of the
    whole expression is formed); ``None`` when ``e`` is not of this form."""
    if e in memo:
        return memo[e]
    E = field.E
    result: Optional[_TanFraction] = None
    if not e.has(theta):
        if _is_algebraic(e, x):
            try:
                result = _cleaned({0: field.element(e)}), 0
            except (ValueError, ZeroDivisionError):
                result = None
    elif e == theta:
        result = {1: E.one()}, 0
    elif isinstance(e, (Add, Mul)):
        parts = [_tan_fraction(as_expr(a), theta, x, field, memo) for a in e.args]
        found: list[_TanFraction] = [r for r in parts if r is not None]
        if len(found) == len(parts):
            total = found[0]
            for r in found[1:]:
                total = _fraction_sum(total, r, E) if isinstance(e, Add) else _fraction_product(total, r, E)
            result = total
    elif isinstance(e, Pow) and isinstance(e.exp, Integer):
        base = _tan_fraction(as_expr(e.base), theta, x, field, memo)
        n = int(e.exp)
        if base is not None and n < 0:
            base = _fraction_inverse(base, E)
        if base is not None:
            power: _TanFraction = {0: E.one()}, 0
            for _ in range(abs(n)):
                power = _fraction_product(power, base, E)
            result = power
    memo[e] = result
    return result


# Normal denominators in the tangent: polynomials in t over E

def _pdeg(p: TanPoly) -> int:
    return max(p) if p else -1


def _pdivmod(p: TanPoly, q: TanPoly) -> tuple[TanPoly, TanPoly]:
    """Quotient and remainder of ``p`` by ``q`` (``q`` not zero)."""
    n = _pdeg(q)
    inverse = q[n].inverse()
    quotient: TanPoly = {}
    rest = dict(p)
    while rest and max(rest) >= n:
        k = max(rest)
        c = rest[k] * inverse
        quotient[k - n] = c
        rest = _poly_add(rest, _poly_scaled(q, c, k - n), -1)
    return quotient, rest


def _pquo(p: TanPoly, q: TanPoly) -> TanPoly:
    """The exact quotient; ``ArithmeticError`` when it is not exact."""
    quotient, rest = _pdivmod(p, q)
    if rest:
        raise ArithmeticError("inexact division of polynomials in the tangent")
    return quotient


def _pmonic(p: TanPoly) -> TanPoly:
    return _poly_scaled(p, p[max(p)].inverse()) if p else p


def _pgcd(p: TanPoly, q: TanPoly) -> TanPoly:
    """The monic gcd (Euclid's algorithm over the field `E`)."""
    p, q = _pmonic(p), _pmonic(q)
    while q:
        # monic remainders: the coefficients stay reduced fractions
        p, q = q, _pmonic(_pdivmod(p, q)[1])
    return p


def _pgcdex(a: TanPoly, b: TanPoly, E: FunctionField[Number]) -> tuple[TanPoly, TanPoly, TanPoly]:
    """``(s, t, g)`` with `s a + t b = g`, the monic gcd."""
    r0, r1 = a, b
    s0: TanPoly = {0: E.one()}
    s1: TanPoly = {}
    t0: TanPoly = {}
    t1: TanPoly = {0: E.one()}
    while r1:
        quotient, rest = _pdivmod(r0, r1)
        r0, r1 = r1, rest
        s0, s1 = s1, _poly_add(s0, _poly_product(quotient, s1), -1)
        t0, t1 = t1, _poly_add(t0, _poly_product(quotient, t1), -1)
    inverse = r0[max(r0)].inverse()
    return _poly_scaled(s0, inverse), _poly_scaled(t0, inverse), _poly_scaled(r0, inverse)


def _pdiophantine(a: TanPoly, b: TanPoly, c: TanPoly, E: FunctionField[Number]) -> tuple[TanPoly, TanPoly]:
    """``(s, t)`` with `s a + t b = c` and `\\deg s < \\deg b`, for ``c`` in
    the ideal of ``a`` and ``b`` (Bronstein, section 1.3)."""
    s, _, g = _pgcdex(a, b, E)
    s = _poly_product(s, _pquo(c, g))
    if s and _pdeg(s) >= _pdeg(b):
        s = _pdivmod(s, b)[1]
    t = _pquo(_poly_add(c, _poly_product(s, a), -1), b)
    return s, t


def _presultant(a: TanPoly, b: TanPoly, E: FunctionField[Number]) -> Element[Number]:
    """The resultant over the field `E` (by the Euclidean algorithm:
    `\\operatorname{res}(a, b) = (-1)^{\\deg a \\deg b}
    \\operatorname{lc}(b)^{\\deg a - \\deg r} \\operatorname{res}(b, r)`,
    `r = a \\bmod b`)."""
    if not a or not b:
        return E.zero()
    result = E.one()
    while True:
        da, db = _pdeg(a), _pdeg(b)
        if db == 0:
            return result * b[0].power(da)
        r = _pdivmod(a, b)[1]
        if not r:
            return E.zero()
        result = result * b[db].power(da - _pdeg(r))
        if da * db % 2:
            result = -result
        a, b = b, r


def _hermite_reduce(a: TanPoly, d: TanPoly, DV: Element[Number], E: FunctionField[Number]
                    ) -> tuple[TanPoly, TanPoly, TanPoly, TanPoly, TanPoly]:
    """``(ga, gd, q, r, ds)`` with `a/d = D(ga/gd) + q + r/ds`, `ds`
    squarefree, `\\deg r < \\deg ds`, for `d` monic and normal (coprime to
    `1 + t^2`): Mack's linear version of ``HermiteReduce`` (Bronstein,
    section 5.3; :func:`~.risch.hermite_reduce`), over `E[t]`."""
    ga: TanPoly = {}
    gd: TanPoly = {0: E.one()}
    dm = _pgcd(d, _poly_derivative(d, DV))
    ds = _pquo(d, dm)
    while _pdeg(dm) > 0:
        ddm = _poly_derivative(dm, DV)
        dm2 = _pgcd(dm, ddm)
        dms = _pquo(dm, dm2)
        ds_ddm_dm = _pquo(_poly_product(ds, ddm), dm)
        b, c = _pdiophantine(_poly_scaled(ds_ddm_dm, -E.one()), dms, a, E)
        a = _poly_add(c, _poly_product(_poly_derivative(b, DV), _pquo(ds, dms)), -1)
        ga = _poly_add(_poly_product(ga, dm), _poly_product(b, gd))
        gd = _poly_product(gd, dm)
        common = _pgcd(ga, gd)
        if _pdeg(common) > 0:
            ga, gd = _pquo(ga, common), _pquo(gd, common)
        dm = dm2
    q, r = _pdivmod(a, ds)
    return ga, gd, q, r, ds


def _rational_element(field: _Field, q: Fraction) -> Element[Number]:
    """The rational number ``q`` as an element of the field."""
    return field.constant([q]) if q else field.E.zero()


def _constant_number(field: _Field, e: Element[Number]) -> Optional[Number]:
    """The value of a constant element of `K` (``None`` when the element is
    not one: not constant, or a constant of the curve outside `K`)."""
    if not field.is_constant(e) or any(c.numer for c in e.coefficients[1:]):
        return None
    c = e.coefficients[0]
    if not c.numer:
        return field.K.zero
    if len(c.numer) != 1 or len(c.denom) != 1:
        return None
    return field.K.quo(c.numer[0], c.denom[0])


class _Residues:
    """The result of the residue criterion on a simple `a/d`: the
    logarithmic part `\\sum_\\alpha \\alpha \\log S_\\alpha` and the
    polynomial `p = a/d - \\sum_\\alpha \\alpha D S_\\alpha/S_\\alpha`
    (``elementary``), or a proof that `\\int a/d` is not elementary
    (``elementary`` false)."""

    __slots__ = ('elementary', 'logs', 'polynomial')

    def __init__(self, elementary: bool, logs: list[tuple[Fraction, TanPoly]], polynomial: TanPoly) -> None:
        self.elementary: Final[bool] = elementary
        self.logs: Final[list[tuple[Fraction, TanPoly]]] = logs
        self.polynomial: Final[TanPoly] = polynomial


def _residue_criterion(a: TanPoly, d: TanPoly, DV: Element[Number], field: _Field) -> Optional[_Residues]:
    """The residue criterion of Rothstein and Trager for `a/d`, `d` monic,
    squarefree and normal, `\\deg a < \\deg d` (Bronstein, Theorem 5.6.1
    and ``ResidueReduce``): `R(z) = \\operatorname{res}_t(d, a - z\\,Dd)`
    (of degree `\\deg d` in `z`, interpolated from its values at `z = 0,
    \\ldots, \\deg d`) has constant roots when `\\int a/d` is elementary;
    then each root `\\alpha` contributes `\\alpha \\log \\gcd(d, a - \\alpha
    Dd)`. ``None`` when the roots are constant but not all rational (their
    logarithmic part is not written here)."""
    E = field.E
    Kx = E.Kx
    n = _pdeg(d)
    Dd = _poly_derivative(d, DV)
    values: list[Element[Number]] = []
    for k in range(n + 1):
        values.append(_presultant(d, _poly_add(a, _poly_scaled(Dd, _rational_element(field, Fraction(k))), -1), E))
    # Newton's divided differences at the nodes 0, ..., n, then the
    # coefficients in z
    differences = list(values)
    for level in range(1, n + 1):
        for k in range(n, level - 1, -1):
            differences[k] = (differences[k] - differences[k - 1]).scaled(Kx.from_ring([[Fraction(1, level)]]))
    coefficients: list[Element[Number]] = [differences[n]]
    for j in range(n - 1, -1, -1):
        # coefficients times (z - j), plus the difference j
        shifted = [E.zero()] + coefficients
        for i, c in enumerate(coefficients):
            shifted[i] = shifted[i] - c.scaled(Kx.from_int(j))
        shifted[0] = shifted[0] + differences[j]
        coefficients = shifted
    while coefficients and coefficients[-1].is_zero():
        coefficients.pop()
    if not coefficients:
        raise ArithmeticError("a zero resultant for a squarefree normal denominator")
    leading = coefficients[-1].inverse()
    rational: list[Fraction] = []
    for c in reversed(coefficients):
        value = _constant_number(field, c * leading)
        if value is None:
            if not field.is_constant(c * leading):
                return _Residues(False, [], {})
            return None
        re, im = _scalar_expr(value, field.K)
        if im != _ZERO or not isinstance(re, Rational):
            return None
        rational.append(Fraction(re.p, re.q))
    from sympy_extras.polys.domains.rationalfield import QQ as QQ_
    from sympy_extras.polys.factortools import dup_qq_factor
    _, factors = dup_qq_factor(rational, QQ_)
    logs: list[tuple[Fraction, TanPoly]] = []
    for factor, _multiplicity in factors:
        if len(factor) != 2:
            return None
        alpha = -factor[1] / factor[0]
        S = _pgcd(d, _poly_add(a, _poly_scaled(Dd, _rational_element(field, alpha)), -1))
        if alpha and _pdeg(S) > 0:
            logs.append((alpha, S))
    # a/d minus the derivatives of the logarithms: a polynomial
    numerator = a
    for alpha, S in logs:
        numerator = _poly_add(numerator, _poly_product(
            _poly_scaled(_poly_derivative(S, DV), _rational_element(field, alpha)), _pquo(d, S)), -1)
    polynomial, rest = _pdivmod(numerator, d)
    if rest:
        raise ArithmeticError("the residues did not remove the simple part")
    return _Residues(True, logs, polynomial)


def _tan_rational(e: Expr, theta: Symbol, x: Symbol, field: _Field,
                  memo: dict[Expr, Optional[tuple[TanPoly, TanPoly]]]) -> Optional[tuple[TanPoly, TanPoly]]:
    """``e`` as a quotient of polynomials in ``theta`` over the field
    (``None`` when it is not a rational function of ``theta`` with
    algebraic coefficients)."""
    if e in memo:
        return memo[e]
    E = field.E
    one: TanPoly = {0: E.one()}
    result: Optional[tuple[TanPoly, TanPoly]] = None
    if not e.has(theta):
        if _is_algebraic(e, x):
            try:
                result = _cleaned({0: field.element(e)}), one
            except (ValueError, ZeroDivisionError):
                result = None
    elif e == theta:
        result = {1: E.one()}, one
    elif isinstance(e, (Add, Mul)):
        parts = [_tan_rational(as_expr(a), theta, x, field, memo) for a in e.args]
        found = [r for r in parts if r is not None]
        if len(found) == len(parts):
            numerator, denominator = found[0]
            for p, q in found[1:]:
                if isinstance(e, Mul):
                    numerator, denominator = _poly_product(numerator, p), _poly_product(denominator, q)
                elif denominator == q:
                    numerator = _poly_add(numerator, p)
                else:
                    numerator = _poly_add(_poly_product(numerator, q), _poly_product(p, denominator))
                    denominator = _poly_product(denominator, q)
            result = numerator, denominator
    elif isinstance(e, Pow) and isinstance(e.exp, Integer):
        base = _tan_rational(as_expr(e.base), theta, x, field, memo)
        n = int(e.exp)
        if base is not None and (n >= 0 or base[0]):
            p, q = base if n >= 0 else (base[1], base[0])
            numerator, denominator = one, one
            for _ in range(abs(n)):
                numerator, denominator = _poly_product(numerator, p), _poly_product(denominator, q)
            result = numerator, denominator
    memo[e] = result
    return result


class _NormalPart:
    """The integral of the normal part of a rational function of the
    tangent: the elementary terms (the Hermite part and the logarithms),
    and the rest `N/(1 + t^2)^m` (``rest``), or the proof that the
    integral is not elementary (``elementary`` false, ``rest`` the part
    left)."""

    __slots__ = ('elementary', 'terms', 'rest', 'rest_expr')

    def __init__(self, elementary: bool, terms: list[Expr], rest: _TanFraction, rest_expr: Expr) -> None:
        self.elementary: Final[bool] = elementary
        self.terms: Final[list[Expr]] = terms
        self.rest: Final[_TanFraction] = rest
        self.rest_expr: Final[Expr] = rest_expr


def _integrate_normal_part(numerator: TanPoly, denominator: TanPoly, field: _Field, DV: Element[Number],
                           node: Expr) -> Optional[_NormalPart]:
    """The normal part of `numerator/denominator`, a rational function of
    `t = \\tan V` over `E` (``node`` the tangent as the answer writes it):
    the partial fractions against the special part `(1 + t^2)^m`, the
    Hermite reduction and the residue criterion (Bronstein, sections 5.3,
    5.6 and ``IntegrateHypertangent`` of 5.10); the polynomial and the
    special parts are left (``rest``). ``None`` when the residues are not
    rational."""
    E = field.E
    common = _pgcd(numerator, denominator)
    if _pdeg(common) > 0:
        numerator, denominator = _pquo(numerator, common), _pquo(denominator, common)
    leading = denominator[max(denominator)].inverse()
    numerator, denominator = _poly_scaled(numerator, leading), _poly_scaled(denominator, leading)
    special: TanPoly = {0: E.one(), 2: E.one()}
    m = 0
    while _pdeg(denominator) >= 2:
        quotient, remainder = _pdivmod(denominator, special)
        if remainder:
            break
        denominator, m = quotient, m + 1
    S = _special_power(m, E)
    if _pdeg(denominator) <= 0:
        return _NormalPart(True, [], (numerator, m), _ZERO)
    polynomial, remainder = _pdivmod(numerator, _poly_product(denominator, S))
    # remainder/(denominator S) = A/S + B/denominator
    s, t, _ = _pgcdex(denominator, S, E)
    A = _pdivmod(_poly_product(remainder, s), S)[1]
    B = _pdivmod(_poly_product(remainder, t), denominator)[1]
    terms: list[Expr] = []
    ga, gd, q, r, ds = _hermite_reduce(B, denominator, DV, E)
    if ga:
        terms.append(mul(_poly_expr(ga, field, node), pow(_poly_expr(gd, field, node), Integer(-1))))
    polynomial = _poly_add(polynomial, q)
    if r:
        residues = _residue_criterion(r, ds, DV, field)
        if residues is None:
            return None
        if not residues.elementary:
            rest_expr = add(mul(_poly_expr(r, field, node), pow(_poly_expr(ds, field, node), Integer(-1))),
                            _poly_expr(polynomial, field, node),
                            mul(_poly_expr(A, field, node), pow(add(pow(node, Integer(2)), _ONE), Integer(-m))))
            return _NormalPart(False, terms, ({}, 0), rest_expr)
        for alpha, factor in residues.logs:
            terms.append(mul(Rational(alpha.numerator, alpha.denominator), log(_poly_expr(factor, field, node))))
        polynomial = _poly_add(polynomial, residues.polynomial)
    return _NormalPart(True, terms, (_poly_add(_poly_product(polynomial, S), A), m), _ZERO)


def _integrate_tangent(f: Expr, x: Symbol, node: Expr) -> Optional[tuple[Expr, Expr]]:
    """The integral of a rational function of ``node = tan(w)``, ``w``
    algebraic, whose denominator is a power of `1 + \\tan^2 w`: the
    polynomial part by the polynomial reduction and the criterion of
    ``IntegrateHypertangentPolynomial``, the proper part by the Risch
    differential equations at `t = \\pm\\sqrt{-1}` of
    ``IntegrateHypertangentReduced`` (Bronstein, section 5.10)."""
    w = as_expr(node.args[0])
    if not _is_algebraic(w, x) or f.has(I):
        return None
    theta = unique_dummy('tan')
    g = _xrep(f, {node: theta, cot(w): pow(theta, Integer(-1))})
    radicals = _radicals_of(f, x)
    if not radicals:
        return None
    # (the constants Q(sqrt(-1)) of the special polynomial 1 + tan**2 below,
    # for its part only: the arithmetic over the rationals is faster)
    try:
        field = _Field(add(*radicals), x, RATIONALS)
        V = field.element(w)
        fraction = _tan_fraction(g, theta, x, field, {})
        general = _tan_rational(g, theta, x, field, {}) if fraction is None else None
    except (ValueError, ZeroDivisionError):
        return None
    E = field.E
    DV = V.derivative()
    if DV.is_zero():
        return None
    elementary: list[Expr] = []
    if fraction is None:
        # other denominators: the Hermite reduction and the residue
        # criterion on the normal part
        if general is None or not general[1]:
            return None
        try:
            normal = _integrate_normal_part(general[0], general[1], field, DV, node)
        except (ArithmeticError, ZeroDivisionError):
            return None
        if normal is None:
            return None
        if not normal.elementary:
            answer = add(*normal.terms)
            if answer == _ZERO:
                return _ZERO, NonElementaryIntegral(f, x)
            return answer, NonElementaryIntegral(normal.rest_expr, x)
        elementary.extend(normal.terms)
        fraction = normal.rest
    top, m = fraction
    if m:
        field = field.over(GAUSSIAN_RATIONALS)
        E = field.E
        top = {k: field.embed(c) for k, c in top.items()}
        V = field.embed(V)
        DV = V.derivative()
    Kx = E.Kx
    p, a = _poly_divmod(top, m, E)
    q: TanPoly = {}
    # the polynomial reduction (Bronstein, section 5.4): D(c t^(k-1)) has
    # the leading term (k - 1) c V' t^k
    while p and max(p) >= 2:
        k = max(p)
        c = p[k] * DV.scaled(Kx.from_int(k - 1)).inverse()
        q = _poly_add(q, {k - 1: c})
        p = _poly_add(p, _poly_derivative({k - 1: c}, DV), -1)
    r1 = p.get(1, E.zero())
    r0 = p.get(0, E.zero())
    elementary.append(_poly_expr(q, field, node))
    rest: list[Expr] = []
    # IntegrateHypertangentPolynomial (Bronstein, section 5.10): elementary
    # only if r1/(2 V') is a constant
    ratio = r1 * DV.scaled(Kx.from_int(2)).inverse()
    if ratio.derivative().is_zero():
        if not r1.is_zero():
            elementary.append(mul(field.expr(ratio), log(add(pow(node, Integer(2)), _ONE))))
    else:
        rest.append(mul(field.expr(r1), node))
    # the proper part N/(1 + t^2)^j, j = m, ..., 1: the coefficient alpha =
    # N(i)/(2i)^j of (t - i)^-j is that of D(c/(t - i)^j), c' - 2 i j V' c,
    # and the conjugate at t + i; the integral is elementary only if each
    # of these equations has a solution in E(i) (the logarithms of t -+ i
    # have no pole there)
    leftover = r0
    numerator_j = a
    j = m
    while j >= 1 and numerator_j:
        alpha_real = E.zero()
        alpha_imaginary = E.zero()
        for k, n_k in numerator_j.items():
            sign = E.one() if (k // 2) % 2 == 0 else -E.one()
            if k % 2 == 0:
                alpha_real = alpha_real + sign * n_k
            else:
                alpha_imaginary = alpha_imaginary + sign * n_k
        i_unit = field.constant([Fraction(1), Fraction(0)])
        # 1/(2i)^j = (-i/2)^j
        scale = field.constant([Fraction(-1, 2), Fraction(0)]).power(j)
        alpha = (alpha_real + i_unit * alpha_imaginary) * scale
        g_j = (i_unit * DV).scaled(Kx.from_int(-2 * j))
        solution = solve_rde_on_curve(E, field.basis, field.orders, g_j, alpha)
        if solution is None:
            break
        c_real, c_imaginary = _real_imaginary(solution)
        # Q = c (t + i)^j + conj = 2 Re(c (t + i)^j)
        Q: TanPoly = {}
        binomial = 1
        for k in range(j + 1):
            # the term binomial(j, k) t^(j - k) Re(c i^k)
            part = [c_real, -c_imaginary, -c_real, c_imaginary][k % 4]
            Q = _poly_add(Q, {j - k: part.scaled(Kx.from_int(2 * binomial))})
            binomial = binomial * (j - k) // (k + 1)
        elementary.append(mul(_poly_expr(Q, field, node), pow(add(pow(node, Integer(2)), _ONE), Integer(-j))))
        derivative = _poly_add(_poly_derivative(Q, DV), _poly_scaled(Q, DV.scaled(Kx.from_int(2 * j)), 1), -1)
        reduced, remainder = _poly_divmod(_poly_add(numerator_j, derivative, -1), 1, E)
        if remainder:
            raise NotImplementedError("the part at t = i was not removed")
        if j == 1:
            leftover = leftover + reduced.get(0, E.zero())
            numerator_j = {}
        else:
            numerator_j = reduced
        j -= 1
    if numerator_j:
        rest.append(mul(_poly_expr(numerator_j, field, node), pow(add(pow(node, Integer(2)), _ONE), Integer(-j))))
    real_leftover = _real_polynomial(field, {0: leftover})
    if real_leftover is None:
        return None
    if rest:
        # a component which is not elementary: the integral is not, whatever
        # the algebraic component is
        rest.append(field.expr(leftover))
        answer = add(*elementary)
        if answer == _ZERO:
            return _ZERO, NonElementaryIntegral(f, x)
        return answer, NonElementaryIntegral(add(*rest), x)
    try:
        A, N = _integrate_algebraic_part(field.expr(leftover), x)
    except _Undecided:
        return None
    elementary.append(A)
    answer = add(*elementary)
    if N == _ZERO:
        return answer, _ZERO
    if answer == _ZERO:
        return _ZERO, NonElementaryIntegral(f, x)
    return answer, NonElementaryIntegral(N, x)


# A tangent together with exponentials

def _solve_tangent_rde(a: TanPoly, DW: Element[Number], DV: Element[Number], field: _Field) -> Optional[TanPoly]:
    r"""The solution `b \in E[\theta]` of `Db + W' b = a`, `\theta = \tan V`
    (`D\theta = V'(1 + \theta^2)`), `W` real and nonconstant, or ``None``
    when there is none (then `\int a e^W` is not elementary).

    The solutions are polynomials in `\theta`: a normal factor of the
    denominator of `b` would remain in that of `Db + W'b` with a higher
    multiplicity, and a power `(\theta \mp \sqrt{-1})^{-j}` has the
    coefficient `c' + (W' \mp 2\sqrt{-1}\,j V') c` there, zero only for
    `c = 0` (`W \mp 2\sqrt{-1}\,jV` is not constant). The coefficient of
    `\theta^k` of `Db + W'b` is `b_k' + W' b_k + (k + 1) V' b_{k+1} + (k -
    1) V' b_{k-1}`, so that `\deg b = \deg a - 1` when `\deg a \ge 1`
    (the leading coefficient `n V' b_n` of degree `n + 1`; `\deg a = 1` has
    no solution) and `b \in E` when `\deg a = 0`: the coefficients
    `b_n, \ldots, b_1` follow from those of `\theta^{n+1}, \ldots,
    \theta^2`, the one of `\theta` is a condition, and `b_0` solves the
    Risch differential equation `b_0' + W' b_0 = a_0 - V' b_1` on the curve
    (unique: `e^{-W}` is not algebraic). This is the polynomial case of
    the Risch differential equation over a hypertangent monomial
    ([Bronstein]_ section 6.5, `\deg D\theta = 2`)."""
    E = field.E
    Kx = E.Kx
    zero = E.zero()
    N = _pdeg(a)
    if N < 0:
        return {}
    b: TanPoly = {}
    if N == 1:
        return None
    if N >= 2:
        n = N - 1
        b[n] = a[N] * DV.scaled(Kx.from_int(n)).inverse()
        for k in range(n, 1, -1):
            b_k = b.get(k, zero)
            value = a.get(k, zero) - b_k.derivative() - DW * b_k - b.get(k + 1, zero) * DV.scaled(Kx.from_int(k + 1))
            b[k - 1] = value * DV.scaled(Kx.from_int(k - 1)).inverse()
        b_1 = b.get(1, zero)
        if not (b_1.derivative() + DW * b_1 + b.get(2, zero) * DV.scaled(Kx.from_int(2)) - a.get(1, zero)).is_zero():
            return None
    rhs = a.get(0, zero) - DV * b.get(1, zero)
    b_0 = solve_rde_on_curve(E, field.basis, field.orders, DW, rhs)
    if b_0 is None:
        return None
    b[0] = b_0
    return _cleaned(b)


def _integrate_exponentials_tangent(f: Expr, x: Symbol, node: Expr) -> Optional[tuple[Expr, Expr]]:
    r"""The integral of ``f``, a Laurent polynomial in real exponentials
    `e^{W}` of algebraic functions (``exp``, ``sinh``, ``cosh``) whose
    coefficients are polynomials in ``node`` `= \tan V`, `V` algebraic (the
    coefficient without exponential a rational function of it).

    `e^W` is a monomial over `E(\tan V)` (`W` real: `W - 2\sqrt{-1}\,rV` is
    not constant), so that by the theorem of the module docstring over
    `E(\theta)` the integral is elementary exactly when each equation `Db +
    W' b = a_W` has a solution in `E(\theta)`
    (:func:`_solve_tangent_rde`) and the coefficient without exponential
    has an elementary integral (:func:`_integrate_tangent`). ``None`` when
    ``f`` is not of this form or the integral is not decided."""
    w = as_expr(node.args[0])
    if f.has(I) or not _is_algebraic(w, x):
        return None
    radicals = _radicals_of(f, x)
    if not radicals:
        return None
    theta = unique_dummy('tan')
    g = _xrep(f, {node: theta, cot(w): pow(theta, Integer(-1))})
    expansion = _expansion(g, x)
    if expansion is None:
        return None
    exponentials = expansion.exponentials
    if any(e.imaginary != _ZERO for e in exponentials) or \
            any(group.imaginary != _ZERO for group in expansion.groups.values()):
        # sines and cosines with the tangent: exp(I*U) may be algebraic
        # over E(tan V) (U = 2*k*V); not handled
        return None
    try:
        field = _Field(add(*radicals), x, RATIONALS)
        E = field.E
        V = field.element(w)
        exponents = [field.element(e.real) for e in exponentials]
        # the coefficients of the exponents: polynomials in the tangent for
        # the moving ones, expressions for the constant ones
        moving: dict[tuple[int, ...], tuple[Element[Number], TanPoly]] = {}
        constant: list[tuple[Element[Number], Expr]] = []
        memo: dict[Expr, Optional[tuple[TanPoly, TanPoly]]] = {}
        for vector, group in expansion.groups.items():
            W = E.zero()
            for k, U in zip(vector, exponents):
                if k:
                    W = W + U.scaled(E.Kx.from_int(k))
            if field.is_constant(W):
                for i, (U, coefficient) in enumerate(constant):
                    if U == W:
                        constant[i] = (U, add(coefficient, group.real))
                        break
                else:
                    constant.append((W, group.real))
                continue
            fraction = _tan_rational(group.real, theta, x, field, memo)
            if fraction is None or _pdeg(fraction[1]) != 0:
                return None
            moving[vector] = (W, _poly_scaled(fraction[0], fraction[1][0].inverse()))
    except (ValueError, ZeroDivisionError, ArithmeticError):
        return None
    if not moving:
        return None
    DV = V.derivative()
    if DV.is_zero():
        return None
    elementary: list[Expr] = []
    rest: list[Expr] = []
    solved: dict[tuple[int, ...], TanPoly] = {}
    for vector, (W, a) in moving.items():
        if not a:
            continue
        atoms = mul(*[pow(e.atom, Integer(k)) for k, e in zip(vector, exponentials) if k])
        b = _solve_tangent_rde(a, W.derivative(), DV, field)
        if b is None:
            rest.append(mul(_poly_expr(a, field, node), atoms))
        else:
            solved[vector] = b
    done: set[tuple[int, ...]] = set()
    for vector, b in solved.items():
        if vector in done:
            continue
        done.add(vector)
        opposite = tuple(-k for k in vector)
        used = [e for k, e in zip(vector, exponentials) if k]
        if opposite in solved and opposite not in done and all(e.hyperbolic for e in used):
            # b e^W + o e^-W = (b + o) cosh W + (b - o) sinh W, as the
            # integrand has them
            done.add(opposite)
            other = solved[opposite]
            argument = add(*[mul(Integer(k), e.real) for k, e in zip(vector, exponentials) if k])
            elementary.append(add(mul(_poly_expr(_poly_add(b, other), field, node), cosh(argument)),
                                  mul(_poly_expr(_poly_add(b, other, -1), field, node), sinh(argument))))
            continue
        atoms = mul(*[pow(e.atom, Integer(k)) for k, e in zip(vector, exponentials) if k])
        elementary.append(mul(_poly_expr(b, field, node), atoms))
    # the components with a constant exponent: kappa*alpha, kappa = exp(c)
    pieces: list[tuple[Expr, Expr]] = []
    for W, coefficient in constant:
        value = _constant_number(field, W)
        if value is None:
            return None
        c, _ = _scalar_expr(value, field.K)
        alpha = _xrep(coefficient, {theta: node})
        if alpha != _ZERO:
            pieces.append((exp(c), alpha))
    integrals: list[tuple[Expr, Expr]] = []
    undecided = False
    for kappa, alpha in pieces:
        found: Optional[tuple[Expr, Expr]]
        if alpha.has(node):
            found = _integrate_tangent(alpha, x, node)
        else:
            try:
                found = _integrate_algebraic_part(alpha, x)
            except _Undecided:
                found = None
        if found is None:
            undecided = True
            break
        A, N = found
        if isinstance(N, NonElementaryIntegral):
            N = N.function
        integrals.append((mul(kappa, A), mul(kappa, N)))
    if not undecided and sum(1 for _, N in integrals if N != _ZERO) > 1:
        # several pieces not elementary with transcendental constants kappa
        undecided = True
    if undecided:
        if not rest:
            return None
        rest.extend(mul(kappa, alpha) for kappa, alpha in pieces)
    else:
        for A, N in integrals:
            elementary.append(A)
            if N != _ZERO:
                rest.append(N)
    answer = add(*elementary)
    if not rest:
        return answer, _ZERO
    if answer == _ZERO:
        return _ZERO, NonElementaryIntegral(f, x)
    return answer, NonElementaryIntegral(add(*rest), x)


# Logarithms in the coefficients of the exponentials

#: a polynomial in the logarithms over the field, by the vectors of the
#: exponents of its monomials
LogPoly = dict[tuple[int, ...], Element[Number]]


def _independent_logarithms(arguments: list[Expr], x: Symbol) -> bool:
    """Whether the logarithms of the rational functions ``arguments`` of
    ``x`` are algebraically independent over the curve `E`: their
    derivatives `u_i'/u_i` have no combination `\\sum c_i u_i'/u_i = w'`
    with `w \\in E` (Kolchin–Ostrowski), and taking traces `w` may be taken
    in `\\mathbb{Q}(x)`, where a logarithmic derivative has simple poles
    with the residues `\\sum_i c_i \\operatorname{ord}_p u_i` and `w'`
    none: they are independent exactly when the vectors of the orders of
    the `u_i` at the irreducible factors over `\\mathbb{Q}` are linearly
    independent (conjugate places have the same orders)."""
    from sympy_extras.polys.polytools import factor_list
    factors: list[Expr] = []
    rows: list[dict[int, Fraction]] = []
    for u in arguments:
        numerator, denominator = cancel(u).as_numer_denom()
        row: dict[int, Fraction] = {}
        for part, sign in ((numerator, 1), (denominator, -1)):
            if not part.has(x):
                continue
            for p, k in factor_list(part, x)[1]:
                if not p.has(x) or not isinstance(k, Integer):
                    continue
                if p in factors:
                    index = factors.index(p)
                elif mul(Integer(-1), p) in factors:
                    index = factors.index(mul(Integer(-1), p))
                else:
                    factors.append(p)
                    index = len(factors) - 1
                row[index] = row.get(index, Fraction(0)) + sign * k.p
        rows.append(row)
    # the rank of the rows by Gaussian elimination
    pivots: list[tuple[int, dict[int, Fraction]]] = []
    for row in rows:
        row = {j: c for j, c in row.items() if c}
        for column, pivot in pivots:
            if column in row:
                scale = row[column] / pivot[column]
                for j, c in pivot.items():
                    row[j] = row.get(j, Fraction(0)) - scale * c
                row = {j: c for j, c in row.items() if c}
        if not row:
            return False
        pivots.append((min(row), row))
    return True


def _solve_logarithmic_rde(a: LogPoly, DW: Element[Number], Dt: list[Element[Number]], field: _Field
                           ) -> Optional[LogPoly]:
    r"""The solution `b \in E[t_1, \ldots, t_k]` of `Db + W' b = a`, `t_i`
    independent logarithms over `E` (`D t_i \in E`) and `W \in E`
    nonconstant, or ``None`` when there is none (then `\int a e^W` is not
    elementary).

    The solutions are polynomials (a factor of the denominator of `b`
    remains in that of `Db + W'b`, with a higher multiplicity: the
    primitive monomials have no special polynomials), of total degree at
    most that of `a`: the coefficient of `t^\beta` of `Db + W'b` is
    `b_\beta' + W' b_\beta + \sum_i (\beta_i + 1)\, Dt_i\, b_{\beta + e_i}`,
    so that from the top degree down each `b_\beta` solves a Risch
    differential equation on the curve (with a unique solution: `e^{-W}`
    is not algebraic)."""
    E = field.E
    k = len(Dt)
    degree = max((sum(beta) for beta in a), default=-1)
    b: LogPoly = {}
    zero = E.zero()

    def indices(total: int, length: int) -> list[tuple[int, ...]]:
        if length == 1:
            return [(total,)]
        return [(i,) + rest for i in range(total, -1, -1) for rest in indices(total - i, length - 1)]

    for total in range(degree, -1, -1):
        for beta in indices(total, k):
            rhs = a.get(beta, zero)
            for i in range(k):
                above = tuple(c + 1 if j == i else c for j, c in enumerate(beta))
                if above in b:
                    rhs = rhs - (Dt[i] * b[above]).scaled(E.Kx.from_int(beta[i] + 1))
            if rhs.is_zero():
                continue
            solution = solve_rde_on_curve(E, field.basis, field.orders, DW, rhs)
            if solution is None:
                return None
            b[beta] = solution
    return b


def _integrate_exponentials_logarithms(f: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    r"""The integral of ``f``, a Laurent polynomial in exponentials `e^W` of
    algebraic functions (``exp``, ``sin``, ``cos``, ``sinh``, ``cosh``)
    whose coefficients are polynomials in logarithms `\log u_i` of rational
    functions `u_i` of `x`, with coefficients on the curve of the radicals.

    The logarithms are independent monomials over `E` when the orders of
    the `u_i` are (:func:`_independent_logarithms`), and `e^W`, `W \in E`
    not constant, is a monomial over `E(t_1, \ldots, t_k)` (a relation `n
    W' = u'/u` would need `u \in E` up to a constant, the primitive
    monomials having no special polynomials, and `n\,dW` has no simple
    pole); so by the theorem of the module docstring the integral is
    elementary exactly when each equation `Db + W'b = a_W` has a solution
    (:func:`_solve_logarithmic_rde`) and the coefficient without
    exponential has an elementary integral (by
    :func:`~.risch.risch_integrate_separate`). ``None`` when ``f`` is not
    of this form or the integral is not decided."""
    nodes = sorted({as_expr(a) for a in f.atoms(Log) if a.has(x)}, key=default_sort_key)
    if not nodes:
        return None
    arguments = [as_expr(node.args[0]) for node in nodes]
    if not all(u.is_rational_function(x) for u in arguments) or not _independent_logarithms(arguments, x):
        return None
    radicals = _radicals_of(f, x)
    if not radicals:
        return None
    symbols = [unique_dummy('log') for _ in nodes]
    g = _xrep(f, dict(zip(nodes, symbols)))
    expansion = _expansion(g, x)
    if expansion is None:
        return None
    exponentials = expansion.exponentials
    complex_ = any(e.imaginary != _ZERO for e in exponentials) or \
        any(group.imaginary != _ZERO for group in expansion.groups.values())
    K = GAUSSIAN_RATIONALS if complex_ else RATIONALS
    index: dict[Symbol, int] = {s: i for i, s in enumerate(symbols)}

    def log_polynomial(e: Expr) -> Optional[LogPoly]:
        laurent = _laurent(e, index)
        if laurent is None or any(k < 0 for key in laurent for k in key):
            return None
        return {key: field.element(c) for key, c in laurent.items() if c != _ZERO}

    try:
        field = _Field(add(*radicals), x, K)
        E = field.E
        i_unit = field.constant([Fraction(1), Fraction(0)]) if complex_ else E.zero()
        Dt = [field.element(u).derivative() * field.element(u).inverse() for u in arguments]
        exponents: list[Element[Number]] = []
        for e in exponentials:
            W = field.element(e.real)
            if e.imaginary != _ZERO:
                W = W + i_unit * field.element(e.imaginary)
            exponents.append(W)
        moving: dict[tuple[int, ...], tuple[Element[Number], LogPoly]] = {}
        constant: list[tuple[Element[Number], Expr]] = []
        for vector, group in expansion.groups.items():
            W = E.zero()
            for k, U in zip(vector, exponents):
                if k:
                    W = W + U.scaled(E.Kx.from_int(k))
            coefficient = add(group.real, mul(I, group.imaginary))
            if field.is_constant(W):
                for i, (U, earlier) in enumerate(constant):
                    if U == W:
                        constant[i] = (U, add(earlier, coefficient))
                        break
                else:
                    constant.append((W, coefficient))
                continue
            real = log_polynomial(group.real)
            imaginary = log_polynomial(group.imaginary) if group.imaginary != _ZERO else {}
            if real is None or imaginary is None:
                return None
            a = dict(real)
            for key, c in imaginary.items():
                a[key] = a[key] + i_unit * c if key in a else i_unit * c
            for U, sum_ in moving.values():
                if U == W:
                    for key, c in a.items():
                        sum_[key] = sum_[key] + c if key in sum_ else c
                    break
            else:
                moving[vector] = (W, a)
    except (ValueError, ZeroDivisionError):
        return None
    if not moving:
        return None
    restore: dict[Basic, Basic] = dict(zip(symbols, nodes))

    def log_expr(p: LogPoly) -> Expr:
        return add(*[mul(field.expr(c), *[pow(node, Integer(k)) for k, node in zip(key, nodes) if k])
                     for key, c in p.items() if not c.is_zero()])

    solved: list[tuple[tuple[int, ...], Element[Number], LogPoly]] = []
    failed: list[tuple[tuple[int, ...], Element[Number], LogPoly]] = []
    for vector, (W, a) in moving.items():
        a = {key: c for key, c in a.items() if not c.is_zero()}
        if not a:
            continue
        solution = _solve_logarithmic_rde(a, W.derivative(), Dt, field)
        if solution is None:
            failed.append((vector, W, a))
        else:
            solved.append((vector, W, solution))
    real_integrand = not f.has(I)
    elementary = _written_exponential_terms(solved, exponentials, field, real_integrand, log_expr)
    rest = _written_exponential_terms(failed, exponentials, field, real_integrand, log_expr)
    if elementary is None or rest is None:
        return None
    pieces: list[tuple[Expr, Expr]] = []
    for W, coefficient in constant:
        value = _constant_number(field, W)
        if value is None:
            return None
        re_c, im_c = _scalar_expr(value, field.K)
        alpha = _xrep(coefficient, restore)
        if alpha != _ZERO:
            pieces.append((exp(add(re_c, mul(I, im_c))), alpha))
    integrals: list[tuple[Expr, Expr]] = []
    undecided = False
    for kappa, alpha in pieces:
        try:
            A, N = _integrate_algebraic_part(alpha, x)
        except _Undecided:
            undecided = True
            break
        integrals.append((mul(kappa, A), mul(kappa, N)))
    if not undecided and sum(1 for _, N in integrals if N != _ZERO) > 1:
        undecided = True
    if undecided:
        if not rest:
            return None
        rest.extend(mul(kappa, alpha) for kappa, alpha in pieces)
    else:
        for A, N in integrals:
            elementary.append(A)
            if N != _ZERO:
                rest.append(N)
    answer = add(*elementary)
    if not rest:
        return answer, _ZERO
    if answer == _ZERO:
        return _ZERO, NonElementaryIntegral(f, x)
    return answer, NonElementaryIntegral(add(*rest), x)


def _written_exponential_terms(pool: list[tuple[tuple[int, ...], Element[Number], LogPoly]],
                               exponentials: list[_Exponential], field: _Field, real: bool,
                               coefficient_expr: Callable[[LogPoly], Expr]) -> Optional[list[Expr]]:
    """The terms `b\\,e^W` of the classes ``(vector, W, b)``, for a real
    integrand in the real form: `b e^{W} + \\bar b e^{\\bar W}` as `2
    e^{\\operatorname{Re} W} (\\operatorname{Re} b \\cos \\operatorname{Im}
    W - \\operatorname{Im} b \\sin \\operatorname{Im} W)`, and the pairs of
    opposite exponents of ``sinh``, ``cosh`` with them (``None`` when the
    coefficients of conjugate exponents are not conjugate)."""
    terms: list[Expr] = []
    done: set[int] = set()

    def conjugate(p: LogPoly) -> LogPoly:
        return {key: _conjugate(c) for key, c in p.items()}

    def real_part(p: LogPoly) -> LogPoly:
        return {key: _real_imaginary(c)[0] for key, c in p.items()}

    def imaginary_part(p: LogPoly) -> LogPoly:
        return {key: _real_imaginary(c)[1] for key, c in p.items()}

    def is_zero(p: LogPoly) -> bool:
        return all(c.is_zero() for c in p.values())

    def same(p: LogPoly, q: LogPoly) -> bool:
        return is_zero({key: p.get(key, field.E.zero()) - q.get(key, field.E.zero()) for key in set(p) | set(q)})

    for i, (vector, W, b) in enumerate(pool):
        if i in done:
            continue
        done.add(i)
        used = [e for k, e in zip(vector, exponentials) if k]
        if real and used and all(e.hyperbolic for e in used):
            partner = next((j for j, (_, U, _) in enumerate(pool) if j not in done and U == -W), None)
            if partner is not None:
                done.add(partner)
                other = pool[partner][2]
                keys = set(b) | set(other)
                zero = field.E.zero()
                even = {key: b.get(key, zero) + other.get(key, zero) for key in keys}
                odd = {key: b.get(key, zero) - other.get(key, zero) for key in keys}
                argument = add(*[mul(Integer(k), e.real) for k, e in zip(vector, exponentials) if k])
                terms.append(add(mul(coefficient_expr(even), cosh(argument)), mul(coefficient_expr(odd), sinh(argument))))
                continue
        if not real or field.K is RATIONALS:
            terms.append(mul(coefficient_expr(b), *[pow(e.atom, Integer(k)) for k, e in zip(vector, exponentials) if k]))
            continue
        growth = mul(*[pow(exp(e.real), Integer(k)) for k, e in zip(vector, exponentials) if k and e.real != _ZERO])
        angle = add(*[mul(Integer(k), e.imaginary) for k, e in zip(vector, exponentials) if k and e.imaginary != _ZERO])
        target = _conjugate(W)
        if target == W:
            if not is_zero(imaginary_part(b)):
                return None
            terms.append(mul(coefficient_expr(real_part(b)), growth))
            continue
        partner = next((j for j, (_, U, _) in enumerate(pool) if j not in done and U == target), None)
        if partner is None or not same(pool[partner][2], conjugate(b)):
            return None
        done.add(partner)
        terms.append(mul(Integer(2), growth, add(mul(coefficient_expr(real_part(b)), cos(angle)),
                                                 mul(Integer(-1), coefficient_expr(imaginary_part(b)), sin(angle)))))
    return terms


# Parameters

class _ParametricField:
    """The function field `E` of the radicals of the integrand over `C =
    \\mathbb{Q}(\\text{parameters})`, with an integral basis normal at
    infinity (:class:`~sympy_extras.integrals.curves_parametric.ParametricIntegrand`
    gives the curve of a primitive element over `C`); ``ValueError`` when
    the radicals have none (dependent radicals, other constants)."""

    def __init__(self, radicals: list[Expr], parameters: list[Symbol], x: Symbol) -> None:
        # the parameters joined to the radicals (as rational terms) so that
        # all of them are constants of the field
        integrand = ParametricIntegrand(add(*radicals, *[mul(p, x) for p in parameters]), x)
        E = integrand.field
        basis = E.normal_basis()
        self.integrand: Final[ParametricIntegrand] = integrand
        self.E: Final[FunctionField[Constant]] = E
        self.C: Final[SparseFractionField[Fraction]] = integrand.C
        self.basis: Final[list[Element[Constant]]] = basis
        self.orders: Final[list[int]] = E.pole_orders_at_infinity(basis)

    def element(self, expr: Expr) -> Element[Constant]:
        """The element of an expression rational in `x`, the radicals and
        the parameters."""
        integrand = self.integrand
        rewritten = expr
        for g in integrand.generators:
            rewritten = _rewrite_radical(rewritten, g.base, g.symbol, g.q)
        numerator, denominator = fraction(cancel(rewritten))
        return self._polynomial(numerator) * self._polynomial(denominator).inverse()

    def _polynomial(self, p: Expr) -> Element[Constant]:
        # as ParametricIntegrand reads its integrand: the coordinates in the
        # monomial basis of the radicals, then in the powers of `y`, then in
        # those of the integral generator `Y = a_n y`
        integrand = self.integrand
        algebra = integrand.algebra
        Kx = algebra.Kx
        vector = algebra.vector(algebra.from_expr(p))
        n = algebra.dimension
        coordinates = [Kx.zero] * n
        for i, c in enumerate(vector):
            if not c.numer:
                continue
            row = integrand.power_matrix_inverse[i]
            for j in range(n):
                if row[j].numer:
                    coordinates[j] = Kx.add(coordinates[j], Kx.mul(c, row[j]))
        unit = Kx.from_ring(self.E.unit)
        result: list[FracElement[Constant]] = []
        scale = Kx.one
        for c in coordinates:
            result.append(Kx.quo(c, scale))
            scale = Kx.mul(scale, unit)
        return Element(self.E, result)

    def expr(self, e: Element[Constant]) -> Expr:
        """The element written in the radicals of the integrand."""
        Kx = self.E.Kx
        unit = Kx.from_ring(self.E.unit)
        coordinates: list[FracElement[Constant]] = []
        scale = Kx.one
        for c in e.coefficients:
            coordinates.append(Kx.mul(c, scale))
            scale = Kx.mul(scale, unit)
        return self.integrand.radicals_expr(coordinates)

    def is_constant(self, e: Element[Constant]) -> bool:
        return e.derivative().is_zero()

    def constant_expr(self, e: Element[Constant]) -> Expr:
        """The value of a constant element, an expression in the
        parameters."""
        c = e.coefficients[0] if e.coefficients else self.E.Kx.zero
        if not c.numer:
            return _ZERO
        return self.integrand.constant_expr(self.C.quo(c.numer[-1], c.denom[-1]))


def _integrate_parametric_exponentials(f: Expr, x: Symbol, parameters: list[Symbol]
                                       ) -> Optional[tuple[Expr, Expr]]:
    r"""The integral of ``f``, a Laurent polynomial in real exponentials
    `e^W` (``exp``, ``sinh``, ``cosh``) of algebraic functions over `C =
    \mathbb{Q}(\text{parameters})` with coefficients in the function field
    `E` of the radicals over `C`: the theorem of the module docstring over
    the constants `C` (Liouville's theorem holds over any field of
    constants of characteristic zero; a solution of `Db + W'b = a` with
    constants algebraic over `C` gives one in `E`, the equation being a
    linear system over `C`), with the Risch differential equations solved
    on the curve over `C` (:func:`solve_rde_on_curve`).

    **Generic parameters**, as for the Risch algorithm and the curves with
    parameters (``docs/conventions.md``): the computation divides by
    rational functions of the parameters, so the elementary part is an
    antiderivative where it is defined and a verdict *not elementary* holds
    for all values of the parameters but those where a polynomial in them
    vanishes (`e^{a\sqrt{x^3 + 1}}` at `a = 0`). ``None`` when ``f`` is
    not of this form or the integral is not decided."""
    radicals = _radicals_of(f, x)
    if not radicals or f.has(I):
        return None
    expansion = _expansion(f, x)
    if expansion is None:
        return None
    exponentials = expansion.exponentials
    if any(e.imaginary != _ZERO for e in exponentials) or \
            any(group.imaginary != _ZERO for group in expansion.groups.values()):
        return None
    try:
        field = _ParametricField(radicals, parameters, x)
        E = field.E
        exponents = [field.element(e.real) for e in exponentials]
        moving: list[tuple[tuple[int, ...], Element[Constant], Element[Constant]]] = []
        constant: list[tuple[Element[Constant], Element[Constant]]] = []
        for vector, group in expansion.groups.items():
            W = E.zero()
            for k, U in zip(vector, exponents):
                if k:
                    W = W + U.scaled(E.Kx.from_int(k))
            a = field.element(group.real)
            pool = constant if field.is_constant(W) else None
            if pool is not None:
                for i, (U, earlier) in enumerate(pool):
                    if U == W:
                        pool[i] = (U, earlier + a)
                        break
                else:
                    pool.append((W, a))
                continue
            for i, (key, U, earlier) in enumerate(moving):
                if U == W:
                    moving[i] = (key, U, earlier + a)
                    break
            else:
                moving.append((vector, W, a))
    except (ValueError, ZeroDivisionError):
        return None
    moving = [(vector, W, a) for vector, W, a in moving if not a.is_zero()]
    if not moving:
        return None
    solved: list[tuple[tuple[int, ...], Element[Constant], Element[Constant]]] = []
    failed: list[tuple[tuple[int, ...], Element[Constant], Element[Constant]]] = []
    for vector, W, a in moving:
        b = solve_rde_on_curve(E, field.basis, field.orders, W.derivative(), a)
        if b is None:
            failed.append((vector, W, a))
        else:
            solved.append((vector, W, b))

    def written(pool: list[tuple[tuple[int, ...], Element[Constant], Element[Constant]]]) -> list[Expr]:
        # b e^W, and b e^W + c e^-W as (b + c) cosh W + (b - c) sinh W when
        # the integrand has the exponentials through sinh and cosh only
        terms: list[Expr] = []
        done: set[int] = set()
        for i, (vector, W, b) in enumerate(pool):
            if i in done:
                continue
            done.add(i)
            used = [e for k, e in zip(vector, exponentials) if k]
            if used and all(e.hyperbolic for e in used):
                partner = next((j for j, (_, U, _) in enumerate(pool) if j not in done and U == -W), None)
                if partner is not None:
                    done.add(partner)
                    other = pool[partner][2]
                    argument = add(*[mul(Integer(k), e.real) for k, e in zip(vector, exponentials) if k])
                    terms.append(add(mul(field.expr(b + other), cosh(argument)),
                                     mul(field.expr(b - other), sinh(argument))))
                    continue
            terms.append(mul(field.expr(b), *[pow(e.atom, Integer(k)) for k, e in zip(vector, exponentials) if k]))
        return terms

    elementary = written(solved)
    rest = written(failed)
    pieces = [(exp(field.constant_expr(W)), field.expr(a)) for W, a in constant if not a.is_zero()]
    integrals: list[tuple[Expr, Expr]] = []
    undecided = False
    for kappa, alpha in pieces:
        try:
            A, N = _integrate_algebraic_part(alpha, x)
        except _Undecided:
            undecided = True
            break
        integrals.append((mul(kappa, A), mul(kappa, N)))
    if not undecided and sum(1 for _, N in integrals if N != _ZERO) > 1:
        undecided = True
    if undecided:
        if not failed:
            return None
        rest.extend(mul(kappa, alpha) for kappa, alpha in pieces)
    else:
        for A, N in integrals:
            elementary.append(A)
            if N != _ZERO:
                rest.append(N)
    answer = add(*elementary)
    if not rest:
        return answer, _ZERO
    if answer == _ZERO:
        return _ZERO, NonElementaryIntegral(f, x)
    return answer, NonElementaryIntegral(add(*rest), x)


# Radicals hidden in transcendental functions

#: the functions `L` of the exponents whose doubles have rational
#: exponentials: `e^{2 \operatorname{atanh} u} = (1 + u)/(1 - u)` and
#: `e^{2 \operatorname{acoth} u} = (u + 1)/(u - 1)`, whatever the branch
#: (`\tanh L = u` or `\coth L = u` gives them)
_HalfLog = Atanh | Acoth


class _HalfLogTerm:
    """A term `q L(u)` of an exponent, `q` rational and `L` one of
    ``atanh``, ``acoth`` of an algebraic function `u`."""

    __slots__ = ('q', 'atom')

    def __init__(self, q: Fraction, atom: _HalfLog) -> None:
        self.q: Final[Fraction] = q
        self.atom: Final[_HalfLog] = atom


def _half_log_terms(argument: Expr, x: Symbol) -> tuple[Expr, list[_HalfLogTerm]]:
    """The exponent split into its terms `q L(u)` and the rest."""
    rest: list[Expr] = []
    terms: list[_HalfLogTerm] = []
    for term in Add.make_args(argument):
        q, atom = term.as_coeff_Mul()
        if isinstance(atom, (Atanh, Acoth)) and isinstance(q, Rational) and _is_algebraic(as_expr(atom.args[0]), x):
            terms.append(_HalfLogTerm(Fraction(q.p, q.q), atom))
        else:
            rest.append(as_expr(term))
    return add(*rest), terms


def _half_log_radicand(atom: _HalfLog) -> Expr:
    """`e^{2 L(u)}`: `(1 + u)/(1 - u)` for ``atanh``, `(u + 1)/(u - 1)` for
    ``acoth``."""
    u = as_expr(atom.args[0])
    if isinstance(atom, Atanh):
        return mul(add(_ONE, u), pow(add(_ONE, mul(Integer(-1), u)), Integer(-1)))
    return mul(add(u, _ONE), pow(add(u, Integer(-1)), Integer(-1)))


def _principal_product(term: _HalfLogTerm) -> Expr:
    """`e^{q L(u)}` as a product of principal powers, the same function at
    every point: `\\operatorname{atanh} u = (\\log(1 + u) - \\log(1 -
    u))/2` with the principal logarithms and `\\operatorname{acoth} u =
    \\operatorname{atanh}(1/u)` (the definitions of the numerical values,
    mpmath's), and `z^r = e^{r \\log z}`."""
    u = as_expr(term.atom.args[0])
    v = u if isinstance(term.atom, Atanh) else pow(u, Integer(-1))
    half = Rational(term.q.numerator, 2 * term.q.denominator)
    return mul(pow(add(_ONE, v), half), pow(add(_ONE, mul(Integer(-1), v)), mul(Integer(-1), half)))


def _is_rational_zero(e: Expr, x: Symbol) -> bool:
    """Whether the rational function ``e`` of ``x`` is zero."""
    return cancel(e) == _ZERO


def _irreducible_radical(R: Expr, n: int, x: Symbol) -> bool:
    """Whether `y^n - R` is irreducible over `\\overline{\\mathbb{Q}}(x)`:
    `R` is not a `p`-th power for a prime `p | n` (Kummer; over an
    algebraically closed field of constants `-4 R^4` is a fourth power,
    so that this is the whole condition), that is the multiplicities of
    the factors of `R` have no common divisor with `n`."""
    from sympy_extras.polys.polytools import sqf_list
    numerator, denominator = cancel(R).as_numer_denom()
    common = n
    for part in (numerator, denominator):
        if not part.has(x):
            continue
        for _, k in sqf_list(part, x)[1]:
            if not isinstance(k, Integer):
                return False
            common = gcd(common, k.p)
    return common == 1


def _mapped_back(e: Expr, x: Symbol, R: Expr, n: int, L: Expr) -> Optional[Expr]:
    """``e``, written in `x` and the principal powers of `R` (equal to
    ``R`` as a rational function) with exponents in `\\mathbb{Z}/n`, with
    each power `R^{k/n}` replaced by `e^{2 k L/n}`, that is `R^{\\lfloor
    k/n \\rfloor} e^{2 (k \\bmod n) L/n}`; ``None`` when ``e``
    has another radical, or a function other than the logarithm, the
    arc tangent and ``atanh``, ``acoth`` (the functions whose derivatives
    are rational in their argument)."""
    rule: dict[Basic, Basic] = {}
    allowed: set[Expr] = set()
    for node in e.atoms(Pow):
        if not isinstance(node, Pow) or isinstance(node.exp, Integer) or not node.base.has(x):
            continue
        if not isinstance(node.exp, Rational) or not node.base.is_rational_function(x):
            return None
        k = mul(node.exp, Integer(n))
        if not isinstance(k, Integer) or not _is_rational_zero(add(node.base, mul(Integer(-1), R)), x):
            return None
        # R^(k/n) = (R^(1/n))^k for the principal powers, so w^k, which is
        # R^(k // n) w^(k % n) (w^n = R)
        whole, part = divmod(k.p, n)
        power = exp(mul(Rational(2 * part, n), L))
        allowed.add(power)
        rule[node] = mul(pow(R, Integer(whole)), power) if part else pow(R, Integer(whole))
    mapped = _xrep(e, rule) if rule else e

    def admissible(node: Expr) -> bool:
        if not node.has(x) or node == x or node in allowed:
            return True
        if isinstance(node, (Add, Mul)):
            return all(admissible(as_expr(a)) for a in node.args)
        if isinstance(node, Pow):
            return isinstance(node.exp, Integer) and admissible(node.base)
        if isinstance(node, (Log, Atan, Atanh, Acoth)):
            return admissible(as_expr(node.args[0]))
        return False

    if not admissible(mapped):
        return None
    return _tidy(_collected(mapped, x, sorted(allowed, key=default_sort_key)), x)


def _collected(e: Expr, x: Symbol, atoms: list[Expr]) -> Expr:
    """``e`` with its terms rational in ``x`` and the ``atoms`` written as
    `\\sum_m c_m(x)\\, m`, `m` the monomials in the atoms and the `c_m` in
    lowest terms (when their common denominator is free of the atoms)."""
    if not atoms:
        return e
    symbols = [unique_dummy('w') for _ in atoms]
    rule: dict[Basic, Basic] = dict(zip(atoms, symbols))
    replaced = _xrep(e, rule)
    algebraic: list[Expr] = []
    other: list[Expr] = []
    for term in Add.make_args(replaced):
        t = as_expr(term)
        (algebraic if t.is_rational_function(x, *symbols) else other).append(t)
    if not algebraic:
        return e
    numerator, denominator = fraction(cancel(add(*algebraic)))
    if any(denominator.has(s) for s in symbols):
        return e
    groups: dict[Expr, Expr] = {}
    for term in Add.make_args(expand(numerator)):
        factors = [as_expr(a) for a in Mul.make_args(term)]
        key = mul(*[a for a in factors if any(a.has(s) for s in symbols)])
        coefficient = mul(*[a for a in factors if not any(a.has(s) for s in symbols)])
        groups[key] = add(groups[key], coefficient) if key in groups else coefficient
    inverse = pow(denominator, Integer(-1))
    collected = add(*[mul(cancel(mul(c, inverse)), key) for key, c in groups.items()], *other)
    back: dict[Basic, Basic] = dict(zip(symbols, atoms))
    return _xrep(collected, back)


def _tidy(e: Expr, x: Symbol) -> Expr:
    """``e`` with its largest subexpressions rational in ``x`` in lowest
    terms (``x/(1 - x) + 1 + 1/(1 - x)`` is ``2/(1 - x)``)."""
    rule: dict[Basic, Basic] = {}

    def visit(node: Expr) -> None:
        if not node.has(x) or isinstance(node, Symbol):
            return
        if node.is_rational_function(x):
            simpler = cancel(node)
            if simpler != node:
                rule[node] = simpler
            return
        if isinstance(node, Mul):
            # the rational factors of a product together
            # (-2*(1/2 - x/2)*exp(atanh(x)/2) is (x - 1)*exp(atanh(x)/2))
            factors = [as_expr(a) for a in node.args]
            rational = [a for a in factors if a.is_rational_function(x)]
            if len(rational) > 1 and any(a.has(x) for a in rational):
                rule[node] = mul(cancel(mul(*rational)),
                                 *[_tidy(a, x) for a in factors if not a.is_rational_function(x)])
                return
        for a in node.args:
            visit(as_expr(a))

    visit(e)
    return _xrep(e, rule) if rule else e


def _integrate_single_radicand(f: Expr, x: Symbol, nodes: dict[Exp, tuple[Expr, list[_HalfLogTerm]]]
                               ) -> Optional[tuple[Expr, Expr]]:
    r"""The integral of ``f``, rational in `x` and in exponentials `e^{c + q
    L(u)}` (`c` constant) of one `L(u)` with `u` rational in `x`: with `w =
    e^{2 L(u)/n}`, a root of
    `y^n = R` for `R = e^{2 L(u)}` rational (`n` the least common
    denominator of the `q/2`: `e^{q L(u)} = w^{q n/2}`), ``f`` is a
    rational function of `x` and `w`, integrated with the principal root `R^{1/n}` in the
    place of `w` (one radicand: the changes of variable of :mod:`.algebraic`
    and Trager's algorithm). When `y^n - R` is irreducible over
    `\overline{\mathbb{Q}}(x)`, `w` and `R^{1/n}` are conjugate over
    `\overline{\mathbb{Q}}(x)` (`w = \zeta R^{1/n}`, `\zeta^n = 1`, on
    each region); an identity `D F = f` of the field and of the logarithms
    and arc tangents of its elements holds with any conjugate, so that the
    answer, written in the powers of `R^{1/n}`, is an antiderivative with
    each power `R^{k/n}` replaced by `w^k = e^{2 k L(u)/n}` (and a proof
    that the integral is not elementary is one for the conjugate). ``None``
    when ``f`` is not of this form or the answer has other radicals."""
    atoms = {term.atom for _, terms in nodes.values() for term in terms}
    if len(atoms) != 1:
        return None
    (atom,) = atoms
    if not as_expr(atom.args[0]).is_rational_function(x):
        return None
    n = 1
    for rest, terms in nodes.values():
        if rest.has(x):
            return None
        for term in terms:
            # e^(q L) = w^(q n/2)
            n = lcm(n, (term.q / 2).denominator)
    R = _half_log_radicand(atom)
    if not _irreducible_radical(R, n, x):
        return None
    w = unique_dummy('w')
    rule: dict[Basic, Basic] = {}
    for node, (rest, terms) in nodes.items():
        k = sum((term.q * n / 2 for term in terms), Fraction(0))
        rule[node] = mul(exp(rest), pow(w, Integer(int(k))))
    g = _xrep(f, rule)
    if not g.is_rational_function(x, w):
        return None
    root = pow(R, Rational(1, n))
    if not (isinstance(root, Pow) and root.base == R):
        return None
    try:
        A, N = risch_integrate_separate(_xrep(g, {w: root}), x)
    except NotImplementedError:
        return None
    L = as_expr(atom)
    mapped = _mapped_back(A, x, R, n, L)
    if mapped is None:
        return None
    if not isinstance(N, NonElementaryIntegral):
        return mapped, _ZERO
    if mapped == _ZERO:
        return _ZERO, NonElementaryIntegral(f, x)
    rest_ = _mapped_back(N.function, x, R, n, L)
    if rest_ is None:
        return None
    return mapped, NonElementaryIntegral(rest_, x)


def _tangent_half_arcs(f: Expr, x: Symbol) -> Expr:
    """``f`` with every `\\tan(k \\arctan(u)/2)` and `\\cot(k
    \\arctan(u)/2)`, `k` odd and `u` algebraic, written through `\\tan(\\arctan(u)/2) =
    u/(1 + \\sqrt{1 + u^2})` (`\\tan(a/2) = \\sin a/(1 + \\cos a)`, and
    `\\cos \\arctan u = 1/\\sqrt{1 + u^2}`, `\\sin \\arctan u = u \\cos
    \\arctan u` for the principal branches, equal off the cuts of the arc
    tangent, which are those of the root), and every `e^{\\sqrt{-1}\\,k
    \\arctan u}`, `k` an integer, as `((1 + \\sqrt{-1}\\, u)/\\sqrt{1 +
    u^2})^k` (`\\cos a + \\sqrt{-1}\\sin a`)."""
    rule: dict[Basic, Basic] = {}
    for node in f.atoms(Tan, Cot):
        if not isinstance(node, (Tan, Cot)):
            continue
        q, atom = as_expr(node.args[0]).as_coeff_Mul()
        if not (isinstance(atom, Atan) and isinstance(q, Rational) and q.q == 2
                and _is_algebraic(as_expr(atom.args[0]), x)):
            continue
        u = as_expr(atom.args[0])
        half = mul(u, pow(add(_ONE, pow(add(_ONE, pow(u, Integer(2))), Rational(1, 2))), Integer(-1)))
        y = unique_dummy('y')
        multiple = _xrep(expand_trig(tan(mul(Integer(q.p), y))), {tan(y): half})
        rule[node] = multiple if isinstance(node, Tan) else pow(multiple, Integer(-1))
    for node in f.atoms(Exp):
        if not isinstance(node, Exp):
            continue
        parts = _complex_parts(as_expr(node.args[0]))
        if parts is None or parts[0] != _ZERO:
            continue
        q, atom = parts[1].as_coeff_Mul()
        if not (isinstance(atom, Atan) and isinstance(q, Integer) and _is_algebraic(as_expr(atom.args[0]), x)):
            continue
        u = as_expr(atom.args[0])
        unit = mul(add(_ONE, mul(I, u)), pow(add(_ONE, pow(u, Integer(2))), Rational(-1, 2)))
        rule[node] = pow(unit, q)
    return _xrep(f, rule) if rule else f


def _integrate_hidden_radicals(f: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """The integral of ``f`` with the algebraic functions written as
    transcendental ones rewritten: the exponentials `e^{c + \\sum q_j
    L_j(u_j)}` (`L` ``atanh`` or ``acoth``, `q_j` rational, `u_j`
    algebraic), the tangents of half arc tangents and `e^{\\sqrt{-1}\\,k
    \\arctan u}`, which the differential extension refuses (``Cannot
    integrate over algebraic extensions``); ``None`` when ``f`` has none
    of them or the rewritten integral is not decided.

    One `L(u)` with `u` rational and constant `c`: the root `w = e^{2
    L(u)/n}` of `y^n = e^{2 L(u)}` (:func:`_integrate_single_radicand`,
    the answer written with `w`); otherwise, or when that fails, each
    `e^{q L(u)}` as a product of principal powers of `1 \\pm u` (`1 \\pm
    1/u` for ``acoth``), the same function at every point."""
    tangents = _tangent_half_arcs(f, x)
    if tangents != f:
        try:
            A, N = risch_integrate_separate(tangents, x)
        except NotImplementedError:
            return None
        if A == _ZERO and isinstance(N, NonElementaryIntegral):
            return _ZERO, NonElementaryIntegral(f, x)
        return A, N
    nodes: dict[Exp, tuple[Expr, list[_HalfLogTerm]]] = {}
    for node in f.atoms(Exp):
        if isinstance(node, Exp):
            rest, terms = _half_log_terms(as_expr(node.args[0]), x)
            if terms:
                nodes[node] = (rest, terms)
    if not nodes:
        return None
    if any(term.q.denominator != 1 for _, terms in nodes.values() for term in terms):
        found = _integrate_single_radicand(f, x, nodes)
        if found is not None:
            return found
    rule: dict[Basic, Basic] = {}
    for node, (rest, terms) in nodes.items():
        rule[node] = mul(exp(rest), *[_principal_product(term) for term in terms])
    rewritten = _xrep(f, rule)
    try:
        A, N = risch_integrate_separate(rewritten, x)
    except NotImplementedError:
        return None
    if A == _ZERO and isinstance(N, NonElementaryIntegral):
        return _ZERO, NonElementaryIntegral(f, x)
    return A, N


def integrate_algebraic_exponential(f: Expr, x: Symbol, stage: Stage = 'any') -> Optional[tuple[Expr, Expr]]:
    r"""The integral of ``f``, a Laurent polynomial in exponentials of
    algebraic functions (``exp``, and ``sin``, ``cos``, ``sinh``, ``cosh``
    through them) or a polynomial in one tangent of an algebraic function
    divided by a power of `1 + \tan^2`, with coefficients algebraic
    functions of ``x``, as
    :func:`~.risch.risch_integrate_separate` returns it: ``(ans, i)`` with
    ``ans`` elementary and ``i`` a :class:`~.risch.NonElementaryIntegral`
    (proved) or ``0``. ``None`` when ``f`` is not such an integrand, has no
    radical (the transcendental Risch algorithm then applies), or the
    integral is not decided (see the module docstring).

    ``stage`` is the place of the call in
    :func:`~.risch.risch_integrate_separate`: ``'first'`` (before the
    changes of variable of :mod:`.algebraic`) integrates only the integrands
    with one radicand rational in `x`, whose curve is cheap, and ``'last'``
    (after them) only the others; ``'any'`` integrates both. The order
    is a choice of speed and of the form of the answer, not of the
    verdict, which both methods decide.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp, sin, sqrt
    >>> from sympy_extras.integrals.risch.algebraic_exponential import integrate_algebraic_exponential
    >>> x = symbols('x')
    >>> integrate_algebraic_exponential(x**2*sqrt(x**3 + 1)*exp(sqrt(x**3 + 1)), x)
    ((2*x**3/3 - 4*sqrt(x**3 + 1)/3 + 2)*exp(sqrt(x**3 + 1)), 0)
    >>> integrate_algebraic_exponential(exp(x)/sqrt(x**3 + 1), x)
    (0, Integral(exp(x)/sqrt(x**3 + 1), x))
    >>> integrate_algebraic_exponential(x**2*sin(sqrt(x**3 + 1)), x)
    (-2*sqrt(x**3 + 1)*cos(sqrt(x**3 + 1))/3 + 2*sin(sqrt(x**3 + 1))/3, 0)

    At the stages ``'last'`` and ``'any'``, an integrand none of these
    methods takes goes on to :mod:`.mixed_exponential`: radicals of
    several radicands mixing ``x`` with the top of the tower
    (:func:`~.mixed_exponential.integrate_mixed_radicals`), and
    exponentials of a radical whose radicand mixes ``x`` with an
    exponential (:func:`~.mixed_exponential.integrate_exponential_of_radical`).
    """
    found = _integrate_algebraic_exponential(f, x, stage)
    if found is None and stage != 'first':
        from .mixed_exponential import integrate_exponential_of_radical, integrate_mixed_radicals
        found = integrate_mixed_radicals(f, x)
        if found is None:
            found = integrate_exponential_of_radical(f, x)
    return found


def _integrate_algebraic_exponential(f: Expr, x: Symbol, stage: Stage) -> Optional[tuple[Expr, Expr]]:
    """:func:`integrate_algebraic_exponential` without
    :mod:`.mixed_exponential`."""
    if not f.has(x):
        return None
    parameters = sorted(f.free_symbols - {x}, key=default_sort_key)
    if parameters and any(a.has(x) for a in f.atoms(Tan, Cot, Log, Atanh, Acoth, Atan)):
        return None
    if not parameters and stage != 'last' and f.has(Atanh, Acoth, Atan):
        found = _integrate_hidden_radicals(f, x)
        if found is not None:
            return found
    radicals = _radicals_of(f, x)
    if not radicals:
        return None
    bases = {r.base for r in radicals if isinstance(r, Pow)}
    plain = len(bases) == 1 and all(b.is_rational_function(x) for b in bases)
    if (stage == 'first' and not plain) or (stage == 'last' and plain):
        return None
    if parameters:
        return _integrate_parametric_exponentials(f, x, parameters)
    arguments = sorted({as_expr(a.args[0]) for a in f.atoms(Tan, Cot) if a.has(x)}, key=default_sort_key)
    if arguments:
        if len(arguments) > 1:
            return None
        if any(a.has(x) for a in f.atoms(Exp, Sin, Cos, Sinh, Cosh)):
            return _integrate_exponentials_tangent(f, x, tan(arguments[0]))
        return _integrate_tangent(f, x, tan(arguments[0]))
    if any(a.has(x) for a in f.atoms(Log)):
        return _integrate_exponentials_logarithms(f, x)
    expansion = _expansion(f, x)
    if expansion is None:
        return None
    return _integrate_exponentials(f, x, expansion)
