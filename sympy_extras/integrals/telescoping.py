"""The Almkvist–Zeilberger algorithm: creative telescoping for definite
integrals of hyperexponential functions, the continuous analogue of
Zeilberger's algorithm (:mod:`sympy_extras.concrete.zeilberger`).

A function `F(x, t)` is *hyperexponential* in `x` and `t` when both
logarithmic derivatives

.. math::

    q = \\frac{\\partial_x F}{F}, \\qquad p = \\frac{\\partial_t F}{F}

are rational functions: products of powers of polynomials and of
exponentials of rational functions, such as `e^{-x^2 - t^2/x^2}`,
`x^a (1 - x)^b (1 - t x)^c` or `e^{-x t}/(x^2 + t^2)`. The algorithm
looks for rational functions `a_0(t), \\ldots, a_J(t)` of `t` alone, not
all zero, and a rational function `R(x, t)` with

.. math::

    \\sum_{j=0}^{J} a_j(t)\\, \\partial_t^j F = \\partial_x \\bigl(R F\\bigr).

Dividing by `F` and writing `p_j = \\partial_t^j F / F` (rational, by the
recursion `p_0 = 1`, `p_{j+1} = \\partial_t p_j + p\\, p_j`) this is the
first order linear differential equation

.. math::

    R' + q R = \\sum_j a_j p_j

for a rational `R` with the `a_j` as unknowns. As in Gosper's algorithm,
the denominator of `R` is bounded by a local analysis at every
irreducible factor `d` of the denominators of `q` and of the `p_j`: with
`k` the order of the pole of `q` at `d` and `m` the order of the pole of
`R`, the pole of `R' + q R` has order `m + 1` (`k \\le 1`, unless `k = 1`
and the residue of `q` is the positive integer `m`, when the leading terms
cancel) or `m + k` (`k \\ge 2`), which must not exceed the pole order of
the right hand side. The degree of the numerator is bounded likewise at
infinity. What remains is a linear system over `\\mathbb{Q}(t)` for the
coefficients of the numerator and the `a_j`; the order `J` is increased
until it has a solution.

Integrating over `x` gives, for the definite integral
`I(t) = \\int_a^b F\\, dx`, the linear differential equation

.. math::

    \\sum_j a_j(t)\\, I^{(j)}(t) = \\bigl[R F\\bigr]_{x=a}^{x=b},

whose right hand side vanishes at natural boundaries. The equation is
solved by the linear ODE solvers of :mod:`sympy_extras.solvers.linear_ode`
(the classical hints of :mod:`sympy_extras.solvers.dsolve` when they do
not give a basis) and the constants are
fixed by the values of the integral (and its derivatives) at a convenient
point, computed by
:func:`~sympy_extras.integrals.definite.definite_integral`. This is the
*holonomic* method of definite integration: it applies to integrands
outside the tables of Mellin transforms, and the differential equation
is an answer in itself when it has no closed form solution. Chyzak's
algorithm, which does the same for general D-finite integrands (Bessel
functions, orthogonal polynomials, ...), is in
:mod:`sympy_extras.integrals.dfinite`.

The module works on the expressions of the core and imports no SymPy:
the polynomials in `x` have their coefficients in the field
`\\mathbb{Q}(i)(t, \\ldots)` of the typed polynomial layer (factored over
`\\mathbb{Q}` or `\\mathbb{Q}(i)`), the limits at the bounds are the native
ones; the values of the integral at a point and its numerical check are
those of the native :func:`~sympy_extras.integrals.definite.definite_integral`
and :func:`~sympy_extras.integrals.definite.verify_numerically`, and an
equation which the linear solvers leave unsolved goes to the classical
hints of the native :func:`~sympy_extras.solvers.dsolve.dsolve`.
:mod:`.telescoping_sympy` is the old interface on SymPy objects.

Examples
========

>>> from sympy_extras.core import symbols, oo
>>> from sympy_extras.functions import exp
>>> from sympy_extras.integrals.telescoping import almkvist_zeilberger, holonomic_ode
>>> x = symbols('x')
>>> t = symbols('t', positive=True)
>>> almkvist_zeilberger(exp(-x**2 - t**2/x**2), x, t)
DifferentialTelescoper([-4, 0, 1], 2/x)
>>> holonomic_ode(exp(-x**2)*exp(2*x*t), x, -oo, oo, t)
Eq(-2*t*I(t) + Derivative(I(t), t), 0)

References
==========

.. [AZ] G. Almkvist, D. Zeilberger, The method of differentiating under
   the integral sign, Journal of Symbolic Computation 10 (1990), 571–591.
.. [Koutschan] C. Koutschan, Advanced applications of the holonomic
   systems approach, PhD thesis, RISC, Johannes Kepler University Linz,
   2009, chapter 2.
.. [PWZ] M. Petkovšek, H. Wilf, D. Zeilberger, A = B, A K Peters, 1996,
   chapter 6 (the discrete algorithm, of which this is the analogue).
.. [Chyzak] F. Chyzak, An extension of Zeilberger's fast algorithm to
   general holonomic functions, Discrete Mathematics 217 (2000), 115–134.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Final, Optional, Sequence

from sympy_extras._timeout import attempt
from sympy_extras.assumptions.ask import Assumptions
from sympy_extras.assumptions.limits import limit
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import Boolean, BooleanTrue, to_boolean
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import Function, diff, expand
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, Integer, NaN, ComplexInfinity, Number, Rational, nan, oo, zoo
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Exp
from sympy_extras.functions.elementary.hyperbolic import Cosh, Coth, Csch, Sech, Sinh, Tanh
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan
from sympy_extras.polys.domains.gaussiandomains import QQ_I, GaussianRational
from sympy_extras.polys.domains.sparsefractionfield import SparseFracElement, SparseFractionField
from sympy_extras.polys.domains.sparsepolynomialring import RationalPolynomialRing, SparsePolynomialRing
from sympy_extras.polys.polyclasses import DensePoly
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, cancel, gcd_list, lcm_list
from sympy_extras.polys.rationaltools import together
from sympy_extras.polys.rings import PolyElement, PolyRing
from sympy_extras.settings import settings
from sympy_extras.simplify.simplify import simplify
from .conditions import ConditionalValue
from .holonomic_constants import Interval

__all__ = ['DifferentialTelescoper', 'logarithmic_derivative', 'is_hyperexponential',
           'almkvist_zeilberger', 'holonomic_ode', 'holonomic_integral', 'ShiftTelescoper', 'shift_telescoper',
           'shift_integral']

_ZERO = Integer(0)
_ONE = Integer(1)

#: the trigonometric and hyperbolic functions written as exponentials
_TRIGONOMETRIC: Final[tuple[type, ...]] = (Sin, Cos, Tan, Cot, Sec, Csc, Sinh, Cosh, Tanh, Coth, Sech, Csch)

#: what the polynomial layer raises on an expression it cannot take
_POLYNOMIAL_FAILURES = (BasePolynomialError, ValueError, TypeError, NotImplementedError, ZeroDivisionError)


class DifferentialTelescoper:
    """The output of the Almkvist–Zeilberger algorithm for ``F(x, t)``.

    Attributes
    ==========

    coefficients : list of Expr
        The polynomials ``a_0(t), ..., a_J(t)`` of the differential
        equation, without common factors.
    certificate : Expr
        The function ``R(x, t)`` with ``G = R*F`` (a rational function of
        ``x`` for a hyperexponential ``F``, and for a sum of such terms
        the sum of their certificates weighted by the terms).
    term, x, t
        The input.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.telescoping import almkvist_zeilberger
    >>> x, t = symbols('x t')
    >>> telescoper = almkvist_zeilberger(1/(x**2 + t**2), x, t)
    >>> telescoper.order, telescoper.operator()
    (1, t*Derivative(I(t), t) + I(t))
    >>> telescoper.check()
    True
    """

    def __init__(self, term: Expr, x: Symbol, t: Symbol, coefficients: Sequence[Expr], certificate: Expr) -> None:
        self.term: Final[Expr] = term
        self.x: Final[Symbol] = x
        self.t: Final[Symbol] = t
        self.coefficients: Final[list[Expr]] = list(coefficients)
        self.certificate: Final[Expr] = certificate

    @property
    def order(self) -> int:
        return len(self.coefficients) - 1

    def operator(self, name: str = 'I') -> Expr:
        """``sum_j a_j(t) I^(j)(t)``, the left hand side of the equation
        satisfied by the integral over ``x``, in the function ``I(t)``."""
        f = Function(name)(self.t)
        return add(*[mul(a, diff(f, (self.t, j))) for j, a in enumerate(self.coefficients)])

    def check(self) -> bool:
        """Verify ``sum_j a_j d^j F/dt^j = d(R F)/dx`` by simplification."""
        if self._check_by_terms():
            return True
        F = self.term
        lhs = add(*[mul(a, diff(F, (self.t, j))) for j, a in enumerate(self.coefficients)])
        difference = (lhs - diff(self.certificate*F, self.x))/F
        if difference.has(*_TRIGONOMETRIC):
            difference = difference.rewrite(Exp)
        difference = cancel(expand(difference))
        return difference == _ZERO or simplify(difference) == _ZERO

    def _check_by_terms(self) -> bool:
        """The identity proved on hyperexponential terms: with ``T`` the
        terms of ``F`` and ``U`` those of ``G = R F``,
        ``sum_j a_j d^j T/dt^j = T sum_j a_j p_j`` and ``dU/dx = q_U U`` with
        rational ``p_j`` and ``q_U``, and the rational coefficients of the
        similar terms add up to zero. ``False`` when this does not prove
        it (the expression is then simplified as a whole)."""
        x, t = self.x, self.t
        try:
            G = self.certificate*self.term
            if self.certificate.is_rational_function(x, t) is not True:
                G = cancel(G)
            # (representative term, sum of the rational coefficients of the
            # terms similar to it)
            groups: list[tuple[Expr, Expr]] = []

            def collect(T: Expr, c: Expr) -> None:
                for i, (S, sum_) in enumerate(groups):
                    ratio = cancel(T/S)
                    if ratio.is_rational_function(x, t) is True:
                        groups[i] = (S, sum_ + ratio*c)
                        return
                groups.append((T, c))

            for T in _terms(self.term, x, t):
                p = logarithmic_derivative(T, t)
                if p is None:
                    return False
                pj: Expr = _ONE
                total = self.coefficients[0]
                for a in self.coefficients[1:]:
                    pj = cancel(diff(pj, t) + p*pj)
                    total = total + a*pj
                collect(T, total)
            for U in _terms(G, x, t):
                q = logarithmic_derivative(U, x)
                if q is None:
                    return False
                collect(U, -q)
            return bool(groups) and all(cancel(sum_) == _ZERO for _, sum_ in groups)
        except _POLYNOMIAL_FAILURES:
            return False

    def __repr__(self) -> str:
        return "DifferentialTelescoper(%s, %s)" % (self.coefficients, self.certificate)


def logarithmic_derivative(F: Expr, x: Symbol) -> Optional[Expr]:
    """``diff(F, x)/F`` as a rational function of ``x`` (cancelled), or
    ``None`` when it is not one.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.telescoping import logarithmic_derivative
    >>> x, t = symbols('x t')
    >>> logarithmic_derivative(x**t*exp(-x**2), x)
    (t - 2*x**2)/x
    >>> logarithmic_derivative(exp(exp(x)), x) is None
    True
    """
    if F == _ZERO:
        return None
    try:
        ratio = cancel(diff(F, x)/F)
        if ratio.has(Exp) and ratio.is_rational_function(x) is not True:
            # powers written as exponentials of logarithms
            ratio = cancel(expand(ratio, power_exp=True, log=True))
    except _POLYNOMIAL_FAILURES:
        return None
    if ratio.is_rational_function(x) is not True:
        return None
    return ratio


def is_hyperexponential(F: ExprLike, x: Symbol, t: Symbol) -> bool:
    """Whether both logarithmic derivatives of ``F`` are rational
    functions of ``x`` and ``t``.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp, sin
    >>> from sympy_extras.integrals.telescoping import is_hyperexponential
    >>> x, t = symbols('x t')
    >>> is_hyperexponential(exp(-x*t)*x**3/(x**2 + t**2), x, t)
    True
    >>> is_hyperexponential(exp(-x*t)*sin(x), x, t)
    False
    """
    F_ = to_expr(F)
    q = logarithmic_derivative(F_, x)
    p = logarithmic_derivative(F_, t)
    return (q is not None and p is not None and q.is_rational_function(x, t) is True
            and p.is_rational_function(x, t) is True)


# ---------------------------------------------------------------------------
# Rational functions of x over the field of the parameters: the domain
# QQ_I(t, ...) of the typed polynomial layer (one element type whether I
# occurs or not), factored over QQ or over QQ_I as SymPy's QQ(t) and
# QQ_I(t) factor

Element = SparseFracElement[GaussianRational]
KPoly = DensePoly[Element]


def _real(f: PolyElement[GaussianRational]) -> bool:
    return all(not c.y for c in f.terms.values())


class _GaussianPolynomialRing(SparsePolynomialRing[GaussianRational]):
    """``QQ_I[y1, ..., yk]`` whose fractions are cancelled as SymPy's
    ``QQ(y1, ...)`` cancels them when the coefficients are rational (the
    integer contents, the sign of the denominator), and with a monic
    denominator otherwise."""

    def __init__(self, names: Sequence[str]) -> None:
        super().__init__(QQ_I, names)
        self.rational: Final[RationalPolynomialRing] = RationalPolynomialRing(names)

    def _to_rational(self, f: PolyElement[GaussianRational]) -> PolyElement[Fraction]:
        return self.rational.ring.from_dict({m: c.x for m, c in f.terms.items()})

    def _from_rational(self, f: PolyElement[Fraction]) -> PolyElement[GaussianRational]:
        return self.ring.from_dict({m: GaussianRational(c) for m, c in f.terms.items()})

    def gcd(self, a: PolyElement[GaussianRational], b: PolyElement[GaussianRational]) -> PolyElement[GaussianRational]:
        if _real(a) and _real(b):
            return self._from_rational(self.rational.gcd(self._to_rational(a), self._to_rational(b)))
        return super().gcd(a, b)

    def cancel(self, f: PolyElement[GaussianRational], g: PolyElement[GaussianRational]
               ) -> tuple[PolyElement[GaussianRational], PolyElement[GaussianRational]]:
        if not f.terms:
            return f, self.one
        if _real(f) and _real(g):
            p, q = self.rational.cancel(self._to_rational(f), self._to_rational(g))
            return self._from_rational(p), self._from_rational(q)
        h = super().gcd(f, g)
        numerator, denominator = f.exquo(h), g.exquo(h)
        inverse = QQ_I.invert(denominator.LC)
        return numerator.mul_ground(inverse), denominator.mul_ground(inverse)


class _FunctionField(SparseFractionField[GaussianRational]):
    """The field ``QQ_I(y1, ..., yk)`` of the coefficients, with the
    factorisation of the polynomials over it in one more variable: over
    ``QQ`` (Gauss's lemma: the factors of the numerator over ``QQ[x, y]``
    which depend on ``x``) unless ``gaussian``, over ``QQ_I`` then."""

    def __init__(self, names: Sequence[str], gaussian: bool) -> None:
        super().__init__(_GaussianPolynomialRing(names))
        self.variables: Final[list[str]] = list(names)
        self.gaussian: Final[bool] = gaussian

    def factor_dense(self, f: list[Element]) -> tuple[Element, list[tuple[list[Element], int]]]:
        if not f:
            return self.zero, []
        ring = self.ring
        common = ring.one
        for c in f:
            common = ring.lcm(common, c.denom)
        n = len(f) - 1
        terms: dict[tuple[int, ...], GaussianRational] = {}
        for i, c in enumerate(f):
            for m, value in (c.numer*common.exquo(c.denom)).terms.items():
                terms[(n - i,) + m] = value
        variables = ['_kfx'] + self.variables
        found: list[tuple[dict[tuple[int, ...], GaussianRational], int]] = []
        if self.gaussian or not all(not c.y for c in terms.values()):
            from sympy_extras.polys.gaussianfactor import gaussian_factor_list
            G = PolyRing(QQ_I, variables)
            _, factors = gaussian_factor_list(G.from_dict(terms), False)
            found = [(dict(g.terms), k) for g, k in factors]
        else:
            rational = Poly.from_dict({m: c.x for m, c in terms.items()}, *[Symbol(v) for v in variables])
            _, poly_factors = rational.factor_list()
            found = [({m: GaussianRational(c) for m, c in g.rep.terms.items()}, k) for g, k in poly_factors]
        result: list[tuple[list[Element], int]] = []
        product = self.one
        for g, k in found:
            degree = max(m[0] for m in g)
            if degree == 0:
                continue
            by_degree: dict[int, dict[tuple[int, ...], GaussianRational]] = {}
            for m, value in g.items():
                by_degree.setdefault(m[0], {})[m[1:]] = value
            dense = [self.from_ring(ring.ring.from_dict(by_degree.get(degree - i, {}))) for i in range(degree + 1)]
            result.append((dense, k))
            product = self.mul(product, self.pow(dense[0], k))
        return self.quo(f[0], product), result


def _generators(e: Expr, x: Symbol, found: list[Expr]) -> None:
    """The generators of ``e`` as a rational function over ``QQ_I``
    (its symbols, and the other atoms such as ``pi`` or ``sqrt(2)``, taken
    as transcendental as SymPy's polynomial domains take them); ``x``
    excluded, ``ValueError`` when it occurs inside one."""
    if isinstance(e, (Add, Mul)):
        for a in e.args:
            if isinstance(a, Expr):
                _generators(a, x, found)
        return
    if isinstance(e, Pow) and isinstance(e.exp, Integer):
        _generators(e.base, x, found)
        return
    if isinstance(e, Rational) or e == I:
        return
    if e == x:
        return
    if isinstance(e, Number) or e.has(x):
        raise ValueError("%s is not a rational function of %s" % (e, x))
    if e not in found:
        found.append(e)


class _Context:
    """Rational functions of ``x`` with their coefficients in the field of
    the generators of the given expressions (the typed polynomials know
    their variables by name: every generator is renamed)."""

    def __init__(self, exprs: Sequence[Expr], x: Symbol, generators: Sequence[Expr] = (),
                 gaussian: bool = False) -> None:
        found: list[Expr] = list(generators)
        for e in exprs:
            _generators(e, x, found)
        found = sorted(found, key=lambda g: g.sort_key()) if not generators else found
        self.x: Final[Symbol] = x
        self.generators: Final[list[Expr]] = found
        self.gaussian: Final[bool] = gaussian or any(e.has(I) for e in exprs)
        names = ['_k%d' % i for i in range(len(found))] or ['_k']
        self.renamed: Final[dict[Basic, Basic]] = {g: Symbol(name) for g, name in zip(found, names)}
        self.restored: Final[dict[Basic, Basic]] = {Symbol(name): g for g, name in zip(found, names)}
        self.variable: Final[Symbol] = Symbol('_kx')
        self.renamed[x] = self.variable
        self.restored[self.variable] = x
        self.field: Final[_FunctionField] = _FunctionField(names, self.gaussian)

    def covers(self, exprs: Sequence[Expr]) -> bool:
        """Whether the expressions are rational functions over the field
        (whose elements may have Gaussian coefficients in any case)."""
        found: list[Expr] = list(self.generators)
        for e in exprs:
            _generators(e, self.x, found)
        return len(found) == len(self.generators)

    def extended(self, exprs: Sequence[Expr], gaussian: bool = False) -> _Context:
        """The context of the generators of ``exprs`` too."""
        found: list[Expr] = list(self.generators)
        for e in exprs:
            _generators(e, self.x, found)
        return _Context(exprs, self.x, found, self.gaussian or gaussian)

    def _internal(self, e: Expr) -> Expr:
        return as_expr(e.xreplace(self.renamed))

    def restore(self, e: Expr) -> Expr:
        return as_expr(e._xreplace_evaluated(self.restored))

    def element(self, e: Expr) -> Element:
        """An expression free of ``x`` as an element of the field."""
        return self.field.from_expr(self._internal(e))

    def element_expr(self, c: Element) -> Expr:
        return self.restore(self.field.to_expr(c))

    def poly(self, e: Expr) -> KPoly:
        """A polynomial in ``x`` with coefficients in the field."""
        return DensePoly.from_expr(expand(self._internal(e)), self.variable, self.field)

    def from_elements(self, coefficients: list[Element]) -> KPoly:
        return DensePoly(coefficients, self.field, self.variable)

    def constant(self, c: Element) -> KPoly:
        return self.from_elements([c])

    def poly_expr(self, p: KPoly) -> Expr:
        return self.restore(p.to_expr())

    def fraction(self, e: Expr) -> tuple[KPoly, KPoly]:
        """Numerator and denominator of a rational function of ``x``."""
        numerator, denominator = together(e).as_numer_denom()
        return self.poly(numerator), self.poly(denominator)

    def fraction_expr(self, numerator: KPoly, denominator: KPoly) -> Expr:
        return cancel(self.poly_expr(numerator)/self.poly_expr(denominator))

    def convert(self, p: KPoly, other: _Context) -> KPoly:
        """A polynomial of the context ``other`` in this one."""
        return self.poly(other.poly_expr(p)) if other is not self else p


def _context(exprs: Sequence[Expr], x: Symbol) -> Optional[_Context]:
    try:
        return _Context(exprs, x)
    except ValueError:
        return None


def _nullspace(rows: Sequence[Sequence[Expr]], columns: int) -> Optional[list[list[Expr]]]:
    """The canonical basis of the null space of a matrix of rational
    functions (SymPy's ``Matrix.nullspace``: a vector per free column of
    the reduced row echelon form, its free coordinate one), over the
    field of the generators of the entries; ``None`` when an entry is not
    a rational function."""
    K = _context([e for row in rows for e in row], Dummy('_kn'))
    if K is None:
        return None
    try:
        converted = [[K.element(e) for e in row] for row in rows]
    except _POLYNOMIAL_FAILURES:
        return None
    return [[K.element_expr(v) for v in vector] for vector in K.field.nullspace(converted, columns)]


def _positive_integer(e: Expr) -> Optional[int]:
    e_ = cancel(e)
    if isinstance(e_, Integer) and e_.p > 0:
        return e_.p
    return None


def _irreducibles(P: KPoly) -> list[tuple[KPoly, int]]:
    """``(factor, multiplicity)`` for the monic irreducible factors of
    ``P`` which depend on the variable."""
    _, factors = P.factor_list()
    return [(d.monic(), k) for d, k in factors if d.degree > 0]


def _denominator_bound(K: _Context, A: KPoly, B: KPoly, denominators: Sequence[KPoly]) -> KPoly:
    """The polynomial ``D`` the denominator of ``R`` divides, from the
    local analysis of ``R' + q R = S`` at the irreducible factors of the
    denominators of ``q = A/B`` and of the ``p_j`` (see the module
    documentation)."""
    # factor -> (order in B, max order in the p_j)
    factors: list[tuple[KPoly, int, int]] = [(d, k, 0) for d, k in _irreducibles(B)]
    for L in denominators:
        for d, k in _irreducibles(L):
            for i, (e, order_b, order_s) in enumerate(factors):
                if e == d:
                    factors[i] = (e, order_b, max(order_s, k))
                    break
            else:
                factors.append((d, 0, k))
    D = K.constant(K.field.one)
    for d, k, order_s in factors:
        if k <= 1:
            m = order_s - 1
            if k == 1:
                # a simple pole of q with a positive integer residue rho
                # allows a pole of order rho of R (the leading terms cancel);
                # the residue at a root of d is A/(cofactor*d') there (the
                # bug: without d' the residue at the roots of x**2 + x + 1
                # was 1 + 2*x, not 1, and x**(t - 1)*(x**2 + x + 1)*exp(-x)
                # got no first-order recurrence)
                cofactor = B.quo(d)
                try:
                    residue: Optional[KPoly] = (A*(cofactor*d.diff()).invert(d)).rem(d)
                except _POLYNOMIAL_FAILURES:
                    residue = None
                if residue is not None and residue.degree <= 0:
                    rho = _positive_integer(K.element_expr(residue.LC) if not residue.is_zero else _ZERO)
                    if rho is not None:
                        m = max(m, rho)
        else:
            m = order_s - k
        if m > 0:
            D = D*d**m
    return D


def _degree(P: KPoly) -> Optional[int]:
    """The degree, ``None`` (minus infinity) for the zero polynomial."""
    return None if P.is_zero else P.degree


def _numerator_degree(K: _Context, A: KPoly, B: KPoly, D: KPoly, degree_s: int) -> int:
    """The bound on the degree of the numerator ``N`` of ``R = N/D``
    from the behaviour at infinity."""
    degree_a = _degree(A)
    degree_q = None if degree_a is None else degree_a - B.degree
    if degree_q is not None and degree_q >= 0:
        n = degree_s + D.degree - degree_q
    elif degree_q == -1:
        n = degree_s + D.degree + 1
        # R' + q R ~ (n - deg D + rho_oo) x^(n - deg D - 1) may cancel
        rho = K.element_expr(K.field.quo(A.LC, B.LC))
        zero = _positive_integer(-rho)
        if zero is not None:
            n = max(n, D.degree + zero)
        elif rho == _ZERO:
            n = max(n, D.degree)
    else:
        n = degree_s + D.degree + 1
    return max(n, 0)


def _coefficient(P: KPoly, i: int) -> Element:
    return P.coeff(i)


def _telescope(q: Expr, p: Expr, x: Symbol, t: Symbol, order: int) -> Optional[tuple[list[Expr], Expr]]:
    """``(a_0, ..., a_J, R)`` for the given order ``J``, or ``None``."""
    ps: list[Expr] = [_ONE]
    for _ in range(order):
        ps.append(cancel(diff(ps[-1], t) + p*ps[-1]))
    return _telescope_on(q, ps, x, t)


def _telescope_on(q: Expr, ps: Sequence[Expr], x: Symbol, t: Symbol) -> Optional[tuple[list[Expr], Expr]]:
    """``(a_0, ..., a_J, R)`` with ``R' + q R = sum_j a_j p_j`` for the
    rational functions ``p_j`` (``d^j F/dt^j / F``, or ``F(t + j)/F(t)``
    for a recurrence), ``None`` when there is none with a rational
    ``R``."""
    K = _context([q] + list(ps), x)
    if K is None:
        return None
    try:
        A, B = K.fraction(q)
        fractions = [K.fraction(pj) for pj in ps]
    except _POLYNOMIAL_FAILURES:
        return None
    denominators = [Lj for _, Lj in fractions]
    D = _denominator_bound(K, A, B, denominators)
    degree_s = max(P.degree - Lj.degree for P, Lj in fractions if not P.is_zero)
    n = _numerator_degree(K, A, B, D, degree_s)
    L = K.constant(K.field.one)
    for _, Lj in fractions:
        L = L.lcm(Lj)
    # B L (N' D - N D') + A L N D = B D^2 sum_j a_j (L / L_j) P_j: a
    # column per coefficient of N = sum c_i x**i and per a_j
    columns: list[KPoly] = []
    x_ = K.from_elements([K.field.one, K.field.zero])
    D_prime = D.diff()
    for i in range(n + 1):
        monomial = x_**i
        derivative = K.from_elements([K.field.from_int(i)])*x_**(i - 1) if i else K.constant(K.field.zero)
        columns.append(B*L*(derivative*D - monomial*D_prime) + A*L*monomial*D)
    for P, Lj in fractions:
        columns.append(-(B*D*D*L.quo(Lj)*P))
    height = max(c.degree for c in columns) + 1
    if height <= 0:
        return None
    rows = [[_coefficient(c, height - 1 - r) if r >= height - 1 - c.degree else K.field.zero for c in columns]
            for r in range(height)]
    for vector in K.field.nullspace(rows, len(columns)):
        a_values = [K.element_expr(v) for v in vector[n + 1:]]
        if all(v == _ZERO for v in a_values):
            continue
        N_value = K.from_elements(list(reversed(vector[:n + 1])))
        R = K.fraction_expr(N_value, D)
        normalized, factor_ = _normalized(a_values, t)
        return normalized, cancel(R*factor_)
    return None


def _normalized(values: list[Expr], t: Symbol) -> tuple[list[Expr], Expr]:
    """The coefficients cleared of denominators and common factors, and
    the factor they were multiplied by (which the certificate gets too)."""
    denominators = [together(v).as_numer_denom()[1] for v in values]
    try:
        scale = lcm_list(denominators)
        scaled = [cancel(v*scale) for v in values]
        common = gcd_list([v for v in scaled if v != _ZERO])
    except _POLYNOMIAL_FAILURES:
        scale, scaled, common = _ONE, values, _ONE
    result = [cancel(v/common) for v in scaled]
    factor_ = cancel(scale/common)
    # a positive leading coefficient of the highest order term
    lead = result[-1]
    negative = lead.is_negative is True
    if not negative and lead.is_number is False and lead.is_polynomial(t) is True:
        try:
            negative = Poly(lead, t).LC().is_negative is True
        except _POLYNOMIAL_FAILURES:
            negative = False
    if negative:
        result = [-v for v in result]
        factor_ = -factor_
    return result, factor_


def _terms(F: Expr, x: Symbol, t: Symbol) -> list[Expr]:
    """``F`` as a sum of hyperexponential terms (trigonometric and
    hyperbolic functions rewritten as exponentials), or ``[]``."""
    G = F
    if G.has(*_TRIGONOMETRIC):
        G = G.rewrite(Exp)
    G = expand(G)
    terms = list(Add.make_args(G))
    if all(is_hyperexponential(term, x, t) for term in terms):
        return terms
    if is_hyperexponential(F, x, t):
        return [F]
    return []


def almkvist_zeilberger(F: ExprLike, x: Symbol, t: Symbol, max_order: int = 4,
                        min_order: int = 0) -> Optional[DifferentialTelescoper]:
    """The Almkvist–Zeilberger algorithm for a hyperexponential ``F(x, t)``,
    or a sum of hyperexponential terms sharing the same equation.

    Parameters
    ==========

    F : Expr
        The integrand, hyperexponential in ``x`` and ``t`` (see
        :func:`is_hyperexponential`); ``sin``, ``cos``, ``sinh``, ``cosh``
        are rewritten as exponentials and the terms telescoped one by one.
    x : Symbol
        The integration variable.
    t : Symbol
        The parameter.
    max_order, min_order : int
        The orders ``J`` of the differential equation tried.

    Returns
    =======

    A :class:`DifferentialTelescoper` with the coefficients ``a_j(t)`` and
    the certificate ``R``, or ``None`` when no equation of order at most
    ``max_order`` exists (or the terms of a sum have different ones).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.telescoping import almkvist_zeilberger
    >>> x, t = symbols('x t')
    >>> telescoper = almkvist_zeilberger(1/(x**2 + t**2), x, t)
    >>> telescoper.coefficients, telescoper.certificate
    ([1, t], -x)
    >>> telescoper.check()
    True
    >>> almkvist_zeilberger(exp(-x**2)*exp(2*x*t), x, t).coefficients
    [-2*t, 1]
    """
    F_ = to_expr(F)
    terms = _terms(F_, x, t)
    if not terms:
        return None
    found: list[tuple[list[Expr], Expr, Expr]] = []
    for term in terms:
        q = logarithmic_derivative(term, x)
        p = logarithmic_derivative(term, t)
        if q is None or p is None:
            return None
        result: Optional[tuple[list[Expr], Expr]] = None
        for order in range(min_order, max_order + 1):
            result = _telescope(q, p, x, t, order)
            if result is not None:
                break
        if result is None:
            return None
        found.append((result[0], result[1], term))
    coefficients = found[0][0]
    for other, _, _ in found[1:]:
        if len(other) != len(coefficients) or any(cancel(a - b) != _ZERO for a, b in zip(other, coefficients)):
            # the terms of the sum satisfy different equations: the
            # least common left multiple is not computed
            return None
    if len(found) == 1:
        certificate = found[0][1]
    else:
        certificate = cancel(add(*[R*term for _, R, term in found])/F_)
    return DifferentialTelescoper(F_, x, t, coefficients, certificate)


# ---------------------------------------------------------------------------
# The differential equation of the integral, and its solution

def _boundary(G: Expr, x: Symbol, point: Expr, direction: str, assumptions: Assumptions) -> Optional[Expr]:
    """The limit of the certificate at an end of a piece of the range;
    ``None`` when it is infinite or does not exist (the bug: the
    certificate ``-sin(t*x)/t`` of ``sin(t*x)/(x*(1 + x**2))`` oscillates at
    infinity, and the equation came out with the right-hand side
    ``AccumBounds(-1/t, 1/t)``)."""
    from sympy_extras.core.accumbounds import AccumBounds
    from sympy_extras.core.limits import Limit
    value = attempt(lambda: limit(G, x, point, direction, assumptions), settings.timeout, native=True)
    if value is None or value.has(nan, zoo, oo, -oo, NaN, ComplexInfinity, Piecewise, AccumBounds, Limit) \
            or value.has(x):
        return None
    return value


def _cuts(G: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions) -> list[Expr]:
    """The points of ``(a, b)``, sorted, where the certificate ``G`` may be
    discontinuous (its poles, the zeros of the arguments of its logarithms,
    ...: :func:`~sympy_extras.integrals.antiderivative.discontinuities`);
    none when they cannot be placed, a position depending on the
    parameter (the value then holds where the integral converges, as
    documented)."""
    from .antiderivative import discontinuities
    found = attempt(lambda: discontinuities(G, x, a, b, assumptions), settings.timeout, native=True)
    return [] if found is None else found


def _equation(coefficients: Sequence[Expr], G: Expr, x: Symbol, a: Expr, b: Expr, t: Symbol,
              assumptions: Assumptions, name: str) -> Optional[Eq]:
    """``sum_j a_j I^(j) = [G]_a^b`` (the boundary values as limits, the
    range cut at the points inside it where ``G`` may be discontinuous
    and the one-sided limits taken there), ``None`` when one of them is
    not finite: the integral then diverges (the bug, sympy/sympy#32047
    HA6: ``t/(1 - x)**2`` over ``(0, 2)`` was ``-2*t``, the certificate
    taken at the ends only)."""
    ends = [a] + _cuts(G, x, a, b, assumptions) + [b]
    total: Expr = _ZERO
    for left, right in zip(ends, ends[1:]):
        upper = _boundary(G, x, right, '-', assumptions)
        lower = _boundary(G, x, left, '+', assumptions)
        if upper is None or lower is None:
            return None
        total = add(total, upper, -lower)
    f = Function(name)(t)
    operator = add(*[mul(c, diff(f, (t, j))) for j, c in enumerate(coefficients)])
    return Eq(operator, simplify(total))


def holonomic_ode(F: ExprLike, x: Symbol, a: ExprLike, b: ExprLike, t: Symbol,
                  assumptions: Assumptions = None, name: str = 'I') -> Optional[Eq]:
    """The linear differential equation ``sum_j a_j(t) I^(j)(t) = [R F]_a^b``
    satisfied by ``I(t) = Integral(F, (x, a, b))``, with the boundary
    values taken as limits under the assumptions; ``None`` when no
    telescoper is found or a boundary limit is not finite. The range is
    cut at the points inside it where the certificate ``R F`` may be
    discontinuous (its poles, the zeros of the arguments of its
    logarithms), with one-sided limits there: an infinite one means that
    the integral diverges, and gives ``None`` (``definite_integral``
    gives ``oo`` or ``-oo`` for it); a point whose position against the
    range depends on the parameter is not cut, the equation holding
    where the integral converges (see ``docs/conventions.md``).

    Examples
    ========

    >>> from sympy_extras.core import symbols, oo
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.telescoping import holonomic_ode
    >>> x, t = symbols('x t')
    >>> holonomic_ode(exp(-x**2)*exp(2*x*t), x, -oo, oo, t)
    Eq(-2*t*I(t) + Derivative(I(t), t), 0)
    """
    F_ = to_expr(F)
    telescoper = almkvist_zeilberger(F_, x, t)
    if telescoper is None:
        return None
    return _equation(telescoper.coefficients, telescoper.certificate*F_, x, to_expr(a), to_expr(b), t, assumptions,
                     name)


def _initial_values(F: Expr, x: Symbol, a: Expr, b: Expr, t: Symbol, t0: Expr, order: int,
                    assumptions: Assumptions) -> Optional[list[Expr]]:
    """``I^(j)(t0)`` for ``j < order`` by integrating ``d^j F/dt^j`` at
    ``t = t0`` (differentiation under the integral sign), or ``None``."""
    from sympy_extras.solvers.linear_ode import has_integral
    from .definite import definite_integral
    values: list[Expr] = []
    for j in range(order):
        integrand = as_expr(diff(F, (t, j)).subs(t, t0))
        value = attempt(lambda: definite_integral(integrand, (x, a, b), assumptions, special_values=False),
                        settings.timeout, native=True)
        if value is None or has_integral(value) or value.has(Piecewise, nan, zoo, oo, -oo):
            return None
        values.append(value)
    return values


def _general_solution(coefficients: Sequence[Expr], rhs: Expr, t: Symbol,
                      equation: Eq) -> Optional[tuple[Expr, list[Symbol]]]:
    """The general solution of ``sum_j a_j I^(j) = rhs`` with its
    constants: a basis of the homogeneous equation and a particular
    solution by variation of parameters (the native linear solvers),
    the classical hints of :func:`~sympy_extras.solvers.dsolve.explicit_solution`
    when they do not find them."""
    from sympy_extras.solvers.factorization import variation_of_parameters
    from sympy_extras.solvers.linear_ode import LinearOperator, dsolve_linear, has_integral
    order = len(coefficients) - 1
    if order == 0:
        return cancel(rhs/coefficients[0]), []
    y = Function('_y')(t)
    homogeneous = add(*[mul(c, diff(y, (t, j))) for j, c in enumerate(coefficients)])
    basis = attempt(lambda: dsolve_linear(homogeneous, y, use_dsolve=False, special_values=False),
                    settings.timeout, native=True)
    if basis is not None and len(basis) == order and not any(has_integral(s) for s in basis):
        L = LinearOperator(list(coefficients), t)
        particular: Optional[Expr] = _ZERO
        if rhs != _ZERO:
            particular = attempt(lambda: variation_of_parameters(L, basis, rhs), settings.timeout, native=True)
        if particular is not None and not has_integral(particular):
            constants = [Dummy('_C%d' % (j + 1)) for j in range(order)]
            return add(particular, *[mul(c, s) for c, s in zip(constants, basis)]), list(constants)
    from sympy_extras.solvers.dsolve import explicit_solution
    return attempt(lambda: explicit_solution(equation, Function('I')(t)), settings.timeout, native=True)


def _solve_constants(equations: list[Expr], constants: list[Symbol]) -> Optional[list[Expr]]:
    """The unique solution of linear equations in the constants."""
    from sympy_extras.solvers.linsolve import solve_linear_unique
    from sympy_extras.solvers.recurr import _is_zero, _row_reduce
    found = solve_linear_unique(equations, constants)
    if found is not None:
        return found
    zeros: dict[Basic, Basic] = {c: _ZERO for c in constants}
    rows: list[list[Expr]] = []
    for e in equations:
        row = [diff(e, c) for c in constants]
        constant = as_expr(e._xreplace_evaluated(zeros))
        if any(v.has(*constants) for v in row):
            return None
        rows.append(row + [-constant])
    try:
        reduced, pivots = _row_reduce(rows)
    except _POLYNOMIAL_FAILURES:
        return None
    if pivots != list(range(len(constants))):
        return None
    if any(not _is_zero(row[-1]) for row in reduced[len(pivots):]):
        return None
    return [reduced[i][-1] for i in range(len(constants))]


def _solve_at_points(coefficients: Sequence[Expr], general: tuple[Expr, list[Symbol]], F: Expr, x: Symbol,
                     a: Expr, b: Expr, t: Symbol, assumptions: Assumptions) -> Optional[Expr]:
    """The solution with its constants fixed by the initial values at
    ``t0`` (``1``, ``2``, ``1/2``, ``3``, the first at which they are
    found): for a parameter not known to be real, ``None`` when a step
    fails."""
    solution, constants = general
    order = len(coefficients) - 1
    for t0 in (_ONE, Integer(2), Rational(1, 2), Integer(3)):
        values = _initial_values(F, x, a, b, t, t0, order, assumptions)
        if values is None:
            continue
        equations = [as_expr(diff(solution, (t, j)).subs(t, t0)) - v for j, v in enumerate(values)]
        solved = attempt(lambda: _solve_constants(equations, constants), settings.timeout, native=True)
        if solved is None:
            continue
        assignment: dict[Basic, Basic] = dict(zip(constants, solved))
        return as_expr(solution._xreplace_evaluated(assignment))
    return None


def _split(solution: Expr, constants: Sequence[Symbol]) -> Optional[tuple[Expr, list[Expr]]]:
    """The particular solution and the basis of a general solution linear
    in the constants."""
    zeros: dict[Basic, Basic] = {c: _ZERO for c in constants}
    particular = as_expr(solution._xreplace_evaluated(zeros))
    basis = [diff(solution, c) for c in constants]
    if any(y.has(*constants) or y == _ZERO for y in basis):
        return None
    return particular, basis


def _solutions(coefficients: Sequence[Expr], equation: Eq, F: Expr, x: Symbol, a: Expr, b: Expr, t: Symbol,
               assumptions: Assumptions) -> Optional[ConditionalValue]:
    """The integral as the solution of its equation, piece by piece: on
    each interval of the real parameter between the singular points of
    the equation the constants are fixed by
    :func:`~sympy_extras.integrals.holonomic_constants.fixed_constants`
    (the behaviour at the ends of the interval by dominated convergence,
    the values at points inside), each value tidied and checked
    numerically on its interval when ``settings.numerical_checks`` is on.
    An interval on which the conditions do not fix the constants is left
    out of the condition (a value confirmed there by quadrature would be a
    numerical identity only). For a parameter not known
    to be real the constants are fixed at one point, as before, and the
    value is claimed unconditionally. ``None`` when nothing is found."""
    from .holonomic_constants import fixed_constants, intervals, parameter_domain, singular_points
    from .marichev import tidy
    from sympy_extras.core.logic import or_
    from sympy_extras.functions.elementary.piecewise import piecewise
    rhs = as_expr(equation.rhs)
    general = _general_solution(coefficients, rhs, t, equation)
    if general is None:
        return None
    solution, constants = general
    order = len(coefficients) - 1
    if len(constants) != order:
        return None
    domain = parameter_domain(t, assumptions)
    points = None if domain is None else singular_points(coefficients, rhs, t, domain)
    split = _split(solution, constants) if constants else (solution, [])
    if domain is None or points is None or split is None:
        if not constants:
            value: Optional[Expr] = solution
        else:
            value = _solve_at_points(coefficients, general, F, x, a, b, t, assumptions)
        if value is None:
            return None
        value = tidy(value, assumptions)
        if value.has(nan, zoo, oo, -oo, Piecewise) or not _verified(value, F, x, a, b, assumptions):
            return None
        return ConditionalValue(value)
    particular, basis = split
    pieces = intervals(domain, points)
    vectors: list[Optional[list[Expr]]] = [fixed_constants(particular, basis, constants, F, x, a, b, t, J, assumptions)
                                           for J in pieces]
    # the same solution on two intervals (its constants agree, decided as
    # the zeros of linear algebra are): written with the simpler constants
    # (elliptic_k(t**2) for t > 1 too, not a combination of the complete
    # elliptic integrals at t = 2 and t = 3)
    for i, vector in enumerate(vectors):
        for j, simpler in enumerate(vectors):
            if vector is None or simpler is None or i == j or _size(simpler) >= _size(vector):
                continue
            if _same_constants(vector, simpler):
                vectors[i] = vector = simpler
    found: list[Optional[Expr]] = []
    for J, fixed in zip(pieces, vectors):
        candidate: Optional[Expr] = None
        if fixed is not None:
            raw = add(particular, *[mul(c, y) for c, y in zip(fixed, basis)])
            candidate = tidy(raw, assumptions, J.condition(t))
            if candidate.has(nan, zoo, oo, -oo, Piecewise) or not _verified_on(candidate, F, x, a, b, t, J,
                                                                                 assumptions):
                candidate = None
        found.append(candidate)
    if all(v is None for v in found):
        return None
    # the same value on both sides of a singular point at which it and the
    # integral are continuous (an apparent singularity, 2*t**2 - 1 for
    # x**2*exp(-x**2)*cos(2*t*x)) holds there too: the intervals are joined
    joined: list[tuple[Interval, Optional[Expr]]] = [(pieces[0], found[0])]
    for J, value_on in zip(pieces[1:], found[1:]):
        previous, value_before = joined[-1]
        if value_on is not None and value_on == value_before and \
                _continuous_across(value_on, F, x, a, b, t, previous, J, assumptions):
            joined[-1] = (Interval(previous.lower, J.upper), value_on)
        else:
            joined.append((J, value_on))
    if len(joined) == 1 and joined[0][1] is not None:
        return ConditionalValue(joined[0][1])
    # one branch per value, its intervals joined
    branches: list[tuple[Expr, Boolean]] = []
    for J, value_on in joined:
        if value_on is None:
            continue
        for i, (v, c) in enumerate(branches):
            if v == value_on:
                branches[i] = (v, or_(c, J.condition(t)))
                break
        else:
            branches.append((value_on, J.condition(t)))
    if len(branches) == 1:
        return ConditionalValue(branches[0][0], branches[0][1])
    condition: Boolean = branches[0][1]
    for _, c in branches[1:]:
        condition = or_(condition, c)
    return ConditionalValue(piecewise(*branches), condition)


def _continuous_across(value: Expr, F: Expr, x: Symbol, a: Expr, b: Expr, t: Symbol, left: Interval,
                       right: Interval, assumptions: Assumptions) -> bool:
    """Whether the value and the integral are continuous at the common end
    ``s`` of two adjacent intervals: the value finite at ``s`` and equal to
    its one-sided limits, the integral dominated on both sides
    (:func:`~sympy_extras.integrals.holonomic_constants.end_behaviour`)."""
    from .holonomic_constants import end_behaviour
    s = left.upper
    at = as_expr(value.subs(t, s))
    if at.has(nan, zoo, oo, -oo):
        return False
    for direction in '+-':
        side = attempt(lambda: limit(value, t, s, direction, assumptions), settings.timeout, native=True)
        if side is None or cancel(side - at) != _ZERO:
            return False
    for J, direction in ((right, '+'), (left, '-')):
        if attempt(lambda: end_behaviour(F, x, a, b, t, s, direction, J, assumptions, value=False),
                   settings.timeout, native=True) is None:
            return False
    return True


def _size(values: Sequence[Expr]) -> int:
    """The number of nodes of the expressions."""
    from sympy_extras.core.basic import preorder_traversal
    return sum(1 for v in values for _ in preorder_traversal(v))


def _same_constants(first: Sequence[Expr], second: Sequence[Expr]) -> bool:
    """Whether two vectors of constants are equal (each difference zero
    as :func:`~sympy_extras.solvers.recurr._is_zero` decides)."""
    from sympy_extras.solvers.recurr import _is_zero
    try:
        return all(_is_zero(cancel(p - q)) for p, q in zip(first, second))
    except _POLYNOMIAL_FAILURES:
        return False


def _solve(coefficients: Sequence[Expr], equation: Eq, F: Expr, x: Symbol, a: Expr, b: Expr, t: Symbol,
           assumptions: Assumptions) -> Optional[Expr]:
    """The solution of the equation of the integral (see
    :func:`_solutions`) when it holds for every value of the parameter,
    ``None`` otherwise."""
    found = _solutions(coefficients, equation, F, x, a, b, t, assumptions)
    if found is None or not isinstance(found.condition, BooleanTrue):
        return None
    return found.value


def _verified_on(value: Expr, F: Expr, x: Symbol, a: Expr, b: Expr, t: Symbol, J: Interval,
                 assumptions: Assumptions) -> bool:
    """Whether the numerical check (when it is on) does not reject the
    value on the interval ``J`` of the parameter (three samples)."""
    if not settings.numerical_checks:
        return True
    from .definite import verify_numerically
    on: list[Boolean] = [J.condition(t)]
    if isinstance(assumptions, (Boolean, bool)):
        on.append(to_boolean(assumptions))
    elif assumptions is not None:
        on.extend(to_boolean(c) for c in assumptions)
    return verify_numerically(value, F, x, a, b, on, samples=3) is not False


def _verified(value: Expr, F: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions) -> bool:
    """Whether the numerical check (when it is on) does not reject the
    value."""
    if not settings.numerical_checks:
        return True
    from .definite import verify_numerically
    return verify_numerically(value, F, x, a, b, assumptions) is not False


def holonomic_integral(F: ExprLike, x: Symbol, a: ExprLike, b: ExprLike, t: Symbol,
                       assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(F, (x, a, b))`` as a function of the parameter ``t`` by
    the holonomic method: the differential equation of
    :func:`holonomic_ode` (the telescoper of
    :func:`~sympy_extras.integrals.reduction.reduction_telescoper` when the
    ansatz finds none) solved by the linear ODE solvers, its constants
    fixed on each interval of the real parameter between the singular
    points of the equation by the behaviour of the integral at the ends of
    the interval (dominated convergence) and by its values at points
    inside computed by
    :func:`~sympy_extras.integrals.definite.definite_integral`
    (:mod:`~sympy_extras.integrals.holonomic_constants`). The value is a
    ``Piecewise`` of the intervals when it differs from one to another,
    under the condition that the parameter lies in one which got a value;
    for a parameter not known to be real the constants are fixed at one
    point (``1``, ``2``, ``1/2``, ``3``) and the value is unconditional.

    The value holds where the integral converges and may be
    differentiated under the integral sign; it is checked numerically
    when ``settings.numerical_checks`` is on. ``None`` when a step fails,
    and when the integral diverges at a point inside the range whose
    position does not depend on the parameter (see :func:`holonomic_ode`:
    ``t/(1 - x)**2`` over ``(0, 2)``).

    Examples
    ========

    >>> from sympy_extras.core import symbols, oo
    >>> from sympy_extras.functions import exp, sqrt
    >>> from sympy_extras.integrals.telescoping import holonomic_integral
    >>> from sympy_extras.settings import configure
    >>> x = symbols('x')
    >>> t = symbols('t', positive=True)
    >>> with configure(numerical_checks=False):
    ...     holonomic_integral(x*exp(-t*x**2), x, 0, oo, t)
    ConditionalValue(1/(2*t))
    >>> holonomic_integral(exp(t*x)/sqrt(1 - x**2), x, -1, 1, t)
    ConditionalValue(pi*besseli(0, t))
    """
    F_ = to_expr(F)
    a_, b_ = to_expr(a), to_expr(b)
    telescoper = almkvist_zeilberger(F_, x, t)
    if telescoper is None:
        from .reduction import reduction_telescoper
        telescoper = reduction_telescoper(F_, x, t)
    if telescoper is None:
        return None
    equation = _equation(telescoper.coefficients, telescoper.certificate*F_, x, a_, b_, t, assumptions, 'I')
    if equation is None:
        return None
    return _solutions(telescoper.coefficients, equation, F_, x, a_, b_, t, assumptions)


# ---------------------------------------------------------------------------
# Recurrences in the parameter: integrals of Mellin type

class ShiftTelescoper:
    """A recurrence ``sum_j a_j(t) F(x, t + j) = d(R F)/dx`` for an
    integrand hyperexponential in ``x`` whose quotient
    ``sigma = F(x, t + 1)/F(x, t)`` is a rational function of ``x`` free of
    ``t`` (the parameter in exponents: ``x**(t - 1)*(1 - x)**2``); the
    integral then satisfies ``sum_j a_j(t) I(t + j) = [R F]_a^b``.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.telescoping import shift_telescoper
    >>> x, t = symbols('x t')
    >>> shift_telescoper(x**(t - 1)*exp(-x), x, t)
    ShiftTelescoper([-t, 1], -x)
    """

    def __init__(self, term: Expr, x: Symbol, t: Symbol, coefficients: Sequence[Expr], certificate: Expr) -> None:
        self.term: Final[Expr] = term
        self.x: Final[Symbol] = x
        self.t: Final[Symbol] = t
        self.coefficients: Final[list[Expr]] = list(coefficients)
        self.certificate: Final[Expr] = certificate

    @property
    def order(self) -> int:
        return len(self.coefficients) - 1

    def __repr__(self) -> str:
        return "ShiftTelescoper(%s, %s)" % (self.coefficients, self.certificate)


class _ShiftStructure:
    """``F = F_0(x)*prod_i b_i(x)**(k_i*t + c_i)``: the factor ``F_0`` free
    of ``t``, the bases ``b_i`` (rational functions of ``x``) with their
    exponents ``k_i*t + c_i`` (``k_i`` an integer), and the logarithmic
    derivative ``q`` of ``F`` in ``x``."""

    def __init__(self, rest: Expr, powers: list[tuple[Expr, Expr]], slopes: list[Integer], q: Expr) -> None:
        self.rest: Final[Expr] = rest
        self.powers: Final[list[tuple[Expr, Expr]]] = powers
        self.slopes: Final[list[Integer]] = slopes
        self.q: Final[Expr] = q

    def quotient(self) -> Expr:
        """``sigma = F(x, t + 1)/F(x, t) = prod_i b_i**k_i``."""
        return cancel(mul(*[pow(b, k) for (b, _), k in zip(self.powers, self.slopes)]))


def _shift_structure(F: Expr, x: Symbol, t: Symbol) -> Optional[_ShiftStructure]:
    """The structure of an integrand in which ``t`` occurs only in
    exponents ``k*t + c`` of rational functions of ``x``, ``k`` an integer,
    the rest hyperexponential in ``x``; ``None`` otherwise."""
    powers: list[tuple[Expr, Expr]] = []
    slopes: list[Integer] = []
    q_terms: list[Expr] = []
    rest: list[Expr] = []
    for factor in Mul.make_args(F):
        if not isinstance(factor, Expr):
            return None
        if not factor.has(t):
            rest.append(factor)
            continue
        if not isinstance(factor, Pow) or factor.base.has(t) or factor.exp.is_polynomial(t) is not True:
            return None
        base, exponent = factor.base, factor.exp
        k = diff(exponent, t)
        if not isinstance(k, Integer) or k == _ZERO or base.is_rational_function(x) is not True \
                or base.free_symbols - {x}:
            return None
        powers.append((base, exponent))
        slopes.append(k)
        q_terms.append(exponent*diff(base, x)/base)
    if not powers:
        return None
    F_0 = mul(*rest)
    q_rest = logarithmic_derivative(F_0, x) if rest else _ZERO
    if q_rest is None:
        return None
    try:
        q = cancel(add(q_rest, *q_terms))
    except _POLYNOMIAL_FAILURES:
        return None
    if q.is_rational_function(x) is not True:
        return None
    return _ShiftStructure(F_0, powers, slopes, q)


def shift_telescoper(F: ExprLike, x: Symbol, t: Symbol, max_order: int = 4) -> Optional[ShiftTelescoper]:
    """The recurrence of least order (at most ``max_order``) of
    :class:`ShiftTelescoper` for an integrand in which ``t`` occurs only in
    exponents of rational functions of ``x``, found as the
    Almkvist–Zeilberger certificate with ``F(x, t + j)/F(x, t) = sigma**j``
    in place of the derivatives (the mixed discrete–continuous case of
    [AZ]_, a recurrence in ``t`` for an integral in ``x``); ``None`` when
    there is none.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.telescoping import shift_telescoper
    >>> x, t = symbols('x t')
    >>> shift_telescoper(x**(t - 1)*exp(-x**2), x, t).coefficients
    [-t, 0, 2]

    A telescoper of order zero is an antiderivative:

    >>> shift_telescoper(x*(1 - x**2)**(t - 1), x, t)
    ShiftTelescoper([1], (x**2 - 1)/(2*t*x))
    """
    F_ = to_expr(F)
    structure = _shift_structure(F_, x, t)
    if structure is None:
        return None
    sigma = structure.quotient()
    if sigma.is_rational_function(x) is not True or not sigma.has(x):
        return None
    for order in range(max_order + 1):
        ps = [cancel(sigma**j) for j in range(order + 1)]
        found = _telescope_on(structure.q, ps, x, t)
        if found is not None:
            coefficients, certificate = found
            return ShiftTelescoper(F_, x, t, coefficients, certificate)
    return None


def _linear_roots(p: Expr, t: Symbol) -> Optional[tuple[Expr, list[Fraction]]]:
    """The leading coefficient and the roots, with multiplicity, of a
    polynomial in ``t`` which splits into linear factors over the
    rationals; ``None`` otherwise."""
    from sympy_extras.polys.polytools import factor_list
    try:
        constant, factors = factor_list(p, t)
    except _POLYNOMIAL_FAILURES:
        return None
    lead: Expr = constant
    roots: list[Fraction] = []
    for factor, power in factors:
        if not isinstance(power, Integer):
            return None
        multiplicity = int(power)
        try:
            coefficients = Poly(factor, t).all_coeffs()
        except _POLYNOMIAL_FAILURES:
            return None
        if len(coefficients) == 1:
            lead = lead*coefficients[0]**multiplicity
            continue
        root = cancel(-coefficients[1]/coefficients[0]) if len(coefficients) == 2 else None
        if not isinstance(root, Rational):
            return None
        lead = lead*coefficients[0]**multiplicity
        roots.extend([Fraction(root.p, root.q)]*multiplicity)
    return lead, roots


class _GammaSolution:
    """``h(t) = c**(t/J)*prod_i Gamma((t - alpha_i)/J)/prod_j
    Gamma((t - beta_j)/J)``, a solution of ``h(t + J) = rho(t) h(t)`` for
    ``rho = c*prod_i (t - alpha_i)/prod_j (t - beta_j)`` times a power of
    ``J``."""

    def __init__(self, value: Expr, step: int, alphas: list[Fraction], betas: list[Fraction]) -> None:
        self.value: Final[Expr] = value
        self.step: Final[int] = step
        self.alphas: Final[list[Fraction]] = alphas
        self.betas: Final[list[Fraction]] = betas

    def largest_pole(self, below: Fraction) -> Optional[Fraction]:
        """The largest real pole of ``h`` not above ``below``: a point
        ``alpha_i - J*n`` where more Gamma functions of the numerator than
        of the denominator have a pole; ``None`` when there is none."""
        J = self.step
        everything = self.alphas + self.betas
        if not everything:
            return None
        floor_ = min(everything) - J
        candidates: set[Fraction] = set()
        for alpha in self.alphas:
            s = alpha
            while s >= floor_:
                if s <= below:
                    candidates.add(s)
                s = s - J
        for s in sorted(candidates, reverse=True):
            order = sum(1 for alpha in self.alphas if _poles_at(alpha, s, J)) - \
                sum(1 for beta in self.betas if _poles_at(beta, s, J))
            if order > 0:
                return s
        return None


def _poles_at(alpha: Fraction, s: Fraction, J: int) -> bool:
    """Whether ``Gamma((t - alpha)/J)`` has a pole at ``t = s``."""
    n = (alpha - s)/J
    return n.denominator == 1 and n >= 0


def _gamma_solution(rho: Expr, step: int, t: Symbol) -> Optional[_GammaSolution]:
    """The solution of ``h(t + step) = rho(t) h(t)`` of
    :class:`_GammaSolution`; ``None`` when ``rho`` does not split over the
    rationals or ``c`` is not positive."""
    from sympy_extras.functions.special.gamma_functions import gamma
    numerator, denominator = together(rho).as_numer_denom()
    top = _linear_roots(numerator, t)
    bottom = _linear_roots(denominator, t)
    if top is None or bottom is None:
        return None
    (lead_top, alphas), (lead_bottom, betas) = top, bottom
    c = cancel(lead_top/lead_bottom*Integer(step)**(len(alphas) - len(betas)))
    if c.is_positive is not True:
        return None
    # Gauss's multiplication formula: prod_i Gamma(z + i/k) is
    # (2*pi)**((k - 1)/2)*k**(1/2 - k z)*Gamma(k z), the constants dropped
    # (the solution is normalised by its value at a point)
    h: Expr = _ONE
    for roots, sign in ((alphas, 1), (betas, -1)):
        for k, alpha in _gauss_groups(roots, step):
            argument = Integer(k)*(t - Rational(alpha.numerator, alpha.denominator))/step
            h = h*gamma(argument)**sign
            c = c*Integer(k)**(-sign*k)
    if c != _ONE:
        h = c**(t/step)*h
    return _GammaSolution(h, step, alphas, betas)


def _gauss_groups(roots: list[Fraction], step: int) -> list[tuple[int, Fraction]]:
    """The roots grouped as ``alpha - i*step/k`` for ``i < k``, the largest
    ``k`` (at most 6) first: the arguments of Gauss's multiplication
    formula, ``(k, alpha)``; the roots left alone get ``k = 1``."""
    left = sorted(roots, reverse=True)
    groups: list[tuple[int, Fraction]] = []
    for k in range(6, 1, -1):
        i = 0
        while i < len(left):
            alpha = left[i]
            members = [alpha - Fraction(j*step, k) for j in range(k)]
            rest = list(left)
            found = True
            for m in members:
                if m in rest:
                    rest.remove(m)
                else:
                    found = False
                    break
            if found:
                groups.append((k, alpha))
                left = rest
            else:
                i += 1
    return groups + [(1, alpha) for alpha in left]


def shift_integral(F: ExprLike, x: Symbol, a: ExprLike, b: ExprLike, t: Symbol,
                   assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(F, (x, a, b))`` for an integrand of constant sign in
    which the real parameter ``t`` occurs only in exponents,
    ``b_i(x)**(k_i*t + c_i)`` with ``b_i > 0`` on the range, ``k_i`` an
    integer and ``c_i`` real (Mellin transforms ``x**(t - 1)*g(x)``,
    Euler's integrals), by the recurrence of :func:`shift_telescoper`
    when it has two terms, ``I(t + J) = rho(t) I(t)``, with ``rho``
    splitting over the rationals and no boundary term.

    The integral converges, for every ``s >= t0``, uniformly on vertical
    strips, when ``|F(x, s)|`` decreases with ``s`` (``sigma = F(x, t +
    1)/F(x, t) <= 1`` on the range) and ``F(x, t0)`` is absolutely
    integrable, or on ``(0, oo)`` for ``x**(k*t)`` with ``k > 0`` and a rest
    decaying faster than any power. Then:

    * ``h(t) = c**(t/J) prod Gamma((t - alpha_i)/J)/prod Gamma((t -
      beta_j)/J)`` solves the recurrence, and ``p = I/h`` is holomorphic for
      large ``Re t`` and ``J``-periodic, hence entire;
    * ``|I(s + i y)| <= Integral(|F(x, s)|)`` is bounded on the strips
      (``|b**(i y)| = 1``), and by Stirling's formula ``|1/h|`` grows like
      ``exp(pi*(m - n)|y|/(2 J))`` there, ``m - n`` the excess of the Gamma
      functions of the numerator: for ``m - n < 4`` this is below
      ``exp(2*pi*|y|/J)``, so that ``p(t) = P(exp(2*pi*i*t/J))`` with
      ``P`` holomorphic on the plane without 0 and both singularities
      removable: ``p`` is constant (the argument of the proof of
      Wielandt's theorem, [Andrews]_ 1.2.2), and ``I = I(t0) h(t)/h(t0)``,
      with ``I(t0)`` computed at an integer ``t0`` beyond the roots of
      ``rho`` by :func:`~sympy_extras.integrals.definite.definite_integral`;
    * the integrand having a constant sign, the integral tends to infinity
      where it stops converging, ``s*``, and is finite above: ``s*`` is the
      largest real pole of ``h`` (the integral converges on an open half
      line, the rest being hyperexponential). The value carries the
      condition ``t > s*`` when ``s*`` is inside the domain of ``t``.

    A telescoper of order zero is an antiderivative: the value is then
    the certificate between the bounds, a rational function of ``t``
    whose largest real pole is ``s*``. The value is checked numerically
    when ``settings.numerical_checks`` is on. ``None`` when a step fails.

    Examples
    ========

    >>> from sympy_extras.core import symbols, oo
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.telescoping import shift_integral
    >>> x = symbols('x')
    >>> t = symbols('t', positive=True)
    >>> shift_integral(x**(t - 1)*exp(-x), x, 0, oo, t)
    ConditionalValue(gamma(t))
    >>> shift_integral(x**(t - 2)*(1 - x), x, 0, 1, t)
    ConditionalValue(1/(t*(t - 1)), t > 1)

    References
    ==========

    .. [Andrews] G. E. Andrews, R. Askey, R. Roy, Special Functions,
       Cambridge University Press, 1999, theorems 1.2.2 (Wielandt) and
       1.4.1 (Stirling).
    """
    from .holonomic_constants import _absolutely_integrable, _Range, _sign_on, parameter_domain
    from .marichev import tidy
    F_ = to_expr(F)
    a_, b_ = to_expr(a), to_expr(b)
    domain = parameter_domain(t, assumptions)
    if domain is None or domain.upper != oo or a_.free_symbols or b_.free_symbols:
        return None
    if a_.is_extended_real is not True or b_.is_extended_real is not True:
        return None
    structure = _shift_structure(F_, x, t)
    if structure is None:
        return None
    R = _Range(x, a_, b_)
    # positive bases and real exponents: |F(x, s + i y)| = |F(x, s)|, and F
    # of constant sign for real t
    for base, exponent in structure.powers:
        if as_expr(exponent.subs(t, 0)).is_extended_real is not True or _sign_on(base, R, []) != 1:
            return None
    if _sign_on(structure.rest, R, []) == 0:
        return None
    sigma = structure.quotient()
    if _sign_on(sigma - 1, R, []) != -1:
        # x**(k t) on (0, oo) with the rest decaying faster than any power
        if a_ != _ZERO or b_ != oo or len(structure.powers) != 1 or structure.powers[0][0] != x \
                or structure.slopes[0].is_positive is not True:
            return None
        N = Dummy('N', positive=True)
        tail = attempt(lambda: limit(F_.subs(t, N), x, oo, '-', [N > 0]), settings.timeout, native=True)
        if tail is None or tail != _ZERO:
            return None
    telescoper = shift_telescoper(F_, x, t)
    if telescoper is None:
        return None
    coefficients = list(telescoper.coefficients)
    while len(coefficients) > 1 and coefficients[-1] == _ZERO:
        coefficients.pop()
    J = len(coefficients) - 1
    if any(c != _ZERO for c in coefficients[1:J]):
        # a recurrence with more than two terms: not solved here
        return None
    solution: Optional[_GammaSolution] = None
    if J > 0:
        solution = _gamma_solution(cancel(-coefficients[0]/coefficients[J]), J, t)
        if solution is None or len(solution.alphas) - len(solution.betas) >= 4:
            return None
    roots = [] if solution is None else solution.alphas + solution.betas
    start = max([1] + [math.floor(r) + 2 for r in roots])
    G = telescoper.certificate*F_
    for t0 in range(start, start + 3):
        if not _absolutely_integrable(as_expr(F_.subs(t, t0)), R, assumptions):
            continue
        found = _shift_value(F_, G, x, a_, b_, t, t0, coefficients[0], solution, assumptions)
        if found is None:
            continue
        value, fraction = found
        pole = None if fraction is None else Rational(fraction.numerator, fraction.denominator)
        if pole is not None and _absolutely_integrable(as_expr(F_.subs(t, pole)), R, assumptions):
            # the integral should diverge at the pole: something is wrong
            return None
        lower = domain.lower if pole is None or (domain.lower != -oo and not _positive(pole - domain.lower)) \
            else pole
        on = Interval(lower, oo)
        value = tidy(value, assumptions)
        if value.has(nan, zoo, oo, -oo, Piecewise) or not _verified_on(value, F_, x, a_, b_, t, on, assumptions):
            return None
        if lower == domain.lower:
            return ConditionalValue(value)
        return ConditionalValue(value, on.condition(t))
    return None


def _positive(e: Expr) -> bool:
    """Whether a real number is positive."""
    from .holonomic_constants import _positive as positive
    return positive(e)


def _shift_value(F: Expr, G: Expr, x: Symbol, a: Expr, b: Expr, t: Symbol, t0: int, c0: Expr,
                 solution: Optional[_GammaSolution], assumptions: Assumptions
                 ) -> Optional[tuple[Expr, Optional[Fraction]]]:
    """The value of the integral for ``t >= t0`` and the largest real pole
    of it below ``t0`` (:func:`shift_integral`), from the boundary term
    ``G = R F`` of the recurrence; ``None`` when a limit fails, the
    boundary term does not vanish for a recurrence of order one or more,
    or the value is not a rational function of ``t`` for order zero."""
    from sympy_extras.polys.polytools import factor as factor_
    # t = t0 + U with U > 0, the rational factors of R F factored (the
    # limits find x**U*(U*x + x - U) -> 0 at x = 0, not the expanded form)
    U = Dummy('U', positive=True)
    rational = [f for f in Mul.make_args(G) if isinstance(f, Expr) and f.is_rational_function(x, t) is True]
    others = [f for f in Mul.make_args(G) if isinstance(f, Expr) and f.is_rational_function(x, t) is not True]
    try:
        G_ = factor_(cancel(mul(*rational)))*mul(*others)
    except _POLYNOMIAL_FAILURES:
        return None
    G_ = as_expr(G_.subs(t, U + t0))
    ends: list[Expr] = []
    for end, direction in ((b, '-'), (a, '+')):
        found = attempt(lambda: limit(G_, x, end, direction), settings.timeout, native=True)
        if found is None or found.has(nan, zoo, oo, -oo, NaN, ComplexInfinity, Piecewise, x):
            return None
        ends.append(found)
    boundary = cancel(as_expr((ends[0] - ends[1]).subs(U, t - t0)))
    if solution is None:
        # an antiderivative: I(t) = [R F]_a^b/c_0 for t > t0
        value = cancel(boundary/c0)
        if value.is_rational_function(t) is not True:
            return None
        denominator = _linear_roots(together(value).as_numer_denom()[1], t)
        if denominator is None:
            return None
        poles = [r for r in denominator[1] if r <= t0]
        return value, max(poles) if poles else None
    if boundary != _ZERO:
        return None
    initial = _initial_values(F, x, a, b, t, Integer(t0), 1, assumptions)
    at = as_expr(solution.value.subs(t, t0))
    if initial is None or at == _ZERO or at.has(nan, zoo, oo):
        return None
    return initial[0]/at*solution.value, solution.largest_pole(Fraction(t0))
