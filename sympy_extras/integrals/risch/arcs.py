r"""The inverse trigonometric and hyperbolic functions with algebraic
derivatives in the Risch algorithm, by the rational parametrisation of
their conic.

The derivatives of ``asin(v)``, ``acos(v)``, ``asinh(v)`` and ``acosh(v)``
have the square roots ``r`` of ``1 - v**2``, ``v**2 + 1`` and
``(v - 1)*(v + 1)``: the generators are logarithms over an algebraic
extension, which the transcendental tower of
:class:`~sympy_extras.integrals.risch.risch.DifferentialExtension` does not
have. When ``v`` is a Moebius function of ``x`` (``(a*x + b)/(c*x + d)``),
the curve ``r**2 == R(x)`` is a conic with a rational point, and a rational
parametrisation ``x = X(p)``, ``r = Q(p)`` makes the field ``C(x, r)``
the rational function field ``C(p)``; the integrand becomes a function in a
transcendental tower over ``C(p)``:

* ``asin(v) == 2*atan(p)`` with ``p == v/(1 + sqrt(1 - v**2))``,
  ``v == 2*p/(1 + p**2)``, ``sqrt(1 - v**2) == (1 - p**2)/(1 + p**2)``
  (the tangent of the half angle); ``acos(v) == pi/2 - asin(v)``;
* ``asinh(v) == log(p)`` with ``p == v + sqrt(v**2 + 1)``,
  ``v == (p - 1/p)/2``, ``sqrt(v**2 + 1) == (p + 1/p)/2``;
* ``acosh(v) == log(p)`` with ``p == v + sqrt(v - 1)*sqrt(v + 1)``,
  ``v == (p + 1/p)/2``, ``sqrt(v - 1)*sqrt(v + 1) == (p - 1/p)/2``;

``asec(u) == acos(1/u)``, ``acsc(u) == asin(1/u)``, ``asech(u) ==
acosh(1/u)`` and ``acsch(u) == asinh(1/u)`` by their definitions. These
are identities between the principal branches at every complex point where
the functions are analytic (the map ``x -> p`` sends the plane cut along the
cuts of the function onto the unit disc, the right half plane, the outside
of the unit disc: there the inverse formulas give the principal square root
and the principal branches of ``atan`` and ``log``), and on the cuts too
for the conventions of the core (checked at points of the cuts).

:func:`integrate_by_conic` integrates ``g(p) = f(X(p))*X'(p)`` by
:func:`~sympy_extras.integrals.risch.risch.risch_integrate_separate` and
writes the answer back through ``p(x)``: the rational functions of ``p``
are reduced modulo ``r**2 == R(x)`` to ``A(x) + B(x)*r`` and the generator
``atan(p)`` or ``log(p)`` becomes the user's function again. The change of
variable is a decision procedure: ``x <-> p`` is algebraic, so
``integral(f, x) == G(p(x))`` is elementary if and only if
``integral(g, p) == G(p)`` is (Liouville's theorem: elementary functions are
closed under composition with algebraic functions), and a
:class:`~sympy_extras.integrals.risch.risch.NonElementaryIntegral` of ``g``
is one of ``f`` (its integrand written back in ``x``).

Behaviour decisions (also in ``docs/conventions.md``): the answer is
written through ``asin(v)`` (``acos(v)`` only when the integrand has no
other function of the circle, ``asinh(v)``, ``acosh(v)``), the node of the
user's integrand when it has one; a logarithm ``c*log(n/d)`` is split into
``c*log(n) - c*log(d)`` without constant factors when that is shorter (a
locally constant change, as an antiderivative may). With parameters, the
answer is generic in them, except that the values where ``a*d - b*c``
vanishes (the argument is constant there) are a case of a ``Piecewise``
when ``conds='piecewise'`` and the integral is elementary, and when ``c`` or
``d`` is a nonzero number (so that the argument stays defined):
``asin(a*x)`` integrates to ``x*asin(a*x) + sqrt(1 - a**2*x**2)/a`` for
``a != 0`` and to ``x*asin(a*x)`` otherwise. In the square roots
``sqrt(v - 1)`` and ``sqrt(v + 1)`` next to ``acosh(v)`` only the product
``sqrt(v - 1)**k1*sqrt(v + 1)**k2`` with ``k1``, ``k2`` odd is rational on
the conic (``(v - 1)**((k1 - k2)/2)*r**k2``, an identity of principal
powers).

Outside the conics (the general algebraic case of the Risch algorithm
[Bronstein]_, [Trager]_): arguments which are not Moebius functions of
``x`` (``asin(x**2)``: an elliptic curve), several conics in one
integrand (``asin(x)*asinh(x)``, ``asin(x)*asin(2*x)``), and square roots
other than the one of the conic (up to a positive constant factor; for
``acosh``, a lone ``sqrt(v - 1)`` or ``sqrt(v**2 - 1)``, which are not
rational on the conic of ``sqrt(v - 1)*sqrt(v + 1)``). When the integrand
is a polynomial in the functions with algebraic coefficients, these go to
:mod:`~sympy_extras.integrals.risch.algebraic_primitive` (primitive
monomials over the curve of all the radicals, any genus), which decides
them or raises ``NotImplementedError`` (the functions in a denominator,
dependent functions, parameters, an undecided logarithmic part).

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import asin, asinh, acos, sqrt
>>> from sympy_extras.integrals.risch.arcs import integrate_by_conic
>>> x = symbols('x')
>>> integrate_by_conic(asin(x), x)
(x*asin(x) + sqrt(1 - x**2), 0)
>>> integrate_by_conic(asinh(x), x)
(x*asinh(x) - sqrt(x**2 + 1), 0)
>>> integrate_by_conic(acos(x)/sqrt(1 - x**2), x)
(-acos(x)**2/2, 0)

References
==========

.. [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
   Functions*, 2nd edition, Springer, 2005 (Section 5.1: the elementary
   extensions; the transcendental Risch algorithm in ``C(p)``).
.. [Trager] B. M. Trager, *Integration of Algebraic Functions*, PhD
   thesis, MIT, 1984 (the algebraic case left out here).
.. [Abhyankar] S. S. Abhyankar, C. L. Bajaj, *Automatic parameterization of
   rational curves and surfaces III: algebraic plane curves*, Computer
   Aided Geometric Design 5 (1988): a conic with a rational point is
   rational, parametrised by the lines through the point.
"""
from __future__ import annotations

from typing import Final, Literal, Optional, Sequence

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.exprtools import factor_terms
from sympy_extras.core.function import Lambda, count_ops
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer, Rational, pi
from sympy_extras.core.power import Pow, pow, sqrt
from sympy_extras.core.relational import ne
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Log, log
from sympy_extras.functions.elementary.hyperbolic import Acosh, Acsch, Asech, Asinh, acosh, asinh
from sympy_extras.functions.elementary.piecewise import piecewise
from sympy_extras.functions.elementary.trigonometric import Acos, Acsc, Asec, Asin, acos, asin, atan
from sympy_extras.polys.polyerrors import PolynomialError
from .tower import RationalFunction, TowerPoly, UnsupportedConstant

__all__ = ['ARCS', 'has_arcs', 'integrate_by_conic']

#: the functions whose derivatives have the square root of a conic
ARCS: Final[tuple[type[Basic], ...]] = (Asin, Acos, Asec, Acsc, Asinh, Acsch, Acosh, Asech)

#: the conic of a function: the circle (asin, acos), r**2 == v**2 + 1 (asinh), r**2 == v**2 - 1 (acosh)
Family = Literal['circle', 'asinh', 'acosh']

_ONE: Final[Expr] = Integer(1)
_MINUS_ONE: Final[Expr] = Integer(-1)
_HALF: Final[Expr] = Rational(1, 2)


def _arg(e: Basic) -> Expr:
    return as_expr(e.args[0])


def has_arcs(f: Expr, x: Symbol) -> bool:
    """Whether ``f`` has one of asin, acos, asec, acsc, asinh, acsch,
    acosh, asech of an argument depending on ``x``.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import asin, atan
    >>> from sympy_extras.integrals.risch.arcs import has_arcs
    >>> x = symbols('x')
    >>> has_arcs(x*asin(x), x), has_arcs(atan(x) + asin(2), x)
    (True, False)
    """
    return any(a.has(x) for a in f.atoms(*ARCS))


class _Arc:
    """An arc of the integrand as ``sign*base(v) + shift``, ``base`` one of
    asin, acos, asinh, acosh (asec(u) is acos(1/u), ...)."""

    def __init__(self, node: Expr, kind: str, family: Family, v: Expr) -> None:
        self.node = node
        self.kind = kind
        self.family = family
        self.v = v
        self.sign: Expr = _ONE
        self.shift: Expr = Integer(0)

    def negate(self) -> None:
        """``base(-v)`` written through ``base(v)``: asin, asinh odd,
        ``acos(-v) == pi - acos(v)`` (identities at every point)."""
        self.v = mul(_MINUS_ONE, self.v)
        self.sign = mul(_MINUS_ONE, self.sign)
        if self.kind == 'acos':
            self.shift = add(self.shift, pi)


def _arc(node: Expr) -> _Arc:
    u = _arg(node)
    inv = pow(u, _MINUS_ONE)
    if isinstance(node, Asin):
        return _Arc(node, 'asin', 'circle', u)
    if isinstance(node, Acsc):
        return _Arc(node, 'asin', 'circle', inv)
    if isinstance(node, Acos):
        return _Arc(node, 'acos', 'circle', u)
    if isinstance(node, Asec):
        return _Arc(node, 'acos', 'circle', inv)
    if isinstance(node, Asinh):
        return _Arc(node, 'asinh', 'asinh', u)
    if isinstance(node, Acsch):
        return _Arc(node, 'asinh', 'asinh', inv)
    if isinstance(node, Acosh):
        return _Arc(node, 'acosh', 'acosh', u)
    return _Arc(node, 'acosh', 'acosh', inv)


def _same(a: Expr, b: Expr) -> bool:
    try:
        return (RationalFunction.from_expr(a) - RationalFunction.from_expr(b)).is_zero
    except UnsupportedConstant:
        return False


def _moebius(v: Expr, x: Symbol) -> Optional[tuple[RationalFunction, RationalFunction, RationalFunction,
                                                    RationalFunction]]:
    """``(a, b, c, d)`` with ``v == (a*x + b)/(c*x + d)``, ``a*d - b*c != 0``,
    if ``v`` is a Moebius function of ``x``."""
    if v.is_rational_function(x) is not True:
        return None
    try:
        fv = RationalFunction.from_expr(v)
        num = TowerPoly.from_expr(fv.numerator().as_expr(), x)
        den = TowerPoly.from_expr(fv.denominator().as_expr(), x)
    except (UnsupportedConstant, PolynomialError):
        return None
    if num.degree() > 1 or den.degree() > 1 or num.coefficients_have(x) or den.coefficients_have(x):
        return None
    a, b, c, d = num.nth(1), num.nth(0), den.nth(1), den.nth(0)
    if (a*d - b*c).is_zero:
        return None
    return a, b, c, d


class _Conic:
    """The rational parametrisation of the conic of a family: ``p`` the
    parameter, ``v_of_p``, ``r_of_p`` the functions ``v`` and ``r`` of ``p``,
    ``alpha + beta*r`` the parameter as a function of ``x`` and ``r``,
    ``radicand`` the rational function ``r**2`` of ``x`` and
    ``generator`` the function of ``p`` the base function is (asin(v) ==
    2*atan(p), asinh(v) == log(p), acosh(v) == log(p))."""

    def __init__(self, family: Family, v: Expr, x: Symbol, p: Symbol) -> None:
        self.family = family
        self.p = p
        V = RationalFunction.from_expr(v)
        one = RationalFunction.from_int(1)
        P = RationalFunction.generator(p)
        if family == 'circle':
            self.v_of_p = (P*2) / (P*P + 1)
            self.r_of_p = (one - P*P) / (P*P + 1)
            # p == v/(1 + r) == (1 - r)/v
            self.alpha = one / V
            self.beta = -one / V
            self.radicand = one - V*V
            self.generator: Expr = atan(p)
            self.r_expr = sqrt(_canonical(add(_ONE, mul(_MINUS_ONE, pow(v, Integer(2)))), x))
        elif family == 'asinh':
            self.v_of_p = (P - one/P) / 2
            self.r_of_p = (P + one/P) / 2
            self.alpha = V
            self.beta = one
            self.radicand = V*V + 1
            self.generator = log(p)
            self.r_expr = sqrt(_canonical(add(pow(v, Integer(2)), _ONE), x))
        else:
            self.v_of_p = (P + one/P) / 2
            self.r_of_p = (P - one/P) / 2
            self.alpha = V
            self.beta = one
            self.radicand = V*V - 1
            self.generator = log(p)
            self.r_expr = mul(sqrt(_canonical(add(v, _MINUS_ONE), x)), sqrt(_canonical(add(v, _ONE), x)))

    def base_of_p(self, kind: str) -> Expr:
        """The base function (asin, acos, asinh, acosh) of ``v`` as a
        function of ``p``."""
        if kind == 'asin':
            return mul(Integer(2), self.generator)
        if kind == 'acos':
            return add(mul(_HALF, pi), mul(Integer(-2), self.generator))
        return self.generator


def _canonical(e: Expr, x: Symbol) -> Expr:
    """A polynomial radicand expanded; a rational one as written."""
    if e.is_polynomial(x) is True:
        return RationalFunction.from_expr(e).as_expr()
    return e


def _radical(node: Basic, x: Symbol) -> Optional[tuple[Expr, Rational]]:
    """``(B, e)`` for a power ``B**e`` with a half-odd exponent and a base
    depending on ``x``."""
    if isinstance(node, Pow) and node.base.has(x) and isinstance(node.exp, Rational) and node.exp.q == 2:
        return node.base, node.exp
    return None


def _positive_ratio(B: Expr, target: RationalFunction) -> Optional[Rational]:
    """``B/target`` if it is a positive rational number."""
    try:
        q = (RationalFunction.from_expr(B) / target).as_fraction()
    except (UnsupportedConstant, ZeroDivisionError):
        return None
    if q is None or q <= 0:
        return None
    return Rational(q.numerator, q.denominator)


def _paired(e: Expr, x: Symbol, minus: RationalFunction, plus: RationalFunction, rh: Symbol) -> Expr:
    """``e`` with the products ``(l1*(v - 1))**(k1/2)*(l2*(v + 1))**(k2/2)``
    (``k1``, ``k2`` odd, ``l1``, ``l2`` positive rationals) written as
    ``l1**(k1/2)*l2**(k2/2)*(v - 1)**((k1 - k2)/2)*rh**k2``, ``rh`` standing
    for ``sqrt(v - 1)*sqrt(v + 1)``: the principal powers satisfy
    ``B**(k/2) == sqrt(B)**k`` and ``(l*B)**(k/2) == l**(k/2)*B**(k/2)``
    for ``l > 0``, so this is an identity. Unpaired square roots are left
    (the caller refuses them)."""
    if not e.has(x):
        return e
    if isinstance(e, Mul):
        factors = [_paired(as_expr(f), x, minus, plus, rh) for f in e.args]
        k = [0, 0]
        lam: Expr = _ONE
        rest: list[Expr] = []
        for f in factors:
            found = _radical(f, x)
            side = -1
            ratio: Optional[Rational] = None
            if found is not None:
                for i, target in enumerate((minus, plus)):
                    ratio = _positive_ratio(found[0], target)
                    if ratio is not None:
                        side = i
                        break
            if found is None or side < 0 or ratio is None:
                rest.append(f)
                continue
            k[side] += found[1].p
            lam = mul(lam, pow(ratio, found[1]))
        if k[0] % 2 == 1 and k[1] % 2 == 1:
            return mul(*rest, lam, pow(minus.as_expr(), Integer((k[0] - k[1]) // 2)), pow(rh, Integer(k[1])))
        return mul(*factors)
    if isinstance(e, Add):
        return add(*[_paired(as_expr(i), x, minus, plus, rh) for i in e.args])
    if isinstance(e, Pow) and isinstance(e.exp, Integer):
        return pow(_paired(e.base, x, minus, plus, rh), e.exp)
    if isinstance(e, Pow):
        return e
    return as_expr(e._evaluated(tuple(_paired(as_expr(i), x, minus, plus, rh) if isinstance(i, Expr) else i
                                      for i in e.args)))


#: an element A + B*r of C(x)(r), r**2 the radicand
_Pair = tuple[RationalFunction, RationalFunction]


class _Back:
    """The rewriting of a function of ``p`` as a function of ``x``.

    The generator (``atan(p)`` or ``log(p)``) becomes ``value``, a function
    of the placeholder of the user's function; every other function
    application in ``p`` (a kernel) becomes a placeholder, after its
    arguments are rewritten; the rational function of ``p`` left is
    reduced modulo ``r**2 == radicand`` to ``A + B*r``, ``A`` and ``B``
    rational in ``x`` and the placeholders, and written as a polynomial in
    the placeholders with coefficients ``a(x) + b(x)*r``."""

    def __init__(self, conic: _Conic, value: Expr, placeholder: Symbol) -> None:
        self.conic = conic
        self.p = conic.p
        self.value = value
        self.placeholder = placeholder

    def _mul(self, a: _Pair, b: _Pair) -> _Pair:
        R = self.conic.radicand
        return (a[0]*b[0] + a[1]*b[1]*R, a[0]*b[1] + a[1]*b[0])

    def _horner(self, q: TowerPoly) -> _Pair:
        zero = RationalFunction.from_int(0)
        acc: _Pair = (zero, zero)
        at: _Pair = (self.conic.alpha, self.conic.beta)
        for c in q.all_coeffs():
            acc = self._mul(acc, at)
            acc = (acc[0] + c, acc[1])
        return acc

    def reduce(self, e: Expr) -> _Pair:
        """``e``, rational in ``p``, as ``A + B*r``."""
        fe = RationalFunction.from_expr(e)
        num = self._horner(TowerPoly.from_expr(fe.numerator().as_expr(), self.p))
        den = self._horner(TowerPoly.from_expr(fe.denominator().as_expr(), self.p))
        R = self.conic.radicand
        norm = den[0]*den[0] - den[1]*den[1]*R
        return ((num[0]*den[0] - num[1]*den[1]*R) / norm, (num[1]*den[0] - num[0]*den[1]) / norm)

    def _kernels(self, e: Expr, kernels: dict[Expr, Symbol]) -> Expr:
        """``e`` with the generator replaced by its value and the other
        kernels in ``p`` by placeholders."""
        if not e.has(self.p):
            return e
        if e == self.conic.generator:
            return self.value
        if isinstance(e, (Add, Mul)):
            args = [self._kernels(as_expr(i), kernels) for i in e.args]
            return add(*args) if isinstance(e, Add) else mul(*args)
        if isinstance(e, Pow) and isinstance(e.exp, Integer):
            return pow(self._kernels(e.base, kernels), e.exp)
        if e == self.p:
            return e
        new = as_expr(e._evaluated(tuple(self._kernel_arg(i) for i in e.args)))
        found = kernels.get(new)
        if found is None:
            found = Dummy('k')
            kernels[new] = found
        return found

    def _kernel_arg(self, b: Basic) -> Basic:
        if not b.has(self.p):
            return b
        if isinstance(b, Lambda):
            return Lambda(b.variables, self.to_x(b.expr))
        if isinstance(b, Expr):
            return self.to_x(b)
        # (the pairs of a Piecewise)
        return b._evaluated(tuple(self._kernel_arg(i) for i in b.args))

    def to_x(self, e: Expr) -> Expr:
        """``e``, a function of ``p``, as a function of ``x`` (with the
        placeholder of the user's function)."""
        kernels: dict[Expr, Symbol] = {}
        rational = self._kernels(e, kernels)
        A, B = self.reduce(rational)
        syms = list(kernels.values()) + [self.placeholder]
        coefficients: dict[Expr, list[Expr]] = {}
        for c, factor in ((A, _ONE), (B, self.conic.r_expr)):
            n, d = c.as_numer_denom()
            if d.has(*syms):
                coefficients.setdefault(_ONE, []).append(mul(c.as_expr(), factor))
                continue
            for term in Add.make_args(n.as_expr()):
                coeff, monomial = as_expr(term).as_independent(*syms, as_Add=False)
                parts = coefficients.setdefault(monomial, [])
                parts.append(mul((RationalFunction.from_expr(coeff) / d).as_expr(), factor))
        out = add(*[mul(add(*parts), monomial) for monomial, parts in coefficients.items()])
        return as_expr(out._xreplace_evaluated({v: k for k, v in kernels.items()}))


def _display(arcs: Sequence[_Arc], conic: _Conic, v: Expr) -> tuple[Expr, Expr]:
    """The user's function the generator is written back through (one
    of the functions of ``v`` itself, not of ``-v``), and the generator
    (``atan(p)`` or ``log(p)``) as a function of it."""
    direct = [a for a in arcs if a.sign == _ONE and a.shift == 0]
    if conic.family == 'circle':
        acos_only = all(a.kind == 'acos' for a in arcs)
        if not acos_only:
            node = next((a.node for a in direct if a.kind == 'asin'), asin(v))
            # atan(p) == asin(v)/2
            return node, mul(_HALF, node)
        node = next((a.node for a in direct if a.kind == 'acos'), acos(v))
        # atan(p) == (pi/2 - acos(v))/2
        return node, mul(_HALF, add(mul(_HALF, pi), mul(_MINUS_ONE, node)))
    node = next((a.node for a in direct), asinh(v) if conic.family == 'asinh' else acosh(v))
    return node, node


def _without_constants(e: Expr, x: Symbol) -> Expr:
    n = factor_terms(e).as_independent(x, as_Add=False)[1]
    if n.could_extract_minus_sign():
        n = mul(_MINUS_ONE, n)
    return n


def _split_logs(ans: Expr, x: Symbol) -> Expr:
    """The antiderivative ``ans`` with its logarithms ``c*log(n/d)`` (``c``
    constant) written ``c*log(n) - c*log(d)`` without the constant factors
    of ``n`` and ``d``, if that is shorter: a change by a locally constant
    function."""
    terms: list[Expr] = []
    changed = False
    for t in Add.make_args(ans):
        te = as_expr(t)
        c, lg = te.as_independent(x, as_Add=False)
        if isinstance(lg, Log):
            n, d = _arg(lg).as_numer_denom()
            if d.has(x) or n != _without_constants(n, x):
                terms.append(mul(c, log(_without_constants(n, x))))
                if d.has(x):
                    terms.append(mul(_MINUS_ONE, c, log(_without_constants(d, x))))
                changed = True
                continue
        terms.append(te)
    if not changed:
        return ans
    split = add(*[as_expr(t) for t in Add.make_args(add(*terms)) if t.has(x)])
    n_split, n_ans = count_ops(split), count_ops(ans)
    if isinstance(n_split, Integer) and isinstance(n_ans, Integer) and n_split.p < n_ans.p:
        return split
    return ans


def integrate_by_conic(f: Expr, x: Symbol, handle_first: str = 'log', rewrite_complex: Optional[bool] = None,
                       conds: str = 'piecewise') -> tuple[Expr, Expr]:
    """The integral of ``f``, with asin, acos, asinh, acosh (asec, acsc,
    asech, acsch) of algebraic functions of ``x``, as ``(ans, i)``
    (:func:`~sympy_extras.integrals.risch.risch.risch_integrate_separate`):
    ``ans`` elementary and ``i`` a proven nonelementary integral or 0.

    With one Moebius function of ``x`` (up to sign, for asin, acos and
    asinh) and no square root other than the one of the conic, the
    integrand is integrated in the parameter of the conic of the
    functions (see the module docstring) and the answer written back.
    Otherwise (other arguments, several conics, other radicals), or when
    the transcendental algorithm in the parameter gives up, a polynomial
    in the functions with algebraic coefficients is integrated by
    :func:`~sympy_extras.integrals.risch.algebraic_primitive.integrate_primitive_over_curve`
    (primitive monomials over the curve of the radicals). Raises
    ``NotImplementedError`` when neither decides.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import asin, asinh, acosh, exp, sqrt
    >>> from sympy_extras.integrals.risch.arcs import integrate_by_conic
    >>> x = symbols('x')
    >>> integrate_by_conic(x*acosh(x), x)
    (-x*sqrt(x - 1)*sqrt(x + 1)/4 + (x**2/2 - 1/4)*acosh(x), 0)
    >>> integrate_by_conic(exp(asinh(x)), x)
    (x**2/2 + x*sqrt(x**2 + 1)/2 + asinh(x)/2, 0)
    >>> integrate_by_conic(asin(x**2), x)
    (x*asin(x**2), Integral(-2*x**2/sqrt(1 - x**4), x))
    """
    try:
        return _by_conic(f, x, handle_first, rewrite_complex, conds)
    except NotImplementedError:
        from .algebraic_primitive import integrate_primitive_over_curve
        found = integrate_primitive_over_curve(f, x, handle_first, conds)
        if found is None:
            raise
        return found


def _by_conic(f: Expr, x: Symbol, handle_first: str, rewrite_complex: Optional[bool], conds: str
              ) -> tuple[Expr, Expr]:
    """:func:`integrate_by_conic` in the parameter of the conic only."""
    from .risch import NonElementaryIntegral, risch_integrate_separate, smaller_first
    # in the order of the set the conic of acos(-x)*asin(x) was that of x or of -x from one run to another, and
    # the antiderivative was collected in asin(x) or expanded
    arcs = [_arc(a) for a in smaller_first(as_expr(a) for a in f.atoms(*ARCS) if a.has(x))]
    if not arcs:
        raise ValueError('no inverse function with an algebraic derivative in %s' % (f,))
    families = {a.family for a in arcs}
    if len(families) > 1:
        raise NotImplementedError("Integrands with several conics (%s) are algebraic "
                                  "functions of genus > 0 or of several radicals." % (f,))
    family = arcs[0].family
    v = arcs[0].v
    for other in arcs[1:]:
        if _same(other.v, v):
            continue
        if family != 'acosh' and _same(other.v, mul(_MINUS_ONE, v)):
            other.negate()
            continue
        raise NotImplementedError("The arguments of the inverse functions of %s have "
                                  "different square roots." % (f,))
    abcd = _moebius(v, x)
    if abcd is None:
        raise NotImplementedError("The argument %s of the inverse functions is not a "
                                  "Moebius function of %s: its curve is not a conic." % (v, x))
    a, b, c, d = abcd
    p = Dummy('p')
    conic = _Conic(family, v, x, p)
    # x as a function of p: x == (d*v - b)/(a - c*v)
    vp = conic.v_of_p
    x_of_p = (d*vp - b) / (a - c*vp)
    dx = x_of_p.diff(p)

    # the arcs and the square roots of the conic as placeholders
    reps: dict[Basic, Basic] = {}
    values: dict[Basic, Basic] = {}
    for arc in arcs:
        h = Dummy('h')
        reps[arc.node] = h
        values[h] = add(mul(arc.sign, conic.base_of_p(arc.kind)), arc.shift)
    g = as_expr(f._xreplace_evaluated(reps))
    rh = Dummy('r')
    values[rh] = conic.r_of_p.as_expr()
    if family == 'acosh':
        V = RationalFunction.from_expr(v)
        g = _paired(g, x, V - 1, V + 1, rh)
    radicals: dict[Basic, Basic] = {}
    for node in g.atoms(Pow):
        found = _radical(node, x)
        if found is None:
            continue
        B, e = found
        ratio = _positive_ratio(B, conic.radicand) if family != 'acosh' else None
        if ratio is None:
            raise NotImplementedError("The square root %s is not the one of the conic of the "
                                      "inverse functions." % (node,))
        # (lam*R)**(k/2) == lam**(k/2)*(sqrt(R))**k for lam > 0
        radicals[node] = mul(pow(ratio, e), pow(rh, Integer(e.p)))
    g = as_expr(g._xreplace_evaluated(radicals))
    g = g.subs(x, x_of_p.as_expr())
    g = as_expr(g._xreplace_evaluated(values))
    g = mul(g, dx.as_expr())
    if g.has(x):
        raise NotImplementedError("The integrand %s is not a function of the conic." % (f,))

    ans_p, rest_p = risch_integrate_separate(g, p, None, handle_first, rewrite_complex, conds)

    node, gen_value = _display(arcs, conic, v)
    placeholder = Dummy('A')
    back = _Back(conic, gen_value.subs(node, placeholder), placeholder)

    def to_x(e: Expr) -> Expr:
        return as_expr(back.to_x(e)._xreplace_evaluated({placeholder: node}))

    ans = to_x(ans_p)
    if ans.has(p):
        raise NotImplementedError("The answer %s could not be written back in %s." % (ans_p, x))
    ans = _split_logs(add(*[as_expr(t) for t in Add.make_args(ans) if t.has(x)]), x)
    rest: Expr = Integer(0)
    if isinstance(rest_p, NonElementaryIntegral):
        if ans == 0:
            rest = NonElementaryIntegral(f, x)
        else:
            integrand = to_x(mul(rest_p.function, pow(dx.as_expr(), _MINUS_ONE)))
            if integrand.has(p):
                raise NotImplementedError("The integrand %s could not be written back in %s." % (rest_p, x))
            rest = NonElementaryIntegral(integrand, x)
    det = as_expr((a*d - b*c).as_expr())
    if (conds == 'piecewise' and rest == 0 and det.free_symbols and
            (_nonzero_number(c) or _nonzero_number(d))):
        # the isolated values of the parameters where v is constant (and
        # defined: its denominator c*x + d does not vanish identically)
        ans = _degenerate_case(f, x, ans, det, handle_first, rewrite_complex)
    return ans, rest


def _nonzero_number(e: RationalFunction) -> bool:
    n = as_expr(e.as_expr())
    return not n.free_symbols and n.is_zero is False


def _degenerate_case(f: Expr, x: Symbol, ans: Expr, det: Expr, handle_first: str,
                     rewrite_complex: Optional[bool]) -> Expr:
    """``ans`` for ``det != 0``, and for ``det == 0`` the integral of ``f``
    with its inverse functions and square roots constant (``v`` is constant
    there, and so are the square roots matched to its conic), when that is
    elementary; else ``ans``."""
    from .risch import risch_integrate_separate, smaller_first
    consts: dict[Basic, Basic] = {}
    for node in smaller_first(as_expr(n) for n in f.atoms(*ARCS) | f.atoms(Pow)):
        if node.has(x) and (isinstance(node, ARCS) or _radical(node, x) is not None):
            consts[node] = Dummy('c')
    try:
        G, rest = risch_integrate_separate(as_expr(f._xreplace_evaluated(consts)), x, None, handle_first,
                                           rewrite_complex, 'piecewise')
    except NotImplementedError:
        return ans
    if rest != 0:
        return ans
    G = as_expr(G._xreplace_evaluated({v: k for k, v in consts.items()}))
    condition = factor_terms(det).as_coeff_Mul()[1]
    return piecewise((ans, ne(condition, 0)), (G, True))
