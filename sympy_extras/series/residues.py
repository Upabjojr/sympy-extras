r"""The residue of an expression at a point (SymPy's ``residue``): the
coefficient of ``1/(x - x0)`` in its Laurent series.

The residue is read off the Laurent series at the point, which the core's
series computes for poles of any order. Besides SymPy's method:

- **the point at infinity** (``x0 = oo``, ``-oo`` or ``zoo``, the one point
  at infinity of the Riemann sphere):
  $\operatorname{Res}_{\infty} f = -\operatorname{Res}_{w=0} f(1/w)/w^2$
  [Ahlfors]_;
- **poles at a symbolic point**: ``gamma(u)`` and ``polygamma(m, u)`` whose
  argument is a nonpositive integer at the point which is a symbol
  (``residue(gamma(z), z, -n)`` for an integer ``n >= 0``) are written by
  the reflection formulas (https://dlmf.nist.gov/5.5.E3,
  https://dlmf.nist.gov/5.15.E6), in which the pole is that of
  ``1/sin(pi u)`` or ``cot(pi u)`` reduced by their period; ``beta``,
  ``factorial``, ``binomial``, the rising and falling factorials,
  ``harmonic`` and ``lowergamma`` (in its first argument) are written with
  ``gamma`` and ``polygamma`` when their series fails;
- **essential singularities**: a sum of products ``A(x) B(1/x)`` with
  ``A`` meromorphic at 0 and ``B`` entire (``exp``, ``sin``, ``cos``,
  ``sinh``, ``cosh`` of polynomials in ``1/x``): both Laurent series
  converge in a punctured disk, and the residue is the convolution
  $\sum_k a_{k-1} b_k$ of the coefficients of ``A(x)`` and ``B(w)`` at 0,
  given as formulas by the formal power series
  (:func:`~sympy_extras.series.formal.compute_fps`) and summed by the
  native summation (an unevaluated ``Sum`` when it finds no closed form:
  the series converges, and its value is the residue);
- **no isolated singularity**: a branch point (a fractional power or a
  logarithm in the expansion: ``sqrt(x)`` at 0) has no residue, and
  ``NotImplementedError`` is raised (SymPy gave 0 for ``sqrt(x)``).

Examples
========

>>> from sympy_extras.core import Symbol, Integer, oo
>>> from sympy_extras.functions import exp, gamma, sin
>>> from sympy_extras.series import residue
>>> x = Symbol('x')
>>> residue(1/x, x, 0), residue(exp(x)/x**3, x, 0), residue(1/sin(x)**2, x, 0)
(1, 1/2, 0)
>>> residue(gamma(x), x, Integer(-2))
1/2
>>> residue(x/(x - 1), x, oo), residue(exp(1/x)/(1 - x), x, 0)
(-1, -1 + E)

References
==========

.. [Ahlfors] L. V. Ahlfors, *Complex Analysis*, 3rd ed., McGraw-Hill,
   1979, Section 5.1 (the residue theorem, the residue at infinity).
.. [MK] D. S. Mitrinović, J. D. Kečkić, *The Cauchy Method of Residues*,
   Reidel, 1984, Chapter 1 (residues at essential singularities by the
   product of Laurent series).
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/series/residues.py (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; SymPy's as_coeff_mul(x) is spelled out; the essential
# singularities of entire functions of 1/x, the point at infinity, the
# symbolic poles of gamma and polygamma and the refusal at branch points
# are not SymPy's.
# ---------------------------------------------------------------------
from __future__ import annotations

from math import gcd
from typing import Final, Optional

from sympy_extras.core.parameters import evaluating
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.coreerrors import PoleError
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import DefinedFunction
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import ComplexInfinity, Infinity, Integer, NegativeInfinity, Number, pi
from sympy_extras.core.order import Order
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Exp, Log
from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh
from sympy_extras.functions.elementary.trigonometric import Cos, Sin

__all__ = ['residue']

_ENTIRE: Final = (Exp, Sin, Cos, Sinh, Cosh)


def _coeff_mul(e: Expr, x: Symbol) -> tuple[Expr, Expr]:
    """SymPy's ``e.as_coeff_mul(x)``, the dependent factors multiplied:
    the factors free of ``x`` and the others."""
    if isinstance(e, Mul):
        free = [f for f in e.args if isinstance(f, Expr) and not f.has(x)]
        dep = [f for f in e.args if isinstance(f, Expr) and f.has(x)]
        return mul(*free), mul(*dep)
    if e.has(x):
        return Integer(1), e
    return e, Integer(1)


def _essential_residue(e: Expr, x: Symbol) -> Optional[Expr]:
    """The residue at 0 of a sum of products of integer powers of ``x``
    and of functions of ``1/x`` which are entire (exponentials, sines,
    ... of polynomials in ``1/x``), when one of these occurs: such a
    function is analytic in ``w = 1/x`` for every ``w`` but 0, so that its
    Laurent series in ``x`` at 0 is the one in ``w`` at 0, and the residue
    is the coefficient of ``w``; ``None`` for another expression.

    ``x**2*exp(1/x)`` had the residue 0 (in SymPy too), and has 1/6."""
    w = Dummy('w')
    if not e.has(*_ENTIRE):
        return None
    g = e.subs(x, 1/w)
    found = False
    least = 0
    for term in Add.make_args(g):
        shift = 0
        for factor in Mul.make_args(term):
            if not factor.has(w):
                continue
            base, exponent = factor.as_base_exp() if not isinstance(factor, Exp) else (factor, Integer(1))
            if base == w and isinstance(exponent, Integer):
                shift += exponent.p
                continue
            if not isinstance(exponent, Integer) or exponent.p < 0 or not isinstance(base, _ENTIRE):
                return None
            inner = base.args[0]
            if not isinstance(inner, Expr) or inner.is_polynomial(w) is not True:
                return None
            found = True
        least = min(least, shift)
    if not found:
        return None
    # (the orders below w are lost by the powers of w in the denominators)
    expansion = (g*w**(-least)).expand().series(w, Integer(0), 2 - least).removeO().expand()
    return expansion.coeff(w, 1 - least)


def _residue_of_symbolic_order(e: Expr, x: Symbol) -> Optional[Expr]:
    """The residue at 0 of ``k*exp(c*x + d)*x**(-n)`` for a positive integer
    ``n`` with symbols, ``k*exp(d)*c**(n - 1)/factorial(n - 1)``: the series
    has no term ``1/x`` to be read (sympy/sympy#31275, V217)."""
    from sympy_extras.functions.combinatorial.factorials import factorial
    from sympy_extras.functions.elementary.exponential import exp
    order: Expr = Integer(0)
    exponent: Expr = Integer(0)
    k: Expr = Integer(1)
    for factor in Mul.make_args(e):
        if not isinstance(factor, Expr):
            return None
        if not factor.has(x):
            k = k*factor
        elif isinstance(factor, Exp):
            exponent = exponent + as_expr(factor.args[0])
        elif isinstance(factor, Pow) and factor.base == x and not factor.exp.has(x):
            order = order - factor.exp
        elif factor == x:
            order = order - 1
        else:
            return None
    if not order.free_symbols or order.is_integer is not True or order.is_positive is not True:
        return None
    c = exponent.diff(x)
    if c.has(x):
        return None
    d = as_expr(exponent.subs(x, Integer(0)))
    return k*exp(d)*c**(order - 1)/factorial(order - 1)


# ---------------------------------------------------------------- poles at a symbolic point

def _reflected_poles(e: Expr, x: Symbol) -> Expr:
    """``e`` with the ``gamma(u)`` and ``polygamma(m, u)`` whose argument
    is at ``x = 0`` a nonpositive integer with symbols (``u = x - n``, ``n``
    a nonnegative integer) written by the reflection formulas, the period of
    the sine and the cotangent taken out:

    .. math:: \\Gamma(u) = \\frac{(-1)^{u_0} \\pi}{\\sin(\\pi (u - u_0))\\,\\Gamma(1 - u)},
              \\qquad
              \\psi^{(m)}(u) = (-1)^m \\psi^{(m)}(1 - u)
              - \\pi \\frac{d^m}{dv^m} \\cot(\\pi v)\\Big|_{v = u - u_0}

    (https://dlmf.nist.gov/5.5.E3, https://dlmf.nist.gov/5.15.E6). The
    series of ``gamma(x - n)`` treated ``gamma(-n)`` as a finite value, and
    the residue was 0. A symbolic integer of unknown sign raises
    ``NotImplementedError``; a symbol which is not known to be an integer is
    a generic point (no pole)."""
    from sympy_extras.functions.elementary.trigonometric import cot, sin
    from sympy_extras.functions.special.gamma_functions import Gamma, PolyGamma, gamma, polygamma
    rules: dict[Basic, Basic] = {}
    for node in sorted(e.atoms(Gamma, PolyGamma), key=str):
        if not isinstance(node, (Gamma, PolyGamma)):
            continue
        u = as_expr(node.args[-1])
        if not u.has(x) or (isinstance(node, PolyGamma) and node.args[0].has(x)):
            continue
        u0 = as_expr(u.subs(x, Integer(0)))
        if isinstance(u0, Number) or not u0.free_symbols or u0.is_integer is not True:
            continue
        if u0.is_nonpositive is False:
            continue
        if u0.is_nonpositive is None:
            raise NotImplementedError('whether %s is a pole of %s is not known' % (u0, node))
        v = (u - u0).expand()
        if isinstance(node, Gamma):
            rules[node] = (-1)**(-u0)*pi/(sin(pi*v)*gamma((1 - u).expand()))
        else:
            order = node.args[0]
            if not isinstance(order, Integer) or order.p < 0:
                raise NotImplementedError('the poles of %s' % (node,))
            t = Dummy('t')
            cotangent = cot(pi*t)
            for _ in range(order.p):
                cotangent = cotangent.diff(t)
            rules[node] = (-1)**order.p*polygamma(order, (1 - u).expand()) - pi*as_expr(cotangent.subs(t, v))
    if not rules:
        return e
    return as_expr(e._xreplace_evaluated(rules))


def _with_gamma(e: Expr, x: Symbol) -> Expr:
    """``e`` with the functions whose series has no rule at their poles
    written with ``gamma`` and ``polygamma``: ``beta``, the factorials and
    binomials, ``harmonic`` (``polygamma(0, z + 1) + EulerGamma``) and
    ``lowergamma(s, y)`` of a moving ``s`` (``gamma(s) - uppergamma(s, y)``,
    the second entire in ``s``)."""
    from sympy_extras.functions.combinatorial.factorials import Binomial, Factorial, FallingFactorial, RisingFactorial
    from sympy_extras.functions.combinatorial.numbers import Harmonic
    from sympy_extras.functions.special.beta_functions import Beta
    from sympy_extras.functions.special.gamma_functions import Gamma, LowerGamma, PolyGamma, gamma, uppergamma
    out = e
    for kind in (Beta, Factorial, Binomial, RisingFactorial, FallingFactorial):
        if any(node.has(x) for node in out.atoms(kind)):
            out = as_expr(out.rewrite(kind, Gamma))
    if any(node.has(x) for node in out.atoms(Harmonic)):
        out = as_expr(out.rewrite(Harmonic, PolyGamma))
    rules: dict[Basic, Basic] = {}
    for node in out.atoms(LowerGamma):
        if isinstance(node, LowerGamma) and node.args[0].has(x) and not node.args[1].has(x):
            s, y = as_expr(node.args[0]), as_expr(node.args[1])
            rules[node] = gamma(s) - uppergamma(s, y)
    if rules:
        out = as_expr(out._xreplace_evaluated(rules))
    return out


# ---------------------------------------------------------------- the Laurent series

def _check_single_valued(e: Expr, x: Symbol) -> None:
    """``NotImplementedError`` when ``e`` has a branch point at 0: a power
    ``b**q`` (``q`` not an integer) or a logarithm ``log(b)`` of a ``b``
    which vanishes at 0 is discontinuous across the curves where ``b`` is
    negative, which end at 0 (a jump by the factor ``exp(2*pi*I*q)``, or
    by ``2*pi*I``), unless ``e`` does not change by these jumps (the nodes
    with the same ``b`` together): ``cosh(sqrt(x))`` and
    ``sin(sqrt(x))/x**(3/2)`` are analytic, ``sqrt(x**2)`` (``x`` or
    ``-x`` by the half plane, which the series read as ``x``) and
    ``sqrt(x)`` are not."""
    from sympy_extras.core.function import expand
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.exponential import exp
    groups: dict[Expr, dict[Basic, Basic]] = {}
    for node in e.atoms(Pow, Log):
        if not node.has(x):
            continue
        if isinstance(node, Pow):
            base, exponent = node.base, node.exp
            if not isinstance(base, Expr) or not base.has(x) or exponent.is_integer is True:
                continue
            if exponent.has(x):
                raise NotImplementedError('%s at 0: the power of a moving exponent' % (node,))
            jump: Expr = exp(2*pi*I*exponent)*node
        elif isinstance(node, Log):
            base = as_expr(node.args[0])
            jump = node + 2*pi*I
        else:
            continue
        if as_expr(base.subs(x, Integer(0))).is_zero is not True:
            continue
        groups.setdefault(base, {})[node] = jump
    for base, rules in groups.items():
        if expand(as_expr(e._xreplace_evaluated(rules)) - e) != 0:
            raise NotImplementedError('%s has a branch point at 0 (the cut of a power or logarithm of %s): '
                                      'no residue' % (e, base))


def _laurent_residue(e: Expr, x: Symbol) -> Expr:
    """The coefficient of ``1/x`` in the Laurent series of ``e`` at 0, from
    the core's series; ``NotImplementedError`` for an expansion which is
    not a Laurent series (fractional powers, logarithms: no isolated
    singularity)."""
    _check_single_valued(e, x)
    s = e
    for n in (0, 1, 2, 4, 8, 16, 32):
        s = e.nseries(x, n=n)
        order = s.getn()
        if not s.has(Order) or (order is not None and order.is_nonnegative is True):
            break
    order = s.getn() if s.has(Order) else None
    if order is not None and not isinstance(order, Integer):
        # (an O(x**(1/2)) with nothing before it: sqrt(x) had the residue 0)
        raise NotImplementedError('the expansion of %s at 0 is not a Laurent series: O(%s**%s)' % (e, x, order))
    collected = s.removeO().collect(x)
    res: Expr = Integer(0)
    for arg in (collected.args if isinstance(collected, Add) else (collected,)):
        assert isinstance(arg, Expr)
        c, m = _coeff_mul(arg, x)
        if not (m == 1 or m == x or (isinstance(m, Pow) and m.args[0] == x and isinstance(m.args[1], Integer))):
            raise NotImplementedError('term of unexpected form: %s' % m)
        if m == 1/x:
            res = res + c
    return res


# ---------------------------------------------------------------- essential singularities

def _negative_power(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` is infinite at ``x = 0`` as a polynomial in ``1/x``
    (a term ``c*x**(-k)``, ``k > 0``)."""
    for term in Add.make_args(e.expand()):
        if not isinstance(term, Expr):
            continue
        _, exponent = term.as_coeff_exponent(x)
        if isinstance(exponent, Integer) and exponent.p < 0:
            return True
    return False


def _essential_part(u: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(regular, singular)``: the terms of ``u`` regular at 0 and those
    which are a polynomial in ``1/x`` without a constant term; ``None``
    when the singular terms are not of this form."""
    regular: list[Expr] = []
    singular: list[Expr] = []
    for term in Add.make_args(u.expand()):
        if not isinstance(term, Expr):
            return None
        c, exponent = term.as_coeff_exponent(x)
        if c.has(x):
            regular.append(term)
            continue
        if isinstance(exponent, Integer) and exponent.p < 0:
            singular.append(term)
        elif exponent.is_nonnegative is True:
            regular.append(term)
        else:
            return None
    return add(*regular), add(*singular)


def _regular_at_zero(f: Expr, x: Symbol) -> bool:
    """Whether ``f`` is meromorphic at 0 by its form: every function in it
    has an argument finite at 0, and every power of an expression which
    vanishes at 0 an integer exponent."""
    from sympy_extras.core.numbers import NaN
    for node in f.atoms(DefinedFunction, Pow):
        if not node.has(x):
            continue
        if isinstance(node, Pow):
            if node.exp.has(x):
                if not isinstance(node.base, Expr) or node.base.has(x):
                    return False
                continue
            if isinstance(node.exp, Integer):
                continue
            base0 = as_expr(node.base.subs(x, Integer(0)))
            if base0.is_zero is not False or isinstance(base0, (ComplexInfinity, NaN, Infinity, NegativeInfinity)):
                return False
            continue
        if isinstance(node, Log):
            return False
        for arg in node.args:
            if not isinstance(arg, Expr) or not arg.has(x):
                continue
            value = as_expr(arg.subs(x, Integer(0)))
            if value.has(ComplexInfinity, Infinity, NegativeInfinity) or isinstance(value, NaN):
                return False
    return True


def _split_essential(term: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(A, B)`` with ``term = A*B``, ``B`` a product of entire functions
    of polynomials in ``1/x`` (at least one) and ``A`` meromorphic at 0;
    ``None`` for another term."""
    from sympy_extras.functions.elementary.exponential import exp
    a: list[Expr] = []
    b: list[Expr] = []
    for factor in Mul.make_args(term):
        if not isinstance(factor, Expr):
            return None
        if not factor.has(x):
            a.append(factor)
            continue
        base, power = factor, Integer(1)
        if isinstance(factor, Pow) and isinstance(factor.exp, Integer) and factor.exp.p > 0 \
                and isinstance(factor.base, _ENTIRE):
            base, power = factor.base, factor.exp
        if isinstance(base, _ENTIRE):
            inner = as_expr(base.args[0])
            if _negative_power(inner, x):
                parts = _essential_part(inner, x)
                if parts is None:
                    return None
                regular, singular = parts
                if isinstance(base, Exp):
                    b.append(exp(singular)**power)
                    a.append(exp(regular)**power)
                    continue
                if regular != 0:
                    return None
                b.append(factor)
                continue
        if not _regular_at_zero(factor, x):
            return None
        a.append(factor)
    if not b:
        return None
    return mul(*a), mul(*b)


class _Coefficients:
    """The Laurent coefficients of a function at 0 from its formal power
    series: finitely many ``finite[j]`` and, from ``start`` on, the
    ``formula`` in ``k`` at the exponents ``k = residue mod modulus``."""

    __slots__ = ('finite', 'formula', 'k', 'start', 'modulus', 'residue')

    def __init__(self, finite: dict[int, Expr], formula: Expr, k: Symbol, start: int, modulus: int,
                 residue: int) -> None:
        self.finite: Final[dict[int, Expr]] = finite
        self.formula: Final[Expr] = formula
        self.k: Final[Symbol] = k
        self.start: Final[int] = start
        self.modulus: Final[int] = modulus
        self.residue: Final[int] = residue

    def series_at(self, j: int) -> Expr:
        """The coefficient of the infinite part at the exponent ``j``."""
        if j < self.start or (j - self.residue) % self.modulus != 0:
            return Integer(0)
        return as_expr(self.formula.subs(self.k, Integer(j)))

    def at(self, j: int) -> Expr:
        return self.finite.get(j, Integer(0)) + self.series_at(j)


def _formula_with_congruence(formula: Expr, k: Symbol) -> Optional[tuple[Expr, int, int]]:
    """``(E, m, r)``: ``formula`` is ``E`` at ``k = r mod m`` and 0
    elsewhere (``Piecewise((E, Eq(Mod(k, m), r)), (0, True))``, the form of
    the formal power series), or ``(formula, 1, 0)``."""
    from sympy_extras.core.logic import BooleanTrue
    from sympy_extras.core.mod import Mod
    from sympy_extras.core.relational import Equality
    from sympy_extras.functions.elementary.piecewise import Piecewise
    if not isinstance(formula, Piecewise):
        return formula, 1, 0
    if len(formula.args) != 2:
        return None
    (value, condition), (other, last) = (pair.args for pair in formula.args)
    if not (isinstance(last, BooleanTrue) and other == 0 and isinstance(condition, Equality)
            and isinstance(value, Expr)):
        return None
    lhs, rhs = condition.args
    if not (isinstance(lhs, Mod) and lhs.args[0] == k and isinstance(lhs.args[1], Integer)
            and isinstance(rhs, Integer)):
        return None
    m = lhs.args[1].p
    if m <= 0:
        return None
    return value, m, rhs.p % m


def _laurent_coefficients(f: Expr, x: Symbol) -> Optional[_Coefficients]:
    """The Laurent coefficients of ``f`` at 0 as formulas, from
    :func:`~sympy_extras.series.formal.compute_fps`; ``None`` when there is
    none of the form needed."""
    from sympy_extras.series.formal import compute_fps
    if not f.has(x):
        return _Coefficients({0: f}, Integer(0), Dummy('k'), 0, 1, 0)
    try:
        found = compute_fps(f, x)
    except (NotImplementedError, ValueError, PoleError, ZeroDivisionError):
        return None
    if found is None:
        return None
    ak, xk, ind = found
    variables = ak.variables
    if len(variables) != 1 or xk.variables != variables:
        return None
    k = variables[0]
    # (the terms are ak[k]*xk[k] for k from the start of ak: Sum(ak*xk, (k, ak.start, oo)))
    if xk.formula != x**k or not isinstance(ak.start, Integer):
        return None
    parts = _formula_with_congruence(ak.formula, k)
    if parts is None:
        return None
    formula, m, r = parts
    finite: dict[int, Expr] = {}
    for term in Add.make_args(ind.expand()):
        if not isinstance(term, Expr) or term == 0:
            continue
        c, exponent = term.as_coeff_exponent(x)
        if c.has(x) or not isinstance(exponent, Integer):
            return None
        finite[exponent.p] = finite.get(exponent.p, Integer(0)) + c
    return _Coefficients(finite, formula, k, ak.start.p, m, r)


def _congruence(r1: int, m1: int, r2: int, m2: int) -> Optional[tuple[int, int]]:
    """``(r, m)`` with ``k = r mod m`` the solutions of ``k = r1 mod m1``
    and ``k = r2 mod m2`` (the Chinese remainder theorem), ``None`` when
    there is none."""
    g = gcd(m1, m2)
    if (r2 - r1) % g:
        return None
    m = m1*m2//g
    for r in range(r1 % m1, m, m1):
        if r % m2 == r2 % m2:
            return r, m
    return None


def _convolution(a: _Coefficients, b: _Coefficients) -> Expr:
    """The coefficient of ``x**(-1)`` in ``A(x)*B(1/x)``: ``sum(a[k - 1]*b[k],
    k >= 0)``, the infinite part summed by the native summation."""
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core.numbers import oo
    total: Expr = Integer(0)
    for j, c in a.finite.items():
        if j + 1 >= 0:
            total = total + c*b.at(j + 1)
    for j, c in b.finite.items():
        total = total + c*a.series_at(j - 1)
    solution = _congruence(b.residue, b.modulus, a.residue + 1, a.modulus)
    if solution is None:
        return total
    r, m = solution
    first = max(b.start, a.start + 1, 0)
    first += (r - first) % m
    t = Dummy('t', integer=True, nonnegative=True)
    index = m*t + first
    summand = as_expr(a.formula.subs(a.k, index - 1))*as_expr(b.formula.subs(b.k, index))
    if summand == 0:
        return total
    series = Sum(summand, (t, Integer(0), oo))
    value = series.doit()
    return total + value


def _essential_convolution(e: Expr, x: Symbol) -> Optional[Expr]:
    """The residue at 0 of a sum of products ``A(x)*B(1/x)``, ``A``
    meromorphic at 0 and ``B`` entire, by the convolution of their Laurent
    coefficients [MK]_; ``None`` for another expression."""
    w = Dummy('w')
    total: Expr = Integer(0)
    for term in Add.make_args(e):
        if not isinstance(term, Expr):
            return None
        if not term.has(x):
            continue
        split = _split_essential(term, x)
        if split is None:
            if not _regular_at_zero(term, x):
                return None
            total = total + _laurent_residue(term, x)
            continue
        a_part, b_part = split
        b_w = as_expr(b_part.subs(x, 1/w))
        if not _regular_at_zero(b_w, w):
            return None
        a = _laurent_coefficients(a_part, x)
        b = _laurent_coefficients(b_w, w)
        if a is None or b is None:
            return None
        total = total + _convolution(a, b)
    return total


def _essential(e: Expr, x: Symbol) -> bool:
    """Whether an entire function in ``e`` has an argument with a pole at
    0 (an essential singularity)."""
    for node in e.atoms(*_ENTIRE):
        if isinstance(node, _ENTIRE) and node.has(x) and _negative_power(as_expr(node.args[0]), x):
            return True
    return False


# PORTED FROM SYMPY: sympy/series/residues.py:residue
@evaluating
def residue(expr: ExprLike, x: Symbol, x0: ExprLike) -> Expr:
    """The residue of ``expr`` at ``x = x0``: the coefficient of
    ``1/(x - x0)`` in the Laurent series; at ``x0 = oo`` (or ``-oo``,
    ``zoo``: the point at infinity of the Riemann sphere) minus the residue
    of ``expr(1/w)/w**2`` at ``w = 0``. ``NotImplementedError`` for an
    expansion of another form (a branch point, which has no residue, or an
    essential singularity not of the form ``A(x)*B(1/x)``, ``A`` meromorphic
    and ``B`` entire); at an essential singularity of that form the residue
    is a convergent series, a ``Sum`` when it has no closed form.

    >>> from sympy_extras.core import Symbol, oo
    >>> from sympy_extras.functions import exp, gamma, polygamma
    >>> from sympy_extras.series.residues import residue
    >>> x = Symbol('x')
    >>> n = Symbol('n', integer=True, nonnegative=True)
    >>> residue(gamma(x), x, -n), residue(polygamma(0, x), x, -n)
    ((-1)**n/gamma(n + 1), -1)
    >>> residue(x**3/(x**4 + 1), x, oo), residue(exp(1/x), x, oo)
    (-1, -1)
    >>> residue(exp(x + 1/x), x, 0)
    besseli(1, 2)
    """
    e = to_expr(expr)
    point = to_expr(x0)
    if isinstance(point, (Infinity, NegativeInfinity, ComplexInfinity)):
        w = Dummy('w')
        return -residue(as_expr(e.subs(x, 1/w))/w**2, w, Integer(0))
    if point != 0:
        shifted = e.subs(x, x + point)
        assert isinstance(shifted, Expr)
        e = shifted
    return _residue_at_zero(e, x)


def _residue_at_zero(e: Expr, x: Symbol) -> Expr:
    e = _reflected_poles(e, x)
    essential = _essential_residue(e, x)
    if essential is not None:
        return essential
    if _essential(e, x):
        convolution = _essential_convolution(e, x)
        if convolution is None:
            raise NotImplementedError('the residue of %s at an essential singularity' % (e,))
        return convolution
    symbolic = _residue_of_symbolic_order(e, x)
    if symbolic is not None:
        return symbolic
    try:
        return _laurent_residue(e, x)
    except PoleError:
        rewritten = _with_gamma(e, x)
        if rewritten == e:
            raise
        return _laurent_residue(_reflected_poles(rewritten, x), x)
