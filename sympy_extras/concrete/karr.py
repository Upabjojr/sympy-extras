r"""Karr's algorithm for indefinite summation.

:func:`karr_sum` and :func:`karr_term` extend Gosper's algorithm
(:func:`~sympy_extras.concrete.gosper.gosper_sum`) from hypergeometric
terms to summands built from rational functions, hypergeometric terms
(factorials, binomials, powers) and *sums* like harmonic numbers or nested
sums, that is to summands living in a $\Pi\Sigma$-field (see
:mod:`sympy_extras.concrete.pisigma`). The summand is analysed, a
$\Pi\Sigma$-field containing it is built by adjoining a generator for every
product or sum which is not already expressible in the field, and the
telescoping equation $g(k + 1) - g(k) = f(k)$ is solved with Karr's
algorithm.

The module is written on the core (:mod:`sympy_extras.core`, the native
functions, polynomials and sums) and takes and returns its expressions;
:mod:`~sympy_extras.concrete.karr_sympy` is its face for SymPy
expressions, used by the modules still written on SymPy. One step is
not native yet and goes through SymPy for the call: the cases of the
isolated values of the parameters (:mod:`sympy_extras._special_values`),
for summands with parameters only. Creative telescoping
(:func:`~sympy_extras.concrete.creative.definite_sum`, native too) is the
last resort of :func:`summation`.

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import harmonic, factorial, binomial
>>> from sympy_extras.concrete.karr import karr_sum
>>> k, n = symbols('k n')
>>> karr_sum(harmonic(k), (k, 1, n))
n*harmonic(n) - n + harmonic(n)
>>> karr_sum(k*harmonic(k), (k, 1, n))
n*(2*n*harmonic(n) - n + 2*harmonic(n) + 1)/4
>>> karr_sum(harmonic(k)/k, (k, 1, n))
(harmonic(n)**2 + harmonic(n, 2))/2
>>> karr_sum(k*factorial(k), (k, 1, n))
n*factorial(n) + factorial(n) - 1
>>> karr_sum(binomial(2*k, k)/4**k, (k, 0, n))
(2*n + 1)*binomial(2*n, n)/4**n
>>> karr_sum(2**k/k, (k, 1, n)) is None
True

The last example is a *proof* that $\sum_{k=1}^n 2^k/k$ has no closed form
in terms of rational functions of $n$ and $2^n$.

A sum without a closed form may still be written with a sum of a simpler
summand, one with fewer nested sums (Schneider's reduction of the depth
[Schneider2008]_, :meth:`~sympy_extras.concrete.pisigma.PiSigmaField.reduce`):
``karr_sum(2**k*harmonic(k), (k, 1, n), new_sums=True)`` is
``2*2**n*harmonic(n) - Sum(2**j/j, (j, 1, n))``.
:func:`difference_field_sum` is the method through which
:class:`~sympy_extras.concrete.expr_with_limits.Sum` reaches all this
(with creative telescoping for a summand depending on a limit and the
harmonic numbers of a symbolic order summed by parts).

References
==========

.. [Karr1981] M. Karr, Summation in finite terms, J. ACM 28 (1981) 305-350.
.. [Schneider2008] C. Schneider, A refined difference field theory for
   symbolic summation, J. Symbolic Comput. 43 (2008) 611-644.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence, Union

from sympy_extras.core.parameters import evaluating
from sympy_extras._timeout import attempt
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.exprtools import factor_terms
from sympy_extras.core.logic import And, Boolean, and_, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import ComplexInfinity, Infinity, Integer, NaN, NegativeInfinity, Rational, nan, zoo
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import Eq, GreaterThan, StrictGreaterThan
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.combinatorial.numbers import Harmonic, harmonic
from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly, cancel, factor
from sympy_extras.polys.rationaltools import together
from sympy_extras.settings import settings

from ._sum_checks import (sum_of_zero_powers, with_cases_at_joint_points, with_cases_at_zero_powers, with_pole_cases, with_range_condition,
                          zero_powers)
from .expr_with_limits import Product, Sum
from .gosper import difference_at_bounds, hypersimp
from .pisigma import PiSigmaElement, PiSigmaTower, parametric_pisigma_field, rational_pisigma_field
from .summations import summation as _native_summation

__all__ = ['karr_term', 'karr_sum', 'summation', 'build_pisigma_field', 'difference_field_sum', 'SumPoint', 'SumCompute']

#: a point of the parameters: their values
SumPoint = dict[Symbol, Expr]
#: the sum computed again at a point of the parameters, ``None`` if it has
#: no closed form there
SumCompute = Callable[[SumPoint], Optional[Expr]]
#: a summation index with its bounds, or the index alone (an indefinite sum)
SumSpec = Union[Symbol, Sequence[Union[Symbol, ExprLike]]]

ZERO = Integer(0)
ONE = Integer(1)


def _symbol(s: object) -> Symbol:
    if not isinstance(s, Symbol):
        raise TypeError("%s is not a symbol" % (s,))
    return s


def _bound(e: object) -> Expr:
    if isinstance(e, Expr):
        return e
    if isinstance(e, int):
        return Integer(e)
    raise TypeError("%s is not an expression" % (e,))


def _limits(spec: SumSpec) -> tuple[Symbol, Optional[tuple[Expr, Expr]]]:
    """The index and the bounds (``None`` for an indefinite sum)."""
    if isinstance(spec, Symbol):
        return spec, None
    if len(spec) != 3:
        raise ValueError("a summation limit is (k, a, b), not %s" % (spec,))
    return _symbol(spec[0]), (_bound(spec[1]), _bound(spec[2]))


def _sorted_symbols(symbols: set[Symbol]) -> list[Symbol]:
    return sorted(symbols, key=lambda s: s.name)


def _expr_args(e: Basic) -> list[Expr]:
    return [a for a in e.args if isinstance(a, Expr)]


def _ops(e: Expr) -> int:
    n = e.count_ops()
    return n.p if isinstance(n, Integer) else 0


def _atoms(expr: Expr, k: Symbol) -> set[Expr]:
    """The subexpressions of ``expr`` depending on ``k`` which are not
    rational operations: functions of ``k``, powers with ``k`` in the
    exponent or with a non-integer exponent, sums and products."""
    if not expr.has(k) or expr == k:
        return set()
    if isinstance(expr, (Add, Mul)):
        result: set[Expr] = set()
        for a in _expr_args(expr):
            result |= _atoms(a, k)
        return result
    if isinstance(expr, Pow) and isinstance(expr.exp, Integer):
        return _atoms(expr.base, k)
    return {expr}


def _linear_shift(arg: Expr, k: Symbol) -> Optional[int]:
    """``c`` if ``arg == k + c`` with ``c`` an integer, else ``None``."""
    c = arg - k
    if isinstance(c, Integer):
        return c.p
    return None


def _linear(arg: Expr, k: Symbol) -> Optional[tuple[int, int]]:
    """``(a, b)`` if ``arg == a*k + b`` with ``a`` a positive integer and
    ``b`` an integer, else ``None``."""
    arg = arg.expand()
    a = arg.coeff(k)
    b = (arg - a*k).expand()
    if isinstance(a, Integer) and a.p > 0 and isinstance(b, Integer):
        return a.p, b.p
    return None


def _evaluate_at(expr: Expr, k: Symbol, k0: int) -> Optional[Expr]:
    value = expr.subs(k, Integer(k0))
    try:
        value = value.doit()
    except Exception:
        return None
    if value.has(NaN, ComplexInfinity, Infinity, NegativeInfinity):
        return None
    return value


def _new_field(k: Symbol, params: Sequence[Symbol]) -> PiSigmaTower:
    if params:
        return parametric_pisigma_field(k, params)
    return rational_pisigma_field(k)


class _Builder:
    """Builds a $\\Pi\\Sigma$-field containing given expressions: the
    field grows (``field`` is replaced by the extended one) as the atoms
    of the expressions are represented in it."""

    def __init__(self, k: Symbol, params: Sequence[Symbol]) -> None:
        self.k: Symbol = k
        self.field: PiSigmaTower = _new_field(k, params)
        #: atom -> expression in k and the generator symbols
        self.known: dict[Expr, Expr] = {}

    def convert(self, expr: Expr) -> PiSigmaElement:
        """The element of the field equal to ``expr``, adjoining
        generators as needed."""
        atoms = sorted(_atoms(expr, self.k), key=lambda a: (_ops(a), str(a)))
        for atom in atoms:
            if atom not in self.known:
                self.known[atom] = self._represent(atom)
        rewritten = expr.xreplace(self.known)
        try:
            return self.field.from_expr(rewritten)
        except (ValueError, TypeError, ZeroDivisionError, BasePolynomialError) as e:
            raise ValueError("%s is not a rational expression in the summation "
                             "index, the parameters and the sequences of the "
                             "field: %s" % (expr, e))

    def _represent(self, atom: Expr) -> Expr:
        k = self.k
        # sums and products with a shifted upper limit are expressed through
        # the unshifted ones
        canonical, shift = self._canonical(atom)
        if shift:
            if canonical not in self.known:
                self.known[canonical] = self._represent(canonical)
            element = self.field.from_expr(self.known[canonical])
            return self.field.to_expr(self.field.sigma(element, shift), substitute=False)
        if isinstance(atom, Harmonic):
            order = atom.args[1] if len(atom.args) > 1 else ONE
            linear = _linear(atom.args[0], k)
            if linear is not None and not order.has(k):
                a, b = linear
                # H_{a(k+1)+b} - H_{ak+b} = sum of the a reciprocals in between
                beta: Expr = ZERO
                for i in range(1, a + 1):
                    beta = beta + ONE/(a*k + b + i)**order
                return self._sigma(atom, beta)
        if isinstance(atom, Sum) and len(atom.limits) == 1:
            j, lo, hi = atom.limits[0]
            if hi == k and not lo.has(k) and not atom.function.has(k):
                return self._sigma(atom, atom.function.subs(j, k + 1))
        if isinstance(atom, Product) and len(atom.limits) == 1:
            j, lo, hi = atom.limits[0]
            if hi == k and not lo.has(k) and not atom.function.has(k):
                return self._pi(atom, atom.function.subs(j, k + 1))
        ratio = hypersimp(atom, k)
        if ratio is not None and ratio != ZERO:
            return self._pi(atom, ratio)
        raise ValueError("%s is not a hypergeometric term or an indefinite sum "
                         "in %s" % (atom, k))

    def _canonical(self, atom: Expr) -> tuple[Expr, int]:
        """``(atom with k in place of k + c, c)`` for harmonic numbers, sums
        and products with argument or upper limit ``k + c``."""
        k = self.k
        if isinstance(atom, Harmonic):
            linear = _linear(atom.args[0], k)
            if linear is not None:
                a, b = linear
                b0 = b % a
                if b != b0:
                    argument = a*k + b0
                    shifted = Harmonic(argument, *atom.args[1:]) if len(atom.args) > 1 else Harmonic(argument)
                    return shifted, (b - b0)//a
        if isinstance(atom, (Sum, Product)) and len(atom.limits) == 1:
            j, lo, hi = atom.limits[0]
            shift = _linear_shift(hi, k)
            if shift and not lo.has(k) and not atom.function.has(k):
                unshifted: Expr = (Sum(atom.function, (j, lo, k)) if isinstance(atom, Sum)
                                   else Product(atom.function, (j, lo, k)))
                return unshifted, shift
        return atom, 0

    def _is_constant_expr(self, c: Expr) -> bool:
        """Whether ``c`` is an element of the constants (a rational
        function of the parameters)."""
        try:
            return self.field.is_constant(self.field.from_expr(c))
        except (ValueError, TypeError, ZeroDivisionError):
            return False

    def _initial_constant(self, atom: Expr, w_expr: Expr, ratio: bool = False) -> Optional[Expr]:
        """The constant ``atom - w`` (or ``atom/w``) as an element of the
        constants, by evaluation at a point, or ``None``."""
        for k0 in range(0, 12):
            a0 = _evaluate_at(atom, self.k, k0)
            w0 = _evaluate_at(w_expr, self.k, k0)
            if a0 is None or w0 is None:
                continue
            if ratio:
                if w0 == ZERO:
                    continue
                c = cancel(a0/w0)
            else:
                c = cancel(a0 - w0)
            if not self._is_constant_expr(c):
                return None
            # the identity must hold for all k: check at another point
            k1 = k0 + 1
            a1 = _evaluate_at(atom, self.k, k1)
            w1 = _evaluate_at(w_expr, self.k, k1)
            if a1 is not None and w1 is not None:
                check = cancel(a1/w1 - c) if ratio else cancel(a1 - w1 - c)
                if check != ZERO:
                    return None
            return c
        return None

    def _sigma(self, atom: Expr, beta: Expr) -> Expr:
        b = self.convert(beta)
        w = self.field.telescope(b)
        if w is not None:
            c = self._initial_constant(atom, self.field.to_expr(w))
            if c is not None:
                return self.field.to_expr(w, substitute=False) + c
        self.field, symbol = self.field.extend('sigma', b, atom)
        return symbol

    def _pi(self, atom: Expr, alpha: Expr) -> Expr:
        a = self.convert(alpha)
        sols = self.field.solve_embedded(a, [])
        if sols:
            for _, w in sols:
                if w != self.field.zero:
                    c = self._initial_constant(atom, self.field.to_expr(w), ratio=True)
                    if c is not None:
                        return c*self.field.to_expr(w, substitute=False)
        self.field, symbol = self.field.extend('pi', a, atom)
        return symbol


def _auto_extensions(f: Expr, k: Symbol) -> list[Expr]:
    """Harmonic numbers to adjoin when the telescoping fails: for a summand
    with harmonic numbers or nested sums of total degree ``d`` and highest
    order ``m``, the harmonic numbers of orders up to ``m + d``."""
    atoms = [a for a in _atoms(f, k) if isinstance(a, (Harmonic, Sum))]
    if not atoms:
        # a rational summand with no closed form in the rational functions
        # sums to harmonic numbers: partial fractions give orders up to
        # the multiplicity of the poles (sum 1/k is harmonic(n),
        # sympy-extras#34)
        numerator, denominator = f.as_numer_denom()
        if not denominator.has(k) or f.is_rational_function(k) is not True:
            return []
        try:
            factors = Poly(denominator, k).factor_list()[1]
        except (BasePolynomialError, ValueError, TypeError):
            return []
        multiplicity = max((m for _, m in factors), default=0)
        return [harmonic(k, Integer(m)) for m in range(1, multiplicity + 1)]
    order = 1
    for a in atoms:
        if isinstance(a, Harmonic) and len(a.args) > 1:
            m_ = a.args[1]
            if isinstance(m_, Integer):
                order = max(order, m_.p)
    degree = 0
    for a in atoms:
        degree = max(degree, _degree_in(f, a))
    return [harmonic(k, Integer(m)) for m in range(1, order + max(degree, 1) + 1)]


def _degree_in(expr: Expr, atom: Expr) -> int:
    """The degree of ``expr`` in ``atom`` (an upper bound)."""
    if expr == atom:
        return 1
    if not expr.has(atom):
        return 0
    if isinstance(expr, Add):
        return max(_degree_in(a, atom) for a in _expr_args(expr))
    if isinstance(expr, Mul):
        return sum(_degree_in(a, atom) for a in _expr_args(expr))
    if isinstance(expr, Pow) and isinstance(expr.exp, Integer):
        return abs(expr.exp.p)*_degree_in(expr.base, atom)
    return 1


def _build(f: Expr, k: Symbol, extensions: Sequence[Expr]) -> tuple[PiSigmaTower, PiSigmaElement, list[Expr]]:
    """The field, the element equal to ``f`` and the atoms represented in
    the field."""
    symbols = set(f.free_symbols)
    for e in extensions:
        symbols |= e.free_symbols
    builder = _Builder(k, _sorted_symbols(symbols - {k}))
    for e in extensions:
        builder.convert(e)
    element = builder.convert(f)
    return builder.field, element, list(builder.known)


def build_pisigma_field(f: ExprLike, k: Symbol, extensions: Sequence[Expr] = ()) -> tuple[PiSigmaTower, PiSigmaElement]:
    r"""A $\Pi\Sigma$-field containing ``f`` and the ``extensions``, and
    the element of the field equal to ``f``.

    Returns ``(field, element)``, the field a
    :class:`~sympy_extras.concrete.pisigma.PiSigmaField` (over the
    rationals, or over the rational functions of the parameters). The
    symbols of ``f`` other than ``k`` are parameters (constants).

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import harmonic, factorial
    >>> from sympy_extras.concrete.karr import build_pisigma_field
    >>> k = Symbol('k')
    >>> F, f = build_pisigma_field(harmonic(k + 1)*factorial(k), k)
    >>> F.extensions
    (Extension(pi, factorial(k), k + 1), Extension(sigma, harmonic(k), 1/(k + 1)))
    >>> F.to_expr(f)
    (k*harmonic(k) + harmonic(k) + 1)*factorial(k)/(k + 1)
    """
    field, element, _ = _build(to_expr(f), _symbol(k), extensions)
    return field, element


def _telescope(f: Expr, k: Symbol, extensions: Sequence[Expr], auto: bool
               ) -> tuple[PiSigmaTower, PiSigmaElement, Optional[PiSigmaElement]]:
    """The field, the element and a telescoper for ``f``, trying the
    automatic extensions if the first attempt fails."""
    field, element, known = _build(f, k, extensions)
    g = field.telescope(element)
    if g is None and auto:
        extra = [e for e in _auto_extensions(f, k) if e not in extensions and e not in known]
        if extra:
            field, element, _ = _build(f, k, list(extensions) + extra)
            g = field.telescope(element)
    return field, element, g


def karr_term(f: ExprLike, k: Symbol, extensions: Sequence[Expr] = (), auto: bool = True,
              special_values: bool = True) -> Optional[Expr]:
    r"""Indefinite sum of ``f`` by Karr's algorithm: ``g`` with
    ``g.subs(k, k + 1) - g == f``, or ``None`` if there is none in the
    $\Pi\Sigma$-field built from ``f``.

    Parameters
    ==========

    f : Expr
        The summand: a rational expression in ``k``, hypergeometric terms
        (factorials, binomials, powers, ``RisingFactorial``, ...),
        harmonic numbers ``harmonic(k + c, m)`` and sums or products with
        upper limit ``k + c`` (``c`` an integer). Other symbols are
        parameters.
    k : Symbol
        The summation index.
    extensions : iterable of Expr, optional
        Sequences to adjoin to the field even if they do not occur in ``f``,
        when the closed form needs them.
    auto : bool
        If the telescoping fails and ``f`` contains harmonic numbers or
        nested sums, retry with the harmonic numbers of the orders up to
        the highest order plus the degree of ``f`` in the sums adjoined
        (for instance $\sum_k H_k/k = (H_k^2 + H_k^{(2)})/2$ needs
        $H_k^{(2)}$).
    special_values : bool
        Add a case for each isolated value of the parameters at which the
        indefinite sum is undefined, the sum computed again there
        (:func:`~sympy_extras.concrete.karr_sympy.with_sum_special_values`);
        the cases whose sum has no closed form there are left out.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import harmonic, factorial
    >>> from sympy_extras.concrete.karr import karr_term
    >>> k = Symbol('k')
    >>> karr_term(harmonic(k), k)
    k*(harmonic(k) - 1)
    >>> karr_term(k*factorial(k), k)
    factorial(k)
    >>> karr_term(factorial(k)/k, k) is None
    True
    >>> karr_term(harmonic(k)/(k + 1), k)
    (harmonic(k)**2 - harmonic(k, 2))/2

    The value of a parameter at which the indefinite sum is undefined
    gets a case of its own:

    >>> y = Symbol('y')
    >>> karr_term(y**k, k)
    Piecewise((k, Eq(y, 1)), (y**k/(y - 1), True))
    """
    f_ = to_expr(f)
    k_ = _symbol(k)
    field, element, g = _telescope(f_, k_, extensions, auto)
    if g is None:
        return None
    value = field.to_expr(g)
    if not special_values:
        return value

    def at_point(point: SumPoint) -> Optional[Expr]:
        return karr_term(f_.xreplace(point), k_, [e.xreplace(point) for e in extensions], auto)

    return _with_special_values(value, f_, [k_], [], at_point, keep_unevaluated=False)


@evaluating
def karr_sum(f: ExprLike, k: SumSpec, extensions: Sequence[Expr] = (), auto: bool = True,
             special_values: bool = True, new_sums: bool = False) -> Optional[Expr]:
    r"""Definite sum $\sum_{k=a}^{b} f(k)$ by Karr's algorithm.

    ``k`` is ``(k, a, b)``; the result is $g(b + 1) - g(a)$ where ``g`` is
    the indefinite sum of :func:`karr_term`, following Karr's summation
    convention (:class:`~sympy_extras.concrete.expr_with_limits.Sum`).
    ``None`` is returned if there is no closed form in the
    $\Pi\Sigma$-field built from the summand (and the ``extensions``).
    With ``k`` a symbol the indefinite sum is returned (:func:`karr_term`).
    With ``special_values`` (the default) the isolated values of the
    parameters of the summand at which the closed form is undefined get
    cases of their own
    (:func:`~sympy_extras.concrete.karr_sympy.with_sum_special_values`).

    With ``new_sums`` a sum without a closed form in the field may be given
    in terms of sums of fewer nested sums (Schneider's reduction of the
    depth): $f = g(k + 1) - g(k) + h$ with $h$ free of the deepest sum of
    $f$ (:meth:`~sympy_extras.concrete.pisigma.PiSigmaField.reduce`), and
    the sum is $g(b + 1) - g(a)$ plus the sum of $h$, a closed form where
    Karr's algorithm finds one, else ``Sum(h(j), (j, a, b))`` with a new
    index ``j`` (an integer symbol named ``j``, ``i``, ``l``, ... after the
    names in use), the summand shifted to its simplest form and the
    range moved back to ``(a, b)`` by the terms at its ends. ``None`` when
    no such reduction exists either (no sum of $h$ has fewer nested sums
    than that of $f$).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import harmonic
    >>> from sympy_extras.concrete.karr import karr_sum
    >>> k, n, y = symbols('k n y')
    >>> karr_sum(harmonic(k)**2, (k, 1, n))
    n*harmonic(n)**2 - 2*n*harmonic(n) + 2*n + harmonic(n)**2 - harmonic(n)
    >>> karr_sum(1/(k*(k + 1)), (k, 1, n))
    n/(n + 1)
    >>> karr_sum(k**2*2**k, (k, 0, n))
    2*(2**n*n**2 - 2*2**n*n + 3*2**n - 3)
    >>> karr_sum(y**k, (k, 0, n))
    Piecewise((n + 1, Eq(y, 1)), ((y*y**n - 1)/(y - 1), True))

    A sum which needs a sum of a simpler summand:

    >>> karr_sum(2**k*harmonic(k), (k, 1, n)) is None
    True
    >>> karr_sum(2**k*harmonic(k), (k, 1, n), new_sums=True)
    2*2**n*harmonic(n) - Sum(2**j/j, (j, 1, n))
    """
    f_ = to_expr(f)
    index, bounds = _limits(k)
    if bounds is None:
        return karr_term(f_, index, extensions, auto, special_values)
    a, b = bounds
    field, element, g = _telescope(f_, index, extensions, auto)
    if g is None:
        if not new_sums:
            return None
        reduced = _reduced_sum(f_, index, a, b, extensions, auto)
        if reduced is None:
            return None
        value, antidifference = reduced
    else:
        # g(b + 1) is sigma(g) at b, which keeps the generators unshifted
        difference = difference_at_bounds(field.to_expr(field.sigma(g)), field.to_expr(g), (index, a, b))
        if difference is None:
            return None
        value, antidifference = factor_terms(cancel(difference.doit())), field.to_expr(g)
    repaired = _repaired_at_poles(value, antidifference, f_, index, a, b)
    if not special_values:
        return repaired

    def at_point(point: SumPoint) -> Optional[Expr]:
        return karr_sum(f_.xreplace(point), (index, a, b), [e.xreplace(point) for e in extensions], auto,
                        new_sums=new_sums)

    return _with_special_values(repaired, f_, [index], [a, b], at_point)


# ----------------------------------------------------------------------
# new sums in the answer: the reduction of the depth


def _reduced(f: Expr, k: Symbol, extensions: Sequence[Expr]
             ) -> Optional[tuple[PiSigmaTower, PiSigmaElement, PiSigmaElement]]:
    r"""``(field, g, h)`` with $f = \sigma(g) - g + h$ and $h$ of a smaller
    nesting depth of sums than ``f``
    (:meth:`~sympy_extras.concrete.pisigma.PiSigmaTower.sum_depth`), or
    ``None``. The field is built with the hypergeometric terms first, so
    that the sums are the top generators, and the top $\Sigma$-generators
    are reduced one after the other
    (:meth:`~sympy_extras.concrete.pisigma.PiSigmaField.reduce`)."""
    atoms = sorted(_atoms(f, k), key=lambda e: (_ops(e), str(e)))
    first = [e for e in atoms if not isinstance(e, (Harmonic, Sum))]
    try:
        field, element, _ = _build(f, k, first + list(extensions))
    except ValueError:
        return None
    depth = field.sum_depth(element)
    if depth == 0:
        return None
    g = field.zero
    h = element
    while h:
        level = field.level_of(h)
        if level < 1:
            break
        reduced = field.reduce(h, level)
        if reduced is None:
            break
        step, h = reduced
        g = g + step
    if h and field.sum_depth(h) >= depth:
        return None
    return field, g, h


def _reduced_sum(f: Expr, k: Symbol, a: Expr, b: Expr, extensions: Sequence[Expr], auto: bool
                 ) -> Optional[tuple[Expr, Expr]]:
    """The sum of ``f`` from ``a`` to ``b`` with new sums of fewer nested
    sums (:func:`_reduced`), and the antidifference of its closed part;
    ``None`` when there is no reduction."""
    found = _reduced(f, k, extensions)
    if found is None:
        return None
    field, g, h = found
    antidifference = field.to_expr(g)
    difference = difference_at_bounds(field.to_expr(field.sigma(g)), antidifference, (k, a, b))
    if difference is None:
        return None
    closed, sums = _sum_of(field.to_expr(h), _partial_fractions(field, h), k, a, b, auto)
    return factor_terms(cancel(as_expr(difference.doit()) + closed) + sums), antidifference


def _partial_fractions(field: PiSigmaTower, h: PiSigmaElement) -> list[list[Expr]]:
    """The terms of the partial fractions of ``h`` in the index, the
    generators of the field taken as constants, grouped by their product
    of generators, the generators then replaced by their sequences:
    ``-2**(k + 1)*(k - 1)/(k + 1)`` is ``-2*2**k + 4*2**k/(k + 1)``, whose
    first term has a closed sum, and ``(2*binomial(2*k, k)/4**k - 1)/(k +
    1)`` has the groups ``2*binomial(2*k, k)/(4**k*(k + 1))`` and ``-1/(k +
    1)``."""
    from sympy_extras.polys.partfrac import apart
    symbolic = field.to_expr(h, substitute=False)
    found = attempt(lambda: apart(symbolic, field.k), _CHECK_SECONDS, native=True)
    generators = [e.symbol for e in field.extensions]
    groups: dict[Expr, list[Expr]] = {}
    for fraction in Add.make_args(found if found is not None else symbolic):
        for term in Add.make_args(fraction.expand()):
            # (a generator in the denominator, 4**k, cancelled from -4**k/(4**k*k + 4**k))
            term = factor_terms(cancel(term))
            groups.setdefault(term.as_independent(*generators, as_Add=False)[1], []).append(term)
    images: dict[Basic, Basic] = {e.symbol: e.expr for e in field.extensions}
    return [[as_expr(t._xreplace_evaluated(images)) for t in group] for group in groups.values()]


def _karr_closed(f: Expr, k: Symbol, a: Expr, b: Expr, auto: bool) -> Optional[Expr]:
    """:func:`karr_sum` without cases, ``None`` also for a summand out of
    its scope."""
    try:
        return karr_sum(f, (k, a, b), auto=auto, special_values=False)
    except (ValueError, TypeError, ZeroDivisionError, BasePolynomialError):
        return None


def _sum_of(h: Expr, groups: Sequence[Sequence[Expr]], k: Symbol, a: Expr, b: Expr, auto: bool) -> tuple[Expr, Expr]:
    """The sum of ``h``, whose terms are ``groups``
    (:func:`_partial_fractions`), from ``a`` to ``b`` as a closed part and
    new sums: the closed form of Karr's algorithm for the whole, else for
    each group, else for each term; the terms of a group without one in a
    new sum (:func:`_new_sum`)."""
    if h == ZERO:
        return ZERO, ZERO
    whole = _karr_closed(h, k, a, b, auto)
    if whole is not None:
        return whole, ZERO
    closed: Expr = ZERO
    sums: Expr = ZERO
    for group in groups:
        together_ = _karr_closed(add(*group), k, a, b, auto)
        if together_ is not None:
            closed = closed + together_
            continue
        left: Expr = ZERO
        for term in group:
            value = _karr_closed(term, k, a, b, auto)
            if value is None:
                left = left + term
            else:
                closed = closed + value
        if left != ZERO:
            boundary, new = _new_sum(left, k, a, b)
            closed, sums = closed + boundary, sums + new
    return closed, sums


#: the shifts of the index tried for the simplest summand of a new sum
_SHIFTS = (0, 1, -1, 2, -2)


def _new_index(e: Expr, k: Symbol) -> Symbol:
    """A summation index for a new sum in an expression with the symbols
    of ``e`` (``k`` aside): an integer symbol named ``j``, ``i``, ``l``,
    ``m``, ``p`` or ``q``, the first one free (the convention of
    :func:`~sympy_extras.concrete.creative.definite_sum`)."""
    names = {s.name for s in _symbols_of(e) - {k}}
    for name in ('j', 'i', 'l', 'm', 'p', 'q'):
        if name not in names:
            return Symbol(name, integer=True)
    return Dummy('j', integer=True)


def _finite_terms(q: Expr, j: Symbol, first: Expr, count: int) -> Optional[Expr]:
    """The sum of ``q`` at ``j = first, ..., first + count - 1``, ``None``
    if a term is undefined."""
    total: Expr = ZERO
    for d in range(count):
        term = as_expr(q._xreplace_evaluated({j: first + d})).doit()
        if term.has(nan, zoo):
            return None
        total = total + term
    return total


def _new_sum(h: Expr, k: Symbol, a: Expr, b: Expr) -> tuple[Expr, Expr]:
    """The sum of ``h`` from ``a`` to ``b`` as an unevaluated sum over a new
    index, with the terms at the ends: ``(boundary, sum)``. The summand is
    shifted to its simplest form (``2**j/j`` rather than
    ``2**(j + 1)/(j + 1)``), the upper limit kept at ``b`` and the lower
    one moved back to ``a`` when ``a`` is an integer and the shifted
    summand defined there; the factors free of the index are outside."""
    j = _new_index(h + a + b, k)
    candidates: list[tuple[tuple[int, int, int, int], int, Expr, Expr]] = []
    for d in _SHIFTS:
        shifted = cancel(as_expr(h._xreplace_evaluated({k: j - d})))
        factored = attempt(lambda: factor(shifted), _CHECK_SECONDS, native=True)
        shifted = factor_terms(shifted) if factored is None else factored
        # the sum over (a + d, b + d) with the upper limit moved back to b
        if d > 0:
            upper = _finite_terms(shifted, j, b + 1, d)
        else:
            moved = _finite_terms(shifted, j, b + d + 1, -d)
            upper = None if moved is None else -moved
        if upper is not None:
            # (the arguments of the factorials and binomials first: binomial(2*j, j) rather than
            # binomial(2*(j - 1), j - 1))
            arguments = sum(_ops(e) for atom in _atoms(shifted, j) for e in _expr_args(atom))
            candidates.append(((arguments, _ops(shifted), len(str(shifted)), abs(d)), d, shifted, upper))
    _, d, q, boundary = min(candidates, key=lambda c: c[0])
    lower = a + d
    if isinstance(a, Integer) and d:
        # the lower limit moved back to a where the shifted summand is defined
        ends = _finite_terms(q, j, a, d) if d > 0 else _finite_terms(q, j, a + d, -d)
        if ends is not None:
            boundary = boundary - ends if d > 0 else boundary + ends
            lower = a
    coefficient, summand = q.as_independent(j, as_Add=False)
    return boundary, coefficient*Sum(summand, (j, lower, b))


#: the seconds given to the search for the poles of a summand at a point
_POLE_SECONDS = 2.0
#: the seconds given to the evaluation of a case at one sample point
_CHECK_SECONDS = 2.0
#: the sample values of the parameters left free by a point, in the checks
_SAMPLES = (Rational(17, 7), Rational(23, 9), Rational(31, 11), Rational(41, 13))
#: the number of values of the upper limit (or of the index) checked
_CHECKS = 3
#: the relative difference beyond which a case disagrees with the direct sum
_TOLERANCE = 1e-9


def _rule(point: SumPoint) -> dict[Basic, Basic]:
    """A point as a replacement rule."""
    return {s: v for s, v in point.items()}


def _by_name(symbols: set[Symbol]) -> list[Symbol]:
    return sorted(symbols, key=lambda s: s.name)


def _symbols_of(e: Basic) -> set[Symbol]:
    return {s for s in e.free_symbols if isinstance(s, Symbol)}


def _pole_in_range(term: Expr, k: Symbol, lower: Expr, upper: Expr) -> bool:
    """Whether ``term`` has a pole at an integer ``k`` of the range from
    ``lower`` (an integer) to ``upper`` (an integer, else unbounded): a
    factor ``c*k + d`` of its denominator with an integer root there. For
    another lower limit, or a denominator which is no polynomial in ``k``,
    ``False``: nothing is known."""
    from sympy_extras.polys.polytools import Poly, factor_list
    from sympy_extras.polys.rationaltools import together
    if not isinstance(lower, Integer):
        return False
    denominator = together(term).as_numer_denom()[1]
    if not denominator.has(k) or denominator.is_polynomial(k) is not True:
        return False
    factored = attempt(lambda: factor_list(denominator, k), _POLE_SECONDS, native=True)
    if factored is None:
        return False
    for factor_, _ in factored[1]:
        polynomial = Poly(factor_, k)
        if polynomial.degree() != 1:
            continue
        root = cancel(-polynomial.nth(0)/polynomial.LC())
        if isinstance(root, Integer) and root.p >= lower.p and (not isinstance(upper, Integer) or root.p <= upper.p):
            return True
    return False


def _upper_values(lower: Integer, upper: Expr) -> Optional[list[tuple[SumPoint, int]]]:
    """The values of the symbol of ``upper`` (of the form ``c*m + d``,
    ``c`` a positive and ``d`` any integer, or an integer) at which a sum
    from ``lower`` is checked, with the upper limit there; ``None`` for
    another upper limit."""
    from sympy_extras.polys.polytools import Poly
    if isinstance(upper, Integer):
        return [({}, upper.p)]
    symbols = _by_name(_symbols_of(upper))
    if len(symbols) != 1 or upper.is_polynomial(symbols[0]) is not True:
        return None
    m = symbols[0]
    polynomial = Poly(upper, m)
    c, d = polynomial.nth(1), polynomial.nth(0)
    if polynomial.degree() != 1 or not isinstance(c, Integer) or not isinstance(d, Integer) or c.p <= 0:
        return None
    # the first value of m with an upper limit of at least lower - 1 (the
    # empty sum) and nonnegative (the limits of definite_sum are for m >= 0)
    first = max(0, -((d.p - lower.p + 1)//c.p))
    return [({m: Integer(v)}, c.p*v + d.p) for v in range(first, first + _CHECKS)]


def _disagrees(value: Expr, term: Expr, k: Symbol, bounds: Optional[tuple[Expr, Expr]], indefinite: bool) -> bool:
    """Whether ``value``, the sum of ``term`` from ``bounds[0]`` to
    ``bounds[1]`` (or its antidifference in ``k``, when ``indefinite``),
    is refuted by the sum computed term by term at a few values of the
    upper limit (by the difference of the antidifference at a few values
    of ``k``), the other symbols at sample values. A value which cannot
    be evaluated reliably there (:func:`~sympy_extras._numeric.reliable_value`
    gives ``None``) is not refuted."""
    from sympy_extras._numeric import reliable_value
    checks: list[tuple[Expr, Expr]] = []
    if bounds is not None:
        lower, upper = bounds
        if not isinstance(lower, Integer):
            return False
        uppers = _upper_values(lower, upper)
        if uppers is None:
            return False
        for at, top in uppers:
            shifted = as_expr(term._xreplace_evaluated(_rule(at)))
            direct = add(*[as_expr(shifted.subs(k, Integer(i))) for i in range(lower.p, top + 1)])
            checks.append((as_expr(value._xreplace_evaluated(_rule(at))), direct))
    elif indefinite:
        for i in range(2, 2 + _CHECKS):
            checks.append((as_expr(value.subs(k, Integer(i + 1))) - as_expr(value.subs(k, Integer(i))),
                           as_expr(term.subs(k, Integer(i)))))
    else:
        return False
    for case, direct in checks:
        others = _by_name((_symbols_of(case) | _symbols_of(direct)) - {k})
        samples: dict[Basic, Basic] = {s: _SAMPLES[i % len(_SAMPLES)] + i//len(_SAMPLES)
                                       for i, s in enumerate(others)}
        evaluated = attempt(lambda: as_expr(case._xreplace_evaluated(samples)).doit(), _CHECK_SECONDS, native=True)
        if evaluated is None:
            continue
        difference = reliable_value(evaluated - as_expr(direct._xreplace_evaluated(samples)), 15)
        size = reliable_value(as_expr(direct._xreplace_evaluated(samples)), 15)
        if difference is None or size is None:
            continue
        if abs(complex(difference)) > _TOLERANCE*(1 + abs(complex(size))):
            return True
    return False


def _sum_special_values_native(value: Expr, f: Expr, indices: Sequence[Symbol], limits: Sequence[Expr],
                               compute: SumCompute, keep_unevaluated: bool = True,
                               defined: Optional[Callable[[SumPoint], bool]] = None) -> Expr:
    """The value of a sum of ``f`` with a case for each isolated value of
    the parameters of the summand at which it is undefined, the sum
    computed again there by ``compute``
    (:func:`~sympy_extras.concrete.karr_sympy.with_sum_special_values` on
    the core, with the native :func:`sympy_extras._special_values.with_special_values`):
    no case where the summand is ``nan`` or ``zoo``, has a pole at an
    integer of the range, or ``defined`` refutes the point; the powers of
    ``0`` summed by their values; with the numerical checks each case is
    compared with the sum term by term. A case which is not found, or is
    refuted, is the unevaluated sum at the point."""
    from sympy_extras._special_values import (_flattened, equality_points, points_of_inner_sums,
                                              with_special_values)
    from sympy_extras.assumptions.ask import Assumptions
    excluded: set[Symbol] = set(indices)
    for limit in limits:
        excluded |= _symbols_of(limit)
    parameters = _by_name(_symbols_of(f) - excluded)
    if not parameters:
        return value
    index = indices[0]
    bounds = (limits[0], limits[1]) if len(limits) == 2 else None
    indefinite = not limits and len(indices) == 1

    def defined_at(point: SumPoint) -> bool:
        term = as_expr(f._xreplace_evaluated(_rule(point)))
        if term.has(nan, zoo):
            return False
        if bounds is not None and _pole_in_range(term, index, bounds[0], bounds[1]):
            return False
        return defined is None or defined(point)

    def checked(point: SumPoint, at: Assumptions) -> Optional[Expr]:
        term = as_expr(f._xreplace_evaluated(_rule(point)))
        if bounds is not None and zero_powers(term, index):
            special = sum_of_zero_powers(term, index, bounds[0], bounds[1])
            if special is not None:
                # (the sum of binomial(n, k)*z**k/(k + 1) from 0 to n was 1 at z = 0 for every n, also for n = -1)
                special = with_range_condition(special, term, index, bounds[0], bounds[1])
        else:
            special = compute(point)
        if special is not None and settings.numerical_checks and _disagrees(special, term, index, bounds, indefinite):
            special = None
        if (special is None or special.has(nan, zoo)) and bounds is not None and len(indices) == 1:
            # the case stays, unevaluated
            return Sum(term, (index, bounds[0], bounds[1])) if keep_unevaluated else None
        return special

    found = with_special_values(value, parameters, None, checked, defined_at, keep_unevaluated=keep_unevaluated)
    # the terms of an unevaluated sum in the value may be undefined at a point where a factor hides
    # them: z**n*(1 + Sum(1/(z**j*factorial(j)), (j, 1, n)))*factorial(n), the sum of
    # binomial(n, k)*factorial(k)*z**k, was 0 at z = 0, where the sum is 1 (creative telescoping
    # divides by the homogeneous solution z**n*factorial(n))
    known = equality_points(found, parameters)
    cases: list[tuple[Expr, Boolean]] = []
    for point in points_of_inner_sums(found, parameters, _POLE_SECONDS):
        if point in known or not defined_at(point):
            continue
        at_point: SumPoint = point
        special = attempt(lambda: checked(at_point, None), settings.timeout, native=True)
        if special is None and bounds is not None and len(indices) == 1 and keep_unevaluated:
            # (no answer in time: the sum at the point stays)
            special = Sum(as_expr(f._xreplace_evaluated(_rule(point))), (index, bounds[0], bounds[1]))
        if special is not None and not special.has(nan, zoo):
            cases.extend((e, condition) for e, condition, _ in _flattened(special, point))
    if not cases:
        return found
    generic = [(pair.expr, pair.cond) for pair in found.args] if isinstance(found, Piecewise) else [(found, true)]
    return piecewise(*cases, *generic)


def _with_special_values(value: Expr, f: Expr, indices: Sequence[Symbol], limits: Sequence[Expr],
                         compute: SumCompute, keep_unevaluated: bool = True,
                         defined: Optional[Callable[[SumPoint], bool]] = None) -> Expr:
    """:func:`~sympy_extras.concrete.karr_sympy.with_sum_special_values`
    for core expressions. A summand without parameters (symbols other
    than the ``indices`` and those of the ``limits``) has no such values;
    the others get their cases natively (:func:`_sum_special_values_native`).
    ``defined`` refutes the points where the sum is not defined (outside
    the region of convergence of a series)."""
    excluded: set[Symbol] = set(indices)
    for limit in limits:
        excluded |= limit.free_symbols
    if not f.free_symbols - excluded:
        return value
    return _sum_special_values_native(value, f, indices, limits, compute, keep_unevaluated, defined)


def _repaired_at_poles(closed: Expr, antidifference: Expr, f: Expr, index: Symbol,
                       a: Expr, b: Expr) -> Expr:
    """The closed form, with the values where it is false restored.

    The antidifference may carry a denominator in a *parameter* of the
    summand; at its nonnegative integer roots the antidifference is
    undefined and the closed form need not hold -- ``sum (-1)**k k**2
    binomial(n, k)`` is 0 for every ``n`` except 1 and 2, where the
    unconditional 0 was returned (sympy-extras#35). Those points are
    evaluated directly and written as a ``Piecewise``.
    """
    parameters = _sorted_symbols(antidifference.free_symbols - {index})
    if len(parameters) != 1 or not isinstance(b, Symbol) or b != parameters[0]:
        return closed
    parameter = parameters[0]
    denominator = together(antidifference).as_numer_denom()[1]
    try:
        poles = roots(Poly(denominator, parameter))
    except (BasePolynomialError, ValueError, TypeError):
        return closed
    if not isinstance(poles, dict):
        return closed
    branches: list[tuple[Expr, Boolean]] = []
    for pole in sorted(poles, key=lambda r: str(r)):
        if not (isinstance(pole, Integer) and pole.p >= 0):
            continue
        direct = Sum(f.subs(parameter, pole), (index, a, pole)).doit()
        if isinstance(direct, Sum):
            continue
        if cancel(direct - closed.subs(parameter, pole)) != ZERO:
            branches.append((direct, Eq(parameter, pole)))
    if not branches:
        return closed
    return piecewise(*branches, (closed, true))


def summation(f: ExprLike, *symbols: tuple[Symbol, ExprLike, ExprLike],
              extensions: Sequence[Expr] = (), auto: bool = True, special_values: bool = True) -> Expr:
    r"""Summation with :func:`~sympy_extras.concrete.summations.summation`
    (SymPy's ``summation``, ported) and Karr's algorithm.

    The sum is first evaluated by the ported ``summation``; if it is not,
    and it is a sum over a single index of a summand in the scope of
    :func:`karr_sum`, Karr's algorithm is tried, and when that fails for a
    summand depending on a limit, creative telescoping
    (:func:`~sympy_extras.concrete.creative.definite_sum`). With
    ``special_values`` (the default) the isolated values of the
    parameters of the summand at which the result is undefined get
    cases of their own
    (:func:`~sympy_extras.concrete.karr_sympy.with_sum_special_values`).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import harmonic
    >>> from sympy_extras.concrete.karr import summation
    >>> k, n = symbols('k n')
    >>> summation(k**2, (k, 1, n))
    n**3/3 + n**2/2 + n/6
    >>> summation(harmonic(k), (k, 1, n))
    Piecewise((0, Eq(n, -1)), (n*harmonic(n) - n + harmonic(n), True))

    (The empty sum at ``n = -1``, Karr's convention, is a case of its own:
    ``harmonic(-1)`` is undefined.)

    >>> summation(harmonic(k)/k, (k, 1, n))
    (harmonic(n)**2 + harmonic(n, 2))/2
    >>> summation(harmonic(k)/(n + 1 - k), (k, 1, n))
    harmonic(n + 1)**2 - harmonic(n + 1, 2)
    """
    f_ = to_expr(f)
    limits: list[tuple[Symbol, Expr, Expr]] = [(_symbol(s[0]), to_expr(s[1]), to_expr(s[2])) for s in symbols]
    result = _native_summation(f_, *limits, special_values=special_values)
    # (the native summation has its cases at the joint points of a parameter and the limit already)
    native = not result.has(Sum)
    if not native:
        result = _karr_on_sums(result, extensions, auto)
        if special_values and len(limits) == 1:
            # (n*z*(z + 1)**(n - 1), the sum of k*binomial(n, k)*z**k from 1 to n, was nan at n = 0, z = -1)
            result = with_cases_at_zero_powers(result, f_, limits[0][0], to_expr(limits[0][1]), to_expr(limits[0][2]))
    if not special_values:
        return result
    indices = [s[0] for s in limits]
    bounds = [e for s in limits for e in s[1:]]

    def at_point(point: SumPoint) -> Optional[Expr]:
        at_limits = [(s[0], s[1].xreplace(point), s[2].xreplace(point)) for s in limits]
        return summation(f_.xreplace(point), *at_limits, extensions=extensions, auto=auto, special_values=True)

    found = _with_special_values(result, f_, indices, bounds, at_point)
    if native or len(limits) != 1:
        return found
    # (after the cases of the values of the parameters alone, which come first)
    return with_cases_at_joint_points(found, f_, limits[0][0], limits[0][1], limits[0][2])


def _karr_on_sums(expr: Expr, extensions: Sequence[Expr], auto: bool) -> Expr:
    def evaluate(s: Basic) -> Basic:
        if not isinstance(s, Sum) or len(s.limits) != 1:
            return s
        k, a, b = s.limits[0]
        try:
            value = karr_sum(s.function, (k, a, b), extensions, auto, special_values=False)
        except ValueError:
            value = None
        if value is None and s.function.free_symbols & (a.free_symbols | b.free_symbols) - {k}:
            # the summand depends on a limit: creative telescoping, within
            # the time limit of the settings (imported here: creative is
            # built on this module)
            from .creative import definite_sum
            function = s.function
            value = attempt(lambda: definite_sum(function, (k, a, b), extensions=extensions, special_values=False),
                            settings.timeout, native=True)
        if value is None or value.has(nan, zoo):
            # (zoo: 1/((k - 1)*(k + 1)) from 0 has a term 1/0 whatever the limit n >= 1)
            return s
        # (the sum in the case of a pole in the range stays: its closed form is no value of it; the closed form of a
        # sum up to n >= 0 was given for every n)
        # (beside a closed form on the range the sum may stay for the limits below it)
        conditioned = with_range_condition(value, s.function, k, a, b, undefined=isinstance(expr, Piecewise))
        return with_pole_cases(conditioned, s.function, k, a, b)

    def evaluated(e: Expr) -> Expr:
        return as_expr(e.replace(lambda node: isinstance(node, Sum), evaluate))
    if isinstance(expr, Piecewise):
        return _side_by_side([(evaluated(pair.expr), pair.cond) for pair in expr.args])
    return evaluated(expr)


def _side_by_side(branches: Sequence[tuple[Expr, Boolean]]) -> Expr:
    """The ``Piecewise`` of the branches, the cases of a branch which is
    one itself beside the others, without those under a condition which
    one of the cases before covers."""
    found: list[tuple[Expr, Boolean]] = []
    for value, condition in branches:
        inner = [(value, condition)]
        if isinstance(value, Piecewise) and value.args[-1].cond is true:
            inner = [(pair.expr, and_(condition, pair.cond)) for pair in value.args]
        for e, c in inner:
            if any(_covers(before, c) for _, before in found):
                continue
            if isinstance(c, GreaterThan):
                # (the same value on the range of the sum: (z + 1)**n for re(n) >= 0, and not also for Abs(z) <= 1, ...)
                found = [(value_before, before) for value_before, before in found if value_before != e]
            found.append((e, c))
    return piecewise(*found)


def _covers(weaker: Boolean, stronger: Boolean) -> bool:
    """Whether each conjunct of ``weaker`` is one of ``stronger`` or a
    smaller lower bound of the same expression (``re(n) > -1`` for
    ``re(n) >= 0``)."""
    given = stronger.args if isinstance(stronger, And) else (stronger,)

    def follows(c: Basic) -> bool:
        if c in given:
            return True
        return isinstance(c, (StrictGreaterThan, GreaterThan)) and isinstance(c.rhs, Rational) and any(
            isinstance(g, (StrictGreaterThan, GreaterThan)) and g.lhs == c.lhs and isinstance(g.rhs, Rational)
            and g.rhs > c.rhs for g in given)
    return all(follows(c) for c in (weaker.args if isinstance(weaker, And) else (weaker,)))


# ----------------------------------------------------------------------
# the method of Sum.doit (sympy_extras.concrete._sum_methods)


def _is_sequence_atom(atom: Expr, k: Symbol) -> bool:
    """Whether ``atom`` is a harmonic number of an argument in ``k``, a
    sum or a product with ``k`` in its limits, or a power or harmonic
    number of a non-integer order (:func:`_order_atom`)."""
    if isinstance(atom, Harmonic):
        return atom.args[0].has(k)
    if isinstance(atom, (Sum, Product)):
        return any(e.has(k) for limit in atom.limits for e in limit[1:])
    return _order_atom(atom, k) is not None


def _order_atom(e: Expr, k: Symbol) -> Optional[tuple[int, Expr, bool]]:
    """``(c, s, True)`` for ``harmonic(k + c, s)`` and ``(c, s, False)``
    for ``(k + c)**s``, ``c`` an integer and ``s`` free of ``k`` and no
    integer (a symbol, a fraction), else ``None``.

    A power of a number exponent must be a negative fraction: the sum of
    ``sqrt(k)`` from 1 to ``n`` is ``harmonic(n, -1/2)`` for ``n >= -2``
    only, the terms of the reversed ranges below (Karr's convention) being
    defined, ``-I - sqrt(2)*I`` at ``n = -3``, and ``harmonic(-3, -1/2)``
    not (with a negative exponent the term at ``k + c = 0`` is undefined,
    and so are the sums over the ranges which reach it)."""
    if isinstance(e, Harmonic) and len(e.args) == 2:
        c, s = _linear_shift(e.args[0], k), e.args[1]
        if c is not None and not s.has(k) and not isinstance(s, Integer):
            return c, s, True
    if isinstance(e, Pow):
        c, s = _linear_shift(e.base, k), e.exp
        if c is not None and not s.has(k) and not isinstance(s, Integer) and (
                bool(s.free_symbols) or isinstance(s, Rational) and s.p < 0):
            return c, s, False
    return None


def _order_terms(f: Expr, k: Symbol) -> Optional[tuple[dict[Expr, Expr], Expr]]:
    """The terms of ``f`` with a power or a harmonic number of a
    non-integer order (:func:`_order_atom`), as a polynomial weight in
    ``k`` for each such atom, and the other terms; ``None`` when a term
    has two of them or a weight which is no polynomial."""
    weights: dict[Expr, Expr] = {}
    rest: Expr = ZERO
    for term in Add.make_args(f.expand()):
        factors = Mul.make_args(term)
        special = [x for x in factors if _order_atom(x, k) is not None]
        if not special:
            rest = rest + term
            continue
        if len(special) != 1:
            return None
        atom = special[0]
        weight = mul(*[x for x in factors if x is not atom])
        if weight.is_polynomial(k) is not True:
            return None
        weights[atom] = weights.get(atom, ZERO) + weight
    return weights, rest


def _order_sum(weights: dict[Expr, Expr], k: Symbol, a: Expr, b: Expr) -> Optional[Expr]:
    r"""The sum from ``a`` (an integer) to ``b`` of the polynomials times
    powers or harmonic numbers of a non-integer order $s$ of
    :func:`_order_terms`, in harmonic numbers of the orders $s - m$:
    $\sum_k P(k) (k + c)^s$ with $P$ in powers of $k + c$ from
    $H^{(-s-m)}_{b+c} - H^{(-s-m)}_{a-1+c}$, and $\sum_k P(k) H^{(s)}_{k+c}$
    by parts, $Q(k) H^{(s)}_{k-1+c} - \sum_m q_m H^{(s-m)}_{k-1+c}$ being
    an antidifference for $Q(k + 1) - Q(k) = P(k)$ and
    $Q(k + 1) = \sum_m q_m (k + 1 + c)^m$. ``None`` for a lower limit
    which is no integer or below the first term at which the powers are
    defined."""
    if not isinstance(a, Integer):
        return None
    u = Dummy('u')
    #: the coefficient of each harmonic number of the value, and the rest
    parts: dict[Expr, Expr] = {}
    constant: Expr = ZERO

    def put(coefficient: Expr, h: Expr) -> None:
        if isinstance(h, Harmonic):
            parts[h] = parts.get(h, ZERO) + coefficient
        else:
            nonlocal constant
            constant = constant + coefficient*h

    for atom, weight in weights.items():
        found = _order_atom(atom, k)
        if found is None:
            return None
        c, s, is_harmonic = found
        start = a.p
        if start + c < 1:
            if not (is_harmonic and start + c == 0):
                return None
            # (the term at a is weight*harmonic(0, s) = 0)
            start += 1
        first = Integer(start)
        if is_harmonic:
            Q = karr_term(weight, k, auto=False, special_values=False)
            if Q is None or Q.is_polynomial(k) is not True:
                return None
            Q = Q.expand()
            coefficients = Poly(as_expr(Q._xreplace_evaluated({k: u - c})).expand(), u).all_coeffs()
            degree = len(coefficients) - 1

            for point, sign in ((b + 1, ONE), (first, -ONE)):
                put(sign*as_expr(Q._xreplace_evaluated({k: point})), harmonic(point - 1 + c, s))
                for m, q in enumerate(coefficients):
                    put(-sign*q, harmonic(point - 1 + c, s - (degree - m)))
        else:
            coefficients = Poly(as_expr(weight._xreplace_evaluated({k: u - c})).expand(), u).all_coeffs()
            degree = len(coefficients) - 1
            for m, p in enumerate(coefficients):
                order = -s - (degree - m)
                put(p, harmonic(b + c, order))
                put(-p, harmonic(first - 1 + c, order))
    terms = [factor(coefficient.expand())*h for h, coefficient in parts.items()]
    return add(*terms) + constant


def _value(f: Expr, i: Symbol, a: Expr, b: Expr) -> Optional[Expr]:
    """The sum of :func:`difference_field_sum`, unchecked."""
    split = _order_terms(f, i)
    if split is None:
        return None
    weights, rest = split
    total: Expr = ZERO
    if weights:
        found = _order_sum(weights, i, a, b)
        if found is None:
            return None
        total = found
    if rest == ZERO:
        return total
    value = _karr_closed(rest, i, a, b, True)
    if value is None and _symbols_of(rest) & (_symbols_of(a) | _symbols_of(b)):
        # the summand depends on a limit: creative telescoping, before the
        # new sums of the reduction, whose sums may have a closed form
        # together only (imported here: creative is built on this module)
        from .creative import definite_sum
        value = definite_sum(rest, (i, a, b), special_values=False)
    if value is None:
        try:
            value = karr_sum(rest, (i, a, b), special_values=False, new_sums=True)
        except (ValueError, TypeError, ZeroDivisionError, BasePolynomialError):
            value = None
    return None if value is None else total + value


#: the values of the limits at which a value of :func:`difference_field_sum` is compared with the sum term by term
_CONFIRMATIONS = 7
#: the fewest of them at which the two must be found equal
_CONFIRMED = 4


def _limit_points(symbols: Sequence[Symbol], a: Expr, b: Expr) -> list[tuple[SumPoint, int, int]]:
    """The values of the symbols of the limits (one or two), the first
    ones first, at which the limits are integers with ``b >= a - 1``, with
    the limits there."""
    points: list[tuple[SumPoint, int, int]] = []
    if len(symbols) == 1:
        values: list[SumPoint] = [{symbols[0]: Integer(v)} for v in range(-3, 40)]
    elif len(symbols) == 2:
        values = [{symbols[0]: Integer(u), symbols[1]: Integer(u + d)} for u in range(0, 8) for d in range(-1, 4)]
    else:
        return points
    for point in values:
        lower = as_expr(a._xreplace_evaluated(_rule(point)))
        upper = as_expr(b._xreplace_evaluated(_rule(point)))
        if isinstance(lower, Integer) and isinstance(upper, Integer) and upper.p >= lower.p - 1:
            points.append((point, lower.p, upper.p))
    return points


def _equal(value: Expr, direct: Expr) -> Optional[bool]:
    """Whether two numbers are equal: exactly, else numerically
    (:func:`~sympy_extras._numeric.reliable_value`); ``None`` when it
    cannot be told."""
    from sympy_extras._numeric import reliable_value
    if cancel(value - direct) == ZERO:
        return True
    if isinstance(value, Rational) and isinstance(direct, Rational):
        return False
    difference = reliable_value(value - direct, 15)
    size = reliable_value(direct, 15)
    if difference is None or size is None:
        return None
    return abs(complex(difference)) <= _TOLERANCE*(1 + abs(complex(size)))


def _confirmed(value: Expr, f: Expr, i: Symbol, a: Expr, b: Expr) -> Optional[Expr]:
    """``value`` if it is the sum of ``f`` from ``a`` to ``b`` at the first
    :data:`_CONFIRMATIONS` integers of the limits
    (:func:`_limit_points`), the parameters at sample values: equal at
    :data:`_CONFIRMED` of them at least and different at none (a point
    where the value or a term is undefined is left out and the next one
    taken: the cases of the isolated values are added afterwards),
    else ``None``. Different at the empty range alone, a value of
    creative telescoping, which holds for nonempty ranges, gets the case
    ``0`` there: the sum of ``(-1)**k*binomial(n, k)*harmonic(k)`` from
    ``0`` to ``n`` is ``-1/n`` for ``n >= 1``, which is ``1`` at ``n = -1``."""
    from sympy_extras.core.relational import eq
    limit_symbols = _by_name((_symbols_of(a) | _symbols_of(b)) - {i})
    parameters = _by_name((_symbols_of(f) | _symbols_of(value)) - {i} - set(limit_symbols))
    samples: SumPoint = {s: _SAMPLES[m % len(_SAMPLES)] + m//len(_SAMPLES) for m, s in enumerate(parameters)}
    confirmed = compared = 0
    empty: list[tuple[Expr, Boolean]] = []
    for point, lower, upper in _limit_points(limit_symbols, a, b):
        if compared == _CONFIRMATIONS:
            break
        rule = _rule({**point, **samples})
        term = as_expr(f._xreplace_evaluated(rule))
        direct: Optional[Expr] = ZERO
        for m in range(lower, upper + 1):
            t = as_expr(term._xreplace_evaluated({i: Integer(m)})).doit()
            if t.has(nan, zoo, Infinity, NegativeInfinity) or direct is None:
                direct = None
                break
            direct = direct + t
        if direct is None:
            continue
        at = as_expr(value._xreplace_evaluated(rule)).doit()
        if at.has(nan, zoo, Infinity, NegativeInfinity):
            continue
        equal = _equal(at, direct)
        compared += 1
        if equal is False:
            if upper != lower - 1 or len(point) != 1:
                return None
            [(symbol, v)] = point.items()
            empty.append((ZERO, eq(symbol, v)))
        elif equal:
            confirmed += 1
    if confirmed < _CONFIRMED:
        return None
    if not empty:
        return value
    branches = [(pair.expr, pair.cond) for pair in value.args] if isinstance(value, Piecewise) else [(value, true)]
    return piecewise(*empty, *branches)


#: the values of a limit at which :func:`_cases_of_one_end` looks for an undefined value
_ENDS = range(-3, 4)
#: the most terms by which :func:`_cases_of_one_end` moves a limit to a point where the value is defined
_MOVES = 6


def _karr_terms(f: Expr, i: Symbol, lower: int, upper: int) -> Optional[Expr]:
    """The sum of ``f`` from ``lower`` to ``upper`` term by term, under
    Karr's convention below ``lower - 1``; ``None`` if a term is
    undefined."""
    if upper >= lower - 1:
        return _finite_terms(f, i, Integer(lower), upper - lower + 1)
    found = _finite_terms(f, i, Integer(upper + 1), lower - upper - 1)
    return None if found is None else -found


def _cases_of_one_end(value: Expr, f: Expr, i: Symbol, a: Expr, b: Expr) -> Expr:
    """``value``, the sum of ``f`` from ``a`` to ``b``, two limits with a
    symbol each, with a case for each value of the symbol of one limit
    (from -3 to 3) at which ``value`` is undefined whatever the other
    limit, from the additivity of the sums under Karr's convention: the
    sum up to ``e`` is the value up to ``e + d`` minus the terms from ``e
    + 1`` to ``e + d`` (the sum from ``e`` the value from ``e + d`` plus
    the terms from ``e`` to ``e + d - 1``), the first ``d`` at which those
    are defined. The sum of ``harmonic(k)`` from ``m`` to ``n`` is
    ``-m*harmonic(m) + m + (n + 1)*harmonic(n) - n``, undefined at ``n =
    -1``, where it is ``-m*harmonic(m) + m``. The values of the other
    limit (from -3 to 3) at which such a case is undefined get the sum
    term by term, and the empty ranges, ``b = a - 1``, the case ``0`` when
    ``value`` is undefined at one of them (at ``m = n + 1 = -1``, for
    instance). (With one limit with symbols
    :func:`~sympy_extras.concrete.summations.eval_sum` adds those cases.)"""
    from sympy_extras.core.relational import eq
    lower_symbols, upper_symbols = _symbols_of(a) - {i}, _symbols_of(b) - {i}
    if len(lower_symbols) != 1 or len(upper_symbols) != 1 or lower_symbols == upper_symbols:
        return value
    [s], [t] = lower_symbols, upper_symbols
    lower_shift, upper_shift = _linear_shift(a, s), _linear_shift(b, t)
    if lower_shift is None or upper_shift is None:
        return value

    def at(e: Expr, rule: dict[Basic, Basic]) -> Expr:
        return as_expr(e._xreplace_evaluated(rule))

    points: list[tuple[Expr, Boolean]] = []
    empty: list[tuple[Expr, Boolean]] = []
    ends: list[tuple[Expr, Boolean]] = []
    if any(at(value, {s: Integer(e - lower_shift), t: Integer(e - 1 - upper_shift)}).has(nan, zoo) for e in _ENDS):
        empty.append((ZERO, eq(t, a - 1 - upper_shift)))
    for symbol, shift, other, other_shift, upper in ((t, upper_shift, s, lower_shift, True),
                                                     (s, lower_shift, t, upper_shift, False)):
        for e in _ENDS:
            point = Integer(e - shift)
            if not at(value, {symbol: point}).has(nan, zoo):
                continue
            for d in range(1, _MOVES + 1):
                moved = at(value, {symbol: Integer(e - shift + d)})
                # (the terms from e + 1 to e + d above an upper end, from e to e + d - 1 from a lower one)
                terms = _finite_terms(f, i, Integer(e + 1 if upper else e), d)
                if terms is None or moved.has(nan, zoo):
                    continue
                case = moved - terms if upper else moved + terms
                ends.append((case, eq(symbol, point)))
                for e2 in _ENDS:
                    other_point = Integer(e2 - other_shift)
                    if at(case, {other: other_point}).has(nan, zoo):
                        direct = _karr_terms(f, i, e2, e) if upper else _karr_terms(f, i, e, e2)
                        if direct is not None:
                            points.append((direct, and_(eq(symbol, point), eq(other, other_point))))
                break
    cases = points + empty + ends
    if not cases:
        return value
    branches = [(pair.expr, pair.cond) for pair in value.args] if isinstance(value, Piecewise) else [(value, true)]
    return piecewise(*cases, *branches)


def difference_field_sum(f: ExprLike, i: Symbol, a: ExprLike, b: ExprLike) -> Optional[Expr]:
    r"""The sum of ``f`` from ``a`` to ``b`` for a summand with harmonic
    numbers, sums or products with the index in their limits, or powers
    and harmonic numbers of a non-integer order: the method of
    :class:`~sympy_extras.concrete.expr_with_limits.Sum` (``doit``)
    registered in :mod:`sympy_extras.concrete._sum_methods`. ``None``
    for any other summand (at once), for an infinite limit and when no
    value is found.

    - Powers $(k + c)^s$ and harmonic numbers $H^{(s)}_{k+c}$ of an order
      $s$ which is no integer (a symbol, a fraction; a negative one for a
      power, see :func:`_order_atom`), times polynomials, sum to harmonic
      numbers of the orders $s - m$ (:func:`_order_sum`), from an integer
      lower limit at which they are defined;
    - the other terms by Karr's algorithm (:func:`karr_sum`); when the
      summand depends on a limit and Karr's algorithm finds no closed
      form, by creative telescoping
      (:func:`~sympy_extras.concrete.creative.definite_sum`), whose answer
      may carry new sums; else with ``new_sums``: a sum without a closed
      form in the $\Pi\Sigma$-field may come with sums of a smaller
      nesting depth, ``Sum(h(j), (j, a, b))`` over a new index.

    The value is checked against the sum term by term at
    :data:`_CONFIRMATIONS` values of the limits (the other parameters at
    sample values); a value refuted at one of them is not returned. The
    cases of the isolated values of the parameters are added by
    :func:`~sympy_extras.concrete.summations.eval_sum`, those of the
    values of one of two limits with symbols here
    (:func:`_cases_of_one_end`). Limits without
    symbols are summed with a symbolic upper limit, then substituted.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import harmonic, binomial
    >>> from sympy_extras.concrete.karr import difference_field_sum
    >>> k, n, r = symbols('k n r')
    >>> difference_field_sum(harmonic(k)/k, k, 1, n)
    (harmonic(n)**2 + harmonic(n, 2))/2
    >>> difference_field_sum(harmonic(k, r), k, 1, n)
    (n + 1)*harmonic(n, r) - harmonic(n, r - 1)
    >>> difference_field_sum(2**k*harmonic(k), k, 1, n)
    2*2**n*harmonic(n) - Sum(2**j/j, (j, 1, n))
    >>> difference_field_sum(binomial(n, k)*harmonic(k), k, 0, n)
    2**n*(harmonic(n) - Sum(1/(2**j*j), (j, 1, n)))
    >>> difference_field_sum(harmonic(k)/k**2, k, 1, n) is None
    True
    """
    f, a, b = to_expr(f), to_expr(a), to_expr(b)
    if not any(_is_sequence_atom(atom, i) for atom in _atoms(f, i)):
        return None
    if any(e.has(Infinity, NegativeInfinity, ComplexInfinity, NaN) for e in (a, b)):
        return None
    upper = b
    numeric = not (_symbols_of(a) | _symbols_of(b))
    if numeric:
        # (the limits are integers far apart: eval_sum sums few terms directly)
        upper = Dummy('n', integer=True)
    limit = upper
    found = attempt(lambda: _value(f, i, a, limit), settings.timeout, native=True)
    if found is None or found.has(nan, zoo):
        return None
    value = _confirmed(found, f, i, a, upper)
    if value is None:
        return None
    if numeric:
        return as_expr(value._xreplace_evaluated({upper: b})).doit()
    return _cases_of_one_end(value, f, i, a, b)
