"""Algebraic expressions.

:class:`Expr` is the base class of everything which can be added and
multiplied. Its operators call the evaluating functions of the package
(``x + x`` is ``add(x, x)``, which is ``2*x``), so that expressions written
with operators behave as in SymPy, while the classes ``Add``, ``Mul`` and
``Pow`` build unevaluated nodes. The methods are SymPy's
(``as_coeff_Mul``, ``as_base_exp``, ``as_independent``, ``diff``,
``expand``, ``evalf``, the ``is_*`` assumptions, ...) with the same
meanings [1]_. The structural ones are written here; the ones which are
algorithms of other packages of SymPy (``series``, ``limit``,
``simplify``, ``factor``, ``integrate``, ``as_poly``, ...) convert the
expression to SymPy, call SymPy, and convert the result back.

References
==========

.. [1] SymPy Development Team, *SymPy documentation: Expr*,
       https://docs.sympy.org/latest/modules/core.html#module-sympy.core.expr

The methods marked so (``coeff``, ``as_coeff_mul``, ``normal``,
``as_coeff_exponent``, ...) are ported from SymPy's ``sympy.core.expr``.
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/core/expr.py, sympy/core/basic.py (the methods
# marked "PORTED FROM SYMPY") (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; the rest of the module is original code.
# ---------------------------------------------------------------------
from __future__ import annotations

from fractions import Fraction
from typing import AbstractSet, Callable, Final, Iterator, Literal, Optional, Protocol, Sequence, Union, overload

import mpmath

from sympy_extras._typing import Truth

from ._precision import working_precision
from .basic import Atom, Basic, RefineArg, ReplacementRule, SubsArg, SubsMapping
from .cache import cacheit
from .kind import Kind, NumberKind, UndefinedKind
from .parameters import evaluating
from .sorting import ArgsKey, ClassKey, SortKey

__all__ = ['Expr', 'AtomicExpr', 'ExprLike', 'as_expr', 'to_expr', 'terms_of',
    'factors_of', 'IntegrationSpec', 'TermInfo', 'PolyLike']

#: what the operators and the evaluating functions accept besides ``Expr``
ExprLike = Union['Expr', int, float, Fraction]
#: an argument of :meth:`Expr.integrate`: a symbol or ``(symbol, a, b)``
IntegrationSpec = Union['Symbol', tuple['Symbol', ExprLike, ExprLike]]
#: an entry of :meth:`Expr.as_terms`: the complex coefficient, the
#: exponents of the generators, the noncommutative factors
TermInfo = tuple[tuple[float, float], tuple[int, ...], tuple['Expr', ...]]


class PolyLike(Protocol):
    """What :meth:`Expr.as_poly` returns: a polynomial (satisfied by
    :class:`~sympy_extras.polys.polytools.Poly`, which imports this
    module)."""

    def as_expr(self) -> Expr: ...

    def LC(self) -> Expr: ...

    def all_coeffs(self) -> list[Expr]: ...

    def degree(self, gen: Union[int, ExprLike] = 0) -> int: ...


def as_expr(b: Basic) -> Expr:
    """``b``, which must be an :class:`Expr` (narrowing at the boundary)."""
    if not isinstance(b, Expr):
        raise TypeError("an expression is expected, got %s" % (b,))
    return b


def to_expr(a: ExprLike) -> Expr:
    """``a`` as an expression: Python numbers are converted."""
    if isinstance(a, Expr):
        return a
    from .sympify import sympify
    return as_expr(sympify(a))


def terms_of(e: Expr) -> tuple[Expr, ...]:
    """The terms of a sum, ``(e,)`` for anything else."""
    from .add import Add
    return e.args if isinstance(e, Add) else (e,)


def factors_of(e: Expr) -> tuple[Expr, ...]:
    """The factors of a product, ``(e,)`` for anything else."""
    from .mul import Mul
    return e.args if isinstance(e, Mul) else (e,)


# PORTED FROM SYMPY: sympy/core/expr.py:Expr.args_cnc (cset=True, split_1=True)
def _args_cnc(e: Expr) -> tuple[set[Expr], list[Expr]]:
    """The commutative factors of ``e`` as a set (a negative number other
    than ``-1`` split into ``-1`` and its absolute value) and the
    noncommutative ones in order (from the first noncommutative factor on)."""
    from .numbers import Integer
    factors = list(factors_of(e))
    c: list[Expr] = factors
    nc: list[Expr] = []
    for i, f in enumerate(factors):
        if f.is_commutative is not True:
            c, nc = factors[:i], factors[i:]
            break
    if c and c[0].is_Number and c[0].is_extended_negative is True and c[0] != -1:
        c = [Integer(-1), -c[0]] + c[1:]
    return set(c), nc


def _sorted_factors(factors: set[Expr]) -> list[Expr]:
    """The factors of a set in a fixed order (the product is the same)."""
    from .sorting import default_sort_key
    return sorted(factors, key=default_sort_key)


# PORTED FROM SYMPY: sympy/core/expr.py:Expr.coeff (incommon)
def _incommon(l1: list[Expr], l2: list[Expr]) -> list[Expr]:
    """The common beginning of two lists."""
    if not l1 or not l2:
        return []
    for i in range(min(len(l1), len(l2))):
        if l1[i] != l2[i]:
            return l1[:i]
    return l1[:]


# PORTED FROM SYMPY: sympy/core/expr.py:Expr.coeff (find)
def _find(lst: list[Expr], sub: list[Expr], right: bool) -> Optional[int]:
    """Where ``sub`` appears in ``lst``, ``None`` when it does not: its
    first occurrence from the left for ``right``, else its last (SymPy's
    ``find(l, sub, first=right)``)."""
    first = right
    if not sub or not lst or len(sub) > len(lst):
        return None
    n = len(sub)
    seq, pat = (lst, sub) if first else (lst[::-1], sub[::-1])
    for i in range(len(seq) - n + 1):
        if all(seq[i + j] == pat[j] for j in range(n)):
            return i if first else len(lst) - (i + n)
    return None


def _is_number_like(other: object) -> bool:
    return isinstance(other, (Expr, int, float, Fraction)) and not isinstance(other, bool)


_ONE: Optional['Number'] = None


def _one() -> 'Number':
    """The number ``1`` (made once; ``numbers`` imports this module)."""
    global _ONE
    if _ONE is None:
        from .numbers import Integer
        _ONE = Integer(1)
    return _ONE


#: the classes whose node commutes when all its arguments commute, as
#: their facts say (``Add``, ``Mul``, ``Pow``, ``Exp``): ``is_commutative``
#: is answered without computing the other facts
COMMUTING_WITH_ARGS: set[type] = set()


class Expr(Basic):
    """An algebraic expression.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, Add
    >>> x = Symbol('x')
    >>> x + x
    2*x
    >>> Add(x, x)
    x + x
    """

    __slots__ = ('_facts_cache',)

    is_scalar = True
    #: the operators of an expression defer to an operand of higher
    #: priority (the mechanism of ``sympy.core.decorators``)
    _op_priority: float = 10.0

    def _after_init(self) -> None:
        self._facts_cache: Optional[dict[str, bool]] = None

    @property
    def kind(self) -> Kind:
        if not self.args:
            return NumberKind if self.is_commutative is True else UndefinedKind
        if all(a.kind == NumberKind for a in self.args):
            return NumberKind
        return UndefinedKind

    # ------------------------------------------------------------------
    # typed versions of the tree methods

    def doit(self) -> Expr:
        return as_expr(super().doit())

    def xreplace(self, rule: Union[ReplacementRule, SubsMapping]) -> Expr:
        from .basic import _as_rule
        return as_expr(self._xreplace(_as_rule(rule)))

    def subs(self, *args: SubsArg) -> Expr:
        return as_expr(super().subs(*args))

    def copy(self) -> Expr:
        return as_expr(super().copy())

    def as_dummy(self) -> Expr:
        return as_expr(super().as_dummy())

    # ------------------------------------------------------------------
    # arithmetic: the operators evaluate

    def _priority_operand(self, other: ExprLike) -> Optional[Expr]:
        """``other`` when its operators take precedence over those of ``self``."""
        if isinstance(other, Expr) and other._op_priority > self._op_priority:
            return other
        return None

    def __add__(self, other: ExprLike) -> Expr:
        from .add import add
        if not _is_number_like(other):
            return NotImplemented
        deferred = self._priority_operand(other)
        if deferred is not None:
            return deferred.__radd__(self)
        return add(self, other)

    def __radd__(self, other: ExprLike) -> Expr:
        from .add import add
        if not _is_number_like(other):
            return NotImplemented
        return add(other, self)

    def __sub__(self, other: ExprLike) -> Expr:
        from .add import sub
        if not _is_number_like(other):
            return NotImplemented
        deferred = self._priority_operand(other)
        if deferred is not None:
            return deferred.__rsub__(self)
        return sub(self, other)

    def __rsub__(self, other: ExprLike) -> Expr:
        from .add import sub
        if not _is_number_like(other):
            return NotImplemented
        return sub(other, self)

    def __mul__(self, other: ExprLike) -> Expr:
        from .mul import mul
        if not _is_number_like(other):
            return NotImplemented
        deferred = self._priority_operand(other)
        if deferred is not None:
            return deferred.__rmul__(self)
        return mul(self, other)

    def __rmul__(self, other: ExprLike) -> Expr:
        from .mul import mul
        if not _is_number_like(other):
            return NotImplemented
        return mul(other, self)

    def __truediv__(self, other: ExprLike) -> Expr:
        from .mul import div
        if not _is_number_like(other):
            return NotImplemented
        deferred = self._priority_operand(other)
        if deferred is not None:
            return deferred.__rtruediv__(self)
        return div(self, other)

    def __rtruediv__(self, other: ExprLike) -> Expr:
        from .mul import div
        if not _is_number_like(other):
            return NotImplemented
        return div(other, self)

    def __pow__(self, other: ExprLike) -> Expr:
        from .power import pow
        if not _is_number_like(other):
            return NotImplemented
        deferred = self._priority_operand(other)
        if deferred is not None:
            return deferred.__rpow__(self)
        return pow(self, other)

    def __rpow__(self, other: ExprLike) -> Expr:
        from .power import pow
        if not _is_number_like(other):
            return NotImplemented
        return pow(other, self)

    def __mod__(self, other: ExprLike) -> Expr:
        from .mod import mod
        if not _is_number_like(other):
            return NotImplemented
        return mod(self, other)

    def __rmod__(self, other: ExprLike) -> Expr:
        from .mod import mod
        if not _is_number_like(other):
            return NotImplemented
        return mod(other, self)

    def __floordiv__(self, other: ExprLike) -> Expr:
        if not _is_number_like(other):
            return NotImplemented
        return _floor_div(self, to_expr(other))

    def __rfloordiv__(self, other: ExprLike) -> Expr:
        if not _is_number_like(other):
            return NotImplemented
        return _floor_div(to_expr(other), self)

    def __neg__(self) -> Expr:
        from .mul import neg
        return neg(self)

    def __pos__(self) -> Expr:
        return self

    def __abs__(self) -> Expr:
        from sympy_extras.functions.elementary.complexes import abs_
        return abs_(self)

    def __lt__(self, other: ExprLike) -> Boolean:
        from .relational import lt
        return lt(self, other)

    def __le__(self, other: ExprLike) -> Boolean:
        from .relational import le
        return le(self, other)

    def __gt__(self, other: ExprLike) -> Boolean:
        from .relational import gt
        return gt(self, other)

    def __ge__(self, other: ExprLike) -> Boolean:
        from .relational import ge
        return ge(self, other)

    def __float__(self) -> float:
        from .evalf import to_float
        return to_float(self)

    def __int__(self) -> int:
        # (int(float(self)) rounded to a float first: int(3 - pi/10**20)
        # was 3, int(pi*10**20) had 16 right digits)
        from .evalf import to_int
        return to_int(self)

    def __trunc__(self) -> int:
        return int(self)

    def __floor__(self) -> int:
        from .evalf import to_floor
        return to_floor(self)

    def __ceil__(self) -> int:
        from .evalf import to_floor
        return -to_floor(-self)

    def __complex__(self) -> complex:
        from .evalf import to_complex
        return to_complex(self)

    def __round__(self, n: Optional[int] = None) -> Expr:
        return self.round(n)

    # ------------------------------------------------------------------
    # ordering

    def _compute_sort_key(self) -> SortKey:
        coeff, rest = self.as_coeff_Mul()
        base, exp = rest.as_base_exp() if rest.is_Pow else (rest, None)
        args: ArgsKey
        if isinstance(base, Atom):
            args = base._sort_atom_args()
        else:
            ordered_args = base.as_ordered_terms() if base.is_Add else \
                base.as_ordered_factors() if base.is_Mul else list(base.args)
            args = (len(ordered_args), tuple(a.sort_key() for a in ordered_args))
        exp_key: SortKey = _one().sort_key() if exp is None else exp.sort_key()
        return (base._sort_class_key(), args, exp_key, coeff.sort_value())

    def _sort_name(self) -> str:
        """The name of an atom in its sort key."""
        return str(self)

    def _sort_atom_args(self) -> ArgsKey:
        """The arguments part of the sort key of an atom: ``(1, (name,))``."""
        return (1, (self._sort_name(),))

    def _sort_class_key(self) -> ClassKey:
        """The class part of the sort key (the rank of a function of SymPy)."""
        return self.class_key()

    # ------------------------------------------------------------------
    # decomposition

    def as_coeff_Mul(self, rational: bool = False) -> tuple[Number, Expr]:
        """The numerical coefficient and the rest of a product.

        Examples
        ========

        >>> from sympy_extras.core import symbols
        >>> x, y = symbols('x y')
        >>> (3*x*y).as_coeff_Mul()
        (3, x*y)
        >>> x.as_coeff_Mul()
        (1, x)
        """
        from .numbers import Integer
        return (Integer(1), self)

    def as_coeff_Add(self) -> tuple[Number, Expr]:
        """The numerical term and the rest of a sum.

        Examples
        ========

        >>> from sympy_extras.core import symbols
        >>> x, y = symbols('x y')
        >>> (x + y + 1).as_coeff_Add()
        (1, x + y)
        """
        from .numbers import Integer
        return (Integer(0), self)

    # PORTED FROM SYMPY: sympy/core/expr.py, mul.py, numbers.py:as_coeff_mul
    def as_coeff_mul(self, rational: bool = True) -> tuple[Number, tuple[Expr, ...]]:
        """The numerical coefficient and the tuple of the other factors; with
        ``rational`` (the default, as in SymPy) only a rational coefficient
        (a float is a factor, a negative float gives ``-1``).

        Examples
        ========

        >>> from sympy_extras.core import Symbol, Float
        >>> y = Symbol('y')
        >>> (2*y).as_coeff_mul(), (Float(0.5)*y).as_coeff_mul(), (Float(-0.5)*y).as_coeff_mul()
        ((2, (y,)), (1, (0.500000000000000, y)), (-1, (0.500000000000000, y)))
        >>> (Float(0.5)*y).as_coeff_mul(rational=False), Float(0.5).as_coeff_mul()
        ((0.500000000000000, (y,)), (1, (0.500000000000000,)))
        """
        from .mul import Mul
        from .numbers import Integer, Number as _Number, Rational
        if isinstance(self, _Number):
            if isinstance(self, Rational) or not rational:
                return (self, ())
            if self.is_negative is True:
                return (Integer(-1), (-self,))
            return (Integer(1), (self,))
        if isinstance(self, Mul):
            args = tuple(a for a in self.args if isinstance(a, Expr))
            first = args[0]
            if isinstance(first, _Number):
                if not rational or isinstance(first, Rational):
                    return (first, args[1:])
                if first.is_extended_negative is True:
                    return (Integer(-1), (-first,) + args[1:])
            return (Integer(1), args)
        return (Integer(1), (self,))

    def as_coeff_add(self) -> tuple[Number, tuple[Expr, ...]]:
        """The numerical term and the tuple of the other terms."""
        c, rest = self.as_coeff_Add()
        if rest.is_Number and rest == 0:
            return (c, ())
        return (c, terms_of(rest))

    def as_base_exp(self) -> tuple[Expr, Expr]:
        """The base and the exponent, ``(self, 1)`` for a non-power.

        Examples
        ========

        >>> from sympy_extras.core import Symbol, Rational
        >>> x = Symbol('x')
        >>> (x**2).as_base_exp()
        (x, 2)
        >>> Rational(1, 2).as_base_exp()
        (1/2, 1)
        """
        return (self, _one())

    def as_two_terms(self) -> tuple[Expr, Expr]:
        """The first argument and the rest, for a sum or a product."""
        return (self, self)

    def as_numer_denom(self) -> tuple[Expr, Expr]:
        """A numerator and a denominator whose quotient is ``self``.

        Examples
        ========

        >>> from sympy_extras.core import symbols
        >>> x, y = symbols('x y')
        >>> (x/y).as_numer_denom()
        (x, y)
        >>> (x + 1/y).as_numer_denom()
        (x*y + 1, y)
        """
        from .numbers import Integer
        return (self, Integer(1))

    def normal(self) -> Expr:
        """The expression as one fraction (``as_numer_denom`` recombined).

        Examples
        ========

        >>> from sympy_extras.core import symbols
        >>> x, y = symbols('x y')
        >>> (x/y + 1).normal()
        (x + y)/y
        """
        # PORTED FROM SYMPY: sympy/core/expr.py:Expr.normal
        from .mul import div
        from .numbers import Integer, Number
        from .power import pow
        n, d = self.as_numer_denom()
        if isinstance(d, Number):
            if d == 1:
                return n
            # a numerical denominator stays outside: (2*x + 1)/2
            from sympy_extras.simplify.radsimp import unevaluated_mul
            return unevaluated_mul(n, pow(d, Integer(-1)))
        return div(n, d)

    def as_independent(self, *symbols: Basic, as_Add: Optional[bool] = None) -> tuple[Expr, Expr]:
        """The part free of ``symbols`` and the part depending on them, of a
        sum (``as_Add=True``) or of a product.

        Examples
        ========

        >>> from sympy_extras.core import symbols
        >>> x, y = symbols('x y')
        >>> (2*x*y).as_independent(x)
        (2*y, x)
        >>> (x + y + 1).as_independent(x)
        (y + 1, x)
        >>> (2*x*y + 3).as_independent(y, as_Add=False)
        (1, 2*x*y + 3)
        """
        from .add import add
        from .mul import mul
        from .numbers import Integer
        from .symbol import Symbol as _Symbol
        if as_Add is None:
            as_Add = self.is_Add
        if self.is_Number and self == 0:
            return (self, self)  # SymPy: (0, 0)
        # SymPy's has(): the symbols by the free symbols (a bound variable of
        # Subs or Sum is not a dependence), the other patterns by has
        sym = {d for d in symbols if isinstance(d, _Symbol)}
        other = [d for d in symbols if not isinstance(d, _Symbol)]

        def depends(e: Expr) -> bool:
            if other and e.has(*other):
                return True
            return bool(sym & e.free_symbols)

        if as_Add:
            if not self.is_Add:
                return (self, Integer(0)) if not depends(self) else (Integer(0), self)
            free = [a for a in terms_of(self) if not depends(a)]
            dependent = [a for a in terms_of(self) if depends(a)]
            return (add(*free), add(*dependent))
        if not self.is_Mul:
            return (self, Integer(1)) if not depends(self) else (Integer(1), self)
        free = [a for a in factors_of(self) if not depends(a)]
        dependent = [a for a in factors_of(self) if depends(a)]
        return (mul(*free), mul(*dependent))

    # PORTED FROM SYMPY: sympy/core/expr.py:Expr.as_coeff_exponent
    def as_coeff_exponent(self, x: Expr) -> tuple[Expr, Expr]:
        """``(c, e)`` with ``self == c*x**e`` and ``c`` free of ``x`` (after
        collecting in ``x``), or ``(self, 0)``.

        Examples
        ========

        >>> from sympy_extras.core import symbols
        >>> x, y, z = symbols('x y z')
        >>> (3*x**2*y).as_coeff_exponent(x), (3/x).as_coeff_exponent(x), (x**2 + x).as_coeff_exponent(x)
        ((3*y, 2), (3, -1), (x**2 + x, 0))
        >>> (x**2*y + x**2*z).as_coeff_exponent(x)
        (y + z, 2)
        """
        from .mul import Mul
        from .numbers import Integer
        from sympy_extras.simplify.radsimp import collect
        s = collect(self, x)
        c: Expr
        p: list[Expr]
        if isinstance(s, Mul):
            # SymPy's Mul.as_coeff_mul(x): the raw product of the free factors
            free = [f for f in s.args if isinstance(f, Expr) and not f.has(x)]
            p = [f for f in s.args if isinstance(f, Expr) and f.has(x)]
            c = Integer(1) if not free else free[0] if len(free) == 1 else Mul(*free)
        elif s.has(x):
            c, p = Integer(1), [s]
        else:
            c, p = s, []
        if len(p) == 1:
            b, e = p[0].as_base_exp()
            if b == x:
                return c, e
        return s, Integer(0)

    def as_coefficient(self, expr: ExprLike) -> Optional[Expr]:
        """The coefficient of ``expr`` when ``self`` is ``expr`` times
        something free of ``expr``, else ``None``.

        Examples
        ========

        >>> from sympy_extras.core import symbols, E
        >>> x, y = symbols('x y')
        >>> (3*x*y).as_coefficient(x), (2*E*x).as_coefficient(E), (x + y).as_coefficient(x)
        (3*y, 2*x, None)
        """
        e = to_expr(expr)
        r = self.extract_multiplicatively(e)
        if r is not None and not r.has(e):
            return r
        return None

    def as_coefficients_dict(self) -> dict[Expr, Number]:
        """The terms of a sum mapped to their numerical coefficients.

        Examples
        ========

        >>> from sympy_extras.core import Symbol
        >>> x = Symbol('x')
        >>> (x**2 + 2*x).as_coefficients_dict() == {x**2: 1, x: 2}
        True
        """
        from .numbers import Integer
        result: dict[Expr, Number] = {}
        for term in terms_of(self):
            c, rest = term.as_coeff_Mul()
            if rest in result:
                result[rest] = result[rest].number_add(c)
            else:
                result[rest] = c
        if not result:
            result[Integer(1)] = Integer(0)
        return result

    def as_powers_dict(self) -> dict[Expr, Expr]:
        """The bases of a product mapped to their exponents."""
        result: dict[Expr, Expr] = {}
        from .add import add
        for f in factors_of(self):
            b, e = f.as_base_exp()
            result[b] = add(result[b], e) if b in result else e
        return result

    def as_ordered_terms(self) -> list[Expr]:
        """The terms of a sum in the printing order."""
        from .printing import ordered_terms
        return ordered_terms(terms_of(self))

    def as_ordered_factors(self) -> list[Expr]:
        """The factors of a product in canonical order, a negative
        coefficient split into ``-1`` and its absolute value, as SymPy.

        Examples
        ========

        >>> from sympy_extras.core import symbols
        >>> x, y = symbols('x y')
        >>> (-3*x*y/4).as_ordered_factors(), (2*x).as_ordered_factors(), x.as_ordered_factors()
        ([-1, 3/4, x, y], [2, x], [x])
        """
        from .numbers import Integer, Number
        from .sorting import default_sort_key
        factors = list(factors_of(self))
        if len(factors) > 1 and isinstance(factors[0], Number) and factors[0].is_negative is True and factors[0] != -1:
            factors[0:1] = [Integer(-1), factors[0].number_mul(Integer(-1))]
        return sorted(factors, key=default_sort_key)

    def as_terms(self) -> tuple[list[tuple[Expr, TermInfo]], list[Expr]]:
        """The terms of a sum with their complex coefficient, the exponents
        of the generators and their noncommutative factors, and the
        generators (SymPy's ``as_terms``).

        Examples
        ========

        >>> from sympy_extras.core import symbols
        >>> x, y = symbols('x y')
        >>> (2*x*y + 3).as_terms()
        ([(3, ((3.0, 0.0), (0, 0), ())), (2*x*y, ((2.0, 0.0), (1, 1), ()))], [x, y])
        """
        from .numbers import Integer, Number
        from .sorting import default_sort_key
        from .evalf import to_complex
        gens: set[Expr] = set()
        rows: list[tuple[Expr, complex, dict[Expr, int], tuple[Expr, ...]]] = []
        for term in terms_of(self):
            coeff: Expr = Integer(1)
            powers: dict[Expr, int] = {}
            noncommutative: list[Expr] = []
            for f in factors_of(term):
                if isinstance(f, Number) or f.is_number:
                    from .mul import mul
                    coeff = mul(coeff, f)
                elif f.is_commutative is False:
                    noncommutative.append(f)
                else:
                    from .printing import _decompose_power
                    b, n = _decompose_power(f)
                    powers[b] = powers.get(b, 0) + n
            gens.update(powers)
            rows.append((term, to_complex(coeff), powers, tuple(noncommutative)))
        ordered = sorted(gens, key=default_sort_key)
        result: list[tuple[Expr, TermInfo]] = []
        for term, c, powers, nc in rows:
            monom = tuple(powers.get(g, 0) for g in ordered)
            result.append((term, ((c.real, c.imag), monom, nc)))
        return (result, ordered)

    # PORTED FROM SYMPY: sympy/core/expr.py:Expr.coeff
    def coeff(self, x: ExprLike, n: int = 1, right: bool = False, _first: bool = True) -> Expr:
        """The coefficient of ``x**n`` among the terms of a sum: the terms
        whose factors include those of ``x**n`` (a product, a number, a
        power), the rest of their factors; for ``n = 0`` the terms free of
        ``x``. For a noncommutative ``x`` the coefficient on its left, or
        on its right with ``right=True``.

        Examples
        ========

        >>> from sympy_extras.core import Symbol, I, pi, sqrt
        >>> x, y = Symbol('x'), Symbol('y')
        >>> (2*x**2 + 3*x + 1).coeff(x, 2), (3 + 2*x).coeff(x, 0)
        (2, 3)
        >>> (I*pi/3).coeff(I*pi), (x + sqrt(2)*x).coeff(sqrt(2)), (x - 2*y).coeff(-1)
        (1/3, x, 2*y)
        """
        from functools import reduce
        from .add import add
        from .mul import mul
        from .numbers import Integer
        from .power import pow
        zero, one = Integer(0), Integer(1)
        xe = to_expr(x)
        if xe.is_zero is True and xe.is_Number:
            return zero
        if xe == self:
            return one if n == 1 else zero
        if isinstance(xe, Integer) and xe == one:
            co1 = [a for a in terms_of(self) if isinstance(a.as_coeff_Mul()[0], Integer) and a.as_coeff_Mul()[0] == one]
            return add(*co1) if co1 else zero
        if n == 0:
            if len(terms_of(xe)) > 1 and len(terms_of(self)) > 1:
                c = self.coeff(xe, right=right)
                if c == 0:
                    return zero
                if not right:
                    return self - add(*[a * xe for a in terms_of(c)])
                return self - add(*[xe * a for a in terms_of(c)])
            return self.as_independent(xe, as_Add=True)[0]
        xe = pow(xe, Integer(n))
        args = terms_of(self)
        self_c = self.is_commutative is True
        x_c = xe.is_commutative is True
        if self_c and not x_c:
            return zero
        if _first and len(args) > 1 and not self_c and not x_c:
            xfactors = factors_of(xe)
            # SymPy filters the terms of self.as_independent(x)[1]: each
            # term kept contains the factors of x, so depends on x
            d = add(*[t for t in args if all(xi in factors_of(t) for xi in xfactors)])
            rv = d.coeff(xe, right=right, _first=False)
            if len(terms_of(rv)) == 1 or not right:
                return rv
            splits = [_args_cnc(t) for t in terms_of(rv)]
            if any(sp[0] != splits[0][0] for sp in splits):
                return rv
            return add(*[mul(*sp[1]) for sp in splits])
        one_c = self_c or x_c
        xargs, nx = _args_cnc(xe)
        co2: list[Expr] = []
        co: list[tuple[set[Expr], list[Expr]]] = []
        for a in args:
            margs, nc = _args_cnc(a)
            if len(xargs) > len(margs):
                continue
            resid = margs.difference(xargs)
            if len(resid) + len(xargs) == len(margs):
                if one_c:
                    co2.append(mul(*(_sorted_factors(resid) + nc)))
                else:
                    co.append((resid, nc))
        if one_c:
            return add(*co2) if co2 else zero
        if not co:
            return zero
        if all(nc == co[0][1] for _, nc in co):
            ii = _find(co[0][1], nx, right)
            if ii is not None:
                if not right:
                    return mul(add(*[mul(*_sorted_factors(r)) for r, _ in co]), mul(*co[0][1][:ii]))
                return mul(*co[0][1][ii + len(nx):])
        beg = reduce(_incommon, (nc for _, nc in co))
        if beg:
            ii = _find(beg, nx, right)
            if ii is not None:
                if not right:
                    gcdc = co[0][0]
                    for i in range(1, len(co)):
                        gcdc = gcdc.intersection(co[i][0])
                        if not gcdc:
                            break
                    return mul(*(_sorted_factors(gcdc) + beg[:ii]))
                m = ii + len(nx)
                return add(*[mul(*(_sorted_factors(r) + nc[m:])) for r, nc in co])
        reversed_ncs: list[list[Expr]] = [nc[::-1] for _, nc in co]
        end = reduce(_incommon, reversed_ncs)[::-1]
        if end:
            ii = _find(end, nx, right)
            if ii is not None:
                if not right:
                    return add(*[mul(*(_sorted_factors(r) + nc[:-len(end) + ii])) for r, nc in co])
                return mul(*end[ii + len(nx):])
        hit: Optional[tuple[int, set[Expr], list[Expr]]] = None
        for r, nc in co:
            ii = _find(nc, nx, right)
            if ii is not None:
                if hit is not None:
                    return zero
                hit = (ii, r, nc)
        if hit is not None:
            ii, r, nc = hit
            if not right:
                return mul(*(_sorted_factors(r) + nc[:ii]))
            return mul(*nc[ii + len(nx):])
        return zero

    def could_extract_minus_sign(self) -> bool:
        """Whether the expression is printed with a leading minus."""
        c, _ = self.as_coeff_Mul()
        # SymPy's _coeff_isneg: an extended negative number (-oo*I counts)
        return c.is_extended_negative is True

    def primitive(self) -> tuple[Number, Expr]:
        """The positive rational content of the terms and the rest."""
        from .numbers import Integer
        return (Integer(1), self)

    def as_content_primitive(self, radical: bool = False, clear: bool = True) -> tuple[Number, Expr]:
        """A positive rational content and the rest.

        Examples
        ========

        >>> from sympy_extras.core import symbols
        >>> x, y = symbols('x y')
        >>> (2*x + 4*y).as_content_primitive(), (x/2 + y/3).as_content_primitive()
        ((2, x + 2*y), (1/6, 3*x + 2*y))
        >>> (-2*x).as_content_primitive(), (-x - y).as_content_primitive()
        ((2, -x), (1, -x - y))
        """
        from .numbers import Integer
        return (Integer(1), self)

    def extract_additively(self, c: ExprLike) -> Optional[Expr]:
        """``self - c`` when ``c`` is a part of ``self`` term by term (same
        signs, no larger coefficients), else ``None``.

        Examples
        ========

        >>> from sympy_extras.core import symbols, Integer
        >>> x, y = symbols('x y')
        >>> (2*x + 3).extract_additively(x + 1), (2*x + 3).extract_additively(5), Integer(5).extract_additively(2)
        (x + 2, None, 3)
        """
        from .add import add
        from .mul import mul
        from .numbers import Integer, Number
        other = to_expr(c)
        if other.is_Number and other == 0:
            return self
        if self == other:
            return Integer(0)
        terms = self.as_coefficients_dict()
        for term in terms_of(other):
            ct, rest = term.as_coeff_Mul()
            cs = terms.get(rest)
            if cs is None:
                return None
            vs, vt = cs.exact_value(), ct.exact_value()
            if vs is None or vt is None or vt == 0:
                return None
            if (vs > 0) != (vt > 0) or abs(vs) < abs(vt):
                return None
            difference: Number = cs.number_add(ct.number_mul(Integer(-1)))
            terms[rest] = difference
        return add(*[mul(coefficient, rest) for rest, coefficient in terms.items()])

    def extract_multiplicatively(self, c: ExprLike) -> Optional[Expr]:
        """``self / c`` when ``c`` can be taken out without a change of
        form, else ``None``, with SymPy's rules: an integer coefficient is
        divided by an integer which divides it, a fraction by any rational
        (``x/3`` gives ``x/6`` for ``2``, ``x`` gives ``None``), the sign
        only out of a negative, the terms of a sum one by one after its
        content.

        Examples
        ========

        >>> from sympy_extras.core import symbols, Integer, Rational
        >>> x, y = symbols('x y')
        >>> (6*x*y).extract_multiplicatively(2*x), (6*x*y).extract_multiplicatively(4), (x**3).extract_multiplicatively(x**2)
        (3*y, None, x)
        >>> (2*x + 4*y).extract_multiplicatively(2), (-x).extract_multiplicatively(-1), x.extract_multiplicatively(-1)
        (x + 2*y, x, None)
        >>> (x/3).extract_multiplicatively(2), x.extract_multiplicatively(Rational(1, 3)), (x/2 + y).extract_multiplicatively(2)
        (x/6, 3*x, x/4 + y/2)
        """
        from .add import Add, add
        from .mul import Mul, mul
        from .numbers import Infinity, Integer, NegativeInfinity, Number, Rational, number_from_fraction
        from .power import Pow, pow
        other = to_expr(c)
        if other.is_Number and other == 1:
            return self
        if self == other:
            return Integer(1)
        if self.is_Number and self == 0:
            return self
        if isinstance(other, Mul):
            result: Optional[Expr] = self
            for f in other.args:
                if result is None:
                    return None
                result = result.extract_multiplicatively(f)
            return result
        if isinstance(self, Add):
            content, primitive = self.primitive()
            if not (content.is_Number and content == 1):
                return Mul(content, primitive).extract_multiplicatively(other)
            if isinstance(other, Rational) and other.q != 1:
                return None  # SymPy: a fraction is not taken out of a primitive sum
            parts = [t.extract_multiplicatively(other) for t in self.args]
            if any(p is None for p in parts):
                return None
            return add(*[p for p in parts if p is not None])
        # c*result is self: a noncommutative factor comes out on the left
        # only ((A*B).extract_multiplicatively(B) was A, and B*A is not A*B)
        ordered = other.is_commutative is False
        coefficient, rest = self.as_coeff_Mul()
        if isinstance(other, Number):
            if isinstance(coefficient, (Infinity, NegativeInfinity)):
                return self if other.is_positive is True else (None if other.is_negative is not True else mul(Integer(-1), self))
            vc, vo = coefficient.exact_value(), other.exact_value()
            if vc is None or vo is None or vo == 0:
                return None
            if (vo < 0 and vc > 0) or (vc.denominator == 1 and vo.denominator == 1 and vc % vo != 0):
                # the sign comes out of a negative only, an integer is divided by a divisor;
                # otherwise a factor of the product may take the number (SymPy tries each)
                if isinstance(self, Mul):
                    for i, f in enumerate(self.args):
                        if isinstance(f, Add):
                            reduced = f.extract_multiplicatively(other)
                            if reduced is not None:
                                return mul(*self.args[:i], reduced, *self.args[i + 1:])
                return None
            quotient = number_from_fraction(vc / vo)
            return quotient if rest.is_Number and rest == 1 else mul(quotient, rest)
        if isinstance(self, Pow) and isinstance(other, Pow) and self.base == other.base:
            n, d = self.exp.as_coeff_Mul(), other.exp.as_coeff_Mul()
            if n[1] == d[1] and isinstance(n[0], Rational) and isinstance(d[0], Rational):
                left = n[0].as_fraction() - d[0].as_fraction()
                if left != 0 and (left > 0) == (d[0].p > 0):  # x**3 gives x for x**2, x**-2 gives 1/x for 1/x
                    return pow(self.base, mul(number_from_fraction(left), n[1]))
            return None
        if isinstance(self, Pow) and self.base == other:
            e = self.exp.as_coeff_Mul()
            if isinstance(e[0], Rational) and e[0].as_fraction() > 1 and e[1].is_Number and e[1] == 1:
                return pow(self.base, e[0].number_add(Integer(-1)))
            return None
        if isinstance(self, Mul):
            factors = list(self.args)
            for i, f in enumerate(factors):
                if ordered and any(g.is_commutative is False for g in factors[:i]):
                    return None
                if f == other:
                    return mul(*factors[:i], *factors[i + 1:])
                if isinstance(f, (Pow, Add)) or isinstance(other, Pow):
                    reduced = f.extract_multiplicatively(other)
                    if reduced is not None:
                        return mul(*factors[:i], reduced, *factors[i + 1:])
            return None
        return None

    def _eval_is_eq(self, other: Expr) -> Optional[bool]:
        """Whether the node equals ``other``, decided by a rule of its
        class (SymPy's ``_eval_is_eq`` dispatch), for the equations which
        the difference of the sides leaves undecided: ``ComplexRootOf``
        compares algebraic numbers exactly. ``None``: no rule."""
        return None

    @evaluating
    def equals(self, other: ExprLike, failing_expression: bool = False) -> Optional[bool]:
        """Whether ``self - other`` simplifies to zero: SymPy's steps,
        native (the structural rules, a value at a point, the simplified
        difference, its derivatives, the surds solved for and the minimal
        polynomial); SymPy decides only a difference with wrapped foreign
        nodes.

        Examples
        ========

        >>> from sympy_extras.core import Symbol, sqrt
        >>> x = Symbol('x')
        >>> ((x + 1)**2).equals(x**2 + 2*x + 1), (sqrt(2)*sqrt(3)).equals(sqrt(6)), x.equals(x + 1)
        (True, True, False)
        """
        from .add import sub
        from .bridge import bridge
        from .numbers import Number
        difference = sub(self, other)
        if isinstance(difference, Number):
            value = difference.exact_value()
            return value is not None and value == 0
        zero = difference.is_zero
        if zero is not None:
            return zero
        if _nonzero_at_a_point(difference):
            return False
        if not _native_zero_test_applies(difference):
            if not any(node._has_foreign_class() for node in _preorder(difference)):
                return _native_polar_zero_test(difference)
            return bridge().equals_zero(difference)
        native = _simplified_zero_test(difference)
        if native is not None:
            return native
        return _remaining_zero_test(difference)

    # ------------------------------------------------------------------
    # complex structure

    def as_real_imag(self, deep: bool = True) -> tuple[Expr, Expr]:
        """The real and the imaginary parts.

        Examples
        ========

        >>> from sympy_extras.core import Symbol, I
        >>> x = Symbol('x')
        >>> (2 + 3*I).as_real_imag(), (x + 2*I).as_real_imag(), Symbol('r', real=True).as_real_imag()
        ((2, 3), (re(x), im(x) + 2), (r, 0))
        """
        from sympy_extras.functions.elementary.complexes import as_real_imag, im, re
        parts = as_real_imag(self, deep)
        return parts if parts is not None else (re(self), im(self))

    def conjugate(self) -> Expr:
        """The complex conjugate.

        Examples
        ========

        >>> from sympy_extras.core import Symbol, I
        >>> x = Symbol('x')
        >>> (x + 2*I).conjugate(), Symbol('r', real=True).conjugate(), I.conjugate()
        (conjugate(x) - 2*I, r, -I)
        """
        from sympy_extras.functions.elementary.complexes import conjugate
        return conjugate(self)

    def _eval_transpose_node(self) -> Optional[Expr]:
        """The transpose by a rule of the class (SymPy's ``_eval_transpose``
        of the classes which define one); ``None`` for the general rules."""
        return None

    def _eval_adjoint_node(self) -> Optional[Expr]:
        """The adjoint by a rule of the class (SymPy's ``_eval_adjoint``)."""
        return None

    def adjoint(self) -> Expr:
        """The adjoint: the conjugate of a commutative expression, the
        reversed product of the adjoints of noncommutative factors
        (:func:`~sympy_extras.functions.elementary.complexes.adjoint`)."""
        from sympy_extras.functions.elementary.complexes import adjoint
        return adjoint(self)

    def transpose(self) -> Expr:
        """The transpose: a commutative expression itself, the reversed
        product of the transposes of noncommutative factors
        (:func:`~sympy_extras.functions.elementary.complexes.transpose`)."""
        from sympy_extras.functions.elementary.complexes import transpose
        return transpose(self)

    # ------------------------------------------------------------------
    # structural predicates

    def is_polynomial(self, *syms: Expr) -> bool:
        """Whether the expression is a polynomial in ``syms`` (all its
        symbols when none is given): sums, products and nonnegative
        integer powers. A function of the symbols gives ``False``, by
        itself too (SymPy's gives ``None`` there). A generator which is not
        a symbol (``f(x)``, ``x + 1``) is a variable, as for ``Poly``: an
        expression which depends on its symbols other than through it is
        no polynomial in it (SymPy said ``True`` for ``exp(f(x))`` in
        ``f(x)``, sympy/sympy#20583).

        Examples
        ========

        >>> from sympy_extras.core import symbols, sqrt, sympify
        >>> x, y = symbols('x y')
        >>> (x**2 + 1).is_polynomial(), (x + 1/y).is_polynomial(x), (x + 1/y).is_polynomial(), sqrt(x).is_polynomial(x)
        (True, True, False, False)
        >>> sympify('sin(x)').is_polynomial(x), sympify('sin(x) + 1').is_polynomial(x)
        (False, False)
        >>> from sympy_extras.core import Function
        >>> from sympy_extras.functions import exp
        >>> f = Function('f')
        >>> (f(x)**2 + y).is_polynomial(f(x)), exp(f(x)).is_polynomial(f(x)), exp(f(x)).is_polynomial(x + 1)
        (True, False, False)
        """
        return _is_polynomial_like(self, set(syms) or self.free_symbols, 'polynomial')

    def is_rational_function(self, *syms: Expr) -> bool:
        """Whether the expression is a rational function in ``syms``
        (integer powers only)."""
        return _is_polynomial_like(self, set(syms) or self.free_symbols, 'rational')

    def is_algebraic_expr(self, *syms: Expr) -> bool:
        """Whether the expression is algebraic in ``syms`` (rational
        powers only)."""
        return _is_polynomial_like(self, set(syms) or self.free_symbols, 'algebraic')

    def is_constant(self, *wrt: Symbol) -> Optional[bool]:
        """Whether the expression does not depend on ``wrt`` (on any symbol
        when none is given): SymPy's steps, native (values at points, the
        derivatives, simplified); SymPy decides only an expression with
        wrapped foreign nodes.

        Examples
        ========

        >>> from sympy_extras.core import symbols, Integer
        >>> x, y = symbols('x y')
        >>> Integer(2).is_constant(), (x + y).is_constant(), (x + y).is_constant(y), (x - x).is_constant()
        (True, False, False, True)
        """
        free = self.free_symbols
        if wrt:
            free = free & set(wrt)
        if not free:
            return True
        symbols = sorted((w for w in free if isinstance(w, _symbol_class())), key=str)
        native = _constant_natively(self, symbols)
        if native is not None:
            return native
        if _has_foreign_node(self):
            from .bridge import bridge
            return bridge().is_constant(self, list(wrt))
        return _constant_by_simplified_derivatives(self, symbols)

    # PORTED FROM SYMPY: sympy/core/basic.py:Basic.is_hypergeometric
    def is_hypergeometric(self, k: Symbol) -> Optional[bool]:
        """Whether the expression is a hypergeometric term in ``k``: its
        consecutive ratio is a rational function of ``k``
        (:func:`~sympy_extras.concrete.gosper.consecutive_ratio`); ``None``
        with a ``Piecewise``.

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.functions import binomial, sin
        >>> k, n = Symbol('k'), Symbol('n')
        >>> binomial(n, k).is_hypergeometric(k), sin(k).is_hypergeometric(k)
        (True, False)
        """
        from sympy_extras.concrete.gosper import consecutive_ratio
        from sympy_extras.functions.elementary.piecewise import Piecewise
        if self.has(Piecewise):
            return None
        return consecutive_ratio(self, k) is not None

    # PORTED FROM SYMPY: sympy/core/expr.py:Expr.is_meromorphic
    def is_meromorphic(self, x: Symbol, a: ExprLike) -> Optional[bool]:
        """Whether the expression is meromorphic in ``x`` at ``a`` (a Laurent
        series there): ``True``, ``False`` (a branch point or an essential
        singularity) or ``None``.

        Examples
        ========

        >>> from sympy_extras.core import Symbol, oo
        >>> from sympy_extras.functions import exp, log, sin, sqrt
        >>> x = Symbol('x')
        >>> (1/x).is_meromorphic(x, 0), sqrt(x).is_meromorphic(x, 0), exp(1/x).is_meromorphic(x, 0)
        (True, False, False)
        >>> log(x).is_meromorphic(x, 0), log(x).is_meromorphic(x, 1), sin(x).is_meromorphic(x, oo)
        (False, True, False)
        """
        from .symbol import Symbol as _Symbol
        if not isinstance(x, _Symbol):
            raise TypeError("{} should be of symbol type".format(x))
        return self._eval_is_meromorphic(x, to_expr(a))

    # PORTED FROM SYMPY: sympy/core/expr.py:Expr._eval_is_meromorphic
    def _eval_is_meromorphic(self, x: Symbol, a: Expr) -> Optional[bool]:
        if self == x:
            return True
        if x not in self.free_symbols:
            return True
        if not self._is_foreign_node():
            return None
        # a wrapped foreign object: the foreign system's rule
        from .bridge import bridge
        return bridge().meromorphic(self, x, a, True)[1]

    @property
    def is_comparable(self) -> bool:
        import mpmath
        from .evalf import numeric_value
        from .numbers import Infinity, NegativeInfinity
        if isinstance(self, (Infinity, NegativeInfinity)):
            return True
        if not self.is_number:
            return False
        value = numeric_value(self, 64)
        return value is not None and mpmath.im(value) == 0

    # ------------------------------------------------------------------
    # calculus and numerics

    def diff(self, *symbols: DiffSpec) -> Expr:
        """The derivative (:func:`~sympy_extras.core.function.diff`)."""
        from .function import diff
        return diff(self, *symbols)

    def expand(self, deep: bool = True, mul: bool = True, multinomial: bool = True, power_base: bool = True,
               power_exp: bool = True, log: bool = False, func: bool = False, trig: bool = False,
               complex: bool = False) -> Expr:
        """The expanded form (:func:`~sympy_extras.core.function.expand`)."""
        from .function import expand
        return expand(self, deep=deep, mul=mul, multinomial=multinomial, power_base=power_base,
                      power_exp=power_exp, log=log, func=func, trig=trig, complex=complex)

    def _is_number_node(self) -> Optional[bool]:
        """Whether a node of a class defined outside the core is a number
        although its arguments are not all numbers (a root object holding
        its polynomial in a variable); ``None`` for the structural rule."""
        return None

    def _open_interval(self) -> Optional[tuple[Fraction, Fraction]]:
        """An open interval of rational ends in which the node is known
        to lie (a real number), ``None`` when none is known: the sign of
        ``k*node + c`` follows from it (:func:`~sympy_extras.core.assumptions.add_facts`)."""
        return None

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        """The value of a numerical node of a class the core's evaluation
        does not know (``hyper``, ``meijerg``) at ``prec`` bits; ``None``
        to fall back."""
        return None

    def _eval_power_node(self, exponent: Expr) -> Optional[Expr]:
        """SymPy's ``base._eval_power(exponent)``: the power of this node
        when its class has its own rule (``exp_polar(a)**b`` is
        ``exp_polar(a*b)``); ``None`` for the general rules."""
        return None

    def _eval_derivative_node(self, s: Symbol) -> Optional[Expr]:
        """The derivative of a node of a class ``diff`` does not know
        (``hyper``, ``meijerg``); ``None`` for ``Derivative(self, s)``."""
        return None

    def evalf(self, n: int = 15, subs: Optional[SubsMapping] = None) -> Expr:
        """The numerical value to ``n`` digits (:mod:`~sympy_extras.core.evalf`)."""
        from .evalf import evalf
        return evalf(self, n, subs)

    def _evalf_form(self, prec: int) -> Optional[Expr]:
        """An expression of the same value which
        :func:`~sympy_extras.core.evalf.evalf` evaluates to ``prec`` bits
        instead of this one (the closed form of a ``Sum``), ``None`` for
        none."""
        return None

    n = evalf

    def round(self, n: Optional[int] = None) -> Expr:
        """The value rounded to ``n`` decimal places (an ``Integer`` when
        ``n`` is ``None``), the parts of a complex number separately.

        Examples
        ========

        >>> from sympy_extras.core import Float, Rational, pi, I, oo
        >>> Float(2.5).round(), Rational(7, 2).round(), pi.round(3), (Float(2.5) + 3*I).round()
        (2, 4, 3.142, 2 + 3*I)

        An infinite part stays as it is, as an infinity does:

        >>> oo.round(), (Rational(5, 2) + oo*I).round(), (oo + pi*I).round(2)
        (oo, 2 + oo*I, oo + 3.14*I)
        """
        from .add import add
        from .evalf import _off_the_breaks
        from .mul import mul
        from .numbers import ComplexInfinity, Float, I, Infinity, Integer, NaN, NegativeInfinity, number_from_fraction
        infinite = (Infinity, NegativeInfinity, ComplexInfinity, NaN)
        if isinstance(self, infinite):
            return self
        if self.is_number and any(isinstance(a, infinite) for a in self.atoms()):
            # the finite parts rounded, the infinite ones kept (each part
            # was rounded as a number, oo*I raised: sympy/sympy#32168 EF8)
            components = self.as_real_imag()
            if any(isinstance(c, (ComplexInfinity, NaN)) for c in components):
                return self  # (an infinite direction: oo*(1 + I))
            real_part, imaginary_part = (c if isinstance(c, infinite) else c.round(n) for c in components)
            if imaginary_part == Integer(0):
                return real_part
            if real_part == Integer(0):
                return mul(imaginary_part, I)
            return add(real_part, mul(imaginary_part, I))
        scale = Fraction(10) ** (n or 0)
        # (the parts on the right side of the ties: 5/2 + pi/10**20 was
        # rounded to 2, the tie at the working precision)
        parts = [_off_the_breaks(self, imaginary, scale, Fraction(1, 2)) for imaginary in (False, True)]
        if parts[0] is None or parts[1] is None:
            raise TypeError("cannot round the symbolic expression %s" % (self,))

        def rounded(part: Fraction) -> Expr:
            value = round(part) / scale
            if n is None or n <= 0:
                return number_from_fraction(value)
            digits = len(str(abs(int(part / scale)))) + n
            from .numbers import dps_to_prec
            return Float(number_from_fraction(value), precision=dps_to_prec(digits))
        real = rounded(parts[0])
        imaginary = parts[1]
        if imaginary == 0:
            return real
        return add(real, mul(rounded(imaginary), I)) if real != Integer(0) else mul(rounded(imaginary), I)

    # ------------------------------------------------------------------
    # series (the algorithms of sympy.series, through the conversion)

    def series(self, x: Optional[Symbol] = None, x0: ExprLike = 0, n: int = 6, dir: str = '+',
               logx: Optional[Expr] = None, cdir: ExprLike = 0) -> Expr:
        """The series expansion at ``x0`` up to ``O((x - x0)**n, (x, x0))``
        (SymPy's ``series``; ``lseries`` gives the terms one by one).

        Examples
        ========

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.functions import cos, exp
        >>> x = Symbol('x')
        >>> cos(x).series(x, 0, 6), exp(x).series(x, 1, 3)
        (1 - x**2/2 + x**4/24 + O(x**6), E + E*(x - 1) + E*(x - 1)**2/2 + O((x - 1)**3, (x, 1)))
        >>> (1/(1 - x)).series(x, 0, 3).removeO(), (1/x).series(x, 0, 3)
        (x**2 + x + 1, 1/x)
        """
        from .series import series
        return series(self, x, to_expr(x0), n, dir, logx, to_expr(cdir))

    @evaluating
    def nseries(self, x: Optional[Symbol] = None, x0: ExprLike = 0, n: int = 6, dir: str = '+',
                logx: Optional[Expr] = None, cdir: ExprLike = 0) -> Expr:
        """The series computed by the ``_eval_nseries`` of the classes (at
        zero from the right; ``series`` otherwise), which may have fewer
        terms than asked for, with a correct order term.

        Examples
        ========

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.functions import log, sin
        >>> x = Symbol('x')
        >>> sin(x).nseries(x, 0, 6), log(x + 1).nseries(x, 0, 5)
        (x - x**3/6 + x**5/120 + O(x**6), x - x**2/2 + x**3/3 - x**4/4 + O(x**5))
        """
        x0e = to_expr(x0)
        if x is not None and x not in self.free_symbols:
            return self
        if x is None or not (x0e.is_Number and x0e == 0) or dir != '+':
            return self.series(x, x0e, n, dir, cdir=cdir)
        from sympy_extras.functions.elementary._piecewise_germs import has_piecewise_of, piecewise_series
        if has_piecewise_of(self, x) and to_expr(cdir).is_negative is not True:
            # (a Piecewise whose branch next to 0 depends on the parameters: the Piecewise of the series of
            # the branches, sympy/sympy#32181 PI2)
            expanded = piecewise_series(self, x, n, logx, to_expr(cdir))
            if expanded is not None:
                return expanded
        return self._eval_nseries(x, n, logx, to_expr(cdir))

    def lseries(self, x: Optional[Symbol] = None, x0: ExprLike = 0, dir: str = '+',
                logx: Optional[Expr] = None, cdir: ExprLike = 0) -> Iterator[Expr]:
        """The terms of the series one by one (a generator, infinite for
        an infinite series).

        Examples
        ========

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.functions import cos
        >>> x = Symbol('x')
        >>> terms = cos(x).lseries(x)
        >>> next(terms), next(terms), next(terms)
        (1, -x**2/2, x**4/24)
        """
        from .series import lseries
        return lseries(self, x, to_expr(x0), dir, logx, to_expr(cdir))

    # PORTED FROM SYMPY: sympy/core/expr.py:Expr._eval_nseries
    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        """The terms of the series up to ``O(x**n)`` at zero from the
        right (overridden by the classes; a wrapped foreign node uses the
        foreign system's, the other nodes raise ``NotImplementedError``,
        as SymPy's ``Expr._eval_nseries`` does)."""
        if self._has_foreign_class():
            from .bridge import bridge
            return bridge().nseries(self, x, n, logx, cdir)
        raise NotImplementedError('The _eval_nseries method should be added to %s to give terms up to O(x**n) at '
                                  'x=0 from the positive direction so it is available when nseries calls it.'
                                  % (type(self).__name__,))

    # PORTED FROM SYMPY: sympy/core/expr.py:Expr._eval_lseries
    def _eval_lseries(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Iterator[Expr]:
        """The terms of the series one by one, by series of increasing
        orders."""
        k = 0
        series = self._eval_nseries(x, k, logx, cdir)
        # (a sum of order terms has no term either: O(1) + O(x**(a + 1)) for log(1 + x)*x**a, whose first
        # term was taken to be 0, sympy/sympy#32055 LO1)
        while series.is_Order or (series.getO() is not None and series.removeO() == 0):
            k += 1
            series = self._eval_nseries(x, k, logx, cdir)
        e = series.removeO()
        yield e
        if e.is_Number and e == 0:
            return
        while True:
            while True:
                k += 1
                series = self._eval_nseries(x, k, logx, cdir).removeO()
                if e != series:
                    break
                if _is_the_series(series, self):
                    return
            yield series - e
            e = series

    def aseries(self, x: Optional[Symbol] = None, n: int = 6, bound: int = 0, hir: bool = False) -> Expr:
        """The asymptotic series at infinity (:func:`~sympy_extras.core.series.aseries`).

        Examples
        ========

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.functions import exp
        >>> x = Symbol('x')
        >>> (exp(x)/(1 + exp(x))).aseries(x, 3)
        exp(-2*x) - exp(-x) + 1 + O(exp(-3*x), (x, oo))
        """
        from .series import aseries
        if x is None:
            syms = self.free_symbols
            if len(syms) != 1:
                raise ValueError('x must be given for multivariate functions.')
            x = next(iter(syms))
        return aseries(self, x, n, bound, hir)

    def fps(self, x: Optional[Symbol] = None, x0: ExprLike = 0, dir: int = 1, hyper: bool = True, order: int = 4,
            rational: bool = True, full: bool = False) -> Expr:
        """The formal power series (:func:`~sympy_extras.series.formal.fps`;
        SymPy's ``fps`` for an expression with wrapped foreign nodes).

        Examples
        ========

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.functions import sin
        >>> x = Symbol('x')
        >>> sin(x).fps(x).truncate()
        x - x**3/6 + x**5/120 + O(x**6)
        """
        if any(node._has_foreign_class() for node in _preorder(self)):
            from .bridge import bridge
            return bridge().fps(self, x, to_expr(x0), dir)
        from sympy_extras.series.formal import fps
        return fps(self, x, x0, dir, hyper, order, rational, full)

    def fourier_series(self, limits: Optional[tuple[Symbol, ExprLike, ExprLike]] = None) -> Expr:
        """The Fourier series (:func:`~sympy_extras.series.fourier.fourier_series`;
        SymPy's ``fourier_series`` for an expression with wrapped foreign nodes).

        Examples
        ========

        >>> from sympy_extras.core import Symbol, pi
        >>> x = Symbol('x')
        >>> (x**2).fourier_series((x, -pi, pi)).truncate()
        -4*cos(x) + cos(2*x) + pi**2/3
        """
        bounds = None if limits is None else (limits[0], to_expr(limits[1]), to_expr(limits[2]))
        if any(node._has_foreign_class() for node in _preorder(self)):
            from .bridge import bridge
            return bridge().fourier_series(self, bounds)
        from sympy_extras.series.fourier import fourier_series
        return fourier_series(self, bounds)

    def limit(self, x: Symbol, xlim: ExprLike, dir: str = '+', cases: bool = False) -> Expr:
        """The limit as ``x`` goes to ``xlim`` (:func:`~sympy_extras.core.limits.limit`; with
        ``cases=True`` the cases of the isolated values of the parameters at which it is another one).

        Examples
        ========

        >>> from sympy_extras.core import Symbol, oo
        >>> from sympy_extras.functions import sin
        >>> x = Symbol('x')
        >>> (sin(x)/x).limit(x, 0), (1/x).limit(x, 0, '-'), (1/x).limit(x, oo)
        (1, -oo, 0)
        """
        from .limits import limit
        return limit(self, x, xlim, dir, cases)

    def as_leading_term(self, *symbols: Symbol, logx: Optional[Expr] = None, cdir: ExprLike = 0) -> Expr:
        """The leading (nonzero) term of the series at zero in the given
        symbols (one after the other), from the ``_eval_as_leading_term``
        of the classes.

        Examples
        ========

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.functions import sin
        >>> x, y = Symbol('x'), Symbol('y')
        >>> (x + x**2).as_leading_term(x), (x + x*y).as_leading_term(x), (x + y + 1).as_leading_term(x)
        (x, x*y + x, y + 1)
        >>> (1/(1 + x)).as_leading_term(x), ((1 + x)/x).as_leading_term(x), (sin(x) + x).as_leading_term(x)
        (1, 1/x, 2*x)
        """
        return _as_leading_term(self, symbols, logx, to_expr(cdir))

    # PORTED FROM SYMPY: sympy/core/expr.py:Expr._eval_as_leading_term
    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        """The leading term at zero (overridden by the classes): the node
        itself by default."""
        return self

    # PORTED FROM SYMPY: sympy/core/expr.py:Expr.leadterm
    def leadterm(self, x: Symbol, logx: Optional[Expr] = None, cdir: ExprLike = 0) -> tuple[Expr, Expr]:
        """The leading term as ``(c, e)`` with the term ``c*x**e``.

        Examples
        ========

        >>> from sympy_extras.core import Symbol
        >>> x, y = Symbol('x'), Symbol('y')
        >>> (x**2 + x**3).leadterm(x), (x*y + x**2*y).leadterm(x), (x + x*y).leadterm(x), (1/x + 1).leadterm(x)
        ((1, 2), (y, 1), (y + 1, 1), (1, -1))
        """
        from .symbol import Dummy
        from sympy_extras.functions.elementary.exponential import log
        lt = self.as_leading_term(x, logx=logx, cdir=cdir)
        d = Dummy('logx')
        logarithm = log(x)
        if lt.has(logarithm):
            lt = lt.subs(logarithm, d)
        c, e = lt.as_coeff_exponent(x)
        if x in c.free_symbols:
            raise ValueError("cannot compute leadterm(%s, %s). The coefficient should have been free of %s "
                             "but got %s" % (self, x, x, c))
        return c.subs(d, logarithm), e

    # PORTED FROM SYMPY: sympy/core/expr.py:Expr.taylor_term
    def taylor_term(self, n: int, x: Expr, previous: Optional[Expr] = None) -> Expr:
        """The ``n``-th term of the Taylor series at zero (by ``n``
        derivatives; the classes have faster ones using the ``previous``
        term)."""
        from .symbol import Dummy, Symbol as _Symbol
        from .numbers import Integer
        from sympy_extras.functions.combinatorial.factorials import factorial
        _x = Dummy('x')
        e = self.subs(x, _x)
        for _ in range(n):
            e = e.diff(_x)
        # SymPy writes e.subs(_x, x).subs(x, 0) (a Subs in x for an
        # unevaluated derivative); for an expression argument evaluated at
        # the dummy (erfi(2*x): 4*x**2 is not a match of 2*x for our subs)
        if isinstance(x, _Symbol):
            return e.subs(_x, x).subs(x, Integer(0)) * x**n / factorial(Integer(n))
        return e.subs(_x, Integer(0)) * x**n / factorial(Integer(n))

    # PORTED FROM SYMPY: sympy/core/expr.py:Expr.dir
    def dir(self, x: Symbol, cdir: Expr, most: int = 10) -> Expr:
        """The direction from which ``self`` approaches its value at
        ``x = 0`` along ``cdir`` (the first nonzero derivative times a
        power of ``cdir``); ``nan`` when the first ``most`` derivatives vanish
        at 0 (not SymPy's, whose loop has no end for a function flat at the
        point, ``exp(-1/x)``, each limit longer than the one before:
        sympy/sympy#32055 LG21)."""
        from .numbers import ComplexInfinity, Integer, NaN, nan
        from sympy_extras.functions.elementary.exponential import log
        if self.is_zero is True:
            return Integer(0)
        minexp: Expr = Integer(0)
        arg: Expr = self
        coeff: Expr = Integer(0)
        while not (arg.is_Number and arg == 0):
            if minexp == most:
                return nan
            minexp = minexp + Integer(1)
            arg = arg.diff(x)
            coeff = arg.subs(x, Integer(0))
            if isinstance(coeff, NaN):
                coeff = arg.limit(x, Integer(0))
            if isinstance(coeff, ComplexInfinity):
                try:
                    coeff, _ = arg.leadterm(x)
                    if coeff.has(log(x)):
                        raise ValueError()
                except ValueError:
                    coeff = arg.limit(x, Integer(0))
            if coeff != Integer(0):
                break
        return coeff * cdir**minexp

    def removeO(self) -> Expr:
        """The expression without its ``Order`` terms.

        Examples
        ========

        >>> from sympy_extras.core import Symbol, Order
        >>> x = Symbol('x')
        >>> (x + Order(x**2)).removeO(), (x + Order(x**2)).getO(), (x + Order(x**2)).getn()
        (x, O(x**2), 2)
        """
        from .add import add
        return add(*[t for t in terms_of(self) if not t.is_Order])

    def getO(self) -> Optional[Expr]:
        """The ``Order`` term of a sum, ``None`` when there is none."""
        from .add import add
        orders = [t for t in terms_of(self) if t.is_Order]
        if not orders:
            return None
        return add(*orders)

    # PORTED FROM SYMPY: sympy/core/expr.py:Expr.getn
    def getn(self) -> Optional[Expr]:
        """The order of the ``Order`` term (``2`` for ``O(x**2)``), ``None``
        when there is none.

        Examples
        ========

        >>> from sympy_extras.core import Symbol, order
        >>> x = Symbol('x')
        >>> (1 + x + order(x**2)).getn(), (1 + x).getn(), order(1, x).getn()
        (2, None, 0)

        The logarithms do not count: the order of ``O(log(x)/x)`` is
        ``-1``, that of ``O(log(x))`` is ``0``.

        >>> from sympy_extras.functions import log
        >>> order(log(x)/x).getn(), order(1/x).getn(), order(log(x)).getn()
        (-1, -1, 0)
        """
        from .mul import Mul
        from .numbers import Integer, Rational
        from .power import Pow
        from .symbol import Dummy, Symbol as _Symbol
        from .order import Order
        o = self.getO()
        if o is None:
            return None
        if isinstance(o, Order):
            oe = o.expr
            if oe.is_Number and oe == 1:
                return Integer(0)
            if isinstance(oe, _Symbol):
                return Integer(1)
            from sympy_extras.functions.elementary.exponential import Log
            if isinstance(oe, Log):
                return Integer(0)
            if isinstance(oe, Pow):
                if isinstance(oe.base, Log):
                    # (a power of log(x) is of order x**0: O(1/log(x)) was of order -1, in SymPy too, and the
                    # Taylor terms of atan(1/log(x)) stopped at the first, 0)
                    return Integer(0)
                return oe.exp
            if isinstance(oe, Mul) and all(_power_or_log(oi) for oi in oe.args):  # x**n*log(x)**n or x**n/log(x)**n
                # (not SymPy's for another factor: the order of O(x**2*exp(1/x)) was 2, and the residue of
                # x**2*exp(1/x) at 0 was 0)
                for oi in oe.args:
                    if isinstance(oi, _Symbol):
                        return Integer(1)
                    if isinstance(oi, Pow):
                        syms = oi.atoms(_Symbol)
                        if len(syms) == 1:
                            v = next(iter(syms))
                            positive = oi.subs(v, Dummy('x', positive=True))
                            if isinstance(positive, Pow) and isinstance(positive.base, _Symbol) \
                                    and isinstance(positive.exp, Rational):
                                # (with its sign: O(log(x)/x) was of order 1,
                                # and series dropped the terms up to it)
                                return positive.exp
                if all(isinstance(oi.as_base_exp()[0], Log) or oi.is_number for oi in oe.args):
                    return Integer(0)
        raise NotImplementedError('not sure of order of %s' % (o,))

    # ------------------------------------------------------------------
    # simplification and algebra (SymPy's algorithms through the conversion)

    def simplify(self, ratio: float = 1.7, rational: Optional[bool] = False, inverse: bool = False,
                 doit: bool = True) -> Expr:
        """The expression simplified: :func:`sympy_extras.simplify.simplify.simplify`.

        Examples
        ========

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.functions import sin, cos
        >>> x = Symbol('x')
        >>> (sin(x)**2 + cos(x)**2).simplify()
        1
        """
        from sympy_extras.simplify.simplify import simplify
        return simplify(self, ratio=ratio, rational=rational, inverse=inverse, doit=doit)

    def factor(self, *gens: Symbol, deep: bool = False) -> Expr:
        """SymPy's ``factor``.

        Examples
        ========

        >>> from sympy_extras.core import Symbol
        >>> x = Symbol('x')
        >>> (x**2 + 2*x + 1).factor()
        (x + 1)**2
        """
        from sympy_extras.polys.polytools import factor
        return factor(self, *gens, deep=deep)

    def cancel(self, *gens: Expr) -> Expr:
        """The common factors of numerator and denominator removed
        (:func:`sympy_extras.polys.polytools.cancel`)."""
        from sympy_extras.polys.polytools import cancel
        return cancel(self, *gens)

    def apart(self, x: Optional[Symbol] = None) -> Expr:
        """The partial fraction decomposition
        (:func:`sympy_extras.polys.partfrac.apart`)."""
        from sympy_extras.polys.partfrac import apart
        return apart(self, x)

    @overload
    def collect(self, syms: Union[Symbol, Sequence[Symbol]], evaluate: Literal[True] = True) -> Expr: ...

    @overload
    def collect(self, syms: Union[Symbol, Sequence[Symbol]], evaluate: Literal[False]) -> dict[Expr, Expr]: ...

    def collect(self, syms: Union[Symbol, Sequence[Symbol]], evaluate: bool = True) -> Union[Expr, dict[Expr, Expr]]:
        """SymPy's ``collect``: the terms grouped by powers of ``syms``; with
        ``evaluate=False`` the coefficients of the powers as a dictionary
        (:func:`~sympy_extras.simplify.radsimp.collect_dict`).

        Examples
        ========

        >>> from sympy_extras.core import symbols
        >>> x, y = symbols('x y')
        >>> (x**2*y + x*y + x**2).collect(x), (x**2*y + x*y + x**2).collect(x, evaluate=False)
        (x**2*(y + 1) + x*y, {x**2: y + 1, x: y})
        """
        from sympy_extras.simplify.radsimp import collect, collect_dict
        if evaluate:
            return collect(self, syms)
        return collect_dict(self, syms)

    def together(self) -> Expr:
        """The fractions combined (:func:`sympy_extras.polys.rationaltools.together`)."""
        from sympy_extras.polys.rationaltools import together
        return together(self)

    def powsimp(self, deep: bool = False, combine: Literal['all', 'exp', 'base'] = 'all', force: bool = False) -> Expr:
        """Powers combined (:func:`sympy_extras.simplify.powsimp.powsimp`)."""
        from sympy_extras.simplify.powsimp import powsimp
        return powsimp(self, deep=deep, combine=combine, force=force)

    def radsimp(self) -> Expr:
        """The denominator rationalised (:func:`sympy_extras.simplify.radsimp.radsimp`)."""
        from sympy_extras.simplify.radsimp import radsimp
        return radsimp(self)

    def ratsimp(self) -> Expr:
        """A polynomial plus a proper fraction (:func:`sympy_extras.simplify.ratsimp.ratsimp`)."""
        from sympy_extras.simplify.ratsimp import ratsimp
        return ratsimp(self)

    def trigsimp(self) -> Expr:
        """Trigonometric simplification (:func:`sympy_extras.simplify.trigsimp.trigsimp`)."""
        from sympy_extras.simplify.trigsimp import trigsimp
        return trigsimp(self)

    def combsimp(self, generic: bool = False) -> Expr:
        """Combinatorial simplification (:func:`sympy_extras.simplify.gammasimp.combsimp`)."""
        from sympy_extras.simplify.gammasimp import combsimp
        return combsimp(self, generic)

    def gammasimp(self, generic: bool = False) -> Expr:
        """Gamma function simplification (:func:`sympy_extras.simplify.gammasimp.gammasimp`)."""
        from sympy_extras.simplify.gammasimp import gammasimp
        return gammasimp(self, generic)

    def nsimplify(self, constants: Sequence[Expr] = (), tolerance: Optional[float] = None, full: bool = False,
                  rational: Optional[bool] = None) -> Expr:
        """SymPy's ``nsimplify``: a float replaced by a simple exact number.

        Examples
        ========

        >>> from sympy_extras.core import Float
        >>> Float(0.5).nsimplify()
        1/2
        """
        from sympy_extras.simplify.simplify import nsimplify
        return nsimplify(self, tuple(constants), tolerance, full, rational)

    @evaluating
    def integrate(self, *args: IntegrationSpec) -> Expr:
        """SymPy's ``integrate``: the integrals in the variables in turn, by
        :func:`~sympy_extras.integrals.indefinite.indefinite_integral` and
        :func:`~sympy_extras.integrals.definite.definite_integral` (an
        unevaluated :class:`~sympy_extras.integrals.integral.Integral`
        when no antiderivative or value is found). An expression with
        wrapped foreign nodes is integrated by the foreign system.

        Examples
        ========

        >>> from sympy_extras.core import Symbol
        >>> x = Symbol('x')
        >>> (x**2).integrate(x), (x**2).integrate((x, 0, 1)), (1/(x + 1)).integrate(x)
        (x**3/3, 1/3, log(x + 1))
        """
        specs: list[Union[Symbol, tuple[Symbol, Expr, Expr]]] = []
        for a in args:
            specs.append((a[0], to_expr(a[1]), to_expr(a[2])) if isinstance(a, tuple) else a)
        if len(specs) == 1:
            native = _integrate_terms(self, specs[0])
            if native is not None:
                return native
        bounds = [b for spec in specs if isinstance(spec, tuple) for b in spec[1:]]
        if _has_foreign_node(self) or any(_has_foreign_node(b) for b in bounds):
            from .bridge import bridge
            return bridge().integrate(self, specs)
        if not specs:
            # SymPy integrates in the only free symbol
            free = sorted((s for s in self.free_symbols if isinstance(s, _symbol_class())), key=str)
            if len(free) != 1:
                raise ValueError("specify integration variables to integrate %s" % (self,))
            specs = [free[0]]
        from sympy_extras.integrals.definite import definite_integral
        from sympy_extras.integrals.indefinite import indefinite_integral
        result: Expr = self
        for spec in specs:
            if isinstance(spec, tuple):
                result = definite_integral(result, spec)
            else:
                result = indefinite_integral(result, spec)
        return result

    def as_poly(self, *gens: Symbol) -> Optional[PolyLike]:
        """The polynomial of the expression (the typed ``Poly`` of
        :mod:`sympy_extras.polys.polytools`), ``None`` when it is not a
        polynomial in ``gens`` (or in its own generators).

        Examples
        ========

        >>> from sympy_extras.core import Symbol
        >>> x = Symbol('x')
        >>> (x**2 + 1).as_poly(), (1/x).as_poly(x)
        (Poly(x**2 + 1, x, domain='ZZ'), None)
        """
        from sympy_extras.polys.polyerrors import GeneratorsNeeded, PolynomialError
        from sympy_extras.polys.polytools import Poly
        try:
            return Poly(self, *gens)
        except (PolynomialError, GeneratorsNeeded):
            return None

    def invert(self, g: ExprLike, *gens: Symbol) -> Expr:
        """SymPy's ``invert``: the inverse of ``self`` modulo ``g``. With
        several generators SymPy's ``DMP.invert`` raises ``ValueError``
        (no inverse modulo a polynomial in several variables); with one
        generator and other symbols, the inverse over the field of
        rational functions in them (:func:`_invert_with_parameters`).

        >>> from sympy_extras.core import symbols
        >>> x, y = symbols('x y')
        >>> (x + y).invert(x**2 + 1, x)
        -x/(y**2 + 1) + y/(y**2 + 1)
        """
        ge = to_expr(g)
        if not gens or (len(gens) == 1 and (self.free_symbols | ge.free_symbols) <= {gens[0]}):
            from sympy_extras.polys.polytools import invert
            return invert(self, g)
        if _has_foreign_node(self) or _has_foreign_node(ge):
            from .bridge import bridge
            return bridge().invert(self, ge, list(gens))
        if len(gens) > 1:
            # SymPy's DMP.invert
            raise ValueError('univariate polynomial expected')
        return _invert_with_parameters(self, ge, gens[0])

    # PORTED FROM SYMPY: sympy/core/expr.py:Expr.extract_branch_factor
    def extract_branch_factor(self, allow_half: bool = False) -> tuple[Expr, Expr]:
        """``(z, n)`` with ``self == z*exp_polar(2*pi*I*n)`` and the
        multiple of ``I*pi`` left in ``z`` in ``(-1, 1]`` (``[0, 1)`` and a
        half-integer ``n`` with ``allow_half``).

        Examples
        ========

        >>> from sympy_extras.core import Symbol, I, pi
        >>> from sympy_extras.functions import exp_polar
        >>> y = Symbol('y')
        >>> exp_polar(2*pi*I).extract_branch_factor(), exp_polar(-pi*I).extract_branch_factor()
        ((1, 1), (exp_polar(I*pi), -1))
        >>> exp_polar(5*pi*I + y).extract_branch_factor(), exp_polar(pi*I).extract_branch_factor(allow_half=True)
        ((exp_polar(y + I*pi), 2), (1, 1/2))
        """
        from sympy_extras.functions.elementary.exponential import ExpPolar, exp_polar
        from sympy_extras.functions.elementary.integers import ceiling
        from .add import Add, add
        from .mul import Mul, mul
        from .numbers import I, Integer, Rational, pi
        n: Expr = Integer(0)
        res: Expr = Integer(1)
        exps: list[Expr] = []
        for arg in (self.args if isinstance(self, Mul) else (self,)):
            assert isinstance(arg, Expr)
            if isinstance(arg, ExpPolar):
                exps.append(as_expr(arg.args[0]))
            else:
                res = res * arg
        piimult: Expr = Integer(0)
        extras: list[Expr] = []
        ipi = mul(pi, I)
        while exps:
            e = exps.pop()
            if isinstance(e, Add):
                exps += [as_expr(a) for a in e.args]
                continue
            if isinstance(e, Mul):
                coeff = e.as_coefficient(ipi)
                if coeff is not None:
                    piimult = piimult + coeff
                    continue
            extras.append(e)
        coefficient: Expr
        tail: tuple[Expr, ...]
        if piimult.is_number:
            coefficient, tail = piimult, ()
        else:
            # SymPy's as_coeff_add(*free_symbols): the terms free of them, and the others
            free = piimult.free_symbols
            terms = [as_expr(a) for a in piimult.args] if isinstance(piimult, Add) else [piimult]
            coefficient = add(*[t for t in terms if not (t.free_symbols & free)])
            tail = tuple(t for t in terms if t.free_symbols & free)
        # round down to the nearest multiple of 2
        branchfact = ceiling(coefficient / 2 - Rational(1, 2)) * 2
        n = n + branchfact / 2
        c = coefficient - branchfact
        if allow_half:
            nc = c.extract_additively(1)
            if nc is not None:
                n = n + Rational(1, 2)
                c = nc
        newexp = ipi * add(*((c,) + tail)) + add(*extras)
        if not (newexp.is_Number and newexp == 0):
            res = res * exp_polar(newexp)
        return res, n

    def rewrite(self, *args: Union[Basic, FunctionClass, type, str, Callable[..., Basic]], piecewise: bool = True
                ) -> Expr:
        """``Basic.rewrite``, whose result is an expression; a rewrite into
        a node which is not one (``Piecewise`` into ``ITE``) is
        ``Basic.rewrite(e, ITE)``.

        Examples
        ========

        >>> from sympy_extras.core import Basic, ITE, symbols
        >>> from sympy_extras.functions import piecewise
        >>> a, b, x = symbols('a b x')
        >>> Basic.rewrite(piecewise((a, x > 0), (b, True)), ITE)
        ITE(x > 0, a, b)
        """
        result = super().rewrite(*args, piecewise=piecewise)
        if not isinstance(result, Expr):
            raise TypeError('%s rewritten is %s, not an expression: use Basic.rewrite' % (self, result))
        return result

    def refine(self, assumption: RefineArg = True) -> Expr:
        return as_expr(super().refine(assumption))

    # ------------------------------------------------------------------
    # assumptions

    def _ask(self, name: str) -> Truth:
        cached = self._facts_cache
        if cached is None or 'numeric pending' in cached:
            # (whether the node commutes does not depend on its value: the sign of the value of a
            # numerical function is not looked for, assumptions.NUMERIC_PENDING marks the facts)
            from .assumptions import facts_of
            cached = facts_of(self, name != 'commutative')
        return cached.get(name)

    def _eval_facts(self) -> dict[str, bool]:
        """The facts of the node before their closure (the structural
        rules of :mod:`~sympy_extras.core.assumptions`); subclasses override it."""
        from .assumptions import constant_facts
        return constant_facts(self)

    @property
    def assumptions0(self) -> dict[str, bool]:
        """The known facts of the expression, with their consequences."""
        from .assumptions import facts_of
        return dict(facts_of(self))

    @property
    def is_number(self) -> bool:
        """Whether the expression is a constant made of numbers only."""
        from .assumptions import is_number
        return is_number(self)

    @property
    def is_commutative(self) -> Truth:
        if self._facts_cache is None and type(self) in COMMUTING_WITH_ARGS \
                and all(isinstance(a, Expr) and a.is_commutative is True for a in self.args):
            # (the facts state it: a product asks it of every factor, and
            # all the facts of a new exponential of a sum in radicals took
            # a third of the time of the expansion of a matrix exponential)
            return True
        return self._ask('commutative')

    @property
    def is_real(self) -> Truth:
        return self._ask('real')

    @property
    def is_extended_real(self) -> Truth:
        return self._ask('extended_real')

    @property
    def is_complex(self) -> Truth:
        return self._ask('complex')

    @property
    def is_imaginary(self) -> Truth:
        return self._ask('imaginary')

    @property
    def is_integer(self) -> Truth:
        return self._ask('integer')

    @property
    def is_noninteger(self) -> Truth:
        return self._ask('noninteger')

    @property
    def is_rational(self) -> Truth:
        return self._ask('rational')

    @property
    def is_irrational(self) -> Truth:
        return self._ask('irrational')

    @property
    def is_algebraic(self) -> Truth:
        return self._ask('algebraic')

    @property
    def is_transcendental(self) -> Truth:
        return self._ask('transcendental')

    @property
    def is_positive(self) -> Truth:
        return self._ask('positive')

    @property
    def is_negative(self) -> Truth:
        return self._ask('negative')

    @property
    def is_nonnegative(self) -> Truth:
        return self._ask('nonnegative')

    @property
    def is_nonpositive(self) -> Truth:
        return self._ask('nonpositive')

    @property
    def is_zero(self) -> Truth:
        return self._ask('zero')

    @property
    def is_nonzero(self) -> Truth:
        return self._ask('nonzero')

    @property
    def is_extended_positive(self) -> Truth:
        return self._ask('extended_positive')

    @property
    def is_extended_negative(self) -> Truth:
        return self._ask('extended_negative')

    @property
    def is_extended_nonnegative(self) -> Truth:
        return self._ask('extended_nonnegative')

    @property
    def is_extended_nonpositive(self) -> Truth:
        return self._ask('extended_nonpositive')

    @property
    def is_extended_nonzero(self) -> Truth:
        return self._ask('extended_nonzero')

    @property
    def is_even(self) -> Truth:
        return self._ask('even')

    @property
    def is_odd(self) -> Truth:
        return self._ask('odd')

    @property
    def is_prime(self) -> Truth:
        return self._ask('prime')

    @property
    def is_composite(self) -> Truth:
        return self._ask('composite')

    @property
    def is_finite(self) -> Truth:
        return self._ask('finite')

    @property
    def is_infinite(self) -> Truth:
        return self._ask('infinite')

    @property
    def is_hermitian(self) -> Truth:
        return self._ask('hermitian')

    @property
    def is_antihermitian(self) -> Truth:
        return self._ask('antihermitian')

    @property
    def is_polar(self) -> Truth:
        return self._ask('polar')


class AtomicExpr(Atom, Expr):
    """An expression which is a leaf: a number, a symbol, a constant."""

    __slots__ = ()

    def _compute_sort_key(self) -> SortKey:
        return (self.class_key(), self._sort_atom_args(), _one().sort_key(), Fraction(1))

    # PORTED FROM SYMPY: sympy/core/expr.py:AtomicExpr._eval_nseries
    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        return self

    # PORTED FROM SYMPY: sympy/core/expr.py:AtomicExpr._eval_is_meromorphic
    def _eval_is_meromorphic(self, x: Symbol, a: Expr) -> Optional[bool]:
        from .numbers import ComplexInfinity
        if isinstance(self, ComplexInfinity):
            return True  # zoo is not a Number in SymPy
        if not self.is_Number:
            return True
        return self.is_finite

    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        return self


# PORTED FROM SYMPY: sympy/core/expr.py:Expr.as_leading_term
@cacheit
def _as_leading_term(e: Expr, symbols: tuple[Symbol, ...], logx: Optional[Expr], cdir: Expr) -> Expr:
    """The leading term of ``e`` in the symbols, one after the other."""
    from .symbol import Symbol as _Symbol
    from sympy_extras.simplify.powsimp import powsimp
    if len(symbols) > 1:
        c = e
        for v in symbols:
            c = c.as_leading_term(v, logx=logx, cdir=cdir)
        return c
    if not symbols:
        return e
    x = symbols[0]
    if not isinstance(x, _Symbol):
        raise ValueError('expecting a Symbol but got %s' % (x,))
    if x not in e.free_symbols:
        return e
    obj = e._eval_as_leading_term(x, logx, cdir)
    return powsimp(obj, deep=True, combine='exp')


def _power_or_log(f: Basic) -> bool:
    """Whether the factor ``f`` of an order term is a number, a power of a
    symbol or a power of a logarithm (plus a number)."""
    from .add import Add
    from .mul import Mul
    from .power import Pow
    from .symbol import Symbol as _Symbol
    from sympy_extras.functions.elementary.exponential import Log
    if isinstance(f, Expr) and f.is_number:
        return True
    while isinstance(f, Pow):
        f = f.base
    if isinstance(f, Mul):
        return all(_power_or_log(a) for a in f.args)
    if isinstance(f, Add):  # (log(x) + 1)
        return f.has(Log) and all(a.is_number or isinstance(a, Log) or
                                  isinstance(a, Mul) and all(b.is_number or isinstance(b.as_base_exp()[0], Log)
                                                             for b in a.args) for a in f.args)
    return isinstance(f, (_Symbol, Log))


def _is_polynomial_like(e: Expr, syms: AbstractSet[Expr], kind: str) -> bool:
    """Whether ``e`` is built from the generators by sums, products and
    the powers of ``kind``; ``False`` for a function of the generators
    (SymPy's ``None`` for it became ``False`` when the function was
    multiplied by 2: sympy/sympy#31279, E10). A generator which is not a
    symbol is a variable: ``e`` is free of it only when it neither
    contains it nor shares its symbols (sympy/sympy#20583)."""
    from .add import Add
    from .mul import Mul
    from .numbers import Rational
    from .power import Pow
    if e in syms or _free_of_generators(e, syms):
        return True
    if isinstance(e, (Add, Mul)):
        return all(_is_polynomial_like(a, syms, kind) for a in e.args)
    if isinstance(e, Pow):
        exponent = e.exp
        if not _free_of_generators(exponent, syms):
            return False
        if not _is_polynomial_like(e.base, syms, kind):
            return False
        if kind == 'polynomial':
            return isinstance(exponent, Rational) and exponent.q == 1 and exponent.p >= 0
        if kind == 'rational':
            return isinstance(exponent, Rational) and exponent.q == 1
        return isinstance(exponent, Rational)
    return False


def _free_of_generators(e: Expr, syms: AbstractSet[Expr]) -> bool:
    """Whether ``e`` does not depend on the generators: the free symbols
    for a symbol, the subexpression and its symbols for another one."""
    from .symbol import Symbol
    free = e.free_symbols
    for g in syms:
        if isinstance(g, Symbol):
            if g in free:
                return False
        elif e.has(g) or free & g.free_symbols:
            return False
    return True


def _floor_div(a: Expr, b: Expr) -> Expr:
    """``a // b``, the floor of the exact quotient of two numbers (the
    quotient of floats was rounded first: ``Float(36)//Float(0.1)`` was
    360, with the remainder ``Float(36) % Float(0.1)`` of 359)."""
    from sympy_extras.functions.elementary.integers import floor
    from .mul import div
    from .numbers import Integer, Number
    from .parameters import global_parameters
    if isinstance(a, Number) and isinstance(b, Number) and global_parameters.evaluate:
        va, vb = a.exact_value(), b.exact_value()
        if va is not None and vb is not None and vb != 0:
            return Integer((va / vb).__floor__())
    return floor(div(a, b))


#: the facts a point chosen by _admissible_value respects (a symbol with
#: another true fact gets no point: prime, irrational, transcendental, ...)
_POINT_FACTS: Final[frozenset[str]] = frozenset({
    'commutative', 'complex', 'finite', 'integer', 'rational', 'real', 'extended_real', 'positive', 'negative',
    'nonnegative', 'nonpositive', 'nonzero', 'zero', 'extended_positive', 'extended_negative', 'extended_nonnegative',
    'extended_nonpositive', 'extended_nonzero', 'even', 'odd', 'algebraic', 'hermitian', 'imaginary', 'antihermitian',
    'polar'})


def _admissible_value(s: Symbol, i: int, variant: int = 0) -> Optional[Expr]:
    """A value of the symbol respecting its assumptions (an integer for an
    integer symbol, a signed rational for a real one, a complex number
    otherwise); ``variant`` 0, 1, 2 picks other signs, sizes and quadrants
    where the assumptions allow, 3 and 4 a positive and a negative number;
    ``None`` when a fact is not handled."""
    from .assumptions import facts_of
    from .numbers import I, Integer, Rational
    facts = facts_of(s)
    if any(v is True and k not in _POINT_FACTS for k, v in facts.items()):
        return None
    if facts.get('zero') is True:
        return Integer(0)
    negative = facts.get('negative') is True or facts.get('nonpositive') is True \
        or facts.get('extended_negative') is True or facts.get('extended_nonpositive') is True
    # a polar symbol takes positive real values among others (exp_polar is evaluated as exp)
    positive = facts.get('positive') is True or facts.get('nonnegative') is True \
        or facts.get('extended_positive') is True or facts.get('extended_nonnegative') is True \
        or facts.get('polar') is True
    # the sign is free unless an assumption fixes it
    sign = -1 if negative else 1 if positive else (1, -1, -1, 1, -1)[variant]
    # the second point is far (an imaginary part beyond pi: log(exp(x)) - x)
    scale = (1, 9, 1, 3, 2)[variant]
    if facts.get('integer') is True or facts.get('even') is True or facts.get('odd') is True:
        if facts.get('even') is True:
            return Integer(sign * scale * (4 + 2 * i))
        return Integer(sign * (scale * (3 + 2 * i) | 1))
    if facts.get('imaginary') is True or facts.get('antihermitian') is True:
        return Integer(sign) * Rational(scale * (7 + 2 * i), 11) * I
    if facts.get('real') is True or facts.get('extended_real') is True or facts.get('rational') is True \
            or negative or positive or facts.get('hermitian') is True:
        return Integer(sign) * Rational(scale * (7 + 3 * i), 11)
    quadrant = ((1, 1), (-1, -1), (-1, 1), (1, 0), (-1, 0))[variant]
    return Integer(quadrant[0]) * Rational(scale * (7 + 3 * i), 11) + Integer(quadrant[1]) * Rational(scale * (5 + i), 13) * I


def _native_zero_test_applies(e: Expr) -> bool:
    """Whether the native steps of SymPy's ``equals`` apply: not to the
    wrapped foreign objects, nor to the polar numbers (SymPy does not take
    ``exp_polar(0) - 1`` for zero, the native ``simplify`` would)."""
    from sympy_extras.functions.elementary.complexes import PolarLift
    from sympy_extras.functions.elementary.exponential import ExpPolar
    from .basic import preorder_traversal
    return not any(node._has_foreign_class() or isinstance(node, (ExpPolar, PolarLift))
                   for node in preorder_traversal(e))


def _preorder(e: Expr) -> list[Basic]:
    from .basic import preorder_traversal
    return list(preorder_traversal(e))


# PORTED FROM SYMPY: sympy/core/expr.py:Expr.equals (the steps for a difference with polar numbers)
def _native_polar_zero_test(diff: Expr) -> Optional[bool]:
    """SymPy's ``equals(0)`` of a difference with polar numbers
    (``exp_polar``, ``polar_lift``), which the native ``simplify`` would
    take for ordinary numbers: ``False`` when there is no sum or
    ``Mod`` (no cancellation), the factors decided one by one, ``False``
    when the difference depends on a symbol (a derivative which is never
    zero), ``None`` otherwise. SymPy answers ``None`` for a number with
    polar parts which does not evaluate away from zero (its
    ``minimal_polynomial`` does not take polar numbers: ``exp_polar(0) - 1``
    is not zero for it) and ``False`` for ``x*exp_polar(2*I*pi) - 1``."""
    from .add import Add
    from .mod import Mod
    from .symbol import Symbol as _Symbol
    if diff.is_zero is True:
        return True
    if not diff.has(Add, Mod) and not _has_unevaluated_operation(diff):
        return False
    factors = diff.as_coeff_mul()[1]
    if len(factors) > 1:
        decided = [f.equals(0) for f in factors]
        if None not in decided:
            return any(decided)
    symbols = sorted((s for s in diff.free_symbols if isinstance(s, _Symbol)), key=lambda s: s.name)
    if symbols and _polar_values_differ(diff, symbols):
        return False
    for s in symbols:
        if diff.diff(s).is_zero is False:
            return False
    return None


# PORTED FROM SYMPY: sympy/core/expr.py:Expr.is_constant (the values at 0 and at 1)
def _polar_values_differ(e: Expr, symbols: list[Symbol]) -> bool:
    """Whether the values of ``e`` with its symbols all ``0`` and all ``1``
    are shown different by ``equals`` (SymPy's first step of
    ``is_constant``, which decides ``sqrt(z)*exp_polar(3*I*pi/2) - 1``)."""
    from .numbers import Integer, NaN
    values: list[Expr] = []
    for k in (0, 1):
        try:
            at = e.subs({s: Integer(k) for s in symbols})
        except ZeroDivisionError:
            return False
        if not isinstance(at, Expr) or isinstance(at, NaN) or at.free_symbols:
            return False
        values.append(at)
    return values[1].equals(values[0]) is False


def _is_the_series(series: Expr, e: Expr) -> bool:
    """Whether the partial sum ``series`` is the whole series of ``e``,
    being equal to it, or for a root ``b**(p/q)`` by ``series**q ==
    b**p`` (the terms found fix the branch near the point). The identities
    which ``cancel`` does not see count too: the terms of ``sin(x)**2 +
    cos(x)**2`` and of ``sqrt(x**2 + 2*x + 1)`` did not end."""
    from .numbers import Integer, Rational
    from .power import Pow, pow
    if (series - e).cancel() == Integer(0):
        return True
    if isinstance(e, Pow) and isinstance(e.exp, Rational) and e.exp.q != 1:
        p, q = Integer(e.exp.p), Integer(e.exp.q)
        return (pow(series, q) - pow(e.base, p)).equals(0) is True
    return (series - e).equals(0) is True


def _has_unevaluated_operation(e: Expr) -> bool:
    """Whether ``e`` has a node which stands for a value to compute (a
    ``Sum``, a ``Product``, an ``Integral``, a ``Limit``, a ``Subs``, a
    derivative, ...): neither an atom, a sum, a product, a power nor a
    function of its arguments."""
    from .function import Application
    from .mul import Mul
    from .add import Add
    from .power import Pow
    return any(isinstance(node, Expr) and bool(node.args) and not isinstance(
        node, (Add, Mul, Pow, Application)) for node in _preorder(e))


# PORTED FROM SYMPY: sympy/core/expr.py:Expr.equals (the steps after the structural ones)
def _simplified_zero_test(diff: Expr) -> Optional[bool]:
    """SymPy's ``equals(0)`` of a difference by its simplified form:
    ``True`` when it simplifies to zero, ``False`` when the simplified
    form has no sum (nothing left to cancel), the factors decided one by
    one, and a number decided by its minimal polynomial; ``None`` for the
    rest of SymPy's steps (the random evaluations, the surds solved for),
    which are left to the caller."""
    from sympy_extras.polys.numberfields.minpoly import minimal_polynomial_coeffs
    from sympy_extras.polys.polyerrors import NotAlgebraic
    from sympy_extras.simplify.simplify import simplify
    from .add import Add
    from .exprtools import factor_terms
    from .mod import Mod
    d = as_expr(factor_terms(simplify(diff), radical=True))
    if d.is_zero is True:
        return True
    if not d.has(Add, Mod):
        # if there is no expanding to be done after simplifying then this
        # can't be a zero, except that a sum or an integral left as it is
        # may be one (Sum(x, (x, -2, 2)).equals(0) was False)
        if not _has_unevaluated_operation(d):
            return False
    factors = d.as_coeff_mul()[1]
    if len(factors) > 1:
        decided = [f.equals(0) for f in factors]
        if None not in decided:
            return any(decided)
    if d.is_number:
        try:
            return minimal_polynomial_coeffs(d) == [1, 0]
        except (NotAlgebraic, NotImplementedError):
            pass
    return None


# PORTED FROM SYMPY: sympy/core/expr.py:Expr.equals (the steps after the simplification)
def _remaining_zero_test(diff: Expr) -> Optional[bool]:
    """The rest of SymPy's ``equals(0)`` after the simplified form decided
    nothing: ``False`` for a difference which depends on its symbols (a
    derivative not zero) with a nonzero value where they are all zero
    (SymPy's ``is_constant(failing_number=True)``); for a number, the
    surds solved for (a surd ``s`` which solves ``diff = 0`` in ``s`` is
    the self-consistent zero, integer or other surd solutions show it is
    not) and the minimal polynomial; ``None`` otherwise."""
    from sympy_extras.polys.numberfields.minpoly import minimal_polynomial_coeffs
    from sympy_extras.polys.polyerrors import NotAlgebraic
    from .function import diff as derivative
    from .numbers import Integer, NaN
    if not diff.is_number:
        symbols = sorted((s for s in diff.free_symbols if isinstance(s, _symbol_class())), key=str)
        if any(not (lambda d: isinstance(d, Integer) and d.p == 0)(derivative(diff, w)) for w in symbols):
            try:
                at_zero = diff.subs({w: Integer(0) for w in symbols})
            except ZeroDivisionError:
                return None
            if isinstance(at_zero, Expr) and not isinstance(at_zero, NaN) and at_zero.is_number \
                    and _nonzero_at_a_point(at_zero):
                return False
        return None
    surd_zero = _surds_zero_test(diff)
    if surd_zero is not None:
        return surd_zero
    try:
        return minimal_polynomial_coeffs(diff) == [1, 0]
    except (NotAlgebraic, NotImplementedError, ValueError):
        return None


# PORTED FROM SYMPY: sympy/core/expr.py:Expr.equals (the surds solved for)
def _surds_zero_test(diff: Expr) -> Optional[bool]:
    """SymPy's self-consistency test of a number: each surd (an integer to
    a rational power), largest base first, solved for in ``diff = 0`` by
    the native ``solve``."""
    from fractions import Fraction
    from sympy_extras.simplify.simplify import nsimplify, simplify
    from sympy_extras.solvers.solvers import solve_equation
    from .numbers import Integer
    from .power import Pow
    from .symbol import Dummy
    surds = [p for p in _preorder(diff) if isinstance(p, Pow) and isinstance(p.base, Integer)]
    unique: list[Pow] = []
    for p in surds:
        if p not in unique:
            unique.append(p)
    def size(p: Pow) -> Fraction:
        base = p.base
        return -base.as_fraction() if isinstance(base, Integer) else Fraction(0)
    unique.sort(key=size)
    for surd in unique:
        d = Dummy('s')
        rule: dict[Basic, Basic] = {surd: d}
        equation = diff.xreplace(rule)
        if not isinstance(equation, Expr) or d not in equation.free_symbols:
            continue
        try:
            # (candidates, as SymPy's solve gives them: the surd is looked for among them)
            solutions = solve_equation(equation, d, cases=False)
        except (NotImplementedError, ValueError, TypeError, ZeroDivisionError):
            continue
        if not solutions:
            continue
        if surd in solutions:
            # the self-consistent result is present
            return True
        if all(isinstance(si, Integer) for si in solutions):
            # perfect powers are removed at instantiation: a surd is no integer
            return False
        if all(si.is_algebraic is False for si in solutions):
            # a surd is algebraic
            return False
        if any(si in unique for si in solutions):
            # different surds are not equal
            return False
        if any(nsimplify(surd - si).is_zero is True and simplify(surd - si).is_zero is True for si in solutions):
            return True
        if surd.is_real is True:
            if any(nsimplify(si, (surd,)) == surd and simplify(si) == surd for si in solutions):
                return True
    return None


# PORTED FROM SYMPY: sympy/core/expr.py:Expr.is_constant (the simplified derivatives)
def _constant_by_simplified_derivatives(e: Expr, wrt: list[Symbol]) -> Optional[bool]:
    """The rest of SymPy's ``is_constant`` after the values at points:
    ``True`` when the simplified expression is zero; ``False`` when a
    simplified derivative is not zero; otherwise not constant only where
    a denominator vanishes (SymPy's ``fuzzy_not(fuzzy_or(den.is_zero for
    den in denoms(self)))``)."""
    from sympy_extras.simplify.radsimp import denom
    from sympy_extras.simplify.simplify import simplify
    from .function import diff as derivative
    from .mul import Mul
    from .numbers import Integer
    expr = simplify(e)
    if expr.is_zero is True:
        return True
    for w in wrt:
        d = simplify(derivative(expr, w))
        if not (isinstance(d, Integer) and d.p == 0):
            return False
    zeros: list[Optional[bool]] = []
    for node in _preorder(e):
        if not isinstance(node, Expr):
            continue
        den = denom(node)
        if isinstance(den, Integer) and den.p == 1:
            continue
        for factor in (den.args if isinstance(den, Mul) else (den,)):
            if isinstance(factor, Expr):
                zeros.append(factor.is_zero)
    if any(z is True for z in zeros):
        return False
    if any(z is None for z in zeros):
        return None
    return True


def _nonzero_at_a_point(e: Expr) -> bool:
    """Whether ``e`` is shown not to be identically zero by its value at an
    admissible point of its symbols: a value well above the noise and the
    same at two precisions (a hidden zero gives noise that moves with the
    precision; SymPy's ``equals`` decides by random points likewise)."""
    import mpmath
    from .evalf import numeric_value
    from .symbol import Symbol as _Symbol
    symbols = sorted((f for f in e.free_symbols if isinstance(f, _Symbol)), key=lambda f: f.name)
    for variant in range(3 if symbols else 1):
        point: dict[Basic, Basic] = {}
        for i, s in enumerate(symbols):
            value = _admissible_value(s, i, variant)
            if value is None:
                return False
            point[s] = value
        try:
            at = e.xreplace(point) if point else e
        except TypeError:
            # (a symbol which cannot take a value: the variable of a
            # derivative, Derivative(f(x), x).equals(0) raised "a variable
            # and a count are expected", sympy/sympy#32181 PC2)
            return False
        if not isinstance(at, Expr):
            return False
        try:
            low, high = numeric_value(at, 60), numeric_value(at, 200)
        except (ZeroDivisionError, ValueError, OverflowError, TypeError):
            continue
        if low is None or high is None:
            continue
        size = abs(high)
        with working_precision(200):
            if size > mpmath.mpf('1e-30') and abs(low - high) < mpmath.mpf('1e-12') * size:
                return True
    return False


def _symbol_class() -> type:
    from .symbol import Symbol as _Symbol
    return _Symbol


def _value_at(e: Expr, point: dict[Basic, Basic]) -> Optional[mpmath.mpc]:
    """The value of ``e`` at the point when it is the same at 60 and 200 bits
    (``None`` when not evaluable or not stable)."""
    from .evalf import numeric_value
    at = e.xreplace(point) if point else e
    if not isinstance(at, Expr):
        return None
    try:
        low, high = numeric_value(at, 60), numeric_value(at, 200)
    except (ZeroDivisionError, ValueError, OverflowError, TypeError):
        return None
    if low is None or high is None:
        return None
    with working_precision(200):
        if abs(low - high) > mpmath.mpf('1e-12') * max(abs(high), mpmath.mpf(1)):
            return None
    return high


def _constant_natively(e: Expr, wrt: list[Symbol]) -> Optional[bool]:
    """``False`` when ``e`` takes two clearly different values at admissible
    points of ``wrt`` (the other symbols fixed); ``True`` when its
    derivatives in ``wrt`` are exactly zero; ``None`` otherwise."""
    from .function import diff
    from .numbers import Integer
    others = sorted((f for f in e.free_symbols if isinstance(f, _symbol_class()) and f not in wrt), key=str)
    fixed: dict[Basic, Basic] = {}
    for i, s in enumerate(others):
        value = _admissible_value(s, len(wrt) + i, 0)
        if value is None:
            break
        fixed[s] = value
    else:
        values: list[mpmath.mpc] = []
        # (the real points too: atan2(x, x), pi/4 or -3*pi/4 there, has no
        # value at the others and a zero derivative; it was constant)
        for variant in range(5):
            point = dict(fixed)
            usable = True
            for i, s in enumerate(wrt):
                value = _admissible_value(s, i, variant)
                if value is None:
                    usable = False
                    break
                point[s] = value
            if not usable:
                break
            found = _value_at(e, point)
            if found is not None:
                values.append(found)
        with working_precision(200):
            for v in values[1:]:
                if abs(v - values[0]) > mpmath.mpf('1e-20') * max(abs(v), abs(values[0]), mpmath.mpf(1)):
                    return False
    if all((lambda d: isinstance(d, Integer) and d.p == 0)(diff(e, w)) for w in wrt):
        return True
    return None



def _has_foreign_node(e: Expr) -> bool:
    """Whether ``e`` has a node wrapping an object, or applying a function,
    of a foreign system: only those go to the bridge."""
    return any(node._has_foreign_class() for node in _preorder(e))


# PORTED FROM SYMPY: sympy/polys/polytools.py:invert (one generator, the other symbols in the domain)
def _invert_with_parameters(f: Expr, g: Expr, x: Symbol) -> Expr:
    """The inverse of ``f`` modulo ``g`` as polynomials in ``x`` over the
    rational functions of the other symbols (SymPy's ``invert(f, g, x)``
    over ``ZZ(y)``, its ring domain made a field): the extended Euclidean
    algorithm with the coefficients cancelled; ``NotInvertible`` when the
    gcd is not a constant, ``PolynomialError`` when ``f`` or ``g`` is not
    a polynomial in ``x``."""
    from sympy_extras.polys.polyerrors import NotInvertible, PolynomialError
    from sympy_extras.polys.polytools import Poly, cancel
    from .add import add
    from .mul import mul
    from .numbers import Integer
    from .power import pow

    def coefficients(e: Expr) -> list[Expr]:
        try:
            p = Poly(e, x)
        except (PolynomialError, ValueError) as exc:
            raise PolynomialError("%s is not a polynomial in %s" % (e, x)) from exc
        out = [cancel(c) for c in reversed(p.all_coeffs())]
        while out and out[-1].is_zero is True:
            out.pop()
        return out

    def strip(p: list[Expr]) -> list[Expr]:
        q = [cancel(c) for c in p]
        while q and q[-1].is_zero is True:
            q.pop()
        return q

    def sub(p: list[Expr], q: list[Expr]) -> list[Expr]:
        n = max(len(p), len(q))
        return strip([(p[k] if k < len(p) else Integer(0)) - (q[k] if k < len(q) else Integer(0)) for k in range(n)])

    def mul_poly(p: list[Expr], q: list[Expr]) -> list[Expr]:
        if not p or not q:
            return []
        out: list[Expr] = [Integer(0)] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            for j, b in enumerate(q):
                out[i + j] = out[i + j] + a * b
        return strip(out)

    def divmod_poly(p: list[Expr], q: list[Expr]) -> tuple[list[Expr], list[Expr]]:
        r = list(p)
        quotient: list[Expr] = [Integer(0)] * max(len(p) - len(q) + 1, 1)
        lead = q[-1]
        while r and len(r) >= len(q):
            c = cancel(r[-1] / lead)
            k = len(r) - len(q)
            quotient[k] = c
            r = sub(r, [Integer(0)] * k + [c * b for b in q])
        return strip(quotient), r

    a, b = coefficients(f), coefficients(g)
    if not b:
        raise NotInvertible('zero divisor')
    # the extended Euclidean algorithm: s*f = r (mod g)
    r0, r1 = b, divmod_poly(a, b)[1]
    s0: list[Expr] = []
    s1: list[Expr] = [Integer(1)]
    if not r1:
        raise NotInvertible('zero divisor')
    while len(r1) > 1:
        q, r = divmod_poly(r0, r1)
        r0, r1 = r1, r
        s0, s1 = s1, sub(s0, mul_poly(q, s1))
        if not r1:
            raise NotInvertible('zero divisor')
    unit = r1[0]
    terms = [mul(cancel(c / unit), pow(x, Integer(k))) for k, c in enumerate(s1)]
    return add(*terms)


def _integrate_terms(e: Expr, spec: Union[Symbol, tuple[Symbol, Expr, Expr]]) -> Optional[Expr]:
    """The integral of a sum of terms ``c*x**n`` (``c`` free of ``x``, ``n``
    a rational number), term by term: ``x**(n + 1)/(n + 1)``, ``log(x)``
    for ``n = -1``; definite only without the logarithm. ``None`` for
    anything else (the foreign system integrates it)."""
    from fractions import Fraction
    from sympy_extras.functions.elementary.exponential import log
    from .add import Add, add
    from .function import expand
    from .mul import Mul
    from .numbers import Integer, Rational
    from .power import Pow
    x = spec[0] if isinstance(spec, tuple) else spec
    expanded = expand(e)
    pieces: list[Expr] = []
    logarithmic = False
    for term in (expanded.args if isinstance(expanded, Add) else (expanded,)):
        assert isinstance(term, Expr)
        c, dependent = term.as_independent(x, as_Add=False)
        n = Fraction(0)
        for f in (dependent.args if isinstance(dependent, Mul) else (dependent,)):
            if f == x:
                n += 1
            elif isinstance(f, Pow) and f.base == x and isinstance(f.exp, Rational):
                n += Fraction(f.exp.p, f.exp.q)
            elif not (isinstance(f, Integer) and f.p == 1):
                return None
        if n == -1:
            logarithmic = True
            pieces.append(c * log(x))
        else:
            m = Rational(n.numerator + n.denominator, n.denominator)
            pieces.append(c * x**m / m)
    antiderivative = add(*pieces)
    if not isinstance(spec, tuple):
        return antiderivative
    if logarithmic:
        return None
    _, lower, upper = spec
    return antiderivative.subs(x, upper) - antiderivative.subs(x, lower)


# The subclasses named in the annotations above. Their modules import this
# one (the cycle of the core), so they are imported once its classes exist;
# ``sympy_extras.core`` imports ``basic``, and so this module, first.
from .function import DiffSpec, FunctionClass  # noqa: E402
from .logic import Boolean  # noqa: E402
from .numbers import Number  # noqa: E402
from .symbol import Symbol  # noqa: E402
