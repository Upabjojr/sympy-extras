"""Conversion between this core and SymPy's.

``to_sympy`` builds the SymPy expression of a tree (evaluated by SymPy's
constructors, or with ``evaluate=False`` to keep the structure);
``from_sympy`` builds the tree of a SymPy expression. Functions of SymPy
which have no class here (``sin``, ``exp``, ``log``, ...) are represented
by :class:`~sympy_extras.core.function.AppliedSymPyFunction`, and any
other object of SymPy (``Integral``, ``Piecewise``, ``And``, a set, ...)
by :class:`SymPyExprNode`, :class:`SymPySetNode` or :class:`SymPyNode`, generic wrappers which
keep the SymPy class and the converted arguments, so that every
expression of SymPy has a tree here and the round trip is exact; symbols
keep the assumptions given to their constructor; floats keep their
binary value and precision. ``through_sympy(e, f)`` applies a function of
SymPy to a tree: the methods of ``Expr`` which are algorithms of other
packages of SymPy (``series``, ``simplify``, ``integrate``, ...) use it.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache, partial
from typing import Callable, Final, Mapping, Optional, Sequence, Union

import mpmath

from sympy_extras.core._precision import working_precision
import sympy
from sympy.core.basic import Basic as SymPyBasic
from sympy.core.expr import Expr as SymPyExpr
from sympy.core.function import AppliedUndef as SymPyAppliedUndef
from sympy.core.function import Function as SymPyFunctionClass
from sympy.core.function import UndefinedFunction as SymPyUndefinedFunction
from sympy.assumptions.assume import AppliedPredicate as SymPyAppliedPredicate
from sympy.assumptions.assume import Predicate as SymPyPredicate
from sympy.core.relational import Relational as SymPyRelational
from sympy.logic.boolalg import Boolean as SymPyBoolean
from sympy.concrete.expr_with_limits import ExprWithLimits
from sympy.functions.elementary.piecewise import ExprCondPair as SymPyExprCondPair
from sympy.polys.polyerrors import GeneratorsNeeded
from sympy.printing.precedence import precedence as sympy_str_precedence, precedence_traditional as sympy_precedence
from sympy.printing.pretty.pretty import PrettyPrinter as _SymPyPrettyPrinterBase
from sympy.printing.pretty.pretty_symbology import pretty_use_unicode
from sympy.printing.pretty.stringpict import prettyForm as SymPyPrettyForm

from sympy_extras.core.add import Add
from sympy_extras.core.assume import AppliedPredicate, Predicate
from sympy_extras.core.basic import Basic, ForeignPrint, NodePrinter, PrintSetting, ReplacementRule, SubsMapping
from sympy_extras.core.bridge import Bridge, RewriteTarget, register_bridge
from sympy_extras.core.containers import Dict, Tuple
from sympy_extras.core.assumptions import Facts, Truth
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import (_FUNCTION_RANKS, AppliedUndef, Application, DefinedFunction, Derivative, Function,
    FunctionClass, Lambda, Subs, UndefinedFunction, WildFunction)
from sympy_extras.core.kind import Kind, UndefinedKind
from sympy_extras.core.logic import ITE, And, Boolean, BooleanAtom, BooleanFunction, Equivalent, Implies, Not, Or, Xor, false, true
from sympy_extras.core.mod import Mod
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import (AlgebraicNumber, Catalan, CatalanType, ComplexInfinity, EulerGamma,
    EulerGammaType, Exp1, Float, GoldenRatio, GoldenRatioType, ImaginaryUnit, Infinity, Integer,
    NaN, NegativeInfinity, Number, Pi, Rational, TribonacciConstant, TribonacciConstantType, E, I, nan,
    fraction_to_mpf, number_from_fraction, oo, pi, zoo)
from sympy_extras.core.coreerrors import PoleError
from sympy_extras.core.order import Order
from sympy_extras.core.limits import Limit
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import Eq, Ge, Gt, Le, Lt, Ne, Relational
from sympy_extras.sets.sets import Set as NativeSet
from sympy_extras.core.sorting import ClassKey, CompareItem
from sympy_extras.core.symbol import Dummy, Symbol, Wild

__all__ = ['to_sympy', 'from_sympy', 'expr_from_sympy', 'sympy_expr', 'through_sympy', 'expr_through_sympy',
    'rewrite_targets', 'SymPyNode', 'SymPyExprNode', 'SymPyBooleanNode', 'SymPySetNode', 'SymPyFunction', 'AppliedSymPyFunction', 'apply_sympy',
    'sympy_facts', 'SymPyBridge']

#: the dummies already converted, so that a dummy bound in one place and
#: used in another stays one dummy on both sides
_dummies_from_sympy: dict[tuple[str, int], Dummy] = {}
_dummies_to_sympy: dict[tuple[str, int], sympy.Dummy] = {}
#: the objects of SymPy already converted (cleared when full, and by
#: ``clear_cache``)
#: (keyed by the class too: SymPy's Interval(-oo, oo) equals S.Reals, and
#: they are different nodes)
_from_sympy_cache: dict[tuple[type, SymPyBasic], Basic] = {}
_FROM_SYMPY_CACHE_SIZE = 20000
#: the SymPy forms of the nodes already converted, by identity of the node
#: (the node is kept with its form, so that its id is not reused)
_to_sympy_cache: dict[int, tuple[Basic, SymPyBasic]] = {}


class _ConversionCache:
    """The registration of the conversion cache with ``clear_cache``. The
    pairing of the dummies is not a cache but their identity, and is kept:
    emptied, a dummy converted before (the ``x`` of a module-level pattern
    excluding it) and after would become two SymPy dummies, and the patterns
    of a face would stop agreeing with their native ones."""

    def clear(self) -> None:
        _from_sympy_cache.clear()
        _to_sympy_cache.clear()

_RELATIONAL_TO_SYMPY: dict[type[Relational], type[SymPyRelational]] = {
    Eq: sympy.Eq, Ne: sympy.Ne, Lt: sympy.Lt, Le: sympy.Le, Gt: sympy.Gt, Ge: sympy.Ge}
_RELATIONAL_FROM_SYMPY: dict[type[SymPyRelational], type[Relational]] = {
    sympy.Eq: Eq, sympy.Ne: Ne, sympy.Lt: Lt, sympy.Le: Le, sympy.Gt: Gt, sympy.Ge: Ge}
_LOGIC_TO_SYMPY: dict[type[BooleanFunction], Callable[..., SymPyBasic]] = {
    And: sympy.And, Or: sympy.Or, Not: sympy.Not, Xor: sympy.Xor, Implies: sympy.Implies,
    Equivalent: sympy.Equivalent, ITE: sympy.ITE}
#: the predicates of SymPy's ``Q`` by name
_SYMPY_PREDICATES: dict[str, SymPyPredicate] = {
    'algebraic': sympy.Q.algebraic, 'antihermitian': sympy.Q.antihermitian, 'commutative': sympy.Q.commutative,
    'complex': sympy.Q.complex, 'complex_elements': sympy.Q.complex_elements, 'composite': sympy.Q.composite,
    'diagonal': sympy.Q.diagonal, 'eq': sympy.Q.eq, 'even': sympy.Q.even,
    'extended_negative': sympy.Q.extended_negative, 'extended_nonnegative': sympy.Q.extended_nonnegative,
    'extended_nonpositive': sympy.Q.extended_nonpositive, 'extended_nonzero': sympy.Q.extended_nonzero,
    'extended_positive': sympy.Q.extended_positive, 'extended_real': sympy.Q.extended_real,
    'finite': sympy.Q.finite, 'fullrank': sympy.Q.fullrank, 'ge': sympy.Q.ge, 'gt': sympy.Q.gt,
    'hermitian': sympy.Q.hermitian, 'imaginary': sympy.Q.imaginary, 'infinite': sympy.Q.infinite,
    'integer': sympy.Q.integer, 'integer_elements': sympy.Q.integer_elements, 'invertible': sympy.Q.invertible,
    'irrational': sympy.Q.irrational, 'is_true': sympy.Q.is_true, 'le': sympy.Q.le,
    'lower_triangular': sympy.Q.lower_triangular, 'lt': sympy.Q.lt, 'ne': sympy.Q.ne,
    'negative': sympy.Q.negative, 'negative_infinite': sympy.Q.negative_infinite,
    'noninteger': sympy.Q.noninteger, 'nonnegative': sympy.Q.nonnegative, 'nonpositive': sympy.Q.nonpositive,
    'nonzero': sympy.Q.nonzero, 'normal': sympy.Q.normal, 'odd': sympy.Q.odd, 'orthogonal': sympy.Q.orthogonal,
    'positive': sympy.Q.positive, 'positive_definite': sympy.Q.positive_definite,
    'positive_infinite': sympy.Q.positive_infinite, 'prime': sympy.Q.prime, 'rational': sympy.Q.rational,
    'real': sympy.Q.real, 'real_elements': sympy.Q.real_elements, 'singular': sympy.Q.singular,
    'square': sympy.Q.square, 'symmetric': sympy.Q.symmetric, 'transcendental': sympy.Q.transcendental,
    'triangular': sympy.Q.triangular, 'unit_triangular': sympy.Q.unit_triangular, 'unitary': sympy.Q.unitary,
    'upper_triangular': sympy.Q.upper_triangular, 'zero': sympy.Q.zero}
_LOGIC_FROM_SYMPY: dict[type[SymPyBasic], type[BooleanFunction]] = {
    sympy.And: And, sympy.Or: Or, sympy.Not: Not, sympy.Xor: Xor, sympy.Implies: Implies,
    sympy.Equivalent: Equivalent, sympy.ITE: ITE}


#: SymPy's precedences (sympy.printing.precedence.PRECEDENCE) as the names
#: of the bindings of sympy_extras.printing.framework, tightest first
_PRECEDENCE_BINDINGS: tuple[tuple[int, str], ...] = (
    (1000, 'ATOM'), (100, 'NOT'), (70, 'APPLICATION'), (60, 'POWER'), (50, 'PRODUCT'), (40, 'SUM'), (35, 'RELATION'),
    (30, 'AND'), (20, 'OR'), (10, 'IMPLICATION'))
#: the bindings of SymPy's prettyForm (ATOM, FUNC, DIV, POW, MUL, ADD, NEG, OPEN)
_PRETTY_BINDINGS: tuple[str, ...] = ('ATOM', 'APPLICATION', 'FRACTION', 'POWER', 'PRODUCT', 'SUM', 'NEGATION', 'LOWEST')
#: the settings of sympy_extras.printing which SymPy's printers take too
_SYMPY_LATEX_SETTINGS: frozenset[str] = frozenset({
    'fold_frac_powers', 'fold_func_brackets', 'fold_short_frac', 'inv_trig_style', 'itex', 'ln_notation',
    'long_frac_ratio', 'mat_delim', 'mat_str', 'mul_symbol', 'order', 'root_notation', 'imaginary_unit', 'gothic_re_im',
    'decimal_separator', 'parenthesize_super', 'min', 'max', 'diff_operator'})
_SYMPY_PRETTY_SETTINGS: frozenset[str] = frozenset({'order', 'root_notation', 'use_unicode_sqrt_char', 'imaginary_unit'})


def _checked_atom(atom: Optional[SymPyBasic], args: tuple[Basic, ...]) -> Optional[SymPyBasic]:
    """The object of SymPy a wrapper keeps as it is: one without
    arguments, which its class does not rebuild from them."""
    if atom is not None and (args or atom.args):
        raise ValueError("only an object of SymPy without arguments is kept as an atom, got %s" % (atom,))
    return atom


def _latex_by_sympy(wrapped: SymPyBasic, settings: Mapping[str, PrintSetting]) -> ForeignPrint:
    """SymPy's own LaTeX of ``wrapped`` (``A^{T}``, ``\\operatorname{tr}\\left(A \\right)``, ``K\\left(x\\right)``)
    with the settings SymPy's printer shares with ours; the binding from
    the precedence by which SymPy's LaTeX printer brackets."""
    taken = {name: value for name, value in settings.items() if name in _SYMPY_LATEX_SETTINGS}
    text = str(sympy.latex(wrapped, mode='plain', **taken))
    level = sympy_precedence(wrapped)
    binding = 'LOWEST'
    for threshold, name in _PRECEDENCE_BINDINGS:
        if level >= threshold:
            binding = name
            break
    return ForeignPrint([text], 0, binding)


def _pretty_by_sympy(wrapped: SymPyBasic, settings: Mapping[str, PrintSetting]) -> ForeignPrint:
    """SymPy's own picture of ``wrapped``, with the binding its
    ``prettyForm`` carries."""
    taken: dict[str, PrintSetting] = {name: value for name, value in settings.items()
                                      if name in _SYMPY_PRETTY_SETTINGS}
    use_unicode = settings.get('use_unicode') is True
    taken['use_unicode'] = use_unicode
    taken['wrap_line'] = False
    previous = pretty_use_unicode(use_unicode)
    try:
        form: object = _SymPyPrettyPrinterBase(taken)._print(wrapped)
    finally:
        pretty_use_unicode(previous)
    if not isinstance(form, SymPyPrettyForm):
        raise TypeError("SymPy's pretty printer returned %r" % (form,))
    level, baseline = form.binding, form.baseline
    binding = 'LOWEST'
    if isinstance(level, int) and 0 <= level < len(_PRETTY_BINDINGS):
        binding = _PRETTY_BINDINGS[level]
    return ForeignPrint([str(row) for row in form.picture], baseline if isinstance(baseline, int) else 0, binding)


class _SymPyNodeMixin:
    """The behaviour shared by the generic wrappers of SymPy objects.

    An object of SymPy **without arguments** (``Str('A')``, the name of
    a ``MatrixSymbol``; a ``Permutation``, whose data is not in its
    ``args``) is kept as it is (``atom``): its class does not rebuild it
    from no arguments, and two such objects of one class differ.

    >>> import sympy
    >>> from sympy_extras.core import srepr
    >>> from sympy_extras.interop import from_sympy, to_sympy
    >>> A, B = (from_sympy(sympy.MatrixSymbol(name, 2, 2)) for name in 'AB')
    >>> A.args, A == B, srepr(A)
    ((A, 2, 2), False, "MatrixSymbol(Str('A'), Integer(2), Integer(2))")
    >>> A.func(*A.args) == A, to_sympy(A.args[0])
    (True, A)
    """

    def _is_foreign_node(self) -> bool:
        return True

    __slots__ = ()

    _sympy_class: type[SymPyBasic]
    _node_args: tuple[Basic, ...]
    _sympy_atom: Optional[SymPyBasic]

    @property
    def args(self) -> tuple[Basic, ...]:
        return self._node_args

    @property
    def sympy_class(self) -> type[SymPyBasic]:
        """The class of SymPy of the wrapped object."""
        return self._sympy_class

    @property
    def name(self) -> str:
        return self._sympy_class.__name__

    def _hashable_content(self) -> tuple[Basic, ...]:
        if self._sympy_atom is not None:
            # (the content of an atom of SymPy is in its srepr: Str('A') is not Str('B'))
            return (Symbol(self._sympy_class.__name__), Symbol(sympy.srepr(self._sympy_atom)))
        return (Symbol(self._sympy_class.__name__),) + self._node_args

    def _compare_name(self) -> str:
        return self._sympy_class.__name__

    def _compare_content(self) -> tuple[CompareItem, ...]:
        if self._sympy_atom is not None:
            return (sympy.srepr(self._sympy_atom),)
        return tuple(a.compare_key() for a in self._node_args)

    def _rebuilt(self, args: Sequence[Basic]) -> SymPyBasic:
        """The object of SymPy of the class of the node with the
        arguments ``args``."""
        if self._sympy_atom is not None and not args:
            return self._sympy_atom
        return self._sympy_class(*[to_sympy(a) for a in args])

    def _sympy(self) -> SymPyBasic:
        return self._rebuilt(self._node_args)

    def _sympystr(self, printer: NodePrinter) -> str:
        return sympy.sstr(self._sympy())

    def _srepr_name(self) -> Optional[str]:
        return self._sympy_class.__name__

    def _srepr_atom(self) -> Optional[str]:
        if self._sympy_atom is not None:
            return str(sympy.srepr(self._sympy_atom))
        return None

    def _foreign_precedence(self) -> Optional[int]:
        # (UnevaluatedExpr(x + 1)**2 was printed x + 1**2: SymPy writes the wrapper as its content)
        return int(sympy_str_precedence(self._sympy()))

    def _foreign_latex(self, settings: Mapping[str, PrintSetting]) -> Optional[ForeignPrint]:
        return _latex_by_sympy(self._sympy(), settings)

    def _foreign_pretty(self, settings: Mapping[str, PrintSetting]) -> Optional[ForeignPrint]:
        return _pretty_by_sympy(self._sympy(), settings)


class SymPyNode(_SymPyNodeMixin, Basic):
    """A wrapper of an object of SymPy which is not an expression (a
    set, ...): the class of SymPy and the converted arguments.

    Examples
    ========

    >>> import sympy
    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.interop import from_sympy, to_sympy
    >>> x = sympy.Symbol('x')
    >>> t = from_sympy(sympy.Poly(x**2 + 1, x))
    >>> type(t).__name__, t.args, to_sympy(t) == sympy.Poly(x**2 + 1, x)
    ('SymPyNode', (x**2 + 1, x), True)
    """

    __slots__ = ('_sympy_class', '_node_args', '_sympy_atom')

    def __init__(self, sympy_class: type[SymPyBasic], *args: Basic, atom: Optional[SymPyBasic] = None) -> None:
        self._sympy_class: type[SymPyBasic] = sympy_class
        self._node_args: tuple[Basic, ...] = args
        self._sympy_atom: Optional[SymPyBasic] = _checked_atom(atom, args)
        Basic.__init__(self)

    @property
    def func(self) -> Callable[..., Basic]:
        return partial(SymPyNode, self._sympy_class, atom=self._sympy_atom)

    @classmethod
    def class_key(cls) -> ClassKey:
        return (5, 0, 'SymPyNode')

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        return from_sympy(self._rebuilt(args))

    def doit(self) -> Basic:
        return from_sympy(self._sympy().doit())


class SymPySetNode(_SymPyNodeMixin, NativeSet):
    """A wrapper of a set of SymPy with no class here (a ``Range``, a
    ``ComplexRegion``, ...): the class of SymPy and the converted
    arguments; the memberships, the emptiness and the bounds are SymPy's.

    Examples
    ========

    >>> import sympy
    >>> from sympy_extras.core import Integer
    >>> from sympy_extras.interop import from_sympy, to_sympy
    >>> x = sympy.Symbol('x')
    >>> t = from_sympy(sympy.Range(0, 5))
    >>> t, type(t).__name__, t.contains(Integer(3)), t.contains(Integer(7)), t.inf, t.is_finite_set
    (Range(0, 5, 1), 'SymPySetNode', True, False, 0, True)
    >>> to_sympy(t) == sympy.Range(0, 5)
    True
    """

    __slots__ = ('_sympy_class', '_node_args', '_sympy_atom')

    def __init__(self, sympy_class: type[SymPyBasic], *args: Basic, atom: Optional[SymPyBasic] = None) -> None:
        self._sympy_class: type[SymPyBasic] = sympy_class
        self._node_args: tuple[Basic, ...] = args
        self._sympy_atom: Optional[SymPyBasic] = _checked_atom(atom, args)
        Basic.__init__(self)

    @property
    def func(self) -> Callable[..., Basic]:
        return partial(SymPySetNode, self._sympy_class, atom=self._sympy_atom)

    @classmethod
    def class_key(cls) -> ClassKey:
        return (5, 0, 'SymPySetNode')

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        return from_sympy(self._rebuilt(args))

    def doit(self) -> Basic:
        return from_sympy(self._sympy().doit())

    def _sympy_set(self) -> sympy.Set:
        s = self._sympy()
        if not isinstance(s, sympy.Set):
            raise TypeError("%s is not a set of SymPy" % (s,))
        return s

    def _contains(self, other: Expr) -> Optional[Boolean]:
        found = from_sympy(self._sympy_set().contains(to_sympy(other)))
        if isinstance(found, Boolean) and not isinstance(found, SymPyBooleanNode):
            return found
        return None

    # (the two fuzzy properties are undecided where SymPy raises: the
    # is_finite_set of Range(x, y) raised ValueError('Invalid method for
    # symbolic Range'), and is_subset and Union.is_finite_set with it,
    # sympy/sympy#32183 TF6)
    @property
    def is_empty(self) -> Truth:
        try:
            value = self._sympy_set().is_empty
        except (ValueError, TypeError):
            return None
        return value if isinstance(value, bool) else None

    @property
    def is_finite_set(self) -> Truth:
        try:
            value = self._sympy_set().is_finite_set
        except (ValueError, TypeError):
            return None
        return value if isinstance(value, bool) else None

    def _inf(self) -> Expr:
        return expr_from_sympy(self._sympy_set().inf)

    def _sup(self) -> Expr:
        return expr_from_sympy(self._sympy_set().sup)


class SymPyBooleanNode(_SymPyNodeMixin, Boolean):
    """A wrapper of a Boolean of SymPy with no class here (an unevaluated
    ``Nand``, ...): the class of SymPy and the converted arguments.

    Examples
    ========

    >>> import sympy
    >>> from sympy_extras.interop import from_sympy, to_sympy
    >>> x = sympy.Symbol('x')
    >>> t = from_sympy(sympy.Nand(x > 0, x < 1, evaluate=False))
    >>> type(t).__name__, to_sympy(t ^ (from_sympy(x) > 0))
    ('SymPyBooleanNode', (x > 0) ^ Nand(x > 0, x < 1))
    """

    __slots__ = ('_sympy_class', '_node_args', '_sympy_atom')

    def __init__(self, sympy_class: type[SymPyBasic], *args: Basic, atom: Optional[SymPyBasic] = None) -> None:
        self._sympy_class: type[SymPyBasic] = sympy_class
        self._node_args: tuple[Basic, ...] = args
        self._sympy_atom: Optional[SymPyBasic] = _checked_atom(atom, args)
        Basic.__init__(self)

    @property
    def func(self) -> Callable[..., Basic]:
        return partial(SymPyBooleanNode, self._sympy_class, atom=self._sympy_atom)

    @classmethod
    def class_key(cls) -> ClassKey:
        return (5, 0, 'SymPyBooleanNode')

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        return from_sympy(self._rebuilt(args))

    def doit(self) -> Basic:
        return from_sympy(self._sympy().doit())


class SymPyExprNode(_SymPyNodeMixin, Expr):
    """A wrapper of an expression of SymPy with no class here (an
    ``Integral``, a ``Sum``, a ``Piecewise``, ...): ``doit`` evaluates
    it with SymPy, the assumptions are SymPy's.

    Examples
    ========

    >>> import sympy
    >>> from sympy_extras.core import Symbol
    >>> x = Symbol('x')
    >>> i = (x**2).integrate()
    >>> i
    x**3/3
    >>> sx = sympy.Symbol('x')
    >>> w = from_sympy(sympy.Integral(1/sx, (sx, 1, sympy.Symbol('t', positive=True))))
    >>> w, type(w).__name__, w.doit()
    (Integral(1/x, (x, 1, t)), 'SymPyExprNode', log(t))
    """

    __slots__ = ('_sympy_class', '_node_args', '_sympy_atom')

    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        """SymPy's leading term of the wrapped expression (when its class
        has a rule of its own), else the node."""
        found = leading_term_node_through_sympy(self, x, logx, cdir)
        return self if found is None else found

    def __init__(self, sympy_class: type[SymPyBasic], *args: Basic, atom: Optional[SymPyBasic] = None) -> None:
        self._sympy_class: type[SymPyBasic] = sympy_class
        self._node_args: tuple[Basic, ...] = args
        self._sympy_atom: Optional[SymPyBasic] = _checked_atom(atom, args)
        Basic.__init__(self)

    @property
    def func(self) -> Callable[..., Basic]:
        return partial(SymPyExprNode, self._sympy_class, atom=self._sympy_atom)

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        # a root of a polynomial (CRootOf, not ported) has SymPy's value,
        # so that the sums and the signs of the core containing it have one
        if not issubclass(self._sympy_class, sympy.ComplexRootOf):
            return None
        return _sympy_numeric(self, int(mpmath.mp.dps) + 5)

    @classmethod
    def class_key(cls) -> ClassKey:
        return (4, 2, 'SymPyExprNode')

    @property
    def free_symbols(self) -> set[Symbol]:
        # the symbols proper: SymPy also lists the matrix symbols and the indexed objects of an expression
        # (MatrixSymbol('A', 2, 2).free_symbols is {A}), which are not symbols of the core (this raised TypeError)
        return {_symbol(s) for s in self._sympy().free_symbols if isinstance(s, sympy.Symbol)}

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        return from_sympy(self._rebuilt(args))

    def _subs(self, old: Basic, new: Basic) -> Basic:
        # the variable of the polynomial of a CRootOf is bound: the root
        # is a number, which no substitution changes
        if issubclass(self._sympy_class, sympy.ComplexRootOf) and self != old:
            return self
        # the variables of an integral, a sum or a product are bound: SymPy's
        # subs (Integral(f(r), r).subs(r, g) is Integral(f(r), (r, g)); the
        # limits rebuilt with the variable replaced, ((g,),), were invalid)
        if issubclass(self._sympy_class, ExprWithLimits) and self != old:
            return from_sympy(self._sympy().subs(to_sympy(old), to_sympy(new)))
        return Expr._subs(self, old, new)

    def _xreplace(self, rule: ReplacementRule) -> Basic:
        if issubclass(self._sympy_class, sympy.ComplexRootOf) and self not in rule:
            return self
        return Expr._xreplace(self, rule)

    def _xreplace_evaluated(self, rule: ReplacementRule) -> Basic:
        if issubclass(self._sympy_class, sympy.ComplexRootOf) and self not in rule:
            return self
        return Expr._xreplace_evaluated(self, rule)

    def doit(self) -> Expr:
        return expr_from_sympy(self._sympy().doit())

    def _eval_derivative_node(self, s: Symbol) -> Optional[Expr]:
        # the derivative of a wrapped expression is SymPy's: the derivative
        # of Integral(f, x) by x is f, which the native linear ODE solvers
        # need for the solutions with unevaluated quadratures (it was the
        # unevaluated Derivative(Integral(f, x), x))
        return expr_through_sympy(self, lambda node: sympy.diff(node, to_sympy(s)))

    def evalf(self, n: int = 15, subs: Optional[SubsMapping] = None) -> Expr:
        node: Expr = self
        if subs:
            node = as_expr(self.subs(subs))
        s = node._sympy() if isinstance(node, SymPyExprNode) else to_sympy(node)
        if not isinstance(s, SymPyExpr):
            raise TypeError("an expression is expected")
        return expr_from_sympy(s.evalf(n))

    def _eval_facts(self) -> dict[str, bool]:
        return sympy_facts(self)

    def _eval_factor_terms(self, radical: bool, clear: bool, fraction: bool, sign: bool) -> Optional[Basic]:
        # SymPy's handling of its own objects (the content of an Integral is taken out)
        return through_sympy(self, lambda e: sympy.factor_terms(sympy_expr(e), radical=radical, clear=clear,
                                                                 fraction=fraction, sign=sign))


def to_sympy(e: Basic, evaluate: bool = True) -> SymPyBasic:
    """The SymPy expression of ``e``.

    Examples
    ========

    >>> import sympy
    >>> from sympy_extras.core import symbols, Add
    >>> from sympy_extras.interop import to_sympy
    >>> x = symbols('x')
    >>> s = to_sympy(x**2 + 1)
    >>> s, type(s).__module__
    (x**2 + 1, 'sympy.core.add')
    >>> to_sympy(Add(x, x)), to_sympy(Add(x, x), evaluate=False)
    (2*x, x + x)
    """
    if evaluate:
        found = _to_sympy_cache.get(id(e))
        if found is not None and found[0] is e:
            return found[1]
        converted = _to_sympy(e, True)
        _remember(e, converted)
        return converted
    return _to_sympy(e, False)


def _remember(e: Basic, converted: SymPyBasic) -> None:
    if len(_to_sympy_cache) >= _FROM_SYMPY_CACHE_SIZE:
        _to_sympy_cache.clear()
    _to_sympy_cache[id(e)] = (e, converted)


def _to_sympy(e: Basic, evaluate: bool) -> SymPyBasic:
    """The conversion itself; ``to_sympy`` caches the evaluated form on
    the node, so that the methods forwarded to SymPy convert a node once."""
    if isinstance(e, Wild):
        return sympy.Wild(e.name, exclude=[to_sympy(x) for x in e.exclude],
                          properties=[_property_on_sympy(p) for p in e.properties], **e.given_assumptions)
    if isinstance(e, Dummy):
        key = (e.name, e.dummy_index)
        if key not in _dummies_to_sympy:
            converted = sympy.Dummy(e.name, **e.given_assumptions)
            _dummies_to_sympy[key] = converted
            # and back to the same dummy (not a new one)
            index = converted._hashable_content()[-1]
            _dummies_from_sympy[(e.name, int(index) if isinstance(index, int) else hash(index))] = e
        return _dummies_to_sympy[key]
    if isinstance(e, Symbol):
        return sympy.Symbol(e.name, **e.given_assumptions)
    if isinstance(e, WildFunction):
        return sympy.WildFunction(e.name) if e.nargs is None else sympy.WildFunction(e.name, nargs=tuple(sorted(e.nargs)))
    if isinstance(e, Rational):
        return sympy.Rational(e.p, e.q)
    if isinstance(e, Float):
        value = e.as_fraction()
        if value == 0:
            # SymPy's Float(mpf(0)) is the Integer 0 (sympy-extras#25)
            return sympy.Float(0, precision=e.precision)
        with working_precision(e.precision):
            return sympy.Float(fraction_to_mpf(value), precision=e.precision)
    if isinstance(e, Pi):
        return sympy.pi
    if isinstance(e, Exp1):
        return sympy.E
    if isinstance(e, EulerGammaType):
        return sympy.EulerGamma
    if isinstance(e, CatalanType):
        return sympy.Catalan
    if isinstance(e, GoldenRatioType):
        return sympy.GoldenRatio
    if isinstance(e, TribonacciConstantType):
        return sympy.TribonacciConstant
    if isinstance(e, ImaginaryUnit):
        return sympy.I
    if isinstance(e, Infinity):
        return sympy.oo
    if isinstance(e, NegativeInfinity):
        return -sympy.oo
    if isinstance(e, ComplexInfinity):
        return sympy.zoo
    if isinstance(e, NaN):
        return sympy.nan
    if isinstance(e, BooleanAtom):
        return sympy.true if bool(e) else sympy.false
    if isinstance(e, AlgebraicNumber):
        alias = None if e.alias is None else e.alias.name
        return sympy.AlgebraicNumber(to_sympy(e.root), [to_sympy(c) for c in e.coeffs()], alias=alias)
    if isinstance(e, (SymPyNode, SymPyExprNode, SymPyBooleanNode, SymPySetNode)):
        return e._sympy()
    from sympy_extras.functions.elementary.piecewise import ExprCondPair, Piecewise
    if isinstance(e, Piecewise):
        return sympy.Piecewise(*[(to_sympy(p.expr, evaluate), to_sympy(p.cond, evaluate)) for p in e.args],
                               evaluate=evaluate)
    from sympy_extras.functions.special.hyper import Hyper, MeijerG
    if isinstance(e, Hyper):
        return sympy.hyper([to_sympy(a, evaluate) for a in e.ap], [to_sympy(b, evaluate) for b in e.bq],
                           to_sympy(e.argument, evaluate))
    if isinstance(e, MeijerG):
        return sympy.meijerg([to_sympy(a, evaluate) for a in e.an], [to_sympy(a, evaluate) for a in e.aother],
                             [to_sympy(b, evaluate) for b in e.bm], [to_sympy(b, evaluate) for b in e.bother],
                             to_sympy(e.argument, evaluate))
    if isinstance(e, ExprCondPair):
        return SymPyExprCondPair(to_sympy(e.expr, evaluate), to_sympy(e.cond, evaluate))
    from sympy_extras.solvers.isolation import TranscendentalRoot
    if isinstance(e, TranscendentalRoot):
        from sympy_extras.solvers.isolation_sympy import sympy_root
        return sympy_root(e)
    from sympy_extras.polys.cad.indexedroot import IndexedRoot
    if isinstance(e, IndexedRoot):
        from sympy_extras.polys.cad.indexedroot_sympy import sympy_indexed_root
        return sympy_indexed_root(e)
    from sympy_extras.polys.complexrootof import ComplexRootOf
    if isinstance(e, ComplexRootOf):
        if not e.has_rational_coefficients:
            # SymPy's CRootOf refuses algebraic coefficients: the root of
            # its minimal polynomial, the same number
            minimal, index = e.polynomial_root()
            return sympy.CRootOf(_sympy_expr(to_sympy(minimal.as_expr())), _sympy_expr(to_sympy(e.variable)), index)
        # SymPy's constructor on the stored polynomial and index (the
        # canonical node of an irreducible factor gives the same node)
        return sympy.CRootOf(_sympy_expr(to_sympy(e.expr)), _sympy_expr(to_sympy(e.variable)), e.index)
    from sympy_extras.polys.rootoftools import RootSum
    if isinstance(e, RootSum):
        # SymPy's constructor on the stored polynomial (an irreducible
        # factor, already preprocessed) and function gives the same node
        return sympy.RootSum(sympy.Poly(to_sympy(e.expr), to_sympy(e.variable)),
                             sympy.Lambda(tuple(to_sympy(v) for v in e.fun.variables), to_sympy(e.fun.expr, evaluate)))
    series = _series_to_sympy(e, evaluate)
    if series is not None:
        return series
    from sympy_extras.integrals.risch.risch import NonElementaryIntegral
    if isinstance(e, NonElementaryIntegral):
        from sympy_extras.integrals.risch.risch_sympy import NonElementaryIntegral as SymPyNonElementaryIntegral
        return SymPyNonElementaryIntegral(to_sympy(e.function, evaluate), to_sympy(e.variable))
    from sympy_extras.integrals.integral import Integral as NativeIntegral
    if isinstance(e, NativeIntegral):
        if e.bounds is None:
            return sympy.Integral(to_sympy(e.function, evaluate), to_sympy(e.variable))
        return sympy.Integral(to_sympy(e.function, evaluate),
                              (to_sympy(e.variable), to_sympy(e.bounds[0], evaluate), to_sympy(e.bounds[1], evaluate)))
    args = [to_sympy(a, evaluate) for a in e.args]
    if isinstance(e, Add):
        return sympy.Add(*[_sympy_expr(a) for a in args], evaluate=evaluate)
    if isinstance(e, Mul):
        if evaluate and len(args) == 2 and isinstance(e.args[0], Number) and isinstance(e.args[1], Add):
            # the undistributed product 2*(x + 2*y) of factor_terms stays one in SymPy
            return sympy.Mul(*[_sympy_expr(a) for a in args], evaluate=False)
        return sympy.Mul(*[_sympy_expr(a) for a in args], evaluate=evaluate)
    if isinstance(e, Pow):
        return sympy.Pow(*[_sympy_expr(a) for a in args], evaluate=evaluate)
    if isinstance(e, Mod):
        return sympy.Mod(*[_sympy_expr(a) for a in args], evaluate=evaluate)
    if isinstance(e, AppliedUndef):
        nargs = e.function.nargs
        if nargs is not None:
            # (the numbers of arguments too: the round trip lost them, and f(x) of Function('f', nargs=1)
            # came back as the application of another function)
            return sympy.Function(e.name, nargs=tuple(sorted(nargs)), **e.function.assumptions)(*args)
        return sympy.Function(e.name, **e.function.assumptions)(*args)
    if isinstance(e, AppliedSymPyFunction):
        return e.sympy_class(*args, evaluate=evaluate)
    if isinstance(e, DefinedFunction) and type(e).variadic:
        from sympy_extras.functions.elementary.miscellaneous import Max, Min
        if isinstance(e, Max):
            return sympy.Max(*args, evaluate=evaluate)
        if isinstance(e, Min):
            return sympy.Min(*args, evaluate=evaluate)
    from sympy_extras.functions.combinatorial.numbers import Motzkin
    if isinstance(e, Motzkin):
        # SymPy's motzkin(n) is the Motzkin number of n - 1
        return sympy.motzkin(_sympy_expr(args[0]) + 1, evaluate=evaluate)
    if isinstance(e, DefinedFunction):
        sympy_class = _native_to_sympy().get(type(e))
        if sympy_class is None:
            raise TypeError('no SymPy counterpart of %s' % (e.function_name,))
        if sympy_class in (sympy.betainc, sympy.betainc_regularized):
            return sympy_class(*args)  # their __new__ takes no evaluate (they never evaluate)
        if evaluate:
            # SymPy's constructor would rewrite the node by rules which are wrong for these arguments (see
            # _sympy_unsound_eval): the node which the rules here keep stays, the value they give is converted
            native = _native_value(e)
            if native is e:
                return sympy_class(*args, evaluate=False)
            if native is not None:
                return to_sympy(native)
        return sympy_class(*args, evaluate=evaluate)
    if isinstance(e, Derivative):
        counts = [(to_sympy(s), to_sympy(n)) for s, n in e.variable_orders]
        return sympy.Derivative(args[0], *counts)
    if isinstance(e, Subs):
        mixed = [v for i, v in enumerate(e.variables) if any(v in p.free_symbols for p in e.point[:i])]
        if mixed:
            # (SymPy puts the points in one after the other, a Subs here all at once)
            renamed = e._rename_bound({v: Dummy(v.name, **dict(v._given)) for v in mixed})
            return to_sympy(renamed)
        return sympy.Subs(args[0], tuple(to_sympy(v) for v in e.variables), tuple(to_sympy(p) for p in e.point))
    if isinstance(e, Order):
        limits = [(to_sympy(v), to_sympy(p)) for v, p in zip(e.variables, e.point)]
        return sympy.Order(args[0], *limits)
    if isinstance(e, Limit):
        return sympy.Limit(args[0], to_sympy(e.variable), to_sympy(e.point), e.direction)
    from sympy_extras.concrete.expr_with_limits import Product, Sum
    if isinstance(e, (Sum, Product)):
        sympy_limits = [sympy.Tuple(*[to_sympy(b) for b in lim]) for lim in e.limits]
        if isinstance(e, Sum):
            return sympy.Sum(args[0], *sympy_limits)
        return sympy.Product(args[0], *sympy_limits)
    if isinstance(e, AccumBounds):
        return sympy.AccumBounds(args[0], args[1])
    if isinstance(e, Lambda):
        return sympy.Lambda(tuple(to_sympy(v) for v in e.variables), to_sympy(e.expr, evaluate))
    if isinstance(e, Tuple):
        return sympy.Tuple(*args)
    from sympy_extras.sets import sets as native_sets
    if isinstance(e, native_sets.Set) or isinstance(e, native_sets.Contains):
        return _set_to_sympy(e, args, evaluate)
    if isinstance(e, Dict):
        return sympy.Dict({to_sympy(k): to_sympy(v) for k, v in e.items()})
    if isinstance(e, Relational):
        return _RELATIONAL_TO_SYMPY[type(e)](*args, evaluate=evaluate)
    if isinstance(e, BooleanFunction):
        return _LOGIC_TO_SYMPY[type(e)](*args, evaluate=evaluate)
    if isinstance(e, Predicate):
        return _sympy_predicate(e)
    if isinstance(e, AppliedPredicate):
        return _sympy_predicate(e.function)(*[to_sympy(a, evaluate) for a in e.arguments])
    from sympy_extras.assumptions.quantifiers import Quantifier
    if isinstance(e, Quantifier):
        from sympy_extras.assumptions.quantifiers_sympy import sympy_quantifier
        return sympy_quantifier(e)
    raise TypeError("cannot convert %s to SymPy" % (e,))


@lru_cache(maxsize=None)
def _sympy_unsound_eval() -> frozenset[type[DefinedFunction]]:
    """The classes whose SymPy constructor evaluates nodes wrongly at
    arguments where the rules here keep the node (sympy-extras#25):
    reflections ``f(n, -x) = (-1)**n*f(n, x)`` for a degree ``n`` not known
    to be an integer (``chebyshevt(n + 1/2, -x)``, ``jacobi(n, a, b, -x)``,
    ``gegenbauer(n, a, -x)``), the value 0 or 1 at a negative or
    noninteger degree (``gegenbauer(-3/2, x, -6/5)``, ``jacobi(1/2, 3, 0,
    x)``, ``assoc_laguerre(1/2, 1, -x)``), ``oo`` at infinity for a degree
    which may be 0 (``legendre(n, oo)``), ``zoo`` at -1 (``gegenbauer(n,
    2, -1)``), a ``TypeError`` (``chebyshevu(-1/2, x)``); the reflection
    of the order of ``Ynm`` and the conjugate of ``Ynm`` for an order which
    is not an integer (``Ynm(1, -1/2, 1, 1)``); ``zoo`` for ``binomial(-2,
    k)`` where ``k`` may be an integer; a ``ValueError`` for the symbolic
    index of ``Coeff``; a ``TypeError`` for ``principal_branch`` at a
    number whose argument SymPy compares with nan."""
    from sympy_extras.functions.combinatorial.factorials import Binomial
    from sympy_extras.functions.elementary.complexes import PrincipalBranch
    from sympy_extras.functions.special import polynomials as op, spherical_harmonics as shm
    from sympy_extras.series.formal import Coeff
    return frozenset([op.Legendre, op.ChebyshevT, op.ChebyshevU, op.Hermite, op.HermiteProb, op.Laguerre,
                      op.AssocLaguerre, op.Gegenbauer, op.Jacobi, op.AssocLegendre, shm.YnmNode, shm.ZnmNode, Coeff,
                      Binomial, PrincipalBranch])


def _native_value(e: DefinedFunction) -> Optional[Basic]:
    """For a node of a class of :func:`_sympy_unsound_eval` (or the
    conjugate of one: SymPy's ``conjugate`` applies their rules of
    conjugation, wrong at the same arguments), ``e`` itself if its own
    rules keep it, else the value they give; ``None`` for the other nodes
    (and when the rules raise), which SymPy evaluates."""
    from sympy_extras.functions.elementary.complexes import Conjugate
    unsound = _sympy_unsound_eval()
    if not (type(e) in unsound or (isinstance(e, Conjugate) and type(e.args[0]) in unsound)):
        return None
    try:
        value = type(e).eval(*[as_expr(a) for a in e.args])
    except (ValueError, TypeError):
        return None
    return e if value is None else value


def _series_to_sympy(e: Basic, evaluate: bool) -> Optional[SymPyBasic]:
    """The SymPy counterparts of the native sequences and series
    (:mod:`sympy_extras.series.sequences`, ``formal``, ``fourier``);
    ``None`` for the other nodes."""
    from sympy_extras.series import sequences as seq
    from sympy_extras.series.series_class import SeriesBase
    if not isinstance(e, (seq.SeqBase, SeriesBase)):
        return None
    from sympy.series.formal import (FormalPowerSeries as SymPyFPS, FormalPowerSeriesCompose as SymPyFPSCompose,
                                     FormalPowerSeriesInverse as SymPyFPSInverse,
                                     FormalPowerSeriesProduct as SymPyFPSProduct)
    from sympy.series.fourier import FiniteFourierSeries as SymPyFiniteFourier, FourierSeries as SymPyFourier
    from sympy_extras.series import formal, fourier
    if isinstance(e, seq.EmptySequence):
        return sympy.S.EmptySequence
    if isinstance(e, (seq.SeqFormula, seq.SeqPer)):
        limits = sympy.Tuple(*[to_sympy(a) for a in e.limits.args])
        if isinstance(e, seq.SeqFormula):
            return sympy.SeqFormula(to_sympy(e.formula, evaluate), limits)
        return sympy.SeqPer(sympy.Tuple(*[to_sympy(a, evaluate) for a in e.periodical]), limits)
    if isinstance(e, seq.RecursiveSeq):
        from sympy.series.sequences import RecursiveSeq as SymPyRecursiveSeq
        return SymPyRecursiveSeq(to_sympy(e.args[0], evaluate), to_sympy(e.yn), to_sympy(e.n),
                                 [to_sympy(a, evaluate) for a in e.initial.args], to_sympy(e.start))
    if isinstance(e, (seq.SeqAdd, seq.SeqMul)):
        parts = [to_sympy(a, evaluate) for a in e.sequences]
        return sympy.SeqAdd(*parts) if isinstance(e, seq.SeqAdd) else sympy.SeqMul(*parts)
    if isinstance(e, formal.FormalPowerSeries):
        return SymPyFPS(to_sympy(e.function, evaluate), to_sympy(e.x), to_sympy(e.x0),
                                              to_sympy(e.direction),
                                              sympy.Tuple(to_sympy(e.ak, evaluate), to_sympy(e.xk, evaluate),
                                                          to_sympy(e.ind, evaluate)))
    if isinstance(e, formal.FormalPowerSeriesProduct):
        return SymPyFPSProduct(to_sympy(e.ffps, evaluate), to_sympy(e.gfps, evaluate))
    if isinstance(e, formal.FormalPowerSeriesCompose):
        return SymPyFPSCompose(to_sympy(e.ffps, evaluate), to_sympy(e.gfps, evaluate))
    if isinstance(e, formal.FormalPowerSeriesInverse):
        return SymPyFPSInverse(to_sympy(e.ffps, evaluate))
    limits = sympy.Tuple(*[to_sympy(a) for a in e.args[1].args])
    if isinstance(e, fourier.FourierSeries):
        return SymPyFourier(to_sympy(e.function, evaluate), limits,
                                           sympy.Tuple(to_sympy(e.a0, evaluate), to_sympy(e.an, evaluate),
                                                       to_sympy(e.bn, evaluate)))
    if isinstance(e, fourier.FiniteFourierSeries):
        an = sympy.Dict({to_sympy(k): to_sympy(v, evaluate) for k, v in e.an.items()})
        bn = sympy.Dict({to_sympy(k): to_sympy(v, evaluate) for k, v in e.bn.items()})
        return SymPyFiniteFourier(to_sympy(e.function, evaluate), limits,
                                                 sympy.Tuple(to_sympy(e.a0, evaluate), an, bn))
    return None


def _sympy_predicate(p: Predicate) -> SymPyPredicate:
    if p._defined and p.name in _SYMPY_PREDICATES:
        return _SYMPY_PREDICATES[p.name]
    return SymPyPredicate(p.name)


def _property_on_sympy(p: Callable[[Basic], bool]) -> Callable[[SymPyBasic], bool]:
    return lambda s: p(from_sympy(s))


def _property_on_core(p: Callable[[SymPyBasic], bool]) -> Callable[[Basic], bool]:
    return lambda b: bool(p(to_sympy(b)))


def sympy_expr(e: SymPyBasic) -> SymPyExpr:
    """``e``, which must be a SymPy ``Expr`` (narrowing at the boundary)."""
    if not isinstance(e, SymPyExpr):
        raise TypeError("a SymPy expression is expected, got %s" % (e,))
    return e


_sympy_expr = sympy_expr


def _symbol_assumptions(s: sympy.Symbol) -> dict[str, bool]:
    """The assumptions of a SymPy symbol among the predicates known here
    (SymPy's ``assumptions0`` is the closure of the given ones; two symbols
    with the same closure are the same symbol, in SymPy and here)."""
    from sympy_extras.core.assumptions import PREDICATES, minimal_generators
    facts = s.assumptions0
    known = {str(k): bool(v) for k, v in facts.items() if str(k) in PREDICATES and v is not None}
    return minimal_generators(known)


def from_sympy(e: Union[SymPyBasic, int]) -> Basic:
    """The tree of a SymPy expression.

    Examples
    ========

    >>> import sympy
    >>> from sympy_extras.core import srepr
    >>> from sympy_extras.interop import from_sympy
    >>> x = sympy.Symbol('x')
    >>> t = from_sympy(sympy.sin(x)**2 + 1)
    >>> t, srepr(t)
    (sin(x)**2 + 1, "Add(Pow(sin(Symbol('x')), Integer(2)), Integer(1))")
    >>> srepr(from_sympy(sympy.Symbol('p', positive=True)))
    Symbol('p', positive=True)
    >>> from_sympy(sympy.Symbol('p', positive=True)).is_positive
    True

    SymPy's ``FiniteSet`` takes elements of any kind; the native finite
    sets hold one kind each (expressions, tuples or sets), so that a SymPy
    finite set of several kinds is the union of a native set of each kind,
    as :func:`~sympy_extras.sets.sets.finite_set` builds it, and
    :func:`to_sympy` makes it one ``FiniteSet`` again:

    >>> from sympy_extras.interop import to_sympy
    >>> s = from_sympy(sympy.FiniteSet(1, sympy.Tuple(1, 2)))
    >>> s, to_sympy(s, evaluate=False)
    (Union({1}, {(1, 2)}), {1, (1, 2)})
    """
    if isinstance(e, int):
        return Integer(e)
    if not isinstance(e, SymPyBasic):
        # (a mutable Matrix is not hashable: the cache below raised "unhashable type")
        hint = ': convert its immutable form, M.as_immutable()' if isinstance(e, sympy.MatrixBase) else ''
        raise TypeError("cannot convert %s from SymPy, which is not a Basic%s" % (type(e).__name__, hint))
    key = (type(e), e)
    cached = _from_sympy_cache.get(key)
    if cached is not None:
        return cached
    converted = _from_sympy(e)
    if len(_from_sympy_cache) >= _FROM_SYMPY_CACHE_SIZE:
        _from_sympy_cache.clear()
    _from_sympy_cache[key] = converted
    if id(converted) not in _to_sympy_cache and not isinstance(e, sympy.Float):
        _remember(converted, e)  # the round trip is exact
    return converted


def _from_sympy(e: SymPyBasic) -> Basic:
    """The conversion itself; ``from_sympy`` caches the results."""
    if isinstance(e, sympy.Wild):
        # SymPy keeps exclude and properties as the last two entries of the
        # hashable content (they are set dynamically on the instance)
        content = e._hashable_content()
        exclude = [from_sympy(x) for x in content[-2] if isinstance(x, SymPyBasic)]
        properties = [_property_on_core(p) for p in content[-1] if callable(p)]
        return Wild(e.name, exclude=exclude, properties=properties, **_symbol_assumptions(e))
    if isinstance(e, sympy.Dummy):
        index = e._hashable_content()[-1]  # SymPy keeps the index last
        key = (e.name, int(index) if isinstance(index, int) else hash(index))
        if key not in _dummies_from_sympy:
            dummy = Dummy(e.name, **_symbol_assumptions(e))
            _dummies_from_sympy[key] = dummy
            _dummies_to_sympy[(dummy.name, dummy.dummy_index)] = e
        return _dummies_from_sympy[key]
    if isinstance(e, sympy.Symbol):
        return Symbol(e.name, **_symbol_assumptions(e))
    if isinstance(e, sympy.WildFunction):
        nargs = e.nargs
        if isinstance(nargs, sympy.FiniteSet):
            return WildFunction(e.name, [int(n) for n in nargs.args if isinstance(n, sympy.Integer)])
        return WildFunction(e.name)
    if isinstance(e, sympy.Integer):
        return Integer(int(e.p))
    if isinstance(e, sympy.Rational):
        return Rational(int(e.p), int(e.q))
    if isinstance(e, sympy.Float):
        sign, man, exp, _ = e._mpf_
        value = number_from_fraction(_dyadic(int(sign), int(man), int(exp)))
        return Float(value, precision=int(e._prec))
    if isinstance(e, sympy.AlgebraicNumber):
        root, coeffs = e.args[0], e.args[1]
        alias = str(e.args[2]) if len(e.args) > 2 else None
        if not isinstance(coeffs, sympy.Tuple):
            raise TypeError("cannot convert %s" % (e,))
        return AlgebraicNumber(_expr(root), [_expr(c) for c in coeffs.args], alias=alias)
    if e is sympy.pi:
        return pi
    if e is sympy.E:
        return E
    if e is sympy.EulerGamma:
        return EulerGamma
    if e is sympy.Catalan:
        return Catalan
    if e is sympy.GoldenRatio:
        return GoldenRatio
    if e is sympy.TribonacciConstant:
        return TribonacciConstant
    if e is sympy.I:
        return I
    if e is sympy.oo:
        return oo
    if e is -sympy.oo:
        return NegativeInfinity()
    if e is sympy.zoo:
        return zoo
    if e is sympy.nan:
        return nan
    if e is sympy.true:
        return true
    if e is sympy.false:
        return false
    if isinstance(e, sympy.Add):
        return Add(*_canonical_order([_expr(a) for a in e.args], commutative=True))
    if isinstance(e, sympy.Mul):
        return Mul(*_canonical_order([_expr(a) for a in e.args], commutative=False))
    if isinstance(e, sympy.Pow):
        return Pow(_expr(e.base), _expr(e.exp))
    if isinstance(e, sympy.Mod):
        return Mod(_expr(e.args[0]), _expr(e.args[1]))
    if isinstance(e, SymPyAppliedUndef):
        f = e.func
        if not isinstance(f, SymPyUndefinedFunction):
            raise TypeError("cannot convert %s" % (e,))
        from sympy_extras.core.assumptions import PREDICATES, minimal_generators
        # (SymPy keeps the consequences of the assumptions given: the generators of them, as for the symbols)
        assumptions = minimal_generators({str(k): bool(v) for k, v in f._kwargs.items()
                                          if str(k) in PREDICATES and v is not None})
        nargs = f.nargs
        arities = [int(n) for n in nargs.args if isinstance(n, sympy.Integer)] \
            if isinstance(nargs, sympy.FiniteSet) else None
        return Function(f.__name__, arities, **assumptions)(*[_expr(a) for a in e.args])
    if isinstance(e, sympy.Derivative):
        if not all(isinstance(s, sympy.Symbol) for s, _ in e.variable_count):
            return _derivative_by_expressions(e)
        counts = [(_symbol(s), _expr(n)) for s, n in e.variable_count]
        return Derivative(_expr(e.expr), *counts)
    if isinstance(e, sympy.Subs):
        return Subs(_expr(e.expr), tuple(_symbol(v) for v in e.variables), tuple(_expr(p) for p in e.point))
    if isinstance(e, sympy.Order):
        limits = [(_symbol(v), _expr(p)) for v, p in zip(e.variables, e.point)]
        return Order(_expr(e.expr), *limits)
    if isinstance(e, sympy.Limit):
        return Limit(_expr(e.args[0]), _symbol(e.args[1]), _expr(e.args[2]), str(e.args[3]))
    if isinstance(e, (sympy.Sum, sympy.Product)) and all(len(lim) == 3 and isinstance(lim[0], sympy.Symbol)
                                                          for lim in e.limits):
        from sympy_extras.concrete.expr_with_limits import Product, Sum
        native_limits = [Tuple(_symbol(lim[0]), _expr(lim[1]), _expr(lim[2])) for lim in e.limits]
        native_class = Sum if isinstance(e, sympy.Sum) else Product
        return native_class(_expr(e.function), *native_limits)
    if isinstance(e, sympy.AccumBounds):
        return AccumBounds(_expr(e.args[0]), _expr(e.args[1]))
    if isinstance(e, sympy.Lambda):
        return Lambda(tuple(_symbol(v) for v in e.variables), _expr(e.expr))
    if isinstance(e, sympy.Dict):
        return Dict(*[(from_sympy(k), from_sympy(v)) for k, v in e.items()])
    if isinstance(e, sympy.Tuple):
        return Tuple(*[from_sympy(a) for a in e.args])
    if isinstance(e, (sympy.Set, sympy.Contains)):
        return _set_from_sympy(e)
    if isinstance(e, SymPyRelational):
        for sympy_class, cls in _RELATIONAL_FROM_SYMPY.items():
            if isinstance(e, sympy_class):
                return cls(_expr(e.lhs), _expr(e.rhs))
        raise TypeError("cannot convert the relation %s" % (e,))
    for sympy_logic, logic_class in _LOGIC_FROM_SYMPY.items():
        if isinstance(e, sympy_logic):
            return logic_class(*[_boolean(a) for a in e.args])
    if isinstance(e, SymPyAppliedPredicate):
        return AppliedPredicate(_predicate(e.function), *[from_sympy(a) for a in e.arguments])
    if isinstance(e, SymPyPredicate):
        return _predicate(e)
    if isinstance(e, sympy.hyper):
        from sympy_extras.functions.special.hyper import Hyper
        return Hyper([_expr(a) for a in e.ap], [_expr(b) for b in e.bq], _expr(e.argument))
    if isinstance(e, sympy.meijerg):
        from sympy_extras.functions.special.hyper import MeijerG
        return MeijerG([_expr(a) for a in e.an], [_expr(a) for a in e.aother], [_expr(b) for b in e.bm],
                       [_expr(b) for b in e.bother], _expr(e.argument))
    if isinstance(e, sympy.Piecewise):
        from sympy_extras.functions.elementary.piecewise import ExprCondPair, Piecewise
        return Piecewise(*[ExprCondPair(_expr(pair.args[0]), _boolean(pair.args[1])) for pair in e.args])
    if isinstance(e, (sympy.Max, sympy.Min)) and all(isinstance(a, SymPyExpr) for a in e.args):
        from sympy_extras.functions.elementary.miscellaneous import Max, Min
        lattice = Max if isinstance(e, sympy.Max) else Min
        return lattice(*[_expr(a) for a in e.args])
    from sympy_extras.polys.cad.indexedroot_sympy import IndexedRoot as SymPyIndexedRoot, native_indexed_root
    if isinstance(e, SymPyIndexedRoot):
        return native_indexed_root(e)
    if isinstance(e, sympy.ComplexRootOf):
        from sympy_extras.polys.complexrootof import ComplexRootOf
        polynomial, index = e.args
        converted = from_sympy(polynomial)
        if not isinstance(converted, Expr) or not isinstance(index, sympy.Integer):
            raise TypeError("cannot convert %s" % (e,))
        return ComplexRootOf(converted, int(index))
    from sympy_extras.integrals.risch.risch_sympy import NonElementaryIntegral as SymPyNonElementaryIntegral
    if isinstance(e, SymPyNonElementaryIntegral) and len(e.limits) == 1 and len(e.limits[0]) == 1:
        from sympy_extras.integrals.risch.risch import NonElementaryIntegral
        function, variable = from_sympy(e.function), from_sympy(e.limits[0][0])
        if not (isinstance(function, Expr) and isinstance(variable, Symbol)):
            raise TypeError("cannot convert %s" % (e,))
        return NonElementaryIntegral(function, variable)
    if isinstance(e, sympy.RootSum):
        from sympy_extras.polys.rootoftools import RootSum
        # SymPy's arguments: the expression of the polynomial, the
        # function and the generator
        polynomial, fun, gen = (from_sympy(a) for a in e.args)
        if not (isinstance(polynomial, Expr) and isinstance(fun, Lambda) and isinstance(gen, Symbol)):
            raise TypeError("cannot convert %s" % (e,))
        return RootSum(polynomial, fun, gen)
    if isinstance(e, SymPyFunctionClass) and all(isinstance(a, SymPyExpr) for a in e.args):
        cls = type(e)
        native = _sympy_to_native().get(cls)
        if native is not None:
            return native(*[_expr(a) for a in e.args])
        return AppliedSymPyFunction(cls, *[_expr(a) for a in e.args])
    from sympy_extras.assumptions.quantifiers_sympy import Quantifier as SymPyQuantifier, native_quantifier
    if isinstance(e, SymPyQuantifier):
        return native_quantifier(e)
    from sympy_extras.solvers.isolation_sympy import TranscendentalRoot as SymPyTranscendentalRoot, native_root
    if isinstance(e, SymPyTranscendentalRoot):
        return native_root(e)
    # an object without arguments is kept as it is: its class does not rebuild it from none (Str('A'), a Permutation)
    atom = None if e.args else e
    if isinstance(e, SymPyExpr):
        return SymPyExprNode(type(e), *[from_sympy(a) for a in e.args], atom=atom)
    if isinstance(e, SymPyBoolean):
        return SymPyBooleanNode(type(e), *[from_sympy(a) for a in e.args], atom=atom)
    if isinstance(e, SymPyBasic):
        return SymPyNode(type(e), *[from_sympy(a) for a in e.args], atom=atom)
    raise TypeError("cannot convert %s (%s) from SymPy" % (e, type(e).__name__))


def expr_from_sympy(e: SymPyBasic) -> Expr:
    """``from_sympy(e)``, which must be an expression."""
    return as_expr(from_sympy(e))


def through_sympy(e: Basic, f: Callable[[SymPyBasic], SymPyBasic]) -> Basic:
    """``f`` of SymPy applied to the SymPy form of ``e``, converted back.

    Examples
    ========

    >>> import sympy
    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.interop import through_sympy
    >>> x = Symbol('x')
    >>> through_sympy(x**2 - 1, sympy.factor)
    (x - 1)*(x + 1)
    """
    return from_sympy(f(to_sympy(e)))


def expr_through_sympy(e: Expr, f: Callable[[SymPyExpr], SymPyBasic]) -> Expr:
    """:func:`through_sympy` for an expression, with an expression as result."""
    return as_expr(from_sympy(f(_sympy_expr(to_sympy(e)))))


def rewrite_targets(args: Sequence[Union[Basic, FunctionClass, type, str]]) -> list[Union[SymPyBasic, type, str]]:
    """The arguments of ``rewrite`` as SymPy objects: nodes converted,
    function objects replaced by their SymPy class, the other native
    classes and the names by their SymPy names."""
    from sympy_extras.core.rewriting import target_name
    targets: list[Union[SymPyBasic, type, str]] = []
    for a in args:
        if isinstance(a, str):
            targets.append(a)
        elif isinstance(a, Basic):
            targets.append(to_sympy(a))
        elif isinstance(a, SymPyFunction):
            targets.append(a.sympy_class)
        elif isinstance(a, UndefinedFunction):
            targets.append(sympy.Function(a.name))
        elif isinstance(a, type):
            # a typed function class rewrites as its SymPy class (Cos as cos)
            if issubclass(a, DefinedFunction):
                if not _NATIVE_TO_SYMPY:
                    _fill_function_tables()
                if a in _NATIVE_TO_SYMPY:
                    targets.append(_NATIVE_TO_SYMPY[a])
                    continue
            targets.append(target_name(a) if issubclass(a, Basic) else a)
        else:
            raise TypeError("cannot rewrite in terms of %r" % (a,))
    return targets


_SYMPY_HAS_RULE: dict[tuple[type, str], bool] = {}


def _sympy_has_rule(cls: type, name: str) -> bool:
    """Whether the SymPy class has a rewrite rule for the target name (its
    ``_eval_rewrite_as_<name>`` or an ``_eval_rewrite`` of its own)."""
    key = (cls, name)
    if key not in _SYMPY_HAS_RULE:
        method = '_eval_rewrite_as_' + name
        _SYMPY_HAS_RULE[key] = any(method in k.__dict__ for k in cls.__mro__) or any(
            '_eval_rewrite' in k.__dict__ for k in cls.__mro__ if k is not SymPyBasic)
    return _SYMPY_HAS_RULE[key]


_SYMPY_HAS_METHOD: dict[tuple[type, str], bool] = {}


def _sympy_has_method(cls: type, name: str) -> bool:
    """Whether a class of the SymPy class's MRO (not Basic) defines ``name``."""
    key = (cls, name)
    if key not in _SYMPY_HAS_METHOD:
        _SYMPY_HAS_METHOD[key] = any(name in k.__dict__ for k in cls.__mro__ if k is not SymPyBasic)
    return _SYMPY_HAS_METHOD[key]


def expand_func_node_through_sympy(node: Basic) -> Optional[Basic]:
    """The node expanded by SymPy's ``_eval_expand_func`` (not deep);
    ``None`` when its SymPy class has none."""
    original = to_sympy(node)
    if not _sympy_has_method(type(original), '_eval_expand_func'):
        return None
    return from_sympy(sympy.expand_func(original, deep=False))


def _sympy_defines_before(cls: type, name: str, stop: type) -> bool:
    """Whether a class of the SymPy class's MRO before ``stop`` defines
    ``name`` (an override of the method of ``stop``)."""
    for k in cls.__mro__:
        if k is stop:
            return False
        if name in k.__dict__:
            return True
    return False


def _sympy_series_args(x: Symbol, logx: Optional[Expr], cdir: Expr
                       ) -> tuple[SymPyBasic, Optional[SymPyBasic], SymPyBasic]:
    return to_sympy(x), None if logx is None else to_sympy(logx), to_sympy(cdir)


def nseries_node_through_sympy(node: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    """SymPy's ``_eval_nseries`` of the node (the series of the classes
    whose expansion is not ported yet); SymPy's ``PoleError`` is raised
    as the one of the core."""
    original = sympy_expr(to_sympy(node))
    sx, slogx, scdir = _sympy_series_args(x, logx, cdir)
    try:
        return expr_from_sympy(original._eval_nseries(sx, n, slogx, scdir))
    except sympy.PoleError as error:
        raise PoleError(str(error)) from error


def leading_term_node_through_sympy(node: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """SymPy's ``_eval_as_leading_term`` of the node when its SymPy class
    has its own (not the default of ``Expr`` or of ``Function``), ``None``
    otherwise."""
    original = sympy_expr(to_sympy(node))
    stop: type = SymPyFunctionClass if isinstance(original, SymPyFunctionClass) else SymPyExpr
    if not _sympy_defines_before(type(original), '_eval_as_leading_term', stop):
        return None
    sx, slogx, scdir = _sympy_series_args(x, logx, cdir)
    try:
        return expr_from_sympy(original._eval_as_leading_term(sx, logx=slogx, cdir=scdir))
    except sympy.PoleError as error:
        raise PoleError(str(error)) from error


def sympy_leading_term(node: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
    """SymPy's ``_eval_as_leading_term`` of the node, whatever class
    defines it."""
    original = sympy_expr(to_sympy(node))
    sx, slogx, scdir = _sympy_series_args(x, logx, cdir)
    try:
        return expr_from_sympy(original._eval_as_leading_term(sx, logx=slogx, cdir=scdir))
    except sympy.PoleError as error:
        raise PoleError(str(error)) from error


def rewrite_named_node_through_sympy(node: Basic, args: tuple[Basic, ...], name: str,
                                     limitvar: Optional[Symbol]) -> Optional[Basic]:
    """The node, rebuilt with ``args``, rewritten by SymPy's
    ``_eval_rewrite_as_<name>`` (``tractable``, ``intractable``; not deep);
    ``None`` when its SymPy class has no such rule."""
    sympy_args = [to_sympy(a) for a in args]
    if isinstance(node, DefinedFunction):
        if not _NATIVE_TO_SYMPY:
            _fill_function_tables()
        sympy_class = _NATIVE_TO_SYMPY.get(type(node))
        if sympy_class is None:
            return None
        if not _sympy_has_method(sympy_class, '_eval_rewrite_as_' + name):
            return None
        rebuilt = sympy_class(*sympy_args, evaluate=False)
    else:
        original = to_sympy(node)
        if not _sympy_has_method(type(original), '_eval_rewrite_as_' + name):
            return None
        rebuilt = original.func(*sympy_args) if args else original
    hints = {} if limitvar is None else {'limitvar': to_sympy(limitvar)}
    return from_sympy(rebuilt.rewrite(name, deep=False, **hints))


def meromorphic_node_through_sympy(node: Basic, x: Symbol, a: Expr, own_only: bool) -> tuple[bool, Optional[bool]]:
    """SymPy's ``_eval_is_meromorphic`` of the node: ``(True, answer)``
    when its SymPy class has a rule of its own (with ``own_only``; any
    rule otherwise), ``(False, None)`` when not."""
    if isinstance(node, DefinedFunction):
        if not _NATIVE_TO_SYMPY:
            _fill_function_tables()
        sympy_class = _NATIVE_TO_SYMPY.get(type(node))
        if sympy_class is None:
            return False, None
        if own_only and not _sympy_defines_before(sympy_class, '_eval_is_meromorphic', SymPyFunctionClass):
            return False, None
        original = sympy_class(*[to_sympy(t) for t in node.args], evaluate=False)
    else:
        original = to_sympy(node)
        stop: type = SymPyFunctionClass if isinstance(original, SymPyFunctionClass) else SymPyExpr
        if own_only and not _sympy_defines_before(type(original), '_eval_is_meromorphic', stop):
            return False, None
    if not isinstance(original, SymPyExpr):
        return False, None
    answer = original._eval_is_meromorphic(to_sympy(x), to_sympy(a))
    return True, answer if isinstance(answer, bool) else None


def solveset_first_through_sympy(equation: Expr, d: Symbol) -> Optional[Expr]:
    """The first solution of SymPy's ``solveset(equation, d)`` (a
    complement taken as the difference of its sets, as ``Order`` does);
    ``None`` when there is none."""
    solutions = sympy.solveset(to_sympy(equation), to_sympy(d))
    if isinstance(solutions, sympy.Complement):
        kept, removed = solutions.args
        if not (isinstance(kept, sympy.FiniteSet) and isinstance(removed, sympy.FiniteSet)):
            return None
        solutions = sympy.FiniteSet(*[s for s in kept.args if s not in removed.args])
    if isinstance(solutions, sympy.FiniteSet):
        return expr_from_sympy(solutions.args[0]) if solutions.args else None
    # Order takes the first element of the iteration (an ImageSet over the
    # integers starts at n = 0)
    if isinstance(solutions, sympy.ImageSet):
        try:
            first = next(iter(solutions))
        except (TypeError, StopIteration):
            return None
        return expr_from_sympy(first) if isinstance(first, SymPyBasic) else None
    return None


def rewrite_node_through_sympy(node: Basic, args: tuple[Basic, ...], target: Union[Basic, FunctionClass, type, str],
                               piecewise: bool = True) -> Optional[Basic]:
    """The wrapped SymPy node, rebuilt with ``args``, rewritten by its
    SymPy rule for ``target`` (not deep); ``None`` when SymPy has no rule."""
    from sympy_extras.core.rewriting import target_name
    sympy_target = rewrite_targets([target])[0]
    original = to_sympy(node)
    if not _sympy_has_rule(type(original), target_name(target)):
        return None
    sympy_args = [to_sympy(a) for a in args]
    rebuilt = original.func(*sympy_args) if args else original
    return from_sympy(rebuilt.rewrite(sympy_target, deep=False, piecewise=piecewise))


def _canonical_order(args: list[Expr], commutative: bool) -> list[Expr]:
    """The arguments of a sum or a product of SymPy in the order the
    evaluating functions of this core give (SymPy's own order): the
    numbers first, then the commutative arguments in the ``compare``
    order, then the noncommutative ones as given."""
    from sympy_extras.core.numbers import Number
    from sympy_extras.core.sorting import compare_key
    numbers = [a for a in args if isinstance(a, Number)]
    others = [a for a in args if not isinstance(a, Number)]
    if commutative:
        return numbers + sorted(others, key=compare_key)
    sortable = [a for a in others if a.is_commutative is not False]
    fixed = [a for a in others if a.is_commutative is False]
    return numbers + sorted(sortable, key=compare_key) + fixed


def _dyadic(sign: int, man: int, exp: int) -> Fraction:
    value = Fraction(man) * Fraction(2) ** exp
    return -value if sign else value


def _expr(e: SymPyBasic) -> Expr:
    converted = from_sympy(e)
    if not isinstance(converted, Expr):
        raise TypeError("an expression is expected, got %s" % (converted,))
    return converted


def _predicate(p: SymPyBasic) -> Predicate:
    """The predicate of this core for a predicate of SymPy: the one of
    ``Q`` with the same name when SymPy's is in its ``Q``."""
    from sympy_extras.core.ask import PREDICATES_OF_Q
    if not isinstance(p, SymPyPredicate):
        raise TypeError("a predicate is expected, got %s" % (p,))
    name = str(p.name)
    if name in PREDICATES_OF_Q and _SYMPY_PREDICATES.get(name) == p:
        return PREDICATES_OF_Q[name]
    return Predicate(name)


def _boolean(e: SymPyBasic) -> Boolean:
    converted = from_sympy(e)
    if not isinstance(converted, Boolean):
        raise TypeError("a boolean is expected, got %s" % (converted,))
    return converted


def _derivative_by_expressions(e: sympy.Derivative) -> Expr:
    """A derivative of SymPy by applied functions or derivatives,
    ``Derivative(k(u(x)), u(x))``, which is how SymPy writes the
    derivative of ``k`` at ``u(x)``: the core differentiates by symbols
    only and writes ``Subs(Derivative(k(_xi), _xi), _xi, u(x))``.

    SymPy takes the variable as independent of its own derivatives
    (``Derivative(k(u(x), u(x).diff(x)), u(x))`` is the partial derivative
    by the first argument). An expression in which it occurs in another
    node which binds variables, an integral, is not converted
    (``TypeError``), nor is a derivative by a symbol followed by one by a
    function. Neither is ``Derivative(k(u(x), x*u(x)), u(x))``: SymPy's
    chain rule writes the partial derivative by the first argument so, but
    evaluates it as the derivative by every ``u(x)``."""
    points = list(dict.fromkeys(v for v, _ in e.variable_count if not isinstance(v, sympy.Symbol)))
    moving = set().union(*[v.free_symbols for v in points])
    inside: list[tuple[SymPyExpr, SymPyExpr]] = []
    outside: list[tuple[SymPyExpr, SymPyExpr]] = []
    for v, n in e.variable_count:
        if v in moving:
            outside.append((v, n))
        elif outside and v in points:
            raise TypeError("a symbol is expected, got %s" % (v,))
        else:
            # a symbol which does not occur in the functions: the order of the derivatives does not matter
            inside.append((v, n))
    if isinstance(e.expr, SymPyAppliedUndef):
        for v in points:
            derivatives = {d: sympy.Dummy('d') for d in e.expr.atoms(sympy.Derivative) if d != v}
            if v in e.expr.args and sum(a.xreplace(derivatives).has(v) for a in e.expr.args) > 1:
                raise TypeError("cannot convert %s: %s occurs in several arguments of %s, and SymPy writes the "
                                "derivative by one argument so" % (e, v, e.expr.func))
    variables = {v: sympy.Dummy('xi_%d' % (i + 1)) for i, v in enumerate(points)}
    others = {d: sympy.Dummy('d') for d in e.expr.atoms(sympy.Derivative) if d not in variables}
    inner = e.expr.xreplace({**others, **variables})
    bound = set(variables.values())
    for node in sympy.preorder_traversal(inner):
        if isinstance(node, (sympy.Subs, ExprWithLimits, sympy.Lambda, sympy.Limit, sympy.Order, sympy.RootSum)) \
                and node.atoms(sympy.Dummy) & bound:
            raise TypeError("cannot convert %s: its variable occurs in %s" % (e, type(node).__name__))
    restored: dict[Basic, Basic] = {_symbol(s): _expr(d) for d, s in others.items()}
    native_inner = as_expr(_expr(inner)._xreplace_evaluated(restored)) if restored else _expr(inner)
    derivative = Derivative(native_inner, *[(_symbol(variables.get(v, v)), _expr(n)) for v, n in inside])
    converted = Subs(derivative, tuple(_symbol(variables[v]) for v in points), tuple(_expr(v) for v in points))
    if not outside:
        return converted
    return Derivative(converted, *[(_symbol(v), _expr(n)) for v, n in outside])


def _symbol(e: SymPyBasic) -> Symbol:
    converted = from_sympy(e)
    if not isinstance(converted, Symbol):
        raise TypeError("a symbol is expected, got %s" % (converted,))
    return converted


from sympy_extras.core.cache import register_clearable  # noqa: E402 (the registration needs the class above)

register_clearable(_ConversionCache())


# the functions of the typed core and their SymPy counterparts (filled on
# first use: sympy_extras.functions imports the core)
_NATIVE_TO_SYMPY: dict[type[DefinedFunction], type[SymPyFunctionClass]] = {}
_SYMPY_TO_NATIVE: dict[type[SymPyFunctionClass], type[DefinedFunction]] = {}


def _fill_function_tables() -> None:
    if _NATIVE_TO_SYMPY:
        return
    from sympy_extras.functions.elementary.exponential import Exp, ExpPolar, LambertW, Log
    from sympy_extras.functions.elementary import complexes as c, hyperbolic as h, integers as n, trigonometric as t
    from sympy_extras.functions.combinatorial import factorials as f
    from sympy_extras.functions.elementary import miscellaneous as ms
    from sympy_extras.functions.special import delta_functions as d, error_functions as e, gamma_functions as g
    from sympy_extras.functions.special import beta_functions as b, bessel as bs, elliptic_integrals as el
    from sympy_extras.functions.special import polynomials as op, zeta_functions as z
    from sympy_extras.functions.special import spherical_harmonics as shm, tensor_functions as tens
    from sympy_extras.functions.special import mathieu_functions as mat, singularity_functions as sing
    from sympy_extras.functions.special import hyper as hy
    from sympy_extras.functions.combinatorial import numbers as cn
    import sympy.functions.special.bessel as sympy_bessel
    import sympy.functions.special.error_functions as sympy_error_functions
    pairs: list[tuple[type[DefinedFunction], type[SymPyFunctionClass]]] = [
        (Exp, sympy.exp), (Log, sympy.log), (LambertW, sympy.LambertW), (ExpPolar, sympy.exp_polar),
        (c.PolarLift, sympy.polar_lift), (c.PeriodicArgument, sympy.periodic_argument),
        (c.PrincipalBranch, sympy.principal_branch), (c.Adjoint, sympy.adjoint), (c.Transpose, sympy.transpose), (t.Sin, sympy.sin), (t.Cos, sympy.cos), (t.Tan, sympy.tan),
        (t.Cot, sympy.cot), (t.Sec, sympy.sec), (t.Csc, sympy.csc), (t.Asin, sympy.asin), (t.Acos, sympy.acos),
        (t.Atan, sympy.atan), (t.Acot, sympy.acot), (t.Asec, sympy.asec), (t.Acsc, sympy.acsc),
        (h.Sinh, sympy.sinh), (h.Cosh, sympy.cosh), (h.Tanh, sympy.tanh), (h.Coth, sympy.coth), (h.Sech, sympy.sech),
        (h.Csch, sympy.csch), (h.Asinh, sympy.asinh), (h.Acosh, sympy.acosh), (h.Atanh, sympy.atanh),
        (h.Acoth, sympy.acoth), (h.Asech, sympy.asech), (h.Acsch, sympy.acsch), (c.Re, sympy.re), (c.Im, sympy.im),
        (c.Abs, sympy.Abs), (c.Sign, sympy.sign), (c.Arg, sympy.arg), (c.Conjugate, sympy.conjugate),
        (c.Atan2, sympy.atan2), (n.Floor, sympy.floor), (n.Ceiling, sympy.ceiling), (n.Frac, sympy.frac),
        (f.Factorial, sympy.factorial), (f.Binomial, sympy.binomial), (f.RisingFactorial, sympy.RisingFactorial),
        (f.FallingFactorial, sympy.FallingFactorial), (f.Subfactorial, sympy.subfactorial), (f.Factorial2, sympy.factorial2),
        (t.Sinc, sympy.sinc), (ms.Rem, sympy.Rem), (g.Gamma, sympy.gamma), (g.LogGamma, sympy.loggamma),
        (g.PolyGamma, sympy.polygamma), (g.DiGamma, sympy.digamma), (g.TriGamma, sympy.trigamma),
        (d.DiracDelta, sympy.DiracDelta), (d.Heaviside, sympy.Heaviside), (z.Zeta, sympy.zeta),
        (z.DirichletEta, sympy.dirichlet_eta), (z.PolyLog, sympy.polylog), (e.Erf, sympy.erf), (e.Erfc, sympy.erfc),
        (e.Erfi, sympy.erfi), (e.Erfinv, sympy.erfinv), (e.Erfcinv, sympy.erfcinv), (b.Beta, sympy.beta),
        (cn.Catalan, sympy.catalan), (cn.Fibonacci, sympy.fibonacci), (cn.Lucas, sympy.lucas),
        (cn.Harmonic, sympy.harmonic), (cn.Bernoulli, sympy.bernoulli),
        (cn.Euler, sympy.euler), (cn.Bell, sympy.bell), (cn.Genocchi, sympy.genocchi), (cn.Partition, sympy.partition),
        (cn.Totient, sympy.totient), (cn.ReducedTotient, sympy.reduced_totient), (cn.DivisorSigma, sympy.divisor_sigma),
        (cn.UDivisorSigma, sympy.functions.udivisor_sigma), (cn.PrimeNu, sympy.primenu), (cn.PrimeOmega, sympy.primeomega),
        (cn.Mobius, sympy.mobius), (cn.PrimePi, sympy.primepi), (cn.LegendreSymbol, sympy.legendre_symbol),
        (cn.JacobiSymbol, sympy.jacobi_symbol), (cn.KroneckerSymbol, sympy.kronecker_symbol), (g.LowerGamma, sympy.lowergamma), (g.UpperGamma, sympy.uppergamma),
        (e.Expint, sympy.expint), (e.EiNode, sympy.Ei), (e.Erf2, sympy.erf2), (e.Erf2inv, sympy.erf2inv),
        (b.BetaInc, sympy.betainc), (b.BetaIncRegularized, sympy.betainc_regularized), (z.LerchPhi, sympy.lerchphi),
        (z.RiemannXi, sympy.riemann_xi), (z.Stieltjes, sympy.stieltjes), (g.MultiGamma, sympy.multigamma), (e.SiNode, sympy.Si), (e.CiNode, sympy.Ci), (e.ShiNode, sympy.Shi),
        (e.ChiNode, sympy.Chi), (e.LiNode, sympy.li), (e.OffsetLiNode, sympy.Li), (bs.BesselJ, sympy.besselj),
        (bs.BesselY, sympy.bessely), (bs.BesselI, sympy.besseli), (bs.BesselK, sympy.besselk),
        (bs.Hankel1, sympy.hankel1), (bs.Hankel2, sympy.hankel2), (bs.SphericalJ, sympy.jn), (bs.SphericalY, sympy.yn),
        (bs.AiryAi, sympy.airyai), (bs.AiryBi, sympy.airybi), (bs.AiryAiPrime, sympy.airyaiprime),
        (bs.AiryBiPrime, sympy.airybiprime), (bs.SphericalHankel1, sympy.hn1), (bs.SphericalHankel2, sympy.hn2),
        (bs.MarcumQ, sympy.marcumq), (hy.AppellF1, sympy.appellf1), (cn.Tribonacci, sympy.tribonacci),
        (cn.Andre, sympy.andre), (op.Legendre, sympy.legendre), (op.ChebyshevT, sympy.chebyshevt),
        (op.ChebyshevU, sympy.chebyshevu), (op.Hermite, sympy.hermite), (op.Laguerre, sympy.laguerre),
        (op.AssocLaguerre, sympy.assoc_laguerre), (op.Jacobi, sympy.jacobi), (op.Gegenbauer, sympy.gegenbauer),
        (op.AssocLegendre, sympy.assoc_legendre), (op.HermiteProb, sympy.hermite_prob), (shm.YnmNode, sympy.Ynm),
        (shm.ZnmNode, sympy.Znm), (tens.KroneckerDeltaNode, sympy.KroneckerDelta), (tens.LeviCivitaNode, sympy.LeviCivita),
        (mat.MathieuS, sympy.mathieus), (mat.MathieuC, sympy.mathieuc), (mat.MathieuSPrime, sympy.mathieusprime),
        (mat.MathieuCPrime, sympy.mathieucprime), (sing.SingularityFunctionNode, sympy.SingularityFunction),
        (e.FresnelS, sympy.fresnels), (e.FresnelC, sympy.fresnelc), (el.EllipticK, sympy.elliptic_k),
        (e.Erfs, sympy_error_functions._erfs), (e.Eis, sympy_error_functions._eis),
        (bs.BesselIs, sympy_bessel._besseli), (bs.BesselKs, sympy_bessel._besselk),
        (el.EllipticF, sympy.elliptic_f), (el.EllipticE, sympy.elliptic_e), (el.EllipticPi, sympy.elliptic_pi)]
    import sympy.functions.special.hyper as sympy_hyper
    from sympy_extras.functions.special import hyperrep
    for name in hyperrep.__all__:
        if name.startswith('HyperRep_'):
            native_rep, sympy_rep = getattr(hyperrep, name), getattr(sympy_hyper, name)
            if isinstance(native_rep, type) and issubclass(native_rep, DefinedFunction) \
                    and isinstance(sympy_rep, type) and issubclass(sympy_rep, sympy.Function):
                pairs.append((native_rep, sympy_rep))
    from sympy_extras.concrete import qhyper, qhyper_sympy
    pairs.append((qhyper.QPochhammer, qhyper_sympy.QPochhammer))
    from sympy.series.formal import Coeff as SymPyCoeff
    from sympy_extras.series import formal
    pairs.append((formal.Coeff, SymPyCoeff))
    # built apart and published by two updates of plain classes (C code,
    # which a time limit does not interrupt), the table tested for emptiness
    # last: filled pair by pair, a limit firing meanwhile left half the
    # classes without their SymPy counterparts for the process
    to_sympy_table = {native: counterpart for native, counterpart in pairs}
    to_native_table = {counterpart: native for native, counterpart in pairs}
    _SYMPY_TO_NATIVE.update(to_native_table)
    _NATIVE_TO_SYMPY.update(to_sympy_table)


def _native_to_sympy() -> dict[type[DefinedFunction], type[SymPyFunctionClass]]:
    _fill_function_tables()
    return _NATIVE_TO_SYMPY


def _sympy_to_native() -> dict[type[SymPyFunctionClass], type[DefinedFunction]]:
    _fill_function_tables()
    return _SYMPY_TO_NATIVE


def _finite_kinds(e: Basic) -> bool:
    """Whether ``e`` is a union of finite sets of different kinds (at most
    one set of expressions, one of points and one of sets), the form in
    which ``finite_set`` writes SymPy's ``FiniteSet`` of elements of
    several kinds."""
    from sympy_extras.sets import sets as native_sets
    if not isinstance(e, native_sets.Union):
        return False
    kinds = (native_sets.FiniteSet, native_sets.PointSet, native_sets.SetOfSets)
    counts = [sum(1 for s in e.sets if isinstance(s, kind)) for kind in kinds]
    return len(e.sets) > 1 and sum(counts) == len(e.sets) and all(c <= 1 for c in counts)


def _set_to_sympy(e: Basic, args: list[SymPyBasic], evaluate: bool) -> SymPyBasic:
    """A set of :mod:`sympy_extras.sets` as SymPy's."""
    from sympy_extras.sets import fancysets, sets as native_sets
    if isinstance(e, native_sets.RealsClass):
        return sympy.S.Reals
    if isinstance(e, fancysets.NaturalsClass):
        return sympy.S.Naturals
    if isinstance(e, fancysets.Naturals0Class):
        return sympy.S.Naturals0
    if isinstance(e, fancysets.IntegersClass):
        return sympy.S.Integers
    if isinstance(e, fancysets.RationalsClass):
        return sympy.S.Rationals
    if isinstance(e, fancysets.ComplexesClass):
        return sympy.S.Complexes
    if isinstance(e, native_sets.EmptySetClass):
        return sympy.S.EmptySet
    if isinstance(e, native_sets.UniversalSetClass):
        return sympy.S.UniversalSet
    if isinstance(e, native_sets.Interval):
        return sympy.Interval(*args)
    if isinstance(e, native_sets.FiniteSet):
        return sympy.FiniteSet(*args, evaluate=evaluate)
    if isinstance(e, native_sets.Union):
        if _finite_kinds(e) and all(isinstance(a, sympy.FiniteSet) for a in args):
            # finite sets of different kinds (finite_set(1, (1, 2))) are SymPy's FiniteSet of elements of any kind
            return sympy.FiniteSet(*[element for a in args for element in a.args], evaluate=evaluate)
        try:
            return sympy.Union(*args, evaluate=evaluate)
        except (GeneratorsNeeded, TypeError, ValueError):
            # SymPy's evaluation tests the points of a finite set in a ConditionSet by xreplace, which
            # reaches the bound variable of a CRootOf in the condition and fails (sympy-extras#25:
            # CRootOf(x**3 + 8*x**2 + 22*x + 22, 0).xreplace({x: 2}) raises GeneratorsNeeded), and its
            # rules raise for the number sets with an interval with a symbolic end (below); the
            # native union is already simplified
            return sympy.Union(*args, evaluate=False)
    if isinstance(e, native_sets.Intersection):
        try:
            return sympy.Intersection(*args, evaluate=evaluate)
        except (TypeError, ValueError):
            # SymPy's rule for Naturals, Naturals0 and Integers with an interval compares the symbolic
            # end with the least element (Naturals & Interval(x, oo) raised TypeError: cannot
            # determine truth value of Relational: x > 1, and solve(x > a, x, domain=S.Naturals) with
            # it), and the one for Complexes asks a symbolic Range whether it is empty (ValueError,
            # sympy/sympy#32183 TF5, TF7); the native intersection is already simplified
            return sympy.Intersection(*args, evaluate=False)
    if isinstance(e, native_sets.Complement):
        try:
            return sympy.Complement(args[0], args[1], evaluate=evaluate)
        except (TypeError, ValueError):
            # (the rules of the intersection above, which SymPy's complement calls)
            return sympy.Complement(args[0], args[1], evaluate=False)
    if isinstance(e, native_sets.Contains):
        return sympy.Contains(args[0], args[1], evaluate=False)
    if isinstance(e, native_sets.ProductSet):
        return sympy.ProductSet(*args)
    if isinstance(e, (native_sets.PointSet, native_sets.SetOfSets)):
        return sympy.FiniteSet(*args, evaluate=evaluate)
    from sympy_extras.sets.powerset import PowerSet
    if isinstance(e, PowerSet):
        return sympy.PowerSet(args[0])
    from sympy_extras.sets.conditionset import ConditionSet
    if isinstance(e, ConditionSet):
        return sympy.ConditionSet(*args)
    if isinstance(e, fancysets.ImageSet):
        return sympy.ImageSet(sympy.Lambda(args[0], args[1]), *args[2:])
    raise TypeError('no SymPy counterpart of %s' % (type(e).__name__,))


def _finite_element(b: Basic) -> bool:
    """Whether ``b`` can be an element of a native finite set: an
    expression, a set, or a tuple of such elements."""
    from sympy_extras.sets import sets as native_sets
    if isinstance(b, (Expr, native_sets.Set)):
        return True
    return isinstance(b, Tuple) and all(_finite_element(a) for a in b.args)


def _set_from_sympy(e: SymPyBasic) -> Basic:
    """A SymPy set as a set of :mod:`sympy_extras.sets` (unevaluated)."""
    from sympy_extras.sets import fancysets, sets as native_sets

    if e is sympy.S.Reals:
        return native_sets.Reals
    if e is sympy.S.Naturals:
        return fancysets.Naturals
    if e is sympy.S.Naturals0:
        return fancysets.Naturals0
    if e is sympy.S.Integers:
        return fancysets.Integers
    if e is sympy.S.Rationals:
        return fancysets.Rationals
    if e is sympy.S.Complexes:
        return fancysets.Complexes
    if e is sympy.S.EmptySet:
        return native_sets.EmptySet
    if e is sympy.S.UniversalSet:
        return native_sets.UniversalSet
    if isinstance(e, sympy.Interval):
        return native_sets.Interval(_expr(e.start), _expr(e.end), bool(e.left_open), bool(e.right_open))
    if isinstance(e, sympy.FiniteSet) and all(isinstance(a, SymPyExpr) for a in e.args):
        return native_sets.FiniteSet(*[_expr(a) for a in e.args])
    if isinstance(e, sympy.FiniteSet):
        # tuples (points) and sets as elements, and elements of several kinds: the union of a set of each kind,
        # as finite_set builds it (known bugs, batch 34: FiniteSet(1, Tuple(1, 2)) and the tuples with a tuple
        # or a set as a coordinate stayed foreign SymPySetNode objects)
        mixed = [from_sympy(a) for a in e.args]
        if all(_finite_element(a) for a in mixed):
            kinds: list[native_sets.Set] = []
            exprs: list[Expr] = []
            tuples: list[Tuple] = []
            members: list[native_sets.Set] = []
            for a in mixed:
                if isinstance(a, Expr):
                    exprs.append(a)
                elif isinstance(a, Tuple):
                    tuples.append(a)
                elif isinstance(a, native_sets.Set):
                    members.append(a)
            if exprs:
                kinds.append(native_sets.FiniteSet(*exprs))
            if tuples:
                kinds.append(native_sets.PointSet(*tuples))
            if members:
                kinds.append(native_sets.SetOfSets(*members))
            if len(kinds) == 1:
                return kinds[0]
            if kinds:
                return native_sets.Union(*kinds)
    if isinstance(e, sympy.PowerSet):
        from sympy_extras.sets.powerset import PowerSet
        arg = from_sympy(e.args[0])
        if isinstance(arg, native_sets.Set):
            return PowerSet(arg)
    if isinstance(e, sympy.ImageSet) and all(isinstance(v, sympy.Symbol) for v in e.lamda.signature):
        from sympy_extras.sets.fancysets import ImageSet
        image = from_sympy(e.lamda.expr)
        bases = [from_sympy(b) for b in e.base_sets]
        if (isinstance(image, Expr) or (isinstance(image, Tuple) and all(isinstance(c, Expr) for c in image.args))) \
                and all(isinstance(b, native_sets.Set) for b in bases):
            return ImageSet(Tuple(*[_symbol(v) for v in e.lamda.signature]), image,
                            *[b for b in bases if isinstance(b, native_sets.Set)])
    if isinstance(e, sympy.ConditionSet):
        from sympy_extras.sets.conditionset import ConditionSet
        sym, condition, base = [from_sympy(a) for a in e.args]
        if (isinstance(sym, Symbol) or (isinstance(sym, Tuple) and all(isinstance(v, Symbol) for v in sym.args))) \
                and isinstance(condition, Boolean) and isinstance(base, native_sets.Set):
            return ConditionSet(sym, condition, base)
    parts = [from_sympy(a) for a in e.args]
    sets = [a for a in parts if isinstance(a, native_sets.Set)]
    if isinstance(e, sympy.Union) and len(sets) == len(parts):
        return native_sets.Union(*sets)
    if isinstance(e, sympy.Intersection) and len(sets) == len(parts):
        return native_sets.Intersection(*sets)
    if isinstance(e, sympy.Complement) and len(sets) == 2:
        return native_sets.Complement(sets[0], sets[1])
    if isinstance(e, sympy.ProductSet) and len(sets) == len(parts):
        return native_sets.ProductSet(*sets)
    if isinstance(e, sympy.Contains) and isinstance(parts[0], (Expr, native_sets.Set, Tuple)) \
            and isinstance(parts[1], native_sets.Set):
        # (a tuple too, as the native Contains takes it: Contains((1, 2), S) was a foreign node)
        return native_sets.Contains(parts[0], parts[1])
    # a set not ported, or with a part not ported
    atom = None if e.args else e
    if isinstance(e, SymPyBoolean):
        return SymPyBooleanNode(type(e), *parts, atom=atom)
    if isinstance(e, sympy.Set):
        return SymPySetNode(type(e), *parts, atom=atom)
    return SymPyNode(type(e), *parts, atom=atom)


# ---------------------------------------------------------------------
# the functions of SymPy wrapped in the core, and SymPy's facts (moved
# here from sympy_extras.core.function and sympy_extras.core.assumptions)

class SymPyFunction(FunctionClass):
    """A function of SymPy usable in this core; calling it builds an
    unevaluated :class:`AppliedSymPyFunction` node.

    Examples
    ========

    >>> import sympy
    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.interop import SymPyFunction
    >>> sin = SymPyFunction(sympy.sin)
    >>> x = Symbol('x')
    >>> sin(x), sin(0), sin(0).doit(), sin(x).diff(x)
    (sin(x), sin(0), 0, cos(x))
    """

    __slots__ = ('sympy_class',)

    def __init__(self, sympy_class: type[SymPyFunctionClass]) -> None:
        self.sympy_class: Final[type[SymPyFunctionClass]] = sympy_class

    @property
    def name(self) -> str:
        return self.sympy_class.__name__

    @property
    def nargs(self) -> Optional[frozenset[int]]:
        nargs = self.sympy_class.nargs
        if isinstance(nargs, sympy.FiniteSet):
            return frozenset(int(n) for n in nargs.args if isinstance(n, sympy.Integer))
        return None

    def __call__(self, *args: ExprLike) -> AppliedSymPyFunction:
        return AppliedSymPyFunction(self.sympy_class, *args)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SymPyFunction):
            return NotImplemented
        return self.sympy_class is other.sympy_class

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        if result is NotImplemented:
            return NotImplemented
        return not result

    def __hash__(self) -> int:
        return hash(('SymPyFunction', self.sympy_class.__name__))


class AppliedSymPyFunction(Application):
    """A function of SymPy applied to arguments, unevaluated; ``doit``
    evaluates it with SymPy."""

    __slots__ = ('_sympy_class',)

    def __init__(self, sympy_class: type[SymPyFunctionClass], *args: ExprLike) -> None:
        self._sympy_class: Final[type[SymPyFunctionClass]] = sympy_class
        Application.__init__(self, *args)

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
                return nseries_node_through_sympy(self, x, n, logx, cdir)

    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
                return sympy_leading_term(self, x, logx, cdir)

    def _has_foreign_class(self) -> bool:
        return True

    def _eval_is_meromorphic(self, x: Symbol, a: Expr) -> Optional[bool]:
                return meromorphic_node_through_sympy(self, x, a, False)[1]

    @property
    def func(self) -> Callable[..., Basic]:
        return SymPyFunction(self._sympy_class)

    @property
    def function(self) -> SymPyFunction:
        """The wrapped SymPy function."""
        return SymPyFunction(self._sympy_class)

    @property
    def sympy_class(self) -> type[SymPyFunctionClass]:
        return self._sympy_class

    @property
    def name(self) -> str:
        return self._sympy_class.__name__

    def __hash__(self) -> int:
        return hash((self._sympy_class.__name__, self._args))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AppliedSymPyFunction):
            if isinstance(other, Basic):
                return False
            return NotImplemented
        return self._sympy_class is other._sympy_class and self._args == other._args

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        if result is NotImplemented:
            return NotImplemented
        return not result

    @classmethod
    def class_key(cls) -> ClassKey:
        return (4, 10000, 'AppliedSymPyFunction')

    def _compare_name(self) -> str:
        return self._sympy_class.__name__

    def _sort_class_key(self) -> ClassKey:
        return (4, _FUNCTION_RANKS.get(self.name, 10000), self.name)

    @property
    def kind(self) -> Kind:
        from sympy.core.kind import NumberKind as SymPyNumberKind

        from sympy_extras.core.kind import NumberKind
        return NumberKind if to_sympy(self).kind is SymPyNumberKind else UndefinedKind

    def as_base_exp(self) -> tuple[Expr, Expr]:
        # exp(a) is E**a, as in SymPy (where E**a builds exp(a))
        if self._sympy_class is sympy.exp:
            from sympy_extras.core.numbers import E
            return (E, self._args[0])
        return (self, Integer(1))

    def as_numer_denom(self) -> tuple[Expr, Expr]:
        if self._sympy_class is sympy.exp:
            arg = self._args[0]
            if arg.is_negative is True or arg.could_extract_minus_sign():  # exp(-x) is 1/exp(x), as SymPy decides
                return (Integer(1), apply_sympy(sympy.exp, mul(Integer(-1), arg)))
        return (self, Integer(1))

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        return apply_sympy(self._sympy_class, *[as_expr(a) for a in args])

    def _eval_facts(self) -> dict[str, bool]:
                return sympy_facts(self)

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        # SymPy's numeric value of its function
        return _sympy_numeric(self, int(mpmath.mp.dps) + 5)

    def _eval_derivative_node(self, s: Symbol) -> Optional[Expr]:
        # the derivative of a function of SymPy is SymPy's (Abs has its own rule)
        return expr_through_sympy(self, lambda node: sympy.diff(node, to_sympy(s)))

    def _count_ops_label(self) -> Optional[str]:
        return self.name.upper()

    def _srepr_name(self) -> Optional[str]:
        return self.name

    def _foreign_latex(self, settings: Mapping[str, PrintSetting]) -> Optional[ForeignPrint]:
        # the notation of SymPy for its function (K\left(x\right) for elliptic_k, Y_{n}^{m} for Ynm), of the
        # node as it stands: it printed \operatorname{elliptic\_k}, the name of the class
        wrapped = self._unevaluated_sympy()
        return None if wrapped is None else _latex_by_sympy(wrapped, settings)

    def _foreign_pretty(self, settings: Mapping[str, PrintSetting]) -> Optional[ForeignPrint]:
        wrapped = self._unevaluated_sympy()
        return None if wrapped is None else _pretty_by_sympy(wrapped, settings)

    def _unevaluated_sympy(self) -> Optional[SymPyBasic]:
        """The function of SymPy applied without evaluation, ``None``
        for a class which does not build it (the node is then printed
        with the name of the class, as an undefined function is)."""
        try:
            return to_sympy(self, evaluate=False)
        except (TypeError, ValueError):
            return None



def apply_sympy(sympy_class: type[SymPyFunctionClass], *args: ExprLike) -> Expr:
    """The function of SymPy applied and evaluated by SymPy.

    Examples
    ========

    >>> import sympy
    >>> from sympy_extras.core import Symbol, E
    >>> from sympy_extras.interop import apply_sympy
    >>> x = Symbol('x')
    >>> apply_sympy(sympy.log, E), apply_sympy(sympy.log, x), apply_sympy(sympy.sin, sympy.pi)
    (1, log(x), 0)
    """
    from sympy_extras.core.parameters import global_parameters
    if not global_parameters.evaluate:
        return AppliedSymPyFunction(sympy_class, *args)
    value = sympy_class(*[to_sympy(to_expr(a)) for a in args])
    if not isinstance(value, SymPyBasic):
        raise TypeError("SymPy returned %r" % (value,))
    return expr_from_sympy(value)



#: SymPy's ``is_*`` properties by predicate name (read without ``getattr``)
_SYMPY_QUERIES: dict[str, Callable[[SymPyBasic], Truth]] = {
    'commutative': lambda e: e.is_commutative, 'complex': lambda e: e.is_complex, 'real': lambda e: e.is_real,
    'extended_real': lambda e: e.is_extended_real, 'imaginary': lambda e: e.is_imaginary,
    'integer': lambda e: e.is_integer, 'noninteger': lambda e: e.is_noninteger, 'rational': lambda e: e.is_rational,
    'irrational': lambda e: e.is_irrational, 'algebraic': lambda e: e.is_algebraic,
    'transcendental': lambda e: e.is_transcendental, 'positive': lambda e: e.is_positive,
    'negative': lambda e: e.is_negative, 'nonnegative': lambda e: e.is_nonnegative,
    'nonpositive': lambda e: e.is_nonpositive, 'zero': lambda e: e.is_zero, 'nonzero': lambda e: e.is_nonzero,
    'extended_positive': lambda e: e.is_extended_positive, 'extended_negative': lambda e: e.is_extended_negative,
    'extended_nonnegative': lambda e: e.is_extended_nonnegative,
    'extended_nonpositive': lambda e: e.is_extended_nonpositive, 'extended_nonzero': lambda e: e.is_extended_nonzero,
    'even': lambda e: e.is_even, 'odd': lambda e: e.is_odd, 'prime': lambda e: e.is_prime,
    'composite': lambda e: e.is_composite, 'finite': lambda e: e.is_finite, 'infinite': lambda e: e.is_infinite,
    'hermitian': lambda e: e.is_hermitian, 'antihermitian': lambda e: e.is_antihermitian, 'polar': lambda e: e.is_polar,
}


def sympy_facts(e: Expr) -> Facts:
    """The facts SymPy knows about the SymPy form of ``e`` (its ``is_*``
    properties)."""
    facts: Facts = {}
    sympy_expr = to_sympy(e)
    for name, query in _SYMPY_QUERIES.items():
        try:
            answer = query(sympy_expr)
        except (TypeError, ValueError, AttributeError):  # SymPy refuses some questions
            continue
        if isinstance(answer, bool):
            facts[name] = answer
    return facts


def _with_fixed_random(f: Callable[[], object]) -> object:
    """``f()`` with SymPy's random generators seeded with a fixed value
    and restored after: SymPy's ``is_constant`` and ``equals`` evaluate at
    random points, so that their answer (and their running time: some
    points make the evaluation of number powers explode) depended on the
    calls made before, in any order the hash seed gave."""
    from sympy.core import random as sympy_random
    saved = (sympy_random.rng.getstate(), sympy_random._assumptions_rng.getstate())
    sympy_random.seed(0)
    try:
        return f()
    finally:
        sympy_random.rng.setstate(saved[0])
        sympy_random._assumptions_rng.setstate(saved[1])


def _sympy_numeric(e: Expr, dps: int) -> Optional[mpmath.mpc]:
    """SymPy's value of ``e`` at ``dps`` digits as an mpmath number."""
    s = to_sympy(e)
    if not isinstance(s, SymPyExpr):
        return None
    value = s.evalf(dps)
    if not isinstance(value, SymPyExpr):
        return None
    re, im = value.as_real_imag()
    if not (isinstance(re, sympy.Number) and isinstance(im, sympy.Number)):
        return None
    return mpmath.mpc(mpmath.mpf(str(re)), mpmath.mpf(str(im)))


# ---------------------------------------------------------------------
# the bridge of the core (sympy_extras.core.bridge): SymPy for the
# operations not yet ported, registered when this module is imported

class SymPyBridge(Bridge):
    """SymPy lent to the core."""

    def available(self) -> bool:
        return True

    def is_foreign(self, a: object) -> bool:
        return isinstance(a, SymPyBasic)

    def from_foreign(self, a: object) -> Basic:
        if not isinstance(a, SymPyBasic):
            raise TypeError("not an object of SymPy: %r" % (a,))
        return from_sympy(a)

    def parse(self, text: str, evaluate: bool) -> Basic:
        # parse_expr with the standard transformations corrected (sympy/sympy#32051)
        from sympy_extras.interop.parsing import parse_with_sympy
        return from_sympy(parse_with_sympy(text, evaluate))

    def numeric(self, e: Expr, dps: int) -> Optional[mpmath.mpc]:
        return _sympy_numeric(e, dps)

    def ask(self, proposition: Boolean, assumptions: Boolean) -> Truth:
        result = sympy.ask(to_sympy(proposition), to_sympy(assumptions))
        return result if isinstance(result, bool) else None

    def equals_zero(self, e: Expr) -> Truth:
        s = to_sympy(e)
        if not isinstance(s, SymPyExpr):
            return None
        answer = _with_fixed_random(lambda: s.equals(0))
        return answer if isinstance(answer, bool) else None

    def is_constant(self, e: Expr, wrt: Sequence[Symbol]) -> Truth:
        s = to_sympy(e)
        if not isinstance(s, SymPyExpr):
            return None
        variables = [to_sympy(w) for w in wrt]
        answer = _with_fixed_random(lambda: s.is_constant(*variables))
        return answer if isinstance(answer, bool) else None

    def minimal_polynomial(self, e: Expr, x: Symbol) -> Expr:
        return expr_from_sympy(sympy.minimal_polynomial(to_sympy(e), to_sympy(x)))

    def nseries(self, node: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        return nseries_node_through_sympy(node, x, n, logx, cdir)

    def meromorphic(self, node: Expr, x: Symbol, a: Expr, own_only: bool) -> tuple[bool, Truth]:
        return meromorphic_node_through_sympy(node, x, a, own_only)

    def rewrite_node(self, e: Basic, args: tuple[Basic, ...], target: RewriteTarget, piecewise: bool
                     ) -> Optional[Basic]:
        return rewrite_node_through_sympy(e, args, target, piecewise)

    def rewrite_named_node(self, e: Basic, args: tuple[Basic, ...], name: str, limitvar: Optional[Symbol]
                           ) -> Optional[Basic]:
        return rewrite_named_node_through_sympy(e, args, name, limitvar)

    def expand_func_node(self, e: Basic) -> Optional[Basic]:
        return expand_func_node_through_sympy(e)

    def solve_first(self, equation: Expr, x: Symbol) -> Optional[Expr]:
        return solveset_first_through_sympy(equation, x)

    def simplify(self, e: Basic, ratio: float = 1.7, rational: Optional[bool] = False, inverse: bool = False,
                 doit: bool = True) -> Basic:
        return through_sympy(e, lambda s: sympy.simplify(s, ratio=ratio, rational=rational, inverse=inverse, doit=doit))

    def factor_foreign_integrals(self, e: Expr) -> Expr:
        def integrals(s: SymPyExpr) -> SymPyBasic:
            if s.has(sympy.Integral):
                return s.xreplace({i: sympy.factor_terms(i) for i in s.atoms(sympy.Integral)})
            return s
        return expr_through_sympy(e, integrals)

    def integrate(self, e: Expr, specs: Sequence[Union[Symbol, tuple[Symbol, Expr, Expr]]]) -> Expr:
        converted: list[Union[SymPyBasic, tuple[SymPyBasic, SymPyBasic, SymPyBasic]]] = []
        for a in specs:
            converted.append((to_sympy(a[0]), to_sympy(a[1]), to_sympy(a[2])) if isinstance(a, tuple) else to_sympy(a))
        return expr_through_sympy(e, lambda s: sympy.integrate(s, *converted))

    def fps(self, e: Expr, x: Optional[Symbol], x0: Expr, dir: int) -> Expr:
        sx = None if x is None else to_sympy(x)
        return expr_through_sympy(e, lambda s: sympy.fps(s, sx, to_sympy(x0), dir))

    def fourier_series(self, e: Expr, limits: Optional[tuple[Symbol, Expr, Expr]]) -> Expr:
        bounds = None if limits is None else (to_sympy(limits[0]), to_sympy(limits[1]), to_sympy(limits[2]))
        return expr_through_sympy(e, lambda s: sympy.fourier_series(s, bounds))

    def invert(self, e: Expr, g: Expr, gens: Sequence[Symbol]) -> Expr:
        return expr_through_sympy(e, lambda s: sympy.invert(s, to_sympy(g), *[to_sympy(v) for v in gens]))


register_bridge(SymPyBridge())
