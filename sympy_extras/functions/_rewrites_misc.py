"""The ``rewrite`` rules of the complex, integer, piecewise and
discontinuous functions (``Abs``, ``sign``, ``arg``, ``atan2``, ``re``,
``im``, ``floor``, ``ceiling``, ``frac``, ``Max``, ``Min``, ``Mod``,
``Heaviside``, ``DiracDelta``, ``SingularityFunction``,
``KroneckerDelta``, ``Piecewise``) and of the nodes which are not
functions (the logical connectives, ``Eq``, the sums and products), as
typed tables for :func:`sympy_extras.core.rewriting.rewrite`. Ported from
the ``_eval_rewrite_as_<name>`` methods of SymPy's classes (the modules
are listed below).

``Piecewise.rewrite(ITE)`` needs values which are truth values (symbols,
which are both); ``ITE.rewrite(Piecewise)`` needs branches which are
expressions (symbols again): the native ``Piecewise`` is an expression
and holds no truth values, where SymPy's holds both (the rules do not
apply then). ``PowerSet.rewrite(FiniteSet)`` gives the finite set of the
subsets (a :class:`~sympy_extras.sets.sets.SetOfSets`), which
``rewrite(PowerSet)`` turns back into the power set. Two SymPy bugs are
not ported: a condition which is a symbol is not the universal set (SymPy
rewrites ``Piecewise((a, p), (b, True))`` as ``a``), and a finite set of
sets is a power set only if it has ``2**n`` elements for the largest of
them with ``n`` elements (SymPy rewrites ``{EmptySet, {1}, {2}, {3}}`` as
``PowerSet({1})``). ``Piecewise.rewrite(KroneckerDelta)`` is refused
unless every value is finite everywhere by its form: SymPy's
``k*value + (1 - k)*rest`` is ``nan`` where a value is singular but not
chosen (see "``rewrite(KroneckerDelta)`` of a ``Piecewise``" in
``docs/conventions.md``).
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/functions/elementary/complexes.py, sympy/functions/elementary/trigonometric.py
# (atan2), sympy/functions/elementary/integers.py, sympy/functions/elementary/miscellaneous.py,
# sympy/core/mod.py, sympy/functions/elementary/piecewise.py, sympy/functions/special/delta_functions.py,
# sympy/functions/special/singularity_functions.py, sympy/functions/special/tensor_functions.py,
# sympy/logic/boolalg.py, sympy/core/relational.py, sympy/concrete/summations.py,
# sympy/concrete/products.py, sympy/sets/powerset.py, sympy/sets/sets.py (FiniteSet), Boolean.as_set
# and the _eval_as_set methods of sympy/logic/boolalg.py (the _eval_rewrite_as_<name> methods) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; tables keyed by (class, target) in place of methods; the
# rules of the nodes which are not expressions take and give any node;
# the sets of the conditions by the native solveset; two SymPy bugs fixed.
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import Optional

from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, true
from sympy_extras.core.mul import mul, neg
from sympy_extras.core.numbers import I, Integer, Rational
from sympy_extras.core.rewriting import NodeRule, RewriteHints, Rule, RuleKey
from sympy_extras.core.symbol import Symbol
from sympy_extras.sets.sets import Set

__all__ = ['rules', 'node_rules']

ZERO = Integer(0)
ONE = Integer(1)
HALF = Rational(1, 2)
MINUS_ONE = Integer(-1)


def _sub(a: Expr, b: Expr) -> Expr:
    return add(a, neg(b))


def _div(a: Expr, b: Expr) -> Expr:
    from sympy_extras.core.power import pow
    return mul(a, pow(b, Integer(-1)))


# -- complexes

# PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:re._eval_rewrite_as_im
def _re_im(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.functions.elementary.complexes import im
    a = node.args[0]
    assert isinstance(a, Expr)
    return _sub(a, mul(I, im(a)))


# PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:im._eval_rewrite_as_re
def _im_re(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.functions.elementary.complexes import re
    a = node.args[0]
    assert isinstance(a, Expr)
    return mul(neg(I), _sub(a, re(a)))


# PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:sign._eval_rewrite_as_Piecewise
def _sign_piecewise(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.core.relational import gt, lt
    from sympy_extras.functions.elementary.piecewise import piecewise
    a = args[0]
    if a.is_extended_real is True:
        return piecewise((ONE, gt(a, ZERO)), (Integer(-1), lt(a, ZERO)), (ZERO, True))
    return None


# PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:sign._eval_rewrite_as_Heaviside
def _sign_heaviside(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.functions.special.delta_functions import heaviside
    a = args[0]
    if a.is_extended_real is True:
        return add(mul(heaviside(a), Integer(2)), Integer(-1))
    return None


# PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:Abs._eval_rewrite_as_Heaviside
def _abs_heaviside(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.functions.special.delta_functions import heaviside
    a = args[0]
    if a.is_extended_real is True:
        return mul(a, _sub(heaviside(a), heaviside(neg(a))))
    return None


# PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:Abs._eval_rewrite_as_Piecewise
def _abs_piecewise(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.core.relational import ge
    from sympy_extras.functions.elementary.piecewise import piecewise
    a = args[0]
    if a.is_extended_real is True:
        return piecewise((a, ge(a, ZERO)), (neg(a), True))
    if a.is_imaginary is True:
        ia = mul(I, a)
        return piecewise((ia, ge(ia, ZERO)), (neg(ia), True))
    return None


# PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:Abs._eval_rewrite_as_sign
def _abs_sign(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.functions.elementary.complexes import sign
    return _div(args[0], sign(args[0]))


# PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:Abs._eval_rewrite_as_conjugate
def _abs_conjugate(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.core.power import sqrt
    from sympy_extras.functions.elementary.complexes import conjugate
    return sqrt(mul(args[0], conjugate(args[0])))


# PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:arg._eval_rewrite_as_atan2
def _arg_atan2(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.functions.elementary.complexes import atan2
    a = node.args[0]
    assert isinstance(a, Expr)
    x, y = a.as_real_imag()
    return atan2(y, x)


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:atan2._eval_rewrite_as_log
def _atan2_log(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.core.power import sqrt
    from sympy_extras.functions.elementary.exponential import log
    y, x = args
    return mul(neg(I), log(_div(add(x, mul(I, y)), sqrt(add(mul(x, x), mul(y, y))))))


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:atan2._eval_rewrite_as_atan
def _atan2_atan(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.core.numbers import nan, pi
    from sympy_extras.core.power import sqrt
    from sympy_extras.core.logic import and_
    from sympy_extras.core.relational import eq, lt, ne
    from sympy_extras.functions.elementary.complexes import im, re
    from sympy_extras.functions.elementary.piecewise import piecewise
    from sympy_extras.functions.elementary.trigonometric import atan
    y, x = args
    # on the negative imaginary axis x/sqrt(x**2) is -1 and atan2(0, x) is
    # pi (SymPy has 0 there): a branch of its own unless x is real
    below: list[tuple[Expr, Boolean]] = []
    if x.is_extended_real is not True:
        below.append((pi, and_(eq(re(x), ZERO), lt(im(x), ZERO))))
    return piecewise((mul(Integer(2), atan(_div(y, add(x, sqrt(add(mul(x, x), mul(y, y))))))), ne(y, ZERO)),
                     (pi, lt(re(x), ZERO)), *below, (ZERO, ne(x, ZERO)), (nan, True))


# PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:atan2._eval_rewrite_as_arg
def _atan2_arg(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.core.power import sqrt
    from sympy_extras.functions.elementary.complexes import abs_, arg
    from sympy_extras.functions.elementary.exponential import log
    y, x = args
    if x.is_extended_real is True and y.is_extended_real is True:
        return arg(add(x, mul(y, I)))
    n = add(x, mul(I, y))
    d = add(mul(x, x), mul(y, y))
    return _sub(arg(_div(n, sqrt(d))), mul(I, log(_div(abs_(n), sqrt(abs_(d))))))


# -- integers

# PORTED FROM SYMPY: sympy/functions/elementary/integers.py:floor._eval_rewrite_as_ceiling
def _floor_ceiling(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.functions.elementary.integers import ceiling
    return neg(ceiling(neg(args[0])))


# PORTED FROM SYMPY: sympy/functions/elementary/integers.py:floor._eval_rewrite_as_frac
def _floor_frac(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.functions.elementary.integers import frac
    return _sub(args[0], frac(args[0]))


# PORTED FROM SYMPY: sympy/functions/elementary/integers.py:ceiling._eval_rewrite_as_floor
def _ceiling_floor(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.functions.elementary.integers import floor
    return neg(floor(neg(args[0])))


# PORTED FROM SYMPY: sympy/functions/elementary/integers.py:ceiling._eval_rewrite_as_frac
def _ceiling_frac(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.functions.elementary.integers import frac
    return add(args[0], frac(neg(args[0])))


# PORTED FROM SYMPY: sympy/functions/elementary/integers.py:frac._eval_rewrite_as_floor
def _frac_floor(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.functions.elementary.integers import floor
    return _sub(args[0], floor(args[0]))


# PORTED FROM SYMPY: sympy/functions/elementary/integers.py:frac._eval_rewrite_as_ceiling
def _frac_ceiling(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.functions.elementary.integers import ceiling
    return add(args[0], ceiling(neg(args[0])))


# PORTED FROM SYMPY: sympy/core/mod.py:Mod._eval_rewrite_as_floor
def _mod_floor(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.functions.elementary.integers import floor
    a, b = args
    return _sub(a, mul(b, floor(_div(a, b))))


# -- Max and Min

def _lattice(node: Expr, args: tuple[Expr, ...]) -> Expr:
    """SymPy's ``self.func(*args)``: the maximum or minimum, evaluated."""
    from sympy_extras.functions.elementary.miscellaneous import Max, max_, min_
    return max_(*args) if isinstance(node, Max) else min_(*args)


# PORTED FROM SYMPY: sympy/functions/elementary/miscellaneous.py:MinMaxBase._eval_rewrite_as_Abs
def _minmax_abs(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.core.rewriting import rewrite
    from sympy_extras.functions.elementary.complexes import Abs, abs_
    from sympy_extras.functions.elementary.miscellaneous import Max
    rest = _lattice(node, args[1:])
    s = mul(add(args[0], rest), HALF)
    d = mul(abs_(_sub(args[0], rest)), HALF)
    result = add(s, d) if isinstance(node, Max) else _sub(s, d)
    rewritten = rewrite(result, (), Abs, hints)
    assert isinstance(rewritten, Expr)
    return rewritten


# PORTED FROM SYMPY: sympy/functions/elementary/miscellaneous.py:Max._eval_rewrite_as_Heaviside,
# Min._eval_rewrite_as_Heaviside
def _minmax_heaviside(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.functions.elementary.miscellaneous import Max
    from sympy_extras.functions.special.delta_functions import heaviside
    is_max = isinstance(node, Max)
    # (not SymPy's, whose arguments are a set: a node with a repeated
    # argument, Max(3, 3), was 6, each copy counted; and with Heaviside(0) =
    # 1/2, three or more arguments equal to the extreme one were off,
    # 3*x/4 for Max(x, y, z) at x = y = z: from three arguments on, the
    # first extreme argument is chosen, Heaviside(0, 1) against the later
    # ones and Heaviside(0, 0) against the earlier ones)
    distinct: list[Expr] = []
    for a in args:
        if a not in distinct:
            distinct.append(a)

    def step(j: Expr, i: Expr, h0: Optional[Expr]) -> Expr:
        difference = _sub(j, i) if is_max else _sub(i, j)
        return heaviside(difference) if h0 is None else heaviside(difference, h0)
    if len(distinct) < 3:
        return add(*[mul(j, mul(*[step(j, i, None) for i in distinct if i != j])) for j in distinct])
    return add(*[mul(j, mul(*[step(j, i, ZERO if b < a else ONE) for b, i in enumerate(distinct) if b != a]))
                 for a, j in enumerate(distinct)])


# PORTED FROM SYMPY: sympy/functions/elementary/miscellaneous.py:_minmax_as_Piecewise (Max and Min
# ._eval_rewrite_as_Piecewise)
def _minmax_piecewise(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.core.logic import and_
    from sympy_extras.core.relational import ge, le
    from sympy_extras.functions.elementary.miscellaneous import Max
    from sympy_extras.functions.elementary.piecewise import PairLike, piecewise
    relation = ge if isinstance(node, Max) else le
    pairs: list[PairLike] = []
    for i, a in enumerate(args):
        pairs.append((a, and_(*[relation(a, args[j]) for j in range(i + 1, len(args))])))
    return piecewise(*pairs)


# -- delta functions

# PORTED FROM SYMPY: sympy/functions/special/delta_functions.py:DiracDelta._eval_rewrite_as_Piecewise
def _dirac_piecewise(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.core.relational import eq
    from sympy_extras.functions.elementary.piecewise import piecewise
    from sympy_extras.functions.special.delta_functions import DiracDelta
    if len(args) == 1:
        return piecewise((DiracDelta(ZERO), eq(args[0], ZERO)), (ZERO, True))
    return None


def _linear_step(e: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(c, r)`` for ``e = c*(x - r)`` with a real ``c`` of known sign,
    ``None`` for the others."""
    c = e.diff(x)
    if c.has(x) or not (c.is_positive is True or c.is_negative is True):
        return None
    return c, mul(MINUS_ONE, e.subs(x, ZERO), c**MINUS_ONE)


def _only_symbol(node: Expr, function: str) -> Symbol:
    free = node.free_symbols
    if len(free) != 1:
        raise TypeError('rewrite(SingularityFunction) does not support arguments with more that one variable.')
    x = next(iter(free))
    assert isinstance(x, Symbol)
    return x


# PORTED FROM SYMPY: sympy/functions/special/delta_functions.py:DiracDelta._eval_rewrite_as_SingularityFunction
def _dirac_singularity(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    """``DiracDelta(x - r, k) = <x - r>**(-k - 1)`` for the simple roots
    ``r`` of the argument with their factors: ``DiracDelta(2*x - 2)`` is
    ``<x - 1>**(-1)/2`` (SymPy takes one root and no factor), or the
    singularity function of the whole argument."""
    from sympy_extras.functions.elementary.complexes import abs_
    from sympy_extras.functions.special.singularity_functions import SingularityFunction
    from sympy_extras.integrals.deltafunctions import simple_real_roots
    order = args[1] if len(args) > 1 else ZERO
    exponent = add(neg(order), MINUS_ONE)
    if add(exponent, Integer(4)).is_negative is True:
        return None
    if args[0].is_zero is True:
        return SingularityFunction(ZERO, ZERO, exponent)
    x = _only_symbol(node, 'DiracDelta')
    linear = _linear_step(args[0], x)
    if linear is not None:
        c, r = linear
        return mul(SingularityFunction(x, r, exponent), (abs_(c) * c**order)**MINUS_ONE)
    poly = args[0].as_poly(x) if order == ZERO else None
    roots = simple_real_roots(poly, x) if poly is not None else None
    if roots:
        slope = abs_(args[0].diff(x))
        return add(*[mul(SingularityFunction(x, r, MINUS_ONE), slope.subs(x, r)**MINUS_ONE) for r in roots])
    return SingularityFunction(args[0], ZERO, exponent)


def _h0(args: tuple[Expr, ...]) -> Expr:
    return args[1] if len(args) > 1 else HALF


# PORTED FROM SYMPY: sympy/functions/special/delta_functions.py:Heaviside._eval_rewrite_as_Piecewise
def _heaviside_piecewise(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.core.relational import eq, le, lt
    from sympy_extras.functions.elementary.piecewise import piecewise
    a, h0 = args[0], _h0(args)
    if h0 == ZERO:
        return piecewise((ZERO, le(a, ZERO)), (ONE, True))
    if h0 == ONE:
        return piecewise((ZERO, lt(a, ZERO)), (ONE, True))
    return piecewise((ZERO, lt(a, ZERO)), (h0, eq(a, ZERO)), (ONE, True))


# PORTED FROM SYMPY: sympy/functions/special/delta_functions.py:Heaviside._eval_rewrite_as_sign
def _heaviside_sign(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.core.relational import eq, ne
    from sympy_extras.functions.elementary.complexes import sign
    from sympy_extras.functions.elementary.piecewise import piecewise
    from sympy_extras.functions.special.delta_functions import heaviside
    a, h0 = args[0], _h0(args)
    if a.is_extended_real is True:
        half_sign = mul(add(sign(a), ONE), HALF)
        pw1 = piecewise((half_sign, ne(a, ZERO)), (heaviside(ZERO, h0), True))
        return piecewise((half_sign, eq(heaviside(ZERO, h0), HALF)), (pw1, True))
    return None


# PORTED FROM SYMPY: sympy/functions/special/delta_functions.py:Heaviside._eval_rewrite_as_SingularityFunction
def _heaviside_singularity(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    # SymPy's first case, self == Heaviside(0), never holds: Heaviside(0) is
    # evaluated (to H0)
    from sympy_extras.functions.special.singularity_functions import SingularityFunction
    x = _only_symbol(node, 'Heaviside')
    linear = _linear_step(args[0], x)
    if linear is None:
        # (not SymPy's, <x - r>**0 for the first root r: Heaviside(x**2 - 1) at 0 was 1)
        return SingularityFunction(args[0], ZERO, ZERO)
    c, r = linear
    if c.is_positive is True:
        return SingularityFunction(x, r, ZERO)
    return SingularityFunction(neg(x), neg(r), ZERO)


# PORTED FROM SYMPY: sympy/functions/special/singularity_functions.py:SingularityFunction._eval_rewrite_as_Piecewise
def _singularity_piecewise(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.core.numbers import oo
    from sympy_extras.core.power import pow
    from sympy_extras.core.relational import eq, ge
    from sympy_extras.functions.elementary.piecewise import piecewise
    x, a, n = [t for t in node.args if isinstance(t, Expr)]
    if n in (Integer(-1), Integer(-2), Integer(-3), Integer(-4)):
        return piecewise((oo, eq(_sub(x, a), ZERO)), (ZERO, True))
    if n.is_nonnegative is True:
        return piecewise((pow(_sub(x, a), n), ge(_sub(x, a), ZERO)), (ZERO, True))
    return None


# PORTED FROM SYMPY: sympy/functions/special/singularity_functions.py:SingularityFunction._eval_rewrite_as_Heaviside
# (also _eval_rewrite_as_DiracDelta and _eval_rewrite_as_HeavisideDiracDelta)
def _singularity_heaviside(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.core.power import pow
    from sympy_extras.functions.special.delta_functions import dirac_delta, heaviside
    x, a, n = [t for t in node.args if isinstance(t, Expr)]
    for order in (4, 3, 2, 1):
        if n == Integer(-order):
            # (SymPy differentiates Heaviside(x - a) in a symbol of x, with the factor of the chain rule:
            # <2*x>**(-1) was 2*DiracDelta(2*x), and a KeyError without a symbol)
            return dirac_delta(_sub(x, a), Integer(order - 1))
    if n.is_nonnegative is True:
        return mul(pow(_sub(x, a), n), heaviside(_sub(x, a), ONE))
    return None


# PORTED FROM SYMPY: sympy/functions/special/tensor_functions.py:KroneckerDelta._eval_rewrite_as_Piecewise
def _kronecker_piecewise(node: Expr, args: tuple[Expr, ...], hints: RewriteHints) -> Optional[Expr]:
    from sympy_extras.core.relational import ne
    from sympy_extras.functions.elementary.piecewise import piecewise
    i, j = args[0], args[1]
    return piecewise((ZERO, ne(i, j)), (ONE, True))


def rules() -> dict[RuleKey, Rule]:
    """The rules of expressions keyed by (the class of the node, the
    target class or SymPy name)."""
    from sympy_extras.core.mod import Mod
    from sympy_extras.functions.elementary import complexes as c, integers as n, miscellaneous as m
    from sympy_extras.functions.special.delta_functions import DiracDelta, Heaviside
    from sympy_extras.functions.special.singularity_functions import SingularityFunctionNode
    from sympy_extras.functions.special.tensor_functions import KroneckerDeltaNode
    table: dict[RuleKey, Rule] = {
        (c.Re, c.Im): _re_im, (c.Im, c.Re): _im_re,
        (c.Sign, 'Piecewise'): _sign_piecewise, (c.Sign, Heaviside): _sign_heaviside,
        (c.Abs, Heaviside): _abs_heaviside, (c.Abs, 'Piecewise'): _abs_piecewise, (c.Abs, c.Sign): _abs_sign,
        (c.Abs, c.Conjugate): _abs_conjugate, (c.Arg, c.Atan2): _arg_atan2,
        (c.Atan2, 'log'): _atan2_log, (c.Atan2, 'atan'): _atan2_atan, (c.Atan2, c.Arg): _atan2_arg,
        (n.Floor, n.Ceiling): _floor_ceiling, (n.Floor, n.Frac): _floor_frac,
        (n.Ceiling, n.Floor): _ceiling_floor, (n.Ceiling, n.Frac): _ceiling_frac,
        (n.Frac, n.Floor): _frac_floor, (n.Frac, n.Ceiling): _frac_ceiling, (Mod, n.Floor): _mod_floor,
        (m.MinMaxBase, c.Abs): _minmax_abs, (m.MinMaxBase, Heaviside): _minmax_heaviside,
        (m.MinMaxBase, 'Piecewise'): _minmax_piecewise,
        (DiracDelta, 'Piecewise'): _dirac_piecewise, (DiracDelta, SingularityFunctionNode): _dirac_singularity,
        (Heaviside, 'Piecewise'): _heaviside_piecewise, (Heaviside, c.Sign): _heaviside_sign,
        (Heaviside, SingularityFunctionNode): _heaviside_singularity,
        (SingularityFunctionNode, 'Piecewise'): _singularity_piecewise,
        (SingularityFunctionNode, Heaviside): _singularity_heaviside,
        (SingularityFunctionNode, DiracDelta): _singularity_heaviside,
        (SingularityFunctionNode, 'HeavisideDiracDelta'): _singularity_heaviside,
        (KroneckerDeltaNode, 'Piecewise'): _kronecker_piecewise}
    return table


# -- the nodes which are not expressions, or whose result is not one

def _finite_everywhere(e: Expr) -> bool:
    """Whether ``e`` is finite at every finite value of its symbols,
    shown by its form: symbols and finite numbers under sums, products,
    powers with a nonnegative rational exponent or a positive base, and
    functions which have no poles (``exp``, ``sin``, ``cos``, ``sinh``,
    ``cosh``, ``Abs``, ``re``, ``im``, ``conjugate``, ``sign``,
    ``Heaviside``, ``KroneckerDelta``, ``Max``, ``Min``, ``floor``,
    ``ceiling``, ``frac``). ``False`` for anything else, which may be
    finite as well."""
    from sympy_extras.core.add import Add
    from sympy_extras.core.power import Pow
    from sympy_extras.functions.elementary import complexes as c
    from sympy_extras.functions.elementary import integers as n
    from sympy_extras.functions.elementary import miscellaneous as m
    from sympy_extras.functions.elementary.exponential import Exp
    from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    from sympy_extras.functions.special.delta_functions import Heaviside
    from sympy_extras.functions.special.tensor_functions import KroneckerDeltaNode
    from sympy_extras.core.mul import Mul
    if isinstance(e, Symbol):
        return True
    if not e.free_symbols:
        return e.is_finite is True
    if isinstance(e, (Add, Mul)):
        return all(isinstance(a, Expr) and _finite_everywhere(a) for a in e.args)
    if isinstance(e, Pow):
        if isinstance(e.exp, Rational) and e.exp.is_nonnegative is True:
            return _finite_everywhere(e.base)
        return not e.base.free_symbols and e.base.is_positive is True and _finite_everywhere(e.exp)
    entire = (Exp, Sin, Cos, Sinh, Cosh, c.Abs, c.Re, c.Im, c.Conjugate, c.Sign, Heaviside, KroneckerDeltaNode,
              m.MinMaxBase, n.Floor, n.Ceiling, n.Frac)
    if isinstance(e, entire):
        return all(isinstance(a, Expr) and _finite_everywhere(a) for a in e.args)
    return False


# PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:Piecewise._eval_rewrite_as_KroneckerDelta
def _piecewise_kronecker(node: Basic, args: tuple[Basic, ...], hints: RewriteHints) -> Optional[Basic]:
    from sympy_extras.core.logic import And, Not, Or
    from sympy_extras.core.relational import Eq, Ne
    from sympy_extras.functions.elementary.piecewise import ExprCondPair
    from sympy_extras.functions.special.tensor_functions import KroneckerDelta

    def as_delta(cond: Boolean) -> Optional[Expr]:
        if isinstance(cond, Eq):
            return KroneckerDelta(cond.lhs, cond.rhs)
        if isinstance(cond, Ne):
            return _sub(ONE, KroneckerDelta(cond.lhs, cond.rhs))
        if not isinstance(cond, (And, Or, Not)):
            return None  # SymPy's UnrecognizedCondition
        parts: list[Expr] = []
        for c in cond.args:
            if not isinstance(c, Boolean):
                return None
            k = as_delta(c)
            if k is None:
                return None
            parts.append(k)
        if isinstance(cond, And):
            return mul(*parts)
        product = mul(*[_sub(ONE, k) for k in parts])
        return _sub(ONE, product) if isinstance(cond, Or) else product

    conditions: list[tuple[Expr, Boolean]] = []
    true_value: Optional[Expr] = None
    for pair in args:
        if not isinstance(pair, ExprCondPair):
            return None
        value, cond = pair.expr, pair.cond
        if isinstance(cond, (And, Or, Not, Eq, Ne)) and type(cond) in (And, Or, Not, Eq, Ne):
            conditions.append((value, cond))
        elif cond == true:
            if true_value is None:
                true_value = value
        else:
            return None
    if true_value is None:
        return None
    # (not SymPy's: k*value + (1 - k)*rest takes every value at every
    # point, 0*zoo is nan where a value is singular but not chosen, so the
    # rewrite is refused unless every value is finite everywhere:
    # Piecewise((1/x, Ne(x, 0)), (0, True)) became (1 -
    # KroneckerDelta(0, x))/x, nan at x = 0 for 0, sympy/sympy#32181 PC7)
    if not all(_finite_everywhere(value) for value, _ in conditions) or not _finite_everywhere(true_value):
        return None
    result = true_value
    for value, cond in conditions[::-1]:
        k = as_delta(cond)
        if k is None:
            return None
        result = add(mul(k, value), mul(_sub(ONE, k), result))
    return result


# PORTED FROM SYMPY: sympy/logic/boolalg.py:And._eval_rewrite_as_Nor
def _and_nor(node: Basic, args: tuple[Basic, ...], hints: RewriteHints) -> Optional[Basic]:
    from sympy_extras.core.logic import Nor, not_
    return Nor(*[not_(a) for a in node.args if isinstance(a, Boolean)])


# PORTED FROM SYMPY: sympy/logic/boolalg.py:Or._eval_rewrite_as_Nand
def _or_nand(node: Basic, args: tuple[Basic, ...], hints: RewriteHints) -> Optional[Basic]:
    from sympy_extras.core.logic import Nand, not_
    return Nand(*[not_(a) for a in node.args if isinstance(a, Boolean)])


def _parity_terms(n: int, odd: bool) -> list[list[int]]:
    """SymPy's ``_get_odd_parity_terms`` and ``_get_even_parity_terms``:
    the binary words of length ``n`` (most significant digit first) with
    an odd or an even number of ones."""
    words = [[(i >> (n - 1 - k)) & 1 for k in range(n)] for i in range(2**n)]
    return [w for w in words if sum(w) % 2 == (1 if odd else 0)]


# PORTED FROM SYMPY: sympy/logic/boolalg.py:Xor._eval_rewrite_as_Or, Xor._eval_rewrite_as_And
# (with _convert_to_varsSOP, _convert_to_varsPOS)
def _xor_normal_form(node: Basic, disjunctive: bool) -> Optional[Basic]:
    from sympy_extras.core.logic import and_, not_, or_
    variables = [a for a in node.args if isinstance(a, Boolean)]
    if len(variables) != len(node.args):
        return None
    if disjunctive:
        return or_(*[and_(*[v if bit == 1 else not_(v) for v, bit in zip(variables, word)])
                     for word in _parity_terms(len(variables), True)])
    return and_(*[or_(*[v if bit == 0 else not_(v) for v, bit in zip(variables, word)])
                  for word in _parity_terms(len(variables), False)])


def _xor_or(node: Basic, args: tuple[Basic, ...], hints: RewriteHints) -> Optional[Basic]:
    return _xor_normal_form(node, True)


def _xor_and(node: Basic, args: tuple[Basic, ...], hints: RewriteHints) -> Optional[Basic]:
    return _xor_normal_form(node, False)


# PORTED FROM SYMPY: sympy/core/relational.py:Equality._eval_rewrite_as_Add (evaluate=True; deprecated in SymPy 1.13)
def _eq_add(node: Basic, args: tuple[Basic, ...], hints: RewriteHints) -> Optional[Basic]:
    if len(args) != 2 or not isinstance(args[0], Expr) or not isinstance(args[1], Expr):
        return None
    lhs, rhs = args[0], args[1]
    if lhs == ZERO:
        return rhs
    if rhs == ZERO:
        return lhs
    return _sub(lhs, rhs)


# PORTED FROM SYMPY: sympy/concrete/summations.py:Sum._eval_rewrite_as_Product
def _sum_product(node: Basic, args: tuple[Basic, ...], hints: RewriteHints) -> Optional[Basic]:
    from sympy_extras.concrete.expr_with_limits import Sum, product_
    from sympy_extras.functions.elementary.exponential import exp, log
    if not isinstance(node, Sum):
        return None
    if node.function.is_extended_real is True:
        return log(product_(exp(node.function), *node.limits))
    return None


# PORTED FROM SYMPY: sympy/concrete/products.py:Product._eval_rewrite_as_Sum
def _product_sum(node: Basic, args: tuple[Basic, ...], hints: RewriteHints) -> Optional[Basic]:
    from sympy_extras.concrete.expr_with_limits import Product, sum_
    from sympy_extras.functions.elementary.exponential import exp, log
    if not isinstance(node, Product):
        return None
    return exp(sum_(log(node.function), *node.limits))


# -- Piecewise and ITE

# PORTED FROM SYMPY: sympy/logic/boolalg.py:Boolean.as_set, And._eval_as_set, Or._eval_as_set,
# Not._eval_as_set, ITE._eval_as_set, BooleanTrue.as_set, BooleanFalse.as_set
def _condition_set(c: Boolean, x: Symbol) -> Set:
    """The real values of ``x`` where the condition of one variable holds
    (SymPy's ``as_set``); ``NotImplementedError`` when it is not known (a
    condition which is a symbol: SymPy's universal set, a bug)."""
    from sympy_extras.core.logic import ITE, And, BooleanFalse, BooleanTrue, Not, Or
    from sympy_extras.core.relational import Relational
    from sympy_extras.logic.boolalg import to_nnf
    from sympy_extras.sets import ConditionSet, EmptySet, Reals, UniversalSet, complement, intersection, union
    from sympy_extras.solvers.solveset import solveset
    if isinstance(c, BooleanTrue):
        return UniversalSet
    if isinstance(c, BooleanFalse):
        return EmptySet
    if isinstance(c, And):
        return intersection(*[_condition_set(a, x) for a in c.args])
    if isinstance(c, Or):
        return union(*[_condition_set(a, x) for a in c.args])
    if isinstance(c, Not):
        return complement(Reals, _condition_set(c.arg, x))
    if isinstance(c, ITE):
        return _condition_set(to_nnf(c), x)
    if isinstance(c, Relational):
        found = solveset(c, x, Reals)
        if isinstance(found, ConditionSet):
            raise NotImplementedError('the set of %s' % (c,))
        return found
    raise NotImplementedError('the set of %s' % (c,))


def _as_set(c: Boolean) -> Set:
    """SymPy's ``Boolean.as_set``: conditions of one variable only."""
    from sympy_extras.core.sorting import ordered
    free = [s for s in ordered(c.free_symbols) if isinstance(s, Symbol)]
    if len(free) != 1:
        raise NotImplementedError('Sorry, as_set has not yet been implemented for multivariate expressions')
    return _condition_set(c, free[0])


def _canonical(b: Boolean) -> Boolean:
    """SymPy's ``_canonical``: the relations in canonical form."""
    from sympy_extras.core.logic import to_boolean
    from sympy_extras.core.relational import Relational
    reps: dict[Basic, Basic] = {r: r.canonical for r in b.atoms(Relational) if isinstance(r, Relational)}
    return to_boolean(b._xreplace_evaluated(reps))


# PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:Piecewise._eval_rewrite_as_ITE
def _piecewise_ite(node: Basic, args: tuple[Basic, ...], hints: RewriteHints) -> Optional[Basic]:
    from sympy_extras.core.logic import Or, ite
    from sympy_extras.core.sorting import ordered
    from sympy_extras.core.relational import Relational
    from sympy_extras.functions.elementary.piecewise import ExprCondPair
    from sympy_extras.sets import EmptySet, Reals, UniversalSet, union
    pairs = [p for p in args if isinstance(p, ExprCondPair)]
    if len(pairs) != len(args):
        return None
    items: list[tuple[Boolean, Boolean]] = []
    for p in pairs:
        if not isinstance(p.expr, Boolean):
            return None  # SymPy's TypeError: the values must be truth values
        items.append((p.expr, p.cond))
    default = any(c == true for _, c in items)
    byfree: dict[Symbol, Set] = {}
    # variables not known to be real that appear in an Eq or Ne: their sets
    # are taken over the reals, so covering the reals does not make the
    # condition true (Ne(z, I) holds for every real z, not at z = I; SymPy
    # collapses Piecewise((a, Ne(z, I)), (b, True)) to a)
    complex_equality: set[Symbol] = set()
    end: Optional[int] = None
    for i, (_, cond) in enumerate(items):
        if cond == true:
            end = i
            break
        covers = False
        for c in cond.args if isinstance(cond, Or) else (cond,):
            if not isinstance(c, Boolean):
                return None
            free = [s for s in ordered(c.free_symbols) if isinstance(s, Symbol)]
            if not free:
                # (SymPy pops from an empty set, sympy/sympy#32181 PC11: a
                # condition without symbols, Eq(f(0), 1), covers nothing
                # by itself, as a multivariate one)
                if not default:
                    return None
                continue
            x = free[0]
            byfree.setdefault(x, EmptySet)
            if x.is_real is not True and any(isinstance(r, Relational) and r.rel_op in ('==', '!=')
                                             for r in c.atoms(Relational)):
                complex_equality.add(x)
            try:
                byfree[x] = union(byfree[x], _as_set(c))
            except NotImplementedError:
                if not default:
                    return None  # SymPy's NotImplementedError: multivariate conditions without a default
            if (byfree[x] == UniversalSet or byfree[x] == Reals) and x not in complex_equality:
                # the condition collapses to True
                covers = True
                break
        if covers:
            end = i
            break
    if end is None:
        return None  # SymPy's ValueError: the conditions do not cover the reals
    last: Boolean = items[end][0]
    for a, c in reversed(items[:end]):
        last = ite(c, a, last)
    return _canonical(last)


# PORTED FROM SYMPY: sympy/logic/boolalg.py:ITE._eval_rewrite_as_Piecewise
def _ite_piecewise(node: Basic, args: tuple[Basic, ...], hints: RewriteHints) -> Optional[Basic]:
    from sympy_extras.functions.elementary.piecewise import piecewise
    if len(args) != 3:
        return None
    c, a, b = args
    if isinstance(c, Boolean) and isinstance(a, Expr) and isinstance(b, Expr):
        return piecewise((a, c), (b, true))
    if not all(isinstance(t, Boolean) for t in args):
        # a branch rewritten into a Piecewise beside a branch which is not
        # an expression: the node as it is (SymPy's Piecewise holds both)
        return node
    return None  # the native Piecewise holds expressions only


# -- PowerSet and the finite sets of sets

# PORTED FROM SYMPY: sympy/sets/powerset.py:PowerSet._eval_rewrite_as_FiniteSet
def _powerset_finiteset(node: Basic, args: tuple[Basic, ...], hints: RewriteHints) -> Optional[Basic]:
    from sympy_extras.sets import PowerSet, finite_elements
    if not isinstance(node, PowerSet):
        return None
    # SymPy's rule looks at the argument of the node, not at the argument
    # rewritten: PowerSet(PowerSet(EmptySet)) is PowerSet({EmptySet})
    if finite_elements(node.arg) is None:
        return None
    return node.arg.powerset()


# PORTED FROM SYMPY: sympy/sets/sets.py:FiniteSet._eval_rewrite_as_PowerSet
def _finiteset_powerset(node: Basic, args: tuple[Basic, ...], hints: RewriteHints) -> Optional[Basic]:
    from itertools import combinations
    from sympy_extras.sets import PowerSet, finite_elements
    from sympy_extras.sets.sets import _finite_of
    n = len(args)
    if not (n and not n & (n - 1)):
        return None
    sets: list[Set] = []
    for a in args:
        if not isinstance(a, Set) or finite_elements(a) is None:
            return None
        sets.append(a)
    biggest = max(sets, key=lambda s: len(finite_elements(s) or ()))
    elements = finite_elements(biggest) or ()
    if n != 2**len(elements):
        return None  # SymPy's bug: {EmptySet, {1}, {2}, {3}} is not PowerSet({1})
    for k in range(len(elements) + 1):
        for sub in combinations(elements, k):
            if _finite_of(sub) not in sets:
                return None
    return PowerSet(biggest)


def node_rules() -> dict[RuleKey, NodeRule]:
    """The rules of the nodes which are not expressions, or whose result
    is not one, keyed by (the class of the node, the target)."""
    from sympy_extras.concrete.expr_with_limits import Product, Sum
    from sympy_extras.core.logic import ITE, And, Or, Xor
    from sympy_extras.core.relational import Eq
    from sympy_extras.functions.elementary.piecewise import Piecewise
    from sympy_extras.functions.special.tensor_functions import KroneckerDeltaNode
    from sympy_extras.sets import FiniteSet, PointSet, PowerSet, SetOfSets
    table: dict[RuleKey, NodeRule] = {
        (Piecewise, KroneckerDeltaNode): _piecewise_kronecker, (And, 'Nor'): _and_nor, (Or, 'Nand'): _or_nand,
        (Xor, Or): _xor_or, (Xor, And): _xor_and, (Eq, 'Add'): _eq_add, (Sum, Product): _sum_product,
        (Product, Sum): _product_sum, (Piecewise, ITE): _piecewise_ite, (ITE, 'Piecewise'): _ite_piecewise,
        (PowerSet, 'FiniteSet'): _powerset_finiteset, (SetOfSets, PowerSet): _finiteset_powerset,
        # the elements of these finite sets are expressions or tuples, never
        # finite sets: SymPy's rule gives nothing
        (FiniteSet, PowerSet): _finiteset_powerset, (PointSet, PowerSet): _finiteset_powerset}
    return table

