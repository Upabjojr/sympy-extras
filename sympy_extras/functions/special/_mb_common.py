"""Helpers shared by the Struve, Anger–Weber, Lommel, Kelvin, Whittaker
and parabolic cylinder functions (:mod:`.struve`, :mod:`.lommel`,
:mod:`.kelvin`, :mod:`.whittaker`, :mod:`.parabolic_cylinder`): the
mpmath values, the conditions of the isolated parameter values where a
formula fails, G-functions with their cancelling parameters removed, and
the series at a zero of the argument from a form whose expansion is
known.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import mpmath

from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import DefinedFunction
from sympy_extras.core.logic import Boolean
from sympy_extras.core.numbers import Integer
from sympy_extras.core.symbol import Symbol

__all__ = ['mp_value', 'vanishes_at_zero', 'nonpositive_integer', 'nonpositive_integer_condition',
           'integer_condition', 'Lazy', 'with_cases', 'g_function', 'series_at_zero', 'OrderArgumentFunction']


def mp_value(f: Callable[[], mpmath.mpc]) -> Optional[mpmath.mpc]:
    """``f()`` as a complex mpmath number, ``None`` where mpmath raises (a
    pole, a sum which does not converge) or gives an infinite value."""
    try:
        value = mpmath.mpc(f())
    except (ValueError, ZeroDivisionError, OverflowError, mpmath.libmp.NoConvergence):
        return None
    if not mpmath.isfinite(value):
        return None
    return value


def vanishes_at_zero(z: Expr, x: Symbol) -> bool:
    """Whether ``z`` depends on ``x`` and is 0 at ``x = 0``."""
    if not z.has(x):
        return False
    at = z.subs(x, Integer(0))
    return isinstance(at, Expr) and at.is_zero is True


def nonpositive_integer(e: Expr) -> Optional[bool]:
    """Whether ``e`` is an integer ``<= 0``: ``None`` when unknown."""
    if e.is_integer is False or e.is_positive is True:
        return False
    if e.is_integer is True and e.is_nonpositive is True:
        return True
    return None


def integer_condition(e: Expr) -> Boolean:
    """``Contains(e, Integers)``."""
    from sympy_extras.assumptions.facts import element
    from sympy_extras.sets import Integers
    return element(e, Integers)


def nonpositive_integer_condition(e: Expr) -> Boolean:
    """``Contains(e, Integers) & (e <= 0)``, ``True`` or ``False`` when
    known."""
    from sympy_extras.core.logic import BooleanFalse, and_, false, true
    from sympy_extras.core.relational import le
    known = nonpositive_integer(e)
    if known is not None:
        return true if known else false
    integer = integer_condition(e)
    if isinstance(integer, BooleanFalse) or e.is_extended_real is False:
        return false
    return and_(integer, le(e, Integer(0)))


#: a value built on demand (a form not defined at other parameters must
#: not be built there: ``meijerg`` refuses some)
Lazy = Callable[[], Expr]


def with_cases(generic: Lazy, cases: Sequence[tuple[Lazy, Boolean]]) -> Expr:
    """``generic()`` with the isolated parameter values where it fails as
    cases (the first of ``cases`` first): ``Piecewise((v1, c1), ...,
    (generic, True))``; the value of the first case whose condition is
    ``True`` (the earlier ones ``False``), ``generic()`` alone when every
    condition is ``False``."""
    from sympy_extras.core.logic import BooleanFalse, BooleanTrue, true
    from sympy_extras.functions.elementary.piecewise import piecewise
    pairs: list[tuple[ExprLike, Boolean]] = []
    for value, condition in cases:
        if isinstance(condition, BooleanFalse):
            continue
        if isinstance(condition, BooleanTrue) and not pairs:
            return value()
        pairs.append((value(), condition))
        if isinstance(condition, BooleanTrue):
            return piecewise(*pairs)
    if not pairs:
        return generic()
    pairs.append((generic(), true))
    return piecewise(*pairs)


def g_function(an: Sequence[ExprLike], aother: Sequence[ExprLike], bm: Sequence[ExprLike],
               bother: Sequence[ExprLike], z: ExprLike) -> Expr:
    """``meijerg(an, aother, bm, bother, z)`` with the parameters which
    cancel removed: an ``a`` of ``aother`` equal to a ``b`` of ``bm``, an
    ``a`` of ``an`` equal to a ``b`` of ``bother`` (their gamma functions
    cancel in the Mellin–Barnes integral). mpmath's ``meijerg`` does not
    cancel them and is wrong with them: ``meijerg([[], [1]], [[1/2, 1,
    -1/2, 0], [1]], 1/4)`` is not ``meijerg([[], []], [[1/2, -1/2, 0],
    [1]], 1/4)``."""
    from sympy_extras.functions.special.hyper import meijerg
    a_n, a_other = [to_expr(a) for a in an], [to_expr(a) for a in aother]
    b_m, b_other = [to_expr(b) for b in bm], [to_expr(b) for b in bother]
    for upper, lower in ((a_other, b_m), (a_n, b_other)):
        for a in list(upper):
            if a in lower:
                upper.remove(a)
                lower.remove(a)
    return meijerg(a_n, a_other, b_m, b_other, z)


def series_at_zero(f: DefinedFunction, form: Callable[[], Optional[Expr]], x: Symbol, n: int,
                   logx: Optional[Expr], cdir: Expr) -> Expr:
    """The series of ``f`` in ``x``: where its last argument vanishes at
    ``x = 0``, that of ``form()`` (an expression of ``f`` valid near the
    zero whose terms have series of their own), else the generic Taylor
    series."""
    z = f.args[-1]
    if isinstance(z, Expr) and vanishes_at_zero(z, x) and not any(
            isinstance(a, Expr) and a.has(x) for a in f.args[:-1]):
        written = form()
        if written is not None:
            return written._eval_nseries(x, n, logx, cdir)
    return DefinedFunction._eval_nseries(f, x, n, logx, cdir)


class OrderArgumentFunction(DefinedFunction):
    """A function of parameters and an argument (the last), with the
    generic Taylor series off the zeros of the argument and the conjugate
    ``f(conjugate(params), conjugate(z))`` (off the negative real axis,
    unless the class is entire in ``z``)."""

    generic_nseries = True
    #: the function is entire in its argument (no cut on the negative axis)
    entire: bool = False

    @classmethod
    def unpolarified(cls, args: Sequence[Expr]) -> Optional[Expr]:
        """The function with the polar numbers of its parameters (and of
        its argument when it is entire) made ordinary numbers, ``None``
        when there is none: the functions are entire in their parameters
        (``hyperexpand`` leaves ``exp_polar(I*pi)`` in them)."""
        from sympy_extras.functions.elementary.complexes import unpolarify
        parameters = [unpolarify(a) for a in args[:-1]]
        z = unpolarify(args[-1]) if cls.entire_in_argument(parameters) else args[-1]
        if parameters == list(args[:-1]) and z == args[-1]:
            return None
        return cls.apply(*parameters, z)

    @classmethod
    def entire_in_argument(cls, parameters: Sequence[Expr]) -> bool:
        """Whether the function of these parameters is entire in its
        argument (``struveh`` of an integer order is)."""
        return cls.entire

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        args = [a for a in self.args if isinstance(a, Expr)]
        z = args[-1]
        if self.entire_in_argument(args[:-1]) or z.is_extended_negative is False:
            return type(self).apply(*[conjugate(a) for a in args])
        return None

    def _real_parameters(self) -> bool:
        from sympy_extras.core.assumptions import facts_of
        return all(facts_of(a).get('extended_real', False) and facts_of(a).get('finite', False)
                   for a in self.args[:-1] if isinstance(a, Expr))

    def _eval_facts(self) -> dict[str, bool]:
        from sympy_extras.core.assumptions import facts_of
        facts: dict[str, bool] = {'commutative': True}
        z = self.args[-1]
        if not isinstance(z, Expr):
            return facts
        argument = facts_of(z)
        if self._real_parameters() and (argument.get('positive', False)
                                        or (self.entire and argument.get('extended_real', False)
                                            and argument.get('finite', False))):
            facts['extended_real'] = True
        return facts
