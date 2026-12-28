"""Conversion of Python and SymPy objects to the expression tree.

``sympify`` accepts the nodes of this core, Python integers, floats,
fractions and booleans, strings (read by the native parser,
:mod:`~sympy_extras.core.parsing`, with or without evaluation; what is
outside its grammar by the registered bridge: SymPy's ``parse_expr`` in
:mod:`sympy_extras.interop.parsing`),
tuples and lists (which become :class:`~sympy_extras.core.containers.Tuple`),
dictionaries (:class:`~sympy_extras.core.containers.Dict`) and SymPy objects
(converted by :func:`~sympy_extras.interop.from_sympy`).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Mapping, Sequence, Union

from .basic import Basic

__all__ = ['sympify', 'SympifyError', 'SympifyLike']

#: what ``sympify`` accepts (at run time a foreign object too, converted
#: by the registered bridge; typed callers convert it themselves)
SympifyLike = Union[Basic, int, float, Fraction, bool, str, Sequence['SympifyLike'],
    Mapping['SympifyLike', 'SympifyLike']]


class SympifyError(ValueError):
    """``sympify`` was given something it cannot convert."""


def sympify(a: SympifyLike) -> Basic:
    """``a`` as a node of the expression tree.

    A string is read by the native parser (:mod:`~sympy_extras.core.parsing`)
    with and without evaluation (``evaluate(False)``: its unevaluated
    trees, not those of SymPy's ``parse_expr(evaluate=False)``, which
    evaluated the operands of ``%`` and cancelled ``-(-x)``); what is
    outside its grammar goes to the registered bridge. Python's builtin
    functions are symbols as names (``id``), ``abs(x)`` is ``Abs(x)``; see
    docs/conventions.md, "Strings without evaluation, and Python's names".

    Examples
    ========

    >>> from sympy_extras.core import sympify
    >>> from fractions import Fraction
    >>> sympify(2), sympify(Fraction(1, 2)), sympify(2.5), sympify(True)
    (2, 1/2, 2.50000000000000, True)
    >>> sympify(float('inf')), sympify(float('-inf')), sympify(float('nan'))
    (oo, -oo, nan)
    >>> sympify('x**2 + 1')
    x**2 + 1
    >>> from sympy_extras.core import evaluate
    >>> with evaluate(False):
    ...     sympify('-(-x) + (x + x) % y')
    -(-x) + Mod(x + x, y)
    >>> sympify('1/2j'), sympify('abs(x)'), sympify('id')
    (-I/2, Abs(x), id)
    >>> import sympy, sympy_extras.interop  # SymPy objects are converted by the bridge
    >>> sympify(sympy.Symbol('y')*2)
    2*y
    """
    from .containers import Tuple
    from .logic import false, true
    from .numbers import Float, Integer, number_from_fraction
    if isinstance(a, Basic):
        return a
    if isinstance(a, bool):
        return true if a else false
    if isinstance(a, int):
        return Integer(a)
    if isinstance(a, Fraction):
        return number_from_fraction(a)
    if isinstance(a, float):
        # an infinite float is the infinity of its sign and nan is nan, as in SymPy (the conversion to an exact
        # Float raised OverflowError and ValueError: latex(float('inf')) and x + float('inf') crashed)
        if a != a:
            from .numbers import nan
            return nan
        if a in (float('inf'), float('-inf')):
            from .numbers import oo
            return oo if a > 0 else -oo
        return Float(a)
    if isinstance(a, str):
        from .bridge import ForeignOperationUnavailable, bridge
        from .parameters import global_parameters
        from .parsing import ParseUnsupported, parse, parse_boolean
        evaluate = global_parameters.evaluate
        try:
            # the native parser first, also without evaluation: SymPy's parse_expr(evaluate=False)
            # evaluated the operands of % (Mod(2*x, y) for (x + x) % y), cancelled -(-x), read
            # 'x[0] = 5' as 5 and recursed too deep on 500 terms (sympy/sympy#32051 PS11, PS24, PS27,
            # PS16); its literal forms (x - 1 was x + (-1)*1) are not kept
            return parse(a, evaluate)
        except RecursionError:
            # parentheses nested too deep for the descent: Python's parser refuses them too
            reason = 'too deeply nested'
        except ParseUnsupported as unsupported:
            reason = str(unsupported)
            try:
                # no expression: a Boolean formula ('y ^ x', which Xor(y, x) prints, was not read
                # without a bridge)
                return parse_boolean(a, evaluate)
            except (ParseUnsupported, RecursionError):
                pass
        # outside the native grammar: the foreign system's parser, if any
        try:
            return bridge().parse(a, global_parameters.evaluate)
        except ForeignOperationUnavailable:
            # with what the native parser refused (it was "cannot parse" alone)
            raise SympifyError("cannot parse %r%s" % (a, ': ' + reason if reason else '')) from None
        except Exception as error:
            # the foreign parser evaluates the text as Python code: whatever it raises (AttributeError
            # for 'x.subs(x, 3)!', NotImplementedError, RecursionError, ZeroDivisionError escaped,
            # sympy/sympy#32051 PS18) means no expression
            raise SympifyError("cannot parse %r: %s" % (a, error)) from None
    if isinstance(a, (tuple, list)):
        return Tuple(*[sympify(item) for item in a])
    if isinstance(a, Mapping):
        from .containers import Dict
        return Dict(*[(sympify(k), sympify(v)) for k, v in a.items()])
    from .bridge import bridge
    if bridge().is_foreign(a):
        return bridge().from_foreign(a)
    raise SympifyError("cannot convert %r to an expression" % (a,))
