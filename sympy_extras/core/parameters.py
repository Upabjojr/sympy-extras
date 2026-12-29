"""Global parameters of the evaluation, with context managers.

``global_parameters.evaluate`` tells the evaluating functions (``add``,
``mul``, ``pow``, ``eq``, ..., ``mod``) whether to evaluate; the context
manager ``evaluate(False)`` turns them into the constructors, so that
``x + x`` is ``Add(x, x)`` inside the block, as in SymPy [1]_.
``distribute(False)`` keeps a number in front of a sum
(``2*(x + y)`` stays a product). ``global_parameters.divide_error`` makes
a division by zero raise instead of giving ``zoo`` (``seterr``).

The switches are those of the thread, as SymPy's are (its
``global_parameters`` is a ``threading.local`` too): a block of
``evaluate(False)`` or ``distribute(False)`` in a thread (``evalf`` has
one) changed what the other threads built meanwhile, and two blocks
left in the order they were entered put the value of the other back for
ever. A new thread starts with the default values.

The blocks change how the user's own expressions are built, not what the
algorithms compute: a public algorithm (``simplify``, ``expand``,
``factor``, ``solve``, ``limit``, ``Sum.doit``, ...) is decorated with
:func:`evaluating`, which runs it with both switches on and puts the
user's values back afterwards, so that inside ``with evaluate(False):``
it returns what it returns outside the block for the same (unevaluated)
argument. Run inside the block, the algorithms built every intermediate
expression unevaluated: ``simplify`` never returned (each step wrapped
the terms in ``1*...`` and ``...**1``), ``powsimp`` returned its internal
``Dummy``, ``factor`` returned ``1*1*(...)`` (known bugs, batch 31;
sympy/sympy#32043 GP17). SymPy runs its algorithms with the flag of the
block, and raises ``RecursionError`` there. The decorator costs one
reading of the two switches when they are on. The results stay what the
algorithm built: they are not rebuilt unevaluated afterwards (an
expression the block is to keep unevaluated is built in the block, not
computed).

References
==========

.. [1] SymPy Development Team, *SymPy documentation: parameters*,
       https://docs.sympy.org/latest/modules/core.html#module-sympy.core.parameters
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from functools import wraps
from typing import Callable, Iterator, ParamSpec, TypeVar

__all__ = ['GlobalParameters', 'global_parameters', 'evaluate', 'distribute', 'evaluating']

P = ParamSpec('P')
R = TypeVar('R')


class GlobalParameters(threading.local):
    """The switches read by the evaluating functions, for each thread
    its own."""

    def __init__(self) -> None:
        self.evaluate: bool = True
        self.distribute: bool = True
        self.divide_error: bool = False


global_parameters = GlobalParameters()


@contextmanager
def evaluate(flag: bool) -> Iterator[None]:
    """A block in which the evaluating functions evaluate or not.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, evaluate
    >>> x = Symbol('x')
    >>> with evaluate(False):
    ...     e = x + x
    >>> e, e.args, x + x
    (x + x, (x, x), 2*x)
    """
    old = global_parameters.evaluate
    global_parameters.evaluate = flag
    try:
        yield
    finally:
        global_parameters.evaluate = old


@contextmanager
def distribute(flag: bool) -> Iterator[None]:
    """A block in which a number in front of a sum is distributed or not.

    Examples
    ========

    >>> from sympy_extras.core import symbols, distribute
    >>> x, y = symbols('x y')
    >>> with distribute(False):
    ...     e = 2*(x + y)
    >>> e, 2*(x + y)
    (2*(x + y), 2*x + 2*y)
    """
    old = global_parameters.distribute
    global_parameters.distribute = flag
    try:
        yield
    finally:
        global_parameters.distribute = old


def evaluating(function: Callable[P, R]) -> Callable[P, R]:
    """``function`` run with evaluation and distribution on, whatever the
    blocks of :func:`evaluate` and :func:`distribute` around the call say
    (the decorator of the public algorithms; the switches of the caller
    are put back afterwards, also after an exception). When both switches
    are on, the call goes straight through.

    Known bugs, batch 31 (sympy/sympy#32043 GP17): inside ``with
    evaluate(False):`` the algorithms built their intermediate expressions
    unevaluated, ``simplify`` never returned and ``factor`` returned
    ``1*1*(...)``; now an algorithm called inside the block returns what
    it returns outside it.

    Examples
    ========

    >>> from sympy_extras.core import Expr, Symbol, evaluate
    >>> from sympy_extras.core.parameters import evaluating
    >>> x = Symbol('x')
    >>> @evaluating
    ... def double(e: Expr) -> Expr:
    ...     return e + e
    >>> with evaluate(False):
    ...     inside, plain = double(x), x + x
    >>> inside, plain
    (2*x, x + x)
    """
    @wraps(function)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        parameters = global_parameters
        if parameters.evaluate and parameters.distribute:
            return function(*args, **kwargs)
        old_evaluate, old_distribute = parameters.evaluate, parameters.distribute
        parameters.evaluate = parameters.distribute = True
        try:
            return function(*args, **kwargs)
        finally:
            parameters.evaluate, parameters.distribute = old_evaluate, old_distribute
    return wrapper
