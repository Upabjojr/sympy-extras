"""The working precision of mpmath, set by one thread at a time.

The functions of mpmath work at the precision of its one context,
``mpmath.mp.prec``, which belongs to the process: ``mpmath.workprec``
sets it for a block and puts the former value back. Two threads doing
so at once compute at each other's precision, and the one which leaves
its block last puts back the precision of the other's block for ever
(eight threads calling ``evalf`` with 5 to 400 digits: a third of the
results wrong, and ``mpmath.mp.prec`` left at 1352).

The numerical rules of the functions (:meth:`DefinedFunction.numeric`,
the ``_numeric_node`` hooks) call the functions of ``mpmath`` itself, so
a context of its own cannot be handed to them; the precision is set
under a lock instead, :data:`PRECISION_LOCK`, which a thread holds for
as long as the precision is not the one it found. The lock is
re-entrant (an evaluation inside an evaluation, at another precision),
and the former precision is put back when the block is left by an
exception (that of a time limit too).

What the lock does not cover: a block of ``mpmath.workprec`` used
directly (outside this package, or in a module which does not use
:class:`working_precision` yet), and the code which calls mpmath
without setting a precision while another thread holds the lock.
"""
from __future__ import annotations

import threading
from types import TracebackType
from typing import Final, Optional

import mpmath

__all__ = ['PRECISION_LOCK', 'working_precision']

#: held while ``mpmath.mp.prec`` is the precision of a block
PRECISION_LOCK: Final[threading.RLock] = threading.RLock()


class working_precision:
    """A block in which mpmath works at ``prec`` bits, in this thread
    only: ``mpmath.workprec(prec)`` under :data:`PRECISION_LOCK`.

    Examples
    ========

    >>> import mpmath
    >>> from sympy_extras.core._precision import working_precision
    >>> with working_precision(100):
    ...     inside = mpmath.mp.prec
    >>> inside, mpmath.mp.prec
    (100, 53)
    """

    __slots__ = ('_prec', '_previous')

    def __init__(self, prec: int) -> None:
        self._prec: Final[int] = prec
        self._previous: int = 0

    def __enter__(self) -> None:
        PRECISION_LOCK.acquire()
        try:
            self._previous = int(mpmath.mp.prec)
            mpmath.mp.prec = self._prec
        except BaseException:
            # (an exception raised from outside, as a time limit is: the
            # block is not entered, so nothing else would put these back)
            if self._previous:
                mpmath.mp.prec = self._previous
            PRECISION_LOCK.release()
            raise

    def __exit__(self, kind: Optional[type[BaseException]], error: Optional[BaseException],
                 trace: Optional[TracebackType]) -> None:
        try:
            mpmath.mp.prec = self._previous
        finally:
            PRECISION_LOCK.release()
