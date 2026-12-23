"""Time limits for SymPy computations which may not terminate in
reasonable time (integration, ``dsolve``, ``solve``, simplification).

The limit is enforced with the ``SIGALRM`` interval timer, so it only works
in the main thread on POSIX systems; elsewhere the computation runs without
a limit.

The seconds of a limit are those of :func:`clock`: the time of the wall
clock less the time the thread was kept waiting for a processor by the
other processes of the machine (on Linux, where the scheduler says it;
elsewhere the wall clock). A step which takes a quarter of a second of
its limit of seven on a free machine took the whole limit on a machine
with thirty processes for each processor, and the answer changed with
the load (the bug: the form of a case of ``definite_integral(1/(x**2 -
r), (x, 0, 1))``, which a simplification under a limit decides, differed
from a run to the next); a computation which sleeps is not waiting for
a processor, and its limit is that of the wall clock. The timer is the
wall clock's: when it fires before the time of :func:`clock` is up, it
is set again for what is left.

With ``native=True`` (:func:`time_limit`, :func:`attempt`) a limit does
not load SymPy: the tables of SymPy which a limit may leave half built
are not prepared, for the code written on the core
(:mod:`sympy_extras.concrete.creative`); the polynomial errors of SymPy
are recognised only once SymPy's polynomials have been imported (none can
be raised before). The module itself imports no SymPy: the preparation of
SymPy's tables (:func:`prepare_sympy`) imports it when a limit without
``native`` is set.
"""
from __future__ import annotations

import contextlib
import os
import signal
import sys
import threading
import time
from contextlib import contextmanager
from types import FrameType
from typing import Callable, Iterator, Optional, TypeVar

__all__ = ['TimeLimitExceeded', 'Deadline', 'time_limit', 'attempt', 'remaining_time', 'prepare_sympy', 'clock',
           'protect', 'checkpoint']

T = TypeVar('T')


class _Waiting:
    """The source of the time the main thread was kept waiting for a
    processor: the second field of ``/proc/self/schedstat`` (the
    nanoseconds spent runnable on a run queue, which a thread asleep is
    not), read from a descriptor opened once in each process. ``source``
    replaces it in the tests."""

    pid = -1
    descriptor = -1
    #: the last value given, and the one a process started from: a child
    #: goes on from the value of its parent (the limits running across a
    #: fork are instants of the same clock)
    last = 0.0
    base = 0.0
    source: Optional[Callable[[], float]] = None


def _waited() -> float:
    """The seconds the main thread has waited for a processor since it
    started; ``0.0`` where the system does not say (the last value read
    when it stops saying)."""
    if _Waiting.source is not None:
        return _Waiting.source()
    pid = os.getpid()
    if _Waiting.pid != pid:
        # (a child process has the descriptor of its parent's file)
        _Waiting.pid = pid
        _Waiting.base = _Waiting.last
        try:
            _Waiting.descriptor = os.open('/proc/self/schedstat', os.O_RDONLY)
        except OSError:
            _Waiting.descriptor = -1
    if _Waiting.descriptor < 0:
        return _Waiting.last
    try:
        _Waiting.last = _Waiting.base + int(os.pread(_Waiting.descriptor, 96, 0).split()[1]) / 1e9
    except (OSError, ValueError, IndexError):
        _Waiting.descriptor = -1
    return _Waiting.last


def clock() -> float:
    """The clock of the time limits, in seconds: ``time.monotonic()``
    less the time this thread was kept waiting for a processor, so that
    a computation gets the same time on a loaded machine as on a free
    one. The code which keeps a budget of its own measures it with this
    clock, like the limits.

    >>> from sympy_extras._timeout import clock
    >>> started = clock()
    >>> clock() >= started
    True
    """
    return time.monotonic() - _waited()


class Deadline:
    """One running :func:`time_limit`: the instant (of :func:`clock`)
    at which it expires. The limits running form a stack, innermost last,
    whose instants do not increase towards the inside (an inner limit is
    cut to the one enclosing it)."""

    __slots__ = ('end',)

    def __init__(self, end: float) -> None:
        self.end = end


#: the limits running, outermost first
_running: list[Deadline] = []


class TimeLimitExceeded(BaseException):
    """Raised inside :func:`time_limit` when the time is up.

    A ``BaseException``, like ``KeyboardInterrupt``: SymPy's routines
    catch ``Exception`` in places (the heuristics of ``integrate``, the
    simplifiers), and the limit, once swallowed there, was gone for the
    rest of the computation (the bug: integrals ran for hundreds of
    seconds under a limit of twenty).

    ``deadline`` is the limit which expired, the outermost one when
    several have: only the code which set that limit may take the
    exception for "no answer in time" (:meth:`expired`); the limits set
    inside it let it through, so that the computation stops where its
    owner said and does not go on with an inner step taken for a failure
    (the bug: an inner :func:`attempt` cut short by the enclosing limit
    returned ``None``, the caller went on without the step, and an
    integral got a case valued as an unevaluated ``Integral``)."""

    def __init__(self, deadline: Optional[Deadline] = None) -> None:
        super().__init__()
        self.deadline = deadline

    def expired(self, deadline: Optional[Deadline]) -> bool:
        """Whether this is the expiry of ``deadline`` (the value of the
        ``with time_limit(...) as deadline`` of the code catching it),
        rather than of a limit enclosing it, which must be let through
        (``raise``). An expiry of no known limit (raised by other code)
        is taken by any limit."""
        if deadline is None:
            return False
        return self.deadline is None or self.deadline is deadline


def _supported() -> bool:
    return hasattr(signal, 'setitimer') and threading.current_thread() is threading.main_thread()


def _outermost_expired(now: float) -> Optional[Deadline]:
    for deadline in _running:
        if deadline.end <= now:
            return deadline
    return None


class _Bookkeeping:
    """Whether :func:`time_limit` is updating the stack and the timer: the
    signal handler raises nothing meanwhile (an exception there left a
    limit on the stack and the timer armed after the handler had been
    restored, which killed the process with ``SIGALRM``), and the
    deadlines are checked again when the update is done."""

    busy = False


def _raise_if_expired() -> None:
    expired = _outermost_expired(clock())
    if expired is not None:
        raise TimeLimitExceeded(expired)


def _rearm() -> None:
    """Set the timer again when it fired while :class:`_Bookkeeping` was
    busy: the handler did nothing then, and nothing else sets the timer of
    the limits still running (the bug: on a loaded machine, a thread kept
    waiting for a processor between the start of the timer and the end of
    the update lost its limit, and ran for hours)."""
    if _running and signal.getitimer(signal.ITIMER_REAL)[0] <= 0:
        signal.setitimer(signal.ITIMER_REAL, max(_running[-1].end - clock(), 1e-4))


def _in_machinery(frame: Optional[FrameType]) -> bool:
    """Whether the handler interrupted the machinery of the limits (this
    module, the context managers of :mod:`contextlib`, the wrappers of
    :mod:`signal`): an exception raised there, before a ``finally`` of
    :func:`time_limit` has started, would skip its cleanup."""
    if frame is None:
        return False
    if frame.f_code.co_filename in (__file__, contextlib.__file__, signal.__file__):
        return True
    # a protected block, or a function it called (the setter of the
    # precision of mpmath, two frames deep)
    inner: Optional[FrameType] = frame
    for _ in range(_PROTECTED_DEPTH):
        if inner is None:
            break
        if inner.f_code.co_filename in _protected:
            return True
        inner = inner.f_back
    return False


#: the files whose code a limit does not interrupt (:func:`protect`)
_protected: set[str] = set()
#: how many frames from the interrupted one are looked at for them
_PROTECTED_DEPTH = 5


def protect(filename: str) -> None:
    """Have the limits raise nothing while the code of the file
    ``filename`` runs (or a function it called directly): the expiry is
    raised a millisecond later, out of it. For the short blocks which
    take a lock and change a state of the process, and must put both
    back (:mod:`sympy_extras.core._precision`): an exception between
    the acquisition of a lock and the ``try`` which releases it leaks
    the lock. The code of such a file must not wait or compute for
    long; where it waits (for a lock), it calls :func:`checkpoint`.

    >>> from sympy_extras._timeout import protect
    >>> protect('/no/such/file.py')
    """
    _protected.add(filename)


def checkpoint() -> None:
    """Raise :class:`TimeLimitExceeded` when a running limit has
    expired (in the main thread, where the limits are): the check of
    the code which the limits do not interrupt (:func:`protect`).

    >>> from sympy_extras._timeout import checkpoint
    >>> checkpoint()
    """
    if _running and _supported():
        _raise_if_expired()


def _expire(signum: int, frame: Optional[FrameType]) -> None:
    if _Bookkeeping.busy:
        # the deadlines are checked, and the timer set, when the update is done
        return
    if _in_machinery(frame):
        # again in a moment, out of it
        signal.setitimer(signal.ITIMER_REAL, 1e-3)
        return
    _raise_if_expired()
    if _running:
        # early (the timer and the clock disagree by a hair, or by the
        # time the thread waited for a processor): again
        signal.setitimer(signal.ITIMER_REAL, max(_running[-1].end - clock(), 1e-4))


@contextmanager
def time_limit(seconds: Optional[float], native: bool = False) -> Iterator[Optional[Deadline]]:
    """Run the body for at most ``seconds`` (no limit for ``None`` or a
    non-positive value); :class:`TimeLimitExceeded` is raised in the body
    when the time is up. The value is the :class:`Deadline` of the limit
    (``None`` when there is none), to tell its expiry from that of an
    enclosing limit with :meth:`TimeLimitExceeded.expired`.

    Nested limits are honoured: an inner limit ends no later than the
    enclosing one, and when the enclosing one expires during the inner
    body the exception carries the enclosing deadline, which the inner
    owner lets through. A limit entered after an enclosing one has
    expired (its exception swallowed on the way) raises that expiry at
    once. The seconds are multiplied by ``settings.time_scale``, which a
    slower machine sets to get the answers of a faster one, and they are
    those of :func:`clock`: the time the thread waits for a processor on
    a loaded machine is not counted. With
    ``native`` the body is code written on the core, which does not
    integrate with SymPy: the tables of SymPy are not prepared (nor
    SymPy imported).

    >>> from sympy_extras._timeout import TimeLimitExceeded, time_limit
    >>> try:
    ...     with time_limit(0.2) as outer:
    ...         try:
    ...             with time_limit(10) as inner:
    ...                 while True:
    ...                     pass
    ...         except TimeLimitExceeded as expiry:
    ...             if not expiry.expired(inner):
    ...                 raise
    ...             print('inner')
    ... except TimeLimitExceeded as expiry:
    ...     print('outer' if expiry.expired(outer) else 'neither')
    outer
    """
    if not _supported():
        yield None
        return
    _raise_if_expired()
    if seconds is None or seconds <= 0:
        yield None
        return
    from sympy_extras.settings import settings
    seconds = seconds * settings.time_scale
    if not native:
        prepare_sympy()
    _Bookkeeping.busy = True
    started = clock()
    wall_started = time.monotonic()
    # a timer set by other code, around the first limit: honoured
    foreign = 0.0 if _running else float(signal.getitimer(signal.ITIMER_REAL)[0])
    end = started + seconds
    if _running:
        end = min(end, _running[-1].end)
    elif foreign > 0:
        end = min(end, started + foreign)
    deadline = Deadline(end)
    previous = signal.signal(signal.SIGALRM, _expire)
    _running.append(deadline)
    signal.setitimer(signal.ITIMER_REAL, max(end - started, 1e-4))
    try:
        _Bookkeeping.busy = False
        # an enclosing limit which expired is raised at once; this one,
        # when it is shorter than its own entry, expires in the body,
        # once the owner holds its Deadline (raised here, the expiry was
        # nobody's: attempt let it through instead of returning None)
        expired = _outermost_expired(clock())
        if expired is not None and expired is not deadline:
            raise TimeLimitExceeded(expired)
        _rearm()
        yield deadline
    finally:
        _Bookkeeping.busy = True
        signal.setitimer(signal.ITIMER_REAL, 0)
        if deadline in _running:
            # with any limit inside it left behind by an interrupted exit
            del _running[_running.index(deadline):]
        signal.signal(signal.SIGALRM, previous)
        now = clock()
        if _running:
            # not when it has expired: raised below, and a timer firing
            # after would raise it again in the handler of its owner
            if _outermost_expired(now) is None:
                signal.setitimer(signal.ITIMER_REAL, max(_running[-1].end - now, 1e-4))
        elif foreign > 0:
            # (the timer of other code is the wall clock's)
            signal.setitimer(signal.ITIMER_REAL, max(foreign - (time.monotonic() - wall_started), 1e-3))
        _Bookkeeping.busy = False
        # an enclosing limit which expired meanwhile: to its owner now,
        # not from a timer firing at a random point of the code after
        _raise_if_expired()
        _rearm()


def remaining_time() -> Optional[float]:
    """The seconds left of the enclosing :func:`time_limit`, in the units
    of the settings (divided by ``settings.time_scale``), or ``None`` when
    no limit is running (or limits are not supported here): a computation
    which is optional (the special values of the parameters of a result
    already found) takes a share of it rather than a fixed time which may
    exceed it.

    >>> from sympy_extras._timeout import remaining_time, time_limit
    >>> remaining_time() is None
    True
    >>> with time_limit(10):
    ...     0 < (remaining_time() or 0) <= 10
    True
    """
    if not _supported():
        return None
    if _running:
        # from the deadline, the timer being off once it has expired: a
        # little rather than nothing, which would read as no limit
        left = max(_running[-1].end - clock(), 1e-6)
    else:
        left = float(signal.getitimer(signal.ITIMER_REAL)[0])
        if left <= 0:
            return None
    from sympy_extras.settings import settings
    return float(left) / settings.time_scale


_tables_complete = False


def prepare_sympy() -> None:
    """Prepare the global tables of SymPy which an interrupted computation
    may leave half built (:func:`_complete_sympy_tables`,
    :func:`_restore_manualintegrate`); SymPy is imported here, not with
    the module. :func:`time_limit` calls it when a limit is set without
    ``native``; a native limit around a callback written on SymPy (the
    problems at the points of :mod:`sympy_extras._special_values_sympy`)
    calls it at the start of the callback, where no ``manualintegrate``
    is on the stack either."""
    _complete_sympy_tables()
    _restore_manualintegrate()


def _restore_manualintegrate() -> None:
    """Build the special-function patterns of SymPy's ``manualintegrate``
    before a limit is set: ``special_function_rule`` builds them on first
    use, extending its list of wildcards first and its list of patterns
    after, and a limit hit in between left the wildcards in place and
    the patterns empty, so that the next call extended the wildcards
    again and every special-function rule (``exp(exp(x))`` to ``Ei``)
    matched the wrong wildcards for the rest of the process (the bug:
    two census entries lost after a slow one in the same worker). The
    lists are rebuilt apart and installed only when complete.

    ``integral_steps`` marks the integrand it works on with ``None`` in
    its cache against recursion and removes the mark when done; a limit
    or an error inside leaves the mark, and that integrand (``exp(x)/x``
    met inside ``exp(exp(x))``) is ``DontKnowRule`` for the rest of the
    process. The marks are cleared before a limit is set: no
    ``manualintegrate`` is on the stack then, the limits being set around
    its calls, not inside them.

    The tables are looked up in the namespace of the module, not as
    attributes: SymPy after 1.14 rewrote ``manualintegrate`` on a solver
    without the module-level ``_integral_cache`` (and may drop the other
    tables too), and a table which is not there is not repaired."""
    import sympy.integrals.manualintegrate as manual
    from sympy.core.symbol import Dummy
    from sympy.functions.elementary.exponential import exp
    namespace = vars(manual)
    cache = namespace.get('_integral_cache')
    if isinstance(cache, dict):
        cache.clear()
    patterns, wilds = namespace.get('_special_function_patterns'), namespace.get('_wilds')
    if not (isinstance(patterns, list) and isinstance(wilds, list)
            and 'special_function_rule' in namespace and 'IntegralInfo' in namespace):
        return
    if patterns and len(wilds) == 5:
        return
    fresh_patterns: list[object] = []
    fresh_wilds: list[object] = []
    vars(manual)['_special_function_patterns'] = fresh_patterns
    vars(manual)['_wilds'] = fresh_wilds
    try:
        u = Dummy('u')
        manual.special_function_rule(manual.IntegralInfo(exp(u) / u, u))
    except BaseException:
        vars(manual)['_special_function_patterns'] = []
        vars(manual)['_wilds'] = []
        raise
    if not (fresh_patterns and len(fresh_wilds) == 5):
        vars(manual)['_special_function_patterns'] = []
        vars(manual)['_wilds'] = []


def _complete_sympy_tables() -> None:
    """Build SymPy's table of Meijer G-function representations before a
    limit is set: SymPy builds it on first use (``_rewrite_single`` of
    :mod:`sympy.integrals.meijerint`), and a limit hit during the build
    left the global table truncated to the entries built so far, after
    which every later integration of an exponential went astray (the bug:
    ``mellin_transform(exp(-x), x, s)`` came out as ``uppergamma(s, 0)``
    on the whole plane once an integration had been interrupted, and a
    divergent integral got a value from it). The table is built apart and
    installed only when complete, so that an outer limit firing during
    the build leaves nothing behind."""
    global _tables_complete
    if _tables_complete:
        return
    import sympy.integrals.meijerint as meijerint
    table: dict[object, object] = {}
    meijerint._create_lookup_table(table)
    # the module global is declared ``None`` and rebound by SymPy on
    # first use: rebound through the module namespace
    vars(meijerint)['_lookup_table'] = table
    _tables_complete = True


def attempt(f: Callable[[], T], seconds: Optional[float], native: bool = False,
            on_expiry: Optional[Callable[[], None]] = None) -> Optional[T]:
    """The value of ``f()`` computed within ``seconds``, or ``None`` when
    the time is up or SymPy gives up (``NotImplementedError``,
    ``ValueError``, ``TypeError``, a ``PolynomialError`` raised on an
    expression its polynomial routines cannot take, a ``RecursionError``
    from deep inside SymPy, which is a way of giving up too, or an
    ``ArithmeticError``: ``PrecisionExhausted`` when ``evalf`` cannot
    decide a sign, a division by zero, an overflow).

    An enclosing limit which expires meanwhile is not the time of ``f``
    being up: its :class:`TimeLimitExceeded` goes on to the code which
    set it. ``native`` is that of :func:`time_limit`; the polynomial
    errors of the core (:mod:`sympy_extras.polys.polyerrors`) are given
    up on as SymPy's are. ``on_expiry`` is called when the time of
    ``f`` itself was up, before ``None`` is returned: the caller which
    must tell a computation it did not finish from one which gave up
    (the cases of an integral: a cell whose step was cut is taken up
    again, one whose method has nothing is not).

    >>> from sympy_extras._timeout import attempt
    >>> attempt(lambda: 1/0, 1) is None
    True
    >>> cut: list[bool] = []
    >>> attempt(lambda: 1/0, 1, on_expiry=lambda: cut.append(True)), cut
    (None, [])
    >>> def slow() -> int:
    ...     while True:
    ...         pass
    >>> attempt(lambda: (attempt(slow, 0.1), 'went on'), 5)
    (None, 'went on')
    >>> attempt(lambda: (attempt(slow, 5), 'went on'), 0.2) is None
    True
    >>> attempt(slow, 0.1, on_expiry=lambda: cut.append(True)), cut
    (None, [True])
    """
    from sympy_extras.polys.polyerrors import BasePolynomialError
    deadline: Optional[Deadline] = None
    try:
        with time_limit(seconds, native) as deadline:
            return f()
    except TimeLimitExceeded as expiry:
        if expiry.expired(deadline):
            if on_expiry is not None:
                on_expiry()
            return None
        raise
    except (NotImplementedError, ValueError, TypeError, RecursionError,
            BasePolynomialError, ArithmeticError):
        return None
    except Exception as error:
        if _is_sympy_polynomial_error(error):
            return None
        raise


def _is_sympy_polynomial_error(error: Exception) -> bool:
    """Whether ``error`` is a ``PolynomialError`` of SymPy (only possible
    once SymPy's polynomials are imported)."""
    if 'sympy.polys.polyerrors' not in sys.modules:
        return False
    from sympy.polys.polyerrors import BasePolynomialError
    return isinstance(error, BasePolynomialError)
