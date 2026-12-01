"""The state of a numerical evaluation belongs to the thread and to the
call: ``evalf`` in several threads at once, inside another ``evalf``,
and left by an exception or a time limit."""
from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Sequence

import mpmath
import pytest

from sympy_extras._timeout import TimeLimitExceeded, time_limit
from sympy_extras.core import Expr, I, Integer, Rational, Symbol, as_expr, pi, sqrt
from sympy_extras.core._precision import PRECISION_LOCK, working_precision
from sympy_extras.core.evalf import _STATE, evalf, numeric_value
from sympy_extras.core.function import DefinedFunction
from sympy_extras.core.parameters import distribute, evaluate, global_parameters
from sympy_extras.functions import exp, log, sin


class _Nesting(DefinedFunction):
    """The value of its argument; its rule calls ``evalf`` at 90 digits
    on the way (an evaluation inside an evaluation)."""

    function_name = 'evalf_threads_nesting'
    seen: list[tuple[str, int, int]] = []

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        value = numeric_value(as_expr(self.args[0]), prec)
        inner = evalf(sqrt(Integer(10)**60 + 1) - Integer(10)**30, 90)
        _Nesting.seen.append((str(inner), prec, int(mpmath.mp.prec)))
        return value


class _Releasing(DefinedFunction):
    """The value of its argument; its rule lets the thread ``holder``
    leave its block of precision and waits for it to end."""

    function_name = 'evalf_threads_releasing'
    leave: Optional[threading.Event] = None
    holder: Optional[threading.Thread] = None
    seen: list[tuple[int, int]] = []

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True, 'positive': True}  # (stated: not found by evaluating)

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        if _Releasing.leave is not None and _Releasing.holder is not None:
            _Releasing.leave.set()
            _Releasing.holder.join(5)
        _Releasing.seen.append((prec, int(mpmath.mp.prec)))
        return numeric_value(as_expr(self.args[0]), prec)


class _Raising(DefinedFunction):
    """A function whose numerical rule fails."""

    function_name = 'evalf_threads_raising'

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True, 'positive': True}  # (stated: not found by evaluating)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        raise ZeroDivisionError('the rule of evalf_threads_raising')


class _Catching(DefinedFunction):
    """The value of its argument; its rule tries an evaluation which
    fails and goes on."""

    function_name = 'evalf_threads_catching'

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        value = numeric_value(as_expr(self.args[0]), prec)
        try:
            evalf(_Raising(Integer(1)), 50)
        except ZeroDivisionError:
            pass
        return value


class _Endless(DefinedFunction):
    """A function whose numerical rule does not end."""

    function_name = 'evalf_threads_endless'

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True, 'positive': True}

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        while True:
            mpmath.sqrt(2)


def _lock_is_free() -> bool:
    """Whether another thread can take the lock of the precision."""
    found: list[bool] = []

    def probe() -> None:
        taken = PRECISION_LOCK.acquire(blocking=False)
        if taken:
            PRECISION_LOCK.release()
        found.append(taken)

    thread = threading.Thread(target=probe)
    thread.start()
    thread.join()
    return found[0]


def _assert_at_rest() -> None:
    assert mpmath.mp.prec == 53
    assert _STATE.scope == 0
    assert global_parameters.evaluate is True and global_parameters.distribute is True
    assert _lock_is_free()


def test_evalf_in_several_threads_at_once_gives_the_results_of_one() -> None:
    # the bits lost by cancellation (sympy/sympy#31275 V102) were counted in one object of the module
    # and the precision of mpmath is one for the process: eight threads calling evalf with 5 to 400
    # digits had a third of the results wrong (pi to 400 digits right to 150 and then zeros,
    # pi**(1/3) - exp(2) to 50 digits right to 13) and left mpmath.mp.prec at 1352
    x = Symbol('x')
    small = Rational(1, 10**20)
    expressions: list[Expr] = [
        pi, sqrt(2) + pi, exp(1)*sqrt(3), sin(1) + log(7), sqrt(2) + exp(-40) - sqrt(2),
        pi**Rational(1, 3) - exp(2), sin(small) - small, sqrt(Integer(10)**40 + 1) - Integer(10)**20,
        pi*I + exp(50) - exp(50)*(1 + small), (pi + x)*sqrt(2), -(sqrt(2) + I)/(x - pi)]
    jobs = [(e, n) for e in expressions for n in (5, 15, 30, 50, 100, 200, 400)]*4
    expected = [evalf(e, n) for e, n in jobs]
    workers = 8
    barrier = threading.Barrier(workers)

    def run(first: int) -> list[tuple[int, Expr]]:
        barrier.wait()
        return [(i, evalf(*jobs[i])) for i in range(first, len(jobs), workers)]

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)  # the threads take turns inside every evaluation
    try:
        with ThreadPoolExecutor(workers) as pool:
            found = [pair for part in pool.map(run, range(workers)) for pair in part]
    finally:
        sys.setswitchinterval(interval)
    assert len(found) == len(jobs)
    wrong = [(jobs[i], value, expected[i]) for i, value in found
             if value != expected[i] or str(value) != str(expected[i])]
    assert not wrong, (len(wrong), wrong[:3])
    _assert_at_rest()


def test_precision_block_left_during_an_evaluation_of_another_thread() -> None:
    # a thread is inside a block at 1000 bits when an evaluation starts in another, and leaves it
    # before that evaluation ends: the evaluation went on at 53 bits, the precision which the first
    # thread put back, and put 1000 back for the process when it ended. The evaluation now waits
    # for the block to be left
    inside, leave = threading.Event(), threading.Event()

    def hold() -> None:
        with working_precision(1000):
            inside.set()
            leave.wait(0.3)

    thread = threading.Thread(target=hold)
    del _Releasing.seen[:]
    _Releasing.leave, _Releasing.holder = leave, thread
    try:
        thread.start()
        assert inside.wait(5)
        found = evalf(_Releasing(pi), 30)
    finally:
        leave.set()
        thread.join()
        _Releasing.leave, _Releasing.holder = None, None
    assert _Releasing.seen and all(asked == working for asked, working in _Releasing.seen)
    assert found == evalf(pi, 30) and str(found) == str(evalf(pi, 30))
    _assert_at_rest()


def test_evaluation_switches_belong_to_the_thread() -> None:
    # evaluate(False) and distribute(False) set the switches of the process: what another thread
    # built during the block (evalf has one of distribute(False)) was not evaluated or distributed
    x, y = Symbol('x'), Symbol('y')
    inside, leave = threading.Event(), threading.Event()

    def hold() -> None:
        with evaluate(False), distribute(False):
            inside.set()
            leave.wait(5)

    thread = threading.Thread(target=hold)
    thread.start()
    try:
        assert inside.wait(5)
        assert global_parameters.evaluate is True and global_parameters.distribute is True
        assert (x + x).args == (Integer(2), x)
        assert 2*(x + y) == 2*x + 2*y and (2*(x + y)).is_Add
    finally:
        leave.set()
        thread.join()
    # and a thread starts with the default values, whatever the thread which started it has set
    seen: list[tuple[bool, bool]] = []
    with evaluate(False), distribute(False):
        other = threading.Thread(target=lambda: seen.append((global_parameters.evaluate, global_parameters.distribute)))
        other.start()
        other.join()
    assert seen == [(True, True)]
    _assert_at_rest()


def test_evalf_inside_evalf_keeps_both_precisions_and_the_bits_lost() -> None:
    # the rule of a function calls evalf at 90 digits while evalf works at 15 or 30: the inner
    # result has its 90 digits, the outer evaluation goes on at its own precision, and the bits
    # which the argument lost by cancellation before the inner call still raise the outer precision
    cancelling = sqrt(Integer(10)**40 + 1) - Integer(10)**20
    alone = str(evalf(sqrt(Integer(10)**60 + 1) - Integer(10)**30, 90))
    for digits in (15, 30):
        del _Nesting.seen[:]
        assert evalf(_Nesting(cancelling), digits) == evalf(cancelling, digits)
        assert evalf(_Nesting(cancelling) + pi, digits) == evalf(cancelling + pi, digits)
        assert _Nesting.seen
        for inner, asked, working in _Nesting.seen:
            assert inner == alone and working == asked
    with mpmath.workdps(150):
        expected = mpmath.sqrt(mpmath.mpf(10)**40 + 1) - mpmath.mpf(10)**20
        got = mpmath.mpf(str(evalf(_Nesting(cancelling), 30)))
        assert abs(got - expected) <= abs(expected)*mpmath.mpf(10)**-28
    _assert_at_rest()


def test_evalf_which_fails_inside_evalf_leaves_the_bits_lost_of_the_outer_one() -> None:
    # the rule of a function catches the error of an evaluation it tried: that evaluation had
    # reset the count of the bits lost and did not put it back, so the outer evalf took
    # sqrt(10**40 + 1) - 10**20 at 20 guard bits (0.0 for 5.0e-21)
    cancelling = sqrt(Integer(10)**40 + 1) - Integer(10)**20
    for digits in (15, 30):
        found = evalf(_Catching(cancelling), digits)
        assert found == evalf(cancelling, digits)
        with mpmath.workdps(150):
            expected = mpmath.sqrt(mpmath.mpf(10)**40 + 1) - mpmath.mpf(10)**20
            assert abs(mpmath.mpf(str(found)) - expected) <= abs(expected)*mpmath.mpf(10)**(2 - digits)
    _assert_at_rest()


def test_evalf_left_by_an_exception_puts_its_state_back() -> None:
    x = Symbol('x')
    before = evalf(pi, 40)
    for e in (_Raising(Integer(1)), _Raising(Integer(1)) + pi, sqrt(_Raising(Integer(2)))*pi,
              -(_Raising(Integer(1)) + I)/(x - 4)):
        with pytest.raises(ZeroDivisionError):
            evalf(e, 300)
        _assert_at_rest()
    with pytest.raises(ZeroDivisionError):
        with working_precision(500):
            with working_precision(90):
                raise ZeroDivisionError
    _assert_at_rest()
    assert evalf(pi, 40) == before and str(evalf(pi, 40)) == str(before)


def test_evalf_left_by_a_time_limit_puts_its_state_back() -> None:
    before = evalf(pi, 40)
    endless = _Endless(Integer(1)) + sqrt(2)
    with pytest.raises(TimeLimitExceeded):
        with time_limit(0.05, native=True):
            evalf(endless, 400)
            raise AssertionError('no time limit here')
    _assert_at_rest()
    assert evalf(pi, 40) == before and str(evalf(pi, 40)) == str(before)


def test_time_limits_firing_around_precision_blocks_leak_nothing() -> None:
    # a time limit is an exception raised by a signal handler between two instructions: raised in
    # working_precision.__enter__ after the lock was taken and before the try which releases it, or
    # at the first instruction of __exit__ (and, in numeric_value, inside the setter of mpmath
    # putting the precision back), it left the lock held by the main thread for ever (every other
    # thread waiting) and mpmath.mp.prec at the precision of the block: of 400 limits of 0.2 to 1.4
    # ms around a loop of blocks, some tens left one or the other. The limits now raise nothing
    # inside the module of the blocks
    leaks: list[tuple[int, str, int, bool]] = []
    for trial in range(400):
        seconds = (1 + trial % 7)*2e-4
        kind = ('block', 'nested', 'evalf')[trial % 3]
        try:
            with time_limit(seconds, native=True):
                while True:
                    if kind == 'block':
                        with working_precision(200 + trial % 5):
                            pass
                    elif kind == 'nested':
                        with working_precision(300):
                            with working_precision(90):
                                pass
                    else:
                        numeric_value(Integer(2), 250)
        except TimeLimitExceeded:
            pass
        free = _lock_is_free()
        if mpmath.mp.prec != 53 or not free or _STATE.scope != 0:
            leaks.append((trial, kind, int(mpmath.mp.prec), free))
            # (put back by hand, to count the next ones)
            mpmath.mp.prec = 53
            _STATE.scope = 0
            while not _lock_is_free():
                PRECISION_LOCK.release()
    assert not leaks, (len(leaks), leaks[:5])
    _assert_at_rest()


def test_time_limit_while_waiting_for_the_precision_of_another_thread() -> None:
    # the limits raise nothing inside the module of the blocks, where the wait for the lock is:
    # the wait checks them itself, so that a limit still ends a computation which waits for the
    # block of another thread, and the lock is not taken on the way out
    inside, leave = threading.Event(), threading.Event()

    def hold() -> None:
        with working_precision(1000):
            inside.set()
            leave.wait(20)

    thread = threading.Thread(target=hold)
    thread.start()
    try:
        assert inside.wait(5)
        with pytest.raises(TimeLimitExceeded):
            with time_limit(0.05, native=True):
                with working_precision(80):
                    raise AssertionError('the lock is held by the other thread')
        assert not leave.is_set()
    finally:
        leave.set()
        thread.join()
    _assert_at_rest()
