"""The precision of mpmath belongs to the thread in the modules outside
the core too: their blocks of precision are those of
:mod:`sympy_extras.core._precision`, not ``mpmath.workprec``."""
from __future__ import annotations

import ast
import pathlib
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import mpmath

import sympy_extras
from sympy_extras._numeric import reliable_value
from sympy_extras.assumptions.analysis import certified_sign
from sympy_extras.core import Expr, Integer, Rational, Symbol, pi, sqrt
from sympy_extras.core._precision import PRECISION_LOCK, working_precision
from sympy_extras.core.evalf import evalf
from sympy_extras.functions import exp, log, sin
from sympy_extras.integrals.recognize import quadrature, recognize_constant
from sympy_extras.integrals.validated import validated_integral
from sympy_extras.simplify.simplify import nsimplify
from sympy_extras.solvers.abel import _real_root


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


def _jobs() -> list[Callable[[], str]]:
    """Numerical entry points outside the core, each with a printed
    result which depends on the precision it worked at."""
    x, y = Symbol('x'), Symbol('y')
    return [
        # a numerical definite integral, by two rules which must agree to 25 digits
        # (printed with a number of digits: str(mpf) prints those of the precision it finds)
        lambda: mpmath.nstr(quadrature(exp(-x**2)*sin(x) + 1/(1 + x**2), x, Integer(0), Integer(2), 30), 30),
        # a numerical root of a solver (the secant method at 30 digits)
        lambda: mpmath.nstr(_real_root(y**3 - 2*y - 5, y, Rational(2)), 30),
        # a constant recognised by PSLQ at 30 digits
        lambda: str(recognize_constant(pi**2/6 + log(2)/3 - Rational(5, 7))),
        # the same number of digits read from an evaluation, then PSLQ and identify
        lambda: str(nsimplify(sqrt(2)*sqrt(3) + sqrt(5)/3 - sqrt(6))),
        # a value checked at two precisions against the noise of its sums
        lambda: str(reliable_value(sqrt(Integer(10)**30 + 1) - Integer(10)**15 + exp(-pi), 25)),
        # interval arithmetic at the precision of the process, raised until the sign is decided
        lambda: str(certified_sign(sqrt(2) + sqrt(3) - sqrt(5 + 2*sqrt(6)) + exp(-Integer(60)))),
        # an integral enclosed by interval arithmetic at a precision of its own
        lambda: str(validated_integral(1/(1 + x**2), x, 0, 1, 12)),
    ]


def test_numerical_entry_points_outside_the_core_in_threads_with_evalf() -> None:
    # the modules outside the core set the precision with mpmath.workprec and mpmath.workdps, which
    # the lock of the evaluations does not see: a quadrature at 20 digits started while another
    # thread was inside evalf at 3000 digits changed the precision of that evaluation (wrong digits,
    # or a block at 30 digits left running at 3000) and each put back the precision of the other
    # (mpmath.mp.prec left at 9970 for the process)
    jobs = _jobs()
    expected = [job() for job in jobs]
    assert 'None' not in expected, expected
    expressions: list[Expr] = [pi, sqrt(2) + pi, exp(1)*sqrt(3), sin(1) + log(7)]
    digits = (5, 3000, 12, 1500)
    evaluations = [(e, n) for n in digits for e in expressions]
    values = [str(evalf(e, n)) for e, n in evaluations]
    rounds = 6
    workers = 6
    barrier = threading.Barrier(workers)

    def run(worker: int) -> list[tuple[str, str]]:
        barrier.wait()
        found: list[tuple[str, str]] = []
        for step in range(rounds):
            if worker % 2:
                for i in range(worker // 2, len(evaluations), 3):
                    e, n = evaluations[i]
                    found.append((str(evalf(e, n)), values[i]))
            else:
                for i in range(len(jobs)):
                    j = (i + step + worker) % len(jobs)
                    found.append((jobs[j](), expected[j]))
        return found

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)  # the threads take turns inside every block
    try:
        with ThreadPoolExecutor(workers) as pool:
            found = [pair for part in pool.map(run, range(workers)) for pair in part]
    finally:
        sys.setswitchinterval(interval)
    wrong = [pair for pair in found if pair[0] != pair[1]]
    assert not wrong, (len(wrong), len(found), wrong[:3])
    assert mpmath.mp.prec == 53 and mpmath.iv.prec == 53
    assert _lock_is_free()


def test_interval_arithmetic_does_not_see_the_precision_of_another_thread() -> None:
    # the sign of a constant is asked of interval arithmetic at 30, 90 and 270 digits, the
    # precision of mpmath.iv set for the process meanwhile: an enclosure computed by another thread
    # in that window was computed at 270 digits (harmless), and one computed while the precision
    # was being put back could be left at it; now the block is the thread's
    inside, leave = threading.Event(), threading.Event()
    seen: list[int] = []

    def hold() -> None:
        from sympy_extras.core._precision import interval_digits
        with interval_digits(200):
            inside.set()
            leave.wait(0.3)

    def look() -> None:
        from sympy_extras.assumptions.intervals import evaluate
        enclosure = evaluate(sqrt(2), {})
        assert enclosure is not None
        # the width of the enclosure tells the precision it was computed at
        seen.append(int(-mpmath.log(mpmath.mpf(enclosure.delta), 2)))

    holder = threading.Thread(target=hold)
    holder.start()
    assert inside.wait(5)
    looker = threading.Thread(target=look)
    looker.start()
    looker.join(5)
    leave.set()
    holder.join()
    looker.join()
    assert seen and 45 <= seen[0] <= 60, seen
    assert mpmath.iv.prec == 53 and _lock_is_free()


def test_no_module_sets_the_precision_of_mpmath_itself() -> None:
    # (the census which the change of every block was made from: 125 uses of mpmath.workprec,
    # mpmath.workdps and of assignments to mp.prec, mp.dps, iv.prec, iv.dps outside the core, and
    # the assignments of numeric_value in the core, which a time limit could leave undone)
    root = pathlib.Path(sympy_extras.__file__).parent
    offenders: list[str] = []
    for path in sorted(root.rglob('*.py')):
        relative = path.relative_to(root).as_posix()
        if '/tests/' in relative or relative.startswith('tests/') or relative == 'core/_precision.py':
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ('workprec', 'workdps', 'extraprec', 'extradps'):
                offenders.append('%s:%d %s' % (relative, node.lineno, node.attr))
            targets: list[ast.expr] = []
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            elif isinstance(node, ast.AugAssign):
                targets = [node.target]
            for target in targets:
                for part in ast.walk(target):
                    if isinstance(part, ast.Attribute) and part.attr in ('prec', 'dps') \
                            and relative != 'solvers/thue_equation.py':
                        offenders.append('%s:%d %s =' % (relative, part.lineno, part.attr))
    assert not offenders, offenders


def test_thue_precision_is_a_block_of_the_thread() -> None:
    # at_precision set mpmath.mp.dps and put it back without the lock; _Order.set_precision
    # changes the digits inside such a block only (the one assignment left outside the core)
    from sympy_extras.solvers.thue_equation import at_precision
    with at_precision(40):
        assert mpmath.mp.dps == 40 and not _lock_is_free()
        with working_precision(70):
            assert mpmath.mp.prec == 70
        assert mpmath.mp.dps == 40
    assert mpmath.mp.prec == 53 and _lock_is_free()
