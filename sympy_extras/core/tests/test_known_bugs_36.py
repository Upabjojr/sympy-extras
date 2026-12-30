"""Known bugs, batch 36: tables built on first use and left half filled by
a time limit firing during the build (found by batch 35, KB, after the
same bug in ``meijerint.lookup_table``)."""

from __future__ import annotations

from typing import Callable

import pytest

import sympy_extras.core.rewriting as rewriting
import sympy_extras.functions.elementary.exponential as exponential
import sympy_extras.functions.elementary.hyperbolic as hyperbolic
import sympy_extras.functions.elementary.trigonometric as trigonometric
import sympy_extras.integrals.elliptic as elliptic
import sympy_extras.interop as interop
from sympy_extras._timeout import TimeLimitExceeded, time_limit
from sympy_extras.core import Integer, Rational
from sympy_extras.core.expr import Expr
from sympy_extras.core.power import sqrt
from sympy_extras.core.symbol import Dummy
from sympy_extras.functions import elliptic_k


def test_tan_tenths_interrupted_after_the_first_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    # the four values were stored one by one: a limit firing after the
    # first left {1: ...}, and tan(3*pi/10) raised KeyError for the rest
    # of the process
    calls = [0]

    def interrupted(e: Expr) -> Expr:
        calls[0] += 1
        if calls[0] == 3:
            raise TimeLimitExceeded()
        return sqrt(e)

    monkeypatch.setattr(trigonometric, '_TAN_TENTHS', {})
    monkeypatch.setattr(trigonometric, 'sqrt', interrupted)
    with pytest.raises(TimeLimitExceeded):
        trigonometric._tan_table10(1)
    assert trigonometric._TAN_TENTHS == {}
    monkeypatch.setattr(trigonometric, 'sqrt', sqrt)
    assert trigonometric._tan_table10(3) == sqrt(1 + 2*sqrt(Integer(5))/5)
    assert sorted(trigonometric._TAN_TENTHS) == [1, 2, 3, 4]


@pytest.mark.parametrize('name, build, read', [
    ('_RULES', rewriting._rules, lambda: rewriting._RULES),
    ('_NODE_RULES', rewriting._node_rules, lambda: rewriting._NODE_RULES)])
def test_rewrite_rules_interrupted_during_the_build(monkeypatch: pytest.MonkeyPatch, name: str,
                                                    build: Callable[[], dict[tuple[type, str], object]],
                                                    read: Callable[[], dict[tuple[type, str], object]]) -> None:
    # the rules were stored one by one: a limit firing meanwhile left a
    # part of them, and the other rewrites were silently not done
    reference = dict(build())
    assert len(reference) > 4
    key = rewriting._name_key
    calls = [0]

    def interrupted(t: type | str) -> str:
        calls[0] += 1
        if calls[0] == 3:
            raise TimeLimitExceeded()
        return key(t)

    monkeypatch.setattr(rewriting, name, {})
    monkeypatch.setattr(rewriting, '_name_key', interrupted)
    with pytest.raises(TimeLimitExceeded):
        build()
    assert read() == {}
    monkeypatch.setattr(rewriting, '_name_key', key)
    # (the rules are closures made again by each build: their keys)
    assert build().keys() == reference.keys()


def test_elliptic_dummy_without_its_value(monkeypatch: pytest.MonkeyPatch) -> None:
    # the dummy was stored before its value: a limit firing between the two
    # left a dummy which _reveal could not replace, in every later answer
    class Interrupted(dict[object, object]):
        def __setitem__(self, key: object, value: object) -> None:
            raise TimeLimitExceeded()

    monkeypatch.setattr(elliptic, '_FUNCTION_DUMMIES', {})
    monkeypatch.setattr(elliptic, '_FUNCTION_VALUES', Interrupted())
    with pytest.raises(TimeLimitExceeded):
        elliptic._cached(elliptic_k, (Rational(1, 3),))
    monkeypatch.setattr(elliptic, '_FUNCTION_VALUES', {})
    found = elliptic._reveal(elliptic._cached(elliptic_k, (Rational(1, 3),)))
    assert found == elliptic_k(Rational(1, 3))
    assert not found.atoms(Dummy)


_LIMITS = [1e-5*k for k in range(1, 40)]


@pytest.mark.parametrize('module, name, build, read', [
    (trigonometric, '_ASIN', trigonometric._asin_table, lambda: trigonometric._ASIN),
    (trigonometric, '_ATAN', trigonometric._atan_table, lambda: trigonometric._ATAN),
    (trigonometric, '_ACSC', trigonometric._acsc_table, lambda: trigonometric._ACSC),
    (hyperbolic, '_ACOSH', hyperbolic._acosh_table, lambda: hyperbolic._ACOSH),
    (hyperbolic, '_ACSCH', hyperbolic._acsch_table, lambda: hyperbolic._ACSCH),
    (hyperbolic, '_ASECH', hyperbolic._asech_table, lambda: hyperbolic._ASECH),
    (exponential, '_LOG_ATAN', exponential._log_atan_table, lambda: exponential._LOG_ATAN)])
def test_value_tables_are_empty_or_whole(monkeypatch: pytest.MonkeyPatch, module: object, name: str,
                                         build: Callable[[], dict[Expr, Expr]],
                                         read: Callable[[], dict[Expr, Expr]]) -> None:
    # stored by an update from a list of pairs, whose keys are hashed by
    # Python code: a limit could fire in the middle of it
    reference = dict(build())
    for seconds in _LIMITS:
        monkeypatch.setattr(module, name, {})
        try:
            with time_limit(seconds):
                build()
        except TimeLimitExceeded:
            pass
        table = read()
        assert table == {} or table == reference, (name, seconds, len(table))
    monkeypatch.setattr(module, name, {})
    assert build() == reference


def test_function_tables_of_the_interop_are_empty_or_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    # filled pair by pair: a limit firing meanwhile left half the classes
    # without their SymPy counterparts
    to_sympy = dict(interop._native_to_sympy())
    to_native = dict(interop._sympy_to_native())
    for seconds in _LIMITS:
        monkeypatch.setattr(interop, '_NATIVE_TO_SYMPY', {})
        monkeypatch.setattr(interop, '_SYMPY_TO_NATIVE', {})
        try:
            with time_limit(seconds):
                interop._fill_function_tables()
        except TimeLimitExceeded:
            pass
        if interop._NATIVE_TO_SYMPY:
            assert interop._NATIVE_TO_SYMPY == to_sympy
            assert interop._SYMPY_TO_NATIVE == to_native
    monkeypatch.setattr(interop, '_NATIVE_TO_SYMPY', {})
    monkeypatch.setattr(interop, '_SYMPY_TO_NATIVE', {})
    assert interop._native_to_sympy() == to_sympy
