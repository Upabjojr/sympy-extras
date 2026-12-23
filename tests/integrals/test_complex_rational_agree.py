"""Rational functions with complex coefficients and one real parameter over a
finite range (``finite_rational_integral`` of ``integrals/residues.py``,
6e515baa): the Python tests, which compare the values with mpmath, with the
functions of the port in the place of the Python ones."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import pytest

from sympy_extras.core import Symbol, Tuple
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.tests import test_residues_native as known

from ..conftest import load

rc = load("sympy_extras_rs.core")


def _definite(f: Any, limits: Sequence[Any], assumptions: Sequence[Any] = ()) -> Any:
    x, low, high = limits
    from sympy_extras.core.sympify import sympify
    return rc.logic_call('definite', [Symbol('integral'), f, x, sympify(low), sympify(high), Tuple(*assumptions), Tuple()])


def _finite(f: Any, x: Any, low: Any, high: Any, assumptions: Sequence[Any] = ()) -> Optional[ConditionalValue]:
    found = rc.logic_call('residues', [Symbol('finite_rational_integral'), f, x, low, high, Tuple(*assumptions), Symbol('full')])
    return None if str(found) == 'NONE' else ConditionalValue(*found.args)


@pytest.mark.parametrize('name', ['complex_rational_functions_with_a_parameter',
                                  'complex_rational_function_over_a_range_through_zero_is_fast',
                                  'complex_rational_functions_sampled_off_their_moving_real_pole'])
def test_known(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('sympy_extras.integrals.definite.definite_integral', _definite)
    monkeypatch.setattr('sympy_extras.integrals.residues.finite_rational_integral', _finite)
    getattr(known, 'test_' + name)()
