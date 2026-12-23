"""The substitution in ``RootSum`` and ``IndexedRoot`` of the Rust core
against the Python: a bound variable which the new expression contains is
renamed (sympy/sympy#31279, F7)."""

from __future__ import annotations

from typing import Any

import pytest

from ..conftest import load


def test_substitution_does_not_capture_the_bound_variables(rust: Any) -> None:
    from sympy_extras.core import Lambda, Symbol
    from sympy_extras.functions import log
    from sympy_extras.polys.rootoftools import RootSum
    rc = load("sympy_extras_rs.core")
    t, x, y = Symbol('t'), Symbol('x'), Symbol('y')
    f = t**3 + 2*t**2 + t + 3
    s, u = RootSum(f, Lambda(t, t*y), t), RootSum(f, Lambda(x, x*y), t)
    assert rc.subs(s, y, t) == -2*t and rc.subs(u, y, x) == -2*x
    p = RootSum(t**3 + y*t**2 + 1, Lambda(t, log(1 + t**2)), t)
    q = RootSum(t**3 + y*t**2 + 1, Lambda(x, log(x + y)), t)
    for node in (s, u, p, q):
        for old, new in ((y, t), (y, x), (y, t + x), (y, t**2), (t, x), (x, t), (y, y + t)):
            got, expected = rc.subs(node, old, new), node.subs(old, new)
            # (the dummies of the two are different, with the same name)
            assert str(got) == str(expected), (node, old, new)
            assert got.free_symbols == expected.free_symbols, (node, old, new)
    assert rc.subs(p, y, t).free_symbols == {t}
    # the bound variable itself is left alone
    assert rc.subs(p, t, x) == p


@pytest.mark.parametrize("degree", [2, 3, 5])
def test_indexed_root_substitution_does_not_capture_its_variable(rust: Any, degree: int) -> None:
    from sympy_extras.core import Integer, Symbol
    from sympy_extras.polys.cad.indexedroot import IndexedRoot
    rc = load("sympy_extras_rs.core")
    x, y = Symbol('x'), Symbol('y')
    node = IndexedRoot(y**degree + x*y - 1, y, 0)
    got = rc.subs(node, x, y)
    # (the dummies of the two are different, with the same name)
    assert got.free_symbols == {y} and str(got) == str(node.subs(x, y))
    assert str(rc.subs(got, y, Integer(1))) == str(node.subs(x, 1))
    # the variable is bound, an index is no place to substitute in
    assert rc.subs(node, y, Integer(3)) == node
