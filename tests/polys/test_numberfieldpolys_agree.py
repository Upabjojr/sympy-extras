"""The Rust port of ``polys/numberfieldpolys.py`` and of the option
``extension`` of ``gcd``, ``lcm``, ``cancel``, ``factor``,
``factor_list`` and ``apart``: the tests of the Python module, which
check by multiplying back and numerically, run with the functions of the
port, and the results against the Python ones."""
from __future__ import annotations

from typing import Any, Callable

import pytest

from sympy_extras.core import I, Integer, Rational, Symbol, Tuple, expand, sqrt
from sympy_extras.core.logic import false, true
from sympy_extras.polys import partfrac, polyerrors, polytools
from sympy_extras.polys.tests import test_numberfieldpolys as known
from ..conftest import load

rc = load("sympy_extras_rs.core")
x, y = Symbol('x'), Symbol('y')
s2, s3 = sqrt(Integer(2)), sqrt(Integer(3))


def _extension(extension: Any) -> Any:
    if extension is None or extension is False:
        return false
    if extension is True:
        return true
    return Tuple(*extension) if isinstance(extension, (list, tuple)) else Tuple(extension)


def _call(name: str, count: int) -> Callable[..., Any]:
    """The function of the port called as the Python one, with ``count``
    expressions and the generators."""
    def f(*args: Any, extension: Any = None, gaussian: bool = False) -> Any:
        given, gens = list(args[:count]), list(args[count:])
        if extension is None and not gaussian and name != 'factor_list':
            return rc.polytools_call(name, given, gens)
        found = rc.polytools_call(name + ('_gaussian' if gaussian else '_ext'), given + [_extension(extension)], gens)
        if name == 'factor_list':
            return found.args[0], [tuple(pair.args) for pair in found.args[1].args]
        return found
    return f


GCD, LCM, RESULTANT = _call('gcd', 2), _call('lcm', 2), _call('resultant', 2)
CANCEL, FACTOR, FACTOR_LIST, APART = _call('cancel', 1), _call('factor', 1), _call('factor_list', 1), _call('apart', 1)

NAMES = ['test_gcd_with_gaussian_coefficients', 'test_gcd_with_an_extension',
         'test_resultant_with_gaussian_coefficients', 'test_cancel_with_an_extension', 'test_factor_with_an_extension',
         'test_apart_with_algebraic_coefficients', 'test_roots_with_algebraic_coefficients',
         'test_extension_generated_by_a_product_of_atoms', 'test_factor_with_a_factor_invariant_along_the_diagonal',
         'test_extension_with_a_nested_radical']


@pytest.mark.parametrize('name', NAMES)
def test_known(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    functions = {'gcd': GCD, 'lcm': LCM, 'resultant': RESULTANT, 'cancel': CANCEL, 'factor': FACTOR,
                 'factor_list': FACTOR_LIST, 'apart': APART, 'roots': lambda f, *gens: rc.roots(f, list(gens)),
                 'OptionError': load("sympy_extras_rs.polys.polyerrors").OptionError}
    for key, function in functions.items():
        assert hasattr(known, key)
        monkeypatch.setattr(known, key, function)
    getattr(known, name)()


F = expand((x - s2)*(x + I)*(x**2 - 3))
G = expand((x - s2)*(x - s3)*(x + 1))
CASES: list[tuple[str, list[Any], dict[str, Any]]] = [
    ('gcd', [x**2 + 1, x - I], {}), ('gcd', [2*x**2 + 2, 4*x - 4*I], {}), ('gcd', [F, G, x], {}),
    ('gcd', [F, G], {'extension': True}), ('gcd', [x**2 - 2, x - s2], {}), ('gcd', [x**2 + 1, x - 1], {'gaussian': True}),
    ('lcm', [x**2 + 1, x - I], {}), ('lcm', [x**2 - 2, 2*x - 2*s2], {'extension': True}),
    ('resultant', [x**2 + 1, x - 2*I], {}), ('resultant', [x**2 - 2, x - s2*y, x], {}),
    ('cancel', [(x**2 - 2)/(x - s2)], {'extension': True}), ('cancel', [F/G], {'extension': True}),
    ('cancel', [(x**2 + 1)/(x - I)], {}),
    ('factor', [x**2 + 1], {'extension': I}), ('factor', [x**4 - 10*x**2 + 1], {'extension': [s2, s3]}),
    ('factor', [x**2 - 2*y**2], {'extension': s2}), ('factor', [x**2 - 1], {'extension': True}),
    ('factor', [1/(x**2 + 1) + 1], {'extension': I}), ('factor', [x**2 + 1], {'gaussian': True}),
    ('factor_list', [2*x**2 - 4], {'extension': s2}), ('factor_list', [F], {'extension': s3}),
    ('apart', [1/(x**2 - 2), x], {'extension': s2}), ('apart', [1/((x - I)*(x + 2)), x], {}),
    ('apart', [1/((x - s2)*(x + 1))], {}), ('apart', [(x**3 + I)/(x**2 + 1), x], {}),
    ('gcd', [x**2 - 2, x - s2], {'extension': x}), ('apart', [1/(x**2 + 1), x], {'gaussian': True}),
]


@pytest.mark.parametrize('case', range(len(CASES)))
def test_agree(case: int) -> None:
    name, args, options = CASES[case]
    python: Callable[..., Any] = partfrac.apart if name == 'apart' else getattr(polytools, name)
    rust = {'gcd': GCD, 'lcm': LCM, 'resultant': RESULTANT, 'cancel': CANCEL, 'factor': FACTOR,
            'factor_list': FACTOR_LIST, 'apart': APART}[name]

    def outcome(f: Callable[..., Any]) -> str:
        try:
            return str(f(*args, **options))
        except (ValueError, polyerrors.BasePolynomialError, load("sympy_extras_rs.polys.polyerrors").BasePolynomialError) as e:
            return type(e).__name__
    assert outcome(rust) == outcome(python)


def test_algebraic_atoms() -> None:
    from sympy_extras.polys.numberfieldpolys import algebraic_atoms
    for e in [x**2 + I*s2*x + 3**Rational(2, 3), x + 1, s2*s3 + x*I, (1 + s2)**Rational(1, 3)*x]:
        assert list(rc.polytools_call('algebraic_atoms', [e], []).args) == algebraic_atoms(e)


def test_the_zero_polynomial() -> None:
    # an index out of range before (8c6491d5)
    assert rc.roots(Integer(0), [x]) == {}
    assert rc.polytools_call('solveset_rational', [Integer(0)], [x]) is None


def test_extension_atoms() -> None:
    # the primitive element itself when its field is smaller than that of its atoms (6be9e2e7)
    from sympy_extras.polys.numberfieldpolys import extension_atoms
    omega = Rational(-1, 2) + s3*I/2
    for extension in [[s3*I], [omega], [I*s2], [2**Rational(1, 4)*(1 + I)], [sqrt(1 + s2)], [s2, s3], [s2 + s3]]:
        assert list(rc.polytools_call('extension_atoms', extension, []).args) == list(extension_atoms(extension))


@pytest.mark.parametrize('degrees', [[1, 0, 2], [1, 1], [3], [2, 1, 1], [0, 4, 1]])
def test_norm_shifts(degrees: list[int]) -> None:
    from itertools import islice
    from sympy_extras.polys.algebraicfactor import norm_shifts
    found = rc.polytools_call('norm_shifts', [Integer(n) for n in [40] + degrees], [])
    assert [tuple(int(str(c)) for c in s.args) for s in found.args] == [tuple(s) for s in islice(norm_shifts(degrees), 40)]
