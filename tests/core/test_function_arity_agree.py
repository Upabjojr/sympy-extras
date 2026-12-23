"""The functions of the Rust core at every number of arguments, by the
parser and by the evaluating function: the ``TypeError`` (or the
``ValueError``) of the Python, not a panic."""
from __future__ import annotations

import pytest

from sympy_extras.core import Integer, Symbol, false, true
from sympy_extras.core.parsing import _classes_by_name, parse

rc = pytest.importorskip("sympy_extras_rs.core")

#: the names which the table of the Rust parser does not have (it reads an undefined function)
UNKNOWN = {'Rem', 'adjoint', 'transpose'}
ROOTS = ['sqrt', 'cbrt', 'root', 'ln']
NAMES = sorted(set(_classes_by_name()) - UNKNOWN) + ROOTS
#: Python indexes an empty tuple (an ``IndexError``) where the port has the ``TypeError``
INDEX_ERRORS = {'DiracDelta', 'Heaviside', 'LambertW'}
ARGUMENTS = 'xyzuvwt'


def outcome(text: str, evaluate: bool, rust: bool) -> str:
    try:
        if rust:
            return str(rc.logic_call('parse', [Symbol(text), true if evaluate else false]))
        return str(parse(text, evaluate))
    except NotImplementedError as error:
        return 'SKIP' if 'not ported' in str(error) or 'in the Rust parser' in str(error) else 'NotImplementedError'
    except Exception as error:
        return type(error).__name__


@pytest.mark.parametrize('name', NAMES)
def test_number_of_arguments_in_the_parser(name: str) -> None:
    for evaluate in (True, False):
        for count in range(len(ARGUMENTS) + 1):
            text = '%s(%s)' % (name, ', '.join(ARGUMENTS[:count]))
            got = outcome(text, evaluate, True)
            assert 'Panic' not in got, text
            if got == 'SKIP':
                continue
            if count == 0 and name in INDEX_ERRORS:
                assert got == 'TypeError', text
                continue
            expected = outcome(text, evaluate, False)
            if expected == 'ParseUnsupported':
                expected = 'ValueError' if got == 'ValueError' else expected
            assert got == expected, (text, evaluate)


@pytest.mark.parametrize('name', NAMES)
def test_number_of_arguments_of_the_functions(name: str) -> None:
    if name in ROOTS:
        return
    for count in range(8):
        for argument in (Symbol('x'), Integer(1)):
            try:
                rc.logic_call('apply_function', [Symbol(name)] + [argument]*count)
            except Exception:
                pass  # (an error of the function; a panic is no Exception)
