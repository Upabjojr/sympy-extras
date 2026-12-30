"""``sympy_extras.settings`` against its Rust port: the defaults and the
settings inside and after ``configure``, which checks its arguments
before it changes anything."""

from __future__ import annotations

from typing import Any, Optional

from ..conftest import load


def _python(s: Any) -> tuple[Any, ...]:
    return (s.numerical_checks, s.precision, s.timeout, s.time_scale, s.modular_groebner, s.groebner_direct_time,
            s.groebner_algorithm, s.assume_schanuel, s.assume_gamma_catalan)


def _rust(t: Any) -> tuple[Any, ...]:
    a = t.args
    timeout: Optional[float] = None if not a[2].args and str(a[2]) == '()' else float(str(a[2]))
    return (bool(a[0]), int(a[1]), timeout, float(str(a[3])), bool(a[4]), float(str(a[5])), str(a[6]), bool(a[7]),
            bool(a[8]))


def _arg(v: Any) -> Any:
    from sympy_extras.core import Integer, Symbol, Tuple
    from sympy_extras.core.logic import false, true
    if v is None:
        return Tuple()
    if isinstance(v, bool):
        return true if v else false
    if isinstance(v, int):
        return Integer(v)
    return Symbol(str(v))


def test_defaults(rust: Any) -> None:
    from sympy_extras.settings import settings
    assert _rust(load("sympy_extras_rs.core").logic_call('settings', [])) == _python(settings)


def test_configure(rust: Any) -> None:
    from sympy_extras.settings import configure, settings
    rc = load("sympy_extras_rs.core")
    cases: list[dict[str, Any]] = [dict(numerical_checks=False), dict(precision=50, timeout=5.0), dict(no_timeout=True),
             dict(groebner_algorithm='buchberger', time_scale=2.5), dict(numerical_checks=False, groebner_algorithm='x'),
             dict(time_scale=0.0), dict(assume_schanuel=False),
             dict(assume_schanuel=False, assume_gamma_catalan=True)]
    keys = ['numerical_checks', 'precision', 'timeout', 'no_timeout', 'groebner_algorithm', 'time_scale',
            'assume_schanuel', 'assume_gamma_catalan']
    for case in cases:
        before = _python(settings)
        args = [_arg(case.get(k, False if k == 'no_timeout' else None)) for k in keys]
        inside, after = rc.logic_call('settings', args).args
        try:
            with configure(**case) as s:
                expected = _python(s)
        except ValueError:
            expected = None
        if expected is None:
            assert str(inside).startswith('(ERROR'), case
        else:
            assert _rust(inside) == expected, case
        assert _rust(after) == before == _python(settings), case


def test_assume_schanuel_call(rust: Any) -> None:
    """``logic_call('without_schanuel', [name, ...])`` runs the call ``name``
    without the setting, which is on again afterwards; ``assume_schanuel``
    and ``assume_gamma_catalan`` turn theirs on."""
    from sympy_extras.core import Symbol
    from sympy_extras.settings import configure, settings
    rc = load("sympy_extras_rs.core")
    options: dict[str, dict[str, bool]] = {
        'assume_schanuel': dict(assume_schanuel=True), 'without_schanuel': dict(assume_schanuel=False),
        'assume_gamma_catalan': dict(assume_gamma_catalan=True)}
    for name, option in options.items():
        with configure(assume_schanuel=option.get('assume_schanuel'),
                       assume_gamma_catalan=option.get('assume_gamma_catalan')):
            expected = _python(settings)
        assert _rust(rc.logic_call(name, [Symbol('settings')])) == expected
    assert _rust(rc.logic_call('settings', [])) == _python(settings)
