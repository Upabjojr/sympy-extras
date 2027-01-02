"""Global settings of sympy-extras.

``settings`` is the single instance; change its attributes directly or
temporarily with :func:`configure`::

    >>> from sympy_extras.settings import settings, configure
    >>> settings.numerical_checks
    True
    >>> with configure(numerical_checks=False):
    ...     settings.numerical_checks
    False
    >>> settings.numerical_checks
    True

Attributes
==========

numerical_checks : bool
    Whether the assumptions module may use certified numerical evaluation
    (with the precision below and a check of the error bound) to decide
    the sign of constant expressions such as ``sin(3) - 1/7`` and to
    discard the candidates returned by SymPy's solvers which do not
    satisfy their equation. Off, only exact evaluation is used: slower
    answers become ``None`` and some extraneous solutions are kept.
precision : int
    The number of significant digits of the numerical checks (30).
timeout : float or None
    The default time limit, in seconds, of every step handed to SymPy by
    the solvers (``dsolve``, ``integrate``, ``solve``, the verifications);
    ``None`` for no limit.
time_scale : float
    A factor applied to every time limit of the package (``timeout`` and
    the limits of the single steps alike): what the package finds within
    its limits depends on the speed of the machine, and a machine which is
    twice as slow gives the same answers with ``time_scale = 2``. It is
    read from the environment variable ``SYMPY_EXTRAS_TIME_SCALE`` when the
    package is imported (1 without it); the continuous integration, whose
    machines are slower than those the limits were chosen on, sets it.
modular_groebner : bool
    Whether the Gröbner bases of :class:`~sympy_extras.polys.ideals.Ideal`
    over the rationals are computed by the modular algorithm
    (:mod:`sympy_extras.polys.modulargroebner`) when the direct
    computation does not finish within ``groebner_direct_time``. The
    results are the same, reduced and proven, either way.
groebner_direct_time : float
    The seconds given to the direct computation of a Gröbner basis
    before the modular algorithm takes over (0.25, and twenty times as
    long for the graded orders, where the modular algorithm seldom pays
    off); zero or less to go to the modular algorithm at once.
groebner_algorithm : str
    The algorithm of the direct computation of a Gröbner basis over a
    field, here and in the images of the modular algorithm: ``'f4'`` (the
    default, :mod:`sympy_extras.polys.f4`) or ``'buchberger'``
    (:mod:`sympy_extras.polys.buchberger`, a typed port of SymPy's). The
    reduced basis is the same either way.
assume_schanuel : bool
    Whether the Risch algorithm assumes Schanuel's conjecture where no
    classical theorem decides the linear independence over the rationals
    of the constants of an integrand. On by default (decision of
    2026-12-30: OpenAI published a proof of the conjecture on 12 December
    2026, checked in Lean, not yet reviewed by mathematicians at the
    time); off, those cases raise ``NotImplementedError`` instead. The
    exponentials of the algebraic numbers, ``pi``, the logarithms of the
    primes and ``log(pi)`` are then algebraically independent, as the
    conjecture says (``pi`` together with ``E``, ``log(2)**2`` against
    ``log(3)``). A verdict "nonelementary" found under it holds if the
    conjecture does; the antiderivatives found are checked by
    differentiation (see :mod:`sympy_extras.integrals.risch.constants`).
assume_gamma_catalan : bool
    Whether, together with ``assume_schanuel``, Euler's constant
    ``EulerGamma`` and Catalan's constant ``Catalan`` are taken to be
    transcendental numbers algebraically independent of all the other
    constants and of each other. Off by default: Schanuel's conjecture
    says nothing about them (whether ``EulerGamma`` is irrational is
    open), so the integrands with them whose answer depends on it raise
    ``NotImplementedError``.
complex_special_values : bool
    Whether the isolated values of the parameters at which a closed form
    is undefined (:mod:`sympy_extras._special_values`) include complex
    points, for the parameters not known to be real: the exact roots of
    the linear and quadratic factors of what makes the closed form
    undefined (``a = I`` and ``a = -I`` of ``log(a**2 + 1)``, ``(1 + I)/2``)
    and the singular points ``+-I`` of ``atan`` and ``acot``. On by
    default; off, only real points get cases (``docs/conventions.md``,
    "Complex isolated values of the parameters").
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator, Optional

__all__ = ['Settings', 'settings', 'configure']


def _time_scale_of_the_environment() -> float:
    """The value of ``SYMPY_EXTRAS_TIME_SCALE``: 1 when it is not set, or
    not a positive number."""
    given = os.environ.get('SYMPY_EXTRAS_TIME_SCALE', '')
    try:
        scale = float(given)
    except ValueError:
        return 1.0
    return scale if 0 < scale < float('inf') else 1.0


class Settings:
    """The mutable global settings, see the module documentation."""

    def __init__(self) -> None:
        self.numerical_checks: bool = True
        self.precision: int = 30
        self.timeout: Optional[float] = 30.0
        self.time_scale: float = _time_scale_of_the_environment()
        self.modular_groebner: bool = True
        self.groebner_direct_time: float = 0.25
        self.groebner_algorithm: str = 'f4'
        self.assume_schanuel: bool = True
        self.assume_gamma_catalan: bool = False
        self.complex_special_values: bool = True

    def __repr__(self) -> str:
        return "Settings(numerical_checks=%r, precision=%r, timeout=%r)" % (
            self.numerical_checks, self.precision, self.timeout)


settings = Settings()


@contextmanager
def configure(numerical_checks: Optional[bool] = None, precision: Optional[int] = None,
              timeout: Optional[float] = None, no_timeout: bool = False,
              modular_groebner: Optional[bool] = None,
              groebner_direct_time: Optional[float] = None,
              groebner_algorithm: Optional[str] = None,
              time_scale: Optional[float] = None,
              assume_schanuel: Optional[bool] = None,
              assume_gamma_catalan: Optional[bool] = None,
              complex_special_values: Optional[bool] = None) -> Iterator[Settings]:
    """Temporarily change the settings (``no_timeout=True`` removes the
    time limit, since ``timeout=None`` means "leave unchanged" here)."""
    # validated before anything changes: a failing configure changed the
    # settings before it and left them changed (found by the Rust port)
    if time_scale is not None and not time_scale > 0:
        raise ValueError("time_scale must be positive")
    if groebner_algorithm is not None and groebner_algorithm not in ('f4', 'buchberger'):
        raise ValueError("groebner_algorithm is 'f4' or 'buchberger', got %r" % (groebner_algorithm,))
    previous = (settings.numerical_checks, settings.precision, settings.timeout)
    previous_groebner = (settings.modular_groebner, settings.groebner_direct_time)
    previous_algorithm = settings.groebner_algorithm
    previous_scale = settings.time_scale
    previous_schanuel = (settings.assume_schanuel, settings.assume_gamma_catalan)
    previous_complex = settings.complex_special_values
    if complex_special_values is not None:
        settings.complex_special_values = complex_special_values
    if assume_schanuel is not None:
        settings.assume_schanuel = assume_schanuel
    if assume_gamma_catalan is not None:
        settings.assume_gamma_catalan = assume_gamma_catalan
    if time_scale is not None:
        settings.time_scale = time_scale
    if numerical_checks is not None:
        settings.numerical_checks = numerical_checks
    if precision is not None:
        settings.precision = precision
    if timeout is not None:
        settings.timeout = timeout
    if no_timeout:
        settings.timeout = None
    if modular_groebner is not None:
        settings.modular_groebner = modular_groebner
    if groebner_direct_time is not None:
        settings.groebner_direct_time = groebner_direct_time
    if groebner_algorithm is not None:
        settings.groebner_algorithm = groebner_algorithm
    try:
        yield settings
    finally:
        settings.numerical_checks, settings.precision, settings.timeout = previous
        settings.modular_groebner, settings.groebner_direct_time = previous_groebner
        settings.groebner_algorithm = previous_algorithm
        settings.time_scale = previous_scale
        settings.assume_schanuel, settings.assume_gamma_catalan = previous_schanuel
        settings.complex_special_values = previous_complex
