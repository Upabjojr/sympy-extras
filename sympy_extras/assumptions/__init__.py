"""Assumptions written as mathematical statements.

Assumptions modelled on the user interface of Mathematica but with Python
names. Instead of predicates like ``Q.positive(x)`` the assumptions are
ordinary statements:

* ``x > 0``, ``x**2 + y**2 <= 1``, ``Eq(x, y)`` and ``Ne(x, 0)`` for
  ``Q.positive(x)`` and the like (an inequality states that both sides
  are real numbers, as in Mathematica);
* ``element(x, Integers)``, that is ``Contains(x, Integers)``, for
  ``Q.integer(x)``, and likewise ``Naturals``, ``Rationals``, ``Reals``
  (the sets of :mod:`sympy_extras.sets`), intervals, finite sets and their
  unions, intersections and complements;
* ``&``, ``|``, ``~`` or ``And``, ``Or``, ``Not``, ``Implies``,
  ``Equivalent``, ``Xor`` to combine them;
* ``ForAll(x, ...)`` and ``Exists(x, ...)`` for quantified statements.

The functions are, by module (the package exports nothing: import the
modules; each has a SymPy face ``X_sympy`` on SymPy objects):

* :func:`~sympy_extras.assumptions.ask.ask` -- the truth value of a
  statement under assumptions;
* :func:`~sympy_extras.assumptions.refine.refine` and
  :func:`~sympy_extras.assumptions.refine.simplify` -- ``Refine`` and
  ``Simplify`` with assumptions;
* :func:`~sympy_extras.assumptions.context.assuming` and
  :data:`~sympy_extras.assumptions.context.global_assumptions` --
  ``Assuming`` and ``$Assumptions``;
* :func:`~sympy_extras.assumptions.resolve.resolve` -- ``Resolve``,
  quantifier elimination over the reals;
* :func:`~sympy_extras.assumptions.sat.satisfiable`, ``tautology`` and
  ``find_instance`` -- ``SatisfiableQ``, ``TautologyQ`` and ``FindInstance``;
* :func:`~sympy_extras.assumptions.solve.solve` (native, on the core) and
  :func:`~sympy_extras.assumptions.solve_sympy.solve` (on SymPy objects) --
  ``Solve`` with assumptions and a domain;
* :func:`~sympy_extras.assumptions.limits.limit`, ``limit_seq`` and
  ``series`` (native, on the core) and
  :func:`~sympy_extras.assumptions.limits_sympy.limit`, ... (on SymPy
  objects) -- limits and expansions with the parameters carrying the
  assumptions;
* :func:`~sympy_extras.assumptions.facts.element`,
  :class:`~sympy_extras.assumptions.facts.Facts`,
  :class:`~sympy_extras.assumptions.quantifiers.ForAll`,
  :class:`~sympy_extras.assumptions.quantifiers.Exists` and
  :func:`~sympy_extras.assumptions.quantifiers.prenex` -- the
  building blocks.

The modules are written on the core (no SymPy); ``ask_sympy``,
``refine_sympy``, ``facts_sympy``, ``quantifiers_sympy``, ``context_sympy``,
... are their SymPy faces.

Two backends are used: the core's assumptions
(:func:`sympy_extras.core.ask.ask` and ``refine``), which receive the
predicates implied by the assumptions, and the cylindrical algebraic
decomposition of :mod:`sympy_extras.polys.cad`, which decides exactly every
statement which is a Boolean combination of polynomial relations between
real variables.

Examples
========

>>> from sympy_extras.core import Eq, sqrt, symbols
>>> from sympy_extras.functions import Abs
>>> from sympy_extras.sets import Integers
>>> from sympy_extras.assumptions.ask import ask
>>> from sympy_extras.assumptions.refine import refine
>>> from sympy_extras.assumptions.resolve import resolve
>>> from sympy_extras.assumptions.facts import element
>>> from sympy_extras.assumptions.quantifiers import ForAll, Exists
>>> x, y, n = symbols('x y n')
>>> ask(x**2 - 2*x + 1 >= 0, x > 0)
True
>>> refine(Abs(x - 1) + sqrt(x**2), x > 2)
2*x - 1
>>> ask(element(n**2 + n, Integers), element(n, Integers))
True
>>> resolve(ForAll(x, Exists(y, Eq(y**2, x))))
False
>>> resolve(Exists(y, Eq(y**2, x) & (y > 1)))
x > 1
"""
from __future__ import annotations

__all__: list[str] = []
