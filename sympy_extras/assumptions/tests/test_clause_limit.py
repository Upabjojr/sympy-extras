"""Tests of the limit on the clauses of the assumptions. The conjunctive
normal form of a disjunction of cases (``n`` conjunctions of ``k``
conditions: up to ``k**n`` clauses), and that of the fact that a sum of
14 real terms is real (``3**14``, each term being negative, zero or
positive), were written out in full: one inequality with a parameter
used more than 10 GB of memory. The computations run in a process of
their own with a limit on its memory."""
from __future__ import annotations

import subprocess
import sys

from sympy_extras.assumptions.ask import ask
from sympy_extras.assumptions.facts import Facts
from sympy_extras.assumptions.satask import predicates_consistent
from sympy_extras.core import Q, Symbol
from sympy_extras.core.add import add
from sympy_extras.core.logic import and_, not_, or_
from sympy_extras.logic.cnf import clauses_within, to_clauses


def _symbols(name: str, n: int) -> list[Symbol]:
    return [Symbol('%s%d' % (name, i)) for i in range(n)]


def test_the_clauses_within_a_limit() -> None:
    a, b = _symbols('a', 12), _symbols('b', 12)
    cases = or_(*[and_(p, q) for p, q in zip(a, b)])
    assert clauses_within(cases, 1000) is None
    small = or_(*[and_(p, q) for p, q in zip(a[:5], b)])
    found = clauses_within(small, 1000)
    assert found is not None and found.clauses == to_clauses(small).clauses and len(found.clauses) == 32


def test_a_sum_of_many_real_terms() -> None:
    # decided with the definition of Q.real beside, not weakened
    terms = _symbols('t', 14)
    total = add(*terms)
    real = and_(*[Q.real(t) for t in terms])
    assert not predicates_consistent(and_(real, not_(Q.real(total))))
    assert predicates_consistent(and_(real, Q.positive(total)))
    assert not predicates_consistent(and_(*[Q.positive(t) for t in terms], Q.zero(total)))


def test_a_disjunction_with_too_many_clauses_is_weakened() -> None:
    x, y = Symbol('x'), Symbol('y')
    a, b = _symbols('a', 20), _symbols('b', 20)
    cases = or_(*[and_(Q.positive(p), Q.negative(q), Q.positive(x)) for p, q in zip(a, b)])
    facts = Facts([cases, Q.real(y)])
    # what every alternative says stays known
    assert {x, y} <= facts.real
    assert ask(Q.positive(x), cases) is True
    assert ask(Q.positive(a[0]), cases) is None


def test_an_inequality_with_many_cases_of_its_parameter() -> None:
    # more than 10 GB after 7 minutes, MemoryError under a limit of 4 GB; the memory is limited to 1.5 GB here
    program = '''
import resource
resource.setrlimit(resource.RLIMIT_AS, (1500000000, 1500000000))
from sympy_extras.settings import settings
from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Integer, Rational, symbols
settings.timeout = 3
a, x = symbols('a x')
found = solve((x - a**2)*(x - 1)*(x - a**2 + 1) > 0, x)
for v in (Integer(0), Integer(1), Rational(1, 2), Integer(-2)):
    for t in [Rational(k, 4) for k in range(-9, 22)]:
        holds = (t - v**2)*(t - 1)*(t - v**2 + 1) > 0
        assert str(found.subs(a, v).contains(t)) == str(holds), (found, v, t)
'''
    done = subprocess.run([sys.executable, '-c', program], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
