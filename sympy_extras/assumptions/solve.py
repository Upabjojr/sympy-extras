"""Solving equations and inequalities under assumptions.

The equations, the unknowns, the assumptions and the solutions are
objects of the core (:mod:`sympy_extras.core`, :mod:`sympy_extras.sets`):
the solutions are sets of the core, condition sets
(:class:`~sympy_extras.sets.conditionset.ConditionSet`), images of the
integers (:class:`~sympy_extras.sets.fancysets.ImageSet`) and finite sets
of points (:class:`~sympy_extras.sets.sets.PointSet`) among them.

The module imports no SymPy: :mod:`sympy_extras.assumptions.solve_sympy`
is its face on SymPy objects. The assumptions are decided by the native
:mod:`~sympy_extras.assumptions.ask` (with :mod:`~sympy_extras.assumptions.facts`,
:mod:`~sympy_extras.assumptions.refine` and
:mod:`~sympy_extras.assumptions.analysis`), the rational equations over
the complex numbers are solved by the native
:func:`~sympy_extras.polys.rationalsolve.solveset_rational`, the families
of a regular chain with the native polynomials, and the candidates are
checked natively. The systems which are not solved by the regular chains
(the substitution method of SymPy's ``nonlinsolve``, by
:func:`~sympy_extras.solvers.solvers.solve_system`), the intersections
which the sets of the core leave unevaluated (the images ``a*k + b`` of
the integers in a bounded interval, as SymPy's ``ImageSet`` evaluates
them), the other equations and the
inequalities in one unknown (the native port of SymPy's ``solveset``,
:mod:`sympy_extras.solvers.solveset`), the transcendental
equations (:mod:`sympy_extras.solvers.transcendental`, with the Lambert W
candidates of the native port of SymPy's ``solve``), the periods of the periodic
formulas (:func:`sympy_extras.calculus.util.periodicity`), the reliable numerical values
of :mod:`sympy_extras._numeric`, the cylindrical algebraic decomposition
(:mod:`sympy_extras.polys.cad.qe`: ``solution_set``;
:mod:`sympy_extras.polys.cad.cylindrical`: ``cylindrical_set``,
``cylindrical_formula``, ``cylindrical_cases``), the
radical forms of the roots of the CAD (:mod:`sympy_extras.polys.roots`),
the isolation of real roots (:mod:`sympy_extras.solvers.isolation`),
the triangular decompositions (:mod:`sympy_extras.polys.regularchains`),
the cases of the parameters
(:func:`sympy_extras.solvers.parametric.parametric_cases`) and the linear
Diophantine systems (:mod:`sympy_extras.solvers.integers`) are native.

A system with a transcendental equation which these methods do not solve
is split by the factors of its equations and solved by substitution
(``_by_splitting``): an equation linear in an unknown gives its value in
the others, an equation in one unknown is solved by ``solveset``, and an
equation which stays unsolved is the condition of a condition set with
the values already found.
"""
from __future__ import annotations

import math
import random
from fractions import Fraction
from functools import partial
from typing import Final, Optional, Sequence, Union

from sympy_extras.core.parameters import evaluating
from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.containers import Tuple
from sympy_extras.core.evalf import N
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import (ITE, And, Boolean, BooleanFalse, BooleanLike, BooleanTrue, Equivalent, Implies, Not,
    Or, Xor, and_, false, or_, to_boolean, true)
from sympy_extras.core.mod import Mod
from sympy_extras.core.numbers import (ComplexInfinity, Float, I, Infinity, Integer, NaN, NegativeInfinity, Rational,
    number_from_fraction, pi)
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.relational import Eq, Ge, Gt, Le, Lt, Ne, Relational, eq, ne
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.polys.polytools import Poly
from sympy_extras.functions.elementary.complexes import Im, Re, abs_, im
from sympy_extras.functions.elementary.integers import floor
from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan, atan, cos, sin
from sympy_extras.sets.conditionset import ConditionSet, condition_set
from sympy_extras.sets.fancysets import (Complexes, ComplexesClass, Integers, IntegersClass,
    Naturals0Class, NaturalsClass, RationalsClass, image_set)
from sympy_extras.sets.sets import (Complement, Contains, EmptySet, EmptySetClass, FiniteSet, Intersection,
    Interval, PointSet, Reals, RealsClass, Set, Union as SetUnion, complement, finite_set, intersection, interval,
    point_set, product_set, union)
from sympy_extras._timeout import attempt
from sympy_extras.solvers.domainrule import DomainRule, check_domain_rule, lost_conditions, pieces_by_domain_rule
from sympy_extras.settings import settings

from .analysis import _continuous_on, _pieces, certified_sign, domain_of
from .ask import Assumptions, Truth, _evaluate, _facts
from .facts import Facts, _real_variables, conjuncts, normalize, to_polynomial
from .refine import _Refiner

__all__ = ['solve', 'Statement']

#: an equation or inequality to solve: an expression or a polynomial
#: (equated to zero), a relation or a Boolean combination of relations
Statement = Union[Expr, Boolean, bool, Poly]

def _sorted_symbols(symbols: set[Symbol]) -> list[Symbol]:
    return sorted(symbols, key=lambda s: s.name)


def _as_statement(item: Statement) -> Boolean:
    if isinstance(item, bool):
        return to_boolean(item)
    if isinstance(item, Expr):
        return eq(item, 0)
    if isinstance(item, Poly):
        # (as SymPy's solve: a polynomial is equated to zero, before or after a relation, sympy/sympy#32063 IA10)
        return eq(item.as_expr(), 0)
    if isinstance(item, Boolean):
        return item
    raise TypeError("an equation or a Boolean is expected, got %s" % (item,))


def _membership(x: Expr, s: Set) -> Boolean:
    """SymPy's ``Contains(x, s)``: the truth value when the membership is
    decided, the unevaluated membership otherwise."""
    found = s.contains(x)
    if isinstance(found, (BooleanTrue, BooleanFalse)):
        return found
    return Contains(x, s)


def _as_set(b: Basic) -> Set:
    if not isinstance(b, Set):
        raise TypeError("expected a set, got %s" % (b,))
    return b


def _unevaluated(s: Basic) -> bool:
    """Whether a set has an intersection, a union or a complement which
    the sets of the core do not evaluate."""
    if isinstance(s, (Intersection, Complement)):
        return True
    return any(_unevaluated(a) for a in s.args if isinstance(a, Set))


def _evaluated_set(s: Set) -> Set:
    """The set with the operations the core leaves unevaluated evaluated
    as SymPy's constructors do (see :func:`_evaluate_operations`)."""
    if not _unevaluated(s):
        return s
    return _evaluate_operations(s)


def _evaluate_operations(s: Set) -> Set:
    """The intersections and complements of ``s`` evaluated bottom up
    (SymPy's ``Intersection`` and ``Complement``): a condition set
    restricted to the other set, the images ``a*k + b`` of the integers in
    a bounded interval as a finite set, a finite set filtered by the
    decided memberships; what is not decided stays unevaluated, and so do
    the integers in an interval (SymPy's ``Range``, which the sets of the
    core do not have: the face rebuilds it)."""
    if isinstance(s, SetUnion):
        return union(*[_evaluate_operations(a) for a in s.sets])
    if isinstance(s, Complement):
        a, b = s.args_sets
        return complement(_evaluate_operations(a), _evaluate_operations(b))
    if not isinstance(s, Intersection):
        return s
    parts = [_evaluate_operations(a) for a in s.sets]
    result = parts[0]
    for other in parts[1:]:
        result = _intersect_two(result, other)
    return result


def _intersect_two(a: Set, b: Set) -> Set:
    from sympy_extras.sets.fancysets import ImageSet
    plain = intersection(a, b)
    if not isinstance(plain, Intersection):
        return plain
    for first, second in ((a, b), (b, a)):
        if isinstance(first, ConditionSet) and isinstance(second, FiniteSet) and isinstance(first.sym, Symbol) \
                and first.condition.free_symbols == {first.sym} and all(e.is_number for e in second.elements) \
                and all(isinstance(c, Ne) for c in conjuncts(first.condition)):
            # numbers against inequations Ne(x + 1, 0) (of the poles of a rational equation): by their values
            # (the roots in radicals of 2 + (-x**4 + 2*x**3 + 4*x - 5)/(x + 1) = 0 were left under the condition)
            unknown = first.sym
            verdicts = [_numeric_instance(first.condition, unknown, e, None) for e in second.elements]
            if all(v is not None for v in verdicts):
                kept = [e for e, v in zip(second.elements, verdicts) if v]
                return _intersect_two(first.base_set, finite_set(*kept) if kept else EmptySet)
        if isinstance(first, ConditionSet):
            return condition_set(first.sym, first.condition, _intersect_two(first.base_set, second))
        if isinstance(first, FiniteSet):
            return _filtered_elements(first, second, plain)
        if isinstance(first, ImageSet) and isinstance(second, Interval):
            found = _image_in(first, second)
            if found is not None:
                return found
    return plain


def _membership_truth(e: Expr, s: Set) -> Truth:
    """Whether ``e`` is in ``s``: decided by the core, by certified
    comparisons with the ends of an interval, or by the equality of
    numbers for a finite set."""
    found = s.contains(e)
    if isinstance(found, BooleanTrue):
        return True
    if isinstance(found, BooleanFalse):
        return False
    if isinstance(s, FiniteSet):
        if any(_same_number(e, k) for k in s.elements):
            return True
        return None
    if isinstance(s, Interval) and e.is_number:
        from sympy_extras.solvers.isolation import compare_points
        if _clearly_not_real(e):
            return False
        # (an end which is not known to be finite, -a for a parameter which is not known to be real, is no
        # infinite end: both roots of x**2 = 4 were kept beside x < -a, for every a)
        low = 1 if s.start.is_infinite is True else compare_points(e, s.start)
        high = 1 if s.end.is_infinite is True else compare_points(s.end, e)
        if low is None or high is None:
            return None
        if low < 0 or high < 0 or (low == 0 and s.left_open) or (high == 0 and s.right_open):
            return False
        return True
    return None


def _filtered_elements(elements: FiniteSet, other: Set, unevaluated: Set) -> Set:
    kept: list[Expr] = []
    for e in elements.elements:
        truth = _membership_truth(e, other)
        if truth is None:
            return unevaluated
        if truth:
            kept.append(e)
    return finite_set(*kept) if kept else EmptySet


#: the most integers listed for a bounded interval
_MAX_INTEGERS = 10000


def _integer_bounds(low: Expr, high: Expr) -> Optional[tuple[int, int]]:
    """Integers ``m <= n`` with every integer of ``[low, high]`` between
    them, from reliable values of the (finite) ends."""
    import math
    from sympy_extras._numeric import reliable_complex
    lo = reliable_complex(low, 30) if low.is_finite else None
    hi = reliable_complex(high, 30) if high.is_finite else None
    if lo is None or hi is None:
        return None
    m, n = math.floor(lo.real) - 1, math.ceil(hi.real) + 1
    if n - m > _MAX_INTEGERS:
        return None
    return m, n


def _image_in(image: Set, region: Interval) -> Optional[Set]:
    """The images ``a*k + b`` (``a``, ``b`` real numbers, ``k`` an
    integer) in a bounded interval, as a finite set."""
    from sympy_extras.core.function import diff
    from sympy_extras.sets.fancysets import ImageSet
    assert isinstance(image, ImageSet)
    if len(image.variables) != 1 or image.base_sets != (Integers,) or not isinstance(image.image, Expr):
        return None
    if not (region.start.is_finite and region.end.is_finite):
        return None
    k = image.variables[0]
    expression = image.image
    a = diff(expression, k)
    if a.has(k) or not a.is_number or a.is_real is not True or a.is_zero is not False:
        return None
    b = as_expr(expression.subs(k, Integer(0)))
    if not b.is_number or b.is_real is not True:
        return None
    if a.is_positive is not True and a.is_negative is not True:
        return None
    low, high = (region.start - b)/a, (region.end - b)/a
    if a.is_negative is True:
        low, high = high, low
    bounds = _integer_bounds(low, high)
    if bounds is None:
        return None
    kept: list[Expr] = []
    for n in range(bounds[0], bounds[1] + 1):
        point = as_expr(expression.subs(k, Integer(n)))
        truth = _membership_truth(point, region)
        if truth is None:
            return None
        if truth:
            kept.append(point)
    return finite_set(*kept) if kept else EmptySet


def _intersect(*sets: Set) -> Set:
    """SymPy's ``Intersection``."""
    return _evaluated_set(intersection(*sets))


def _domain_set(facts: Facts, symbols: Sequence[Symbol], domain: Optional[Set]) -> Set:
    """The set the solutions are searched in by the solvers."""
    if domain is not None:
        if isinstance(domain, (RealsClass, IntegersClass, NaturalsClass, Naturals0Class, RationalsClass,
                               ComplexesClass)) or domain.is_subset(Reals):
            return domain
    if all(s in facts.real for s in symbols):
        return Reals
    return Complexes


def _solveset(formula: Boolean, x: Symbol, domain: Set) -> Set:
    """Solve a Boolean combination of relations in one variable, atom by
    atom: a rational equation over the complex numbers by the port of
    SymPy's ``solveset_rational``, the others by the native port of
    SymPy's ``solveset`` (:mod:`sympy_extras.solvers.solveset`)."""
    if isinstance(formula, BooleanTrue):
        return domain
    if isinstance(formula, BooleanFalse):
        return EmptySet
    if isinstance(formula, And):
        inequations = [a for a in formula.args if isinstance(a, Ne) and x in a.free_symbols]
        others = [a for a in formula.args if isinstance(a, Boolean) and a not in inequations]
        if inequations and others and formula.free_symbols - {x}:
            # the inequations of the denominators at the solutions, as conditions on the parameters
            apart = _apart_from(_intersect(*[_solveset(a, x, domain) for a in others]), inequations, x)
            if apart is not None:
                return apart
        return _intersect(*[_solveset(a, x, domain) for a in formula.args if isinstance(a, Boolean)])
    if isinstance(formula, Or):
        return union(*[_solveset(a, x, domain) for a in formula.args if isinstance(a, Boolean)])
    if isinstance(formula, Not):
        negated = formula.args[0]
        if isinstance(negated, Boolean):
            return _evaluated_set(complement(domain, _solveset(negated, x, domain)))
    if isinstance(formula, Contains):
        if formula.args[0] == x:
            return _intersect(domain, _as_set(formula.args[1]))
        return condition_set(x, formula, domain)
    if isinstance(formula, Relational):
        if x not in formula.free_symbols:
            return condition_set(x, formula, domain)
        rational = _rational_solutions(formula, x, domain)
        if rational is not None:
            return rational
        from sympy_extras.solvers.solveset import solveset
        # (the generic solutions: the cases of the parameters are made
        # here, by _vanishing_leading_coefficient and cases=True)
        return solveset(formula, x, domain, generic=True)
    return condition_set(x, formula, domain)


def _rational_solutions(formula: Relational, x: Symbol, domain: Set) -> Optional[Set]:
    """The solutions of a rational equation over the complex numbers by the
    native :func:`~sympy_extras.polys.rationalsolve.solveset_rational`
    (SymPy's answer), ``None`` for the other equations."""
    if not isinstance(formula, Eq) or not isinstance(domain, ComplexesClass) or x.given_assumptions:
        return None
    from sympy_extras.polys.rationalsolve import solveset_rational
    f = as_expr(formula.lhs - formula.rhs)
    if not _low_degree(f, x):
        return None
    found = attempt(lambda: solveset_rational(f, x), settings.timeout, native=True)
    if found is None:
        return None
    solutions, excluded = found
    result = finite_set(*solutions)
    if excluded:
        result = complement(result, finite_set(*excluded))
        if not isinstance(result, (FiniteSet, EmptySetClass)):
            return None
    return result


def _never_zero(e: Expr) -> bool:
    """Whether ``e`` is zero at no finite value of its symbols at which
    it is defined, as far as its form shows it: a quotient with a
    nonzero number for its numerator (``1/a``, ``a/(a - 1) - 1``), a
    product or a positive rational power of such expressions
    (``sqrt(1/a)``)."""
    if e.is_zero is False:
        return True
    if isinstance(e, Mul):
        return all(_never_zero(as_expr(factor)) for factor in e.args)
    if isinstance(e, Pow):
        if e.exp.is_negative is True and not e.base.has(Pow) and e.exp.is_number:
            return True
        if isinstance(e.exp, Rational) and e.exp.is_positive is True:
            return _never_zero(as_expr(e.base))
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    from sympy_extras.core.function import expand
    numerator = expand(fraction(together(e))[0])
    return numerator.is_number and numerator.is_zero is False


def _nonzero_statements(e: Expr) -> list[Boolean]:
    """``Ne(e, 0)`` as inequations of the factors of ``e`` which can
    vanish, a factor which is linear in its one symbol as the value the
    symbol is not: ``Ne(a, 0)`` and ``Ne(a, 1)`` for ``a**2 - a``."""
    from sympy_extras.polys.polytools import factor
    factored = attempt(lambda: factor(e), settings.timeout, native=True)
    statements: list[Boolean] = []
    for part in Mul.make_args(e if factored is None else factored):
        base = as_expr(part)
        while isinstance(base, Pow) and isinstance(base.exp, Integer) and base.exp.is_positive is True:
            base = as_expr(base.base)
        if _never_zero(base):
            continue
        pinned = _pinned_value(Eq(base, Integer(0)))
        statement: Boolean = Ne(base, Integer(0)) if pinned is None else Ne(pinned[0], pinned[1])
        if statement not in statements:
            statements.append(statement)
    return statements


def _apart_from(solved: Set, inequations: Sequence[Ne], x: Symbol) -> Optional[Set]:
    """The elements of a set of solutions at which the inequations in
    the unknown hold (those of the denominators of an equation): an
    element at which they fail at no value of the parameters as it is
    (``1/a`` for ``1/x = a``, which is never ``0``), another one under
    the inequations written at it (``a`` under ``Ne(a, 1)`` for
    ``(x**2 - a**2)/(x - 1) = 0``); for a finite set, and for unions and
    sets under conditions on the parameters of such sets, ``None`` for
    another set. (These were ``ConditionSet(x, Ne(x, 0),
    Intersection(Complexes, {1/a}))``: a condition on the unknown.)"""
    if isinstance(solved, EmptySetClass):
        return solved
    if isinstance(solved, SetUnion):
        parts: list[Set] = []
        for member in solved.sets:
            part = _apart_from(_as_set(member), inequations, x)
            if part is None:
                return None
            parts.append(part)
        return union(*parts)
    if isinstance(solved, ConditionSet):
        if solved.sym != x or x in solved.condition.free_symbols:
            return None
        inner = _apart_from(solved.base_set, inequations, x)
        return None if inner is None else condition_set(x, solved.condition, inner)
    if not isinstance(solved, FiniteSet):
        return None
    kept: list[Expr] = []
    conditional: list[tuple[Boolean, Expr]] = []
    for solution in solved.elements:
        statements: list[Boolean] = []
        for inequation in inequations:
            try:
                difference = as_expr(inequation.lhs - inequation.rhs)._xreplace_evaluated({x: solution})
            except TypeError:
                return None
            if not isinstance(difference, Expr) or difference.has(x) or difference.is_finite is False:
                return None
            if difference == 0:
                statements.append(false)
            elif not _never_zero(difference):
                statements.extend(_nonzero_statements(difference))
        where = and_(*statements)
        if where is true:
            kept.append(solution)
        elif where is not false:
            conditional.append((where, solution))
    result: Set = finite_set(*kept) if kept else EmptySet
    seen: list[Boolean] = []
    for where, _ in conditional:
        if where not in seen:
            seen.append(where)
            result = union(result, condition_set(x, where, finite_set(*[e for w, e in conditional if w == where])))
    return result


#: the largest degree of the numerator solved natively: the roots of the
#: quartics, which SymPy writes by Ferrari's formulas over its domain EX,
#: come out of the port in another (trigonometric) form
_NATIVE_DEGREE = 3


def _low_degree(f: Expr, x: Symbol) -> bool:
    """Whether the numerator of ``f`` is a polynomial in ``x`` of degree at
    most :data:`_NATIVE_DEGREE`."""
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import degree
    numerator = f.as_numer_denom()[0]
    try:
        return numerator.is_polynomial(x) is True and degree(numerator, x) <= _NATIVE_DEGREE
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return False


def _holds_at(formula: Boolean, values: dict[Basic, Basic], facts: Facts) -> Truth:
    """Whether the formula holds at the values, under the facts about the
    remaining symbols."""
    instance = _instance(formula, values, facts)
    if instance is None:
        return None
    return _evaluate(instance, facts)


def _instance(formula: Boolean, values: dict[Basic, Basic], facts: Optional[Facts] = None) -> Optional[Boolean]:
    """The formula at the values, in normal form. A value which is known
    not to be real makes an inequality an error of the core (``I > 0``:
    ``TypeError``, as in SymPy): an inequality among the conjuncts which
    cannot be written at the values does not hold there, and the formula
    is false (the bug: the complex cube roots of a positive ``a`` against
    ``x > 0`` raised the error out of ``solve``); ``None`` when the
    inequality is deeper in the formula."""
    values = _with_real_memberships(formula, values, facts)
    try:
        return normalize(to_boolean(formula._xreplace_evaluated(values)))
    except TypeError:
        pass
    parts: list[Boolean] = []
    for c in conjuncts(formula):
        try:
            parts.append(to_boolean(c._xreplace_evaluated(values)))
        except TypeError:
            if isinstance(c, (Gt, Ge, Lt, Le)):
                return false
            return None
    return normalize(and_(*parts))


def _with_real_memberships(formula: Boolean, values: dict[Basic, Basic], facts: Optional[Facts]) -> dict[Basic, Basic]:
    """The substitution with the memberships ``Contains(x, Reals)`` of
    the formula at the values added to it: ``true`` or ``false`` where
    the core knows, the exact condition for the value to be real where
    one is written (:func:`_real_condition`: ``a >= 0`` for ``sqrt(a)``),
    the membership of the value otherwise. Substituted as any other
    atom, the membership of ``sqrt(a)`` was written ``(-oo < sqrt(a)) &
    (sqrt(a) < oo)``, which the normal form took for true: every
    candidate with parameters counted as a real number, and
    ``solve(Eq(x**2, a), x, domain=Reals)`` was ``{-sqrt(a), sqrt(a)}``
    whatever the sign of ``a``."""
    rule: dict[Basic, Basic] = {}
    for atom in formula.atoms(Contains):
        if not isinstance(atom, Contains) or not isinstance(atom.args[1], RealsClass):
            continue
        element = atom.args[0]._xreplace_evaluated(values)
        if element == atom.args[0] or not isinstance(element, Expr):
            continue
        if element.is_real is True:
            rule[atom] = true
        elif element.is_extended_real is False:
            rule[atom] = false
        else:
            written = _real_condition(element, facts) if facts is not None else None
            rule[atom] = written if written is not None else Contains(element, Reals)
    if not rule:
        return values
    rule.update(values)
    return rule


def _real_condition(e: Expr, facts: Facts) -> Optional[Boolean]:
    """The exact condition on the parameters under which ``e`` is a real
    number, where one root tells it
    (:func:`~sympy_extras.solvers.solvers.radical_real_condition`:
    ``a >= 0`` for ``sqrt(a)``), the symbols which the facts make real
    taken for real numbers, with the signs the facts give them; ``None``
    when none is written."""
    from sympy_extras.solvers.solvers import radical_real_condition
    forward: dict[Basic, Basic] = {}
    back: dict[Basic, Basic] = {}
    for symbol in _sorted_symbols(e.free_symbols):
        if symbol not in facts.real or symbol.is_real is True:
            continue
        if _evaluate(normalize(symbol > 0), facts) is True:
            dummy = Dummy(symbol.name, positive=True)
        elif _evaluate(normalize(symbol < 0), facts) is True:
            dummy = Dummy(symbol.name, negative=True)
        else:
            dummy = Dummy(symbol.name, real=True)
        forward[symbol] = dummy
        back[dummy] = symbol
    found = radical_real_condition(as_expr(e._xreplace_evaluated(forward)))
    if found is None:
        return None
    # (the inequalities as statements which no value of the parameters makes an error of the core:
    # 1/a >= 0 for sqrt(1/a) was one at a = 0, zoo >= 0)
    from sympy_extras.solvers.transcendental import _parameter_statement
    return to_boolean(_parameter_statement(found)._xreplace_evaluated(back))


def _real_where(e: Expr, x: Symbol, condition: Boolean, facts: Facts) -> Optional[Boolean]:
    """The condition on the parameters under which the candidate ``e``
    is a solution, for a candidate of which only the membership in the
    reals is not decided: the exact condition for it to be real
    (:func:`_real_condition`), ``None`` when the rest of the condition
    is not decided either or no such condition is written."""
    memberships = [c for c in conjuncts(condition)
                   if isinstance(c, Contains) and c.args[0] == x and isinstance(c.args[1], RealsClass)]
    if not memberships:
        return None
    rest = and_(*[c for c in conjuncts(condition) if c not in memberships])
    if rest is not true and _holds_at(rest, {x: e}, facts) is not True:
        return None
    return _real_condition(e, facts)


def _real_form(e: Expr, facts: Facts) -> Optional[Expr]:
    """A candidate for a real solution: ``None`` when ``e`` is known not
    to be real for every value of its symbols under the facts, its real
    part when it is known to be real in a form which does not show it,
    ``e`` itself otherwise. The core decides, with the symbols replaced
    by symbols which carry the signs the facts give them: of the cube
    roots of ``-a`` for a positive ``a``, ``(-1)**(1/3)*a**(1/3)`` is
    not real and ``-(-1)**(1/3)*a**(1/3)/2 + (-1)**(5/6)*sqrt(3)*a**(1/3)/2``
    is ``-a**(1/3)``."""
    if e.is_extended_real is False:
        return None
    symbols = [s for s in e.free_symbols if isinstance(s, Symbol)]
    if not symbols or len(symbols) != len(e.free_symbols) or any(s not in facts.real for s in symbols):
        return e
    forward: dict[Basic, Basic] = {}
    back: dict[Basic, Basic] = {}
    for s in symbols:
        if s.is_positive is True or _evaluate(normalize(s > 0), facts) is True:
            d = Dummy(s.name, positive=True)
        elif s.is_negative is True or _evaluate(normalize(s < 0), facts) is True:
            d = Dummy(s.name, negative=True)
        else:
            return e
        forward[s] = d
        back[d] = s
    signed = as_expr(e._xreplace_evaluated(forward))
    if signed.is_extended_real is not None:
        return e if signed.is_extended_real else None
    parts = attempt(lambda: signed.as_real_imag(), settings.timeout, native=True)
    if parts is None:
        return e
    if parts[1].is_zero is False:
        return None
    if parts[1].is_zero is True:
        return as_expr(parts[0].xreplace(back))
    return e


def _has_nested_roots(e: Expr) -> bool:
    """Whether a root of the expression has a root with a parameter in
    its radicand (Cardano's formula)."""
    return any(isinstance(inner, Pow) and inner is not outer and inner.exp.is_integer is not True and inner.free_symbols
               for outer in e.atoms(Pow) if isinstance(outer, Pow) and outer.exp.is_integer is not True
               for inner in outer.base.atoms(Pow))


def _condition_at(condition: Boolean, x: Symbol, e: Expr, facts: Facts, under: Boolean = true,
                  real: bool = False, candidate_is_real: bool = False) -> Optional[Boolean]:
    """The condition on the parameters under which the assumptions
    ``condition`` on the unknown ``x`` hold at the candidate ``e``, for
    a conjunction of relations and memberships of ``x``: an inequality
    ``f(x) > g(x)`` is the sign of ``f(e) - g(e)``
    (:func:`~sympy_extras.solvers.solvers.sign_statement`: exact for
    parameters which are not known to be real, ``Eq(im(a), 0) & (re(a)
    > 0)`` for ``sqrt(a) > 0``), an equation or an inequation is itself
    at ``e``, and so is a membership (that in the reals is the statement
    that ``e`` is real). The symbols which the facts make real are real
    numbers in it, with the signs the facts give them. ``None`` for
    another condition, or when no conjunct becomes a statement free of
    the unknown. The condition ``under`` on the parameters is joined
    with it (that under which the candidate is written so: ``a <= 0``
    for ``-(-a)**(1/3)``, and the two are tidied together). For
    ``real`` solutions the statement that the candidate is a real number
    is part of it (the statements on the unknown do not say it where
    their bound is not a real number: ``sqrt(s) > log(r)`` holds at ``s
    = -pi**2``, ``r = -1/2``, where both sides have the imaginary part
    ``pi``). The inequations of the facts on the parameters of the
    condition are part of it too (``Ne(r, 0)``, which the statement ``x
    <= 1/r`` leaves beside ``r*(r*x - 1) <= 0`` when its denominator is
    cleared: the candidate ``1`` came under ``(r >= 0) & (r <= 1)``)."""
    forward, back = _signed_stand_ins(e.free_symbols | (condition.free_symbols - {x}) | under.free_symbols, facts)
    signed = as_expr(e._xreplace_evaluated(forward))
    rule: dict[Basic, Basic] = dict(forward)
    rule[x] = signed
    statements: list[Boolean] = [] if under is true else [to_boolean(under._xreplace_evaluated(forward))]
    parameters = (e.free_symbols | condition.free_symbols) - {x}
    inequations = [to_boolean(c._xreplace_evaluated(forward)) for c in facts.conjuncts
                   if isinstance(c, Ne) and c.free_symbols and c.free_symbols <= parameters]
    for c in conjuncts(condition):
        if x not in c.free_symbols:
            statements.append(to_boolean(c._xreplace_evaluated(forward)))
            continue
        statement: Boolean
        if isinstance(c, (Gt, Ge, Lt, Le)):
            difference = as_expr(c.lhs - c.rhs)._xreplace_evaluated(rule)
            if not isinstance(difference, Expr) or difference.has(x):
                return None
            statement = _sign_statement(difference, c.rel_op)
            # (where the sign is written on the parts of an expression, not of a parameter alone)
            between_real = _between_real_numbers(c, x, signed, forward, candidate_is_real) \
                if (real or candidate_is_real) and any(not isinstance(part.args[0], Symbol)
                                                       for part in statement.atoms(Re, Im)) else None
            if between_real is not None:
                statement = between_real
            elif real and signed.is_real is not True:
                # (a bound which is not a real number for every value of the parameters does not make
                # the candidate real: the statement that it is one beside it)
                beside: dict[Basic, Basic] = dict(forward)
                beside[x] = Dummy(x.name, real=True)
                if as_expr(as_expr(c.lhs - c.rhs)._xreplace_evaluated(beside)).is_real is not True \
                        or not _real_only_at_real(as_expr(as_expr(c.lhs - c.rhs)._xreplace_evaluated(forward)), x):
                    statement = and_(_sign_statement(signed, 'real'), statement)
        elif isinstance(c, (Eq, Ne)):
            try:
                statement = to_boolean(c._xreplace_evaluated(rule))
            except TypeError:
                return None
            if isinstance(statement, (Eq, Ne)):
                # (a principal root equal to a number as the value of the parameter: Ne(a, 8) for
                # Ne(a**(1/3), 2))
                from sympy_extras.solvers.transcendental import _parameter_statement
                statement = _parameter_statement(statement)
        elif isinstance(c, Contains) and c.args[0] == x and isinstance(c.args[1], Set) \
                and x not in c.args[1].free_symbols:
            base = c.args[1]
            if isinstance(base, RealsClass):
                statement = _sign_statement(signed, 'real')
            elif isinstance(base, (IntegersClass, RationalsClass)):
                statement = _membership(-signed if signed.could_extract_minus_sign() else signed, base)
            elif isinstance(base, (NaturalsClass, Naturals0Class)) and not _has_nested_roots(signed):
                # (the sign of Cardano's formula on real and imaginary parts takes minutes: such a candidate
                # stays under the condition on the unknown)
                statement = and_(_membership(signed, Integers),
                                 _sign_statement(signed, '>' if isinstance(base, NaturalsClass) else '>='))
            else:
                return None
        else:
            return None
        if statement.has(x):
            return None
        statements.append(statement)
    found = and_(*statements, *inequations)
    if found is not true and found is not false:
        # ((c > 0) & (c < 1) for (c > 0) & (c - 1 < 0), a > 1 for (a > 0) & (a*(1 - a) < 0))
        from sympy_extras.solvers.transcendental import _tidy
        found = _tidy(found)
    for c in inequations:
        # (an inequation which the other statements imply is not written: Ne(a, 0) beside re(a) > 0)
        if isinstance(found, And) and c in found.args:
            rest = and_(*[to_boolean(other) for other in found.args if other != c])
            if _implied(c, rest, []):
                found = rest
    found = to_boolean(found._xreplace_evaluated(back))
    if found is true or found is false:
        return found
    # (the statements on real and imaginary parts are not read by the facts, and cost seconds there)
    decided = _evaluate_safely(found, facts) if not found.has(Re) and not found.has(Im) \
        and not _open_in_a_parameter(found, facts, x) else None
    if decided is not None:
        return true if decided else false
    return found


def _open_in_a_parameter(found: Boolean, facts: Facts, x: Symbol) -> bool:
    """Whether a condition on the parameters with a function of them
    (``exp(r)``, ``log(r)``) has, among the members of its conjunction,
    a relation ``k*p + c op 0`` in a parameter ``p`` of which the facts
    say nothing, with a number ``k != 0`` and ``c`` free of ``p``: such
    a relation fails at some real ``p``, the condition is not true for
    every value of the parameters, and asking the facts for it decides
    nothing (the decomposition with the bounds of the functions ran to
    its time limit, 5 s for each: ``a - exp(r) < 0`` of ``solve(x - a,
    x, x < exp(r), domain=Reals)`` took 6 s, ``(a >= 0) & (a - exp(2*r)
    > 0)`` 11 s). The condition is returned as it is."""
    from sympy_extras.core.function import DefinedFunction
    from sympy_extras.solvers.transcendental import _coefficients
    if not found.has(DefinedFunction):
        return False
    for c in conjuncts(found):
        if not isinstance(c, Relational):
            continue
        difference = as_expr(c.lhs - c.rhs)
        for p in _sorted_symbols(difference.free_symbols):
            if not _silent_on(facts, {p}, x) or set(p.given_assumptions) - {'real', 'commutative'}:
                continue
            coefficients = _coefficients(difference, p)
            if coefficients is not None and not set(coefficients) - {0, 1} and 1 in coefficients \
                    and not coefficients[1].free_symbols and coefficients[1].is_zero is False:
                return True
    return False


def _between_real_numbers(c: Relational, x: Symbol, candidate: Expr, forward: dict[Basic, Basic],
                          known_real: bool) -> Optional[Boolean]:
    """The statement ``c``, ``k*x + bound op 0`` with a real ``k`` and a
    bound in real parameters, at a real candidate, as a
    statement between real numbers: the candidate is a real number, the
    bound is one, and the relation holds between them. The sign of the
    difference was written on its real and imaginary parts where both
    have a term which is not real everywhere (``Eq(im(sqrt(s) -
    log(r)), 0) & (re(sqrt(s) - log(r)) > 0)`` for ``x > log(r)`` at
    ``sqrt(s)``, which is ``(s >= 0) & (r > 0) & (sqrt(s) - log(r) >
    0)``: the first two members decide the conjunction where the third
    one compares numbers which are not real). A parameter of the
    candidate which the statement that it is real makes real
    (``Eq(im(a), 0) & (re(a) >= 0)`` for ``sqrt(a)``) is a real number
    in the relation, which is written on ``re(a)``. A candidate which is
    ``known_real`` (under the condition of its half-line: ``-(-s)**(1/3)``
    under ``s <= 0``) needs no statement of its own. ``None`` where a
    statement is not written without real and imaginary parts so."""
    from sympy_extras.solvers.transcendental import _coefficients
    coefficients = _coefficients(as_expr(as_expr(c.lhs - c.rhs)._xreplace_evaluated(forward)), x)
    if coefficients is None or set(coefficients) - {0, 1} or 1 not in coefficients:
        return None
    slope, bound = coefficients[1], coefficients.get(0, Integer(0))
    if slope.is_real is not True or any(symbol.is_real is not True for symbol in slope.free_symbols | bound.free_symbols):
        return None
    candidate_real = true if known_real else _sign_statement(candidate, 'real')
    as_real: dict[Basic, Basic] = {}
    on_parts: dict[Basic, Basic] = {}
    for symbol in _sorted_symbols(candidate.free_symbols):
        if symbol.is_real is True:
            continue
        if eq(Im(symbol), 0) not in conjuncts(candidate_real):
            return None
        stand_in = Dummy(symbol.name, real=True)
        as_real[symbol] = stand_in
        on_parts[stand_in] = Re(symbol)
    real_candidate = as_expr(candidate._xreplace_evaluated(as_real))
    difference = as_expr(slope*real_candidate + bound)
    relation = _sign_statement(difference, c.rel_op)
    if relation.has(Re) or relation.has(Im):
        bound_real = _sign_statement(bound, 'real')
        relation = and_(true if known_real else _sign_statement(real_candidate, 'real'), bound_real,
                        to_boolean(c._evaluated((difference, Integer(0)))))
    if relation.has(Re) or relation.has(Im) or (not as_real and (candidate_real.has(Re) or candidate_real.has(Im))):
        return None
    return and_(candidate_real, to_boolean(relation._xreplace_evaluated(on_parts)))


def _real_only_at_real(difference: Expr, x: Symbol) -> bool:
    """Whether ``difference``, real at the real values of ``x``, is real
    at them only: ``k*x + c`` with real ``k``, not zero, and ``c``. The
    difference of the sides of ``x**2 < 4`` is real at ``x = sqrt(-r)``
    for a positive ``r`` too, where the candidate is no real number
    (``solve(x**2 + r, x, x**2 < 4, domain=Reals)`` had both roots under
    ``r > -4``, and ``solve(x - I*r, x, x**2 < r, domain=Reals)`` had
    ``I*r`` under ``r > 0``)."""
    from sympy_extras.solvers.transcendental import _coefficients
    coefficients = _coefficients(difference, x)
    if coefficients is None or set(coefficients) - {0, 1} or 1 not in coefficients:
        return False
    slope, constant = coefficients[1], coefficients.get(0, Integer(0))
    return slope.is_real is True and slope.is_zero is False and constant.is_real is True


def _implied(c: Boolean, rest: Boolean, known: Sequence[Boolean]) -> bool:
    """Whether the statements ``rest`` (and the ``known`` ones) imply the
    statement ``c`` on the parameters, a parameter which they make real
    (``Eq(im(a), 0)``) taken as a real symbol: ``Ne(a, 0)`` beside
    ``Eq(im(a), 0) & (re(a) > 0)``."""
    as_real: dict[Basic, Basic] = {}
    for other in conjuncts(rest):
        if isinstance(other, Eq) and other.rhs == 0 and isinstance(other.lhs, Im) \
                and isinstance(other.lhs.args[0], Symbol):
            stand_in = Dummy(other.lhs.args[0].name, real=True)
            as_real.update({Re(other.lhs.args[0]): stand_in, other.lhs: Integer(0), other.lhs.args[0]: stand_in})
    try:
        return _evaluate(normalize(to_boolean(c._xreplace_evaluated(as_real))),
                         Facts([to_boolean(rest._xreplace_evaluated(as_real))] + list(known))) is True
    except (TypeError, ValueError):
        return False


def _signed_stand_ins(symbols: set[Symbol], facts: Facts) -> tuple[dict[Basic, Basic], dict[Basic, Basic]]:
    """Real symbols to stand for the symbols which the facts make real,
    with the signs the facts give them, and the way back."""
    forward: dict[Basic, Basic] = {}
    back: dict[Basic, Basic] = {}
    for symbol in _sorted_symbols(symbols):
        if symbol not in facts.real or symbol.is_real is True:
            continue
        if _evaluate(normalize(symbol > 0), facts) is True:
            dummy = Dummy(symbol.name, positive=True)
        elif _evaluate(normalize(symbol < 0), facts) is True:
            dummy = Dummy(symbol.name, negative=True)
        else:
            dummy = Dummy(symbol.name, real=True)
        forward[symbol] = dummy
        back[dummy] = symbol
    return forward, back


def _reliable_value(e: Expr, digits: int) -> Optional[Expr]:
    from sympy_extras._numeric import reliable_value
    return reliable_value(e, digits)


def _clearly_not_real(e: Basic) -> bool:
    """Whether the imaginary part of a number is clearly nonzero, by
    numerical evaluation (when the settings allow it)."""
    if not settings.numerical_checks:
        return False
    digits = settings.precision
    # a value whose branch a rounding error chooses is not "clearly"
    # anything (the bug: log(-2*sqrt(2) - 2*sqrt(z)) - I*pi with z a sum
    # which is exactly zero, a real number, was found not real)
    value = _reliable_value(e, digits) if isinstance(e, Expr) else None
    if value is None:
        return False
    imaginary = N(im(value), digits)
    return imaginary.is_number and (abs_(imaginary) > Rational(1, 10)**(digits*2//3)) is true


def _same_number(first: Basic, second: Basic) -> bool:
    """Whether two constant expressions are the same number: structurally,
    by simplification, or -- for algebraic numbers written in different
    radicals -- by a high precision evaluation confirmed by a common
    minimal polynomial."""
    if first == second:
        return True
    if not (isinstance(first, Expr) and isinstance(second, Expr)):
        return False
    if first.free_symbols or second.free_symbols:
        return False
    # two numbers which reliable values tell apart first: simplifying the difference of two quartic roots in
    # radicals took 10 s each (solve of a rational equation of degree 5 over C took a minute)
    apart, size = _reliable_value(first - second, 60), _reliable_value(first, 60)
    if apart is not None and size is not None:
        try:
            if abs(complex(apart)) > 1e-50*max(1.0, abs(complex(size))):
                return False
        except (TypeError, ValueError, OverflowError):
            pass
    from sympy_extras.simplify.simplify import simplify
    difference = attempt(lambda: simplify(first - second), settings.timeout, native=True)
    if difference is not None and difference == 0:
        return True
    if difference is not None and difference.is_number and difference.is_zero is False:
        # a number the core knows not to be zero: the evaluation below
        # would find it apart
        return False
    # two conjugates have the same minimal polynomial, and are told apart
    # by their values only: not by values whose branch a rounding error
    # chooses (see reliable_form)
    apart, size = _reliable_value(first - second, 60), _reliable_value(first, 60)
    if apart is None or size is None:
        return False
    try:
        gap, scale = abs(complex(apart)), max(1.0, abs(complex(size)))
    except (TypeError, ValueError, OverflowError):
        return False
    if gap > 1e-50*scale:
        return False
    if not (first.is_algebraic and second.is_algebraic):
        return False
    from sympy_extras.polys.numberfields.minpoly import minimal_polynomial
    t = Dummy('t')
    polynomials = attempt(lambda: (minimal_polynomial(first, t), minimal_polynomial(second, t)),
                          settings.timeout, native=True)
    return polynomials is not None and polynomials[0] == polynomials[1]


def _without_mixed_statements(facts: Facts, unknowns: Sequence[Symbol]) -> Facts:
    """The facts which hold whatever the values of the unknowns are: a
    statement with an unknown and a parameter is a condition to ask of a
    solution, not a fact about the parameter (the parameters which it
    makes real stay real). Asked under itself it held for every value of
    the parameter: ``solve(y, y, y**2 <= 2*r)`` was ``{0}`` for every
    real ``r`` (``y**2 <= 2*r`` says ``r >= 0``), and ``solve(p - r, p, p
    <= r)`` was ``{r}`` for a positive ``p``, for a negative ``r`` too."""
    of_unknowns = set(unknowns)
    kept = [c for c in facts.conjuncts if not (c.free_symbols & of_unknowns and c.free_symbols - of_unknowns)]
    if len(kept) == len(facts.conjuncts):
        return facts
    return Facts(kept + [Contains(p, Reals) for p in _sorted_symbols(facts.real) if p.is_real is not True])


def _filter_finite(elements: Sequence[Expr], x: Symbol, condition: Boolean, facts: Facts,
                   formula: Boolean = true, real: bool = False) -> Set:
    """Keep the elements at which the condition holds, and put the
    undecided ones in a :class:`~sympy_extras.sets.conditionset.ConditionSet`.
    Elements at which the solved formula itself provably fails (SymPy's
    solvers return extraneous roots of radical equations), and elements
    which are clearly not real when ``real`` solutions are wanted, are
    dropped."""
    facts = _without_mixed_statements(facts, [x])
    kept: list[Expr] = []
    undecided: list[Expr] = []
    conditional: list[tuple[Boolean, Expr]] = []
    # (the roots of a polynomial equation are roots of it for every value of the parameters: asking the
    # facts whether the equation holds at a root with a parameter took 10 to 15 s for a complex cube root)
    polynomial_equation = isinstance(formula, Eq) and as_expr(formula.lhs - formula.rhs).is_polynomial(x)
    # (a number which is a root of the numerator of a rational equation fails it only at a pole, which the
    # evaluation with 30 digits sees: asking the facts whether -4 - (2*x**5 - 3*x**4 - 5*x**3 + x**2)/(2*x)
    # = 0 holds at each quartic root in radicals took a minute, through their minimal polynomials)
    rational_equation = all(isinstance(c, (Eq, Ne)) and as_expr(c.lhs - c.rhs).is_rational_function(x) is True
                            for c in conjuncts(formula)) and any(isinstance(c, Eq) for c in conjuncts(formula))
    # (a candidate which contradicts the flags of the unknown is none, and the condition sets refuse it:
    # solve(3*x**2 - 1, x, Ne(x, b)) was a TypeError for an integer x)
    flags = _flags(x) if set(x.given_assumptions) - {'real', 'commutative'} else true

    def exact(e: Expr) -> tuple[Optional[Boolean], Expr]:
        where = _real_where(e, x, condition, facts)
        if where is None:
            # a root of unity times a principal root (the candidates of x**3 = a) on the half-line of
            # the parameter where it is real, written in real terms there: -(-a)**(1/3) under a < 0
            # for x < 0 (the condition was written on atan2(im(a), re(a))/3 and the candidate was
            # left as -a**(1/3)/2 + sqrt(3)*I*a**(1/3)/2)
            rotated = _on_its_real_ray(condition, x, e, facts)
            if rotated is not None:
                where, e = rotated
        if where is None:
            # the assumptions on the unknown at the candidate, as a condition on the parameters (the
            # candidates were left under the condition on the unknown: ConditionSet(x, x > 0,
            # {-sqrt(a), sqrt(a)}) for x**2 = a, and -sqrt(a) is positive for no a), with a domain
            # given too (they were kept under the statements on the unknown there, for the definite
            # integrals, which read the conditions on the parameters now)
            where = _condition_at(condition, x, e, facts, real=real)
        return where, e

    for e in elements:
        if flags is not true and e.is_number and _holds_at(flags, {x: e}, facts) is False:
            continue
        if real:
            if _clearly_not_real(e):
                continue
            real_form = _real_form(e, facts)
            if real_form is None:
                continue
            e = real_form
        if formula is not true and rational_equation and not e.free_symbols:
            numeric = _numeric_instance(formula, x, e, facts)
            if numeric is False:
                continue
        else:
            numeric = None
        if formula is not true and not (polynomial_equation and e.free_symbols) and numeric is not True:
            at_point = _instance(formula, {x: e})
            # (log(a) < I*pi, sqrt(x) - log(a) > 0 at x = -pi**2, is an error of ask: it holds for -1 < a < 0)
            unreal = at_point is not None and any(c.has(I) for c in at_point.atoms(Gt, Lt, Ge, Le))
            if at_point is not None and not unreal and (_evaluate(at_point, facts) is False or _numeric_root(at_point) is False):
                continue
        where: Optional[Boolean] = None
        value: Truth = None
        # a candidate with parameters of which the facts say nothing: the exact condition first (the facts
        # were asked first, 1 to 3 s for each complex candidate, and decided nothing)
        quick = bool(e.free_symbols) and _silent_on(facts, (e.free_symbols | condition.free_symbols) - {x}, x)
        if quick:
            where, e = exact(e)
        if where is None:
            value = _holds_at(condition, {x: e}, facts)
            if value is None and real and _not_real_where_condition_fails(e, x, condition, facts):
                continue
        if value is True:
            where = true
        elif value is None and where is None and not quick:
            where, e = exact(e)
        if value is False:
            continue
        if where is None:
            undecided.append(e)
        elif where is true:
            # the same number in two radical forms is one solution, and a
            # FiniteSet only merges structurally equal ones
            # (sympy-extras#50)
            if not any(_same_number(e, k) for k in kept):
                kept.append(e)
        elif isinstance(where, Or):
            # (each interval and each value of the parameter as a condition of its own: sqrt(a) under
            # Eq(a, 0) | (a >= 1) for x <= a, and its value 0 at a = 0 is that of -sqrt(a) there)
            conditional.extend((to_boolean(part), e) for part in where.args)
        elif where is not false:
            conditional.append((where, e))
    conditional = _at_pinned_values(conditional, kept)
    result: Set = finite_set(*kept) if kept else EmptySet
    seen: list[Boolean] = []
    for where, _ in conditional:
        if where not in seen:
            seen.append(where)
            result = union(result, condition_set(x, where, finite_set(*[e for w, e in conditional if w == where])))
    if undecided:
        result = union(result, condition_set(x, condition, finite_set(*undecided)))
    return result


def _on_its_real_ray(condition: Boolean, x: Symbol, e: Expr, facts: Facts) -> Optional[tuple[Boolean, Expr]]:
    """The condition on the parameters under which the candidate ``e``,
    a number which is not real times a principal root, is a real number
    at which the assumptions ``condition`` on the unknown hold, and the
    candidate in real terms under it
    (:func:`~sympy_extras.solvers.solvers.real_root_form`: exact, the
    values of the parameter at the end of the half-line included). Only
    for assumptions which make the unknown real; ``None`` for another
    candidate."""
    if not any((isinstance(c, Contains) and c.args[0] == x and isinstance(c.args[1], RealsClass))
               or (isinstance(c, (Gt, Ge, Lt, Le)) and x in c.free_symbols) for c in conjuncts(condition)) \
            and x not in facts.real:
        return None
    from sympy_extras.solvers.solvers import real_root_form
    forward, back = _signed_stand_ins(e.free_symbols, facts)
    found = real_root_form(as_expr(e._xreplace_evaluated(forward)))
    if found is None:
        return None
    on_ray, form = to_boolean(found[0]._xreplace_evaluated(back)), as_expr(found[1]._xreplace_evaluated(back))
    if on_ray is false:
        return None
    # (with the half-line itself, the two tidied together: a < -sqrt(2) for (a <= 0) & (a < -sqrt(2)))
    where = _condition_at(condition, x, form, facts, on_ray, candidate_is_real=True)
    if where is None:
        return None
    return where, form


def _pinned_value(where: Boolean) -> Optional[tuple[Symbol, Expr]]:
    """The parameter and its value for an equation which is linear in
    its one symbol with numbers for coefficients: ``(c, 0)`` for
    ``Eq(-sqrt(3)*c/2, 0)``."""
    if not isinstance(where, Eq):
        return None
    difference = as_expr(where.lhs - where.rhs)
    symbols = _sorted_symbols(difference.free_symbols)
    if len(symbols) != 1 or len(difference.free_symbols) != 1:
        return None
    parameter = symbols[0]
    from sympy_extras.core.function import expand
    constant = as_expr(difference.subs(parameter, Integer(0)))
    slope = as_expr(expand(as_expr(difference.subs(parameter, Integer(1))) - constant))
    if not slope.is_number or slope.is_zero is not False or constant.has(parameter):
        return None
    if expand(difference - slope*parameter - constant) != 0:
        return None
    return parameter, as_expr(expand(-constant/slope))


def _at_pinned_values(conditional: Sequence[tuple[Boolean, Expr]], kept: Sequence[Expr]) -> list[tuple[Boolean, Expr]]:
    """The candidates under conditions, those under a condition which is
    one value of a parameter written at that value (``Eq(c, 0)`` and
    ``0`` for ``c*(-1/2 + sqrt(3)*I/2)`` under ``Eq(sqrt(3)*c/2, 0)``),
    without those which a candidate kept for every value of the
    parameters gives there (``c`` at ``c = 0``: the real solutions of
    ``x**3 = c**3`` are ``{c}``), or one kept under a condition which
    holds at that value (``a**(1/3)`` under ``a >= 0`` beside ``0``
    under ``Eq(a, 0)``)."""
    found: list[tuple[Boolean, Expr]] = []
    for where, e in conditional:
        pinned = _pinned_value(where)
        if pinned is None:
            found.append((where, e))
            continue
        parameter, value = pinned
        try:
            there = as_expr(e.subs(parameter, value))
            others = [as_expr(k.subs(parameter, value)) for k in kept]
            for condition, k in conditional:
                if _pinned_value(condition) is None and condition.subs(parameter, value) is true:
                    others.append(as_expr(k.subs(parameter, value)))
        except (TypeError, ValueError):
            found.append((where, e))
            continue
        if there.is_finite is False or any(other == there for other in others):
            continue
        statement = (to_boolean(Eq(parameter, value)), there)
        if statement not in found:
            found.append(statement)
    return found


def _real_and_imaginary_parts(e: Expr, facts: Facts) -> Optional[tuple[Expr, Expr]]:
    """The real and imaginary parts of ``e`` when its symbols are all real
    under the facts, ``None`` otherwise."""
    symbols = [s for s in e.free_symbols if isinstance(s, Symbol)]
    if len(symbols) != len(e.free_symbols) or any(s not in facts.real for s in symbols):
        return None
    forward: dict[Basic, Basic] = {}
    back: dict[Basic, Basic] = {}
    for s in symbols:
        d = Dummy(s.name, real=True)
        forward[s] = d
        back[d] = s
    re_part, im_part = as_expr(e.xreplace(forward)).as_real_imag()
    return as_expr(re_part.xreplace(back)), as_expr(im_part.xreplace(back))


def _not_real_where_condition_fails(e: Expr, x: Symbol, condition: Boolean, facts: Facts) -> bool:
    """Whether ``e`` is a real solution nowhere: it is real only where its
    imaginary part vanishes, and there the condition fails. (The points
    -I*y and I*y of x**2 + y**2 for a real y are real at y = 0 only, where
    they are 0, and 0 is not in (p, q) for p > 0; SymPy's Q.real(I*y) is
    False for a real y, which forgot y = 0, sympy-extras#25.)"""
    if not e.has(I):
        return False
    parts = _real_and_imaginary_parts(e, facts)
    if parts is None or parts[1] == 0:
        return False
    return _holds_at(and_(condition, Eq(parts[1], Integer(0))), {x: parts[0]}, facts) is False


def _numeric_root(instance: Boolean) -> Truth:
    """Whether the equations of a formula without free symbols hold, by
    evaluation with 30 digits: ``False`` when a residual is clearly not
    zero, ``True`` when all vanish, ``None`` when this cannot be told."""
    if not settings.numerical_checks:
        return None
    equations = [c for c in conjuncts(instance) if isinstance(c, Eq)]
    if not equations or any(c.free_symbols for c in equations):
        return None
    digits = settings.precision
    for c in equations:
        residual = _reliable_value(as_expr(c.lhs - c.rhs), digits)
        if residual is None:
            return None
        if (abs_(residual) > Rational(1, 10)**(digits*2//3)) is true:
            return False
    return True


def _numeric_instance(formula: Boolean, x: Symbol, e: Expr, facts: Optional[Facts]) -> Truth:
    """Whether a conjunction of rational equations and inequations in
    ``x`` holds at the number ``e``, a root of the numerator of the
    equations (exact by construction): the equations by their residuals
    with 30 digits, the inequations by a value which is clearly not zero,
    or else by the facts (if given); ``None`` when this cannot be told. The formula
    is not normalized at the number: bringing the polynomial at a quartic
    root in radicals together took seconds."""
    if not settings.numerical_checks:
        return None
    digits = settings.precision
    small = Rational(1, 10)**(digits*2//3)
    for c in conjuncts(formula):
        if not isinstance(c, (Eq, Ne)):
            return None
        difference = as_expr(c.lhs - c.rhs)._xreplace_evaluated({x: e})
        if not isinstance(difference, Expr):
            return None
        if isinstance(c, Ne) and difference == 0:
            return False
        value = _reliable_value(difference, digits)
        if isinstance(c, Eq):
            if value is None:
                return None
            if (abs_(value) > small) is true:
                return False
            continue
        if value is not None and (abs_(value) > Rational(1, 10)**(digits//2)) is true:
            continue
        verdict = _evaluate(normalize(ne(difference, 0)), facts) if facts is not None else None
        if verdict is not True:
            return verdict
    return True


def _restrict(result: Set, x: Symbol, condition: Boolean, facts: Facts, formula: Boolean = true,
              real: bool = False) -> Set:
    """Restrict a solution set to the values satisfying the condition (and
    check the finite candidates against the solved formula)."""
    if isinstance(result, FiniteSet):
        return _filter_finite(list(result.elements), x, condition, facts, formula, real)
    if isinstance(result, SetUnion):
        return union(*[_restrict(a, x, condition, facts, formula, real) for a in result.sets])
    if isinstance(result, Intersection):
        return _intersect(*[_restrict(a, x, condition, facts, formula, real) for a in result.sets])
    if isinstance(result, ConditionSet) and result.sym == x and x not in result.condition.free_symbols:
        # solutions under a condition on the parameters (those of an equation solved by cases, of a rational
        # equation beside the roots of its denominator): the condition stays, joined with those of the
        # solutions (ConditionSet(x, a >= 0, Intersection({sqrt(a)}, Interval.open(1, oo))) was returned
        # for x*Abs(x) = a under x > 1)
        return _joined(x, result.condition, _restrict(result.base_set, x, condition, facts, formula, real), facts)
    if condition is true:
        return result
    if isinstance(result, EmptySetClass):
        return result
    if condition.free_symbols <= {x} and (x in facts.real or real):
        polynomial = to_polynomial(condition, facts.real | {x})
        if polynomial is not None:
            return _by_interval_cases(x, _intersect(result, _radicals(_solution_set(polynomial, x))), facts)
    return condition_set(x, condition, result)


def _by_interval_cases(x: Symbol, result: Set, facts: Facts) -> Set:
    """A set with every intersection of intervals with symbolic ends as
    intervals under conditions on the parameters
    (:func:`~sympy_extras.solvers.transcendental.interval_cases`:
    ``Intersection(Interval.open(a, oo), Interval.open(1, oo))`` is
    ``Interval.open(a, oo)`` under ``a >= 1`` and ``Interval.open(1,
    oo)`` under ``a < 1``), the symbols which the facts make real taken
    for real numbers."""
    if not result.has(Intersection):
        return result
    from sympy_extras.solvers.transcendental import interval_cases
    forward, back = _signed_stand_ins(result.free_symbols, facts)
    cases = interval_cases(_as_set(result._xreplace_evaluated(forward)))
    return union(*[condition_set(x, to_boolean(where._xreplace_evaluated(back)), _as_set(members._xreplace_evaluated(back)))
                   for where, members in cases])


def _tidied(condition: Boolean, facts: Facts) -> Boolean:
    """A condition on the parameters tidied
    (:func:`~sympy_extras.solvers.transcendental._tidy`: ``a > 1`` for
    ``(a >= 0) & (a - 1 > 0)``, ``false`` for a contradiction), the
    symbols which the facts make real taken for real numbers."""
    from sympy_extras.solvers.transcendental import _parameter_statement, _tidy
    forward, back = _signed_stand_ins(condition.free_symbols, facts)
    try:
        tidied = _tidy(_parameter_statement(to_boolean(condition._xreplace_evaluated(forward))))
    except TypeError:
        return condition
    return to_boolean(tidied._xreplace_evaluated(back))


def _joined(x: Symbol, outer: Boolean, inner: Set, facts: Facts) -> Set:
    """``ConditionSet(x, outer, inner)`` for a condition on the
    parameters, joined with the conditions on the parameters of the
    parts of ``inner`` and tidied (:func:`_tidied`), without the
    intervals which are empty wherever the condition holds
    (``Interval.open(1, -a)`` under ``a > 0``)."""
    if isinstance(inner, SetUnion):
        return union(*[_joined(x, outer, _as_set(part), facts) for part in inner.sets])
    if isinstance(inner, ConditionSet) and inner.sym == x and x not in inner.condition.free_symbols:
        both = _tidied(and_(outer, inner.condition), facts)
        return _joined(x, both, inner.base_set, facts)
    if isinstance(inner, Interval) and inner.start.is_infinite is not True and inner.end.is_infinite is not True \
            and x not in outer.free_symbols:
        # (with the condition that the interval is not empty, where the two are a plain condition)
        from sympy_extras.solvers.transcendental import _where_not_empty
        forward, back = _signed_stand_ins(outer.free_symbols | inner.free_symbols, facts)
        try:
            outer = to_boolean(_where_not_empty(to_boolean(outer._xreplace_evaluated(forward)),
                                                _as_set(inner._xreplace_evaluated(forward)))._xreplace_evaluated(back))
        except TypeError:
            pass
        if outer is false:
            return EmptySet
    if isinstance(outer, Or) and x not in outer.free_symbols:
        # (a condition which is a union of intervals of the parameter, one by one)
        return union(*[condition_set(x, to_boolean(part), inner) for part in outer.args])
    return condition_set(x, outer, inner)


def _by_cases_of(formula: Boolean, x: Symbol) -> bool:
    """Whether the formula has a function of the unknown defined by
    cases (``Abs``, ``sign``, ``Max``, ``Min``, ``Heaviside``,
    ``Piecewise``), which the transcendental solver solves on the
    regions of the real line."""
    from sympy_extras.solvers.transcendental import _case_function
    return _case_function(formula, x) is not None


def _solution_set(formula: Boolean, x: Symbol) -> Set:
    """The real solutions of a polynomial formula in one unknown by the
    CAD (:func:`sympy_extras.polys.cad.qe.solution_set`)."""
    from sympy_extras.polys.cad.qe import solution_set
    return solution_set(formula, x)


def _radicals(result: Set) -> Set:
    """Write the algebraic numbers in radicals when that is reasonable
    (see :func:`sympy_extras.polys.roots.in_radicals`)."""
    from sympy_extras.polys.roots import in_radicals
    return in_radicals(result)


def _silent_on(facts: Facts, symbols: set[Symbol], unknown: Optional[Symbol] = None) -> bool:
    """Whether the facts say nothing of the symbols but that they are
    real numbers (the statements on the ``unknown`` apart: they are the
    condition which is asked at a candidate)."""
    if symbols & facts.integer:
        return False
    for c in facts.conjuncts:
        if not (c.free_symbols & symbols) or (unknown is not None and unknown in c.free_symbols):
            continue
        if isinstance(c, Contains) and isinstance(c.args[0], Symbol) and isinstance(c.args[1], RealsClass):
            continue
        return False
    return True


def _decided_condition(with_real: Boolean, condition: Boolean, facts: Facts,
                       unknown: Optional[Symbol] = None) -> Truth:
    """The truth of a condition on the parameters under the facts
    (``with_real`` is the condition written with real symbols for the
    parameters which the facts make real). A condition on one parameter
    of which the facts say nothing is decided by solving it
    (:func:`~sympy_extras.solvers.transcendental.truth_alone`): asking
    the facts for it took a tenth of a second each time, most of the
    time of an inequality solved by cases. The statements on the
    ``unknown`` are no statements on the parameters here."""
    if _silent_on(facts, condition.free_symbols, unknown):
        from sympy_extras.solvers.transcendental import truth_alone
        solved, truth = truth_alone(with_real)
        if solved:
            return truth
    return _evaluate(normalize(_bounds_at_infinity_as_memberships(condition)), facts)


def _bounds_at_infinity_as_memberships(condition: Boolean) -> Boolean:
    """The condition with its bounds at infinity, ``-oo < e`` and ``e <
    oo`` for a finite ``e``, written as the statement they make,
    ``Contains(e, Reals)``. (The bug: the condition that ``1/a`` is real,
    which the membership in ``Reals`` evaluates to ``(-oo < 1/a) & (1/a
    < oo)``, was decided ``False`` under ``a > 0`` by the facts, whose
    normal form cleared the denominator ``a`` into ``a*(1 - oo*a) < 0``,
    and ``solve(a*log(x) > 1, x, [a > 0])`` was ``EmptySet``.)"""
    from sympy_extras.core.ask import may_be_infinite
    rule: dict[Basic, Basic] = {}
    for atom in condition.atoms(Lt, Le, Gt, Ge):
        if not isinstance(atom, (Lt, Le, Gt, Ge)):
            continue
        lower, upper = (atom.lhs, atom.rhs) if isinstance(atom, (Lt, Le)) else (atom.rhs, atom.lhs)
        bounded: Optional[Expr] = None
        if isinstance(lower, NegativeInfinity):
            bounded = upper
        elif isinstance(upper, Infinity):
            bounded = lower
        if bounded is None or not bounded.free_symbols or bounded.has(Infinity, NegativeInfinity, ComplexInfinity) \
                or may_be_infinite(bounded):
            continue
        rule[atom] = Contains(bounded, Reals)
    return to_boolean(condition.xreplace(rule)) if rule else condition


def _without_unreal_values(formula: Boolean, x: Symbol) -> Boolean:
    """A formula in a real unknown without its equations and inequations
    between the unknown and a number which is not real: ``Eq(x, I)`` is
    false and ``Ne(x - 4 - I, 0)`` true (``solve((x > 1) & Ne(x, I), x,
    domain=Reals)`` was ``ConditionSet(x, Ne(x, I), Interval.open(1,
    oo))``)."""
    rule: dict[Basic, Basic] = {}
    for atom in formula.atoms(Eq, Ne):
        if not isinstance(atom, (Eq, Ne)):
            continue
        difference = as_expr(atom.lhs - atom.rhs)
        for value in (as_expr(difference - x), as_expr(difference + x)):
            # (x - c or c - x)
            if not value.free_symbols and value.is_real is False and value.is_finite is True:
                rule[atom] = true if isinstance(atom, Ne) else false
    return to_boolean(formula._xreplace_evaluated(rule)) if rule else formula


def _needs_decomposition(formula: Boolean, on_x: Boolean, x: Symbol) -> bool:
    """Whether a formula in a real unknown is left to the cylindrical
    decomposition together with the statements ``on_x`` on the unknown:
    a formula with inequalities or inequations which is no single
    relation, an inequation, or, beside such a statement, an inequality
    of degree at least 3 which is not ``k*x**n + c op 0`` or
    beside an inequation with a parameter (the other inequalities are
    solved in radicals: :mod:`sympy_extras.solvers.transcendental`), and an equation of
    which a factor is not solved by square roots and one other root
    (:func:`_by_simple_roots`)."""
    from sympy_extras.solvers.transcendental import _coefficients
    if isinstance(formula, (Gt, Ge, Lt, Le)):
        if on_x is true:
            return False
        if any(isinstance(c, Ne) and c.free_symbols - {x} for c in conjuncts(on_x)):
            return True
        coefficients = _coefficients(as_expr(formula.lhs - formula.rhs), x)
        return coefficients is not None and max(coefficients, default=0) >= 3 and len(set(coefficients) - {0}) > 1
    if isinstance(formula, Eq):
        return not _by_simple_roots(as_expr(formula.lhs - formula.rhs), x)
    return isinstance(formula, (And, Or, Ne)) and any(isinstance(atom, (Gt, Ge, Lt, Le, Ne))
                                                      for atom in formula.atoms(Relational))


def _by_simple_roots(f: Expr, x: Symbol) -> bool:
    """Whether the roots of a polynomial in ``x`` with parameters are
    written with square roots and one other principal root: each factor
    over the rational numbers is of degree at most 2 in a power of
    ``x`` (``x**4 - x**2 - a``). The real roots of the other factors in
    Cardano's and Ferrari's formulas come under the condition that a sum
    of roots of complex numbers is real, which is not decided at the
    values of the parameters where the three roots of a cubic are real:
    ``solve(x**3 - x - a, x, domain=Reals)`` at ``a = 1/10``. ``True``
    for an expression which is no polynomial in ``x`` and its
    parameters, or which is not factored."""
    from math import gcd
    from sympy_extras.polys.polytools import factor_list
    from sympy_extras.solvers.transcendental import _coefficients
    coefficients = _coefficients(f, x)
    if not coefficients or max(coefficients) < 3 \
            or not f.is_polynomial(*_sorted_symbols(f.free_symbols)):
        return True
    factored = attempt(lambda: factor_list(f), settings.timeout, native=True)
    if factored is None:
        return True
    for base, _ in factored[1]:
        of_factor = _coefficients(as_expr(base), x)
        if of_factor and max(of_factor) // max(gcd(*of_factor), 1) > 2:
            return False
    return True


def _by_decomposition(formula: Boolean, on_x: Boolean, x: Symbol, facts: Facts) -> Optional[Set]:
    """The real solutions of a formula of polynomial relations with
    rational coefficients in a real unknown and real parameters, at
    which the statements ``on_x`` hold, by the cases of the cylindrical
    decomposition with the parameters first
    (:func:`~sympy_extras.polys.cad.cylindrical.cylindrical_cases`, as
    ``cases=True`` writes them), without those which the facts on the
    parameters refute; ``None`` for another formula, or where the
    decomposition takes more than a part of the time limit.
    ``solve((x**2 - a > 0) & (x < 1), x, domain=Reals)`` was
    ``ConditionSet(x, a - x**2 < 0, Interval.open(-oo, 1))``."""
    together = to_polynomial(and_(formula, on_x), facts.real | {x})
    if together is None or isinstance(together, (BooleanTrue, BooleanFalse)):
        return None
    parameters = _sorted_symbols(together.free_symbols - {x})
    if not parameters or x not in together.free_symbols:
        return None
    from sympy_extras.polys.cad.cylindrical import cylindrical_cases
    from sympy_extras.solvers.transcendental import DECOMPOSITION_SHARE, alternatives
    limit = None if settings.timeout is None else settings.timeout/DECOMPOSITION_SHARE
    cases = attempt(lambda: cylindrical_cases(together, parameters, [x]), limit, native=True)
    if cases is None:
        cases = _with_statements_at_the_roots(formula, on_x, x, facts, limit)
    if cases is None:
        cases = _by_root_classification(formula, on_x, x, facts, limit)
    if cases is None:
        return None
    silent = _silent_on(facts, set(parameters), x)
    pieces: list[Set] = []
    for condition, members in cases:
        if members.contains(x) is false:
            # (no element has the flags of the unknown: {-9/16, 9/8} for an integer, TypeError)
            continue
        for part in alternatives(condition):
            truth = None if silent or not part.free_symbols else _evaluate_safely(part, facts)
            if truth is not False:
                pieces.append(members if truth is True else condition_set(x, part, members))
    return union(*pieces) if pieces else EmptySet


def _with_statements_at_the_roots(formula: Boolean, on_x: Boolean, x: Symbol, facts: Facts,
                                  limit: Optional[float]) -> Optional[list[tuple[Boolean, Set]]]:
    """The cases of an equation without the statements on the unknown,
    whose decomposition is much smaller (0.3 s instead of minutes for
    ``x**3 + (a + 1)*x**2 + (b**2 + 1)*x - 3 = 0`` under ``x <= b``: the
    resultant with ``x - b`` is one more curve among the parameters), each
    root under the condition that it satisfies the statements: an
    inequality of an indexed root, which is decided at each value of the
    parameters. (Cardano's formulas came under conditions on real and
    imaginary parts which were not decided at ``a = 1``, ``b = -1/4``.)
    ``None`` when there are no statements, when the solutions are not
    finitely many for some values of the parameters, or where this takes
    more than ``limit``."""
    from sympy_extras.polys.cad.cylindrical import cylindrical_cases
    alone, statements = to_polynomial(formula, facts.real | {x}), to_polynomial(on_x, facts.real | {x})
    if alone is None or statements is None or isinstance(statements, (BooleanTrue, BooleanFalse)) \
            or x not in alone.free_symbols:
        return None
    parameters = _sorted_symbols(alone.free_symbols - {x})
    if not parameters:
        return None
    found = attempt(lambda: cylindrical_cases(alone, parameters, [x]), limit, native=True)
    if found is None:
        return None
    cases: list[tuple[Boolean, Set]] = []
    for condition, members in found:
        if not isinstance(members, FiniteSet):
            return None
        for e in members.elements:
            at_root = to_boolean(statements._xreplace_evaluated({x: e}))
            cases.extend((both, finite_set(e)) for both in (and_(part, at_root) for part in _alternatives(condition))
                         if both is not false)
    return cases


def _by_root_classification(formula: Boolean, on_x: Boolean, x: Symbol, facts: Facts,
                            limit: Optional[float]) -> Optional[list[tuple[Boolean, Set]]]:
    """The cases of a polynomial equation in ``x`` with parameters and no
    statements on the unknown by the number of its distinct real roots
    (:func:`~sympy_extras.solvers.rootclassification.real_root_classification`,
    conditions which are signs of polynomials in the parameters), the
    roots as indexed real roots, where the cylindrical decomposition takes
    too long. (The real roots of Ferrari's formula came under the
    conditions ``Eq(im(r), 0)``, true for some of them only, on huge
    nested radicals which SymPy took minutes to evaluate, or crashed on,
    once numbers were substituted for the parameters: ``b + x**4 +
    x**3*(3*b - 2) + x**2*(a - 2) + 4*x - 4`` at ``a = 0, b = -5``.)
    ``None`` for another formula, or where this takes more than
    ``limit``."""
    from sympy_extras.polys.cad.indexedroot import indexed_root
    from sympy_extras.solvers.rootclassification import real_root_classification
    if not isinstance(formula, Eq) or on_x is not true:
        return None
    alone = to_polynomial(formula, facts.real | {x})
    if not isinstance(alone, Eq):
        return None
    f = as_expr(alone.lhs - alone.rhs)
    if x not in f.free_symbols or not f.free_symbols - {x}:
        return None
    found = attempt(lambda: real_root_classification(f, x), limit, native=True)
    if found is None:
        return None
    cases: list[tuple[Boolean, Set]] = []
    for condition, count in found:
        if count is None:
            cases.append((condition, Reals))
        elif count > 0:
            cases.append((condition, finite_set(*[indexed_root(f, x, k) for k in range(count)])))
    return cases


#: the most roots of a formula which are eliminated as new variables (:func:`_roots_eliminated`)
_MAX_ROOT_VARIABLES = 4


class _RootVariables:
    """The variables which stand for the real roots of a formula, each
    with the statement which defines it: ``Eq(u**q, base) & (u >= 0)`` for
    the principal root ``base**(1/q)`` (real where ``base >= 0`` only),
    and the variables met in its base."""

    def __init__(self) -> None:
        self.variables: list[Symbol] = []
        self.definitions: dict[Symbol, Boolean] = {}
        self.depends: dict[Symbol, set[Symbol]] = {}
        self.of_root: dict[tuple[Expr, int], Symbol] = {}

    def closure(self, symbols: set[Symbol]) -> list[Symbol]:
        """The variables among ``symbols`` with those their bases use, in
        the order of their creation."""
        found = {s for s in symbols if s in self.definitions}
        pending = list(found)
        while pending:
            for d in self.depends[pending.pop()]:
                if d not in found:
                    found.add(d)
                    pending.append(d)
        return [u for u in self.variables if u in found]


def _innermost_root(e: Basic, unknowns: set[Symbol]) -> Optional[Pow]:
    """A power of ``e`` with an exponent which is a fraction (not an
    integer) and with no such power in its base, whose base is a
    polynomial in the ``unknowns`` or a positive rational number
    (``sqrt(2)`` in ``sqrt(2)*sqrt(-x)``)."""
    from sympy_extras.core.basic import preorder_traversal

    def is_root(n: Basic) -> bool:
        return isinstance(n, Pow) and isinstance(n.exp, Rational) and not isinstance(n.exp, Integer) \
            and isinstance(n.base, Expr) and (bool(n.base.free_symbols & unknowns)
                                              or isinstance(n.base, Rational) and n.base.is_positive is True)

    for node in preorder_traversal(e):
        if isinstance(node, Pow) and is_root(node) and isinstance(node.base, Expr) \
                and not any(is_root(n) for n in node.base.atoms(Pow)):
            return node
    return None


def _cleared_relation(relation: Relational, real: set[Symbol]) -> Optional[Boolean]:
    """A relation between rational functions written with polynomials
    with rational coefficients in the variables ``real``: ``N*D op 0``
    with ``Ne(D, 0)`` for ``N/D op 0`` (false at a pole), ``None`` when
    the relation is not of this kind."""
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    from .facts import _is_polynomial
    numerator, denominator = fraction(together(as_expr(relation.lhs - relation.rhs)))
    if not _is_polynomial(numerator, real) or not _is_polynomial(denominator, real):
        return None
    from sympy_extras.core.function import expand
    from sympy_extras.core.relational import ge, gt, le, lt
    made = {'==': eq, '!=': ne, '<': lt, '<=': le, '>': gt, '>=': ge}[relation.rel_op]
    zero = Integer(0)
    if not denominator.free_symbols:
        if denominator == zero:
            return None
        return to_boolean(made(expand(numerator*denominator), zero))
    pole = ne(denominator, zero)
    if relation.rel_op in ('==', '!='):
        return and_(to_boolean(made(numerator, zero)), pole)
    return and_(to_boolean(made(expand(numerator*denominator), zero)), pole)


def _roots_eliminated(formula: Boolean, unknowns: Sequence[Symbol]) -> Optional[tuple[Boolean, list[Symbol]]]:
    """A formula with real roots of polynomials in the real ``unknowns``
    (``sqrt(2*x - 2) - sqrt(3*x + 4) - 2 <= 0``, roots of roots, roots in
    denominators) written as a polynomial formula with rational
    coefficients in the unknowns and new variables, one for each root
    (``u = (2*x - 2)**(1/2)`` stated as ``Eq(u**2, 2*x - 2) & (u >= 0)``),
    which holds for some values of the new variables exactly where the
    formula does: each relation in the negation normal form with the
    statements of the roots it uses, so that it is false where they are
    not real numbers (a relation at a point where it is undefined is
    false, its negation too: the domain rule ``'branch'``, which the
    pieces of the rule ``'formula'`` read the same way). The new
    variables are to be eliminated by an existential quantifier: each is
    determined by the unknowns, so that a conjunction of relations
    which state the same root is that root stated once. ``None`` when
    the formula has another function, a parameter, no root, or more
    than :data:`_MAX_ROOT_VARIABLES` roots."""
    from sympy_extras.core.power import pow as power
    known = set(unknowns)
    if not formula.free_symbols or not formula.free_symbols <= known:
        return None
    roots = _RootVariables()
    replaced = formula
    while True:
        node = _innermost_root(replaced, known)
        if node is None:
            break
        if len(roots.variables) >= _MAX_ROOT_VARIABLES or not isinstance(node.exp, Rational):
            return None
        q, p = int(node.exp.q), int(node.exp.p)
        base = as_expr(node.base)
        u = roots.of_root.get((base, q))
        if u is None:
            u = Dummy('u%d' % len(roots.variables), real=True)
            roots.of_root[(base, q)] = u
            roots.variables.append(u)
            roots.definitions[u] = and_(eq(add(power(u, Integer(q)), -base), 0), u >= 0)
            roots.depends[u] = {s for s in base.free_symbols if isinstance(s, Symbol) and s in roots.definitions}
        replaced = to_boolean(replaced._xreplace_evaluated({node: power(u, Integer(p))}))
    if not roots.variables:
        return None
    real = known | set(roots.variables)

    def convert(b: Boolean, positive: bool) -> Optional[Boolean]:
        if isinstance(b, (BooleanTrue, BooleanFalse)):
            return b if positive else to_boolean(Not(b))
        if isinstance(b, Not):
            inner = b.args[0]
            return convert(inner, not positive) if isinstance(inner, Boolean) else None
        if isinstance(b, (And, Or)):
            parts: list[Boolean] = []
            for arg in b.args:
                if not isinstance(arg, Boolean):
                    return None
                part = convert(arg, positive)
                if part is None:
                    return None
                parts.append(part)
            return and_(*parts) if isinstance(b, And) == positive else or_(*parts)
        if not isinstance(b, Relational):
            return None
        relation = b if positive else b.negated
        cleared = _cleared_relation(relation, real)
        if cleared is None:
            return None
        used = roots.closure({s for s in relation.free_symbols if isinstance(s, Symbol)})
        return and_(*[roots.definitions[u] for u in used], cleared)

    polynomial = convert(replaced, True)
    if polynomial is None:
        return None
    return polynomial, list(roots.variables)


def _by_eliminated_roots(formula: Boolean, on_x: Boolean, x: Symbol) -> Optional[Set]:
    """The real solutions of a formula with real roots of polynomials in
    ``x`` and no parameter (:func:`_roots_eliminated`), from a
    decomposition of the unknown and the roots, which are then projected
    away (:func:`~sympy_extras.polys.cad.qe.solution_set`): the radicals
    isolated and squared under the conditions of their signs, as by hand.
    ``sqrt(2*x - 2) - sqrt(3*x + 4) - 2 <= 0`` was left as a
    ``ConditionSet``; it is ``Interval(1, oo)``. ``None`` for another
    formula, or where this takes more than a part of the time limit."""
    from sympy_extras.polys.cad.qe import solution_set
    from sympy_extras.solvers.transcendental import DECOMPOSITION_SHARE
    if on_x.free_symbols - {x}:
        return None
    eliminated = _roots_eliminated(and_(formula, on_x), [x])
    if eliminated is None:
        return None
    polynomial, variables = eliminated
    limit = None if settings.timeout is None else settings.timeout/DECOMPOSITION_SHARE
    found = attempt(lambda: solution_set(polynomial, x, [('exists', variables)]), limit, native=True)
    return None if found is None else _radicals(found)


def _multivariate_eliminated_roots(statements: Sequence[Boolean], conditions: Sequence[Boolean],
                                   symbols: Sequence[Symbol], facts: Facts) -> Optional[Set]:
    """The real solutions of a system with real roots of polynomials in
    several real unknowns and no parameter (:func:`_roots_eliminated`),
    described cylindrically after the roots are projected away
    (:func:`~sympy_extras.polys.cad.cylindrical.cylindrical_set` with an
    existential quantifier over them). ``sqrt(x*y - 1) - 3*x - 1 < 0``
    raised ``NotImplementedError``. ``None`` for another system, or where
    the decomposition takes more than the time limit. The unknowns which
    are integers, positive, ... by their flags or by a statement are so in
    the solutions (:class:`_Numbers`)."""
    from sympy_extras.polys.cad.cylindrical import cylindrical_set
    formula = and_(*statements, *conditions)
    if not any(isinstance(p, Pow) and isinstance(p.exp, Rational) and not isinstance(p.exp, Integer)
               and p.free_symbols & set(symbols) for p in formula.atoms(Pow)):
        return None
    numbers = _Numbers(symbols, conjuncts(formula), facts)
    if not numbers.known:
        return None
    system, names = numbers.relations, numbers.names
    eliminated = _roots_eliminated(system, names)
    if eliminated is None:
        return None
    polynomial, variables = eliminated
    found = attempt(lambda: cylindrical_set(polynomial, names, quantifiers=[('exists', variables)]),
                    settings.timeout, native=True)
    return None if found is None else numbers.met_with(found)


def _alternatives(condition: Boolean) -> list[Boolean]:
    from sympy_extras.solvers.transcendental import alternatives
    return alternatives(condition)


def _univariate(formula: Boolean, x: Symbol, facts: Facts, domain: Optional[Set]) -> Set:
    """The solutions of ``formula`` in ``x``: over the reals, the relations
    which the methods below do not solve (floor, ceiling, frac, Mod, Max and
    Min, functions constant by pieces, powers of the unknown in its
    exponent, sums of logarithms: solvers round, task IN) are tried first by
    :func:`~sympy_extras.solvers.inequalities.solve_unsolved_univariate`,
    and again when the methods leave the formula unsolved."""
    from sympy_extras.solvers.inequalities import is_solved, solve_unsolved_univariate, unsolved_by_solve
    dom = _domain_set(facts, [x], domain)
    whole: Optional[Boolean] = None
    if isinstance(dom, RealsClass):
        on_x = and_(*[c for c in facts.conjuncts if x in c.free_symbols
                      and not (isinstance(c, Contains) and c.args[0] == x and c.args[1] == dom)])
        whole = and_(formula, on_x)
        if unsolved_by_solve(whole, x):
            found = solve_unsolved_univariate(whole, x)
            if found is not None:
                return found
    result = _univariate_by_methods(formula, x, facts, domain)
    if whole is not None and whole.free_symbols == {x} and not is_solved(result):
        found = solve_unsolved_univariate(whole, x)
        if found is not None and is_solved(found):
            return found
    return result


def _univariate_by_methods(formula: Boolean, x: Symbol, facts: Facts, domain: Optional[Set]) -> Set:
    dom = _domain_set(facts, [x], domain)
    if isinstance(dom, RealsClass):
        formula = _without_unreal_values(formula, x)
    # the membership in the domain is handled by the solvers themselves
    on_x = and_(*[c for c in facts.conjuncts if x in c.free_symbols
                  and not (isinstance(c, Contains) and c.args[0] == x and c.args[1] == dom)])
    others = and_(*[c for c in facts.conjuncts if x not in c.free_symbols])
    # (the unknown is real by the facts given: those about the parameters alone, kept below, do not say it
    # any more, and a statement x >= 0 beside a real parameter was not read as a region of the real line)
    real_unknown = x in facts.real
    if others is not true:
        # the facts about the parameters are used when deciding the solutions
        facts = Facts([others]) if others.free_symbols else facts
    parameters = formula.free_symbols - {x}
    polynomial_on_x = to_polynomial(on_x, facts.real | {x} if real_unknown else facts.real) \
        if on_x.free_symbols <= {x} else None
    polynomial_formula = to_polynomial(formula, facts.real) if not parameters and x in facts.real else None
    if polynomial_on_x is not None and polynomial_formula is not None:
        real = _radicals(_solution_set(and_(polynomial_formula, polynomial_on_x), x))
        if isinstance(dom, RealsClass):
            return real
        return _intersect(real, dom)
    # the statements on the unknown with a parameter in their bound beside an inequality (x < r): the
    # inequality is solved without them, and its solutions are met with their regions by cases on the
    # parameters (the whole was left unsolved: ConditionSet(x, (r > x) & (x**2 < 4), Reals))
    bounds: list[Boolean] = [c for c in conjuncts(on_x) if c.free_symbols - {x}]
    plain_on_x = on_x
    plain_polynomial = polynomial_on_x
    if bounds and any(isinstance(a, (Gt, Lt, Ge, Le)) for a in formula.atoms(Relational)) \
            and all(isinstance(c, (Gt, Ge, Lt, Le)) and (c.free_symbols - {x}) <= facts.real for c in bounds):
        plain_on_x = and_(*[c for c in conjuncts(on_x) if c not in bounds])
        plain_polynomial = to_polynomial(plain_on_x, facts.real | {x} if real_unknown else facts.real) \
            if plain_on_x.free_symbols <= {x} else None
        for c in bounds:
            parameters = parameters | (c.free_symbols - {x})
    else:
        bounds = []
    if isinstance(dom, RealsClass) and _needs_decomposition(formula, on_x, x):
        decomposed = _by_decomposition(formula, on_x, x, facts)
        if decomposed is not None:
            return decomposed
    if isinstance(dom, RealsClass) and plain_polynomial is not None:
        # transcendental formulas reduced to polynomial ones through
        # their kernels (exp, log, sin and cos, roots); the parameters
        # carry their assumptions into the polynomial solving and the
        # inversion of the kernels
        facts_ = facts
        from sympy_extras.solvers.transcendental import restricted_to, solve_transcendental
        # (the parameters which the facts make real are real symbols while the kernels are inverted: the
        # condition for a value of a kernel to be real is written with them, a >= 0 for sqrt(a))
        real_symbols: dict[Basic, Basic] = {}
        plain_symbols: dict[Basic, Basic] = {}
        for parameter in _sorted_symbols(parameters):
            if parameter in facts.real and parameter.is_real is not True:
                real_symbol = Dummy(parameter.name, real=True)
                real_symbols[parameter] = real_symbol
                plain_symbols[real_symbol] = parameter
        with_real = to_boolean(formula._xreplace_evaluated(real_symbols))
        # (the facts without the statements on the unknown, for the formulas solved on the way)
        # (the parameters which the statements made real stay real)
        inner_facts = Facts([c for c in facts.conjuncts if x not in c.free_symbols]
                            + [Contains(p, Reals) for p in _sorted_symbols(parameters) if p in facts.real]) \
            if bounds else facts

        def solver(f: Boolean, v: Symbol) -> Optional[Set]:
            # (a real number which stands for a function of the parameters, log(a), is real beside them)
            stated = inner_facts.with_reals([s for s in _sorted_symbols(f.free_symbols - {v} - set(plain_symbols))
                                             if s.is_real is True])
            return _as_set(_univariate(to_boolean(f._xreplace_evaluated(plain_symbols)), v, stated, Reals)
                           ._xreplace_evaluated(real_symbols))

        def decide(c: Boolean) -> Truth:
            return _decided_condition(c, to_boolean(c._xreplace_evaluated(plain_symbols)), facts_, x)

        transcendental = attempt(lambda: solve_transcendental(with_real, x, solver, decide, domain_rule=None),
                                 settings.timeout, native=True)
        if transcendental is not None and bounds:
            regions = [to_boolean(c._xreplace_evaluated(real_symbols)) for c in bounds]
            unrestricted = transcendental
            transcendental = attempt(lambda: restricted_to(unrestricted, regions, x, solver, decide), settings.timeout,
                                     native=True)
        if (transcendental is None or transcendental.has(ConditionSet)) and not parameters and not bounds:
            # (roots of several bases: the roots isolated and squared under their signs)
            eliminated = _by_eliminated_roots(formula, on_x, x)
            if eliminated is not None:
                return eliminated
        if transcendental is not None:
            transcendental = _as_set(transcendental._xreplace_evaluated(plain_symbols))
            if transcendental.has(ConditionSet) and not parameters and not bounds \
                    and all(isinstance(c, (Gt, Ge, Lt, Le)) and c.free_symbols == {x} for c in conjuncts(on_x)):
                # no closed form: the real roots are isolated on the region of the statements on the
                # unknown (tan(x) > x under 0 < x < 10 was a ConditionSet)
                described = _statements_region(conjuncts(on_x), x)
                if described is not None:
                    region_of_x = described
                    isolated = attempt(lambda: _isolated(formula, x, Facts([], Reals, [x]), region_of_x),
                                       settings.timeout, native=True)
                    if isolated is not None:
                        return isolated
            # (the statements on the unknown at the solutions with parameters as conditions on them:
            # x*Abs(x) = a under x > 1 and a > 0 was Intersection({sqrt(a)}, Interval.open(1, oo)))
            return _restrict(transcendental, x, plain_on_x, facts, formula, real=True)
    if bounds:
        parameters = formula.free_symbols - {x}
    # the parameters carry their assumptions while the equations are
    # solved; with parameters they are solved over the complex numbers and
    # the membership in the domain is decided afterwards
    refiner = _Refiner(facts)
    forward: dict[Basic, Basic] = {}
    back_symbols: dict[Basic, Basic] = {}
    for parameter in _sorted_symbols(parameters):
        if _silent_on(facts, {parameter}) and not set(parameter.given_assumptions) - {'real', 'commutative'}:
            # (nothing to ask: the sign of a parameter the facts do not speak of is not decided)
            dummy = refiner.real_dummy_for(parameter) if parameter in facts.real else None
        else:
            dummy = refiner.dummy_for(parameter)
        if dummy is not None:
            forward[parameter] = dummy
            back_symbols[dummy] = parameter
    abstracted = to_boolean(formula._xreplace_evaluated(forward))
    condition = on_x
    solving_domain = dom
    if parameters and not isinstance(dom, ComplexesClass):
        ordered_condition = any(isinstance(c, (Gt, Lt, Ge, Le)) for c in conjuncts(condition))
        ordered_formula = any(isinstance(a, (Gt, Lt, Ge, Le)) for a in formula.atoms(Relational))
        if isinstance(dom, RealsClass) and (ordered_formula or _by_cases_of(abstracted, x)):
            # an inequality only makes sense between real numbers; an equation with Abs, sign, Max, Min of
            # the unknown is solved by cases over the reals (x*Abs(x) = a under x > 1 was a ConditionSet of
            # the equation)
            solving_domain = Reals
        else:
            solving_domain = Complexes
            if isinstance(dom, RealsClass) and not ordered_condition:
                # (the membership itself, not its truth by the flags of the unknown: Contains(x, Reals)
                # is true of a real symbol x, and the candidates -sqrt(a), sqrt(a) of x**2 = a were not
                # asked whether they are real. For an unknown with other flags, an integer k, and no
                # domain given, the rule of the flags stands: a candidate is dropped when it contradicts
                # them, and kept when this is not decided, as SymPy's solve does)
                other_flags = set(x.given_assumptions) - {'real', 'commutative'}
                condition = and_(Contains(x, dom) if domain is not None or not other_flags else _membership(x, dom),
                                 condition)
            elif not isinstance(dom, RealsClass):
                condition = and_(_membership(x, dom), condition)
    if not parameters and dom.is_subset(Reals) is True:
        # a periodic inequality: SymPy answers over one period only
        periodic = attempt(lambda: _periodic(formula, x, facts, dom), settings.timeout, native=True)
        if periodic is not None:
            # the conditions on the unknown which are not a region of the
            # real line (an integrality) are applied as for any answer
            return _restrict(periodic, x, condition, facts, formula, real=True)
    result = _solveset(abstracted, x, solving_domain)
    result = _as_set(result._xreplace_evaluated(back_symbols))
    restricted = _restrict(result, x, condition, facts, formula, real=dom.is_subset(Reals) is True)
    if not parameters and restricted.has(ConditionSet) and dom.is_subset(Reals) is True and on_x.free_symbols <= {x}:
        # (not beside a statement on the unknown with a parameter in it, which the isolation does not read:
        # solve(x**2 - 1, x, x > r) was {-1, 1} for every r)
        # no closed form: the real roots are isolated instead
        isolated = attempt(lambda: _isolated(formula, x, facts, dom), settings.timeout, native=True)
        if isolated is not None:
            return isolated
    return restricted


def _period(formula: Boolean, x: Symbol) -> Optional[Expr]:
    """The common period of the relations of a formula in one unknown, or
    ``None`` when one of them is not periodic."""
    from sympy_extras.calculus.util import periodicity
    period: Optional[Expr] = None
    for atom in formula.atoms(Relational):
        if not isinstance(atom, Relational):
            continue
        difference = as_expr(atom.lhs - atom.rhs)
        if x not in difference.free_symbols:
            continue
        value = attempt(lambda: periodicity(difference, x), settings.timeout, native=True)
        if value is None or value.is_positive is not True or value.is_finite is not True:
            return None
        if value.free_symbols:
            return None
        period = value if period is None else _common_period(period, value)
        if period is None:
            return None
    return period


def _common_period(first: Expr, second: Expr) -> Optional[Expr]:
    """The least common multiple of two periods (``None`` when their
    ratio is not rational, so that no common period exists)."""
    from sympy_extras.simplify.simplify import simplify
    ratio = simplify(first/second)
    if not isinstance(ratio, Rational):
        return None
    return first*ratio.q


def _region(x: Symbol, facts: Facts, dom: Set) -> Set:
    """The region the solutions are looked for in; when the assumptions do
    not describe a region of the real line (an integrality among them)
    the relations alone describe one, and the rest is applied afterwards."""
    described = domain_of(x, facts.with_reals([x]))
    if described is None:
        relations: list[Boolean] = [c for c in facts.conjuncts
                                    if isinstance(c, Relational) and c.free_symbols <= {x}]
        described = domain_of(x, Facts(relations, Reals, [x]).with_reals([x]))
    return dom if described is None else _intersect(described, dom)


def _periodic(formula: Boolean, x: Symbol, facts: Facts, dom: Set) -> Optional[Set]:
    """A periodic inequality solved over one period and tiled over the
    region (``None`` when it is not periodic).

    SymPy's ``solveset`` answers a periodic inequality over a single
    period only -- ``solveset(sin(x) > 0, x, S.Reals)`` is
    ``Interval.open(0, pi)``, which leaves out every other period -- so
    the solutions over one period are tiled here instead: explicitly when
    the region meets a few periods, and through the residue ``Mod(x, T)``
    when it meets infinitely many.  Equations are left alone: for them
    ``solveset`` returns the periodic family as an ``ImageSet``.
    """
    if formula.free_symbols != {x} or not formula.atoms(Gt, Lt, Ge, Le):
        return None
    if formula.atoms(Eq, Ne):
        return None
    period = _period(formula, x)
    if period is None:
        return None
    window = interval(Integer(0), period, False, True)
    base = _base_over_period(formula, x, period)
    if base is None:
        return None
    region = _region(x, facts, dom)
    if isinstance(base, EmptySetClass) or isinstance(region, EmptySetClass):
        return EmptySet
    if base == window:
        return region
    tiles = _tiles(_pieces(region), period)
    if tiles is None:
        return condition_set(x, _membership(Mod(x, period), base), region)
    copies = [_translated(base, k*period) for k in tiles]
    return _intersect(union(*copies), region)


def _translated(s: Set, offset: Expr) -> Set:
    """The set moved by ``offset`` (SymPy's ``imageset(Lambda(t, t +
    offset), s)``)."""
    if offset == 0:
        return s
    if isinstance(s, Interval):
        return interval(s.start + offset, s.end + offset, s.left_open, s.right_open)
    if isinstance(s, FiniteSet):
        return finite_set(*[e + offset for e in s.elements])
    if isinstance(s, SetUnion):
        return union(*[_translated(a, offset) for a in s.sets])
    if isinstance(s, EmptySetClass):
        return s
    shift = Dummy('shift')
    return image_set(Tuple(shift), shift + offset, s)


#: the largest number of periods tiled explicitly (beyond it the solutions
#: are described by their residue)
_TILES = 64


def _tiles(pieces: Optional[Sequence[Interval]], period: Expr) -> Optional[range]:
    """The periods meeting the region, or ``None`` when there are too
    many of them (or infinitely many)."""
    if not pieces:
        return None
    low = min((piece.start for piece in pieces), key=_ordering)
    high = max((piece.end for piece in pieces), key=_ordering)
    if low.is_finite is not True or high.is_finite is not True:
        return None
    first, last = floor(low/period), floor(high/period)
    if not (isinstance(first, Integer) and isinstance(last, Integer)):
        return None
    if int(last) - int(first) + 1 > _TILES:
        return None
    return range(int(first), int(last) + 1)


def _ordering(point: Expr) -> float:
    """A key ordering the endpoints of the pieces of a region."""
    value = N(point, 20)
    if value.is_real and value.is_finite:
        return float(value)
    return float('-inf') if isinstance(point, NegativeInfinity) else float('inf')


def _base_over_period(formula: Boolean, x: Symbol, period: Expr) -> Optional[Set]:
    """The solutions over one period ``[0, T)``, isolated from the sign of
    the relation between its roots when that works (the answer does not
    then depend on SymPy's solving of the inequality), and left to
    ``solveset`` over the bounded window otherwise."""
    window = interval(Integer(0), period, False, True)
    if isinstance(formula, (And, Or)):
        solved = _solveset(formula, x, window)
        if not solved.has(ConditionSet):
            return solved
        # (relation by relation over the common period)
        parts: list[Set] = []
        for argument in formula.args:
            part = _base_over_period(to_boolean(argument), x, period)
            if part is None:
                return None
            parts.append(part)
        return _evaluated_set(intersection(*parts) if isinstance(formula, And) else union(*parts))
    if formula.has(Tan, Cot, Sec, Csc) or _has_denominator(formula, x):
        # (the poles: the isolation of the zeros wants a function without them, and tan(x) > 2 was left unsolved)
        arc = _tangent_arc(formula, x, period)
        return arc if arc is not None else _between_poles(formula, x, period)
    facts = Facts([], Reals, [x])
    isolated = attempt(lambda: _isolated(formula, x, facts, interval(Integer(0), period)), settings.timeout,
                       native=True)
    if isolated is not None:
        return _intersect(isolated, window)
    solved = _solveset(formula, x, window)
    if solved.has(ConditionSet):
        return None
    return solved


def _has_denominator(formula: Boolean, x: Symbol) -> bool:
    """Whether a relation has a quotient with the unknown below."""
    from sympy_extras.polys.rationaltools import together
    return isinstance(formula, Relational) \
        and together(as_expr(formula.lhs - formula.rhs)).as_numer_denom()[1].has(x)


def _tangent_arc(formula: Boolean, x: Symbol, period: Expr) -> Optional[Set]:
    """The solutions in ``[0, T)`` of an inequality between a tangent or a
    cotangent of ``m*x + b`` and a number ``c``, ``T = pi/Abs(m)``: the
    arc from ``atan(c)`` to the pole ``pi/2`` for ``tan(u) > c``, moved
    into the window. ``None`` for another formula."""
    from sympy_extras.core.function import expand
    from sympy_extras.solvers.transcendental import _FLIPPED, _coefficients
    if not isinstance(formula, Relational) or formula.rel_op not in _FLIPPED:
        return None
    difference = as_expr(formula.lhs - formula.rhs)
    functions = [f for f in difference.atoms(Tan, Cot, Sin, Cos, Sec, Csc) if f.has(x)]
    if len(functions) != 1 or not isinstance(functions[0], (Tan, Cot)):
        return None
    function, t = functions[0], Dummy('t', real=True)
    coefficients = _coefficients(as_expr(difference._xreplace_evaluated({function: t})), t)
    line = _coefficients(as_expr(function.args[0]), x)
    if coefficients is None or set(coefficients) - {0, 1} or 1 not in coefficients \
            or line is None or set(line) - {0, 1} or 1 not in line:
        return None
    factor, slope, shift = coefficients[1], line[1], line.get(0, Integer(0))
    c = expand(-coefficients.get(0, Integer(0))/factor)
    if factor.is_real is not True or not (factor.is_positive or factor.is_negative) or slope.is_real is not True \
            or not (slope.is_positive or slope.is_negative) or shift.is_real is not True or c.is_real is not True \
            or expand(period - pi/abs_(slope)) != 0:
        return None
    op = formula.rel_op if factor.is_positive is True else _FLIPPED[formula.rel_op]
    above, strict = op in ('>', '>='), op in ('<', '>')
    if isinstance(function, Tan):
        ends = (atan(c), pi/2) if above else (-pi/2, atan(c))
    else:
        ends = (Integer(0), pi/2 - atan(c)) if above else (pi/2 - atan(c), pi)
    # (the end which is the pole is open)
    is_open = (strict, True) if above == isinstance(function, Tan) else (True, strict)
    low, high = [expand((end - shift)/slope) for end in ends]
    if slope.is_negative is True:
        low, high = high, low
        is_open = (is_open[1], is_open[0])
    periods = floor(low/period)
    if not isinstance(periods, Integer):
        return None
    low, high = expand(low - periods*period), expand(high - periods*period)
    over = expand(high - period)
    if over.is_negative is True:
        return interval(low, high, *is_open)
    if over != 0 and over.is_positive is not True:
        return None
    parts: list[Set] = [interval(low, period, is_open[0], True)]
    if over != 0:
        parts.append(interval(Integer(0), over, False, is_open[1]))
    elif not is_open[1]:
        parts.append(finite_set(Integer(0)))
    return union(*parts)


def _between_poles(formula: Boolean, x: Symbol, period: Expr) -> Optional[Set]:
    """The solutions in ``[0, T)`` of an inequality with tangents,
    cotangents, secants and cosecants or a quotient: ``N/D > 0``, in
    sines and cosines, is ``N*D > 0``, whose zeros are isolated, without
    the zeros of ``D`` and the points at which one of the functions has a
    pole."""
    from sympy_extras.polys.rationaltools import together
    if not isinstance(formula, (Gt, Ge, Lt, Le)):
        return None
    window = interval(Integer(0), period, False, True)
    facts = Facts([], Reals, [x])
    rule: dict[Basic, Basic] = {}
    poles: list[Expr] = []
    for node in formula.atoms(Tan, Cot, Sec, Csc):
        if not node.has(x):
            continue
        u = as_expr(node.args[0])
        if u.has(Tan, Cot, Sec, Csc):
            return None
        over_cosine = isinstance(node, (Tan, Sec))
        zero = cos(u) if over_cosine else sin(u)
        above = sin(u) if isinstance(node, Tan) else cos(u) if isinstance(node, Cot) else Integer(1)
        rule[node] = above/zero
        if zero not in poles:
            poles.append(zero)
    quotient = as_expr((formula.lhs - formula.rhs)._xreplace_evaluated(rule))
    numerator, denominator = together(quotient).as_numer_denom()
    if denominator.has(x) and denominator not in poles:
        poles.append(denominator)
    product = numerator*denominator
    relation: Boolean
    if isinstance(formula, (Gt, Ge)):
        relation = product > 0 if isinstance(formula, Gt) else product >= 0
    else:
        relation = product < 0 if isinstance(formula, Lt) else product <= 0
    whole = interval(Integer(0), period)
    solved: Optional[Set]
    if isinstance(relation, BooleanTrue):
        solved = window
    elif isinstance(relation, BooleanFalse):
        return EmptySet
    else:
        solved = attempt(lambda: _isolated(relation, x, facts, whole), settings.timeout, native=True)
    for zero in poles:
        if solved is None:
            return None
        at = attempt(lambda: _isolated(eq(zero, 0), x, facts, whole), settings.timeout, native=True)
        if at is None:
            return None
        solved = _evaluated_set(complement(solved, at))
    return None if solved is None else _intersect(solved, window)


def _isolated(formula: Boolean, x: Symbol, facts: Facts, dom: Set) -> Optional[Set]:
    """An equation or inequality in one real unknown without parameters
    solved through the isolated real roots of the difference of its sides
    (:mod:`sympy_extras.solvers.isolation`): exact roots where SymPy finds
    them, :class:`~sympy_extras.solvers.isolation.TranscendentalRoot`
    objects otherwise; ``None`` when the roots cannot be isolated."""
    from sympy_extras.solvers.isolation import compare_points, isolate_real_roots, point_between
    if formula.free_symbols != {x}:
        return None
    region = _region(x, facts, dom)
    if isinstance(formula, And):
        # one relation beside statements which describe a region of the real line
        # (tan(x) > x & (x > 0) & (x < 10) was a ConditionSet)
        statements = [c for c in conjuncts(formula) if _statements_region([c], x) is not None]
        relations = [c for c in conjuncts(formula) if c not in statements]
        if len(relations) != 1:
            return None
        described = _statements_region(statements, x)
        if described is None:
            return None
        formula = relations[0]
        region = _intersect(described, region)
    if not isinstance(formula, Relational):
        return None
    f = as_expr(formula.lhs - formula.rhs)
    if _pieces(region) is None:
        return None
    if not _continuous_on(f, x, region):
        if isinstance(formula, Ne):
            # (log(x) != x - 2 holds at x = -1, where the logarithm is not real: no solution is left out)
            return None
        # (the points at which a function of the formula is not defined are no solutions: log(x) > x - 2
        # is solved on (0, oo), tan(x) > x on (0, 10) between the poles of the tangent; their
        # isolation refused the whole region before)
        defined = _defined_region(f, x, region)
        if defined is None:
            return None
        region = defined
    pieces = _pieces(region)
    if pieces is None:
        return None
    roots = isolate_real_roots(f, x, region)
    if roots is None:
        return None
    if isinstance(formula, Eq):
        return finite_set(*roots) if roots else EmptySet
    if isinstance(formula, Ne):
        return _evaluated_set(complement(region, finite_set(*roots))) if roots else region
    strict = isinstance(formula, (Gt, Lt))
    wanted = 1 if isinstance(formula, (Gt, Ge)) else -1
    parts: list[Set] = []
    for piece in pieces:
        a, b = piece.start, piece.end
        inner = [r for r in roots if compare_points(r, a) == 1 and compare_points(b, r) == 1]
        points: list[Expr] = [a] + inner + [b]
        for p, q in zip(points, points[1:]):
            sample = point_between(p, q)
            if sample is None:
                return None
            s = certified_sign(as_expr(f.subs(x, sample)))
            if s is None:
                return None
            if s == wanted:
                parts.append(interval(p, q, True, True))
        if not strict:
            parts.extend(finite_set(r) for r in inner)
        for closed, point in ((not piece.left_open, a), (not piece.right_open, b)):
            if closed and point.is_finite:
                s = certified_sign(as_expr(f.subs(x, point)))
                if s is None:
                    # (an undecided endpoint was left out: sqrt(x**2 + 3*x - 2) >= x - 5 lost the ends of
                    # its domain, where the root is a hidden zero)
                    return None
                if s == wanted or (s == 0 and not strict):
                    parts.append(finite_set(point))
    return union(*parts) if parts else EmptySet


def _statements_region(statements: Sequence[Boolean], x: Symbol) -> Optional[Set]:
    """The region of the real line which statements on ``x`` alone
    describe, a finite union of intervals, or ``None``."""
    if not all(isinstance(c, Relational) and c.free_symbols == {x} for c in statements):
        return None
    described = domain_of(x, Facts(list(statements), Reals, [x]).with_reals([x]))
    if described is None or _pieces(described) is None:
        return None
    return described


def _defined_region(f: Expr, x: Symbol, region: Set) -> Optional[Set]:
    """The part of ``region`` on which every function in ``f`` is defined
    and real: the arguments of logarithms positive, those of even roots
    nonnegative (positive under a negative exponent), the bases of
    negative integer powers nonzero, no pole of a tangent, cotangent,
    secant or cosecant, the arguments of ``asin`` and ``acos`` in
    ``[-1, 1]``; ``None`` when one of these conditions is not solved
    exactly, when the part is not a finite union of intervals (the
    infinitely many poles of ``tan(x)`` on the real line) or when ``f``
    is not continuous on it (another function)."""
    from sympy_extras.functions.elementary.exponential import Log
    from sympy_extras.functions.elementary.trigonometric import Acos, Asin
    keep = region
    for node in sorted(f.atoms(Log, Tan, Cot, Sec, Csc, Asin, Acos, Pow), key=lambda a: (len(str(a)), str(a))):
        if not isinstance(node, Expr) or not node.has(x):
            continue
        argument = as_expr(node.args[0])
        if not argument.has(x):
            continue
        holds: Optional[Boolean] = None
        excluded: Optional[Boolean] = None
        if isinstance(node, Log):
            holds = argument > 0
        elif isinstance(node, (Tan, Sec)):
            excluded = eq(cos(argument), 0)
        elif isinstance(node, (Cot, Csc)):
            excluded = eq(sin(argument), 0)
        elif isinstance(node, (Asin, Acos)):
            holds = and_(argument >= -1, argument <= 1)
        elif isinstance(node, Pow):
            exponent = node.exp
            if not isinstance(exponent, Rational):
                return None
            if exponent.q % 2 == 0:
                holds = argument > 0 if exponent.p < 0 else argument >= 0
            elif exponent.p < 0:
                excluded = eq(argument, 0)
            else:
                continue
        else:
            continue
        current = keep
        if holds is not None:
            condition = holds
            found = attempt(lambda: solve(condition, x, domain=current, domain_rule=None), settings.timeout,
                            native=True)
            if found is None or found.has(ConditionSet) or _pieces(found) is None:
                return None
            keep = found
        elif excluded is not None:
            equation = excluded
            found = attempt(lambda: solve(equation, x, domain=current, domain_rule=None), settings.timeout, native=True)
            if not isinstance(found, (FiniteSet, EmptySetClass)):
                return None
            keep = _evaluated_set(complement(keep, found))
        if _pieces(keep) is None:
            return None
    return keep if _continuous_on(f, x, keep) else None


def _real_where_defined(e: Expr, real: dict[Basic, Basic]) -> Optional[Boolean]:
    """Where an expression is a real number, the unknowns replaced by real
    symbols by ``real``: everywhere, or where the argument of its only
    logarithm or square root is positive (nonnegative). The kernel must
    occur linearly with a numeric coefficient: ``log(m)**2`` is real also
    at ``m = -1``, and ``(m + 3)*log(m)`` at ``m = -3``. ``None`` when it
    is not decided."""
    from sympy_extras.functions.elementary.exponential import Log
    if as_expr(e._xreplace_evaluated(real)).is_real is True:
        return true
    kernels = [k for k in e.atoms(Log, Pow) if isinstance(k, Log)
               or (isinstance(k, Pow) and isinstance(k.exp, Rational) and k.exp.q == 2)]
    kernels = [k for k in kernels if as_expr(k._xreplace_evaluated(real)).is_real is not True]
    if len(kernels) != 1:
        return None
    kernel = kernels[0]
    argument = as_expr(kernel.args[0])
    stand_in = Dummy('kernel', real=True)
    rule: dict[Basic, Basic] = {kernel: stand_in}
    abstracted = as_expr(e.xreplace(rule))
    coefficient = as_expr(abstracted.diff(stand_in))
    if not coefficient.is_number or coefficient.is_zero is not False or coefficient.is_real is not True \
            or as_expr(argument._xreplace_evaluated(real)).is_real is not True \
            or as_expr(abstracted._xreplace_evaluated(real)).is_real is not True:
        return None
    if isinstance(kernel, Pow) and kernel.exp.is_negative is not True:
        return argument >= 0
    return argument > 0


def _statement_on_one_unknown(statements: Sequence[Boolean], x: Symbol) -> Boolean:
    """The inequalities in one unknown solved over the reals, as a
    condition on it (``m < log(10)`` for ``exp(m) < 10``), or as they are
    when their solutions are not an interval or several, or have a root
    without a closed form (which does not shorten the statement)."""
    from sympy_extras.core.basic import NonRealComparison
    from sympy_extras.solvers.isolation import TranscendentalRoot
    together = and_(*statements)
    if together in (true, false) or together.free_symbols != {x}:
        return together
    try:
        found = solve(together, x, domain=Reals, domain_rule=None)
    except (NotImplementedError, NonRealComparison):
        return together
    if isinstance(found, (EmptySetClass, RealsClass)):
        return false if isinstance(found, EmptySetClass) else true
    if found.has(TranscendentalRoot):
        return together
    regions: list[Boolean] = []
    for part in found.sets if isinstance(found, SetUnion) else (found,):
        if isinstance(part, Interval):
            # (without the statements -oo < x and x < oo, which are true of every real number)
            regions.append(and_(*[c for c in conjuncts(part.as_relational(x)) if not c.has(Infinity, NegativeInfinity)]))
        elif isinstance(part, PointSet):
            regions.append(part.as_relational(x))
        else:
            return together
    return or_(*regions)


def _by_bounds(conditions: Sequence[Boolean], symbols: Sequence[Symbol], facts: Facts) -> Optional[Set]:
    """The real solutions of a system of inequalities which are not
    polynomial, when the unknowns but one are bounded by functions of the
    unknowns before them: each of the inequalities in such an unknown is
    linear in it with a numeric coefficient, and the rest is real.
    ``exp(m) < n`` and ``n < 10`` are ``exp(m) < n < 10`` for ``m <
    log(10)``: every lower bound is below every upper one, which is a
    condition on the unknowns left. ``None`` for any other system."""
    numbers = _Numbers(symbols, [c for c in conditions if _informative(c)], facts)
    left = conjuncts(numbers.relations)
    if not numbers.known or not all(isinstance(c, (Gt, Ge, Lt, Le, Ne)) for c in left):
        return None
    # (the parameters are real numbers, as in a polynomial system)
    real: dict[Basic, Basic] = {s: Dummy(s.name, real=True)
                                for s in _sorted_symbols(numbers.relations.free_symbols - set(numbers.names))
                                if s.is_real is not True}
    for name, unknown, region in zip(numbers.names, symbols, numbers.sets):
        integer = isinstance(region, _SETS_OF_NUMBERS) and region.is_subset(Integers) is True
        real[name] = unknown if unknown.is_real is True else \
            Dummy(name.name, integer=True) if integer else Dummy(name.name, real=True)
    found: list[Boolean] = []
    unknowns = list(numbers.names)
    while len(unknowns) > 1:
        for y in reversed(unknowns):
            bounded = _bounds_of(y, left, real)
            if bounded is not None:
                break
        else:
            return None
        bounds, implied = bounded
        unknowns.remove(y)
        found = bounds + found
        left = [c for c in left if y not in c.free_symbols] + implied
        if false in left:
            return EmptySet
    on_first = _statement_on_one_unknown(left, unknowns[0])
    if on_first is false:
        return EmptySet
    return numbers.met_with(condition_set(Tuple(*numbers.names), and_(on_first, *found),
                                          product_set(*[Reals] * len(symbols))))


def _solution_pieces(solutions: Set, y: Symbol) -> Optional[list[tuple[Boolean, Set]]]:
    """A univariate solution set in ``y`` with parameters as pieces
    ``(condition on the parameters, set of y)``; ``None`` for a set which
    is not a union of condition sets of sets free of ``y``."""
    if isinstance(solutions, EmptySetClass):
        return []
    if isinstance(solutions, SetUnion):
        found: list[tuple[Boolean, Set]] = []
        for part in solutions.sets:
            pieces = _solution_pieces(_as_set(part), y)
            if pieces is None:
                return None
            found.extend(pieces)
        return found
    if isinstance(solutions, ConditionSet):
        if solutions.sym != y or y in solutions.condition.free_symbols:
            return None
        inner = _solution_pieces(solutions.base_set, y)
        if inner is None:
            return None
        return [(and_(solutions.condition, c), part) for c, part in inner]
    if y in solutions.free_symbols:
        return None
    return [(true, solutions)]


def _membership_relations(y: Symbol, region: Set) -> Optional[Boolean]:
    """``y`` in ``region``, made of intervals and finite sets of real
    numbers by unions and intersections, as relations; ``None`` for
    another set."""
    if isinstance(region, EmptySetClass):
        return false
    if isinstance(region, RealsClass):
        return true
    if isinstance(region, (SetUnion, Intersection)):
        parts: list[Boolean] = []
        for part in region.args:
            member = _membership_relations(y, _as_set(part))
            if member is None:
                return None
            parts.append(member)
        return or_(*parts) if isinstance(region, SetUnion) else and_(*parts)
    if isinstance(region, FiniteSet):
        return or_(*[eq(y, as_expr(e)) for e in region.args])
    if isinstance(region, Interval):
        found: list[Boolean] = []
        if not isinstance(region.start, NegativeInfinity):
            found.append(to_boolean(y > region.start if region.left_open else y >= region.start))
        if not isinstance(region.end, Infinity):
            found.append(to_boolean(y < region.end if region.right_open else y <= region.end))
        return and_(*found)
    return None


def _cylinders(formula: Boolean, unknowns: Sequence[Symbol]) -> Optional[list[Boolean]]:
    """``formula``, a statement on the real ``unknowns``, as a disjunction
    of cylinders: each a conjunction of the condition on the unknowns but
    the last and of the membership of the last one in the set which the
    univariate solver gives for it there (its cases on the others).
    ``None`` when the univariate solver refuses or gives another set."""
    if formula is false:
        return []
    y = unknowns[-1]
    others = list(unknowns[:-1])
    if y not in formula.free_symbols:
        if not others:
            return None if formula is not true else [true]
        inner = _cylinders(formula, others)
        return inner
    solutions = solve(formula, y, domain=Reals, domain_rule=None)
    pieces = _solution_pieces(solutions, y)
    if pieces is None:
        return None
    found: list[Boolean] = []
    for condition, region in pieces:
        member = _membership_relations(y, region)
        if member is None:
            return None
        if member is false or condition is false:
            continue
        if not others:
            if condition is not true:
                return None
            found.append(member)
            continue
        if y in condition.free_symbols:
            return None
        outer = _cylinders(condition, others)
        if outer is None:
            return None
        found.extend(and_(c, member) for c in outer)
    return found


def _by_elimination(conditions: Sequence[Boolean], symbols: Sequence[Symbol], facts: Facts) -> Optional[Set]:
    """The real solutions of a system of inequalities which are not
    polynomial, one unknown solved after the other by the univariate solver
    with the unknowns before it as real parameters, and the cases on them
    solved in turn: ``exp(m) + exp(n) < 30`` is ``m < log(30)`` and ``n <
    log(30 - exp(m))``. The sets of numbers of the unknowns (the integers)
    are met afterwards, as for :func:`_by_bounds`. ``None`` when a step is
    refused or gives a set which is no union of cases."""
    numbers = _Numbers(symbols, [c for c in conditions if _informative(c)], facts)
    if not numbers.known or numbers.relations is true:
        return None
    names = list(numbers.names)
    extra = _sorted_symbols(numbers.relations.free_symbols - set(names))
    if extra:
        # (parameters: their cases are not discussed here)
        return None
    stand_ins: list[Symbol] = [Dummy(name.name, real=True) for name in names]
    real: dict[Basic, Basic] = dict(zip(names, stand_ins))
    back: dict[Basic, Basic] = dict(zip(stand_ins, names))
    formula = to_boolean(numbers.relations._xreplace_evaluated(real))
    # the unknowns in another order when the univariate solver refuses one of the steps: exp(m) < n + exp(n)/5
    # is not solved for n, but for m (m < log(n + exp(n)/5) where n + exp(n)/5 > 0); it was refused
    # (not with a relation Ne, which holds where a side is not real: Ne(log(m), n) for integers m < 1, which
    # the univariate solver for m leaves out)
    orders = [stand_ins] + ([list(reversed(stand_ins))] if len(stand_ins) == 2 and not formula.atoms(Ne) else [])
    found: Optional[list[Boolean]] = None
    for order in orders:
        try:
            found = _cylinders(formula, order)
        except NotImplementedError:
            found = None
        if found is not None:
            break
    if found is None:
        return None
    if not found:
        return EmptySet
    space = product_set(*[Reals] * len(symbols))
    return numbers.met_with(union(*[condition_set(Tuple(*names), to_boolean(c._xreplace_evaluated(back)), space)
                                    for c in found]))


def _bounds_of(y: Symbol, statements: Sequence[Boolean],
               real: dict[Basic, Basic]) -> Optional[tuple[list[Boolean], list[Boolean]]]:
    """The inequalities in ``y`` as bounds ``y > e``, and the conditions on
    the other unknowns for the bounds to be real and to leave a number
    between them. ``None`` when an inequality does not bound ``y``."""
    from sympy_extras.core.function import expand
    bounds: list[Boolean] = []
    implied: list[Boolean] = []
    lower: list[tuple[Expr, bool]] = []
    upper: list[tuple[Expr, bool]] = []
    for c in statements:
        if y not in c.free_symbols:
            continue
        if not isinstance(c, (Gt, Ge, Lt, Le, Ne)):
            return None
        difference = expand(as_expr(c.lhs - c.rhs))
        slope = difference.coeff(y)
        rest = expand(difference - slope*y)
        if y in rest.free_symbols or not slope.is_number or slope.is_real is not True:
            return None
        positive = slope.is_positive
        if positive is None or slope.is_zero is not False:
            return None
        bound = expand(-rest/slope)
        where = _real_where_defined(bound, real)
        if where is None:
            return None
        if isinstance(c, Ne):
            if where is not true:
                # (a number which is not real is another number)
                return None
            bounds.append(Ne(y, bound))
            continue
        implied.extend(conjuncts(where))
        strict = isinstance(c, (Gt, Lt))
        if isinstance(c, (Gt, Ge)) is positive:
            lower.append((bound, strict))
            bounds.append(y > bound if strict else y >= bound)
        else:
            upper.append((bound, strict))
            bounds.append(y < bound if strict else y <= bound)
    for below, strict_below in lower:
        for above, strict_above in upper:
            implied.append(to_boolean(below < above if strict_below or strict_above else below <= above))
    return bounds, [c for c in implied if c is not true]


def _multivariate(statements: Sequence[Boolean], symbols: Sequence[Symbol], facts: Facts,
                  domain: Optional[Set]) -> Set:
    equations: list[Expr] = []
    conditions: list[Boolean] = []
    for s in statements:
        for c in conjuncts(normalize(s)):
            if isinstance(c, Eq):
                difference = as_expr(c.lhs - c.rhs)
                if difference != 0:
                    equations.append(difference)
            else:
                conditions.append(c)
    conditions.extend(c for c in facts.conjuncts if c.free_symbols & set(symbols))
    condition = and_(*conditions)
    facts = _without_mixed_statements(facts, symbols)
    dom = _domain_set(facts, symbols, domain)
    real = dom.is_subset(Reals) is True
    # a statement which is False leaves no solution, a system of identities every point of the domain (they
    # raised NotImplementedError for the inequalities of several unknowns, sympy/sympy#32176 SN8)
    if isinstance(condition, BooleanFalse):
        return EmptySet
    if not equations and isinstance(condition, BooleanTrue) and isinstance(dom, ComplexesClass):
        return product_set(*[dom] * len(symbols))
    if isinstance(dom, RealsClass):
        by_roots = _multivariate_eliminated_roots(statements, conditions, symbols, facts)
        if by_roots is not None:
            return by_roots
    if not equations:
        region = _cylindrical(equations, conditions, symbols, facts) \
            if isinstance(dom, (RealsClass,) + _SETS_OF_NUMBERS) else None
        if region is None and isinstance(dom, (RealsClass,) + _SETS_OF_NUMBERS):
            region = attempt(lambda: _by_bounds(conditions, symbols, facts), settings.timeout, native=True)
        if region is None and isinstance(dom, (RealsClass,) + _SETS_OF_NUMBERS):
            # (exp(m) + exp(n) < 30, which bounds no unknown linearly)
            region = attempt(lambda: _by_elimination(conditions, symbols, facts), settings.timeout, native=True)
        if region is None:
            raise NotImplementedError("systems of inequalities in several unknowns are solved over the reals "
                                      "(domain=S.Reals, or real unknowns), for polynomial relations with "
                                      "rational coefficients, or relations which bound one unknown by the "
                                      "others, within the time limit")
        return region
    if isinstance(domain, IntegersClass) or set(symbols) <= facts.integer:
        integer = _integer_linear_system(equations, conditions, symbols, facts)
        if integer is not None:
            return integer
    # a polynomial system with finitely many solutions: the exact points of
    # its regular chains, all of them by construction. nonlinsolve leaves an
    # unknown free when it cannot solve for it: {(x, -sqrt(2)), (x, sqrt(2))}
    # for [x**5 - x - 1 - y, y**2 - 2], and x, y polynomials in a free z for
    # three equations with twelve solutions, after 37 s where the chains
    # take two
    solutions = _by_regular_chains(equations, symbols, real, True)
    if solutions is None and real and dom == Reals:
        # real solutions in positive dimension: the cylindrical description
        # of the set, which has the conditions for the solutions to be real
        # and the inequalities in it (nonlinsolve gives families over the
        # complex numbers, x = sqrt(1 - y**2) for every y, under a condition
        # which is not evaluated)
        region = _cylindrical(equations, conditions, symbols, facts)
        if region is not None:
            return region
    unsolved = False
    unchecked = solutions is None
    refuted = False
    families: Set = EmptySet
    if solutions is None:
        solutions = _nonlinsolve(equations, symbols)
        unsolved = solutions is None
    # the points of the chains are not substituted back: they are exact, and
    # evalf spends the whole time limit on a residual which is exactly zero
    # at a root object (the bug: 34 s for two quadratic equations)
    if solutions is None or (unchecked and isinstance(solutions, PointSet)
                             and _refuted(solutions, equations, symbols)):
        # the points of nonlinsolve are substituted back, and a system they
        # do not satisfy goes through the chains, with their families
        solutions = _by_regular_chains(equations, symbols, real, False)
        if solutions is None and isinstance(dom, ComplexesClass):
            # (rational powers of the unknowns: an unknown for each base, then the principal roots; the system
            # [sqrt(x) + sqrt(y) - 3, sqrt(x) - sqrt(y) - 1] raised NotImplementedError)
            solutions = attempt(lambda: _by_radical_unknowns(equations, symbols), settings.timeout, native=True)
        if solutions is None:
            if unsolved and not refuted:
                split = _by_splitting(equations, symbols, dom, condition, facts)
                if split is None:
                    # a system which no method solves is the set of its solutions as it is, a condition
                    # set, as the systems whose solutions are refuted below and the equations in one
                    # unknown ([x**y - 2, y**x - 3] raised NotImplementedError, "the system cannot be
                    # solved")
                    numbers = _Numbers(symbols, conditions + [eq(e, 0) for e in equations], facts)
                    return condition_set(Tuple(*numbers.names), numbers.condition,
                                         product_set(*[dom] * len(symbols)))
                # the points go through the conditions below
                solutions, families = split
            else:
                # a refuted answer is not returned: the system as it is
                numbers = _Numbers(symbols, conditions + [eq(e, 0) for e in equations], facts)
                return condition_set(Tuple(*numbers.names), numbers.condition, product_set(*[dom] * len(symbols)))
    if isinstance(solutions, EmptySetClass) and not isinstance(families, EmptySetClass):
        return families
    if not isinstance(solutions, PointSet):
        numbers = _Numbers(symbols, conditions, facts)
        return condition_set(Tuple(*numbers.names), numbers.condition, solutions)
    kept: list[Tuple] = []
    undecided: list[Tuple] = []
    for point in solutions.points:
        if any(isinstance(c, (ComplexInfinity, Infinity, NegativeInfinity, NaN)) for c in point.args) \
                or (unchecked and _undefined_at(equations, symbols, point)):
            # (a solution is a point of numbers at which the equations are defined: y - cot(pi*x) = 0 beside
            # x**2 = 1 had the solutions (1, zoo) and (-1, zoo) of the substitution, sympy/sympy#32176 SN1)
            continue
        values: dict[Basic, Basic] = {s: v for s, v in zip(symbols, point.args)}
        membership = and_(*[_membership(as_expr(v), dom) for v in point.args]) \
            if not isinstance(dom, ComplexesClass) else true
        value = _holds_at(and_(condition, membership), values, facts)
        if value is True:
            kept.append(point)
        elif value is None:
            undecided.append(point)
    if len(kept) > 1:
        # (a family inside another one: (1, 0, z) beside (1, y, z) for [(x - 1)*y, (x - 1)*z])
        from sympy_extras.solvers.solvers import contained_family
        coordinates = [[as_expr(c) for c in point.args] for point in kept]
        kept = [point for i, point in enumerate(kept)
                if not any(j != i and contained_family(coordinates[i], coordinates[j], symbols)
                           for j in range(len(kept)))]
    result: Set = point_set(*kept) if kept else EmptySet
    if undecided:
        # the memberships in the domain are those of the unknowns, which the
        # condition set gives the coordinates of each point in turn (the
        # bug: the memberships of the coordinates of the last point, left
        # over from the loop, were the condition of every point, and the
        # real branch of x**3 = 1 - y**3 - y**2 was dropped because a
        # complex one is not real)
        inside = and_(*[_membership(s, dom) for s in symbols]) if not isinstance(dom, ComplexesClass) else true
        result = union(result, condition_set(Tuple(*symbols), and_(condition, inside), point_set(*undecided)))
    return union(result, families)


class _Branch:
    """A family of solutions of a system found by substitution: the values
    of the unknowns solved for (in terms of the other unknowns and of the
    ``parameters``, which run through the ``base_sets``), and the
    ``condition`` which is left unsolved."""

    __slots__ = ('values', 'parameters', 'base_sets', 'condition')

    def __init__(self, values: dict[Symbol, Expr], parameters: Sequence[Symbol], base_sets: Sequence[Set],
                 condition: Boolean) -> None:
        self.values: Final[dict[Symbol, Expr]] = values
        self.parameters: Final[tuple[Symbol, ...]] = tuple(parameters)
        self.base_sets: Final[tuple[Set, ...]] = tuple(base_sets)
        self.condition: Final[Boolean] = condition


def _vanishing_factors(e: Expr, symbols: Sequence[Symbol],
                       integers: frozenset[Symbol] = frozenset()) -> Optional[list[Expr]]:
    """The factors of the numerator of ``e``, as it is written, which have
    an unknown, or only ``integers`` (the integer parameters of the
    families found so far), and may vanish (an exponential does not);
    ``None`` when the numerator is zero, an empty list when it is a
    constant which is not."""
    from sympy_extras.core.mul import Mul
    from sympy_extras.core.power import Pow
    from sympy_extras.functions.elementary.exponential import Exp
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    numerator = fraction(together(e))[0]
    if numerator == 0 or numerator.expand() == 0:
        return None
    if numerator.free_symbols and numerator.free_symbols <= set(symbols) and numerator.is_polynomial(*symbols):
        # (a polynomial in the unknowns by its irreducible factors: x**2 - y**2 beside x*y = z, sin(z) = 0 was
        # left unsolved, sympy/sympy#32176 SN3)
        from sympy_extras.polys.polyerrors import BasePolynomialError
        from sympy_extras.polys.polytools import factor as factor_polynomial
        try:
            numerator = factor_polynomial(numerator)
        except (BasePolynomialError, ValueError, TypeError):
            pass
    found: list[Expr] = []
    for factor in Mul.make_args(numerator):
        base = factor.base if isinstance(factor, Pow) and factor.exp.is_positive is True \
            and not factor.exp.free_symbols & (set(symbols) | integers) else factor
        if isinstance(base, Exp):
            continue
        if not base.free_symbols & set(symbols) and not (base.free_symbols and base.free_symbols <= integers):
            continue
        if base not in found:
            found.append(base)
    return found


def _one_unknown(equation: Expr, v: Symbol, dom: Set) -> Optional[list[_Branch]]:
    """The solutions of one equation in one unknown as branches: the
    points and the images of the integers of
    :func:`~sympy_extras.solvers.solveset.solveset`, the equation itself
    as the condition of a branch when it is not solved."""
    from sympy_extras.sets.fancysets import ImageSet
    from sympy_extras.solvers.solveset import solveset
    solved = attempt(lambda: solveset(eq(equation, 0), v, dom), settings.timeout, native=True)
    unsolved = [_Branch({}, (), (), eq(equation, 0))]
    if solved is None:
        return unsolved
    branches: list[_Branch] = []
    for piece in (solved.sets if isinstance(solved, SetUnion) else (solved,)):
        # (a part under a condition on the other symbols, Ne(y, 0) for exp(x) = y: the condition of its
        # branches)
        where: Boolean = true
        if isinstance(piece, ConditionSet) and piece.sym == v and v not in piece.condition.free_symbols:
            where, piece = piece.condition, piece.base_set
        if isinstance(piece, EmptySetClass):
            continue
        if isinstance(piece, FiniteSet):
            branches.extend(_Branch({v: as_expr(value)}, (), (), where) for value in piece.elements)
        elif isinstance(piece, ImageSet) and isinstance(piece.image, Expr):
            branches.append(_Branch({v: piece.image}, piece.variables, piece.base_sets, where))
        else:
            return unsolved
    return branches


def _split(equations: Sequence[Expr], symbols: Sequence[Symbol], dom: Set, depth: int,
           integers: frozenset[Symbol] = frozenset()) -> Optional[list[_Branch]]:
    """The solutions of the system by the factors of its equations and by
    substitution: an equation which is a product is the union of the
    systems with each factor; an equation linear in an unknown, with a
    coefficient free of the unknowns, gives its value in the others; an
    equation in one unknown is solved for it. ``None`` when no equation
    is of these kinds.

    ``integers`` are the parameters of the families found so far (``n``
    of ``x = 2*n*pi``): an equation left in them alone is a condition of
    the branch, which :func:`_by_splitting` solves over the integers (it
    was taken for a nonzero constant, and ``[sin(x), cos(x/2) - 1, y - x]``
    had no solution, sympy/sympy#32176 SN3)."""
    from sympy_extras.core.function import diff
    if depth > 2*len(symbols) + 4:
        return None
    system: list[list[Expr]] = []
    pinned: list[Expr] = []
    for e in equations:
        factors = _vanishing_factors(e, symbols, integers)
        if factors is None:
            continue
        if not factors:
            return []
        if len(factors) == 1 and not factors[0].free_symbols & set(symbols):
            if factors[0] not in pinned:
                pinned.append(factors[0])
            continue
        if factors not in system:
            system.append(factors)
    if pinned:
        unpinned = [f[0] if len(f) == 1 else as_expr(_product(f)) for f in system]
        solved = _split(unpinned, symbols, dom, depth + 1, integers) if unpinned else [_Branch({}, (), (), true)]
        if solved is None:
            return None
        on_integers = and_(*[eq(p, 0) for p in pinned])
        return [_Branch(b.values, b.parameters, b.base_sets, and_(b.condition, on_integers)) for b in solved]
    if not system:
        return [_Branch({}, (), (), true)]
    for index, factors in enumerate(system):
        if len(factors) > 1:
            others = [f[0] if len(f) == 1 else as_expr(_product(f)) for f in system[:index] + system[index + 1:]]
            found: list[_Branch] = []
            for factor in factors:
                sub = _split(others + [factor], symbols, dom, depth + 1, integers)
                if sub is None:
                    sub = [_Branch({}, (), (), and_(*[eq(o, 0) for o in others + [factor]]))]
                found.extend(sub)
            return found
    single = [factors[0] for factors in system]
    unknowns = [v for v in symbols if any(e.has(v) for e in single)]
    if len(unknowns) == 1 and len(single) == 1:
        return _one_unknown(single[0], unknowns[0], dom)
    # an equation linear in an unknown, those in the fewest unknowns first; one whose slope has an integer
    # parameter, which vanishes at some of its values, last
    last: Optional[tuple[Expr, Symbol, Expr, Expr]] = None
    for e in sorted(single, key=lambda e: len(e.free_symbols & set(symbols))):
        for u in symbols:
            if not e.has(u):
                continue
            slope = diff(e, u)
            if slope == 0 or slope.free_symbols & set(symbols):
                continue
            rest = as_expr(e.subs(u, Integer(0)))
            if (e - slope*u - rest).expand() != 0:
                continue
            if slope.free_symbols & integers:
                if last is None:
                    last = (e, u, slope, rest)
                continue
            value = -rest/slope
            reduced = [as_expr(o.subs(u, value)) for o in single if o is not e]
            sub = _split(reduced, [v for v in symbols if v != u], dom, depth + 1, integers)
            if sub is None:
                return None
            return [_lifted(branch, u, value) for branch in sub]
    # an equation in one unknown: its solutions in the others
    for e in single:
        present = [v for v in symbols if e.has(v)]
        if len(present) != 1:
            continue
        v = present[0]
        first = _one_unknown(e, v, dom)
        if first is None or any(branch.condition is not true for branch in first):
            continue
        found_: list[_Branch] = []
        for branch in first:
            value = branch.values[v]
            reduced = [as_expr(o.subs(v, value)) for o in single if o is not e]
            sub = _split(reduced, [w for w in symbols if w != v], dom, depth + 1,
                         integers | frozenset(branch.parameters))
            if sub is None:
                return None
            for b in sub:
                found_.append(_Branch({**b.values, v: value}, branch.parameters + b.parameters,
                                      branch.base_sets + b.base_sets, b.condition))
        return found_
    if last is not None:
        # the value where the slope is not zero, and the system where it is (y*(2*n*pi - 2*pi) = 0 for
        # x = 2*n*pi holds for every y at n = 1, sympy/sympy#32176 SN7)
        e, u, slope, rest = last
        value = -rest/slope
        others = [o for o in single if o is not e]
        sub = _split([as_expr(o.subs(u, value)) for o in others], [v for v in symbols if v != u], dom, depth + 1,
                     integers)
        degenerate = _split(others + [slope, rest], symbols, dom, depth + 1, integers)
        if sub is None or degenerate is None:
            return None
        nonzero = ne(slope, 0)
        return [_lifted(_Branch(b.values, b.parameters, b.base_sets, and_(b.condition, nonzero)), u, value)
                for b in sub] + degenerate
    return None


def _product(factors: Sequence[Expr]) -> Expr:
    from sympy_extras.core.mul import mul
    return mul(*factors)


def _lifted(branch: _Branch, u: Symbol, value: Expr) -> _Branch:
    """The branch of the system without ``u`` with ``u = value`` at it."""
    rule: dict[Basic, Basic] = {k: v for k, v in branch.values.items()}
    return _Branch({**branch.values, u: as_expr(value.subs(rule))}, branch.parameters, branch.base_sets,
                   branch.condition)


#: an alternative of the integer parameters of a family: the values of some of them (numbers, or affine
#: functions of new integer parameters), and the new parameters with their base sets
_IntegerCase = tuple[dict[Symbol, Expr], dict[Symbol, Set]]

#: the largest denominator of a slope for which :func:`_integer_lattice` lists the residues
_MAX_LATTICE_DENOMINATOR = 10000


def _pi_parts(e: Expr, variables: Sequence[Symbol]) -> Optional[list[Expr]]:
    """The polynomials with rational coefficients in ``variables`` which
    vanish together exactly where ``e`` does at integer values of the
    variables, when ``e`` is a polynomial in them whose coefficients are
    polynomials in ``pi`` with Gaussian rational coefficients: the real
    and imaginary parts of the coefficient of each power of ``pi`` (``pi``
    is transcendental, and these parts are rational at integers).
    ``None`` for another ``e``."""
    from sympy_extras.core.function import expand
    from sympy_extras.polys.polyerrors import BasePolynomialError
    integer: dict[Basic, Basic] = {v: Dummy(v.name, integer=True) for v in variables}
    back: dict[Basic, Basic] = {d: v for v, d in integer.items()}
    generators: list[Expr] = [Dummy('t')] + [as_expr(d) for d in integer.values()]
    found: list[Expr] = []
    try:
        parts = expand(as_expr(e._xreplace_evaluated(integer))).as_real_imag()
        for part in parts:
            written = as_expr(part._xreplace_evaluated({pi: generators[0]}))
            if written == 0:
                continue
            if written.is_polynomial(*generators) is not True:
                return None
            poly = Poly(written, *generators)
            if poly.domain not in ('ZZ', 'QQ'):
                return None
            by_power: dict[int, Expr] = {}
            for monomial, c in poly.terms():
                term = as_expr(c)
                for g, k in zip(generators[1:], monomial[1:]):
                    term = term*g**k
                by_power[monomial[0]] = by_power.get(monomial[0], Integer(0)) + term
            found.extend(as_expr(v._xreplace_evaluated(back)) for v in by_power.values() if v != 0)
    except (BasePolynomialError, ValueError, TypeError, ArithmeticError):
        return None
    return found


def _number_parts(c: Expr) -> Optional[dict[tuple[int, int], Fraction]]:
    """A number of ``Q(i)[pi]`` as its rational coefficients, keyed by the
    power of ``pi`` and 0 for the real part, 1 for the imaginary one;
    ``None`` for another number."""
    from sympy_extras.core.function import expand
    from sympy_extras.polys.polyerrors import BasePolynomialError
    t = Dummy('t')
    found: dict[tuple[int, int], Fraction] = {}
    try:
        for imaginary, part in enumerate(expand(c).as_real_imag()):
            written = as_expr(part._xreplace_evaluated({pi: t}))
            if written == 0:
                continue
            if written.free_symbols - {t} or written.is_polynomial(t) is not True:
                return None
            poly = Poly(written, t)
            if poly.domain not in ('ZZ', 'QQ'):
                return None
            for monomial, coefficient in poly.terms():
                if not isinstance(coefficient, Rational):
                    return None
                found[(monomial[0], imaginary)] = Fraction(int(coefficient.p), int(coefficient.q))
    except (BasePolynomialError, ValueError, TypeError, ArithmeticError):
        return None
    return found


def _integer_lattice(slope: Expr, offset: Expr) -> Optional[list[tuple[int, int]]]:
    """The integers among the numbers ``slope*k + offset``, ``k`` an
    integer, as arithmetic progressions ``(step, start)`` (``step = 0``: the
    single integer ``start``), for a slope and an offset in ``Q(i)[pi]``;
    ``None`` for other numbers. As ``pi`` is transcendental, the
    coefficients of its powers and the imaginary part must vanish, and the
    rational real part ``r*k + s`` be an integer."""
    a, b = _number_parts(slope), _number_parts(offset)
    if a is None or b is None:
        return None
    forced: Optional[Fraction] = None
    for key in set(a) | set(b):
        if key == (0, 0):
            continue
        c, e = a.get(key, Fraction(0)), b.get(key, Fraction(0))
        if c == 0:
            if e != 0:
                return []
            continue
        k = -e/c
        if forced is not None and forced != k:
            return []
        forced = k
    r, s = a.get((0, 0), Fraction(0)), b.get((0, 0), Fraction(0))
    if forced is not None:
        if forced.denominator != 1:
            return []
        value = r*forced + s
        return [(0, int(value))] if value.denominator == 1 else []
    if r == 0:
        return [(0, int(s))] if s.denominator == 1 else []
    if r.denominator > _MAX_LATTICE_DENOMINATOR:
        return None
    step = abs(r.numerator)
    starts = sorted({int(r*k + s) % step for k in range(r.denominator) if (r*k + s).denominator == 1})
    return [(step, start) for start in starts]


def _integer_zeros(e: Expr, p: Symbol) -> Optional[list[tuple[int, int]]]:
    """The integers ``p`` at which ``e``, a function of ``p`` alone, is zero,
    as arithmetic progressions (see :func:`_integer_lattice`): the
    solutions over the complex numbers of
    :func:`~sympy_extras.solvers.solveset.solveset` (points and images
    ``a*k + b`` of the integers) met with the integers; ``None`` when they
    are not of this kind."""
    from sympy_extras.sets.fancysets import ImageSet
    from sympy_extras.solvers.solveset import solveset
    z = Dummy('z')
    solved = solveset(eq(as_expr(e._xreplace_evaluated({p: z})), 0), z, Complexes)
    found: list[tuple[int, int]] = []
    for piece in (solved.sets if isinstance(solved, SetUnion) else (solved,)):
        progressions: Optional[list[tuple[int, int]]]
        if isinstance(piece, EmptySetClass):
            continue
        if isinstance(piece, FiniteSet):
            progressions = []
            for value in piece.elements:
                single = _integer_lattice(Integer(0), as_expr(value))
                if single is None:
                    return None
                progressions.extend(single)
        elif isinstance(piece, ImageSet) and len(piece.variables) == 1 and isinstance(piece.image, Expr) \
                and isinstance(piece.base_sets[0], IntegersClass):
            k = piece.variables[0]
            start = as_expr(piece.image._xreplace_evaluated({k: Integer(0)}))
            slope = as_expr(piece.image._xreplace_evaluated({k: Integer(1)})) - start
            if (piece.image - slope*k - start).expand() != 0:
                return None
            progressions = _integer_lattice(slope, start)
        else:
            return None
        if progressions is None:
            return None
        found.extend(q for q in progressions if q not in found)
    # (a single integer on a progression found too)
    return [(step, start) for step, start in found
            if step or not any(s and (start - t) % s == 0 for s, t in found)]


def _placed(p: Symbol, step: int, start: int, base: Set) -> Optional[list[tuple[Expr, dict[Symbol, Set]]]]:
    """The values of an integer parameter ``p`` running through ``base`` on
    the progression ``step*j + start`` (a new parameter ``j``), ``None``
    when this is not decided."""
    if step == 0:
        inside = base.contains(Integer(start))
        if isinstance(inside, BooleanTrue):
            return [(Integer(start), {})]
        if isinstance(inside, BooleanFalse):
            return []
        return None
    j = Dummy(p.name)
    value = as_expr(Integer(step)*j + Integer(start))
    if isinstance(base, IntegersClass):
        return [(value, {j: Integers})]
    if isinstance(base, Complement) and isinstance(base.args[0], IntegersClass) and isinstance(base.args[1], FiniteSet):
        excluded: list[Expr] = []
        for v in base.args[1].elements:
            if not isinstance(v, Integer):
                if isinstance(v, Expr) and v.is_integer is False:
                    continue
                return None
            if (int(v) - start) % step == 0:
                excluded.append(Integer((int(v) - start)//step))
        return [(value, {j: complement(Integers, finite_set(*excluded)) if excluded else Integers})]
    return None


def _integer_solutions(equations: Sequence[Expr], parameters: dict[Symbol, Set],
                       depth: int = 0) -> Optional[list[_IntegerCase]]:
    """The values of the integer ``parameters`` (each running through its
    base set) at which the ``equations`` in them hold: an equation in one
    parameter by :func:`_integer_zeros`, its values put into the others;
    polynomial equations with coefficients in ``Q(i)[pi]`` by their
    rational parts (:func:`_pi_parts`), solved over the integers. ``None``
    when they are not solved."""
    from sympy_extras.core.function import expand
    from sympy_extras.sets.fancysets import ImageSet
    from sympy_extras.solvers.solvers import zero_truth
    if depth > 2*len(parameters) + 4:
        return None
    pending: list[Expr] = []
    for e in equations:
        if not e.free_symbols & set(parameters):
            if e.free_symbols:
                return None
            truth = zero_truth(e)
            if truth is False:
                return []
            if truth is None:
                return None
            continue
        if expand(e) != 0:
            pending.append(e)
    if not pending:
        return [({}, {})]
    for index, e in enumerate(pending):
        present = [p for p in parameters if p in e.free_symbols]
        if len(present) != 1 or _pi_parts(e, present) is not None:
            continue
        p = present[0]
        progressions = _integer_zeros(e, p)
        if progressions is None:
            return None
        others = pending[:index] + pending[index + 1:]
        found: list[_IntegerCase] = []
        for step, start in progressions:
            placed = _placed(p, step, start, parameters[p])
            if placed is None:
                return None
            for value, fresh in placed:
                remaining = {q: s for q, s in parameters.items() if q != p}
                remaining.update(fresh)
                rule: dict[Basic, Basic] = {p: value}
                sub = _integer_solutions([as_expr(o._xreplace_evaluated(rule)) for o in others], remaining, depth + 1)
                if sub is None:
                    return None
                for inner, new in sub:
                    at: dict[Basic, Basic] = {q: v for q, v in inner.items()}
                    values = {q: v for q, v in inner.items() if q in parameters}
                    values[p] = as_expr(value._xreplace_evaluated(at))
                    kept = {j: s for j, s in fresh.items() if j not in inner}
                    kept.update(new)
                    found.append((values, kept))
        return found
    involved = [p for p in parameters if any(p in e.free_symbols for e in pending)]
    system: list[Expr] = []
    for e in pending:
        parts = _pi_parts(e, involved)
        if parts is None:
            return None
        system.extend(parts)
    solved = attempt(lambda: solve(system, involved, domain=Integers), settings.timeout, native=True)
    if solved is None:
        return None
    if isinstance(solved, EmptySetClass):
        return []
    points: list[list[Expr]] = []
    if len(involved) == 1 and isinstance(solved, FiniteSet):
        points = [[as_expr(v)] for v in solved.elements]
    elif isinstance(solved, PointSet):
        points = [[as_expr(c) for c in point.args] for point in solved.points]
    elif isinstance(solved, ImageSet) and all(isinstance(b, IntegersClass) for b in solved.base_sets):
        image = solved.image
        coordinates = [as_expr(c) for c in image.args] if isinstance(image, Tuple) else [as_expr(image)]
        if len(coordinates) != len(involved):
            return None
        renamed: dict[Basic, Basic] = {v: Dummy(v.name) for v in solved.variables}
        if any(not isinstance(parameters[p], IntegersClass) and as_expr(c).free_symbols
               for p, c in zip(involved, coordinates)):
            return None
        rule_ = {p: as_expr(c._xreplace_evaluated(renamed)) for p, c in zip(involved, coordinates)}
        if any(not c.free_symbols and not isinstance(parameters[p].contains(c), BooleanTrue)
               for p, c in rule_.items()):
            return None
        return [(rule_, {d: Integers for d in renamed.values() if isinstance(d, Symbol)})]
    else:
        return None
    cases: list[_IntegerCase] = []
    for point in points:
        memberships = [parameters[p].contains(c) for p, c in zip(involved, point)]
        if any(isinstance(m, BooleanFalse) for m in memberships):
            continue
        if not all(isinstance(m, BooleanTrue) for m in memberships):
            return None
        cases.append(({p: c for p, c in zip(involved, point)}, {}))
    return cases


def _integer_branches(branch: _Branch) -> Optional[list[_Branch]]:
    """The branch with the equations and inequations of its condition in
    its integer parameters alone solved (:func:`_integer_solutions`): one
    branch for each alternative of the parameters of the equations, none
    when they have no solution, and the values at which an inequation
    fails taken out of the base set of its parameter; for a single
    parameter whose relations are not solved, the branch over the
    parameters which satisfy them (a condition set as its base set);
    ``None`` otherwise."""
    if not branch.parameters:
        return [branch]
    own = set(branch.parameters)
    pinned = [c for c in conjuncts(branch.condition) if isinstance(c, (Eq, Ne)) and c.free_symbols
              and c.free_symbols <= own]
    if not pinned:
        return [branch]
    rest = and_(*[c for c in conjuncts(branch.condition) if c not in pinned])
    equations = [as_expr(c.lhs - c.rhs) for c in pinned if isinstance(c, Eq)]
    inequations = [as_expr(c.lhs - c.rhs) for c in pinned if isinstance(c, Ne)]
    parameters = dict(zip(branch.parameters, branch.base_sets))
    cases = attempt(lambda: _integer_solutions(equations, parameters), settings.timeout, native=True)
    found: list[_Branch] = []
    for rule, fresh in cases or []:
        at: dict[Basic, Basic] = {p: v for p, v in rule.items()}
        kept = dict((p, s) for p, s in zip(branch.parameters, branch.base_sets) if p not in rule)
        kept.update(fresh)
        excluded = _excluded(inequations, at, kept)
        if excluded is None:
            cases = None
            break
        holds, bases = excluded
        if not holds:
            continue
        values = {v: as_expr(value._xreplace_evaluated(at)) for v, value in branch.values.items()}
        found.append(_Branch(values, list(bases), list(bases.values()), rest))
    if cases is None:
        if len(branch.parameters) != 1:
            return None
        p = branch.parameters[0]
        return [_Branch(branch.values, branch.parameters, (condition_set(p, and_(*pinned), branch.base_sets[0]),),
                        rest)]
    return found


def _excluded(inequations: Sequence[Expr], at: dict[Basic, Basic],
              parameters: dict[Symbol, Set]) -> Optional[tuple[bool, dict[Symbol, Set]]]:
    """Whether the ``inequations`` (with the values ``at`` put in) hold
    anywhere, and the base sets of the integer ``parameters`` without the
    values at which one of them is zero; ``None`` when this is not decided
    (several parameters in one inequation, a progression of zeros)."""
    bases = dict(parameters)
    for e in inequations:
        written = as_expr(e._xreplace_evaluated(at))
        present = [p for p in bases if p in written.free_symbols]
        if not present:
            if written.free_symbols:
                return None
            from sympy_extras.solvers.solvers import zero_truth
            truth = zero_truth(written)
            if truth is True:
                return False, bases
            if truth is None:
                return None
            continue
        if len(present) != 1:
            return None
        p = present[0]
        zeros = _integer_solutions([written], {p: bases[p]})
        if zeros is None or any(set(rule) != {p} or rule[p].free_symbols or fresh for rule, fresh in zeros):
            return None
        values = [rule[p] for rule, _ in zeros]
        if values:
            bases[p] = complement(bases[p], finite_set(*values))
    return True, bases


def _by_splitting(equations: Sequence[Expr], symbols: Sequence[Symbol], dom: Set, condition: Boolean,
                  facts: Facts) -> Optional[tuple[Set, Set]]:
    """The solutions of a system which the chains and the substitution of
    polynomial equations do not solve (an equation is transcendental), by
    :func:`_split`: the set of the points, and the union of the images of
    the integers (the branches of a periodic inverse or of Lambert's
    function) and, for what stays unsolved, of the condition sets of the
    remaining equations with the values of the unknowns already solved
    for. The points are not yet under the ``condition`` of the system; the
    other sets are. ``None`` when nothing is solved.

    The system ``[4*y*(2*x + 2*exp(y) + 1)*exp(2*x), 4*x*exp(2*x) +
    4*y*exp(2*x + y) + 4*exp(2*x + y) + 1]`` of sympy/sympy#22413 has the
    points ``(LambertW(-exp(2)/2, n)/2 - 1, 0)`` and the solutions with
    ``x = -exp(y) - 1/2`` of an equation in ``y`` alone (SymPy's
    ``nonlinsolve`` returns ``(x, 0)`` and a free ``y``,
    sympy/sympy#31275 V276).
    """
    from sympy_extras.solvers.solvers import poles_as_zeros
    if not isinstance(dom, (ComplexesClass, RealsClass)):
        return None
    # (the zeros at the poles of a denominator are those of a numerator: 1/tan(u) is cot(u), whose factors
    # have the zeros of the cosine; -C1/tan(C1*C2) had the factor C1 alone)
    written = [poles_as_zeros(e, symbols) for e in equations]
    found = attempt(lambda: _split(written, list(symbols), dom, 0), settings.timeout, native=True)
    if found is None:
        return None
    branches: list[_Branch] = []
    for branch in found:
        # (the equations left in the integer parameters of a family alone: x = 2*n*pi of sin(x) = 0 in
        # cos(x/2) = 1 is cos(n*pi) = 1, n even; they were taken for nonzero constants, sympy/sympy#32176 SN3, SN4)
        expanded = _integer_branches(branch)
        if expanded is None:
            return None
        branches.extend(expanded)
    if branches and all(not branch.values for branch in branches):
        return None
    inside = true if isinstance(dom, ComplexesClass) else and_(*[_membership(v, dom) for v in symbols])
    required = and_(condition, inside)
    space = product_set(*[dom] * len(symbols))
    unknown = Tuple(*symbols)
    points: list[Tuple] = []
    pieces: list[Set] = []
    for branch in branches:
        point = Tuple(*[branch.values.get(v, v) for v in symbols])
        if _undefined_at(equations, symbols, point):
            # (a root of a factor at a pole of another one or of a denominator: C1 = 0 for -C1/tan(C1*C2),
            # where the equation is nan, made (0, C2) a solution)
            continue
        if branch.condition is not true and branch.parameters and not branch.condition.free_symbols & set(symbols):
            # (a family under a condition on the parameters alone, Ne(a, 0) for exp(x) = a)
            # (the memberships of the unknowns in the complex numbers hold for every point of the family)
            asked = and_(*[c for c in conjuncts(required)
                           if not (isinstance(c, Contains) and c.args[0] in symbols and c.args[1] == Complexes)])
            at: dict[Basic, Basic] = {v: value for v, value in zip(symbols, point.args)}
            met = _holds_at(asked, at, facts) if asked is not true else True
            if met is False:
                continue
            pieces.append(condition_set(unknown, branch.condition if met is True else and_(asked, branch.condition),
                                        image_set(Tuple(*branch.parameters), point, *branch.base_sets)))
        elif branch.condition is not true:
            if branch.parameters:
                return None
            solved = [eq(v, value) for v, value in branch.values.items()]
            pieces.append(condition_set(unknown, and_(required, branch.condition, *solved), space))
        elif branch.parameters:
            values: dict[Basic, Basic] = {v: value for v, value in zip(symbols, point.args)}
            holds = _holds_at(required, values, facts) if required is not true else True
            if holds is False:
                continue
            family = image_set(Tuple(*branch.parameters), point, *branch.base_sets)
            pieces.append(family if holds is True else condition_set(unknown, required, family))
        elif point not in points:
            points.append(point)
    return (point_set(*points) if points else EmptySet), (union(*pieces) if pieces else EmptySet)


def _undefined_at(equations: Sequence[Expr], symbols: Sequence[Symbol], point: Tuple) -> bool:
    """Whether an equation at the point (whose coordinates may have
    parameters and free unknowns) evaluates exactly to ``nan`` or to an
    infinity: the point is no solution."""
    values: dict[Basic, Basic] = {v: c for v, c in zip(symbols, point.args) if c != v}
    if not values:
        return False
    for e in equations:
        try:
            value = e._xreplace_evaluated(values)
        except (ArithmeticError, TypeError, ValueError):
            continue
        if isinstance(value, (ComplexInfinity, Infinity, NegativeInfinity, NaN)):
            return True
    return False


#: the most bases of rational powers which :func:`_by_radical_unknowns` makes unknowns
_MAX_RADICAL_UNKNOWNS = 4


def _by_radical_unknowns(equations: Sequence[Expr], symbols: Sequence[Symbol]) -> Optional[Set]:
    """The solutions over the complex numbers of a system of equations
    rational in the unknowns and in rational powers of rational functions
    of them (``sqrt(x) + sqrt(y) = 3``, ``sqrt(x) - sqrt(y) = 1``), with
    rational coefficients and finitely many solutions, the powers taking
    their principal values; ``None`` otherwise.

    Each base ``b_i = n_i/d_i`` gets an unknown ``u_i`` with ``d_i*u_i**q_i
    = n_i`` (``q_i`` the least common denominator of its exponents), and
    the polynomial system in the unknowns and the ``u_i`` is solved by
    regular chains: exactly, with all its solutions. A solution of it is
    one of the system where ``u_i`` is the principal root of ``b_i``: as
    ``u_i`` is one of the ``q_i`` roots, it is the principal one exactly
    when it is nearer to its reliable value
    (:func:`~sympy_extras._numeric.reliable_complex`, which refuses a
    value on a cut decided by a rounding error) than a quarter of the
    distance between two roots. A point where a base or a denominator of
    the system is zero (proved) is no solution; one at which a value is
    not decided leaves the system unsolved (``None``).
    """
    from sympy_extras._numeric import reliable_complex
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    unknowns = set(symbols)
    if not all(e.free_symbols <= unknowns for e in equations):
        return None
    roots: list[Pow] = []
    for e in equations:
        for p in e.atoms(Pow):
            if isinstance(p, Pow) and isinstance(p.exp, Rational) and not isinstance(p.exp, Integer) \
                    and isinstance(p.base, Expr) and p.base.free_symbols & unknowns and p not in roots:
                roots.append(p)
    if not roots:
        return None
    bases: list[Expr] = []
    indices: list[int] = []
    for p in roots:
        base = as_expr(p.base)
        if any(isinstance(a, Pow) and not isinstance(a.exp, Integer) for a in base.atoms(Pow)) \
                or base.is_rational_function(*symbols) is not True:
            return None
        q = p.exp.q if isinstance(p.exp, Rational) else 1
        if base in bases:
            indices[bases.index(base)] = math.lcm(indices[bases.index(base)], int(q))
        else:
            bases.append(base)
            indices.append(int(q))
    if len(bases) > _MAX_RADICAL_UNKNOWNS:
        return None
    variables: list[Symbol] = [Dummy('u%d' % i) for i in range(len(bases))]
    rule: dict[Basic, Basic] = {}
    for p in roots:
        i = bases.index(as_expr(p.base))
        k = as_expr(p.exp)*indices[i]
        if not isinstance(k, Integer):
            return None
        rule[p] = variables[i]**k
    system: list[Expr] = []
    denominators: list[Expr] = []
    for e in equations:
        top, bottom = fraction(together(as_expr(e._xreplace_evaluated(rule))))
        if top.has(*roots) or bottom.has(*roots):
            return None
        system.append(top)
        denominators.append(bottom)
    base_denominators: list[Expr] = []
    for base, u, q in zip(bases, variables, indices):
        n, d = fraction(together(base))
        system.append(as_expr(d*u**q - n))
        base_denominators.append(d)
    generators: list[Expr] = [*symbols, *variables]
    try:
        if any(Poly(e, *generators).domain not in ('ZZ', 'QQ') for e in system + denominators):
            return None
    except (BasePolynomialError, ValueError, TypeError):
        return None
    found = _by_regular_chains(system, list(symbols) + variables, False, True)
    if not isinstance(found, (PointSet, EmptySetClass)):
        return None
    digits = max(settings.precision, 30)
    kept: list[Tuple] = []
    for point in (found.points if isinstance(found, PointSet) else ()):
        values: dict[Basic, Basic] = {s: v for s, v in zip(list(symbols) + variables, point.args)}
        at = {s: v for s, v in values.items() if s in unknowns}
        verdicts: list[Optional[bool]] = []
        for d in base_denominators + [as_expr(b._xreplace_evaluated(values)) for b in denominators]:
            value = reliable_complex(as_expr(d._xreplace_evaluated(values)), digits)
            verdicts.append(None if value is None else value != 0)
        if any(v is False for v in verdicts):
            continue   # a pole
        if any(v is None for v in verdicts):
            return None
        principal = True
        for base, u, q in zip(bases, variables, indices):
            root = reliable_complex(as_expr(Pow(as_expr(base._xreplace_evaluated(at)), Rational(1, q))), digits)
            value = reliable_complex(as_expr(values[u]), digits)
            if root is None or value is None:
                return None
            # the roots of the base are root*w**j, two of them abs(root)*abs(1 - w) apart at least (all zero
            # where the base is: the bug dropped (0, 1) of sqrt(x) + y = 1, sqrt(y) + x = 1)
            if root != 0 and abs(value - root) >= abs(root)*abs(1 - complex(math.cos(2*math.pi/q),
                                                                             math.sin(2*math.pi/q)))/4:
                principal = False
                break
        if principal:
            projected = Tuple(*[values[s] for s in symbols])
            if projected not in kept:
                kept.append(projected)
    return point_set(*kept) if kept else EmptySet


def _nonlinsolve(equations: Sequence[Expr], symbols: Sequence[Symbol]) -> Optional[Set]:
    """The solutions of a system as SymPy's ``nonlinsolve`` gives them, a
    finite set of points with the unknowns it leaves free standing for
    themselves: the native port of SymPy's ``solve`` of a system
    (:func:`~sympy_extras.solvers.solvers.solve_system`, its substitution
    method), ``None`` when it does not solve it."""
    from sympy_extras.solvers.solvers import solve_system
    found = attempt(lambda: solve_system(list(equations), list(symbols)), settings.timeout, native=True)
    if found is None:
        return None
    points = [Tuple(*[solution.get(s, s) for s in symbols]) for solution in found]
    return point_set(*points) if points else EmptySet


def _informative(c: Boolean) -> bool:
    """Whether an assumption says more than the membership of a variable in
    the reals (every variable of a decomposition is real)."""
    return not (isinstance(c, Contains) and c.args[1] == Reals)


def _parametric(statements: Sequence[Boolean], symbols: Sequence[Symbol], facts: Facts,
                domain: Optional[Set]) -> Optional[Set]:
    """The solutions with the cases of the parameters (``cases=True``), or
    ``None`` when the system has no parameter, is not a conjunction of
    polynomial relations of the kind its domain allows, or the
    decomposition does not end in time."""
    relations: list[Boolean] = []
    for s in statements:
        relations.extend(conjuncts(normalize(s)))
    found_symbols: set[Symbol] = set()
    for c in relations:
        found_symbols |= c.free_symbols
    hypotheses = [c for c in facts.conjuncts if _informative(c)]
    for c in hypotheses:
        # (the parameters of the statements on the unknowns are parameters of the system: x > b beside
        # x**2 = a was left out of the cases, which gave both roots for every b)
        if c.free_symbols & set(symbols):
            found_symbols |= c.free_symbols
    parameters = _sorted_symbols(found_symbols - set(symbols))
    if not parameters:
        return None
    unknown: Basic = symbols[0] if len(symbols) == 1 else Tuple(*symbols)
    dom = _domain_set(facts, symbols, domain)
    pieces: list[Set] = []
    if dom == Reals or len(symbols) > 1 and isinstance(dom, _SETS_OF_NUMBERS) \
            and not any(isinstance(c, Eq) for c in relations):
        system = and_(*relations, *[c for c in hypotheses if c.free_symbols <= set(parameters) | set(symbols)
                                    and not _is_membership(c, parameters)])
        numbers: Optional[_Numbers] = None
        names = list(symbols)
        if len(symbols) > 1:
            numbers = _Numbers(symbols, conjuncts(system), facts)
            if not numbers.known:
                return None
            names, system = numbers.names, numbers.relations
            unknown = Tuple(*names)
        from sympy_extras.polys.cad.cylindrical import cylindrical_cases
        discussed = attempt(lambda: cylindrical_cases(system, parameters, names), settings.timeout, native=True)
        if discussed is None:
            return None
        for condition, found in discussed:
            pieces.append(_under(unknown, condition, found if numbers is None else numbers.met_with(found), facts))
        return union(*pieces) if pieces else EmptySet
    if not isinstance(dom, ComplexesClass) or not all(isinstance(c, (Eq, Ne)) for c in relations):
        return None
    equations = [as_expr(c.lhs - c.rhs) for c in relations if isinstance(c, Eq)]
    inequations = [as_expr(c.lhs - c.rhs) for c in relations if isinstance(c, Ne)]
    if not equations:
        return None
    from sympy_extras.solvers.parametric import parametric_cases
    found_cases = attempt(lambda: parametric_cases(equations, list(symbols), parameters, inequations),
                          settings.timeout, native=True)
    if found_cases is None:
        return None
    space: Set = Complexes if len(symbols) == 1 else product_set(*[Complexes] * len(symbols))
    for case in found_cases:
        if case.solutions is None:
            solutions: Set = condition_set(unknown, and_(*[eq(e, 0) for e in case.equations]), space)
        elif len(symbols) == 1:
            values = [as_expr(point.args[0]) for point in case.solutions.args if isinstance(point, Tuple)]
            solutions = space if symbols[0] in values else finite_set(*values)
        else:
            solutions = case.solutions
        pieces.append(_under(unknown, and_(case.condition, *[c for c in hypotheses if c.free_symbols & set(symbols)]),
                             solutions, facts))
    return union(*pieces) if pieces else EmptySet


def _under(unknown: Basic, condition: Boolean, solutions: Set, facts: Facts) -> Set:
    """The solutions of a case: nothing when the facts refute its
    condition, the solutions themselves when they prove it."""
    holds = _evaluate(normalize(condition), facts) if condition.free_symbols else None
    if condition == true or holds is True:
        return solutions
    if condition == false or holds is False:
        return EmptySet
    return condition_set(unknown, condition, solutions)


def _cylindrical(equations: Sequence[Expr], conditions: Sequence[Boolean], symbols: Sequence[Symbol],
                 facts: Facts) -> Optional[Set]:
    """The real solutions of a system of polynomial equations and
    inequalities with rational coefficients, from a cylindrical algebraic
    decomposition (:func:`~sympy_extras.polys.cad.cylindrical.cylindrical_set`): the
    isolated points, and a condition set which bounds the first unknown by
    numbers, the second by functions of the first, and so on. The
    parameters come before the unknowns, with what the assumptions say of
    them, and the condition bounds them first. The unknowns which are
    integers, positive, ... by their flags or by a statement are so in the
    solutions (:class:`_Numbers`). ``None`` when the system is
    not of this kind or the decomposition does not end in time."""
    from sympy_extras.polys.cad.cylindrical import cylindrical_formula, cylindrical_set
    numbers = _Numbers(symbols, [*[c for c in conditions if _informative(c)], *[eq(e, 0) for e in equations]], facts)
    if not numbers.known:
        return None
    system, names = numbers.relations, numbers.names
    parameters = _sorted_symbols(system.free_symbols - set(names))
    hypotheses = [c for c in facts.conjuncts if _informative(c) and c.free_symbols
                  and c.free_symbols <= set(parameters) and not _is_membership(c, parameters)]

    def decompose() -> Set:
        if not parameters:
            return _pinned_points(cylindrical_set(system, names), names)
        formula = cylindrical_formula(and_(system, *hypotheses), parameters + names)
        if formula == false:
            return EmptySet
        return condition_set(Tuple(*names), formula, product_set(*[Reals] * len(names)))

    found = attempt(decompose, settings.timeout, native=True)
    return None if found is None else numbers.met_with(found)


def _pinned_points(found: Set, names: Sequence[Symbol]) -> Set:
    """``found`` with the alternatives of its condition sets over the
    ``names`` which give every unknown a value (``Eq(x, 1) & Eq(y, 1) &
    Eq(z, 2 - y)``, the values of the later ones in terms of the earlier
    ones) written as points: the real solutions of ``x**2 + y**2 + z**2 =
    3``, ``x + y + z = 3``, ``x*y + y*z + z*x = 3`` were such a condition
    set, for the point ``(1, 1, 1)``."""
    if isinstance(found, SetUnion):
        return union(*[_pinned_points(part, names) for part in found.sets])
    if not isinstance(found, ConditionSet) or not isinstance(found.sym, Tuple) \
            or list(found.sym.args) != list(names):
        return found
    condition = found.condition
    alternatives = list(condition.args) if isinstance(condition, Or) else [condition]
    points: list[Tuple] = []
    rest: list[Boolean] = []
    for alternative in alternatives:
        point = _pinned_point(alternative, names) if isinstance(alternative, Boolean) else None
        if point is None:
            if isinstance(alternative, Boolean):
                rest.append(alternative)
        else:
            points.append(point)
    if not points:
        return found
    pinned = point_set(*points)
    return union(pinned, condition_set(found.sym, or_(*rest), found.base_set)) if rest else pinned


def _pinned_point(alternative: Boolean, names: Sequence[Symbol]) -> Optional[Tuple]:
    """The point which a conjunction of equations ``Eq(name, value)``
    gives the ``names``, each value in terms of the names already given,
    ``None`` for another formula."""
    given: dict[Symbol, Expr] = {}
    for c in conjuncts(alternative):
        if not isinstance(c, Eq):
            return None
        if isinstance(c.lhs, Symbol) and c.lhs in names and c.lhs not in given:
            given[c.lhs] = as_expr(c.rhs)
        elif isinstance(c.rhs, Symbol) and c.rhs in names and c.rhs not in given:
            given[c.rhs] = as_expr(c.lhs)
        else:
            return None
    if set(given) != set(names):
        return None
    values: dict[Basic, Basic] = {}
    while len(values) < len(names):
        ready = [n for n in names if n not in values and given[n].free_symbols <= set(values)]
        if not ready:
            return None
        for n in ready:
            values[n] = as_expr(given[n]._xreplace_evaluated(values))
    return Tuple(*[values[n] for n in names])


def _refuted(solutions: PointSet, equations: Sequence[Expr], symbols: Sequence[Symbol]) -> bool:
    """Whether a point of ``solutions`` clearly does not satisfy the
    equations: the residuals are evaluated numerically, at random rational
    values of the symbols left in the point."""
    rng = random.Random(0)

    def check() -> bool:
        for point in solutions.points:
            values: dict[Basic, Basic] = {s: v for s, v in zip(symbols, point.args)}
            for e in equations:
                residual = as_expr(e._xreplace_evaluated(values))
                free = _sorted_symbols(residual.free_symbols)
                for _ in range(2 if free else 1):
                    sample: dict[Basic, Basic] = {s: Rational(rng.randint(2, 40), rng.randint(2, 9)) for s in free}
                    terms = [as_expr(as_expr(term._xreplace_evaluated(values))._xreplace_evaluated(sample))
                             for term in e.expand().as_ordered_terms()]
                    scale = sum(abs(complex(term.evalf(15))) for term in terms)
                    if abs(complex(as_expr(residual._xreplace_evaluated(sample)).evalf(15))) > 1e-8 * (1 + scale):
                        return True
        return False

    try:
        return attempt(check, settings.timeout, native=True) is True
    except ZeroDivisionError:
        return False


def _by_regular_chains(equations: Sequence[Expr], symbols: Sequence[Symbol], real: bool,
                       isolated: bool) -> Optional[Set]:
    """The solutions of a polynomial system with rational coefficients and
    no parameter, from its triangular decomposition: the points of the
    chains without free variables, exactly, and for a chain with free
    variables whose polynomials have degree at most two in their main
    variables the families it parametrizes, the free variables standing for
    themselves as in ``nonlinsolve`` (not with ``isolated``: the systems
    with finitely many solutions only); ``None`` otherwise."""
    from sympy_extras.polys.polytools import Poly, cancel
    from sympy_extras.polys.regularchains import triangularize
    chains = attempt(lambda: triangularize(list(equations), *symbols), settings.timeout, native=True)
    if chains is None or (isolated and any(chain.dimension for chain in chains)):
        return None
    points: list[Tuple] = []
    for chain in chains:
        if chain.dimension == 0:
            solutions = chain.solutions
            found = attempt(lambda: solutions(real), settings.timeout, native=True)
            if found is None:
                return None
            points.extend(Tuple(*[solution[s] for s in symbols]) for solution in found)
            continue
        families: list[dict[Basic, Basic]] = [{}]
        for p, v in zip(chain.polys, chain.main_variables):
            poly = Poly(p, v)
            if poly.degree() > 2:
                return None
            extended: list[dict[Basic, Basic]] = []
            for family in families:
                coefficients = [as_expr(c._xreplace_evaluated(family)) for c in poly.all_coeffs()]
                if len(coefficients) == 2:
                    values = [cancel(-coefficients[1] / coefficients[0])]
                else:
                    a, b, c = coefficients
                    root = sqrt(cancel(b**2 - 4 * a * c))
                    values = [(-b - root) / (2 * a), (-b + root) / (2 * a)]
                for value in values:
                    longer = dict(family)
                    longer[v] = value
                    extended.append(longer)
            families = extended
        found_ = [Tuple(*[family.get(s, s) for s in symbols]) for family in families]
        candidates = point_set(*found_)
        if isinstance(candidates, PointSet) and _refuted(candidates, equations, symbols):
            return None
        points.extend(found_)
    return point_set(*points)


def _integer_linear_system(equations: Sequence[Expr], conditions: Sequence[Boolean],
                           symbols: Sequence[Symbol], facts: Facts) -> Optional[Set]:
    """The integer solutions of a linear system with integer coefficients
    (by the Hermite normal form), as a parametrised set; the minimal
    nonnegative solutions (Contejean–Devie) when the unknowns are known to
    be nonnegative and the solutions are finitely many. ``None`` when the
    system is not linear."""
    from sympy_extras.solvers.integers import _linear_system, linear_diophantine_system, minimal_nonnegative_solutions
    system = _linear_system(equations, symbols)
    if system is None:
        return None
    general = linear_diophantine_system(equations, symbols)
    if general is None:
        return EmptySet
    values, parameters = general
    # the memberships in the integers are satisfied by construction, the signs and the other flags of the
    # unknowns are not (k + m = 3 for a positive integer k had every integer k)
    numbers = _Numbers(symbols, conditions, facts)
    names = numbers.names
    condition = and_(numbers.relations, *numbers.others)
    if not parameters:
        point = Tuple(*values)
        holds = _holds_at(condition, {s: v for s, v in zip(names, values)}, facts)
        if holds is False:
            return EmptySet
        if holds is True:
            return point_set(point)
        return condition_set(Tuple(*names), condition, point_set(point))
    nonnegative = all(_evaluate(s >= 0, facts) is True for s in symbols)
    if nonnegative:
        A, b = system
        try:
            particular, homogeneous = minimal_nonnegative_solutions(A, b)
        except RuntimeError:
            particular, homogeneous = [], [[0]]
        if not homogeneous:
            points = [Tuple(*[Integer(c) for c in p]) for p in particular]
            kept = [p for p in points if _holds_at(condition, {s: v for s, v in zip(names, p.args)}, facts) is not False]
            return point_set(*kept) if kept else EmptySet
    # one base set per parameter (a product set for two parameters raised 'Incompatible signature')
    solutions = image_set(Tuple(*parameters), Tuple(*values), *[Integers] * len(parameters))
    if condition is true:
        return solutions
    return condition_set(Tuple(*names), condition, solutions)


@evaluating
def solve(equations: Union[Statement, Sequence[Statement]],
          symbols: Union[None, Symbol, Sequence[Symbol]] = None,
          assumptions: Assumptions = None, domain: Optional[Set] = None, cases: bool = False,
          domain_rule: Optional[DomainRule] = 'formula') -> Set:
    """Solve equations and inequalities under assumptions, the counterpart
    of Mathematica's ``Solve[eqns, vars, dom]`` with ``Assumptions``.

    Parameters
    ==========

    equations : expression, relation, Boolean combination, or a list of them
        An expression (or a ``Poly``, as in SymPy) is equated to zero.
        Inequalities and Boolean combinations are accepted for one
        unknown. Over the reals a relation holds only where its sides
        are defined, also when terms cancel in their difference
        (``1/x < 1 + 1/x`` excludes 0, ``tan(x) < oo`` the poles of
        ``tan``; :func:`~sympy_extras.solvers.domainrule.lost_conditions`).
    symbols : Symbol or list of Symbols, optional
        The unknowns; by default all the free symbols.
    assumptions : Boolean or list of Booleans, optional
        Assumptions on the unknowns and on the parameters, written as
        statements (see :mod:`sympy_extras.assumptions.facts`); the global
        assumptions of :mod:`sympy_extras.assumptions.context` are used as
        well.
    domain : Set, optional
        The set the unknowns belong to (``Reals``, ``Integers``, ...).
        Without it the unknowns are real when the assumptions say so and
        complex otherwise; an inequality in the unknown, being a statement
        between real numbers, makes it real (``solve(x**2 < 1, x)`` is
        ``Interval.open(-1, 1)``, as SymPy's ``solve`` has it), and the
        cases of a parameter which is not known to be real say that it is
        (``ConditionSet(x, Eq(im(a), 0) & (re(a) > 0),
        Interval.open(-sqrt(a), sqrt(a)))`` for ``x**2 < a``); the
        alternatives of a disjunction are solved one by one, those
        without an inequality over the complex numbers (``Union({I},
        Interval.open(1, oo))`` for ``(x > 1) | Eq(x, I)``).
    cases : bool
        Whether the values of the parameters are discussed, as
        Mathematica's ``Reduce`` does, for a system of polynomial
        relations with rational coefficients: the result is a union of
        sets ``ConditionSet(unknowns, condition on the parameters,
        solutions)``, one for each case (the values of the parameters with
        no solution are in none). Over the complex numbers, for equations
        and inequations, the cases are those of a triangular decomposition
        (:func:`~sympy_extras.solvers.parametric.parametric_cases`); over
        the reals (``domain=Reals``, the parameters are then real numbers
        too), with inequalities as well, those of a cylindrical
        decomposition with the parameters first
        (:func:`~sympy_extras.polys.cad.cylindrical.cylindrical_cases`). Without it
        the solutions are the generic ones: ``{b/a}`` for ``a*x = b``.
    domain_rule : 'formula' or 'branch'
        Where a Boolean combination over the reals (a domain in the reals,
        real unknowns or an inequality in an unknown) holds when one of
        its relations is undefined: a division by zero, a root of a
        negative number, the logarithm of a number which is not positive,
        a pole of ``tan``, ``asin`` outside ``[-1, 1]``
        (:func:`~sympy_extras.solvers.domainrule.defined_where`). With
        ``'formula'`` (the default, as Mathematica's ``Reduce`` over the
        reals) a point where a part of the formula is undefined is no
        solution: ``(1/x > 1) | (x**2 < 1)`` is ``Union(Interval.open(-1,
        0), Interval.open(0, 1))``. With ``'branch'`` each relation is
        taken on its own domain, false where it is undefined (and so is
        its negation): a disjunction keeps the point when another
        alternative holds, ``(sqrt(x) > 1) | (x < 0)`` is
        ``Union(Interval.open(-oo, 0), Interval.open(1, oo))`` (``(1,
        oo)`` with ``'formula'``). The two rules differ on disjunctions
        whose alternatives are defined on different sets only, which are
        solved alternative by alternative
        (:mod:`sympy_extras.solvers.domainrule`). ``None`` takes the
        formula as it is, for the callers which applied a rule already.

    Returns
    =======

    A set of :mod:`sympy_extras.sets`. For one unknown with polynomial
    equations and inequalities over the reals the solution set is computed
    exactly by cylindrical algebraic decomposition, as a union of
    intervals and points with algebraic endpoints. Otherwise the equations
    are solved (the rational ones over the complex numbers natively, the
    others by SymPy's ``solveset``, or ``nonlinsolve`` for systems) and the
    solutions are kept when the assumptions hold at them, dropped when
    they fail and collected in a
    :class:`~sympy_extras.sets.conditionset.ConditionSet` when this cannot
    be decided. Over the reals (``domain=Reals``, an unknown which the
    assumptions make real, or a symbol with the flag ``real=True`` alone)
    a solution with parameters is a real number for some values of them
    only: it comes under the exact condition where one root tells it
    (``ConditionSet(x, a >= 0, {-sqrt(a), sqrt(a)})`` for ``x**2 = a``),
    under the statement that it is real otherwise (a solution which is
    real at one value of a parameter only, where another solution gives
    it, is left out: the real solutions of ``x**3 = c**3`` are
    ``{c}``). As with SymPy's
    ``solve``, the finitely many solutions
    contradicting the flags of an unknown (``Symbol('k', integer=True)``)
    are dropped: ``pi*k = 1`` has no solution for an integer ``k``. The
    intervals are met with the set of numbers of the flags, of a
    statement or of the domain: ``Intersection(Integers,
    Interval.open(r, oo))`` for ``n > r`` and an integer ``n``. A
    solution of one unknown at which the flags are not decided comes
    under the condition that it has them (SymPy's ``solve`` keeps it for
    every value of the parameters): ``ConditionSet(q, Eq(im(a), 0) &
    (re(a) > 0), {sqrt(a)})`` for ``q**2 = a`` and a positive ``q``,
    ``ConditionSet(k, Contains(1/a, Integers), {1/a})`` for ``a*k = 1``
    and an integer ``k``, ``ConditionSet(p, Eq(im(a), 0) & (re(a) > 0) &
    Q.prime(sqrt(a)) & Contains(sqrt(a), Integers), {sqrt(a)})`` for
    ``p**2 = a`` and a prime ``p`` (the predicate is decided where the
    parameters are numbers); so are the points of a system, and the
    solutions at which the assumptions on the unknown given as
    statements are not decided (``solve(x**2 - a, x, x > 0)`` is
    ``ConditionSet(x, Eq(im(a), 0) & (re(a) > 0), {sqrt(a)})``, and
    with ``domain=Reals``, where the parameters are real numbers,
    ``ConditionSet(x, a > 0, {sqrt(a)})``). A solution of an equation
    with denominators comes under the condition that it is no root of
    them, where it is one at some values of the parameters
    (``ConditionSet(x, Ne(a, 1), {a})`` beside ``ConditionSet(x, Ne(a,
    -1), {-a})`` for ``(x**2 - a**2)/(x - 1) = 0``). An intersection of
    intervals with symbolic ends is written by cases on their order
    (``Abs(x) > a`` over the reals is ``Interval.open(a, oo)`` under
    ``a >= 0``, ``Interval(0, oo)`` under ``a < 0``, ...). The
    points of ``nonlinsolve`` are substituted back in the
    equations: a polynomial system with rational coefficients which they
    do not satisfy (``nonlinsolve`` leaves free an unknown it cannot solve
    for) is solved by a triangular decomposition into regular chains
    (:mod:`sympy_extras.polys.regularchains`), and another one is returned
    as a ``ConditionSet`` of its equations.

    Over the reals (``domain=Reals``, or real unknowns), a system of
    polynomial inequalities in several unknowns, with or without
    equations, and a system of equations with infinitely many solutions,
    are described cylindrically
    (:func:`~sympy_extras.polys.cad.cylindrical.cylindrical_set`): the points with
    algebraic coordinates as a finite set of points, and the rest as a
    ``ConditionSet`` whose condition bounds the first unknown by numbers,
    the second one by functions of the first, and so on. The parameters
    of the system are bounded before the unknowns, within what the
    assumptions say of them. Without a domain, the unknowns met in the
    inequalities of a system without equations are real numbers, as for
    one unknown and as in Mathematica's ``Solve`` (``solve([x > y, y >
    0], [x, y])`` is the set of ``domain=Reals``), where every parameter
    is real; another such system raises ``NotImplementedError``. A
    system of equations which no method solves is returned as a
    ``ConditionSet`` of its equations (docs/conventions.md,
    "Inequalities in several unknowns without a domain", "A system which
    no method solves").
    The unknowns which are integers, positive, ... by their flags, by a
    statement or by the domain are so in the solutions:
    ``ConditionSet((m, n), (m > 0) & (n > 0) & (m < 4) & (n < 4 - m),
    ProductSet(Integers, Integers))`` for ``m + n < 4`` with positive
    integers.

    A system of identities (``[True]``, ``[0]``) is solved by the product
    of the domain, one which is false by ``EmptySet``. A point with an
    infinite coordinate, or where an equation is undefined, is no
    solution (``[x**2 - 1, y - cot(pi*x)]`` has none). When a family of
    one equation (``x = k*pi``) is put into the others, the equations
    left in its integer parameters are solved over the integers
    (``cos(k*pi/2) = 1`` at ``k = 4*m``), and a slope in them gets its
    case (``y*(2*n*pi - 2*pi) = 0`` holds for every ``y`` at ``n = 1``);
    where they are not decided the system is left unsolved
    (docs/conventions.md, "Systems and single equations (SymPy #32176,
    group B)").

    A coefficient which is zero without being written ``0``
    (``(1 + I)**2 - 2*I``, ``sin(1)**2 + cos(1)**2 - 1``) is no coefficient:
    ``((1 + I)**2 - 2*I)*x = 1`` has no solution, and an equation left
    unsolved where this is not decided. Symbols which do not commute
    (``Symbol('X', commutative=False)``) raise ``NotImplementedError``
    (docs/conventions.md, "Coefficients which are zero without being
    written 0", "Symbols which do not commute, in the solvers").

    Only exact solutions are returned: ``solve`` never gives a decimal
    approximation of a root, and it may leave a problem unsolved (an
    exception, an unevaluated set) even when numerical solutions exist. The
    system ``2**x + 2**y = 3``, ``4**x + 9**y = 5`` has the exact solution
    ``(1, 0)`` and a second real one near ``(0.86599, 0.23561)`` with no
    known closed form, so it is not solved. Numerical roots are found with
    SymPy's ``nsolve`` or mpmath's ``findroot``
    (docs/conventions.md, "Only exact solutions").

    The integer solutions of a homogeneous quadratic equation in three
    unknowns (``2*x**2 + y**2 = 2*z**2``) are infinitely many unless 0 is
    the only one: they are written as a union of families ``k*(X(p, q),
    Y(p, q), Z(p, q))`` over every integers ``k, p, q``
    (:func:`~sympy_extras.solvers.conics.cone_families`).

    Examples
    ========

    >>> from sympy_extras.core import Eq, symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.sets import Integers, Reals
    >>> from sympy_extras.assumptions.solve import solve
    >>> x, y, a = symbols('x y a')
    >>> solve(x**2 - 2, x), solve(x**2 + 1, x)
    ({-sqrt(2), sqrt(2)}, {-I, I})
    >>> solve(x**2 - 2, x, x > 0)
    {sqrt(2)}
    >>> solve((x**2 - 2 > 0) & (x < 3), x, domain=Reals)
    Union(Interval.open(-oo, -sqrt(2)), Interval.open(sqrt(2), 3))
    >>> solve(x**2 - a, x, (x > 0) & (a > 0)), solve(a*x - 1, x, a > 0)
    ({sqrt(a)}, {1/a})
    >>> solve(exp(x) - 2, x, x > 1)
    EmptySet
    >>> solve([x**2 + y**2 - 1, x - y], [x, y], x > 0)
    {(sqrt(2)/2, sqrt(2)/2)}
    >>> solve(a*x - 1, x, cases=True)
    ConditionSet(x, Ne(a, 0), {1/a})
    >>> solve(Eq(3*x + 5*y, 22), [x, y], (x >= 0) & (y >= 0), domain=Integers)
    {(4, 2)}
    >>> from sympy_extras.core import sqrt
    >>> solve((1/x > 1) | (x**2 < 1), x, domain=Reals)
    Union(Interval.open(-1, 0), Interval.open(0, 1))
    >>> solve((1/x > 1) | (x**2 < 1), x, domain=Reals, domain_rule='branch')
    Interval.open(-1, 1)
    >>> solve((sqrt(x) > 1) | (x < 0), x, domain=Reals, domain_rule='branch')
    Union(Interval.open(-oo, 0), Interval.open(1, oo))
    >>> z = symbols('z')
    >>> solve(Eq(2*x**2 + y**2, 2*z**2), [x, y, z], domain=Integers)  # doctest: +NORMALIZE_WHITESPACE
    Union(ImageSet(Lambda((k, p, q), (k*(-p**2 + 2*q**2), 4*k*p*q, k*(p**2 + 2*q**2))), Integers, Integers, Integers),
          ImageSet(Lambda((k, p, q), (k*(p**2 - 2*q**2), 4*k*p*q, k*(p**2 + 2*q**2))), Integers, Integers, Integers))
    """
    found = _solve(equations, symbols, assumptions, domain, cases, domain_rule)
    if isinstance(domain, IntegersClass) and isinstance(found, ConditionSet) and not cases and assumptions is None \
            and isinstance(symbols, (list, tuple)) and len(symbols) > 1:
        # several unknowns over the integers: the strict relations with rational coefficients made non-strict,
        # whose real solutions may be bounded where those of the formula are not (solvers round, task IN)
        from sympy_extras.solvers.inequalities_integers import solve_over_integers, tightened_over_integers
        items = list(equations) if isinstance(equations, (list, tuple)) else [equations]
        relations = [item for item in items if isinstance(item, Boolean)]
        statements = and_(*relations)
        unknowns = [u for u in symbols if isinstance(u, Symbol)]
        tight = tightened_over_integers(statements, unknowns) \
            if len(unknowns) == len(symbols) and len(relations) == len(items) else None
        if tight is not None and tight != statements:
            better = solve_over_integers(statements, unknowns)
            if better is not None:
                found = better
    from sympy_extras.solvers.inequalities_integers import integer_points
    # bounded sets of integers listed, unbounded ones with closed integer ends
    return _finite_bases_enumerated(integer_points(found))


#: the most integers of a bounded base set over which a ConditionSet is enumerated
_MAX_ENUMERATED = 1000


def _finite_bases_enumerated(found: Set) -> Set:
    """``found`` with each ``ConditionSet`` of one unknown over a bounded
    set of integers (``Intersection(Integers, Interval(2, 100))``) replaced
    by the integers of the set at which its condition is true, when it is
    decided true or false at every one: the integer solutions of
    ``Mod(2*s + 3, s - 3) = 0`` for ``2 <= s <= 100`` are ``{2, 4, 6, 12}``
    (sympy/sympy#26632; ``s = 3``, where the modulus is ``0``, is no
    solution: the equation is undefined there). A condition which is
    undecided at one of them (an undefined function) leaves the set as it
    is."""
    if isinstance(found, SetUnion):
        parts = [_finite_bases_enumerated(part) for part in found.sets]
        return union(*parts) if any(a is not b for a, b in zip(parts, found.sets)) else found
    if not isinstance(found, ConditionSet) or not isinstance(found.args[0], Symbol):
        return found
    unknown = found.args[0]
    base = found.base_set
    pieces = list(base.sets) if isinstance(base, Intersection) else [base]
    bounds = [piece for piece in pieces if isinstance(piece, Interval)]
    if not any(isinstance(piece, IntegersClass) for piece in pieces) or len(bounds) + 1 != len(pieces) or not bounds:
        return found
    starts = [b.start for b in bounds]
    ends = [b.end for b in bounds]
    if not all(isinstance(e, Rational) for e in starts + ends):
        return found
    first = max(math.ceil(Fraction(e.p, e.q)) for e in starts if isinstance(e, Rational))
    last = min(math.floor(Fraction(e.p, e.q)) for e in ends if isinstance(e, Rational))
    if last - first > _MAX_ENUMERATED:
        return found
    members: list[Expr] = []
    for value in range(first, last + 1):
        point = Integer(value)
        inside = base.contains(point)
        if inside is false:
            continue
        if inside is not true:
            return found
        try:
            holds = found.condition.subs(unknown, point)
        except ZeroDivisionError:
            continue  # undefined there (Mod(9, 0)): no solution
        if holds is true:
            members.append(point)
        elif holds is not false:
            return found
    return finite_set(*members)


def _solve(equations: Union[Statement, Sequence[Statement]],
           symbols: Union[None, Symbol, Sequence[Symbol]] = None,
           assumptions: Assumptions = None, domain: Optional[Set] = None, cases: bool = False,
           domain_rule: Optional[DomainRule] = 'formula') -> Set:
    """:func:`solve` before the bounded integer bases are enumerated."""
    items: list[Statement] = [equations] if isinstance(equations, (Basic, bool, Poly)) else list(equations)
    statements = [_as_statement(item) for item in items]
    all_symbols: set[Symbol] = set()
    for s in statements:
        all_symbols |= s.free_symbols
    if symbols is None:
        unknowns = _sorted_symbols(all_symbols)
    elif isinstance(symbols, Symbol):
        unknowns = [symbols]
    else:
        unknowns = list(symbols)
    if not unknowns:
        raise ValueError("no unknown to solve for")
    if any(u.is_commutative is False for u in unknowns) or any(
            isinstance(item, Basic) and any(s.is_commutative is False for s in item.free_symbols) for item in items):
        # (the products of non-commutative symbols were taken for numbers: A*X*B = 1 had no solution,
        # sympy/sympy#32176 SL8)
        raise NotImplementedError("symbols which do not commute are not supported")
    digits = _float_digits(statements)
    if digits is not None:
        # a float is the rational number it stores (the policy of the matrices): the exact statements
        # are solved, the numbers of the solutions are written as floats. The float roots were refuted
        # by the rounding error they leave in the equation: y**2 = 2.0 had no solution
        # (sympy/sympy#31275 V254)
        exact = [to_boolean(_without_floats(s)) for s in statements]
        return _as_set(_with_floats(solve(exact, unknowns, assumptions, domain, cases, domain_rule), digits))
    try:
        facts = _facts(assumptions, domain, all_symbols | set(unknowns))
    except ValueError:
        return EmptySet
    listed = _integer_points_of_ellipse(statements, unknowns, domain, assumptions)
    if listed is None:
        listed = _integer_points_of_cone(statements, unknowns, domain, assumptions)
    if listed is None:
        listed = _diophantine_set(statements, unknowns, domain, facts)
    if listed is not None:
        return _respecting_flags(listed, unknowns, facts)
    pieces = _pieces_by_domain_rule(statements, unknowns, facts, domain, domain_rule)
    if pieces is not None:
        # (the alternatives of a disjunction one by one, each read the same way by every solving path)
        return union(*[solve(piece, unknowns, assumptions, domain, cases, domain_rule=None) for piece in pieces])
    if any(u.is_finite is False for u in unknowns):
        # a solution is a number (the unknown was refused by the sets: TypeError)
        return EmptySet
    if len(unknowns) == 1 and (cases or domain is not None or all(s in facts.real for s in all_symbols)):
        # (with a parameter which is not known to be real and no domain, the cases of a real parameter come
        # first, _inequality_over_the_reals)
        in_numbers = _inequality_in_a_set_of_numbers(_conjunction(statements), unknowns[0], facts, cases)
        if in_numbers is not None:
            return _respecting_flags(in_numbers, unknowns, facts)
    if cases:
        discussed = _parametric(statements, unknowns, facts, domain)
        if discussed is not None:
            return _respecting_flags(discussed, unknowns, facts)
    if len(unknowns) == 1:
        x = unknowns[0]
        formula = _conjunction(statements)
        if formula is true and x in facts.real and any(
                isinstance(c, Relational) and x in c.free_symbols for c in facts.conjuncts):
            # (an identity: the real numbers at which the statements hold, solved as a formula)
            return _respecting_flags(_whole_region(x, facts.conjuncts, domain), unknowns, facts)
        if domain is None:
            over_reals = _inequality_over_the_reals(formula, x, facts, statements, assumptions)
            if over_reals is not None:
                return over_reals
            # (the alternatives of the statements as they are, where they have some: the normal form clears
            # the denominators, which keeps the sign of a relation between real numbers only, and the
            # alternative x/(x - a) + 1/2 < 0 of a disjunction, cleared, had the solution re(a)/2 at the values
            # of a which are not real)
            written = and_(*statements)
            by_disjuncts = _by_disjuncts(written if written.has(Or) else formula, x, facts, assumptions)
            if by_disjuncts is not None:
                return by_disjuncts
        apart = _conditions_on_the_parameters(formula, x)
        if apart is not None:
            rest = apart[1]
            for c in conjuncts(apart[0]):
                # (at the value which the condition gives a parameter)
                pinned = _pinned_value(c)
                if pinned is not None:
                    rest = to_boolean(rest.subs(pinned[0], pinned[1]))
            inner = solve(rest, x, _with_statements(assumptions, [apart[0]]), domain, domain_rule=None)
            return _joined(x, _tidied(apart[0], facts), inner, facts)
        bounded = _equations_under_inequalities(formula, x, facts, domain)
        if bounded is not None:
            return solve(bounded[0], x, _with_statements(assumptions, bounded[1]), domain, domain_rule=None)
        by_cases = _vanishing_leading_coefficient(formula, x, facts, domain)
        if by_cases is not None:
            return _respecting_flags(by_cases, unknowns, facts)
        if isinstance(formula, Or) and any(_coefficient_which_may_vanish(c, x, facts, domain) is not None
                                           for d in formula.args if isinstance(d, Boolean) for c in conjuncts(d)):
            # (the alternatives one by one: the candidates of all of them together were the generic ones,
            # {-2, 0} for Eq(a*x, 0) | Eq(x + 2, 0) over the reals, without the case a = 0)
            return union(*[solve(d, x, assumptions, domain, domain_rule=None)
                           for d in formula.args if isinstance(d, Boolean)])
        generic = _univariate(formula, x, facts, domain)
        if isinstance(_domain_set(facts, [x], domain), RealsClass):
            generic = _narrowed_to_domain(generic, x)
        return _respecting_flags(_with_pinned_cases(formula, x, facts, domain, generic), unknowns, facts)
    if domain is None and _real_by_their_inequalities(statements, unknowns, facts):
        # (inequalities in several unknowns raised NotImplementedError without a domain: an inequality is a
        # statement between real numbers, and the unknowns met in the inequalities are real, as for one unknown
        # and as Mathematica's Solve has it)
        return solve(list(statements), unknowns, assumptions, Reals, cases, domain_rule=None)
    return _respecting_flags(_multivariate(statements, unknowns, facts, domain), unknowns, facts)


def _real_by_their_inequalities(statements: Sequence[Boolean], unknowns: Sequence[Symbol], facts: Facts) -> bool:
    """Whether a system in several unknowns, without equations, is one of
    inequalities in real numbers: each unknown is met in an inequality
    (outside ``re``, ``im``, ``Abs``, ``arg`` and ``conjugate``, see
    :func:`_makes_real`), which the domain of the facts does not make real
    already, and each parameter is real by its flags or the facts."""
    formula = _conjunction(statements)
    if formula.atoms(Eq) or not formula.atoms(Gt, Ge, Lt, Le):
        return False
    if not isinstance(_domain_set(facts, unknowns, None), ComplexesClass):
        return False
    if not all(_makes_real(formula, u) for u in unknowns):
        return False
    parameters = formula.free_symbols - set(unknowns)
    return all(p.is_real is True or p in facts.real for p in parameters)


#: the largest number of values of the first unknown which are tried by :func:`_integer_points_of_ellipse`
_ELLIPSE_COLUMNS = 10000


def _integer_points_of_ellipse(statements: Sequence[Boolean], unknowns: Sequence[Symbol], domain: Optional[Set],
                               assumptions: Assumptions) -> Optional[Set]:
    """The points with integer coordinates of the ellipse ``a*x**2 +
    b*x*y + c*y**2 + d*x + e*y + f = 0`` with rational coefficients and
    ``b**2 < 4*a*c``, which are finitely many: ``x`` runs over the
    integers where the discriminant in ``y`` is not negative
    (``x**2 + y**2 + 3*x = 5``, sympy/sympy#31275 V235, was left as a
    condition). ``None`` for another problem."""
    if len(statements) != 1 or len(unknowns) != 2 or assumptions is not None:
        return None
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import Poly
    [equation] = statements
    x, y = unknowns
    if not isinstance(equation, Eq) or equation.free_symbols != {x, y}:
        return None
    if domain is None:
        if x.is_integer is not True or y.is_integer is not True:
            return None
    elif domain != Integers:
        return None
    try:
        p = Poly(equation.lhs - equation.rhs, x, y)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    values: dict[tuple[int, ...], Fraction] = {}
    for monomial, coefficient in p.terms():
        if sum(monomial) > 2 or not isinstance(coefficient, Rational):
            return None
        values[tuple(monomial)] = coefficient.as_fraction()
    scale = math.lcm(*[v.denominator for v in values.values()])
    a, b, c, d, e, f = (int(values.get(m, Fraction(0))*scale) for m in
                        ((2, 0), (1, 1), (0, 2), (1, 0), (0, 1), (0, 0)))
    if b*b >= 4*a*c:
        return None
    # the discriminant in y, -A*x**2 + 2*B*x + C >= 0 with A > 0
    A, B, C = 4*a*c - b*b, b*e - 2*c*d, e*e - 4*c*f
    inside = B*B + A*C
    if inside < 0:
        return EmptySet
    half = math.isqrt(inside) + 1
    low, high = (B - half)//A, (B + half)//A + 1
    if high - low > _ELLIPSE_COLUMNS:
        return None
    points: list[Tuple] = []
    for u in range(low, high + 1):
        discriminant = -A*u*u + 2*B*u + C
        if discriminant < 0:
            continue
        s = math.isqrt(discriminant)
        if s*s != discriminant:
            continue
        for numerator in sorted({-(b*u + e) - s, -(b*u + e) + s}):
            if numerator % (2*c) == 0:
                points.append(Tuple(Integer(u), Integer(numerator//(2*c))))
    return point_set(*points) if points else EmptySet


def _integer_points_of_cone(statements: Sequence[Boolean], unknowns: Sequence[Symbol], domain: Optional[Set],
                            assumptions: Assumptions) -> Optional[Set]:
    """The integer solutions of a homogeneous quadratic equation in three
    unknowns with rational coefficients, ``2*x**2 + y**2 = 2*z**2``
    (sympy/sympy#31275 V236, left as a condition), as a union of
    parametrised families ``k*(X(p, q), Y(p, q), Z(p, q))`` over every
    integers ``k, p, q`` (:func:`~sympy_extras.solvers.conics.cone_families`):
    ``{(0, 0, 0)}`` when it is the only one. ``None`` for another problem."""
    if len(statements) != 1 or len(unknowns) != 3 or assumptions is not None:
        return None
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import Poly
    from sympy_extras.solvers.conics import cone_families
    [equation] = statements
    if not isinstance(equation, Eq) or not equation.free_symbols <= set(unknowns):
        return None
    if domain is None:
        if any(u.is_integer is not True for u in unknowns):
            return None
    elif domain != Integers:
        return None
    try:
        p = Poly(equation.lhs - equation.rhs, *unknowns)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    values: dict[tuple[int, ...], Fraction] = {}
    for monomial, coefficient in p.terms():
        if sum(monomial) != 2 or not isinstance(coefficient, Rational):
            return None
        values[tuple(monomial)] = coefficient.as_fraction()
    if not values:
        return None
    scale = math.lcm(*[v.denominator for v in values.values()])
    a, b, c, d, e, f = (int(values.get(m, Fraction(0))*scale) for m in
                        ((2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)))
    families = cone_families((a, b, c, d, e, f))
    if families is None:
        return None
    if not families:
        return point_set(Tuple(Integer(0), Integer(0), Integer(0)))
    taken = {u.name for u in unknowns}
    names = ('k', 'p', 'q') if not taken & {'k', 'p', 'q'} else ('t0', 't1', 't2')
    k, P, Q = (Symbol(name, integer=True) for name in names)

    def written(g: tuple[int, int, int]) -> Expr:
        return add(mul(Integer(g[0]), P**2), mul(Integer(g[1]), P, Q), mul(Integer(g[2]), Q**2))

    return union(*[image_set(Tuple(k, P, Q), Tuple(*[mul(k, written(g)) for g in family]), Integers, Integers,
                             Integers) for family in families])


def _diophantine_set(statements: Sequence[Boolean], unknowns: Sequence[Symbol], domain: Optional[Set],
                     facts: Facts) -> Optional[Set]:
    """The solutions of a system of polynomial equations and inequalities
    with rational coefficients in two unknowns or more which are integers
    (by the domain ``Integers``, ``Naturals`` or ``Naturals0``, or by their
    flags and the assumptions), by
    :func:`~sympy_extras.solvers.diophantine_systems.diophantine_system`:
    the points as a finite set, the families as images of the integers,
    those on which the inequalities are not resolved under them (a
    ``ConditionSet``); linear equations with parameters in the right-hand
    sides by cases on the parameters
    (:func:`~sympy_extras.solvers.diophantine_systems.linear_system_cases`).
    ``None`` for another problem, one which is not solved, or linear
    equations alone without parameters (:func:`_integer_linear_system`)."""
    # task DD: the integer and natural domains of the systems which diophantine_systems solves
    from sympy_extras.solvers import diophantine_systems as ds
    if len(unknowns) < 2:
        return None
    constraints: list[Boolean] = []
    if domain is None:
        if not all(u in facts.integer for u in unknowns):
            return None
    elif not isinstance(domain, (IntegersClass, NaturalsClass, Naturals0Class)):
        return None
    for c in facts.conjuncts:
        if not c.free_symbols & set(unknowns):
            continue
        if isinstance(c, Contains) and c.args[0] in unknowns:
            element, of = as_expr(c.args[0]), c.args[1]
            if isinstance(of, NaturalsClass):
                constraints.append(element >= 1)
            elif isinstance(of, Naturals0Class):
                constraints.append(element >= 0)
            elif not isinstance(of, IntegersClass):
                return None
        elif isinstance(c, (Eq, Ne, Lt, Le, Gt, Ge)) and c.free_symbols <= set(unknowns):
            constraints.append(c)
        else:
            return None
    items: list[Boolean] = []
    for s in statements:
        items.extend(conjuncts(normalize(s)))
    if not all(isinstance(c, (Eq, Ne, Lt, Le, Gt, Ge)) for c in items):
        return None
    parameters = set().union(*[c.free_symbols for c in items]) - set(unknowns)
    linear = all(isinstance(c, Eq) and _linear_in(as_expr(c.lhs - c.rhs), unknowns) for c in items)
    if parameters:
        if constraints or not linear:
            return None
        known = {s for s in facts.integer if isinstance(s, Symbol)}
        found = attempt(lambda: ds.linear_system_cases(items, unknowns, sorted(known, key=str)), _half_timeout(),
                        native=True)
        if found is None:
            return None
        # (the conditions say that the parameters known to be integers are integers: dropped)
        cases: list[Set] = []
        for condition, families in found:
            kept = and_(*[c for c in conjuncts(condition) if not (isinstance(c, Contains) and c.args[0] in known
                                                                    and isinstance(c.args[1], IntegersClass))])
            # (a family which is not exact: its points at which the unknowns are integers)
            integral = and_(*[Contains(u, Integers) for u in unknowns])
            cases.append(condition_set(Tuple(*unknowns), kept, ds.families_as_set(families, unknowns, integral)))
        return union(*cases)
    if linear and not constraints:
        return None
    system = items + constraints
    solved = attempt(lambda: ds.diophantine_system(system, unknowns), _half_timeout(), native=True)
    if solved is None:
        return None
    if any(not f.exact and list(f.values) == list(f.parameters) for f in solved):
        # (inequalities alone on all the unknowns: the cylindrical description says more)
        return None
    return ds.families_as_set(solved, unknowns, ds.statements_condition(system, unknowns))


def _half_timeout() -> Optional[float]:
    """Half the time limit of the settings: what the Diophantine methods
    may take before the other paths of :func:`solve`."""
    return None if settings.timeout is None else settings.timeout/2


def _linear_in(e: Expr, unknowns: Sequence[Symbol]) -> bool:
    """Whether ``e`` is a polynomial of degree at most one in the unknowns."""
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import Poly
    try:
        return Poly(e, *unknowns).total_degree() <= 1
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return False


def _defined_set(condition: Boolean, x: Symbol) -> Set:
    """A set of real numbers outside which ``condition`` is undefined, so
    false (:func:`~sympy_extras.solvers.domainrule.defined_where`): the
    intersection of the sets of the members of a conjunction, the union of
    those of a disjunction, for a relation the real numbers at which the
    conditions in ``x`` alone and polynomial hold (the others are not
    used: the set may be larger than the domain)."""
    from sympy_extras.solvers.domainrule import defined_where
    if isinstance(condition, Not):
        inner = condition.args[0]
        return _defined_set(inner, x) if isinstance(inner, Boolean) else Reals
    if isinstance(condition, (And, Or)):
        parts = [_defined_set(arg, x) for arg in condition.args if isinstance(arg, Boolean)]
        return intersection(*parts) if isinstance(condition, And) else union(*parts)
    if not isinstance(condition, Relational):
        return Reals
    found: Set = Reals
    for side in (condition.lhs, condition.rhs):
        for c in defined_where(as_expr(side), {x}):
            polynomial = to_polynomial(c, {x}) if c.free_symbols == {x} else None
            if polynomial is not None:
                found = intersection(found, _solution_set(polynomial, x))
    return found


def _narrowed_to_domain(result: Set, x: Symbol) -> Set:
    """The condition sets of a set of real solutions with their base sets
    met with the real numbers at which their conditions are defined
    (:func:`_defined_set`): a relation is false where it is undefined, by
    either domain rule. ``ConditionSet(x, -sqrt(x + 2) + ... < 0,
    Interval.open(-oo, -3))`` stood where ``sqrt(x + 2)`` is not real."""
    if isinstance(result, SetUnion):
        return union(*[_narrowed_to_domain(_as_set(part), x) for part in result.args])
    if not isinstance(result, ConditionSet) or result.sym != x:
        return result
    condition, base = result.condition, result.base_set
    defined = attempt(lambda: _defined_set(condition, x), settings.timeout, native=True)
    if defined is None or isinstance(defined, RealsClass):
        return result
    return condition_set(x, condition, intersection(base, defined))


def _pieces_by_domain_rule(statements: Sequence[Boolean], unknowns: Sequence[Symbol], facts: Facts,
                           domain: Optional[Set], rule: Optional[DomainRule]) -> Optional[list[Boolean]]:
    """The conjunctions to solve one by one for the domain rule
    (:func:`~sympy_extras.solvers.domainrule.pieces_by_domain_rule`), for
    statements over the reals: a domain in the reals (the parameters are
    then real numbers too), real unknowns, or an inequality in an
    unknown; ``None`` otherwise, or when the statements are read the same
    way by both rules."""
    check_domain_rule(rule)
    if rule is None:
        return None
    formula = and_(*statements)
    # (a single relation when terms with conditions of definition cancelled in its difference, or a side is
    # infinite: 1/x < 1 + 1/x was all the real numbers, tan(x) < oo too, sympy/sympy#32063 IT2)
    if formula.free_symbols == set() or not isinstance(formula, (And, Or, Not, Xor, Implies, Equivalent, ITE, Ne)) \
            and not (isinstance(formula, Relational) and lost_conditions(formula, set(unknowns))):
        return None
    real: set[Symbol] = set(unknowns) | {s for s in facts.real if isinstance(s, Symbol)}
    if domain is not None:
        if domain.is_subset(Reals) is not True:
            return None
        real |= {s for s in formula.free_symbols if isinstance(s, Symbol)}
    elif not all(u in facts.real for u in unknowns) and not any(
            isinstance(a, (Lt, Le, Gt, Ge)) and any(u in a.free_symbols for u in unknowns)
            for a in formula.atoms(Lt, Le, Gt, Ge)):
        return None
    real |= {s for s in formula.free_symbols if isinstance(s, Symbol) and s.is_extended_real is True}
    return pieces_by_domain_rule(formula, rule, real)


def _conjunction(statements: Sequence[Boolean]) -> Boolean:
    """The statements as one formula in normal form, a formula between
    numbers as its truth value (``Eq(0, 0)`` for ``Eq(0*n, 0)``)."""
    formula = normalize(and_(*statements))
    return formula if formula.free_symbols else to_boolean(formula.doit())


def _makes_real(formula: Boolean, x: Symbol) -> bool:
    """Whether a formula holds at real values of ``x`` only: an
    inequality in which ``x`` is met outside ``re``, ``im``, ``Abs``,
    ``arg`` and ``conjugate`` (an inequality is a statement between real
    numbers), a conjunction with such a member, a disjunction of such
    members."""
    if isinstance(formula, (Gt, Ge, Lt, Le)):
        return x in _real_variables(formula)
    if isinstance(formula, And):
        return any(isinstance(c, Boolean) and _makes_real(c, x) for c in formula.args)
    if isinstance(formula, Or):
        return all(isinstance(c, Boolean) and _makes_real(c, x) for c in formula.args)
    return False


#: the sets of numbers a membership of the unknown in which is applied to the real solutions of an inequality
_SETS_OF_NUMBERS = (IntegersClass, NaturalsClass, Naturals0Class, RationalsClass)


def _is_higher_binomial(formula: Eq, x: Symbol) -> bool:
    """Whether the equation is ``k*x**n + c = 0`` with ``n >= 3`` and a
    parameter."""
    from sympy_extras.solvers.transcendental import _coefficients
    coefficients = _coefficients(as_expr(formula.lhs - formula.rhs), x)
    return coefficients is not None and len(formula.free_symbols) > 1 and max(coefficients, default=0) >= 3 \
        and len(set(coefficients) - {0}) == 1


def _is_membership(c: Boolean, symbols: Sequence[Symbol]) -> bool:
    """Whether a statement is the membership of one of the symbols in a
    set of numbers (``Integers``, ...)."""
    return isinstance(c, Contains) and c.args[0] in symbols and isinstance(c.args[1], _SETS_OF_NUMBERS)


def _statements_of_flags(flags: dict[str, bool],
                         unknown: Symbol) -> Optional[tuple[list[Boolean], list[Set], list[Boolean]]]:
    """What the flags of a real unknown say of the symbol ``unknown``,
    which has none: the signs (inequalities with zero), the sets of
    numbers it is in, and the other statements (``Contains(x/2,
    Integers)``, ``Q.prime(x)``). ``None`` when a flag is no statement."""
    number = Dummy(unknown.name, real=True)
    signs: list[Boolean] = []
    sets: list[Set] = []
    others: list[Boolean] = []
    for name in sorted(flags):
        statement = _flag_statement(number, name, flags[name])
        if statement is None:
            return None
        for c in conjuncts(to_boolean(statement._xreplace_evaluated({number: unknown}))):
            if c is true:
                continue
            if isinstance(c, (Gt, Ge, Lt, Le, Ne)):
                signs.append(c)
            elif isinstance(c, Contains) and c.args[0] == unknown and isinstance(c.args[1], Set):
                sets.append(c.args[1])
            else:
                others.append(c)
    return signs, sets, others


class _Numbers:
    """The unknowns of a system which are integers, rational numbers,
    positive, ... by their flags, by a statement or by the domain.

    A relation forgets a flag: ``p > 0`` is true of a positive symbol, and
    the solutions of ``p + q < 1`` for positive ``p`` and ``q`` were
    ``q < 1 - p`` over all the real numbers, those of ``m + n < 4`` for
    integers all the real points. The relations are written on ``names``,
    symbols without the flags, with the signs which the flags state, and
    the solutions are met with the sets of numbers. ``known`` is ``False``
    when a flag is no statement on a real number."""

    def __init__(self, symbols: Sequence[Symbol], conditions: Sequence[Boolean], facts: Facts) -> None:
        present = set(symbols).union(*[c.free_symbols for c in conditions])
        self.names: Final[list[Symbol]] = []
        self.known: bool = True
        #: the statements of the flags which are neither signs nor memberships
        self.others: Final[list[Boolean]] = []
        #: the memberships said by statements and by the domain, and the set of numbers of each unknown
        self.stated: Final[list[Boolean]] = []
        self.sets: Final[list[Set]] = []
        signs: list[Boolean] = []
        memberships: list[Boolean] = []
        rule: dict[Basic, Basic] = {}
        for x in symbols:
            flags = {name: value for name, value in _independent_flags(x).items()
                     if name not in ('real', 'extended_real')} if x.is_real is True else {}
            name = Symbol(x.name) if flags else x
            while any(s.name == name.name for s in present if s != x) or name in self.names:
                # (the decomposition takes two symbols of one name for one: m + n < m' for an integer m and
                # a parameter m' was n < 0)
                name = Symbol(name.name + '_')
            if name != x:
                rule[x] = name
            found = _statements_of_flags(flags, name)
            if found is None:
                self.known = False
                found = ([], [], [])
            signs.extend(found[0])
            self.others.extend(found[2])
            region: Set = Reals
            for s in found[1]:
                region = s if isinstance(region, RealsClass) else _intersect(region, s)
            stated = [c.args[1] for c in facts.conjuncts if _is_membership(c, [x])]
            for member_of in stated:
                if not isinstance(member_of, Set):
                    continue
                self.stated.append(Contains(name, member_of))
                region = member_of if isinstance(region, RealsClass) else _intersect(region, member_of)
                if isinstance(member_of, NaturalsClass):
                    signs.append(name > 0)
                elif isinstance(member_of, Naturals0Class):
                    signs.append(name >= 0)
            if not isinstance(region, RealsClass):
                memberships.append(Contains(name, region))
            self.names.append(name)
            self.sets.append(region)
        #: the conditions and the signs, without the memberships in the sets of numbers
        self.relations: Final[Boolean] = and_(*[to_boolean(c._xreplace_evaluated(rule)) if rule else c
                                                for c in conditions if _informative(c) and not _is_membership(c, symbols)],
                                              *signs)
        #: all that is known of the unknowns
        self.condition: Final[Boolean] = and_(self.relations, *memberships, *self.others)

    def met_with(self, solutions: Set) -> Set:
        """The solutions of the ``relations`` over the reals at which the
        unknowns are in their sets of numbers. The flags are asked of the
        isolated points afterwards (:func:`_respecting_flags`)."""
        if isinstance(solutions, SetUnion):
            return union(*[self.met_with(_as_set(part)) for part in solutions.sets])
        if isinstance(solutions, PointSet):
            return condition_set(Tuple(*self.names), and_(*self.stated), solutions)
        if isinstance(solutions, ConditionSet) and isinstance(solutions.base_set, PointSet):
            return condition_set(solutions.sym, and_(solutions.condition, *self.stated), solutions.base_set)
        if isinstance(solutions, ConditionSet):
            return condition_set(solutions.sym, and_(solutions.condition, *self.others), product_set(*self.sets))
        if isinstance(solutions, EmptySetClass):
            return solutions
        # the whole space
        return condition_set(Tuple(*self.names), and_(*self.others), product_set(*self.sets))


def _inequality_in_a_set_of_numbers(formula: Boolean, x: Symbol, facts: Facts, cases: bool) -> Optional[Set]:
    """The solutions of a formula with an inequality or an inequation in
    an unknown which is an integer, a rational number, positive, ... by
    its flags, by a statement or by the domain: the solutions over the
    reals, under the signs which the flags state, met with the set of
    numbers (``Intersection(Integers, Interval.open(r, oo))`` for ``n >
    r``), each interval and each case of the parameters apart. The flags
    which are no such set (even, prime, irrational) are the condition of
    a condition set, whose bound symbol has none. ``None`` for another
    formula, or an unknown of which nothing of the kind is known.

    The flags were not read here: ``solve(n**2 < 9, n)`` was
    ``Interval.open(-3, 3)`` for an integer ``n``, ``solve(p > r, p)``
    was ``Interval.open(r, oo)`` for a positive ``p`` (with negative
    numbers for a negative ``r``), and ``solve(p**2 > r, p)`` was a
    ``TypeError``; with ``domain=Integers`` an inequality with a
    parameter was left as it was."""
    if x not in facts.real and x.is_real is not True:
        return None
    # (so are the integer roots of an equation of which the real roots are solved by cases: those of
    # a*x**3 + a*x + a came under Cardano's formulas, after 25 s)
    # (and those of a binomial: x**3 = 2*a had the three complex cube roots, each under the condition that
    # it is an integer, which was not decided at a = -4)
    by_cases = cases or isinstance(formula, Eq) and (
        not _by_simple_roots(as_expr(formula.lhs - formula.rhs), x) or _is_higher_binomial(formula, x))
    if formula is not true and not by_cases \
            and not any(x in atom.free_symbols for atom in formula.atoms(Gt, Ge, Lt, Le, Ne)):
        return None
    memberships = [c for c in facts.conjuncts
                   if isinstance(c, Contains) and c.args[0] == x and isinstance(c.args[1], _SETS_OF_NUMBERS)]
    flags = {name: value for name, value in _independent_flags(x).items() if name not in ('real', 'extended_real')} \
        if x.is_real is not False else {}
    if not memberships and not flags:
        return None
    unknown = Dummy(x.name)
    stated = _statements_of_flags(flags, unknown)
    if stated is None:
        return None
    signs, of_flags, others = stated
    sets: list[Set] = [c.args[1] for c in memberships if isinstance(c.args[1], Set)] + of_flags
    rule: dict[Basic, Basic] = {x: unknown}
    # (the membership in the reals is the domain of what follows: at the stand-in it is (-oo < x) & (x < oo),
    # which the decomposition refused)
    statements = [to_boolean(c._xreplace_evaluated(rule)) for c in facts.conjuncts
                  if c not in memberships and c != Contains(x, Reals)]
    of_unknown = to_boolean(formula._xreplace_evaluated(rule))
    if isinstance(formula, Eq) and not cases and not _is_higher_binomial(formula, x):
        # (where the decomposition takes too long Cardano's formulas stay, asked to be integers: asking first
        # where they are real took more than 200 s for b**2*x**3 - b + x**2 + x*(1 - a))
        on_unknown = [c for c in statements + signs if unknown in c.free_symbols]
        decomposed = _by_decomposition(of_unknown, and_(*on_unknown), unknown,
                                       _facts(and_(*[c for c in statements if unknown not in c.free_symbols]), Reals,
                                              of_unknown.free_symbols.union(*[c.free_symbols for c in on_unknown])))
        if decomposed is None:
            return None
        real: Set = decomposed
    else:
        real = solve(of_unknown, unknown, statements + signs, Reals, cases, domain_rule=None)
    found = _met_with(real, unknown, [s for i, s in enumerate(sets) if s not in sets[:i]], and_(*others), facts)
    # (the bound symbol of a condition on the unknown has no flags: Contains(n/2, Integers) is true of an even n)
    return _with_bound_symbol(found, unknown, x, x if not flags else Symbol(x.name))


def _met_with(solutions: Set, x: Symbol, sets: Sequence[Set], condition: Boolean, facts: Facts) -> Set:
    """The solutions which are in each of the ``sets`` of numbers and
    satisfy the ``condition`` on them, part by part, the candidates of
    the finite sets by :func:`_filter_finite` (the flags are asked of
    them afterwards, :func:`_respecting_flags`)."""
    if isinstance(solutions, EmptySetClass):
        return solutions
    if isinstance(solutions, SetUnion):
        return union(*[_met_with(_as_set(part), x, sets, condition, facts) for part in solutions.sets])
    if isinstance(solutions, ConditionSet) and solutions.sym == x:
        inner = _met_with(solutions.base_set, x, sets, condition, facts)
        if x in solutions.condition.free_symbols:
            return condition_set(x, solutions.condition, inner)
        return _under_condition(x, solutions.condition, inner)
    if isinstance(solutions, FiniteSet):
        memberships: list[Boolean] = []
        for s in sets:
            memberships.append(Contains(x, Integers if isinstance(s, (NaturalsClass, Naturals0Class)) else s))
            if isinstance(s, NaturalsClass):
                memberships.append(x > 0)
            elif isinstance(s, Naturals0Class):
                memberships.append(x >= 0)
        return _filter_finite(list(solutions.elements), x, and_(*memberships), facts) if memberships else solutions
    met = solutions
    for s in sets:
        if isinstance(met, Interval) and met.start.is_infinite is True and met.end.is_infinite is True:
            met = Reals
        if not isinstance(s, RationalsClass) and isinstance(met, Interval) and _without_integers(met):
            return EmptySet
        met = s if isinstance(met, RealsClass) else _intersect(met, s)
    return condition_set(x, condition, met)


def _without_integers(region: Interval) -> bool:
    """Whether no integer is in an interval between two numbers which is
    known to be short."""
    if region.start.free_symbols or region.end.free_symbols:
        return False
    bounds = _integer_bounds(region.start, region.end)
    if bounds is None or bounds[1] - bounds[0] > 4:
        return False
    return all(_membership_truth(Integer(n), region) is False for n in range(bounds[0], bounds[1] + 1))


def _with_bound_symbol(solutions: Set, stand_in: Dummy, x: Symbol, plain: Symbol) -> Set:
    """The set with the unknown ``x`` in the place of its stand-in, and
    ``plain`` in the condition sets whose condition has the unknown."""
    if isinstance(solutions, SetUnion):
        return union(*[_with_bound_symbol(_as_set(part), stand_in, x, plain) for part in solutions.sets])
    if isinstance(solutions, ConditionSet) and solutions.sym == stand_in:
        inner = _with_bound_symbol(solutions.base_set, stand_in, x, plain)
        symbol = plain if stand_in in solutions.condition.free_symbols else x
        if inner.contains(symbol) is false:
            # (no element has the flags of the unknown)
            return EmptySet
        return condition_set(symbol, to_boolean(solutions.condition._xreplace_evaluated({stand_in: symbol})), inner)
    return _as_set(solutions._xreplace_evaluated({stand_in: x})) if solutions.has(stand_in) else solutions


def _with_statements(assumptions: Assumptions, statements: Sequence[Boolean]) -> list[BooleanLike]:
    """The assumptions with more statements, as a list."""
    items: list[BooleanLike] = []
    if isinstance(assumptions, (Boolean, bool)):
        items.append(assumptions)
    elif assumptions is not None:
        items.extend(assumptions)
    items.extend(statements)
    return items


def _conditions_on_the_parameters(formula: Boolean, x: Symbol) -> Optional[tuple[Boolean, Boolean]]:
    """The members of a conjunction which are relations free of the
    unknown, and the rest of it: the first are a condition on the
    parameters under which the rest is solved (``solve(Eq(r, 0) & (x**2
    < s), x, domain=Reals)`` was ``ConditionSet(x, Eq(r, 0) & (x**2 <
    s), Reals)``). ``None`` for another formula."""
    if not isinstance(formula, And):
        return None
    free = [c for c in formula.args if isinstance(c, Relational) and x not in c.free_symbols]
    if not free or len(free) == len(formula.args):
        return None
    return and_(*free), and_(*[c for c in formula.args if c not in free])


def _equations_under_inequalities(formula: Boolean, x: Symbol, facts: Facts,
                                  domain: Optional[Set]) -> Optional[tuple[Boolean, list[Boolean]]]:
    """The equations and the inequalities of a conjunction of both in a
    real unknown, with a parameter: the equations are solved with the
    inequalities for statements on the unknown, which gives each
    solution under the condition on the parameters at which it satisfies
    them. ``solve(Eq(x**2, 4) & (x > r), x, domain=Reals)`` was
    ``Intersection({-2, 2}, Interval.open(r, oo))`` and is ``{-2}``
    under ``r < -2`` beside ``{2}`` under ``r < 2``. ``None`` for
    another formula."""
    if not isinstance(formula, And) or not isinstance(_domain_set(facts, [x], domain), RealsClass):
        return None
    if not formula.free_symbols - {x}:
        return None
    equations = [c for c in formula.args if isinstance(c, Eq) and x in c.free_symbols]
    inequalities: list[Boolean] = [c for c in formula.args if isinstance(c, (Gt, Ge, Lt, Le)) and x in c.free_symbols]
    if not equations or not inequalities:
        return None
    rest = [c for c in formula.args if c not in inequalities]
    return and_(*rest), inequalities


#: the largest number of disjuncts of a formula which is solved disjunct by disjunct
_MAX_DISJUNCTS = 16


def _by_disjuncts(formula: Boolean, x: Symbol, facts: Facts, assumptions: Assumptions) -> Optional[Set]:
    """The solutions of a formula with a disjunction in which some
    alternatives only make the unknown real (an inequality in it), where
    no domain is given: the union of the solutions of the alternatives of
    its disjunctive normal form, each over the reals where it has an
    inequality in the unknown and over the complex numbers otherwise.
    ``solve((x > 1) | Eq(x, 0), x)`` was ``Union(ConditionSet(x, x > 1,
    Complexes), {0})`` and is ``Union(Interval.open(1, oo), {0})``;
    ``solve((x > 1) | Eq(x, I), x)`` raised ``TypeError`` (the union
    asked the condition ``x > 1`` at ``I``) and is the ray beside
    ``{I}``. ``None`` for a formula without such a disjunction, or for
    an unknown which the facts make real."""
    if x in facts.real or not any(isinstance(atom, (Gt, Ge, Lt, Le)) and x in _real_variables(atom)
                                  for atom in formula.atoms(Relational)):
        return None
    if not formula.has(Or):
        return None
    from sympy_extras.logic.boolalg import to_dnf
    alternatives = to_dnf(formula)
    if not isinstance(alternatives, Or) or len(alternatives.args) > _MAX_DISJUNCTS:
        return None
    return union(*[solve(alternative, x, assumptions, domain_rule=None) for alternative in alternatives.args])


def _inequality_over_the_reals(formula: Boolean, x: Symbol, facts: Facts, statements: Sequence[Boolean],
                               assumptions: Assumptions) -> Optional[Set]:
    """The solutions of an inequality in an unknown for which no domain
    is given: an inequality is a statement between real numbers, and its
    solutions are real numbers, as for SymPy's ``solve`` (``(-1 < x) &
    (x < 1)`` for ``x**2 - 1 < 0``, which was ``ConditionSet(x, x**2 - 1
    < 0, Complexes)`` here). They are those which ``domain=Reals``
    gives. With parameters which are not known to be real, the cases of
    ``domain=Reals`` are those of real parameters, and say so: each
    comes under ``Eq(im(a), 0)``, its inequalities written on ``re(a)``
    (no value of the parameter makes an error of the core of them). At
    the other values of the parameters the inequality holds at the real
    ``x`` at which its two sides differ by a real number: for one
    relation ``A(x) + a*B(x) op 0`` linear in one such parameter, with
    real ``A`` and ``B``, these are the solutions of ``B(x) = 0`` with
    ``A(x) op 0`` (none for ``x**2 - a < 0``, ``0`` for ``a*x < 1``);
    for another formula they are left as a ``ConditionSet`` of the
    formula under the statement that a parameter is not real. ``None``
    when the formula does not make the unknown real, or when the
    unknown and the parameters are real by the facts already."""
    if not _makes_real(formula, x):
        return None
    parameters = _sorted_symbols(formula.free_symbols - {x})
    unreal = [p for p in parameters if p not in facts.real and p.is_real is not True]
    if any(p.is_real is False for p in unreal) or (x in facts.real and not unreal):
        return None
    real = solve(list(statements), x, assumptions, Reals, domain_rule=None)
    if not unreal:
        return real
    pieces: list[Set] = []
    for member in (real.sets if isinstance(real, SetUnion) else (real,)):
        part = _as_set(member)
        if isinstance(part, EmptySetClass):
            continue
        where: Boolean = true
        if isinstance(part, ConditionSet) and part.sym == x:
            where, part = part.condition, part.base_set
        pieces.append(condition_set(x, _for_real_parameters(where, unreal), part))
    # the statements as they are: the normal form clears the denominators, which keeps the sign of a relation
    # between real numbers only (the bug: x/(x - a) + 1/2 < 0, cleared into (2*x - 2*a)*(3*x - a) < 0, had
    # the solution re(a)/2 at the values of a which are not real, where the left-hand side is not real)
    pieces.append(_at_unreal_parameters(and_(*statements), x, facts, unreal, assumptions))
    return union(*pieces)


def _for_real_parameters(condition: Boolean, unreal: Sequence[Symbol]) -> Boolean:
    """A condition written for real parameters as a condition on
    parameters which are not known to be real: with ``Eq(im(a), 0)`` for
    each (but beside an equation ``Eq(a, value)`` with a real value),
    its inequalities written on ``re(a)``."""
    on_parts: dict[Basic, Basic] = {p: Re(p) for p in unreal}
    rule: dict[Basic, Basic] = {}
    for atom in condition.atoms(Relational):
        if isinstance(atom, (Gt, Ge, Lt, Le)) and atom.free_symbols & set(unreal):
            rule[atom] = atom._xreplace_evaluated(on_parts)
    written = to_boolean(condition._xreplace_evaluated(rule)) if rule else condition
    pinned = {c.lhs for c in conjuncts(condition) if isinstance(c, Eq) and isinstance(c.lhs, Symbol)
              and not c.rhs.free_symbols and c.rhs.is_real is True}
    return and_(*[eq(Im(p), 0) for p in unreal if p not in pinned], written)


def _at_unreal_parameters(formula: Boolean, x: Symbol, facts: Facts, unreal: Sequence[Symbol],
                          assumptions: Assumptions) -> Set:
    """The real solutions of an inequality at the values of its
    parameters which are not real numbers (see
    :func:`_inequality_over_the_reals`)."""
    from sympy_extras.solvers.transcendental import _coefficients
    not_real = to_boolean(Ne(Im(unreal[0]), 0)) if len(unreal) == 1 else \
        to_boolean(Not(and_(*[eq(Im(p), 0) for p in unreal])))
    if len(unreal) == 1 and isinstance(formula, (Gt, Ge, Lt, Le)):
        parameter = unreal[0]
        coefficients = _coefficients(as_expr(formula.lhs - formula.rhs), parameter)
        if coefficients is not None and not set(coefficients) - {0, 1}:
            free_part, factor = coefficients.get(0, Integer(0)), coefficients.get(1, Integer(0))
            as_real: dict[Basic, Basic] = {s: Dummy(s.name, real=True)
                                           for s in _sorted_symbols(formula.free_symbols - {parameter})
                                           if s == x or s in facts.real}
            if all(as_expr(e._xreplace_evaluated(as_real)).is_real is True for e in (free_part, factor)):
                # the imaginary part of the difference of the sides is im(a)*B(x)
                relation = to_boolean(formula._evaluated((free_part, Integer(0))))
                inner = solve(and_(eq(factor, 0), relation), x, assumptions, Reals, domain_rule=None)
                return _joined(x, not_real, inner, facts)
    if not any(c.free_symbols & set(unreal) for c in facts.conjuncts):
        pieces: list[Set] = []
        for position in range(len(unreal)):
            # (within the time limit, the formula itself otherwise: the cubic equation between the real and
            # imaginary parts for (x - a**2)*(x - 1)*(x - a**2 + 1) > 0 asked its conditions for minutes)
            piece = attempt(partial(_with_complex_parameters, formula, x, facts, unreal, position, assumptions),
                            settings.timeout, native=True)
            if piece is None:
                break
            pieces.append(piece)
        else:
            return union(*pieces)
    return condition_set(x, and_(not_real, formula), solve(true, x, assumptions, Reals, domain_rule=None))


def _part_real_where_defined(part: Expr) -> bool:
    """Whether a real or imaginary part written on real symbols is a real
    number wherever it is defined: no ``re``, ``im`` or ``I`` left in it,
    and real, or a rational function of its symbols, all real, whose
    values are real away from the zeros of its denominator (the
    parts of ``a/x`` at ``a = u + I*v``, ``u/x`` and ``v/x``, are not
    real at ``x = 0``, where ``a/x`` is undefined and a relation with it
    false)."""
    if part.has(Re) or part.has(Im) or part.has(I):
        return False
    if part.is_real is True:
        return True
    symbols = _sorted_symbols({s for s in part.free_symbols if isinstance(s, Symbol)})
    return len(symbols) == len(part.free_symbols) and all(s.is_real is True for s in symbols) \
        and part.is_rational_function(*symbols)


def _with_complex_parameters(formula: Boolean, x: Symbol, facts: Facts, unreal: Sequence[Symbol], position: int,
                             assumptions: Assumptions) -> Optional[Set]:
    """The real solutions of a formula at the values of its parameters
    at which the parameter ``unreal[position]`` is not a real number and
    those before it are (the cases exclude each other, and cover the
    values at which one parameter is not real). The parameters which may
    not be real are written ``u + I*v`` with real ``u`` and ``v``: an
    inequality ``d op 0`` between real numbers holds where ``im(d) = 0``
    and ``re(d) op 0``, an equation where both parts vanish, and the
    formula in the real unknown and the real parameters ``u``, ``v`` is
    solved over the reals under ``v != 0`` for the parameter of the
    case; the answer is written back on ``re`` and ``im`` of the
    parameters. ``b > a*x`` with ``im(a) != 0`` holds at ``x =
    im(b)/im(a)`` where ``re(b) - re(a)*im(b)/im(a) > 0``, and at no
    ``x`` where ``a`` is real and ``b`` is not. ``None`` when a side is
    not written on real and imaginary parts so, or when the formula
    written so is not solved."""
    from sympy_extras.core.function import expand
    real_parts: dict[Symbol, Dummy] = {p: Dummy('re_' + p.name, real=True) for p in unreal}
    # (the imaginary part of the parameter of the case is not zero: the squared modulus of a denominator
    # x - a is then positive, and the parts of x/(x - a) + 1/2 are real numbers)
    imaginary_parts: dict[Symbol, Dummy] = {
        p: Dummy('im_' + p.name, real=True, nonzero=True) if p == unreal[position] else Dummy('im_' + p.name, real=True)
        for p in unreal[position:]}
    rule: dict[Basic, Basic] = {}
    back: dict[Basic, Basic] = {}
    for index, p in enumerate(unreal):
        rule[p] = real_parts[p] if index < position else real_parts[p] + I*imaginary_parts[p]
    for symbol in _sorted_symbols(formula.free_symbols - set(unreal)):
        if symbol.is_real is not True:
            if symbol != x and symbol not in facts.real:
                return None
            stand_in = Dummy(symbol.name, real=True)
            rule[symbol] = stand_in
            back[stand_in] = symbol
    written: dict[Basic, Basic] = {}
    zero = Integer(0)
    for atom in formula.atoms(Relational):
        if not isinstance(atom, Relational):
            continue
        difference = expand(as_expr(as_expr(atom.lhs - atom.rhs)._xreplace_evaluated(rule)))
        re_part, im_part = difference.as_real_imag()
        if not all(_part_real_where_defined(part) for part in (re_part, im_part)):
            return None
        re_part, im_part = as_expr(re_part._xreplace_evaluated(back)), as_expr(im_part._xreplace_evaluated(back))
        if isinstance(atom, (Gt, Ge, Lt, Le)):
            written[atom] = and_(eq(im_part, 0), to_boolean(atom._evaluated((re_part, zero))))
        elif isinstance(atom, Eq):
            written[atom] = and_(eq(re_part, 0), eq(im_part, 0))
        elif isinstance(atom, Ne):
            written[atom] = to_boolean(Not(and_(eq(re_part, 0), eq(im_part, 0))).doit())
        else:
            return None
    parameter = unreal[position]
    in_parts = to_boolean(formula._xreplace_evaluated(written))
    inner = solve(in_parts, x, _with_statements(assumptions, [to_boolean(Ne(imaginary_parts[parameter], 0))]), Reals,
                  domain_rule=None)
    on_parameters: dict[Basic, Basic] = {}
    for index, p in enumerate(unreal):
        on_parameters[real_parts[p]] = p if index < position else Re(p)
        if index >= position:
            on_parameters[imaginary_parts[p]] = Im(p)
    not_real = to_boolean(Ne(Im(parameter), 0))
    pieces: list[Set] = []
    for member in (inner.sets if isinstance(inner, SetUnion) else (inner,)):
        part = _as_set(member)
        if isinstance(part, EmptySetClass):
            continue
        where: Boolean = true
        if isinstance(part, ConditionSet) and part.sym == x:
            where, part = part.condition, part.base_set
        if x in where.free_symbols or any(isinstance(c, ConditionSet) for c in part.atoms(ConditionSet)):
            return None
        where = to_boolean(where._xreplace_evaluated(on_parameters))
        part = _as_set(part._xreplace_evaluated(on_parameters))
        pieces.append(condition_set(x, and_(not_real, _for_real_parameters(where, unreal[:position])), part))
    return union(*pieces)


def _pinned_parameter(leading: Expr) -> Optional[tuple[Symbol, Expr]]:
    """The parameter and its value where a coefficient vanishes, for a
    coefficient which is linear in one parameter with numbers for
    coefficients (``(a, 0)`` for ``2*a``, ``(r, 1)`` for ``r - 1``);
    ``None`` for another coefficient."""
    from sympy_extras.solvers.transcendental import _coefficients
    symbols = [symbol for symbol in leading.free_symbols if isinstance(symbol, Symbol)]
    if len(symbols) != 1 or len(leading.free_symbols) != 1:
        return None
    parameter = symbols[0]
    coefficients = _coefficients(leading, parameter)
    if coefficients is None or set(coefficients) - {0, 1} or 1 not in coefficients:
        return None
    slope, constant = coefficients[1], coefficients.get(0, Integer(0))
    if slope.free_symbols or constant.free_symbols or slope.is_zero is not False:
        return None
    return parameter, -constant/slope


def _whole_region(x: Symbol, statements: Sequence[Boolean], domain: Optional[Set]) -> Set:
    """The real ``x`` at which the statements on it hold (the solutions
    of an equation which is ``0 = 0`` at a value of the parameters)."""
    on_x = [c for c in statements
            if x in c.free_symbols and not (isinstance(c, Contains) and c.args[0] == x and c.args[1] == Reals)]
    if not on_x and not set(x.given_assumptions) - {'real', 'commutative'}:
        return Reals
    return solve(and_(*on_x), x, [c for c in statements if x not in c.free_symbols], Reals if domain is None else domain,
                 domain_rule=None)


def _where_nonzero(x: Symbol, leading: Expr, solutions: Set, facts: Facts) -> Set:
    """The solutions written with the leading coefficient in a
    denominator, under the condition that it is not zero, where their
    own conditions do not say it (``a*b > 0`` for ``b/a`` under ``x >
    0`` does)."""
    if isinstance(solutions, SetUnion):
        return union(*[_where_nonzero(x, leading, _as_set(part), facts) for part in solutions.sets])
    if isinstance(solutions, EmptySetClass):
        return solutions
    nonzero = to_boolean(Ne(leading, 0))
    if isinstance(solutions, ConditionSet) and solutions.sym == x and x not in solutions.condition.free_symbols:
        said: list[Boolean] = []
        for c in conjuncts(solutions.condition):
            # (Ne(2*a, 0), which the roots of a quadratic carry, is Ne(a, 0))
            if isinstance(c, Ne) and c.rhs == 0 and not as_expr(c.lhs/leading).free_symbols:
                continue
            said.append(c)
        rest = and_(*said)
        known = [c for c in facts.conjuncts if x not in c.free_symbols]
        implied = rest is not true and _implied(nonzero, rest, known)
        return _joined(x, rest if implied else and_(nonzero, rest), solutions.base_set, facts)
    return condition_set(x, nonzero, solutions)


def _without_elements(solutions: Set, listed: Sequence[Expr], x: Symbol) -> Set:
    """A set of solutions by cases without the elements ``listed`` in
    its finite sets (they are solutions under no condition, written
    apart)."""
    if isinstance(solutions, FiniteSet):
        return finite_set(*[e for e in solutions.elements if e not in listed])
    if isinstance(solutions, SetUnion):
        return union(*[_without_elements(_as_set(part), listed, x) for part in solutions.sets])
    if isinstance(solutions, ConditionSet) and solutions.sym == x and x not in solutions.condition.free_symbols:
        return condition_set(x, solutions.condition, _without_elements(solutions.base_set, listed, x))
    return solutions


def _excluded_values(solutions: Set, x: Symbol) -> list[tuple[Symbol, Expr]]:
    """The values of a parameter which the conditions of the solutions
    exclude, ``Ne(2*a, 0)`` as ``(a, 0)``: the conditions ``Ne(c, 0)``
    for an expression ``c`` linear in one parameter
    (:func:`_pinned_parameter`)."""
    found: list[tuple[Symbol, Expr]] = []
    parts = solutions.sets if isinstance(solutions, SetUnion) else (solutions,)
    for part in parts:
        if not (isinstance(part, ConditionSet) and part.sym == x and x not in part.condition.free_symbols):
            continue
        for c in conjuncts(part.condition):
            if isinstance(c, Ne) and c.rhs == 0:
                pinned = _pinned_parameter(as_expr(c.lhs))
                if pinned is not None and pinned not in found:
                    found.append(pinned)
    return found


def _definitions_at(formula: Boolean, x: Symbol, parameter: Symbol, value: Expr) -> Optional[list[Boolean]]:
    """The conditions of definition in ``x`` alone of the sides of an
    equation at a real value of a parameter, taken before the value is
    put in, where a factor which vanishes there removes the term:
    ``a*sqrt(x) = 0`` is ``0 = 0`` at ``a = 0``, and ``sqrt(x)`` is still
    not real at a negative ``x`` there (every real number was a
    solution, against the rule of the terms which cancel in a relation,
    docs/conventions.md). ``None`` when a side is undefined at that value
    for every ``x`` (``log(a)`` at ``a = 0``); ``[]`` for a value which is
    not known real. Only the conditions with ``x`` are kept, the other
    parameters in them taken real."""
    from sympy_extras.solvers.domainrule import defined_where
    if not isinstance(formula, Relational) or value.is_real is not True:
        return []
    stand_in = Dummy('p', real=True)
    found: list[Boolean] = []
    for side in (formula.lhs, formula.rhs):
        if not isinstance(side, Expr):
            continue
        standing = as_expr(side.xreplace({parameter: stand_in}))
        # (the other parameters taken real, as the generic solutions over the reals take them: log(x - b) at x > b)
        real = {s for s in standing.free_symbols if isinstance(s, Symbol)} | {x, stand_in}
        for c in defined_where(standing, real):
            at = to_boolean(c.subs(stand_in, value))
            if at is false:
                return None
            if at is not true and x in at.free_symbols and at not in found:
                found.append(at)
    return found


def _with_pinned_cases(formula: Boolean, x: Symbol, facts: Facts, domain: Optional[Set], generic: Set) -> Set:
    """The real solutions of an equation with the cases of the values of
    a parameter which the conditions of the generic solutions exclude
    (:func:`_excluded_values`): there the equation is solved again, as
    :func:`_vanishing_leading_coefficient` does for a polynomial.
    ``solve(a*exp(x) + b*exp(-x) - c, x, domain=Reals)`` had the roots
    of the quadratic in ``exp(x)`` under ``Ne(2*a, 0)`` alone, and no
    solution at ``a = 0``, where ``log(b/c)`` is one when ``b/c > 0``."""
    if not isinstance(formula, Eq) or not isinstance(_domain_set(facts, [x], domain), RealsClass) \
            or set(x.given_assumptions) - {'real', 'commutative'}:
        return generic
    pins = _excluded_values(generic, x)
    if not pins:
        return generic
    pieces: list[Set] = [generic]
    for parameter, value in pins:
        if parameter == x:
            continue
        statements = [to_boolean(c.subs(parameter, value)) for c in facts.conjuncts]
        if any(c is false for c in statements):
            continue
        statements = [c for c in statements if c is not true]
        definitions = _definitions_at(formula, x, parameter, value)
        if definitions is None:
            continue
        statements.extend(c for c in definitions if c not in statements)
        lower = normalize(to_boolean(formula.subs(parameter, value)))
        if lower is false:
            continue
        where = eq(parameter, value)
        if x not in lower.free_symbols:
            pieces.append(_joined(x, _tidied(and_(where, lower), facts), _whole_region(x, statements, domain), facts))
        else:
            pieces.append(_joined(x, _tidied(where, facts), solve(lower, x, statements, domain, domain_rule=None), facts))
    return union(*pieces)


def _coefficient_which_may_vanish(formula: Boolean, x: Symbol, facts: Facts,
                                  domain: Optional[Set]) -> Optional[tuple[dict[int, Expr], int, Expr]]:
    """The coefficients of a polynomial equation in ``x`` over the reals
    or a set of real numbers, its degree and its leading coefficient (up
    to the sign), where this is zero at some values of the parameters;
    ``None`` otherwise."""
    from sympy_extras.solvers.transcendental import _coefficients
    if not isinstance(_domain_set(facts, [x], domain), (RealsClass,) + _SETS_OF_NUMBERS) \
            or not isinstance(formula, Eq):
        return None
    coefficients = _coefficients(as_expr(formula.lhs - formula.rhs), x)
    if not coefficients or max(coefficients) < 1:
        return None
    degree = max(coefficients)
    leading = coefficients[degree]
    if not leading.free_symbols or leading.is_zero is False or x in leading.free_symbols \
            or any(not isinstance(symbol, Symbol) for symbol in leading.free_symbols):
        return None
    if leading.could_extract_minus_sign():
        leading = -leading
    nonzero = normalize(to_boolean(Ne(leading, 0)))
    if nonzero is true or _evaluate(nonzero, facts) is True:
        return None
    return coefficients, degree, leading


def _vanishing_leading_coefficient(formula: Boolean, x: Symbol, facts: Facts, domain: Optional[Set]) -> Optional[Set]:
    """The real solutions of a polynomial equation in ``x`` whose leading
    coefficient vanishes at some values of the parameters, with these
    values as cases of their own: the solutions written with the
    coefficient in a denominator under the condition that it is not
    zero, and under the condition that it is zero the solutions of the
    equation of the lower degree (at the value of the parameter, where
    the coefficient is linear in one parameter with numbers for
    coefficients); an equation which is ``0 = 0`` there has every real
    number at which the statements on the unknown hold for solution.
    ``solve(a*x - b, x, x > 0)`` was ``{b/a}`` under ``a*b > 0`` alone
    (every positive number is a solution at ``a = b = 0``), and
    ``solve(a*x**2 + b*x + 1, x, domain=Reals)`` had no case ``a = 0``,
    where ``-1/b`` is the solution. ``None`` for another formula, over
    another domain (over the complex numbers the solutions are the
    generic ones, as the documentation says), or where the coefficient
    is known not to vanish."""
    found = _coefficient_which_may_vanish(formula, x, facts, domain)
    if found is None:
        return None
    coefficients, degree, leading = found
    dom = _domain_set(facts, [x], domain)
    # (where the equation is 0 = 0 every integer is a solution for an integer unknown, _whole_region)
    other_numbers = not isinstance(dom, RealsClass) or bool(set(x.given_assumptions) - {'real', 'commutative'})
    statements = list(facts.conjuncts)
    generic = _univariate(formula, x, facts, domain)
    pieces: list[Set] = [_where_nonzero(x, leading, generic, facts)]
    pinned = _pinned_parameter(leading)
    lower: Boolean
    if pinned is not None:
        where: Boolean = eq(pinned[0], pinned[1])
        lower = normalize(to_boolean(formula.subs(pinned[0], pinned[1])))
        statements = [to_boolean(c.subs(pinned[0], pinned[1])) for c in statements]
        if any(c is false for c in statements):
            return union(*pieces)
        statements = [c for c in statements if c is not true]
    else:
        where = eq(leading, 0)
        lower = normalize(eq(add(*[c*x**k for k, c in coefficients.items() if k != degree]), 0))
        where = _tidied(where, facts)
    if lower is false:
        # (the condition that 1/a is an integer, or positive, says Ne(a, 0))
        return None if other_numbers else union(*pieces)
    if x not in lower.free_symbols:
        # (an equation between the parameters alone: every real number of the statements, where it holds)
        pieces.append(_joined(x, _tidied(and_(where, lower), facts), _whole_region(x, statements, domain), facts))
    else:
        degenerate = solve(lower, x, statements, domain, domain_rule=None)
        # a solution for every value of the parameters, with the coefficient zero or not, is under no
        # condition: {0} for a*x**2 - x, not {0} under Eq(a, 0) beside {0} under Ne(a, 0)
        plain = [part for part in (generic.sets if isinstance(generic, SetUnion) else (generic,))
                 if isinstance(part, FiniteSet)]
        # (or which satisfies the equation of the lower degree for every value of the parameters, where
        # its solutions are sets by cases: 0 for a*x**2 + b*x, of which b*x = 0 has every real number at
        # b = 0 and {0} elsewhere; {0} was listed under Eq(a, 0) & Ne(b, 0) and under Ne(a, 0))
        always = [e for part in plain for e in part.elements
                  if not e.free_symbols & leading.free_symbols
                  and ((isinstance(degenerate, FiniteSet) and e in degenerate.elements)
                       or to_boolean(lower.subs(x, e)) is true)]
        if always:
            kept: list[Set] = [part for part in (generic.sets if isinstance(generic, SetUnion) else (generic,))
                               if isinstance(part, Set) and not isinstance(part, FiniteSet)]
            kept.extend(finite_set(*[e for e in part.elements if e not in always]) for part in plain)
            pieces = [finite_set(*always), _where_nonzero(x, leading, union(*kept), facts)]
            degenerate = _without_elements(degenerate, always, x)
        pieces.append(_joined(x, _tidied(where, facts), degenerate, facts))
    return union(*pieces)


def _float_digits(statements: Sequence[Boolean]) -> Optional[int]:
    """The largest precision, in decimal digits, of the floats of the
    statements, ``None`` without floats."""
    digits: Optional[int] = None
    for s in statements:
        for atom in s.atoms(Float):
            if isinstance(atom, Float) and (digits is None or atom.dps > digits):
                digits = atom.dps
    return digits


def _without_floats(b: Basic) -> Basic:
    """The node with every float replaced by the rational number it
    stores."""
    rule: dict[Basic, Basic] = {atom: number_from_fraction(atom.as_fraction())
                                for atom in b.atoms(Float) if isinstance(atom, Float)}
    return b.xreplace(rule) if rule else b


def _with_floats(b: Basic, digits: int) -> Basic:
    """The node with the numbers of its expressions as floats of
    ``digits`` decimal digits (an exact zero and the exponents stay)."""
    if isinstance(b, Expr):
        return b.evalf(digits)
    if not b.args:
        return b
    return b._rebuild(tuple(_with_floats(a, digits) for a in b.args))


def _flags(x: Symbol) -> Boolean:
    """The assumptions given to the symbol (``Symbol('k', integer=True)``)
    as a statement about it: ``Q.integer(k)``, a flag set to ``False``
    negated."""
    from sympy_extras.core.ask import PREDICATES_OF_Q
    statements: list[Boolean] = []
    for name, value in sorted(x.given_assumptions.items()):
        predicate = PREDICATES_OF_Q.get(name)
        if name == 'commutative' or predicate is None or predicate.arity != 1:
            continue
        statements.append(predicate(x) if value else Not(predicate(x)))
    return and_(*statements)


def _respecting_flags(result: Set, unknowns: Sequence[Symbol], facts: Facts) -> Set:
    """The solution set without the finitely many solutions which
    contradict the flags of the unknowns, as SymPy's ``solve`` drops those
    for which ``check_assumptions`` is ``False`` (``1/pi`` for ``pi*k = 1``
    with an integer ``k``): the flags are decided at each solution by the
    native ``ask`` under the facts. A solution of one unknown at which
    they are not decided is a solution under the condition that it has
    them (:func:`_flags_condition`), and so is a point of a system, for
    the flags of each unknown at its coordinate."""
    flags = and_(*[_flags(u) for u in unknowns])
    if flags is true:
        return result
    return _drop_contradicting(result, unknowns, flags, _without_mixed_statements(facts, unknowns))


#: the flags of a sign, with the relation to zero they state
_SIGN_FLAGS: dict[str, str] = {
    'nonzero': 'nonzero', 'extended_nonzero': 'nonzero',
    'positive': '>', 'negative': '<', 'nonnegative': '>=', 'nonpositive': '<=',
    'extended_positive': '>', 'extended_negative': '<', 'extended_nonnegative': '>=', 'extended_nonpositive': '<=',
    'real': 'real', 'extended_real': 'real'}


def _sign_statement(e: Expr, op: str) -> Boolean:
    """:func:`~sympy_extras.solvers.solvers.sign_statement`: ``e op 0``
    (or "``e`` is a real number") as a statement which is exact for
    parameters which are not known to be real."""
    from sympy_extras.solvers.solvers import sign_statement
    return sign_statement(e, op)


#: the flags which say that the number is real (with the flags of a sign), set to ``True``
_REAL_FLAGS: frozenset[str] = frozenset(
    {'integer', 'rational', 'even', 'odd', 'prime', 'composite', 'irrational', 'noninteger', 'hermitian'})


def _flag_statement(e: Expr, name: str, value: bool) -> Optional[Boolean]:
    """The condition on the parameters under which the candidate ``e``
    has the flag ``name`` of the unknown set to ``value``. The flags of
    a sign, ``zero``, ``integer``, ``rational``, ``even`` and ``odd``
    are statements (relations and memberships); so are ``irrational``
    and ``noninteger`` (a real number which is not rational, not an
    integer), ``imaginary`` (``I*e`` is real and not zero),
    ``hermitian`` and ``antihermitian`` (``e``, ``I*e`` is real). A
    solution is a complex number: ``finite`` and ``complex`` hold,
    ``infinite`` does not. ``prime`` and ``composite`` are the statements
    they imply (a positive integer) with the predicate ``Q.prime(e)``,
    ``algebraic`` and ``transcendental`` the predicate alone (it is
    decided where the parameters are numbers, see
    :func:`~sympy_extras.sets.conditionset.condition_set`). ``None``
    for a flag which is none of these and no predicate of ``Q`` of one
    argument."""
    from sympy_extras.core.ask import PREDICATES_OF_Q
    from sympy_extras.core.logic import not_
    from sympy_extras.sets.fancysets import Rationals
    statement: Optional[Boolean] = None
    unsigned = -e if e.could_extract_minus_sign() else e
    if name in _SIGN_FLAGS:
        statement = _sign_statement(e, _SIGN_FLAGS[name])
    elif name == 'zero':
        statement = eq(e, Integer(0))
    elif name == 'integer':
        statement = _membership(unsigned, Integers)
    elif name == 'rational':
        statement = _membership(unsigned, Rationals)
    elif name == 'even':
        statement = _membership(unsigned/2, Integers)
    elif name == 'odd':
        statement = _membership((unsigned - 1)/2, Integers)
    elif name == 'irrational':
        statement = and_(_sign_statement(e, 'real'), not_(_membership(unsigned, Rationals)))
    elif name == 'noninteger':
        statement = and_(_sign_statement(e, 'real'), not_(_membership(unsigned, Integers)))
    elif name == 'hermitian':
        statement = _sign_statement(e, 'real')
    elif name == 'antihermitian':
        # I*t for a real t: the square is a real number which is not positive
        statement = _sign_statement(e**2, '<=')
    elif name == 'imaginary':
        statement = _sign_statement(e**2, '<')
    elif name in ('finite', 'complex'):
        statement = true
    elif name == 'infinite':
        statement = false
    else:
        predicate = PREDICATES_OF_Q.get(name)
        if predicate is None or predicate.arity != 1:
            return None
        asked = _asked(to_boolean(predicate(unsigned if name in ('algebraic', 'transcendental') else e)))
        if name in ('prime', 'composite'):
            statement = and_(_sign_statement(e, '>'), _membership(e, Integers), asked)
        else:
            statement = asked
    return statement if value else not_(statement)


def _asked(statement: Boolean) -> Boolean:
    """A predicate applied to an expression: its truth where the core
    decides it (``Q.prime(2)``), the predicate otherwise."""
    from sympy_extras.core.ask import ask
    try:
        truth = ask(statement)
    except (TypeError, ValueError, NotImplementedError):
        truth = None
    return statement if truth is None else to_boolean(truth)


def _flags_condition(e: Expr, x: Symbol, facts: Facts, real: Optional[dict[Symbol, Dummy]] = None) -> Boolean:
    """The condition on the parameters under which the candidate ``e``
    has the flags of the unknown ``x``, for a candidate at which the
    flags are not decided: ``Eq(im(a), 0) & (re(a) > 0)`` for ``sqrt(a)``
    and a positive ``x``, ``Contains(1/a, Integers)`` for ``1/a`` and an
    integer ``x``, the statements a prime implies with ``Q.prime(e)``
    (:func:`_flag_statement`); ``true`` where no flag is a statement or
    a predicate of ``Q``. The symbols which
    the facts make real are real numbers in it, with the signs the facts
    give them; so are the symbols ``real``, of which the condition the
    candidate comes under says ``Eq(im(a), 0)``, written ``re(a)`` in
    the statement (it is evaluated together with that condition, and an
    inequality of a number which is not real is an error of the core)."""
    forward: dict[Basic, Basic] = {}
    back: dict[Basic, Basic] = {}
    stood_in = False
    for symbol in _sorted_symbols(e.free_symbols):
        if symbol.is_real is True:
            continue
        if real is not None and symbol in real and symbol not in facts.real:
            stand_in = real[symbol]
            forward[symbol] = stand_in
            back[stand_in] = Re(symbol)
            stood_in = True
            continue
        if symbol not in facts.real:
            continue
        if _evaluate(normalize(symbol > 0), facts) is True:
            dummy = Dummy(symbol.name, positive=True)
        elif _evaluate(normalize(symbol < 0), facts) is True:
            dummy = Dummy(symbol.name, negative=True)
        else:
            dummy = Dummy(symbol.name, real=True)
        forward[symbol] = dummy
        back[dummy] = symbol
    signed = as_expr(e._xreplace_evaluated(forward))
    given = _independent_flags(x)
    names = sorted(given)
    statements: list[Boolean] = []
    implying = set(_SIGN_FLAGS) | _REAL_FLAGS
    for name in names:
        if name in ('real', 'extended_real') and (len(x.given_assumptions) == 1 or any(
                other in implying and given[other] for other in names if other != name)):
            # (the only flag: the solvers asked the candidates whether they are real, see _univariate;
            # or said by another flag)
            continue
        statement = _flag_statement(signed, name, given[name])
        if statement is not None:
            written = to_boolean(statement._xreplace_evaluated(back))
            statements.append(_inequalities_of_real_parts(written) if stood_in else written)
    return and_(*statements)


def _independent_flags(x: Symbol) -> dict[str, bool]:
    """The flags given to the symbol without those which the others
    imply (the symbols which come from SymPy carry ``integer=False``,
    ``rational=False``, ``positive=False``, ... beside
    ``imaginary=True``: each would be a statement of the condition)."""
    flags = {name: value for name, value in x.given_assumptions.items() if name != 'commutative'}
    for name in sorted(flags, key=lambda n: (flags[n], n)):
        others = {other: value for other, value in flags.items() if other != name}
        if others and Dummy(x.name, **others).assumptions0.get(name) == flags[name]:
            flags = others
    return flags


def _inequalities_of_real_parts(statement: Boolean) -> Boolean:
    """The statement with each inequality written between the real
    parts of its sides: the same statement where the sides are real
    numbers (they are where the condition it stands beside holds), and
    no error of the core where they are not (``log(re(a)) > 0`` at
    ``a = -1``)."""
    from sympy_extras.solvers.solvers import _part
    rule: dict[Basic, Basic] = {}
    for atom in statement.atoms(Relational):
        if isinstance(atom, (Gt, Ge, Lt, Le)):
            lhs, rhs = _part(atom.lhs, False), _part(atom.rhs, False)
            if lhs != atom.lhs or rhs != atom.rhs:
                rule[atom] = to_boolean(atom._evaluated((lhs, rhs)))
    return to_boolean(statement._xreplace_evaluated(rule)) if rule else statement


def _real_stand_ins(condition: Boolean) -> dict[Symbol, Dummy]:
    """Real symbols to stand for the parameters ``a`` of which the
    condition says ``Eq(im(a), 0)``, with the sign which it gives to
    ``re(a)`` (``re(a) > 0``, ``re(a) >= 0``, ...)."""
    parts = conjuncts(condition)
    found: dict[Symbol, Dummy] = {}
    for c in parts:
        if not (isinstance(c, Eq) and c.rhs == 0 and isinstance(c.lhs, Im)):
            continue
        symbol = c.lhs.args[0]
        if not isinstance(symbol, Symbol) or symbol in found:
            continue
        part = Re(symbol)
        zero = Integer(0)
        if Gt(part, zero) in parts:
            found[symbol] = Dummy(symbol.name, positive=True)
        elif Lt(part, zero) in parts:
            found[symbol] = Dummy(symbol.name, negative=True)
        elif Ge(part, zero) in parts:
            found[symbol] = Dummy(symbol.name, nonnegative=True)
        elif Le(part, zero) in parts:
            found[symbol] = Dummy(symbol.name, nonpositive=True)
        else:
            found[symbol] = Dummy(symbol.name, real=True)
    return found


def _under_condition(sym: Basic, outer: Boolean, inner: Set) -> Set:
    """``ConditionSet(sym, outer, inner)`` with the conditions on the
    parameters of the parts of ``inner`` joined to ``outer``, without
    the conjuncts of ``outer`` which they repeat or sharpen (``a >= 0``
    beside ``a > 0``)."""
    if isinstance(inner, SetUnion):
        return union(*[_under_condition(sym, outer, part) for part in inner.sets])
    if isinstance(inner, ConditionSet) and inner.sym == sym and sym not in inner.condition.free_symbols:
        sharper = conjuncts(inner.condition)
        kept = [c for c in conjuncts(outer)
                if c not in sharper and not (isinstance(c, Ge) and Gt(c.lhs, c.rhs) in sharper)
                and not (isinstance(c, Le) and Lt(c.lhs, c.rhs) in sharper)]
        return condition_set(sym, and_(*kept, inner.condition), inner.base_set)
    return condition_set(sym, outer, inner)


def _drop_contradicting(result: Set, unknowns: Sequence[Symbol], flags: Boolean, facts: Facts,
                        real: Optional[dict[Symbol, Dummy]] = None) -> Set:
    if isinstance(result, FiniteSet) and len(unknowns) == 1:
        x = unknowns[0]
        kept: list[Expr] = []
        conditional: list[tuple[Boolean, Expr]] = []
        changed = False
        for e in result.elements:
            truth = _holds_at(flags, {x: e}, facts)
            if truth is False:
                changed = True
                continue
            # a candidate at which the flags are not decided has them for some values of the parameters
            # only: it is a solution under the condition that it has them (it was kept for every value:
            # -sqrt(a) and sqrt(a) for a positive unknown)
            condition = true if truth is True else _flags_condition(e, x, facts, real)
            if condition is true:
                kept.append(e)
            else:
                changed = True
                if condition is not false and _evaluate_safely(condition, facts) is not False:
                    conditional.append((condition, e))
        if not changed:
            return result
        filtered: Set = finite_set(*kept) if kept else EmptySet
        seen: list[Boolean] = []
        for condition, _ in conditional:
            if condition not in seen:
                seen.append(condition)
                filtered = union(filtered, condition_set(
                    x, condition, finite_set(*[e for c, e in conditional if c == condition])))
        return filtered
    if isinstance(result, PointSet):
        # the points of a system as the solutions of one unknown: a point at which the flags are not
        # decided is a solution under the condition that its coordinates have them (it was kept for
        # every value of the parameters)
        sure: list[Tuple] = []
        under: list[tuple[Boolean, Tuple]] = []
        same = True
        for point in result.points:
            if len(point.args) != len(unknowns):
                sure.append(point)
                continue
            values: dict[Basic, Basic] = {u: c for u, c in zip(unknowns, point.args)}
            decided = _holds_at(flags, values, facts)
            if decided is False:
                same = False
                continue
            where: Boolean = true
            if decided is None:
                where = and_(*[_flags_condition(as_expr(c), u, facts, real)
                               for u, c in zip(unknowns, point.args) if _flags(u) is not true])
            if where is true:
                sure.append(point)
                continue
            same = False
            if where is not false and _evaluate_safely(where, facts) is not False:
                under.append((where, point))
        if same:
            return result
        points: Set = point_set(*sure) if sure else EmptySet
        listed: list[Boolean] = []
        for where, _ in under:
            if where not in listed:
                listed.append(where)
                points = union(points, condition_set(Tuple(*unknowns), where,
                                                     point_set(*[q for w, q in under if w == where])))
        return points
    if isinstance(result, SetUnion):
        return union(*[_drop_contradicting(a, unknowns, flags, facts, real) for a in result.sets])
    if isinstance(result, Intersection):
        return _intersect(*[_drop_contradicting(a, unknowns, flags, facts, real) for a in result.sets])
    if isinstance(result, Complement):
        a, b = result.args_sets
        kept_a = _drop_contradicting(a, unknowns, flags, facts, real)
        return result if kept_a is a else _evaluated_set(complement(kept_a, b))
    if isinstance(result, ConditionSet):
        # (the parameters of which the condition says Eq(im(a), 0) are real numbers in the base set)
        inner_real = dict(real) if real is not None else {}
        for symbol, stand_in in _real_stand_ins(result.condition).items():
            inner_real.setdefault(symbol, stand_in)
        base = _drop_contradicting(result.base_set, unknowns, flags, facts, inner_real)
        return result if base is result.base_set else _under_condition(result.sym, result.condition, base)
    return result


def _evaluate_safely(condition: Boolean, facts: Facts) -> Truth:
    """The truth of a condition on the parameters under the facts,
    ``None`` when it is not decided or not a statement the facts read."""
    try:
        return attempt(lambda: _evaluate(normalize(condition), facts), settings.timeout, native=True)
    except (TypeError, ValueError, NotImplementedError):
        return None
