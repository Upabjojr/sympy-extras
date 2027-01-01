# Differential equations: Lie point symmetries, linear equations, PDEs, and solving with assumptions

Modules: `sympy_extras.solvers` and `sympy_extras.assumptions.solve` (native,
on the core) with its SymPy face `sympy_extras.assumptions.solve_sympy`.

## What SymPy has and what is added

SymPy's `pdsolve` handles first order linear partial differential equations
and separation of variables (`pde_separate`); it has no symmetry analysis.
SymPy's `dsolve` has a `lie_group` hint for **first order** ordinary
differential equations, with heuristics for the infinitesimals, and no
symmetry method for higher order.

`sympy_extras.solvers` adds:

- **Lie point symmetries of any system of differential equations**
  (`symmetries`, `check_symmetry`): the prolongation of a vector field to
  the jet space, the invariance condition with the leading derivatives
  eliminated, and the determining equations solved with a polynomial
  ansatz for the infinitesimals (times user-given functions). Every
  symmetry returned is verified by substitution; symmetries outside the
  ansatz are not found.
- **Similarity reductions of PDEs in two independent variables**
  (`pde_symmetries`, `similarity_reduction`, `pdsolve_lie`): the invariant
  `z(x, t)` of a symmetry, the form `u = phi(x, F(z))` of the invariant
  solutions, the reduced ordinary differential equation for `F`, and the
  solutions `dsolve` finds for it, verified with `checkpdesol`.
- **Solving ODEs through their symmetries** (`ode_symmetries`,
  `canonical_coordinates`, `reduce_order`, `dsolve_lie`, `solve_ode`): in
  canonical coordinates `(r, s)` the symmetry is `d/ds`, the equation loses
  `s`, an equation of order `n` becomes one of order `n - 1` for
  `v = ds/dr` (a quadrature for `n = 1`), solved by `dsolve`; the
  solutions are verified with `checkodesol`. `solve_ode` runs `dsolve`
  first, then, for a first order equation, the solvers of
  `dsolve_first_order` (Riccati, Abel, Chini, Prelle–Singer), and the
  symmetry method when they fail.

Every step handed to SymPy (integration, `dsolve`, `solve`, the checks)
runs under a time limit (`timeout` argument, 30 s by default) so that the
solvers always return.

```python
>>> from sympy_extras.core import Function, symbols
>>> from sympy_extras.solvers.pde import pde_symmetries, pdsolve_lie
>>> from sympy_extras.solvers.ode import dsolve_lie
>>> x, t = symbols('x t')
>>> u = Function('u')(x, t)
>>> heat = u.diff(t) - u.diff(x, 2)
>>> for X in pde_symmetries(heat, u, degree=3):
...     print(X.generator())
u*d/du
d/dt
d/dx
x*d/dx + 2*t*d/dt
t*d/dx - u*x/2*d/du
t*x*d/dx + t**2*d/dt + (-t*u/2 - u*x**2/4)*d/du
>>> for s in pdsolve_lie(heat, u):
...     print(s)
Eq(u(x, t), C1 + C2*x)
Eq(u(x, t), C1)
Eq(u(x, t), C1 + C2*erf(x/(2*sqrt(t))))
Eq(u(x, t), C1*exp(-x**2/(4*t))/sqrt(t))
>>> y = Function('y')(x)
>>> dsolve_lie(y.diff(x, 2) - y.diff(x)**2/y - y.diff(x)/x, y)
[Eq(y(x), exp(C1*x**2/2 + C2))]

```

## Solving with assumptions

`sympy_extras.assumptions.solve.solve(equations, symbols, assumptions, domain)`
(on the objects of the core; the face `sympy_extras.assumptions.solve_sympy.solve`
takes and returns SymPy's) is `Solve` with `Assumptions` and a domain. One unknown with polynomial
equations and inequalities over the reals goes to the cylindrical
algebraic decomposition (exact intervals and points with algebraic
endpoints); otherwise `solveset` or `nonlinsolve` solve the equations,
with the parameters carrying the assumptions, and each solution is kept,
dropped or put in a `ConditionSet` according to whether the assumptions
hold at it, fail, or cannot be decided.

```python
>>> from sympy_extras.sets import Reals, Integers
>>> from sympy_extras.assumptions.solve import solve
>>> a, y = symbols('a y')
>>> solve(x**2 - 2, x, x > 0)
{sqrt(2)}
>>> solve((x**2 - 2 > 0) & (x < 3), x, domain=Reals)
Union(Interval.open(-oo, -sqrt(2)), Interval.open(sqrt(2), 3))
>>> solve(x**2 - a, x, (x > 0) & (a > 0))
{sqrt(a)}
>>> solve([x**2 + y**2 - 1, x - y], [x, y], x > 0)
{(sqrt(2)/2, sqrt(2)/2)}

```

An inequality is a statement between real numbers: without a domain it
makes its unknown real, as for SymPy's `solve`, and the cases of a
parameter which is not known to be real say that it is.

```python
>>> solve(x**2 - 1 < 0, x)
Interval.open(-1, 1)
>>> solve(x**2 - a < 0, x)
ConditionSet(x, Eq(im(a), 0) & (re(a) > 0), Interval.open(-sqrt(a), sqrt(a)))

```

Over the reals, a Boolean combination follows one **domain rule** where
one of its relations is undefined (a division by zero, a root of a
negative number, the logarithm of a number which is not positive, a pole
of `tan`, `asin` outside `[-1, 1]`), chosen by the keyword `domain_rule`
of `solve` and of `solve_transcendental`
(`sympy_extras.solvers.domainrule`). With `'formula'`, the default and
the rule of Mathematica's `Reduce` over the reals, a point where any part
of the formula is undefined is no solution. With `'branch'` each relation
is taken on its own domain: it is false where it is undefined, and so is
its negation (`~(sqrt(x) > 1)` is `sqrt(x) <= 1`), so that a disjunction
keeps the point when another alternative holds. `Implies`, `Xor` and
`Equivalent` are read through `And`, `Or` and negated relations.

```python
>>> from sympy_extras.core import sqrt
>>> solve((1/x > 1) | (x**2 < 1), x, domain=Reals)
Union(Interval.open(-1, 0), Interval.open(0, 1))
>>> solve((1/x > 1) | (x**2 < 1), x, domain=Reals, domain_rule='branch')
Interval.open(-1, 1)
>>> solve((sqrt(x) > 1) | (x < 0), x, domain=Reals)
Interval.open(1, oo)
>>> solve((sqrt(x) > 1) | (x < 0), x, domain=Reals, domain_rule='branch')
Union(Interval.open(-oo, 0), Interval.open(1, oo))

```

The alternatives of a disjunction are solved one by one, those without
an inequality over the complex numbers. An inequality with a polynomial
of odd degree which is monotone on the real line and a parameter is the
half-line from its one real root: the real root of a binomial by cases
on the sign of its radicand (the principal cube root of a negative
number is not real), the indexed real root of another polynomial.

```python
>>> from sympy_extras.core import I, Eq
>>> solve((x > 1) | Eq(x, I), x)
Union({I}, Interval.open(1, oo))
>>> solve(x**3 - a > 0, x, domain=Reals)
Union(ConditionSet(x, a >= 0, Interval.open(a**(1/3), oo)), ConditionSet(x, a < 0, Interval.open(-(-a)**(1/3), oo)))
>>> solve(x**3 + x - a > 0, x, domain=Reals)
Interval.open(IndexedRoot(-a + x**3 + x, x, 0), oo)

```

A binomial `k*x**n + c` is solved in radicals by cases on the signs of
`k` and of `-c/k`, with the value at which `k` is zero as a case of its
own. Another polynomial of degree at least 3, with parameters in any
coefficient, is solved by a cylindrical decomposition with the parameters
first: the cases are bounded by the roots of the discriminant, and the
ends of the intervals are indexed real roots. So are the real roots of an
equation of such a degree (Cardano's formulas give real roots through
complex numbers). The decomposition has a time limit, after which the
solution set is a `ConditionSet`.

```python
>>> solve(x**4 <= a, x, domain=Reals)
Union(ConditionSet(x, Eq(a, 0), {0}), ConditionSet(x, a > 0, Interval(-a**(1/4), a**(1/4))))
>>> solve(a*x**3 > 1, x, domain=Reals)
Union(ConditionSet(x, a > 0, Interval.open((1/a)**(1/3), oo)), ConditionSet(x, a < 0, Interval.open(-oo, -(-1/a)**(1/3))))
>>> solve(x**3 - x > a, x, x > 1, domain=Reals)
Union(ConditionSet(x, (a > 0) & (a < 2*sqrt(3)/9), Interval.open(IndexedRoot(a - x**3 + x, x, 2), oo)), ConditionSet(x, Eq(a, 2*sqrt(3)/9), Interval.open(2*sqrt(3)/3, oo)), ConditionSet(x, a <= 0, Interval.open(1, oo)), ConditionSet(x, a > 2*sqrt(3)/9, Interval.open(IndexedRoot(a - x**3 + x, x, 0), oo)))

```

An unknown which is an integer, positive, rational, ... by its flags, by
a statement or by the domain has the solutions which are such numbers:
each interval is met with the set of numbers.

```python
>>> n, r = symbols('n', integer=True), symbols('r', real=True)
>>> solve(n > r, n)
Intersection(Integers, Interval.open(r, oo))
>>> solve(n**2 < r, n, n > 0)
ConditionSet(n, r > 0, Intersection(Integers, Interval.open(0, sqrt(r))))
>>> solve(r*n - 1, n)
ConditionSet(n, Contains(1/r, Integers), {1/r})

```

A solution with parameters at which the assumptions on the unknown are
not decided is a solution for some values of the parameters only: it
comes under the condition on the parameters that the assumptions hold at
it, whether they are statements (`x > 0`) or flags of the symbol
(`positive`, `integer`, `prime`, ...), for one unknown and for the points
of a system. SymPy's `solve` keeps `-sqrt(a)` and `sqrt(a)` for a
positive unknown, for every `a`. With a `domain` given the form is the
same (over the reals the parameters are real numbers, and the conditions
are written for them). A solution of an equation with denominators which
is a root of one of them at some values of the parameters comes under
the condition that it is none.

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import Abs
>>> c = symbols('c')
>>> solve(x**2 - a, x, x > 0)
ConditionSet(x, Eq(im(a), 0) & (re(a) > 0), {sqrt(a)})
>>> solve(x**2 - a, x, x > 0, domain=Reals)
ConditionSet(x, a > 0, {sqrt(a)})
>>> solve(x - c, x, (x > 0) & (x < 1), domain=Reals)
ConditionSet(x, (c > 0) & (c < 1), {c})
>>> solve(1/x - a, x, x > 0)
ConditionSet(x, Eq(im(a), 0) & (re(a) > 0), {1/a})
>>> solve((x**2 - a**2)/(x - 1), x)
Union(ConditionSet(x, Ne(a, -1), {-a}), ConditionSet(x, Ne(a, 1), {a}))
>>> p = Symbol('p', prime=True)
>>> solve(Eq(p**2, a), p)
ConditionSet(p, Eq(im(a), 0) & (re(a) > 0) & Q.prime(sqrt(a)) & Contains(sqrt(a), Integers), {sqrt(a)})
>>> q = Symbol('q', positive=True)
>>> solve([Eq(q**2, a), Eq(y, q + 1)], [q, y])
ConditionSet((q, y), Eq(im(a), 0) & (re(a) > 0), {(sqrt(a), sqrt(a) + 1)})

```

Over the reals, an equation with `Abs`, `sign`, `Max`, `Min`, `Heaviside`
or `Piecewise` of real expressions and the unknown beside them is solved
on each region where these functions are one expression, each solution
under the condition on the parameters that it lies in its region:

```python
>>> solve(Eq(Abs(x) + x, a), x, domain=Reals)
Union(ConditionSet(x, Eq(a, 0), Interval.open(-oo, 0)), ConditionSet(x, a >= 0, {a/2}))
>>> solve(Eq(x*Abs(x), a), x, domain=Reals)
Union(ConditionSet(x, a >= 0, {sqrt(a)}), ConditionSet(x, a < 0, {-sqrt(-a)}))
>>> solve(Eq(x*Abs(x), a), x, x > 1, domain=Reals)
ConditionSet(x, a > 1, {sqrt(a)})

```

An inequality solved by cases meets intervals whose ends are parameters:
the intersection is one interval by cases on the order of the ends (an
interval whose lower end is above its upper end at some values of the
parameters is empty there, as `Interval.Ropen(1, a + 1)` for `a <= 0`):

```python
>>> solve(Abs(x) > a, x, domain=Reals)
Union(ConditionSet(x, a >= 0, Interval.open(a, oo)), ConditionSet(x, a <= 0, Interval.open(-oo, 0)), ConditionSet(x, a > 0, Interval.open(-oo, -a)), ConditionSet(x, a < 0, Interval(0, oo)))
>>> solve(Abs(x - 1) < a, x, domain=Reals)
Union(Interval.Ropen(1, a + 1), Interval.open(1 - a, 1))

```

An inequality which is quadratic in the unknown with a real parameter in
the other coefficients (the leading one a number) is solved by cases on
the sign of the discriminant, with the roots in their order where the
discriminant is the square of a polynomial in the parameter; with `Abs`
of the unknown or of a quadratic beside it, on each region where the
absolute values are one expression (the regions may depend on the
parameter, as for `Abs(x**2 - a)`):

```python
>>> solve(x**2 - 1 < a, x, domain=Reals)
ConditionSet(x, a > -1, Interval.open(-sqrt(a + 1), sqrt(a + 1)))
>>> solve(x**2 - a*x < 0, x, domain=Reals)
Union(ConditionSet(x, a > 0, Interval.open(0, a)), ConditionSet(x, a < 0, Interval.open(a, 0)))
>>> solve(Abs(x**2 - 1) < a, x, domain=Reals)
Union(ConditionSet(x, (a > 0) & (a < 1), Interval.open(-1, -sqrt(1 - a))), ConditionSet(x, (a > 0) & (a < 1), Interval.open(sqrt(1 - a), 1)), ConditionSet(x, Eq(a, 1), Interval.open(-1, 0)), ConditionSet(x, Eq(a, 1), Interval.open(0, 1)), ConditionSet(x, a > 0, Interval.Ropen(1, sqrt(a + 1))), ConditionSet(x, a > 0, Interval.Lopen(-sqrt(a + 1), -1)), ConditionSet(x, a > 1, Interval.open(-1, 1)))

```

Where the leading coefficient depends on the parameter the cases are
those of its sign too: where it vanishes the inequality of the lower
degree is solved (at each value of the parameter, when it is one
parameter), and every boundary (the leading coefficient zero, the
discriminant zero) is a case of its own. A linear inequality with the
parameter in the coefficient of the unknown is solved so as well. The
conditions on one parameter are the intervals and points of their
solution sets; with several parameters they are the signs of the
coefficients and of the discriminant as they are:

```python
>>> solve(a*x < 1, x, domain=Reals)
Union(ConditionSet(x, Eq(a, 0), Reals), ConditionSet(x, a > 0, Interval.open(-oo, 1/a)), ConditionSet(x, a < 0, Interval.open(1/a, oo)))
>>> solve(a*x**2 - 1 < 0, x, domain=Reals)
Union(ConditionSet(x, a <= 0, Reals), ConditionSet(x, a > 0, Interval.open(-1/sqrt(a), 1/sqrt(a))))
>>> solve((a - 1)*x**2 + a*x + 1 > 0, x, domain=Reals)
Union(ConditionSet(x, (a >= 1) & (a <= 2), Interval.open(-1, oo)), ConditionSet(x, (a > 1) & (a < 2), Interval.open(-oo, -1/(a - 1))), ConditionSet(x, a >= 2, Interval.open(-oo, -1)), ConditionSet(x, a > 2, Interval.open(-1/(a - 1), oo)), ConditionSet(x, a < 1, Interval.open(-1, -1/(a - 1))))

```

An interval under a condition comes under the condition that it is not
empty as well, where the two together are a plain condition on the
parameter (an interval without a condition keeps the convention above):

```python
>>> solve(x**2 - Abs(x) - a > 0, x, x >= 0, domain=Reals)
Union(ConditionSet(x, (a > -1/4) & (a < 0), Interval.Ropen(0, 1/2 - sqrt(a + 1/4))), ConditionSet(x, Eq(a, -1/4), Interval.Ropen(0, 1/2)), ConditionSet(x, Eq(a, -1/4), Interval.open(1/2, oo)), ConditionSet(x, a > -1/4, Interval.open(sqrt(a + 1/4) + 1/2, oo)), ConditionSet(x, a < -1/4, Interval(0, oo)))

```

The candidates of `x**n = a` are the principal root times the roots of
unity. Under a statement which makes the unknown real each is kept on
the half-line of the parameter where it is a real number, written in
real terms there (`sympy_extras.solvers.solvers.real_root_form`: the
power of the root of unity is proved real exactly, and its argument,
a multiple of `pi/n`, is then read from a numerical value), and the
statement is a condition on the parameter:

```python
>>> solve(x**3 - a, x, x > 0, domain=Reals)
ConditionSet(x, a > 0, {a**(1/3)})
>>> solve(x**3 - a, x, x < 0, domain=Reals)
ConditionSet(x, a < 0, {-(-a)**(1/3)})
>>> solve(x**3 - a, x, x >= 1, domain=Reals)
ConditionSet(x, a >= 1, {a**(1/3)})
>>> solve(x**4 - a, x, x < 0, domain=Reals)
ConditionSet(x, a > 0, {-a**(1/4)})

```

The bound of the statement may hold the parameter: a root beside
real terms is compared with them exactly (`sqrt(w) > t` is `w >= 0`
with `t < 0` or `w > t**2`), and the conditions on one parameter are
the intervals of their solution set:

```python
>>> solve(x**3 - a, x, x > a, domain=Reals)
Union(ConditionSet(x, (a > 0) & (a < 1), {a**(1/3)}), ConditionSet(x, a < -1, {-(-a)**(1/3)}))
>>> solve(x**2 - a, x, x < a - 1, domain=Reals)
Union(ConditionSet(x, a > 3/2 - sqrt(5)/2, {-sqrt(a)}), ConditionSet(x, a > sqrt(5)/2 + 3/2, {sqrt(a)}))
>>> solve(x**2 - 1, x, x > a, domain=Reals)
Union(ConditionSet(x, a < -1, {-1}), ConditionSet(x, a < 1, {1}))

```

Beside an inequality such a statement is a region of the real line
which moves with the parameter: the inequality is solved without it and
its solutions are met with the region by cases on the order of the ends
(`sympy_extras.solvers.transcendental.restricted_to`):

```python
>>> solve(x**2 < 4, x, x < a, domain=Reals)
Union(ConditionSet(x, (a <= 2) & (a > -2), Interval.open(-2, a)), ConditionSet(x, a > 2, Interval.open(-2, 2)))
>>> solve(a*x < 1, x, x > a, domain=Reals)
Union(ConditionSet(x, (a > -1) & (a < 0), Interval.open(a, oo)), ConditionSet(x, (a > 0) & (a < 1), Interval.open(a, 1/a)), ConditionSet(x, Eq(a, 0), Interval.open(0, oo)), ConditionSet(x, a <= -1, Interval.open(1/a, oo)))

```

Over the reals, a system of polynomial inequalities in several unknowns
(with or without equations), and a system of equations with infinitely
many solutions, are described cylindrically, as Mathematica's `Reduce`
does: the points with algebraic coordinates as a finite set, and the rest
as a `ConditionSet` whose condition bounds the first unknown by numbers,
the second by functions of the first, and so on
(`sympy_extras.polys.cad.cylindrical_sympy.cylindrical_set`, see [docs/cad.md](cad.md)). The
parameters are bounded before the unknowns, within the assumptions.

```python
>>> solve([x**2 + y**2 <= 1, x + y >= 1], [x, y], domain=Reals)
ConditionSet((x, y), (x >= 0) & (x <= 1) & (y >= 1 - x) & (y <= sqrt(1 - x**2)), ProductSet(Reals, Reals))
>>> solve([x**2 + y**2 < a], [x, y], domain=Reals)
ConditionSet((x, y), (a > 0) & (x < sqrt(a)) & (x > -sqrt(a)) & (y < sqrt(a - x**2)) & (y > -sqrt(a - x**2)), ProductSet(Reals, Reals))
>>> solve([x**2 + y**2 <= 0], [x, y], domain=Reals)
{(0, 0)}

```

Inequalities which are not polynomial are solved when every unknown but
one is bounded by functions of the unknowns before it:

```python
>>> from sympy_extras.functions import exp
>>> m, n = symbols('m n', integer=True)
>>> solve([exp(m) < n, n < 10], [m, n])
ConditionSet((m, n), (n < 10) & (n > exp(m)) & (m < log(10)), ProductSet(Integers, Integers))

```

### The cases of the parameters

`solve` gives the generic solutions, like `Solve`: `{b/a}` for `a*x = b`.
Over the reals (`domain=Reals`, or a statement which makes the unknown
real) the values of the parameters at which the leading coefficient of a
polynomial equation vanishes are a case of their own:

```python
>>> b = symbols('b')
>>> solve(a*x - b, x, domain=Reals)
Union(ConditionSet(x, Eq(a, 0) & Eq(b, 0), Reals), ConditionSet(x, Ne(a, 0), {b/a}))
>>> solve(a*x**2 + x + 1, x, domain=Reals)
Union(ConditionSet(x, (a <= 1/4) & Ne(a, 0), {-sqrt(1 - 4*a)/(2*a) - 1/(2*a), sqrt(1 - 4*a)/(2*a) - 1/(2*a)}), ConditionSet(x, Eq(a, 0), {-1}))

```

With `cases=True` the values of the parameters are discussed, like
`Reduce`, for polynomial relations with rational coefficients, and the
result is a union of sets `ConditionSet(unknowns, condition on the
parameters, solutions)`; the assumptions choose among the cases.

```python
>>> solve(a*x - b, x, cases=True)
Union(ConditionSet(x, Eq(a, 0) & Eq(b, 0), Complexes), ConditionSet(x, Ne(a, 0), {b/a}))
>>> solve(a*x - b, x, a > 0, cases=True)
{b/a}
>>> solve([a*x + y - 1, x + a*y - 1], [x, y], cases=True)
Union(ConditionSet((x, y), Ne(a - 1, 0) & Ne(a + 1, 0), {(1/(a + 1), 1/(a + 1))}), ConditionSet((x, y), Eq(a, 1), {(1 - y, y)}))
>>> solve(x*(x - a), x, cases=True)
{0, a}
>>> solve(x**2 <= a, x, domain=Reals, cases=True)
ConditionSet(x, a >= 0, Interval(-sqrt(a), sqrt(a)))

```

Over the complex numbers (equations and inequations) the cases are a
comprehensive triangular decomposition (Chen, Golubitsky, Lemaire, Moreno
Maza, Pan, CASC 2007; `sympy_extras.solvers.parametric.parametric_cases`,
on `sympy_extras.polys.regularchains`, both native; their SymPy faces are
`solvers.parametric_sympy` and `polys.regularchains_sympy`): the space of
the parameters is cut into disjoint cells `E = 0, N != 0` over which the
regular chains of a triangular decomposition of the system (in the sense of
Lazard, the parameters as the smallest variables) *specialise well*; a
cell is cut again (as Kapur, Sun and Wang cut a comprehensive Gröbner
system) at the polynomials of the parameters where the description changes:
the initials of the chains and their iterated resultants with the
polynomials below (the border polynomials), the inequations of the system,
and the polynomials at which the formulas of a cubic or a quartic
degenerate. Every value of the parameters is in at most one case, and in
none where the system has no solution. The cells with the same solutions
are joined, so that `x*(x - a)` has one case and `a*x = b` the case
`a != 0` with `b = 0` inside it; the condition of a joined case is a
conjunction when one separates it from the other cells, a disjunction of
the conditions of its cells otherwise.

The unknowns are written one after the other: a division for degree one,
the quadratic formula for degree two, the formulas of Cardano and Ferrari
for degree three and four, in cases cut where they degenerate (`x**3 + p*x
+ q` has the cases `p != 0`, Cardano's formula, and `p = 0`, the cube roots
of `-q`). `parametric_cases(..., radicals=False)` keeps the cubics and the
quartics as their equations (`solutions` is `None`), as for the degree five
and more and for the polynomials whose coefficients involve other unknowns;
a case whose parameters are fixed rational numbers gets the exact roots of
its system (radicals, `IndexedRoot`, `CRootOf`). There is no root object
with parameters over the complex numbers: the complex roots of a polynomial
cannot be numbered continuously in its coefficients. An unknown which a
chain does not constrain stands for itself, as in `nonlinsolve` (a family
of positive dimension parametrised by it), and an inequation in the
unknowns which its initials need is in the condition of the case; a cell
with several such families gives one case for each, with the same
condition on the parameters. When the decomposition needs more than 400
cells the cases are read from one triangular decomposition, as before:
they cover the solutions but may overlap.

Over the reals (`domain=Reals`; the parameters are real too), with
inequalities as well, they are the cells of a cylindrical decomposition
with the parameters first (`sympy_extras.polys.cad.cylindrical_sympy.cylindrical_cases`).
The cells of the parameters with the same solutions are joined, and a cell
joins a larger one next to it when the formula of the larger one gives its
solutions too (the quadratic formula gives the double root, so the zero of
the discriminant is no case of its own; the zero of the leading
coefficient, where the formula is `0/0`, is). The solutions of one
unknown are intervals and points whose ends are radicals in the parameters
where the polynomial has degree one or two in the unknown, `IndexedRoot`s
where it has a higher degree, and numbers at isolated values of the
parameters. The condition of a case is the shorter of a cylindrical one
(the first parameter bounded by numbers and the next ones by functions of
those before) and a formula in the signs of the polynomials of the
decomposition (prime implicants), counted in polynomials and then in
`IndexedRoot`s; see `docs/conventions.md`.

```python
>>> solve(a*x**2 + x + 1, x, domain=Reals, cases=True)
Union(ConditionSet(x, (a <= 1/4) & Ne(a, 0), {(-sqrt(1 - 4*a) - 1)/(2*a), (sqrt(1 - 4*a) - 1)/(2*a)}), ConditionSet(x, Eq(a, 0), {-1}))
>>> solve([Eq(x**2 + y**2, 1), Eq(y, a*x + b)], [x, y], domain=Reals, cases=True)
ConditionSet((x, y), a**2 - b**2 + 1 >= 0, {((-2*a*b - 2*sqrt(a**2 - b**2 + 1))/(2*a**2 + 2), a*(-2*a*b - 2*sqrt(a**2 - b**2 + 1))/(2*a**2 + 2) + b), ((-2*a*b + 2*sqrt(a**2 - b**2 + 1))/(2*a**2 + 2), a*(-2*a*b + 2*sqrt(a**2 - b**2 + 1))/(2*a**2 + 2) + b)})

```

Verified by substitution (at rational values of the parameters the points
of the cases which hold are the solutions of the system with the values
put in, for random systems of one and two equations with one and two
parameters) and by the quantifier elimination over the complex numbers of
`resolve`, which works with comprehensive Gröbner systems and proves the
cases equivalent to the system.

## Transcendental equations and integer systems

`solve` reduces equations and inequalities in which the unknown occurs
only inside exponentials, logarithms, trigonometric functions or roots
to polynomial problems in a kernel variable and inverts the kernels with
the assumptions (`sympy_extras.solvers.transcendental`); systems of
linear equations over the integers are solved through the Hermite normal
form and, when the unknowns are nonnegative and the solutions finitely
many, by the completion procedure of Contejean and Devie
(`sympy_extras.solvers.integers`). See [docs/reduce.md](reduce.md).

```python
>>> from sympy_extras.functions import sin, cos
>>> solve(exp(2*x) - 3*exp(x) + 2, x, x > 0)
{log(2)}
>>> solve(Eq(sin(x) + cos(x), 1), x, (x > 0) & (x < 3))
{pi/2}
>>> solve(Eq(3*x + 5*y, 22), [x, y], (x >= 0) & (y >= 0), domain=Integers)
{(4, 2)}

```

## Linear ODEs with rational coefficients

`sympy_extras.solvers.linear_ode` and `sympy_extras.solvers.kovacic` add
the algorithms behind Mathematica's `DSolve` for linear equations that
SymPy lacks:

- **Kovacic's algorithm** (`liouvillian_solution`, `dsolve_kovacic`): a
  decision procedure for the Liouvillian solutions of second order
  equations `y'' + p y' + q y = 0` with rational `p, q`, in its three
  cases (rational, quadratic and finite-group `omega = z'/z`), with the
  second solution by reduction of order. SymPy's rational Riccati solver
  covers only the first case (and misses equations without finite
  poles). `sympy_extras.solvers.kovacic` is native (core expressions,
  the native polynomials, roots, series and linear systems); its SymPy
  face is `sympy_extras.solvers.kovacic_sympy`; the antiderivatives
  come from the native verified indefinite integration
  (`sympy_extras.integrals.indefinite.closed_antiderivative`, SymPy's
  routes its last methods), and the rational solutions of the Riccati
  equation, the fallback of the first case, are the native
  `kovacic.rational_riccati` (the hyperexponential solutions of
  `z'' = r z`).
- **Polynomial, rational and hyperexponential solutions** of equations
  of any order with polynomial coefficients (`polynomial_solutions`,
  `rational_solutions`, `hyperexponential_solutions`): degree bounds
  from the indicial polynomial at infinity, denominator bounds from the
  indicial polynomials at the singular points (Abramov, Bronstein,
  Petkovšek; Singer), and for Fuchsian equations the ansatz
  `prod (x - c)**e_c * P(x)` with the local exponents (Beke's first
  order factors).
- **Reduction of order** (`reduce_order_linear`) by a known solution,
  and `dsolve_linear` which chains all of the above with SymPy's
  `dsolve` for the reduced equations.
- **Exponential parts at infinity** from the Newton polygon of the
  operator (`hyperexponential_solutions` finds `exp(P(x))` times the
  Fuchsian ansatz, so `y'' - 2x y' + 4y = 0` gives `x**2 - 1/2` and
  `exp(x**2)` times a polynomial is found where it exists), and
  **exponential parts at the irregular finite singular points** from the
  local Newton polygons (`sympy_extras.solvers.irregular`): the terms
  `r/(x - c)**m`, `m >= 2`, of `y'/y` come from the edges of slope `m` of
  the polygon of the orders of the coefficients at `c` and the roots `r`
  of the characteristic equation of the edge, term by term; at the
  conjugate roots of an irreducible factor the characteristic equation
  is solved in the field of the point and the conjugate parts are summed
  by a trace, so everything stays over the rationals. `x**4 y'' + 2
  x**3 y' - y = 0` gives `exp(1/x)` and `exp(-1/x)`, `exp(1/(x**2 - 2))` is
  found from its equation. Ramified parts (slopes which are not
  integers) are not hyperexponential and are dropped; a leading
  coefficient outside the field of the point makes the search
  incomplete.
- **Factorisation of operators** (`sympy_extras.solvers.factorization`):
  the arithmetic of the Ore ring `Q(x)[D]` on `LinearOperator`
  (composition, right division, `gcrd`, `lclm`, adjoint, exterior and
  symmetric powers), right factors of any order by Beke's algorithm,
  left factors through the adjoint, `factor_operator` for a complete
  factorisation with proofs of irreducibility, and `dsolve_linear`
  solving equations of order three and more through the factors (see
  below).
- **Special functions** (`sympy_extras.solvers.special`): equations
  equivalent to the Bessel, Whittaker (confluent hypergeometric) or
  Gauss hypergeometric equations are recognised through the invariant
  of the normal form `z'' = r z` under `t = a (x - c)**k` and Möbius
  transformations, and solved with `besselj`/`bessely`
  (`besseli`/`besselk`), Whittaker's `M` written with `hyper` and `W`
  with `meijerg` (`whittaker_w`), and `2F1` at any three singular points
  (two solutions also at a logarithmic point: the second at another
  singular point), after the quadratic transformation `t = (x - c)**2`
  for a symmetric invariant with more points. Airy, parabolic cylinder,
  Hermite, Kummer, Laguerre, Legendre, associated Legendre, Chebyshev,
  Gegenbauer and Jacobi equations with symbolic parameters are all
  covered, and the solutions are written with `hermite`, `legendre`,
  `chebyshevt`, `chebyshevu`, `gegenbauer`, `jacobi` and the complete
  elliptic integrals where they are such (`elliptic_k(x**2)` and
  `elliptic_k(1 - x**2)`); see [Special function solutions of linear
  equations](conventions.md#special-function-solutions-of-linear-equations-ode-round-task-od)
  for the choices. This is the "solutions through Mellin transforms" of
  Mathematica's notes. A solution with these functions is checked by
  their own differential equations (`solvers.special_check`), which
  `solve_ode` uses: the derivatives of `hyper`, `meijerg` or `legendre`
  are functions of shifted parameters, which `simplify` does not reduce.
- **Bessel and Whittaker functions of a rational argument**
  (`solvers.special_pullbacks.pullback_solutions`): Bessel functions of
  the square root of a rational function and Whittaker functions of a
  rational function, by the pullbacks of Debeerst, van Hoeij and Koepf
  and of van Hoeij and Yuan: `J_n(x**2 + 1)`, `J_n(sqrt(x**3 + x))`,
  Whittaker's `M` of `x + 1/x`, Airy's functions as `sqrt(x)` times
  `I_(1/3)` and `K_(1/3)` of `2*x**(3/2)/3`, the equations of integrals with a parameter
  (`K_1(2*sqrt(x))/sqrt(x)`); the poles of the argument are found from
  the irregular singular points, its zeros from the regular ones, and
  every answer is checked exactly. For Bessel functions also through a
  gauge transformation, `A*w + B*w'` of such a solution `w` (the
  derivatives `J_nu'`), when the coefficients are rational numbers. See
  [Bessel and Whittaker functions of a rational
  argument](conventions.md#bessel-and-whittaker-functions-of-a-rational-argument)
- **Gauss hypergeometric functions of rational functions**
  (`sympy_extras.solvers.hypergeometric_pullbacks`):
  `hypergeometric_pullback_solutions(a, b, c, x)` solves `a y'' + b y' + c
  y = 0` (rational coefficients over `QQ`) as `W(x) 2F1(A, B; C; f(x))`
  with `f` a rational function of degree up to 6, when the normal form is
  the pullback of Gauss's equation by `f` (up to factors `exp(Integral(u))`).
  The singular points are distributed over the fibres of `0, 1, oo` by
  their exponent differences and the Riemann–Hurwitz formula, and `f` is
  computed as `c V0/Voo` from two fibres without regular points, or by the
  quotient of the formal solutions at a rational singular point (Imamoglu
  and van Hoeij) with one unknown constant, which the vanishing minors of
  a linear system give; every `f` is checked by the identity `r = f'**2
  R(f) - {f, x}/2`. `x**2*(3 - 2*x)` (Kunwar and van Hoeij's degree
  three), `4*x*(1 - x)`, `x**3` (Hesse's cubics), `x**4/(4*x - 3)`, the
  period equations of Zagier's sporadic families A (Franel's numbers), B,
  C, E, F are found; see [Hypergeometric solutions by rational
  pullbacks](conventions.md#hypergeometric-solutions-by-rational-pullbacks-integration-round-31-task-d2)
  for the choices.
- **Second solutions and real forms** (`dsolve_linear`): the second
  solution from a polynomial one is integrated by Hermite's reduction at
  the zeros of the first, so that it comes out as an elementary part
  plus the first solution times `erfi`, `Ei` or logarithms (`2*(1 -
  x**2)*exp(x**2) + sqrt(pi)*(2*x**3 - 3*x)*erfi(x)` for Hermite's
  equation of index 3); two conjugate complex solutions of a real
  equation are replaced by their real and imaginary parts (`cos(x)/x`
  and `sin(x)/x`, not `exp(-I*x)/x` and `exp(I*x)/x`).
- **Systems** `Y' = A(x) Y + b(x)` (`sympy_extras.solvers.linear_systems`):
  a cyclic vector turns the system into a scalar equation solved by the
  same machinery, rational solutions by Barkatou's method, variation of
  constants; see [Linear systems](#linear-systems-with-rational-coefficients).

`linear_ode`, `factorization`, `irregular` and `special` are native
(core expressions, the native polynomials, roots, number fields, linear
algebra and simplification); their SymPy faces are `linear_ode_sympy`,
`factorization_sympy`, `irregular_sympy` and `special_sympy`; the
examples below are native. The quadratures come from the native verified
indefinite integration (`sympy_extras.integrals.indefinite.closed_antiderivative`,
an integral it cannot do left as the unevaluated
`sympy_extras.integrals.integral.Integral`); the last resort on the
reduced equations is the native classical hints of
`sympy_extras.solvers.dsolve` (constant coefficients, Euler's equations,
the reduction to the lowest derivative), and the Grassmann–Plücker
relations of Beke's method are solved by the native port of SymPy's
`solve` (`sympy_extras.solvers.solvers.solve_system`).

```python
>>> from sympy_extras.matrices import ExprMatrix
>>> from sympy_extras.solvers.special import special_solutions
>>> from sympy_extras.solvers.linear_systems import dsolve_linear_system
>>> n = symbols('n')
>>> y = Function('y')(x)
>>> special_solutions(y.diff(x, 2) + x*y, y)
[sqrt(x)*besselj(1/3, 2*x**(3/2)/3), sqrt(x)*besselj(-1/3, 2*x**(3/2)/3)]
>>> special_solutions(x**2*y.diff(x, 2) + x*y.diff(x) + (x**2 - n**2)*y, y)
[besselj(n, x), bessely(n, x)]
>>> dsolve_linear_system(ExprMatrix.from_rows([[1/x, 1], [0, 1/x]]), x)
[ExprMatrix([[x], [0]]), ExprMatrix([[x**2], [x]])]

```

### Factorisation of linear differential operators

`LinearOperator` is an element of the Ore ring `K[D]`, `K = Q(x)` (extended
by the constants of the coefficients), where `D a = a D + a'`: `*` is the
composition, `right_divmod` the Euclidean division on the right, and
`gcrd`, `lclm` the greatest common right divisor (the common solutions)
and the least common left multiple (the sums of solutions).

A right factor `R` of order `k` of `L` is determined by the Wronskian
matrix of `k` solutions: `R(y) = Wr(y_1, ..., y_k, y)/Wr(y_1, ..., y_k)`,
whose coefficients are ratios of `k x k` minors of the Wronskian matrix
of `L`. The minors satisfy a linear system (the `k`-th exterior power,
`L.exterior_power(k)` in scalar form), and `R` has rational coefficients
exactly when the minors are hyperexponential; the vector must also be
decomposable (the Grassmann–Plücker relations), which is a system of
quadratic equations when several hyperexponential solutions differ by
rational factors. This is **Beke's algorithm** (1894), in the form of
Schwarz (1989) and Bronstein (1994). `right_factor(L, k)` finds a right
factor, `left_factor(L, k)` a left one (the adjoint of a right factor of
the adjoint), and `factor_operator(L)` a factorisation into factors which
are proven irreducible when every search was exhaustive
(`hyperexponential_search` says when it is not: irrational exponents,
exponential parts with leading coefficients outside the field of the
point); for second order factors Kovacic's algorithm decides it.

`dsolve_linear` uses the factorisation for equations of order three and
more: the solutions of the right factor, then for each solution `z` of
the left factor a solution of `R(y) = z` by variation of parameters,
with the integrals left unevaluated when SymPy cannot evaluate them.

```python
>>> from sympy_extras.core import Integer
>>> from sympy_extras.solvers.linear_ode import LinearOperator, gcrd, lclm, dsolve_linear
>>> from sympy_extras.solvers.factorization import factor_operator, right_factor, left_factor
>>> zero, one = Integer(0), Integer(1)
>>> D = LinearOperator([zero, one], x)
>>> A = LinearOperator([-x, zero, one], x)          # Airy: y'' - x y
>>> B = LinearOperator([one, 1/x, one], x)          # Bessel of order 0
>>> F = factor_operator(B*A)
>>> F.factors, F.irreducible
((LinearOperator([1, 1/x, 1], x), LinearOperator([-x, 0, 1], x)), (True, True))
>>> F.expand() == B*A
True
>>> right_factor((D - LinearOperator([1/x], x))*A, 2) == A
True
>>> left_factor(A*(D - LinearOperator([1/x], x)), 2) == A
True
>>> gcrd(A*D, B*D)
LinearOperator([0, 1], x)
>>> lclm(D - LinearOperator([one], x), D).coefficients
(0, -1, 1)
>>> y = Function('y')(x)
>>> equation = ((D - LinearOperator([one], x))*A)(y)
>>> equation
x*y(x) - x*Derivative(y(x), x) - y(x) - Derivative(y(x), (x, 2)) + Derivative(y(x), (x, 3))
>>> len(dsolve_linear(equation, y))
3

```

The third solution of the last equation solves `y'' - x y = exp(x)`, written
with integrals of Airy functions (as modified Bessel functions). Before the
factorisation, `dsolve_linear` found no solution of this equation: it has
no hyperexponential solution to reduce the order with.

Not implemented: van Hoeij's local method (factors from the generalised
exponents at one singular point, much faster than the associated
equations for high orders) and the eigenring.

### Third order equations through second order ones

`sympy_extras.solvers.third_order` solves irreducible third order
equations whose solutions are written through those of a second order
equation (Singer 1985; van Hoeij, ISSAC 2007):

- a **symmetric square** of `L2 = D**2 + p D + q` (`symmetric_square_root`,
  van Hoeij's formulas (1), (2)): the products `w1**2, w1*w2, w2**2` of a
  basis of `L2`, solved by `dsolve_linear` (Kovacic's algorithm, the Bessel,
  Whittaker and Gauss equations of `solvers.special`);
- an equation **gauge equivalent** to a symmetric square (van Hoeij's
  ReduceOrder 3 -> 2, `reduce_to_second_order`): the exponential solution
  `u` of the symmetric square of the operator (order six), a conic over
  `Q(x)` solved by the lattice method of van Hoeij and Cremona
  (`conic_point`), the gauge transformation `R` it gives and its inverse
  (`gauge_image`); the solutions are `sqrt(u)*exp(-Integral(a2/3))*S(wa*wb)`;
- a **generalized hypergeometric** equation `0F2`, `1F2`, `2F2` or `3F2` of
  an argument `lam*(x - c)**k` or `lam/x**k` (`hypergeometric_third_order`),
  read from the two terms of the operator in `theta = (x - c) D`.

`third_order_solutions(coefficients, x)` tries them in this order and
returns a basis or `None`.

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.solvers.third_order import third_order_solutions, reduce_to_second_order
>>> nu = Symbol('nu')
>>> third_order_solutions([4*x, 4*x**2 + 1 - 4*nu**2, 3*x, x**2], x)   # Bessel's equation squared
[besselj(nu, x)**2, besselj(nu, x)*bessely(nu, x), bessely(nu, x)**2]
>>> third_order_solutions([-x, zero, zero, one], x)                   # y''' = x y
[x**2*hyper((), (5/4, 3/2), x**4/64), x*hyper((), (3/4, 5/4), x**4/64), hyper((), (1/2, 3/4), x**4/64)]
>>> reduce_to_second_order([12/(x*(x - 1)), -4*(4*x**2 - 2*x + 1)/x**2, -1/(x*(x - 1)), one], x).second_order
LinearOperator([(2 - 4*x)/x, 0, 1], x)

```

The last one is van Hoeij's example (ISSAC 2007, 2.3), gauge equivalent to
the symmetric square of `D**2 - (4*x - 2)/x`, whose solutions are modified
Bessel functions. A conic without a point over `Q(x)` because of a factor
of degree two or more of its coefficients (`X**2 + x*Y**2 - (x**2 + 1)*Z**2`)
is refused, as are logarithmic points of the hypergeometric equations
(exponents differing by a multiple of `k` at both ends) and coefficients
with algebraic numbers in the gauge case.

## Linear systems with rational coefficients

`sympy_extras.solvers.linear_systems` solves `Y' = A(x) Y + b(x)` with `A`
an `n x n` matrix of rational functions. SymPy's `dsolve` solves systems
with constant coefficients, systems whose matrix commutes with its
antiderivative, and a few special types of two and three equations.

The module is native: it takes and returns the `ExprMatrix` of core
expressions, with the native scalar solvers, polynomials, linear algebra
(over the field of rational functions) and simplification; its SymPy face
`linear_systems_sympy` keeps the API on SymPy matrices; the examples below
are native. The antiderivatives of rational functions are native
(`rational_integral`: `ratint_ratpart` and `ratint_logpart` of
`integrals.risch.rationaltools`, with the native `RootSum` of
`polys.rootoftools`). SymPy's `integrate` (Liouville's formula, variation
of constants) is native too, and so is the last resort for a
fundamental matrix, SymPy's `linodesolve` of a matrix `A = g'(x) M` with
`M` constant: `exp(M g(x))` by the native matrix exponential.

- **Cyclic vectors** (`cyclic_reduction`, `cyclic_vector`,
  `system_to_scalar`): for a row vector `c`, `u = c Y` has the derivatives
  `u^(k) = c_k Y`, `c_{k+1} = c_k A + c_k'`; when `c_0, ..., c_{n-1}` are
  independent (`c` is *cyclic*) `u` satisfies a scalar equation of order
  `n` and `Y = M^-1 (u, u', ..., u^(n-1))` maps its solutions to those of
  the system. The unit vectors are tried first, then seeded random
  vectors with constant and then polynomial entries (a generic vector is
  cyclic: Katz, Churchill–Kovacic); every choice is checked.
- **`dsolve_system(A, x, b=None)`** returns a `LinearSystemSolution`: the
  `fundamental` matrix (its columns are independent solutions), a
  `particular` solution, and `complete`, `True` when every solution is
  `fundamental * C + particular` and `None` when the solvers found fewer
  than `n` columns. The scalar equation goes through `dsolve_linear`'s
  solvers, so equations of order three and more are factored (Beke), and
  the matrix exponential of a constant system (Putzer) and SymPy's
  `linodesolve` are tried when they fall short. With parameters in `A`
  or `b`, the isolated values where the fundamental matrix or the
  particular solution is undefined, or the fundamental matrix singular,
  get `Piecewise` cases, the system solved again there and checked:
  `[[a, 1], [0, 0]]` has the fundamental matrix `[[1, exp(a*x)], [-a, 0]]`
  with the case `[[1, x], [0, 1]]` at `a = 0`.
- **Rational solutions** (`rational_system_solutions`, Barkatou 1999): the
  pole order of a rational solution at a simple pole of `A` is bounded by
  the negative integer eigenvalues of the residue (found over Q through a
  resultant for irrational poles), and its degree by the integer
  eigenvalues of `lim x A` at infinity; at a higher order pole with an
  invertible leading matrix there is no rational solution at all.
  Otherwise the bound comes from the scalar equation of a cyclic vector
  (Moser's reduction is not implemented). The numerators then solve a
  linear system. The inhomogeneous system has a rational particular
  solution when the augmented system `(Y, 1)` has one.
- **Hyperexponential solutions** (`hyperexponential_system_solutions`):
  those of the scalar equation, mapped back.
- **Inhomogeneous systems**: a rational particular solution first, then
  variation of constants `Y = Phi Integral(Phi^-1 b)` by Cramer's rule, with
  `det Phi` from Liouville's formula.
- **Real forms**: a real system (no `I` in `A` or `b`) gets a real
  fundamental matrix, the real and imaginary parts of the columns
  `exp(I*w*x)*(u + I*v)` with a conjugate partner: `cos(x), sin(x)` for
  `exp(I*x), exp(-I*x)`. SymPy's `dsolve` does the same for constant
  coefficients.
- **Coefficients which are not rational** (`cos(x)`, `exp(x)`,
  `sqrt(x)`, where the cyclic vectors and the rational solutions do not
  apply): block triangular systems, split by the strongly connected
  components of the graph of the coefficients, are solved block after
  block (`exp(Integral(a))` for a block of one function); a matrix which
  commutes with its antiderivative `B` gives `exp(B)` by Putzer's
  algorithm. The `reduction` of the result is `None`.

```python
>>> from sympy_extras.functions import exp
>>> from sympy_extras.simplify.simplify import simplify
>>> from sympy_extras.solvers.linear_systems import dsolve_system, rational_system_solutions
>>> A = ExprMatrix.from_rows([[0, 1], [2/x**2, 0]])
>>> S = dsolve_system(A, x)
>>> S.fundamental
ExprMatrix([[1/x, x**2], [-1/x**2, 2*x]])
>>> S.complete
True
>>> rational_system_solutions(ExprMatrix.from_rows([[-1/x, 0], [1, 0]]), x)
[ExprMatrix([[0], [1]])]
>>> b = ExprMatrix.from_rows([[2*exp(-x)], [3*x]])
>>> S = dsolve_system(ExprMatrix.from_rows([[-2, 1], [1, -2]]), x, b)
>>> residual = S.particular.diff(x) - ExprMatrix.from_rows([[-2, 1], [1, -2]])*S.particular - b
>>> residual.applyfunc(simplify).transpose()
ExprMatrix([[0, 0]])

```

Not implemented: Moser's and Barkatou's reductions (super-irreducible and
simple forms), so the local bounds at irregular singular points come from
the scalar equation, whose cyclic vector may add apparent singularities
and large coefficients; Barkatou's companion block diagonal form for
systems that decompose; exponential solutions computed on the system
itself (the generalised exponents of a system); and the local data at
irregular points (formal solutions, Stokes phenomena).

## Systems of differential equations written as equations

`sympy_extras.solvers.ode_systems` (native; the face `ode_systems_sympy`)
takes a system with SymPy's calling convention, `solve_ode_system([Eq(x(t).diff(t),
y(t)), ...], [x(t), y(t)])`, with equations of any order which need not
be solved for the derivatives, and returns a list of families (one list of
`Eq(f(t), ...)` per branch, or relations when the solutions are implicit).
SymPy's `dsolve` rejects most of these systems: equations of order two
with a forcing term, systems not in normal form, differential-algebraic
systems, nonlinear systems beyond a few types.

- **Linear systems** (any coefficients): while the leading matrix of the
  highest derivatives is singular, a function appearing without
  derivatives is eliminated through its equation, or a vector of the left
  kernel of the leading matrix combines the equations into one of lower
  order (row reduction of a matrix of differential operators). Then the
  system is solved for its leading derivatives, written as a first order
  system and solved by `dsolve_system`, with the cases of the
  parameters. Differential-algebraic systems with variable coefficients
  (`x' = t*y, y = x`) are reduced so; a system whose equations are
  dependent has no family (`[]`).
- **Nonlinear systems** in normal form are split into the strongly
  connected components of the graph of their dependencies and solved
  component after component (a triangular system needs only scalar
  equations, solved by `solve_ode`); the constants of the components are
  named apart.
- **Planar autonomous systems** `x' = P(x, y), y' = Q(x, y)`: in polar
  coordinates when the field commutes with the rotations; otherwise by
  the orbits of `dy/dx = Q/P` and a quadrature for the motion along them
  (left as an `Integral` when it has no closed form, as in `dsolve`).
- **First integrals**: `polynomial_first_integrals(field, variables,
  degree)` finds the polynomial first integrals of an autonomous system
  up to a degree by undetermined coefficients; `n - 1` independent ones
  reduce a system of `n` equations (the free rigid body) to a quadrature.
- `check_ode_system(equations, family)`: `True` when an explicit family
  solves the system (proved, or at sample points), `False` when it does
  not, `None` for relations.

```python
>>> from sympy_extras.core import Eq
>>> from sympy_extras.solvers.ode_systems import solve_ode_system, polynomial_first_integrals
>>> T, K, U, V, W = symbols('t k u v w')
>>> X, Y = Function('x')(T), Function('y')(T)
>>> solve_ode_system([Eq(X.diff(T, 2), -2*X + Y), Eq(Y.diff(T, 2), X - 2*Y)], [X, Y])
[[Eq(x(t), C1*cos(t) - C2*sin(t) + C3*cos(sqrt(3)*t) - C4*sin(sqrt(3)*t)), Eq(y(t), C1*cos(t) - C2*sin(t) - C3*cos(sqrt(3)*t) + C4*sin(sqrt(3)*t))]]
>>> solve_ode_system([Eq(X.diff(T), Y), Eq(X, sin(T))], [X, Y])
[[Eq(x(t), sin(t)), Eq(y(t), cos(t))]]
>>> solve_ode_system([Eq(X.diff(T), X - X*Y), Eq(Y.diff(T), -Y + X*Y)], [X, Y])
[[Eq(x(t) + y(t) - log(x(t)) - log(y(t)), C1)]]
>>> polynomial_first_integrals([V*W, -U*W, -K**2*U*V], [U, V, W], 2)
[u**2 + v**2, k**2*u**2 + w**2]

```

Not done: first integrals which are not polynomial (Darboux polynomials
of systems of more than two equations), nonlinear systems not in normal
form (the leading derivatives not linear), and nonlinear
differential-algebraic systems.

## First order equations of Riccati, Abel, Chini and d'Alembert–Lagrange type

`sympy_extras.solvers.first_order` linearises Riccati equations
`y' = a y**2 + b y + c` (`y = -u'/(a u)`) and solves the linear equation
with Kovacic's algorithm or in special functions, so that Riccati
equations without rational particular solutions (which SymPy's hints
need) get Bessel or hypergeometric general solutions; it solves Chini's
equation `y' = f(x) y**n + g(x) y + h(x)` and Abel's equations of the
first and second kind in the constant-invariant cases (implicit
solutions), and d'Alembert–Lagrange equations `y = x F(y') + G(y')`
parametrically. SymPy has hints for Bernoulli, Riccati (rational
particular solutions) and Clairaut equations only.

Equations of higher degree in `y'` (`higher_degree_ode`, reached by
`solve_ode`) are solved as Clairaut's equation with its envelope,
d'Alembert–Lagrange equations as relations through the branches of `y'`
(with the lines the parametric solution loses), equations solvable for
`y` or for `x`, and their singular solutions from the `p`-discriminant
(`singular_solutions`). `solve_ode` makes an implicit solution explicit
when every branch of its inverse solves the equation wherever it is real
(`sympy_extras.solvers.implicit_forms`; the convention is in
`docs/conventions.md`, "Implicit solutions made explicit").

```python
>>> from sympy_extras.solvers.first_order import lagrange_ode, abel_ode, riccati_ode
>>> riccati_ode(y.diff(x) + y**2 - 2/x**2, y)
Eq(y(x), (2*C1*x**3 - 1)/(C1*x**4 + x))
>>> lagrange_ode(Eq(y, 2*x*y.diff(x) + y.diff(x)**2), y)
[Eq(x, C1/p**2 - 2*p/3), Eq(y(x), (6*C1 - p**3)/(3*p))]
>>> abel_ode(y.diff(x) - y**3 - 3*y**2 - 3*y, y)     # doctest: +ELLIPSIS
Eq(..., C1 + x)

```

```python
>>> from sympy_extras.core import Rational
>>> from sympy_extras.solvers.kovacic import dsolve_kovacic, liouvillian_solution
>>> n = symbols('n')
>>> y = Function('y')(x)
>>> dsolve_linear(x*y.diff(x, 2) - (x + 2)*y.diff(x) + 2*y, y)
[x**2 + 2*x + 2, exp(x)]
>>> dsolve_kovacic(y.diff(x, 2) + y.diff(x)/x + (1 - 1/(4*x**2))*y, y)
[exp(I*x)/sqrt(x), exp(-I*x)/sqrt(x)]
>>> liouvillian_solution(1/x - Rational(3, 16)/x**2, x).case
2
>>> liouvillian_solution(x, x) is None
True

```

## Linear recurrences: hypergeometric and d'Alembertian solutions

`sympy_extras.solvers.recurr` solves linear recurrences with polynomial
(or rational) coefficients, `p_d(n) y(n + d) + ... + p_0(n) y(n) = f(n)`.
SymPy's `rsolve` finds polynomial, rational and hypergeometric solutions
(Petkovšek's Hyper) and nothing else: for `y(n + 1) = (n + 1) y(n) + 1` it
returns `None`, and for the recurrence of the harmonic numbers,
`(n + 2) y(n + 2) = (2n + 3) y(n + 1) - (n + 1) y(n)`, it returns the
constants and misses `H_n`. The module adds the **d'Alembertian
solutions** of Abramov and Petkovšek, the nested indefinite sums of
hypergeometric terms, which are exactly the solutions of the operators
that factor into first order factors over the rational functions:

- `rsolve_polynomial(coefficients, n)`: the polynomial solutions, with the
  degree bound from the first nonvanishing polynomial `b_k(e)` of
  `L[n^e] = sum b_k(e) n^(D + e - k)`;
- `rsolve_hypergeometric(coefficients, n)`: Petkovšek's algorithm, written
  from the paper: `a | p_0`, `b | p_d(n - d + 1)` with
  `gcd(a(n), b(n + h)) = 1` for `h >= 0` (decided by comparing the
  irreducible factors of `a` and `b` under integer shifts, which is far
  cheaper than the resultant), `z` from the leading coefficients, `c` a
  polynomial solution of the auxiliary recurrence; the terms are grouped
  into similarity classes (the quotient of their ratios is `q(n + 1)/q(n)`
  for a polynomial `q`, a polynomial solution of a first order
  recurrence), so that the result is a basis; `gosper_form` gives the
  Gosper–Petkovšek form of a ratio;
- `rsolve_dalembertian(coefficients, n)`: a hypergeometric solution `h`
  gives `L = L' (N - r)`, the substitution `y = h sum z` reduces the order
  by one, and the solutions are `h` and the `h sum_{k < n} z(k)` for the
  d'Alembertian solutions `z` of the reduced equation; the hypergeometric
  solutions are listed first and a maximal independent subset is returned
  (independence decided from the values at `d` consecutive points past
  the roots of the leading coefficient, which determine a solution);
- `rsolve_linear(equation, y(n), init=None)`: the equation written with
  `y(n + i)` (negative shifts and rational coefficients allowed), the
  general solution with constants `C0, C1, ...`, a particular solution
  when the right-hand side is a sum of hypergeometric terms (each term
  `f_j` is annihilated by `N - f_j(n + 1)/f_j(n)`; a d'Alembertian solution
  `u` of the operator of order `d + 1` has `L u = kappa f_j` with a
  constant `kappa`, read off at one point), the constants from the initial
  values; `None` when the d'Alembertian solutions do not span the solution
  space.

The solutions are written with `factorial`, `RisingFactorial`, `Product`
(for the irreducible factors of degree two and more), `Sum` and `z**n`;
the sums the summation (SymPy's, ported) evaluates without special
functions are evaluated (`harmonic(n)` for the harmonic numbers,
`2**n - n - 1` for `y(n + 1) = 2 y(n) + n`;
`Sum(1/factorial(k + 1), (k, 0, n - 1))` is kept because the summation
writes it with the incomplete gamma function). A product
whose factor vanishes at a nonnegative integer starts after it, and the
solution holds from there.
Every solution is checked by substitution at six consecutive integers
before it is returned (`is_recurrence_solution`).

The module is native: it takes and returns expressions of the core and
does not import SymPy (`zeilberger_sum`, native too, calls it directly). The
coefficients are dense polynomials in `n` over `QQ`, over the rational
functions `QQ(a, b, ...)` of the parameters, or over a number field
`QQ(alpha)` for one radical `alpha`; a root `z` outside the field is
adjoined (an `AlgebraicField` over `QQ`, a simple extension of `QQ(a, ...)`
otherwise: `sqrt(a)**n` for `y(n + 2) = a y(n)`). The d'Alembertian
reduction needs a factorisation over the field of the hypergeometric
solution it reduces with, which exists over `QQ`, `QQ(a, ...)` and the
number fields over `QQ`; the roots of degree five and more that the
ported `roots` does not find (SymPy's `CRootOf`) are left out, and the
closed forms of the sums are computed without a time limit.

```python
>>> from sympy_extras.core import Eq, Function, Symbol
>>> from sympy_extras.solvers.recurr import rsolve_linear, rsolve_dalembertian, rsolve_hypergeometric
>>> n = Symbol('n')
>>> u = Function('u')
>>> rsolve_linear(u(n + 1) - (n + 1)*u(n) - 1, u(n))
C0*factorial(n) + factorial(n)*Sum(1/factorial(k + 1), (k, 0, n - 1))
>>> rsolve_linear(Eq((n + 2)*u(n + 2), (2*n + 3)*u(n + 1) - (n + 1)*u(n)), u(n), {u(0): 0, u(1): 1})
harmonic(n)
>>> rsolve_linear(u(n + 1) - n*(u(n) + u(n - 1)), u(n), {u(0): 1, u(1): 0})   # derangements
-factorial(n)*Sum((-1)**k/factorial(k + 1), (k, 0, n - 1)) + factorial(n)
>>> rsolve_linear(u(n + 2) - u(n + 1) - u(n), u(n), {u(0): 0, u(1): 1})
-sqrt(5)*(1/2 - sqrt(5)/2)**n/5 + sqrt(5)*(1/2 + sqrt(5)/2)**n/5
>>> rsolve_hypergeometric([n**2 + 1, -(n + 1)], n)
[Product(k**2 + 1, (k, 0, n - 1))/factorial(n)]
>>> rsolve_dalembertian([n + 1, -(n + 3), 1], n)
[factorial(n), factorial(n)*Sum(1/factorial(k + 1), (k, 0, n - 1))]
>>> rsolve_dalembertian([-(n + 1), -1, 1], n)    # the involution numbers: no d'Alembertian solution
[]

```

On random operators `(N - r_3)(N - r_2)(N - r_1)` with ratios made of
small linear factors, the solver returns the full basis of `d`
independent solutions (the oracle used in the tests, each solution also
verified by substitution).

## Guessing recurrences and equations from the first terms

`sympy_extras.concrete.guess` goes the other way: from the first terms of
a sequence to an equation, which the solvers above then solve. Three
kinds of equations with polynomial coefficients are searched, each a
linear problem in the unknown coefficients (Salvy–Zimmermann's gfun,
Kauers' Guess):

- `guess_recurrence(terms)`: `sum_i p_i(n) a(n + i) = 0`;
- `guess_differential_equation(terms)`: `sum_k q_k(x) f^(k)(x) = 0`
  (possibly with a polynomial right-hand side) for the generating
  function `f = sum a(n) x**n`;
- `guess_algebraic_equation(terms)`: `sum_k q_k(x) f**k = 0` (degree one:
  a rational generating function).

An equation is accepted only when the linear system has `margin` (three
by default) more equations than unknowns, so that it has passed that many
independent checks; among the orders and degrees which the number of
terms allows, the one with the fewest coefficients is returned. The
search runs modulo the prime `2**61 - 1` (for each order the largest
degree, then the smallest by bisection) and the exact null space is
computed once. `guess_closed_form(terms, n)` solves the recurrence with
`rsolve_linear`, the initial values taken after the last zero of the
leading coefficient, and checks the expression on every term.

```python
>>> from math import comb
>>> from sympy_extras.core import Function, Symbol
>>> from sympy_extras.concrete.guess import (guess_recurrence, guess_differential_equation,
...     guess_algebraic_equation, guess_closed_form)
>>> n, x = Symbol('n'), Symbol('x')
>>> apery = [sum(comb(m, k)**2*comb(m + k, k)**2 for k in range(m + 1)) for m in range(20)]
>>> apery[:5]
[1, 5, 73, 1445, 33001]
>>> guess_recurrence(apery).as_expr(Function('a'), n)
(-34*n**3 - 153*n**2 - 231*n - 117)*a(n + 1) + (n**3 + 3*n**2 + 3*n + 1)*a(n) + (n**3 + 6*n**2 + 12*n + 8)*a(n + 2)
>>> motzkin = [1, 1, 2, 4, 9, 21, 51, 127, 323, 835, 2188, 5798, 15511, 41835]
>>> guess_algebraic_equation(motzkin).as_expr(x, Symbol('f'))
f**2*x**2 + f*(x - 1) + 1
>>> guess_closed_form([1, 0, 1, 2, 9, 44, 265, 1854, 14833, 133496, 1334961, 14684570], n)
-factorial(n)*Sum((-1)**k/factorial(k + 1), (k, 0, n - 1)) + factorial(n)

```

The first is Apéry's recurrence for `zeta(3)`; with 40 terms
`guess_differential_equation` finds the differential equation of order
three of their generating function. A guess is a conjecture which holds
on the terms given: a few exceptions to a pattern are absorbed by a
coefficient vanishing at them, and more terms settle such a case.

## The Z-transform and its inverse

`sympy_extras.concrete.ztransform` has the unilateral Z-transform
$F(z) = \sum_{n \ge 0} f(n) z^{-n}$ of a sequence and its inverse, on the
typed core.

`z_transform(f, n, z)` handles linear combinations of

| sequence | transform |
|---|---|
| `n**k * a**n` (`exp(c*n)` included) | rational: `z/(z - a)` and the rule $n f(n) \mapsto -z F'(z)$ |
| `n**k * a**n * cos(w*n + p)`, `... * sin(w*n + p)`, products and powers of sines and cosines (linearised) | rational, denominator `z**2 - 2*a*z*cos(w) + a**2` |
| `n**k * a**n / factorial(n)` | `exp(a/z)` and its derivatives |
| `n**k * a**n / (n + m)`, `m = 1, 2, ...` | `(z/a)**m * (-log(1 - a/z) - sum((a/z)**j/j, j < m))` |
| `KroneckerDelta(n, m)` times anything | the value at `m` times `z**-m` |
| `g(n) * Heaviside(n - m, 1)` (the unit step delayed by `m`; `Heaviside(n - m)` counts the term at `m` half) | `z**-m` times the transform of `g(n + m)` |

and raises `NotImplementedError` otherwise.

`inverse_z_transform(F, z, n)` inverts every rational function of `z`
(symbols as parameters) which is finite at infinity, provided its poles
are found in radicals: the polynomial part in $1/z$ gives impulses, and
the partial fractions over each irreducible factor of the denominator are
computed in the extension field the factor defines, once for all its
roots. A quadratic factor with rational coefficients and complex poles
is written with a cosine and a sine.

```python
>>> from sympy_extras.core import Symbol, pi
>>> from sympy_extras.functions import cos, sin, factorial
>>> from sympy_extras.concrete.ztransform import z_transform, inverse_z_transform
>>> n, z, a, w = Symbol('n'), Symbol('z'), Symbol('a'), Symbol('w')
>>> z_transform(a**n, n, z), z_transform(n**2, n, z)
(z/(-a + z), (z**2 + z)/(z**3 - 3*z**2 + 3*z - 1))
>>> z_transform(sin(w*n), n, z), z_transform(a**n/factorial(n), n, z)
(z*sin(w)/(z**2 - 2*z*cos(w) + 1), exp(a/z))
>>> inverse_z_transform(z/((z - 1)*(z - 2)), z, n), inverse_z_transform(z*(z + 1)/(z - 1)**3, z, n)
(2**n - 1, n**2)
>>> inverse_z_transform(z/(z**2 - z - 1), z, n)
-sqrt(5)*(1/2 - sqrt(5)/2)**n/5 + sqrt(5)*(1/2 + sqrt(5)/2)**n/5
>>> inverse_z_transform(z/(z**2 - z + 1), z, n), inverse_z_transform(1/(z - a), z, n)
(2*sqrt(3)*sin(pi*n/3)/3, a**n/a - KroneckerDelta(0, n)/a)

```

The sequences are those for $n \ge 0$. Not done: the bilateral transform
and regions of convergence, inverses of non-rational functions, rational functions whose
coefficients involve `sqrt(2)` or `cos(w)`, and difference equations
solved through the transform (`solvers.recurr` solves them directly).

## Exponential Diophantine equations

`sympy_extras.solvers.exponential_diophantine` solves two families
completely, with a proof that nothing is missed.

`pillai(a, b, c)` returns all the non-negative integers `x, y` with
`a**x - b**y = c` (`a, b >= 2`, `c != 0`). For multiplicatively
dependent bases the equation is `g**u - g**v = c` and the smaller power
divides `c`. Otherwise `Lambda = x log a - y log b = log(1 + c/b**y)` is
a non-zero linear form in two logarithms with `|Lambda| <= 2 |c|/b**y`,
and the theorem of Baker and Wüstholz bounds `y` (by about `10**11`);
the continued fraction of `log b/log a` reduces the bound: a solution
beyond a few dozen would make `x/y` a convergent approximating too well
for the partial quotients met below the Baker bound. The rest is
searched with exact integers.

`exponential_polynomial_roots(terms)` returns all the integers `n` with
`sum p_i(n) a_i**n = 0` (rational polynomials, positive rational bases):
beyond a bound which is logarithmic in the coefficients the term of the
largest base dominates wherever its polynomial does not vanish, and the
zeros beyond it are the common zeros of that polynomial and of the sum
of the other terms, found recursively; negative `n` by the mirrored sum.

```python
>>> from fractions import Fraction
>>> from sympy_extras.solvers.exponential_diophantine import pillai, exponential_polynomial_roots
>>> pillai(3, 2, 1)
[(1, 1), (2, 3)]
>>> pillai(2, 3, 13)
[(4, 1), (8, 5)]
>>> pillai(13, 3, 10)
[(1, 1), (3, 7)]
>>> one = [Fraction(1)]
>>> exponential_polynomial_roots([(one, Fraction(3)), (one, Fraction(4)), ([Fraction(-1)], Fraction(5))])    # 3**n + 4**n = 5**n
[2]
>>> exponential_polynomial_roots([(one, Fraction(2)), ([Fraction(-1), Fraction(0), Fraction(0)], Fraction(1))])   # 2**n = n**2
[2, 4]

```

With coefficients, `pillai(a, b, c, r, s)` solves `r a**x - s b**y = c`:
the linear form has the third logarithm `log(r/s)`, the Baker–Wüstholz
bound for three logarithms is reduced by the lemma of Baker and Davenport
(Dujella–Pethő: a convergent `p/q` of `log a/log b` with `q log(r/s)/log
b` far from an integer), and a coefficient made of the primes of the
bases, `(r/s)**k = a**i b**j`, brings back two logarithms and continued
fractions.

```python
>>> pillai(5, 2, -3, s=2)          # 5**x - 2*2**y = -3: 125 - 128
[(0, 1), (1, 2), (3, 6)]

```

Not covered: more than two exponentials (S-unit equations, which need
the LLL reduction of `polys.lattice`), unknown bases.

## Exact linear programming with certificates

`sympy_extras.solvers.simplex.linear_program(c, A, b)` maximises `c . x`
on `A x <= b` over the rationals (unknowns of either sign) by the
two-phase simplex method in exact arithmetic with Bland's rule, and
returns a certificate with every answer, checked by a few products
whatever the method did:

- *optimal*: the point and multipliers `y >= 0` with `y^T A = c` and
  `y . b = c . x` (strong duality);
- *infeasible*: `y >= 0` with `y^T A = 0` and `y . b < 0` (Farkas' lemma);
- *unbounded*: a feasible point and a ray `d` with `A d <= 0`, `c . d > 0`.

`linear_feasible(A, b, strict)` decides systems with strict inequalities
on chosen rows (a common slack is maximised) and returns a point: the
linear fragment of real arithmetic, without a cylindrical decomposition.

```python
>>> from sympy_extras.solvers.simplex import linear_program, linear_feasible
>>> r = linear_program([5, 4, 3], [[2, 3, 1], [4, 1, 2], [3, 4, 2], [-1, 0, 0], [0, -1, 0], [0, 0, -1]], [5, 11, 8, 0, 0, 0])
>>> r.value == 13, r.point == [2, 0, 1], r.dual == [1, 0, 1, 0, 3, 0]
(True, True, True)
>>> linear_program([0, 0], [[1, 1], [-1, 0], [0, -1]], [-1, 0, 0]).dual == [1, 1, 1]      # x + y <= -1, x, y >= 0
True
>>> linear_feasible([[1], [-1]], [1, -1], [True, False]) is None                      # x < 1 and x >= 1
True

```

`integer_program(c, A, b)` maximises over the integer points by branch
and bound on the exact relaxations. It always terminates, also on an
unbounded polyhedron without integer points: an integer optimum, if
there is one, lies within `n Delta(A)` of the optimum of the relaxation
(Cook, Gerards, Schrijver and Tardos), and a polyhedron with integer
points has one of size `(n + 1) Delta([A b])`; `Delta`, the largest
subdeterminant, is bounded by Hadamard's inequality, and the search
stays in these boxes.

```python
>>> from sympy_extras.solvers.simplex import integer_program
>>> integer_program([5, 4], [[6, 4], [1, 2], [-1, 0], [0, -1]], [24, 6, 0, 0])      # the relaxation: 21 at (3, 3/2)
IntegerProgramResult('optimal', value=20, point=[4, 0])
>>> integer_program([0, 0], [[3, -3], [-3, 3]], [2, -1]).status                     # 1/3 <= x - y <= 2/3
infeasible

```

`eliminate_variables(A, b, variables, strict)` projects a system onto
the other unknowns by Fourier–Motzkin elimination (quantifier elimination
for existential linear formulas): the upper and the lower bounds of the
eliminated unknown are combined, a combination being strict when one of
the two is, and the inequalities a linear program proves redundant are
removed after each unknown.

```python
>>> from sympy_extras.solvers.simplex import eliminate_variables
>>> shadow = eliminate_variables([[-1, 0], [0, -1], [1, 1]], [0, 0, 1], [1])     # the triangle, without y
>>> sorted(zip(shadow.A, shadow.b)) == [([-1], 0), ([1], 1)]
True

```

None of this is called yet by `ask`, `satisfiable` or `resolve`, which
still send linear formulas to virtual substitution and Cooper's method.

## Darboux polynomials and the Prelle–Singer procedure

`sympy_extras.solvers.darboux` solves `y' = P(x, y)/Q(x, y)` with
polynomial `P` and `Q` by Darboux's method: the *Darboux polynomials*
of the field `D = Q d/dx + P d/dy` (`D f = g f` with a polynomial
cofactor `g`, their zero sets are solution curves) and the
*exponential factors* `exp(A/B)` (`D(A/B)` a polynomial) are searched up
to a degree bound, and a linear system for the exponents gives either a
first integral `prod f_i**c_i exp(...)` at once (a vanishing combination
of the cofactors) or a Darboux integrating factor `R` (`sum c_i g_i = -div
D`), whose quadrature is the first integral. Prelle and Singer proved
that an equation with an elementary first integral has such an
integrating factor with rational exponents, Singer that a Liouvillian
first integral comes with exponential factors: within the degree bound
the procedure is complete. The Darboux polynomials of degree `N` are
found from their highest degree part (a product of factors of `x P_d -
y Q_d`, or any form when that vanishes), the rest by linear propagation
and a parametric elimination in the few cofactor coefficients left.
SymPy's `dsolve` has nothing of the kind; `dsolve_first_order` tries it
after the Riccati, Abel and Chini classes. The module works on the core
(the polynomials over `QQ`, number fields and fields of parameters are the
typed ones, the quadratures those of the native indefinite integration);
`sympy_extras.solvers.darboux_sympy` is its face on SymPy objects; the
examples below are native.

```python
>>> from sympy_extras.solvers.darboux import (darboux_polynomials, darboux_integrating_factor,
...     darboux_first_integral, prelle_singer)
>>> from sympy_extras.core import Symbol
>>> x, Y = Symbol('x'), Symbol('y')
>>> darboux_polynomials(Y*(x - 1), x*(1 - Y), x, Y)             # Lotka–Volterra
[DarbouxPolynomial(y, x - 1), DarbouxPolynomial(x, 1 - y)]
>>> darboux_integrating_factor(Y*(x - 1), x*(1 - Y), x, Y)
1/(x*y)
>>> darboux_first_integral(Y*(x - 1), x*(1 - Y), x, Y)
-x - y + log(x) + log(y)
>>> darboux_first_integral(x + Y, x - Y, x, Y)                  # x**2 + y**2 is Darboux
-log(x**2 + y**2)/2 - atan(x/y)
>>> darboux_first_integral(x*Y + 1, 1, x, Y)                    # the factor exp(-x**2/2)
y*exp(-x**2/2) - sqrt(2)*sqrt(pi)*erf(sqrt(2)*x/2)/2
>>> prelle_singer(y.diff(x) - (x + y)/(x - y), y)
Eq(-log(x**2 + y(x)**2)/2 - atan(x/y(x)), C1)
>>> prelle_singer(x**2*y.diff(x) - x*y + 1, y)                  # explicit when rational in y
Eq(y(x), C1*x + 1/(2*x))
>>> prelle_singer(y.diff(x) - y**2 - x, y) is None              # Airy's Riccati equation
True

```

The bound (`degree`, 4 by default) is raised one by one and the search
stops at the first degree which gives a first integral; the coefficients
may lie in an algebraic extension (`extension=I` finds `x + I*y` and
`x - I*y` rather than their product; over the rationals the search is
repeated over the roots of an irreducible quadratic factor of
`x P_d - y Q_d` when nothing is found) or contain parameters. The
solution is explicit when the first integral is rational in `y` with
one root, implicit otherwise (a transcendental relation is not cut to
one branch). Every step
runs under the time limit of the settings; a field with a rational first
integral of high degree, whose Darboux polynomials come in families,
is the expensive case.

## Partial differential equations: `pdsolve`

`sympy_extras.solvers.pde.pdsolve(eq, u, ics=None)` gives the general
solution of a partial differential equation, with arbitrary functions named
`F, G, H, K, ...` (letters the equation does not use), and dispatches to:

- **first order linear and quasilinear equations** in any number of
  variables (`pde_first_order.pdsolve_first_order`): the method of
  characteristics. The first integrals come from integrating the
  characteristic system along a variable (ordinary differential equations
  solved by `dsolve`, the constants of the earlier integrals substituted)
  or, when it is coupled, from the polynomial first integrals of degree at
  most three (linear algebra: Lagrange's multipliers). The solution is
  explicit when `n - 1` integrals are free of `u`, implicit otherwise
  (`Eq(u, F(x - y*u))` for `u u_x + u_y = 0`);
- **Cauchy problems** of those equations (`ics={u(x, 0): g(x)}`, or data on
  any parametrized curve or manifold, `pde_first_order.cauchy_problem`):
  the data inverted along the characteristics, the solution returned only
  when it is verified in the equation and in the data;
- **nonlinear first order equations** in two variables: a complete integral
  by Charpit's method (`charpit.complete_integral`, below);
- **linear equations with constant coefficients** whose operator is a
  product of first order factors (`pde_constant.pdsolve_constant`; any
  order and number of variables): the sum of the kernels of the factors,
  `e^{-c x_j/a_j} sum x_j^r F_r(invariants)` for `(a.grad + c)^m`, and a
  particular solution of a right side made of polynomials, exponentials,
  sines and cosines (undetermined coefficients, resonant cases included),
  or of any right side by inverting the factors along their
  characteristics;
- **linear second order equations in two variables** with variable
  coefficients (`pde_second_order.pdsolve_second_order`): the canonical
  form, integrated twice when a Laplace invariant vanishes, or as an
  ordinary differential equation for a parabolic form without `v_xi`.

Every solution is verified by substitution. Beyond `pdsolve`:
`classify_pde` (the type by regions, simplified by quantifier elimination;
in more variables with constant coefficients, by the exact signature),
`canonical_form`, `exponential_solutions`, `particular_solution`,
`linear_factors`, `separate_variables` and `product_solutions`
(separation of variables, multiplicative or additive, in any number of
variables; the product solutions with the cases of the isolated values of
the separation constants).

```python
>>> from sympy_extras.core import Function, Symbol, symbols
>>> from sympy_extras.functions import sin
>>> from sympy_extras.solvers.pde import pdsolve
>>> x, y, t = symbols('x y t')
>>> c = Symbol('c', positive=True)
>>> u = Function('u')(x, t)
>>> pdsolve(u.diff(t) + u*u.diff(x), u)
[Eq(u(x, t), F(t*u(x, t) - x))]
>>> pdsolve(u.diff(t) + u*u.diff(x), u, ics={u.subs(t, 0): x})
[Eq(u(x, t), x/(t + 1))]
>>> pdsolve(u.diff(t, 2) - c**2*u.diff(x, 2) - sin(x), u)
[Eq(u(x, t), F(c*t + x) + G(-c*t + x) + sin(x)/c**2)]
>>> v = Function('v')(x, y)
>>> pdsolve(v.diff(x, 2) + v.diff(y, 2), v)
[Eq(v(x, y), F(x + I*y) + G(x - I*y))]
>>> pdsolve(x**2*v.diff(x, 2) - y**2*v.diff(y, 2), v)
[Eq(v(x, y), sqrt(x*y)*(F(y/x) + G(x*y)))]
>>> from sympy_extras.solvers.pde_second_order import classify_pde, canonical_form
>>> classify_pde(v.diff(x, 2) + x*v.diff(y, 2), v)
Classification(hyperbolic: x < 0, parabolic: Eq(x, 0), elliptic: x > 0)
>>> from sympy_extras.solvers.pde_separation import separate_variables
>>> separate_variables(u.diff(t) - u.diff(x, 2), u).equations
[lambda*X(x) + Derivative(X(x), (x, 2)), -lambda*T(t) - Derivative(T(t), t)]

```

### First order nonlinear PDEs

`sympy_extras.solvers.charpit.complete_integral` finds complete
integrals (solutions with two arbitrary constants) of
`F(x, y, u, u_x, u_y) = 0` by Charpit's method: the standard first
integrals of the characteristic system (`F(p, q) = 0`, `F(u, p, q) = 0`,
separable and Clairaut equations, `p = a` or `q = a` when they are first
integrals), otherwise a first integral of the characteristic system
restricted to `F = 0` found by the characteristics machinery above (`p/x`
for `p q = x y`); then `du = p dx + q dy` is integrated, as a total
differential or by Mayer's method when `p` and `q` depend on `u`. Last,
the polynomial first integrals of degree one and two of the whole
characteristic system are tried (`p + q - x/2` for `u_x**2 + x u_y = u`),
with `du = p dx + q dy` integrated through the radicand `w` of `p, q`
when `dw` is a function of `w` times an exact differential: the complete
integral of that equation is `x**2/4 + a x + a**2 (1 + W(b e^{(x -
y)/(2a)}))**2` with Lambert's `W` (docs/conventions.md, "Complete
integrals with Lambert's function"). SymPy's `pdsolve` handles first
order linear equations only.

```python
>>> from sympy_extras.core import Eq, Function, symbols
>>> from sympy_extras.solvers.charpit import complete_integral
>>> x, y = symbols('x y')
>>> u = Function('u')(x, y)
>>> complete_integral(u.diff(x)*u.diff(y) - 1, u)
Eq(u(x, y), a*x + b + y/a)
>>> complete_integral(Eq(u, u.diff(x)*x + u.diff(y)*y + u.diff(x)*u.diff(y)), u)
Eq(u(x, y), a*b + a*x + b*y)
>>> complete_integral(u.diff(x)*u.diff(y) - x*y, u)
Eq(u(x, y), a*y**2/2 + b + x**2/(2*a))
>>> complete_integral(x*y*u.diff(x) + u.diff(x)*u.diff(y) + y*u.diff(y) - y*u, u)
Eq(u(x, y), a*x + b*exp(-a*log(a + y) + y))

```

## Series solutions at a point

`series_solution(eq, y, x0=0, n=6, ics=None)` (in
`sympy_extras.solvers.series_ode`, outside the default path of
`solve_ode`, since a series is truncated) gives the general solution at
a point as a series in the constants with its order term:

- **linear equations of any order**, homogeneous or not, at ordinary
  points (the Taylor series), at regular singular points (Frobenius'
  method with all its cases: exponents which coincide or differ by
  integers, with the logarithms exactly where they are needed, a
  forcing term at an exponent) and at irregular singular points (the
  formal series of that form, `complete=False`), at a finite point,
  a parameter, `oo` or `-oo`; with polynomial coefficients the
  recurrence of the coefficients (`CoefficientRecurrence`) and, when it
  has two terms, the series summed as hypergeometric functions and
  expanded (`closed_form()`, checked numerically); non-polynomial
  analytic coefficients are expanded in series;
- **nonlinear equations** at an ordinary point by the Taylor series of
  the equation solved for the highest derivative (one series for each
  branch), at a singular point by undetermined coefficients (the power
  series solutions, as for the Lane-Emden equation);
- **initial values** at an ordinary point (the constants are the Taylor
  coefficients) or at a nonlinear singular point;
- isolated values of the parameters get cases (see below).

`classify_point` tells ordinary, regular singular and irregular
singular points apart. Compared with SymPy's hints `1st_power_series`,
`2nd_power_series_ordinary` and `2nd_power_series_regular`: SymPy drops
the last term of the odd series while claiming the order, keeps
non-polynomial coefficients unexpanded (wrong series for `y'' +
exp(x)*y`), misses the logarithmic solutions at regular singular points
(one constant only for Bessel's equation of order 0), writes `O(x**6)`
for series in `x**(-1/2)` and has no method for higher orders,
inhomogeneous equations, nonlinear equations of order 2 or more and
points other than ordinary or regular singular at 0.

```python
>>> from sympy_extras.core import Function, Symbol, Integer
>>> from sympy_extras.solvers.series_ode import series_solution
>>> x = Symbol('x')
>>> y = Function('y')(x)
>>> s, = series_solution(x**2*y.diff(x, 2) + x*y.diff(x) + x**2*y, y)
>>> s.series
C2*(-3*x**4/128 + x**2/4 + (x**4/64 - x**2/4 + 1)*log(x)) + C1*(x**4/64 - x**2/4 + 1) + O(x**6*log(x))
>>> s, = series_solution(y.diff(x, 2) - x*y, y, n=7)
>>> s.recurrence
CoefficientRecurrence(s*(s - 1)*a(s) - a(s - 3) = 0)
>>> series_solution(y.diff(x) - 1 - y**2, y, n=8, ics={y.func(Integer(0)): Integer(0)})[0].series
x + x**3/3 + 2*x**5/15 + 17*x**7/315 + O(x**8)

```

The truncation, the meaning of the constants, the cases of the
parameters and the irregular and nonlinear singular points are
described in docs/conventions.md.

## Isolated values of the parameters

A general solution of an ODE with parameters, found for generic values
of them, may fail at isolated values in two ways: it is **undefined**
there (the resonance of `y' - k*y = exp(x)` at `k = 1`, where
`exp(x)/(1 - k)` divides by zero), or it is defined but **no longer
general** (`C1*exp(a*x) + C2*exp(b*x)` for `y'' - (a + b)*y' + a*b*y = 0`
at `a = b`, a repeated characteristic root, where both exponentials are
the same function). `solve_ode`, `dsolve_lie`, `dsolve_first_order`,
`riccati_ode`, `dsolve_second_order`, `dsolve_linear` and
`dsolve_kovacic` give such values cases of their own, first, as the
integrals and the sums do (`sympy_extras._special_values`):

- the candidates are the zeros of the denominators (and of the
  arguments of logarithms) of the solution, and the zeros of the
  Jacobian determinant of `(y, y', ..., y^(m-1))` with respect to the
  `m` constants: for a solution linear in the constants it is the
  Wronskian of the fundamental system, which vanishes where the roots
  of the characteristic or indicial polynomial coincide (the square
  root of its discriminant is a factor), and for a nonlinear family,
  such as the Riccati solution `-(u1' + C1*u2')/(u1 + C1*u2)`, it
  vanishes where a constant disappears;
- the equation is solved again at each point, by the same solver, and
  the solution there is checked: it satisfies the equation (the residual
  simplified to zero, or zero at sample points to 30 digits by
  `reliable_value`), carries the same constants and is general;
- a point where the equation is undefined or where its order drops
  (`k*y'' + y' = 0` at `k = 0`, a singular perturbation) gets no case;
  the work has a budget of a tenth of the time limit.

`dsolve_linear` and `dsolve_kovacic` return a list of functions: the
`i`-th function becomes a `Piecewise` whose case at a point is the
`i`-th solution of the equation there. `special_values=False` turns
the cases off.

```python
>>> from sympy_extras.core import Function, symbols
>>> from sympy_extras.functions import exp, sin
>>> from sympy_extras.solvers.ode import solve_ode
>>> from sympy_extras.solvers.linear_ode import dsolve_linear
>>> x, k, a = symbols('x k a')
>>> y = Function('y')(x)
>>> solve_ode(y.diff(x) - k*y - exp(x), y)
[Eq(y(x), Piecewise(((C1 + x)*exp(x), Eq(k, 1)), (C1*exp(k*x) - exp(x)/(k - 1), True)))]
>>> solve_ode(y.diff(x, 2) + k**2*y - sin(x), y)
[Eq(y(x), Piecewise((C1*sin(x) + C2*cos(x) - x*cos(x)/2, Eq(k, -1) | Eq(k, 1)), (C1 + C2*x - sin(x), Eq(k, 0)), (C1*exp(-I*k*x) + C2*exp(I*k*x) + sin(x)/(k**2 - 1), True)))]
>>> dsolve_linear(x**2*y.diff(x, 2) + a*x*y.diff(x) + 4*y, y)[1]
Piecewise((x**2*log(x), Eq(a, -3)), (log(x)/x**2, Eq(a, 5)), (exp(-(a + sqrt(a**2 - 2*a - 15) - 1)*log(x)/2), True))

```

## Initial and boundary value problems

`solve_ode(ode, y, ics=...)` takes conditions as SymPy's `dsolve` does,
`{y(0): 1, y(x).diff(x).subs(x, 0): 0}`, at one point (an initial value
problem) or at several (a boundary value problem), and returns the
solutions which satisfy them (`sympy_extras.solvers.ivp`):

- a solution affine in its constants (every solution of a linear
  equation) gives a linear system in the constants, solved with the
  **cases of the parameters** at which a pivot vanishes, as a parametric
  linear system: the zeros of the pivot (points, and families `k = v +
  p*n` of the integers `n`, on which the exponentials and the
  trigonometric functions of `k` with a commensurate period are
  constants) are substituted and the system solved again there. The
  eigenvalue problems of Sturm–Liouville type come out with their
  eigenvalues; a case without solution is `nan`; the constants left free
  are kept (infinitely many solutions). A parameter under a square root
  (`exp(x*sqrt(-lam))`) is solved for through the root, and the
  eigenfunctions written with `sqrt(lam)` (`C1*cos(sqrt(lam)*x)` where
  `sqrt(lam)` is an integer); symbolic exponents (`x**k`, `exp(k*x)`) at a
  singular point or at infinity split on `re(k)`;
- another solution gives the members of its family which satisfy the
  conditions, by the native `solve_system` (several when there are
  several), each checked; an implicit solution gives its relation with the
  constants found; a branch (`+-sqrt(...)`) through a symbolic initial
  value comes with the condition on the data where it takes the value,
  and a radical vanishing at the point is replaced by its analytic
  branches (`y*y' = x` with `y(0) = 0`: `x` and `-x`);
- a condition at a point where the solution is not defined, or at `oo`,
  is a condition on the limit (at a finite point from the side of the other
  conditions, from the right when there are some on both sides): the
  parts of the solution are compared by their orders of growth, the
  divergent combinations must vanish, and periodic parts at infinity too;
- for a nonlinear equation, when no member of the families fits, or when
  the initial value problem is not analytic at its data (its solution may
  not be unique: `y' = 3*y**(2/3)` with `y(0) = 0` has `0` and `x**3`), the
  limits of a family as its constant grows and the constant solutions are
  tried (`y' = y**2` with `y(0) = 0` has the solution `0`, the limit of
  `1/(-C1 - x)`); an analytic initial value problem has a solution, and
  raises `NotImplementedError` rather than giving `[]` when none is found.

Every case is checked against the conditions at a value of the parameters
inside it. `[]` says that no solution satisfies the conditions (for a
linear equation, a proof, on an interval without singular points of the
equation between the points of the conditions); a condition which cannot
be applied raises `NotImplementedError`, as with SymPy's `dsolve`.

```python
>>> from sympy_extras.core import Function, Symbol, oo, pi
>>> from sympy_extras.functions import cos
>>> from sympy_extras.solvers.ode import solve_ode
>>> x, k, lam = Symbol('x'), Symbol('k'), Symbol('lam')
>>> y = Function('y')
>>> solve_ode(y(x).diff(x, 2) - y(x), y(x), ics={y(0): 1, y(oo): 0})
[Eq(y(x), exp(-x))]
>>> solve_ode(x*y(x).diff(x) + y(x) - cos(x), y(x), ics={y(0): 1})
[Eq(y(x), sin(x)/x)]
>>> solve_ode(y(x).diff(x, 2) + lam*y(x), y(x), ics={y(x).diff(x).subs(x, 0): 0, y(x).diff(x).subs(x, pi): 0})
[Eq(y(x), Piecewise((C1, Eq(lam, 0)), (C1*cos(sqrt(lam)*x), Contains(sqrt(lam), Integers)), (0, True)))]
>>> solve_ode(y(x) - x*y(x).diff(x) - y(x).diff(x)**2, y(x), ics={y(0): 1})
[Eq(y(x), 1 - x), Eq(y(x), x + 1)]

```

## Limitations

- The ansatz is polynomial (plus the functions given in `basis`). Linear
  equations whose symmetries involve their own solutions (Bessel, Airy,
  Mathieu, ... equations) get no useful symmetry; this is the nature of
  the method, not a bug: Lie symmetries help with nonlinear equations.
- Parameters in the equations are generic: the exceptional values with
  more symmetries (such as `m = -4/3` for `u_t = (u^m u_x)_x`) must be
  substituted explicitly.
- Similarity reductions need two independent variables and infinitesimals
  of the independent variables free of `u`; the reduced equation is only
  as solvable as `dsolve` makes it.
- Quadratures which SymPy cannot evaluate are returned as `Integral`s.

## Verification

- `benchmarks/pde_symmetries.py`: twelve classical equations (heat,
  Burgers, KdV, wave, nonlinear diffusion with generic and exceptional
  exponent, Fisher, Boussinesq, Liouville, sine-Gordon, potential Burgers,
  a Black-Scholes-type equation) against the dimensions of the symmetry
  algebras in Olver, Bluman-Kumei and Ibragimov's handbook.
- `benchmarks/kamke_odes.py`: the Kamke collection of about 700 first and
  second order equations, downloaded from Maxima's test suite, solved with
  `dsolve` and with `dsolve_lie` and verified with `checkodesol`.
- `benchmarks/solve_random.py`: random polynomial equations with sign
  assumptions against real root isolation and high-precision evaluation.
- The unit tests verify every symmetry by substitution and every solution
  with `checkodesol`/`checkpdesol`.

## Differential-algebraic equations

`sympy_extras.solvers.dae` solves linear differential-algebraic systems
`A y' + B y = f(x)` with constant coefficients and a singular `A`
(SymPy's `dsolve` rejects them). The pencil must be regular; then
`(lambda A + B)^{-1} A` has a core-nilpotent decomposition whose
invertible part carries the free constants (an ordinary system solved
by the matrix exponential) and whose nilpotent part isolates the
algebraic constraints, solved by differentiating the right-hand side up
to the index of the equation.

```python
>>> from sympy_extras.core import Eq, Function, symbols
>>> from sympy_extras.functions import sin
>>> from sympy_extras.solvers.dae import dae_matrices, dsolve_dae, dae_index
>>> x = symbols('x')
>>> y1, y2 = Function('y1')(x), Function('y2')(x)
>>> A, B, f, _ = dae_matrices([Eq(y1.diff(x), y2), Eq(y1, sin(x))], [y1, y2])
>>> dae_index(A, B)
2
>>> dsolve_dae(A, B, f, x).solution.transpose()
ExprMatrix([[sin(x), cos(x)]])

```

## Second order equations: integrating factors and linearisation

`sympy_extras.solvers.second_order` finds integrating factors `mu(x, y)`
and `mu(y')` of `y'' = Phi(x, y, y')` (the exactness conditions of
Cheb-Terrab and Roche, with a linear equation for the `x`-dependence),
tests Lie's linearisation conditions, constructs the fibre preserving
transformation to `u'' = 0` when it exists, and otherwise rectifies two
commuting point symmetries into translations, after which the equation
is `u'' = F(u')`, solvable by quadratures.

```python
>>> from sympy_extras.solvers.second_order import dsolve_second_order
>>> f = Function('y')(x)
>>> dsolve_second_order(f.diff(x, 2) + 3*f*f.diff(x) + f**3, f)
[Eq(y(x), 2*(C2 + x)/(2*C1 + 2*C2*x + x**2))]

```

## Nonlinear equations of order two and more: reductions

`sympy_extras.solvers.nonlinear_ode` (ODE round, task OB) lowers the
order of a nonlinear equation by the substitutions of the textbooks
(Kamke, Polyanin–Zaitsev): `p = y^(k)` when `y, ..., y^(k-1)` are
missing; a first integral when the equation is exact, after one of the
multipliers `1/x, 1/y**2, 1/y'**2, ...` or an integrating factor
`mu(x, y)`, `mu(y')` of `second_order` (Liouville's equations
`y'' + g(y) y'^2 + f(x) y' = 0`); `y' = p(y)` when `x` is missing; the
inversion `x = 1/t, y = u/t` when it makes the equation autonomous
(`y'' = y**2/x**5` becomes `u'' = u**2`); and
`x = exp(t), y = exp(b t) u(t)` (or `y = u(t) + c t`, or `w = y'/y`) for
an equation invariant under a scaling (equidimensional equations,
Emden–Fowler and Lane–Emden equations with the symmetry). Each reduced
equation goes back to `solve_ode`, the quadratures are inverted when the
native `solve` can, and every solution is checked by substitution.
`solve_ode` tries the reductions after the classical hints and the first
order solvers and before the point symmetries; `dsolve_nonlinear` runs
them alone, `total_antiderivative` and `scaling_symmetry` are the tests.

```python
>>> from sympy_extras.solvers.nonlinear_ode import scaling_symmetry, total_antiderivative
>>> t = Symbol('t')
>>> u = Function('u')(t)
>>> solve_ode(u*u.diff(t, 2) + u.diff(t)**2 - 1, u)          # (u**2)'' = 2
[Eq(u(t), sqrt(2*C1*t + 2*C2 + t**2)), Eq(u(t), -sqrt(2*C1*t + 2*C2 + t**2))]
>>> solve_ode(u.diff(t, 2) - u.diff(t)**2 - 1, u)            # u missing
[Eq(u(t), C2 - log(cos(C1 + t)))]
>>> total_antiderivative(u*u.diff(t, 3) + 3*u.diff(t)*u.diff(t, 2), u)
u(t)*Derivative(u(t), (t, 2)) + Derivative(u(t), t)**2
>>> scaling_symmetry(u.diff(t, 2) + 2*u.diff(t)/t + u**5, u)
Scaling('power', -1/2)

```

When the quadrature `x = int dy/p(y)` has no elementary antiderivative
(`y'' = 2 y**3`, the pendulum, Lane–Emden of index 5) the solution is the
implicit relation with the unevaluated integral; the Painlevé equations
and Blasius' equation get no solution.

## Abel equations: invariants and equivalence classes

`sympy_extras.solvers.abel` computes the relative invariants `s3`, `s5`
and the absolute invariants `I1`, `I2` of an Abel equation of the first
kind, decides the equivalence of two equations under `y = P(x) u + Q(x)`,
`x = xi(t)` (with the transformation), and solves the equations of the
AIR class (equivalent to the inverse of a Riccati equation with linear
coefficients) either directly, through a particular solution, or by
equivalence with the representatives of the database. `abel_ode` uses
it when the invariant is not constant.

```python
>>> from sympy_extras.solvers.abel import abel_invariants, abel_equivalence
>>> abel_invariants((-1, -2*x, 0, 0), x).I1
11664*x**6*(8*x**3 - 15)**3/(8*x**3 - 9)**5
>>> t = Symbol('t')
>>> abel_equivalence((-1, -2*(x - 1), 0, 0), x, (-1, -2*t, 0, 0), t)
AbelTransformation(xi=x - 1, P=1, Q=0)

```

## Eliminating variables

`sympy_extras.solvers.elimination.eliminate(equations, variables)`
returns generators of the elimination ideal: the polynomial relations
between the other quantities which follow from the equations (Cox,
Little, O'Shea, *Ideals, Varieties, and Algorithms*, Chapter 3). The
equations may be rational (the ideal is saturated by the denominators,
so that no relation comes from a vanishing denominator) and may contain
sines and cosines, hyperbolic functions, fractional powers and
exponentials of the eliminated variables: each becomes an indeterminate
with its algebraic relation ($\sin^2 + \cos^2 = 1$, $\rho^q = b$, $e^{r
w} = E^{r/g}$), eliminated with the variable. `implicitize` applies it
to a parametrisation.

```python
>>> from sympy_extras.core import Eq, Symbol
>>> from sympy_extras.functions import cos, sin, sqrt
>>> from sympy_extras.solvers.elimination import eliminate, implicitize
>>> s, t, x, y, z = (Symbol(n) for n in 'stxyz')
>>> implicitize([(1 - t**2)/(1 + t**2), 2*t/(1 + t**2)], [t], [x, y])
[x**2 + y**2 - 1]
>>> implicitize([cos(t)**3, sin(t)**3], [t], [x, y])                 # the astroid
[x**6 + 3*x**4*y**2 - 3*x**4 + 3*x**2*y**4 + 21*x**2*y**2 + 3*x**2 + y**6 - 3*y**4 + 3*y**2 - 1]
>>> eliminate([x**2 + y**2 - 1, x - y + z], [x])
[2*y**2 - 2*y*z + z**2 - 1]
>>> eliminate([Eq(y, sqrt(t)), Eq(x, t + 1)], [t]), eliminate([x, x - 1], [x])
([-x + y**2 + 1], [1])

```

The result `[1]` means that the equations have no solution, `[]` that
they imply no relation. A function of the eliminated variables which is
none of the above (`log(t)`) is an indeterminate of its own: the
relations returned are still consequences of the equations, but those
which depend on the properties of that function are not found. The
closure theorem applies: the zero set of the result is the smallest
variety containing the projection, which may be larger than the
projection itself (a missing point of a rational curve).

## Stability with parameters

`sympy_extras.solvers.stability.stability_conditions` returns the
conditions on the parameters under which all the roots of a polynomial
(or all the eigenvalues of a matrix) have negative real parts: the
inequalities $a_0^i \Delta_i > 0$ on the Hurwitz determinants,
simplified by a decomposition of the parameter space
(`sympy_extras.assumptions.resolve`). With `discrete=True` the roots
are required inside the unit circle, through the Möbius map $z = (s +
1)/(s - 1)$.

```python
>>> from sympy_extras.matrices import ExprMatrix
>>> from sympy_extras.solvers.stability import stability_conditions, hurwitz_determinants, routh_array
>>> k, a, b = Symbol('k'), Symbol('a'), Symbol('b')
>>> stability_conditions(s*(s + 1)*(s + 2) + k, s), stability_conditions((s + 1)**3 + k, s)
((k > 0) & (k < 6), (k > -1) & (k < 8))
>>> stability_conditions(z**2 + a*z + b, z, discrete=True)
(b - 1 < 0) & (a + b + 1 > 0) & (a - b - 1 < 0)
>>> stability_conditions(ExprMatrix.from_rows([[0, 1], [-k, -1]]))
k > 0
>>> hurwitz_determinants(s**3 + a*s**2 + b*s + 1, s)
[a, a*b - 1, a*b - 1]
>>> routh_array(s**4 + 2*s**3 + 3*s**2 + 4*s + 5, s)
[[1, 3, 5], [2, 4, 0], [1, 5, 0], [-6, 0, 0], [5, 0, 0]]

```

## How many real roots, with parameters

`sympy_extras.solvers.rootclassification.real_root_classification`
gives the number of distinct real roots of a polynomial for every real
value of its parameters. The count is the signature of Hermite's
quadratic form (the Hankel matrix of the power sums of the roots), read
from the signs of its leading principal minors by the rule of Frobenius;
these minors are the *discrimination sequence*, the last one being the
discriminant. Every sign pattern is given its count and the conditions
of each count are simplified by `resolve`; multiple roots and the values
at which the degree drops are part of the answer.

```python
>>> from sympy_extras.solvers.rootclassification import real_root_classification, discrimination_sequence
>>> p, q = Symbol('p'), Symbol('q')
>>> discrimination_sequence(x**3 + p*x + q, x)
[3, -6*p, -4*p**3 - 27*q**2]
>>> real_root_classification(x**3 + p*x + q, x)
[((p >= 0) | (4*p**3 + 27*q**2 > 0), 1), (Ne(p, 0) & Eq(4*p**3 + 27*q**2, 0), 2), (4*p**3 + 27*q**2 < 0, 3)]
>>> real_root_classification(a*x**2 + x + 1, x)
[(a > 1/4, 0), (Eq(a, 0) | Eq(a, 1/4), 1), ((a < 0) | ((a > 0) & (a < 1/4)), 2)]

```

For a system of equations and inequalities (the problem of Yang and Xia),
`real_solution_classification(system, unknowns, parameters=None)` gives
the number of real solutions for every real value of the parameters,
`None` where there are infinitely many. It counts the solutions in the
cells of a cylindrical decomposition with the parameters first
(`sympy_extras.polys.cad.cylindrical.cylindrical_counts`), and the
conditions of each count are written as those of `cylindrical_cases`.
Verified at a grid of rational parameters against the real roots of the
system with the values put in.

```python
>>> from sympy_extras.solvers.rootclassification import real_solution_classification
>>> real_solution_classification([y - x**2 - a, x - y**2 - a], [x, y])
[(a > 1/4, 0), (Eq(a, 1/4), 1), ((a >= -3/4) & (a < 1/4), 2), (a < -3/4, 4)]
>>> real_solution_classification([x**2 + y**2 - a], [x, y])
[(a < 0, 0), (Eq(a, 0), 1), (a > 0, None)]

```

## Discontinuous and distributional right-hand sides; the Laplace transform

`sympy_extras.solvers.distributional` writes a function with jumps and
point masses on the real line as a *step form*: sorted points, a smooth
piece on each interval and the masses `c*DiracDelta(x - p, j)`. The
right-hand sides built from `Heaviside`, `DiracDelta` and its
derivatives, `sign`, `Abs`, `Min`, `Max` and `Piecewise` (conditions in
`x`) have one, also when they are nested (`Max(1 - Abs(x), 0)`) or have
symbolic points whose order is known. The quadratures of variation of
parameters integrate them in the sense of distributions (continuous at
the jumps, a jump `c` at a mass `c*DiracDelta(x - p)`), so `solve_ode`
gives the solution on the whole line, with Green's function for a delta,
written in the family of the right-hand side (`Heaviside`, `Abs` or
`Piecewise`); `check_ode_solution` checks a solution across the jumps.

```python
>>> from sympy_extras.core import Function, Symbol, pi
>>> from sympy_extras.functions import DiracDelta, Heaviside, Max, Abs
>>> from sympy_extras.solvers.ode import solve_ode
>>> x = Symbol('x')
>>> y = Function('y')(x)
>>> solve_ode(y.diff(x, 2) + 4*y - (Heaviside(x - pi) - Heaviside(x - 2*pi)), y)
[Eq(y(x), C1*sin(2*x) + C2*cos(2*x) - sin(x)**2*Heaviside(x - 2*pi)/2 + sin(x)**2*Heaviside(x - pi)/2)]
>>> solve_ode(y.diff(x, 4) - DiracDelta(x - 1), y)
[Eq(y(x), C1 + C2*x + C3*x**2 + C4*x**3 + (x**3/6 - x**2/2 + x/2 - 1/6)*Heaviside(x - 1))]
>>> solve_ode(y.diff(x, 2) - y - Abs(x), y)
[Eq(y(x), C1*exp(-x) + C2*exp(x) + sinh(x) + sinh(Abs(x)) - Abs(x))]

```

`sympy_extras.solvers.laplace_ode` solves linear equations and normal
systems with constant coefficients by the Laplace transform, with the
initial values at `0-`: the right-hand side on `t > 0` is shifted piece
by piece (`exp(-a*s)` for a step at `a`, `s**j*exp(-a*s)` for
`DiracDelta(t - a, j)`), the transforms of exponential polynomials are
written down and the others asked of
`sympy_extras.integrals.laplace.laplace_rules`; the inverse of a rational
function is the solution of `Q(D) r = 0` whose initial values are read
from its expansion at infinity (`inverse_laplace_rational`).

```python
>>> from sympy_extras.solvers.laplace_ode import dsolve_laplace, dsolve_laplace_system
>>> t = Symbol('t')
>>> u, v = Function('u')(t), Function('v')(t)
>>> dsolve_laplace(u.diff(t, 2) + 2*u.diff(t) + 2*u - DiracDelta(t - pi), u,
...                {u.subs(t, 0): 1, u.diff(t).subs(t, 0): 0})
Eq(u(t), -exp(pi - t)*sin(t)*Heaviside(t - pi) + sqrt(2)*exp(-t)*sin(t + pi/4))
>>> dsolve_laplace_system([u.diff(t) - v, v.diff(t) + u - Heaviside(t - 1)], [u, v],
...                       {u.subs(t, 0): 0, v.subs(t, 0): 0})
[Eq(u(t), (1 - cos(t - 1))*Heaviside(t - 1)), Eq(v(t), sin(t - 1)*Heaviside(t - 1))]

```

The conventions (a real `x`, the family of the answer, the initial values
at `0-`) are in docs/conventions.md.
