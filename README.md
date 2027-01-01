# sympy-extras

A fully typed computer algebra system in Python. It started as a set of
extensions to [SymPy](https://www.sympy.org) and is becoming a **standalone
library**, which does not need SymPy.

It has its own core of expressions, on which the rest is written:
simplification, polynomials, matrices, sets, logic and assumptions, limits
and series, sums, integrals, equation and differential equation solvers,
printing. A large part is ported from SymPy, with corrections; the rest are
algorithms which SymPy does not have, among them the cylindrical algebraic
decomposition, regular chains, Karr's summation and the Marichev–Adamchik
integration. Known bugs of SymPy are checked against this code and fixed
here.

## Independence from SymPy

- **The native modules do not import SymPy.** They work on the expressions
  of `sympy_extras.core`, and can be imported and used without SymPy.
- **SymPy objects are still accepted**, through separate modules: the faces
  named `*_sympy` (`sympy_extras.assumptions.ask_sympy` is the face of
  `sympy_extras.assumptions.ask`), and `to_sympy` and `from_sympy` in
  `sympy_extras.interop`.
- **SymPy is still installed as a dependency**, for the faces and the
  conversions, and because it brings `mpmath`, which the native modules use
  for numerical evaluation. The tests also use it as one of the oracles.
  Removing the dependency is the aim; it is not done yet.

An example on the native modules, with no SymPy object, as all the
examples below:

```python
>>> from sympy_extras.core import symbols, oo
>>> from sympy_extras.functions import exp
>>> from sympy_extras.assumptions.solve import solve
>>> from sympy_extras.integrals.definite import definite_integral
>>> x = symbols('x')
>>> solve(x**2 - 2, x)
{-sqrt(2), sqrt(2)}
>>> definite_integral(exp(-x**2), (x, -oo, oo))
sqrt(pi)

```

A port to Rust, which mirrors the Python modules one to one, is in progress
in [crates/](crates/README.md).

## Policy

- **Ported code is credited.** Code ported from SymPy is under SymPy's BSD
  licence ([LICENSE-SymPy](sympy_extras/LICENSE-SymPy)), and every file which
  contains some says so in a `PORTED FROM SYMPY` notice. The project does not
  patch an installed SymPy. The bugs of SymPy found on the way are recorded
  in [issue #25](https://github.com/Upabjojr/sympy-extras/issues/25).
- **A lax policy on AI-generated algorithms.** Code written with the help of
  AI models (or entirely by them) is welcome here, and a large part of the
  code in this repository was generated that way. What is required is the
  same as for any other code: a clear description of the algorithm with
  references, docstrings with examples, and tests which check the results
  against independent sources (hand computations, known results, other
  computer algebra systems). Provenance of AI-generated code is stated in
  commit messages, not hidden.
- **No support against breaking changes as of now.** The project is at
  version 0.x. Any release may rename, move or remove public functions and
  change their results; there is no deprecation policy yet. Pin the exact
  version if you depend on it. Changes are listed in
  [CHANGELOG.md](CHANGELOG.md).

## Installation

```
pip install sympy-extras

```

`sympy-extras` requires Python 3.10 or later. SymPy 1.14 or later is
installed with it (see [above](#independence-from-sympy)). The last release,
0.0.3, is older than the native modules: to use them, install from the
repository.

To work on the code, clone the repository and install it in editable mode
with the test dependencies:

```
pip install -e ".[test]"
python -m pytest

```

The test command runs both the unit tests and the doctests in the
docstrings. The package is fully type annotated and checked with mypy in
strict mode (`pip install -e ".[dev]"` then `python -m mypy`); it ships a
`py.typed` marker.

## Contents

### Cylindrical algebraic decomposition (`sympy_extras.polys.cad`)

A cylindrical algebraic decomposition (CAD) of $\mathbb{R}^n$ adapted to a
set of polynomials in $x_1, \ldots, x_n$ is a partition of $\mathbb{R}^n$
into finitely many connected cells on each of which every polynomial has a
constant sign. Each cell comes with an exact sample point, so any property
that only depends on the signs of the polynomials can be decided by looking
at finitely many points. This is the basis of Collins' decision procedure
and quantifier elimination for the first order theory of the real numbers.

```python
>>> from sympy_extras.core import Eq
>>> from sympy_extras.polys.cad.lifting import cylindrical_algebraic_decomposition
>>> a, b, c, x, y = symbols('a b c x y')
>>> cad = cylindrical_algebraic_decomposition([x**2 + y**2 - 1], [x, y])
>>> cad
CAD(13 cells, x, y)
>>> for cell in cad:            # the coordinates are real algebraic numbers: minimal polynomial, value
...     if cell.signs == (0,):
...         print(cell.point)
(Algebraic([1, 1], -1), Algebraic([1, 0], 0))
(Algebraic([1, 0], 0), Algebraic([1, 1], -1))
(Algebraic([1, 0], 0), Algebraic([1, -1], 1))
(Algebraic([1, -1], 1), Algebraic([1, 0], 0))

```

Quantifier elimination, decision of closed formulas, solution sets and
sample points of systems of polynomial equations and inequalities are built
on top of the decomposition:

```python
>>> from sympy_extras.polys.cad.qe import quantifier_elimination, decide, solution_set, sample_points
>>> quantifier_elimination(x**2 + b*x + c > 0, [('forall', x)])
b**2 - 4*c < 0
>>> quantifier_elimination(Eq(x**2 + a*x + b, 0), [('exists', x)])
a**2 - 4*b >= 0
>>> solution_set(Eq(x**2 + y**2, 1) & (y > x), x, [('exists', y)])     # IndexedRoot(2*x**2 - 1, x, 1) is sqrt(2)/2
Interval.Ropen(-1, IndexedRoot(2*x**2 - 1, x, 1))
>>> decide(Eq(y, x**2), [('forall', x), ('exists', y)])
True
>>> sample_points((x**2 + y**2 < 1) & (x > y), [x, y])
[{x: 0, y: -1/2}, {x: IndexedRoot(2*x**2 - 1, x, 1), y: 0}, {x: 3/4, y: 0}]

```

A set in several variables is described cylindrically, the first variable
between numbers, the second between root functions of the first, and so
on, as Mathematica's `CylindricalDecomposition` and `Reduce` do (explicit
roots up to degree two, `IndexedRoot` beyond; `solve` answers systems of
inequalities in several unknowns this way):

```python
>>> from sympy_extras.polys.cad.cylindrical import cylindrical_formula
>>> cylindrical_formula((x**2 + y**2 <= 1) & (x + y >= 1), [x, y])
(x >= 0) & (x <= 1) & (y >= 1 - x) & (y <= sqrt(1 - x**2))

```

The implementation follows the classical two phases, projection (McCallum's
operator by default, Hong's as a fallback when the input is not
well-oriented) and lifting with exact real algebraic sample points kept in a
single algebraic number field. See [docs/cad.md](docs/cad.md) for a longer
description and the API reference.

The number of cells grows quickly with the number of variables and the
degrees: the implementation is meant for problems with a few variables and
moderate degrees.

### Assumptions as mathematical statements (`sympy_extras.assumptions`)

Assumptions modelled on Mathematica's
user interface with Python names. Assumptions are written as ordinary
statements instead of predicates: `x > 0` for `Q.positive(x)`,
`element(n, Integers)` (that is `Contains(n, Integers)`) for
`Q.integer(n)`, intervals and other sets, combined with `&`, `|`, `~`, and
quantified with `ForAll` and `Exists`. The `ask`, `refine` and `simplify`
of the typed core and a SAT solver are the backends, together with the cylindrical algebraic
decomposition above for everything polynomial over the reals. `refine` and
`simplify` decide the signs of the symbols and of the relevant
subexpressions, hand the algorithms symbols carrying the equivalent
assumptions, and rewrite with the CAD what they cannot decide. The
modules `ask`, `refine` and `resolve` are written on the core (its
expressions in and out; their SymPy faces are `ask_sympy`, `refine_sympy`
and `resolve_sympy`), and the examples use them.

```python
>>> from sympy_extras.core import sqrt
>>> from sympy_extras.functions import Abs, log
>>> from sympy_extras.sets import Integers
>>> from sympy_extras.assumptions.ask import ask
>>> from sympy_extras.assumptions.refine import refine, simplify
>>> from sympy_extras.assumptions.facts import element
>>> from sympy_extras.assumptions.resolve import resolve
>>> from sympy_extras.assumptions.sat import satisfiable
>>> from sympy_extras.assumptions.quantifiers import ForAll, Exists
>>> n = symbols('n')
>>> ask(x**2 - 2*x + 1 >= 0, x > 0)
True
>>> ask(x > 1, x > 2)
True
>>> refine(Abs(x - 1) + sqrt(x**2), x > 2)
2*x - 1
>>> simplify(sqrt(x**2 - 2*x + 1) + log(x) + log(y), (x > 1) & (y > 0))
x + log(x*y) - 1
>>> ask(element(n**2 + n, Integers), element(n, Integers))
True
>>> resolve(ForAll(x, x**2 + b*x + c > 0))
b**2 < 4*c
>>> resolve(Exists(y, Eq(x**2 + y**2, 1) & (y > x)))
(x >= -1) & (x < IndexedRoot(2*x**2 - 1, x, 1))
>>> satisfiable((x**2 + y**2 < 1) & (x + y > 1))
{x: 1/2, y: 2/3}

```

Relations between non-polynomial expressions of one real variable
(`sin(x) > 0` for `0 < x < pi`, `x*exp(x) > 1` for `x > 1`) are decided by
calculus (exact zeros, continuity, monotonicity, certified numerics); the
numerical checks and the solver time limits are governed by
`sympy_extras.settings`.

`refine`, `simplify`, `ask`, `assuming`/`global_assumptions`, `resolve`,
`satisfiable`, `tautology` and `find_instance` correspond to Mathematica's
`Refine`, `Simplify`, `Assuming`/`$Assumptions`, `Resolve`, `SatisfiableQ`,
`TautologyQ` and `FindInstance`. See
[docs/assumptions.md](docs/assumptions.md).

### Summation: Karr, Zeilberger, q-analogues (`sympy_extras.concrete`)

SymPy sums hypergeometric terms with Gosper's algorithm but has no
implementation of Karr's algorithm, its extension to summands containing
sums such as harmonic numbers, nested sums and their products with
factorials and powers. `karr_sum` implements it in a ΠΣ-field built from
the summand, and decides when no closed form exists in that field.

```python
>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import harmonic, factorial
>>> from sympy_extras.concrete.karr import karr_sum, summation
>>> k, n = symbols('k n')
>>> karr_sum(harmonic(k)**2, (k, 1, n))
n*harmonic(n)**2 - 2*n*harmonic(n) + 2*n + harmonic(n)**2 - harmonic(n)
>>> karr_sum(harmonic(k)/k, (k, 1, n))
(harmonic(n)**2 + harmonic(n, 2))/2
>>> karr_sum(k*factorial(k), (k, 1, n))
n*factorial(n) + factorial(n) - 1
>>> karr_sum(2**k/k, (k, 1, n)) is None
True
>>> karr_sum(2**k*harmonic(k), (k, 1, n), new_sums=True)
2*2**n*harmonic(n) - Sum(2**j/j, (j, 1, n))

```

`Sum.doit` reaches all this (with the new sums of a simpler summand, as in
the last example, and harmonic numbers of a symbolic order).
`summation` runs SymPy's summation (ported) first and Karr's algorithm on what is
left. Definite sums whose summand depends on the upper limit are evaluated
by creative telescoping in the same ΠΣ-fields (`definite_sum`, Schneider's
extension of Zeilberger's algorithm), with harmonic numbers in the summand:

```python
>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import binomial, harmonic
>>> from sympy_extras.concrete.creative import definite_sum
>>> k, n = symbols('k n')
>>> definite_sum(binomial(n, k)**2*harmonic(k), (k, 0, n))
(2*harmonic(n) - harmonic(2*n))*binomial(2*n, n)

```

See [docs/karr.md](docs/karr.md).

### Polynomial ideals and the Gröbner walk (`sympy_extras.polys.ideals`, `ideals_sympy`)

SymPy computes Gröbner bases and converts them with FGLM for
zero-dimensional ideals, but its ideal class leaves saturation, radicals,
primality and dimension unimplemented. The `Ideal` class adds elimination
ideals (with hashable block orders, which SymPy's product orders are not),
intersections, quotients, saturations, radical membership, the Krull
dimension, Hilbert series and polynomial (the numerator by Bigatti's
algorithm, which handles hundreds of generators where the textbook
recursion takes minutes), the degree, and for zero-dimensional ideals
the standard monomials, multiplication matrices and the rational
univariate representation of Rouillier (every zero as rational functions
of one algebraic number, the real zeros as the real roots of one
polynomial); in any dimension, through regular chains, the radical, its
equidimensional parts, the minimal primes and the tests for radical and
prime ideals, and the primary decomposition with the embedded primes
(Gianni–Trager–Zacharias). The Gröbner walk converts bases between orders for ideals of
any dimension. `sympy_extras.polys.ideals` is native (core expressions and
the typed domains and rings, no SymPy; the coefficient field is given,
and the bases are typed ring elements); `sympy_extras.polys.ideals_sympy`
is its SymPy face.
The real solutions of a zero-dimensional system, and the signs of other
polynomials at them, are counted without solving the system by the
signature of Hermite's quadratic form on the quotient algebra
(`sympy_extras.polys.hermite`, native, SymPy face `hermite_sympy`, Pedersen–Roy–Szpirglas, with the sign
determination of Ben-Or–Kozen–Reif); `satisfiable` uses it to prove that
such a system has no real solution before trying a CAD.
The bases are computed by Faugère's F4 (`sympy_extras.polys.f4`: the
S-polynomials of many critical pairs reduced at once by one sparse row
reduction, two to twenty times faster than SymPy's Buchberger on the
Katsura and cyclic systems, the same reduced basis) and, over the
rationals, those which the direct computation does not finish in a quarter
of a second by the modular algorithm of Arnold
(`sympy_extras.polys.modulargroebner`, native, with its SymPy face
`modulargroebner_sympy`): modulo large primes, on the
homogenised input, with a verification which proves the result. Strong
Gröbner bases over the integers (`sympy_extras.polys.stronggroebner`)
decide membership in ideals of `ZZ[x]`, where SymPy's `groebner` with
`domain=ZZ` gives the basis over the rationals: `<2x, 3y>` contains `xy`
and neither `x` nor `y`.

```python
>>> from sympy_extras.polys.domains import QQ, ZZ
>>> from sympy_extras.polys.ideals import Ideal
>>> z, t = symbols('z t')
>>> I = Ideal([x*z - y**2, x**2 - y*z], x, y, z, domain=QQ)
>>> I.dimension(), I.degree(), I.hilbert_series(t)
(1, 4, (t**2 + 2*t + 1)/(1 - t))
>>> I.saturate(Ideal([y], x, y, z, domain=QQ))
Ideal([x**2 - y*z, x*y - z**2, -x*z + y**2], x, y, z)
>>> [p.to_expr() for p in I.change_order('lex')]
[x**2 - y*z, x*y**2 - y*z**2, x*z - y**2, y**4 - y*z**3]
>>> Ideal([x**2 + y**2 - 1, x - y**2], x, y, domain=QQ).is_maximal()
True
>>> Ideal([x**2, x*y], x, y, domain=QQ).primary_decomposition()
[(Ideal([x], x, y), Ideal([x], x, y)), (Ideal([x**2, y], x, y), Ideal([x, y], x, y))]
>>> from sympy_extras.polys.hermite import count_real_solutions, sign_determination
>>> count_real_solutions([x**2 + y**2 - 1, x - y], x, y)
2
>>> sign_determination([x**2 - 1, y**2 - 1], [x + y, x], x, y)
{(-1, -1): 1, (0, -1): 1, (0, 1): 1, (1, 1): 1}
>>> u, v, w = symbols('u v w')
>>> from sympy_extras.polys.rings import PolyRing, lex
>>> from sympy_extras.polys.f4 import f4
>>> from sympy_extras.polys.modulargroebner import modular_groebner
>>> T = PolyRing(QQ, ['u', 'v', 'w'], lex)
>>> F = [T.from_expr(e) for e in (u**2 + v**2 + w**2 - 1, u*v - w/3, u + v - 2*w)]
>>> [g.to_expr() for g in f4(F, T)]
[u + v - 2*w, v**2 - 2*v*w + w/3, w**2 - 2*w/15 - 1/5]
>>> [g.to_expr() for g in modular_groebner(F, T)]
[u + v - 2*w, v**2 - 2*v*w + w/3, w**2 - 2*w/15 - 1/5]
>>> from sympy_extras.polys.stronggroebner import strong_groebner
>>> Z = PolyRing(ZZ, ['a', 'b'], lex)
>>> [str(g) for g in strong_groebner([Z.from_expr(2*a), Z.from_expr(3*b)], Z)]
['a*b', '2*a', '3*b']

```

See [docs/ideals.md](docs/ideals.md).

### Lie symmetries of differential equations (`sympy_extras.solvers`)

Point symmetries of ODEs, PDEs and systems from the determining equations
with a polynomial ansatz (every symmetry found is verified by
substitution), similarity reductions of PDEs to ODEs and their group
invariant solutions, and ODEs of any order solved by reduction of order in
canonical coordinates. SymPy's `dsolve` only has a `lie_group` hint for
first order equations and `pdsolve` has no symmetry analysis.

```python
>>> from sympy_extras.core import Function
>>> from sympy_extras.solvers.pde import pde_symmetries, pdsolve_lie
>>> from sympy_extras.solvers.ode import dsolve_lie
>>> x, t = symbols('x t')
>>> u = Function('u')(x, t)
>>> burgers = u.diff(t) + u*u.diff(x) - u.diff(x, 2)
>>> for X in pde_symmetries(burgers, u):
...     print(X.generator())
d/dt
d/dx
t*d/dx + d/du
x*d/dx + 2*t*d/dt - u*d/du
t*x*d/dx + t**2*d/dt + (-t*u + x)*d/du
>>> pdsolve_lie(u.diff(t) - u.diff(x, 2), u)[2]
Eq(u(x, t), C1 + C2*erf(x/(2*sqrt(t))))
>>> f = Function('y')(x)
>>> dsolve_lie(f.diff(x, 2) - f.diff(x)**2/f - f.diff(x)/x, f)
[Eq(y(x), exp(C1*x**2/2 + C2))]

```

`sympy_extras.assumptions.solve.solve` (its SymPy face is
`sympy_extras.assumptions.solve_sympy`) is `Solve` with assumptions: polynomial
equations and inequalities in one real unknown go to the CAD, the rest to
`solveset`/`nonlinsolve` with the parameters carrying the assumptions and
the solutions filtered by `ask`. See [docs/solvers.md](docs/solvers.md).

### Exact equation solving and reduction (`resolve`, `solve`, `sympy_extras.polys.comprehensive`, `sympy_extras.solvers.integers`, `sympy_extras.solvers.transcendental`)

The algorithms of Mathematica's `Reduce`/`Resolve`/`Solve` that SymPy
lacks (see [docs/reduce.md](docs/reduce.md) for the full mapping): linear
quantifier elimination by virtual substitution (Loos–Weispfenning), used
by `resolve` before the CAD; reduction over the complex numbers with
comprehensive Gröbner systems (Kapur–Sun–Wang); linear Diophantine
systems by the Hermite normal form, minimal nonnegative solutions by
Contejean–Devie, and Presburger arithmetic by Cooper's algorithm;
transcendental equations reduced to polynomial ones through kernels with
side conditions and inverted with a database of inverse images, the
parameters carrying their assumptions.

```python
>>> from sympy_extras.functions import exp, sin, cos
>>> from sympy_extras.sets import Complexes, Reals
>>> from sympy_extras.assumptions.solve import solve
>>> a, b, x, y = symbols('a b x y')
>>> resolve(Exists(y, Eq(a*y + b, 0) & (y > 0)))
(Eq(a, 0) & Eq(b, 0)) | ((a > 0) & (b < 0)) | ((b > 0) & (a < 0))
>>> resolve(Exists(x, Eq(x**2 + a*x + b, 0) & Eq(2*x + a, 0)), domain=Complexes)
Eq(a**2 - 4*b, 0)
>>> resolve(Exists(x, Eq(2*x, y)), domain=Integers)
Eq(Mod(y, 2), 0)
>>> solve(Eq(3*x + 5*y, 22), [x, y], (x >= 0) & (y >= 0), domain=Integers)
{(4, 2)}
>>> solve(Eq(sin(x) + cos(x), 1), x, (x > 0) & (x < 3))
{pi/2}
>>> solve(Eq(exp(x), a), x, domain=Reals)
ConditionSet(x, a > 0, {log(a)})

```

### Linear ODEs, first order PDEs, definite sums, limits (`sympy_extras.solvers`, `sympy_extras.concrete`, `sympy_extras.assumptions`)

The algorithms of Mathematica's `DSolve`, `Sum` and `Limit` that SymPy
lacks (mapping in [docs/reduce.md](docs/reduce.md)): Kovacic's
algorithm for the Liouvillian solutions of second order linear ODEs (all
three cases); polynomial, rational and hyperexponential solutions,
first order right factors and reduction of order for linear ODEs of any
order with polynomial coefficients (Abramov–Bronstein–Petkovšek,
Singer, Beke); complete integrals of first order nonlinear PDEs by
Charpit's method; Zeilberger's algorithm and Wilf–Zeilberger
certificates for definite hypergeometric sums; limits and series with
statement assumptions and case distinctions.

```python
>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.functions import binomial
>>> from sympy_extras.solvers.kovacic import dsolve_kovacic
>>> from sympy_extras.solvers.linear_ode import dsolve_linear
>>> from sympy_extras.solvers.charpit import complete_integral
>>> from sympy_extras.concrete.zeilberger import zeilberger_sum, wz_prove
>>> from sympy_extras.assumptions.limits import limit
>>> x, y = symbols('x y')
>>> f = Function('y')(x)
>>> dsolve_kovacic(f.diff(x, 2) + f.diff(x)/x + (1 - 1/(4*x**2))*f, f)
[exp(I*x)/sqrt(x), exp(-I*x)/sqrt(x)]
>>> dsolve_linear(x*f.diff(x, 2) - (x + 2)*f.diff(x) + 2*f, f)
[x**2 + 2*x + 2, exp(x)]
>>> u = Function('u')(x, y)
>>> complete_integral(u.diff(x)*u.diff(y) - 1, u)
Eq(u(x, y), a*x + b + y/a)
>>> n, k = Symbol('n', integer=True, nonnegative=True), Symbol('k', integer=True)
>>> zeilberger_sum((-1)**k*binomial(2*n, k)**3, (k, 0, 2*n))
(-1)**n*factorial(3*n)/factorial(n)**3
>>> wz_prove(binomial(n, k)**2, binomial(2*n, n), n, k)
True
>>> limit(exp(a*x), x, oo)
Piecewise((oo, a > 0), (1, Eq(a, 0)), (0, a < 0))

```

### Linear and first order ODEs beyond `dsolve` (`sympy_extras.solvers`)

Kovacic's algorithm (`dsolve_kovacic`), polynomial, rational and
hyperexponential solutions of linear equations of any order with
exponential parts from the Newton polygon (`dsolve_linear`), Bessel,
Whittaker and hypergeometric solutions recognised through the normal
form (`special_solutions`), factorisation of linear differential
operators by Beke's algorithm (`factor_operator`, used by
`dsolve_linear` for equations of order three and more), systems
`Y' = A Y + b` through a cyclic vector, with rational solutions by
Barkatou's method and variation of constants (`dsolve_system`), Abel,
Chini and d'Alembert–Lagrange first order equations
(`dsolve_first_order`), and first order equations `y' = P(x, y)/Q(x, y)`
with polynomial `P`, `Q` solved by the Prelle–Singer procedure
(`prelle_singer`): the Darboux polynomials and exponential factors of the
field up to a degree bound, a Darboux integrating factor from a linear
system for their exponents, and the first integral by quadrature
(`darboux_polynomials`, `darboux_integrating_factor`,
`darboux_first_integral`). See
[docs/solvers.md](docs/solvers.md); the Kamke benchmark results are in
[benchmarks/README.md](benchmarks/README.md).

```python
>>> from sympy_extras.solvers.special import special_solutions
>>> n = symbols('n')
>>> y = Function('y')(x)
>>> dsolve_linear(x*y.diff(x, 2) - (x + 2)*y.diff(x) + 2*y, y)
[x**2 + 2*x + 2, exp(x)]
>>> special_solutions(x**2*y.diff(x, 2) + x*y.diff(x) + (x**2 - n**2)*y, y)
[besselj(n, x), bessely(n, x)]
>>> from sympy_extras.solvers.darboux import prelle_singer
>>> prelle_singer(x*(1 - y)*y.diff(x) - y*(x - 1), y)          # Lotka–Volterra
Eq(-x - y(x) + log(x) + log(y(x)), C1)

```

Linear recurrences with polynomial coefficients are solved beyond SymPy's
`rsolve` (`sympy_extras.solvers.recurr`): Petkovšek's hypergeometric
solutions and the d'Alembertian solutions of Abramov and Petkovšek, the
nested sums of hypergeometric terms, found by reduction of order; the
harmonic numbers, the derangement numbers and `y(n + 1) = (n + 1) y(n) + 1`,
on which `rsolve` returns nothing or misses a solution, are solved, with
particular solutions for hypergeometric right-hand sides and initial
values. The module is native (written on the core, without SymPy).

```python
>>> from sympy_extras.core import Eq, Function, Symbol
>>> from sympy_extras.solvers.recurr import rsolve_linear
>>> n = Symbol('n')
>>> u = Function('u')
>>> rsolve_linear(u(n + 1) - (n + 1)*u(n) - 1, u(n))
C0*factorial(n) + factorial(n)*Sum(1/factorial(k + 1), (k, 0, n - 1))
>>> rsolve_linear(Eq((n + 2)*u(n + 2), (2*n + 3)*u(n + 1) - (n + 1)*u(n)), u(n), {u(0): 0, u(1): 1})
harmonic(n)
>>> rsolve_linear(u(n + 1) - n*(u(n) + u(n - 1)), u(n), {u(0): 1, u(1): 0})   # derangements
-factorial(n)*Sum((-1)**k/factorial(k + 1), (k, 0, n - 1)) + factorial(n)

```

`rsolve` (in `solvers/rsolve.py`) dispatches a recurrence to
`rsolve_linear`, or to the nonlinear methods of
`solvers/nonlinear_recurrences.py`: periodic recurrences (Lyness' `y(n + 2)
= (y(n + 1) + 1)/y(n)`, a `Piecewise` in `Mod(n, 5)`), multiplicative ones
(`y(n + 2) = y(n + 1)*y(n)`, `y(n + 1) = n*y(n)**2`, by linear recurrences
of the exponents), Riccati recurrences (`y(n + 1) = (a y(n) + b)/(c y(n) +
d)`, by a linear recurrence of the first or the second order) and maps
conjugate to powers or Chebyshev polynomials (`y(n + 1) = 2*y(n)**2 - 1`,
the logistic map at `r = 4`, Newton's iteration for a square root);
`rsolve_system` solves systems of linear recurrences with
coefficients rational in `n` (singular leading matrices by the shuffle
algorithm, a scalar recurrence per component by a cyclic vector, cases where
a parameter changes the structure), and `rsolve_bivariate` (also `rsolve` on
a function of two indices) linear recurrences in two indices with constant
coefficients, by bivariate generating functions (in
`solvers/recurrence_systems.py`). `diophantine` (in `solvers/diophantine.py`) is
SymPy's solver ported onto the core, with every family of solutions of a
quadratic cone (SymPy's single family misses `(3, 4, 5)` of `x**2 + y**2 =
z**2`), binary forms of degree 3 and more by `thue`, and the sign symmetries
of `permute=True` computed from the equation. Quadratic equations in three
or more unknowns with linear terms (`solvers/diophantine_quadratic.py`)
are solved completely, as finite sets or families over congruence classes,
or proved to have no solution by a local obstruction (which also settles
`x**3 + y**3 + z**3 = 4`); `ntheory/quadratic_forms.py` has binary
quadratic forms, class numbers, exact `r2`, `r3`, `r4` and Hilbert
symbols.

```python
>>> from sympy_extras.solvers.rsolve import rsolve
>>> rsolve(u(n + 2) - u(n + 1)*u(n), u(n), {0: 1, 1: 2})
2**(-sqrt(5)*(1/2 - sqrt(5)/2)**n/5 + sqrt(5)*(1/2 + sqrt(5)/2)**n/5)
>>> D, k = Function('D'), Symbol('k')
>>> rsolve(Eq(D(n, k), D(n - 1, k) + D(n, k - 1) + D(n - 1, k - 1)), D(n, k), {D(n, 0): 1, D(0, k): 1})  # Delannoy
Sum(binomial(n, j)*binomial(-j + k + n, -j + k), (j, 0, k))
>>> from sympy_extras.solvers.diophantine import diophantine
>>> xi, eta = Symbol('xi', integer=True), Symbol('eta', integer=True)
>>> sorted(diophantine(xi**3 - 3*xi*eta**2 - eta**3 - 1, syms=(xi, eta)))
[(-3, 2), (-1, 1), (0, -1), (1, -3), (1, 0), (2, 1)]

```

`diophantine_system` (in `solvers/diophantine_systems.py`) gives all the
integer solutions of a system of polynomial equations and inequalities, by
a reduction which keeps every solution (integer roots, Hermite normal
forms, factors, the exact projections of a bounded set, the divisors of a
constant, Gröbner bases, the families of `diophantine` substituted in the
other equations); `solve` uses it with `domain=Integers` or `Naturals`.

```python
>>> from sympy_extras.solvers.diophantine_systems import diophantine_system, integer_points
>>> xi, eta, zeta = Symbol('xi'), Symbol('eta'), Symbol('zeta')
>>> diophantine_system([xi**2 + eta**2 - zeta**2, xi + eta - zeta + 4], [xi, eta, zeta])[:3]
[IntegerFamily((-12, -5, -13)), IntegerFamily((-8, -6, -10)), IntegerFamily((-6, -8, -10))]
>>> len(integer_points([xi**2 + eta**2 + zeta**2 <= 10], [xi, eta, zeta]))
147

```

### Thue equations, second order integrating factors, Abel invariants, polygamma series

The last items of the notes: `thue` solves Thue equations `F(x, y) = m`
completely (Baker's method with the reduction of Tzanakis and de Weger),
`dsolve_second_order` finds integrating factors and linearising
transformations of second order equations (Lie's test, the fibre
preserving construction, and the rectification of two commuting
symmetries), `abel_ode` recognises the integrable Abel classes through
their invariants, and `polygamma_series` sums Euler sums and series of
polygamma functions in zeta values.

```python
>>> from sympy_extras.solvers.thue_equation import thue
>>> from sympy_extras.solvers.second_order import dsolve_second_order
>>> from sympy_extras.concrete.eulersums import polygamma_series
>>> thue(x**3 + x**2*y - 2*x*y**2 - y**3, 1, x, y)
[(-9, 5), (-1, -1), (-1, 1), (-1, 2), (0, -1), (1, 0), (2, -1), (4, -9), (5, 4)]
>>> f = Function('y')(x)
>>> dsolve_second_order(f.diff(x, 2) + 3*f*f.diff(x) + f**3, f)
[Eq(y(x), 2*(C2 + x)/(2*C1 + 2*C2*x + x**2))]
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import harmonic
>>> m = Symbol('m')
>>> polygamma_series(harmonic(m)/m**2, m)
2*zeta(3)

```

### Transcendental roots, differential-algebraic equations, convergence (`sympy_extras.solvers`, `sympy_extras.concrete`)

More of the algorithms of Mathematica's notes (see
[docs/reduce.md](docs/reduce.md)): real roots of transcendental functions
isolated exactly and returned by `solve` as `TranscendentalRoot` objects
(`sympy_extras.solvers.isolation`); linear differential-algebraic
equations with constant coefficients through the core-nilpotent
decomposition of the pencil (`sympy_extras.solvers.dae`); convergence
of series and infinite products with conditions on the parameters by the
tests of d'Alembert, Raabe, Bertrand, Cauchy and Leibniz
(`sympy_extras.concrete.convergence`, native; on SymPy objects
`sympy_extras.concrete.convergence_sympy`); Dirichlet series of the
arithmetic functions by pattern matching (`sympy_extras.concrete.dirichlet`);
sequence limits with assumptions (`limit_seq`); linear questions in `ask`
decided by virtual substitution and the parity of integer polynomials in
`refine`.

```python
>>> from sympy_extras.functions import mobius
>>> from sympy_extras.matrices import ExprMatrix
>>> from sympy_extras.assumptions.limits import limit_seq
>>> from sympy_extras.solvers.dae import dsolve_dae
>>> from sympy_extras.concrete.convergence import sum_convergence
>>> n, p = symbols('n p')
>>> solve(Eq(x, cos(x)), x, domain=Reals)
{TranscendentalRoot(x - cos(x), x, 5/8, 3/4)}
>>> dsolve_dae(ExprMatrix.from_rows([[1, 0], [0, 0]]), ExprMatrix.from_rows([[0, -1], [1, 0]]),
...            ExprMatrix.column([0, sin(x)]), x).solution.transpose()
ExprMatrix([[sin(x), cos(x)]])
>>> sum_convergence(x**n/n, n)
(x >= -1) & (x < 1)
>>> sum_convergence(1/n**p, n)
p > 1
>>> from sympy_extras.concrete.dirichlet import dirichlet_series
>>> dirichlet_series(mobius(n)/n**p, n)
(1/zeta(p), re(p) > 1)
>>> limit_seq(p**n, n, assumptions=(p > -1) & (p < 0))
0
>>> refine((-1)**(n**2 + n), element(n, Integers))
1

```

### Definite integration: the Marichev–Adamchik method, integrals over regions (`sympy_extras.integrals`)

`definite_integral` computes definite integrals without antiderivatives,
the way Mathematica and REDUCE's DEFINT do: the range is cut at the kinks
and the singularities of the integrand, mapped onto `(0, oo)`, `(0, 1)` or
`(1, oo)`, and the integral of a power of `x` times at most two functions
of a table of Mellin transforms is a Meijer G-function (Parseval's formula
for the Mellin transform), written as hypergeometric functions by Slater's
theorem. The strips of the transforms are the convergence conditions on
the parameters, decided against the assumptions or reported in a
`Piecewise`. Creative telescoping (Almkvist–Zeilberger), differentiation
under the integral sign, an antiderivative from the Risch algorithm (ported
from Aaron Meurer's unmerged SymPy pull requests) evaluated by one-sided
limits at every discontinuity, Ramanujan's master theorem and the method
of brackets come next; SymPy's `integrate` is the last resort, and its
answer is accepted only when a numerical check passes. `IntegralByRanges` integrates
over a region described by polynomial inequalities, decomposed into stacks
of intervals by the cylindrical algebraic decomposition. See
[docs/integrals.md](docs/integrals.md).

```python
>>> from sympy_extras.core import S, pi
>>> from sympy_extras.integrals.definite import definite_integral
>>> from sympy_extras.integrals.regions import IntegralByRanges
>>> from sympy_extras.integrals.mellin import mellin_transform
>>> x, y, k, s = symbols('x y k s')
>>> a, b = symbols('a b', positive=True)
>>> definite_integral(x**k/(x + 3), (x, 0, oo))
Piecewise((-3**k*pi/sin(pi*k), (k > -1) & (k < 0)), (Integral(x**k/(x + 3), (x, 0, oo)), True))
>>> definite_integral(exp(-a*x)*sin(b*x)/x, (x, 0, oo))
atan(b/a)
>>> definite_integral(exp(-a*x)*cos(k*x), (x, 0, oo), element(k, Reals))
a/(a**2 + k**2)
>>> definite_integral(x**k*(1 - x)**k, (x, 0, 1), k > -1)
gamma(k + 1)**2/gamma(2*k + 2)
>>> definite_integral(log(x)**2/(1 + x**2), (x, 0, oo))
pi**3/8
>>> definite_integral(x**(S(1)/3)/sqrt(-log(x)), (x, 0, 1))
sqrt(3)*sqrt(pi)/2

```

Singular integrands, kinks and trigonometric powers, where an
antiderivative evaluated at the endpoints goes wrong or does not exist:

```python
>>> definite_integral(1/(x*sqrt((x + 1)**2)), (x, -oo, -2))
-log(2)
>>> definite_integral(1/x, (x, -1, 2))
Integral(1/x, (x, -1, 2))
>>> definite_integral(Abs(x - 1)/sqrt(x), (x, 0, 2))
2*(4 - sqrt(2))/3
>>> definite_integral(sqrt(sin(x)), (x, 0, pi/2))
2*sqrt(pi)*gamma(3/4)/gamma(1/4)
>>> definite_integral(sqrt(1 - cos(x)), (x, 0, 2*pi))
4*sqrt(2)
>>> definite_integral(x*exp(x)*exp(k*x)/(exp(x) + 3), (x, -oo, oo), (k > -1) & (k < 0))
3**k*pi*(polygamma(0, -k) - polygamma(0, k + 1) - log(3))/sin(pi*k)

```

The Mellin transforms come with their strips, and the region integrals
with a case distinction on the parameters:

```python
>>> mellin_transform(1/(1 + x), x, s)
MellinTransform(gamma(s)*gamma(1 - s), (0, 1))
>>> IntegralByRanges(x*y, (x > 0) & (y > 0) & (x + y < 1)).doit()
1/24
>>> IntegralByRanges(1, x**2 + y**2 < b**2, [x, y]).doit()
pi*b**2
>>> IntegralByRanges(1, Eq(x**2 + y**2, 1), measure='hausdorff').doit()
2*pi

```

Three kernels with a trigonometric factor go through exponentials with
complex scales, `regularize=True` gives Hadamard's finite part of a
divergent Mellin-type integral, and the Fourier series of the classical
table are integrated termwise:

```python
>>> from sympy_extras.core import I
>>> from sympy_extras.functions import besselj
>>> definite_integral(exp(-2*x)*cos(x)*besselj(0, x), (x, 0, oo))
2**(3/4)*sqrt(5)*(sin(atan(1/7)/2) + 2*cos(atan(1/7)/2))/20
>>> definite_integral(x**(-S(3)/2)*exp(-x), (x, 0, oo), regularize=True)
-2*sqrt(pi)
>>> definite_integral(x*log(sin(x)), (x, 0, pi/2))
-pi**2*log(2)/8 + 7*zeta(3)/16

```

### A zero test for elementary expressions (`sympy_extras.simplify`)

`is_zero`, `equal` and `canonical_form` decide identities between
elementary expressions by the Risch–Rosenlicht structure theorem: the
expression is written as a rational function of exponentials, logarithms
and roots which are proven algebraically independent, so it vanishes
exactly when its numerator does. `True` is a proof, and the branches are
part of the question: an identity between logarithms or roots holds on the
region of the assumptions.

```python
>>> from sympy_extras.core import Rational
>>> from sympy_extras.functions import atan
>>> from sympy_extras.simplify.structure import is_zero, canonical_form
>>> x, y = symbols('x y')
>>> is_zero(sin(x + y) - sin(x)*cos(y) - cos(x)*sin(y)), is_zero(exp(x) - x - 1)
(True, False)
>>> is_zero(log(x**2) - 2*log(x)), is_zero(log(x**2) - 2*log(x), x > 0)
(False, True)
>>> is_zero(atan(x) + atan(1/x) - pi/2, x > 0)
True
>>> is_zero(pi/4 - 4*atan(Rational(1, 5)) + atan(Rational(1, 239)))
True
>>> canonical_form((sqrt(x) + 1)**2 - x - 1)
2*sqrt(x)

```

SymPy's `simplify` leaves Machin's formula as it is and its `equals` samples
it. `sympy_extras.simplify.structure` is native (written on the core,
without SymPy); `structure_sympy` is its face on SymPy expressions. See
[docs/simplify.md](docs/simplify.md).

### Differential elimination: Janet bases and Rosenfeld–Gröbner (`sympy_extras.polys.differential`, face `differential_sympy`)

The differential counterpart of Gröbner bases. `janet_basis` completes a
linear system of partial differential equations with all its
integrability conditions: it decides consistency and the membership of a
consequence, and counts the solutions without solving. `rosenfeld_groebner`
splits a polynomial system of ordinary or partial differential equations
into regular differential systems, which separates the general solution
from the singular ones, finds the hidden constraints of
differential-algebraic systems and eliminates unknowns. The package works
on the objects of the core and imports no SymPy; `differential_sympy` is
its face on SymPy objects.

```python
>>> from sympy_extras.polys.differential import janet_basis, rosenfeld_groebner
>>> x, y, z = symbols('x y z')
>>> u = Function('u')(x, y, z)
>>> J = janet_basis([u.diff(z, 2) + y*u.diff(x, 2), u.diff(y, 2)], [u])
>>> J.dimension, J.contains(u.diff(z, 4))
(12, True)
>>> p = Function('p')(x)
>>> I = rosenfeld_groebner([p.diff(x)**2 - 4*p], [p])
>>> [c.equations for c in I.components]
[[-4*p(x) + Derivative(p(x), x)**2], [p(x)]]
>>> I.components[0].contains(p.diff(x, 2) - 2)
True

```

The size of the symmetry algebra of a differential equation follows from
the Janet basis of its determining equations:

```python
>>> from sympy_extras.solvers.lie import symmetry_janet_basis
>>> symmetry_janet_basis(p.diff(x, 2), p).dimension
8

```

See [docs/differential.md](docs/differential.md).

### Triangular decompositions: regular chains (`sympy_extras.polys.regularchains`, face `regularchains_sympy`)

`triangularize` solves a system of polynomial equations by writing its
zeros as a union of *regular chains*: triangular systems which are solved
one variable after the other. Unlike a lexicographic Gröbner basis it works
in any dimension, separates the components, and discusses the parameters
(the symbols put last); `solve_poly_system` refuses the first system below.

```python
>>> from sympy_extras.polys.regularchains import triangularize
>>> a, b, c, p, q, x, y, z = symbols('a b c p q x y z')
>>> triangularize([x*z - y, y*z - x], x, y, z)
[RegularChain([y, x], x, y, z), RegularChain([z + 1, x + y], x, y, z), RegularChain([z - 1, x - y], x, y, z)]
>>> for chain in triangularize([a*x**2 + b*x + c], x, a, b, c):
...     print(chain.polys, chain.initials)
[a*x**2 + b*x + c] [a]
[a, b*x + c] [1, b]
[c, b, a] [1, 1, 1]

```

The solutions of a chain are its zeros where no initial (leading
coefficient) vanishes. The decomposition in the sense of Lazard (the
default) describes all the zeros; the one in the sense of Kalkbrener only
the generic points of every component, here the double roots of a cubic:

```python
>>> f = x**3 + p*x + q
>>> triangularize([f, f.diff(x)], x, p, q, mode='kalkbrener')
[RegularChain([4*p**3 + 27*q**2, 2*p*x + 3*q], x, p, q)]

```

`RegularChain` decides the membership in its saturated ideal by
pseudo-division (`contains`, `reduce`), splits itself where a polynomial is
a zero divisor (`regularize`, `intersect`, `regular_gcd`: the D5 principle)
and computes its isolated solutions, exactly (`solutions`, the real ones
with `real=True`) and numerically (`numerical_solutions`); `solve` uses
them for the polynomial systems `nonlinsolve` answers wrongly. See
[docs/regularchains.md](docs/regularchains.md).

### The core: unevaluating classes, evaluating functions (`sympy_extras.core`)

The replacement of `sympy.core`, on which the native modules are written: the
classes build exactly the node they are asked for (`Add(x, x)` has the
arguments `(x, x)`), so that their types are honest and the package is
checked by mypy in strict mode; the evaluation of SymPy's constructors is
done by functions of the same name in lower case (`add(x, x)` is `2*x`),
which the operators call and which `doit` applies to a tree. Everything
else keeps SymPy's names, evaluated forms, assumptions and printing: the
pattern matching (`Wild`, `match`, `replace`), `Mod`, `Subs`, `Order`,
the full set of `is_*` predicates, the connectives (`And`, `Or`, `Not`,
... with `and_`, `or_`, `not_`, ...), `Q` and `ask`, `refine`, the methods
of `Expr` (`series`, `simplify`, `integrate`, ... call the native modules),
`factor_terms`, the order of the arguments of sums and products, the
context managers, the cache, the traversals and the integer helpers;
`to_sympy`/`from_sympy` convert in both directions, every object of SymPy
included; the conventions of the methods (`srepr`, `sort_key`, `evalf`,
`count_ops`, `extract_multiplicatively`, ...) are SymPy's, checked on
random expressions, and the arithmetic runs within a factor of two of
`sympy.core`. See `docs/core.md`.

```python
>>> from sympy_extras.core import Symbol, Add, add, sqrt, Eq, eq
>>> from sympy_extras.interop import to_sympy
>>> x = Symbol('x')
>>> Add(x, x), Add(x, x).args, add(x, x), x + x
(x + x, (x, x), 2*x, 2*x)
>>> Eq(x, x), eq(x, x), sqrt(8)*sqrt(2), (x**2 + 2*x + 1).diff(x)
(Eq(x, x), True, 4, 2*x + 2)
>>> Add(x, 1, x).doit(), to_sympy(Add(x, x)), to_sympy(Add(x, x), evaluate=False)
(2*x + 1, 2*x, x + x)

```

### Principal subresultant coefficients (`sympy_extras.polys.subresultants`)

`dup_psc` and `psc` compute the principal subresultant coefficients of two
polynomials, the leading coefficients of the subresultant sequence, which
are needed by Hong's projection operator: natively on the typed dense
polynomials and rings, and in the SymPy face
`sympy_extras.polys.subresultants_sympy` (with `dmp_psc`) on SymPy's dense
representation and rings.

```python
>>> from sympy_extras.polys.subresultants import psc
>>> R = PolyRing(ZZ, ['x', 'y'])
>>> x, y = R.gens
>>> [str(c) for c in psc(x**2*y + x, x + y)]
['y**3 - y', '1']

```

### Lattices, roots, algebraic numbers and exact solving on the typed layer

A group of algorithms written on the typed polynomial layer (no SymPy
inside), each described in `docs/dense.md` or `docs/solvers.md`.

**Lattice reduction and integer linear algebra** (`polys.lattice`): the
LLL algorithm in all-integer form, Hermite and Smith normal forms,
integer kernels and linear Diophantine systems. On top of it, van
Hoeij's knapsack factorisation replaces the exponential subset search of
Zassenhaus' algorithm in `polys.factortools`.

```python
>>> from sympy_extras.polys.lattice import lll, solve_integer_system, smith_normal_form
>>> lll([[1, 0, 0, 1000000], [0, 1, 0, 1414214], [0, 0, 1, 2828427]])[0]      # sqrt(8) = 2 sqrt(2)
[0, -2, 1, -1]
>>> solve_integer_system([[1, 2, 3], [4, 5, 6]], [6, 15], 3)
IntegerSolutions([1, 1, 1], [[1, -2, 1]])
>>> smith_normal_form([[2, 4, 4], [-6, 6, 12], [10, -4, -16]])
[2, 6, 12]

```

**Complex roots** (`polys.complexroots`): isolation in rectangles by
exact winding numbers, certified refinement, root counts in half-planes
and discs (the criteria of Routh–Hurwitz and Schur–Cohn).

```python
>>> from fractions import Fraction
>>> from sympy_extras.polys.complexroots import dup_isolate_complex_roots_sqf, dup_hurwitz_stable_p
>>> quartic = [Fraction(c) for c in (1, 0, 0, 0, 4)]                          # roots 1 + i, 1 - i, -1 + i, -1 - i
>>> dup_isolate_complex_roots_sqf(quartic, Fraction(1, 1000))[1].contains(Fraction(1), Fraction(1))
True
>>> dup_hurwitz_stable_p([Fraction(c) for c in (1, 3, 3, 1)]), dup_hurwitz_stable_p(quartic)
(True, False)

```

**Algebraic numbers** (`polys.numberfields`): exact arithmetic in the
field of all algebraic numbers (`qqbar.Algebraic`: a minimal polynomial
and an isolating region), principal roots, primitive elements,
recognition of a number from its decimals by LLL, integral bases and
field discriminants (Round 2).

```python
>>> from sympy_extras.polys.numberfields.qqbar import Algebraic, algebraic_roots
>>> from sympy_extras.polys.numberfields.recognize import recognize_algebraic
>>> from sympy_extras.polys.numberfields.basis import field_discriminant
>>> sqrt2, sqrt3 = Algebraic.from_rational(2).sqrt(), Algebraic.from_rational(3).sqrt()
>>> sqrt2 + sqrt3
Algebraic([1, 0, -10, 0, 1], 3.14626437)
>>> (5 + 2*sqrt2*sqrt3).sqrt() == sqrt2 + sqrt3, 1/(sqrt3 - sqrt2) == sqrt2 + sqrt3
(True, True)
>>> recognize_algebraic(Fraction(3146264369941972, 10**15), digits=15)
Algebraic([1, 0, -10, 0, 1], 3.14626437)
>>> field_discriminant([1, -1, -2, -8]), field_discriminant([1, 0, -10, 0, 1])
(-503, 2304)

```

**Polynomial systems** (`polys.fglm`, `polys.zerodim`): the change of
monomial order for zero-dimensional ideals, and all the solutions of a
system with finitely many, with exact coordinates.

```python
>>> from sympy_extras.polys.domains import QQ
>>> from sympy_extras.polys.rings import PolyRing, lex
>>> from sympy_extras.polys.zerodim import solve_zero_dimensional
>>> R = PolyRing(QQ, ['x', 'y'], lex)
>>> x, y = R.gens
>>> points = solve_zero_dimensional([x*x + y*y - R.one, y - x*x], R)          # a circle and a parabola
>>> len(points), [p for p in points if p[0].is_real and p[0] > 0]
(4, [[Algebraic([1, 0, 1, 0, -1], 0.7861513778), Algebraic([1, 1, -1], 0.6180339887)]])

```

**Finite fields** (`polys.domains.galoisfield`, `polys.galoisfactor`):
`GF(p**n)` as a coefficient domain and factorisation over it.

```python
>>> from sympy_extras.polys.domains.galoisfield import GaloisField
>>> from sympy_extras.polys.galoisfactor import gfq_factor
>>> gfq_factor([[1], [1], [1]], GaloisField(2, 2))                            # x**2 + x + 1 over GF(4)
([1], [([[1], [1, 0]], 1), ([[1], [1, 1]], 1)])

```

**Guessing** (`concrete.guess`): the recurrence, differential or
algebraic equation behind the first terms of a sequence, and closed forms
through the recurrence solver.

```python
>>> from sympy_extras.core import Function, Symbol
>>> from sympy_extras.concrete.guess import guess_recurrence, guess_closed_form
>>> n = Symbol('n')
>>> guess_recurrence([1, 1, 2, 5, 14, 42, 132, 429, 1430, 4862, 16796]).as_expr(Function('a'), n)
(-4*n - 2)*a(n) + (n + 2)*a(n + 1)
>>> guess_closed_form([1, 0, 1, 2, 9, 44, 265, 1854, 14833, 133496, 1334961, 14684570], n)
-factorial(n)*Sum((-1)**k/factorial(k + 1), (k, 0, n - 1)) + factorial(n)

```

**Diophantine equations and linear arithmetic** (`solvers`): all the
solutions of `r a**x - s b**y = c` (Baker's method with reduction), the
integer zeros of exponential polynomials, exact linear and integer
programming with certificates, Fourier–Motzkin elimination.

```python
>>> from sympy_extras.solvers.exponential_diophantine import pillai
>>> from sympy_extras.solvers.simplex import linear_program, integer_program
>>> pillai(3, 2, 1), pillai(2, 3, 13)
([(1, 1), (2, 3)], [(4, 1), (8, 5)])
>>> best = linear_program([5, 4], [[6, 4], [1, 2], [-1, 0], [0, -1]], [24, 6, 0, 0])
>>> best.value == 21, best.point == [3, Fraction(3, 2)], best.dual == [Fraction(3, 4), Fraction(1, 2), 0, 0]
(True, True, True)
>>> integer_program([5, 4], [[6, 4], [1, 2], [-1, 0], [0, -1]], [24, 6, 0, 0])
IntegerProgramResult('optimal', value=20, point=[4, 0])

```

### The Z-transform (`sympy_extras.concrete.ztransform`)

The unilateral Z-transform of sequences and the inverse of every rational
function whose poles are found in radicals (see
[docs/solvers.md](docs/solvers.md)).

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import sin
>>> from sympy_extras.concrete.ztransform import z_transform, inverse_z_transform
>>> n, z, w = Symbol('n'), Symbol('z'), Symbol('w')
>>> z_transform(n*2**n, n, z), z_transform(sin(w*n), n, z)
(2*z/(z**2 - 4*z + 4), z*sin(w)/(z**2 - 2*z*cos(w) + 1))
>>> inverse_z_transform(z/(z**2 - z - 1), z, n)
-sqrt(5)*(1/2 - sqrt(5)/2)**n/5 + sqrt(5)*(1/2 + sqrt(5)/2)**n/5
>>> inverse_z_transform(z/(z**2 - z + 1), z, n)
2*sqrt(3)*sin(pi*n/3)/3

```

### Linear algebra on matrices of expressions (`sympy_extras.matrices`)

Determinants, inverses, ranks, null spaces, linear systems and
characteristic polynomials of matrices with symbolic entries, by
fraction-free elimination (Bareiss) and Berkowitz' algorithm over the
polynomial ring of the entries: no rational function is added to another
one on the way, and the results are in lowest terms. An 8 x 8 determinant
with entries linear in two symbols takes 0.1 s (27 s with
`sympy.Matrix.det`). See [docs/matrices.md](docs/matrices.md).

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.matrices import ExprMatrix
>>> from sympy_extras.matrices.linalg import linear_solve
>>> a, b, c, x = (Symbol(s) for s in 'abcx')
>>> V = ExprMatrix.from_rows([[1, a, a**2], [1, b, b**2], [1, c, c**2]])
>>> V.det()
-a**2*b + a**2*c + a*b**2 - a*c**2 - b**2*c + b*c**2
>>> ExprMatrix.from_rows([[1, a], [a, 1]]).inv()
ExprMatrix([[-1/(a**2 - 1), a/(a**2 - 1)], [a/(a**2 - 1), -1/(a**2 - 1)]])
>>> ExprMatrix.from_rows([[2, 1], [1, 2]]).charpoly(x)
x**2 - 4*x + 3
>>> linear_solve(ExprMatrix.from_rows([[1, 1, 1], [1, 2, a]]), ExprMatrix.column([1, 2]))
LinearSolution(ExprMatrix([[0], [1], [0]]), [ExprMatrix([[a - 2], [1 - a], [1]])])

```

Eigenvalues and eigenvectors are computed per irreducible factor of the
characteristic polynomial, by elimination over the extension field it
defines, so that diagonalisability is decided even when the eigenvalues
have no closed form:

```python
>>> M = ExprMatrix.from_rows([[a, b], [b, a]])
>>> M.eigenvals(), M.diagonalize()
({a - b: 1, a + b: 1}, (ExprMatrix([[-1, 1], [1, 1]]), ExprMatrix([[a - b, 0], [0, a + b]])))
>>> ExprMatrix.from_rows([[a, 1], [0, a]]).is_diagonalizable()
False

```

The Jordan form (`M.jordan_form()`), the exact singular value
decomposition of rational matrices (`M.svd()`), the matrix exponential
and symbolic powers are built on the same construction:

```python
>>> t, n = Symbol('t'), Symbol('n')
>>> ExprMatrix.from_rows([[1, -2], [2, 1]]).exp(t)
ExprMatrix([[exp(t)*cos(2*t), -exp(t)*sin(2*t)], [exp(t)*sin(2*t), exp(t)*cos(2*t)]])
>>> ExprMatrix.from_rows([[2, 1], [0, 2]]).power(n)
ExprMatrix([[2**n, 2**n*n/2], [0, 2**n]])

```

Exact decompositions (LU, LDL, Cholesky, QR, the inertia of symmetric
matrices), matrix equations (Sylvester, Lyapunov), the normal forms which
need no eigenvalue (Smith over `K[x]`, Frobenius, minimal polynomial,
similarity) and step-by-step elimination:

```python
>>> from sympy_extras.matrices.decompositions import inertia
>>> from sympy_extras.matrices.equations import lyapunov_solve
>>> from sympy_extras.matrices.normalforms import frobenius_form, matrix_minimal_polynomial
>>> from sympy_extras.matrices.steps import rref_steps
>>> ExprMatrix.from_rows([[4, 2], [2, 3]]).cholesky(), inertia(ExprMatrix.from_rows([[0, 1], [1, 0]]))
(ExprMatrix([[2, 0], [1, sqrt(2)]]), (1, 1, 0))
>>> lyapunov_solve(ExprMatrix.from_rows([[0, 1], [-1, -a]]), ExprMatrix.eye(2)).particular
ExprMatrix([[(a**2 + 2)/(2*a), -1/2], [-1/2, 1/a]])
>>> matrix_minimal_polynomial(ExprMatrix.from_rows([[2, 0, 0], [0, 2, 0], [0, 0, 3]]), x)
x**2 - 5*x + 6
>>> frobenius_form(ExprMatrix.from_rows([[1, 2], [3, 4]]))[1]
ExprMatrix([[0, 2], [1, 5]])
>>> for step in rref_steps(ExprMatrix.from_rows([[2, 4], [1, 3]])):
...     print(step.operation, ' ', step.matrix)
R1 <- (1/2)*R1   ExprMatrix([[1, 2], [1, 3]])
R2 <- R2 - R1   ExprMatrix([[1, 2], [0, 1]])
R1 <- R1 - (2)*R2   ExprMatrix([[1, 0], [0, 1]])

```

The rank-dependent operations return the generic answer for symbols; with
other kernels (`sin(t)`, `sqrt(2)`) every pivot must be proved nonzero by
the zero test, otherwise `NotImplementedError` is raised.

### Padé approximants, rational interpolation, series reversion (`sympy_extras.series.approximants`)

The `[m/n]` Padé approximant of a function at a point, computed by the
extended Euclidean algorithm on its Taylor polynomial (no linear system,
parameters allowed), the rational function through given points, and the
power series of an inverse function by Lagrange's formula:

```python
>>> from sympy_extras.core import Rational, Symbol
>>> from sympy_extras.functions import exp, sin, tan
>>> from sympy_extras.series.approximants import pade, rational_interpolate, series_reversion
>>> x, y, a = Symbol('x'), Symbol('y'), Symbol('a')
>>> pade(exp(x), x, 2, 2), pade(tan(x), x, 3, 2)
((x**2 + 6*x + 12)/(x**2 - 6*x + 12), (x**3 - 15*x)/(6*x**2 - 15))
>>> pade(exp(a*x), x, 1, 1)
(-a*x - 2)/(a*x - 2)
>>> rational_interpolate([(0, 0), (1, Rational(1, 2)), (2, Rational(2, 3)), (3, Rational(3, 4))], x, 1)
x/(x + 1)
>>> series_reversion(sin(x), x, y, 6), series_reversion(x*exp(x), x, y, 5)
(3*y**5/40 + y**3/6 + y, -8*y**4/3 + 3*y**3/2 - y**2 + y)

```

### Eliminating variables (`sympy_extras.solvers.elimination`)

`eliminate` returns the polynomial relations which a system of equations
implies between the quantities which are not eliminated (the elimination
ideal, by a Gröbner basis), and `implicitize` the implicit equations of a
parametrised curve or surface. Rational functions, sines and cosines,
radicals and exponentials of the eliminated variables are handled
through their algebraic relations:

```python
>>> from sympy_extras.core import Eq, Symbol
>>> from sympy_extras.functions import cos, sin, exp
>>> from sympy_extras.solvers.elimination import eliminate, implicitize
>>> s, t, x, y, z, a, b = (Symbol(n) for n in 'stxyzab')
>>> eliminate([Eq(x, a*cos(t)), Eq(y, b*sin(t))], [t])
[a**2*b**2 - a**2*y**2 - b**2*x**2]
>>> implicitize([cos(t), sin(2*t)], [t], [x, y]), implicitize([s*t, s*t**2, s**2], [s, t], [x, y, z])
([4*x**4 - 4*x**2 + y**2], [x**4 - y**2*z])
>>> implicitize([sin(s)*cos(t), sin(s)*sin(t), cos(s)], [s, t], [x, y, z])
[x**2 + y**2 + z**2 - 1]
>>> eliminate([Eq(2*x, exp(t) + exp(-t)), Eq(2*y, exp(t) - exp(-t))], [t])
[x**2 - y**2 - 1]

```

### Exact global optimisation (`sympy_extras.calculus.optimization`)

The global minimum or maximum of a polynomial (or rational function)
under polynomial equations and inequalities, exactly: the set of values
`{t : exists x, C(x) and f(x) = t}` is computed by quantifier
elimination, and its ends are the infimum and the supremum. Whether they
are attained is part of the answer, with exact points where they are;
nothing is assumed about convexity or compactness.

```python
>>> from sympy_extras.core import Eq, Symbol
>>> from sympy_extras.calculus.optimization import minimize, maximize, value_range
>>> x, y = Symbol('x'), Symbol('y')
>>> minimize((1 - x)**2 + 100*(y - x**2)**2)
Optimum(0, attained at [{x: 1, y: 1}])
>>> maximize(x + y, Eq(x**4 + y**4, 1)).value
IndexedRoot(t**4 - 8, t, 1)
>>> minimize((x*y - 1)**2 + x**2), minimize(x**3 - x)
(Optimum(0, not attained), Optimum(-oo, not attained))
>>> maximize(x + y, (x + 2*y <= 4) & (3*x + y <= 6) & (x >= 0) & (y >= 0))
Optimum(14/5, attained at [{x: 8/5, y: 6/5}])
>>> value_range(x/(1 + x**2))
Interval(-1/2, 1/2)
>>> from sympy_extras.calculus.optimization import minimize_parametric
>>> a = Symbol('a')
>>> minimize_parametric(a*x**2 + x, parameters=[a]), minimize_parametric(a*x - x**2, (x >= 0) & (x <= 1), parameters=[a])
([(a > 0, -1/(4*a)), (a <= 0, -oo)], [(a < 1, a - 1), (a >= 1, 0)])

```

### Interpolation and fitting (`sympy_extras.calculus.interpolation`)

Interpolating polynomials (also with prescribed derivatives), cubic
splines and least squares fits, with exact coefficients:

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.calculus.interpolation import hermite_interpolation, cubic_spline, polynomial_fit
>>> x = Symbol('x')
>>> hermite_interpolation([(0, [0, 1]), (1, [1, 0])], x)
-x**3 + x**2 + x
>>> cubic_spline([(0, 0), (1, 1), (2, 0)], x)
Piecewise((-x**3/2 + 3*x/2, x <= 1), (x**3/2 - 3*x**2 + 9*x/2 - 1, True))
>>> polynomial_fit([(0, 1), (1, 2), (2, 2), (3, 4)], x, 1)
9*x/10 + 9/10

```

### Conics and quadrics (`sympy_extras.geometry.quadrics`)

The type of a conic or of a quadric surface from its equation, with the
centre, the semi-axes and the eccentricity, decided by ranks and
signatures (no eigenvalue is computed for the type):

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.geometry.quadrics import classify_conic, classify_quadric
>>> x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
>>> c = classify_conic(5*x**2 + 4*x*y + 8*y**2 - 36, x, y)
>>> c.kind, c.center, c.semi_axes, c.eccentricity
('ellipse', (0, 0), (3, 2), sqrt(5)/3)
>>> [classify_quadric(e, x, y, z).kind for e in (x*y + y*z + z*x - 1, x*y - z, x**2 + y**2 - z**2)]
['hyperboloid of two sheets', 'hyperbolic paraboloid', 'cone']

```

### Curvature of a metric (`sympy_extras.diffgeom`)

`Metric` takes the components of a metric (or a line element) and
computes the Christoffel symbols, the Riemann, Ricci, Einstein and Weyl
tensors, the scalar curvature, the geodesic equations and the Killing
equations, each component reduced to a normal form modulo
`sin**2 + cos**2 = 1` and the relations of radicals
(`sympy_extras.simplify.normalform.normal_form`), so that a tensor which
vanishes is returned as zero:

```python
>>> from sympy_extras.core import Function, Symbol
>>> from sympy_extras.functions import sin
>>> from sympy_extras.diffgeom import Metric
>>> t, r, theta, phi, m = (Symbol(s) for s in ['t', 'r', 'theta', 'phi', 'm'])
>>> f = 1 - 2*m/r
>>> schwarzschild = Metric([[-f, 0, 0, 0], [0, 1/f, 0, 0], [0, 0, r**2, 0], [0, 0, 0, r**2*sin(theta)**2]],
...                        [t, r, theta, phi])
>>> schwarzschild.christoffel(1, 0, 0), schwarzschild.ricci_scalar(), schwarzschild.kretschmann()
((-2*m**2 + m*r)/r**3, 0, 48*m**2/r**6)
>>> schwarzschild.is_killing([0, 0, 0, 1])
True
>>> a = Function('a')(t)
>>> Metric([[-1, 0, 0, 0], [0, a**2, 0, 0], [0, 0, a**2, 0], [0, 0, 0, a**2]],
...        [t, Symbol('x'), Symbol('y'), Symbol('z')]).ricci_scalar()
(6*a(t)*Derivative(a(t), (t, 2)) + 6*Derivative(a(t), t)**2)/a(t)**2
>>> Metric([[1, 0], [0, r**2]], [r, phi]).geodesic_equations(Symbol('s'))[0]
-r(s)*Derivative(phi(s), s)**2 + Derivative(r(s), (s, 2))

```

### Fourier series (`sympy_extras.series.fouriercoefficients`)

The coefficients of the Fourier series of a piecewise polynomial
function, as formulas in the index:

```python
>>> from sympy_extras.core import Symbol, pi
>>> from sympy_extras.functions import piecewise
>>> from sympy_extras.series.fouriercoefficients import fourier_coefficients
>>> x = Symbol('x')
>>> square = fourier_coefficients(piecewise((-1, x < 0), (1, True)), x, (-pi, pi))
>>> square.an, square.bn, square.partial_sum(3)
(0, (2 - 2*(-1)**n)/(pi*n), 4*sin(x)/pi + 4*sin(3*x)/(3*pi))
>>> fourier_coefficients(x**2, x, (-pi, pi)).an
4*(-1)**n/n**2

```

### Stirling's series (`sympy_extras.series.stirling`)

The asymptotic expansion at infinity of a product of gamma functions,
binomial coefficients and factorials (the logarithms are added before
the exponential is taken, so that `n**n` and `exp(n)` cancel where they
do); `series` at `oo`, `aseries` and `limit` use it:

```python
>>> from sympy_extras.core import Symbol, oo, sqrt
>>> from sympy_extras.core.limits import limit
>>> from sympy_extras.functions import binomial, gamma
>>> n = Symbol('n')
>>> (binomial(2*n, n)/4**n).series(n, oo, 2)
-1/(8*sqrt(pi)*n**(3/2)) + 1/(sqrt(pi)*sqrt(n)) + O(n**(-2), (n, oo))
>>> gamma(n).series(n, oo, 2)
sqrt(2)*sqrt(pi)*n**(n - 1/2)*(1/(12*n) + 1 + O(n**(-2), (n, oo)))*exp(-n)
>>> limit(sqrt(n)*binomial(2*n, n)/4**n, n, oo)
1/sqrt(pi)

```

### Printing: LaTeX and pretty printing (`sympy_extras.printing`)

`latex` prints the native objects with the settings of SymPy's `latex`,
`pretty` and `pprint` draw them as two-dimensional text in Unicode or in
ASCII; every native object has a `_repr_latex_` and a `_repr_pretty_`,
so notebooks and IPython render them, and `init_printing` chooses the
settings. The two printers share one typed framework: the brackets
follow what is printed, not the class of the node, so the defects of
SymPy's printers collected in sympy/sympy#30844 do not occur:

```python
>>> from sympy_extras.core import symbols, Mod, Not, Rational
>>> from sympy_extras.core.limits import Limit
>>> from sympy_extras.functions.elementary.trigonometric import sin
>>> from sympy_extras.printing import latex
>>> x, y, a, b = symbols('x y a b')
>>> print(latex(sin(x)**2/(2*y) + x**Rational(1, 3)))
\sqrt[3]{x} + \frac{\sin^{2}{\left(x \right)}}{2 y}
>>> print(latex(Mod(-x, y)), latex(Not(x > y)), latex(Limit(sin(x), x, a + b)))
\left(- x\right) \bmod y \neg \left(x > y\right) \lim_{x \to \left(a + b\right)^+} \sin{\left(x \right)}
>>> from sympy_extras.printing import pprint, pretty
>>> pprint(sin(x)**2/(2*y) + x**Rational(1, 3), use_unicode=True)  # doctest: +NORMALIZE_WHITESPACE
           2
3 ___   sin (x)
╲╱ x  + ───────
          2⋅y
>>> print(pretty(Mod(-x, y)), '|', pretty(Not(x > y), use_unicode=True))
(-x) mod y | ¬(x > y)
>>> pprint(Rational(2, 3)**x)  # doctest: +NORMALIZE_WHITESPACE
     x
(2/3)

```

See [docs/printing.md](docs/printing.md).

## Behaviour decisions

Where more than one behaviour is defensible (undefined points, exceptional
values of the parameters, conventions which differ from SymPy's), the choice,
its reason and the alternative are in
[docs/conventions.md](docs/conventions.md).

## What this adds to SymPy

[docs/comparison.md](docs/comparison.md) puts seventy-nine questions to SymPy
and to sympy-extras, with the answers of both: 39 which
SymPy cannot answer at all, 26 it returns unevaluated, 10 it answers
partially (a truncated power series where there is a closed form, one
branch of two) and 4 where it is wrong. The examples of sympy-extras
there are doctests, and
[benchmarks/comparison.py](benchmarks/comparison.py) regenerates the whole
comparison against the installed SymPy.

## Layout

The package mirrors the layout of SymPy: the counterpart of `sympy.polys` is
in `sympy_extras/polys`, and so on. Tests live next to the code in `tests`
subdirectories and use the same conventions as SymPy's tests. The modules
named `*_sympy.py` are the faces for SymPy objects.

```
sympy_extras/
    assumptions/
        facts.py             assumptions as statements, translation to predicates and polynomials
        quantifiers.py       ForAll, Exists, prenex normal form
        context.py           assuming, global_assumptions
        ask.py               ask
        refine.py            refine, simplify
        resolve.py           resolve (quantifier elimination over the reals, integers, complexes)
        sat.py               satisfiable, tautology, find_instance
        solve.py             solve with assumptions and a domain
        limits.py            limit, limit_seq and series with assumptions and case distinctions (native)
        limits_sympy.py      the SymPy face of limits, and SymPy's limit_seq
    core/                    the core: unevaluating classes, evaluating functions (docs/core.md)
    functions/
        elementary/
            exponential.py   Exp, Log, LambertW and exp, log, lambertw on the typed core (ported from SymPy)
            complexes.py     Re, Im, Abs, Sign, Arg, Conjugate, Atan2; as_real_imag, conjugation (ported from SymPy)
            integers.py      Floor, Ceiling, Frac and floor, ceiling, frac (ported from SymPy)
            miscellaneous.py Max, Min and max_, min_; root, cbrt, real_root (ported from SymPy)
            piecewise.py     Piecewise, ExprCondPair and piecewise (ported from SymPy)
            trigonometric.py Sin, ..., Csc, Asin, ..., Acsc and sin, ..., acsc (ported from SymPy)
            hyperbolic.py    Sinh, ..., Csch, Asinh, ..., Acsch and sinh, ..., acsch (ported from SymPy)
        combinatorial/
            factorials.py    Factorial, Binomial, RisingFactorial, FallingFactorial (ported from SymPy)
            numbers.py       catalan, fibonacci, lucas, harmonic, bernoulli, euler, bell, genocchi, partition (ported from SymPy)
        special/
            gamma_functions.py Gamma, LogGamma, PolyGamma, DiGamma, TriGamma, LowerGamma, UpperGamma (ported from SymPy)
            delta_functions.py DiracDelta, Heaviside and dirac_delta, heaviside (ported from SymPy)
            zeta_functions.py Zeta, DirichletEta, PolyLog and zeta, dirichlet_eta, polylog (ported from SymPy)
            error_functions.py Erf, ..., Expint, EiNode, SiNode, ..., OffsetLiNode and erf, ..., Ei, Si, ..., Li (ported from SymPy)
            beta_functions.py Beta and beta (ported from SymPy)
            bessel.py        Bessel, Hankel, spherical Bessel and Airy functions (ported from SymPy)
            polynomials.py   Legendre, Chebyshev, Hermite, Laguerre, Jacobi, Gegenbauer polynomials (ported from SymPy)
            spherical_harmonics.py Ynm, Znm, Ynm_c (ported from SymPy)
            tensor_functions.py KroneckerDelta, LeviCivita (ported from SymPy)
            mathieu_functions.py mathieus, mathieuc and their derivatives (ported from SymPy)
            singularity_functions.py SingularityFunction (ported from SymPy)
            hyper.py         Hyper, MeijerG, AppellF1 and hyper, meijerg, appellf1 (ported from SymPy)
            bsplines.py      bspline_basis, bspline_basis_set (ported from SymPy)
            elliptic_integrals.py EllipticK, EllipticF, EllipticE, EllipticPi and elliptic_k, ... (ported from SymPy)
    concrete/
        pisigma.py           ΠΣ-fields and Karr's solver for first order difference equations
        karr.py              karr_sum, karr_term, summation
        creative.py          creative_telescoping, definite_sum
        guess.py             guessing recurrences, differential and algebraic equations, closed forms from the first terms
        zeilberger.py        Zeilberger's algorithm, WZ certificates, definite sums
        qhyper.py            q-Pochhammer symbols, q-Gosper, q-Zeilberger
        rational.py          Abramov's decomposition of rational summands
        zeilberger_sympy.py  the SymPy face of zeilberger: zeilberger_sum, wz_certificate, wz_prove
        qhyper_sympy.py      the SymPy face of qhyper: QPochhammer as a SymPy function, qgosper_sum, qzeilberger, ...
    integrals/
        mellin.py            Mellin transforms as gamma quotients, the table of kernels (native)
        mellin_sympy.py      the SymPy face of mellin
        slater.py            Mellin–Barnes integrals as Meijer G-functions, Slater's theorem (native)
        slater_sympy.py      the SymPy face of slater
        marichev.py          the Marichev–Adamchik method over (0, oo), (0, 1), (1, oo) (native)
        marichev_sympy.py    the SymPy face of marichev
        residues.py          rational, Fourier and trigonometric integrals by residues (native)
        residues_sympy.py    the SymPy face of residues
        contours.py          the rectangle, the sector and the indented line for residues (native)
        contours_sympy.py    the SymPy face of contours
        definite.py          definite_integral: splitting, range mappings, verified fallback (native)
        definite_sympy.py    the SymPy face of definite
        integral.py          Integral: the unevaluated integral of the core
        regions.py           IntegralByRanges: integrals over semialgebraic regions (CAD) (native)
        regions_sympy.py     the SymPy face of regions
        telescoping.py       Almkvist–Zeilberger creative telescoping (holonomic integrals) (native)
        telescoping_sympy.py the SymPy face of telescoping
        reduction.py         reduction-based creative telescoping by Hermite reduction (native)
        reduction_sympy.py   the SymPy face of reduction
        dfinite.py           Chyzak's algorithm for D-finite integrands (native)
        dfinite_sympy.py     the SymPy face of dfinite
        parametric.py        differentiation under the integral sign (native)
        parametric_sympy.py  the SymPy face of parametric
        laplace.py           the operational rules of the Laplace transform (native)
        laplace_sympy.py     the SymPy face of laplace
        transformations.py   Frullani's theorem, Glasser's master theorem (native)
        transformations_sympy.py the SymPy face of transformations
        antiderivative.py    antiderivatives evaluated by one-sided limits (native)
        antiderivative_sympy.py the SymPy face of antiderivative
        brackets.py          Ramanujan's master theorem, method of brackets
        periodic.py          integrals over whole periods by the constant Laurent coefficient (native)
        periodic_sympy.py    the SymPy face of periodic
        series.py            series expansion of a factor and termwise integration, Fourier series (native)
        series_sympy.py      the SymPy face of series
        recognize.py         PSLQ recognition of integrals (an oracle)
        risch/               Risch algorithm ported from Aaron Meurer's SymPy pull requests (native; risch_sympy.py is the face;
                             algebraic.py: roots inside the tower removed by changes of variable, algebraic functions to trager)
        trager.py            Trager's algorithm for algebraic functions (one square root, roots of index n) (native)
        trager_sympy.py      the SymPy face of trager
        curves.py            Trager's algorithm on a general curve (several or nested radicals) (native)
        curves_sympy.py      the SymPy face of curves
        curves_parametric.py Trager's Hermite reduction and criteria on a general curve with parameters (native)
        curves_torsion.py    the torsion of the Jacobian of a curve by reduction modulo primes (native)
        summability.py       Abel, Cesàro and Gaussian means of divergent oscillatory integrals (native)
        summability_sympy.py the SymPy face of summability
        axisymmetric.py      region integrals with a rotational symmetry reduced to their profile (native)
        axisymmetric_sympy.py the SymPy face of axisymmetric
        radicals.py          real antiderivatives of x**n * Q**(m/2), Q quadratic
        indefinite.py        indefinite integration by the typed methods in turn, every antiderivative checked (native;
                             SymPy's routes last, through indefinite_sympy)
        indefinite_sympy.py  the SymPy face of indefinite
        integral.py          Integral: the unevaluated indefinite integral of the core (native)
        trigonometric.py     products and rational functions of trigonometric and hyperbolic functions
        heurisch.py          the heuristic Risch integrator, typed, verified, with an extended candidate table (native)
        heurisch_sympy.py    the SymPy face of heurisch
        rewriting.py         canonical forms and substitutions tried before SymPy's routes (native)
        rewriting_sympy.py   the SymPy face of rewriting
        algebraic.py         Euler's substitutions, Möbius roots, Chebyshev's binomial differentials (native)
        algebraic_sympy.py   the SymPy face of algebraic
        exponential.py       powers times exponentials of powers by the incomplete gamma function, exponential-rational integrands
    solvers/
        lie.py               jet spaces, prolongation, determining equations, symmetries
        pde.py               pdsolve, pde_symmetries, similarity_reduction, pdsolve_lie
        pde_first_order.py   first order linear and quasilinear PDEs by characteristics
        pde_constant.py      linear PDEs with constant coefficients
        pde_second_order.py  classification, canonical forms, d'Alembert
        pde_separation.py    separation of variables
        pde_common.py        steps shared by the PDE solvers
        ode.py               ode_symmetries, canonical_coordinates, reduce_order, dsolve_lie, solve_ode
        integers.py          Hermite normal form, Contejean-Devie, Cooper's algorithm
        transcendental.py    transcendental equations reduced to polynomial ones
        kovacic.py           Kovacic's algorithm
        linear_ode.py        polynomial/rational/hyperexponential solutions, reduction of order, operator arithmetic (native)
        linear_ode_sympy.py  the SymPy face of linear_ode
        irregular.py         exponential parts at irregular finite singular points (local Newton polygons) (native)
        irregular_sympy.py   the SymPy face of irregular
        factorization.py     factorisation of linear differential operators (Beke), solving through the factors (native)
        factorization_sympy.py the SymPy face of factorization
        special.py           Bessel, Whittaker, hypergeometric solutions (native)
        special_sympy.py     the SymPy face of special
        linear_systems.py    systems Y' = A Y + b: cyclic vectors, rational solutions, variation of constants (native)
        linear_systems_sympy.py the SymPy face of linear_systems
        ode_systems.py       systems written as equations: linear of any order, differential-algebraic, nonlinear (native)
        ode_systems_sympy.py the SymPy face of ode_systems
        first_order.py       Riccati, Abel, Chini, d'Alembert-Lagrange equations (native)
        first_order_sympy.py the SymPy face of first_order
        abel.py              invariants, equivalence classes and the AIR class of Abel equations (native)
        abel_sympy.py        the SymPy face of abel
        exponential_diophantine.py  Pillai's equation a**x - b**y = c (Baker–Wüstholz, continued fractions), integer zeros of exponential polynomials (native)
        simplex.py           exact linear programming over QQ with certificates (duality, Farkas, rays), strict inequalities (native)
        recurr.py            linear recurrences: polynomial, hypergeometric (Petkovšek), d'Alembertian (Abramov–Petkovšek) solutions (native)
        rsolve.py            rsolve: linear and nonlinear recurrences, recurrences in two indices; systems of linear recurrences (native)
        nonlinear_recurrences.py  periodic, multiplicative and Riccati recurrences, maps conjugate to powers or Chebyshev polynomials (native)
        diophantine.py       diophantine: SymPy's solver ported, with complete families for quadratic cones and binary forms by Thue (native)
        diophantine_quadratic.py  quadratic equations in three or more unknowns: families over congruence classes, ellipsoids, shifted cones; local obstructions (native)
        diophantine_systems.py diophantine_system, integer_points, linear_system_cases: all the integer solutions of systems of
                             polynomial equations and inequalities, bounded sets, symbolic right-hand sides (native)
        charpit.py           complete integrals of first order nonlinear PDEs by Charpit's method (native)
        charpit_sympy.py     the SymPy face of charpit
        dae.py               linear differential-algebraic equations, core-nilpotent decomposition (native)
        dae_sympy.py         the SymPy face of dae
        kovacic.py           Kovacic's algorithm (Liouvillian solutions of second order linear ODEs)
        linear_ode.py        polynomial, rational, hyperexponential solutions; reduction of order (native; linear_ode_sympy the face)
    simplify/
        structure.py         the structure theorem: ElementaryTower, canonical_form, is_zero, equal (native)
        structure_sympy.py   the SymPy face of structure
        tests/
    ntheory/
        primetest.py         isprime (Baillie–PSW), jacobi_symbol
        generate.py          nextprime, prevprime, primerange
        factor_.py           factorint (trial division, Pollard–Brent rho), perfect_power
        quadratic_forms.py   binary quadratic forms (reduction, equivalence, class numbers, representations), sums of squares, Hilbert symbols, fast Pell equations (native)
    polys/
        domains/             typed coefficient domains: ZZ, QQ, GF(p), algebraic number fields, polynomial rings (towers for several variables), fraction fields
        densebasic.py        dense polynomials over a typed domain: the representation
        densearith.py        dense arithmetic: multiplication (Karatsuba), division, pseudo-division
        densetools.py        derivatives, evaluation, Taylor shifts, contents, truncation
        euclidtools.py       gcd (Euclid, subresultant PRS), resultants, discriminants
        polytools.py         Poly: SymPy's polynomial class on the typed layer (ZZ, QQ, ZZ[a], QQ[a]), gcd, lcm, resultants, factor lists
        polyerrors.py        the polynomial exceptions
        heuristicgcd.py      the heuristic gcd of multivariate integer polynomials
        rationaltools.py     together: sums over common denominators
        multifactor.py       factorisation of multivariate polynomials over ZZ (Wang)
        multisqf.py          square-free decomposition of multivariate polynomials
        partfrac.py          apart: partial fraction decomposition
        complexrootof.py     ComplexRootOf: complex roots of rational polynomials in SymPy's CRootOf order (native)
        polyroots.py         roots of univariate polynomials in radicals
        subresultants.py     principal subresultant coefficients on the typed layer (CAD projections) (native)
        subresultants_sympy.py  its SymPy face (SymPy's dense representation and rings)
        polyutils.py         conversions between core expressions and the typed polynomials
        sqfreetools.py       square-free decomposition (Yun; over GF(p) with p-th roots)
        galoistools.py       factorisation over GF(p): distinct-degree, Cantor–Zassenhaus, Rabin's test
        factortools.py       factorisation over ZZ and QQ (Zassenhaus with quadratic Hensel lifting, van Hoeij's knapsack recombination) and over number fields (Trager)
        lattice.py           lattice reduction: the all-integer LLL algorithm, Hermite and Smith normal forms, integer linear systems
        fglm.py              change of monomial order for zero-dimensional ideals (FGLM) on the typed rings
        zerodim.py           exact solutions of zero-dimensional systems (shape lemma, algebraic coordinates)
        galoisfactor.py      factorisation over GF(p**n) (domains/galoisfield.py)
        numberfields/        qqbar.py (exact algebraic numbers), recognize.py (LLL recognition), basis.py (integral bases, Round 2), minpoly.py
        rootisolation.py     real root isolation (Descartes with bisection), Sturm counts, refinement
        complexroots.py      complex root isolation in rectangles: exact winding numbers, certified Newton refinement
        polyclasses.py       DensePoly: the typed polynomial class over a domain, with the algorithms as methods
        rings.py             PolyRing, PolyElement: sparse multivariate polynomials with monomial orders, the division algorithm
        ideals.py            Ideal: elimination, saturation, dimension, Hilbert series, radicals
        idealdecomposition.py  radical, equidimensional parts, minimal primes, primary decomposition in any dimension (native)
        idealdecomposition_sympy.py  its SymPy face
        hermite.py           real solutions of zero-dimensional systems counted by Hermite's quadratic form, sign determination (native)
        hermite_sympy.py     its SymPy face
        groebnerwalk.py      Gröbner walk (order conversion for any ideal) on the typed rings (native)
        groebnerwalk_sympy.py  its SymPy face (SymPy's rings and orders)
        f4.py                Faugère's F4 on the typed rings: Gröbner bases by its own sparse row reduction, over any field
        interop.py           conversions between SymPy's polynomial rings and the typed ones (QQ, ZZ, GF(p))
        hilbert.py           Hilbert series of monomial ideals by Bigatti's algorithm (native)
        hilbert_sympy.py     its SymPy face (Poly, SymPy expressions)
        rur.py               the rational univariate representation of zero-dimensional ideals (Rouillier, native)
        rur_sympy.py         its SymPy face
        stronggroebner.py    strong Gröbner bases over the integers (Kandri-Rody–Kapur, Lichtblau)
        modulargroebner.py   proven modular Gröbner bases over the rationals (Arnold) (native)
        modulargroebner_sympy.py  the SymPy face of modulargroebner
        buchberger.py        Buchberger's algorithm on the typed rings (ported from SymPy)
        orderings.py         monomial orders: lex, grlex, grevlex, WeightOrder, BlockOrder, elimination_order (native)
        orderings_sympy.py   WeightOrder, BlockOrder as SymPy monomial orders (its SymPy face)
        virtual_substitution.py  linear and quadratic quantifier elimination by virtual substitution (native)
        virtual_substitution_sympy.py  its SymPy face
        comprehensive.py     comprehensive Gröbner systems, reduction over the complex numbers (native)
        comprehensive_sympy.py  its SymPy face
        roots.py             roots in radicals through functional decomposition
        cad/
            projection.py    projection operators (McCallum, Hong)
            samplepoints.py  exact real algebraic sample points
            lifting.py       lifting phase, cylindrical_algebraic_decomposition
            qe.py            quantifier elimination and decision
        differential/
            ring.py          DifferentialRing: derivatives and rankings
            janet.py         Janet bases of linear systems of partial differential equations
            polynomial.py    differential polynomials, Ritt's reduction
            rosenfeld_groebner.py  the Rosenfeld–Gröbner algorithm
        differential_sympy.py  the SymPy face of differential
        regularchains/
            recursive.py     polynomials in their main variable: lazy pseudo-division, subresultant chains
            operations.py    regularize, regular gcd, intersect, extend; the decompositions
            regularchain.py  RegularChain, triangularize, regular_gcd (native)
        regularchains_sympy/ the SymPy face of regularchains; solutions.py: exact solutions (CRootOf)

```

`benchmarks/` holds the drivers which run the algorithms on external
collections (the Kamke ODEs from Maxima's test suite, classical PDE
symmetry algebras, random polynomial equations against an oracle); they
are not part of the test suite and download their data on first use.

## Releasing

Releases are published to PyPI by the `Release` GitHub Actions workflow
when a tag `vX.Y.Z` is pushed. To release:

1. Update `__version__` in `sympy_extras/__init__.py` and add a section to
   `CHANGELOG.md`.
2. Commit, then tag and push:
   ```
   git tag v0.0.1
   git push origin master v0.0.1
   ```
3. The workflow checks that the tag matches the version, runs the tests,
   builds the sdist and wheel, publishes them to PyPI with trusted
   publishing and creates a GitHub release.

The workflow needs a one-time setup: a `pypi` environment in the repository
settings, and the workflow registered as a trusted publisher for the
`sympy-extras` project on PyPI (see the comment at the top of
`.github/workflows/release.yml`). A release can also be built and uploaded
by hand with `python -m build` and `python -m twine upload dist/*`.

## License

BSD 3-Clause, see [LICENSE](LICENSE).
