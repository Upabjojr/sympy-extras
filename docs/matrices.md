# Linear algebra on matrices of expressions

`sympy_extras.matrices` has two layers:

* `DomainMatrix` (`sympy_extras.matrices.domainmatrix`): a dense matrix
  over a typed `Domain[T]` (`ZZ`, `QQ`, `GF(p)`, a polynomial ring), with
  fraction-free algorithms;
* `sympy_extras.matrices.eigen`: eigenvalues, eigenvectors,
  diagonalisation and the Jordan form; `sympy_extras.matrices.functions`:
  the matrix exponential, symbolic powers, functions of matrices;
  `sympy_extras.matrices.svd`: the singular value decomposition;
* `sympy_extras.matrices.linalg`: the same operations on an `ExprMatrix`
  of expressions of the core, also available as methods (`M.det()`,
  `M.inv()`, `M.rank()`, `M.rref()`, `M.nullspace()`, `M.adjugate()`,
  `M.charpoly(x)`, `M.solve(B)`).

## Why fraction-free

Gaussian elimination on expressions adds and multiplies rational
functions at every step; the entries grow, and keeping them in lowest
terms costs a polynomial gcd per operation. Here the matrix is first
scaled to one over the ring $\mathbb{Z}[k_1, \dots, k_m]$ of polynomials
in its *kernels* (the symbols, and every other subexpression which is not
a sum, a product or an integer power), and the elimination stays in that
ring:

* **Bareiss' update** $a_{ij} \leftarrow (p_k a_{ij} - a_{ik} a_{kj}) /
  p_{k-1}$ divides exactly by the previous pivot (every entry produced is
  a minor of the matrix, by Sylvester's identity); the last pivot is the
  determinant;
* applied above the pivot as well, it gives a matrix $R$ and one
  denominator $d$ with $R/d$ the reduced row echelon form: the rank, the
  null space, the inverse and the solutions of systems are read off it;
* **Berkowitz' algorithm** computes the characteristic polynomial without
  any division; the adjugate of a singular matrix follows by the
  Cayley–Hamilton theorem.

Results are quotients of expanded polynomials in lowest terms.

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.matrices import ExprMatrix
>>> a, b, c, d, x = (Symbol(s) for s in 'abcdx')
>>> M = ExprMatrix.from_rows([[a, b], [c, d]])
>>> M.det(), M.inv()
(a*d - b*c, ExprMatrix([[d/(a*d - b*c), -b/(a*d - b*c)], [-c/(a*d - b*c), a/(a*d - b*c)]]))
>>> M.charpoly(x)
a*d - b*c + x**2 + x*(-a - d)
>>> S = ExprMatrix.from_rows([[1, a, 2], [a, 1, 3]])
>>> S.rref()
(ExprMatrix([[1, 0, (3*a - 2)/(a**2 - 1)], [0, 1, (2*a - 3)/(a**2 - 1)]]), (0, 1))
>>> S.nullspace()
[ExprMatrix([[(2 - 3*a)/(a**2 - 1)], [(3 - 2*a)/(a**2 - 1)], [1]])]

```

Linear systems of any shape, with the general solution:

```python
>>> from sympy_extras.matrices.linalg import linear_solve
>>> linear_solve(ExprMatrix.from_rows([[1, 1, 1], [1, 2, a]]), ExprMatrix.column([1, 2]))
LinearSolution(ExprMatrix([[0], [1], [0]]), [ExprMatrix([[a - 2], [1 - a], [1]])])
>>> linear_solve(ExprMatrix.from_rows([[1, 1], [1, 1]]), ExprMatrix.column([1, 2])) is None
True

```

The Moore–Penrose pseudoinverse comes from a full rank
factorisation `M = B*C` (the pivot columns and the nonzero rows of the
echelon form): `M.pinv()` is `C.T*(C*C.T)**-1*(B.T*B)**-1*B.T`, and
`M.pinv()*b` is the least squares solution of least norm. With `I` in
the entries the transposes are conjugate transposes (the symbols stand
for real numbers). With symbols the factorisation is that of the
generic rank; where the rank drops the pseudoinverse jumps, and each
isolated value of the symbols at which the generic form is undefined
gets a `Piecewise` case with the pseudoinverse there.

```python
>>> ExprMatrix.from_rows([[1, 0], [0, 1], [1, 1]]).pinv()
ExprMatrix([[2/3, -1/3, 1/3], [-1/3, 2/3, 1/3]])
>>> ExprMatrix.from_rows([[1, a], [1, a]]).pinv()
ExprMatrix([[1/(2*a**2 + 2), 1/(2*a**2 + 2)], [a/(2*a**2 + 2), a/(2*a**2 + 2)]])
>>> ExprMatrix.from_rows([[1, 0], [0, a]]).pinv()
ExprMatrix([[1, 0], [0, Piecewise((0, Eq(a, 0)), (1/a, True))]])

```

## What the answers mean

The determinant, the adjugate and the characteristic polynomial are
polynomial identities in the entries: they hold whatever relations there
are between the kernels.

```python
>>> from sympy_extras.functions import sin, cos
>>> t = Symbol('t')
>>> R = ExprMatrix.from_rows([[cos(t), -sin(t)], [sin(t), cos(t)]])
>>> R.det()
sin(t)**2 + cos(t)**2

```

The rank, the echelon form, the null space, the inverse and the solutions
of systems depend on which quantities vanish.

* With symbols only, the answer is the *generic* one: it holds wherever
  no pivot vanishes (`a**2 - 1` above). The cases of the parameters are
  given by `parametric_cases` (see *The cases of the parameters* below);
  `solve(..., cases=True)` and `resolve` (see `docs/reduce.md`) give
  those of systems of equations.
* With the imaginary unit `I` and square roots of rational numbers (and
  symbols) the arithmetic is that of the field $K(i, \sqrt{p_1}, \dots)$
  over the rational functions $K$, for the primes involved
  (`sympy_extras.polys.domains.multiquadratic.MultiquadraticField`):
  exact as well.

```python
>>> from sympy_extras.core import I
>>> from sympy_extras.functions import sqrt
>>> P = ExprMatrix.from_rows([[1, I], [I, -1]])
>>> P.rank(), P.nullspace()
(1, [ExprMatrix([[-I], [1]])])
>>> ExprMatrix.from_rows([[1 + I, a], [2, 1 - I]]).inv()
ExprMatrix([[-1/(2*a - 2) + I/(2*a - 2), a/(2*a - 2)], [1/(a - 1), -1/(2*a - 2) - I/(2*a - 2)]])
>>> Q = ExprMatrix.from_rows([[sqrt(2), sqrt(3)], [sqrt(6), 3]])
>>> Q.det(), Q.rank(), Q.nullspace()
(0, 1, [ExprMatrix([[-sqrt(6)/2], [1]])])
>>> W = ExprMatrix.from_rows([[1, 1], [1, -1]])/sqrt(2)
>>> W.inv() == W, W.eigenvals()
(True, {-1: 1, 1: 1})

```

* With other kernels (`sin(t)`, `2**(1/3)`) a nonzero polynomial may
  be a zero quantity. Every pivot is then submitted to the zero test of
  `sympy_extras.simplify.structure`, so that no wrong rank is returned.
  When a pivot is proved zero by a relation between the kernels, the
  pivots are found again over the field of an elementary tower of that
  module (where the relations hold) and the results are written with
  adjugates and determinants, which are polynomial identities
  (sympy/sympy#32190 MS8, MS12; "Relations between the kernels of a
  matrix" in [conventions.md](conventions.md)); the entries keep the
  kernels of the input, unsimplified, except those proved rational.
  `NotImplementedError` is raised when a pivot is neither proved zero nor
  proved nonzero:

```python
>>> R.inv()
ExprMatrix([[cos(t)/(sin(t)**2 + cos(t)**2), sin(t)/(sin(t)**2 + cos(t)**2)], [-sin(t)/(sin(t)**2 + cos(t)**2), cos(t)/(sin(t)**2 + cos(t)**2)]])
>>> H = ExprMatrix.from_rows([[sin(t)**2 + cos(t)**2, 1], [1, 1]])
>>> H.rank(), H.nullspace()
(1, [ExprMatrix([[-1], [1]])])

```

## Over a typed domain

```python
>>> from sympy_extras.polys.domains import ZZ, GF
>>> from sympy_extras.matrices import DomainMatrix
>>> A = DomainMatrix([[2, 1, 1], [1, 3, 2], [1, 0, 0]], ZZ)
>>> A.det(), A.rank(), A.charpoly()
(-1, 3, [1, -5, 4, 1])
>>> A.inv_den()
(DomainMatrix([[0, 0, 1], [-2, 1, 3], [3, -1, -5]], ZZ), 1)
>>> DomainMatrix([[1, 2, 3], [4, 5, 6], [7, 8, 9]], ZZ).rref_den()
(DomainMatrix([[3, 0, -3], [0, 3, 6], [0, 0, 0]], ZZ), 3, [0, 1])
>>> DomainMatrix([[1, 2], [3, 4]], GF(7)).inv()
DomainMatrix([[5, 1], [5, 3]], GF(7))

```

`rref_den`, `inv_den`, `solve_den` and `nullspace` return numerators with
a single denominator and need only exact division, so they work over a
ring; `rref` and `inv` are for fields.

## Timings

Seconds, on one machine, against `sympy.Matrix` (SymPy 1.14); the entries
of the symbolic matrices are `p*x + q*y + r` with random small integers.

| operation | here | SymPy |
|---|---|---|
| determinant, 6 x 6, entries linear in `x, y` | 0.03 | 3.9 |
| determinant, 8 x 8, entries linear in `x, y` | 0.12 | 27 |
| determinant, 10 x 10, entries linear in `x, y` | 0.6 | 129 |
| determinant, 5 x 5 of distinct symbols | 0.02 | 0.09 |
| determinant, 60 x 60 of two-digit integers | 0.04 | 3.7 |
| inverse, 6 x 6, entries linear in `x, y` (in lowest terms here, not in SymPy) | 0.2 | 0.3 |
| inverse, 60 x 60 of two-digit integers | 0.4 | 0.5 |

## Eigenvalues and eigenvectors

`sympy_extras.matrices.eigen` factors the characteristic polynomial over
the field $K$ of rational functions in the symbols of the matrix, and
computes the eigenvectors *once for all the roots of each irreducible
factor* $f$: the null space of $M - \lambda I$ is found by elimination
over the field $K[\lambda]/(f)$
(`sympy_extras.polys.domains.quotientfield.QuotientField`), in which
$\lambda$ is a root of $f$ by construction. No expression in radicals is
ever tested for zero, and the structure does not depend on solving $f$.

```python
>>> from sympy_extras.matrices.eigen import eigenspaces, is_diagonalizable
>>> F = ExprMatrix.from_rows([[1, 1], [1, 0]])
>>> eigenspaces(F, x)
[Eigenspace(x**2 - x - 1, 1, [ExprMatrix([[x], [1]])])]
>>> F.eigenvals()
{1/2 - sqrt(5)/2: 1, 1/2 + sqrt(5)/2: 1}
>>> F.eigenvects()
[(1/2 - sqrt(5)/2, 1, [ExprMatrix([[1/2 - sqrt(5)/2], [1]])]), (1/2 + sqrt(5)/2, 1, [ExprMatrix([[1/2 + sqrt(5)/2], [1]])])]
>>> ExprMatrix.from_rows([[a, b], [b, a]]).diagonalize()
(ExprMatrix([[-1, 1], [1, 1]]), ExprMatrix([[a - b, 0], [0, a + b]]))
>>> J = ExprMatrix.from_rows([[a, 1], [0, a]])
>>> eigenspaces(J, x), J.is_diagonalizable()
([Eigenspace(-a + x, 2, [ExprMatrix([[1], [0]])])], False)

```

An `Eigenspace` has the irreducible `factor`, its `multiplicity` in the
characteristic polynomial, and a `basis` of the eigenspace in terms of
the eigenvalue; `values()` gives the roots in radicals when they are
found (a factor with `I` in its coefficients up to the degree 4, by the
formulas of Cardano and of Ferrari with complex coefficients),
`vectors(value)` the basis for one of them. When a factor is not
solved, the structure is still complete (and `is_diagonalizable` is
decided), while `eigenvals`, `eigenvects` and `diagonalize` raise
`NotImplementedError`:

```python
>>> C = ExprMatrix.from_rows([[0, 0, 0, 0, 1], [1, 0, 0, 0, 1], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]])
>>> [space] = eigenspaces(C, x)
>>> space.factor, space.values() is None, space.basis
(x**5 - x - 1, True, (ExprMatrix([[x**4 - 1], [x**3], [x**2], [x], [1]]),))
>>> C.is_diagonalizable()
True

```

The entries are rational functions of symbols, possibly with `I` and
roots of rationals (`sqrt(2)`, `2**(1/3)`); the characteristic polynomial
is factored over the number field they generate with the symbols
(Trager's algorithm), so that every factor is irreducible over the field
of the eliminations:

```python
>>> Y = ExprMatrix.from_rows([[0, -I], [I, 0]])
>>> Y.eigenvects()
[(-1, 1, [ExprMatrix([[I], [1]])]), (1, 1, [ExprMatrix([[-I], [1]])])]
>>> ExprMatrix.from_rows([[2, 1 - I], [1 + I, 3]]).eigenvals()
{1: 1, 4: 1}
>>> from sympy_extras.core import Rational
>>> ExprMatrix.from_rows([[0, 2**Rational(1, 3)], [1, 0]]).eigenvals()
{-2**(1/6): 1, 2**(1/6): 1}

```

Other kernels are written first as symbols of a field of rational
functions isomorphic to the field of the entries, and the answers are
written back:

* `pi` and `E` are new symbols (transcendental numbers; the two together
  are algebraically independent under Schanuel's conjecture,
  `settings.assume_schanuel`, on by default), and so are undefined
  functions;
* a radical `b**(p/q)` of a polynomial `b` linear in a symbol `a` which
  is found nowhere else is `t**p` with `a` solved from `b = t**q`;
* the sines, cosines and tangents of the integer multiples of an
  argument `h` are rational functions of `u = tan(h/2)`, written back
  with `cos(h)` and `sin(h)` (`cos(2*t)` comes back as
  `2*cos(t)**2 - 1`); the exponentials and hyperbolic functions of the
  multiples of `h` are rational functions of `exp(h)`; one logarithm is a
  new symbol. Functions of different arguments are algebraically
  independent (Ax's theorem) unless their arguments differ by a constant
  from rational multiples of each other, which is refused (`sin(t)` with
  `sin(t + 1)`).

```python
>>> from sympy_extras.core import pi
>>> from sympy_extras.functions import cos, sin, cosh, sinh
>>> t = Symbol('t')
>>> ExprMatrix.from_rows([[cos(t), -sin(t)], [sin(t), cos(t)]]).eigenvects()
[(-I*sin(t) + cos(t), 1, [ExprMatrix([[-I], [1]])]), (I*sin(t) + cos(t), 1, [ExprMatrix([[I], [1]])])]
>>> ExprMatrix.from_rows([[cosh(t), sinh(t)], [sinh(t), cosh(t)]]).eigenvals()
{exp(-t): 1, exp(t): 1}
>>> ExprMatrix.from_rows([[sqrt(a), a], [1, sqrt(a)]]).eigenvals()
{0: 1, 2*sqrt(a): 1}
>>> ExprMatrix.from_rows([[pi, 1], [0, pi]]).is_diagonalizable()
False

```

### Pencils

`sympy_extras.matrices.pencils` solves the generalised problem $A v =
\lambda B v$ in the same way: $\det(A - \lambda B)$ is factored and the
null space of $A - \lambda B$ is computed over $K[\lambda]/(f)$ for each
factor, without inverting $B$. A singular $B$ gives the eigenvalue
`oo`, with the multiplicity by which the degree of the determinant
drops.

```python
>>> from sympy_extras.matrices.pencils import generalized_eigenvalues, generalized_eigenspaces
>>> generalized_eigenvalues(ExprMatrix.from_rows([[0, 1], [1, 0]]), ExprMatrix.from_rows([[1, 0], [0, 2]]))
{-sqrt(2)/2: 1, sqrt(2)/2: 1}
>>> generalized_eigenvalues(ExprMatrix.from_rows([[1, 2], [3, 4]]), ExprMatrix.from_rows([[1, 0], [0, 0]]))
{-1/2: 1, oo: 1}
>>> generalized_eigenspaces(ExprMatrix.from_rows([[0, 1], [1, 0]]), ExprMatrix.from_rows([[1, 0], [0, 2]]), x)
[Eigenspace(2*x**2 - 1, 1, [ExprMatrix([[2*x], [1]])])]

```

### The Jordan form

`jordan_chains(M, x)` computes the chains of generalised eigenvectors in
the same way: for each irreducible factor, the kernels of the powers of
$M - \lambda I$ over $K[\lambda]/(f)$ give the sizes of the blocks, and
the chains are built from the longest down, each level completing the
kernel of the previous power. `jordan_form(M)` (or `M.jordan_form()`)
substitutes the roots and returns `(P, J)` with `M P = P J`.

```python
>>> from sympy_extras.matrices.eigen import jordan_chains
>>> G = ExprMatrix.from_rows([[3, 1, 0], [-1, 1, 0], [0, 0, 2]])
>>> jordan_chains(G, x)
[JordanChains(x - 2, 3, blocks [2, 1])]
>>> G.jordan_form()
(ExprMatrix([[1, 1, 0], [-1, 0, 0], [0, 0, 1]]), ExprMatrix([[2, 1, 0], [0, 2, 0], [0, 0, 2]]))
>>> ExprMatrix.from_rows([[a, 1], [0, a]]).jordan_form()
(ExprMatrix([[1, 0], [0, 1]]), ExprMatrix([[a, 1], [0, a]]))

```

## Functions of matrices

`sympy_extras.matrices.functions` computes $f(M) = \sum_\lambda \sum_j
f^{(j)}(\lambda) C_{\lambda, j}$ from the *component matrices*
$C_{\lambda, j} = (M - \lambda)^j E_\lambda / j!$, with $E_\lambda$ the
projector on the generalised eigenspace, a polynomial in $M$. The
components are computed once for all the roots of an irreducible factor
of the characteristic polynomial, over the field it defines: no matrix of
eigenvectors is inverted. `matrix_exp(M, t)` (or `M.exp(t)`) is the
fundamental matrix of $y' = M y$, with cosines and sines for complex
pairs of eigenvalues; `matrix_power(M, n)` (or `M.power(n)`) is a closed
form of the powers for a symbolic `n` and the product itself for an
integer (the power of the inverse for a negative one, `ValueError` for a
singular matrix); `matrix_function(M, f, x)` takes any expression `f`
in `x`, and raises `ValueError` when `f` or a derivative it needs is not
defined at an eigenvalue (`1/x` for a singular matrix).

```python
>>> from sympy_extras.functions import sqrt
>>> from sympy_extras.matrices.functions import matrix_function, matrix_components
>>> t, n = Symbol('t'), Symbol('n')
>>> ExprMatrix.from_rows([[0, 1], [-1, 0]]).exp(t)
ExprMatrix([[cos(t), sin(t)], [-sin(t), cos(t)]])
>>> ExprMatrix.from_rows([[a, 1], [0, a]]).exp(t)
ExprMatrix([[exp(a*t), t*exp(a*t)], [0, exp(a*t)]])
>>> ExprMatrix.from_rows([[1, -2], [2, 1]]).exp(t)
ExprMatrix([[exp(t)*cos(2*t), -exp(t)*sin(2*t)], [exp(t)*sin(2*t), exp(t)*cos(2*t)]])
>>> ExprMatrix.from_rows([[2, 1], [0, 2]]).power(n)
ExprMatrix([[2**n, 2**n*n/2], [0, 2**n]])
>>> matrix_function(ExprMatrix.from_rows([[5, 4], [4, 5]]), sqrt(x), x)
ExprMatrix([[2, 1], [1, 2]])
>>> matrix_components(ExprMatrix.from_rows([[1, 1], [1, 0]]), x)
[MatrixComponents(x**2 - x - 1, [ExprMatrix([[x/5 + 2/5, 2*x/5 - 1/5], [2*x/5 - 1/5, 3/5 - x/5]])])]

```

The eigenvalues must be found in radicals (`NotImplementedError`
otherwise; `matrix_components` always works).

With symbols the components are the generic ones, and they divide by the
differences of the eigenvalues; where two eigenvalues meet the entries
which the generic form leaves undefined get a `Piecewise` case, the
function computed again at that value of the symbols (the cases of the
other symbols follow in turn):

```python
>>> ExprMatrix.from_rows([[a, 1], [0, 0]]).exp(t)
ExprMatrix([[exp(a*t), Piecewise((t, Eq(a, 0)), (exp(a*t)/a - 1/a, True))], [0, 1]])

```

## Singular values

`sympy_extras.matrices.svd` computes the singular value decomposition of
a matrix of rational numbers exactly. The orthonormal eigenvectors of
$A^T A$ come from the eigenspaces above; inside an eigenspace of
dimension greater than one they are made orthogonal by a Gram–Schmidt
process without square roots, in the field $\mathbb{Q}[\lambda]/(f)$,
and the square roots are taken once at the end. The three real roots of
an irreducible cubic are written in trigonometric form, their radical
form going through complex numbers. `svd` returns the compact
decomposition `(U, S, V)` with `A = U * S * V.transpose()`, the nonzero
singular values in decreasing order.

```python
>>> B = ExprMatrix.from_rows([[3, 0], [4, 5]])
>>> B.singular_values()
[3*sqrt(5), sqrt(5)]
>>> U, S, V = B.svd()
>>> U, V
(ExprMatrix([[sqrt(10)/10, -3*sqrt(10)/10], [3*sqrt(10)/10, sqrt(10)/10]]), ExprMatrix([[sqrt(2)/2, -sqrt(2)/2], [sqrt(2)/2, sqrt(2)/2]]))
>>> (U*S*V.transpose()).applyfunc(lambda e: e.expand()) == B
True
>>> ExprMatrix.from_rows([[1, 1], [1, 1]]).svd()
(ExprMatrix([[sqrt(2)/2], [sqrt(2)/2]]), ExprMatrix([[2]]), ExprMatrix([[sqrt(2)/2], [sqrt(2)/2]]))

```

`singular_values` also accepts symbols (taken to be real) and `I` (the
eigenvalues of the conjugate transpose times the matrix). `svd` takes
rational numbers and `I` (`M = U*S*V^*` with the conjugate transpose,
`linalg.conjugate_transpose`: the eigenvectors of the Hermitian Gram
matrix are made orthogonal for the Hermitian product). Singular values
which are not expressed in radicals are written with the isolated roots
of their polynomial (`ComplexRootOf`), as `eigenvalues` does.

With symbols (taken to be real) there is no compact decomposition of
one shape: the rank changes with their values, and so do the singular
vectors where two singular values meet. `svd` decomposes the matrices of
generic rank 1 and those with two rows or two columns, in the shape of
the generic rank. At the isolated values of the symbols where the rank
is lower, the singular value is 0 and the entries of `U` and `V` have
`Piecewise` cases which keep their columns orthonormal (the
decomposition is not compact there); the singular values are in
decreasing order when the order is decided for all the values of the
symbols. The other matrices whose entries are polynomials in the symbols
(any generic rank) are decomposed with the projectors on the eigenspaces
of `M.T*M`, which are polynomials in the squared singular value: these
are the roots of the factors of the characteristic polynomial, in
radicals up to the degree 2, in trigonometric form for a cubic, indexed
real roots (`IndexedRoot`) beyond. Where the formulas fail (a singular
value vanishes, two of them meet, a column of the projector vanishes)
the matrix is decomposed again with the symbol replaced by its value,
as a case of the entries of `U`, `S` and `V`. In a matrix with one
symbol the irrational values where they fail are cases too, one for each
real root of the polynomial which vanishes (`Eq(a, sqrt(2))`, `Eq(a,
IndexedRoot(...))` from the degree 3): the matrix of numbers there is
decomposed exactly over the number field of the root
(`sympy_extras.matrices.svd_numberfield`: the characteristic polynomial
is factored over the field, and the singular values are ordered by
isolating intervals). Where the formulas fail on a curve
which is not the graph of a polynomial (`a**2 + b**2 = 1`), or at an
irrational value of a symbol in a matrix with another symbol, the matrix
is decomposed over the field of the fractions of the polynomials modulo
the irreducible polynomial which vanishes there
(`sympy_extras.matrices.svd_locus`), as a case whose condition is the
equation of the curve, and again at the points of the curve where that
decomposition fails. The entries may have `I` (the Gram matrix is
Hermitian and `M = U*S*V^*`), and expressions which are real at all the
real values of the symbols (`exp(x)`, `sin(x)`, `sqrt(2)`, `pi`), each
of which is treated as a new real symbol with the sign known of it: a
decomposition which holds at all the real values of its symbols holds at
those which the expressions take (their relations, such as `sin(x)**2 +
cos(x)**2 = 1`, are not used, so that there may be cases which do not
happen). `exp(u + I*v)` is written `exp(u)*(cos(v) + I*sin(v))`, and a
matrix with denominators is decomposed as `N = d*M` with `d` the least
common multiple of the denominators: `M = (sign(d)*U)*(S/|d|)*V^*`
wherever `M` is defined. `NotImplementedError` is raised when an
expression is not known to be real (`sqrt(x)`, `log(x)`), when the curve
has too high a degree (above 4 in each symbol, or 8 in all), or when the
common zeros of the polynomials are not points with coordinates in the
field of one real algebraic number or curves given by one equation:

```python
>>> p = Symbol('p', positive=True)
>>> ExprMatrix.from_rows([[p, 2*p], [2*p, 4*p]]).svd()
(ExprMatrix([[sqrt(5)/5], [2*sqrt(5)/5]]), ExprMatrix([[5*p]]), ExprMatrix([[sqrt(5)/5], [2*sqrt(5)/5]]))
>>> ExprMatrix.from_rows([[p, 0], [0, 2]]).svd()[1]
ExprMatrix([[p, 0], [0, 2]])
>>> a, b = Symbol('a'), Symbol('b')
>>> U, S, V = ExprMatrix.from_rows([[a, 0], [0, 2]]).svd()
>>> U[0, 0], S
(Piecewise((1, Eq(a, 0)), (a/sqrt(a**2), True)), ExprMatrix([[sqrt(a**2), 0], [0, 2]]))
>>> ExprMatrix.from_rows([[a, b], [2*a, 2*b]]).svd()[2]
ExprMatrix([[Piecewise((1, Eq(a, 0) & Eq(b, 0)), (a/sqrt(a**2 + b**2), True))], [Piecewise((0, Eq(a, 0) & Eq(b, 0)), (b/sqrt(a**2 + b**2), True))]])
>>> U, S, V = ExprMatrix.from_rows([[1, a, 0], [0, 1, 0], [0, 0, a]]).svd()
>>> S[0, 0], S[2, 2], U[2, 2]
(Piecewise((1, Eq(a, 0)), (sqrt(a**2/2 + sqrt(a**2*(a**2 + 4))/2 + 1), True)), Piecewise((0, Eq(a, 0)), (sqrt(a**2), True)), Piecewise((1, Eq(a, 0)), (a/sqrt(a**2), True)))
>>> U, S, V = ExprMatrix.from_rows([[a, 1, 0], [1, a, 1], [0, 1, a]]).svd()
>>> S[0, 0]
Piecewise((sqrt(2), Eq(a, 0)), (3*sqrt(2)/2, Eq(a, -sqrt(2)/2) | Eq(a, sqrt(2)/2)), (2*sqrt(2), Eq(a, sqrt(2)) | Eq(a, -sqrt(2))), (sqrt(a**2), True))
>>> from sympy_extras.core import Integer, sqrt
>>> [S[i, i].subs(a, sqrt(Integer(2))) for i in range(3)]
[2*sqrt(2), sqrt(2), 0]
>>> ExprMatrix.from_rows([[sqrt(Integer(2)), 2], [1, sqrt(Integer(2))]]).svd()
(ExprMatrix([[sqrt(6)/3], [sqrt(3)/3]]), ExprMatrix([[3]]), ExprMatrix([[sqrt(3)/3], [sqrt(6)/3]]))
>>> U, S, V = ExprMatrix.from_rows([[a, b - 1], [b + 1, -a]]).svd()
>>> S[1, 1].args[1]
(0, Eq(a**2 + b**2, 1))

```

A matrix of algebraic numbers is decomposed over one real number field
(`svd_numberfield.number_field_matrix`): several radicals, nested ones,
real roots of polynomials (`CRootOf`, `IndexedRoot`), `I`, and the
numbers whose real and imaginary parts are real radicals (`(-2)**(1/3)`,
`sqrt(1 + I)`). The field is that of a primitive element of the real
numbers and of these parts, of a degree at most 16; a root of a
polynomial which is not real is refused, and so is a decomposition not
found within the time limit of the settings. A matrix of numbers some of
which are not algebraic (`pi`, `E`, `log(2)`) is decomposed with them as
real symbols, and the cases and the order of the singular values are
decided at the numbers by certified signs
([conventions](conventions.md#singular-value-decompositions-of-algebraic-and-transcendental-numbers-noon-round-task-ms)):

```python
>>> from sympy_extras.core import I, pi
>>> ExprMatrix.from_rows([[sqrt(Integer(2)), sqrt(Integer(3))*I]]).svd()
(ExprMatrix([[1]]), ExprMatrix([[sqrt(5)]]), ExprMatrix([[sqrt(10)/5], [-sqrt(15)*I/5]]))
>>> ExprMatrix.from_rows([[3, 0], [0, pi]]).svd()[1]
ExprMatrix([[pi, 0], [0, 3]])

```

With one symbol, `svd(M, ordered=True)` (in `sympy_extras.matrices.svd`)
puts the singular values in decreasing order at every real value, as
cases of the intervals between the real zeros of the discriminant where
two of them may cross
([conventions](conventions.md#order-of-the-singular-values-with-a-symbol)):

```python
>>> from sympy_extras.matrices.svd import svd
>>> svd(ExprMatrix.from_rows([[a, 0], [0, 2]]), ordered=True)[1][1, 1]
Piecewise((sqrt(a**2), Eq(a, 0)), (2, a <= -2), (sqrt(a**2), a <= 2), (2, True))

```

An $m \times n$ matrix has $\min(m, n)$ singular values (zeros included):
those of a matrix and of its transpose are the same list.

## Floating point entries

There is one rule for matrices with `Float` entries, and no tolerance: **a
float is the rational number it stores** (a dyadic fraction), every
algorithm of `linalg`, `eigen`, `svd`, `decompositions` and `functions`
runs exactly on these numbers, and the numbers of the result are written
back as floats of the largest precision found in the entries. Nothing is
decided by the size of a number or by a rounding error during the
elimination: the rank, the pivots, the existence of solutions of a
system, the multiplicities of the eigenvalues, the dimensions of the
eigenspaces and the Jordan structure are those of the matrix *as stored*.
A zero which is exact in the result stays the integer `0`. (Size only
chooses among nonzero pivots, in `lu`: its factors are rounded to floats,
and those of a tiny pivot would not multiply back to the matrix.)

```python
>>> from sympy_extras.core import Float
>>> F = ExprMatrix.from_rows([[Float(1.0*(i + 1)*(j + 1)) for j in range(3)] for i in range(3)])
>>> F.rank(), F.det(), F.singular_values(), F.eigenvals()
(1, 0, [14.0000000000000, 0, 0], {0: 2, 14.0000000000000: 1})
>>> J = ExprMatrix.from_rows([[Float(1.0), Float(1.0)], [0, Float(1.0)]])
>>> J.eigenvects(), J.is_diagonalizable()
([(1.00000000000000, 2, [ExprMatrix([[1.00000000000000], [0]])])], False)
>>> A = ExprMatrix.from_rows([[0, Float(15.0), Float(10.0)], [1, 1, 1], [0, Float(10.0), Float(5.0)], [Float(-5.0), 0, 0]])
>>> A.solve(ExprMatrix.column([Float(700.0), Float(100.0), Float(200.0), 0]))
ExprMatrix([[0], [-60.0000000000000], [160.000000000000]])

```

(SymPy gives the singular values `[9.77e-16*I, 14.0, 0]` for the first
matrix, two "independent" eigenvectors and `is_diagonalizable() == True`
for the Jordan block, and `EmptySet` from `linsolve` for the system:
sympy/sympy#30900 M3-3 and M3-5, sympy/sympy#6420.)

What this means for numbers which were rounded when they were typed:
`[[0.1, 0.2], [0.3, 0.6]]` has rank 1, because the float of 0.2 is twice
that of 0.1 and likewise 0.6 and 0.3, while `[[0.1, 0.7], [0.3, 2.1]]`
has rank 2, because the floats nearest to these decimals are not
proportional. Its determinant is `4.16333634234434e-17`, the exact value
for the four floats correctly rounded, and its inverse has entries of
the order of `1e16`: the answer is honest about the matrix which was
given, and it is for the caller to decide that such a matrix "is"
singular (enter rational numbers, or round the entries, to say so).

The eigenvalues of a matrix of floats do not need radicals: they are the
roots of the irreducible factors of the exact characteristic polynomial,
isolated exactly (`polys.complexrootof`) at any degree, in increasing
order of the real parts. `eigenspaces` and `jordan_chains` return the
exact structure. A characteristic factor with `I` in its coefficients
(a complex matrix of floats) has its roots among the isolated roots of
its norm, at any degree.

A closed form in a parameter of a function of a matrix of floats
(`M.power(n)`, `M.exp(t)`, `matrix_function` of an expression with a
symbol besides its variable) is a sum over the eigenvalues whose terms
cancel where two eigenvalues are close: its floats carry guard digits, as
many as the cancellation can cost (`functions.float_guard_digits`, none
for a well conditioned matrix), so that it has the precision of the
entries again at every value of the parameter (sympy/sympy#32190 MX1).

```python
>>> from sympy_extras.core import Symbol
>>> n = Symbol('n')
>>> C = ExprMatrix.from_rows([[Float(2.0), Float(1.0)], [0, Float(2.0000001)]])
>>> C.power(n).subs(n, 5)[0, 1], C.power(5)[0, 1]
(80.000008000000386587658, 80.0000080000004)

```

The modules `steps`, `normalforms`, `pencils`, `riccati`, `statespace`,
`markov` and `equations` follow the same rule: the pivots of the steps
of an elimination, the invariant factors and similarity, the
multiplicities of the eigenvalues of a pencil, controllability and the
order of a minimal realisation, the solvability of a matrix equation and
the set of solutions of a Riccati equation are those of the matrices as
stored.

```python
>>> from sympy_extras.matrices.statespace import is_controllable
>>> from sympy_extras.matrices.markov import MarkovChain
>>> S = ExprMatrix.from_rows([[Float(0.1), Float(0.2)], [Float(0.3), Float(0.6)]])
>>> is_controllable(S, ExprMatrix.column([Float(0.1), Float(0.3)]))
False
>>> MarkovChain(ExprMatrix.from_rows([[Float(0.1), Float(0.9)], [Float(0.3), Float(0.7)]])).stationary_distribution()
ExprMatrix([[0.250000000000000, 0.750000000000000]])

```

(The controllability matrix of the first pair has the rank 2 when its
products are rounded.) One convention is added for `MarkovChain`: the
floats nearest to probabilities have a sum which is 1 only up to
rounding, so a row whose sum is 1 at the precision of the floats is
divided by its exact sum; a row whose rounded sum is not 1 is a
`ValueError`, as for exact entries.

## Decompositions

`sympy_extras.matrices.decompositions` factors matrices exactly, in the
field of the entries (rational functions of symbols, with `I` and square
roots of rationals): every zero test of the eliminations is exact. With
`I` in the entries the symbols are real and the transposes are conjugate
transposes.

```python
>>> from sympy_extras.matrices.decompositions import (lu, ldl, cholesky, qr, congruence_diagonalize, inertia,
...     leading_principal_minors)
>>> F = lu(ExprMatrix.from_rows([[0, 1, 2], [1, x, 0], [2, 2*x, 1]]))
>>> F.L, F.U, F.permutation
(ExprMatrix([[1, 0, 0], [0, 1, 0], [2, 0, 1]]), ExprMatrix([[1, x, 0], [0, 1, 2], [0, 0, 1]]), (1, 0, 2))
>>> S = ExprMatrix.from_rows([[4, 2, 2], [2, 5, 3], [2, 3, 6]])
>>> ldl(S)
(ExprMatrix([[1, 0, 0], [1/2, 1, 0], [1/2, 1/2, 1]]), ExprMatrix([[4, 0, 0], [0, 4, 0], [0, 0, 4]]))
>>> S.cholesky()
ExprMatrix([[2, 0, 0], [1, 2, 0], [1, 1, 2]])
>>> ExprMatrix.from_rows([[1, 1], [1, 0], [0, 1]]).qr()
(ExprMatrix([[sqrt(2)/2, sqrt(6)/6], [sqrt(2)/2, -sqrt(6)/6], [0, sqrt(6)/3]]), ExprMatrix([[sqrt(2), sqrt(2)/2], [0, sqrt(6)/2]]))

```

* `lu` takes any shape and rank: $P M = L U$ with $U$ in row echelon
  form, and a row is moved only when the entry at the pivot position is
  zero; with floats, whose factors are rounded, the pivot is the entry of
  largest modulus (partial pivoting, sympy/sympy#32190 MS3).
* `ldl` ($M = L D L^*$) needs nonzero leading principal minors;
  `cholesky` multiplies $L$ by the square roots of the pivots, and
  rejects a rational pivot which is not positive. `pivoted_ldl` factors
  every symmetric (Hermitian) matrix, singular or not, as
  $P M P^T = L D L^*$ with $D$ block diagonal, its blocks of order 1 and
  2: an exact matrix keeps the pivots of `ldl` where it can, a matrix of
  floats is factored with the partial pivoting of Bunch and Kaufman, so
  that the rounded factors multiply back to the matrix however small a
  leading minor is.
* `qr` and `gram_schmidt` orthogonalise without square roots and take
  the norms at the end; for dependent columns $Q$ has as many columns as
  the rank and $R$ is in row echelon form, so that $M = Q R$ always.
* `congruence_diagonalize` finds $P$ with $P^* M P$ diagonal for *any*
  symmetric or Hermitian matrix (Lagrange's reduction of the quadratic
  form, with a step for a zero diagonal). By Sylvester's law of inertia
  the signs of that diagonal are those of the eigenvalues: `inertia`,
  `is_positive_definite`, `is_positive_semidefinite` decide the
  definiteness of a matrix of numbers without computing an eigenvalue
  (the signs of the pivots are those of rational numbers, or the ones
  the assumptions of the core decide: `sqrt(2) - 1`, a symbol declared
  positive). With symbols, `leading_principal_minors` gives the
  quantities of Sylvester's criterion.

```python
>>> congruence_diagonalize(ExprMatrix.from_rows([[0, 1], [1, 0]]))
(ExprMatrix([[1, -1/2], [1, 1/2]]), ExprMatrix([[2, 0], [0, -1/2]]))
>>> inertia(ExprMatrix.from_rows([[2, -1, 0], [-1, 2, -1], [0, -1, 2]])), inertia(ExprMatrix.from_rows([[0, 1], [1, 0]]))
((3, 0, 0), (1, 1, 0))
>>> leading_principal_minors(ExprMatrix.from_rows([[2, a, 0], [a, 2, a], [0, a, 2]]))
[2, 4 - a**2, 8 - 4*a**2]
>>> from sympy_extras.matrices.decompositions import pivoted_ldl
>>> K = pivoted_ldl(ExprMatrix.from_rows([[0, 1, 2], [1, 0, 3], [2, 3, 0]]))
>>> K.D, K.blocks
(ExprMatrix([[0, 1, 0], [1, 0, 0], [0, 0, -12]]), (2, 1))

```

## Matrix equations

`sympy_extras.matrices.equations` solves equations which are linear in
an unknown matrix, $\sum_i A_i X B_i = C$, through the identity
$\operatorname{vec}(A X B) = (B^T \otimes A) \operatorname{vec}(X)$ and
the elimination above. Sylvester's equation $A X + X B = C$ and the
Lyapunov equations of stability theory are the usual cases; when the
solution is not unique the solutions of the homogeneous equation come
with it.

```python
>>> from sympy_extras.matrices.equations import sylvester_solve, lyapunov_solve, commuting_matrices
>>> k = Symbol('k')
>>> lyapunov_solve(ExprMatrix.from_rows([[0, 1], [-1, -k]]), ExprMatrix.eye(2)).particular
ExprMatrix([[(k**2 + 2)/(2*k), -1/2], [-1/2, 1/k]])
>>> A = ExprMatrix.from_rows([[1, 2], [3, 4]])
>>> sylvester_solve(A, ExprMatrix.from_rows([[0, 1], [1, 1]]), ExprMatrix.eye(2))
MatrixSolution(ExprMatrix([[-26/41, 23/41], [22/41, -10/41]]), [])
>>> sylvester_solve(A, -A, ExprMatrix.eye(2)) is None
True
>>> commuting_matrices(ExprMatrix.from_rows([[0, 1], [0, 0]]))
[ExprMatrix([[0, 1], [0, 0]]), ExprMatrix([[1, 0], [0, 1]])]

```

The first result is the matrix of the Lyapunov function of the damped
oscillator $x'' + k x' + x = 0$: it is positive definite exactly for
$k > 0$. The system solved has $mn$ unknowns for an $m \times n$
unknown matrix; the Bartels–Stewart reduction to triangular form, which
avoids it, needs the eigenvalues and is not used.

The algebraic Riccati equation $A^T X + X A - X B R^{-1} B^T X + Q = 0$
of the linear-quadratic regulator is quadratic in $X$:
`sympy_extras.matrices.riccati` solves it as a polynomial system for
rational data and selects the stabilising solution by the criterion of
Routh and Hurwitz, certified in interval arithmetic and, when a sign
stays undecided, in exact arithmetic on algebraic numbers.

```python
>>> from sympy_extras.matrices.riccati import care_solve, lqr, riccati_solutions
>>> A2, B2 = ExprMatrix.from_rows([[0, 1], [0, 0]]), ExprMatrix.column([0, 1])
>>> riccati_solutions(A2, B2, ExprMatrix.eye(2), ExprMatrix.eye(1))
[ExprMatrix([[-sqrt(3), 1], [1, -sqrt(3)]]), ExprMatrix([[sqrt(3), 1], [1, sqrt(3)]])]
>>> lqr(A2, B2, ExprMatrix.eye(2), ExprMatrix.eye(1))
(ExprMatrix([[1, sqrt(3)]]), ExprMatrix([[sqrt(3), 1], [1, sqrt(3)]]))
>>> from sympy_extras.matrices.riccati import dare_solve, dlqr
>>> dare_solve(ExprMatrix.eye(1), ExprMatrix.eye(1), ExprMatrix.eye(1), ExprMatrix.eye(1))        # discrete time
ExprMatrix([[1/2 + sqrt(5)/2]])

```

Systems in state space form $x' = A x + B u$, $y = C x + D u$ have their
tools in `sympy_extras.matrices.statespace`: Kalman's matrices and rank
tests, the transfer function in lowest terms, pole placement by
Ackermann's formula and the controllable canonical realisation of a
rational function. The stability conditions with parameters are in
`sympy_extras.solvers.stability` (see [solvers.md](solvers.md)).

```python
>>> from sympy_extras.matrices.statespace import is_controllable, transfer_function, pole_placement, realization
>>> s, k, m = Symbol('s'), Symbol('k'), Symbol('m')
>>> A3, B3 = ExprMatrix.from_rows([[0, 1], [-k/m, 0]]), ExprMatrix.column([0, 1/m])
>>> is_controllable(A3, B3), transfer_function(A3, B3, ExprMatrix.from_rows([[1, 0]]), s)
(True, ExprMatrix([[1/(k + m*s**2)]]))
>>> pole_placement(A3, B3, (s + 1)*(s + 2), s)
ExprMatrix([[-k + 2*m, 3*m]])
>>> realization((s + 3)/(s**2 + 3*s + 2), s)
(ExprMatrix([[0, 1], [-2, -3]]), ExprMatrix([[0], [1]]), ExprMatrix([[3, 1]]), ExprMatrix([[0]]))
>>> from sympy_extras.matrices.statespace import minimal_realization
>>> minimal_realization(ExprMatrix.from_rows([[-1, 0], [0, -2]]), ExprMatrix.column([1, 1]), ExprMatrix.from_rows([[1, 0]]))
(ExprMatrix([[-1]]), ExprMatrix([[1]]), ExprMatrix([[1]]))

```

## Markov chains

`sympy_extras.matrices.markov.MarkovChain` takes a transition matrix of
rational numbers or expressions and answers the standard questions
exactly: the communicating classes (Tarjan's algorithm on the graph of
the nonzero entries), which are recurrent and their periods, the
stationary distribution of each recurrent class, the fundamental matrix
of the transient states with the absorption probabilities and expected
times, hitting probabilities and mean hitting times of any set of
states, and the long run limit.

```python
>>> from sympy_extras.core import Rational
>>> from sympy_extras.matrices.markov import MarkovChain
>>> p, q = Symbol('p'), Symbol('q')
>>> MarkovChain(ExprMatrix.from_rows([[1 - p, p], [q, 1 - q]])).stationary_distribution()
ExprMatrix([[q/(p + q), p/(p + q)]])
>>> h = Rational(1, 2)
>>> ruin = MarkovChain(ExprMatrix.from_rows([[1, 0, 0, 0], [h, 0, h, 0], [0, h, 0, h], [0, 0, 0, 1]]))
>>> ruin.classes()
[CommunicatingClass([0], recurrent, period 1), CommunicatingClass([3], recurrent, period 1), CommunicatingClass([1, 2], transient, period 2)]
>>> ruin.absorption_probabilities(), ruin.expected_steps()
(ExprMatrix([[2/3, 1/3], [1/3, 2/3]]), ExprMatrix([[2], [2]]))
>>> ruin.limiting_matrix()
ExprMatrix([[1, 0, 0, 0], [2/3, 0, 0, 1/3], [1/3, 0, 0, 2/3], [0, 0, 0, 1]])

```

## Normal forms without eigenvalues

`sympy_extras.matrices.normalforms` computes the Smith normal form of a
matrix of polynomials over $K[x]$, with the unimodular $U$, $V$ such
that $U M V$ is diagonal, each diagonal entry dividing the next. Applied
to $x I - A$ it gives the *invariant factors* of a square matrix $A$:
the last is the minimal polynomial, their product the characteristic
polynomial, and two matrices are similar exactly when they have the
same ones.

```python
>>> from sympy_extras.matrices.normalforms import (smith_normal_form, invariant_factors, matrix_minimal_polynomial,
...     frobenius_form, elementary_divisors, is_similar)
>>> smith_normal_form(ExprMatrix.from_rows([[x, 0], [0, x + 1]]), x).S
ExprMatrix([[1, 0], [0, x**2 + x]])
>>> D = ExprMatrix.from_rows([[2, 0, 0], [0, 2, 0], [0, 0, 3]])
>>> invariant_factors(D, x), matrix_minimal_polynomial(D, x)
([x - 2, x**2 - 5*x + 6], x**2 - 5*x + 6)
>>> P, F = frobenius_form(D)
>>> F, D*P == P*F
(ExprMatrix([[2, 0, 0], [0, 0, -6], [0, 1, 5]]), True)
>>> elementary_divisors(ExprMatrix.from_rows([[a, 1, 0], [0, a, 0], [0, 0, a]]), x)
[(-a + x, 1), (-a + x, 2)]
>>> is_similar(ExprMatrix.from_rows([[1, 1], [0, 1]]), ExprMatrix.from_rows([[1, 0], [5, 1]]))
True

```

With row operations only, `hermite_normal_form` gives the canonical form
of the module generated by the rows (`U M = H` in echelon form, monic
pivots, lower degrees above them), and `is_unimodular` tells whether a
matrix of polynomials has a polynomial inverse:

```python
>>> from sympy_extras.matrices.normalforms import hermite_normal_form, is_unimodular
>>> hermite_normal_form(ExprMatrix.from_rows([[x**2, x + 1], [x, 1]]), x)
(ExprMatrix([[x, 0], [0, 1]]), ExprMatrix([[-1, x + 1], [1, -x]]))
>>> is_unimodular(ExprMatrix.from_rows([[x, x + 1], [x - 1, x]]), x)
True
>>> from sympy_extras.matrices.normalforms import popov_form
>>> popov_form(ExprMatrix.from_rows([[x**3 + 1, x**2], [x**2, x + 1]]), x)[0]        # least row degrees
ExprMatrix([[x**2 + 1, 1], [-1, x]])

```

Without the variable the entries are integers, or Gaussian integers when
`I` is in them, and the Smith and Hermite forms are those over these
rings: the invariants of an abelian group given by generators and
relations, the canonical basis of a lattice. Entries with other kernels
(`sin(t)`) are read as polynomials in them, each coefficient which the
reduction inverts proved nonzero by the structure theorem.

```python
>>> from sympy_extras.core import I
>>> smith_normal_form(ExprMatrix.from_rows([[2, 4, 4], [-6, 6, 12], [10, -4, -16]])).invariants
[2, 6, 12]
>>> hermite_normal_form(ExprMatrix.from_rows([[4, 6], [6, 4]]))[0], smith_normal_form(ExprMatrix.from_rows([[2, 1 + I], [1 - I, 3]])).invariants
(ExprMatrix([[2, 8], [0, 10]]), [1, 4])

```

The Frobenius (rational canonical) form is the block diagonal matrix of
the companion matrices of the invariant factors. It exists over the
field of the entries: where the Jordan form needs the roots of the
characteristic polynomial, `frobenius_form` only divides polynomials.
The change of basis comes from the reduction itself: $K^n$ is the
quotient of $K[x]^n$ by the columns of $x I - A$, so the columns of
$U^{-1}$, evaluated at $A$, generate the cyclic summands. The
elementary divisors (the invariant factors split into powers of
irreducible polynomials) give the sizes of the Jordan blocks.

## Step by step

The fraction-free methods above produce intermediate matrices which mean
nothing to a reader. `sympy_extras.matrices.steps` does the elimination
of the textbooks instead and returns every elementary row operation with
the matrix it gives: `rref_steps`, `echelon_steps` (forward elimination
only), `inverse_steps` (on $[M \mid I]$), `solve_steps` (on the
augmented matrix) and `determinant_steps` (the product of the pivots,
with the sign of the row exchanges).

```python
>>> from sympy_extras.matrices.steps import rref_steps, inverse_steps, determinant_steps, format_steps
>>> E = ExprMatrix.from_rows([[0, 2, 4], [1, 1, 1]])
>>> print(format_steps(E, rref_steps(E)))
[0, 2, 4]
[1, 1, 1]
R1 <-> R2
[1, 1, 1]
[0, 2, 4]
R2 <- (1/2)*R2
[1, 1, 1]
[0, 1, 2]
R1 <- R1 - R2
[1, 0, -1]
[0, 1,  2]
>>> [str(step.operation) for step in inverse_steps(ExprMatrix.from_rows([[1, 2], [3, 7]]))]
['R2 <- R2 - (3)*R1', 'R1 <- R1 - (2)*R2']
>>> steps = determinant_steps(ExprMatrix.from_rows([[1, a], [a, 1]]))
>>> steps.steps[0].operation, steps.diagonal, steps.value
(R2 <- R2 - (a)*R1, (1, 1 - a**2), 1 - a**2)

```

A `RowOperation` knows its elementary matrix (`operation.matrix(n)`),
so the product of the steps is the transformation.

## Derivatives

`sympy_extras.matrices.calculus` builds the matrices of derivatives:
`jacobian`, `gradient`, `hessian` (bordered by the Jacobian of
constraints when they are given) and the `wronskian` determinant, which
is reduced modulo $\sin^2 + \cos^2 = 1$ so that dependent functions give
zero. `classify_critical_point` is the second derivative test: the signs
of the eigenvalues of the Hessian at the point come from `inertia`, with
no eigenvalue computed.

```python
>>> from sympy_extras.functions import cos, exp, sin
>>> from sympy_extras.matrices.calculus import jacobian, hessian, wronskian, classify_critical_point
>>> y = Symbol('y')
>>> jacobian([x**2*y, x + y], [x, y]), hessian(x**3 + x*y**2, [x, y])
(ExprMatrix([[2*x*y, x**2], [1, 1]]), ExprMatrix([[6*x, 2*y], [2*y, 2*x]]))
>>> wronskian([cos(x), sin(x)], x), wronskian([sin(x)**2, cos(x)**2, 1], x)
(1, 0)
>>> f = x**3 + y**3 - 3*x*y
>>> classify_critical_point(f, [x, y], [1, 1]), classify_critical_point(f, [x, y], [0, 0])
('minimum', 'saddle')

```

## The cases of the parameters

The functions above keep their generic answers and their return types.
`sympy_extras.matrices.parametric.parametric_cases(M, operation)` gives
the answer of an operation for every real value of the parameters, as a
list of `(condition, answer)` pairs in the manner of
`solve(..., cases=True)`: the isolated values at which the answer changes
first, each with its own case, the generic answer last, its condition the
inequations of the others. The operations are named by a string,
`'rank'`, `'rref'`, `'nullspace'`, `'linear_solve'` (with `B=`), `'lu'`,
`'ldl'`, `'qr'`, `'eigenvalues'`, `'eigenvectors'`, `'jordan_form'`,
`'is_diagonalizable'`, `'diagonalize'`, `'minimal_polynomial'` and
`'invariant_factors'` (with `x=`), and the
type of the answers is that of the function (mypy knows it from the
literal).
`'frobenius_form'`, `'minimal_polynomial'`, `'invariant_factors'`,
`'smith_normal_form'`, `'hermite_normal_form'` and `'popov_form'` (with
`x=`), and the type of the answers is that of the function (mypy knows it
from the literal).

```python
>>> from sympy_extras.core import Rational
>>> from sympy_extras.matrices.parametric import parametric_cases
>>> T = ExprMatrix.from_rows([[2 - a, 0, 0], [Rational(-2, 3), a - Rational(3, 4), 0], [0, 0, a]])
>>> parametric_cases(T, 'rank')
[(Eq(a, 0), 2), (Eq(a, 2), 2), (Eq(a, 3/4), 2), (Ne(a, 0) & Ne(a, 3/4) & Ne(a, 2), 3)]
>>> S = ExprMatrix.from_rows([[a**2 - 2, 0, 2 - 2*a], [3*a - 3, 6, -3], [a - 1, 2, -1]])
>>> parametric_cases(S, 'linear_solve', B=ExprMatrix.column([0, a - 1, 1]))
[(Eq(a, 4), LinearSolution(ExprMatrix([[0], [1/2], [0]]), [ExprMatrix([[3/7], [-1/7], [1]])])), (Ne(a, 4), None)]
>>> for case in parametric_cases(ExprMatrix.from_rows([[a, Rational(1, 4)], [-4, 2*a - 3]]), 'jordan_form')[:2]:
...     print(case)
(Eq(a, 1), (ExprMatrix([[1, 1], [-4, 0]]), ExprMatrix([[0, 1], [0, 0]])))
(Eq(a, 5), (ExprMatrix([[-1, 1], [-4, 0]]), ExprMatrix([[6, 1], [0, 6]])))
>>> [(c, D.invariants) for c, D in parametric_cases(ExprMatrix.from_rows([[x - a, 0], [0, x - 1]]), 'smith_normal_form', x=x)]
[(Eq(a, 1), [x - 1, x - 1]), (Ne(a, 1), [1, a + x**2 + x*(-a - 1)])]

```

The candidates are the real zeros of polynomials found along the
computation: the pivots of the fraction-free elimination (minors; at a
value where none vanishes the elimination is the generic one
substituted), those of `[A | B]` for a system, the leading principal
minors (of `M^* M` for `qr`), the discriminant of the squarefree part of
the characteristic polynomial and the pivots of `(M - c)^k` for a
repeated eigenvalue `c` rational in the parameters, for another repeated
irreducible factor `f` the norms of the pivots of `(M - t)^k` over
`K[t]/(f)` (`sqrt(2)` twice, with one eigenvector except at isolated
values), the determinant of the transformation of the Jordan form or of
the diagonalisation, and the points where an entry of
the generic answer is undefined. At each candidate the operation is
applied to the matrix there, with the cases of the parameters left in
turn, and the point is kept when the generic answer, substituted, is
undefined or is not an answer there (`[[a, 1], [0, 1]]` has the generic
minimal polynomial `(x - a)*(x - 1)` and no case at `a = 1`, where it is
still the minimal polynomial, but its Jordan form has one). A factor
whose zeros are no finite set of points (`a**2 - b**3`) or are no
radicals is an inequation `Ne(f, 0)` of the generic case, without a case
of its own. The entries must be rational functions of the parameters.

## Not done

* eigenvalues with kernels which are not written on a field of rational
  functions (`sin(t)` with `sin(t + 1)`, `sqrt(a**2 + 1)`, `log(t)` with
  `log(t + 1)`, `EulerGamma`); the eigenvalues of a factor with symbols
  which is not solved in radicals (a factor of numbers has its isolated
  roots, `ComplexRootOf`; `matrix_function` and `matrix_exp` still ask
  for radicals);
* the singular value decomposition with parameters and the full (square
  `U`, `V`) decomposition;
* a Smith form
  which controls the growth of the coefficients (modular, or by the
  determinantal divisors) for large matrices;
* the inertia when the core does not decide the sign of a pivot (a
  general real algebraic number); rook pivoting (bounded entries of `L`)
  in `pivoted_ldl`;
* the cases of the parameters (`parametric_cases`) on the curves of a
  factor in several parameters which is linear in none (only its
  inequation is written), at the irrational roots which are no radicals,
  and with entries which are not rational functions of the parameters;
* a sparse representation, and modular or evaluation-interpolation
  methods for large matrices of polynomials.

## References

* E. H. Bareiss, *Sylvester's identity and multistep integer-preserving
  Gaussian elimination*, Mathematics of Computation 22 (1968), 565-578.
* S. J. Berkowitz, *On computing the determinant in small parallel time
  using a small number of processors*, Information Processing Letters 18
  (1984), 147-150.
* K. O. Geddes, S. R. Czapor, G. Labahn, *Algorithms for Computer
  Algebra*, Kluwer, 1992, Chapter 9.
