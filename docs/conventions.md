# Behaviour decisions and conventions

Some questions have more than one defensible answer: a relation at a point
where one of its sides is undefined, a limit at an exceptional value of a
parameter, the numbering of a sequence. This page lists the choices made
here, each with the reason and the way to get the other behaviour when there
is one. The examples are run by the tests, so the page cannot drift from the
code. A new decision of this kind is added here and in the docstring of the
function (see AGENTS.md).

| Question | Choice | The other behaviour |
| --- | --- | --- |
| [A disjunction with an undefined part, in `solve`](#a-disjunction-with-an-undefined-part) | the point is no solution | `domain_rule='branch'` |
| [A single relation with an undefined side](#a-relation-with-an-undefined-side) | it does not hold | substitute the point |
| [Terms which cancel in a relation](#terms-which-cancel-in-a-relation) | their conditions of definition stay | solve the difference of the sides |
| [A coefficient of unknown sign in `solve_inequality`](#a-coefficient-of-unknown-sign-in-solve_inequality) | not divided out | state its sign |
| [A disjunction with an undefined part, in `simplify`](#simplify-reads-each-relation-on-its-own) | each relation on its own | `solve` |
| [Isolated values of the parameters](#isolated-values-of-the-parameters) | cases in the answer | `special_values=False` (`indefinite_integral`) |
| [Complex isolated values of the parameters](#complex-isolated-values-of-the-parameters) | cases for the parameters not known to be real at the exact roots of linear and quadratic factors (`a = I`, `(1 + I)/2`) and at `atan`, `acot` of `+-I`; no `CRootOf`, no transcendental zeros, no hyperplanes `a = I*b` | `configure(complex_special_values=False)`; a real parameter |
| [A slope which may vanish, in a real transcendental equation](#transcendental-equations-over-the-reals) | a case of its own (`sin(a*x) = 0` is every `x` at `a = 0`) | state `Ne(a, 0)` |
| [Real powers of a negative base](#transcendental-equations-over-the-reals) | at the integers only (`(-2)**x = 4` at `x = 2`) | state `a > 0` |
| [Families of solutions over the integers](#transcendental-equations-over-the-reals) | joined into one with the smallest step; the natural numbers where the values are defined; excluded indices for the zeros of a denominator | none |
| [Special values not reached in time, in `rsolve_linear`](#isolated-values-of-the-parameters) | no solution (`None`) | a larger `timeout` |
| [Cases over the reals, in `solve(..., cases=True)`](#cases-over-the-reals) | a value of the parameters joins the case next to it whose formula holds there; the shorter condition | `cylindrical_formula` with the parameters first |
| [Real roots of degree above two, in `cylindrical_cases`](#cases-over-the-reals) | `IndexedRoot` | `radicals=True` for `h(x**m)`, `h` of degree one or two |
| [Parameters in limits](#limits-are-generic) | generic value | `cases=True` |
| [Limits under assumptions with no assumption on a parameter](#limits-under-assumptions-with-parameters-of-unknown-sign) | real parameters, cases of every sign and of the degenerate values | state the assumptions |
| [`atan` of a real parameter times the variable](#atan-of-a-real-parameter-times-the-variable) | both signs computed: one value, a value with `sign`, or `UnknownSignError` for an infinite one | `cases=True` |
| [Limits of gamma functions of gamma functions](#limits-of-gamma-functions-of-gamma-functions) | the usual route for 10 s, then elementary bounds for 40 s, then the usual route | none |
| [The direction of a limit in the complex plane](#limits-in-a-direction-of-the-complex-plane) | `dir=d`: along `z0 + d*t`, `t -> 0+` (Mathematica's `Direction -> -d`) | none |
| [Powers of sines and cosines with symbolic exponents](#powers-of-sines-and-cosines-with-symbolic-exponents) | `2F1` in `sin(u)**2`, cases for negative odd exponents | none |
| [Limits of functions growing faster than their argument](#limits-of-functions-of-unknown-growth) | unevaluated | none |
| [A limit at a floating point number](#a-limit-at-a-floating-point-number) | the point read exactly as the floats of the expression; a float of the point's precision | an exact point |
| [Oscillating functions in `gruntz`, off a polynomial position and not dominated](#limits-of-functions-of-unknown-growth) | `PoleError` (`limit`: its other methods, or unevaluated) | none |
| [`Max` and `Min` in `gruntz` with differences of unknown sign](#limits-of-functions-of-unknown-growth) | `NotImplementedError` | state the assumptions |
| [A leading coefficient in `gruntz` which cancels numerically and is not proved zero](#limits-of-functions-of-unknown-growth) | `ValueError` | none |
| [Order terms at another point, in `gruntz`](#limits-of-functions-of-unknown-growth) | `NotImplementedError` | none |
| [Limits in an integer variable of its integer parts, without a limit](#integer-parts-and-powers-of-zero-in-limits) | unevaluated | `limit_seq` |
| [Parameters in matrices](#matrices-are-generic) | generic value | `parametric_cases` |
| [Pivots of the LU decomposition of floats](#pivots-of-the-lu-decomposition-of-floats) | the entry of largest modulus (exact matrices: the first nonzero one); the same in the elimination steps; `ldl` unpivoted | `lu(exact_matrix(M))` |
| [`nan` in an equation](#nan-in-an-equation) | `eq(nan, nan)` is `False`: `nan` equals nothing | `nan == nan` (the nodes) |
| [Functions and constants in the eigenvalues](#functions-and-constants-in-the-eigenvalues) | written with `cos(h)`, `sin(h)`, `exp(h)` of the smallest common argument `h` (`cos(2*t)` as `2*cos(t)**2 - 1`); `pi` and `E` independent | `configure(assume_schanuel=False)` refuses `pi` with `E` |
| [Parameters in polynomial division](#polynomial-division-is-generic) | generic value (SymPy's), over the fraction field of the parameters; `groebner` cleared of denominators as SymPy's; `reduced(0, G)` has zero quotients (SymPy: `[]`); expressions for `Poly` arguments | `cases=True`; `Poly.div` |
| [Pivots of the LU decomposition of floats](#pivots-of-the-lu-decomposition-of-floats) | the entry of largest modulus (exact matrices: the first nonzero one) | `lu(exact_matrix(M))` |
| [Relations between the kernels of a matrix](#relations-between-the-kernels-of-a-matrix) | the rank and pivots of the functions; the entries in the kernels of the input, unsimplified | simplify the entries first |
| [Order of the singular values with a symbol](#order-of-the-singular-values-with-a-symbol) | the order of the formulas (decreasing where it is decided for all the values) | `svd(M, ordered=True)`: cases of the intervals, one symbol |
| [Elementary divisors of matrices of functions](#elementary-divisors-of-matrices-of-functions) | over the field of the kernels of the entries, monic; refused when the computation would be over an extension of it (`cos(t)` with `cos(2*t)`) | none |
| [Cases of matrices at algebraic numbers and with `I`](#cases-of-matrices-at-algebraic-numbers-and-with-i) | real points only, `CRootOf` and cosines of rational multiples of `pi` for the spectral operations | none |
| [Singular value decompositions of algebraic and transcendental numbers](#singular-value-decompositions-of-algebraic-and-transcendental-numbers-noon-round-task-ms) | one real number field of degree at most 16, within the time limit; a root which is not real refused; `pi`, `E` as real symbols with the cases and the order decided by certified signs; denominators cleared | none |
| [Special values of hypergeometric functions](#special-values-of-hypergeometric-functions) | generic gamma form, cases where a polynomial factor of its denominator vanishes | substitute the parameters first |
| [First values of a recurrence](#the-first-values-of-a-recurrence) | free | none |
| [Satisfiable with nothing to assign](#satisfiable-with-nothing-to-assign) | `True` | none |
| [Sums over reversed ranges](#sums-over-reversed-ranges) | Karr's convention (products: the reciprocal); a closed form down to the first undefined term; a constant case where the terms vanish; limits which differ by no integer in the closed form | none |
| [Products of factors which do not commute](#products-of-factors-which-do-not-commute) | in the order of the index; a closed form only where the order does not matter | none |
| [Numerical values of slowly converging alternating series](#numerical-values-of-slowly-converging-alternating-series) | none for terms decaying like a fractional power | none |
| [Sums of rational functions with irrational or complex poles](#sums-of-rational-functions-with-irrational-or-complex-poles) | polygamma functions at `a - r`, pairs of poles of integer sum reflected to `pi*cot`, real functions without parameters | none |
| [Euler sums and series of zeta values](#euler-sums-and-series-of-zeta-values) | closed forms on `Abs(w) < 1` and where every part converges; zeta series without parameters | none |
| [Creative telescoping in `Sum.doit`](#creative-telescoping-in-sumdoit) | tried last, order at most 2, a tenth of the time limit, closed forms checked at `n = 0..10` | `zeilberger_sum` |
| [A definite sum without a closed form](#a-definite-sum-without-a-closed-form) | `sum_recurrence`: the recurrence (holding for `n >= 0` as written) and the first values; an identity in the parameters | `holonomic_sequence` of the pair, `homogeneous=True` |
| [Multiple sums](#multiple-sums) | the given order, then the exchanged one where no range can be reversed; a `Piecewise` in the index summed by points and ranges | exchange the limits by hand |
| [WZ proofs with parameters](#wz-proofs-with-parameters) | generic parameters, checked at `n0`, `n0 + 1`, `n0 + 2` | substitute the values |
| [Hypergeometric sums in factorials and binomials](#hypergeometric-sums-in-factorials-and-binomials) | factorials and binomials of integers known nonnegative, gamma elsewhere | `.rewrite(Gamma)` |
| [Terminating hypergeometric series at numbers](#hypergeometric-sums-in-factorials-and-binomials) | their rational value | `Hyper(ap, bq, z)` (the node) |
| [Divergent integrals](#divergent-integrals) | `oo` or `-oo` when of one sign | none |
| [Proved divergence verdicts](#proved-divergence-verdicts) | the integral unevaluated, no divergence result (decided 2027-01-01) | the proof from `integral_divergence` |
| [Principal values](#principal-values) | never taken by default: an integral with infinities of both signs at a pole, or at the two ends of the line, stays unevaluated (decided 2027-01-01) | `cauchy_principal_value`, `principal_value=True` |
| [Proved divergence verdicts](#proved-divergence-verdicts) | the integral unevaluated, the proof from `integral_divergence` (decision pending) | an explicit divergence result (proposed) |
| [Principal values](#principal-values-a-decision-still-to-be-made) | not taken by default: an integral with infinities of both signs at a pole, or at the two ends of the line, stays unevaluated (decision still open) | `cauchy_principal_value`, `principal_value=True` |
| [Hadamard's finite part](#hadamards-finite-part) | the powers and logarithms of the excision dropped; `None` for an exponential or an oscillation which does not vanish | none |
| [Fourier integrals whose poles change half plane](#fourier-integrals-whose-poles-change-half-plane) | cases by the signs of the imaginary parts of the poles, real frequencies; isolated values (poles which meet, a vanishing integrand) first; real poles left out | `principal_value=True` |
| [Jumps of antiderivatives](#antiderivatives-may-jump) | allowed at poles of `tan` | the definite integral |
| [Conjugate roots in the logarithms of rational integrals](#conjugate-roots-in-the-logarithms-of-rational-integrals) | paired by their values for arguments of degree two or more; arctangents, over the real parts as real algebraic numbers (`CRootOf`) where they have no form without `I`; real and continuous on the real line | the definite integral |
| [Complex integrands over a real range](#complex-integrands-over-a-real-range) | principal branches at every point of the range; divergent ones refused; parameters refused | none |
| [A delta at an end of the range](#a-delta-at-an-end-of-the-range) | half of it counts | move the end |
| [Decimals in a definite integral](#decimals-in-a-definite-integral) | integrated as the rationals written, a decimal value | `nsimplify` the result of a symbolic integral |
| [The quadrature of a delta function](#the-quadrature-of-a-delta-function) | no value | `doit` |
| [The accuracy of `Integral.evalf`](#the-accuracy-of-integralevalf) | each part right to the digits given, relative to itself; an inner integral checked as the outer one | SymPy's absolute error, `mpmath.quad` for an inner integral |
| [Powers of exponentials in antiderivatives](#powers-of-exponentials-in-antiderivatives) | checked for a complex variable (and the Meijer G antiderivatives for negative parameters) | a real variable, positive parameters |
| [Powers of exponentials in antiderivatives](#powers-of-exponentials-in-antiderivatives) | checked for a complex variable | a real variable |
| [Series as values of definite integrals](#series-as-values-of-definite-integrals) | not by default: the integral stays unevaluated when no closed form is found (decided 2027-01-01) | `series_value`, `definite_integral(..., series=True)` |
| [Divergent integrals over regions](#divergent-integrals-over-regions) | `oo` or `-oo` for an integrand of one sign, unevaluated otherwise | none |
| [Integrals over a set](#integrals-over-a-set) | Lebesgue measure: points weigh nothing, overlaps count once | `definite_integral` per interval |
| [A pole of a linear denominator in the range](#a-pole-of-a-linear-denominator-in-the-range) | no value, unless the numerator vanishes there | none |
| [Legendre's normal forms with a modulus in a parameter](#legendres-normal-forms-with-a-parameter) | `elliptic_k`, `elliptic_e`, `elliptic_pi` of the parameter with no condition, the values on the cut `m > 1` from `Im m < 0` | none |
| [Odd integrands over a symmetric range](#odd-integrands-over-a-symmetric-range) | `0` where both halves converge, exact conditions for rational integrands; no principal value | `principal_value=True` (poles inside a finite range) |
| [Ends not known to be real](#ends-not-known-to-be-real) | the integral along the straight segment, where it avoids the singular points; forms of the real line refused | real ends (`Symbol('b', real=True)`) |
| [Plain parameters in the conditions of definite integrals](#plain-parameters-in-the-conditions-of-definite-integrals) | the open region of absolute convergence, written with `re` and `im`; its boundary and the isolated zeros of the coefficients outside it unevaluated | real or positive parameters |
| [Creative telescoping across a singular point](#creative-telescoping-across-a-singular-point) | the certificate cut where it may jump; no value when it is infinite there; a point which moves with the parameter not cut | `definite_integral` |
| [Constants of creative telescoping](#constants-of-creative-telescoping) | one value per interval of the real parameter between the singular points of the equation, a `Piecewise` when they differ; an interval without a proved value is left out of the condition; a non-real parameter keeps the values at points; Mellin integrals with their convergence condition | `holonomic_integral`, `dfinite_integral`, `shift_integral` |
| [The series of an indefinite integral](#the-series-of-an-indefinite-integral) | the terms integrated, no constant at the point | the series of `doit()` |
| [Antiderivatives off the real line](#antiderivatives-off-the-real-line) | right for complex `x`, or refused | a real variable |
| [Bessel functions of the second kind in antiderivatives](#bessel-functions-of-the-second-kind-in-antiderivatives) | Struve functions for `bessely` and `besselk` of integer order; hypergeometric forms for `besselj` and `besseli`; Hankel functions not integrated | none |
| [Hyperbolic answers of `risch_integrate`](#hyperbolic-and-inverse-functions-in-the-risch-algorithm) | written through `cosh`, `sinh`, `tanh` when shorter, up to a constant | `rewrite_complex=True` |
| [Inverse functions with a square root in `risch_integrate`](#hyperbolic-and-inverse-functions-in-the-risch-algorithm) | the parameter of the conic, a case where the argument is constant | none |
| [A radical over a tower in `risch_integrate`](#a-radical-over-a-tower-in-the-risch-algorithm) | `log((y - b)/(y + b))`, `atan(y/r)` when `b = I*r`; for a root of any other index the conjugates `zeta**k*y` paired into logarithms of real quadratics and arc tangents, no root of unity in the answer; a reducible radicand by its locally constant factor `s`; refused when not decided | the complex logarithms of the conjugates |
| [Parameters of a radical in `risch_integrate`](#radicals-in-the-risch-algorithm) | generic, plus a case where the generic answer is undefined and the radicand degenerates | `indefinite_integral` for the other cases |
| [A radical over a tower in `risch_integrate`](#a-radical-over-a-tower-in-the-risch-algorithm) | `log((y - b)/(y + b))`, `atan(y/r)` when `b = I*r`; refused when not decided | none |
| [`exp(q*atanh(u))` in `risch_integrate`](#exponentials-of-algebraic-functions-in-the-risch-algorithm) | written with `exp(q*atanh(u))` when the radical is irreducible, else with principal powers of `1 + u` and `1 - u` | none |
| [Logarithms and inverse functions over a curve in `risch_integrate`](#primitive-functions-over-a-curve-in-the-risch-algorithm) | a polynomial in the user's functions; the nonelementary part the remainder of the last coefficient, or the whole integrand | none |
| [G-function antiderivatives off the positive axis](#antiderivatives-off-the-real-line) | the continuation of the positive axis if the integrand is unchanged by it, else the principal branches and the constants of the axis | a positive variable |
| [Parameters in G-function antiderivatives](#parameters-in-g-function-antiderivatives) | `x**a`: the case `a = -1`; otherwise generic, the cases from `indefinite_integral` | none |
| [The derivative with respect to `f(x)`](#the-derivative-with-respect-to-a-function) | `f(x)` is independent; sums and products over at most 1000 integers written out | none |
| [Special polynomials of other monomials, in the Risch algorithm](#special-polynomials-of-other-monomials) | computed for linear monomials, Riccati monomials (one of degree one, or over `QQ(x)` the complete Kovacic cases 1 and 2: `sqrt(d)` in the answers when two are conjugate; with coefficients in `QQ(x)` also over Liouvillian towers), `eta*P(t)` with constant coefficients (parameters too), and none for `Dt` of degree 3 or more when the residues and the degrees of the divisors at infinity prove it; else `NotImplementedError`; a level of the tower is skipped only when that is exact | none |
| [The elementary part of a nonelementary integral](#the-elementary-part-of-a-nonelementary-integral) | `risch_integrate_partial`: level by level, the parts where the algorithm fails are kept, the part in the field below integrated on | `risch_integrate` (the whole integral unevaluated) |
| [Which solution of a Risch differential equation](#which-solution-of-a-risch-differential-equation) | any one; `sqrt(-1)` in the field only when `I` is in the data | the parametric form for all of them |
| [Sums of extended real numbers](#sums-of-extended-real-numbers) | `ask` leaves them open | none |
| [Infinite and generic symbols](#infinite-and-generic-symbols) | a plain symbol is finite, `x - x` of an infinite one `nan` | declare the symbol |
| [The logarithm of a product with `zoo`](#the-logarithm-of-a-product-with-zoo) | not finite, `0*log(zoo*b)` is `nan` | none |
| [Numerical values which cancel to 0](#numerical-values-which-cancel-to-0) | proved, or 0 again at 1024 bits | none |
| [`evalf` of a number with no bit left](#evalf-of-a-number-with-no-bit-left) | `0.0` (SymPy: a float `0.e-N` without digits, or the rounding error) | ask for more digits |
| [Series of undefined functions](#series-of-undefined-functions) | taken as analytic | none |
| [The derivative of a `Piecewise` at a point](#the-derivative-of-a-piecewise-at-a-point) | the derivative of the function there | none |
| [The series of a `Piecewise`](#the-series-of-a-piecewise) | the branch next to the point; a `Piecewise` of series under conditions on the parameters | none |
| [The derivative of an integral of a `Piecewise`](#the-derivative-of-an-integral-of-a-piecewise) | the jumps which move with the variable as `DiracDelta` terms; the mean of both sides at a moving end | `Integral(f.diff(y), ...)` by hand |
| [Integrals of a `Piecewise` whose conditions move with a parameter](#integrals-of-a-piecewise-whose-conditions-move-with-a-parameter) | the cells of the cylindrical decomposition, or unevaluated | `integrate_by_ranges` |
| [Equations with a `Piecewise` of the unknown](#equations-with-a-piecewise-of-the-unknown) | branch by branch; a root under a condition on the parameters as a case; `None` for a branch zero on an interval | `solveset` |
| [Polynomials in `f(x)` or `x + 1`](#polynomials-in-a-function) | the generator is a variable | none |
| [The numbering of `motzkin`](#the-numbering-of-motzkin) | `motzkin(n)` is `M_n` | none |
| [The Hurwitz zeta at `a = 0, -1, ...`](#the-hurwitz-zeta-at-nonpositive-integers) | the limit from the right in `a` | none |
| [Series at 1 where they diverge](#series-at-1-where-they-diverge) | `polylog(s, 1)`, `lerchphi(1, s, a)`, `hyper` at 1 (`p = q + 1`): `zoo` where the function is unbounded next to 1, `nan` on the line where it is bounded with no limit; the continuation in a symbolic parameter | none |
| [Closed forms of the zeta functions at special points](#closed-forms-of-the-zeta-functions-at-special-points) | `zeta(s, a)` at `a = 1/2, 1/3, 1/4, 1/6` (+ integers), `polylog(-m, q)`, `polylog(3, 1/2)`, `polylog(2k+1, I)` evaluated (SymPy keeps them) | `Zeta`, `PolyLog` nodes |
| [The gamma form of `binomial`](#the-gamma-form-of-binomial) | generic, `nan` at its poles | evaluate `binomial` first |
| [Symbols and points](#symbols-and-points) | a plain symbol may be a point: left open; a real or complex one is no point | declare the symbol `real` |
| [Bound variables of images and condition sets](#bound-variables-of-images-and-condition-sets) | a substitution renames them to a fresh symbol or replaces them in the base sets only; the image of an empty set is empty; `f(x)` as the unknown becomes a dummy | none |
| [The order in `srepr`](#the-order-in-srepr) | the printing order | none |
| [Strings without evaluation, and Python's names](#strings-without-evaluation-and-pythons-names) | the native parser in both modes; `abs`, `max`, `min`, `pow` as `parse_expr` binds them, the other builtins outside the grammar | `parse(text, evaluate=False)` for a call's own `evaluate=True` |
| [Only exact solutions](#only-exact-solutions) | `solve` returns no decimals | SymPy's `nsolve`, mpmath's `findroot` |
| [Infinitely many integer solutions](#infinitely-many-integer-solutions) | families in `k, p, q` | none |
| [Signs and order in `diophantine`](#signs-and-order-in-diophantine) | only the sign changes the equation allows, per factor too; sets of tuples; the zeros of even powers; assumptions on points and representatives, families kept whole; PQa exact | none |
| [Quadratic equations in three or more unknowns](#quadratic-equations-in-three-or-more-unknowns) | all solutions or `NotImplementedError`, the empty set only with a proof; cones in four unknowns as families, five or more refused (also the general Pythagorean equation) | `integer_points`, `quadratic_point`, `diop_general_pythagorean` |
| [Rational parametrisations of quadrics](#rational-parametrisations-of-quadrics) | from a regular point: the other line of a pair; `ValueError` from a singular point and for a degenerate `cone_point` | none |
| [Degenerate orthogonal coordinates](#degenerate-orthogonal-coordinates) | `ValueError` for a zero tangent vector or scale factor | none |
| [Class numbers and Hilbert symbols](#class-numbers-and-hilbert-symbols) | wide class number; `p = 0` is the real place | `narrow=True` |
| [Systems of Diophantine equations](#systems-of-diophantine-equations) | all the solutions as points and families; unresolved inequalities kept as a condition; half-lines over `Naturals0` | none |
| [Free values of a nonlinear recurrence](#free-values-of-a-nonlinear-recurrence) | constants `C0, C1, ...`, no logarithm taken, principal powers only where right, periodic solutions in `Mod(n, p)`, cosines for Chebyshev maps in `[-2, 2]` | give `init` |
| [Interlaced solutions of a recurrence](#interlaced-solutions-of-a-recurrence) | indicators of the classes modulo `m` times rising factorials, exact at the integers | none |
| [Complex hypergeometric solutions of a rational recurrence](#complex-hypergeometric-solutions-of-a-rational-recurrence) | over `QQ(sqrt(D))`, `RisingFactorial(I, n)` | none |
| [Particular solutions for a d'Alembertian right-hand side](#particular-solutions-for-a-dalembertian-right-hand-side) | nested sums, the innermost closed without parameters | none |
| [Recurrences in `n` and `c**n`](#recurrences-in-n-and-cn) | cases for the zeros of the leading coefficient at the indices `0, ..., d` only | none |
| [Parameters at which a first value of a recurrence is free](#parameters-at-which-a-first-value-of-a-recurrence-is-free) | cases for the zeros of the leading coefficient at the indices `0, ..., d` only | substitute the value |
| [Floats in recurrences](#floats-in-recurrences) | the rational numbers they store, the solution written back with floats | `nsimplify` the input |
| [The gcd with 0](#the-gcd-over-the-rationals) | not made monic | `Poly.gcd` |
| [The domain of a `Poly` with irrational coefficients](#the-domain-of-a-poly-with-irrational-coefficients) | SymPy's: `ZZ[pi]`, `EX` for algebraic numbers | `domain='EX'`; `extension=True` in `Poly`, `gcd`, `factor`, `cancel` |
| [A `Poly` over a number field](#a-poly-over-a-number-field) | equal to the same polynomial over `QQ`; another number joins the fields; a parameter gives `EX` | compare `domain` too; build the `Poly` with the `extension` wanted |
| [Number fields with the same symbol as generator](#number-fields-with-the-same-symbol-as-generator) | an element converts only when the image of the generator is a root of its minimal polynomial; `ValueError` otherwise | none |
| [`expand` and `Piecewise`](#expand-and-piecewise) | branches left alone | none |
| [Square-free decompositions of products](#square-free-decompositions-of-products) | a factor shared by two arguments split off; bases merged for an integer multiplicity only; over `QQ[a]` the factors over `ZZ[a]` | `sqf_list` of the expanded polynomial |
| [The gcd of one polynomial](#the-gcd-of-one-polynomial) | `gcd(a, a)` | none |
| [Counting the real roots in an empty interval](#counting-the-real-roots-in-an-empty-interval) | 0 | none |
| [The form of a root of a composite polynomial](#the-form-of-a-root-of-a-composite-polynomial) | the form `rootof` gives for its irreducible factor | none |
| [Roots of polynomials with algebraic coefficients](#roots-of-polynomials-with-algebraic-coefficients) | `CRootOf(f, k)`, `rootof`, `all_roots` accept `CRootOf`, radicals and `I` in `f`: SymPy's order of `Poly(f, extension=True).all_roots()`, the root written as a root of the norm, decided exactly (SymPy's `CRootOf` refuses `f`) | none |
| [The derivative of a `RootSum` with moving roots](#the-derivative-of-a-rootsum-with-moving-roots) | through the simple roots; unevaluated for repeated ones | none |
| [Logarithmic parts of algebraic integrals](#logarithmic-parts-of-algebraic-integrals) | a `RootSum` over residues of degree three or more without short radicals; explicit and real otherwise | `rootsum=True` / `rootsum=False` |
| [Indefinite elliptic integrals by interval](#indefinite-elliptic-integrals-by-interval) | a `Piecewise` by interval where the radicand is positive, the amplitude increasing on it; the third kind in real form where its pole may be a removable point | none |
| [Derivatives in a tower of the Risch algorithm](#derivatives-in-a-tower-of-the-risch-algorithm) | `recognize_derivative`: up to a polynomial in `t` | none |
| [Laurent series in a tower](#laurent-series-in-a-tower) | in powers of `t - alpha`, at all the zeros | none |
| [Undefined functions in definite integrals](#undefined-functions-in-definite-integrals) | smooth: `f(b) - f(a)` for `f'` | none |
| [Square roots of `A + A*sin(u)`](#square-roots-of-one-plus-a-sine) | continuous on the real line, with `floor(re(u)/pi)` | none |
| [Conditions `Eq(x, c)` in a definite integral](#conditions-of-measure-zero-in-a-definite-integral) | weigh nothing | none |
| [Functions of the Meijer G table on part of their range](#the-range-of-a-meijer-g-representation) | the formula on the range where it is the principal value, refused elsewhere | none |
| [Cases of the parameters in `meijerint_definite`](#cases-of-the-parameters-in-meijerint_definite) | isolated values and the other sign of a real parameter computed, `Eq` first | `cases=False`: the generic value with its condition |
| [The limit of partial sums](#the-limit-of-partial-sums) | the series, unevaluated where it diverges | none |
| [Bounds of a sequence without a limit](#bounds-of-a-sequence-without-a-limit) | the bounds of the terms: classes of the index, dense oscillations; `None` where the values modulo the period are not known | none |
| [Combinatorial numbers in limits of sequences](#combinatorial-numbers-in-limits-of-sequences) | exact forms; asymptotic equivalents of factors | none |
| [A symbolic power in a series](#a-symbolic-power-in-a-series) | `1/(x**D - 1)` kept as a coefficient | none |
| [Order terms after a substitution](#order-terms-after-a-substitution) | the one symbol which moves the variable to its point; `NotImplementedError` when its sign decides the point | declare the sign of the symbols |
| [Exponentials of slowly diverging exponents in a series](#exponentials-of-slowly-diverging-exponents-in-a-series) | `x**c*exp(r)` expanded; the function itself when slower than every power | none |
| [Branches, signs and symbolic exponents in series](#branches-signs-and-symbolic-exponents-in-series) | the side of the cut from the next term; `sign(z) = z/abs(z)` expanded; a negative symbol taken as plain; the remainder `x**(n + m*e)` of a symbolic power | none |
| [Parameters in the Risch algorithm](#parameters-in-the-risch-algorithm) | generic: transcendental over the rationals | substitute the value first |
| [Constants of unknown independence in the Risch algorithm](#parameters-in-the-risch-algorithm) | decided by Schanuel's conjecture (`pi` with `E`, degree two in several logarithms), whose proof was published in December 2026 (decision of 2026-12-30); Euler's and Catalan's constants refused (`NotImplementedError`) | `settings.assume_schanuel = False`: refuse those too; `settings.assume_gamma_catalan = True`: take Euler's and Catalan's constants for independent transcendental numbers |
| [Powers with a constant irrational exponent in the Risch algorithm](#parameters-in-the-risch-algorithm) | `x**pi` is `exp(pi*log(x))` in the tower, exact on the principal branch | none |
| [The logarithm of a power in the Risch algorithm](#the-logarithm-of-a-power-in-the-risch-algorithm) | `log(a**b)` is `b*log(a) + c` with `c` a locally constant branch term, the answer written in `log(a**b)`; `b*log(a)` alone for a rational `-1 < b <= 1`; a nonelementary verdict when the integral is elementary only where `c == 0` | none |
| [The extension given to `risch_integrate`](#the-logarithm-of-a-power-in-the-risch-algorithm) | left at the level it had | none |
| [Antiderivatives with error functions](#antiderivatives-with-error-functions) | `erf`, `erfi`, Fresnel `S` and `C` for real integrands (the real part), `erf` of complex arguments otherwise; generic parameters; `None` when undecided | none |
| [Solutions of the parametric Risch equations](#antiderivatives-with-error-functions) | a basis of the solution space (`prde_cancel_liouvillian`), not SymPy's list with the unknowns of every degree: the same solutions | none |
| [Verdicts of `erf_integral`](#antiderivatives-with-error-functions) | `False` only when the candidates are proved complete: any number of error and Fresnel functions, `log(x)` in the exponents (Knowles, through `x == exp(y)` or the degree in `x`); other logarithms in the exponents, normal denominators in the exponentials of the error functions next to them: undecided | none |
| [Parameters on a general curve](#parameters-on-a-general-curve) | generic values; no logarithmic part (undecided) | substitute the value first |
| [Parameters on a general curve](#parameters-on-a-general-curve) | generic values, logarithms over the field of the residues; no cases at the exceptional values | substitute the value first |
| [Non-elementary integrals on a curve of index n](#non-elementary-integrals-on-a-curve-of-index-n) | proved by reductions modulo primes; with parameters, generic, proved at one good value | none |
| [Torsion bounds for a square root over a number field](#torsion-bounds-for-a-square-root-over-a-number-field) | proved from reductions at primes of any residue degree; multiples up to 144; an isolated residue; `None` otherwise | none |
| [Dilogarithms over a tower of logarithms](#dilogarithms-over-a-tower-of-logarithms) | `dilog_integrate`: an answer only when its roots are found in radicals (else `expressible` without one); a proof of "none" only for rational coefficients and transcendental extensions; complex `Li2` kept for inverse tangents | none |
| [Polylogarithms of weight 3 and more](#polylogarithms-of-weight-3-and-more) | `polylog_integrate`: answers only (no verdict beyond the weight 2); exact on the whole plane, so `log(-x)` and `polylog(3, x + 1)` may appear; complex `Li_n(I*X)` for inverse tangents; short, not shortest | none |
| [Logarithmic integrals with parameters](#logarithmic-integrals-in-the-risch-algorithm) | `li_integrate`: generic answer with the cases of the isolated values; `'none'` only without parameters | none |
| [Systems of linear recurrences](#systems-of-linear-recurrences) | free values below the highest shifts which no constraint fixes; cases where the structure changes, `None` if one is not solved | give `init` |
| [Recurrences in two indices](#recurrences-in-two-indices) | hold for `n, k >= 0`; generalised binomials, Karr's sums | none |
| [Struve, Kelvin, Whittaker and parabolic cylinder functions](#struve-kelvin-whittaker-and-parabolic-cylinder-functions) | mpmath's names and branches; half-integer Struve orders evaluated; `pcfu` is a `pcfd` | `rewrite`, `expand_func` |
| [Meijer G and hypergeometric functions at 0 and infinity](#meijer-g-and-hypergeometric-functions-at-0-and-infinity) | generic parameters; on the cut the value from below; `0` where no residue; the exponential kept | none |
| [Meijer G-functions at 1](#meijer-g-functions-at-1) | for `p = q` and `c* > 0`, the limit from inside or one `3F2` at 1, checked numerically; else unexpanded | none |
| [Hypergeometric expansions at a power of the variable](#hypergeometric-expansions-at-a-power-of-the-variable) | the expansion at the whole argument, right on every sheet; first for an argument which is not a monomial | none |
| [The argument of a Meijer G-function in `hyperexpand`](#the-argument-of-a-meijer-g-function-in-hyperexpand) | numbers on their principal sheet, lifted as one; negative symbols of argument `pi`; on the edge of the sector only the series which converges; `re(nu) < -1` as the condition at 1 when undecided | `exp_polar` factors |
| [Floats as parameters of `hyperexpand`](#floats-as-parameters-of-hyperexpand) | expanded as the rationals written, numbers evaluated to the floats' precision; else unexpanded | `nsimplify` the parameters first |
| [Polar numbers in the values of `meijerint`](#polar-numbers-in-the-values-of-meijerint) | plain numbers on the principal sheet off the cut, kept elsewhere | none |
| [Laplace transforms of the census left without a value](#laplace-transforms-left-without-a-value) | `asin` over `(0, oo)` (the side of its cut on `(1, oo)`) and the divergent oscillating integrals (`x**2*besselj(2, x)`, `cos(x)*Si(x)`) are unevaluated, not their Abel sums | none |
| [Kernels of a scale squared](#kernels-of-a-scale-squared) | `erf(sqrt(w)*sqrt(t))/sqrt(w)` and the even kernels of a real scale `b` of unknown sign are functions of `w`, `b**2`: one value for both signs | none |
| [Values of `meijerint` on the sheets of the parameters](#values-of-meijerint-on-the-sheets-of-the-parameters) | the expanded value where it agrees with the G-functions on samples of complex parameters; else restricted to the sector of its cuts, the principal sheets of the G-functions or positive parameters; `None` otherwise | none |
| [The numerical check of oscillating integrands](#the-numerical-check-of-oscillating-integrands) | the period of the asymptotically linear argument of `sin` or `cos` | none |
| [Integrals of series of exponentials](#integrals-of-series-of-exponentials) | Abel sums where the termwise series diverges; sufficient conditions; `lerchphi` for a symbolic exponent | none |
| [Inverse Laplace transforms of growing exponentials](#inverse-laplace-transforms-of-growing-exponentials) | no inverse; a condition `c >= 0` for `exp(-c*x)` | none |
| [Inverse Laplace transforms at the origin](#inverse-laplace-transforms-at-the-origin) | the powers of `t - c` multiplied into the sums whose terms they cancel; a `sin(t)/t` stays (`nan` at the point) | `limit` at the point |
| [The inverse Mellin transform at a jump](#the-inverse-mellin-transform-at-a-jump) | the mean of the one-sided limits | none |
| [The normalisation of the sine, cosine and Hankel transforms](#the-normalisation-of-the-sine-cosine-and-hankel-transforms) | SymPy's, symmetric | multiply by the factor |
| [The sign of the variable of the sine, cosine and Hankel transforms](#the-sign-of-the-variable-of-the-sine-cosine-and-hankel-transforms) | a symbol without assumptions is taken positive; a negative or real one gets the parity of the kernel | declare the symbol positive |
| [A pole of the inverse Mellin transform on an undecided side](#a-pole-of-the-inverse-mellin-transform-on-an-undecided-side) | a condition that the strip separates the poles, or no inverse | declare the sign of the pole |
| [A sum which needs a new sum](#a-sum-which-needs-a-new-sum) | a sum of a summand with fewer nested sums, over a new index `j`, in `Sum.doit` | `karr_sum` without `new_sums` (`None`) |
| [Harmonic numbers of a symbolic order](#harmonic-numbers-of-a-symbolic-order) | harmonic numbers of the orders `r - m`, from an integer lower limit | none |
| [The empty range of a definite sum with harmonic numbers](#the-empty-range-of-a-definite-sum-with-harmonic-numbers) | a case `0` where the closed form is not the empty sum | none |
| [Sums of C-finite sequences](#sums-of-c-finite-sequences) | the same functions at the limit; a sufficient condition from the dominant root; no cases on curves of two parameters | `cfinite_sum` for the finite sums of tribonacci numbers |
| [Products of doubling arguments](#products-of-doubling-arguments) | the meromorphic value; finite ones where their denominator is not 0 | none |
| [Rising factorials over factorials in products](#rising-factorials-over-factorials-in-products) | a rational function when the exponents of a class add up to 0, kept otherwise | none |
| [Algorithms inside `evaluate(False)`](#algorithms-inside-evaluatefalse) | computed with evaluation on, the same result as outside | build the result inside the block by hand |
| [Bell numbers with shifted indices in `limit_seq`](#combinatorial-numbers-in-limits-of-sequences) | `bell(m + j) ~ bell(m)*(m/W(m))**j` where they are factors | none |
| [Airy functions along a ray off the real axis](#limits-of-special-functions) | 0 or `zoo` with the modulus, as `exp(I*x)*exp(x)` | none |
| [Sums whose terms vanish beyond the range](#natural-boundaries-in-creative-telescoping) | the recurrence of the natural range, its Fibonacci form | none |
| [The truncation of a series solution](#the-truncation-of-a-series-solution) | every term below `t**(n + rho_min)`; per class of exponents when they are not real | none |
| [The constants of a series solution](#the-constants-of-a-series-solution) | the coefficient of `t**rho` at each exponent: `y^(i)(x0)/i!` at an ordinary point | substitute |
| [Parameters in series solutions](#parameters-in-series-solutions) | generic exponents, cases where a computed term is undefined or two exponents meet | `special_values=False` |
| [Series solutions at irregular and nonlinear singular points](#series-solutions-at-irregular-and-nonlinear-singular-points) | the formal (or power) series found, `complete=False` | `local_exponential_parts` |
| [Complex solutions of real linear systems](#complex-solutions-of-real-linear-systems) | real forms: `cos`, `sin` for `exp(+-I*w*x)` | `rewrite('exp')` on the entries |
| [What `solve_ode_system` returns](#what-solve_ode_system-returns) | always a list of families; relations (first integrals, a quadrature) when not explicit; `[]` for a dependent system | none |
| [Conditions at singular points and at infinity](#conditions-at-singular-points-and-at-infinity) | the limit of the solution, from the side of the other conditions; periodic parts at infinity must vanish | none |
| [What `ics` returns](#what-ics-returns) | `[]` only with a proof for linear equations; `nan` cases; free constants kept, renumbered, numeric factors dropped; `NotImplementedError` when not applied | none |
| [Branches through a symbolic initial value](#branches-through-a-symbolic-initial-value) | each branch where it takes the value (`re(c) > 0` or `re(c) = 0, im(c) >= 0` for `sqrt(c**2) = c`; `c >= 0` for a real `c`), the branch points and the undefined points of the data first | none |
| [Conditions at branch points and where the solution is not unique](#conditions-at-branch-points-and-where-the-solution-is-not-unique) | the analytic branches (`x`, `-x` for `+-sqrt(x**2)`); constant solutions and limits of families added where the problem is not analytic; `NotImplementedError`, not `[]`, for an analytic problem whose solution is not found | none |
| [Symbolic exponents at a singular point or at infinity](#symbolic-exponents-at-a-singular-point-or-at-infinity) | cases `e = 0`, `re(e) > 0` (decay), the rest (no limit) | substitute the parameters |
| [Eigenfunctions written with `sqrt(lam)`](#eigenfunctions-written-with-sqrtlam) | `C1*sin(sqrt(lam)*x)` where `sqrt(lam)` is an integer, not `C1*sinh(x*sqrt(-lam))` | none |
| [Antiderivatives in a solution with conditions](#antiderivatives-in-a-solution-with-conditions) | from the point of the first condition | none |
| [Steps and point masses in linear ODEs](#steps-and-point-masses-in-linear-odes) | `x` real, the solution in the sense of distributions, in the family of the right-hand side | `step_form(...).as_piecewise()` |
| [The Laplace transform method](#the-laplace-transform-method) | initial values at `0-`, the solution on `t > 0`, cases at the real values of the parameters where the generic solution is undefined | `solve_ode` for the whole line |
| [`piecewise_fold` and bound variables](#piecewise_fold-and-bound-variables) | a condition on a bound variable stays inside | none |
| [Equations of a condition in `simplify` of a `Piecewise`](#equations-of-a-condition-in-simplify-of-a-piecewise) | substituted at the point of the condition only: not under an integral, sum, derivative, `Subs` or limit binding their symbols; the pair as it is when a relation becomes invalid | substitute by hand |
| [`rewrite(KroneckerDelta)` of a `Piecewise`](#rewritekroneckerdelta-of-a-piecewise) | refused unless every value is finite everywhere by its form | none |
| [Implicit solutions of first order equations](#implicit-solutions-made-explicit) | explicit when every branch solves the equation wherever it is real (both real branches of `LambertW`, the relation kept when the branch -1 cannot be checked; no translates by a period); `asin(y) = C1 + x` stays implicit | `solve_ode(..., explicit=False)`, `dsolve_first_order`: the relation |
| [Singular solutions of first order equations](#singular-solutions-of-equations-of-higher-degree) | listed after the general solutions, when real somewhere and no member of a family | the first solution only |
| [Bernoulli's equation with a fractional power](#bernoullis-equation-with-a-fractional-power) | the relation `y**(1 - n) = v` | `y = v**(1/(1 - n))` where `v` is on the branch |
| [Parameters in special function solutions of linear equations](#parameters-in-special-function-solutions-of-linear-equations) | generic in a symbolic exponent difference; cases of the lattice when it is a known integer, and where the `2F1` at the other point is undefined | substitute the values first |
| [Which functions write the solutions](#which-functions-write-the-solutions) | named polynomials and elliptic integrals before Liouvillian forms; `1F1` for Laguerre; `W` as a Meijer G | `hyperexpand` |
| [Second solutions by reduction of order](#second-solutions-by-reduction-of-order) | an elementary part plus the first solution times the special functions | none |
| [Real forms of complex solutions](#real-forms-of-complex-solutions) | sines and cosines for a real equation | none |
| [Bessel and Whittaker functions of a rational argument](#bessel-and-whittaker-functions-of-a-rational-argument) | `besseli`, `besselk` of `sqrt(-f)` for a negative leading coefficient; `besselj(-nu)` or `bessely`; `M_{kappa, -mu}` or `W` as for `special_solutions`; gauge transformations with rational coefficients only | none |
| [Floats in differential equations](#floats-in-differential-equations) | the rational numbers they store, the solution written back with floats | `nsimplify` the input |
| [Formal power series at essential singularities](#formal-power-series-at-essential-singularities) | refused: the function unevaluated | `aseries` / `series` for the asymptotic expansion |
| [Parameters in formal power series](#parameters-in-formal-power-series) | generic: `besselj(nu, x)` with `1/gamma(k/2 + nu + 1)`; the time limit `settings.timeout` | substitute the value first |
| [Products of factors, in `dsolve`](#products-of-factors-in-dsolve) | solved when every factor with a derivative is, else `[]`; the zeros of the factors polynomial in `y`, not at poles | solve the factors one by one |
| [Equations not linear in the leading derivative, in `dsolve_lie`](#equations-not-linear-in-the-leading-derivative) | every branch of the leading derivative, or `[]` | solve one branch `y' = g_k` |
| [Integro-differential equations](#integro-differential-equations) | `[]` from the symmetry method | none |
| [The indices of a tensor by components](#the-indices-of-a-tensor-by-components) | `0, ..., rank - 1`; a negative index raises `IndexError` | none |
| [Ends where an inverse function is infinite, in inequalities](#inequalities-with-inverse-functions) | no solution: `acoth(x) > 0` is `(1, oo)` | none |
| [Periodic solutions of rounding functions, in `inequality_set`](#inequalities-in-rounding-functions) | the whole line, `Contains(Mod(x, P), S)` with `S` in `[0, P)`; a union over the integers without a period (`sin(floor(x)) > 0`) unsolved | intersect with `Interval.Ropen(0, P)` |
| [Rounding functions with parameters, periodic conjuncts, in `solve`](#rounding-functions-with-parameters-and-periodic-conjuncts) | `floor(x) > a` is `[floor(a) + 1, oo)` for a real `a`; a periodic set on a region is `ConditionSet(x, Contains(Mod(x, T), S), region)`, several periods without a common multiple side by side | substitute the parameter; intersect with `Interval.Ropen(0, T)` |
| [Integer solutions, in `inequality_set`](#integer-solutions-of-inequalities) | a finite set up to 1000 elements, else ranges with integer ends | `solve(..., domain=Integers)` |
| [Powers of the unknown in its exponent, in inequalities](#powers-of-the-unknown-in-its-exponent) | where `defined_where` puts them: `x > 0` for `x**x` | none |
| [The integral of an order term](#the-integral-of-an-order-term) | `O(x**(n + 1))` at 0 for `n > -1` and at `oo` for `n < -1`; unevaluated otherwise | none |
| [The target of `rewrite`](#the-target-of-rewrite) | a class, a node, a name or an evaluating function; `TypeError` for anything else | none |
| [`sinh` and `cosh` of `acoth`](#compositions-with-inverse-functions) | forms right on the whole plane (SymPy's have the wrong sign on `(-1, 0)`) | none |
| [`Eq` with a `CRootOf`](#equality-with-a-crootof) | decided exactly against algebraic numbers | none |
| [Finite sets of tuples](#finite-sets-of-tuples) | built by `finite_set` (a `PointSet`); `FiniteSet` holds expressions and raises `TypeError` for a tuple; elements of several kinds give a union | `finite_set`, `point_set` |
| [Bounds of a union whose members may be empty](#bounds-of-a-union-whose-members-may-be-empty) | the empty members left out: a `Piecewise` on the emptiness of an interval with symbolic ends, `oo` and `-oo` for the empty set; a lone interval keeps its ends | none |
| [Images under projections and signatures which unpack tuples](#images-under-projections-and-signatures-which-unpack-tuples) | the projection to one variable is its base set when the others are not empty; a tuple variable on a product is a variable on each factor | `ImageSet(...)`, unevaluated |
| [SymPy's spellings of equations, points and sets](#sympys-spellings-of-equations-points-and-sets) | a bare expression in `solveset` is `expr = 0`; SymPy's `FiniteSet` of elements of several kinds is the union of a native set of each kind, and back; a Python tuple is a point and a Python set a finite set in the functions and the methods of the sets (not in the unevaluated classes) | write the relation, `Tuple`, `finite_set` |
| [The domain of `Poly.monic` over `ZZ[a]`](#the-domain-of-polymonic) | `QQ[a]` for a numeric leading coefficient (SymPy: `ZZ(a)`) | build the `Poly` over `ZZ(a)` |
| [Non-elementary integrals in Riccati solutions](#non-elementary-integrals-in-riccati-solutions) | an integral which Risch's algorithm proves not elementary is tried for a tenth of the time limit | raise `settings.timeout` |
| [`evalf` of a series by its terms at the integers](#numerical-values-of-series-by-their-terms-at-the-integers) | terms decreasing geometrically or faster are added at the integers only, the tail bounded by the ratios of the largest terms of blocks of 8 | none |
| [`evalf` of a sum with a closed form](#numerical-values-of-sums-with-a-closed-form) | the closed form evaluated; a summed value has no digit below its error (`0` when it stays below it) | none (a sum inside an expression, `2*Sum(...)`, is summed) |
| [`acot` and `acoth` of an argument which may be zero](#the-sign-of-the-argument-of-acot-and-acoth) | kept as it is: the sign (and `I` in `acoth`) is taken out of a nonzero argument only | state that the argument is nonzero |
| [Logarithmic integrals of complex arguments](#logarithmic-integrals-in-the-risch-algorithm) | `Ei` of complex arguments for real integrands (`exp(x)/(x**2 + 1)`); `Si`, `Ci`, `Shi`, `Chi`, `li` for the pairs of conjugate and opposite arguments | none |
| [Isolated values of the index in Fourier coefficients](#isolated-values-of-the-index-in-fourier-coefficients) | a `Piecewise` case for each value of `n` (or of a parameter) where the general formula divides by zero, the value computed at the point | none |
| [Breakpoints of unknown order in Fourier coefficients](#breakpoints-of-unknown-order) | the pieces end at `Min` and `Max` of the breakpoints | `assumptions=[c < 2*pi]` |
| [The sum of a Fourier series at a jump](#the-sum-of-a-fourier-series-at-a-jump) | the mean of the one-sided limits of the periodic extension (at the ends, of `f(a+)` and `f(b-)`) | evaluate the function |
| [Residues at branch points](#residues-at-branch-points-and-at-infinity) | `NotImplementedError` (SymPy: `0` for `sqrt(x)`) | none |
| [Residues at `oo`](#residues-at-branch-points-and-at-infinity) | the point at infinity of the Riemann sphere, `-Res_0 f(1/w)/w**2`, for `oo`, `-oo` and `zoo` | none |
| [Residues at essential singularities without a closed form](#residues-at-essential-singularities) | the convergent series as a `Sum` | none |
| [Residues at a symbolic point](#residues-at-a-symbolic-point) | generic (no pole) unless the point is declared an integer; an integer of unknown sign is refused | declare the symbol |
| [Exact values of large arguments](#exact-values-of-large-arguments) | computed up to a size (`EXACT_BERNOULLI_LIMIT`, `EXACT_TERMS_LIMIT`, `EXACT_PRODUCT_LIMIT`, `EXACT_FACTORIAL_LIMIT`), unevaluated beyond | `bernoulli_number`, `harmonic_number`, `math.factorial` |
| [`rf` and `ff` of a non-integer order at a pole](#factorial-powers-of-a-non-integer-order-at-a-pole) | `zoo` or 0 by the gamma quotient | none |
| [`gamma` of a large integer-valued float](#gamma-of-a-large-integer-valued-float) | `factorial(x - 1)` only where `x - 1` is exact, else unevaluated | `factorial(x - 1)` |
| [Numerical values which mpmath does not confirm](#values-which-mpmath-does-not-confirm) | no value; small `hyper` values which keep shrinking are 0 | `hyperexpand` |
| [The sign of the argument of `besselj` and `besseli`](#the-sign-of-the-argument-of-besselj-and-besseli) | `(-1)**nu` for an integer order; the branch factor only for a nonzero argument | state that the argument is nonzero |
| [The cases of a polynomial system with parameters over C](#disjoint-and-joined-cases) | disjoint cells, those with the same solutions joined; a disjunction when no conjunction separates them | none (above 400 cells: the old overlapping cases) |
| [Cubics and quartics with parameters](#cubics-and-quartics-with-parameters) | Cardano and Ferrari, cut where they degenerate | `radicals=False` (the equations) |
| [Radicals of several bases in `solve`](#radicals-of-several-bases-take-their-principal-values) | principal values of every power (`x**(1/3) + (x - 2)**(1/3) = 0` has no solution); a root not decided leaves the equation unsolved | `real_root`, or `domain=Reals` |
| [A root under a condition on the parameters, over C](#a-root-under-a-condition-on-the-parameters) | a `ConditionSet` of the root under its condition (`sqrt(x) = a`) | `solve_equation`: the root as a `Piecewise` |
| [Radicals with parameters and nested radicals](#radicals-with-parameters-and-nested-radicals) | each root of the eliminant under the condition that the values of the radicals there are principal; factors of degree at most two only; the values where a factor drops its degree get cases; an eliminant free of the unknown: cases where it vanishes (native `solveset`) | `domain=Reals` |
| [Families of solutions inside other families](#families-of-solutions-inside-other-families) | dropped (`(1, 0, z)` beside `(1, y, z)`) | none |
| [Zeros at the poles of a denominator](#zeros-at-the-poles-of-a-denominator) | solutions (`1/tan(c) = 0` at `pi/2`); not a root of a factor at a pole of another | none |
| [Transcendental equations in `solve_system`; roots refuted by positive parameters](#the-substitution-method-of-solve_system-and-its-options) | only complete answers; SymPy's choice with `cases=False` | `principal=True`; `every_branch=True` |
| [A coefficient which is zero without being written 0](#coefficients-which-are-zero-without-being-written-0) | proved zero: no coefficient (`((1 + I)**2 - 2*I)*x = 1` has no solution); not decided: no answer | none |
| [Symbols which do not commute, in the solvers](#symbols-which-do-not-commute-in-the-solvers) | `NotImplementedError` (`solve`), `None` (`solve_equation`, `solve_system`, `solve_linear_unique`) | none |
| [The flags of the unknowns, in `solve_system` and with floats](#the-flags-of-the-unknowns-in-solve_system-and-with-floats) | a solution contradicting them is dropped, as in SymPy; with floats, checked at the exact roots | none |
| [Complex exponents in `powdenest(force=True)`](#complex-exponents-in-powdenestforcetrue) | `(b**e1)**e2` denested only for an inner exponent real once the symbols are positive: `sqrt(x**I)` stays | none |
| [Order terms in `collect`](#order-terms-in-collect) | distributed into the coefficients only when free of the symbols of the patterns; else a term of its own (key `1`) | none |
| [Square roots of products and of symbols in `sqrtdenest`](#square-roots-of-products-and-of-symbols-in-sqrtdenest) | `b*sqrt(u)*sqrt(v)` read with the signs of `u`, `v`; the root left when they or the signs of the numerical formula are unknown | declare the signs |
| [`nsimplify` of floats of more than 15 digits](#nsimplify-of-floats-of-more-than-15-digits) | the least precise float sets the tolerance (`1.00000000000000000001` of 30 digits is not 1) | `tolerance=1e-15` |
| [Relations with an infinite coefficient](#relations-with-an-infinite-coefficient) | no term moves across; `Eq(oo*x, 1)` is `False` | none |
| [A substitution which leaves the reals, in `And`](#a-substitution-which-leaves-the-reals-in-the-simplification-of-and) | the relation is kept | none |
| [Conditions of a `Piecewise` which hold at isolated points](#the-conditions-of-a-piecewise-which-hold-at-isolated-points) | simplified one by one, not as intervals | none |
| [`simplify(..., doit=False)` and derivatives](#simplify-doitfalse-and-derivatives) | derivatives and `Subs` stay (not those with a bound variable around them) | `doit=True` |
| [`DomainMatrix` operations on two domains](#domainmatrix-operations-on-two-domains) | `ValueError`; the scalar product is `scale(c)` | `convert_to` one of the matrices |

## Undefined points

### A disjunction with an undefined part

Over the reals, a point where any part of the formula is undefined is no
solution, even if another alternative holds there. This is the rule of
Mathematica's `Reduce` over the reals: no answer rests on a formula which has
no meaning at the point. With `domain_rule='branch'` a relation is false
where it is undefined and the other alternatives still count. Details in
[solvers.md](solvers.md) and in `sympy_extras.solvers.domainrule`.

```python
>>> from sympy_extras.core import symbols, Eq, Ne, sqrt, oo
>>> from sympy_extras.sets import Reals
>>> from sympy_extras.assumptions.solve import solve
>>> x, y, a, b, n, k = symbols('x y a b n k')
>>> solve((sqrt(x) > 1) | (x < 0), x, domain=Reals)
Interval.open(1, oo)
>>> solve((sqrt(x) > 1) | (x < 0), x, domain=Reals, domain_rule='branch')
Union(Interval.open(-oo, 0), Interval.open(1, oo))

```

### A relation with an undefined side

A relation does not hold where one of its sides is undefined, and neither
does its negation: `Ne(1/x, -1)` excludes `x = 0`, in `solve` and in
`simplify`. Substituting 0 gives `True` instead, as in SymPy, because the
substitution compares the value `zoo` of `1/0` with -1.

```python
>>> from sympy_extras.assumptions.refine import simplify
>>> simplify(Ne(1/x, -1))
Ne(x, -1) & Ne(x, 0)
>>> Ne(1/x, -1).subs(x, 0)
True

```

### Terms which cancel in a relation

A term of a relation which is undefined at a point makes the relation
undefined there, also when it cancels in the difference of the sides:
`1/x < 1 + 1/x` does not hold at 0, `sqrt(x) + x > sqrt(x) - 1` does not
hold for `x < 0`, and `tan(x) < oo` holds where `tan(x)` is defined. This is
the rule of the previous section; the solvers read a relation as
`lhs - rhs op 0`, so the conditions of definition which that difference lost
(`sympy_extras.solvers.domainrule.lost_conditions`) are written beside it, in
`solve`, `solveset`, `solve_transcendental` and `solve_inequality`. SymPy
returns all the real numbers, or `True`, for these (sympy/sympy#32063 IT2).
To get its answer, solve the difference of the sides.

```python
>>> from sympy_extras.functions import log
>>> solve(1/x < 1 + 1/x, x, domain=Reals)
Union(Interval.open(-oo, 0), Interval.open(0, oo))
>>> solve(sqrt(x) + x > sqrt(x) - 1, x, domain=Reals), solve(log(x) < oo, x, domain=Reals)
(Interval(0, oo), Interval.open(0, oo))
>>> solve(1/x - (1 + 1/x) < 0, x, domain=Reals)
Interval(-oo, oo)

```

### A coefficient of unknown sign in `solve_inequality`

`solve_inequality` (SymPy's `_solve_inequality`, used by `Piecewise` for its
conditions) divides an inequality by the coefficient of the unknown only
when the coefficient is known positive or known negative, which also makes
it finite. Otherwise the relation is returned as it is: `x/y**2 > 1` for a
real `y` (the coefficient `1/y**2` is infinite at `y = 0`), `p*x > 1` for an
`extended_positive` `p`. SymPy took a coefficient which is not known
positive for a negative one and reversed the relation (sympy/sympy#32063
IA1). A value of the unknown where a denominator which the result lost
vanishes is excluded unless it is known not to satisfy the result
(sympy/sympy#32063 IA5). To have the relation solved, state the sign
(`positive=True`).

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.solvers.inequalities import solve_inequality
>>> u, v = Symbol('u', real=True), Symbol('v', real=True)
>>> p, q = Symbol('p', extended_positive=True), Symbol('q', positive=True)
>>> solve_inequality(u/v**2 > 1, u), solve_inequality(p*u > 1, u), solve_inequality(q*u > 1, u)
(u/v**2 > 1, p*u > 1, u > 1/q)
>>> solve_inequality(u*(v/u - 1) < 0, u)
(u > v) & Ne(u, 0)

```

### Inequalities with inverse functions

An inequality `g(u) > c` with an inverse function `g` (`asin`, `acos`,
`atan`, `acot`, `asec`, `acsc` and their hyperbolic counterparts) is
inverted on each piece of the real line where `g` is real and monotone,
the image of the piece intersected with the relation. A point where `g` is
infinite is an end of a piece and no solution: `acoth(1)` is `oo`, which
is no real number, so `acoth(x) > 0` is `(1, oo)` (SymPy: `[1, oo)`), and
`atanh(x) >= 1` stops before 1. The values of the real functions are the
principal ones: `acot(0)` is `pi/2`, `acoth(x)` is `atanh(1/x)` and is not
real on `[-1, 1]`.

```python
>>> from sympy_extras.functions import acoth, atanh
>>> solve(acoth(x) > 0, x, domain=Reals), solve(acoth(x) < 0, x, domain=Reals)
(Interval.open(1, oo), Interval.open(-oo, -1))
>>> solve(atanh(x) >= 1, x, domain=Reals)
Interval.Ropen(tanh(1), 1)

```

### Inequalities in rounding functions

`inequality_set` (and `solve_univariate_inequality`, `reduce_inequalities`)
solves a formula in `floor`, `ceiling`, `frac` and `Mod` of the unknown
over the whole real line, as `solve` does with a periodic one: a solution
which repeats with the period `P` of the jumps is written
`ConditionSet(x, Contains(Mod(x, P), S), Reals)` with `S` inside `[0, P)`,
a part which does not repeat as intervals. `frac(x)` is `x - floor(x)`, in
`[0, 1)` also for a negative `x`, and `Mod(x, c)` has the sign of `c`. The
other choice, SymPy's `solve_univariate_inequality` over one period, is
the intersection of the answer with `Interval.Ropen(0, P)`.

```python
>>> from sympy_extras.core import Mod, Rational
>>> from sympy_extras.functions import floor, frac
>>> from sympy_extras.solvers.inequalities import inequality_set
>>> inequality_set(frac(x) > Rational(1, 2), x)
ConditionSet(x, Contains(Mod(x, 1), Interval.open(1/2, 1)), Reals)
>>> inequality_set(floor(x) > x/2 + Rational(1, 4), x), inequality_set(Mod(2*x, 3) >= 1, x)
(Union(Interval.Ropen(1, 3/2), Interval(2, oo)), ConditionSet(x, Contains(Mod(x, 3/2), Interval.Ropen(1/2, 3/2)), Reals))

```

A formula in `g(floor(p*x + q))` with `p`, `q` rational (batch 40, task
B40S) is solved for the integer `n = floor(p*x + q)` first; when the
integers found are residue classes modulo `N` (`sin(pi*n/2) > 0` for `n`
congruent to 1 modulo 4), the answer repeats with the period `N/|p|` and
is written with its residue as above. An offset which is not rational
(`Mod(x + 1, pi)`, `frac(x + sqrt(2))`) is moved into the unknown, and the
residue of the answer is moved back into `[0, P)`. The native `solveset`
passes an equation in rounding functions of the unknown to the same
solver (`Eq(floor(sin(x)), 0)` was left unsolved by it).

```python
>>> from sympy_extras.core import pi
>>> from sympy_extras.functions import sin
>>> inequality_set(sin(pi*floor(x)/2) > 0, x), inequality_set(Mod(x + 1, pi) < 1, x)
(ConditionSet(x, Contains(Mod(x, 4), Interval.Ropen(1, 2)), Reals), ConditionSet(x, Contains(Mod(x, pi), Interval.Ropen(-1 + pi, pi)), Reals))

```

A set which is a union over the integers without a period stays
unsolved: `sin(floor(x)) > 0` holds on the intervals `[n, n + 1)` with
`sin(n) > 0`, which repeat with no period since `pi` is irrational, and
`Mod(x**2, 1) < 1/2` holds on `sqrt(n) <= |x| < sqrt(n + 1/2)` for every
`n >= 0`. The sets module has no indexed union of sets (the elements of an
`ImageSet` are expressions, not intervals; there is no union over
`Naturals0`), and a `ConditionSet` of the formula is the only exact
answer it can write; `inequality_set` returns that, as SymPy does.

```python
>>> inequality_set(sin(floor(x)) > 0, x)
ConditionSet(x, sin(floor(x)) > 0, Reals)

```

### Rounding functions with parameters and periodic conjuncts

`solve` (over the reals) solves a relation with one `floor`, `ceiling`,
`frac` or `Mod` of the unknown and **real** parameters by the rules of the
integers: `floor(g) > a` is `g >= floor(a) + 1`, `floor(g) >= a` is `g >=
ceiling(a)`, `floor(g) = a` holds for an integer `a` only (`Contains(a,
Integers)`, the condition of a `ConditionSet`), `frac(x) op a` and
`Mod(x, P) op a` are the residue of `x` in `[0, P)` with the cases of `a`
of `solve` (`frac(x) < a` has no solution for `a <= 0` and holds
everywhere for `a >= 1`). The ends are written with `floor(a)` and
`ceiling(a)`, not as cases over the integers. A parameter which is not
known to be real leaves the relation unsolved (`floor(x) > a` says nothing
for a complex `a`). Mathematica's `Reduce` gives the same sets, written
with `Floor[a]`.

A conjunction of a periodic relation with relations which are not
periodic is solved conjunct by conjunct: the others give a region, and the
periodic part is tiled over it (explicitly over a few periods, with the
residue `Mod(x, T)` on an unbounded region). Two periodic parts whose
periods have no common multiple (`cos(x) >= 0` and `frac(x) < 1/2`) stay
side by side in one condition on the residues. The other way of writing
a periodic set, a union over the integers `k` of the intervals `S + k*T`
(SymPy has no such union of sets; an `ImageSet` of a product of
`Integers` and an interval would be one), is not used: the residue is what
`solve` already returns for `sin(x) > 0`, and its membership is decided by
evaluating `Mod`. A disjunction whose alternatives are defined on the same
set (`(x < 0) | (sin(x) > 1/2)`) is solved alternative by alternative, its
set the union; alternatives defined on different sets go through the
domain rule of `solve` ("A disjunction with an undefined part" above).

```python
>>> from sympy_extras.core import Symbol, Rational, Mod, pi
>>> from sympy_extras.core.logic import and_
>>> from sympy_extras.functions import floor, frac, sin, cos, Max, exp
>>> from sympy_extras.sets import Reals
>>> r = Symbol('r', real=True)
>>> solve(floor(x) > r, x, domain=Reals), solve(Eq(floor(x), r), x, domain=Reals)
(Interval(floor(r) + 1, oo), ConditionSet(x, Contains(r, Integers), Interval.Ropen(r, r + 1)))
>>> solve(frac(x) < r, x, domain=Reals)
Union(ConditionSet(x, (r > 0) & (r < 1) & Contains(Mod(x, 1), Interval.Ropen(0, r)), Reals), ConditionSet(x, r >= 1, Reals))
>>> solve(Mod(x, pi) < 1, x, domain=Reals), solve(Max(x, exp(x)) < 2, x, domain=Reals)
(ConditionSet(x, Contains(Mod(x, pi), Interval.Ropen(0, 1)), Reals), Interval.open(-oo, log(2)))
>>> solve(and_(x > 0, sin(x) > 0), x, domain=Reals)
ConditionSet(x, Contains(Mod(x, 2*pi), Interval.open(0, pi)), Interval.open(0, oo))
>>> solve(and_(x < 0, cos(x) >= 0, frac(x) < Rational(1, 2)), x, domain=Reals)
ConditionSet(x, Contains(Mod(x, 1), Interval.Ropen(0, 1/2)) & Contains(Mod(x, 2*pi), Union(Interval(0, pi/2), Interval.Ropen(3*pi/2, 2*pi))), Interval.open(-oo, 0))

```

### Integer solutions of inequalities

Over the integers, `inequality_set` lists a bounded set of solutions of up
to 1000 elements, and writes an unbounded one (or a longer one) as ranges
`Intersection(Integers, Interval(m, n))` with integer ends, both closed.
`solve(..., domain=Integers)` keeps the real ends of the intervals
(`Intersection(Integers, Interval.open(-sqrt(10), sqrt(10)))`), which is
the same set.

```python
>>> from sympy_extras.sets import Integers
>>> inequality_set(x**2 < 10, x, Integers), inequality_set(2**x < 100, x, Integers)
({-3, -2, -1, 0, 1, 2, 3}, Intersection(Integers, Interval(-oo, 6)))

```

### Powers of the unknown in its exponent

An inequality in powers with the unknown in the exponent (`2**x > 3**x`,
`x**x > 1`, `Abs(x)**x > 1`) is solved through the logarithms of the
powers, where `sympy_extras.solvers.domainrule.defined_where` says the
powers are defined: `x**x` for `x > 0` only, `Abs(x)**x` for `x != 0`. The
negative integers, where `x**x` is a real number too, are no solutions of
`x**x <= 1`: as for `x**(1/3)`, a power with a non-integer exponent is
taken on a positive base only. There is no option for the other reading.

```python
>>> inequality_set(x**x <= 1, x), inequality_set(2**x > 3**x, x)
(Interval.Lopen(0, 1), Interval.open(-oo, 0))

```

### Transcendental equations over the reals

Over the reals the parameters of a transcendental equation get their cases,
as `a*x = b` does there (`solve(Eq(a*x, b), x, domain=Reals)` has the case
`Eq(a, 0) & Eq(b, 0)`): where the slope of a linear argument may vanish,
`sin(a*x) = 0` holds for every real `x` at `a = 0` (the images `pi*k/a`
alone were the answer before the solvers round). The alternative, the
generic answer, is had by stating `Ne(a, 0)`.

```python
>>> from sympy_extras.functions import sin, tan, exp, asin, acos
>>> from sympy_extras.core import pi
>>> solve(Eq(sin(a*x), 0), x, domain=Reals).args[0]
ConditionSet(x, Eq(a, 0), Reals)

```

A power `a**x` of a negative base is real at the integers `x` only, where
it is `(-1)**x*(-a)**x`; those points are solutions (`(-2)**x = 4` at `x =
2`), as in Mathematica's `Reduce` over the reals. With a parameter in the
base the cases are `a > 0`, `a = 1`, `a = 0`, `a = -1` and `a < 0` with an
integer condition. The alternative, positive bases only, is had by stating
`a > 0`.

```python
>>> solve(Eq((-2)**x, 4), x, domain=Reals), solve(Eq((-2)**x, 8), x, domain=Reals)
({2}, EmptySet)

```

The families of solutions over the integers are joined into one with the
smallest step where their offsets make up its residues (`2*pi*k` and
`2*pi*k + pi` are `pi*k`); a family whose values are defined for some
integers only is written over the natural numbers (`exp(x) = pi*k` has a
real solution for `k >= 1`); the zeros of a denominator are taken out of a
family by its indices (`sin(x)/x = 0` is `pi*k` for `k != 0`, the families
`2*pi*k` and `2*pi*k + pi` joined by `union` since the noon round, task
ST). An equation whose function is constant on the intervals of its
domain holds on the intervals where it holds at a point.

```python
>>> solve(Eq(tan(x), sin(x)), x, domain=Reals)
ImageSet(Lambda(_k, _k*pi), Integers)
>>> solve(Eq(sin(x)/x, 0), x, domain=Reals)
ImageSet(Lambda(_k, _k*pi), Complement(Integers, {0}))
>>> solve(Eq(sin(exp(x)), 0), x, domain=Reals)
Union(ImageSet(Lambda(_k, log(2*_k*pi + pi)), Naturals0), ImageSet(Lambda(_k, log(2*_k*pi)), Naturals))
>>> solve(Eq(asin(x) + acos(x), pi/2), x, domain=Reals)
Interval(-1, 1)

```

### `simplify` reads each relation on its own

`simplify` rewrites the relations of a formula one by one, so in a
disjunction it keeps a point where one alternative is undefined and another
holds. That is the rule `'branch'` above, not the default of `solve`: solve
the original formula, not the simplified one, when such points matter. The
two were left different because the case is rare, and because the answer of
`simplify` agrees there with the substitution of the point.

```python
>>> f = Ne(1/x, -1) | Eq(x, 0)
>>> simplify(f, domain=Reals)
(x > -1) | (x < -1)
>>> f.subs(x, 0)
True
>>> solve(f, x, domain=Reals).contains(0)
False

```

## Parameters

### Isolated values of the parameters

Where a closed form fails at an isolated value of a parameter and the problem
does not, the value gets a case of its own; it is not left out "by
convention". This holds for integrals, sums, solutions of differential
equations and recurrences, and symbolic functions of matrices. The values
which are found, and those which are not, are described in
`sympy_extras/_special_values.py`; the complex values of the parameters
not known to be real in "Complex isolated values of the parameters"
below.

```python
>>> from sympy_extras.functions import cos, exp
>>> from sympy_extras.integrals.definite import definite_integral
>>> from sympy_extras.concrete.summations import summation
>>> definite_integral(cos(a*x), (x, 0, 1))
Piecewise((1, Eq(a, 0)), (sin(a)/a, True))
>>> summation(a**k, (k, 0, n))
Piecewise((n + 1, Eq(a, 1)), ((1 - a**(n + 1))/(1 - a), True))

```

The powers `M**n` of a singular matrix follow the same rule at the small
values of `n`, which Mathematica leaves out.

The cases have a time of their own (a tenth of the time limit of the
settings), and the values not reached in it are left out: an integral or a
sum keeps its generic formula there. A linear recurrence (`rsolve_linear`)
is not solved instead when that time runs out before its special values
are all found and solved (`None`): its generic solution may be `0*zoo` at
a value not reached (known bugs, batch 31: the solution of `a*(a +
n)*y(n) + (n - a + 2)*(n + a + 2)*y(n + 1) = 2**n` with `y(0) = 1` at `a =
-1`, where it was 0 from `n = 2` on instead of `1/4, 17/60, ...`). The
Riccati recurrences and the maps of `solvers/nonlinear_recurrences.py`
follow the same rule: Newton's map `y(n + 1) = (y(n)**2 + a)/(2*y(n))` has
the case `Eq(a, 0)`, where its general formula is `0/0`, or no answer.

A case is made only where the closed form after it fails: `summation` drops
a case at a point whose value the later branches have there, after checking
that they are defined at the point and give the same value (known bugs,
batch 29: the q-Chu–Vandermonde sum had four cases at `c = 0` and `n = 1, 2`
with the values of the general branch, unsimplified). A case whose point is
a pole of a later branch stays.

The candidates of a definite integral include the ends of the open
intervals of its cases: the integral of `atan(1/(x - c))` over `(0, 1)` for
a real `c` has the cases `c < 0`, `0 < c < 1` and `c > 1`, and the value at
`c = 0`, between two of them, is a case of its own, `pi/4 + log(2)/2`
(known bugs, batch 31: it was the unevaluated integral).

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import atan
>>> cr = Symbol('cr', real=True)
>>> definite_integral(atan(1/(x - cr)), (x, 0, 1)).args[1]
(log(2)/2 + pi/4, Eq(cr, 0))

```

The solutions of an equation are generic unless `cases=True` is given:

```python
>>> solve(a*x - b, x)
{b/a}
>>> solve(a*x - b, x, cases=True)
Union(ConditionSet(x, Eq(a, 0) & Eq(b, 0), Complexes), ConditionSet(x, Ne(a, 0), {b/a}))

```

### Complex isolated values of the parameters

A parameter which is not known to be real (a plain `Symbol`, with no flag
such as `real=True` or `positive=True` and no assumption such as `a > 0`
which makes it real) may take complex values, and a closed form may fail at
a complex value where the problem is defined: the integral of `atan(a*x)`
over `(0, 1)` is `atan(a) - log(a**2 + 1)/(2*a)`, which is `zoo` at `a = I`
and at `a = -I`, where the integrand is `I*atanh(x)` (and `-I*atanh(x)`)
and the integral `I*log(2)` (and `-I*log(2)`). These points get cases too,
in a limited form (decision of 2027-01-01, task CX):

- only the parameters not known to be real, by their flags or by the
  assumptions: the answers for real, positive or integer parameters do not
  change;
- only exact numbers which are roots of the linear and quadratic factors in
  one parameter of what makes the closed form undefined (`a = I` and `a =
  -I` of `log(a**2 + 1)`, `a = (1 + I)/2` of `2*a**2 - 2*a + 1`, `a = -I` of
  `a + I`), and the singular points of `atan` and `acot`, where their
  argument is `I` or `-I`; their square roots are those of real numbers
  (`1 + sqrt(2)*I`, not the nested radicals of the roots of `(1 + I)*a**2 +
  2`). Not the complex roots of factors of degree three
  or more (no `CRootOf` cases), the complex zeros of transcendental factors
  (`exp(a) = 1` at `a = 2*I*pi*m`), the complex hyperplanes `a = I*b` and
  `a = -I*b` of `a**2 + b**2`, nor the complex values of functions of the
  parameters (`sin(a) = I`);
- only where the branch taken at the point is undefined (or a general
  solution degenerate), not where the value falls to the unevaluated
  integral of the fallback there;
- after the real points, within the same time (a tenth of the time limit)
  and the same number of points: a point not reached keeps
  the generic formula, as a real point does; a complex point where the
  problem is not solved gets no case, and the real cases are kept;
- not for the cases of the matrices with parameters (`parametric_cases`, the
  pseudoinverse) nor for those of the division and the Gröbner bases with
  parameters, whose parameters are real (their modules say so).

```python
>>> from sympy_extras.core import I
>>> from sympy_extras.settings import configure
>>> definite_integral(atan(a*x), (x, 0, 1))
Piecewise((0, Eq(a, 0)), (-I*log(2), Eq(a, -I)), (I*log(2), Eq(a, I)), (atan(a) - log(a**2 + 1)/(2*a), True))
>>> ar = Symbol('ar', real=True)
>>> definite_integral(atan(ar*x), (x, 0, 1))
Piecewise((0, Eq(ar, 0)), (atan(ar) - log(ar**2 + 1)/(2*ar), True))
>>> with configure(complex_special_values=False):
...     definite_integral(atan(a*x), (x, 0, 1))
Piecewise((0, Eq(a, 0)), (atan(a) - log(a**2 + 1)/(2*a), True))

```

The setting `settings.complex_special_values` (or `configure(complex_special_values=...)`)
turns them on or off; it is on by default, because it is cheap. Measured
before the choice: on the 142 definite integrals of the benchmarks with a
parameter not known to be real, one answer changed (the integral of
`log(sqrt(x**2 + y**2))` over `(-10, -1)`, with the correct cases `y =
+-I` and `y = +-10*I`), the verdicts stayed the same and the time grew by
4% (within the noise of the runs); of the 6048 tests of the integrals, the
sums, the limits, the ODEs, the recurrences, the matrices and the
polynomials, 472 reach the special values with such a parameter: 10 of them
changed, each by a new correct point or case (updated), and these 472,
each run off and on in a row, took 0.4% more time (the most, 10 seconds,
for the two new cases `k = +-I` of `y'''' + (k - 3)*y''' + (3 - 3*k)*y'' +
(3*k - 1)*y' - k*y = sin(x)`, resonant there). The other behaviour, the
real points only, is the setting off, or a parameter declared real: most
users write a plain symbol for a real number, and the cases at `+-I`
lengthen their answers, which is why the points are limited to the
simplest ones.

### Cases over the reals

`solve(..., domain=Reals, cases=True)` (through `cylindrical_cases`) joins a
value of the parameters with a larger case next to it when the formula of
that case gives its solutions as well: the quadratic formula gives the
double root, so the zero of the discriminant of `a*x**2 + x + 1` is no case
of its own, while `a = 0`, where the formula is `0/0`, is. This is the rule
of the section above (a case where the closed form fails), and the
formulas are compared exactly, as root functions at a point of every cell
of the decomposition. The condition of a case is the shorter of a
cylindrical one (the parameters bounded one after the other) and a formula
in the signs of the polynomials of the decomposition, counted in
polynomials and then in `IndexedRoot`s, the cylindrical one when they tie:
`Ne(a, 0)` rather than `(a < 0) | (a > 0)`, and the condition
`a**2 - b**2 + 1 >= 0` of the line `y = a*x + b` meeting the circle rather
than bounds on `b` in `a`. Reason: the case split of `Reduce` has a case
per cell, many of them with one formula, and conditions written in root
functions of the parameters before. The other behaviour, the cells one by
one: `cylindrical_formula` of the system with the parameters first.

```python
>>> from sympy_extras.sets import Reals
>>> solve(a*x**2 + x + 1, x, domain=Reals, cases=True)
Union(ConditionSet(x, (a <= 1/4) & Ne(a, 0), {(-sqrt(1 - 4*a) - 1)/(2*a), (sqrt(1 - 4*a) - 1)/(2*a)}), ConditionSet(x, Eq(a, 0), {-1}))
>>> from sympy_extras.polys.cad.cylindrical import cylindrical_formula
>>> cylindrical_formula(Eq(a*x**2 + x + 1, 0), [a, x])
(Eq(a, 0) & Eq(x, -1)) | ((a < 0) & (Eq(x, (sqrt(1 - 4*a) - 1)/(2*a)) | Eq(x, (-sqrt(1 - 4*a) - 1)/(2*a)))) | ((a <= 1/4) & (a > 0) & (Eq(x, (sqrt(1 - 4*a) - 1)/(2*a)) | Eq(x, (-sqrt(1 - 4*a) - 1)/(2*a))))

```

A root of a polynomial of degree above two in the unknown is an
`IndexedRoot` (the `k`-th real root, from 0), as Mathematica's `Root`;
`cylindrical_cases(..., radicals=True)` (and `cylindrical_formula`,
`cylindrical_set`) writes it by radicals where the polynomial is
`h(x**m)` over the cell with `h` of degree one or two, and the cases
follow the formulas: `x**3 = a` is one case with `IndexedRoot`s and two
with radicals, since the real cube root is `-(-a)**(1/3)` for a negative
`a`. Reason: one root function for all the values of the parameters, and
no nested radicals unless asked for. A root which is 0 on a whole cell is
0 in both. Cardano's formulas are not used.

```python
>>> from sympy_extras.polys.cad.cylindrical import cylindrical_cases
>>> cylindrical_cases(Eq(x**3, a), [a], [x])
[(True, {IndexedRoot(a - x**3, x, 0)})]
>>> cylindrical_cases(Eq(x**3, a), [a], [x], radicals=True)
[(a <= 0, {-(-a)**(1/3)}), (a > 0, {a**(1/3)})]

```

### Limits are generic

`limit` gives the value for generic parameters, as SymPy and Mathematica do.
Cases by default would branch most limits with a parameter, and every
integral, sum and series built on them. `cases=True` adds them
([assumptions.md](assumptions.md)).

```python
>>> from sympy_extras.core.limits import limit
>>> limit(x/(x + b), x, 0), limit(x/(x + b), x, 0, cases=True)
(0, Piecewise((1, Eq(b, 0)), (0, True)))

```

### Limits under assumptions with parameters of unknown sign

`assumptions.limits.limit` takes the parameters as real numbers and splits
the answer into the sign cases the computation depends on. A value of a
parameter at which the generic value is not defined (a base of a power
which vanishes there), or at which the degree of a polynomial in the
variable drops (its leading coefficient vanishes), gets the cases of the
sign of that expression, not of the differences of the parameters
(sympy/sympy#5172: `r = -1` makes `n + r*(n - r + 1)` a constant). A
direction of an infinity which turns with a parameter, `oo*exp(I*pi*c)`,
is a value: the sign of its real factor is split, not that of the complex
number. The alternative, the generic value only, is `core.limits.limit`.

```python
>>> from sympy_extras.assumptions.limits import limit as limit_under
>>> c = symbols('c')
>>> e = ((-n*(n + 2))**c - 2*(-n*(n + 3)/2)**c - n)/(n**c - n)
>>> limit_under(e, n, oo, assumptions=c > 1)
(-oo)*exp(I*pi*(c - 1))

```

### Signs of products and quotients of parameters in limit cases

With `cases=True` a limit which depends on the sign of an expression in
several parameters is split on the sign of one factor at a time
(`atan(a*b*x)` at `oo`: `a > 0 & b > 0 | a < 0 & b < 0`, `Eq(a, 0) | Eq(b,
0)`, the rest), and the sign of a quotient is that of the numerator times
the denominator (`x/(a - 1)`: `a > 1`, `a < 1`). It raised
`UnknownSignError` (batch 40, task B40I). The value at which the
expression is not defined (`a = 1` in `atan(x/(a - 1))`) keeps its case,
`nan` or the limit unevaluated, as the poles of `gamma` in the cases of
`exp(x*gamma(a))`.

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import atan, exp
>>> ra = Symbol('a', real=True)
>>> limit(atan(x/(ra - 1)), x, oo, cases=True)
Piecewise((nan, Eq(a, 1)), (pi*sign(a - 1)/2, True))

```

### `atan` of a real parameter times the variable

The limit of `atan(a*x)` at `oo` for a real `a` is `pi*sign(a)/2`. It was
`I*log(-I*a)/2 - I*log(I*a)/2`, which is right for every real `a` but not
recognised as `pi/2` or `-pi/2`, so that the limit of `x*(atan(a*x) -
pi/2)` came out as `oo` times the sign of that form, wrong for `a > 0`
(the limit is `-1/a`). Now, when an `atan` has an argument which goes to
`oo` or `-oo` by the sign of a real expression `s` linear in one
parameter, the limit is computed for `s > 0` and for `s < 0`: the same
expression is the limit (`atan(a*x) - atan(a*x + 1)` is 0); two finite
values `v` and `w` give `(v + w)/2 + sign(s)*(v - w)/2`, right for every
`s` but 0; an infinite one raises `UnknownSignError`, as `exp(a*x)` and
`tanh(a*x)` do. `cases=True` splits both the value with `sign(s)` and the
error into the signs. Reason: the generic value is one expression for all
the parameters, with `sign` where the value needs it, and no such
expression covers `-1/a` and `-oo`. A complex parameter keeps the
logarithmic form, which is the right value on every ray. An `s` of
another form (`atan(x/(a - 1))`, `atan(a*b*x)`) raises `UnknownSignError`,
and `cases=True` cannot split it. `acot`, `asinh` and the other inverse
functions of `a*x` are left as they were.

```python
>>> from sympy_extras.core import Symbol, oo, pi
>>> from sympy_extras.core.limits import limit
>>> from sympy_extras.functions import atan
>>> ra, rx = Symbol('a', real=True), Symbol('x')
>>> limit(atan(ra*rx), rx, oo)
pi*sign(a)/2
>>> limit(atan(ra*rx), rx, oo, cases=True)
Piecewise((pi/2, a > 0), (0, Eq(a, 0)), (-pi/2, a < 0))
>>> limit(rx*(atan(ra*rx) - pi/2), rx, oo, cases=True)
Piecewise((-1/a, a > 0), (-oo, True))
>>> limit(atan(ra*rx) - atan(ra*rx + 1), rx, oo)
0

```

### Limits of gamma functions of gamma functions

At `oo` and `-oo` a limit with a `gamma`, `loggamma`, `digamma` or
`harmonic` of another one (`log(gamma(log(gamma(x))))`) is tried by the
usual route for 10 seconds, then between elementary bounds for 40 seconds,
then by the usual route with no time limit (the times are multiplied by
`settings.time_scale`). The bounds are DLMF 5.6.1 for `loggamma`, 5.9.13
for `digamma`, and `u - 1/2 - 1/(12*u) < exp(digamma(u)) < u - 1/2 +
1/(4*u)`, applied through monotone functions. The limit is returned only
when both bounds have the same limit, or when the lower bound goes to `oo`
or the upper one to `-oo`. Reason: Gruntz's algorithm with Stirling's
series of `loggamma(loggamma(x))` took minutes for `digamma` of it, and
hours where the first terms cancel, while the bounds are slower on what the
usual route finds at once. An expression whose bounds do not pinch the
value is left to the usual route, as before.

```python
>>> from sympy_extras.functions import digamma, gamma, log
>>> limit(log(gamma(log(gamma(rx))))/(rx*log(rx)**2), rx, oo)
1

```

### Limits in a direction of the complex plane

`limit(e, z, z0, d)` with a number `d` off the real axis is the limit of
`e` along the ray `z0 + d*t` as `t -> 0+`: by definition the limit from
the right of `e(z0 + d*t)` in `t`, so the side of a cut on which the ray
lies decides the branch. A positive real `d` is `'+'` and a negative one
`'-'`, as in SymPy's `cdir` of the series. Mathematica's `Direction -> d`
approaches from the opposite side (`Direction -> -1` is `"FromAbove"`, our
`'+'`), so its `Direction -> I` is our `-I`; the sign here was chosen to
agree with `'+'`, `'-'` and the series. A point at infinity has its own
direction (`I*oo`, `oo*(1 + I)`), and a complex `d` with it raises
`ValueError`. The unevaluated `Limit` keeps `d` among its arguments
(`Limit(exp(1/x), x, 0, dir=I)`, where the values turn on a circle).

```python
>>> from sympy_extras.core import I
>>> from sympy_extras.functions import asin, log
>>> limit(log(x), x, -1, I), limit(log(x), x, -1, -I), limit(asin(x), x, 2, -I)
(I*pi, -I*pi, asin(2))

```

### Limits with unevaluated objects, pieces and cuts

`limit` evaluates the sums, integrals, products and limits in its variable
first, with the variable taken with its sign next to the point (`x**y` at
`y = 0` is `1` for `x > 0`), or takes them at the point when the variable
is a bound (`Integral(sin(s)/s, (s, 0, x))` at `oo` is the improper
integral). When that fails the limit stays unevaluated: it raises no error
(SymPy raises). The alternative, an error, would stop every integral or
sum whose value holds such a limit.

A `Piecewise` is replaced by the piece which holds next to the point. When
that piece depends on the sign of an expression of the parameters, and the
limit with it, `UnknownSignError` is raised, as for a power of unknown
sign, and `cases=True` splits it. Conditions in the parameters only keep
their cases, with the limit of each piece. A condition which mixes the
variable with relations of the parameters is read relation by relation:
those with the variable decided next to the point, the others kept as
cases (`(x < 1) & (r > 0)` next to 0 is `r > 0`; the limit of
`Piecewise((sin(x)/x, (x < 1) & (r > 0)), (x, True))` at 0 was 0, the
limit of the last piece, for every `r`, sympy/sympy#32181 PC12). The
leading term of such a `Piecewise`, and so its `series` through a
product, raises `NotImplementedError` instead: SymPy's rule takes the
truth of each condition at the point and passed over one which the
parameters decide there as false.

A function whose argument tends with real parameters to a real point from
off the real axis may meet its cut there for some values of them: the value
at the point is the limit from one side of the cut only. The generic limit
is then not given: `UnknownSignError` for the expression whose sign
decides (SymPy 1.14 gives the value at the point, `log(t)` and `sqrt(t)`
for `log(t + I*x)` and `sqrt(t + I*x)` at `0` from the left, wrong for
`t < 0`). When that value is wrong whatever the sign of that expression
(`asin(1 + v + I*x)` at `0` from the right with `v > 0`), the limit stays
unevaluated.

```python
>>> from sympy_extras.core import I, Symbol
>>> from sympy_extras.functions import factorial, floor, log, sin
>>> from sympy_extras.functions.elementary.piecewise import Piecewise
>>> from sympy_extras.concrete.expr_with_limits import Sum
>>> from sympy_extras.integrals.integral import Integral
>>> r, s, j = Symbol('r', real=True), Symbol('s'), Symbol('j', integer=True)
>>> limit(Sum(x**j/factorial(j), (j, 0, oo)), x, 0), limit(Integral(sin(s)/s, s, 0, x), x, oo)
(1, pi/2)
>>> limit(Sum(1/(j**j + x), (j, 1, oo)), x, 0)
Limit(Sum(1/(j**j + x), (j, 1, oo)), x, 0, dir='+')
>>> limit(Piecewise((1, x < r), (2, True)), x, 0, '+', cases=True)
Piecewise((1, r > 0), (2, True))
>>> limit(Piecewise((x, Eq(r, 0)), (sin(x)/x, True)), x, 0)
Piecewise((0, Eq(r, 0)), (1, True))
>>> limit(Piecewise((sin(x)/x, (x < 1) & (r > 0)), (x, True)), x, 0)
Piecewise((1, r > 0), (0, True))
>>> limit(floor(x + r), x, 0, '-'), limit(x**r, x, oo, cases=True)
(ceiling(r) - 1, Piecewise((oo, r > 0), (1, Eq(r, 0)), (0, r < 0)))
>>> limit(log(r + I*x), x, 0, '-')
Traceback (most recent call last):
...
sympy_extras.core.coreerrors.UnknownSignError: Not sure of sign of r
>>> limit(log(r + I*x), x, 0, '-', cases=True)
Piecewise((log(r), r > 0), (-oo, Eq(r, 0)), (log(r) - 2*I*pi, r < 0))

```

`floor`, `ceiling` and `frac` of an argument which tends to a point with
parameters from one side take the one-sided values which hold at every
point, `ceiling(r) - 1` for `floor(x + r)` from the left, not `floor(r)`,
which is wrong at the integers.

An `AccumBounds` limit is the set of the values on which the expression
accumulates, not a bound of them. The bounds of two oscillating parts are
not added or multiplied as if they were independent: the oscillations may
cancel (`x*(Si(x) - pi/2) + cos(x)` at `oo`, whose limit is 0, was
`AccumBounds(-2, 2)`). When the parts are not written in one phase the
limit stays unevaluated (SymPy adds the bounds). `Si(u)` and `Ci(u)` of a
real argument going to `oo` are written in one phase with the
trigonometric functions of `u`, `Si(u) = pi/2 - f(u)*cos(u) - g(u)*sin(u)`
and `Ci(u) = f(u)*sin(u) - g(u)*cos(u)` with the auxiliary functions cut
after `N` terms (DLMF 6.2.17, 6.12.3), `N` large enough for the remainder,
bounded by the first omitted term, to vanish in the expression: the limit
above is that of `-sin(x)/x`, 0 (known bugs, batch 31).

```python
>>> from sympy_extras.core import oo, pi
>>> from sympy_extras.functions import Si, cos, sin
>>> limit(x*(Si(x) - pi/2) + cos(x), x, oo), limit(x*(Si(x) - pi/2) + sin(x), x, oo)
(0, AccumBounds(-sqrt(2), sqrt(2)))

```

The bounds are exact or there are none (series round, task LM). In one
phase the extremes of a rational function of `sin(k*theta)` and
`cos(k*theta)`, and of `Max` and `Min` of such functions, are at the
critical points and the crossings in `t = tan(theta/2)`; where these are
not in radicals the extreme values are the roots of the resultant
`res_t(p - v*q, f)` of the numerator, the denominator and the factor of the
derivative which vanishes there, chosen by their numerical values and
written in radicals when that factor has them, as `CRootOf` otherwise.
`floor`, `ceiling` and `frac` of such a function take the integers, or the
fractional parts, of its closed range. The bounds which interval arithmetic
gives are kept only where they are values: one oscillating function, or two
waves `sin(a*x + b)`, `sin(c*x + d)` with `a/c` irrational, each once
(Kronecker's theorem), or an infinity times an oscillation which takes both
signs; else the limit stays unevaluated (`exp(sin(x))*cos(x)`, whose
values lie within `+-1.46`, was `AccumBounds(-E, E)`; `frac(x) +
frac(-x)`, 0 or 1, stays unevaluated). `frac(u)` is written `u - floor(u)`
where this cancels an integer part (`floor(x) - x + frac(x)` is 0, it was
`AccumBounds(-1, 1)`). A factor which tends to an
infinity times an oscillation of range `[m, M]` accumulates on the whole
line when `m < 0 < M` and on a half line when `m = 0`. In an integer
variable a wave of a rational multiple of `pi` takes finitely many values:
the limit is that of `limit_seq`, the bounds of its residue classes. The
alternative, SymPy's sums of bounds, is a bound of the values only.
A complex oscillation has bounds only when it is `c + d*h` with `h` real,
whose values lie on a segment (`I*sin(x)` at `oo` is `I*AccumBounds(-1,
1)`); `cos(x) + I*sin(x)`, which runs over the unit circle, stays
unevaluated (it was `AccumBounds(-2, 2)`). Exponentials of imaginary
arguments which tend to an infinity are written in their waves when the
usual route finds nothing (`(exp(x) + exp(-x))/2` at `oo*I` is
`AccumBounds(-1, 1)`), and the Bessel functions `J` and `Y` of a real order
at infinity by Hankel's expansions, with the remainder proved to vanish
(`sqrt(x)*besselj(0, x)` accumulates on `[-sqrt(2/pi), sqrt(2/pi)]`).

```python
>>> from sympy_extras.functions import exp, floor, frac, max_
>>> limit(sin(x) + sin(2*x), x, oo)
AccumBounds(-sqrt(33*sqrt(33)/128 + 207/128), sqrt(33*sqrt(33)/128 + 207/128))
>>> limit(max_(sin(x), cos(x)), x, oo), limit(floor(sin(x)), x, oo)
(AccumBounds(-sqrt(2)/2, 1), AccumBounds(-1, 1))
>>> limit(exp(sin(x))*cos(x), x, oo)
Limit(exp(sin(x))*cos(x), x, oo, dir='-')
>>> m = Symbol('m', integer=True)
>>> limit(sin(pi*m/3)**2, m, oo), limit((sin(x) + 1)**x, x, oo)
(AccumBounds(0, 3/4), AccumBounds(0, oo))

```

A power with an oscillating exponent, such as `x**sin(x)`, has bounds only
by itself or inside a function or product. Inside a sum the limit is left
unevaluated, because the order of the power swings (from `1/x` to `x`) and
no term of the sum is its leading term. `x**sin(x) - x` at `oo` was `-oo`,
but its value is 0 at every `x = pi/2 + 2*k*pi`. The correct answers `oo`
for `x**sin(x) + x` and `-oo` for `x**sin(x) - x**2`, unevaluated by this
rule, are given by a squeeze of the power between its bounds (batch 40,
task B40I: "Oscillating powers beside a dominant term" below). An oscillating power of a base which is not
eventually nonnegative (`x**sin(x)` at `-oo`) is complex, with values that
turn around 0, so it has no bounds on the real line and is left
unevaluated. It was `AccumBounds(0, oo)`.

```python
>>> limit(x**sin(x) - x, x, oo), limit(x**sin(x), x, -oo)
(Limit(-x + x**sin(x), x, oo, dir='-'), Limit(x**sin(x), x, -oo, dir='+'))

```

At a symbolic point `c` the limit is that of `f(x + c)` at 0, so that the
assumptions on `c` reach the computation as on any other parameter; an
unevaluated result is written back at `c` (known bugs, batch 30: the limit
of `1/(x - c)` at `c` from the right was left unevaluated, so the integral
of `atan(1/(x - c))` over `(0, 1)` had no value for `0 < c < 1`).

```python
>>> limit_under(1/(x - c), x, c, '+', assumptions=c < 1)
oo

```

### Limits of functions of unknown growth

Gruntz's algorithm compares the growth of the parts of an expression. SymPy's
version puts every function in the growth class of its argument. That is
wrong for a function which grows or decays faster than any power of its
argument (`bernoulli`, `euler`, `bell`, `lucas`, `subfactorial`,
`chebyshevt(x, 2)` and `legendre(x, 2)` of a moving degree, `exp_polar`,
the Mathieu functions), and for one which oscillates (`sin`, `besselj`,
`frac`, `Si(x) - pi/2`). SymPy returns 0 for
`bernoulli(2*k)*(2*pi)**(2*k)/factorial(2*k)` (sympy/sympy#6909), for
`bell(k)*exp(-k)`, whose limit is `oo`, and for `exp(-x)/sin(x)`, which has
no limit.

Here `gruntz` keeps a function in the class of an argument going to an
infinity only when it is known to vary as a power or a logarithm of it there
(`Abs`, `arg`, `loggamma`, `digamma`, `polygamma`, `zeta(s, a)` in `a`,
`polylog(s, z)` at `z = -oo`, the orthogonal polynomials in their variable,
the helpers of the tractable rewriting, ...). An oscillating function is
taken in the class of its argument only where it cannot change the limit:

* in a polynomial position, with only sums, products and powers with
  nonnegative integer exponents above it (`sin(x)/x`, `(2 + cos(x))*exp(x)`,
  `floor(x)/x`);
* inside another function or a power, itself in a polynomial position, when
  it is bounded (`sin`, `cos`, `frac`, `Si`, the Bessel functions at a real
  infinity, ...) and the rest of that argument dominates it:
  `fibonacci(n)**(1/n)`, with
  `fibonacci(n) = (GoldenRatio**n - cos(pi*n)/GoldenRatio**n)/sqrt(5)`, and
  `log(x + sin(x))/log(x)`; or when the argument (of `sin`, `cos` and `frac`)
  stays bounded and away from 0 (`exp(-x)/(2 + sin(x))`), or bounded in an
  exponential (`exp(sin(x) - x)`).

Not deeper: `exp(-x)/log(1 + sin(x)/x)`, whose logarithm is about
`sin(x)/x`, is refused (SymPy gives 0). A leading coefficient with an
oscillating function in such a position, which the expansion can make
(`exp(-x)*tan(pi/2 + sin(x)/x)`, about `-exp(-x)*x/sin(x)`), is refused too.
A function of a bounded oscillating argument is taken as bounded only when
it is continuous on the real line (`atan(2 + sin(x))`, not
`tan(2 + sin(x))`).

A quotient `g/sin(h)**k` or `g/cos(h)**k`, with `k` odd, `h` real and going
to an infinity, and `g` not zero and free of oscillating functions but
positive powers of the other function of `h` (`cos(h)` over `sin(h)`, which
is 1 or -1 at its zeros), has the limit `AccumBounds(-oo, oo)`: near each
zero of the sine it goes to `oo` on one side and to `-oo` on the other
(`exp(-x)/sin(x)`, which SymPy's `gruntz` gives as 0;
`x*cos(pi*x)/sin(pi*x)`). Elsewhere, and for every other function, `gruntz`
raises `PoleError`, and `limit` tries its other methods or stays
unevaluated. An argument whose limit the series does not find
(`atan2(0, x**2 - 1)` at `x = -1`) counts as one with a finite limit when it
is bounded by its form (sums and products of `atan`, `atan2`, `tanh`,
`sin`, `cos`, `erf`, `sign`, `frac` of real arguments) and of a Hardy field
(free of oscillating functions): such a function has a limit, and a bounded
one a finite limit. `lowergamma(a, z)` with `a` going to `oo` and a fixed
`z` in `[-1, 0)`, about `z**a*exp(-z)/a`, counts as an oscillating function
within powers of `a` (`subfactorial(n)/factorial(n)`, written with
`lowergamma(n + 1, -1)`, has the limit `exp(-1)`).
`factorial`, `catalan` and `beta` of a moving argument are written with
`gamma`, which has an asymptotic series. `airyai` and `airybi` at an argument going to `oo` are
rewritten with the exponential factored out, so their limits are found
(sympy/sympy#10804). The other choice would be to write the asymptotic forms
of the other functions as well; for most of them none is known in closed form.

`Max` and `Min` of expressions in the variable are replaced by the argument
which is eventually the largest or smallest one, by the signs of the
differences at the limit point (Gruntz's thesis, ch. 8). When a sign is not
known (a parameter of unknown sign), `gruntz` raises `NotImplementedError`.

A leading coefficient which is an exact zero that the series does not see
(`log(6) - log(2) - log(3)`, `atan(x) + atan(1/x) - pi/2`) is proved zero by
the structure theorem (`sympy_extras.simplify.structure.is_zero`), and the
next term of the series decides. A coefficient whose value cancels to 400
bits but which is not proved zero (`gamma(1/3)*gamma(2/3) - 2*pi/sqrt(3)`) is
refused with `ValueError`: taken as nonzero it would give a wrong limit.
A coefficient with parameters which is zero for particular values of them
only (`a - 1`) is taken as nonzero, limits being generic.

In a leading term at `x = 0` with `log(x)` written as a symbol `logx`, a
coefficient of `x**0` is a whole function of `logx`, slower terms in `logx`
included (`log(-logx - 1) - logx` for `digamma(loggamma(1/x))`, not
`-logx`). An exponential `exp(a)` with `a/logx` tending to a nonzero real `k`
as `logx` goes to `-oo` is a power of `x`: its leading term is
`x**k*exp(a - k*logx)` (`exp(exp(digamma(digamma(1/x))))` is of the order of
`1/x`). The leading term of `digamma(c*x**e)` with `e < 0` and `c` a function
of `log(x)` keeps `log(c)` when `c` is positive near 0, and is refused with
`PoleError` when its sign there is not known: `limit` then tries Gruntz's
algorithm.

`gruntz` raises `NotImplementedError` for an Order term in the variable which
is not taken at the limit point, or which does not tend to 0 there.
`O(1/x, (x, oo))` says nothing about a function near 0, and `O(1)` is any
bounded function. SymPy drops the term and returns 0 (sympy/sympy#2865).
`limit` keeps SymPy's rule for an Order alone: the limit of `O(f)` is
`O(limit(f))`.

```python
>>> from sympy_extras.core import Symbol, oo, pi, Rational
>>> from sympy_extras.functions import airybi, bernoulli, exp, factorial
>>> k = Symbol('k')
>>> limit(bernoulli(2*k)*(2*pi)**(2*k)/factorial(2*k), k, oo)
Limit((2*pi)**(2*k)*bernoulli(2*k)/factorial(2*k), k, oo, dir='-')
>>> limit(airybi(x)*x**Rational(1, 4)*exp(-2*x**Rational(3, 2)/3), x, oo)
1/sqrt(pi)
>>> from sympy_extras.functions import Max, chebyshevt, fibonacci, log, sin
>>> limit(exp(-x)*chebyshevt(x, 2), x, oo)
Limit(exp(-x)*chebyshevt(x, 2), x, oo, dir='-')
>>> limit(exp(-x) + exp(-2*x)/sin(x), x, oo)
Limit(exp(-x) + exp(-2*x)/sin(x), x, oo, dir='-')
>>> limit(fibonacci(k)**(1/k), k, oo)
GoldenRatio
>>> limit(Max(x**2, 3*x)/x**2, x, oo)
1
>>> limit(exp(x)*(log(6) - log(2) - log(3)) + 1/x, x, oo)
0

```

### A limit at a floating point number

When the expression has floating point numbers, `limit` reads them as the
exact numbers they print as (`nsimplify`), and it reads a floating point
point the same way, so that `limit(x - 0.1, x, 0.1)` is `0`; reading only
the expression gave `5.55e-18`, the difference between `1/10` and the binary
value of `0.1`. The value found is given back as a float of the precision of
the point:

```python
>>> from sympy_extras.core import Float, Symbol
>>> from sympy_extras.core.limits import limit
>>> from sympy_extras.functions import sin
>>> x = Symbol('x')
>>> limit(x - Float('0.1'), x, Float('0.1'))
0
>>> limit((x - Float('0.1'))/sin(x - Float('0.1')), x, Float('0.1'))
1.00000000000000

```

An exact point keeps the exact reading of the expression.

### Integer parts and powers of zero in limits

The limit at `oo` of an expression in an integer variable with `floor`,
`ceiling`, `frac` or `Mod` of it, which has no limit, stays unevaluated.
The bounds found for the function of a real variable are not those of the
integers: `2*floor(m/2) - m` takes the values 0 and -1, while the function
fills `[-2, 0]`, and `Mod(m, 2)` takes 0 and 1, not `[0, 2)`. `limit_seq`
gives the bounds of the terms. SymPy gives `-oo` for the first one. An
expression in which Gruntz's algorithm finds no leading term
(`besselj(0, frac(x))` at `oo`) stays unevaluated too; SymPy raises or
returns an expression in its internal variable (sympy/sympy#32055 LG6,
LG10).

`0**g` tends to 0 where the real part of `g` is positive next to the point
and to `zoo` where it is negative, the values of `0**z` (SymPy gives `nan`
from `exp(limit(g*log(0)))`). Where the real part of `g` is 0 the power is
`nan` next to the point, and so is its limit (sympy/sympy#32055 LF20).

```python
>>> from sympy_extras.core import Integer, Symbol, mod, oo
>>> from sympy_extras.functions import floor
>>> from sympy_extras.series.limitseq import limit_seq
>>> m = Symbol('m', integer=True, positive=True)
>>> limit(2*floor(m/2) - m, m, oo), limit_seq(2*floor(m/2) - m, m)
(Limit(-m + 2*floor(m/2), m, oo, dir='-'), AccumBounds(-1, 0))
>>> limit(2*floor(x/2) - x, x, oo), limit(mod(m, 2)/m, m, oo)
(AccumBounds(-2, 0), 0)
>>> limit(Integer(0)**x, x, 1), limit(Integer(0)**x, x, -1), limit(Integer(0)**x, x, 0, '-')
(0, zoo, zoo)

```

### Limits of special functions

Gruntz's algorithm needs, for each function, either the growth class of its
argument (a function which stays between two powers of it) or a form in
exponentials and helpers with asymptotic series. Here:

- A function whose growth is exponential in its argument, or which is taken
  off the rays where its asymptotic series holds, is not put in the class of
  its argument: the limit stays unevaluated. These are the Kelvin functions,
  `struvel`, the Whittaker and parabolic cylinder functions, `besseli` and
  `besselk` of complex arguments, `Shi`, `Chi`, `expint` and others when no
  form below applies, and the Bessel, Hankel, Airy, Struve H, Anger-Weber,
  sine/cosine and Fresnel integrals at an argument going to a complex
  infinity. SymPy's rule put them in that class, and the limits of
  `ber(0, x)*sqrt(x)*exp(-x/sqrt(2))`, which oscillates, and of
  `whitm(0, 1/2, x)*exp(-x/2)`, which is 1, were 0 (SymPy returns 0 for
  `Shi(x)*x*exp(-x)`, whose limit is 1/2).
- At infinity the forms are: `uppergamma(a, z)`, `expint(nu, z)` and, for a
  positive `a`, `lowergamma(a, z)` through the series of `z**(1 - a)*exp(z)*
  uppergamma(a, z)` (DLMF 8.11.2); `Shi` and `Chi` through `Ei` (`Chi(-oo)` is
  `oo`, its real part); `struveh` and `struvel` of rational order through
  `bessely` and `besseli` and the series of DLMF 11.6.1-2; `zeta(s, a)`,
  `dirichlet_eta(s)`, `lerchphi(z, s, a)` and `polylog(s, z)` as `s` goes to
  `oo`, for a positive constant `a` and a constant `z` with `|z| <= 1` or real
  `z <= 1`, through their first terms `a**(-s) + z*(a + 1)**(-s)`; and
  `polylog(n, z)` for a positive integer `n` and real `z` going to `-oo`, by
  the inversion formula (a polynomial in `log(-z)`). The zeta functions of an
  order going to infinity otherwise stay unevaluated.
- `Abs`, `re` and `im` of a function whose conjugate is known are written
  with the conjugate (`Abs(gamma(I*x))**2 = gamma(I*x)*gamma(-I*x)`), and
  Stirling's series of `loggamma` and the series of `polygamma` are used
  along every ray off the negative real axis (`digamma(I*x) - log(x)` tends
  to `I*pi/2`).
- When the algorithm cannot tell the sign of a complex exponent but the
  modulus of the expression goes to 0, the limit is 0 (`gamma(I*x)` at `oo`;
  it was `gamma(oo*I)`). Terms whose modulus goes to 0 are dropped likewise.
- `erf(z)` and `erfc(z)` along a ray `z = c*x` with `|arg(c)| <= pi/4` tend to
  1 and 0, along the opposite rays to -1 and 2 (DLMF 7.12.1); along the other
  rays they grow and the limit stays unevaluated.
- `airyai(w)` and `airyaiprime(w)` along a ray `w = c*v`, `v` real going to
  `oo`, `0 < |arg(c)| = theta < pi`, behave as `exp(-2*w**(3/2)/3)` (DLMF
  9.7.5, 9.7.6): for `theta < pi/3` the modulus goes to 0 and the limit is 0;
  for `pi/3 < theta < pi` it goes to infinity while the phase turns, and the
  limit is `zoo`, as that of `exp(I*x)*exp(x)` (known bugs, batch 31:
  `airyai(I*x)` at `oo` stayed unevaluated). On the rays `theta = pi/3`
  and `2*pi/3` (where the phase stops turning), and for `airybi`, the limit
  stays unevaluated.
- In a result, a product `gamma(u)*gamma(v)` of complex constants with `u + v`
  an integer is replaced by the reflection formula: the limit of the product
  of `1 + 1/k**2` is `sinh(pi)/pi`, not `1/(gamma(1 - I)*gamma(1 + I))`. The
  gamma functions of real arguments are left as they are.

```python
>>> from sympy_extras.core import I
>>> from sympy_extras.functions import Shi, erf, gamma, polylog, log, zeta
>>> limit(zeta(x, Rational(1, 4))/4**x, x, oo)
1
>>> limit(polylog(2, -x) + log(x)**2/2, x, oo)
-pi**2/6
>>> limit(Shi(x)*x*exp(-x), x, oo)
1/2
>>> limit(gamma(I*x), x, oo), limit(erf((1 + I)*x), x, oo)
(0, 1)
>>> from sympy_extras.functions import airyai
>>> limit(airyai(I*x), x, oo), limit(airyai((1 + I)*x), x, oo)
(zoo, 0)

```

### Rounding noise and signs of numbers in limits

A limit of special functions at infinity found by Gruntz's algorithm is
checked numerically at points on the way (`series/branchcuts.py`,
`contradicted`) and refused when the values disagree. At 160 bits the
values of `erf(z) - 1` for a large `z` are `1 - 1`, rounding noise, which
contradicted the right value `0` of `x*exp(x**2)*(erf(sqrt(2)*x*exp(I*pi/8))
- 1)` at `oo` (batch 40, task B40I). The values at the points are now
computed again at 400 bits: when they change by more than a millionth of
their size they are noise, and they contradict nothing. When the
algorithm stops at the sign of a number it cannot decide for a variable
without assumptions (`1 - 2*(-1)**(1/4)`, which SymPy's `gruntz` does not
decide either), the limit is computed again for a variable with the sign
of the direction (positive at `oo`), which is the same limit.

```python
>>> from sympy_extras.core import I, Symbol, oo, pi, sqrt
>>> from sympy_extras.core.limits import limit
>>> from sympy_extras.functions import erf, exp
>>> x = Symbol('x')
>>> limit(x*exp(x**2)*(erf(sqrt(2)*x*exp(I*pi/8)) - 1), x, oo)
0

```

### Oscillating powers beside a dominant term

`x**sin(x)` has no limit at `oo` (its values accumulate on `[0, oo]`).
In a sum `c*B**h + rest`, with `h` oscillating between two numbers `h0 <
h1` (`limit(h)` an `AccumBounds`) and `B` going to `oo`, the power lies
between `B**h0` and `B**h1`: when `rest + c*B**h0` and `rest + c*B**h1`
(the bounds in the order of the sign of `c`) have the same limit, or the
lower one goes to `oo` or the upper one to `-oo`, that is the limit
(batch 40, task B40I; it was unevaluated). When `B` goes to `-oo` the
power is complex, and only a `rest` going to an infinity which dominates
`|B|**max(|h0|, |h1|)` decides it. Otherwise the limit stays unevaluated
(`x**sin(x) - x`, whose values accumulate on `[-oo, 0]`).

```python
>>> from sympy_extras.functions import sin
>>> limit(x**sin(x) + x, x, oo), limit(x**sin(x) - x**2, x, -oo)
(oo, -oo)
>>> limit(x**sin(x) - x, x, oo)
Limit(-x + x**sin(x), x, oo, dir='-')

```

### Asymptotic expansions of special functions

The expansions at infinity of the gamma, error, exponential-integral, zeta
and beta families (`sympy_extras.functions._asymptotic_rules`, series round
task AS1) are given along every ray where they hold, and the choices which
Poincaré's definition leaves open are made as follows.

- The constants which are exponentially small next to the other terms in a
  sector are those of the exponentially improved expansions (Berry's
  smoothing of the Stokes phenomenon: half the jump on a Stokes line). They
  are exact where a function is real or imaginary: `erfi(x)` at `oo` has no
  constant term (SymPy has `-I`, the constant of the sector above the real
  axis, whose real part is wrong for a real `x`); `erfc(I*x)` has 1, its real
  part; `Ei(z)` has `I*pi*sign(im(z))` off the real axis. The alternative,
  SymPy's constant of one side, is not wrong to Poincaré but gives a complex
  value to a real function.
- On the negative axis `gamma(z)` is `pi/(sin(pi*z)*gamma(1 - z))` with
  Stirling's series of `1/gamma(1 - z)` and the factor `1/sin(pi*z)` kept
  whole, since it has the poles; `polygamma(m, z)` keeps the derivative of
  `pi*cot(pi*z)` likewise (DLMF 5.5.3, 5.15.6), and `loggamma(z)` beside the
  axis (`z = -x + I`) the bounded oscillating term `-log(1 - exp(2*pi*I*z))`
  (`exp(-2*pi*I*z)` below the axis). On the axis itself `loggamma` has no
  expansion, and `digamma(-1/x)` no leading term (it was `-log(x)`):
  `PoleError`.
- On a branch cut a function takes the value of one side (from above for
  `loggamma`, `expint`, `uppergamma`, `lowergamma`, `Ci`, `Chi`, `zeta(s, a)`
  with `a < 0`; from below for `polylog(s, z)` and `lerchphi(z, s, a)` with
  `z > 1`, as mpmath; the mean of both, which is real, for `Ei` on the
  negative axis and `li` on `(0, 1)`). A series at a point of the cut follows
  the side from which the argument comes: from the other side it is the
  conjugate of the series of the conjugate argument (Schwarz's reflection,
  the other parameters real), and `Ei` and `li` add the half jump `+-I*pi`.
  The alternative, the Taylor series through the value on the cut, is the
  one of the wrong side (it was the result before).
- `polylog(m, z)` at infinity, for a positive integer `m`, is the polynomial
  in the principal `log(-z)` of the inversion formula, which gives the value
  from below on the cut `z > 1`, that of the function there. Other orders
  stay unexpanded.
- `li(z)` at `oo` is on the scale of `log(z)`: `z/log(z)*(1 + 1/log(z) + ...)`.
  The series of `li(z)` at 0 stays unexpanded (a standing decision).

```python
>>> from sympy_extras.core import I, Symbol, oo
>>> from sympy_extras.functions import Ei, erfi, polylog
>>> x = Symbol('x')
>>> erfi(x).series(x, oo, 3)
(1/x + O(x**(-3), (x, oo)))*exp(x**2)/sqrt(pi)
>>> Ei(-1 + I*x).series(x, 0, 2)
I*pi + Ei(-1) - I*x*exp(-1) + O(x**2)
>>> polylog(2, 2 - I*x).series(x, 0, 2)
-I*pi*log(2) + pi**2/4 - I*x*polylog(1, 2)/2 + O(x**2)

```

### Matrices are generic

`rank`, `rref`, `linear_solve`, the decompositions and the eigenvalues give
the answer which holds where no pivot vanishes. Their return types (an
integer, a matrix) have no place for cases. `parametric_cases` gives the pairs
of conditions and answers ([matrices.md](matrices.md)).

```python
>>> from sympy_extras.matrices import ExprMatrix
>>> from sympy_extras.matrices.parametric import parametric_cases
>>> M = ExprMatrix.from_rows([[a, 1], [1, a]])
>>> M.rank(), parametric_cases(M, 'rank')
(2, [(Eq(a, -1), 1), (Eq(a, 1), 1), (Ne(a, -1) & Ne(a, 1), 2)])

```

The same holds for `is_diagonalizable` and `diagonalize`: a Jordan block
`[[1, a], [0, 1]]` is not diagonalisable for the generic `a`, and it is at
`a = 0`.

```python
>>> parametric_cases(ExprMatrix.from_rows([[1, a], [0, 1]]), 'is_diagonalizable')
[(Eq(a, 0), True), (Ne(a, 0), False)]

```

### Functions and constants in the eigenvalues

The eigenvalues of a matrix whose entries have functions of one argument
(or of its integer multiples) are computed on rational functions of
`tan(h/2)` (sines, cosines, tangents) or of `exp(h)` (exponentials,
hyperbolic functions), `h` the smallest common argument, and written back
with `cos(h)`, `sin(h)` and `exp(h)`: the arguments of the answer are not
always those of the input, and hyperbolic functions come back as
exponentials. The sines and cosines of arguments which differ by a
constant (`sin(t)`, `sin(t + 1)`) are related through the values of the
functions at that constant and are refused. `pi` and `E` are
transcendental, so that a matrix with one of them is one of symbols; the
two together are taken to be algebraically independent, as Schanuel's
conjecture says (`settings.assume_schanuel`, on by default; off, the
eigenvalues of a matrix with both are refused). Other constants
(`EulerGamma`, `Catalan`) are refused.

```python
>>> from sympy_extras.functions import cos, sin
>>> t = Symbol('t')
>>> ExprMatrix.from_rows([[cos(2*t), sin(t)], [-sin(t), cos(2*t)]]).eigenvals()
{-I*sin(t) + 2*cos(t)**2 - 1: 1, I*sin(t) + 2*cos(t)**2 - 1: 1}

```

### Polynomial division is generic

`div`, `quo`, `rem`, `reduced` and `groebner` with parameters in the
coefficients compute over the fraction field of the parameters, as SymPy's:
the answer holds where no leading coefficient they divide by vanishes (at
`a = 0` the quotient of `x**2` by `a*x + 1` is `x**2`, not `x/a - 1/a**2`).
Over `ZZ[a]` and `QQ[a]` the quotients and the remainder go back to the ring
when every coefficient is in it, and the Gröbner basis is cleared of
denominators as SymPy's `clear_denoms` does (primitive over `ZZ[a]`, the
least common multiple of the denominators made monic over `QQ[a]`), so it is
fraction-free where SymPy's is. `cases=True` gives the pairs of conditions
and answers (the last one is the generic answer): the computation is run
again where a factor of a divisor or of a tested coefficient vanishes, and a
case is kept where its answer is not the generic one substituted. Where a
divisor becomes the zero polynomial there is no case (the division is not
defined there); a factor whose zeros are not written in radicals stays in the
generic condition as `Ne(f, 0)` without a case. `reduced(0, G)` gives a zero
quotient for every divisor (SymPy gives an empty list of quotients), and
`div`, `reduced` and `GroebnerBasis.reduce` give expressions also for `Poly`
arguments (SymPy's give `Poly` then; the method `Poly.div` gives
polynomials): one return type each.

```python
>>> from sympy_extras.polys.polytools import div, groebner
>>> div(x**2, a*x + 1, x)
(x/a - 1/a**2, a**(-2))
>>> div(x**2, a*x + 1, x, cases=True)
[(Eq(a, 0), (x**2, 0)), (Ne(a, 0), (x/a - 1/a**2, a**(-2)))]
>>> groebner([a*x**2 + y, x*y - a], x, y)
GroebnerBasis([a**2*x + y**2, a**3 + y**3], x, y, domain='ZZ[a]', order='lex')
>>> for case in groebner([a*x**2 + y, x*y - a], x, y, cases=True):
...     print(case)
(Eq(a, 0), GroebnerBasis([y], x, y, domain='ZZ', order='lex'))
(Ne(a, 0), GroebnerBasis([a**2*x + y**2, a**3 + y**3], x, y, domain='ZZ[a]', order='lex'))

```

### The limit of partial sums

The limit of a sum whose upper limit is the variable is the value of the
series. Where the series is known to converge under a condition only (a
geometric series in a parameter of unknown size), the other case is the
limit, unevaluated: a sum which diverges has no limit to give
(sympy/sympy#6491).

```python
>>> from sympy_extras.concrete.expr_with_limits import Sum
>>> r = Symbol('r', positive=True)
>>> limit(Sum(1/(1 + r)**k, (k, 1, n)), n, oo).cancel()
1/r

```

### Bounds of a sequence without a limit

`limit_seq` gives `AccumBounds(a, b)` when the terms have no limit. The terms
are the values of a function at the integers, and the bounds of the limit of
that function are not always theirs: `sin(pi*sqrt(n**2 + 1))` tends to 0 (it
is `(-1)**n*sin(pi*(sqrt(n**2 + 1) - n))`), `n*sin(2*pi*E*n!)` tends to
`2*pi` (`E*n!` is an integer plus `1/(n + 1) + 1/((n + 1)*(n + 2)) + ...`),
`frac(n/2)` takes the values 0 and 1/2 only. Here the bounds of the function
are taken only when every trigonometric function, `floor`, `ceiling` and
`frac` of `n` has values dense modulo its period at the integers: an
argument with a coefficient of a power of `n` which is no rational multiple
of the period, by Weyl's theorem (a symbol, and a number whose rationality is
not known as `E/pi`, counts as irrational), or an argument which tends to
infinity with steps tending to 0 (`sqrt(n)`, `log(n)`). A rational multiple
of `pi`, with a remainder of lower growth, and `floor`, `ceiling`, `frac` of
rational multiples of `n` are split into the classes of `n` modulo their
period; `sin` and `cos` of `pi` times `E`, `exp(-1)`, `sinh(1)`, `cosh(1)`,
`sin(1)` or `cos(1)` (and their rational combinations) times a factorial by
the integer part of the series and its tail. Other arguments give `None`:
the values of `2**n` and `n!` modulo `2*pi` are not known. SymPy returns the
bounds of the function. For dense oscillations the bounds come from the
arithmetic of the bounds and may be wider than those of the terms, as for
functions.

```python
>>> from sympy_extras.core import E, pi, sqrt
>>> from sympy_extras.functions import factorial, frac, sin
>>> from sympy_extras.series.limitseq import limit_seq
>>> m = Symbol('m', integer=True, positive=True)
>>> limit_seq(sin(pi*sqrt(m**2 + 1)), m), limit_seq(frac(m/2), m)
(0, AccumBounds(0, 1/2))
>>> limit_seq(m*sin(2*pi*E*factorial(m)), m), limit_seq(sin(2**m), m) is None
(2*pi, True)
>>> limit_seq(sin(m**2), m)
AccumBounds(-1, 1)

```

### Combinatorial numbers in limits of sequences

`limit_seq` writes the Lucas, Genocchi and Bernoulli numbers of the index
in exact forms (Binet's formula; `bernoulli(2*m)` with `zeta(2*m)`), and
replaces the Euler, Andre, Bell, tribonacci and partition numbers by
asymptotic equivalents where they are factors of a product, or bases of
powers with bounded exponents: there the quotient of the two expressions
tends to 1. In a sum an equivalent says nothing of the difference, and the
limit is not found. `limit`, for a function of a real variable, keeps these
numbers unevaluated ([above](#limits-of-functions-of-unknown-growth)). In
the same way a product up to `n` without a closed form, which is a factor,
is replaced by the infinite product when that converges to a number other
than 0 (positive factors, `f(k) - 1` of one sign with a convergent sum): the
limit is then that unevaluated product.

Bell numbers whose indices differ by integers are first written with one of
them, `bell(m + j) ~ bell(m)*(m/W(m))**j` with Lambert's function `W`
(the derivative of the logarithm of the equivalent of Moser and Wyman is
`log(m) - log(W(m)) + O(1/m) = W(m) + O(1/m)`), again only where they are
factors: the quotient `bell(n + 1)/bell(n)` is `n/W(n)`, whose limit `oo`
comes at once, where the quotient of the two equivalents took 50 s to give
nothing (known bugs, batch 31).

```python
>>> from sympy_extras.functions import bell, bernoulli, euler
>>> limit_seq(bernoulli(2*m)*(2*pi)**(2*m)/(factorial(2*m)*(-1)**(m + 1)), m)
2
>>> limit_seq(euler(2*m + 2)/(euler(2*m)*m**2), m), limit_seq(bell(m)/factorial(m), m)
(-16/pi**2, 0)
>>> limit_seq(bell(m + 1)/bell(m), m), limit_seq(bell(m - 1)*bell(m + 1)/bell(m)**2, m)
(oo, 1)

```

### Constants of the expansions of sums and products

`sum_expansion` (and `limit_seq` on sums up to `n` of a summand free of `n`)
gives the constant of the Euler–Maclaurin expansion exactly: values of
`zeta` and Stieltjes constants, `log(2*pi)/2` for `zeta'(0)`, and at the
negative even integers `zeta'(-2*j)` by `zeta(2*j + 1)`; other derivatives of
`zeta` are written `Subs(Derivative(zeta(s), s), s, a)` (`1/12 -
zeta'(-1)` is the logarithm of Glaisher's constant, which the core does not
have as a constant), and the sum of the summand less its divergent part,
when the summation finds no closed form, is left as an unevaluated sum
`Sum(g, (k, a, oo))`, which converges. The alternative, numerical constants,
would lose the exactness of the other terms; a new named constant would
be known to nothing else in the library.

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.concrete.expr_with_limits import Sum
>>> from sympy_extras.functions import log
>>> from sympy_extras.series.eulermaclaurin import sum_expansion
>>> from sympy_extras.series.limitseq import limit_seq
>>> j, N = Symbol('j', integer=True, positive=True), Symbol('N', integer=True, positive=True)
>>> from sympy_extras.core import Rational
>>> limit_seq(Sum(j*log(j), (j, 1, N)) - (N**2/2 + N/2 + Rational(1, 12))*log(N) + N**2/4, N)
1/12 - Subs(Derivative(zeta(s), s), s, -1)
>>> sum_expansion(log(j)/j, j, 1, N, 1).as_expr()
log(N)/(2*N) + stieltjes(1) + log(N)**2/2 + O(1/N, (N, oo))

```

### Coefficients of generating functions

`coefficient_asymptotic(f, x, n)` gives the contributions of dominant poles
exactly (a polynomial in `n` times `rho**n` for each) and the remainder as
the order of the next singularities, `O((1/r2)**n*n**c)`; a rational
function whose poles are all dominant has no remainder. At a branch point
it gives `C*rho**n*n**beta*(1 + c_1/n + ... + O(n**(-order)))`, the
quotients `c_k` in the number field of the singularity; with logarithms the
terms are not divided by the first. Functions with roots or logarithms are
refused when a candidate singularity off the real axis lies on the circle
of convergence or inside it (where the cut of the principal branch would
have to be followed), and when the vanishing of a coefficient is not
decided: the alternative, numerical tests, is what makes such expansions
wrong.

```python
>>> from sympy_extras.core import sqrt
>>> from sympy_extras.series.singularityanalysis import coefficient_asymptotic
>>> t = Symbol('t')
>>> coefficient_asymptotic(1/(1 - t**2), t, N)
(-1)**N/2 + 1/2
>>> coefficient_asymptotic(1/sqrt(1 - 4*t), t, N, 1)
4**N*(1 + O(1/N, (N, oo)))/(sqrt(pi)*sqrt(N))

```

### Limits of recursive sequences

`limit_seq` of a `RecursiveSeq` `a(n) = f(a(n - 1))` gives a fixed point
`L` of `f` only with a proof: `|f'| < 1` on an interval around `L`, bounded
by the interval arithmetic of the core, and terms which enter it, enclosed
in rational intervals. A fixed point without a closed form (that of
`cos`), a repelling one and a sequence which does not settle give `None`,
not a numerical value: a sequence of order two or more, or with `n` in its
recurrence, is not taken either.

```python
>>> from sympy_extras.core.function import Function
>>> from sympy_extras.series.sequences import RecursiveSeq
>>> u = Function('u')
>>> limit_seq(RecursiveSeq(1 + 1/u(N - 1), u(N), N, [1]))
1/2 + sqrt(5)/2
>>> limit_seq(RecursiveSeq(1 - u(N - 1), u(N), N, [0])) is None
True

```

## Recurrences and sums

### The first values of a recurrence

The recurrences of `rsolve_linear` hold for `n >= 0` as they are written.
`y(n + 1) = 1` says nothing about `y(0)`, which is free: with `y(0) = 5` the
solution is 5 at `n = 0` and 1 afterwards. The equation is not shifted to
`y(n) = 1`, which would contradict the initial value.

### Interlaced solutions of a recurrence

`rsolve_liouvillian` and `rsolve_linear` write a solution made of `m`
interlaced hypergeometric sequences (Hendriks and Singer's Liouvillian
solutions: `y(n + 2) = (n + 1)*y(n)`, the double factorials) as a sum over
the classes `j` modulo `m` of the indicator of the class (`((-1)**n +
1)/2`, `((-1)**(n - 1) + 1)/2`, `(2*cos(2*pi*n/3) + 1)/3`) times a product
of rising factorials of length `(n - n_j)/m`, `n_j` the first index of the
class from which the solution holds. Its values at the integers are exact:
the textbook form `omega**(l*n)*2**(n/2)*gamma(n/2 + 1/2)` has values which
are quotients of `gamma(1/2)`, `gamma(1/3)`, ... that are left uncancelled.
The expression is meant for integer `n` only. The basis is in reduced
echelon form in the values at the first index of each class, so that the
solutions mostly live on one class each. With a parameter, powers such as
`(2*a)**(n/2)` are principal powers: at an integer `n` of the class they are
integer powers.

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.solvers.recurr import rsolve_liouvillian
>>> n = Symbol('n')
>>> rsolve_liouvillian([-(n + 1), 0, 1], n)
[2**(n/2)*((-1)**n/2 + 1/2)*RisingFactorial(1/2, n/2), 2**(n/2 - 1/2)*((-1)**(n - 1)/2 + 1/2)*factorial(n/2 - 1/2)]

```

### Complex hypergeometric solutions of a rational recurrence

The hypergeometric solutions of a recurrence with rational coefficients
are searched over `QQ`, and again over `QQ(sqrt(D))` when they are fewer
than the order and the first or the last coefficient has irreducible
quadratic factors of discriminant `D` (one field: the factors with
different discriminants are not combined). The solutions may then have
complex or irrational coefficients although the sequence is rational:
`y(n + 2) - (2*n + 1)*y(n + 1) + (n**2 + 1)*y(n) = 0` has the basis
`RisingFactorial(I, n)`, `RisingFactorial(-I, n)`, and its solution with
rational first values is a combination of them with complex constants.

### Particular solutions for a d'Alembertian right-hand side

For a right-hand side made of harmonic numbers or indefinite sums of
hypergeometric terms, `rsolve_linear` returns the particular solution as
the nested sums of the d'Alembertian solution of the composed operator.
Without parameters, the innermost sums are put in closed form one at a
time when the summation finds one (`Sum(harmonic(k), (k, 0, n - 1))` for
`y(n + 1) - y(n) = harmonic(n)` with `y(0) = 0`, not the closed form
`n*harmonic(n) - n`, which the summation does not find); with parameters
the nested sums stay, as a closed form may be wrong at isolated values of
the parameters.

### Free values of a nonlinear recurrence

`rsolve` solves the nonlinear recurrences by the methods of
`solvers/nonlinear_recurrences.py`, in this order: periodic autonomous
recurrences, multiplicative ones, Riccati ones, autonomous maps conjugate to
powers or Chebyshev polynomials. Without initial values the free values are
the constants `C0, C1, ...`: the values `y(0), ..., y(m - 1)`, and for a
system of linear recurrences the values of its lower shifts in the order of
the functions. A value given at an index `m` or above gives `None` (it would
have to be solved for). A recurrence whose least shift is above `y(n)` is not
solved, as `y(0)` would be free in a different sense (see above).

- **Periodic solutions** are written `Piecewise((y(0), Eq(Mod(n, p), 0)),
  ..., (y(p - 1), True))`, also when another method would give a closed form
  (`y(n + 1) = 1/y(n)` is `C0**((-1)**n)` as a multiplicative recurrence, and
  a Möbius map of order 3 a quotient of powers of cube roots of unity).
- **No logarithm is taken**: a multiplicative recurrence `y(n + m) =
  c(n)*y(n)**e_0*...` with integer exponents is solved as
  `y(0)**E_0(n)*...*C(n)` with integer exponents, so the values may be
  negative or complex. With other rational exponents the powers are the
  principal ones, and the solution is returned only when it is right: at
  the first order with `|e| < 1` and the factors of `c(n)` positive (the
  argument of `y(n)` stays in `(-pi, pi]`, so `y(n + 1) = sqrt(y(n))` is
  `C0**(2**(-n))` for every complex `C0`), or when the initial values given
  are positive numbers; `y(n + 1) = y(n)**(3/2)` without initial values gives
  `None`. A factor of `c(n)` which is no power of a constant base is
  written as a `Product` of its powers.
- **Riccati recurrences** with a solution `p` free of `n` are solved through
  `y = p + 1/v`; when the substitution fails at an integer `n >= 0` (a zero of
  `a*d - b*c`, or of `c` for the second order linearisation) the solution
  starts after it and the first values are cases `Eq(n, k)`: `y(n + 1) =
  (n*y(n) + 1)/(y(n) + n)` is `C0`, `1/C0`, then 1.
- **The iterates of a map conjugate to a Chebyshev polynomial** are written
  with a cosine, `2*cos(k**n*acos(w/2))`, when the conjugate initial value
  `w` is a real number in `[-2, 2]`, and with the powers `t**(k**n) +
  t**(-k**n)`, `t + 1/t = w`, otherwise; both are right for every value.
  An initial value at which the closed form is undefined though the
  sequence is (a fixed point or a 2-cycle which the conjugacy sends to
  infinity) gets a case `Eq(C0, value)`; isolated values of the parameters
  at which the closed form fails or the map degenerates (Newton's map
  `(y**2 + a)/(2*y)` at `a = 0`) get cases too.

```python
>>> from sympy_extras.core import Eq, Function, Rational, Symbol, sqrt
>>> from sympy_extras.solvers.rsolve import rsolve
>>> index = Symbol('n')
>>> seq = Function('y')
>>> rsolve(Eq(seq(index + 1), 3*seq(index)**2), seq(index), {seq(0): 2})
2**(2**n)*3**(2**n - 1)
>>> rsolve(Eq(seq(index + 1), (2*seq(index) + 1)/(seq(index) + 2)), seq(index))
(3**n*C0 + 3**n + C0 - 1)/(3**n*C0 + 3**n - C0 + 1)
>>> rsolve(Eq(seq(index + 1), -1/(seq(index) + 1)), seq(index))
Piecewise((C0, Eq(Mod(n, 3), 0)), (-1/(C0 + 1), Eq(Mod(n, 3), 1)), ((-C0 - 1)/C0, True))
>>> rsolve(Eq(seq(index + 1), sqrt(seq(index))), seq(index))
C0**(2**(-n))
>>> rsolve(Eq(seq(index + 1), seq(index)**Rational(3, 2)), seq(index)) is None
True
>>> rsolve(Eq(seq(index + 1), 2*seq(index)**2 - 1), seq(index), [Rational(1, 2)])
cos(2**n*pi/3)
>>> rsolve(Eq(seq(index + 1), 2*seq(index)**2 - 1), seq(index), [2])
(2 - sqrt(3))**(2**n)/2 + (sqrt(3) + 2)**(2**n)/2

```

### Recurrences in `n` and `c**n`

A linear recurrence whose coefficients are rational in `n` and in the powers
`c**(j*n + k)` of one base `c` is solved in the field of the rational
functions of `n` and `c**n` (`sympy_extras.solvers.qrecurr`). Where the
leading coefficient vanishes at an index for some values of the parameters,
the cases follow the rule of the isolated values for the indices `0, ...,
d` (`d` the order): `n + c**n` vanishes at `n = 1` for `c = -1`, which gets
a case of its own. The same coefficient vanishes at `n = m` for every root
of `c**m = -m`, an infinite family of values (`c = -3**(1/3)` at `n = 3`):
those get no case, and the general formula, a product with a zero factor in
its denominator there, is undefined at them rather than wrong. Only the
solutions which the algorithms find are given: in the pure case (no `n`
outside `c**n`) the rational and the q-hypergeometric solutions whose
factors are irreducible over the parameters or have roots in radicals; in
the mixed case, the rational solutions (with a search bound on the degree in
`n` when Karr's bound does not apply) and the d'Alembertian solutions built
on them. When they do not span the solutions, the answer is `None`.

```python
>>> c = Symbol('c')
>>> rsolve(Eq((index + c**index)*seq(index + 1), seq(index)), seq(index))
Piecewise((0, (Eq(c, -1) & Eq(n, 0)) | (Eq(c, -1) & Eq(n, 1))), (C0/Product((-1)**k + k, (k, 2, n - 1)), Eq(c, -1)), (C0/Product(c**k + k, (k, 0, n - 1)), True))
>>> rsolve(Eq(seq(index + 1), (1 - c**(index + 1))*seq(index)), seq(index), {seq(0): 1})
QPochhammer(c, c, n)

```

### Parameters at which a first value of a recurrence is free

Where a parameter makes the leading coefficient of a linear recurrence with
coefficients polynomial in `n` vanish at one of the indices `0, ..., d` (`d`
the order), a value of the sequence is free and the generic solution is no
longer general: these values get cases of their own (sympy/sympy#32025, as
for the recurrences in `n` and `c**n` above). The zeros at the later indices
form an infinite family (`n + m` vanishes at `n = k` for `m = -k`, every
integer `k`), which no list of cases covers: there the generic solution
still satisfies the recurrence, but a value after the zero is free.
Substitute the value of the parameter to get the general solution there.
Below, `(n + m)*(y(n + 1) - y(n) - 1) = 0` leaves `y(0)` free at `m = 0`
and `y(2)` at `m = -1` (the equation at `n = 1` is `0 = 0`).

```python
>>> from sympy_extras.solvers.recurr import rsolve_linear
>>> m = Symbol('m')
>>> rsolve_linear(-(index + m)*seq(index) + (index + m)*seq(index + 1) - (index + m), seq(index))
Piecewise((C1 - 1, Eq(m, -1) & Eq(n, 0)), (C1, (Eq(m, -1) & Eq(n, 1)) | (Eq(m, 0) & Eq(n, 0))), (C0 + n, True))

```

### Floats in recurrences

A float in a recurrence is the rational number it stores, as in `apart`
(below), the matrices and `solve`: `rsolve`, `rsolve_linear` and the
functions on the lists of coefficients (`rsolve_polynomial`,
`rsolve_hypergeometric`, ...) solve the recurrence of these rational
numbers and write the numbers of the solution back as floats of the
largest precision of the input (sympy/sympy#32025: SymPy raises or misses
the solutions, as its integer roots of polynomials with float coefficients
are floats). A float such as `0.1`, whose rational number has a large
denominator, gives large numbers in the intermediate steps; `nsimplify`
the input to solve with the decimal fractions instead.

```python
>>> from sympy_extras.core import Float
>>> rsolve(seq(index + 1) - seq(index) - Float(0.5), seq(index))
C0 + 0.5*n

```

### Systems of linear recurrences

`rsolve_system` (`rsolve_linear_system`) takes the equations to hold for
`n >= 0` as they are written (a negative least shift in an equation moves its
index up). The free values are the values `y_j(0), ..., y_j(t_j - 1)` below
the highest shift `t_j` of each function, in the order of the functions,
which no constraint of the system determines: a singular leading matrix
(`x(n + 1) + y(n + 1)` given twice) is made regular by the shuffle
algorithm, and the combination without highest shifts, `y(n) = 2*x(n)` below,
holds at `n = 0` as well, so that `y(0)` is not free and the constant is
`C0 = x(0)`. The constant of a free value is named by its position in that
list (`C0, C1, C2` for `y(0), y(1), z(0)` when `y` has the highest shift 2
and `z` 1), so that the names skip the values which the constraints
determine. Initial values may be given at any index. Where the parameters
change the structure of the system (the leading matrix singular at `a = 0`
below) the system is solved again, a case of every component; when it is
not solved there, the answer is `None` rather than a generic answer which
may be wrong at that value. A leading matrix singular at a nonnegative
integer index (`n*x(n + 1) = ...`) gives `None`.

```python
>>> from sympy_extras.core import Eq, Function, Symbol
>>> from sympy_extras.solvers.rsolve import rsolve_system
>>> index, a = Symbol('n'), Symbol('a')
>>> u, v = Function('x'), Function('y')
>>> s = rsolve_system([Eq(u(index + 1) + v(index + 1), u(index)), Eq(2*u(index + 1) + 2*v(index + 1), v(index))],
...                   [u(index), v(index)])
>>> s[u(index)], s[v(index)]
(3**(1 - n)*C0/3, 2*C0/3**n)
>>> rsolve_system([Eq(a*u(index + 1), u(index) + v(index)), Eq(v(index + 1), v(index))], [u(index), v(index)],
...               {v(0): 1})[u(index)]
Piecewise((-1, Eq(a, 0)), (n + C0, Eq(a, 1)), ((a*C0 - C0 - 1)*(1/a)**n/(a - 1) + 1/(a - 1), True))

```

### Recurrences in two indices

`rsolve_bivariate` (and `rsolve` for a function of two indices) takes a
recurrence with constant coefficients to hold for `n, k >= 0` as it is
written (negative least shifts move the indices up), and requires the
highest shifts in both indices to be those of one term, so that `a(n, k)`
is determined by the rows `a(i, k)`, `i < r`, and the columns `a(n, j)`,
`j < s`, given in the boundary values. The answer holds for `n, k >= 0`
only: it is written with the generalised binomial coefficient, zero for a
negative lower index, and with finite sums from 0 to an upper limit which
may be negative for small `k` (Karr's convention, the terms there zero).
Coefficients or boundary values with parameters are not handled (`None`),
as their cases would not be found.

```python
>>> from sympy_extras.functions import KroneckerDelta
>>> from sympy_extras.solvers.rsolve import rsolve
>>> k = Symbol('k')
>>> pascal = Function('a')
>>> rsolve(Eq(pascal(index + 1, k + 1), pascal(index, k) + pascal(index, k + 1)), pascal(index, k),
...        {pascal(index, 0): 1, pascal(0, k): KroneckerDelta(k, 0)})
binomial(n, k)

```

### Holonomic sequences

A `HolonomicSequence` (`solvers/holonomic_sequences.py`) is a recurrence
`p_0(n)*a(n) + ... + p_r(n)*a(n + r) = 0` with polynomial coefficients
holding for `n >= start`, as for `rsolve_linear`: the values before `start`
are free, and so is `a(m + r)` when `p_r(m) = 0`. The representation keeps
the least number of initial values which determine the sequence (the values
up to the last such zero included); more values are checked against the
recurrence and dropped, fewer raise `ValueError`. Closure operations return
recurrences which hold from the larger of the two starts on, past the
integer zeros of the leading coefficients, with a common factor of the
coefficients removed where the terms allow it.

The differential equation of the generating function is inhomogeneous by
default, `sum Q_k(x)*f^(k)(x) = g(x)` with `g` a polynomial from the first
terms (gfun's `rectodiffeq`); `homogeneous=True` gives `(g*D - g')` times it.

A guessed recurrence (`guess_holonomic_sequence`) is a conjecture: it is
found on the first terms and checked on the remaining ones (at least two,
by default a fifth of them), and `None` is returned when it fails. Closure
operations and `minimized` are proved (linear algebra over `QQ(n)`, the
initial values checked), not guessed.

The asymptotic estimate is written `C*factorial(n)**mu*rho**n*n**alpha`, not
with `gamma(n)` or `n**(mu*n)*exp(-mu*n)`. `asymptotic_estimate` returns
`None` unless the leading term is proved for the given sequence: for a
recurrence of order one (where `C` is exact), or when the Newton polygon is
one edge of integer slope with simple characteristic roots and a single real
root of largest modulus, or a recurrence of order two with two such edges,
and an exact cone certificate shows that the sequence has a nonzero
component on the dominant solution; `C` is then known by its sign only.
`formal_solutions` gives the leading terms of the formal solutions, with no
claim about a particular sequence.

```python
>>> from fractions import Fraction
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.solvers.holonomic_sequences import HolonomicSequence
>>> n = Symbol('n')
>>> HolonomicSequence([[-4, -2], [1, 2]], [1]).asymptotic_estimate().as_expr(n)
4**n/(sqrt(pi)*n**(3/2))
>>> half = HolonomicSequence([[2], [-5], [2]], [1, Fraction(1, 2)])     # 2**(-n), not 2**n
>>> print(half.asymptotic_estimate())
None

```

### Sums over reversed ranges

A sum from `m` to `n` with `n < m - 1` is minus the sum over the terms in
between (Karr's convention, as in SymPy), so that sums over adjacent ranges
always add up; for `n = m - 1` it is 0. A numeric upper limit which is no
integer is taken in the closed form. A symbolic upper limit keeps the
reversed case: the sum of `KroneckerDelta(k, 1)` from 2 to `n` is `-1` for
`n <= 0` (sympy/sympy#31252).

```python
>>> summation(k, (k, 1, 0)), summation(k, (k, 5, 1))
(0, -9)
>>> from sympy_extras.functions import KroneckerDelta
>>> i = Symbol("i", integer=True)
>>> summation(KroneckerDelta(i, 1), (i, 2, Symbol("n", integer=True)))
Piecewise((-1, n <= 0), (0, True))
>>> from sympy_extras.core import Rational
>>> summation(1, (k, 0, Rational(1, 2)))
3/2

```

Limits which differ by no integer are not reversed at all: the closed form
`S(b) - S(a - 1)` is taken, also when the lower limit is the larger one.
The sum of `k` from `5/2` to 1 is `1 - 15/8 = -7/8`; SymPy reversed such
limits back and forth without end (sympy/sympy#32058 SE11).

```python
>>> summation(k, (k, Rational(5, 2), 1))
-7/8

```

A closed form found for the sums over the range holds below it only as far
as the terms of the reversed ranges are defined, and as far as it agrees
with them: for an integer symbol `n` the sum keeps its closed form down to
the first undefined term (or the first value which differs), and stays a
`Sum` below. The sum of `1/((k + 1)*(k + 2))` from 0 to `n` is `1 - 1/(n +
2)` for `n >= -1`; at `n = -3` it is minus the terms at `k = -2` and `k =
-1`, which divide by 0, not the value 2 of the closed form (known bugs,
batch 29: the sum of `(-1)**k*binomial(n, k)/(k + 1)` was `-1` at `n =
-2`). A symbol which is no integer takes these values only at isolated
points where the sum is undefined: no case is made for them
([isolated values](#isolated-values-of-the-parameters)).

```python
>>> m = Symbol("m", integer=True)
>>> summation(1/((i + 1)*(i + 2)), (i, 0, m))
Piecewise((1 - 1/(m + 2), m >= -1), (Sum(1/((i + 1)*(i + 2)), (i, 0, m)), True))
>>> summation(1/((i + 1)*(i + 2)), (i, 0, Symbol("w")))
1 - 1/(w + 2)

```

Where the terms vanish from some index down (a factor `1/factorial(k +
1)` at `k <= -2`), the reversed sums below it are all one constant, minus
the terms between: that is a case of its own, `n <= -2`, also when the
closed form of the range gives another value there or none (known bugs,
batch 30: the sum of `rf(1/2, k)/factorial(k + 1)` from 0 to `n` had no
value at `n <= -4`; it is 2). The constant is taken only when the terms
just below are seen to vanish and those above it are defined.

```python
>>> from sympy_extras.functions import factorial, rf
>>> summation(rf(Rational(1, 2), i)/factorial(i + 1), (i, 0, m))
Piecewise((2, m <= -2), (-(2*m*RisingFactorial(1/2, m) + RisingFactorial(1/2, m) - 2*factorial(m + 1))/factorial(m + 1), True))

```

A product over a reversed range is the reciprocal of the product over the
terms in between, also for the products of Kronecker deltas, where a
symbolic upper limit gets a case of its own. SymPy's `deltaproduct` is 1
there, and its product of `2*KroneckerDelta(k, j)` from 1 to `n` is 0 at
`n = -1`, `j = 0`, for `1/2` (sympy/sympy#32058 SP8).

```python
>>> from sympy_extras.concrete.expr_with_limits import Product
>>> j = Symbol("j", integer=True)
>>> found = Product(2*KroneckerDelta(i, j), (i, 1, m)).doit()
>>> found
Piecewise((KroneckerDelta(0, m) + 2*KroneckerDelta(1, j)*KroneckerDelta(1, m), m >= 0), (1/(2*KroneckerDelta(-1, m)*KroneckerDelta(0, j) + KroneckerDelta(0, m)), True))
>>> found.subs({m: -1, j: 0})
1/2

```

### Products of factors which do not commute

`Product(f, (k, a, n))` is `f(a)*f(a + 1)*...*f(n)`, in this order. When
`f` does not commute, a closed form is given only where the order does not
matter: the part of `f` which does not commute is constant (`Product(k*A,
(k, 1, n))` is `factorial(n)*A**n`) or a power of one constant base
(`A**k`, whose powers commute with one another). Over at most 100 integers
the factors are multiplied one by one; otherwise the product stays. SymPy
takes the factors apart as if they commuted: `Product(A**k*B, (k, 1, n))`
is `B**n*A**(n**2/2 + n/2)` there, `B**2*A**3` at `n = 2` for `A*B*A**2*B`
(sympy/sympy#32058 SP3, SP14). `simplify` joins two products only when they
stand next to each other in that order, over adjacent ranges or, when both
commute, over the same limits (SP4). The derivative of a power `U**m` of a
base which does not commute is the sum of the products
`U**i*Derivative(U)*U**(m - 1 - i)` for an integer `0 < m <= 64`, and stays
a `Derivative` for the other exponents (SP5).

```python
>>> A, B = Symbol('A', commutative=False), Symbol('B', commutative=False)
>>> Product(A**i*B, (i, 1, 2)).doit()
A*B*A**2*B
>>> Product(A**i*B, (i, 1, m)).doit()
Product(A**i*B, (i, 1, m))
>>> Product(i*A, (i, 1, m)).doit(), Product(A**i, (i, 1, m)).doit()
(factorial(m)*A**m, A**(m**2/2 + m/2))
>>> x0 = Symbol('x0')
>>> ((A + x0*B)**2).diff(x0)
B*(x0*B + A) + (x0*B + A)*B

```

### Numerical values of slowly converging alternating series

`Sum.evalf` sums an alternating series whose terms decay like a power of
`1/n` by Richardson's extrapolation, which assumes integer powers: for
terms like `n**(-1/2)` (`(-1)**k/sqrt(k + 1)`) its values are wrong in the
third digit and never agree, so no value is given (a sum with a closed
form has the value of the closed form: `(-1)**k*binomial(2*k, k)/4**k`
gives `sqrt(2)/2`, see the next section). SymPy's
test of convergence took the sign of the leading coefficient of the
numerator for positive: its value of the divergent `Sum((-1)**k*(k +
3)/(k + 2), (k, 0, oo))` was 1.30685281944005, and the convergent
`Sum((-1)**k/(k - 1/2), (k, 0, oo))` raised "Sum diverges" (sympy/sympy#32058
SC2). The terms of an alternating series need only tend to 0.

```python
>>> from sympy_extras.core import oo, sqrt
>>> from sympy_extras.functions import binomial
>>> from sympy_extras.concrete.expr_with_limits import Sum
>>> Sum((-1)**i/(i - Rational(1, 2)), (i, 0, oo)).evalf()
-3.57079632679490
>>> Sum((-1)**i/sqrt(i + 1), (i, 0, oo)).evalf().has(Sum)
True
>>> Sum((-1)**i*binomial(2*i, i)/4**i, (i, 0, oo)).evalf()
0.707106781186548

```

### Numerical values of series by their terms at the integers

`Sum.evalf` of an infinite series which is not hypergeometric adds its
terms at the integers one by one when they decrease geometrically or faster
(`concrete._evalf.direct_sum`), before Euler and Maclaurin's formula, which
evaluates the summand between the integers: there `(-1)**n` is not real
(Bernoulli's `Sum((-1)**(n + 1)/n**n, (n, 1, oo))` stayed unevaluated) and
mpmath's `hermite(2*n, 1)` does not converge (the Hermite series of
`exp(-x**4 - (1 - x)**2)` over the line raised `NoConvergence`). The terms
are taken in blocks of 8, and the tail is bounded by the geometric series
of the largest terms of the blocks once those decrease by a ratio of at
most `3/4` which does not grow over four blocks; the sum ends when that
bound is below `2**-(prec + 10)` times the sum. The bound extrapolates the
ratios seen: it is not a proof. A series whose block ratios grow towards
`1` (`1/n**2`) is left to Euler and Maclaurin as before, and one which
cancels more than 20 bits is not summed here. A value of mpmath which does
not converge at a point between the integers makes Euler and Maclaurin's
summation give no value instead of raising.

```python
>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.concrete.expr_with_limits import Sum
>>> jt = Symbol('jt', integer=True, positive=True)
>>> Sum((-1)**(jt + 1)/jt**jt, (jt, 1, oo)).evalf()
0.783430510712134

```

### Numerical values of sums with a closed form

`evalf` (and `N`) of a `Sum` without free symbols evaluates its closed form
when `doit` finds one within a tenth of the time limit, with no
unevaluated sum, product, integral or limit left in it; otherwise the sum
is summed, as SymPy's `evalf` always does. Summing leaves the rounding of
the method in the last digits, and those of a sum which is 0 were printed:
our `Sum((i - 1)/2**i, (i, 0, oo)).evalf()` was `-6.70016296167952e-23`
(SymPy's is `-1.0`, sympy/sympy#32058 SC1). Only the sum itself is
taken from its closed form: a sum inside another expression is summed
first, and a sum inside a closed form being computed is summed.

When it is summed by Euler and Maclaurin's formula, a value has no digit
below the estimated error of the formula. When the error reaches
`2**-prec`, a value with fewer good bits than asked (a small one: the
error is absolute) is summed again with the missing bits, twice at most,
and a value which stays below its error is `0`. A sum which is not 0 but
smaller than the error at about three times the bits asked is reported as
`0` too; ask for more digits to see it. When the error does not reach
`2**-prec` (the corrections converge too slowly), a value below its error
is no value, the sum is left as it is, and another value is given as
SymPy gives it.

```python
>>> zero_sum = Sum((i - 1)/2**i, (i, 0, oo))
>>> zero_sum.evalf(), (2*zero_sum).evalf(), (zero_sum + 1).evalf()
(0.0, 0.0, 1.00000000000000)

```

### Euler sums and series of zeta values

A series of harmonic numbers or polygamma functions times a power `w**k`
(`sympy_extras.concrete.eulersums.harmonic_series`) has its closed form on
`Abs(w) < 1` and stays a `Sum` elsewhere, also on the circle `Abs(w) = 1`
where it may converge (the alternating series, `w = -1`, are summed on
their own); a number `w` outside the disk gives no value. The series with
`w**k/k!` is `exp(w)*(EulerGamma + log(w) + expint(1, w))`, written with
`Ei(-w)` and `log(Abs(w))` for a `w` of known sign, with a case at `w = 0`
(the sum is 0 there, the closed form undefined). A summand is split into a
rational function times each monomial of harmonic numbers (`H_k`,
`zeta(p) - H_k^(p)`, `H_k**2`): a series whose parts diverge on their own
is left unevaluated, even when the whole converges
(`polygamma(1, k) - 1/k`), and so is an Euler sum of even weight at least
eight such as `harmonic(k, 2)/k**6`, which needs a multiple zeta value not
written in zeta values. A series of zeta values `c(k)*zeta(a*k + b)` is
summed only for numeric coefficients: with a parameter the condition of
convergence of the inner series `Sum(c(k)*n**(-a*k), (k, ...))` would be a
condition of the answer.

```python
>>> from sympy_extras.functions import factorial, harmonic, polygamma, zeta
>>> j, w = Symbol('j', integer=True), Symbol('w')
>>> summation(harmonic(j)*w**j, (j, 1, oo))
Piecewise((-log(1 - w)/(1 - w), Abs(w) < 1), (Sum(w**j*harmonic(j), (j, 1, oo)), True))
>>> summation(harmonic(j)*w**j/factorial(j), (j, 1, oo))
Piecewise((0, Eq(w, 0)), (exp(w)*log(w) + exp(w)*expint(1, w) + EulerGamma*exp(w), True))
>>> summation(harmonic(j)/factorial(j), (j, 1, oo))
-E*Ei(-1) + EulerGamma*E
>>> summation(polygamma(1, j) - 1/j, (j, 1, oo))
Sum(polygamma(1, j) - 1/j, (j, 1, oo))
>>> summation(harmonic(j, 2)/j**6, (j, 1, oo))
Sum(harmonic(j, 2)/j**6, (j, 1, oo))
>>> summation(zeta(j) - 1, (j, 2, oo)), summation(w**j*zeta(j), (j, 2, oo))
(1, Sum(w**j*zeta(j), (j, 2, oo)))

```

### Creative telescoping in `Sum.doit`

`Sum.doit` tries Zeilberger's algorithm after every other method has found
nothing, on a summand hypergeometric in the index and in the symbol `n`
of the upper limit `s*n + c` (an integer lower limit): a recurrence of
order at most 2, solved in closed form, within a tenth of the time limit
of the settings, so that a sum without one gives up fast. The closed form
is computed for `n >= 0` and kept only when it equals the sum of the terms
at `n = 0, ..., 10` at two points of the other parameters; the cases of
the parameters and of the reversed ranges are added as for the other
methods. A recurrence without a closed form is not an answer of `doit`:
`zeilberger_sum` gives it (known bugs, batch 30: the sum of `rf(a,
k)*rf(b, n - k)*binomial(n, k)` stayed unevaluated).

```python
>>> from sympy_extras.functions import binomial, rf
>>> p = Symbol('p', integer=True, nonnegative=True)
>>> Sum(rf(a, k)*rf(b, p - k)*binomial(p, k), (k, 0, p)).doit()
RisingFactorial(a + b, p)

```

### Natural boundaries in creative telescoping

The terms of `binomial(n - k, k)` vanish beyond `k = n/2`, before the upper
limit `n`: the right-hand side of Zeilberger's recurrence, made of the
certificate at the ends of the range, is then taken from the gamma form of
the binomial beyond the range, where it is not the binomial
(`binomial(-2, n + 2)` is `(-1)**n*(n + 3)`, its gamma form has a pole),
and the recurrence had no closed form. When the standard right-hand side
gives none, the sum is taken over its natural range, where the terms vanish
on both sides: the telescoped identity is summed with the terms which the
shifts of `n` add at the upper end, the values of the certificate there are
computed with the binomial itself, and the right-hand side found is kept
only when it agrees with the sums of the terms at six values of `n`. The
recurrence `S(n + 2) = S(n + 1) + S(n)` is written with Fibonacci or Lucas
numbers when its first values are those of one of them up to a constant
factor (known bugs, batch 31). Below the range, for `n <= -1`, the sum of
`binomial(n - k, k)` is 0 by Karr's convention, a case of its own
([reversed ranges](#sums-over-reversed-ranges)).

```python
>>> from sympy_extras.functions import binomial
>>> q = Symbol('q', integer=True)
>>> Sum(binomial(q - k, k), (k, 0, q)).doit()
Piecewise((0, q <= -1), (fibonacci(q + 1), True))

```

### A definite sum without a closed form

`definite_sum` returns `None` for a sum which has no closed form in its
field, such as the Franel numbers `Sum(binomial(n, k)**3, (k, 0, n))`, and
`Sum.doit` keeps the sum (or its hypergeometric form). `sum_recurrence`
gives what is known of it instead: the pair `(recurrence, initial)` of an
equation `c_0(n)*S(n) + ... + c_r(n)*S(n + r) = g(n)` with polynomial
coefficients, found by creative telescoping, and the first values `S(0),
..., S(m - 1)` computed term by term, as many as the recurrence needs to
determine every later value (past the integer zeros of `c_r`). The
recurrence holds for every integer `n >= 0` as it is written, the
convention of `rsolve_linear` and `holonomic_sequence` (one which holds
from `n = s` on is written with `n + s` in place of `n`); it is checked
against the sums at the first values of `n`.

A pair rather than a `HolonomicSequence`: the sequences of
`solvers/holonomic_sequences.py` have rational values and coefficients
over `QQ[n]`, while a sum may have parameters (`binomial(n, k)**2*x**k`)
and an inhomogeneous part where the limits cut the support of the summand
(`binomial(2*n, k)` up to `n`). The pair is the input of
`holonomic_sequence`, which makes the sequence of a sum without
parameters; `homogeneous=True` removes a right-hand side which is a
hypergeometric term or a polynomial (`q(n)*L(n + 1) - p(n)*L(n) = 0` for
`g(n + 1)/g(n) = p(n)/q(n)`). With parameters the recurrence is an
identity in them, and the first values determine the sum wherever the
leading coefficient has no zero at an integer `n >= m - r`; a zero which
depends on a parameter (`n + a + 2`) gives no case. A summand with an
inner sum is taken with that sum in closed form (on the range of the
outer index: `binomial(2*k, k)` for `Sum(binomial(k, j)**2, (j, 0, k))`
with `0 <= k <= n`), and there is no recurrence where the inner sum has
none; the first values and the check add up the inner sums term by term.

```python
>>> from sympy_extras.core import Function
>>> from sympy_extras.functions import binomial
>>> from sympy_extras.concrete.creative import sum_recurrence
>>> from sympy_extras.solvers.holonomic_sequences import holonomic_sequence
>>> recurrence, initial = sum_recurrence(binomial(n, k)**3, (k, 0, n))
>>> recurrence, initial
(Eq(-8*(n + 1)**2*S(n) + (n + 2)**2*S(n + 2) + (-7*n**2 - 21*n - 16)*S(n + 1), 0), {S(0): 1, S(1): 2})
>>> print(*holonomic_sequence(recurrence, Function('S')(n), list(initial.values())).terms(8))
1 2 10 56 346 2252 15184 104960

```

### Multiple sums

A double sum is summed in the order of its limits, by all the methods of a
single sum. Where that leaves a sum, the summation order is exchanged
(`sympy_extras.concrete.multisums`), for limits linear in the outer index
with slopes -1, 0 or 1, and only when no range of either order can be
reversed: Karr's convention gives a reversed range a negative sum, which is
no sum over the lattice points of a region, so the exchange is an identity
only for ordered ranges. A summand symmetric in the two indices over a
triangle `a <= j <= k <= b` is half the sum over the square plus (or, for
`j < k`, minus) the sum over the diagonal. The value of the exchanged order
is returned only when it has no sum left; otherwise the given order's.

The inner sum may leave cases in the outer index: a closed form on a
condition such as `k <= n`, or a value at a single point `Eq(k, 0)`. A
condition which holds (or fails) on the whole range of the outer index
keeps (or drops) its branch; a point `c` adds the difference of its branch
and the others at `c` when `a <= c <= b`, subtracts it when `b < c < a`
(Karr's convention) and nothing otherwise. Other conditions are left.

```python
>>> from sympy_extras.concrete.expr_with_limits import Sum
>>> N = Symbol('N', integer=True, nonnegative=True)
>>> i, j = Symbol('i', integer=True), Symbol('j', integer=True)
>>> Sum(Sum(binomial(N, i)*binomial(i, j)*(-1)**j, (j, 0, i)), (i, 0, N)).doit()
1
>>> Sum(binomial(N, j), (j, 0, i), (i, 0, N)).doit()
2**N*(N + 2)/2

```

### WZ proofs with parameters

`wz_prove(term, closed_form, n, k)` proves `sum_k term = closed_form` for
generic values of the other symbols: the certificate is a rational
function of them and may have poles at isolated values (`a + b = n` for
Vandermonde's identity), where the identity still holds when, as for the
binomial coefficients of a parameter, both sides are rational functions of
the parameters at each `n`. The base case is summed over the support of
the term with expressions in the parameters, and the sums at `n0 + 1` and
`n0 + 2` are compared too: a certificate does not see a boundary term which
does not vanish, and `False` is returned when the identity fails there.

```python
>>> from sympy_extras.concrete.zeilberger import wz_prove
>>> a, b, x = Symbol('a'), Symbol('b'), Symbol('x')
>>> wz_prove(binomial(a, k)*binomial(b, n - k), binomial(a + b, n), n, k)
True
>>> wz_prove(binomial(n, k)*x**k, 2*(1 + x)**n, n, k)
False

```

### Hypergeometric sums in factorials and binomials

The hypergeometric method gives a sum as a quotient of gamma functions
(Gauss's theorem). Where the arguments are integers the closed form is
written with factorials and binomials (`concrete.presentation`):
`binomial(2*n, n)`, not SymPy's `gamma(2*n + 1)/gamma(n + 1)**2`. Only
factorials of integers known to be nonnegative are written or combined,
from the assumptions of the symbols or the condition of the branch, so
that the value does not change anywhere and no pole is hidden: a gamma
function whose argument may be a pole stays, and so do the cases of the
isolated values of the parameters. `combsimp` gives the same forms where
they are defined, but also cancels the poles (it is defined where the
closed form is not, and can be wrong there).

Not SymPy's either: a sum of an integer number of terms whose series from
the lower limit has a condition (a lower parameter which is a nonpositive
integer for some parameters: the first terms are 0) is summed in the
reverse order too, and that closed form is taken when it holds for all the
parameters, so that Vandermonde's sum is `binomial(m + n, n)` for every
nonnegative `m` (it was a sum for `m < n`); a terminating series in the
reverse order is not taken instead of a closed form with a condition;
a terminating `2F1` at 1 whose Gauss formula is undefined is the
Chu–Vandermonde quotient of rising factorials; a sum whose series ends at
the upper limit is that series, whatever the terms beyond (0/0 for
`binomial(n, k)**2/binomial(2*n, 2*k)`).

A terminating series with rational parameters and a rational argument is
its value, the rational number, as soon as `hyper` is built (SymPy keeps
`hyper((-3, -3, -3), (1, 1), -1)` until `hyperexpand`): the sum of
`binomial(n, k)**3`, which has no closed form, is a `hyper` which is the
Franel number at every integer `n`. The node `Hyper` keeps the function
unevaluated.

```python
>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.concrete.summations import summation
>>> from sympy_extras.functions import Gamma, binomial
>>> from sympy_extras.functions.special.hyper import Hyper
>>> k = Symbol('k', integer=True)
>>> n, m = Symbol('n', integer=True, nonnegative=True), Symbol('m', integer=True, nonnegative=True)
>>> summation(binomial(n, k)**2, (k, 0, n)), summation(binomial(n, k)*binomial(m, n - k), (k, 0, n))
(binomial(2*n, n), binomial(m + n, n))
>>> j = Symbol('j', integer=True)
>>> summation(binomial(j, k)**2, (k, 0, j))
Piecewise((0, j <= -1), (binomial(2*j, j), True))
>>> summation(binomial(n, k)**2, (k, 0, n)).rewrite(Gamma)
gamma(2*n + 1)/gamma(n + 1)**2
>>> franel = summation(binomial(n, k)**3, (k, 0, n))
>>> franel, [franel.subs(n, v) for v in range(5)], Hyper((-3, -3, -3), (1, 1), -1)
(hyper((-n, -n, -n), (1, 1), -1), [1, 2, 10, 56, 346], hyper((-3, -3, -3), (1, 1), -1))
>>> summation(1/(k**2*binomial(2*k, k)), (k, 1, oo))
pi**2/18

```

## Integrals

### Divergent integrals

An integral which diverges with one sign is `oo` or `-oo`. One with
infinities of both signs stays unevaluated: the principal value is not taken
silently.

```python
>>> definite_integral(1/x**2, (x, -1, 1)), definite_integral(1/x, (x, -1, 1))
(oo, Integral(1/x, (x, -1, 1)))

```

### Proved divergence verdicts

`definite_integral` returns a divergent integral unevaluated unless it
diverges with one sign (above). Whether an unevaluated integral diverges
or was not found is told by `integral_divergence` (module
`integrals.divergence`), a separate function which proves divergence and
says why, or gives `None`; it never calls a convergent integral divergent.
The verdict has the point and the side where the integral diverges, the
kind (`'singularity'`: a point of the range where the integrand is not
integrable; `'growth'`: an infinite end where it does not decay fast
enough; `'oscillation'`: an infinite end where it oscillates without
decaying) and the condition on the parameters under which the proof holds.

```python
>>> from sympy_extras.core import oo, symbols
>>> from sympy_extras.functions import cos, sin
>>> from sympy_extras.integrals.definite import definite_integral
>>> from sympy_extras.integrals.divergence import integral_divergence
>>> vx, va, vb = symbols('x a b')
>>> definite_integral(cos(vx), (vx, 0, oo))
Integral(cos(x), (x, 0, oo))
>>> integral_divergence(cos(vx), (vx, 0, oo))
Divergence(oscillation at oo: the integrand is periodic with period 2*pi and not zero)
>>> integral_divergence(va*sin(vx) + vb*cos(vx), (vx, -oo, 1)).condition
Ne(a, 0) | Ne(b, 0)
>>> integral_divergence(sin(vx)/vx, (vx, 0, oo)) is None
True

```

### Principal values

An integral which diverges at a pole inside the range with infinities of both
signs (`1/x` over `(-1, 1)`, `cos(a*x)/(b**2 - x**2)` over the line), or at
the two ends of the real line (`1/x`, `sin(x)**2/x` over the line), is left
unevaluated by `definite_integral`. Its Cauchy principal value is opt-in:
`cauchy_principal_value(f, x, a, b, assumptions)` in
`sympy_extras.integrals.principalvalues`, and `definite_integral(...,
principal_value=True)`. The principal value is the limit of the integral with
symmetric holes `(p - epsilon, p + epsilon)` around the poles `p` inside the
range, and over the whole real line the limit of the integral over `(-R, R)`;
it is the integral itself where that converges. Some choices in it:

- the symmetric limit at infinity is taken over the whole line only: over a
  half line an integral which diverges at its infinite end has no principal
  value (`1/(x + 1)` over `(0, oo)` is refused);
- a pole at an end of the range has none (`1/x` over `(0, 1)`), nor a pole
  with a term of even order (`1/x**2` over `(-1, 1)`, which diverges to `oo`:
  `finite_part=True` gives Hadamard's finite part); a pole with terms of odd
  orders only has one (`1/x**3` over `(-1, 2)` is `3/8`);
- the path between two finite ends which are not real is the straight
  segment, the holes symmetric along it (`1/(x - a)` over `(a - 1, a + 1)` is
  `0` for every complex `a`);
- the values of the parameters at which two poles meet are excluded by the
  condition (`1/(x**2 - b**2)` over the line is `0` for real `b != 0`, and
  has no principal value at `b = 0`); a frequency `c*s` of a real `s` of
  unknown sign gives the cases `Eq(s, 0)`, `s > 0`, `s < 0`.

```python
>>> from sympy_extras.core import symbols, oo, Integer, I
>>> from sympy_extras.functions import cos, exp, sin
>>> from sympy_extras.integrals.principalvalues import cauchy_principal_value
>>> px = symbols('x')
>>> pa, pb = symbols('a b', positive=True)
>>> cauchy_principal_value(1/px, px, -oo, oo)
ConditionalValue(0)
>>> cauchy_principal_value(exp(I*px)*sin(px)/px, px, -oo, oo)
ConditionalValue(pi/2)
>>> cauchy_principal_value(cos(pa*px)/(pb**2 - px**2), px, -oo, oo)
ConditionalValue(pi*sin(a*b)/b)
>>> cauchy_principal_value(1/px**2, px, Integer(-1), Integer(1)) is None
True

```

The conditions are sufficient: the integral diverges wherever the condition
holds. They are exact where the integrand near the point is a sum of
exponentials `exp(lam*u)` with algebraic-logarithmic amplitudes, the
equality of two `lam` and the vanishing of a leading coefficient which is
not a constant factor excepted (`exp(-u*v)*exp(a*b*u)*cosh(a*u)` gets the
condition `Ne(a, 0)` with its others, although at `a = 0` the integral
diverges for `re(v) <= 0`).

**Decided (2027-01-01).** `definite_integral` keeps its behaviour:

1. a divergent integral is not given a value: it is `oo` or `-oo` when it
   diverges with one sign (proved), and otherwise it stays unevaluated. No
   divergence result (`nan`, or a node of its own) is returned, so that a
   caller gets the same kinds of values as before; whether an unevaluated
   integral diverges is asked of `integral_divergence`, which gives the
   proof and its condition. Mathematica also returns such an integral
   unevaluated (with the message that it does not converge);
2. the principal value is taken only when asked for (`principal_value=True`,
   or `cauchy_principal_value`), never by default as Maxima's `integrate`
   does: the principal value is a regularisation, which depends on the
   choice of the symmetric holes (the holes `(-epsilon, 2*epsilon)` give
   `-log(2)` for `1/x` over `(-1, 1)`, not `0`), and a divergent integral
   with a finite value by default gives wrong results without a warning to
   a user who adds two such integrals or changes the variable
   non-linearly. Mathematica's `PrincipalValue` is also `False` by default.

### Hadamard's finite part

`definite_integral(..., finite_part=True)` (and
`sympy_extras.integrals.antiderivative.finite_part_integral`) drops, at each
singularity inside the range, the terms of the expansion of the symmetric
excision `F(c + epsilon) - F(c - epsilon)` in negative powers of `epsilon`
and in `log(epsilon)`, and keeps its constant term. A term with another
dependence on `epsilon` is no such divergence: a bounded oscillation times a
positive power of `epsilon` tends to `0` and is dropped (the asymptotic
expansions of the Bessel and Airy functions at infinity,
`besselj(1, 1/epsilon)`), and any other term makes the finite part
undefined, `None`: an exponential which grows (`airybi(1/epsilon)`, the
integral of the derivative of `airybi(1/x)` over `(-1, 1)`, which gave
`airybi(1) - airybi(-1)` before known bugs batch 39) or an oscillation
which does not vanish (`sin(1/epsilon)`). Hadamard's definition covers the
algebraic-logarithmic divergences only.

```python
>>> from sympy_extras.core import Derivative, Symbol
>>> from sympy_extras.functions import airybi, besselj
>>> from sympy_extras.integrals.antiderivative import finite_part_integral
>>> fx = Symbol('x')
>>> finite_part_integral(1/fx**2, fx, Integer(-1), Integer(1))
ConditionalValue(-2)
>>> finite_part_integral(Derivative(airybi(1/fx), fx).doit(), fx, Integer(-1), Integer(1)) is None
True

```

### Fourier integrals whose poles change half plane

`crossing_oscillatory_integral` (`integrals/residues.py`, gaps round, task
IC) integrates `R(x)*exp(I*k*x)`, with sines and cosines, over the line (and
over `(0, oo)` for an even integrand) when the poles of `R` move from one
half plane to the other with the parameters (`x*sin(a*x)/(x**2 - b**2)` for
a complex `b`). The decisions:

- a frequency of unknown sign must be real: the condition
  `Contains(a, Reals)` (a frequency with an imaginary part makes the
  integrand grow exponentially at one end); its sign gives the cases
  `a > 0`, `a < 0`, `Eq(a, 0)`, joined by `sign(a)` and `Abs(a)` where the
  forms agree;
- the imaginary part of each pole is a positive factor times a real
  kernel (`im(b)`, `re(b)` for the poles `I*b`), and each sign of the
  kernels is a case of its own; where a kernel vanishes a pole is on the
  real line and the integral diverges, except where the integrand is
  regular there (`x*sin(a*x)/(x**2 - b**2)` at real `b` with `sin(a*b) ==
  0`): that set of curves is left out of the condition (the
  principal value, `principal_value=True`, covers the real poles);
- the isolated values of the parameters are cases of their own, first in
  the `Piecewise`: a frequency `c*(s - v)` whose value `s = v` makes the
  integrand vanish (`0` at `a == 0`, for every `b`), and the values of one
  parameter at which two poles meet (the discriminant of the denominator:
  `b == 0` in `x**2 - b**2`, `b == I` in `(x**2 - b**2)*(x**2 + 1)`), the
  integral computed at that value; where it is not found and the generic
  value divides by zero there, the value is left out (`Ne`);
- the assumptions which decide every kernel leave the integral to
  `oscillatory_integral` (no pole changes half plane): the function returns
  `None` then.

`fourier_principal_value` with parameters not known to be real gives the
case where they are all real (the principal value, with the poles on the
line) and the cases off the real line (the integral itself), in one
`Piecewise`.

`keyhole_principal_value` (`integrals/principalvalues.py`) gives the
principal value of `x**s*R(x)` over `(0, oo)` with simple poles on the
positive axis, under `-1 < re(s) < deg Q - deg P - 1` (`s` may be complex);
the integers in that range where the formula divides by zero are cases
`Eq(s, n)` of their own, the principal value of `x**n*R(x)`; a double pole
on the axis has none (refused).

```python
>>> from sympy_extras.core import symbols, oo, S
>>> from sympy_extras.functions import sin
>>> from sympy_extras.integrals.principalvalues import keyhole_principal_value
>>> from sympy_extras.integrals.residues import crossing_oscillatory_integral
>>> fx, fa, fb, fs = symbols('x a b s')
>>> crossing_oscillatory_integral(fx*sin(fa*fx)/(fx**2 - fb**2), fx, S.Zero, oo).value.args[2]
(pi*exp(I*b*Abs(a))*sign(a)/2, Contains(a, Reals) & (im(b) > 0))
>>> keyhole_principal_value(fx**fs/(1 - fx), fx)
ConditionalValue(pi/tan(pi*s), (re(s) > -1) & (re(s) < 0))

```

### A simple pole on the range of a Fourier integral

`x*sin(a*x)/(x**2 - b**2)` over `(0, oo)` has a simple pole at `x = |b|`
for a real `b != 0`: the integral diverges (with both signs) unless the
numerator vanishes there (`sin(a*b) = 0`), and `definite_integral` leaves
it unevaluated (as every divergent integral with infinities of both
signs). The cases of the position of the pole and the pieces around it
took 95-190 s to reach the same answer; now a quotient whose numerator is
entire in `x` (sums, products and integer powers of `x`, `exp`, `sin`,
`cos`, `sinh`, `cosh`) and whose denominator is a polynomial in `x` with a
simple zero on the range where the numerator is not zero is left
unevaluated at once (batch 40, task B40I). A double pole may give a
signed infinity and is left to the general route. The values on the
curves where the numerator vanishes are not given as cases. With
`principal_value=True` the value is `pi*cos(a*b)*sign(a)/2` for real `a`,
`b`, and for a complex `b` off the real line the residues give
`pi*exp(I*b*Abs(a))*sign(a)/2` for `im(b) > 0` (above).

```python
>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.functions import sin
>>> from sympy_extras.integrals.definite import definite_integral
>>> pa, pb = Symbol('a', positive=True), Symbol('b', positive=True)
>>> fx = Symbol('x')
>>> definite_integral(fx*sin(pa*fx)/(fx**2 - pb**2), (fx, 0, oo))
Integral(x*sin(a*x)/(-b**2 + x**2), (x, 0, oo))
>>> definite_integral(fx*sin(pa*fx)/(fx**2 - pb**2), (fx, 0, oo), principal_value=True)
pi*cos(a*b)/2

```

### Divergent integrals over regions

`integrate_by_ranges` follows the same rule cell by cell: an integrand which
is positive (or negative) on a cell of the decomposition and constant along
an infinite range of it gives `oo` (`-oo`), so the length of a line with the
Hausdorff measure is `oo`. An integrand without a known sign on the cell is
left unevaluated there, because its inner integrals may vanish by
cancellation while the integral is not defined (`y` over `x > 0`,
`-1 < y < 1`), and so is a sum of cells with infinities of both signs.

```python
>>> from sympy_extras.core import Integer, Symbol, eq
>>> from sympy_extras.integrals.regions import integrate_by_ranges
>>> rx, ry = Symbol('x'), Symbol('y')
>>> integrate_by_ranges(Integer(1), eq(rx + ry, 1), [rx, ry], measure='hausdorff')
oo
>>> integrate_by_ranges(ry, eq(rx, 0), [rx, ry], measure='hausdorff')
IntegralByRanges(y, Eq(x, 0), (x, y), hausdorff)

```

### Complex parameters in a frequency or in the place of a pole

A parameter which is not known to be real is taken as complex. In an
oscillatory integrand over the real line (or over `(0, oo)` for an even one)
a frequency which is not real makes the integrand grow exponentially at one
end, so the residues give the value under the condition that the parameters
of the frequencies are real (`Contains(a, Reals)`), and the integral stays
unevaluated for the other values; the cases of the sign of the frequency are
joined into `sign` and `Abs` when the values are odd or even in it
(`pi*sign(a)/2` for `sin(a*x)/x` over `(0, oo)`, `pi*exp(-Abs(a))` for
`cos(a*x)/(x**2 + 1)` over the real line), and kept as a `Piecewise`
otherwise. The alternative, the conditions `a > 0` and `a < 0` alone, is
what the sign cases of a real parameter give; a complex value then has no
branch at all, which reads the same but hides why.

A rational function whose poles move between the half planes with complex
parameters gets one case per sign of the imaginary parts of the poles,
written through `re` and `im` of the parameters (`cos(re(a)) > 0` for the
poles `+-I*exp(+-I*a)` of `x**4 + 2*x**2*cos(2*a) + 1`); the values are not
merged into one formula with a branch of a square root
(`pi/(4*sqrt(cos(a)**2))` is the same value for every `a` with
`cos(re(a)) != 0`, but its equality with the cases is a fact about the
principal branch which the reader would have to check). No case is given
where a pole is real: the integral diverges there.

```python
>>> from sympy_extras.functions import cos
>>> from sympy_extras.integrals.residues import residue_integral
>>> pa = Symbol('a')
>>> residue_integral(x**2/(x**4 + 2*x**2*cos(2*pa) + 1), x, 0, oo).as_piecewise(0)
Piecewise((pi/(4*cos(a)), cos(re(a)) > 0), (-pi/(4*cos(a)), cos(re(a)) < 0), (0, True))

```

### Series as values of definite integrals

Some definite integrals have no closed form in the standard functions but a
value given by a convergent series whose terms have one: Bernoulli's
*sophomore's dream* `Integral(x**x, (x, 0, 1)) = Sum((-1)**(n + 1)*n**(-n),
(n, 1, oo))`. Such a series is an answer: it is exact, and it evaluates to
any precision (`Sum.evalf` adds the terms at the integers, see "Numerical
values of series by their terms at the integers").
`series_value` (`sympy_extras.integrals.series_values`) gives the unevaluated
`Sum` with the summand in closed form when the interchange of the sum and the
integral is proved by the theorem on series of integrable functions (the
series of the integrals of the absolute values converges, Rudin's *Real and
Complex Analysis* 1.38) and the condition is exactly where the integral
converges; a series which a summation algorithm closes is summed first.
`definite_integral` returns a closed form found this way, as its last
method; the unevaluated `Sum` it returns only when asked for,
`definite_integral(..., series=True)`, after every other method has failed
(decided 2027-01-01): by default the value of `definite_integral` is a
closed form or the unevaluated integral, as with the other extensions
(`numeric`, `recognize`, `regularize`, `summability`), which are all
opt-in. The two
families are `x**beta*log(x)**p*exp(c*x**alpha*log(x)**m)` over `(0, 1)`
(`alpha > 0`) and `x**beta*exp(Q(x))` with a polynomial `Q` over the half
lines and the line, the exponential of the terms below the leading one
expanded (a single term, or a pair `p*x**i + q*x**(2*i)` by Hermite's
generating function).

```python
>>> from sympy_extras.core import Symbol, oo, sqrt
>>> from sympy_extras.functions import exp
>>> from sympy_extras.integrals.series_values import series_value
>>> sx = Symbol('x')
>>> series_value(sx**sx, sx, 0, 1)
ConditionalValue(Sum((-1)**(n + 1)/n**n, (n, 1, oo)))
>>> series_value(exp(-sx**4 - (1 - sx)**2), sx, -oo, oo)
ConditionalValue(exp(-1)*Sum(gamma(n/2 + 1/4)*hermite(2*n, 1)/(2*factorial(2*n)), (n, 0, oo)))
>>> from sympy_extras.integrals.definite import definite_integral
>>> definite_integral(sx**sx, (sx, 0, 1))
Integral(x**x, (x, 0, 1))
>>> definite_integral(sx**sx, (sx, 0, 1), series=True)
-Sum((-1)**n/n**n, (n, 1, oo))

```

A symbolic exponent `alpha` which may be `0` gets the case `Eq(alpha, 0)`
inside the value (`x**(beta + c)` there), with the condition the disjunction
of the two convergence conditions; a negative `alpha` is not claimed.

### Antiderivatives may jump

An antiderivative written with `tan(x/2)` jumps at the poles of the tangent,
although the integrand is continuous there. It is correct on every interval
between them. The definite integral cuts the range at the jumps.

```python
>>> from sympy_extras.core import pi
>>> from sympy_extras.integrals.indefinite import indefinite_integral
>>> indefinite_integral(1/(2 + cos(x)), x)
2*sqrt(3)*atan(sqrt(3)*tan(x/2)/3)/3
>>> definite_integral(1/(2 + cos(x)), (x, 0, 2*pi))
2*sqrt(3)*pi/3

```

An antiderivative is checked at points where the integrand is **real**. Where
the integrand is complex it may be wrong on one side of a branch cut. This is a
limit of the check, not a convention.

### Conjugate roots in the logarithms of rational integrals

`ratint` (and the rational part of `indefinite_integral`) writes the
logarithmic part of a real rational function over the roots of the
polynomials of Lazard, Rioboo and Trager, a pair of conjugate roots `u +-
I*v` as `u*log(A**2 + B**2)` plus arctangents (Rioboo), which is real and
continuous on the real line. The conjugate of a root written with radicals
may print differently from `conjugate()` of it (that of `sqrt(5)/10 -
sqrt(-1/20 - sqrt(5)/50)` is `sqrt(5)/10 + sqrt(-1/20 - sqrt(5)/50)`):
such a root was taken as real, and its complex logarithm jumped on the real
line where the integrand is continuous (sympy/sympy#32193 RT1). The decision:

- where the argument of the logarithm has degree two or more in `x` (a
  linear `x - c` with `c` not real never meets the cut for real `x`, and
  keeps its shorter complex form), the conjugates are found by the values
  of the roots (reliable values, all roots numbers and well apart), and the
  pair is written with arctangents when the real and imaginary parts of the
  root have a form without `I` whose values are checked;
- otherwise (the roots of a quartic whose resolvent cubic is a casus
  irreducibilis, whose parts are written with complex cube roots, or roots
  not found in radicals at all, which gave a `RootSum` of logarithms of
  quadratics), the polynomial `q(t)` of the roots having rational
  coefficients, the pairs are written through their real parts (gaps round,
  task IC, `real_parts_form`): `q(u + I*v) = P(u, v**2) + I*v*Q(u, v**2)`,
  the real parts `u` of the roots not real are the real roots of the
  resultant of `P` and `Q` in `w = v**2` (those with a positive `w`), each
  an irreducible factor `m(u)` over `QQ` and a `CRootOf` of it, `w` a
  rational function of `u` found from the subresultant of degree one. The
  pair `u +- I*sqrt(w)` is `u*log(A**2 + B**2) + 2*sqrt(w)*sum atan(...)`
  by Rioboo's conversion over `QQ(u, v)` with `u` and `v` symbols, the
  coefficients reduced modulo `m(u)` and `w` after (the reduction inverts
  only polynomials prime to `m`, so no denominator vanishes at the root).
  The real roots of `q` give `r*log(h(r, x))` with `r` a `CRootOf`. The
  antiderivative is real and continuous on the real line; it has no closed
  form in real radicals (a casus irreducibilis has none), and is longer
  than the complex one.

The alternatives were a `RootSum` (the same function as the complex
logarithms, jumping too) and Rioboo's conversion over the parts written
with complex cube roots, which did not end in minutes for `(-x**4 -
2*x**2)/(x**8 - 8*x**6 - x**5 + 25*x**4 + 2*x**3 - 32*x**2 + 16)`. The
logarithms of linear arguments `x - c` keep their complex form (and a
`RootSum` stays one): they never meet the cut for real `x`.

```python
>>> from sympy_extras.core import I, symbols
>>> from sympy_extras.functions import Atan
>>> from sympy_extras.integrals.risch.rationaltools import ratint
>>> rx = symbols('x')
>>> F = ratint(rx**2*(rx**2 + 1)/(rx**8 + rx**7 - 3*rx**6 - 2*rx**5 + 5*rx**4 + 2*rx**3 - 3*rx**2 - rx + 1), rx)
>>> F.has(Atan), (F.subs(rx, 1) - F.subs(rx, -1)).evalf(15)
(True, 2.39026573179324)
>>> G = ratint((-rx**4 - 2*rx**2)/(rx**8 - 8*rx**6 - rx**5 + 25*rx**4 + 2*rx**3 - 32*rx**2 + 16), rx)
>>> G.has(I), (G.subs(rx, 1) - G.subs(rx, -1)).evalf(15)
(False, -0.550489913973167)

```

### Complex integrands over a real range

`continuous_definite_integral` (`integrals/branchcuts.py`) integrates an
integrand with complex coefficients over a real range by an antiderivative
made continuous along the range: the points where it may jump (where an
argument of a logarithm, a fractional power, `atan`, `acoth`, ... meets its
cut) are found exactly, and the one-sided limits there are added (Jeffrey's
rectification). The decisions:

- The integrand is its principal branch at every point of the range, also
  where it jumps itself (`sqrt(I*x - 1)` jumps at `x = 0`: the integral is
  the sum of the integrals over the two sides).
- A divergent integral is refused (`None`), not `oo` or a principal value:
  a complex integrand has no sign, and the principal value is not taken
  silently (see [Divergent integrals](#divergent-integrals)). A pole of
  order one in the range is seen before any antiderivative is sought.
- The value is exact; it is expanded when that makes it smaller and
  simplified only when that halves it, so forms such as
  `log(2 + I + 2*sqrt(I))` or `conjugate(asin(2))` may stay.
- Integrands with parameters are refused: the points and the sides of the
  cuts are decided by numbers.

```python
>>> from sympy_extras.core import I, Rational, S, Symbol
>>> from sympy_extras.functions import log, sqrt
>>> from sympy_extras.integrals.branchcuts import continuous_definite_integral
>>> z = Symbol('z')
>>> continuous_definite_integral(log(I*z - 1), z, -S.One, S.One)
-2 + log(2) + pi/2
>>> continuous_definite_integral(1/(z - Rational(1, 2)), z, S.Zero, S.One) is None
True

```

### Indefinite elliptic integrals by interval

`elliptic_antiderivative` (`integrals/elliptic_indefinite.py`) writes the
integral of a rational function of `x` and of the square root of a cubic or
quartic `P` with Legendre's `elliptic_f`, `elliptic_e` and `elliptic_pi` of
an amplitude which is an algebraic function of `x`. The substitution to
Legendre's form is real on an interval where `P > 0`, between two
consecutive real branch points (through infinity for a cubic, or for the
outer interval of a quartic), and each interval gets its own antiderivative:
the answer is a `Piecewise` by interval when there are several, the last
with the condition `True`. Each piece is an antiderivative on its interval
and on a complex neighbourhood of it; a single expression for the whole line
would need the continuation of the elliptic integrals across their branch
points, which the principal branches do not give. The amplitude increases
with `x` on its interval (`acos(-x)` rather than `acos(x)` with the opposite
sign), but on the interval through infinity of Jacobi's map `x =
r2/sin(theta)`.

A third kind `elliptic_pi(n, theta, m)` with `n > 1` has a pole where `n
sin(theta)**2 = 1`. On the cross ratio of four real branch points this is a
pole of the integrand, and beyond it `elliptic_pi` takes the value of its
continuation, a real part plus an imaginary constant, as `log(x)` does for
`x < 0` (the antiderivative jumps there, as it must at a pole). On the other
maps the point may be a removable one of the integrand, the singularity
cancelling with a logarithm of the odd part: there `elliptic_pi(n)` is
written in its real form `F - Pi(m/n) + log(rho**2)/(4*p)` (DLMF 19.7.9)
and the logarithms of the odd part as logarithms of squares, so that the
antiderivative is real and continuous through the point.

The modulus is that of the Möbius map, without a Landen or quadratic
transformation: `1/sqrt(x**4 + 1)` gets `m = 12*sqrt(2) - 16`, not the `1/2`
of `x = tan(theta/2)`.

```python
>>> from sympy_extras.core import symbols as elliptic_symbols
>>> from sympy_extras.functions import sqrt as elliptic_sqrt
>>> from sympy_extras.integrals.elliptic_indefinite import elliptic_antiderivative
>>> ex = elliptic_symbols('x')
>>> elliptic_antiderivative(1/elliptic_sqrt((1 - ex**2)*(1 - 4*ex**2)), ex)
Piecewise((elliptic_f(asin(2*x), 1/4)/2, (x > -1/2) & (x < 1/2)), (-elliptic_f(asin(1/x), 1/4)/2, True))
>>> elliptic_antiderivative(1/elliptic_sqrt(ex**3 + 1), ex)
3**(3/4)*elliptic_f(acos((-x - 1 + sqrt(3))/(x + 1 + sqrt(3))), sqrt(3)/4 + 1/2)/3

```

In `indefinite_integral` the method comes after the binomial one, which
writes the integrals of `x**m*(a + b*x**n)**p` with Gauss's `2F1`: those
integrals keep that form (`1/sqrt(x**3 + 1)` is `x*hyper((1/3, 1/2),
(4/3,), -x**3)`), and the elliptic method answers the integrals which were
left unevaluated; `elliptic_antiderivative` called by itself gives the
elliptic form.

### Indefinite elliptic integrals with parameters

The substitution to Legendre's form depends on the order of the real roots
of the radicand and on the signs of constants (a discriminant, the leading
coefficient, the position of a pole), which depend on the parameters. A
parameter about which nothing is assumed is taken for a real one, and the
answer is a `Piecewise` by region of the parameters (integration round 32,
task EL; before, the integral was refused unless assumptions decided every
sign):

* **one parameter**: the interval of the assumptions (the whole line for a
  plain symbol) is cut at the points where a sign which the reduction needs
  changes, the constant vanishes or is not defined (the real roots of its
  critical polynomials, exact algebraic numbers: `a = 2*sqrt(2)` for
  `x**4 + a*x**2 + 2`), and each region is integrated and checked on its
  own;
* **several parameters**: the regions are conjunctions of signs of the
  polynomials in the parameters which the assumptions do not decide (`a >
  0`, `b > 0`, `a - b < 0` for `x*(x - a)*(x - b)`), each kept when it is not
  empty;
* **the cut points** (or the zero set `s = v(others)` of such a polynomial
  linear in a parameter `s` with a numerical coefficient) get their own
  cases, first, computed at the point: by the same method when the
  integral is still elliptic there, by `indefinite_integral` when the
  radicand has a double root (`1/sqrt((x**2 - 1)**2)` at `a = -2` above). A
  zero set of another form (`a**2 + b**2 = 1`) gets no case, as in
  `_special_values`;
* the regions come in increasing order of the parameter (in the order of
  the splits for several), each with the conditions of its cuts only (not
  those of the assumptions), the cells of the variable inside; **the last
  region has the condition `True`**: for a complex value of the parameter
  it is that formula which is taken, an antiderivative near the real values
  of its region (by analytic continuation), not on the whole complex plane;
* a cubic `y**3 + q` whose real root is the cube root of `alpha*c + beta`
  (`x**3 + c`) is integrated in that real cube root `rho`, which is rational
  in the root, and cut at `rho = 0`: the answer has `c**(1/3)` for `c > 0`
  and `-(-c)**(1/3)` for `c < 0`, the real cube root on each side;
* more than 16 regions and points, a cut point which is an algebraic
  number of degree three or more, a region where the radicand is negative
  on the whole line, or a case whose integral is not found: the integral is
  refused (`None`).

```python
>>> pc = elliptic_symbols('c')
>>> elliptic_antiderivative(1/elliptic_sqrt(ex**3 + pc), ex)
Piecewise((-2*x/sqrt(x**3), Eq(c, 0)), (3**(3/4)*elliptic_f(acos((-x + (-c)**(1/3) + sqrt(3)*(-c)**(1/3))/(x - (-c)**(1/3) + sqrt(3)*(-c)**(1/3))), 1/2 - sqrt(3)/4)/(3*(-c)**(1/6)), c < 0), (3**(3/4)*elliptic_f(acos((-c**(1/3) + sqrt(3)*c**(1/3) - x)/(c**(1/3) + sqrt(3)*c**(1/3) + x)), sqrt(3)/4 + 1/2)/(3*c**(1/6)), True))

```

The conditions on `x` are defined at every real value of the parameters,
so that a value can be put in the answer (by `subs`, or by an evaluation
which builds every condition before it drops those whose region does not
hold): an end of a cell is real in its region but may be imaginary or
infinite outside it, so

* a radicand `N` in the parameters which the assumptions do not prove
  positive is written `Abs(N)`, the same in the region where `N > 0`:
  `x > -sqrt(Abs(2*a + 4*sqrt(Abs(a**2/4 - 1))))/2` for
  `1/sqrt(x**4 + a*x**2 + 1)` when `a < -2`;
* an end `N/D` with `D` in the parameters is compared as `D*x` with `N`,
  the relation turned where `D < 0`: `(k < -1) & (k*x > -1) & (k*x < 1)`
  rather than `x > 1/k`, which is `x > zoo` at the cut point `k = 0`.

An answer found under assumptions is defined at the values which satisfy
them (`sqrt(c)` is kept under `c > 0`).

With several square roots whose product is the square root of the
radicand (`sqrt(1 - k**2*x**2)/sqrt(1 - x**2)`), the sign of that product on
a cell is read at one value of the parameters of its region: the radicands
do not vanish on the cell while the parameters stay in the region.

`elliptic_by_parts(f, x)` (same module) integrates `A(x)*T(u(x))`, `T` an
inverse trigonometric or hyperbolic function or `log`, as `G*T(u) - H`
where `G` is an algebraic antiderivative of `A` and `H` the elliptic one of
`G*T(u)'`: `sqrt(x)*asin(x)`. The answer keeps the convention of `H`: right
on the intervals where the radicand of `H` is positive (`(0, 1)` and
`(-oo, -1)` for `sqrt(x)*asin(x)`), not where the integrand is not real.

### A delta at an end of the range

Half of a `DiracDelta` at an end of the range counts, as `Heaviside(0)` is
`1/2`. So the Laplace integral of `DiracDelta(t)` is `1/2`, where the tables
of Laplace transforms, which start the range at `0-`, have 1. Move the end to
get the whole of it.

```python
>>> from sympy_extras.functions import dirac_delta
>>> from sympy_extras.integrals.definite import definite_integral
>>> definite_integral(dirac_delta(x), (x, 0, oo)), definite_integral(dirac_delta(x), (x, -1, oo))
(1/2, 1)

```

The Laplace transforms of `sympy_extras.integrals.laplace.transform`
follow it: `DiracDelta(t)` gives `1/2`, `DiracDelta(t)*Heaviside(t)` gives
`1/4` (half of the delta, times `Heaviside(0) = 1/2`), and a step at an
inner delta gives `1/2` of it however it is written
(`DiracDelta(t - 1)*Heaviside(t - 1)`, `*Heaviside(2*t - 2)`,
`*Heaviside(1 - t)`: `exp(-s)/2`, sympy/sympy#32173 LT15). An unevaluated
derivative of a known function is evaluated first,
`Derivative(Heaviside(t - 1), t)` being `DiracDelta(t - 1)`. The derivative
`DiracDelta(t, 1)` at the end `t = 0` has no transform under this
convention (half of it diverges): `transform` returns `None` rather than
the `u/2 - DiracDelta(0)` of the antiderivative at the end (LT16). The
tables, which start at `0-`, give `1`, `1/2` and `s`; move the end to get
those. `definite_integral` does the same (known bugs, batch 39): the
derivatives of known functions are evaluated before the methods
(`Derivative(Heaviside(t - 1), t)` over `(0, 2)` is `1`; its branches `0`
and `1` put inside the derivative gave `0`), and a value with a
`DiracDelta` left at an end of the range, infinite there, is refused: the
integral stays unevaluated. At an infinite end a delta function of a
polynomial is `0` (beyond its last zero), so the Laplace integral of
`DiracDelta(t - 1, 1)` is `u*exp(-u)`.

```python
>>> from sympy_extras.core import Derivative, Symbol
>>> from sympy_extras.functions import DiracDelta, heaviside
>>> from sympy_extras.integrals.laplace import transform
>>> t, u = Symbol('t'), Symbol('u', positive=True)
>>> transform(Derivative(heaviside(t), t), t, u), transform(Derivative(heaviside(t - 1), t), t, u)
(1/2, exp(-u))
>>> transform(DiracDelta(t, 1), t, u) is None
True
>>> definite_integral(Derivative(heaviside(t - 1), t), (t, 0, 2))
1
>>> definite_integral(DiracDelta(t, 1)*exp(-u*t), (t, 0, oo))
Integral(exp(-t*u)*DiracDelta(t, 1), (t, 0, oo))
>>> definite_integral(DiracDelta(t, 1)*exp(-u*t), (t, -1, oo))
u
>>> definite_integral(DiracDelta(t - 1, 1)*exp(-u*t), (t, 0, oo))
u*exp(-u)

```

### Decimals in a definite integral

A definite integral without parameters whose integrand or bounds have
decimal numbers is computed with each decimal replaced by the rational number
it is written as (`0.5` by `1/2`), and the exact value is evaluated at the
precision of the decimals. Integrated with the decimals, the closed form
cancels its own digits: `v**2*exp(-1.0*v**2)` over `(10, oo)` was about
`-3.8e-14`, for `1.87e-43` (sympy/sympy#14637). When the exact integral is not
found the decimals are integrated as they are. An integral with parameters
keeps its decimals.

```python
>>> from sympy_extras.core import Float, Symbol, oo
>>> from sympy_extras.functions import exp
>>> v = Symbol('v')
>>> definite_integral(v**2*exp(Float(-1.0)*v**2), (v, 10, oo))
1.86929235766144e-43

```

### The quadrature of a delta function

`Integral.evalf` integrates numerically, and a `DiracDelta` (or a
`SingularityFunction` of negative order) of the variable is zero at every
point the quadrature sees: the integral is left unevaluated rather than
given the value `0` (sympy/sympy#17546). `doit` and `definite_integral`
integrate the delta.

```python
>>> from sympy_extras.functions import DiracDelta
>>> from sympy_extras.integrals.integral import Integral
>>> Integral(x**3*DiracDelta(x - 2), x, 0, 3).evalf()
Integral(x**3*DiracDelta(x - 2), (x, 0, 3.0))
>>> Integral(x**3*DiracDelta(x - 2), x, 0, 3).doit()
8

```

### The accuracy of `Integral.evalf`

The value of `Integral.evalf` has the digits asked for, relative to the
size of each part (a part below `2**-prec` times the modulus counts as
rounding noise of the other, the convention of the core's `evalf`). mpmath's
tanh-sinh quadrature stops at an absolute error `2**-prec` and caps its
error estimate at 1, and SymPy takes that absolute error for a relative
accuracy: a value of `10**-60` had 7 right digits of 15, and SymPy gives
`50!` without a digit (sympy/sympy#32168 EB1). Here each part is integrated
on its own, the integrand scaled by a power of two to a value of about 1
(its size estimated by a quadrature of low degree, whose nodes the full
quadrature reuses), and the confirmation at a higher precision compares the
parts relatively. When the precision cannot be reached the integral is left
unevaluated, as before.

A definite integral inside the integrand of another, depending on the
outer variable, is computed at each node by the same quadrature (its kinks
as nodes, its accuracy estimated), its confirmation being that of the outer
integral; where it has no accurate value the outer integral has none.
SymPy's `lambdify` (and this library before) used a plain `mpmath.quad`
with no check, by which
`Integral(Integral(sqrt(Abs(y - x)), (y, 0, 1)), (x, 0, 1)).evalf()` was
`0.533288722365201` for `8/15`. The alternative, faster but wrong at a kink
of the inner integrand, is that plain quadrature.

```python
>>> from sympy_extras.functions import exp
>>> from sympy_extras.integrals.integral import Integral
>>> Integral(exp(-x**2)/10**60, x, 0, 2).evalf()
8.82081390762422e-61
>>> Integral(exp(-x)*x**50, x, 0, oo).evalf(20)
3.0414093201713378044e+64

```

### Powers of exponentials in antiderivatives

For a complex `x`, `exp(x)**x` is `exp(x*log(exp(x)))`, and `log(exp(x))` is
`x` only for `-pi < im(x) <= pi`. In the same way `exp(u)**v` is `exp(u*v)`,
`sqrt(x**3)` is `x**(3/2)` and `(a**w)**v` is `a**(w*v)` only on a part of
the plane: elsewhere they are these principal forms times `exp(2*pi*I*m*v)`,
the integer `m` constant on each region (sympy/sympy#13280,
sympy/sympy#30495). The algebraic methods take them for their principal
forms. `indefinite_integral` therefore writes each such node
(`branch_nodes`) as a constant times its principal form (plus a constant
for a logarithm), integrates, and puts the constant back as the quotient of
the node by its principal form (their difference for a logarithm): the
antiderivative carries the factor `exp(-3*x**2)*exp(2*x**2)**(3/2)`, which
is 1 where the principal form holds and `exp(3*pi*I*m)` elsewhere, and its
derivative is the integrand everywhere (by construction: the antiderivative
of the form is checked with the constants as parameters, and the result
only where a node is not its principal form). When the form has no
antiderivative, the methods are tried on the integrand itself, nodes whole:
`li(x*exp(x))` of `(x + 1)*exp(x)/log(x*exp(x))`. In the same way
`1/(x*sqrt(exp(x)))` gets `exp(x/2)*Ei(-x/2)/sqrt(exp(x))` (Cherry's method
of `risch/logarithmic_integrals.py`): `Ei(-x/2)` alone is wrong for
`pi < im(x) < 3*pi`, where `sqrt(exp(x))` is `-exp(x/2)`. A variable declared real or positive,
or the assumption `x > 0` (under which the bases are positive), gets the
plain antiderivative. A node whose exponent varies with `x` (`exp(x)**x`) is
left unevaluated (sympy/sympy#13280), and so are nodes nested deeper than
four levels; a case of the methods for the parameters which depends on such
a constant (other than as a nonzero factor of `Ne(p, 0)` or `Eq(p, 0)`)
leaves the integral unevaluated too.

`is_antiderivative` checks the derivative at points where a node is not
its principal form (complex points when `x` is not known real), relatively
to the integrand: `4*Ei(3*x**(9/4)/2)/9` is not an antiderivative of
`exp(x**(9/4))**(3/2)/x`, its derivative is `-f` at `x = -236/97`. The
logarithm `log(x**2)` is not a node: the methods keep it whole, and its
antiderivatives such as `log(x**2)**2/4` of `log(x**2)/x` hold everywhere.
In the same way `meijerint_indefinite`, whose expansions of the
G-functions are written for a positive variable and positive parameters,
checks its antiderivative at negative and complex points and with negative
parameters, and returns `None` when it is wrong there (`erf(x**3)`, `(b +
x)**(-a)`, sympy/sympy#30430); a positive variable or parameter gets it.

```python
>>> from sympy_extras.core import Pow, Rational
>>> from sympy_extras.functions import sqrt
>>> r = Symbol('r', real=True)
>>> indefinite_integral(x*Pow(exp(x), x), x)
Integral(x*exp(x)**x, x)
>>> indefinite_integral(r*Pow(exp(r), r), r)
exp(r**2)/2
>>> indefinite_integral(exp(2*x**2)**Rational(3, 2), x)
sqrt(3)*sqrt(pi)*exp(-3*x**2)*exp(2*x**2)**(3/2)*erfi(sqrt(3)*x)/6
>>> indefinite_integral(exp(2*x**2)**Rational(3, 2), x, [x > 0])
sqrt(3)*sqrt(pi)*erfi(sqrt(3)*x)/6
>>> indefinite_integral(sqrt(x**3), x)
2*x*sqrt(x**3)/5
>>> indefinite_integral(1/(x*sqrt(exp(x))), x)
exp(x/2)*Ei(-x/2)/sqrt(exp(x))
>>> indefinite_integral(1/(r*sqrt(exp(r))), r)
Ei(-r/2)

```

### The heuristic Risch method after a proved verdict

`indefinite_integral` tries Cherry's algorithm for error functions
(`erf_integral`) before the heuristic Risch method. When it proves that the
integrand has no antiderivative in elementary functions and error
functions, the heuristic method still runs, because its candidates may hold
other functions (`Ei`, `li`, `Si`, `Ci`, `polylog`, Bessel functions): the
verdict does not exclude them. It stops before its linear systems only when
all its components are elementary functions and error functions (`erf`,
`erfc`, `erfi`, the Fresnel integrals), since every candidate antiderivative
would then be one (batch 40, task B40I: `erf(x)*erf(2*x)*erf(3*x)` spent
about a minute there). The method by Meijer G-functions is not skipped: its
answers, in hypergeometric functions, are outside the verdict.

### Pivots of the LU decomposition of floats

`lu` exchanges the rows of an exact matrix only when the entry in the pivot
position is zero, so that `P` is the identity whenever it can be. A matrix
with floats is decomposed exactly too, as the rational numbers they store,
but its factors are rounded to floats; there the pivot is the entry of
largest modulus in its column (partial pivoting), and the entries of `L` have
modulus at most 1. The first nonzero entry may be the rounding residue of a
cancellation: for `[[1.2, 0.9, 0.3], [0.4, 0.3, 0.9], [0.1, 0.2, 0.3]]` it is
`-4.6e-17`, and the factors of that pivot (`2.2e15` in `U`), each rounded
right, multiplied back to a matrix 0.145 away from the input
(sympy/sympy#32190 MS3). The alternative, the first nonzero pivot, is
`lu(exact_matrix(M))` (exact factors; `exact_matrix` is in
`sympy_extras.matrices.linalg`). `ldl` and `cholesky` have no
permutation to choose: their factors of a matrix of floats are the unique
ones, rounded, and where a leading principal minor is tiny they no longer
multiply back to the matrix (`[[1e-17, 1.0], [1.0, 1.0]]`, sympy/sympy#32190
MS4). A symmetric pivoting (Bunch–Kaufman) needs a permutation and blocks of
order two in `D`, which the result `(L, D)` of `ldl` has no room for: it is
not done (known bugs, batch 39); `lu` and `congruence_diagonalize` are the
alternatives. The elimination steps of `sympy_extras.matrices.steps`
(`solve_steps`, `inverse_steps`, `rref_steps`, `echelon_steps`,
`determinant_steps`) choose their pivots as `lu` does: the entry of largest
modulus for a matrix of floats, the first nonzero entry otherwise (the first
nonzero entry of MS2's complex matrix was the residue `-4.6e-17`, and a step
multiplied a row by `1.1e16`; known bugs, batch 39).
ones, rounded; `pivoted_ldl` is the factorisation with a symmetric
permutation and blocks of order 2, whose rounded factors multiply back to
the matrix (noon round, task MN: see below).

```python
>>> from sympy_extras.core import Float
>>> from sympy_extras.matrices import ExprMatrix
>>> from sympy_extras.matrices.decompositions import lu
>>> A_lu = ExprMatrix.from_rows([[Float(v) for v in row] for row in [[1.2, 0.9, 0.3], [0.4, 0.3, 0.9], [0.1, 0.2, 0.3]]])
>>> F_lu = lu(A_lu)
>>> F_lu.permutation, max(abs(complex(e)) for e in (F_lu.P*A_lu - F_lu.L*F_lu.U).entries) < 1e-15
((0, 2, 1), True)
>>> lu(ExprMatrix.from_rows([[1, 1], [4, 5]])).permutation
(0, 1)
>>> from sympy_extras.matrices.steps import solve_steps
>>> [str(step.operation) for step in solve_steps(A_lu, ExprMatrix.column([Float(0.5), Float(1.0), Float(2.0)]))][:4]
['R1 <- (0.833333333333333)*R1', 'R2 <- R2 - (0.400000000000000)*R1', 'R3 <- R3 - (0.100000000000000)*R1', 'R2 <-> R3']

```

### Relations between the kernels of a matrix

The linear algebra of `sympy_extras.matrices.linalg` reads the entries as
fractions of polynomials in their kernels (`sin(t)`, `cos(t)`). When a pivot
of that elimination is proved zero by a relation between the kernels
(`sin(t)**2 + cos(t)**2 = 1`), `rank`, `rref`, `nullspace`, `inverse`,
`linear_solve` and `pseudoinverse` take the pivots which the functions have
(found over the field of the structure theorem) instead of raising
`NotImplementedError`: `[[1, 1], [1, sin(t)**2 + cos(t)**2]]` has rank 1 and
no inverse (SymPy's `inv(method='ADJ')` divided by the determinant
`sin(t)**2 + cos(t)**2 - 1`, sympy/sympy#32190 MS8), and the pseudoinverse
of a vector which is zero by a relation is zero (MS12). The entries of the
results keep the kernels of the input and are not simplified by the
relations, except where the structure theorem proves an entry a rational
number; the alternative, simplifying the entries before (`canonical_form`
writes them with exponentials, `trigsimp`), is left to the caller. The
decompositions (`lu`, `ldl`, `pivoted_ldl`, `qr`, `congruence_diagonalize`
and with it `inertia`) take an entry which the zero test proves zero as a
zero: `lu` of that matrix has the rank 1 and `U = [[1, 1], [0, 0]]`, its
`ldl` does not exist (a zero leading minor, `ValueError` as for
`[[1, 1], [1, 1]]`), its `inertia` is `(1, 0, 1)`; they raised
`NotImplementedError` before (noon round, task MN). An entry which the test
does not decide still raises it.

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import cos, sin
>>> from sympy_extras.matrices import ExprMatrix
>>> from sympy_extras.matrices.linalg import nullspace, pseudoinverse, rank
>>> theta = Symbol('theta')
>>> C_rel = ExprMatrix.from_rows([[1, 1], [1, sin(theta)**2 + cos(theta)**2]])
>>> rank(C_rel), nullspace(C_rel)
(1, [ExprMatrix([[-1], [1]])])
>>> s_rel = sin(theta)**2 + cos(theta)**2 - 1
>>> pseudoinverse(ExprMatrix.from_rows([[s_rel, s_rel]]))
ExprMatrix([[0], [0]])
>>> from sympy_extras.matrices.decompositions import inertia, lu
>>> lu(C_rel).U, inertia(C_rel)
(ExprMatrix([[1, 1], [0, 0]]), (1, 0, 1))

```

### The condition number of a singular matrix

`ExprMatrix.condition_number()` is the largest singular value over the
smallest, and `oo` when the smallest is zero: the bound it stands for is
infinite. SymPy divides and gives `zoo` (or `nan` for the zero matrix). The
extreme singular values of a matrix of numbers are chosen by their numerical
order, SymPy's `Max` and `Min` of the radicals raise `ValueError`
(sympy/sympy#31979). The norms of order `-1` and `-oo` of a matrix are no
norms and raise `ValueError`, as in SymPy.

```python
>>> M = ExprMatrix.from_rows([[1, 2], [2, 4]])
>>> M.condition_number(), M.norm(-2), M.norm(2)
(oo, 0, 5)

```

### High derivatives of `exp(P)`

A derivative of order 3 or more of `exp(P)`, `P` a polynomial of degree 2 at
least in the variable, is `Q*exp(P)` with `Q` expanded: it comes from the
recurrence `Q' + Q*P'` on polynomials, which is fast at high orders
(sympy/sympy#31330: the 60th derivative of `exp(x**3 - 2*x)` took 4 s). The
orders 1 and 2 keep the shape of the chain rule, as before; the alternative,
`Q*exp(P)` at every order, would have changed the shape of the first two
derivatives that much code compares.

```python
>>> from sympy_extras.core import diff
>>> from sympy_extras.functions import exp
>>> diff(exp(x**3), x, 2), diff(exp(x**3), x, 3)
(9*x**4*exp(x**3) + 6*x*exp(x**3), (27*x**6 + 54*x**3 + 6)*exp(x**3))

```

A definite integral of such a power follows the principal branches along the
range: `exp(I*t)**I` is `exp(-t)` only for `-pi < t <= pi` and jumps by a
factor `exp(2*pi)` at each crossing of the cut, so over `(0, 4*pi)` it is not
`1 - exp(-4*pi)`.

```python
>>> from sympy_extras.core import I
>>> t = Symbol('t')
>>> definite_integral(Pow(exp(I*t), I), (t, 0, 4*pi))
4*sinh(pi)

```

### Integrals over a set

`set_integral(f, x, domain)` integrates over a union of intervals and points
with the Lebesgue measure: the union is formed first, so overlapping
intervals count once, and isolated points contribute nothing. A union whose
parts overlap in a way that is not known (symbolic ends) raises
`NotImplementedError`; integrate over each interval with
`definite_integral` instead.

```python
>>> from sympy_extras.sets import Interval, Union, FiniteSet
>>> from sympy_extras.integrals.definite import set_integral
>>> set_integral(x, x, Union(Interval(0, 2), Interval(1, 3), FiniteSet(7)))
9/2

```

### A pole of a linear denominator in the range

A trigonometric numerator over `a + b*x` integrates to sine and cosine
integrals under the condition that the pole `-a/b` is not in the range. With
the pole inside the integral diverges and stays unevaluated, except where the
numerator vanishes at the pole: there the singularity is removable and the
value is a case of its own (sympy/sympy#30448).

```python
>>> definite_integral(cos(x)/(x + a), (x, 0, pi))
Piecewise((-2*Si(pi/2), Eq(a + pi/2, 0)), ((I*(-Si(a) + Si(a + pi)) + (I*(Si(a) - Si(a + pi)) - Ci(a) + Ci(a + pi))*exp(2*I*a) - Ci(a) + Ci(a + pi))*exp(-I*a)/2, ~(Eq(im(a), 0) & (re(a) <= 0) & (re(a) >= -pi))), (Integral(cos(x)/(a + x), (x, 0, pi)), True))

```

### Legendre's normal forms with a parameter

The integrals over `(0, 1)` of `R(x**2)*(1 - m*x**2)**(1/2)/sqrt(1 - x**2)` and
`R(x**2)/(sqrt(1 - m*x**2)*sqrt(1 - x**2))` with a modulus `m` in the
parameters are written by `x = sin(theta)` as Legendre's trigonometric forms
and reduced to `elliptic_k(m)`, `elliptic_e(m)` and `elliptic_pi(n, m)`
(`elliptic.sine_substitution`), with no condition on `m`: both sides are
analytic in `m` off the ray `m >= 1` and agree for `0 < m < 1`, and on the ray
the principal square root of the integrand is the limit from `Im m < 0`, the
side of the values of the three functions there (those of mpmath's `ellipk`,
`ellipe`, `ellippi`). The Mellin method, tried after it, had the condition
`|arg(-m)| < pi` of the G-function of `(1 - m*x**2)**(1/2)`, which shuts out
every real `t` for `m = t**2` (known bugs, batch 37). The third kind with a
characteristic `n` in a parameter needs the pole `x = 1/sqrt(n)` placed out of
the range: `n < 1` from the assumptions; without them the integral is left
unevaluated (it diverges for every real `n >= 1`).

```python
>>> from sympy_extras.core import Symbol, sqrt
>>> tm = Symbol('t')
>>> definite_integral(sqrt(1 - tm**2*x**2)/sqrt(1 - x**2), (x, 0, 1))
elliptic_e(t**2)
>>> definite_integral(1/((1 - x**2/2)*sqrt(1 - tm**2*x**2)*sqrt(1 - x**2)), (x, 0, 1))
elliptic_pi(1/2, t**2)

```

### Odd integrands over a symmetric range

An odd integrand over `(-c, c)` or the real line is `0` where the integral
converges, both halves converging on their own: the principal value of a
divergent integral is not taken, and `x/(x**2 + 1)` over the line stays
unevaluated (`principal_value=True` gives `0` for the poles inside a finite
range, `x/(x**2 - 1)` over `(-2, 2)`). For a rational integrand the
condition is exact: no pole on the closed range, and a degree gap of two over
the line; elsewhere the integral is left unevaluated, as a `Piecewise` with
the unevaluated integral as the last branch. A parameter, or a function of
parameters such as `sin(a)`, not known to be real is split into its real and
imaginary parts, and the condition comes from a quantifier elimination over
them, written with `re` and `im` (it holds for every value of these parts, so
the relations between such functions, `sin(a)` and `cos(a)`, need not be
known). Other odd integrands are left to the other methods (known bugs, batch
37: the example below was unevaluated after two minutes; it is `0` unless
`sin(a)` is real with `|sin(a)| >= 1`, where a pole lies on the real line).

```python
>>> from sympy_extras.functions import sin
>>> definite_integral(-2*x*sin(a)/((x**2 - 2*x*sin(a) + 1)*(x**2 + 2*x*sin(a) + 1)), (x, -oo, oo)).args[0]
(0, Ne(im(sin(a)), 0) | (re(sin(a))**2 - im(sin(a))**2 < 1))
>>> definite_integral(x/(x**2 + 1), (x, -oo, oo))
Integral(x/(x**2 + 1), (x, -oo, oo))

```

### Ends not known to be real

An end with no assumption (`Symbol('b')`) may be complex, and
`Integral(f, (x, a, b))` is then the integral along the straight segment
from `a` to `b` (the usual one when `b` is real). A rational integrand is
integrated by partial fractions over the roots of its denominator, the
logarithms written `log((b - r)/(a - r))`, which is right exactly when the
segment avoids the pole `r`: the condition `(re(z) > 0) | Ne(im(z), 0)`
for `z = (b - r)/(a - r)`. The values of the other methods, which read the
range as real, are kept under the condition that the segment avoids every
singular point of the integrand (poles, branch points, the zeros of the
arguments of logarithms) and after a check by quadrature along the
segment at complex values of the end; a value with `Abs`, `arg`, `re`,
`im`, `sign`, `Heaviside` or `floor` of the parameters of the ends, the
forms of the real line, is refused (the bug: `1/x` over `(1, b)` was
`log(Abs(b))` for every `b`). The singular point at an end is left to the
methods; a segment through a branch point, where the integral may
converge (`log(x)` over `(1, b)` for a negative `b`), is left unevaluated.
The divergent integrals of one sign keep their signed infinities.

```python
>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import log
>>> from sympy_extras.integrals.definite import definite_integral
>>> x, b = symbols('x b')
>>> definite_integral(1/x, (x, 1, b))
Piecewise((log(b), (re(b) > 0) | Ne(im(b), 0)), (Integral(1/x, (x, 1, b)), True))
>>> definite_integral(log(x)/x, (x, 1, b)).args[0]
(log(b)**2/2, (re(b) > 0) | Ne(im(b), 0))

```

### Plain parameters in the conditions of definite integrals

A parameter with no assumption (`Symbol('v')`) is a complex number. For
the integrands of three classes, `definite_integral` gives the value under
the exact condition of absolute convergence, written with `re` and `im` of
the parameters rather than as sectors (`Abs(arg(v - 7)) < pi/2`) or as
relations between non-real expressions (`I*v > -1`, which holds for no
`v`):

- sums of `x**alpha*log(x)**m*exp(beta*x)` over `(0, oo)` (`cosh`, `sinh`,
  `cos` and `sin` of linear arguments as exponentials; over `(c, oo)`,
  `c > 0`, in incomplete gamma functions): the condition is
  `re(-beta) > 0` for every exponential and `re(alpha) + j + 1 > 0` at 0,
  `j` the order of the first term of the sum which does not cancel there;
- Gaussians `P(x)*exp(-A*x**2 + B*x + C)` over the real line or a half
  line: `re(A) > 0`;
- exponentials of exponentials, `exp(-a*exp(u) - v*u)`, by `w = exp(u)`.

The region is open: on its boundary the integral may converge
conditionally (`exp(-u*v)*sin(u)/u` at `v = 0`) or diverge, and it is left
to the cases of the isolated values of `definite_integral` and otherwise
to the unevaluated integral, as everywhere outside the region. The
condition holds whatever the coefficients: at an isolated value where the
coefficient of a divergent exponential vanishes (`(a - 1)*exp(u*v)`), the
integral may converge outside the region, and it is not a case of these
rules. A redundant inequality is dropped, and each one is written with
its leading parameter alone on the left (`re(s) > 2*re(a)`).

When the other methods have no value for an integrand
`h*exp(sum(p*g))` with plain parameters `p`, `g` real and `h` of one sign
on the range, the integral is found for `p = sigma*q`, each `q` positive
and each `sigma = 1` or `-1` (the sign of decay at an infinite end). When
the condition on `q` is a set of strict linear inequalities, the value is
continued analytically to the tube of the complex `p` whose real parts
satisfy them, after checking that it is analytic there (no logarithm,
power or Bessel function of the second kind crosses its cut, no
denominator vanishes). This region lies in the orthant of the signs of
decay and may be smaller than the one where the integral converges, which
is why it comes last. Other integrals with plain parameters are left to
the other methods, under their conditions, which may be sufficient only.

```python
>>> from sympy_extras.core import symbols, oo, I
>>> from sympy_extras.functions import exp, log, sinh
>>> from sympy_extras.integrals.definite import definite_integral
>>> from sympy_extras.integrals.plainparameters import exponential_polynomial_integral
>>> u, v, s, t, p = symbols('u v s t p')
>>> definite_integral(exp(-u*v)*log(u), (u, 0, oo))
Piecewise(((-log(v) - EulerGamma)/v, re(v) > 0), (Integral(exp(-u*v)*log(u), (u, 0, oo)), True))
>>> exponential_polynomial_integral(exp(-p*t)*sinh(t)**3, t, 0, oo)
ConditionalValue(6/(p**4 - 10*p**2 + 9), re(p) > 3)
>>> exponential_polynomial_integral(t**(I*v)*exp(-s*t), t, 0, oo)
ConditionalValue(s**(-I*v - 1)*gamma(I*v + 1), (re(s) > 0) & (im(v) < 1))

```

### Creative telescoping across a singular point

`holonomic_integral`, `reduction_integral`, `dfinite_integral` and their
`*_ode` functions take the right-hand side `[G]_a^b` of the equation of the
integral from the certificate `G`. The range is cut at the points inside it
where `G` may be discontinuous (its poles, the zeros of the arguments of its
logarithms), and the one-sided limits are taken there. An infinite limit
means that the integral diverges: these functions give `None` for it, not
`oo`, and `definite_integral` gives `oo` or `-oo` when the sign is known
(sympy/sympy#32047 HA6: `t/(1 - x)**2` over `(0, 2)` was `-2*t`, the
certificate taken at the ends only). A point whose position against the
range depends on the parameter (`x = t` for `1/(x - t)**2`) is not cut:
the value holds where the integral converges, as the docstrings say. The
other behaviour would be a condition on the parameter, which these
functions do not compute: use `definite_integral`.

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.integrals.telescoping import holonomic_integral
>>> s = Symbol('s', positive=True)
>>> print(holonomic_integral(s/(1 - x)**2, x, 0, 2, s))
None
>>> definite_integral(s/(1 - x)**2, (x, 0, 2))
oo

```

### Constants of creative telescoping

`holonomic_integral`, `dfinite_integral` and `reduction_integral` solve the
linear differential equation of the integral in the parameter `t` and fix
its constants. When `t` is real (its assumptions say so), the real line of
the domain of `t` is cut at the real singular points of the equation (the
zeros of its leading coefficient, the poles of the right-hand side), and on
each interval the constants come from the behaviour of the integral at the
ends of the interval and from values inside it
(`sympy_extras.integrals.holonomic_constants`): at an end where the
integrand is dominated by an integrable function, the integral is bounded
there and its limit is the integral of the limit (dominated convergence);
at `+oo` the leading term of the integral (Laplace's method) scales the
solutions. A constant is never fixed from a numerical value.

* Intervals with the same constants are merged; the same value on both
  sides of a singular point where it and the integral are continuous (an
  apparent singularity, `t = 1/sqrt(2)` for `x**2*exp(-x**2)*cos(2*t*x)`)
  holds at that point too.
* When the values differ, the result is `ConditionalValue(Piecewise(...),
  condition)`; an interval whose constants were not fixed is left out of the
  condition (the integral there stays unevaluated): the value of another
  interval is not carried over by a numerical agreement.
* A parameter which is not known to be real keeps the former method: the
  constants from values of the integral and its derivatives at a point
  (`t = 1, 2, 1/2, 3`), the solution then continued analytically.

An integrand in which `t` occurs only in exponents, `b(x)**(k*t + c)` with
`b > 0` (`x**(t - 1)*g(x)`, Euler's integrals), is not D-finite in `t`:
`dfinite_integral` passes it to `shift_integral`, which solves the
recurrence `I(t + J) = rho(t) I(t)` by Gamma functions (grouped by Gauss's
multiplication formula), unique up to a constant by its growth on vertical
strips. The integrand having a constant sign, the integral converges on the
half line above the largest real pole of the value: the value carries the
condition `t > s` when that pole `s` lies inside the domain of `t`.

```python
>>> from sympy_extras.core import Symbol, pi
>>> from sympy_extras.functions import cos, exp
>>> from sympy_extras.integrals.dfinite import dfinite_integral
>>> x = Symbol('x')
>>> t = Symbol('t', positive=True)
>>> dfinite_integral(exp(t*cos(x)), x, 0, pi, t)
ConditionalValue(pi*besseli(0, t))
>>> dfinite_integral(x**(t - 2)*(1 - x), x, 0, 1, t)
ConditionalValue(1/(t*(t - 1)), t > 1)

```

### Laplace transforms of families of symbolic order

`symbolic_order_integral` (`sympy_extras.integrals.symbolic_order`)
integrates `C*x**beta*exp(-p*x)*F(x)` over `(0, oo)` for the families of
symbolic order. Its choices:

* A degree or an exponent must be proved a nonnegative integer from the
  assumptions (`n` an integer with `n >= 0`, `m = 2*n + 1`), and the parity
  of the degree of a Hermite polynomial must be known (its series is in
  `u**2`): otherwise the function gives `None` and the other methods take
  the integral. The order of `J` and `I` may be any number which is not
  proved a negative integer; one which may be (a plain `nu`) gives `None`.
  `Y` and `K` are taken for the orders `n + 1/2` and `-n - 1/2` only, `n`
  proved a nonnegative integer, where they are finite sums (`K(c*x)` for
  `re(c) > 0` only).
* The condition is that of convergence at both ends, with the boundary of
  the half plane in `p` left out: `exp(-x)*x**(mu - 1)*besseli(nu, x)`
  converges for `re(mu + nu) > 0` and `re(mu) < 1/2` on that boundary
  (`p = c`), but the value is given for `re(p) > abs(re(c))` only, the
  integral staying unevaluated on the boundary. For `sin(c*x)**m` and the
  other powers the condition is exact (a sum of exponentials with distinct
  exponents).
* Principal branches throughout, so that a power of a quotient keeps its
  phase: Maxima's test 68 of `rtest_hypgeo` (A&S 29.3.50), the transform of
  `sqrt(pi)*(t/(a - b))**(k - 1/2)*exp(-(a + b)*t/2)*besseli(k - 1/2, (a -
  b)*t/2)`, is `gamma(k)/((s + a)**k*(s + b)**k)` for `a > b` only; for
  `a < b` the integrand, and the value, carry `exp(2*I*pi*(k - 1/2))`
  (written `(a - b)**(k - 1/2)*(1/(a - b))**(k - 1/2)`). Maxima's answer
  drops it.
* `cos(c*x)**m` and `cosh(c*x)**m` have no product formula: their
  transform is the terminating `2F1(-m, w; w + 1; -1)` it is, and so is any
  terminating series `hyperexpand` does not close (`hermite(2*n, sqrt(t))`
  times a power other than `t**(-1/2)`). These are exact values with `n`
  terms, not approximations.
* The value at `c = 0` (`sin(0*x)**m`) is not part of the formula, which
  divides by `c`: the condition says `Ne(c, 0)` and the isolated value gets
  its own case from `definite_integral`.

```python
>>> from sympy_extras.core import Symbol, oo, Rational, pi, sqrt
>>> from sympy_extras.functions import exp, sin
>>> from sympy_extras.functions.special.bessel import besseli
>>> from sympy_extras.integrals.symbolic_order import symbolic_order_integral
>>> t, s, a = Symbol('t'), Symbol('s', positive=True), Symbol('a', positive=True)
>>> n = Symbol('n', integer=True, nonnegative=True)
>>> symbolic_order_integral(exp(-s*t)*sin(a*t)**(2*n), t, 0, oo)
ConditionalValue(factorial(2*n)/(4**n*s*RisingFactorial(1 - I*s/(2*a), n)*RisingFactorial(1 + I*s/(2*a), n)))
>>> print(symbolic_order_integral(exp(-s*t)*sin(a*t)**Symbol('m'), t, 0, oo))
None
>>> symbolic_order_integral(exp(-s*t)*besseli(Rational(1, 2), t)**2, t, 0, oo)
ConditionalValue(-log(1 - 4/s**2)/(2*pi), s - 2 > 0)

```

### The series of an indefinite integral

`Integral(f, x).series(x, x0)` integrates the terms of the series of `f` at
`x0` one by one, without a constant: the antiderivative which vanishes at the
point when it is regular there (SymPy's convention; sympy/sympy#11394 asks
for a constant, sympy/sympy#11388 for unevaluated integrals as terms). An
indefinite integral has no constant of its own, and the integrator's
constant would depend on the method which found it; `doit()` first gives
the series of that antiderivative. The substitution of a function `g(u)` of
one symbol for the variable is the change of variable,
`Integral(f(g(u))*g'(u), u)`, an antiderivative at `g(u)` up to a constant.

```python
>>> from sympy_extras.core import oo
>>> from sympy_extras.integrals.integral import Integral
>>> Integral(exp(x), x).series(x, 0, 3), Integral(exp(x), x).doit().series(x, 0, 3)
(x + x**2/2 + O(x**3), 1 + x + x**2/2 + O(x**3))
>>> Integral(1/(1 + x**2), x).series(x, oo, 4)
1/(3*x**3) - 1/x + O(x**(-4), (x, oo))

```

### The integral of an order term

The integral of a series with an order term `O(x**n)` at 0 has the order
term `O(x**(n + 1))` when `n > -1`, and that of `O(x**n, (x, oo))` is
`O(x**(n + 1), (x, oo))` when `n < -1`: it is the order of the integral
of the remainder from the point, which converges there. Elsewhere (`O(1/x)`
or `O(x**-2)` at 0, `O(1/x)` or `O(1)` at `oo`) the integral of the
remainder diverges at the point, no antiderivative of it is small there,
and the whole integral is left unevaluated; so is an order term at another
point or in several variables. SymPy moved an order term at `oo` to 0, where
it absorbed the integrated terms (`integrate(1/x + O(x**-3, (x, oo)), x)`
was `O(x**(-2))`, sympy/sympy#32055 LO5).

```python
>>> from sympy_extras.core import O
>>> (x + O(x**3)).integrate(x), (1/x**2 + O(x**-4, (x, oo))).integrate(x)
(x**2/2 + O(x**4), -1/x + O(x**(-3), (x, oo)))
>>> O(1/x).integrate(x)
Integral(O(1/x), x)

```

### Antiderivatives off the real line

An antiderivative in a variable not declared real must have the integrand as
its derivative at complex points too, and on the negative real axis, where
the principal powers and logarithms are continuous from above. The Meijer
G-function route refuses its forms which hold on a part of the real line
only (its `log(1/x)` branch for `|x| > 1`, which is continuous from below
on the negative axis, is written `-log(x)`), and Trager's algorithm writes
`sqrt(d**2)/d`, not `sign(d)`, for the component of a radicand `d**2*c`
(`-sign(x)/x` for `1/(x*sqrt(x**2))` was wrong for complex `x`,
sympy/sympy#30236). A real variable gets the forms which hold on the line.

```python
>>> from sympy_extras.functions import log
>>> from sympy_extras.integrals.trager import trager_antiderivative
>>> from sympy_extras.integrals.meijerint import meijerint_indefinite
>>> trager_antiderivative(1/(x*sqrt(x**2)), x)
-sqrt(x**2)/x**2
>>> meijerint_indefinite(x*log(x), x)[0].has(log(1/x))
False

```

The forms of the G-function route hold for `x > 0`; before refusing one,
`meijerint_indefinite` rewrites it (module
`sympy_extras.integrals.meijer_branches`) and keeps the first rewriting
whose derivative is the integrand at complex and negative points. When the
integrand is not changed by the continuation along the circle (`erf(x**3)`,
`sin(x)*besselj(0, x)`), the analytic continuation of the values on the
positive axis comes first: `lowergamma(2/3, x**6)` becomes
`x**4*(x**6)**(-2/3)*lowergamma(2/3, x**6)`, entire like `erf(x**3)`, and
SymPy's form is right only for `|arg(x)| < pi/6`. Otherwise (`Ei(-x)`,
`Ci(x**2)`, a radical of the integrand) the principal branches are kept and
the constants of the positive axis are added (`x*Ei(-x) + exp(-x)`, not
`x*Ei(x*exp_polar(I*pi)) - I*pi*x + exp(-x)`), with `expint(1, u)` written
`-Ei(-u)` when the integrand has `Ei` and the logarithms and powers of the
result in the monomial of the integrand (`x*log(x**2)` for `Ci(x**2)`,
whose own logarithm is `log(x**2)`). A `Piecewise` result is replaced by
one of its pieces when that piece is right everywhere
(`log(x - I + sqrt((x - I)**2 - 1))` for `1/sqrt((x - I)**2 - 1)`),
the regions of the positive axis where other pieces are taken included:
the piece `0` of `Piecewise((0, Abs(x**3) < 1), ...)` for
`x**2*Heaviside(x**3 - 1)` is refused (sympy/sympy#32178 MI1). A
positive `x` keeps the forms of the positive axis. The constant dropped
from a `Piecewise` antiderivative is the one of its first branch, from
all branches, so that they join where they meet: the antiderivative of
`log(x)*Heaviside(x**2 - 1)` for a positive `x` is `x*log(x) - x` for
`x > 1` and `-1` for `x < 1` (SymPy dropped each branch's own constant,
`0` on both sides, and its antiderivative jumped at `x = 1`, MI5). The
alternative, a `0` in the region of `x = 0` and the constants on the
other side, is the same function up to a constant.

```python
>>> from sympy_extras.functions import Ei, erf, heaviside
>>> meijerint_indefinite(Ei(-x), x)
(x*Ei(-x) + exp(-x), True)
>>> meijerint_indefinite(erf(x**3), x)[0]
-x**4*lowergamma(2/3, x**6)/(sqrt(pi)*(x**6)**(2/3)) + x*erf(x**3)
>>> meijerint_indefinite(x**2*heaviside(x**3 - 1), x) is None
True

```

### Real parts, principal branches and segments in definite integrals

`sympy_extras.integrals.realparts` integrates over a real range the
integrands with `re`, `im`, `conjugate`, `Abs`, `sign` or `arg` of a
complex function, principal powers and logarithms of negative or complex
bases, and inverse trigonometric functions of trigonometric ones. Its
choices:

- Every power and logarithm is the principal one, `z**w = exp(w*log(z))`
  with `arg(z)` in `(-pi, pi]` (DLMF 4.2), as in the core and in mpmath: a
  negative base has the phase `pi`, so `(-1)**z` is `exp(I*pi*z)` and
  `(x - 2)**(1/3)` on `(0, 1)` is `(2 - x)**(1/3)*exp(I*pi/3)`, not the real
  cube root.
- A power of a power `(B**a)**(1/a)` with a symbolic exponent is written
  with its phase reduced to `(-pi, pi]` by a `ceiling`, which needs the
  exponent real: the value holds under the condition `Contains(a, Reals)`
  and the integral stays unevaluated for the other values (`a` complex).
- `atanh(B)` and `acoth(B)` of a real `B` are their definitions
  `(log(1 + B) - log(1 - B))/2` and `(log(1 + 1/B) - log(1 - 1/B))/2`,
  which hold on their cuts too: `acoth(x)` on `(0, 1)` is
  `atanh(x) - I*pi/2`, the core's value there.
- Complex ends are joined by the straight segment `x = a + (b - a)*t`,
  `0 < t < 1`, as for the other integrands of the definite integrator; for
  an analytic integrand the path does not matter, for `re`, `im`, `Abs`,
  ... it does, and the segment is the convention.
- A piece of the range on which the rewritten integrand diverges is not
  integrated: the integral stays unevaluated (the divergence verdicts are
  another module's).

```python
>>> from sympy_extras.core import I, Rational, Symbol, oo, pi
>>> from sympy_extras.functions import cos, exp
>>> from sympy_extras.functions.elementary.complexes import im
>>> from sympy_extras.integrals.realparts import real_parts_integral
>>> z, a = Symbol('z'), Symbol('a')
>>> real_parts_integral(z**Rational(1, 6)*im(z), z, -I, I)
ConditionalValue(-3*sqrt(6)/13 + 3*sqrt(2)/13)
>>> real_parts_integral((-1)**z*exp(-z), z, 0, oo)
ConditionalValue(I/(pi + I))
>>> real_parts_integral((cos(z)**a)**(1/a), z, 0, pi)
ConditionalValue(exp(I*pi*(a - 2*ceiling((a - 1)/2))/a) + 1, Contains(a, Reals))

```

### Bessel functions of the second kind in antiderivatives

`indefinite_integral` writes the antiderivatives of `bessely(n, x)` and
`besselk(n, x)` of integer order (with a linear argument and constant factors)
in Struve functions, DLMF 10.22.2 and 10.43.2 and the recurrences of the
orders (`integrals.cylinderfunctions`). They hold on the whole plane cut along
the negative real axis and on both sides of `0` for a real `x`, where the
G-function forms `x*meijerg(..., x**2/4)/2`, right for `re(x) > 0` only, are
refused (known bugs, batch 37: the integrals were unevaluated). The functions
of the first kind keep the hypergeometric forms of the Meijer route,
`x*hyper((1/2,), (1, 3/2), -x**2/4)` for `besselj(0, x)`, which are entire.
The Hankel functions are not integrated: their values on the real line are
complex, and the check of the antiderivatives tests real points.

```python
>>> from sympy_extras.functions import bessely, besselk
>>> from sympy_extras.integrals.indefinite import indefinite_integral
>>> indefinite_integral(besselk(0, x), x)
pi*x*(besselk(0, x)*struvel(-1, x) + besselk(1, x)*struvel(0, x))/2
>>> indefinite_integral(bessely(3, x), x)
-bessely(0, x) - 2*bessely(2, x)

```

### Hyperbolic and inverse functions in the Risch algorithm

`risch_integrate` rewrites `sinh`, `cosh`, `tanh`, `coth`, `sech` and
`csch` through exponentials of their arguments (identities at every
complex point) and writes the answer back through `cosh`, `sinh`, `tanh`
and `coth` when that has fewer operations, ties going to the hyperbolic
form; an exponential of the user's integrand usually keeps the exponential
form. Constants are dropped and logarithms of exponential polynomials are
centred (`log(exp(2*x) + 1) - x` becomes `log(cosh(x))`): a locally
constant change, as an antiderivative may. `atanh(u)` and `acoth(u)` are a
logarithmic generator for `2*atanh(u)`, never identified with a logarithm
of the user's integrand (they differ by `2*pi*I` on a cut). `asin`, `acos`,
`asinh`, `acosh`, `asec`, `acsc`, `asech`, `acsch` of one Moebius function
of `x` are integrated in the rational parameter of their conic (the
module `sympy_extras.integrals.risch.arcs`); the answer is written
through `asin` unless the integrand has only `acos`. Other arguments,
two conics or another square root go to the polynomial reduction over the
curve of the radicals ([primitive functions over a
curve](#primitive-functions-over-a-curve-in-the-risch-algorithm)), and are
refused with `NotImplementedError` when it does not decide them. The
values of the parameters where the argument is constant are a case.

```python
>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import asin, exp, cosh, sinh, tanh
>>> from sympy_extras.integrals.risch.risch import risch_integrate
>>> x, a = symbols('x a')
>>> risch_integrate(x*sinh(x), x), risch_integrate(tanh(x), x)
(x*cosh(x) - sinh(x), log(cosh(x)))
>>> risch_integrate(exp(x)*cosh(x), x)
x/2 + exp(2*x)/4
>>> risch_integrate(asin(a*x), x)
Piecewise((x*asin(a*x) + sqrt(-a**2*x**2 + 1)/a, Ne(a, 0)), (x*asin(a*x), True))

```

### Radicals in the Risch algorithm

`risch_integrate` removes a root of a function of `x` by a change of
variable (`integrals/risch/algebraic.py`). The choices, each of which has a
defensible alternative:

- **Which method.** A Möbius radicand (`sqrt(x + 1)`, `sqrt(exp(x) + 1)`,
  `log(x)**(1/3)`) is always removed by the substitution `u =` the root,
  whose answer is a polynomial in the powers of the root; a radicand without
  one (`sqrt(x**2 + 1)`, `sqrt(x**3 + 1)`) goes first to Trager's algorithm
  when the integrand is algebraic in its generator, whose answers are
  written with the root itself, and only then to Euler's substitution,
  whose answers are written with Euler's parameter
  (`log(sqrt(x**2 + 1) + x)`). Trager's algorithm first everywhere gave the
  shortest forms but took a minute on the nested `sqrt(1 + sqrt(x))`.
- **Complex forms.** Trager's answer for `sqrt(1 - x**2)` is the
  logarithm `I*log(-I*x + sqrt(1 - x**2))/2` rather than `asin(x)/2`; both
  are antiderivatives on the whole cut plane.
- **Parameters.** A radicand with parameters (`sqrt(a*x + b)`) is treated
  for generic values, as the transcendental towers are: the answer
  divides by `a`, and a `NonElementaryIntegral` is a proof for the generic
  value only (`sqrt(a*x + 1)*exp(x)` is elementary at `a = 0`). Since
  round 30 (with the default `conds='piecewise'`) an elementary answer
  gets a case of its own at each isolated value where the radicand
  degenerates (the determinant of a Möbius radicand, the leading
  coefficient, and for an exponential the trailing one, of the radicand
  in the top generator) **and** the generic answer is undefined (`zoo` or
  `nan` after the substitution): `sqrt(a*exp(x) + b)` gives
  `Piecewise((sqrt(b)*x, Eq(a, 0)), (..., True))`. A value where the
  generic answer stays defined gets no case even if it is not right
  there (the alternative, a case at every zero, would put cases on most
  answers); `indefinite_integral` adds those, and the cases of other
  degeneracies.
- **Constant radicals.** A radical of a rational constant of odd index
  next to the radical of the integrand (`2**(1/3)*(x*tan(x))**(2/3)`) is
  a generator of a number field of degree `n` (Capelli): the integrand is
  split into its coefficients of `1, c**(1/n), ..., c**((n - 1)/n)`, each
  integrated alone. The answer is elementary exactly when every part is
  (the conjugates of the field act on the integrand, a Vandermonde system
  gives the parts back), so the verdict is the same as for the whole
  integrand. Even indices (`sqrt(2)`) and several bases are left to the
  constant field of the tower.
- **Branches.** The answer is written with the principal roots of the
  integrand, and for `exp(c*x)` and `tan(c*x + d)` with `x` itself where
  the integrand has `x` (never `log(exp(x))`), so that it holds at complex
  points too.

```python
>>> from sympy_extras.functions import sqrt
>>> from sympy_extras.integrals.risch.risch import risch_integrate
>>> risch_integrate(exp(x)*sqrt(exp(x) + 1), x)
2*(exp(x) + 1)**(3/2)/3
>>> risch_integrate(x/sqrt(x**4 + 1), x)
log(x**2 + sqrt(x**4 + 1))/2

```

### A radical over a tower in the Risch algorithm

A radical whose radicand mixes the generators of the tower (`sqrt(x +
exp(x))`, `integrals/risch/radical_tower.py`) is not removed by a change of
variable; the integrand is split into its components in the powers of the
radical. The choices:

- **The logarithms.** The logarithm of a unit `u = y - b` of the curve
  `y**2 = f` enters through its component `(1/2) D log(u/sigma(u))`, and is
  written `c/2*log((y - b)/(y + b))`, real where `y > |b|`; when `b = I*r`
  with `r` and `I*c` real, it is `I*c*atan(y/r)` instead, real for real
  `y` and `r` (the two differ by a constant). `log(y - b)` alone would
  need the component `j = 0` of `D log(y + b)` added back.
- **Branches.** The answer is written with the principal root of the
  integrand, `y**j = b_d**j*B**(j/N)` for `B = b_n/b_d`, so that it holds
  wherever that root is analytic.
- **Higher roots.** For a root of any index `N' > 2` the logarithm of a
  unit `u = w - p` enters through `(c/N') sum_k zeta**(-j*k)
  log(zeta**k*w - p)`, with the coefficients `W_k` of the same conjugate
  from different components added together (gaps round, task RT; before,
  only `N' = 3, 4, 6` were taken, with these complex logarithms, and the
  other indices refused). The answer is written without roots of unity:
  `W_0*log(w - p)`, `W_(N'/2)*log(w + p)` for an even `N'`, and for each
  pair `k`, `N' - k` (`0 < k < N'/2`, `theta = 2*pi*k/N'`)
  `A*log(w**2 - 2*cos(theta)*p*w + p**2) + 2*B*atan((p -
  cos(theta)*w)/(sin(theta)*w))` with `A - I*B = W_k`, `A + I*B =
  W_(N'-k)`. The two forms have the same derivative whatever the values
  (an identity of analytic functions, not of real ones); this one is
  real where `w`, `p` and the coefficients are, the logarithm of a
  quadratic is that of `|zeta**k*w - p|**2` and the arc tangent has no
  jump where `w > 0`. The cosines are those of the core
  (`cos(2*pi/5) = -1/4 + sqrt(5)/4`, `cos(2*pi/7)` kept), a full set of
  them with one coefficient written as its sum (Ramanujan's sum
  `mu(N'/h)/2`). The alternative, the complex logarithms of the
  conjugates, is not returned. The computation needs no root of unity
  in the field: the units of the conjugate branches are conjugates of
  those found on one branch. A unit `w - p` with a non-real `p` (`w - I`
  and `w + I` for `log(w**2 + 1)`, one per place above `f = -+I`) keeps
  `I` in the answer: such conjugate pairs are not combined.
- **Reducible radicands.** When the radicand is `c*Q**g` with `g` dividing
  `N` (`sqrt(log(x)**2)`), the integrand is rewritten with `s =
  B**(1/N)/Q**(g/N)`, a locally constant function (`s**N = c`), and the
  answer is `sum_j s**j A_j` (`(x*log(x) - x)*sqrt(log(x)**2)/log(x)`):
  an antiderivative on every region where the principal root is analytic,
  not one formula with `s` simplified to a sign. A content which is no
  power keeps its own root (`sqrt(x*log(x)**2)` is `s*log(x)*sqrt(x)`). A part proved
  nonelementary makes the integral nonelementary on one branch at least
  (not necessarily on the principal one), which is what the
  `NonElementaryIntegral` means for such an integrand.
- **Refusals.** A component is decided only when the theorems of the
  module apply: no logarithms are possible (no residue, no place which
  splits completely), or the residues are constants whose `N'`-th powers
  are rational, with a root in the field (rationals, and square roots of
  Gaussian rationals of rational modulus), and their functions `w - p`
  are found (Hensel lifts, truncations of the expansions, the units of
  the pencil below), and the units found on the places which split
  completely (above infinity, `t = 0` of an exponential, `t = +-I` of a
  tangent) have eigencomponents of full rank, or the radicand is of
  degree one in a generator `v` below `t` (`x` or a lower monomial):
  then the units with a component are the factors `w - mu*h` of the
  fibres `v = c` of the pencil `f_0 + c*f_1` which are `N'`-th powers, and
  without such a fibre no unit above the special places and infinity
  carries a logarithm (gaps round, task RT: `exp(2*x)/sqrt(exp(4*x) +
  x*exp(x) + 1)` is proved nonelementary; `exp(2*x)/sqrt(exp(4*x) +
  x**2*exp(x) + 1)`, of degree two in `x`, is still refused: the torsion
  of such a curve of genus one over `QQ(x)` is not bounded here). With
  fewer units an answer is still searched (and returned, being checked
  exactly), but its absence is no proof. Otherwise `risch_integrate`
  raises `NotImplementedError`, never a guessed verdict. The
  nonelementary part is the sum of the components proved nonelementary,
  next to the integrals of the others.

```python
>>> from sympy_extras.functions import exp, log, sqrt
>>> from sympy_extras.integrals.risch.risch import risch_integrate
>>> risch_integrate((1 + exp(x))/((x + exp(x))*sqrt(x + exp(x) + 1)), x)
log((sqrt(x + exp(x) + 1) - 1)/(sqrt(x + exp(x) + 1) + 1))
>>> risch_integrate((1 + 1/x)/((x + log(x))*sqrt(x + log(x) - 1)), x)
2*atan(sqrt(x + log(x) - 1))
>>> risch_integrate(exp(x) + sqrt(x + exp(x)), x)
exp(x) + Integral(sqrt(x + exp(x)), x)
>>> from sympy_extras.core import I, Rational
>>> from sympy_extras.core.function import diff
>>> from sympy_extras.functions.elementary.trigonometric import Atan
>>> B = x*exp(x) + 1
>>> F = risch_integrate(diff(B, x)*B**Rational(1, 5)/(5*B*(B - 1)), x)
>>> F.has(I), F.has(Atan)
(False, True)
>>> risch_integrate(exp(2*x)/sqrt(exp(4*x) + x*exp(x) + 1), x)
Integral(exp(2*x)/sqrt(x*exp(x) + exp(4*x) + 1), x)

```

### Several radicals and exponentials of a radical over an exponential

`risch_integrate` decides integrands with radicals of several radicands
mixing `x` with an exponential `t` (`sqrt(exp(x) - x)*sqrt(exp(x) + x)`)
and exponentials of one radical whose radicand mixes them
(`exp(sqrt(x + exp(x)))`), in `integrals/risch/mixed_exponential.py`. The
choices:

- **Independent radicals only.** The components `g_a*z_a` are kept apart
  by the automorphisms of the radicals only when no product `z_a` is in
  the field up to a constant (`sqrt(exp(x) + x)*sqrt(x**2*exp(x) +
  x**3)` is `+-x*(exp(x) + x)`); dependent radicals are refused (`None`,
  so `NotImplementedError` from `risch_integrate`), not simplified to one
  branch.
- **Branches.** `z_a` is written as the product of the principal
  radicals of the integrand, and its component's answer with that
  product, so it holds wherever the radicals are analytic.
- **The nonelementary part.** It is the sum of the components (of the
  coefficients of the powers of `exp(v)`) proved nonelementary, next to
  the integrals of the others: the integral of the whole is elementary
  exactly when that of each part is.
- **Exponentials of a radical.** Only one radicand in the exponents with
  one exponential `t = exp(u)` over `QQ(x)`, the exponents of the radical
  rational multiples of one `r*y**s` up to terms of the field (`exp(x +
  sqrt(x + exp(x)))` is `t*exp(sqrt(x + exp(x)))`), no `exp(v)` in a
  denominator. Radicals of other radicands outside the exponent
  (`sqrt(x)*exp(sqrt(x + exp(x)))`) are decided when they are independent
  of the radical of the exponent and of each other (batch 40, task B40I):
  the coefficient of each product `z_j` of them has its own Risch
  equation, with `D(z_j)/z_j` added. Parameters (batch 40, task B40I) are
  constants of the field: a nonelementary verdict is that of their generic
  values (as for `exp(a*x**2)`: `exp(a*sqrt(x + exp(x)))` is nonelementary,
  although `a = 0` gives `1`), and an elementary answer gets the cases of
  the zeros of the leading and trailing coefficients in `t` of the
  radicands and of `r` (`exp(a*sqrt(x + exp(x)))/a` is `sqrt(x +
  exp(x))` at `a = 0`). Not decided (`None`), never guessed: a
  bound space of more than 20 unknowns (or of a linear system too large
  for the elimination over `QQ(x)`: unknowns times one more than the
  degree in `x` of its entries above 140), an elimination ending in two
  or more coupled differential equations.

### Exponentials of algebraic functions in the Risch algorithm

`risch_integrate` integrates `exp`, `sin`, `cos`, `sinh`, `cosh` and
`tan` of algebraic functions on the curve of the radicals
(`integrals/risch/algebraic_exponential.py`). The choices:

- **Order of the methods.** One radicand rational in `x`
  (`sqrt(x**3 + 1)`) goes to the curve first, before the changes of
  variable of `risch/algebraic.py`, so that the answers are written with
  the radical itself (`exp(sqrt(x**2 + 1))`, not Euler's parameter);
  several radicands or nested ones (`sqrt(x) + sqrt(x + 1)`,
  `sqrt(1 + sqrt(x))`) go to the changes of variable first, whose curve
  is cheaper (the integral basis of a nested radical takes a minute). The
  verdict is the same either way.
- **Real forms.** A real integrand gets a real answer: the coefficients of
  `exp(I*V)` and `exp(-I*V)` are conjugate and are written back as
  `cos(V)` and `sin(V)`, those of `exp(V)` and `exp(-V)` from `sinh` and
  `cosh` as `cosh(V)` and `sinh(V)`; the logarithmic term of `tan(V)` is
  `log(tan(V)**2 + 1)`, not `-2*log(cos(V))`.
- **Constant exponents.** The numbers `E` and `exp(c)` (`exp(sqrt(x) +
  1)` reaches the algorithm as `E*exp(sqrt(x))`) are read as exponentials
  of the constants `1` and `c`, not as constants of the field, which has
  only rational numbers (and `I`): exponents differing by a rational
  number are integrated apart, their `exp(c)` being linearly independent
  over the algebraic numbers, and the answer keeps the factor
  (`E*(2*sqrt(x**3 + 1)/3 - 2/3)*exp(sqrt(x**3 + 1))`). When the
  algebraic part has several such factors and two of its pieces are not
  elementary (`E*x/sqrt(x**3 + 1) + x/sqrt(x**3 + 1)`, next to an
  exponential), nothing is answered (`NotImplementedError`): a
  combination with transcendental coefficients is not proved not
  elementary. One such piece is enough for a proof.
- **Exponentials of `atanh` and `acoth`.** `w = exp(q*atanh(u))`, `q`
  rational and `u` rational in `x`, is a root of `y**n = R` with `R =
  (1 + u)/(1 - u)` (`(u + 1)/(u - 1)` for `acoth`) and `n` the
  denominator of `q/2`. When `y**n - R` is irreducible (`n` prime to the
  multiplicities of the factors of `R`) the answer is computed with the
  principal root of `R` and written back with `w` itself, a conjugate of
  that root (integration round 30): `exp(atanh(x)/2)` integrates to an
  expression in `exp(atanh(x)/2)`, not in `((1 + x)/(1 - x))**(1/4)`,
  which is another function for `x > 1`. Otherwise (and for several
  such functions or `u` not rational) `exp(q*atanh(u))` is rewritten as
  `(1 + u)**(q/2)*(1 - u)**(-q/2)`, the same function at every point
  with the principal powers, and the answer is written with these
  radicals, in Trager's complex logarithmic form.
- **Half arc tangents.** `tan(k*atan(u)/2)`, `k` odd, and
  `exp(I*k*atan(u))` are rewritten through `u/(1 + sqrt(1 + u**2))` and
  `(1 + I*u)/sqrt(1 + u**2)`, which are the same functions off the cuts
  of the arc tangent (`u` not in `I*(-oo, -1]` or `I*[1, oo)`); the
  answers hold there.
- **Tangents and cotangents.** `cot(V)` is `1/tan(V)`; a rational function
  of `tan(V)` with any denominator is integrated by Hermite's reduction and
  the residue criterion over the curve; residues which are constant but
  not rational (`1/(tan(V)**2 - 2)`) are not written: `NotImplementedError`.
  Exponentials next to a tangent need coefficients polynomial in it.
- **Logarithms and parameters.** Polynomials in logarithms of rational
  functions (`log(x)*exp(sqrt(x**3 + 1))`) are integrated when the
  logarithms are independent; with dependent ones (`log(x)` and
  `log(x**2)`) nothing is answered. Symbolic parameters are constants of
  the field: the answers are for generic values, as in the rest of the
  Risch algorithm ([parameters in the Risch
  algorithm](#parameters-in-the-risch-algorithm)): `exp(a*sqrt(x**3 + 1))`
  has no elementary integral for generic `a` (at `a = 0` it is `x`), and
  `x**2*exp(a*sqrt(x**3 + 1))/sqrt(x**3 + 1)` integrates to
  `2*exp(a*sqrt(x**3 + 1))/(3*a)`. Only real exponentials take
  parameters (not `sin`, `cos`, `tan`, nor logarithms).
- **What a `NonElementaryIntegral` holds.** The components proved not
  elementary (one Risch differential equation without solution in the
  function field, or Trager's verdict on the part without exponential);
  the rest is integrated. A part which is undecided makes the whole
  integral undecided.

```python
>>> risch_integrate(exp(sqrt(x**2 + 1))*x/sqrt(x**2 + 1), x)
exp(sqrt(x**2 + 1))
>>> risch_integrate(x**2*sinh(sqrt(x**3 + 1)), x)
2*sqrt(x**3 + 1)*cosh(sqrt(x**3 + 1))/3 - 2*sinh(sqrt(x**3 + 1))/3
>>> from sympy_extras.functions import atan, tan
>>> risch_integrate(tan(atan(x)/2), x)
sqrt(x**2 + 1) - log(sqrt(x**2 + 1) + 1)
>>> risch_integrate(x**2*exp(y*sqrt(x**3 + 1))/sqrt(x**3 + 1), x)
2*exp(y*sqrt(x**3 + 1))/(3*y)
>>> risch_integrate(exp(y*sqrt(x**3 + 1)), x)
Integral(exp(y*sqrt(x**3 + 1)), x)

```

### Primitive functions over a curve in the Risch algorithm

A polynomial in logarithms, arc-tangents and inverse trigonometric or
hyperbolic functions of algebraic functions of `x`, with algebraic
coefficients on a curve of any genus (`integrals/risch/algebraic_primitive.py`),
is integrated by the polynomial reduction in the functions, each
coefficient a limited integration problem over the curve. The choices:

- **The form of the answer.** A polynomial in the user's functions
  (`asin(x**2)`, `log(x)`) with the algebraic coefficients of the curve
  algorithm; the last coefficient is first written through the functions
  themselves when that needs no other logarithm (`asin(x)`, not
  `I*log(-I*x + sqrt(1 - x**2))`), else through the logarithms of the
  curve algorithm. The alternative, the user's functions rewritten as
  logarithms over `QQ(i)`, would make every answer complex.
- **The nonelementary part.** When the last coefficient has no elementary
  integral, the answer is the elementary part found and the remainder of
  that coefficient, proved nonelementary (`x*asin(x**2)` and the integral
  of `-2*x**2/sqrt(1 - x**4)`); when a coefficient of a positive power has
  no solution, the whole integrand is the nonelementary part
  (`log(x)/sqrt(x**3 + 1)`). Both are valid splittings; the second avoids
  a remainder with the functions in it.
- **Dependent radicals and constants.** A radical which is a product of
  the others up to a rational function and a constant (`sqrt(x**2 - 1)`
  next to the `sqrt(x - 1)*sqrt(x + 1)` of `acosh(x)`, `cbrt(2*x**2 - 2)`
  next to `cbrt(x**2 - 1)`) is written through the locally constant
  quotient, `sigma = sqrt(x**2 - 1)/(sqrt(x - 1)*sqrt(x + 1))` (`1` for
  `x > 1`, `-1` for `x < -1`), which stays in the answer: the
  antiderivative holds on both sides. When the quotient is a positive
  constant (`cbrt(2*x**2 - 2)/cbrt(x**2 - 1)`) it is written as that
  constant, `2**(1/3)`. A radical which is so only in part is split:
  `(x**2 - 1)**(1/6) == (x**2 - 1)**(2/3)/sqrt(x**2 - 1)`, the cube root
  independent, the square root through `sigma`. The irrational constants of the integrand
  (`sqrt(2)`, `2**(1/3)`, `I`) are treated the same way: the integrand is
  split by the monomials in these symbols and each part integrated over
  the rationals (integration round 30). A remainder is called
  nonelementary when it has one component, when the monomials in the
  symbols are linearly independent over the rationals for every value
  the symbols take (`sqrt(2)`, `sqrt(2*x**2 - 2)/sqrt(x**2 - 1)`: their
  parts are then nonelementary one by one), or when, for every choice
  of the values of the symbols which are rational multiples of roots of
  unity (`+-1`, the cube roots of unity for `cbrt((x - 1)**3)/(x - 1)`),
  what is left still has a remainder: `(sqrt(x**2 - 1) + 2*sqrt(x - 1)*sqrt(x +
  1))*acosh(x)/x` is nonelementary (`3*h` or `h`), while `(sqrt(x**2 -
  1) + sqrt(x - 1)*sqrt(x + 1))*acosh(x)/x`, zero where `sigma == -1`,
  is refused: a verdict for the whole plane would be wrong on one side.
  The alternative, `Piecewise` verdicts by region, was not taken: the
  regions are those of the branch cuts, not of conditions on `x` which
  read naturally.
- **Degree of the field.** Fields of radicals up to degree 256 are integrated
  (round 29 refused those above degree 4, `MAX_DEGREE`, whose integral
  bases took minutes): the Hermite reduction works on the isotypic
  components `c_K*y**K` of the integrand, each on the cyclic curve of its
  monomial (`sqrt(x)*acosh(x**2)`, degree 8, in 0.2 s instead of 20 s),
  and so does the integral of the algebraic function of the last step:
  the part of the answer of a component is written as a rational
  multiple of its monomial `y**K` when it is one, else as `y**K/u`
  times the answer on the cyclic curve `u**L == R` (with its
  logarithms), and a component left unintegrated stays in the remainder
  as `c_K*y**K` (the whole integrand as written when nothing is
  integrated).
- **Dependent radicals in the derivatives** (round 32, task RTL). The
  function whose derivative is `s**S*e` (`s` the locally constant symbols
  of the classes, `e` in the field of the independent radicals) is
  integrated as `theta/s**S` and written back as `theta` times the
  inverse of the value of `s**S`: `asin(x)*acosh(x**2)` gives
  `x*acosh(x**2)*asin(x) + sqrt(1 - x**2)*acosh(x**2)` plus a remainder
  with `sqrt(x**2 - 1)/sqrt(1 - x**2)` in it, valid on every region. The
  alternative, `acosh(x**2)` rewritten as `I*asin(x**2)` plus a constant
  of each region, would need `Piecewise` constants.
- **Functions in a denominator** (round 32). A denominator with rational
  coefficients in one function (`log(x)**2 + 1`) is integrated by the
  Hermite reduction in that function and the residue criterion; the
  logarithmic part is written as the integral of a rational function of
  the function (`log(asin(x**2) - sqrt(2))`, `atan(acosh(x**2))` times
  the locally constant symbol), and the nonelementary part is the simple
  part whose residues are not constants plus what the polynomial part
  leaves (`-x**2*sqrt(x**3 + 1)/log(x)` and the integral of
  `(3*x**4/(2*sqrt(x**3 + 1)) + 2*x*sqrt(x**3 + 1))/log(x)` for
  `x*sqrt(x**3 + 1)/log(x)**2`).
- **Radicands mixing `x` and an arc** (round 32, `mixed_primitive.py`).
  The integrand is integrated in the parameter of the conic and written
  back; a square root `sqrt(lambda*R)` of the conic's radicand `R` times a
  rational number (`sqrt(x**2 - 1)` next to `acosh(x)`, `sqrt(x**2 - 1)`
  next to `asin(x)`) is `sigma*sqrt(lambda)*r` with `sigma == +-1` locally
  constant, kept in the answer as `sqrt(lambda*R)/(sqrt(lambda)*r)`:
  `1/(sqrt(x**2 - 1)*sqrt(acosh(x)))` gives
  `2*sqrt(x**2 - 1)*sqrt(acosh(x))/(sqrt(x - 1)*sqrt(x + 1))`, right for
  `x > 1` and `x < -1`. When both components in `sigma` leave a
  remainder, the verdict is given only if the integrand is nonelementary
  for `sigma == 1` and for `sigma == -1` (refused otherwise, as above).
- **Nonelementary remainders in special functions** (round 32,
  `integrals/primitive_parts.py`). For `indefinite_integral`, an
  algebraic remainder proved nonelementary is integrated by the binomial
  or elliptic method and added to the elementary part, which stays as the
  Risch algorithm writes it: `asin(x**2)` gives `x*asin(x**2) -
  2*x**3*hyper((1/2, 3/4), (7/4,), x**4)/3`, and `sqrt(x)*asin(x)` the
  binomial method's `Piecewise` for a real `x` (a case for `x < -1`). A
  remainder with the functions in it (`log(x)/sqrt(x**3 + 1)`) is left to
  the Meijer route rather than integrated by parts a second time.
- **Refusals.** Parameters, irrational constants other than radicals of
  rational numbers (and those in the arguments of the functions or in
  the radicands), denominators whose coefficients are not rational numbers
  or which have two functions, and algebraically dependent functions
  (`asin(x**2)` with `acos(x**2)`, whose relation needs the constant
  `pi/2`; `asin(x)` with `acosh(x)`) are refused with
  `NotImplementedError` rather than treated for generic values.

```python
>>> from sympy_extras.functions import asin
>>> from sympy_extras.integrals.risch.risch import risch_integrate_separate
>>> risch_integrate_separate(asin(x**2), x)
(x*asin(x**2), Integral(-2*x**2/sqrt(1 - x**4), x))
>>> risch_integrate_separate(log(x)/sqrt(x**3 + 1), x)
(0, Integral(log(x)/sqrt(x**3 + 1), x))

```

### Logarithmic parts of algebraic integrals

The logarithmic part of an algebraic integral (Trager's algorithm,
`trager_antiderivative`, `trager_reduce`, `curve_antiderivative`) is a sum
of `rho*log(v_rho)` over the residues `rho` of the integrand. When the
residues are the roots of an irreducible polynomial `R` of degree three or
more, their closed forms are long (Cardano's formulas, nested square
roots, generators of fields of degree up to 24) or do not exist, and the
answer is instead the sum over the roots of `R`,
`RootSum(R(t), Lambda(t, t*log(v(t, x, y))/k))`: the form of the
Lazard–Rioboo–Trager algorithm (Bronstein, *Symbolic Integration I*,
2.5–2.6) and of Mathematica's `RootSum`, computed once over the field of a
generic root. The rule (`written_explicitly` in
`sympy_extras.integrals.logsums`):

- **explicit** for rational and quadratic residues, for the roots of a
  binomial `a*z**d + c`, and for those of an even quartic
  `a*z**4 + b*z**2 + c` whose field has degree four (`a*c` or
  `a*c*(b**2 - 4*a*c)` a square: two square roots);
- **a sum over the roots** of every other irreducible factor (an even
  quartic of group D4, whose roots `+-sqrt(p +- sqrt(q))` generate a field
  of degree eight, is summed over).

`rootsum=True` writes a sum for every factor of degree two or more,
`rootsum=False` the explicit form always (no answer when the roots have no
closed form); the context manager `rootsum_form` sets the same option for
a block. On a general curve (several or nested radicals,
`sympy_extras.integrals.curves`) the residues are grouped into classes of
conjugates, the roots of irreducible polynomials `R`, and the logarithmic
part is written per class in the same form,
`RootSum(R(t), Lambda(t, t*log(v(t))/k))` with one function `v(t)` over
the field of one root (`sympy_extras.integrals.curves_logarithms`;
Trager's thesis, chapter 6), the rule applied to each `R`: the roots of a
quadratic, a binomial or an even quartic of degree four are written in
closed form, one logarithm per root (per pair `+-r` when `v(-t)*v(t)` is a
constant). When the residues satisfy rational relations, the logarithms
are written over classes which span them (by a projection which commutes
with the conjugations), so a class may be absent from the answer. The
coefficients of each `v` are made the shortest by a constant factor, and
`c*log(A) - c*log(B)` is written `c*log(A/B)`: both change the answer by a
constant on each interval. That form is used when nothing of the integrand
is left; it is searched for within half of the time left by an enclosing
time limit. Otherwise (a part left, or that form not found) the
logarithms are written over a basis of the span of the residues: the rule
is applied to the minimal polynomial of the generator of the field of all
the residues, and the sum is the mean of the logarithmic part over the
conjugates of that generator (always when the generator has no
expression: not real and not in radicals). The SymPy face
(`sympy_extras.integrals.curves_sympy`) writes the same forms; it writes
the generator with SymPy's `CRootOf` only when the explicit form is forced
and none of them is found. The derivative of the sum is a rational function of `x` and the
radicals (`RootSum.diff`, by the trace over the field of the roots), and
its numerical value the sum over the numerical roots. When that trace is
too large to compute (its determinant could have more than twenty thousand
terms, as for a polynomial of degree eight over `sqrt(x)` and
`sqrt(1 - sqrt(x))`), the derivative stays a sum over the roots of the
derivative of the summand: the same function, not written in the
coefficients. Numerical values of a sum over the roots, the checks of
antiderivatives included, are always taken at the numerical roots, without
writing the sum in the coefficients first.

The radicands of degree one and two are also integrated by the Euler
substitutions of `sympy_extras.integrals.radicals`, which write the roots
of the residue polynomial explicitly (Cardano's formulas for a cubic
factor, nested complex radicals). `rootsum_antiderivative` (in
`sympy_extras.integrals.trager`) gives Trager's antiderivative of such an
integrand when its logarithmic part is a sum over the roots, so that the
rule above holds for these radicands too: `x/((x**3 + 2)*sqrt(x**2 + 3))`
gives `RootSum(90396*_t**6 + 2916*_t**4 - 1, ...)`, not six logarithms of
nested radicals; the integrands whose residues are rational or quadratic
keep the forms of the Euler substitutions (arcsines, real logarithms).

Explicit logarithms with complex coefficients of a real integrand (one
square root of a polynomial with rational coefficients, real somewhere on
the real line; on a general curve, when every radical is real and
positive at some real point, the radicals taken as real symbols there)
are written in real form: `c*log(N/d)` becomes
`re(c)*log(|N|**2/|d|**2)/2 - im(c)*(arg(N) - arg(d))`, the arguments as
arctangents, the logarithms of the moduli split into the factors of
`|N|**2` and `|d|**2`. The real form is the real part of the complex one
where the radicals are real, so its derivative is the integrand there;
being an algebraic function of `x` and the same radicals, it is the
integrand everywhere. Like the complex logarithms and the sums over the roots, the
real form is an antiderivative on each interval where none of its
logarithms and arctangents crosses a branch cut, and may jump between them
(see [Antiderivatives may jump](#antiderivatives-may-jump)).

On the curves `y**n = P`, a residue whose `n`-th power is imaginary,
`c*I` with `c` real, is written `|c|**(1/n)*u` with `u = exp(+-I*pi/(2*n))`
in real radicals (`(sqrt(3) + I)/2` for `n = 3`), not with `I**(1/n)`
(the principal root, whose real and imaginary parts are not separated):
then the conjugate logarithms have a real form.
`1/((x**2 + x + 1)*(x**3 + 1)**(1/3))` gives logarithms and arctangents
with `2**(2/3)` and `sqrt(3)` only.

```python
>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import sqrt
>>> from sympy_extras.integrals.trager import trager_antiderivative
>>> x = symbols('x')
>>> trager_antiderivative(1/((x**3 - 2)*sqrt(x**2 + 1)), x)
RootSum(58320*_t**6 - 3888*_t**4 + 108*_t**2 - 1, Lambda(_t, _t*log((-19440*_t**5 + 756*_t**3 - 6*_t*x - 12*_t + sqrt(x**2 + 1))/(-3240*_t**4 + 216*_t**2 + x - 4))/2))
>>> trager_antiderivative(1/((x**2 + 1)*sqrt(x**2 + 2)), x)
atan(x*sqrt(x**2 + 2))/2
>>> trager_antiderivative(1/((x**2 + 1)*sqrt(x**2 + 2)), x, rootsum=True)
RootSum(4*_t**2 + 1, Lambda(_t, _t*log((2*_t + x*sqrt(x**2 + 2))/(x**2 + 1))/2))
>>> from sympy_extras.integrals.curves import curve_antiderivative
>>> curve_antiderivative(sqrt(x**2 + 1)/(x**4 + 1), x)
RootSum(128*_t**4 + 16*_t**2 + 1, Lambda(_t, _t*log((-48*_t**3*x**2 - 16*_t**3 - 2*_t*x**2 + x*sqrt(x**2 + 1))/(16*_t**2*x**2 + x**2 + 1))/2))
>>> from sympy_extras.core import Rational
>>> curve_antiderivative(1/(x*(x**3 + 1)**Rational(1, 3)), x)
log((x**3 + 1)**(1/3) - 1)/3 - log((x**3 + 1)**(2/3) + (x**3 + 1)**(1/3) + 1)/6 + sqrt(3)*atan(sqrt(3)*(x**3 + 1)**(1/3)/((x**3 + 1)**(1/3) + 2))/3

```

### Non-elementary integrals on a curve of index n

`is_nonelementary_algebraic` answers `True` for an integrand rational in `x`
and in one root `y = P**(1/n)` (`n >= 3`, `P` squarefree) only when it is
proved: a pole of order two at infinity after the Hermite reduction, a
residue divisor which is not torsion in the Jacobian, or a differential of
the first kind left once the logarithms are taken (Risch, Trager). A
divisor is proved not torsion through its reductions modulo two primes of
the field of the residues (unramified, of residue degree one, of good
reduction): a torsion divisor keeps its order there (Katz), which divides
the orders of the Jacobians over the prime fields; the order found there
is the only one tried over the field of the residues. The choices:

- **Undecided rather than answered.** When the order of a reduction is
  beyond the sizes tried (orders up to 144, linear systems of 240
  unknowns) and the arithmetic of the divisor classes modulo `p`
  (Khuri-Makdisi, `superelliptic.ModularJacobian`) cannot compute it
  either (too few points over `GF(p)`, or the order of the Jacobian
  unknown), or when the points of the curve over the prime fields are
  too many to count and no reduction decides, the answer is `None`. The
  points are counted over `GF(p**i)` for `i <= g`, or, at the primes
  `p = 1 (mod n)`, only for `i` up to half the degree of the
  L-polynomial of a character of order dividing `n` (the L-polynomial is
  the product over the characters, each one fixed by its functional
  equation): the fields counted have at most 200000 elements. A
  reduction whose order (by the arithmetic of the classes) divides none
  of the possible orders proves the divisor not torsion; the order found
  there is otherwise the only one tried over the field of the residues,
  and only when its linear system is within the sizes above.
- **Sums over the roots when the field is large.** When the field of all
  the residues has degree above 12 (or the norms of the residues are the
  roots of a cubic), the logarithmic part is written as one `RootSum` for
  each irreducible factor `h` of the polynomial of the residues (of degree
  at most 24), `RootSum(h, Lambda(t, t/m*log(w(t, x, y))))` with `w` a
  function over `QQ(t)` of divisor `m*(Q_t - deg(Q_t)*I/g)` (`Q_t` the
  places of residue `t`, `I` the `g` points at infinity), the factors of
  degree one and the quadratic ones with real roots written explicitly
  (all the quadratic ones as sums with `rootsum=True`; with
  `rootsum=False` the closed forms are required and the answer is
  `None`). The sum of the logarithmic derivatives is checked exactly
  (traces over `QQ(x)`). When one of these divisors is not torsion by
  itself (possible for `n` not prime, or residues dependent over the
  rationals) only one orbit of places is tested, over its own field (of
  degree at most 24), when its residues are independent of the others
  over the rationals: `True` when its divisor is not torsion, `None`
  otherwise.
- **Parameters.** With symbolic parameters the Hermite reduction runs
  over the rational functions of the parameters, and the integral is
  decided for their generic values. The logarithmic part is found when
  the norms of the residues are rational functions of the parameters up
  to the powers of a parameter (`a**(1/3)` in the residues of
  `1/(x*(x**3 + a)**(1/3))`), or of one factor `u*a + v` linear in a
  parameter, with integers `u`, `v` (`(a + 1)**(1/3)` in those of
  `1/(x*(x**3 + a + 1)**(1/3))`; the integral is found with `u*a + v =
  delta**N` as a new parameter): the antiderivative is written with the
  principal roots of the parameters or of the `u*a + v`, an
  antiderivative for every value (`a = 0`, `u*a + v = 0` excepted, where
  it divides by zero). Two different such factors of one parameter, or a
  factor in two parameters (`a + b`), or norms algebraic over the
  parameters are not taken. Otherwise the answer is
  `True` when the integral is proved not elementary at one value where
  the reduced differential specializes well (the curve and the residues
  have good reduction there, so an elementary generic integral would
  specialize to an elementary one), and `None` else.

```python
>>> from sympy_extras.core import Rational
>>> from sympy_extras.integrals.trager import is_nonelementary_algebraic
>>> is_nonelementary_algebraic(1/((x - 2)*(x**3 + 1)**Rational(1, 3)), x)
True
>>> is_nonelementary_algebraic(1/((x - a)*(x**3 + 1)**Rational(1, 3)), x)
True
>>> is_nonelementary_algebraic(1/(x*(x**3 + 1)**Rational(1, 3)), x)
False
>>> is_nonelementary_algebraic(x/(x**3 - a)**Rational(2, 3), x)
False

```

### Torsion bounds for a square root over a number field

For an integrand rational in `x` and in one square root `y = sqrt(Q)`
(`Q` squarefree, of genus one or more), the logarithmic part needs a
multiple `k` of each residue divisor which is principal, over the field
`L` of the residues. The order of a torsion divisor divides a bound `B`
computed from the reductions of the curve modulo primes `p` of good
reduction, at a prime of `L` above `p` of residue degree `f`: the order
of the Jacobian over `F_(p^f)`, from its L-polynomial over `F_p`, is a
multiple of the order of every torsion point prime to `p` (the reduction
is injective on that torsion, Katz), and two primes or more give `B`
(`curves_torsion.torsion_bound`; the same bound serves the general curves
of `integrals.curves`). The choices:

- **Primes of any residue degree.** The primes of residue degree one come
  first; a field with few of them among the small primes also uses
  primes of larger degree (in the field of a root of `t**3 + t + 1` the
  primes above `5`, `7` and `19` have residue degree three), whose bounds
  are larger. The alternative, primes of degree one only, left such
  fields undecided.
- **More primes while they lower the bound.** Four primes at least (fewer
  when the bound is one), then more until two in a row leave it
  unchanged, six at most: a smaller bound saves the search of the large
  multiples, which is the costly part.
- **Multiples up to 144.** The divisors of `B` up to 144 are tried. With
  a larger bound only those are tried, and without a bound the multiples
  up to the former limit; the answer is then `None` when none is
  principal.
- **An isolated residue.** "No multiple is principal" proves the integral
  not elementary only for a residue outside the span over the rationals
  of the others (its divisor is then one of Trager's coordinate
  divisors); this is decided by the means of the roots of the minimal
  polynomials of the other residues over the field of the residue
  (`curves_torsion.isolated_root`). Otherwise the answer is `None`.

- **The orders of the reductions, when the classes are undecided.** When
  the classes of rational multiples above leave the integral undecided (no
  function within twelve multiples of a residue which is not summed over,
  a bound above 144, residues dependent over the rationals), the reduced
  differential goes to the algorithm of the curves `y**n = P` with `n = 2`
  (the section above): Trager's divisors over a basis of the span of the
  residues, each reduced modulo primes of the field of the residues
  (unramified, of residue degree one, of good reduction), its order there
  computed by the linear algebra or by Khuri-Makdisi's arithmetic of the
  divisor classes; two reductions of different orders, or an order which
  is not principal over the field, prove the divisor not torsion. The
  integral is then `True` without a bound on the torsion
  (`1/((x - 1)*sqrt(x**3 + 1))`, `1/(x*sqrt(x**5 + x + 1))`,
  `1/((x**2 - 2)*sqrt(x**4 + 1))`, undecided before), and an
  antiderivative found there is written in the square root of the
  integrand. The alternative, the multiples up to a fixed number, leaves
  these integrals undecided.
- **The closed forms of the residues within a time limit.** Writing the
  residues of a square root in radicals (the explicit logarithms) has ten
  seconds; beyond them the same reduction decides the integral. Residues
  whose closed forms do not give a field of degree at most twelve, or
  which are dependent over the rationals (`1/((x**3 - 2)*sqrt(x**3 + 1))`,
  residues `a_k` with `a_0 + a_1 + a_2 = 0`), are taken over the exact
  splitting field of the residue polynomial (built root by root, degree at
  most 24): the places, the residue divisors over a basis of their span,
  and their reductions as above. A non-torsion divisor, or a torsion one
  whose differential of the first kind does not vanish, proves the
  integral nonelementary; otherwise it stays undecided (an elementary
  integral there is not written).

```python
>>> from sympy_extras.functions import sqrt
>>> is_nonelementary_algebraic(1/((x**3 + x + 1)*sqrt(x**3 + 1)), x)
True
>>> is_nonelementary_algebraic(1/((x - 1)*sqrt(x**3 + 1)), x)
True
>>> is_nonelementary_algebraic(1/((x**3 - 2)*sqrt(x**3 + 1)), x)
True

```

### Parameters in G-function antiderivatives

`meijerint_indefinite(x**a, x)` gives SymPy's two cases,
`Piecewise((x**(a + 1)/(a + 1), Ne(a, -1)), (log(x), True))`. In the other
antiderivatives of the route (by parts, `x**a*erf(x)`) the parameters are
generic: the isolated values at which a denominator vanishes get their cases
from `indefinite_integral` (`sympy_extras/_special_values.py`), which calls
the route for the generic value and for each special value.

```python
>>> meijerint_indefinite(x**a, x)
(Piecewise((x**(a + 1)/(a + 1), Ne(a, -1)), (log(x), True)), True)

```

### Powers of sines and cosines with symbolic exponents

`sin(u)**n*cos(u)**m` with integers `n`, `m` of which one at least is a
symbol is integrated by the Gauss hypergeometric function of `sin(u)**2`,
with the factor `cos(u)**(m + 1)*(cos(u)**2)**(-(m + 1)/2)`, of modulus 1
and locally constant, which makes it an antiderivative for every complex
`u` (sympy/sympy#29836; the incomplete beta function `B(sin(u)**2; (n +
1)/2, (m + 1)/2)/2` of the issue holds where `sin(u)` and `cos(u)` are
positive only). The form fails at the negative odd `n`, an infinite family
written with `Mod(n, 2)`: there the form in `cos(u)**2` is a case of its
own, and when `m` is a negative odd integer too, the finite sum in `tan(u)`.
A numeric odd exponent is left to the substitution `v = cos(u)` or
`v = sin(u)`, which gives an elementary form with cases at the isolated
values of the other exponent.

```python
>>> from sympy_extras.functions import sin
>>> from sympy_extras.integrals.trigonometric import symbolic_sin_cos_antiderivative
>>> p = symbols('p', integer=True)
>>> symbolic_sin_cos_antiderivative(sin(x)**p, x).args[-1].expr
sin(x)**(p + 1)*cos(x)*hyper((1/2, p/2 + 1/2), (p/2 + 3/2,), sin(x)**2)/((p + 1)*sqrt(cos(x)**2))

```

### Undefined functions in definite integrals

An undefined function `f(x)` is taken as smooth, as in the series (see
[Series of undefined functions](#series-of-undefined-functions)): the
integral of an expression of undefined functions which has an antiderivative
without singular functions is that antiderivative between the ends
(sympy/sympy#6407). A function which has a pole in the range would make the
value wrong; nothing in an undefined function says where it has one.

```python
>>> from sympy_extras.core import Function
>>> from sympy_extras.integrals.integral import Integral
>>> f, t = Function('f'), Symbol('t')
>>> Integral(f(t).diff(t), t, 0, x).doit()
-f(0) + f(x)

```

### The numerical check of oscillating integrands

A value of a definite integral over an infinite range from the Meijer G
route (and from the others which are checked) is kept only when a
quadrature confirms it. The integrand `sin(g(x))*h(x)` or `cos(g(x))*h(x)`
is integrated by mpmath's `quadosc` with the period `2*pi/k` of its
asymptotically linear argument, `g(x) ~ k*x` (a slope which settles at
`x = 10**6, 10**9, 10**12`): `sin(a*sqrt(x**2 + b**2))/sqrt(x**2 + b**2)`
over `(0, oo)` is `pi*besselj(0, a*b)/2` for `a, b > 0`, a value the check
had no quadrature for, so that it was refused. Several such functions need
commensurate frequencies; a power of an oscillating factor, or an argument
which is not asymptotically linear (`sin(sqrt(x))`, `sin(x**2)` has its own
quadrature), gives no check and no value from these routes.

### Square roots of one plus a sine

`sqrt(A + A*sin(u))` and `sqrt(A - A*sin(u))`, `sqrt(A + A*cos(u))`,
`sqrt(A - A*cos(u))` with a linear `u` are `sqrt(2*A)*Abs(cos(v))` on the
real line, which has kinks; their antiderivative is written with
`k = floor(re(v)/pi)` so that it is continuous on the real line (the
antiderivative of a continuous function), and right at complex points off
the lines `re(v) = k*pi` (sympy/sympy#5677). `Abs(cos(v))` gives no
antiderivative for complex `x`; one without the floor jumps at every zero of
the radicand.

The kinks of such an integrand are nodes of the quadrature which checks a
definite value, found numerically when no exact point is known: the
integral over `(0, 2*pi)` is `8`. Over a real range the antiderivative has
`re(x)` written `x`, the same function there, so that the jumps of the floor
are located and the antiderivative is evaluated between them; the definite
integral takes this route first (it took a minute through the quarter
periods).

```python
>>> from sympy_extras.functions import sin
>>> indefinite_integral(sqrt(2 + 2*sin(x)), x)
-4*cos(x/2 - pi*floor((re(x)/2 + pi/4)/pi) + pi/4) + 8*floor((re(x)/2 + pi/4)/pi)
>>> definite_integral(sqrt(2 + 2*sin(x)), (x, 0, 2*pi))
8

```

### Amplitudes of the trigonometric elliptic integrals

`trigonometric_elliptic_antiderivative` (and the indefinite integration
through it) writes `Integral(R(sin(t), cos(t), sqrt(A + B*sin(t)**2)), t)`
so that the answer is real where the integrand is, by the signs of `A` and
`A + B`, the values of the radicand at `t = 0` and `t = pi/2`:

- both positive: the amplitude is `t`, the parameter `m = -B/A < 1`. A
  negative `m` is kept (`elliptic_f(x, -3)`, as Mathematica writes it):
  the imaginary-modulus transformation (DLMF 19.7.5) would give a
  parameter in `(0, 1)` but an amplitude `atan(sqrt(1 - m)*tan(t))`
  which jumps at `t = pi/2 + k*pi`, while `elliptic_f(t, m)` is real and
  continuous on the whole real line;
- `A > 0 > A + B`: the integrand is real around `t = k*pi` only. The
  reciprocal modulus (DLMF 19.7.4), amplitude `asin(sqrt(m)*sin(t))` and
  parameter `1/m`, times `cos(t)/sqrt(cos(t)**2)`, the sign of `cos(t)`,
  which is constant on each of these intervals and analytic next to them
  (`sign(cos(t))` is not analytic off the real line). The alternative,
  `elliptic_f(t, m)` with `m > 1`, is an antiderivative too, complex on
  every interval but the one around `0` (`manualintegrate` gives it);
- `A < 0 < A + B`: the same after `t = t' + pi/2`, amplitude
  `-asin(sqrt(m')*cos(t))`, the sign `sin(t)/sqrt(sin(t)**2)`;
- both negative: the integrand is imaginary on the real line; the answer
  for `-A - B*sin(t)**2` times `sqrt(-A - B*sin(t)**2)/sqrt(A +
  B*sin(t)**2)`, constant where the integrand is analytic;
- a characteristic `n > 1`, a pole of the integrand on the real line:
  `elliptic_pi(n, t, m)` has a constant imaginary part beyond the first
  pole; it is replaced by `F - Pi(m/n) + log(Q**2)/(4*p)`, `Q = (c*Delta
  + p*s)/(c*Delta - p*s)`, `p = sqrt((n - 1)*(n - m)/n)`: the logarithm
  of the square is real on the real line and continuous across `t = pi/2
  + k*pi` (the logarithm of `Q`, negative between the two poles around
  `pi/2`, would add `I*pi/(2*p)` there);
- parameters of unknown signs: the form of the first case, with
  `1/sqrt(A)` for an `A` known positive and `sqrt(1 - m*sin(t)**2)/sqrt(A
  + B*sin(t)**2)` otherwise; an antiderivative wherever the integrand is
  analytic, complex on some intervals for some values. The zeros of the
  coefficients are the special values of the parameters
  (`indefinite_integral` gives them their cases).

Where the integrand is real and continuous, the answer is continuous on
the real line, across `t = pi/2 + k*pi` too, except at the poles of the
integrand and at the jumps the indefinite integration writes in the
elementary terms of the odd parts (an `atan` of a `tan`). A pole of the
integrand in `sin(t)**2` whose roots are complex gives two conjugate
`elliptic_pi` with complex characteristics, whose sum is real.

```python
>>> from sympy_extras.functions import sin, sqrt
>>> from sympy_extras.integrals.elliptic_trigonometric import trigonometric_elliptic_antiderivative
>>> trigonometric_elliptic_antiderivative(1/sqrt(1 + 3*sin(x)**2), x)
elliptic_f(x, -3)
>>> trigonometric_elliptic_antiderivative(1/sqrt(1 - 4*sin(x)**2), x)
cos(x)*elliptic_f(asin(2*sin(x)), 1/4)/(2*sqrt(cos(x)**2))
>>> trigonometric_elliptic_antiderivative(1/sqrt(3*sin(x)**2 - 1), x)
-sqrt(3)*sin(x)*elliptic_f(asin(sqrt(6)*cos(x)/2), 2/3)/(3*sqrt(sin(x)**2))
>>> trigonometric_elliptic_antiderivative(1/((1 - 2*sin(x)**2)*sqrt(1 - sin(x)**2/3)), x)
sqrt(30)*log((sqrt(1 - sin(x)**2/3)*cos(x) + sqrt(30)*sin(x)/6)**2/(sqrt(1 - sin(x)**2/3)*cos(x) - sqrt(30)*sin(x)/6)**2)/20 + elliptic_f(x, 1/3) - elliptic_pi(1/6, x, 1/3)

```

### Conditions of measure zero in a definite integral

A case `Eq(x, c)` of the integrand (from an inner integral, such as the case
`y = 0` of the integral of `sin(x*y*z)` in `x`) weighs nothing in the
integral over `x`, and is dropped before integrating; a `Ne(x, c)` holds.
A `DiracDelta` keeps them (sympy/sympy#5741).

```python
>>> from sympy_extras.functions import Piecewise
>>> definite_integral(Piecewise((1, Eq(x, 0)), (x, True)), (x, 0, 1))
1/2

```

### Derivatives in a tower of the Risch algorithm

`recognize_derivative(a, d, DE)` decides whether `f = a/d` in `k(t)` is a
derivative up to a polynomial: whether some `g` in `k(t)` has `f - Dg` in
`k[t]`. Over the rational functions (`t = x`) every polynomial is a
derivative and this is Bronstein's criterion of Section 2.9 (all the
residues vanish); in a tower the polynomial part is not examined, since
deciding it is the integration of a polynomial (`tan(x)` gives `True`
although its integral is a logarithm). The poles are decided completely:
those at normal primes by Hermite reduction, of any order and with constant
zeros or not, those at the special primes of `exp` and `tan` by the Risch
differential equations (or the coupled systems) of their principal parts,
whose solutions are unique; the special primes of other monomials raise
`NotImplementedError`.

```python
>>> from sympy_extras.integrals.risch.risch import DifferentialExtension, recognize_derivative
>>> from sympy_extras.integrals.risch.tower import TowerPoly
>>> t = symbols('t')
>>> P = lambda e: TowerPoly.from_expr(e, t)
>>> tangent = DifferentialExtension.manual([TowerPoly.from_expr(1, x), P(t**2 + 1)])
>>> recognize_derivative(P(t), P(1), tangent), recognize_derivative(P(1), P((t**2 + 1)**2), tangent)
(True, True)
>>> exponential = DifferentialExtension.manual([TowerPoly.from_expr(1, x), P(t)])
>>> recognize_derivative(P(1), P(x*t), exponential)
False

```

### Laurent series in a tower

`laurent_series(a, d, F, n, DE)` gives the principal parts of `a/d` at the
zeros of `F` as expansions in powers of `t - alpha`, an algebraic notion in
which the elements of `k` are constants: the derivative of Bronstein's
`LaurentSeries` (Section 2.7) is `d/dt`, whatever the derivation of the
tower, and a special `F` is treated as any other. The sum of the principal
parts covers all the zeros of `F`, irrational and complex ones included.

```python
>>> from sympy_extras.integrals.risch.risch import laurent_series
>>> logarithm = DifferentialExtension.manual([TowerPoly.from_expr(1, x), P(1/x)])
>>> laurent_series(P(t), P((t - 2)**2), P(t - 2), 2, logarithm)
(TowerPoly(t, t), TowerPoly(t**2 - 4*t + 4, t), [TowerPoly(t, t), TowerPoly(1, t)])
>>> laurent_series(P(1), P((t**2 - 2)*(t - 1)), P(t**2 - 2), 1, logarithm)[:2]
(TowerPoly(t + 1, t), TowerPoly(t**2 - 2, t))

```

### Cases of the parameters in `meijerint_definite`

The theorems on G-functions give a value with a condition. Where the
condition fails at isolated values of the parameters (an inequation
`Ne(a**2/b**2, 1)`, or an unevaluated G-function of argument `|z| = 1`
between the expansions for `|z| < 1` and `|z| > 1`), `meijerint_definite`
integrates the problem again at the point and puts the case first,
`Eq(a, b)`; where the condition holds for one sign of a real parameter only,
the value at 0 and the value for the other sign (with `r = -t`, `t > 0`)
are computed too. A case whose integral is not found (it diverges, as
`exp(-r*x**2)` over the real line for `r <= 0`) is left out, and the
condition says where the value holds. The cases cost a tenth of the time
limit each; `cases=False` gives the generic answer alone (with its
condition, which is sufficient, not necessary).

```python
>>> from sympy_extras.functions import sin
>>> from sympy_extras.integrals.meijerint import meijerint_definite
>>> r = Symbol('r', real=True)
>>> meijerint_definite(sin(r*x)/x, x, 0, oo)
(Piecewise((0, Eq(r, 0)), (pi/2, r > 0), (-pi/2, r < 0)), True)
>>> meijerint_definite(sin(r*x)/x, x, 0, oo, cases=False)
(pi/2, r > 0)

```

### The sheet of a single-valued G-function

The theorems on G-functions write the argument of `G(eta*x)` as a polar
number, and their conditions bound `arg(eta)` on the Riemann surface of
the logarithm. For a G-function of period `2*pi` (single valued, such as
`exp(-z)`) every sheet gives the same function, and a coefficient whose
sheet is not known (`exp_polar(I*pi)*polar_lift(1 - q)`, from `exp((1 -
q)*x)`) is taken on the principal sheet, as the plain number `q - 1`:
the condition is `re(q) > 1`, the half plane where the integral converges.
SymPy keeps the polar form, and its condition `Abs(arg(1 - q) + pi) <
pi/2` is false for every real `q`.

```python
>>> from sympy_extras.core import Integer, Symbol, oo
>>> from sympy_extras.functions import exp
>>> from sympy_extras.integrals.meijerint import meijerint_definite
>>> q, u = Symbol('q'), Symbol('u')
>>> meijerint_definite(exp(u)*exp(-q*u), u, Integer(0), oo)
(1/(q - 1), re(q) > 1)

```

### A range scaled by a parameter

An integral over `(c*p, d*p)`, `c` and `d` real numbers, of a function of
`x/p` alone is `p` times the integral over `(c, d)`, by the map `x = p*t`,
for every `p`: of either sign, complex (the integral along the segment
from `c*p` to `d*p`), and `0`, where both are `0` although the integrand
is not defined there. No case and no condition is added.

```python
>>> from sympy_extras.core import Integer, Symbol, sqrt
>>> from sympy_extras.integrals.definite import definite_integral
>>> p, v = Symbol('p'), Symbol('v')
>>> definite_integral(sqrt(1 + v**2/p**2), (v, Integer(0), p))
p*(log(1 + sqrt(2)) + sqrt(2))/2

```

### The derivative with respect to a function

`diff(e, f(x))` takes `f(x)` as an independent variable, as in the calculus
of variations: `f(x).diff(x)` does not depend on it. The derivative of an
integral or a sum over `x` which contains `f(x)` is a functional derivative,
and is refused.

```python
>>> from sympy_extras.core import Function
>>> f = Function('f')
>>> (a*f(x)**2 + f(x).diff(x)).diff(f(x))
2*a*f(x)

```

A sum or a product over at most 1000 integers which applies `f` to its
index is written out first, and a substitution into `f` is made: `f(2)` is
then one of its terms (sympy/sympy#32058 SC8; SymPy's derivatives are 0).
Over a symbolic range `f(2)` is a term for some values of the limits only,
and the derivative is refused.

```python
>>> from sympy_extras.concrete.expr_with_limits import Product, Sum
>>> from sympy_extras.core import Subs
>>> kk = Symbol('kk', integer=True)
>>> Sum(x*f(kk)**2, (kk, 1, 3)).diff(f(2)), Product(f(kk), (kk, 1, 3)).diff(f(2)), Subs(f(x), x, 2).diff(f(2))
(2*x*f(2), f(1)*f(3), 1)

```

### Special polynomials of other monomials

The Risch differential equation over a monomial `t` needs every special
polynomial of `t` (a `p` dividing `Dp`): a solution may have any of them in
its denominator even when the equation has none. They are computed for the
linear monomials `Dt = eta*t + beta` (none, or the one `t - a0` with
`D(a0) = eta*a0 + beta`, found by a Risch differential equation over `k`)
and for the Riccati monomials (`deg(Dt) = 2`) which have one of degree one,
a rational root of `Dt` or, over `C(x)`, a rational solution of the Riccati
equation found by Kovacic's algorithm: one of them determines all the
others. A Riccati monomial over `C(x)` has none when the necessary
conditions of Kovacic's cases 1 and 2 both fail for its normal form
(`Dt = t**2 + x`, Airy's): the roots of special polynomials are algebraic
solutions of the Riccati equation, and there are at most two of them. For
`Dt = eta*P(t)` of degree 3 or more, with `P` of rational coefficients and
`eta` the derivative of an element of `C(x)`, they are the factors of `P`
(over the field of the parameters when the coefficients have some: `t**2 -
a**2` gives `t - a` and `t + a`); those of degree one are used, and those
of degree two with rational coefficients through the roots with their
square root, as for the Riccati monomials. Another factor `p` (`t**3 - 2`,
`t**2 - a`) is used without its roots: the special denominators and the
principal parts of integrals at `p` are computed in the residue field
`C(x)[t]/(p)`, on which `D` acts coefficientwise (a linear differential
system over `C(x)`), and the logarithms of its factors over the closure come
from the rational integral in `t` of `R(t)/p(t)` (`log(t**2 - a)/2` for the
integral of `t` with `Dt = t**2 - a`).

Over `QQ(x)` the Riccati monomials are decided completely (since round 30,
`integrals/risch/riccati.py`): Kovacic's cases 1 and 2, computed exactly
with the poles of `r` grouped by their irreducible factors over `QQ`, give
every algebraic solution of degree 1 or 2 (case 3 cannot occur for a
monomial). There may be none (`t**2 - x**2`, Weber's equation), two
conjugate over a constant extension `QQ(sqrt(d))` (`t**2 + 2/x**2`, with
`sqrt(-7)`), or one special polynomial of degree 2 irreducible over
`Qbar(x)` (`t**2 - 1/(4*x) + 3/(16*x**2)`, the roots `-1/(4*x) +-
1/(2*sqrt(x))`). In the second case the two special polynomials of degree
one are used with `sqrt(d)` in their coefficients, and the antiderivatives
keep it: `log(t - alpha)` with `alpha = (-1 + sqrt(-7))/(2*x)` and its
conjugate, or rational functions with `sqrt(7)*I` whose sum is real. They
are not rewritten into a real form. In the third case the polynomial of
degree 2 is used as a whole, as `t**3 - 2` is above: the principal parts in
the residue field `QQ(x)[t]/(q)` (where `D` no longer acts
coefficientwise), one logarithm `log(q)`, and the order of cancellation of
the Risch differential equations at `q` from a necessary condition at the
places of the curve of `q` (a bound, looser but sound when it is not
reached). A Riccati equation with more than two algebraic solutions does not
define a monomial, and the tower is refused with `NotImplementedError`. For
`deg(Dt) >= 3` over `QQ(x)`, with a rational leading coefficient and
polynomial coefficients, `Sirr` is empty when the residue theorem on the
curve of a would-be algebraic solution excludes it
(`integrals/risch/algebraic_solutions.py`: every orbit of the formal
solutions at infinity has a positive residue sum, while the poles at finite
points contribute negative residues): `t**3 + x`, `t**4 + x`, `t**3 + t -
x`. Since round 32 the orbits of the formal solutions at infinity are
taken in every union (the branches of an algebraic solution and its
conjugates over `QQ(x)` make one), with two conditions: the sum of their
traces is minus the number of poles at finite points (the residue theorem),
so an integer `<= 0`, and it is at most the sum of the exponents `mu` of
their leading terms, since the divisor of the solution has degree 0 (its
zeros at finite points number that difference). `Dt = t**3 + x*t + 1` has
the orbits `theta = -1/x + ...` (trace 0, `mu = -1`, excluded by the
second condition) and `theta = +-I*sqrt(x) + ...` (trace 1): no special
polynomial. A Riccati monomial whose derivative has its coefficients in
`QQ(x)` above a Liouvillian tower (primitive, hyperexponential,
hypertangent and linear monomials, and Riccati monomials with a special
polynomial of degree one: `Dt = t**2 + x` over `QQ(x, exp(x))`) has the
special polynomials it has over `QQ(x)`, plus at most one found over `k`
when there is a single one over `QQ(x)`: an algebraic solution over `k`
would be Liouvillian over `C(x)`, and Kovacic's theorem bounds the degree
over `C(x)` of the logarithmic derivative of a Liouvillian solution of `z''
= r*z` by 2 for a monomial (a special polynomial of degree 2 irreducible
over `Qbar(x)` is used over `QQ(x)` only: above it, `NotImplementedError`).
For the other nonlinear monomials (`t**3 + 1/x`,
`x*t**3 + 1`, Riccati monomials with parameters, with coefficients outside
`QQ(x)` such as `t**2 + exp(x)`, or above a monomial which is not
Liouvillian such as Airy's), and when a special polynomial is of the second
kind, the special part of the denominator raises `NotImplementedError`. It is never assumed that there is none, as
Bronstein's `IntegrateNonLinearNoSpecial` does: its proofs of
nonelementarity hold only when that is true.

`risch_integrate` integrates over these monomials (they come from towers
given with `extension=`) with the special polynomials found: the
nonelementary verdicts are proofs (Liouville's theorem, the uniqueness of the
principal parts at special polynomials of the first kind). The part left in
`k` is integrated over `k` with one choice of the free constants of the
logarithms of special polynomials (and, for a linear monomial, of the
polynomials `z` with `Dz` in `k`). Over `C(x)` every choice gives an
elementary integral and none is made. Over other fields the choice is made
by the parametric elementary integration over `k`
(`parametric.elementary_space`): the first point of the affine space of the
constants which give an elementary integral, when it is not empty (when it
is, no choice does, and the verdict over `k` is the verdict over `k(t)`).
`NotImplementedError` when `k` is a field that the parametric problem does
not handle (its top monomial not primitive, hyperexponential or a tangent).
An integrand of `k` skips the level of `t` only when that is exact: a
monomial labeled as an exponential, a logarithm, a tangent or an
arc-tangent of an element of `k` (Liouville's theorem), and a linear or
nonlinear monomial just above `C(x)`, over which every rational function
has an elementary integral. Otherwise it is integrated over `k(t)` all the
same, for the free directions of `t` (since round 32): `exp(x**2)` is
`D(exp(x**2)*t)` in a tower with `Dt = -2*x*t + 1`. Below a linear or
nonlinear monomial the levels which are primitive, hyperexponential or
hypertangent with one not labeled (`erf`, `Ei`, given by hand) go to the
parametric integration, which finds the constant of their `c*Dt`
(`exp(-x**2)` is `D(t2)` with `D(t2) = exp(-x**2)` under Airy's monomial). A
nonelementary verdict reached past a level which could not be decided so
(an unlabeled monomial with a linear or nonlinear one below it, a monomial
whose special polynomials are not known when the integrand is in `k`)
proves nothing over the tower, and raises `NotImplementedError` (before
round 32 such verdicts were returned, wrong ones among them).
The cancellation case of the polynomial Risch differential equation over a
nonlinear monomial without a constant root of `Dt` is solved over `C(x)` by
the rational solutions of linear differential equations (Abramov's
algorithm), and raises `NotImplementedError` over other fields.

When the parametric logarithmic derivative problem answers `Q*f = m*w +
Dv/v` with `Q != 1`, the only integer `n` with `f - n*w` a logarithmic
derivative is `m/Q`. The bound uses `m/Q` even when it is not proved, which
makes the bound looser but still sound. A cancellation degree that depends
on a parameter is not an integer, so it is ignored. This is the generic value
of the parameter, as everywhere in the Risch algorithm. For a linear monomial
that is not Liouvillian, the degree bound of the limited integration problem
is that of the primitive case, `deg(hn) + deg(hs) + max(0, 1 - mu)`. This is
one more than needed when `t - a0` is hyperexponential, but it needs no
differential equation to be solved.

```python
>>> from sympy_extras.core import symbols
>>> from sympy_extras.integrals.risch.risch import DifferentialExtension
>>> from sympy_extras.integrals.risch.tower import TowerPoly
>>> from sympy_extras.integrals.risch.specials import degree_one_special_primes
>>> v, w = symbols('v w')
>>> tower = lambda d: DifferentialExtension.manual([TowerPoly.from_expr(1, v), TowerPoly.from_expr(d, w)])
>>> degree_one_special_primes(tower(w + 1)), degree_one_special_primes(tower(w + 1/v))
([SpecialPrime(TowerPoly(w + 1, w))], [])
>>> degree_one_special_primes(tower(1 - w**2))
[SpecialPrime(TowerPoly(w + 1, w)), SpecialPrime(TowerPoly(w - 1, w))]
>>> degree_one_special_primes(tower(w**2 + v))
[]
>>> degree_one_special_primes(tower(w**2 - v**2))
[]
>>> degree_one_special_primes(tower(w**2 + 2/v**2))
[SpecialPrime(TowerPoly(w + (1 + sqrt(7)*I)/(2*v), w)), SpecialPrime(TowerPoly(w + (1 - sqrt(7)*I)/(2*v), w))]
>>> degree_one_special_primes(tower(w**3 + v))
[]
>>> degree_one_special_primes(tower(w**3 + v*w + 1))
[]
>>> degree_one_special_primes(tower(w**3 + 1/v))
Traceback (most recent call last):
...
NotImplementedError: The special polynomials of the nonlinear monomial w with Dt == w**3 + 1/v are not known.

```

### The elementary part of a nonelementary integral

`risch_integrate` and `risch_integrate_separate` return the whole remainder
as the nonelementary integral once a level of the tower proves the
integral not elementary: `risch_integrate(exp(x)*log(x) + exp(x)/x +
exp(exp(x**2)), x)` is the unevaluated integral of all of it.
`risch_integrate_partial` (round 32) goes on below that level: the parts
of the remainder at which the algorithm failed there are kept (a simple
part with residues which are not constants; the coefficients `p_i*t**i` of
an exponential whose Risch differential equations have no solution, each
term of their expanded sum tried alone; the leading coefficient of a
primitive polynomial which fails the limited integration problem, with its
power of `t`; the term `r1*t` of a tangent), and the part in the field
below is integrated on. The answer `(g, h)` has `f = D(g) + h`, `g`
checked by differentiation, and `h` has no elementary integral because `f`
has none. The split is not canonical (`h` may take any derivative of the
tower, and which terms of a coefficient fail depends on how it is
written), so it is a separate function: the forms of `risch_integrate`
stay those of SymPy's. A tangent whose coupled differential system fails
as a whole is not split (the parts would mix sines and cosines), nor an
exponential whose exponent may vanish for a value of a parameter.

```python
>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import exp, log
>>> from sympy_extras.integrals.risch.risch import risch_integrate, risch_integrate_partial
>>> x = symbols('x')
>>> f = exp(x)*log(x) + exp(x)/x + exp(exp(x**2))
>>> risch_integrate(f, x)
Integral(exp(x)*log(x) + exp(exp(x**2)) + exp(x)/x, x)
>>> risch_integrate_partial(f, x)
(exp(x)*log(x), exp(exp(x**2)))
>>> risch_integrate_partial(x*exp(x) + exp(x)/x, x)
((x - 1)*exp(x), exp(x)/x)

```

### Which solution of a Risch differential equation

A Risch differential equation `Dy + f*y == g` has either no solution in the
field or a whole line of them: two solutions differ by a solution of
`Dy + f*y == 0` (in an antiderivative `y*theta`, by a constant of
integration). `rischDE`, `solve_poly_rde` and the cancellation algorithms
return one of them, not a canonical one. The cancellation cases solved
through their parametric form (the hypertangent case with `sqrt(-1)` in the
field, the linear monomials other than `exp` and `log`, the nonlinear
monomials whose derivative has a constant root) take the first vector of
the nullspace with a nonzero coefficient of `g`. `param_rischDE` gives all of
them.

`sqrt(-1)` is in the field exactly when `I` appears in the equation or in
the derivations of the tower; then the constants are complex, and the
constants `ci` of the parametric problems range over the complex numbers.
Otherwise the constants are real, as Bronstein's hypertangent algorithms
require.

```python
>>> from sympy_extras.core import I
>>> from sympy_extras.integrals.risch.risch import DifferentialExtension, derivation
>>> from sympy_extras.integrals.risch.rde import cancel_tan
>>> from sympy_extras.integrals.risch.tower import TowerPoly
>>> tan_t = Symbol('t')
>>> tan_tower = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(tan_t**2 + 1, tan_t)])
>>> rde_b, rde_q = TowerPoly.from_expr(I - tan_t, tan_t), TowerPoly.from_expr(I*tan_t + x, tan_t)
>>> cancel_tan(TowerPoly.from_expr(I, tan_t), derivation(rde_q, tan_tower) + rde_b*rde_q, 1, tan_tower)
TowerPoly(I*t/2 + x + 1/2, t)

```

Here `t = tan(x)`, and `I*t + x` solves the same equation: the difference is
`(I*t + 1)/2`, a solution of `Dy + (I - t)*y == 0`.

### Parameters in the Risch algorithm

`risch_integrate` decides for a generic value of the parameters: a
parameter `y` is transcendental over the rationals, so it is no integer and
no rational number. `x**y*exp(x)`, written `exp(x)*exp(y*log(x))`, has no
elementary integral although `x**n*exp(x)` has one for every integer
`n >= 0`: these values are infinitely many, not isolated ones which a case
could list. Substitute the value first to integrate at one of them.

```python
>>> from sympy_extras.functions import exp, log
>>> from sympy_extras.integrals.risch.risch import risch_integrate
>>> risch_integrate(exp(x)*exp(y*log(x)), x)
Integral(exp(x)*exp(y*log(x)), x)
>>> risch_integrate(exp(x)*exp(2*log(x)), x)
(x**2 - 2*x + 2)*exp(x)
>>> risch_integrate(exp(x)*exp(y*log(x))*(x + y + 1), x)
x*exp(x)*exp(y*log(x))

```

The numerical constants are exact: `I` and the square roots of integers are
written in a basis over the rationals, the logarithms of rational numbers
over the primes and `I*pi` (`log(4)` is `2*log(2)`, `log(-1)` is `I*pi`),
and the exponentials of algebraic numbers and of polynomials in the
parameters on a basis of their exponents (`E` is `exp(1/2)**2`). Linear
independence over the rationals is then decided by the theorems which
cover it: Baker's (`1`, `pi` and the logarithms of multiplicatively
independent algebraic numbers), Lindemann–Weierstrass (the exponentials of
distinct algebraic numbers), Gelfond–Schneider (`2**sqrt(2)`, `exp(pi)`),
and for the parameters their transcendence (generic values). The cases
which these theorems leave open, `pi` with `E` (exponentials with
logarithms) and degree two or more in several logarithms (`pi**2` with
`log(2)`), are decided by Schanuel's conjecture, assumed by default (see
below). Euler's and Catalan's constants, about which the conjecture says
nothing (whether Euler's constant is irrational is open), raise
`NotImplementedError` with the reason.

```python
>>> risch_integrate(2**x + 3**x, x)
2**x/log(2) + 3**x/log(3)

```

The relations between the constants hidden by their notation are removed
before the algorithm works with them, in the integrand, in the derivations
of the tower and in the factorizations of the in-field algorithms
(`log_derivative_space`): related logarithms of rational numbers are
written over the primes, related exponentials of algebraic numbers as
powers of the exponentials of a basis of their exponents (symbols in the
computation, `exp(1/2)` and `E` the square of one), with the constants
which the tower takes out of `exp(x + 1/2)` and `log(4*x)`. Otherwise the
field would take `t - exp(1/2)` and `t**2 - E` for coprime, and the
integral of their product was `nan`.

```python
>>> from sympy_extras.core import E, Rational
>>> risch_integrate(1/(x*(log(4*x) - 2*log(2))*log(x)), x)
-1/log(x)
>>> F = risch_integrate(exp(x)/((exp(x) - exp(Rational(1, 2)))*(exp(2*x) - E)), x)
>>> (F.diff(x) - exp(x)/((exp(x) - exp(Rational(1, 2)))*(exp(2*x) - E))).equals(0)
True

```

`settings.assume_schanuel` is on by default (decision of 2026-12-30:
OpenAI published a proof of Schanuel's conjecture on 12 December 2026,
checked in Lean and not yet reviewed by mathematicians at the time; before,
the option was off and these cases were refused). Under it the constants
built from `pi`, the logarithms of algebraic numbers and the exponentials
of algebraic numbers (and their exponentials and logarithms again) are
algebraically independent unless the obvious relations bind them
(`exp(log(2)) == 2`, `log(4) == 2*log(2)`, `exp(I*pi) == -1`).
`configure(assume_schanuel=False)` restores the refusals. Euler's and
Catalan's constants are taken for transcendental numbers independent of
them and of each other only with `settings.assume_gamma_catalan = True`
(off by default: an assumption of its own, beyond the conjecture). The
antiderivatives found are checked by differentiation, so they do not
depend on the conjecture; a verdict "nonelementary" which used it holds if
the conjecture does (`sympy_extras.integrals.risch.constants.schanuel_uses`
counts the decisions taken by it).

```python
>>> from sympy_extras.core import EulerGamma, pi
>>> from sympy_extras.settings import configure
>>> risch_integrate(exp(pi*x) + exp(E*x), x)
exp(-1)*exp(E*x) + exp(pi*x)/pi
>>> with configure(assume_schanuel=False):
...     risch_integrate(exp(pi*x) + exp(E*x), x)
Traceback (most recent call last):
...
NotImplementedError: Deciding whether the constants E, pi are linearly dependent over QQ: the linear independence of E, pi over QQ is not known (no theorem covers exponentials and logarithms together).
>>> with configure(assume_gamma_catalan=True):
...     risch_integrate(x**EulerGamma*exp(x), x)
Integral(x**EulerGamma*exp(x), x)

```

A power with a constant irrational exponent, `x**pi`, `x**log(2)`,
`(x**2 + 1)**sqrt(2)`, is the exponential `exp(c*log(b))` of the tower
(`b**c` is that on its principal branch); where the logarithm of the base
is a sum of logarithms of the tower only up to a locally constant term
(`(x**2)**pi`, `x**pi*(2*x)**pi`), the ratio of the power to its
exponential is a constant symbol until the answer is written back.

```python
>>> risch_integrate(x**pi*log(x), x)
x**pi*(x*log(x) + pi*x*log(x) - x)/(1 + 2*pi + pi**2)
>>> risch_integrate(x**pi*exp(x), x)
Integral(x**pi*exp(x), x)

```

### The logarithm of a power in the Risch algorithm

`risch_integrate` writes the logarithm of a power `log(a**b)` of a function
`a` of the tower (`b` symbolic, irrational, depending on `x`, or rational
out of `(-1, 1]`) as `b*log(a) + c`, with `c = log(a**b) - b*log(a)` an
opaque constant of the field: `a**b` is `exp(b*log(a))`, so `c` is
`2*pi*I` times an integer which is constant on each region where the
functions are continuous, and its derivative is 0 there. The constant is
written back exactly, and the products in which it occurs are expanded so
that its `b*log(a)` cancels: the answer is written in the logarithms of
the integrand. SymPy replaces `log(a**b)` by `b*log(a)`, which is wrong
where `b*arg(a)` leaves `(-pi, pi]` (sympy/sympy#32193 RR4: its
antiderivative of `log(x)*log(x**(3/2))` has `F' - f = -2*pi*I` for
`x < 0`). For a rational `b` with `-1 < b <= 1` (`log(sqrt(x))`) the
identity `log(a**b) == b*log(a)` holds wherever both are defined, and is
used as it is.

```python
>>> from sympy_extras.core import Rational, symbols
>>> from sympy_extras.functions import log, sqrt
>>> from sympy_extras.integrals.risch.risch import risch_integrate
>>> x = symbols('x')
>>> risch_integrate(log(x)*log(x**Rational(3, 2)), x)
x*log(x)*log(x**(3/2)) - 3*x*log(x)/2 - x*log(x**(3/2)) + 3*x
>>> risch_integrate(log(sqrt(x))**2, x) == risch_integrate(log(x)**2/4, x)
True
>>> risch_integrate(log(x**Rational(5, 2))/log(x), x)
Integral(log(x**(5/2))/log(x), x)

```

The constant `c` is generic in the algorithm (a transcendental constant,
like a parameter), so the verdict is the one for the integrand on the
regions where `c != 0`: `log(x**(5/2))/log(x)` is `5/2` for `x > 0` but
`5/2 + 2*pi*I*k/log(x)` with `k != 0` where `arg(x)` passes `2*pi/5`,
whose integral needs `li(x)`; no elementary function is an antiderivative
on the whole plane, and `risch_integrate` says so (SymPy returned `5*x/2`).
`indefinite_integral` goes on to the other methods, which give
`5*x/2 + (log(x**(5/2)) - 5*log(x)/2)*Ei(log(x))`. The alternative, to
decide for `c == 0` only, would be right for `x > 0` alone.

A tower given to `risch_integrate` by `extension=DE` is left at the level
it had when the call returns or raises (SymPy leaves it at its lowest
level, so that a second call with it fails); the integration itself walks
down the levels.

### Nonelementary monomials in the Risch algorithm

A tower given by hand (`DifferentialExtension.manual`) may contain monomials
which are not labeled `'exp'`, `'log'`, `'tan'` or `'atan'` in `DE.exts`,
such as `erf(x)`, `Ei(x)`, `li(x)` or `Si(x)` with their derivatives
(`integrals/risch/parametric.py`). By Liouville's theorem, the remainder
`f` in `k` handed down past such a primitive, hyperexponential or
hypertangent monomial `t` has an elementary integral over `k(t)` exactly
when `f - c*Dt` (`Dt/t`, `Dt/(t**2 + 1)`) has one over `k` for some
constant `c`; `c == 0` is tried first and the space of the `c` is computed
(parametric elementary integration) only when it fails. The answer then
has the term `c*t` (`c*log(t)`, `c*atan(t)`). The structure theorems treat
such a monomial as an exponential or a logarithm when the in-field
algorithms find its argument, and leave it out when the integral of its
(logarithmic) derivative is not elementary; the cases in between
(`atan(x)` unlabeled) raise `NotImplementedError`.

```python
>>> from sympy_extras.integrals.risch.risch import DifferentialExtension
>>> from sympy_extras.integrals.risch.tower import TowerPoly
>>> from sympy_extras.integrals.risch.parametric import integrate_unlabeled
>>> t1, t2 = symbols('t1 t2')
>>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(-2*x*t1, t1),
...     TowerPoly.from_expr(t1, t2)], exts=['exp', None], extargs=[-x**2, None],
...     fa=TowerPoly.from_expr(x*t2, t2))
>>> integrate_unlabeled(x*t2, DE)
(t1*x/4 + t2*x**2/2 - t2/4, 0)

```

With `sqrt(-1)` in the field (`rewrite_complex=False` and `I` in the
integrand), `tan(g)` may be a rational function of the exponentials of the
tower (`tan(x/2) == -I*(exp(I*x) - 1)/(exp(I*x) + 1)`), and `exp(I*x)`
one of `tan(x/2)` but not of `tan(x)`: the tower is then rebuilt with
`tan(x/2)` in the place of `tan(x)` rather than refused as algebraic.

### Antiderivatives with error functions

`erf_integral(f, x)` (`integrals/risch/error_functions.py`) decides whether
an integrand of the Risch algorithm has an antiderivative in terms of
elementary functions and error functions, by the extension of Liouville's
theorem of Singer, Saunders and Caviness and the candidates of Cherry's
algorithm: the candidate `D(w)*exp(B)` with `c - B == k*w**2` integrates to
`exp(c)*sqrt(pi)*erf(sqrt(k)*w)/(2*sqrt(k))`. The choices:

- *Which function.* `k > 0` gives `erf`, `k < 0` gives `erfi`, `k ==
  -I*kappa` with a real `kappa` gives the Fresnel integrals `S` and `C`;
  any other `k` gives `erf` of a complex argument. A real integrand (no
  `I`) with a complex answer is given its real part, `(F + F*)/2` with the
  conjugation `I -> -I` for a real `x` and real parameters (an
  antiderivative of `(f + f*)/2 == f` whatever the branches); the answer
  may still have conjugate `erf` at complex arguments
  (`exp(-x**2)*sin(x)`).
- *Parameters are generic*, as in the Risch algorithm: `exp(-y*x**2)` gives
  `sqrt(pi)*erf(sqrt(y)*x)/(2*sqrt(y))`, and `exp(-y*x**2)/x` is "not
  expressible" for a generic `y` (at `y == 0` it is `1/x`). The special
  values are the cases of `indefinite_integral`. Under
  `settings.assume_schanuel` (on by default) the verdicts hold if the conjecture does;
  it makes `pi` (of the derivatives of `erf`) independent of `E` and
  `log(2)` too, so `log(2)*erf(x)/x` is decided (undecided without it;
  `EulerGamma*erf(x)/x` stays undecided).
- *Verdicts.* `verdict` is `True` with an antiderivative checked by
  differentiation, `False` only when the candidates are complete (each
  exponential with an argument free of the exponentials, logarithms and
  arc-tangents with derivatives free of them, the error functions of the
  integrand independent and no normal denominator next to them in the
  exponentials of their derivatives, the values of `c` in the square
  completions in the field of the constants), `None` (undecided)
  otherwise. Any number of error functions may be in the integrand
  (`x*erf(x)*erf(2*x)` has no antiderivative with error functions); the
  Fresnel integrals of the integrand are error functions of complex
  arguments, the answer written back with `S` and `C`. With logarithms of
  one linear `p == a*x + b` in the exponent (Knowles' case,
  `exp(-log(x)**2)`) the shifts `p**s` of the candidates are bounded by the
  substitution `p == exp(y)` (the verdicts carry over: `d/dy ==
  (p/a)*d/dx` gives the same field, constants and extensions) or, for `p
  == x`, by the degree in `x`, so `exp(-log(x)**2)/(x + 1)` is proved to
  have none; with logarithms of two bases in the exponent
  (`exp(-log(x + 1)**2)*log(x)`) the shifts are tried in a window only:
  answers, no proofs. The integrand is decided in `x` first and in `y ==
  log(p)` when that is undecided (`x` keeps the cases which the
  substitution would put into the exponents, `exp(-x**2)` becoming
  `exp(-exp(2*y))`).
- *Radicals.* Rational powers of one linear `a*x + b` are integrated in `u
  == (a*x + b)**(1/q)` (principal powers, so `(a*x + b)**(p/q) == u**p` on
  every branch), and the verdicts carry over.
- *The parametric equations.* The parametric Risch differential equations
  under the candidates are solved with a basis of their solution space
  (`prde_cancel_liouvillian`: at most one element per right hand side plus
  one per degree), not with SymPy's descent, which appends the unknowns of
  each degree to the right hand sides and doubled them at each degree and
  level: the same solutions, and `erf(x)*erf(2*x)*erf(3*x)` is decided in
  a fraction of a second rather than running out of memory (gaps round,
  task EP). The output `(h, A)` of the function is not SymPy's: `A == [I |
  -C]` with the constants `C` of the basis. The hypertangent cancellation
  (`prde_cancel_tan`) recurses on a basis of the constants its coupled
  system allows, not on all its right hand sides.

```python
>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import erf, exp, log, sin, sqrt
>>> from sympy_extras.integrals.risch.error_functions import erf_antiderivative, erf_integral
>>> x = symbols('x')
>>> erf_antiderivative(sin(x**2), x)
sqrt(2)*sqrt(pi)*fresnels(sqrt(2)*x/sqrt(pi))/2
>>> erf_antiderivative(erf(x)**2, x)
x*erf(x)**2 - sqrt(2)*erf(sqrt(2)*x)/sqrt(pi) + 2*exp(-x**2)*erf(x)/sqrt(pi)
>>> erf_antiderivative(exp(-x)/sqrt(x), x)
sqrt(pi)*erf(sqrt(x))
>>> erf_integral(exp(-x**2)*log(x), x).verdict
False
>>> erf_integral(exp(-log(x)**2)/(x + 1), x).verdict
False
>>> erf_integral(x*erf(x)*erf(2*x), x).verdict
False
>>> erf_integral(erf(x)*erf(2*x)*erf(3*x), x).verdict
False

```

### Logarithmic integrals in the Risch algorithm

`li_integrate` and `li_antiderivative`
(`sympy_extras.integrals.risch.logarithmic_integrals`, integration round 31,
task S2) look for an antiderivative `elementary + Sum(c*Ei(z))` and decide
when there is none (Cherry's procedure on the theorem of Singer, Saunders
and Caviness). Choices:

- `Ei` of complex arguments is part of the class: a real integrand may get
  a sum of complex conjugates, real on the real line, rather than no
  answer. Refusing it would make the answer depend on the field of the
  constants.
- The pairs `c1*Ei(I*u) + c2*Ei(-I*u)` are written with `Si(u)` and `Ci(u)`,
  the pairs `c1*Ei(u) + c2*Ei(-u)` with `Shi(u)` and `Chi(u)`, and
  `Ei(log(w))` as `li(w)`: the same derivatives. Other arguments keep `Ei`:
  `Ei(2*log(x))` rather than `li(x**2)`, an antiderivative of `x/log(x)`
  for all complex `x`, where `li(x**2)` is one only where `log(x**2) ==
  2*log(x)`.
- Integrands with parameters (integration round 32, task PL) are integrated
  for generic values (the parameters are transcendental constants of the
  field), and the isolated values where the answer is undefined while the
  integrand is not get `Piecewise` cases, the integrand integrated again
  there (`exp(a*x)/x` gives `Piecewise((Ei(a*x), Ne(a, 0)), (log(x),
  True))`), as everywhere in the package. The verdict `'none'` needs
  every value: with parameters it is `'undecided'` (`exp(a*x)/log(x)` has
  none for `a != 0` and `li(x)` at `a == 0`; the values where one appears
  are not looked for). Before, integrands with parameters were refused.
- The verdict `'none'` is a proof only over the towers where the
  candidates are proved to be all: logarithms over anything, exponentials
  of rational functions over exponentials of rational functions. Elsewhere
  (`exp(exp(x))`, `x**x`) some candidates are tried and a failure is
  `'undecided'`.

```python
>>> from sympy_extras.functions import exp, log, sin
>>> from sympy_extras.integrals.risch.logarithmic_integrals import li_antiderivative, li_integrate
>>> li_antiderivative(exp(x)/(x**2 + 1), x)
-I*exp(I)*Ei(x - I)/2 + I*exp(-I)*Ei(x + I)/2
>>> li_antiderivative(sin(x)/x**2, x)
Ci(x) - sin(x)/x
>>> li_antiderivative(x/log(x), x)
Ei(2*log(x))
>>> li_integrate(exp(x**2), x).verdict
none
>>> a = symbols('a')
>>> li_antiderivative(exp(a*x)*log(x), x)
Piecewise((exp(a*x)*log(x)/a - Ei(a*x)/a, Ne(a, 0)), (x*log(x) - x, True))
>>> li_integrate(exp(a*x)/log(x), x).verdict
undecided

```

### Dilogarithms over a tower of logarithms

`dilog_integrate(f, x)` (`integrals/risch/polylogarithms.py`) decides
whether a polynomial in logarithms, `atan`, `acot`, `atanh` and `acoth` of
rational functions of `x` has an antiderivative in elementary functions and
dilogarithms (Baddoura's theorem in the form of Kaur and Srinivasan). Its
choices:

- an antiderivative is written only when the roots it needs (of the
  denominators and of the arguments of the logarithms) are found in
  radicals; otherwise the decision is `expressible == True` with
  `antiderivative == None` (an irreducible quintic denominator), since the
  theorem proves that one exists;
- "no antiderivative" (`expressible == False`) is a proof only when the
  coefficients are rational numbers: with parameters, radicals or other
  constants (`pi`, `log(2)`) the linear system is solved over a field in
  which they are independent indeterminates, which proves the verdict only
  for generic values (at `a == 0` the integrand `log(x)*log(1 - a*x)/x`
  vanishes), and the decision is `expressible == None` with the generic
  verdict in `reason`;
- the theorem is the one for *transcendental* dilogarithmic-elementary
  extensions (no algebraic step); Hebisch extends the principle to
  algebraic extensions, which the procedure does not decide;
- inverse tangents keep `I*Li2(I*X)` terms: the inverse tangent integral
  `(Li2(I*x) - Li2(-I*x))/(2*I)` has no form in dilogarithms of real
  arguments; the pairs which have one are put back together
  (`log(1 - I*X) + log(1 + I*X) == log(1 + X**2)`, `log(1 + I*X) -
  log(1 - I*X) == 2*I*atan(X)`, `Li2(I*X) + Li2(-I*X) == Li2(-X**2)/2`,
  identities of the principal branches on the whole plane);
- `log(A)/(x - b)` with `c = A(b) > 0` is written `log(c)*log(x - b) -
  Li2(1 - A/c)` (exact, since `log(A) == log(c) + log(A/c)` for `c > 0`),
  otherwise, for a linear `A`, `log(A)*log(1 - A/c) + Li2(A/c)`; both are
  identities of derivatives at every point where the functions are
  analytic, so no branch is chosen, and the answer may jump by a constant
  across a cut, as any antiderivative with logarithms.

```python
>>> from sympy_extras.functions import atan, log
>>> from sympy_extras.integrals.risch.polylogarithms import dilog_integrate
>>> dilog_integrate(log(x)/(x - 2), x).antiderivative
log(2)*log(x - 2) - polylog(2, 1 - x/2)
>>> dilog_integrate(atan(x)/x, x).antiderivative
I*polylog(2, -I*x)/2 - I*polylog(2, I*x)/2
>>> d = dilog_integrate(log(x)/(x**5 - x - 1), x)
>>> d.expressible, d.antiderivative
(True, None)
>>> dilog_integrate(log(x)*log(1 - y*x)/x, x).expressible is None
True

```

### Polylogarithms of weight 3 and more

`polylog_integrate(f, x)` (`integrals/risch/polylogarithms.py`, integration
round 32, task PL) runs the dilogarithm decision and then
`higher_polylog_integrate` (`integrals/risch/higher_polylogarithms.py`),
which looks for an antiderivative in logarithms and `polylog(k, g)` of any
order. Its choices:

- *No verdict beyond the weight 2.* Baddoura's theorem decides the
  dilogarithms; for `Li_n`, `n >= 3`, no Liouville theorem is known over a
  tower of logarithms (Hebisch, arXiv:1810.05865, proves the principle for
  the dilogarithm, and for the polylogarithms only the descent through
  exponentials), and Goncharov's criteria on the symbol decide a pure
  function modulo products, not an integral in elementary functions and
  polylogarithms. An answer not found (`log(x)*log(1 - x)*log(1 + x)/x`)
  is `None` with `dilogarithmic == False`: the weight 3 is proved needed,
  nothing more. The alternative, a verdict relative to the candidates
  (cross-ratios of the letters), would be a statement about the search,
  not about the integral.
- *Exact on the whole plane.* The answer is found in a free differential
  ring whose generators are literal nodes: `log(x + 1)`, `log(-x)` and
  `log(x/(x + 1))` are three independent generators, and no identity
  between values of logarithms (`log(x/(x + 1)) == log(x) - log(x + 1)`,
  false for `-1 < x < 0` on one side of the cut) is used; the identities of
  the ring are those of the derivatives, which hold on every branch. So the
  answer may contain `log(-x)` and `polylog(3, x + 1)` (complex for `x > 0`,
  real for `-1 < x < 0`) where a form real for `x > 0` exists only on part
  of the plane; it is an antiderivative everywhere, up to a constant on
  each region the cuts cut out. The alternative, real forms on an interval,
  needs the region of the user.
- *Complex arguments.* An inverse tangent is written `I*(log(1 - I*z) -
  log(1 + I*z))/2` (principal branches) and its integrals keep
  `polylog(n, I*z)` and `polylog(n, -I*z)`: `Im(polylog(3, I*x))` (the
  inverse tangent integral) has no form in polylogarithms of real
  arguments. The pairs `polylog(n, I*X) + polylog(n, -I*X)` are written
  `2**(1 - n)*polylog(n, -X**2)`.
- *The shortest answer of the first ansatz.* The candidates are tried by
  stages (the polylogarithms of the integrand, of the arguments of its
  logarithms and of the real polynomials `(x - a)/(b - a)` first, then the
  real cross-ratios, then the complex ones; the logarithms `log(1 - g)`
  which are no logarithm of the integrand or of a letter last), and the
  unknowns of a solution are dropped one at a time while one remains: the
  answer is short, not the shortest.

```python
>>> from sympy_extras.functions import atan, log, polylog
>>> from sympy_extras.integrals.risch.polylogarithms import polylog_integrate
>>> polylog_integrate(log(1 + x)**2/x, x).antiderivative
log(-x)*log(x + 1)**2 + 2*log(x + 1)*polylog(2, x + 1) - 2*polylog(3, x + 1)
>>> polylog_integrate(atan(x)*log(x)/x, x).antiderivative
I*log(x)*polylog(2, -I*x)/2 - I*log(x)*polylog(2, I*x)/2 - I*polylog(3, -I*x)/2 + I*polylog(3, I*x)/2
>>> d = polylog_integrate(log(x)*log(1 - x)*log(1 + x)/x, x)
>>> d.dilogarithmic, d.antiderivative
(False, None)

```

### Parameters on a general curve

Trager's algorithm on the curve of several or nested radicals
(`sympy_extras.integrals.curves`, integration round, task T2) takes
parameters as constants: the field of constants is that of the rational
functions of the parameters, so the answers hold for generic values of the
parameters, all but those where a polynomial in them vanishes, as in
`trager.py` and the Risch algorithm. The elementary part of the Hermite
reduction is an antiderivative wherever it is defined (`1/a` below fails at
`a = 0` only); an integral is proved not elementary by Trager's criterion at
infinity or when what is left is a nonzero differential of the first kind,
and these verdicts can fail at the special values (`(x**2 - a)**(1/3)` is
`x**(2/3)` at `a = 0`). The logarithmic part (integration round 30, task
TP, `sympy_extras.integrals.curves_parametric_logs`) is computed over the
splitting field of the residues over the field of the parameters: the
residues are algebraic functions of the parameters, their coefficients
and the arguments of the logarithms are written with radicals of the
parameters (`sqrt(a**2 + 1)`, `a**(1/3)`), and every verdict holds for
generic values. Whether a divisor of the residues is torsion is read at a
good specialisation of the parameters (same degree and genus, poles
distinct and unramified): the order found there is the generic order
when the divisor is torsion, and a divisor whose specialisation is not
torsion is not torsion. The values of the parameters where the divisor
becomes torsion (on a curve of genus one, infinitely many) get no cases:
the answer is for generic values, as for the Risch algorithm with
parameters. When the field of the residues has degree above 12, a pole
with a nonzero residue ramifies, or no good specialisation is found, the
integral is undecided (`None`) and `curve_reduce` returns the Hermite
part with what is left; a field of the residues without a tower of
binomials and quadratics gives the verdict only (`curve_antiderivative`
returns `None`). On a curve without parameters and with one pole which
moves with them, Trager's torsion test also runs at two specialisations
of the parameters when the logarithmic part takes longer than the time
limit (`1/((x - a)*(x**3 + 1)**(1/3))`, from `a = 2`). A radical of the
parameters alone, or a curve whose constants are larger than the field of
the parameters (`sqrt(a*x**2)`), is refused. Substitute the value first to
integrate at one value.

```python
>>> from sympy_extras.core import Rational
>>> from sympy_extras.functions import sqrt
>>> from sympy_extras.integrals.curves import (curve_antiderivative, curve_reduce,
...     is_nonelementary_on_curve)
>>> a = symbols('a')
>>> curve_antiderivative(1/(sqrt(x + a) + sqrt(x - a)), x)
(a*sqrt(-a + x) + a*sqrt(a + x) - x*sqrt(-a + x) + x*sqrt(a + x))/(3*a)
>>> is_nonelementary_on_curve((x**2 - a)**Rational(1, 3), x)
True
>>> curve_reduce((x**2 - a)**Rational(1, 3), x)
(3*x*(-a + x**2)**(1/3)/5, -2*a/(5*(-a + x**2)**(2/3)))
>>> curve_antiderivative(1/((x - a)*sqrt(x**2 + 1)), x)
log((a**2*x - a*sqrt(a**2 + 1)*sqrt(x**2 + 1) + a)/(-a*sqrt(a**2 + 1) + x*sqrt(a**2 + 1)))/sqrt(a**2 + 1)
>>> is_nonelementary_on_curve(x/((x**2 - a)*sqrt(x**4 + 1)), x)
False
>>> is_nonelementary_on_curve(1/((x - a)*(x**3 + 1)**Rational(1, 3)), x)
True
>>> is_nonelementary_on_curve(1/((x - 1)*sqrt(x**3 + a)), x)
True

```

### The range of a Meijer G representation

`rewrite_single` (and so `meijerint_definite`, `meijerint_indefinite`)
writes a function as G-functions only where the representation is the
principal value of the function (task MA of the Meijer G work). `atan`,
`acot` and `asinh` of `t = p*x**q` hold for `Re t > 0` and carry the
condition `|arg p| < pi/2`; `polylog(n, t)` is written for `t < 0` only (on
`t > 1` the G-function is not the principal value, and `polylog(n, x)`
over `(0, 1)` gets no formula); `asin`, `acos` and `acosh` and the Jacobi
and Legendre polynomials only together with the step which cuts them where
their argument is 1 (`acos(x)*Heaviside(1 - x)`); `hyper(a, b, w)` with
`p = q + 1` only for a negative `w`, and not at all with a parameter which
is a nonpositive integer. A function with a rule `rewrite('meijerg')` is
rewritten by it (of a `Piecewise` whose first cases are isolated values of
the parameters, the last case written with G-functions, under the negation
of the conditions before it: the generic form for generic parameters), the
representation checked numerically at sample values of the parameters and
refused when it does not agree there. A formula of the table with a term
which fails is refused as a whole (SymPy keeps the other terms).
`asin(t)*Heaviside(1 - t)` is two G-functions whose integrals are taken
term by term: `asin(x)/x` over `(0, 1)` gets no value from this method.

```python
>>> from sympy_extras.core import Integer, oo, symbols
>>> from sympy_extras.functions import airyai, polylog
>>> from sympy_extras.integrals.meijerint import meijerint_definite, rewrite_single
>>> u = symbols('u', positive=True)
>>> meijerint_definite(airyai(u), u, Integer(0), oo)
(1/3, True)
>>> rewrite_single(polylog(2, u), u, False) is None
True

```

### Integrals of series of exponentials

`meijerint_series` integrates over `(0, oo)` a factor such as `1/cosh(x)` or
`1/(exp(x) + 1)` as a series of exponentials, term by term. Where the
series of the termwise integrals diverges (`1/cosh(x)**2` gives `2 - 4 + 6
- ...`), its Abel sum is the value: the integral of `h(x)*f(x)` is the
limit of the integrals of `h(x)*f_r(x)`, `f_r` the expansion with the ratio
`r*w`, by dominated convergence, and the closed form is continuous in `w`.
The conditions returned are sufficient, not necessary: each Lerch series
`sum((k + a)**(j - s))` at the ratio 1 asks `re(s) - j > 1`, which leaves out
the isolated values where the divergences of two series cancel. A difference
of Hurwitz zeta values whose poles cancel at `s = 1` is written with Lerch's
transcendent, which is entire in `s` (the Dirichlet beta function is
`lerchphi(-1, s, 1/2)/2**s`); at a number it is evaluated. An integral which
converges only conditionally (`sin(1/x)` in the rest) is not claimed.

```python
>>> from sympy_extras.functions import cosh
>>> from sympy_extras.integrals.meijer_series import meijerint_series
>>> t = Symbol('t', positive=True)
>>> meijerint_series(1/cosh(t)**2, t), meijerint_series(t**(a - 1)/cosh(t), t)
((1, True), (2**(1 - a)*gamma(a)*lerchphi(-1, a, 1/2), re(a) > 0))

```

### Inverse Laplace transforms of growing exponentials

`exp(-c*x)*F(x)` is the Laplace transform of `f(t - c)*Heaviside(t - c)` for
a real `c >= 0`; for `c > 0` (or a complex `c`) `exp(c*x)*F(x)` is the
transform of no function supported on `t >= 0` (it does not tend to 0 as
`x` grows), and `meijerint_inversion` returns `None` (SymPy's
`Heaviside(t + 2)` for `exp(2*x)/x` is wrong: its transform is `1/x`). A
symbolic shift gets the condition `c >= 0` (here `d >= 0`). A quotient of gamma functions
is inverted as a function of `exp(-t)` only when it vanishes for `t < 0`.

```python
>>> from sympy_extras.integrals.meijerint import meijerint_inversion
>>> t, d = Symbol('t'), Symbol('d', real=True)
>>> meijerint_inversion(exp(2*x)/x, x, t) is None
True
>>> meijerint_inversion(exp(-d*x)/x, x, t)
(Heaviside(-d + t), d >= 0)

```

### Inverse Laplace transforms at the origin

The G-functions of `meijerint_inversion` expand to forms like `t**2*(cos(t)/t
+ sin(t)/t**2)`, `nan` at `t = 0` although the function is continuous there.
An integer power of `t - c` (the origin or the shift of an `exp(-c*x)`) is
multiplied into a sum in the same product when this cancels powers of `t -
c`: a positive one when a term of the sum has a negative power, a negative
one when every term, its products distributed, has the power as a factor
(known bugs, batch 39: the inverse of `1/(x**2 + x + 1)**2` was `2*t*(-3*cos(..)
+ 2*sqrt(3)*sin(..)/t)*exp(-t/2)*Heaviside(t)/9`). A quotient which is `0/0`
at the point whatever the form (`sin(t)/t`, the inverse of `atan(1/x)`;
Bessel functions over powers of `t`) stays: its value at that single point,
which the transform does not see, is its `limit`.

```python
>>> from sympy_extras.functions import atan
>>> meijerint_inversion(1/(x**2 + x + 1)**2, x, t)[0].subs(t, 0)
0
>>> meijerint_inversion(1/(x*(x**2 + 1)**2), x, t)
(2*(-t*sin(t)/4 - cos(t)/2 + 1/2)*Heaviside(t), True)
>>> meijerint_inversion(atan(1/x), x, t)
(sin(t)*Heaviside(t)/t, True)

```

### The inverse Mellin transform at a jump

`inverse_mellin_transform` writes each G-function as the sum of the residues
left of the contour for the small values of `x` and of those right of it for
the large ones; when the two differ, the value is a `Piecewise` in `x < x0`
and `x > x0`. At `x0` the inversion integral converges to the mean of the
one-sided limits (the Mellin inversion theorem, Paris and Kaminski,
*Asymptotics and Mellin–Barnes integrals*, 3.1), which is the value given
there; where the function is continuous the two first cases merge (`x <=
x0`). When a limit is not found, the G-function at `x0` stays unevaluated.
The alternative, leaving `x0` out, would make a function defined almost
everywhere only.

```python
>>> from sympy_extras.integrals.meijer_transforms import inverse_mellin_transform
>>> s = Symbol('s')
>>> inverse_mellin_transform(1/s, s, x, (0, oo))
(Piecewise((1, x < 1), (0, x > 1), (1/2, True)), True)
>>> inverse_mellin_transform(1/(s*(s + 1)), s, x, (0, oo))
(Piecewise((1 - x, x <= 1), (0, True)), True)

```

### The normalisation of the sine, cosine and Hankel transforms

`sine_transform` and `cosine_transform` are `sqrt(2/pi)` times the integrals
of `f(t)*sin(w*t)` and `f(t)*cos(w*t)` over `(0, oo)`, and
`hankel_transform` is the integral of `f(r)*besselj(nu, k*r)*r`: SymPy's
normalisations, under which each transform is its own inverse (the inverse
functions compute the same integral with the roles of the variables
exchanged). The transform variable is taken positive.

```python
>>> from sympy_extras.integrals.meijer_transforms import sine_transform
>>> w, p = Symbol('w', positive=True), Symbol('p', positive=True)
>>> sine_transform(exp(-p*t), t, w)
(sqrt(2)*w/(sqrt(pi)*(p**2 + w**2)), True)

```

### The sign of the variable of the sine, cosine and Hankel transforms

The transforms are computed for a positive variable, and a symbol without
assumptions is taken positive, as in SymPy: its value is the formula for a
positive variable. A variable declared negative or real gets the value the
parity of the kernel gives: the cosine transform is even and the sine
transform odd in `w`, and `J_nu(-z) = (-1)**nu*J_nu(z)` for an integer order
`nu`. A real `w` keeps the formula when it has that parity and is written
with `Abs(w)` (and `sign(w)` for the sine) otherwise; the sine transform is
0 at `w = 0`. The Hankel transform of another order is given for a positive
variable only. The formula for a positive variable was given before for any
symbol (sympy/sympy#32173 MH6): the cosine transform of `t**(-1/3)` at a
negative `kn` was complex where the transform is real. The alternative, a
condition `w > 0` on every result of a symbol without assumptions, would
burden the common case where the variable is a frequency.

```python
>>> from sympy_extras.integrals.meijer_transforms import cosine_transform
>>> cosine_transform(t**Rational(-1, 3), t, Symbol('kn', negative=True))
(sqrt(2)*gamma(2/3)/(2*sqrt(pi)*(-kn)**(2/3)), True)
>>> sine_transform(t**Rational(-1, 3), t, Symbol('wr', real=True))
(Piecewise((0, Eq(wr, 0)), (sqrt(2)*sqrt(pi)*sign(wr)/(Abs(wr)**(2/3)*gamma(1/3)), True)), True)

```

### A pole of the inverse Mellin transform on an undecided side

`inverse_mellin_transform` writes each term of the transform as a
G-function, whose Mellin-Barnes integrand has poles on both sides of the
contour; the result is the inverse over the given strip only when the strip
separates them. That is the condition returned: a pole whose position
relative to the strip is not decided (a symbolic `a` in `1/(s - a)`) gives
the condition under which the strip lies on the side it was put on, and no
inverse when that is impossible (`1/(s - a)` over `(0, oo)` with the pole put
right of the strip). The terms of a sum are inverted on one line of a finite
strip when their poles in the strip cancel in the sum, and not at all over
an infinite strip with such poles. Before (sympy/sympy#32173 MH5, MH1) the
undecided pole was put right of the strip with a condition checked at one
point only, and the terms of `(2**s - 1)/s` were inverted on two different
strips. The alternative, a `Piecewise` over the side of the pole, would need
the inverse for both sides, which the rewriting into G-functions does not
give.

```python
>>> from sympy_extras.integrals.meijer_transforms import inverse_mellin_transform
>>> s, pole = Symbol('s'), Symbol('a')
>>> inverse_mellin_transform(1/(s - pole), s, x, (0, 1))
(Piecewise((0, x < 1), (-1/x**a, x > 1), (-1/2, True)), (1 <= re(a)) & (re(a) > 1/2))
>>> inverse_mellin_transform(1/(s - pole), s, x, (0, oo)) is None
True

```

## Logic and assumptions

### Satisfiable with nothing to assign

`satisfiable` answers with a model. For a formula which is always true the
model is empty, and an empty dictionary counts as false in Python, so `if
satisfiable(f)` would take the wrong branch. The native function returns
`True`; the SymPy face returns `{True: True}`, as SymPy does.

```python
>>> from sympy_extras.core import true
>>> from sympy_extras.assumptions.sat import satisfiable
>>> satisfiable(true)
True
>>> import sympy
>>> from sympy_extras.assumptions.sat_sympy import satisfiable as satisfiable_sympy
>>> satisfiable_sympy(sympy.true)
{True: True}

```

### Sums of extended real numbers

`oo - oo` is undefined, so `ask` does not say that the sum of two extended
real numbers is extended real. The attribute `is_extended_real` of the core
keeps SymPy's answer, `True`.

```python
>>> from sympy_extras.core import Q, Symbol
>>> from sympy_extras.assumptions.ask import ask
>>> print(ask(Q.extended_real(x + y), Q.extended_real(x) & Q.extended_real(y)))
None
>>> (Symbol('p', extended_real=True) + Symbol('q', extended_real=True)).is_extended_real
True

```

A power is different: `1**oo` is `nan`, so `(a**b).is_extended_real` of a
positive `a` and an extended real `b` is `None` (SymPy says `True`,
sympy/sympy#30619); it is `True` for a finite exponent, an infinite base or a
number other than 1 as base.

```python
>>> a_, b_ = Symbol('a', positive=True), Symbol('b', extended_real=True)
>>> (a_**b_).is_extended_real is None, (2**b_).is_extended_real
(True, True)

```

### Infinite and generic symbols

A symbol without assumptions stands for a finite number, as in Mathematica:
`x - x` is 0 and `ask(Q.eq(x, x + 1))` is `False` (sympy/sympy#29861 asks for
`None`, because `x` could be `oo`). A symbol declared infinite is not
cancelled against itself: `x - x` and `2*x - x` are `nan`, as `oo - oo`
(sympy/sympy#27881); `x + x` stays `2*x` and `x/x` stays 1, as in SymPy. To
keep a question open at the infinities, declare the symbol infinite or
extended real, or assume `~Q.finite(x)`.

```python
>>> from sympy_extras.core.ask import ask as core_ask
>>> xi = Symbol('x', infinite=True)
>>> core_ask(Q.eq(x, x + 1)), core_ask(Q.eq(x, x + 1), ~Q.finite(x)) is None
(False, True)
>>> xi - xi, 2*xi - xi, xi + xi
(nan, nan, 2*x)

```

### Facts of a function at the points where it is undefined (noon round, task AX1)

The facts of a function are those of its values where it is defined, as in
SymPy: `arg(x)` is real although `arg(0)` is `nan`, and so are `atan2`,
`sign`, `frac`, `Heaviside`, `Max`, `Min` and the number-theoretic functions
at the points where they have no value. `Abs(e) >= 0` evaluates to `True`
when it is built, also where `e` is undefined. The randomised cross-check of
the facts against numerical values (noon round, task AX1) takes these as
conventions, not as wrong answers. `ask` on a relation goes by the rule of
"A relation with an undefined side" above: `1/x**2 > 0` is not decided over
the reals, because it does not hold at 0.

```python
>>> from sympy_extras.functions import arg, Abs
>>> from sympy_extras.assumptions.ask import ask
>>> from sympy_extras.assumptions.facts import element
>>> arg(0), arg(x).is_real, Abs(1/x) >= 0
(nan, True, True)
>>> ask(1/x**2 > 0, element(x, Reals)) is None
True

```

### The logarithm of a product with `zoo`

`log(zoo*b)` is `zoo` for `b != 0` and `nan` at `b = 0`: it is never a finite
number, and its `is_finite` is `False`, so that `0*log(zoo*b)` is `nan` (in
SymPy 0, by the rule that 0 times a factor not known infinite is 0). The
value of `log(c/a**5)/log(a)` at `a = 0` is then `nan` whatever `c`, as it is
for a number `c` (sympy/sympy#17528); its limit at 0 is another question.

```python
>>> from sympy_extras.core import zoo, Integer
>>> from sympy_extras.functions import log
>>> log(zoo*b).is_finite, Integer(0)*log(zoo*b), (log(b/a**5)/log(a)).subs(a, 0)
(False, nan, nan)

```

### Numerical values which cancel to 0

`sympy_extras._numeric.reliable_value` evaluates at doubling precisions until
two values agree. Two values which are both exactly 0 do not agree by
themselves unless the expression is proved 0: every digit cancelled at both
precisions, and the true value may be tiny (`log(1 + 10**-100)` rounds its
argument to 1). The expression is evaluated again at 1024 bits at least
(four times the last precision): 0 there, or a value below `2**-512` there
and at twice that precision, is taken for 0 (the residuals of the numerical
checks which cancel), another value is kept when it is confirmed at twice
that precision, and the value is `None`, undecided, otherwise. Proved zeros are the core's, the algebraic numbers whose minimal
polynomial is `x`, and the sums of rational multiples of logarithms of
positive rationals whose exponents of each prime cancel (`log(3/7) - log(2)
- log(3/14)`). The alternative, a zero only when proved, left most residual
checks without a value. A sum with a term whose digits all cancel and another
with digits (`log(1 + 10**-100) - 10**-100`) still gets the value of the
second term.

```python
>>> from sympy_extras.core import Rational
>>> from sympy_extras._numeric import reliable_value
>>> reliable_value(log(1 + Rational(1, 10**100)), 15)
1.00000000000000e-100

```

### `evalf` of a number with no bit left

`evalf` raises the working precision by the bits which the sums lose,
and evaluates an expression of elementary functions again at doubling
precisions (an expression with a special function: each function with
arguments of doubling precisions) until two values agree. A number which
is 0 at every precision tried, or which shrinks as the precision grows,
is `0.0`: an exact zero written with cancelling terms (`(pi + 1)**2 -
pi**2 - 2*pi - 1`, a hidden zero), a function of it (`sqrt`, `erf`,
`sinh` of it), and a number too small for the last precision
(`log(1 + 10**-700)`, whose argument is 1 there). A sum which has kept
fewer than 10 bits at the last precision counts as 0 in the functions
of it. SymPy gives a float `0.e-N` without digits for a sum and the
rounding error with all the digits asked for a function of it
(`sqrt(z0).evalf()` was `2.1e-67*I`, sympy/sympy#32168 EA5); our value
was the rounding error too (`1.8e-100`, and `3.3e-200` for the sum). The
alternative, no value (the expression unevaluated), would leave every
hidden zero unevaluated. Ask for more digits to see a number which is not
0: the precisions tried grow with them. Two zeros at two precisions
never agree (the argument of `log(1 + 10**-130)` rounds to 1 at the
first two: it was `0.0`, sympy/sympy#32168 EA4), and `1/0.0` is `zoo`.

```python
>>> from sympy_extras.core import Rational, pi, sqrt
>>> from sympy_extras.functions import erf, log
>>> z0 = (pi + 1)**2 - pi**2 - 2*pi - 1
>>> z0.evalf(), sqrt(z0).evalf(), erf(z0).evalf(), (1/sqrt(z0)).evalf()
(0.0, 0.0, 0.0, zoo)
>>> log(1 + Rational(1, 10**130)).evalf(), log(1 + Rational(1, 10**700)).evalf()
(1.00000000000000e-130, 0.0)
>>> log(1 + Rational(1, 10**700)).evalf(1000).evalf(5)
1.0000e-700

```

### Series of undefined functions

An undefined function `f(x)` is taken as analytic: the series of an
expression of undefined functions, their derivatives and substitutions
which has no other expansion is its Taylor series from its derivatives
(`Subs(Derivative(f(x, y, z), x), y, g(x, z)).series(z)` was the `Subs`
itself, without an order term; sympy/sympy#21394).

```python
>>> from sympy_extras.core import Function, Subs, Derivative
>>> f, g = Function('f'), Function('g')
>>> z = Symbol('z')
>>> Subs(Derivative(f(x, z), x), x, g(z)).series(z, 0, 2).getO()
O(z**2)

```

### A symbolic power in a series

The series of a product of a function `h(x)` and a rational function
`u(x**D)` with a symbolic `D`, bounded at 0 and at infinity (`1/(x**D - 1)`),
is the series of `h` times `u(x**D)`, kept as a coefficient as `x**D` is
alone. The expansion of `u` has a number of terms below the order which
grows as `D` decreases, and none for all `D`. The order term is right for
`re(D) != 0`, where `x**D` tends to 0 or to infinity (sympy/sympy#6235,
sympy/sympy#6236).

```python
>>> N, D = symbols('N D')
>>> ((N - 1)**D/(N**D - 1)).series(N, 0, 2)
(-D*N*exp(I*pi*D) + exp(I*pi*D))/(N**D - 1) + O(N**2)

```

### Order terms after a substitution

`O(f(x), (x, x0)).subs(x, g)` needs the variable of the new order term and
its point. When `g` has several symbols and not `x`, the variable is the
one symbol which alone moves `x` to `x0` (solved for it, a definite limit):
`y` for `p*y` with a positive `p` at `oo`, since `p` goes to `oo*sign(y)`.
SymPy dropped the point and made an order term at 0 in all the symbols,
which absorbed every term of the asymptotic series with a symbolic rate. When no
symbol or several qualify (and `g` does not vanish with all its symbols
at the point 0), or the new point is decided by the sign of a symbol
(`x*y` at `oo`), `NotImplementedError` is raised: the order term was 0
before, SymPy raised `ValueError` on a `nan` (sympy/sympy#32055 LO4, LO15).
The other behaviour: declare the sign of the symbols.

```python
>>> from sympy_extras.core import O, Symbol, oo
>>> from sympy_extras.functions import atan, exp
>>> x, y, p = Symbol('x'), Symbol('y'), Symbol('p', positive=True)
>>> atan(x).series(x, oo, 3).subs(x, p*y)
-1/(p*y) + pi/2 + O(y**(-3), (y, oo))
>>> (1/(1 + exp(p*x))).series(x, oo, 2)
exp(-p*x) + O(exp(-2*p*x), (x, oo))
>>> O(1/x**2, (x, oo)).subs(x, x*y)
Traceback (most recent call last):
...
NotImplementedError: the point of O(x**(-2), (x, oo)) after replacing x by x*y is not known: oo*sign(1/y)

```

### Exponentials of slowly diverging exponents in a series

The series of `exp(a)` at `x = 0` where `a` goes to `-oo` is the order
term alone only when `a` does so as a negative power of `x` (`exp(-1/x)`
is smaller than every power) or faster than every multiple of `log(x)`
(`exp(-log(x)**2)`). An exponent `c*log(x) + r` with a part `r`
which has a limit gives `x**c*exp(r)` expanded; any other exponent going to
`-oo` more slowly than a power gives the function itself, which is its own
series (the coefficients of the series may have `log(x)`). SymPy gave
`O(x**n)` for all of them: `x**(x + 1)` was `O(x**3)` (sympy/sympy#32055 LO2).

```python
>>> from sympy_extras.functions import log, sqrt
>>> x = Symbol('x')
>>> (x**(x + 1)).series(x, 0, 3)
x + x**2*log(x) + O(x**3*log(x)**2)
>>> exp(-sqrt(-log(x))).series(x, 0, 2)
exp(-sqrt(-log(x)))

```

### Branches, signs and symbolic exponents in series

- A base whose leading term `c*x**m` is negative (`c < 0`) is on the cut
  of a non-integer power: the next term decides the side (`-x - I*x**2`
  is below the axis, `sqrt` of it `-I*sqrt(x) + ...`). SymPy decided it
  only for `m = 0`. A leading term asked for without a direction
  (`cdir=0`) is taken from the right, as `series` and `limit` are
  (sympy/sympy#32055 LS6).
- The series of `sign(z)` for an argument which is not real for real `x`
  is that of `z/abs(z)`; a real argument has a constant sign near the
  point (sympy/sympy#32055 LS14).
- A symbol declared negative (or nonpositive) is replaced by a plain one in
  `series` and `lseries`: the expression is already written with what its
  sign gave, and the substitutions `x -> -x`, `x -> -1/x` of a series from
  the left make the symbol tend to 0 from the right (sympy/sympy#32055 LS7).
- The series of a power `b**e` with a symbolic exponent and a leading
  term `x**m` of the base is its binomial series to the relative order
  `n`: `series` adds its remainder `O(x**(n + m*e))` to `O(x**n)` unless
  `m*e >= 0` is known (sympy/sympy#32055 LO16). Inside a larger
  expression (a product, a sum, a limit) the symbolic power stays a
  coefficient of the order term, as in SymPy: the expansions of the
  singular part of `polylog(a, x)` at 1 and of the
  `gamma(1 - a)*(-log(x))**(a - 1)` subtracted from it, truncated alike,
  cancel term by term, and the difference has the limit `zeta(a)` for a
  symbolic `a < 1`; with the remainders it had none. Order terms at `oo`
  do not contain `x**a` for a symbol `a` of unknown range
  (sympy/sympy#32055 LO1).
- A sum in which `x` occurs only in `log(x)` has its leading term in
  powers of `1/log(x)` (sympy/sympy#32055 LS5).

```python
>>> from sympy_extras.core import I, Symbol
>>> from sympy_extras.functions import cos, sign
>>> x, xn, p = Symbol('x'), Symbol('xn', negative=True), Symbol('p', positive=True)
>>> sqrt(-x - I*x**2).series(x, 0, 2)
-I*sqrt(x) + x**(3/2)/2 + O(x**2)
>>> sign(1 + I*x).series(x, 0, 3)
1 + I*x - x**2/2 + O(x**3)
>>> sqrt(xn**2 + 1).series(xn, -oo, 3)
-1/(2*xn) - xn + O(-1/xn**3, (xn, -oo))
>>> ((x + 1)**p).series(x, oo, 3).getO()
O(x**(p - 3), (x, oo))
>>> (cos(1/log(x)) - 1).as_leading_term(x)
-1/(2*log(x)**2)

```

### Parameters in the coefficients of a series

A coefficient of a series in `x` which has other symbols is tested at
sample values of them (values allowed by their assumptions; a value below
`1e-20` which changes with the working precision is a zero the evaluation
did not see, as `sin(a)**2 + cos(a)**2 - 1` gives): when it is
zero at some of them and not at others, as `sqrt(a**2) - a` is for every
`a > 0` and no `a < 0`, there is no one series and `series` raises
`NotImplementedError`; when it is zero at all of them, it is dropped if
`simplify` proves it zero, refused otherwise. A coefficient zero only at isolated values (`a` in
`log(a + x)`) gives the generic series, as limits are generic. Before,
`log(sqrt(a**2) - a + x)` was `log(-a + sqrt(a**2)) - x/(a - sqrt(a**2))`,
which divides by 0 for every positive `a` (series round, task SC). The
other behaviour, a `Piecewise` of the series in the cases, needs the
regions where the coefficient vanishes, which sampling does not give;
declaring the sign of the parameter decides it.

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import log, sqrt
>>> x, a, p = Symbol('x'), Symbol('a'), Symbol('p', positive=True)
>>> log(sqrt(a**2) - a + x).series(x, 0, 2)
Traceback (most recent call last):
...
NotImplementedError: the series depends on whether -a + sqrt(a**2) is zero, which it is for some values of the parameters and not for others
>>> log(sqrt(p**2) - p + x).series(x, 0, 2)
log(x)
>>> log(a + x).series(x, 0, 2)
x/a + log(a) + O(x**2)

```

### The power of `log(x)` in an order term

`series` treats `log(x)` as a constant while it expands, so the order term
`O(x**n)` it builds may miss the powers of `log(x)` the remainder has. The
order term is checked against the next terms (computed to one to three
orders more): when their coefficient of `x**n` has `log(x)**k` with a
larger `k`, the order term is `O(x**n*log(x)**k)` (`x**x` to order 3 was
`1 + x*log(x) + x**2*log(x)**2/2 + O(x**3)`; its remainder is
`x**3*log(x)**3/6 + ...`). A `logx` given by the caller is left alone.

```python
>>> (x**x).series(x, 0, 3)
1 + x*log(x) + x**2*log(x)**2/2 + O(x**3*log(x)**3)

```

### Series at a floating-point point

A series at a float `x0` is the series at the rational number the float
stands for (its exact binary value), with the coefficients which have
fractions or floats evaluated to the precision of `x0`; the others
(`I*pi`) are kept. In floating-point arithmetic a leading term which
cancels leaves a rounding error and the terms after it were lost:
`log(x/(1 - x))` at `0.491` was `-0.036 + O((x - 0.491)**3, ...)`
(sympy/sympy#18842). Functions at the point are numbers too
(`besselj(0, 2.5)` was left unevaluated in the coefficients). The other
behaviour: an exact point (`Rational(491, 1000)`) gives exact coefficients.

The point of the order term keeps the float the caller gave
(`O((x - 0.1)**3, (x, 0.1))`): the limit used to move the point
rationalised it to `1/10`, so the order term was around a different point
and contained `1.1` (sympy/sympy#23727). A point which is linear in the
variable is moved by substitution instead of a limit.

```python
>>> from sympy_extras.core import Float, order
>>> log(x/(1 - x)).series(x, Float(0.491), 3)
-2.00064043099569 - 0.144093357369231*(x - 0.491)**2 + 4.00129642004009*x + O((x - 0.491)**3, (x, 0.491))
>>> order((x - Float(0.1))**3, (x, Float(0.1))).contains(Float(1.1))
False

```

### `Order.contains` in several variables

`Order.contains` answers `True`, `False` or `None` (undecided). In several
variables at 0 or at `oo`, a quotient of monomials is decided by the signs
of its exponents; when the limit of the quotient in one of the variables is
undecided the answer is `None` (`O(x*y**2).contains(O(x**2*y))` was
`False`, SymPy says `None`), and an order term of a sum which contains no
term of it is not decided (`x*y` is in `O(x**2 + y**2, x, y)`). A
comparison which depends on the sign of a symbol raises the
`UnknownSignError` it always raised (a `NotImplementedError`): the Gruntz
algorithm and the leading-term code refuse through it. `expr in O(...)`
is SymPy's: a `TypeError` when undecided.

```python
>>> y = Symbol('y')
>>> order(x**2*y, x, y).contains(x**3*y**2), order(x*y**2).contains(order(x**2*y))
(True, None)

```

### Inverse functions of an argument which tends to infinity

`asin`, `acos`, `asinh`, `acosh`, `atanh`, `acoth`, `asec`, `acsc`,
`asech`, `acsch` of an argument which tends to infinity (`acosh(x)` at
`oo`, `asin(1/x)` at 0) are expanded through their logarithmic forms
(DLMF 4.23, 4.37) or as `atanh(1/z)`, `asin(1/z)`, ...; SymPy 1.14 and
this library raised `PoleError`. The branch is the principal one, from the
side given by `dir` (`acosh(x)` at `-oo` has `I*pi`).

```python
>>> from sympy_extras.core import oo
>>> from sympy_extras.functions import acosh
>>> acosh(x).series(x, oo, 4)
-1/(4*x**2) + log(2) - log(1/x) + O(x**(-4), (x, oo))
>>> acosh(x).series(x, -oo, 3)
-1/(4*x**2) + I*pi + log(2) - log(-1/x) + O(-1/x**3, (x, -oo))

```

## Functions and polynomials

### Algorithms inside `evaluate(False)`

`with evaluate(False):` (and `distribute(False)`) is a way to build an
expression as written. The algorithms called inside the block (`simplify`,
`factor`, `expand`, `limit`, `solve`, `Sum.doit`, `integrate`, ... about
eighty public entry points, marked with the decorator `evaluating` of
`sympy_extras.core.parameters`) compute with evaluation on and return what
they return outside it: an algorithm is written for evaluated expressions,
and inside the block it gave unevaluated rebuilds, wrong polynomials
(`Poly(x*x, x)` was `Poly(x)`, the gcd of `2*x**2 + 2*x + 3` and `x**2 + x
+ 3/2` with an unevaluated `3/2` was 1) or never returned (SymPy raises
`RecursionError` in `simplify`, sympy/sympy#32043, GP17). The result is
not built again unevaluated; the switches are restored afterwards, also
after an error. Outside the block the decorator costs one reading of the
two switches. The constructors and `subs`, `doit` without an algorithm
behind it and the printing keep the switches as they are.

```python
>>> from sympy_extras.core import Integer, evaluate
>>> from sympy_extras.simplify.simplify import simplify
>>> from sympy_extras.polys.polytools import factor
>>> with evaluate(False):
...     e = (Integer(1) + 1)*x*x + x + x
...     simplify(e), factor(e)
(2*x*(x + 1), 2*x*(x + 1))

```

### The target of `rewrite`

`expr.rewrite(target)` takes a class (`Exp`), a node, a name (`'exp'`) or
an evaluating function of `sympy_extras.functions` (`exp`, `sin`, `sqrt`,
...), which stands for its class; a function of SymPy stands for its name.
Anything else, a lambda or a function which builds no expression of its
name (`polarify`), raises `TypeError` as in SymPy, instead of returning the
expression unchanged.

```python
>>> from sympy_extras.functions import exp, sin, polarify
>>> from sympy_extras.functions.elementary.exponential import Exp
>>> sin(x).rewrite(exp) == sin(x).rewrite(Exp)
True
>>> try:
...     sin(x).rewrite(polarify)
... except TypeError as error:
...     print(str(error).split(', not')[0])
the target of rewrite is a class, a node, a name or an evaluating function of sympy_extras.functions

```

### Compositions with inverse functions

A trigonometric or hyperbolic function of an inverse function evaluates
as in SymPy (`sin(acos(x))` is `sqrt(1 - x**2)`, `tan(atan2(y, x))` is
`y/x`), except `sinh` and `cosh` of `acoth`: they are
`1/(x*sqrt(1 - 1/x**2))` and `1/sqrt(1 - 1/x**2)`, the compositions of the
principal branches on the whole plane. SymPy's `1/(sqrt(x - 1)*sqrt(x + 1))`
and `x/(sqrt(x - 1)*sqrt(x + 1))` have the wrong sign for `-1 < x < 0`
(`sinh(acoth(-2/5))` is `5*sqrt(21)*I/21`).

```python
>>> from sympy_extras.core import Rational
>>> from sympy_extras.functions import acoth, cosh, sinh
>>> sinh(acoth(x)), cosh(acoth(x))
(1/(x*sqrt(1 - 1/x**2)), 1/sqrt(1 - 1/x**2))
>>> sinh(acoth(x)).subs(x, Rational(-2, 5))
5*sqrt(21)*I/21

```

### The sign of the argument of `acot` and `acoth`

`acot(0)` is `pi/2` and `acoth(0)` is `I*pi/2` (SymPy's conventions, and
Mathematica's for `ArcCot`), so the two functions are odd away from 0 only,
and `acoth(I*w) = -I*acot(w)` fails at `w = 0`. The minus sign (and, in
`acoth`, the factor `I`) is taken out of an argument known not to be zero;
an argument which may be zero stays as it is. SymPy takes the sign out of
any argument: its `acot(1 - 2*x)` is `-acot(2*x - 1)`, which is `-pi/2` at
`x = 1/2`, and its `solve(acot(1 - 2*x) > 0, x)` leaves out `x = 1/2`
(known bugs, batch 33). To get the sign out, state that the argument is
not zero (a positive symbol, or substitute a nonzero expression). `atan`,
`atanh`, `asin`, `asinh`, `acsc` and `acsch` are odd on their whole domain
(their cuts included), and their sign is taken out of any argument.

```python
>>> from sympy_extras.functions import acot
>>> p = Symbol('p', positive=True)
>>> acot(1 - 2*x), acot(1 - 2*x).subs(x, Rational(1, 2)), acot(-p)
(acot(1 - 2*x), pi/2, -acot(p))
>>> solve(acot(1 - 2*x) > 0, x, domain=Reals)
Interval(-oo, 1/2)

```

### Equality with a `CRootOf`

`eq(CRootOf(p, k), z)` (and `Eq(...).doit()`, `==` in a `FiniteSet`) is
decided exactly when `z` is an algebraic number written with radicals or
other `CRootOf`: the two are compared as algebraic numbers (minimal
polynomial and isolating region), not numerically, so a root which only
looks like `z` to many digits is not equal to it. A float or a
transcendental `z` is left to the numerical test of the difference.

```python
>>> from sympy_extras.core import eq, I
>>> from sympy_extras.polys.complexrootof import CRootOf
>>> eq(CRootOf(x**3 - 2, 0), 2**Rational(1, 3)), eq(CRootOf(x**3 - 2, 1), -Rational(5, 8) - I)
(True, False)

```

### The derivative of a `Piecewise` at a point

A branch which holds at a single point `x = c` (`Eq(x, c)`, or the last
branch after `Ne(x, c)`) is not differentiated as an expression: the
derivative there is the common limit of the derivatives of the branches
on both sides when the function is continuous at `c` (mean value theorem),
`nan` at a jump or a corner, and `Subs(Derivative(f, x), x, c)` for that
branch alone when a limit is not found. SymPy differentiates the constant of the point, which
gives 0 for the second derivative of `sinc` at 0 (sympy/sympy#11402). Branches
on intervals (`x < 0`) are still differentiated expression by expression.

```python
>>> from sympy_extras.functions import sin
>>> from sympy_extras.functions.elementary.piecewise import Piecewise
>>> Piecewise((sin(x)/x, Ne(x, 0)), (1, True)).diff(x, x).subs(x, 0)
-1/3
>>> Piecewise((x**2, Ne(x, 0)), (1, True)).diff(x)
Piecewise((2*x, Ne(x, 0)), (nan, True))

```

### Polynomials in a function

`is_polynomial`, `is_rational_function` and `is_algebraic_expr` accept a
generator which is not a symbol (`f(x)`, `x + 1`) and treat it as a variable,
as `Poly` does: an expression which depends on its symbols other than through
it is not a polynomial in it. SymPy looked at the free symbols only, and
`exp(f(x)).is_polynomial(f(x))` was `True` (sympy/sympy#20583).

```python
>>> from sympy_extras.core import Function
>>> from sympy_extras.functions import exp
>>> f = Function('f')
>>> exp(f(x)).is_polynomial(f(x)), (f(x)**2 + 1).is_polynomial(f(x)), x.is_polynomial(x + 1)
(False, True, False)

```

### The numbering of `motzkin`

`motzkin(n)` is the Motzkin number `M_n`, with `M_0 = M_1 = 1`. SymPy's
`motzkin(n)` is `M_(n - 1)`, against its own `find_first_n_motzkins`.

```python
>>> from sympy_extras.functions.combinatorial.numbers import motzkin
>>> [motzkin(i) for i in range(6)]
[1, 1, 2, 4, 9, 21]

```

### The Hurwitz zeta at nonpositive integers

At an integer `a <= 0` and `re(s) < 0`, `zeta(s, a)` is the sum of its terms
`(a + k)**(-s)` before `k = -a`, with principal powers, and `zeta(s)`: the
term `0**(-s)` is 0. This is its limit as `a` tends to the integer from the
right. mpmath gives `nan` there, and so did `evalf` before. `dirichlet_eta`
follows, and at `re(s) > 0` the term `0**(-s)` is infinite, as before.

```python
>>> from sympy_extras.core import I
>>> from sympy_extras.functions import zeta
>>> zeta(-1 + I, 0).evalf(), zeta(-1 + I).evalf()
(0.0168761517881749 - 0.114156480432385*I, 0.0168761517881749 - 0.114156480432385*I)
>>> zeta(-1 + I, -1).evalf()
-23.1238164809911 - 0.114156480432385*I

```

### Series at 1 where they diverge

The series `sum(z**k/k**s)` of `polylog(s, z)`, `sum(z**k/(k + a)**s)` of
`lerchphi(z, s, a)` and the hypergeometric series with `p = q + 1` converge
at `z = 1` only for `re(s) > 1`, or an excess `sum(bq) - sum(ap)` of
positive real part. Elsewhere the value at 1 is not the analytic
continuation in the parameter which SymPy and mpmath give (`zeta(s)`,
`zeta(s, a)`, Gauss's formula), but the behaviour of the function next to 1:

- `zoo` where it is unbounded there: `polylog(s, z)` grows like
  `gamma(1 - s)*(1 - z)**(s - 1)` for `re(s) < 1` and like `-log(1 - z)` at
  `s = 1`; `polylog(0, z) = z/(1 - z)` has a pole, where SymPy's
  `polylog(0, 1)` is `-1/2`;
- `nan` on the line `re(s) = 1` (excess of real part 0) but at its end:
  the function is bounded next to 1, and `(1 - z)**(I*t)` turns around 0
  without a limit;
- for a symbolic parameter whose real part is not compared with 1, the
  continuation (`polylog(s, 1) = zeta(s)`, as Gauss's formula for
  `hyper((a, b), (c,), 1)`): the generic value, which holds where the
  series converges; a number not decided stays unevaluated.

The nodes themselves (`PolyLog(1/2, 1)`, `LerchPhi(1, 0, a)`) have no
numerical value there, `expand_func(lerchphi(1, s, a))` follows the same
rule, and `zeta(s, a)` of such an `s` is not rewritten as `lerchphi(1, s,
a)` (it stays).

```python
>>> from sympy_extras.core import I, Rational, Symbol
>>> from sympy_extras.functions import hyper, polylog
>>> from sympy_extras.simplify.hyperexpand import hyperexpand
>>> polylog(0, 1), polylog(Rational(1, 2), 1), polylog(1 + I, 1), polylog(2, 1), polylog(Symbol('s'), 1)
(zoo, zoo, nan, pi**2/6, zeta(s))
>>> hyperexpand(hyper([Rational(1, 2), 1], [Rational(1, 3)], 1)), hyperexpand(hyper([Rational(1, 2), 1], [Rational(3, 2) + I], 1))
(zoo, nan)

```

### Closed forms of the zeta functions at special points

`zeta(s, a)` is evaluated at a rational `a` of the denominator 2 for every
rational `s` (`zeta(s, 1/2) = (2**s - 1)*zeta(s)`), of the denominators 3,
4, 6 for the odd integers `s >= 3` (the multiplication theorem gives the sum
of `zeta(s, r)` and `zeta(s, 1 - r)`, the reflection formula of the polygamma
functions their difference, a rational multiple of `pi**s`, times `sqrt(3)`
for the thirds and sixths), and at `s = 2`, `a = 1/4, 3/4` (Catalan's
constant), with the terms of a shift by an integer up to 100 (principal
powers for a negative `a`). `polylog(-m, q)` for a rational `q` is its
rational value, `polylog(3, z)` has Landen's values at `1/2` and
`(3 - sqrt(5))/2`, `polylog(2*k + 1, I)` the value `-dirichlet_eta(2*k +
1)/2**(2*k + 1) + I*beta(2*k + 1)`, and the table of `polylog(2, z)` has the
conjugate `(1 + I)/2` of its `(1 - I)/2` and the golden ratio `G` and `G**2`
on the cut (the values from below, as at 2). SymPy keeps all these nodes;
`zeta(s, 1/2)` of a symbolic `s` stays, as in SymPy. The unevaluated nodes
are `Zeta(3, Rational(1, 2))` and `PolyLog(-2, Rational(1, 2))`.

```python
>>> from sympy_extras.core import I, Rational
>>> from sympy_extras.functions import polylog, zeta
>>> zeta(3, Rational(1, 2)), zeta(2, Rational(1, 4)), zeta(3, Rational(1, 3))
(7*zeta(3), 8*Catalan + pi**2, 2*sqrt(3)*pi**3/9 + 13*zeta(3))
>>> polylog(-2, Rational(1, 2)), polylog(3, I)
(6, -dirichlet_eta(3)/8 + I*pi**3/32)

```

### Hypergeometric series with a zero denominator

A lower parameter `-m` (a nonpositive integer) divides a coefficient of the
series by zero unless an upper parameter `-n` with `n <= m` ends the series
first. `hyperexpand` keeps such a function unevaluated: its series is
undefined for `z != 0` (DLMF 16.2.ii) and is 1 at `z = 0`. SymPy's
`hyperexpand` gives `oo`, which is neither; `zoo` would be wrong at
`z = 0`. With `n = m` the series ends at its term `z**m` (SymPy's
convention for `hyper([-1], [-1], z, evaluate=False)`, not the `exp(z)` of
cancelling the parameters), and `evalf` agrees with `hyperexpand`
(sympy/sympy#30708).

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import hyper
>>> from sympy_extras.simplify.hyperexpand import hyperexpand
>>> z = Symbol('z')
>>> hyperexpand(hyper([-2], [-1], z)), hyperexpand(hyper([-1], [-1], z))
(hyper((-2,), (-1,), z), z + 1)
>>> hyper([-1], [-1], z).subs(z, 2).evalf()
3.00000000000000

```

### Meijer G and hypergeometric functions at 0 and infinity

The series of `meijerg(an, aother, bm, bother, z)` at `z = 0` and at
infinity is the sum of the residues of its Mellin-Barnes integral (DLMF
16.17.1) at the poles of `gamma(b - s)` and of `gamma(1 - a + s)`, with
logarithms at the poles of higher order (Luke, *The Special Functions and
Their Approximations*, 5.2, 5.10). Symbolic parameters are generic: two of
them collide only when their difference is an integer
(`meijerg([], [], [a, b], [], x)` has the two series `x**a`, `x**b`, wrong
for `a - b` an integer, where they are logarithmic). Where the residue
series converges and has no term the function is 0 (`G^{1,0}_{1,1}(x)` for
`|x| > 1`); where there is no residue and it does not converge the
expansion is the exponentially small one of `G^{q,0}_{p,q}` (Luke 5.7),
whose exponential is kept as a factor of the leading term. `hyper` at
infinity is `meijerg` of `-z` (DLMF 16.18.1) with principal powers: on its
cut `z > 1` the value is the limit from below, as mpmath's (DLMF 16.11 for
the exponential expansions of `p <= q` at `+oo`, with the coefficients
from the differential equation).

`evalf` of both takes mpmath's value, and the Mellin-Barnes integral along a
vertical line (with the residues of the poles on the wrong side) where
mpmath fails or has `nan`, and first near the circle `|z| = 1` of a
`G`-function with `p = q`; a value of the integral is kept only when the
error estimate of the quadrature is below the precision. On the edge
`|arg(z)| = delta*pi` of a function with `p = q` the integral is refused.
Pairs `a = b` of `aother` and `bm` (and of `an` and `bother`) cancel first
(mpmath's perturbation of the parameters breaks them). A `G`-function with
`p = q` and `|z| > 1` is the sum of the residues at the poles of
`gamma(1 - a_j + s)`, `j <= n` (mpmath's `series=2`), on every sheet: the
loop around them is the only contour of its definition which converges
there (DLMF 16.17). mpmath's default takes it only for `m + n = p` and
otherwise continues the series at 0 on its principal branch, which gave
values where the function is 0 (`n = 0`) and lost the sheet of a polar
argument beyond `|arg(z)| = delta*pi` (sympy/sympy#32178 HG6).

```python
>>> from sympy_extras.core import Rational, Symbol, oo
>>> from sympy_extras.core.limits import limit
>>> from sympy_extras.functions import hyper, meijerg
>>> w = Symbol('w', positive=True)
>>> limit(w**Rational(1, 5)*hyper([Rational(1, 3), Rational(1, 5)], [Rational(5, 4)], w), w, oo)
-(-1)**(4/5)*gamma(2/15)*gamma(5/4)/(gamma(1/3)*gamma(21/20))
>>> meijerg([], [Rational(5, 2)], [Rational(1, 3)], [], 1/w).as_leading_term(w)
0
>>> meijerg([], [], [Rational(1, 7), Rational(2, 9)], [], 1/w).as_leading_term(w)
sqrt(pi)*w**(17/252)*exp(-2/sqrt(w))
>>> meijerg([Rational(1, 3), Rational(1, 5)], [], [Rational(1, 7), Rational(2, 7)], [], 1).evalf()
1.22766874067283

```

### Asymptotic expansions in every direction (series round, task AS2)

The series at infinity of the Bessel functions (`besselj`, `bessely`,
`hankel1`, `hankel2`, `besseli`, `besselk`, the spherical ones), the Airy
functions and their derivatives, Struve H and L, Anger and Weber, Lommel,
Kelvin, Whittaker M and W, the parabolic cylinder functions D (and U) and
V, and of `hyper` with `p <= q`, are those of the direction in which the
argument `z ~ c*x**(-rho)` goes (DLMF 9.7, 10.17, 10.40, 10.67, 11.6, 11.9,
11.10, 12.9, 13.19, 13.14.33, 16.11): in the open sectors only the
exponential which dominates (an exponentially small part is within the
order term, as Poincaré's expansions are), and on the lines where two of
them have the same size (the anti-Stokes lines: the real axis of
`besselj`, the imaginary axis of `besseli` and of `whitm`, the negative
axis of `hyper([], [b], z)`) all of them, each with its own order term
relative to its first term. Alternatives: the exponentially improved
expansions (Stokes multipliers smoothed by error functions near the
Stokes lines) were not taken; they are not power series of the usual
kind. For the functions other than `hyper` a direction which is within
`10**-9` radian of a line but not on it (at 200 bits) is refused (the
function stays unevaluated), since the answer changes there; `hyper` takes
such a direction for the line.

On the negative axis, the cut of the functions which have one, the side is
that of `z` for small positive `x`: on the axis itself the principal
value, the limit from above (DLMF 10.11, the continuation formulas); where
the side is not known (a symbolic imaginary part) the expansion is
refused. `besselk`, `whitw`, `pcfd` and the decaying Airy forms take the
principal powers of `z` on both sides (their formulas hold beyond `pi`).
Kelvin functions are expanded on the positive axis only (their argument is
real by definition), Struve L and the Anger and Weber functions only in
`|arg(z)| < pi/2`, `pcfv` only in `|arg(z)| < pi/4`: elsewhere they stay
unevaluated.

A parameter of a Meijer G or hypergeometric expansion which is symbolic
keeps its power as a factor: `hyper([a], [b], -x)` at infinity is
`(1/x)**a*(...)` with the order term in the bracket, relative to that
power (an absolute order `O(x**(-a - 3))` could not be compared with the
order asked for, which was a `TypeError`). At `z = 1` a `2F1` with symbolic
parameters whose excess `c - a - b` is an integer has the generic
expansion of DLMF 15.8.10 (`a`, `b`, `c` taken for no nonpositive
integers, where the function would be a polynomial; a parameter declared
integer is refused); for a symbolic excess which is not an integer the
expansion is still refused (the two classes of powers cannot be ordered).

`elliptic_pi(n, m)` (complete) is expanded as `m -> 1` from below or off
the real axis, `n` fixed off `[1, oo)` (powers of `1 - m` and their
products with `log(1 - m)`, from the differential equation in `m` and the
constant `(2*log(2) - sqrt(n)*atanh(sqrt(n)))/(1 - n)`), and as `n -> -oo`
(DLMF 19.7.9); `m -> 1` from above (`m` on the cut) is refused, as is `n
-> 1`.

For the limits, the Gruntz algorithm takes `whitw`, `pcfd`, `hankel1` and
`hankel2` of a real argument going to `oo` as an exponential (`exp(-z/2)`,
`exp(-z**2/4)`, `exp(+-I*z)`) times a helper `_confluenttail` with a power
series in `1/z`; only there (elsewhere the functions are left to the
algorithm as they are, in the class of their argument). The helpers
`_besseli(nu, z) = exp(-z)*besseli(nu, z)` and `_besselk(nu, z) =
exp(z)*besselk(nu, z)` have the leading term of the function written out
only where `z` tends to 0 (or may), where they are singular; at a finite
point other than 0 they stay helpers, so that a leading coefficient keeps
`_besselk(0, x)` and not `besselk(0, x)`, whose growth the algorithm
does not take from a coefficient (`exp(2*x)*(besselk(0, x - exp(-x)) -
besselk(0, x))*sqrt(2*x/pi)` at `oo` is 1).

```python
>>> from sympy_extras.core import I, Rational, Symbol, oo
>>> from sympy_extras.functions import besselj, bessely, hyper
>>> x, a, b = Symbol('x'), Symbol('a'), Symbol('b')
>>> besselj(0, x).series(x, oo, 2)
sqrt(2)*(-cos(x + pi/4)/(8*x) + sin(x + pi/4) + O(x**(-2), (x, oo)))*sqrt(1/x)/sqrt(pi)
>>> bessely(0, -x).series(x, oo, 1)
2*sqrt(2)*I*(sin(x + pi/4) + O(1/x, (x, oo)))*sqrt(1/x)/sqrt(pi) + sqrt(2)*(-cos(x + pi/4) + O(1/x, (x, oo)))*sqrt(1/x)/sqrt(pi)
>>> hyper([a], [b], -x).series(x, oo, 2)
(-gamma(a + 1)/(x*gamma(-a + b - 1)) + gamma(a)/gamma(-a + b) + O(x**(-2), (x, oo)))*(1/x)**a*gamma(b)/gamma(a)

```

### Special values of hypergeometric functions

At the special arguments of the summation theorems (`z = 1`, `-1`, `1/2`,
...) `hyperexpand` gives the theorem's product of gamma functions, or a
combination of two for a contiguous function
(`sympy_extras.simplify.hypersum`). With symbolic parameters the closed
form is the generic one, as for Gauss's theorem: at a pole of a gamma
function the form is undefined (`nan` after substitution) even when the
series has a limit there. A polynomial factor of the denominator, which
the theorem, `gammasimp` or the contiguity relation brings in (`a - b`
below, from DLMF 15.4.29), is a `Piecewise` case with the value there
(by the theorems again, or `hyperexpand`, or the function itself). A series which diverges at `z = 1`
(numerical parameters with `Re(s) <= 0`, `s` the sum of the lower
parameters minus that of the upper ones) has no value from these theorems.
A contiguous version of a `3F2` theorem with symbolic parameters is not
attempted (its shift operators take minutes): only the theorems
themselves.

```python
>>> from sympy_extras.core import Rational, Symbol
>>> from sympy_extras.functions import hyper
>>> from sympy_extras.simplify.hyperexpand import hyperexpand
>>> a, b = Symbol('a'), Symbol('b')
>>> hyperexpand(hyper([a, b], [(a + b)/2 + 1], Rational(1, 2)))
Piecewise((hyper((b, b), (b + 1,), 1/2), Eq(a, b)), (2**(a + b - 1)*(-gamma(a/2)*gamma(b/2 + 1/2) + gamma(b/2)*gamma(a/2 + 1/2))*gamma(a/2 + b/2 + 1)/(sqrt(pi)*(a - b)*gamma(a)*gamma(b)), True))

```

### Hypergeometric expansions at a power of the variable

`hyperexpand` of a function of `z = c*x**k` (`hyper([2/3], [5/3], -x**6)`)
whose expansion in `x` is branched (a power, a logarithm, an incomplete
gamma function, a Bessel function of an order which is not an integer, ...
of a power of `x`) is compared, at sample points in every sector of the
plane, with the expansion of the function of the whole argument `c*w` with
`w = x**k` put back, and the latter is taken where they differ: its powers
are those of `x**k` itself, `(x**6)**(-2/3)`, right for every complex `x`.
The expansion in `x` had `x**(-4)`, which agrees on the sector
`|arg(x)| < pi/6` only.

An argument which is not a monomial (`1 - x**2`, `x/(x - 1)`) is expanded
as a whole first, and the expansion in `x` is taken only where it agrees
with it at the sample points (real ones among them, for a symbol which may
be complex): with polar symbols `sqrt(x**2)` became `x`, which leaves no
branched power to show that its sheet is wrong, and
`hyperexpand(hyper([-1/2], [], 1 - x**2))` was `x`, wrong for `x < 0`
(sympy/sympy#32178 HH1).

```python
>>> from sympy_extras.core import Rational, Symbol
>>> from sympy_extras.functions import hyper
>>> from sympy_extras.simplify.hyperexpand import hyperexpand
>>> x = Symbol('x')
>>> hyperexpand(hyper([Rational(2, 3)], [Rational(5, 3)], -x**6))
2*lowergamma(2/3, x**6)/(3*(x**6)**(2/3))
>>> hyperexpand(hyper([-Rational(1, 2)], [], 1 - x**2))
sqrt(x**2)

```

### The argument of a Meijer G-function in `hyperexpand`

The argument of `meijerg` is a point of the Riemann surface of the
logarithm. `hyperexpand` lifts it once, before Slater's series multiply it
by the polar `-1` or invert it: its numerical factors as one number on its
principal sheet (`-I*x` is `exp_polar(-I*pi/2)*x`, `-2` is
`2*exp_polar(I*pi)`), its polar factors (`exp_polar(I*pi)`, `polar_lift(b)`)
as they are, its symbols taken for polar numbers as in SymPy, except a
symbol known to be negative, which has the argument `pi`. SymPy multiplied
or inverted the plain argument first and lifted its factors one by one:
`1/(-x)` was on the sheet of `arg(z) = -pi`, `-I*x` on that of `3*pi/2`,
and a polar number such as `2*exp_polar(I*pi)` was taken for a negative
one and lifted once more (sympy/sympy#32178 HG1-HG3, HG6, HG8).

Slater's expansions of a function with `p = q` and `delta = m + n - p > 0`
are its analytic continuation in the sector `|arg(z)| < delta*pi`. A
number on the edge of the sector, or beyond it, is not reached by the
continuation of the series which diverges there: inside the unit circle
only the expansion at 0 is used, outside it only the one at infinity, and
the function stays unexpanded when that one is not found (the expansion at
infinity of `meijerg([-1/2], [0, 1/2], [0, -2, 1], [], z)` put
`elliptic_k(5/2)` on its cut at `z = -2/5` and gave the complex conjugate
of the value). On the unit circle neither series converges and the
continuation is kept (`meijerg([0, 1/2, 1/2], [], [0], [-1, 0], -1)` is
4). At `z = 1`, a function with `p = q` and `delta = 0` is
continuous where `re(nu) < -1`, `nu` the sum of the `b` less that of the
`a`; a condition which is not decided is the condition of the value, not
taken as satisfied (SymPy gives 0 for every `a` below; the value at 1 is
unbounded for `a = 1/2`, sympy/sympy#32178 HG5).

```python
>>> from sympy_extras.core import I, Rational, Symbol
>>> from sympy_extras.functions import meijerg
>>> from sympy_extras.simplify.hyperexpand import hyperexpand
>>> x, a = Symbol('x'), Symbol('a')
>>> hyperexpand(meijerg([Rational(1, 3)], [], [], [], -x))
exp(1/x)*exp(-2*I*pi/3)/x**(2/3)
>>> hyperexpand(meijerg([], [], [Rational(1, 3)], [], I))
exp(-I)*exp(I*pi/6)
>>> hyperexpand(meijerg([], [a], [0], [], 1))
Piecewise((0, re(a) > 1), (meijerg(((), (a,)), ((0,), ()), 1), True))

```

### Floats as parameters of `hyperexpand`

A function with floats among its parameters is expanded as the function of
the rational numbers they stand for (`nsimplify`: `1.0` is 1, `1.1` is
`11/10`), and the numbers of the expansion are evaluated to the precision
of the floats; where it is not expanded, the function stays with its
floats. SymPy compares a float parameter with the exact one of a formula of
its table (`Float(2.0) != 2`) and shifts it past it: `ValueError: Cannot
decrement unit lower index.`; here `hyper([1, 1.0], [2], z)` was `nan`
(sympy/sympy#32178 HG12).

```python
>>> from sympy_extras.core import Float, Symbol
>>> from sympy_extras.functions import hyper, meijerg
>>> from sympy_extras.simplify.hyperexpand import hyperexpand
>>> z = Symbol('z')
>>> hyperexpand(meijerg([1.0, 1.0], [], [1.0], [0.0], z)), hyperexpand(hyper([1, 1.0], [2], z))
(log(z + 1), -log(1 - z)/z)
>>> hyperexpand(meijerg([], [], [0.5], [0.0], z))
0.564189583547756*sin(2*sqrt(z))

```

### The gamma form of `binomial`

`binomial(n, k).rewrite(Gamma)` is the formula with three gamma functions,
without cases: the code which works with products of gamma functions needs
one product. It is `nan` at a negative integer `n`, where the binomial is
finite. Substitute in `binomial` for the value.

```python
>>> from sympy_extras.functions import Gamma, binomial
>>> binomial(n, k).rewrite(Gamma).subs({n: -3, k: 2}), binomial(n, k).subs({n: -3, k: 2})
(nan, 6)

```

### Symbols and points

A plain symbol (or an undefined function `f(x)`) may stand for a tuple, as
in SymPy, so whether a set of points contains it, or a set containing it
is a subset of one, is left open: an unevaluated `Contains`. A symbol
declared `real` or `complex` is a number, no point, and the answer is
`False`. The same holds for products of sets and for a `ConditionSet` of
points over them (known bugs, batch 30: `PowerSet(FiniteSet(Tuple(1, 2),
Tuple(3, 4))).contains(FiniteSet(x))` was `False`; until then a symbol was
never a point here).

```python
>>> from sympy_extras.sets import point_set
>>> from sympy_extras.core import Tuple
>>> point_set(Tuple(1, 2), Tuple(3, 4)).contains(x)
Contains(x, {(1, 2), (3, 4)})
>>> point_set(Tuple(1, 2), Tuple(3, 4)).contains(Symbol('r', real=True))
False

```

### Finite sets of tuples

SymPy's `FiniteSet` takes elements of any kind. Here a class has one type
of element: `FiniteSet` holds expressions, `PointSet` tuples (points) and
`SetOfSets` sets, and `finite_set`, which evaluates as SymPy's
`FiniteSet(...)` does, builds the right one from expressions, tuples
(`Tuple` or Python tuples) and sets. Elements of several kinds give the
union of a set of each kind: SymPy's `{1, (1, 2)}` is `Union({1}, {(1,
2)})`, the same set. `FiniteSet(Tuple(1, 2))` raises `TypeError`, naming
`finite_set` (known bugs, batch 33: it raised a bare "an expression is
expected", and SymPy's `PowerSet(FiniteSet((1, 2), (3, 4)))` could not be
written). A tuple is an element of a set as in SymPy: of a set of points,
coordinate by coordinate; of a product of sets, factor by factor; never of
a set of numbers or of sets. Unions, intersections and complements of sets
of points are evaluated like those of finite sets of numbers, and a
product of finite sets can be iterated.

```python
>>> from sympy_extras.sets import PowerSet, finite_set, product_set
>>> from sympy_extras.core import Tuple
>>> A = finite_set((1, 2), (3, 4))
>>> A.contains(Tuple(1, 2)), A.contains(Tuple(x, 2)), A | finite_set((5, 6)), finite_set(1, (1, 2))
(True, Eq(1, x), {(1, 2), (3, 4), (5, 6)}, Union({1}, {(1, 2)}))
>>> PowerSet(A).contains(finite_set(x)), PowerSet(A).contains(finite_set((1, 2)))
(Contains({x}, PowerSet({(1, 2), (3, 4)})), True)
>>> P = product_set(finite_set(1, 3), finite_set(2, 4))
>>> P.contains(Tuple(3, 4)), list(P), P & finite_set((3, 4), (5, 6))
(True, [(1, 2), (1, 4), (3, 2), (3, 4)], {(3, 4)})

```

### Bounds of a union whose members may be empty

An interval with symbolic ends may be empty: `[5, x]` is for `x < 5`.
SymPy's infimum and supremum of a union are `Min` and `Max` over all the
members, so that the supremum of `[0, 1] | [5, x]` was `Max(1, x)`, 3 at
`x = 3`, where the union is `[0, 1]` (sympy/sympy#32183 TA7). Here a member
which may be empty counts only where it is not: its bound is
`Piecewise((bound, start <= end), (oo, True))` for the infimum (`-oo` for
the supremum, `start < end` when an end is open), folded into one
`Piecewise` when there are at most two such members. No case is made when
the other end of the member lies within a member known not to be empty: an
empty `[0, a]` has `a < 0`, so the supremum of `[0, a] | [0, 3]` is
`Max(3, a)` for every real `a`. The bounds of the empty set are `oo` (the
infimum) and `-oo` (the supremum), the conventions of the extended reals:
they appear where every member is empty, while the infimum of `EmptySet`
itself raises `NotImplementedError`, as in SymPy, and so does a union with
a member which may be empty and is not an interval. A lone interval keeps
its ends as its infimum and supremum, as in SymPy, even where it may be
empty: `interval(x, y).inf` is `x`.

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.sets import interval, union
>>> t, a = Symbol('t', real=True), Symbol('a', real=True)
>>> union(interval(0, 1), interval(5, t)).sup
Piecewise((Max(1, t), t >= 5), (1, True))
>>> union(interval(0, a), interval(0, 3)).sup, union(interval(0, 1), interval(5, t)).sup.subs(t, 3)
(Max(3, a), 1)

```

### Images under projections and signatures which unpack tuples

SymPy's `Lambda(((x, y),), x)` takes one argument, a pair, and unpacks it;
SymPy's `imageset` took it for the identity (the image of `{1, 2} x {5, 6}`
was the product itself, sympy/sympy#32183 TA3). `image_set` takes the same
signature, `((x, y),)`: a tuple variable on a product of as many sets is a
variable on each factor, the image of the pairs of a product being the image
of its factors; on a finite set of points the image is the union of the
images at the points, on a union the union of the images. A point or a
product of another length raises `ValueError` (no element matches the
signature), another set of tuples `NotImplementedError`. The projection to
one variable, `((x, y),) -> x` or `(x, y) -> x` on two base sets, is the
base set of that variable when the other base sets are not empty, and
empty when one of them is; SymPy leaves `ImageSet(Lambda((x, y), x), A, B)`
unevaluated. The unevaluated class `ImageSet` keeps the image as written.

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.sets import Integers, Naturals, finite_set, image_set, interval, product_set
>>> u, v = Symbol('u'), Symbol('v')
>>> image_set(((u, v),), u, product_set(finite_set(1, 2), finite_set(5, 6)))
{1, 2}
>>> image_set((u, v), u, Integers, Naturals), image_set(((u, v),), u + v, finite_set((1, 2), (3, 5)))
(Integers, {3, 8})
>>> image_set((u, v), u, interval(0, 1), interval(0, Symbol('w', real=True)))
ImageSet(Lambda((u, v), u), Interval(0, 1), Interval(0, w))

```

### SymPy's spellings of equations, points and sets

The native functions take the arguments which SymPy's take in its other
spellings. A bare expression given to `solveset` is the equation `expr =
0`, as in SymPy (known bugs, batch 34: it raised `TypeError: expecting
bool or Boolean`); a number is an equation without the unknown, so that
`0` gives the whole domain and `1` the empty set. Functions where SymPy
requires a relation (`ConditionSet`, `solve_inequality`) still require
one.

```python
>>> from sympy_extras.sets import Reals
>>> from sympy_extras.solvers.solveset import solveset
>>> solveset(x**2 - 1, x, Reals), solveset(0, x, Reals), solveset(1, x, Reals)
({-1, 1}, Reals, EmptySet)

```

SymPy's `FiniteSet` of elements of several kinds (`{1, (1, 2)}`), and of
tuples with a tuple or a set as a coordinate, is converted by
`from_sympy` to the native finite sets of [finite sets of
tuples](#finite-sets-of-tuples): the union of a set of each kind, which
`to_sympy` makes one `FiniteSet` again; a `Contains` of a tuple is the
native `Contains` (known bugs, batch 34: they stayed foreign
`SymPySetNode` and `SymPyBooleanNode` objects, on which the native
functions could not work).

```python
>>> import sympy
>>> from sympy_extras.interop import from_sympy, to_sympy
>>> s = from_sympy(sympy.FiniteSet(1, sympy.Tuple(1, 2)))
>>> s, s.contains(Tuple(1, 2)), to_sympy(s, evaluate=False)
(Union({1}, {(1, 2)}), True, {1, (1, 2)})

```

A Python tuple is a point (a `Tuple`) and a Python set or frozenset the
finite set of its elements, as SymPy's `sympify` makes them, in the
evaluating functions of the sets (`finite_set`, `point_set`,
`set_of_sets`, `union`, `intersection`, `complement`, `product_set`,
`contains`, `image_set`, `condition_set`) and in the methods of `Set`
(`contains`, `union`, `intersect`, `complement`, `|`, `&`, `-`); the
variables of `image_set` may be a symbol or a Python tuple of symbols, as
SymPy's `Lambda` takes them (known bugs, batch 34: these raised
`TypeError` or `AttributeError`). A list is no set, as in SymPy. The
unevaluated classes (`Union`, `Contains`, `ConditionSet`, `PowerSet`,
...) take no Python tuple or set: SymPy's constructors of the same names
evaluate, and their counterparts here are the functions.

```python
>>> from sympy_extras.sets import condition_set, contains, finite_set, image_set, interval, union
>>> contains((1, 2), finite_set((1, 2), (3, 4))), union({2, 3}, interval(0, 1))
(True, Union({2, 3}, Interval(0, 1)))
>>> interval(0, 1) - {1}, image_set(x, x**2, {-1, 1}), condition_set((x, y), Eq(x, y), {(1, 1), (1, 2)})
(Interval.Ropen(0, 1), ImageSet(Lambda(x, x**2), {-1, 1}), {(1, 1)})

```

### The order in `srepr`

`srepr` lists the terms and the factors in the order in which they are
printed, as SymPy does. The constructors of the classes keep the order they
are given, so `eval(srepr(e))` may be a tree in another order than `e`: equal
to it after `doit`, not before.

```python
>>> from sympy_extras.core import srepr
>>> print(srepr(x + 1))
Add(Symbol('x'), Integer(1))

```

### Strings without evaluation, and Python's names

`sympify` reads a string with the native parser (`core.parsing`) with and
without evaluation; SymPy's `parse_expr`, behind the bridge of
`sympy_extras.interop`, reads only what is outside that grammar (`x!`,
`lambda`, sets, keyword arguments other than `evaluate=`, Python's `if` and
`and`). Under `evaluate(False)` the operands of `%` and `//` stay as
written, a double negation stays, a chain `x + y + z` is one `Add` (a group
in parentheses stays a group) and a repeated decimal is one rational. SymPy's
`parse_expr(..., evaluate=False)`, which `sympify` used there before, gave
`Mod(2*x, y)` for `(x + x) % y`, `x` for `-(-x)`, `0 + 0 + 1/3` for `0.[3]`,
`5` for the statement `x[0] = 5`, and recursed too deep on 500 terms
(sympy/sympy#32051).

An imaginary literal is one number (`1/2j` is `-I/2`, Python's value;
SymPy read `1/2*I`). `x // y` is `floor(x/y)`, SymPy's `Expr.__floordiv__`,
so `1 // 0` is `zoo` as `1/0` is, while `x % 0` is an error, as `Mod(x, 0)`.

A call may say `evaluate=True` or `evaluate=False` for itself, but within
`evaluate(False)` no function evaluates, so `sin(0, evaluate=True)` stays
`sin(0)` there; `parse(text, evaluate=False)` of `core.parsing`, which does
not set the global flag, gives `0`.

The names of Python's builtin functions are symbols (`id`, `sum`, `len`:
SymPy's `parse_expr` gives the builtin, which is no expression). Called,
`abs(x)` is `Abs(x)`, `max` and `min` are `Max` and `Min` (as `parse_expr`
binds them) and `pow(x, y)` is `x**y`; the others (`round(x)`, `len(x)`)
are outside the native grammar, so that they have Python's meaning through
the bridge and are no undefined functions of those names (`abs(x)` was one).

Behind the bridge a `lambda` with a second `:` in its body (a dict, a slice,
a nested lambda) is refused, since `parse_expr` turned `{1: x}` into the set
`{1, x}`; the operand of `!` is the primary before it (`f(x)!`, `S.Half!`,
`not pi!` is `not factorial(pi)`, no expression); a statement is refused.

```python
>>> from sympy_extras.core import evaluate, sympify
>>> with evaluate(False):
...     print(sympify('-(-x) + (x + x) % y'), sympify('0.[3]'), sympify('sin(0, evaluate=True)'))
-(-x) + Mod(x + x, y) 1/3 sin(0)
>>> sympify('1/2j'), sympify('abs(x)'), sympify('id'), sympify('7 // 2'), sympify('1 // 0')
(-I/2, Abs(x), id, 3, zoo)

```

### The gcd over the rationals

The function `gcd` keeps SymPy's convention for the gcd with 0: the integer
content stays, as over the integers. `Poly.gcd` over `QQ` is monic.

```python
>>> from sympy_extras.polys.polytools import Poly, gcd
>>> gcd(2*x, 0)
2*x
>>> Poly(2*x, x, domain='QQ').gcd(Poly(0, x, domain='QQ')).as_expr()
x

```

### The domain of a `Poly` with irrational coefficients

`Poly` chooses its domain as SymPy's `construct_domain` does: numbers and
functions which are not algebraic numbers (`pi`, `E`, `sin(1)`, `exp(y)`,
`sqrt(y)`) are generators of a polynomial ring or fraction field
(`ZZ[pi]`, `QQ(exp(y))`); an algebraic number (`sqrt(2)`, a `CRootOf`), or
two generators which share a symbol (`y` and `sin(y)`), give the domain
`EX`, whose elements are expressions. Over `EX` an element is zero when its
normal form (`cancel`, then the products expanded) is zero, or, for a
number with `CRootOf` nodes whose `is_zero` is undecided, when its algebraic
number is zero, decided exactly (`r**3 - r - 1` for a root `r` of `y**3 - y -
1`, which SymPy's `is_zero` finds through the minimal polynomial): the gcd,
the division and the degree are those of SymPy's `EX`. The alternative, the
number field of the algebraic coefficients (SymPy's `extension=True`, a
`CRootOf` among them: `QQ<CRootOf(y**3 - y - 1, 0)>`), has exact arithmetic
and is what the functions `gcd`, `lcm` and `resultant` use first when the
coefficients are algebraic numbers; `factor` over `EX` leaves the polynomial
as it is, as SymPy does.
`roots` of a polynomial over `EX` or over a domain such as `ZZ[pi]` uses the
formulas over `EX` (the number field of algebraic coefficients, simplified
roots) first, as before these domains were ported, and the composite
domain when those do not find every root: `roots(2*x + 1 - exp(3), x)` is
`-1/2 + exp(3)/2`, where SymPy factors the root of `ZZ[E]`, `(-1 +
E)*(1 + E + exp(2))/2`.

```python
>>> from sympy_extras.core import pi, sqrt
>>> Poly(x - pi, x), Poly(x**2 - sqrt(2), x)
(Poly(x - pi, x, domain='ZZ[pi]'), Poly(x**2 - sqrt(2), x, domain='EX'))
>>> Poly(x**2 - 2, x, domain='EX').gcd(Poly(x - sqrt(2), x))
Poly(x - sqrt(2), x, domain='EX')
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.polys.complexrootof import CRootOf
>>> r = CRootOf(Symbol('y')**3 - Symbol('y') - 1, 0)
>>> Poly(x**3 - x - 1, x).gcd(Poly(x - r, x))
Poly(x - CRootOf(y**3 - y - 1, 0), x, domain='EX')
>>> Poly(x**2 - r, x, extension=True).domain
QQ<CRootOf(y**3 - y - 1, 0)>

```

### The domain of `Poly.monic`

`Poly.monic` divides by the leading coefficient. Over `ZZ` the result is
over `QQ`, and over a polynomial ring `ZZ[a]` with a leading coefficient
in `a` over the fraction field `ZZ(a)`, as in SymPy. With a numeric
leading coefficient the result stays in the polynomial ring: `QQ[a]`
(`ZZ[a]` for a polynomial which is already monic), the smallest domain of
the result, in which the algorithms which call `monic` go on working.
SymPy always goes to the fraction field, `ZZ(a)` (Upabjojr/sympy-extras#75);
the polynomial is the same, and `==` holds. For SymPy's domain build the
polynomial over the fraction field first.

```python
>>> a = Symbol('a')
>>> Poly(2*x + 2*a, x, domain='ZZ[a]').monic(), Poly(2*x + 2*a, x, domain='ZZ(a)').monic()
(Poly(x + a, x, domain='QQ[a]'), Poly(x + a, x, domain='ZZ(a)'))

```

### A `Poly` over a number field

`Poly(f, x, extension=...)` is over the number field `QQ<alpha>` which the
extension and the algebraic numbers of the coefficients generate (none:
`ZZ` or `QQ`, as SymPy). Three choices differ from SymPy. A polynomial over
`QQ` equals the same polynomial over `QQ<alpha>` (SymPy compares the
domains too and says no): `==` compares polynomials, not representations.
A number which is not in the field, in an operation with such a
polynomial, joins the fields (`QQ<sqrt(2)>` and `sqrt(3)` give `QQ<sqrt(2) +
sqrt(3)>`; SymPy goes to `EX`, which has no exact zero test). A parameter
`y` in a coefficient gives `EX` (SymPy: the polynomial ring
`QQ<sqrt(2)>[y]`, not ported here; the constructor refuses it with
`CoercionFailed`, as SymPy's does). The generator of a field of several
atoms is their sum with small multiples, named by its atoms: `sqrt(6)`
among the coefficients is an atom of its own (`QQ<sqrt(2) + sqrt(3) +
sqrt(6)>`, the same field as SymPy's `QQ<sqrt(2) + sqrt(3)>`).

```python
>>> p = Poly(x**2 - 2, x, extension=sqrt(2))
>>> p.factor_list()
(1, [(Poly(x - sqrt(2), x, domain='QQ<sqrt(2)>'), 1), (Poly(x + sqrt(2), x, domain='QQ<sqrt(2)>'), 1)])
>>> p == Poly(x**2 - 2, x), (p + sqrt(3)).domain
(True, 'QQ<sqrt(2) + sqrt(3)>')
>>> (p + Poly(y, x)).domain
EX

```

### Number fields with the same symbol as generator

An `AlgebraicField` may be generated by a plain symbol, `QQ[t]/(t**2 - 2)`
written `AlgebraicField([1, 0, -2], t)`. An element of another number field
converts into it (`convert`, `from_field`) through the image of the other
field's generator, read from that generator's expression; the image must
be a root of the other field's minimal polynomial, otherwise the map is no
ring homomorphism and `ValueError` is raised. So `t` with `t**2 = 3` is not
identified with `t` with `t**2 = 2` (SymPy's `FiniteExtension.unify` makes
one tower of the two extensions with the same generator, in which the
generator of `QQ[t]/(t**2 - 3)` squares to 2, sympy/sympy#32185 GA3).
Rational numbers convert from every field. The alternative, a field
generated by both elements, is not built: name the generators apart and
compute a primitive element (`qqbar.primitive_element`).

```python
>>> from fractions import Fraction
>>> from sympy_extras.polys.domains.algebraicfield import AlgebraicField
>>> t = Symbol('t')
>>> K2 = AlgebraicField([Fraction(1), Fraction(0), Fraction(-2)], t)
>>> K3 = AlgebraicField([Fraction(1), Fraction(0), Fraction(-3)], t)
>>> K2.convert(K3.alpha, K3)
Traceback (most recent call last):
...
ValueError: t is not a root of t**2 - 3 in QQ<t>
>>> K2.convert([Fraction(5, 3)], K3)
[Fraction(5, 3)]

```

### Square-free decompositions of products

`sqf_list` and `sqf` of a product decompose each argument and merge the
factors by multiplicity, as SymPy does, with two differences. A factor
shared by two arguments is split off first and gets the sum of their
multiplicities, so that the factors are square-free and pairwise coprime:
`(x**2 - 1)*(x - 1)` gives `(x + 1)*(x - 1)**2`, as the expanded
polynomial does (SymPy: the factor `x**3 - x**2 - x + 1` of multiplicity
1, which has the double root 1). Bases are merged only when their common
multiplicity is an integer, since `a**k*b**k = (a*b)**k` fails otherwise:
`sqrt(x - 1)*sqrt(x - 2)` keeps its two factors (SymPy: `sqrt((x - 2)*(x -
1))`, which is `sqrt(2)` at `x = 0` where the product is `-sqrt(2)`), and
`x**k*(x + 1)**k` with an integer `k` is still `(x**2 + x)**k`. Over
`QQ[a]`, `Poly.sqf_list` gives the factors over `ZZ[a]` (integer
coefficients, primitive) and puts the denominators into the constant;
SymPy's factors there keep rational units which its constant does not
account for, so that their product was not the polynomial
(sympy/sympy#32061 FZ1, FZ2, FZ5).

```python
>>> from sympy_extras.core import Symbol, sqrt
>>> from sympy_extras.polys.polytools import Poly, sqf, sqf_list
>>> x, y = Symbol('x'), Symbol('y')
>>> sqf_list((x**2 - 1)*(x - 1))
(1, [(x + 1, 1), (x - 1, 2)])
>>> sqf(sqrt(x - 1)*sqrt(x - 2))
sqrt(x - 2)*sqrt(x - 1)
>>> Poly((x + 1)*(x - y)**2/2, x).sqf_list()
(1/2, [(Poly(x + 1, x, domain='QQ[y]'), 1), (Poly(x - y, x, domain='QQ[y]'), 2)])

```

### The gcd of one polynomial

`gcd_list([a])` is `gcd(a, a)` and `lcm_list([a])` is `lcm(a, a)`, with the
normalisation of every other gcd: `gcd_list([-2])` is 2, as
`gcd_list([-2, -2])`. SymPy returns `a` itself (sympy/sympy#32061 FE8).

```python
>>> from sympy_extras.polys.polytools import gcd_list, lcm_list
>>> gcd_list([-2]), gcd_list([-x]), lcm_list([-x])
(2, x, x)

```

### Counting the real roots in an empty interval

`dup_count_real_roots(f, inf, sup)` counts the distinct real roots in
`(inf, sup]`; when `inf >= sup` the interval is empty and the count 0.
SymPy's `count_roots` gave minus a count, or a count above the degree, for
such bounds (sympy/sympy#32061 FR6); a `ValueError` would be the other
choice.

```python
>>> from fractions import Fraction
>>> from sympy_extras.polys.rootisolation import dup_count_real_roots
>>> f = [Fraction(1), Fraction(-2)]
>>> dup_count_real_roots(f, Fraction(1), Fraction(2)), dup_count_real_roots(f, Fraction(2), Fraction(1))
(1, 0)

```

### The form of a root of a composite polynomial

`rootof(f, k)` of a composite `f` gives the root in the form which `rootof`
gives for its irreducible factor, the integer basis of the factor taken
out. SymPy takes out the integer basis of `f` only and keeps the node of
the factor as it is, so that the same root had two forms:
`CRootOf(x**4 - 32*x**2 + 1280, 0)` from the product below and `4*CRootOf(x**4
- 2*x**2 + 5, 0)` from the factor (sympy/sympy#32061 FR19). `all_roots` and
`real_roots` follow `rootof`.

```python
>>> from sympy_extras.polys.complexrootof import rootof
>>> rootof((x**4 - 32*x**2 + 1280)*(4*x**5 - 15*x**4 + 24*x**3 - 6*x**2 + 16*x - 21), 1)
4*CRootOf(x**4 - 2*x**2 + 5, 0)
>>> rootof(x**4 - 32*x**2 + 1280, 0)
4*CRootOf(x**4 - 2*x**2 + 5, 0)

```

### Roots of polynomials with algebraic coefficients

The coefficients of the polynomial of `CRootOf(f, k)`, `rootof`,
`all_roots`, `real_roots` and `root_count` may be algebraic numbers written
with `CRootOf` nodes, radicals and `I`. SymPy's `CRootOf` refuses them
(`CRootOf is not supported over EX`), while its `Poly(f, x,
extension=True).all_roots()` lists them; that list gives the order of the
roots here: the roots of the norm of `f` (SymPy's `lift`, the resultant with
the minimal polynomial of the generator of the field of the coefficients,
whose roots are those of `f` and of its conjugates) in their order, each
root of `f` at its first place, repeated as its multiplicity in `f`. The
root is written as `rootof` writes a root of the norm (rational
coefficients: `CRootOf(x**6 - x**2 - 1, 1)` below), in radicals for a
quadratic factor or a binomial of the norm with `radicals=True`. Which roots
of the norm are roots of `f` is decided exactly: a square-free factor `q` of
`f` and an irreducible factor `g` of the norm have `deg gcd(q, g)` common
roots (the gcd over the field), and the other roots of `g` are excluded by
the value of the gcd on their isolating regions in rational interval
arithmetic, a proof; SymPy evaluates `q` numerically at the roots of the
norm (`which_all_roots`). The node `CRootOf(f, k)` keeps `f` as it is
(`coefficients` is then empty, `ground_coefficients` has them), its value is
that root, and `to_sympy` converts it to SymPy's `CRootOf` of the minimal
polynomial of the root. A coefficient which is no algebraic number (`pi`, a
float, a parameter) is still refused (`NotImplementedError`).

```python
>>> from sympy_extras.core import symbols
>>> from sympy_extras.polys.complexrootof import CRootOf, all_roots, rootof
>>> x, y = symbols('x y')
>>> r = CRootOf(y**3 - y - 1, 0)
>>> all_roots(x**2 - r), rootof(x**2 - r, 1)
([CRootOf(x**6 - x**2 - 1, 0), CRootOf(x**6 - x**2 - 1, 1)], CRootOf(x**6 - x**2 - 1, 1))
>>> CRootOf(x**2 - r, 1).is_positive, all_roots((x - 1)*(x**2 - r)**2)
(True, [CRootOf(x**6 - x**2 - 1, 0), CRootOf(x**6 - x**2 - 1, 0), 1, CRootOf(x**6 - x**2 - 1, 1), CRootOf(x**6 - x**2 - 1, 1)])

```

### The derivative of a `RootSum` with moving roots

When the polynomial of a `RootSum` depends on the variable, its roots move:
at a simple root `r` of `P(t, x)`, `r' = -P_x(r)/P_t(r)`, and the
derivative sums `f_x - f_t P_x/P_t`. SymPy differentiates the summand only,
which is wrong (sympy/sympy#31179). When `P` has a repeated root for every
`x` the roots need not be differentiable, so the derivative stays
unevaluated rather than taking a formula valid for simple roots only.

```python
>>> from sympy_extras.core import Lambda, Symbol
>>> from sympy_extras.polys.rootoftools import RootSum
>>> t = Symbol('t')
>>> RootSum(t**3 + x*t + 1, Lambda(t, t**4), t).diff(x)
4*x
>>> RootSum((t**2 + x)**2, Lambda(t, t**4), t).diff(x)
Derivative(RootSum((t**2 + x)**2, Lambda(t, t**4)), x)

```

### `expand` and `Piecewise`

`expand` does not go into the branches of a `Piecewise`; SymPy's does. Expand
the branches before building it.

```python
>>> from sympy_extras.core import expand
>>> from sympy_extras.functions import piecewise
>>> expand(piecewise((x*(x + 1), x > 0), (0, True)))
Piecewise((x*(x + 1), x > 0), (0, True))

```

### Only exact solutions

`solve` returns exact solutions only. When a solution has no known closed
form it gives no decimal approximation in its place, and it may leave the
whole problem unsolved even though numerical solutions exist: returning the
exact solutions alone would hide the others. The system `2**x + 2**y = 3`,
`4**x + 9**y = 5` has the solution `(1, 0)` and a second real one near
`(0.86599, 0.23561)`; it stays unsolved. Numerical roots are the job of a
numerical solver: SymPy's `nsolve`, or mpmath's `findroot`.

```python
>>> import mpmath
>>> root = mpmath.findroot([lambda u, v: 2**u + 2**v - 3, lambda u, v: 4**u + 9**v - 5], (0.9, 0.2))
>>> print(mpmath.nstr(root[0], 6), mpmath.nstr(root[1], 6))
0.865993 0.235613

```

### Infinitely many integer solutions

The integer solutions of a homogeneous quadratic equation in three unknowns
are written as families `k*(X(p, q), Y(p, q), Z(p, q))` over every integers
`k`, `p`, `q`: each family gives solutions only, and every solution is in
one of them. Several families may be needed, because a single one can miss
the solutions where the three values share a factor. When 0 is the only
solution the answer is `{(0, 0, 0)}`.

```python
>>> from sympy_extras.core import Eq, symbols
>>> from sympy_extras.sets import Integers
>>> from sympy_extras.assumptions.solve import solve
>>> x, y, z = symbols('x y z')
>>> for family in solve(Eq(2*x**2 + y**2, 2*z**2), [x, y, z], domain=Integers).args:
...     print(family)
ImageSet(Lambda((k, p, q), (k*(-p**2 + 2*q**2), 4*k*p*q, k*(p**2 + 2*q**2))), Integers, Integers, Integers)
ImageSet(Lambda((k, p, q), (k*(p**2 - 2*q**2), 4*k*p*q, k*(p**2 + 2*q**2))), Integers, Integers, Integers)
>>> solve(Eq(x**2 + y**2, 3*z**2), [x, y, z], domain=Integers)
{(0, 0, 0)}

```

### Signs and order in `diophantine`

`diophantine` returns a set of tuples, the values in the order of the
unknowns sorted by name, or in the order of `syms`, which must name every
unknown. `diop_solve` returns a set too, where SymPy returns a tuple for a
linear equation. The parameters are `t_0, t_1, ...` (`t` for a binary
quadratic), `n1, n2, ...` for the unknowns a factor does not contain, and
`k, p, q` for a quadratic cone; a parameter whose name is taken by an
unknown of the equation (not only of the factor: `q` in `(q - 1)*(a**2 +
b**2 - p**2)`) gets an underscore. With `permute=True` a solution is completed only
by the changes of sign which leave every monomial of the equation unchanged
(SymPy changed the sign of `x` in `x**2 + y**2 + x - 6 = 0`, which gives
non-solutions), and by the signed permutations for a sum of like powers,
for each factor on its own unknowns and for the whole polynomial (SymPy
looked at the unfactored polynomial only, so that `(x**4 + y**4 - 17)**2`
had 1 solution with `permute=True`); the
images keep the assumptions on the unknowns. The representations with a
zero count for sums of even powers (SymPy found none for `x**4 + y**4 =
16`). A root of the denominator of the equation is no solution.

The assumptions on the unknowns remove the points which contradict them.
A sum of like powers is represented, without `permute`, by its sorted
representative or, when that contradicts the assumptions, by the first
signed permutation which keeps them, its values chosen unknown by unknown,
the nonnegative ones in increasing order before the negative ones (SymPy dropped the representative and reported no solution for `x`
odd in `x**4 + y**4 = 97`). A family is removed only when one of its
values contradicts the assumptions for every value of the parameters (its
sign is known); otherwise it is kept whole and may have instances which do
not satisfy them (as SymPy's linear families): restricting the parameters
would need a description of the families which the solvers do not give.
The alternative, SymPy's, of testing a family as if it were a point, drops
families with solutions (`x**2 + x*y = z**2` with positive unknowns). The
families of a cone have a free sign (`k`, or the parameters of a product),
so that `d < 0` in `a**2 + b**2 + c**2 = d**2` keeps them (SymPy's general
Pythagorean family `d = m1**2 + m2**2 + m3**2`, which `diophantine` no
longer returns, was dropped and SymPy reported no solution).

An equation without unknowns (`x - x`, an unevaluated `Eq(x, x)`, a
nonzero constant) has the empty set of solution tuples, as in SymPy; a
Boolean (`eq(x, x)` evaluates to `True`) or an inequality raises
`TypeError`, the error of an input which is not a polynomial equation
(SymPy raised `AttributeError`).

```python
>>> from sympy_extras.core import Eq, Symbol
>>> from sympy_extras.solvers.diophantine import diophantine
>>> da, db = Symbol('a', integer=True), Symbol('b', integer=True)
>>> sorted(diophantine(da**2 + db**2 + da - 6, permute=True))
[(-3, 0), (-2, -2), (-2, 2), (1, -2), (1, 2), (2, 0)]
>>> diophantine(da**4 + db**4 - 16)
{(0, 2)}
>>> odd = Symbol('a', integer=True, odd=True)
>>> diophantine(odd**4 + db**4 - 97), len(diophantine((da**4 + db**4 - 17)**2, permute=True))
({(3, 2)}, 8)
>>> diophantine(Eq(da, da))
set()

```

`PQa(P, Q, D)` yields the partial quotients of the continued fraction of
`(P + sqrt(D))/Q` also when some `Q_i < 0` divides `P_i + isqrt(D)`, where
SymPy's are wrong (`PQa(3, 7, 2)`: `0, 1, 1, 1, 2, 2`, SymPy `0, 2, -2,
...`). `diop_DN` keeps SymPy's recurrence for its own expansions, so that
its fundamental solutions are SymPy's: the exact quotients give the
negatives of some of them (`(67, 12)` for `D = 31, N = 25`, SymPy
`(-67, -12)`), and both are right. `transformation_to_DN` exchanges `x` and
`y` when there is no `x**2`, writes `b*x*y + d*x + e*y + f` in `x = u + v`,
`y = u - v`, and raises `ValueError` for a parabola whose linear part is not
a multiple of the square's, which has no form `X**2 - D*Y**2 = N` (SymPy
divided by zero).

```python
>>> from itertools import islice
>>> from sympy_extras.solvers.diophantine import PQa, find_DN
>>> [a for _, _, a, _, _, _ in islice(PQa(3, 7, 2), 6)]
[0, 1, 1, 1, 2, 2]
>>> find_DN(da*db - 3*db**2 + 1)
(1, 12)

```

### Quadratic equations in three or more unknowns

`diophantine` gives every integer solution of a quadratic equation in three
or more unknowns, as a finite set or as polynomial families, or raises
`NotImplementedError` with the reason; it never returns part of the
solutions. The families have the parameters `t_0, t_1, ...` (free unknowns
and the classes of a congruence) and `k, p, q` (a cone); each holds for every
integer value of its parameters, and the families of different classes may
overlap. The empty set is returned only with a proof: no rational solution
(Hasse–Minkowski) or none modulo a prime power. An indefinite quadric which
is not a cone, such as `x*y + y*z + z*x = 1`, has infinitely many integer
solutions or none, and they are not a finite union of polynomial families
in general: it raises `NotImplementedError`, and `integer_points` lists the
solutions in a box, `quadratic_point` finds one, `rational_parametrization`
gives the rational ones. An equation of any degree with no solution modulo
a prime power (`local_obstruction`) has the empty set.

A cone in four unknowns (a homogeneous quaternary form, or one shifted to
a rational vertex) has its integer points as families in `p, q, r, s` when
the form splits into two hyperbolic planes over the rationals (`x*y =
z*w`: `(p*r, p*s, q*r, q*s)`; `x**2 + y**2 = z**2 + w**2`), and in `k, p,
q, r, s` when the binary form left by one hyperbolic plane is a norm form of
an order inside a maximal order of class number 1 (`x**2 + y**2 + z**2 =
w**2`, in the order `w, x, y, z`: `k*(p**2 + q**2 + r**2 + s**2, p**2 +
q**2 - r**2 - s**2, 2*(p*r - q*s), 2*(p*s + q*r))` and one more family for
the other parities), and otherwise (class number above 1: `x**2 + y**2 +
z**2 = 5*w**2`) one group of families for each ideal class, from the
ideals of norm up to Minkowski's bound, plus the solutions on the line of
the zero used. The families are complete and may overlap; they are many
and their coefficients large when the class group or the conductor of the
order is large or the field real (`x**2 + 4*y**2 + 9*z**2 = w**2`, conductor
6: 138 families, the classes of the parameters modulo 6 which give
integers; more than 4096 families raise `NotImplementedError`). The general
Pythagorean equation in five unknowns or more (`x1**2 + ... + x4**2 =
x5**2`) raises `NotImplementedError`: SymPy's family, which `diophantine` returned
before, covers its solutions up to a rational factor only (it misses `(1,
2, 2, 3)` in four unknowns, where the cone families now give everything);
`diop_general_pythagorean` still returns SymPy's family. The alternative,
keeping SymPy's family as the answer of `diophantine`, would return part
of the solutions as if it were all of them.

```python
>>> from sympy_extras.core import symbols
>>> from sympy_extras.solvers.diophantine import diophantine
>>> from sympy_extras.solvers.diophantine_quadratic import integer_points
>>> qx, qy, qz = symbols('x y z', integer=True)
>>> diophantine(qx**2 + qy**2 - 3*qz**2), diophantine(qx**3 + qy**3 + qz**3 - 4)
({(0, 0, 0)}, set())
>>> diophantine(qx**2 + qy**2 + qz - 7)
{(t_0, t_1, -t_0**2 - t_1**2 + 7)}
>>> qw = symbols('w', integer=True)
>>> diophantine(qx*qy - qz*qw)
{(p*r, p*s, q*r, q*s)}
>>> sorted(integer_points(qx*qy + qy*qz + qz*qx - 1, 1))
[(-1, -1, 0), (-1, 0, -1), (0, -1, -1), (0, 1, 1), (1, 0, 1), (1, 1, 0)]

```

### Rational parametrisations of quadrics

`rational_parametrization(eq, P)` gives the second intersection of the
lines through the rational point `P` with the quadric. The points of the
lines through `P` which lie in the quadric are not reached: of a pair of
lines (`x**2 - y**2` from `(1, 1)`) only the other line is parametrised.
From a singular point (`grad F(P) = 0`: the vertex of a cone, a point of a
double line, the crossing of two lines) every line through `P` lies in the
quadric or meets it only at `P`, and the formula is the constant `P`: it
raises `ValueError` instead. The default parameters `d_0, d_1, ...` avoid
the names of the unknowns (`d_0_` for an equation in `d_0`). `cone_point`
takes forms of nonzero determinant and raises `ValueError` for the others,
whose zeros include the kernel, a singular point.

```python
>>> from sympy_extras.core import symbols
>>> from sympy_extras.solvers.diophantine_quadratic import rational_parametrization
>>> pa, pb = symbols('a b')
>>> X = rational_parametrization(pa**2 - pb**2, (1, 1))
>>> (X[0] + X[1]).cancel()
0
>>> try:
...     rational_parametrization(pa**2 - pb**2, (0, 0))
... except ValueError as error:
...     print(error)
(0, 0) is a singular point of the quadric: no line through it meets the quadric again

```

### Degenerate orthogonal coordinates

`OrthogonalCoordinates.from_transformation` refuses a map in which a
coordinate moves no point (its tangent vector is identically zero, as `w`
in `(u, v, 0)`): every operator divides by the scale factors, and the
results were `nan` and `zoo`. A tangent vector which vanishes at isolated
points only (polar coordinates at the origin) is accepted, and the scale
factors are kept as the square roots of the squared lengths
(`sqrt(rho**2)`), with the orientation in three dimensions the sign of the
Jacobian determinant, which multiplies the curl.

```python
>>> from sympy_extras.core import symbols
>>> from sympy_extras.vector import OrthogonalCoordinates
>>> ou, ov, ow = symbols('u v w')
>>> try:
...     OrthogonalCoordinates.from_transformation([ou, ov, ow], [ou, ov, 0])
... except ValueError as error:
...     print(error)
the tangent vector of w is zero: not a change of coordinates

```

### Class numbers and Hilbert symbols

`class_number(D)` counts the classes of primitive binary quadratic forms of
discriminant `D` under `SL2(Z)` (proper equivalence); for `D > 0` it is
the wide class number, which counts a form and its negative once when the
norm of the fundamental unit is `-1`. `class_number(D, narrow=True)` gives
the narrow one, the number of cycles of reduced forms. For `D < 0` only the
positive definite forms count. `hilbert_symbol(a, b, p)` takes `p = 0` for
the real place, as PARI does.

```python
>>> from sympy_extras.ntheory.quadratic_forms import class_number, hilbert_symbol
>>> class_number(-23), class_number(12), class_number(12, narrow=True)
(3, 1, 2)
>>> hilbert_symbol(-1, -1, 0), hilbert_symbol(-1, -1, 2), hilbert_symbol(-1, -1, 3)
(-1, -1, 1)

```

### Curves in `diophantine`

An equation in two unknowns which is not a binary form plus a constant goes
to `solvers/diophantine_curves.py`, whose answers are complete: Mordell's
equation `y**2 = x**3 + k` (and the cubics `y**2 = a*(x + e)**3 + k` in
disguise) by Thue equations of cubic forms, Runge's method (`y**m = f(x)`
with a suitable leading coefficient, or a form of highest degree whose real
zeros are rational and simple), curves with bounded real points, and binary
forms after a shift. A curve which none of them covers, as `y**2 = x**3 +
x + 1`, raises `NotImplementedError`: the points of a search in a box are
not returned as if they were all of them. The same happens when a bound
asks to examine more than `ENUMERATION_LIMIT` (two million) values, or when
the Thue solver cannot treat one of the cubic forms: its fundamental unit is
found up to a logarithm of 1000 (236 before the solvers round, task DC, when
a constant of the solver's reduction overflowed a float; `k = 278` and `k =
1000` were refused then). The cusp `y**2 = x**3` and the curves of genus 0
reached by completing a square give families in the parameter `t`.

Solvers round, task DC (2026-12-31): a square factor of the cubic or
quartic of `W**2 = g(v)` (the node `y**2 = x**2*(x + 1)`, `y**2 = (x -
1)**2*(x + 1)`), a curve linear in one unknown (`(x**2 - 1)*y = x`) and a
polynomial coefficient of the square (`x**2*y**2 = x**2 + y**2`) are solved
completely; the families are written in `t`, and a point which lies on a
family is not listed apart (the double point `(0, 0)` of the node is the
family at `t = 1`; the alternative, listing the singular points always,
breaks the rule of one family per solution). The elliptic curves with a
rational point of order 2 (`y**2 = x**3 - x`, `y**2 = (x - 2)*(x**2 + 7)`)
are solved by the descent through it and quartic Thue equations, under the
time limit of the settings (`settings.timeout`): when it expires the curve
is refused with `NotImplementedError` rather than answered in part, so that
on a slow machine a curve may be refused which a faster one solves. The
cubics without a rational root (`y**2 = x**3 + x + 1`) are still refused.

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.solvers.diophantine import diophantine
>>> ca, cb = Symbol('a', integer=True), Symbol('b', integer=True)
>>> sorted(diophantine(cb**2 - ca**3 + 2))
[(3, -5), (3, 5)]
>>> diophantine(cb**2 - ca**3)
{(t**2, t**3)}
>>> diophantine(cb**2 - ca**3 - ca**2)
{(t**2 - 1, t**3 - t)}
>>> sorted(diophantine(cb**2 - ca**3 + ca))
[(-1, 0), (0, 0), (1, 0)]
>>> try:
...     diophantine(cb**2 - ca**3 - ca - 1)
... except NotImplementedError:
...     print('not solved')
not solved

```

### Thue equations

`thue(F, m, x, y)` (and `diophantine`, `mordell`, which call it) returns
every integer solution of `F(x, y) = m` or raises `NotImplementedError`;
a list of the solutions in a box is never returned as if it were all of
them. The refusals: a field whose fundamental units have logarithms above
64 (1000 on the walk along the units of Mordell's cubic forms), a norm
`|a0**(n - 1)*m|` with more than 300 ideals of that index in
`Z[a0*theta]` whose direct enumeration (proportional to `|m|`) also
exceeds its budget, and a reduced bound of the exponents of the units
above 100000 (200 before the gaps round).

Gaps round, task DT (2027-01-01): the right-hand sides `+-1` (a leading
coefficient `+-1`) take the class of `1`, without any search
(`x**6 - 2*y**6 = -1` was refused after minutes); the other norms take a
generator of each principal ideal of that index (`x**3 - 2*y**3 = 6000`
and `x**5 - x**4*y + y**5 = 13` were refused); and only the exponent
vectors near the line of `log|y|` are examined rather than the whole box
of the bound (`x**5 - x**4*y + y**5 = 4`, refused at a bound of 223, is
solved; the same form `= 1` took 230 s). The units and the elements of a
norm are searched modulo the units already known (a strip of the box, or
the fundamental parallelepiped, instead of the box). The answers are
unchanged where they were given: the same proofs, with fewer candidates.
One defect was fixed on the way: in an even degree with a unit of norm
`-1` a class of elements of a norm could be missed (its balanced
elements all had the norm of the other sign); no Thue equation was found
whose answer it changed.

```python
>>> from sympy_extras.core import symbols
>>> from sympy_extras.solvers.thue_equation import thue
>>> tx, ty = symbols('x y')
>>> thue(tx**3 - 2*ty**3, 6000, tx, ty)
[(8, -14), (20, 10)]
>>> thue(tx**5 - tx**4*ty + ty**5, 1, tx, ty)
[(0, 1), (1, -1), (1, 0), (1, 1)]

```

### Unknowns in exponents

`diophantine` solves equations with unknowns in exponents, such as
`2**x + 3**y = 5**z`, `x**2 + 7 = 2**y` and `x**2 + 2**y = z**2`.
Without assumptions the unknowns range over all the integers, so negative
exponents count: `3**x + 6**y = 2**z` has the solution `(-1, -1, -1)`,
from `1/3 + 1/6 = 1/2`. The assumptions `nonnegative`, `positive`,
`negative` and `nonpositive` bound an unknown. Every solution is returned,
with or without `permute`. The families have the parameters `t` (one) or
`t_0, t_1, ...` (several). A parameter declared `nonnegative` ranges over
the nonnegative integers only, and one without a sign over all the
integers. An unknown which the equation leaves free has a parameter `n1,
n2, ...`: `(-1)**x + y**2 = 1` has the family `(2*n1, 0)`. A finite answer is complete and every family gives solutions
only. A shape without a complete method, or an equation whose exponents
no congruence bounds, raises `NotImplementedError` rather than giving a
partial answer.

```python
>>> from sympy_extras.core import Symbol, symbols
>>> from sympy_extras.solvers.diophantine import diophantine
>>> ex, ey, ez = symbols('x y z', integer=True)
>>> sorted(diophantine(3**ex + 6**ey - 2**ez))
[(-1, -1, -1), (0, 0, 1), (1, 0, 2)]
>>> nx, ny, nz = symbols('x y z', integer=True, nonnegative=True)
>>> sorted(diophantine(3**nx + 6**ny - 2**nz))
[(0, 0, 1), (1, 0, 2)]
>>> diophantine(2**ex + 2**ey - 2**ez)
{(t, t, t + 1)}

```

A polynomial in one unknown equal to a sum of powers
(`2**x + 3**y = z**2`, `y = 2**x + 3**z`) is solved only when the method
proves the answer complete: negative exponents are bounded by valuations
(the sum must be an integer), the exponents above a small threshold by
congruences which leave only the parity classes in which one of two terms
is a square, and those by the factorisation `(Y - V)(Y + V) = W` into an
S-unit equation; a class in which the valuation of the sum at a prime
is odd wherever one term has the least valuation is left with the ties of
two valuations, solved apart (`2**x + 2**z = y**2`: odd `x` and `z` only
with `x = z`). Three terms after completing the square
(`1 + 2**n + 2**(2*n + 1) = y**2`), or a class which no congruence
excludes and no factorisation covers, raise `NotImplementedError`; a
search would find their solutions but not prove that there are no others.
A definite binary quadratic form equal to a power, `Q(x, y) = r*B**n`, is
solved when at every prime `p` of `B` the condition `p**2 | Q(x, y)`
forces `p | x, y` (the primes inert or suitably ramified for `Q`): the
families `B**t*(x0, y0)`, `n = n0 + 2*t`, from the two least exponents.
When a prime of `B` splits (`x**2 + y**2 = 5**n`, the number of solutions
grows with `n`) and `Q` is the norm form of a ring of integers with unique
factorisation (`x**2 + y**2`, `x**2 + 2*y**2`, `x**2 + x*y + y**2`,
`x**2 + x*y + 2*y**2`, ...: the imaginary quadratic fields of class number
one), with one split prime in `B`, to the first power, the families come
from the factorisations of `x + y*omega` into primes: `x + y*I =
unit*(1 + 2*I)**t_0*(1 - 2*I)**t_1`, `n = t_0 + t_1` (gaps round, task
DX). They are written with powers of these complex quadratic integers,
whose values are integers for every value of the parameters, as the
families of a Pell equation are written with `sqrt(2)`; the alternative,
a real form such as `5**(n/2)*cos(n*atan(2))`, is an integer only after
simplification and has no integer parameters. Two split primes
(`65**n`), a split prime squared (`25**n`) and an order without unique
factorisation (`x**2 + 3*y**2 = 7**n`) raise `NotImplementedError`. A
sum of four powers in which two pairs cancel, `2**x + 3**y = 2**z +
3**w`, has the family on which both pairs vanish and finitely many other
solutions; no congruence bounds the exponents (the family has them all
large), so the others are found by valuations and Baker's method
(`cancelling_pair_solutions`), and the answer is the family
`(t_0, t_1, t_0, t_1)` with these points (before the gaps round:
`NotImplementedError` after a minute of sieving). Bases with a common
prime (`2**x + 6**y = 2**z + 6**w`) raise `NotImplementedError` at once. A point which
a family contains is not listed again (`y**2 = 3**x + 3**z` is four
families, without the points `(0, ±2, 1)` and `(1, ±2, 0)` of the
families at `t = 0`); the alternative, the points and the families as
each method found them, listed some solutions twice.

```python
>>> sorted(diophantine(2**ex + 3**ez - ey**2, syms=(ex, ey, ez)))
[(0, -2, 1), (0, 2, 1), (3, -3, 0), (3, 3, 0), (4, -5, 2), (4, 5, 2)]
>>> diophantine(ey - 2**ex - 3**ez, syms=(ex, ey, ez))
{(t_0, 2**t_0 + 3**t_1, t_1)}
>>> na, nb, nc, nd = symbols('a b c d', integer=True, nonnegative=True)
>>> sorted(diophantine(2**na + 3**nb - 2**nc - 3**nd), key=str)[-2:]
[(8, 1, 4, 5), (t_0, t_1, t_0, t_1)]
>>> len(diophantine(ex**2 + ez**2 - 5**ey, syms=(ex, ez, ey)))
4

```

### Systems of Diophantine equations

`diophantine_system` (`sympy_extras.solvers.diophantine_systems`) returns
*every* integer solution of a system of polynomial equations and
inequalities, as a list of `IntegerFamily`: points, and families whose
values are polynomials (or the powers of a unit of a Pell equation) in
integer parameters. The families may overlap, but a point which lies on a
family is not listed apart (solvers round, task DC: `(0, 0, 0)` was given
beside `(t, t, t)` for `x**2 + y**2 = 2*z**2, x + y = 2*z`; the point is
recognised by the parameter values which give it, so a point is kept when
none is found). A half-line of integers `t >=
a` is written `a + s` with a parameter `s` which is a nonnegative integer
(the image of `Naturals0` in `solve`), not as a condition on `t`. When the
inequalities cannot be resolved on a family (`x > 0` on the families of a
Pell equation, or an unbounded set of several parameters) the family is
kept, marked as not `exact`, and `solve` writes it under the inequalities as
a `ConditionSet`: never are solutions dropped. The sign flags of the
unknowns are constraints; other flags (`even`, `prime`) are refused with
`ValueError`, so that `solve` takes another path. A bounded problem is
enumerated in the box of the exact projections of its real points, so that
the bound is proved, not guessed.

For linear equations with symbolic right-hand sides the solvability
conditions are written `Contains(r/d, Integers)` (a pivot `d` of the Hermite
normal form) and `Eq(r, 0)`: they are right for any value of the
parameters, integer or not, and `solve` drops a `Contains(c, Integers)` of
a parameter `c` the domain makes an integer. With symbolic coefficients of
the unknowns the cases are those of their vanishing; under `Ne(a, 0)` the
solutions are the points of the family at which the unknown of coefficient
`a` is an integer (`Contains(x, Integers)`): the greatest common divisor of
symbolic coefficients has no closed form here. A coefficient 1 or -1 gives
an exact family only when the other coefficients and the right-hand side
are integers for every value of the parameters known to be integers (in
`solve` with an integer domain, every parameter).

In `solve(..., domain=Integers)` (or `Naturals`, `Naturals0`, or unknowns
which are integers by their flags) the systems in two unknowns or more go to
`diophantine_system`, except linear equations alone without parameters,
which keep the Hermite normal form of `_integer_linear_system`, and
inequalities alone on an unbounded set, which keep their cylindrical
description. `diophantine` hands an equation of a type without a solver to
the same reduction (`x*y*z = 6`, a definite quadric with linear terms).

```python
>>> from sympy_extras.core import symbols
>>> from sympy_extras.sets import Integers, Naturals
>>> from sympy_extras.assumptions.solve import solve
>>> x, y, z, c = symbols('x y z c')
>>> solve([x*y*z - 6, x + y + z - 6], [x, y, z], domain=Naturals)
{(1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1)}
>>> solve([x - 3*y - 1, x > 0], [x, y], domain=Integers)
ImageSet(Lambda(s0, (3*s0 + 1, s0)), Naturals0)
>>> solve([2*x + 4*y - c], [x, y], domain=Integers)
ConditionSet((x, y), Contains(c/2, Integers), ImageSet(Lambda(t0, (c/2 - 2*t0, t0)), Integers))

```

### Struve, Kelvin, Whittaker and parabolic cylinder functions

The functions `struveh`, `struvel`, `angerj`, `webere`, `lommels1`,
`lommels2`, `ber`, `bei`, `ker`, `kei`, `whitm`, `whitw`, `pcfd`, `pcfu`,
`pcfv` take mpmath's names, argument order and principal branches (a cut on
the negative real axis where the function is not entire); SymPy has none of
them, so they have no SymPy face and `to_sympy` refuses them.
`pcfu(a, z)` is the node `pcfd(-a - 1/2, z)` (DLMF 12.2.5), so that one
node stands for both notations. The Struve functions of a half-integer order
are evaluated, as Mathematica does: the negative ones are Bessel functions,
the positive ones elementary (SymPy's `besselj` of a half-integer order
waits for `expand_func` instead); otherwise `hyperexpand` would write
`struvel(1/2, ...)` where it wrote `cosh` before. An integer order, the only
case where it is entire, moves a factor `I` of the argument from `struveh`
to `struvel` and back. The rewrites to `hyper` and `meijerg` hold on the
whole cut plane: the `meijerg` forms put `polar_lift` on an argument whose
power would leave the principal sheet. Where a form is undefined at isolated
values of the parameters (`struveh(nu, z)` at `nu = -3/2, -5/2, ...`,
`lommels2` where `mu - nu` is an odd positive integer, `whitm` where
`m + k + 1/2` is an integer `<= 0`, `ker` and `kei` of an integer order) the
rewrite is a `Piecewise` with another form there, or the function itself
when there is no other form.

```python
>>> from sympy_extras.core import Rational, Symbol
>>> from sympy_extras.functions import Hyper, pcfu, struvel, struveh
>>> z, nu = Symbol('z'), Symbol('nu')
>>> pcfu(Rational(-5, 2), z), struvel(Rational(-3, 2), z)
((z**2 - 1)*exp(-z**2/4), besseli(3/2, z))
>>> struvel(Rational(1, 2), z)
sqrt(2)*cosh(z)/(sqrt(pi)*sqrt(z)) - sqrt(2)/(sqrt(pi)*sqrt(z))
>>> print(struveh(nu, z).rewrite(Hyper).args[0])
(cos(pi*(nu + 1/2))*besselj(-nu, z), (nu <= -3/2) & Contains(nu + 3/2, Integers))

```

## Sums, images of sets and simplification

### A sum over an interval

A limit `(k, interval)` of a sum or a product runs over the integers of the
interval: an open end is excluded and an end which is not an integer is
rounded inwards. SymPy took the two ends of the interval whether open or
not, so that the sum over `Interval.open(2, 5)` was the one from 2 to 5
(sympy/sympy#14587); the alternative, refusing intervals, loses a natural
notation.

```python
>>> from sympy_extras.core import Rational, Symbol
>>> from sympy_extras.sets import Interval
>>> from sympy_extras.concrete.summations import Sum, summation
>>> x = Symbol('x')
>>> Sum(x, (x, Interval(2, 5, True, True)))
Sum(x, (x, 3, 4))
>>> summation(x, (x, Interval(Rational(3, 2), Rational(11, 2))))
14

```

### A sum of finitely many nonzero terms to a symbolic limit

A summand which vanishes outside a finite range of integers
(`binomial(6, k)` outside `0 <= k <= 6`) summed to a symbolic limit `m` is
a `Piecewise` of the partial sums whose conditions compare `m` with
integers: for an `m` which is not an integer it is the sum over the
integers `k <= m`. The alternative, a condition that `m` is an integer,
would leave the sum unevaluated for a plain symbol, as SymPy does
(sympy/sympy#31943).

```python
>>> from sympy_extras.functions import binomial
>>> k, m = Symbol('k'), Symbol('m')
>>> summation(binomial(6, k), (k, 0, m))
Piecewise((0, m < 0), (1, m < 1), (7, m < 2), (22, m < 3), (42, m < 4), (57, m < 5), (63, m < 6), (64, True))

```

### Sums of rational functions with irrational or complex poles

A sum of a rational function `R(k)`, or of `(-1)**k*R(k)`, whose poles are
not rational is written in the polygamma functions of `a - r` at its poles
`r` (`a` the lower end; `digamma(z/2)` and `digamma((z + 1)/2)` for the
alternating sums), after Abramov's decomposition has taken out its
rational part. When `a` is an integer, two poles whose sum is an integer
(the conjugate poles of real part `0` or `1/2`, the opposite poles of an
even summand) are reflected: the part of the pair symmetric under
`z -> 1 - z` is `pi*cot(pi*z)` (`pi*csc(pi*z)` for the alternating sums,
their derivatives for the double poles), the antisymmetric part stays in
polygamma functions (`1/(k**3 + 1)` keeps `digamma(-1/2 +- sqrt(3)*I/2)`).
A real summand without parameters gets a real value: the cotangents of
complex numbers are written by the sines, cosines, hyperbolic sines and
cosines of their real and imaginary parts, as Mathematica writes them,
and SymPy's residue method, which left them complex
(`tan(sqrt(2)*pi*(1 - I)/2)` for `1/(k**4 + 1)`), gives way to this form.
The roots are written in radicals when `roots` finds them without
Cardano's or Ferrari's formulas; the other factors keep a `RootSum` over
their roots. A sum to a symbolic end keeps the polygamma functions at
`b + 1 - r`; a sum of a given number of terms is added term by term. The
value is generic in the parameters, with the cases of the isolated values
of `eval_sum` (`a = 0` for `1/(k**2 + a**2)` from 1, none from 0 where the
term `k = 0` is `1/0`), and it is returned only when it agrees with the sum
(mpmath's `nsum`, the terms added) at real and complex values of the
parameters. The alternative, the polygamma functions everywhere, hides the
elementary values of the reflected pairs.

```python
>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.concrete.summations import summation
>>> k, n, a = Symbol('k'), Symbol('n'), Symbol('a')
>>> summation(1/(k**2 + k + 1), (k, 0, oo))
sqrt(3)*pi*tanh(sqrt(3)*pi/2)/3
>>> summation(1/(k**4 + 1), (k, 1, oo))
-1/2 + sqrt(2)*pi*(sin(sqrt(2)*pi) + sinh(sqrt(2)*pi))/(4*(-cos(sqrt(2)*pi) + cosh(sqrt(2)*pi)))
>>> summation(1/(k**2 + 1), (k, 0, n))
-I*polygamma(0, n + 1 - I)/2 + I*polygamma(0, n + 1 + I)/2 + 1/2 + pi*coth(pi)/2
>>> summation(1/(k**2 + a**2), (k, 1, oo))
Piecewise((pi**2/6, Eq(a, 0)), (pi*coth(pi*a)/(2*a) - 1/(2*a**2), True))
>>> summation((-1)**k/(k**2 + 1), (k, 0, oo))
pi/(2*sinh(pi)) + 1/2
>>> summation(1/(k**3 + k + 1), (k, 0, oo))
RootSum(_a**3 + _a + 1, Lambda(_a, -(6*_a**2/31 - 9*_a/31 + 4/31)*polygamma(0, -_a)))

```

### The image of an interval with symbolic ends

The image of a closed interval, or of an intersection of closed intervals,
under a polynomial monotone on its numerical part is an interval between
the images of the greatest start `L` and the least end `U`. When the order
of `L` and `U` is not known, the interval is the base set of a
`ConditionSet` whose condition is `L <= U`: the interval of the images is
not empty when `L > U` for a decreasing function. SymPy leaves the image
unevaluated (sympy/sympy#31275 V224); a `Piecewise` of sets does not exist.

```python
>>> from sympy_extras.core import Tuple
>>> from sympy_extras.sets import image_set, intersection, interval
>>> t = Symbol('t')
>>> a, b = Symbol('a', real=True), Symbol('b', real=True)
>>> image_set(Tuple(t), t**2, intersection(interval(-2, 0), interval(a, b)))
ConditionSet(_t, Max(-2, a) <= Min(0, b), Interval(Min(0, b)**2, Max(-2, a)**2))
>>> image_set(Tuple(t), t**3, interval(a, b))
Interval(a**3, b**3)

```

### Bound variables of images and condition sets

The variables of an `ImageSet` and the unknown of a `ConditionSet` are
bound, and the base sets are outside of their scope. A substitution renames
a bound variable to a symbol which occurs nowhere in the set; it does not
replace it by a value, nor by a symbol of the set, nor an expression of it:
only the free occurrences in the base sets are replaced. SymPy raises
`BadSignatureError` for a value of the variable of an `ImageSet`, and
captured symbols in both classes (sympy/sympy#32183 TI7: here
`ImageSet(Lambda(n, n**2), Naturals).subs(n, 10)` was `{100}` and
`ConditionSet(x, x < y, Reals).subs(x, y)` was `ConditionSet(y, y < y,
Reals)`). The alternative, raising, would make substitutions into
formulas containing sets fail on a harmless name.

The image of an empty set is empty whatever the function: `image_set`
returns `EmptySet` and `ImageSet.contains` is `False`, where SymPy keeps
`ImageSet(Lambda((x, y), x), Integers, EmptySet)` unevaluated, and says
that it contains 3 (TI5).

`condition_set` takes an undefined function applied to arguments, `f(x)`,
as its unknown, as SymPy does, and replaces it by a dummy symbol named
after the function: the class takes symbols only (TI15, where SymPy's
`contains` and `as_relational` raise). A derivative of the unknown in the
condition raises `TypeError`.

```python
>>> from sympy_extras.core import Function, Integer
>>> from sympy_extras.sets import EmptySet, Integers, Naturals, Reals, condition_set
>>> n, u, w = Symbol('n'), Symbol('u'), Symbol('w')
>>> squares = image_set(n, n**2, Naturals)
>>> squares.subs(n, 10) == squares, image_set(w, w + n, squares).subs(n, 10)
(True, ImageSet(Lambda(w, w + 10), ImageSet(Lambda(n, n**2), Naturals)))
>>> image_set(n, n**2 + n, interval(0, n)).subs(n, 1), condition_set(u, u < w, Reals).subs(u, w)
(Interval(0, 2), ConditionSet(u, u < w, Reals))
>>> image_set((n, w), n, Integers, EmptySet)
EmptySet
>>> f = Function('f')
>>> condition_set(f(u), f(u) < 1, Reals), condition_set(f(u), f(u) < 1, Reals).contains(Integer(0))
(ConditionSet(_f, _f < 1, Reals), True)

```

### Floats in `apart`

A float is the rational number it stores, as in the matrices and in
`solve`: `apart` decomposes the exact rational function and writes the
numbers of the result back as floats of the largest precision of the
input. A denominator which is irreducible over the rationals stays whole;
the numerical factorisation over the reals (SymPy's `RR` domain, not
ported) is not done, because its factors depend on the rounding
(sympy/sympy#11795).

```python
>>> from sympy_extras.core import Float
>>> from sympy_extras.polys.partfrac import apart
>>> apart((Float('0.5')*x + 1)/(x**2 + Float('3.0')*x + Float('2.0')), x)
0.5/(x + 1.0)

```

### Cases of `apart`

`apart` with parameters is generic, as SymPy's and Mathematica's `Apart`:
the decomposition of `1/((x - a)*(x - 1))` divides by `a - 1`, and the
full decomposition of `1/(x**2 + a)` by `a`, where two roots of the
denominator meet. It stays so by default, because the integrators, the
sums and the series decompose their rational functions with it and work
term by term (as `limit`, whose cases are asked for with `cases=True`
too). With `cases=True` the isolated values of the parameters where
the generic form is undefined get cases of their own before it, each the
decomposition at the value (with the cases of the parameters left), as
the special values of the integrals
(`sympy_extras._special_values.with_special_values`, within its budget).
A value where the generic form is defined needs no case: it is an identity
of rational functions in the parameters, so its value there is that of the
fraction. The exception is a `RootSum` whose polynomial loses its degree
(the leading coefficient of the denominator vanishes): the sum over its
roots is defined there and misses the roots gone to infinity, so those
values get cases as well (`1/(a*x**2 + I)` at `a = 0`). The complex
values of a parameter not known to be real where the form is undefined
get cases when they are exact roots of linear and quadratic factors, as
everywhere in the package (`a = -I` and `a = I` for `1/((x - I*a)*(x +
1))`; "Complex isolated values of the parameters", off with
`configure(complex_special_values=False)`); the others are not listed:
an alternative would be conditions on the polynomials of the parameters
(`Eq(a**3 + a + 1, 0)`), which the rest of the package does not read.

```python
>>> from sympy_extras.core import I
>>> a = Symbol('a')
>>> apart(1/((x - a)*(x - 1)), x)
-1/((a - 1)*(x - 1)) + 1/((-a + x)*(a - 1))
>>> apart(1/((x - a)*(x - 1)), x, cases=True)
Piecewise(((x - 1)**(-2), Eq(a, 1)), (-1/((a - 1)*(x - 1)) + 1/((-a + x)*(a - 1)), True))
>>> apart(1/(a*x**2 + I), x, full=True, cases=True)
Piecewise((-I, Eq(a, 0)), (I*RootSum(_a**2*a + I, Lambda(_a, _a/(-_a + x)))/2, True))

```

### Transcendental coefficients in the full decomposition of `apart`

`apart(f, x, full=True)` computes over a field: the rational functions of
the parameters, with the algebraic numbers of the coefficients adjoined.
A coefficient with one transcendental number or function (`pi`, `E`,
`log(2)`, `exp(a)`, `log(a)`) takes it as one more parameter: it is
transcendental over the rational functions of the others (Lindemann and
Weierstrass for the numbers), so that no polynomial relation which the
decomposition divides by vanishes there, and the decomposition holds as
for a parameter. The powers of one exponential count as one
(`exp(a)` and `exp(2*a)` are `t` and `t**2`). Several of them are as
many parameters (batch 40, task B40M) when Schanuel's conjecture makes
them algebraically independent (`settings.assume_schanuel`, on by
default): `pi`, `E`, one logarithm of a number and one exponential of
the parameters; two logarithms of numbers (`log(2)`, `log(3)`) are
refused, and so are all of them but one with `assume_schanuel` off. The
radicals of a parameter (`sqrt(a)`, `a**(1/3)`, `a**(3/2)`) are the
powers of one new parameter `t` with `t**n = a`, `n` the least common
multiple of their indices (the decomposition over `a` and an independent
`sqrt(a)` would divide by `sqrt(a)**2 - a`), written back with the
principal root `a**(1/n)`: the decomposition is an identity in `t`, so it
holds at every value of `a`, complex ones too, where it is defined. With
`cases=True` and radicals of one parameter, the real values where a
denominator vanishes are the real zeros of its norm over the radicals
(the product of its conjugates `t -> w*t`, `w**n = 1`), kept where the
principal root makes it vanish: `sqrt(a) - I` is zero at `a = -1`, where
`sqrt(-1) = I`. With radicals of a parameter beside other parameters,
`cases=True` raises `NotImplementedError`: the special values of the
parameters (`_special_values`) do not see the case `b = sqrt(a)` of
`1/((x - sqrt(a))*(x - b))`, which was left out. A radical of a
parameter inside another function (`exp(sqrt(a))`) is refused.

```python
>>> from sympy_extras.core import pi, sqrt
>>> apart(1/(x**2 + pi), x, full=True)
-RootSum(_a**2 + pi, Lambda(_a, _a/(-_a + x)))/(2*pi)
>>> apart(1/((x - sqrt(a))*(x - I)), x, full=True, cases=True).args[0]
((x - I)**(-2), Eq(a, -1))

```

### Exponentials of imaginary arguments in `trigsimp`

`trigsimp` first rewrites the exponentials of imaginary arguments as
trigonometric functions when this takes fewer operations, and `simplify`
does so before it distributes the products over the sums; SymPy's
`trigsimp` leaves them (sympy/sympy#30649). The exponentials of real
arguments stay: `exp(x) + exp(-x)` is not written `2*cosh(x)`.

```python
>>> from sympy_extras.core import I
>>> from sympy_extras.functions import cos, exp
>>> from sympy_extras.simplify.trigsimp import trigsimp
>>> u, v = Symbol('u'), Symbol('v')
>>> trigsimp((exp(I*u)/2 + exp(-I*u)/2)*cos(v) + cos(u))
(cos(v) + 1)*cos(u)
>>> trigsimp(exp(x) + exp(-x))
exp(x) + exp(-x)

```

### Trigonometric identities of factors which do not commute

A noncommutative symbol stands for a matrix: `sin(a)*cos(b) + cos(a)*sin(b)`
is not `sin(a + b)` when `a` and `b` do not commute, and a factor `b`
between `cos(a) + 1` and `cos(a) - 1` cannot be moved. `trigsimp`, `fu`,
`exptrigsimp` and the `TR` rules therefore apply an identity only to
factors which commute: an expression in one noncommutative symbol is
simplified as if the symbol commuted (the functions of one matrix commute
with each other, and an identity of analytic functions holds for
matrices), a product with several such symbols only in its commutative
factors and in each run of consecutive factors in the same symbol, a sum
in its terms in one symbol and in the commutative coefficients of the
terms with the same noncommutative part; a function of an argument with
several noncommutative symbols is rewritten only by the identities of one
function (`tan(a + b)` as `sin(a + b)/cos(a + b)`, `sin(a + b)**2` as
`1 - cos(a + b)**2`). SymPy applies every rule as if the factors commuted
(sympy/sympy#32180 ST2); the alternative, leaving every noncommutative
expression alone, would lose `sin(a)**2 + cos(a)**2 = 1`.

```python
>>> from sympy_extras.functions import sin
>>> a, b = Symbol('a', commutative=False), Symbol('b', commutative=False)
>>> trigsimp(sin(a)*cos(b) + cos(a)*sin(b)), trigsimp((cos(a) + 1)*b*(cos(a) - 1))
(sin(a)*cos(b) + cos(a)*sin(b), (1 + cos(a))*b*(-1 + cos(a)))
>>> trigsimp(sin(a)**2 + cos(a)**2), trigsimp(sin(a)*cos(a)*b)
(1, sin(2*a)*b/2)

```

### `trigsimp` of objects which are not expressions

`trigsimp`, `futrig` and `exptrigsimp` of an object which is not an
expression (a `Tuple`, a relation, a `Lambda`) simplify its largest
subexpressions: the elements, the sides, the body. SymPy does so for the
trigonometric functions but raises `AttributeError` as soon as a
hyperbolic function is present (sympy/sympy#32180 ST10); these functions
raised `TypeError` here before.

```python
>>> from sympy_extras.core import Tuple
>>> from sympy_extras.core.relational import Eq
>>> from sympy_extras.functions import cosh, sinh
>>> from sympy_extras.simplify.trigsimp import exptrigsimp
>>> trigsimp(Tuple(cosh(x)**2 - sinh(x)**2, 2)), exptrigsimp(Eq(exp(x) + exp(-x), 1))
((1, 2), Eq(2*cosh(x), 1))

```

### `besselsimp` after the recurrence

When `besselsimp` has used the recurrence of three consecutive orders, the
result is collected by the Bessel functions, each coefficient factored;
SymPy factors the whole sum into one fraction (sympy/sympy#29905). The
orders are compared by their differences, so that symbolic orders `a`,
`a + 1`, `a + 2` are recognised.

```python
>>> from sympy_extras.functions import besselj
>>> from sympy_extras.simplify.simplify import besselsimp
>>> besselsimp(besselj(u, x) + besselj(u + 1, x) + besselj(u + 2, x))
(2*u + x + 2)*besselj(u + 1, x)/x

```

## Meijer G-functions

### The conditions of the Meijer G theorems

The conditions which come with the values of `meijerint_definite` are
sufficient, not necessary: an integral refused, or whose condition does not
hold, may still converge. They are the conditions of Prudnikov, Brychkov
and Marichev (vol. 3, 2.24.1 and 2.24.2) and of Luke for the integrals over
`(0, oo)`, with the integrals over a range where one of the two functions
vanishes (a finite range `(0, b)`, `(a, oo)`), which need the series of the
other one only (an `exp(x)` or `elliptic_k(x)` over `(0, 1)`). Case 5 of
2.24.1 (`Re(mu + rho) < 1` for `sigma != omega`, as printed there and on the
Wolfram functions site) is not used: it gave a value to divergent
integrals. Condition (14) of cases 16 and 17, on the cancellation of two
oscillations of the same order, is read as a condition for `phi = 0` only
(SymPy required `phi = 0`, REDUCE's `Re(mu + rho + v - u) < 1` for
`phi != 0` changes with the factor which holds the power of `x`): the
products of oscillations of different orders, `cos(x**2)*besselj(0, x)`,
are integrated, by the asymptotic expansions of the two functions.

The conditions are written in readable forms, under what the symbols
state: a sector `Abs(arg(a)) < pi/2` of a number which is not polar is
`re(a) > 0` (with `a != 0` where the sector is closed, `arg(0)` being
undefined), `b**2/a**2 < 1` is `a > b` for positive `a` and `b` only, the
bounds on one expression are merged.

```python
>>> from sympy_extras.core import Integer, Symbol, oo
>>> from sympy_extras.functions import elliptic_k, exp, sin
>>> from sympy_extras.integrals.meijerint import meijerint_definite
>>> x, a = Symbol('x'), Symbol('a')
>>> meijerint_definite(exp(-a*x), x, Integer(0), oo)
(1/a, re(a) > 0)
>>> meijerint_definite(elliptic_k(x), x, Integer(0), Integer(1))
(2, True)
>>> p, q = Symbol('p', positive=True), Symbol('q', positive=True)
>>> meijerint_definite(exp(-p*x)*sin(q*x), x, Integer(0), oo)[1]
True

```

### Meijer G-functions at 1

A G-function with `p = q` is singular at `z = (-1)**(p - m - n)`, but its
Mellin-Barnes integral converges for `|arg(z)| < c*pi`, `c* = m + n - p`:
with `c* > 0` the function on the principal sheet is analytic at 1 even
where 1 is the singular point (the singularity is on other sheets), and
Slater's series, which diverge there, have a finite sum. SymPy and mpmath
give `nan`; `hyperexpand` gives the value at 1 for numerical parameters,
from the limit `z -> 1-` of the closed form of the function where there is
one, else, for `G^{2,3}_{3,3}` and `G^{3,2}_{3,3}`, from one `3F2` at 1
(Euler's integral of the factor `Gamma(1 - a3 + s)/Gamma(1 - b3 + s)`, see
`sympy_extras.simplify.hyperexpand._meijerg_at_one`), whose value comes
from the summation theorems and the constants `4*Catalan/pi`, `2*Catalan`
and `pi*log(2)/2` of three `3F2` at 1 (Gradshteyn and Ryzhik 6.141.1,
3.747.1, 4.521.1). With the numerical checks of the settings on, the value
is compared with the function at 1 (at `1 - 10**-9` where mpmath has `nan`)
and refused when they differ or cannot be compared. Otherwise the function
stays (with `allow_hyper` the `3F2` itself where it has no closed form).
Slater's sum itself is no value at 1: its series diverge there one by one,
and only their sum has a limit. `hyperexpand` refuses a result with a
series which diverges at its argument (a `pFq` with `p = q + 1` at 1 whose
lower parameters exceed the upper ones by a number of real part at most 0,
or one with `p > q + 1` which does not end), also with `allow_hyper`
(known bugs, batch 29: `G^{3,2}_{3,3}(1)` was a sum of three divergent
`3F2(1)`).

```python
>>> from sympy_extras.core import Integer, Rational, Symbol, oo
>>> from sympy_extras.functions import atan, meijerg
>>> from sympy_extras.integrals.meijerint import meijerint_definite
>>> from sympy_extras.simplify.hyperexpand import hyperexpand
>>> h = Rational(1, 2)
>>> hyperexpand(meijerg([h, h, h], [], [0, h], [0], 1))
8*Catalan
>>> G = meijerg([0, 0], [-h], [Rational(1, 5), Rational(1, 4), Rational(1, 3)], [], 1)
>>> hyperexpand(G, allow_hyper=True) == G
True
>>> x = Symbol('x')
>>> meijerint_definite(atan(x)/(x*(1 + x**2)), x, Integer(0), oo)
(pi*log(2)/2, True)

```

### Polar numbers in the values of `meijerint`

The values of `meijerint_definite` are unpolarified: polar numbers leave
the functions which are not branched, and those inside a branched function
whose argument is on the principal sheet away from the cut (`arg` in
`(-pi, pi)`, from the angles of the `exp_polar` factors and positive
factors) become plain numbers, the same point: `besseli(1/2,
exp_polar(I*pi/2)/8)` is `besseli(1/2, I/8)`. A polar number on another
sheet, on the cut (`exp_polar(I*pi)`, which is one side of it), or with a
factor of unknown sign stays.

## Fox H-functions (Meijer G, task MJ)

### When `foxh` returns a G-function

`foxh` returns a `meijerg` when every scale is 1, and an unevaluated
`FoxH` otherwise, also when the scales are commensurable: the G-function
of Gauss' multiplication formula has many more parameters and a power
`polar_lift(z)**(L/c)` of the argument (on the principal branch only when
`z` is positive or the exponent is 1), so it is asked for with
`as_meijerg()`. A scale which is not positive is refused (`ValueError`).
`H^{m,n}_{p,q}` is zero when `m = 0` and `Delta > 0`, or `n = 0` and
`Delta < 0` (no poles on the side of the series): its value is 0, as the
Mellin–Barnes integral gives.

### The derivative of the Mittag-Leffler function

`diff(mittag_leffler(alpha, beta, z), z)` is
`(E(alpha, beta - 1, z) + (1 - beta)*E(alpha, beta, z))/(alpha*z)`,
Mathematica's form: it has no derivative of a series in it, but it is
undefined at `z = 0`, where the derivative is `1/gamma(alpha + beta)`. The
Wright function's is `wright_phi(rho, rho + beta, z)`, defined everywhere.
`mittag_leffler(alpha, z)` is `E(alpha, 1, z)`.

### Numerical values which are not found

The value of an H-function is the series of residues at a precision raised
by the cancellation, up to 1500 more bits, then the integral along a
vertical line, which needs `a* > 0` and `|arg z| < a* pi/2`. Outside these
(for instance `a* <= 0` and a large argument) `evalf` leaves the node
unevaluated rather than return a value it cannot check.

### Integrals through H-functions

`integrals.foxh.foxh_integrate` gives the integral over `(0, oo)` of a
product of two H-functions under conditions which are sufficient, not
necessary: those of the proof by Fubini's theorem, an absolutely
convergent Mellin–Barnes integral for one function (`a* > 0`) and the
absolute integrability of the other times a power. A convergent integral
outside them is `None`: `x*exp(-x)*wright_phi(sqrt(2), 1, -x)`, whose
Wright function has `a* = 1 - sqrt(2) < 0`. The argument of `eta` is its
argument on the Riemann surface of the logarithm (`exp(x)` is the
G-function of `exp_polar(I*pi)*x`, of argument `pi`). The inverse Laplace
transforms of functions of irrational powers of `s` are Wright,
Mittag-Leffler or H-functions (`as_wright` is tried first).

## Sums of q-hypergeometric terms (summation round, task SF)

### Which sums are q-sums

`Sum.doit` tries `concrete.qsums.q_sum` after SymPy's methods, on a term
whose shape names a base `q` (`q_bases`): a q-Pochhammer symbol whose
arguments have the index, a power `q**e(k)` with `e` of degree two or more,
or a power `q**(c*k + d)` inside a sum (`1 - q**k`). A product of powers
`x**k` and polynomials has no base, so the sums of `q**k` and `k*q**k` stay
with SymPy's geometric sums and keep their case at `q = 1`. Each base gets
20 seconds; a finite sum is tried by q-Gosper, then by q-Zeilberger with a
recurrence of order one in the symbol of the upper limit, an infinite one
by the summation theorems of basic hypergeometric series.

### Finite closed forms

A finite closed form is written with q-Pochhammer symbols, as few as the
rules below give: `(q; q**2)_n (q**2; q**2)_n` is `(q; q)_{2n}`, a symbol
`(q**(-m - n); q)_N` is reflected into the q-binomial coefficient, and a
factor `1 - a*q**n` next to `(a; q)_n` is taken into it. It is checked
against the sums of the terms at six values of the upper limit, exactly,
at two rational points of `q` and the other parameters (integers for those
in exponents and lengths); a value that fails is not returned. Where the
certificate of q-Zeilberger has a pole at the first values of `n`, the
closed form starts later and those values get cases of their own,
computed term by term. The cases of the other parameters (`b = 0`,
`c = 0`, `q = 1`) are those `eval_sum` adds to every method; at `q = 1` a
q-binomial coefficient written with q-Pochhammer symbols is `0/0`, so its
sums get no case there.

```python
>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.concrete.expr_with_limits import Sum
>>> from sympy_extras.concrete.qhyper import qbinomial, qpochhammer
>>> q, x, z = Symbol('q'), Symbol('x'), Symbol('z')
>>> k = Symbol('k', integer=True)
>>> n = Symbol('n', integer=True, nonnegative=True)
>>> Sum(q**(k*(k - 1)/2)*qbinomial(n, k, q)*x**k, (k, 0, n)).doit()
QPochhammer(-x, q, n)
>>> Sum((-1)**k*qbinomial(n, k, q)*q**(k*(k - 1)/2), (k, 0, n)).doit()
Piecewise((1, Eq(n, 0)), (0, True))

```

### Infinite sums and their conditions

An infinite sum is `Piecewise((value, condition), (Sum(...), True))`: the
condition is the one under which the summation theorem holds (`|q| < 1`,
and `|z| < 1` for the q-binomial theorem, `|c/(a*b)| < 1` for the q-Gauss
sum), sufficient rather than necessary, so that the sum outside it stays
unevaluated rather than being called divergent. Each value is checked
against the partial sums at a sample point inside the condition. A sum
from `k = 2` is the theorem's value less the first terms. The numerical
value of `QPochhammer(a, q, oo)` is mpmath's `qp` for `|q| < 1`, none
otherwise; a length which is not an integer is
`(a; q)_oo/(a*q**L; q)_oo`.

```python
>>> Sum(z**k/qpochhammer(q, q, k), (k, 0, oo)).doit()
Piecewise((1/QPochhammer(z, q, oo), (Abs(q) < 1) & (Abs(z) < 1)), (Sum(z**k/QPochhammer(q, q, k), (k, 0, oo)), True))

```

## Nested sums in difference fields (summation round, task SB)

`Sum.doit` evaluates sums with harmonic numbers, sums or products with the
index in their limits by Karr's algorithm in $\Pi\Sigma$-fields
(`sympy_extras.concrete.karr.difference_field_sum`, a method of
`sympy_extras.concrete._sum_methods`), by creative telescoping when the
summand depends on a limit, and powers and harmonic numbers of a symbolic
order by parts. Each value is compared with the sum computed term by term
at seven values of the limits before it is returned.

### A sum which needs a new sum

A sum without a closed form in the field of its summand is given in terms
of a sum of a *simpler* summand when one exists (Schneider's reduction of
the depth): `f = g(k + 1) - g(k) + h` with `h` free of the deepest sum of
`f` (`PiSigmaField.reduce`), so that the sum is `g(b + 1) - g(a)` plus the
sum of `h`, whose nesting depth of sums is smaller than that of `f` (a
harmonic number is one level, a hypergeometric term none). The sum of `h`
is a closed form where Karr's algorithm finds one; else `h` is split into
partial fractions in `k`, the sums and hypergeometric terms taken as
constants, and grouped by their product of those (`(2*binomial(2*k, k)/4**k
- 1)/(k + 1)` has the groups `2*binomial(2*k, k)/(4**k*(k + 1))` and
`-1/(k + 1)`), each group summed whole or term by term, and the terms
which have no closed form are one unevaluated `Sum` per group over a new
index: an integer symbol named `j` (else `i`, `l`, `m`, `p`, `q`, the
first one not in use, as in `definite_sum`), the summand factored and
shifted to its simplest form (`2**j/j` rather than `2**(j + 1)/(j + 1)`,
`binomial(2*j, j)` rather than `binomial(2*(j - 1), j - 1)`), the upper
limit the one of the sum and the lower one too when the shifted summand
is defined there, the factors free of `j` outside. Creative telescoping gives its new sums in the
same form. A sum whose reduction has as many nested sums stays unevaluated
(`harmonic(k)/k**2`, whose sum needs the sum of `harmonic(k, 2)/k`), and
`karr_sum` keeps returning `None` for a sum without a closed form unless
`new_sums=True` is given. The alternative, leaving such sums unevaluated,
hides an answer whose remaining sum has no harmonic number in it.

```python
>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import harmonic, binomial
>>> from sympy_extras.concrete.expr_with_limits import Sum
>>> k, n, r = symbols('k n r')
>>> Sum(2**k*harmonic(k), (k, 1, n)).doit()
Piecewise((0, Eq(n, -1)), (2*2**n*harmonic(n) - Sum(2**j/j, (j, 1, n)), True))
>>> Sum(binomial(n, k)*harmonic(k), (k, 0, n)).doit()
Piecewise((0, Eq(n, -1)), (2**n*(harmonic(n) - Sum(1/(2**j*j), (j, 1, n))), True))
>>> Sum(harmonic(k)/k**2, (k, 1, n)).doit()
Sum(harmonic(k)/k**2, (k, 1, n))

```

### Harmonic numbers of a symbolic order

A polynomial times a power `(k + c)**s` or a harmonic number
`harmonic(k + c, s)` of an order `s` which is no integer (a symbol, a
fraction) sums to harmonic numbers of the orders `s - m` (`-s - m` for the
powers): `harmonic(n, s)` is the sum of `j**(-s)` for every `s`. The lower
limit must be an integer at which the powers are defined (`k + c >= 1`;
`harmonic(0, s)` is 0): `k**(-r)` from `k = 0` stays unevaluated, `0**(-r)`
being undefined for most `r`. The value has no case at the integer values
of `s`, where it holds as well. A power of a positive fractional exponent
stays unevaluated: `harmonic(n, -1/2)` is the sum of `sqrt(k)` from 1 to
`n` for `n >= -2` only, the reversed ranges below having defined terms
(Karr's convention, `-I - sqrt(2)*I` at `n = -3`) where `harmonic(n, -1/2)`
is undefined; with a negative exponent the term at 0 is undefined, and so
are those sums.

```python
>>> Sum(harmonic(k, r), (k, 1, n)).doit()
(n + 1)*harmonic(n, r) - harmonic(n, r - 1)
>>> Sum(k**(-r), (k, 1, n)).doit()
harmonic(n, r)
>>> from sympy_extras.functions import sqrt
>>> Sum(1/sqrt(k), (k, 1, n)).doit(), Sum(sqrt(k), (k, 1, n)).doit()
(harmonic(n, 1/2), Sum(sqrt(k), (k, 1, n)))

```

### The empty range of a definite sum with harmonic numbers

The closed form of creative telescoping holds for the nonempty ranges; at
the value of the limit where the range is empty (`n = -1` for a sum from 0
to `n`) the sum is 0 by Karr's convention, and the closed form, defined
there, may differ: it gets the case `0`. The alternative, a value for the
nonempty ranges only, would make `Sum.doit` wrong at a point where the sum
is defined.

```python
>>> Sum((-1)**k*binomial(n, k)*harmonic(k), (k, 0, n)).doit()
Piecewise((0, Eq(n, -1) | Eq(n, 0)), (-1/n, True))

```

With a symbol in both limits the closed form may be undefined on a whole
line, at one value of a limit whatever the other: the sum of
`harmonic(k)` from `m` to `n` at `n = -1`. That value of the limit (from
-3 to 3) gets a case, the closed form moved by the additivity of the sums
under Karr's convention (the sum up to `-1` is the value up to `0` minus
the term at `0`); the values of the other limit at which that case is
undefined get the sum term by term, and the empty ranges `n = m - 1` the
case `0` when the closed form is undefined at one of them. The
alternative, the closed form alone, is undefined at points where the sum
is defined.

```python
>>> m = symbols('m')
>>> Sum(harmonic(k), (k, m, n)).doit()
Piecewise((0, Eq(n, m - 1)), (-m*harmonic(m) + m, Eq(n, -1)), (-m*harmonic(m) + m + n*harmonic(n) - n + harmonic(n), True))

```

## Products and sums of C-finite sequences (summation round, task SG)

### Sums of C-finite sequences

A sum of polynomials times geometric terms times products of Fibonacci,
Lucas and tribonacci numbers, Fibonacci and tribonacci polynomials or
Chebyshev polynomials of the index, at arguments `alpha*k + beta`, is
written with the same functions at the upper limit
(`concrete.cfinite.cfinite_sum`, a method of `summation`): the
antidifference is found in the space spanned by the shifts of the terms,
and verified by its construction. In a form of degree 2 in a function of
order 2 the multiple of Cassini's identity which leaves the fewest
products is taken out: the sum of `fibonacci(k)*fibonacci(k + 1)` is
`-(-1)**n/2 + fibonacci(n + 1)**2 - 1/2`, not `fibonacci(n + 1)**2/2 +
fibonacci(n)*fibonacci(n + 2)/2 - 1/2`.

An infinite sum is given under the condition that every root of the
recurrence of its terms has a modulus below 1: `|x| < 1/GoldenRatio` for
`fibonacci(k)*x**k`, decided when the ratio is a number. The condition is
sufficient, not necessary: when the dominant root cancels in the summand
(`(fibonacci(k + 1) - GoldenRatio*fibonacci(k))*x**k`) the sum converges
on a larger disk, where it stays unevaluated.

The closed forms with two parameters may be undefined on a curve of them
(`chebyshevt(2*k, y)*x**k` where the denominator `1 - 2*x*(2*y**2 - 1) +
x**2` vanishes): no case is made for a curve, only for the isolated
values of one parameter. The tribonacci numbers and the Fibonacci and
tribonacci polynomials are defined from 0 on, the Fibonacci polynomials from
1 on (below, they raise `ValueError`, as in SymPy). The checks of
`summation`, which take the summand below the range, read such a term as
undefined: a finite sum from where the terms are defined has its closed
form, down to the first undefined term of the reversed ranges, and a sum
over a range with an undefined term (`fibonacci(k, x)` from 0) stays a
`Sum` (known bugs, batch 29: the finite sums were only given by
`cfinite_sum`).

```python
>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.functions import fibonacci, tribonacci
>>> from sympy_extras.concrete.summations import summation
>>> from sympy_extras.concrete.cfinite import cfinite_sum
>>> k, n, x = Symbol('k', integer=True), Symbol('n', integer=True), Symbol('x')
>>> summation(fibonacci(k)*fibonacci(k + 1), (k, 0, n))
-(-1)**n/2 + fibonacci(n + 1)**2 - 1/2
>>> summation(fibonacci(k)*x**k, (k, 0, oo))
Piecewise((-x/(x**2 + x - 1), Abs(x) < -1/2 + sqrt(5)/2), (Sum(x**k*fibonacci(k), (k, 0, oo)), True))
>>> cfinite_sum(tribonacci(k), k, 0, n)
-tribonacci(n + 1)/2 + tribonacci(n + 3)/2 - 1/2
>>> summation(tribonacci(k), (k, 0, n))
-tribonacci(n + 1)/2 + tribonacci(n + 3)/2 - 1/2
>>> summation(fibonacci(k, x), (k, 0, n))
Sum(fibonacci(k, x), (k, 0, n))

```

### Products of doubling arguments

A product whose term is `c*G(k + 1)/G(k)` for a function `G` of `Q**k`
telescopes (`concrete.products.telescoping_product`): `cos(x/2**k)`,
`(1 + 2*cos(x/3**k))/3`, `1 + x**(2**k)`, `(1 + x**(1/2**k))/2`. To
infinity the value is that of a meromorphic function of the parameters,
`sin(x)/x` for the product of `cos(x/2**k)` from 1, with the case where
the argument of the functions is 0 (every factor is 1 there); at a value
where a factor is undefined (`x = pi` for `1/cos(x/2**k)`) the product is
undefined and the closed form need not be. A finite product is given
where the denominator of its closed form, in the upper limit or
trigonometric, is not 0, and stays a product elsewhere. The isolated
values of the parameters get their cases as for the other products, the
real ones only (`x = 1` and `x = -1`, not `x = I`, for the product of
`1 + x**(2**k)` from 2).

A constant factor of an infinite product is not taken out when the
product of the rest is not found: `(1/2)**oo` times an unevaluated product
was 0, also for `(1 + x**(1/2**k))/2`, whose product is `(x - 1)/log(x)`.

```python
>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.functions import cos
>>> from sympy_extras.concrete.products import product
>>> k, n, x = Symbol('k', integer=True), Symbol('n', integer=True), Symbol('x')
>>> product(cos(x/2**k), (k, 1, oo))
Piecewise((1, Eq(x, 0)), (sin(x)/x, True))
>>> product(1 + x**(2**k), (k, 0, oo))
Piecewise((1/(1 - x), Abs(x) < 1), (Product(x**(2**k) + 1, (k, 0, oo)), True))
>>> product(cos(x/2**k), (k, 1, n))
Piecewise((sin(x)/(2**n*sin(x/2**n)), Ne(sin(x/2**n), 0)), (Product(cos(x/2**k), (k, 1, n)), True))

```

### Rising factorials over factorials in products

The product of a rational function is a quotient of rising factorials
(SymPy's form). Those whose first arguments and lengths differ by
integers form a class, and a class whose exponents add up to 0 is the
rational function it is: the product of `1 + 1/k` from 1 to `n` is `n +
1`, not `RisingFactorial(2, n)/factorial(n)`. The other classes are
kept, without gamma functions: `RisingFactorial(3/2, n)/factorial(n)` for
the product of `(k + 1/2)/k`. The rational function may be defined where
the quotient is `0*zoo`, at a pole of a factorial.

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.concrete.products import product
>>> k, n = Symbol('k', integer=True), Symbol('n', integer=True)
>>> product(1 + 1/k, (k, 1, n)), product(1 - 1/k**2, (k, 2, n))
(n + 1, (n + 1)/(2*n))

```

## Series solutions of differential equations (ODE round, task OG)

`series_solution` (`sympy_extras.solvers.series_ode`) gives the general
solution of an ordinary differential equation as a series at a point,
with `t = x - x0` (`1/x` at `oo`, `-1/x` at `-oo`).

### The truncation of a series solution

When the exponents at the point are real, the series has every term
below `t**N` and the order term `O(t**N*log(t)**L)` (`L` the highest
power of the logarithm), with `N = n + rho_min` for the least exponent
`rho_min`, raised to `rho_max + 1` when that is needed to keep the
leading term of every solution: at an ordinary point `n = 6` gives
`O(x**6)`, the Taylor polynomial of degree 5 (SymPy's
`2nd_power_series_ordinary` drops its last term). Complex exponents, or
exponents with parameters, cannot be compared: each class `rho` of
exponents modulo the integers is written `t**rho*(... + O(t**K))` with
`K = n` (more when another exponent of the class lies further). The
orders are not checked against the residual by the function: the tests
substitute the series into the equation and check that the residual
starts at the right power.

```python
>>> from sympy_extras.core import Function, Rational, Symbol
>>> from sympy_extras.solvers.series_ode import series_solution
>>> x = Symbol('x')
>>> y = Function('y')(x)
>>> series_solution(x**2*y.diff(x, 2) + x*y.diff(x) + (x**2 - Rational(1, 4))*y, y)[0].series
C2*sqrt(x)*(x**4/120 - x**2/6 + 1) + C1*(x**4/24 - x**2/2 + 1)/sqrt(x) + O(x**(11/2))
>>> series_solution(x**2*y.diff(x, 2) + x*y.diff(x) + y, y, n=4)[0].series
x**I*(C2 + O(x**4)) + (C1 + O(x**4))/x**I

```

### The constants of a series solution

The constant of the exponent `rho + k` (of a root of the indicial
polynomial) is the coefficient of `t**(rho + k)` in the solution, the
coefficient being zero in the other basis series; for the `l`-th
constant of a repeated exponent it is the coefficient of
`t**(rho + k)*log(t)**l/l!`. At an ordinary point `C1 = y(x0)`,
`C2 = y'(x0)`, `C3 = y''(x0)/2`, ...: initial values are the constants.
For a nonlinear equation at an ordinary point the constants are the
same Taylor coefficients; at a singular point they are the coefficients
`c_k` which the equation leaves free.

### Parameters in series solutions

The exponents are grouped for generic values of the parameters (`nu`
and `-nu` are two classes for Bessel's equation). The isolated values
at which a computed coefficient is undefined (a denominator
`P_0(rho + k)` of the terms up to the truncation vanishes) or at which
the series is no longer general (two exponents coincide) get cases of
their own, computed again at the value: which values are special
depends on `n`, since only the computed terms are looked at
(`special_values=False` turns the cases off).

```python
>>> nu = Symbol('nu')
>>> series_solution(x**2*y.diff(x, 2) + x*y.diff(x) + (x**2 - nu**2)*y, y, n=3)[0].series.args[1]
(C2*(x**2/4 + (1 - x**2/4)*log(x)) + C1*(1 - x**2/4) + O(x**3*log(x)), Eq(nu, 0))

```

### Series solutions at irregular and nonlinear singular points

At an irregular singular point of a linear equation the series of the
Frobenius form `t**rho*sum(c_k t**k log(t)**l)` are formal (divergent
in general) and fewer than the order: they are given with
`complete=False`, the others have exponential parts
(`sympy_extras.solvers.irregular.local_exponential_parts`). A nonlinear
equation at a point where it cannot be solved for an analytic highest
derivative gets its power series solutions by undetermined
coefficients, kind `'singular'`, with `complete=False` when they have
fewer constants than the order (the Lane-Emden equation at 0: the
solutions finite there); no series is given when the leading
coefficient is restricted to finitely many values (`x*y' = y + y**2`)
or a coefficient has no solution (a logarithm would be needed).
Initial values are taken at an ordinary point, or at such a singular
point, where they set the free coefficients and must agree with the
coefficients the equation fixes; at a singular point of a linear
equation they raise `ValueError` (which solutions are finite there is
not decided).

```python
>>> from sympy_extras.core import Integer
>>> series_solution(x**2*y.diff(x) + y - x, y)[0].complete
False
>>> lane_emden = y.diff(x, 2) + 2*y.diff(x)/x + y**5
>>> series_solution(lane_emden, y, ics={y.func(Integer(0)): Integer(1)})[0].series
1 - x**2/6 + x**4/24 + O(x**6)

```

## Systems of differential equations (ODE round, task OF)

### Complex solutions of real linear systems

The eigenvalues of a real matrix come in conjugate pairs, and so do the
solutions `exp(I*w*x)*(u + I*v)` of `Y' = A Y`. When neither `A` nor `b`
contains `I`, `dsolve_system` replaces each such column and its conjugate
partner by their real and imaginary parts, `exp(...)*(cos(w*x)*u -
sin(w*x)*v)` and `exp(...)*(sin(w*x)*u + cos(w*x)*v)` (the parts split
formally, the symbols taken real), which span the same solutions; the
particular solution is computed from the real matrix. SymPy's `dsolve`
does the same for constant coefficients. A system with `I` keeps its
exponentials. `rewrite('exp')` on the entries gives the exponential
form back.

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.matrices.dense import ExprMatrix
>>> from sympy_extras.solvers.linear_systems import dsolve_system
>>> t = Symbol('t')
>>> dsolve_system(ExprMatrix.from_rows([[1, -1], [1, 1]]), t).fundamental
ExprMatrix([[exp(t)*cos(t), -exp(t)*sin(t)], [exp(t)*sin(t), exp(t)*cos(t)]])

```

### What `solve_ode_system` returns

`solve_ode_system(equations, functions)` takes SymPy's arguments, but
its result is always a list of families, where `dsolve` returns one
family as a list of equations and several as a list of lists: one shape
is easier to use. A family is an `Eq(f(t), ...)` for every function, in
the order given, with the constants `C1, C2, ...`, the constants of
independent components named apart. When the solutions are found only
implicitly, a family is a list of relations: the first integrals
`Eq(F(x, y), C1)` alone when the motion along the orbits is not found
(Lotka–Volterra), or the orbit `Eq(y(t), g(x(t)))` of each branch with the
time `Eq(C2 + t, Integral(x'(t)/P(x(t), g), t))` when the quadrature has
no closed form, as `dsolve` writes implicit solutions. A system whose
equations are dependent (an underdetermined system: some function is
free) has no family, `[]`, as has a system nothing solves.

```python
>>> from sympy_extras.core import Eq, Function, Symbol
>>> from sympy_extras.solvers.ode_systems import solve_ode_system
>>> t = Symbol('t')
>>> x, y = Function('x')(t), Function('y')(t)
>>> solve_ode_system([Eq(x.diff(t), x**2), Eq(y.diff(t), -y**2)], [x, y])
[[Eq(x(t), 1/(-C1 - t)), Eq(y(t), 1/(-C2 + t))]]
>>> solve_ode_system([Eq(x.diff(t), x - x*y), Eq(y.diff(t), -y + x*y)], [x, y])
[[Eq(x(t) + y(t) - log(x(t)) - log(y(t)), C1)]]
>>> solve_ode_system([Eq(x.diff(t, 2) + y.diff(t), 0), Eq(x.diff(t) + y, 0)], [x, y])
[]

```

## Initial and boundary value problems (ODE round, task OE)

### Conditions at singular points and at infinity

A condition `y(x0) = v` at a point where the general solution is not
defined (a singular point of the equation), or at `oo` or `-oo`, is a
condition on the limit of the solution there; at a finite point from the
right, or from the left when all the other points of the conditions are
left of it (the solution is sought between the points). A combination of
parts which diverge must vanish: `(C1 + sin(x))/x` with `y(0) = 1` is
`sin(x)/x`, and `y(0) = 2` has no solution. At infinity, parts which
oscillate without a limit must vanish when they are periodic with a
common period and linearly independent together with `1` (`C1*sin(x) +
C2*cos(x)` tends to `0` only for `C1 = C2 = 0`); other oscillating parts
are not decided (`NotImplementedError`).

```python
>>> from sympy_extras.core import Function, Symbol, oo
>>> from sympy_extras.functions import cos
>>> from sympy_extras.solvers.ode import solve_ode
>>> x = Symbol('x')
>>> y = Function('y')
>>> solve_ode(x*y(x).diff(x) + y(x) - cos(x), y(x), ics={y(0): 1})
[Eq(y(x), sin(x)/x)]
>>> solve_ode(x*y(x).diff(x) + y(x) - cos(x), y(x), ics={y(0): 2})
[]
>>> solve_ode(y(x).diff(x, 2) + y(x), y(x), ics={y(oo): 0})
[Eq(y(x), 0)]

```

### What `ics` returns

`solve_ode(ode, y, ics=...)` returns the solutions which satisfy the
conditions:

- `[]` when none does. For a linear equation this is a proof (its general
  solution has all the solutions); for a nonlinear one it says that no
  member of the families found, no limit of a family with one constant as
  the constant grows, no constant solution, and no member translated by a
  period of the equation in `y` satisfies them (`y' = cos(y)**2` with
  `y(0) = pi` has `pi + atan(x)`, which the family `atan(C1 + x)` does not
  reach); an initial value problem analytic at its point has a solution,
  and raises `NotImplementedError` instead (see *Conditions at branch
  points and where the solution is not unique*);
- a case `nan` of a `Piecewise` where the parameters take values for
  which no solution satisfies the conditions (as `solve_equation` gives
  `nan` cases), and a case for each value at which the solution changes:
  the eigenvalues of `y'' + k**2*y = 0` with `y(0) = y(pi) = 0` are the
  integers, a family written `Contains(k, Integers)` (`Contains((k -
  v)/p, Integers)` for `k = v + p*n`), with the solutions `C1*sin(k*x)`;
- the constants which the conditions leave free, named `C1, C2, ...` again
  in each case, and without the numeric factors of their coefficients
  (`C1*sin(k*x)`, not `2*I*C1*sin(k*x)`); a symbol of the conditions named
  like a constant stays a parameter;
- several solutions when the conditions fix the constants of a nonlinear
  solution in several ways (Clairaut's `y = C1*x + C1**2` with `y(0) = 1`:
  `C1 = 1` and `C1 = -1`); an implicit solution stays implicit;
- `NotImplementedError` when a condition cannot be applied (a limit not
  found, a system not solved, an implicit solution undefined at the point
  of the condition) or a case fails the check against the conditions; no
  partial result is returned. Except when the solution of the initial
  value problem is unique, by the theorem of Picard and Lindelöf (the
  conditions give `y, ..., y^(n-1)` at one point, where the equation
  solved for `y^(n)` is analytic): a solution found which satisfies them
  is then the solution (`y' = y**2 - y - 1` with `y(0) = (1 + sqrt(5))/2`,
  where the implicit general solution has `log(0)`, is the constant
  `(1 + sqrt(5))/2`).

With `special_values=False` only the generic solution is returned, without
the cases of the parameters.

```python
>>> from sympy_extras.core import Function, Symbol, pi
>>> from sympy_extras.solvers.ode import solve_ode
>>> x, k = Symbol('x'), Symbol('k')
>>> y = Function('y')
>>> solve_ode(y(x).diff(x, 2) + k**2*y(x), y(x), ics={y(0): 0, y(pi): 0})
[Eq(y(x), Piecewise((0, Eq(k, 0)), (C1*sin(k*x), Contains(k, Integers)), (0, True)))]
>>> solve_ode(y(x).diff(x, 2) + y(x), y(x), ics={y(0): 0, y(pi): 1})
[]
>>> from sympy_extras.functions import cos
>>> solve_ode(y(x).diff(x) - cos(y(x))**2, y(x), ics={y(0): pi})
[Eq(y(x), atan(x) + pi)]

```

### Branches through a symbolic initial value

When the solution of an initial value problem has several branches
(`+-sqrt(...)`) and the initial value is a symbol, each branch is returned
where it takes the value, with the condition on the data (solvers round,
task IVP). The condition is exact for complex data: `sqrt(c**2) = c` holds
for `re(c) > 0`, and for `re(c) = 0` with `im(c) >= 0`; for a symbol
declared real it is `c >= 0`. Two branches whose conditions together hold
everywhere share one `Piecewise`, the second where the first fails. The
values of the data where a branch is at its branch point (`c = 0` for
`sqrt(c**2 + x**2)`) or where the solution is undefined (`1/(1/c - x)` at
`c = 0`) get cases of their own, first, with the problem solved again
there; when several solutions are found there, the others come as further
`Piecewise` with `nan` elsewhere. Before, the branch was checked at one
positive value of the data and returned for every value (`sqrt(c**2 +
x**2)` for `c = -2`, where the solution is `-sqrt(x**2 + 4)`). Mathematica
returns both branches without conditions, each of which is wrong for half
of the data; the alternative here would be the real conditions only
(`c > 0`), which are wrong for complex data.

```python
>>> from sympy_extras.core import Function, Symbol
>>> from sympy_extras.solvers.ode import solve_ode
>>> x, c = Symbol('x'), Symbol('c', real=True)
>>> y = Function('y')
>>> solve_ode(y(x).diff(x) - x/y(x), y(x), ics={y(0): c})
[Eq(y(x), Piecewise((x, Eq(c, 0)), (nan, True))), Eq(y(x), Piecewise((-x, Eq(c, 0)), (sqrt(c**2 + x**2), c >= 0), (-sqrt(c**2 + x**2), True)))]

```

### Conditions at branch points and where the solution is not unique

A solution with a radical `B**(p/q)` whose radicand vanishes at the point
of a condition to an order `m` which `q` divides is replaced by its
analytic branches there, each checked: `y*y' = x` with `y(0) = 0` has `x`
and `-x`, not `+-sqrt(x**2)`, which is `+-Abs(x)` for a real `x` and is
not differentiable at the point. Where the initial value problem is not
analytic (the equation solved for `y^(n)` is not analytic at the data:
`y' = 3*y**(2/3)` at `y = 0`), its solution need not be unique: the
constant solutions and the limits of the families with one constant which
satisfy the conditions are returned besides the members of the families
(`[0, x**3]`); the solutions glued from pieces (`0` for `x < a`, `(x -
a)**3` after) are not listed. Where it is analytic, a solution exists
(Cauchy): when none is found, `NotImplementedError` is raised rather than
`[]` (`y' = y**2 - 1` with `y(0) = 0` gave `[]`, its family `1/tanh(C1 -
x)` reaching `-tanh(x)` at `C1 = I*pi/2` only, a pole of `tanh`, which the
solvers did not find; the equations of the constants are now also tried
written with sines and cosines).

```python
>>> from sympy_extras.core import Rational
>>> solve_ode(y(x)*y(x).diff(x) - x, y(x), ics={y(0): 0})
[Eq(y(x), -x), Eq(y(x), x)]
>>> solve_ode(y(x).diff(x) - 3*y(x)**Rational(2, 3), y(x), ics={y(0): 0})
[Eq(y(x), 0), Eq(y(x), x**3)]

```

### Symbolic exponents at a singular point or at infinity

A condition at a singular point on a solution whose parts are powers
`(x - x0)**e*h` with a symbolic exponent `e` (Euler's equation), or at
`oo` or `-oo` on exponentials `exp(e*x)*h` with a symbolic rate, splits on
the exponent: the part tends to `h(x0)` where `e = 0`, to `0` where it
decays (`re(e) > 0` for a power; `re(e) < 0` at `oo`, `re(e) > 0` at `-oo`
for an exponential) and has no limit otherwise, where its coefficient must
vanish. The cases are written with `re` (exact for complex parameters;
the conditions of a real symbol read `k > 0`). Before, `0**k` was taken
for a number and `x*y' = k*y` with `y(0) = 0` gave `0`; `y'' = k**2*y` with
`y(0) = 1`, `y(oo) = 0` raised. The components of a system with
conditions split in the same way (`X' = -a*X`, `Y' = X` with `X(0) = 1`,
`X(oo) = 0` raised; now `exp(-a*t)` where `re(a) > 0`, `nan` elsewhere).
Contradictory cases are dropped.

```python
>>> k = Symbol('k')
>>> solve_ode(x*y(x).diff(x) - k*y(x), y(x), ics={y(0): 0})
[Eq(y(x), Piecewise((0, Eq(k, 0)), (C1*x**k, re(k) > 0), (0, True)))]
>>> from sympy_extras.core import oo
>>> solve_ode(y(x).diff(x, 2) - k**2*y(x), y(x), ics={y(0): 1, y(oo): 0})
[Eq(y(x), Piecewise((nan, Eq(k, 0)), (exp(-k*x), re(k) > 0), (exp(k*x), re(k) < 0), (nan, True)))]

```

### Eigenfunctions written with `sqrt(lam)`

The eigenvalues of a boundary value problem in a parameter under a square
root, `y'' + lam*y = 0` with `y(0) = y(pi) = 0`, are found for the root
`s = sqrt(-lam)` (the exponentials of the solution are periodic in `s`),
a family `Contains(I*s, Integers)`. In such a case `s` is imaginary, and
the case is written with `sqrt(lam) = -I*sqrt(-lam)`: `C1*sin(sqrt(lam)*x)`
where `sqrt(lam)` is an integer (that is `lam = n**2`), rather than
`C1*sinh(x*sqrt(-lam))` where `I*sqrt(-lam)` is one, as before (solvers
round, task IVP). The generic branches keep their exponential form.

```python
>>> from sympy_extras.core import pi
>>> lam = Symbol('lam')
>>> solve_ode(y(x).diff(x, 2) + lam*y(x), y(x), ics={y(0): 0, y(pi): 0})
[Eq(y(x), Piecewise((0, Eq(lam, 0)), (C1*sin(sqrt(lam)*x), Contains(sqrt(lam), Integers)), (0, True)))]

```

### Antiderivatives in a solution with conditions

An indefinite integral `Integral(f(x), x)` in a general solution is no
function of `x` (its constant is not fixed), so the conditions cannot be
applied to it; it is rewritten as the definite integral from the point of
the first condition, `Integral(f(t), (t, x0, x))`, the constants of the
solution absorbing the difference, and is `0` at `x0`.

```python
>>> from sympy_extras.core import Function, Symbol
>>> from sympy_extras.functions import sin
>>> from sympy_extras.solvers.ode import solve_ode
>>> x = Symbol('x')
>>> y = Function('y')
>>> solve_ode(y(x).diff(x) - sin(sin(x)), y(x), ics={y(0): 0})
[Eq(y(x), Integral(sin(sin(_t)), (_t, 0, x)))]

```

## The driver and the checkers of ODEs (sympy/sympy#32046)

### The unknown at another argument

An equation in which the unknown `y(x)` also appears at another argument,
`y(1)`, `y(x - 1)` or `Subs(y'(x), x, 0)`, is a functional, delay or
boundary value equation, not an ordinary differential equation:
`solve_ode` returns `[]` for it (no solution found), and `pdsolve_lie`
does the same for `u(x, 0)` or `u(y, x)` in a PDE. SymPy's `dsolve` takes
`y(1)` for a coefficient and returns `C1*sin(x) + C2*cos(x) + y(1)` for
`y'' + y = y(1)`, which solves it only where `C1*sin(1) + C2*cos(1) = 0`.
The alternative, `y(1)` replaced by an unknown constant `K` and the
condition `K = y(1)` applied to the solution, would solve the boundary
value problems among them; it is not done. The checkers substitute the
solution at the other arguments too, so `check_ode_solution` and
`check_pde_solution` reject such families. A substitution which gives a
derivative at `x`, `Subs(Derivative(y(s), s), s, x)`, is done first.

```python
>>> from sympy_extras.core import Eq, Function, Integer, Symbol
>>> from sympy_extras.functions import cos, sin
>>> from sympy_extras.solvers.ode import check_ode_solution, solve_ode
>>> x, C1, C2 = Symbol('x'), Symbol('C1'), Symbol('C2')
>>> y = Function('y')
>>> solve_ode(y(x).diff(x, 2) + y(x) - y(Integer(1)), y(x))
[]
>>> check_ode_solution(y(x).diff(x, 2) + y(x) - y(Integer(1)), Eq(y(x), C1 + C2*sin(x - 1)), y(x))
True

```

### Checking the families of a system

`check_ode_system(equations, family)` checks a family, an `Eq(f(t), ...)`
for every function; a list of several families one after the other (as
SymPy's `dsolve` flattens the solutions of a nonlinear system) is checked
family by family, `False` when one fails (SymPy's `checksysodesol` keeps the
last equation of each function and checks that one only). A list which is
not made of such blocks is not decided (`None`), and an equation not
solved for its function, `Eq(2*x(t), ...)`, is solved for it when it is
linear in it. As `check_ode_solution`, the answer is `None`, not `True`,
for a family whose residuals vanish for `t > 0` only (`f = 2*t*log(t) -
2*t` for `f' = log(t**2)`, wrong by `2*pi*I` for `t < 0`): SymPy answers
`True` after expanding the logarithms with `force=True`; `False` would
call a solution on the positive axis no solution.

```python
>>> from sympy_extras.core import Eq, Function, Symbol
>>> from sympy_extras.functions import log
>>> from sympy_extras.solvers.ode_systems import check_ode_system
>>> t = Symbol('t')
>>> f, g = Function('f')(t), Function('g')(t)
>>> print(check_ode_system([f.diff(t) - log(t**2), g.diff(t) - 1], [Eq(f, 2*t*log(t) - 2*t), Eq(g, t)]))
None
>>> check_ode_system([f.diff(t) - log(t**2), g.diff(t) - 1], [Eq(f, t*log(t**2) - 2*t), Eq(g, t)])
True

```

### Initial conditions of a system

`solve_ode_system(equations, functions, ics=...)` takes the conditions as
SymPy's `dsolve` does (`{x(0): 1, y(t).diff(t).subs(t, 0): 0}`) and returns
the members of its families which satisfy them, by the rules of `ics` for
one equation: linear algebra with the cases of the parameters for a family
affine in its constants (the cases are those of the whole vector, the same
in every component), the native `solve_system` otherwise; the constants the
conditions leave free are kept, renamed `C1, C2, ...` in every component;
`[]` when no member satisfies them (a proof for a linear system);
`NotImplementedError` when they cannot be applied (a family given by
relations, as the first integrals of a nonlinear system). The indefinite
integrals of a solution become definite integrals from the point of the
first condition, the same integral in every component, before the constants
are solved for: SymPy solves for them while the integrals are not done and
evaluates the pieces afterwards with antiderivatives which differ by a
constant, so its `x(0)` can be `-1/2` for the condition `x(0) = 0`
(sympy/sympy#32046 DY1). An alternative is to return the general solution
with the conditions as equations on its constants; this would leave the
work to the caller.

```python
>>> from sympy_extras.core import Integer, pi, symbols
>>> from sympy_extras.functions import cos, sin
>>> from sympy_extras.solvers.ode_systems import solve_ode_system
>>> x, y = Function('x'), Function('y')
>>> solve_ode_system([Eq(x(t).diff(t), sin(t) - y(t)), Eq(y(t).diff(t), x(t) + cos(2*t))], [x(t), y(t)],
...                  ics={x(Integer(0)): Integer(0), y(Integer(0)): Integer(0)})
[[Eq(x(t), t*sin(t)/2 - cos(t)/3 + cos(2*t)/3), Eq(y(t), -t*cos(t)/2 + 4*sin(t)*cos(t)/3 + sin(t)/6)]]
>>> k = symbols('k')
>>> solve_ode_system([Eq(x(t).diff(t), y(t)), Eq(y(t).diff(t), -k**2*x(t))], [x(t), y(t)],
...                  ics={x(Integer(0)): Integer(0), x(pi): Integer(0)})[0][0]
Eq(x(t), Piecewise((0, Eq(k, 0)), (-C1*sin(k*t), Contains(k, Integers)), (0, True)))

```

## Discontinuous and distributional right-hand sides (ODE round, task OC)

### Steps and point masses in linear ODEs

A linear ODE whose right-hand side has `Heaviside`, `DiracDelta` (and its
derivatives), `sign`, `Abs`, `Min`, `Max` or a `Piecewise` with the
variable in a condition is solved on the **real line**, with `x` taken
real (these functions of `x` have no other meaning as distributions), and
in the sense of distributions: the quadratures of variation of parameters
are continuous at the jumps and jump by `c` at a mass `c*DiracDelta(x -
p)` (`sympy_extras.solvers.distributional`), so `y, ..., y^(n-2)` are
continuous and `y^(n-1)` jumps by the weight of a delta over the leading
coefficient there (Green's function). A solution which solves the
equation on each interval but jumps elsewhere is not one: `check_ode_solution`
rejects it. The value at a jump (`Heaviside(0) = 1/2`) is not part of the
answer, whose functions are defined almost everywhere.

The answer is written in the family of the right-hand side: with
`Heaviside` for a right-hand side with `Heaviside` or `DiracDelta`; with
`Abs` for one with only `sign` and `Abs` when every jump can be written
so (`sign(x - p)*B(x)` is `B(p + Abs(x - p))` for `B` odd about `p`, and
`Abs(x - p)*B(x)/(x - p)` when `x - p` divides `B`); as a `Piecewise`
otherwise. The points must be ordered: numbers, or symbols whose order
the assumptions decide; otherwise the quadratures stay unevaluated.

```python
>>> from sympy_extras.core import Function, Symbol
>>> from sympy_extras.functions import DiracDelta, Heaviside, Piecewise, sign, Abs
>>> from sympy_extras.solvers.ode import solve_ode
>>> x = Symbol('x')
>>> y = Function('y')(x)
>>> solve_ode(y.diff(x, 2) + y - DiracDelta(x - 1), y)
[Eq(y(x), C1*sin(x) + C2*cos(x) + sin(x - 1)*Heaviside(x - 1))]
>>> solve_ode(y.diff(x) + y - Piecewise((1, x < 1), (0, True)), y)
[Eq(y(x), C1*exp(-x) + Piecewise((1, x < 1), (exp(1 - x), True)))]
>>> solve_ode(y.diff(x) - sign(x), y), solve_ode(y.diff(x) - Abs(x), y)
([Eq(y(x), C1 + Abs(x))], [Eq(y(x), C1 + x*Abs(x)/2)])

```

The other way of writing a solution: its step form,
`step_form(solution, x).as_piecewise()` or `.as_heaviside()`.

### The Laplace transform method

`dsolve_laplace` and `dsolve_laplace_system`
(`sympy_extras.solvers.laplace_ode`) take the initial values at `0-`, so
that a delta at `t = 0` acts on them, and give the solution on `t > 0`
(at `t = 0` too when the right-hand side has no mass there); the
right-hand side is read on `t >= 0` only. The missing initial values are
the constants `C1, C2, ...` in the order of the functions and their
derivatives. The isolated values of the parameters (of the equation
and of the initial values; the complex ones as in "Complex isolated values
of the parameters", a complex value which is not solved getting no case)
where the generic solution is undefined get a
case of their own, first, solved again there (`y'' + a**2*y =
Heaviside(t - 1)` at `a = 0`, solvers round, task IVP; before, the
generic solution alone, `nan` there); a case which is not solved leaves
the generic solution alone. A mass `DiracDelta(t - a)` of the solution is
not multiplied by the step `Heaviside(t - a)` which starts the smooth
part there. A system must be normal (the degree of `det A(s)` the number
of initial values): the others get `None`. `solve_ode` gives the general
solution on the whole line, with the cases of the parameters.

```python
>>> from sympy_extras.solvers.laplace_ode import dsolve_laplace
>>> t = Symbol('t')
>>> u = Function('u')(t)
>>> dsolve_laplace(u.diff(t, 2) + u - DiracDelta(t), u, {u.subs(t, 0): 0, u.diff(t).subs(t, 0): 0})
Eq(u(t), sin(t))

```

### `piecewise_fold` and bound variables

`piecewise_fold` does not take a `Piecewise` out of a node which binds a
variable of its conditions (a definite `Integral`, a `Sum`), nor out of
an indefinite `Integral` of the variable: SymPy's folds
`Integral(Piecewise((exp(x), x < 1), (0, True)), (x, 0, 2))` into a
`Piecewise` in `x` whose value is `-1 + exp(2)` for `x < 1`, not `-1 + E`
(issue #25), and the indefinite one into an antiderivative which jumps
at 1.

```python
>>> from sympy_extras.core import Integer
>>> from sympy_extras.functions import exp
>>> from sympy_extras.functions.elementary.piecewise import piecewise_fold
>>> from sympy_extras.integrals.integral import Integral
>>> piecewise_fold(Integral(Piecewise((exp(x), x < 1), (0, True)), x, Integer(0), Integer(2))).doit()
-1 + E

```

### Equations of a condition in `simplify` of a `Piecewise`

`simplify` of a `Piecewise` substitutes an equation `Eq(lhs, rhs)` of a
condition into the expression of its pair and into the other relations of
the condition (SymPy's `_piecewise_simplify_eq_and`). The equation holds at
the point where the condition is read: `Eq(f(x), 0)` says that `f`
vanishes at `x`, not on a range of `x` nor next to it. An applied
function or a derivative is therefore not replaced inside an integral,
sum, product, derivative, `Subs` or limit which binds one of its
symbols: SymPy turns `Piecewise((Integral(f(x), (x, 0, 1)), Eq(f(x), 0)),
(1, True))` into one with `Integral(0, (x, 0, 1))`, which is 0 for `f(t)
= t - 2` at `x = 2` where the integral is `-3/2`, and
`Derivative(f(x), x)` under the same condition into `Derivative(0, x)`
(sympy/sympy#32181 PC2). A symbol on the left is replaced as `subs` does,
which already leaves a bound symbol alone and takes a derivative at the
point (`Subs(Derivative(f(x), x), x, 0)` under `Eq(x, 0)`).

When the substitution makes another relation of the condition invalid
(`1/f(x) > 1` under `Eq(f(x), 0)`, `sqrt(x) < y` under `Eq(x, -1)`), the
pair is left as it is rather than decided false (SymPy raises an invalid
comparison, sympy/sympy#32181 PC14).

```python
>>> from sympy_extras.core import Eq, Function
>>> from sympy_extras.simplify.simplify import simplify
>>> f = Function('f')
>>> simplify(Piecewise((Integral(f(x), x, Integer(0), Integer(1)) + x*f(x), Eq(f(x), 0)), (1, True)))
Piecewise((Integral(f(x), (x, 0, 1)), Eq(f(x), 0)), (1, True))
>>> simplify(Piecewise((1, Eq(f(x), 0) & (1/f(x) > 1)), (2, True)))
Piecewise((1, Eq(f(x), 0) & (1/f(x) > 1)), (2, True))

```

### `rewrite(KroneckerDelta)` of a `Piecewise`

SymPy rewrites a `Piecewise` whose conditions are equations and
inequations as `k*value + (1 - k)*rest` with `k` a `KroneckerDelta`, which
takes every value at every point: where a value is singular but not
chosen, `0*zoo` is `nan`. `Piecewise((1/x, Ne(x, 0)), (0, True))` became
`(1 - KroneckerDelta(0, x))/x`, `nan` at `x = 0` where the `Piecewise` is
0 (sympy/sympy#32181 PC7). The rewrite is made here only when every value
is finite at every finite point by its form (polynomials, `exp`, `sin`,
`cos`, `Abs`, ...; see `_finite_everywhere` in
`sympy_extras/functions/_rewrites_misc.py`), and the `Piecewise` is left
as it is otherwise.

```python
>>> from sympy_extras.core import Ne
>>> from sympy_extras.functions import KroneckerDeltaNode
>>> Piecewise((1/x, Ne(x, 0)), (0, True)).rewrite(KroneckerDeltaNode)
Piecewise((1/x, Ne(x, 0)), (0, True))
>>> Piecewise((x**2, Eq(x, 1)), (0, True)).rewrite(KroneckerDeltaNode)
x**2*KroneckerDelta(1, x)

```

## First order equations (ODE round, task OA)

### Implicit solutions made explicit

The first order solvers often end with a relation `F(x, y) = C1`:
`tan(y) = C1 + x` for `y' = cos(y)**2`, `y + log(y) = C1 + log(x)` for
`y' = y/(x*(1 + y))`. `solve_ode` solves the relation for `y`
(`solvers.implicit_forms.explicit_forms`) and returns the explicit
solutions instead **only when every branch solves the equation wherever
it is real**: each branch is substituted into the equation at real
points of the variable, the constants and the parameters, of both signs
and beyond the principal ranges of the inverse functions, and one real
value with a residual reliably not zero keeps the relation (the
symbolic check must not refute a branch either). `asin(y) = C1 + x` from
`y' = sqrt(1 - y**2)` stays implicit: `sin(C1 + x)` solves the equation
only where `cos(C1 + x) >= 0`, which the relation says and the formula
would not.

When a branch has the principal `LambertW(z)`, the branch
`LambertW(z, -1)` (real for `-1/e < z < 0`) is listed after it if it
passes the same checks: `y' = y/(x*(1 + y))` has `LambertW(C1*x)` and
`LambertW(C1*x, -1)`. As that branch is real on a narrow region only, up
to 240 sample points are tried for it; when it fails at a real point it
is no solution and the principal branch is the whole inversion, and
when fewer than three points make it real it was not checked and the
relation stays implicit, as the principal branch alone would not be the
general solution (`y + (x*log(y/x) - 2*x)*y' = 0` lost its family on the
branch -1 so, sympy/sympy#31275 V246; it now has both). With
`solve_ode(..., explicit=False)` the relations are kept as they are:
`solve_ode_system` keeps its orbits so, as first integrals (the
Lotka–Volterra orbit `x + y - log(x) - log(y) = C1`). The translates of a branch by a period are not
listed: `atan(C1 + x)` stands for `atan(C1 + x) + k*pi`, as `solve`
gives the principal branch of `atan` alone. A relation polynomial of
degree three or more in `y` (or in the roots of expressions in `y`)
stays implicit, as the formulas of its roots are longer than it; so does
every relation when `settings.numerical_checks` is off, as the decision
is numerical. The constants are tidied: `exp(C1)` becomes `C1`.
`dsolve_first_order` returns the relation itself.

Known inconsistency: the square of a root kept from SymPy's forms,
`y = (C1/2 + x/2)**2` for `y' = sqrt(y)`, solves the equation for `x +
C1 >= 0` only, and is still returned explicitly (it is no relation
inverted here).

```python
>>> from sympy_extras.core import Function, Symbol
>>> from sympy_extras.functions import cos, sqrt
>>> from sympy_extras.solvers.ode import solve_ode
>>> x = Symbol('x')
>>> y = Function('y')(x)
>>> solve_ode(y.diff(x) - cos(y)**2, y)
[Eq(y(x), atan(C1 + x))]
>>> solve_ode(y.diff(x) - y/(x*(1 + y)), y)
[Eq(y(x), LambertW(C1*x)), Eq(y(x), LambertW(C1*x, -1))]

```

### Singular solutions of equations of higher degree

An equation `F(x, y, y') = 0` of degree two or more in `y'` has, besides
its general solutions, the singular solutions which no value of the
constant gives: the envelope of Clairaut's lines `y = C1*x + g(C1)`,
the lines `y = p0*x + G(p0)` of d'Alembert's equation `y = x*F(y') +
G(y')` for the roots of `p0 = F(p0)`, the curves of the `p`-discriminant
(the resultant of `F` and `dF/dp` in `p = y'`) which solve the equation.
`solve_ode` lists them after the general solutions, each checked where
it is real (the envelope `sqrt(1 - x**2)` of `y = x*y' + sqrt(1 +
y'**2)` on `[-1, 1]` only); a curve which is a member of a family (`y =
0` in `y = C1*(x - C1)**2`) is not listed again. The general solutions of
d'Alembert's equation are relations `Phi(x, P(x, y)) = C1`, one for each
branch `y' = P(x, y)` of the equation, made explicit when they can be
(above).

```python
>>> solve_ode(y - x*y.diff(x) - y.diff(x)**2, y)
[Eq(y(x), C1**2 + C1*x), Eq(y(x), -x**2/4)]
>>> solve_ode(y.diff(x)**2 - 4*y, y)
[Eq(y(x), (C1 + 2*x)**2/4), Eq(y(x), 0)]

```

### Bernoulli's equation with a fractional power

`y' = P(x)*y + Q(x)*y**n` with `n` a rational number which is no
integer is solved as the relation `y**(1 - n) = v`, `v` the solution of
the linear `v' = (1 - n)*(P*v + Q)`: the explicit `y = v**(1/(1 - n))`
solves the equation only where `v` is on the branch of the power (`v >=
0` for `n = 1/2`), which the relation says.

```python
>>> solve_ode(y.diff(x) + y - x*sqrt(y), y)
[Eq(sqrt(y(x)), C1*exp(-x/2) + x - 2)]

```

## Special function solutions of linear equations (ODE round, task OD)

### Parameters in special function solutions of linear equations

`special_solutions` (`solvers.special`, which `dsolve_linear` and
`solve_ode` call) writes the solutions of the Bessel, Whittaker and
Riemann (Gauss) equations. At a singular point the two solutions have
exponents differing by `lambda`; when `lambda` is a symbol (`1 - c` for
the Gauss equation, `2*mu` for Whittaker's, `m` for the associated
Legendre equation), the answer is generic, as Mathematica's: the two
solutions of the point, `hyper((a, b), (c,), x)` and `x**(1 - c)*hyper((a
- c + 1, b - c + 1), (2 - c,), x)`, which coincide (or are undefined) at
the integers `c`; substitute the value first to get the solutions there.
When `lambda` is a known integer (a logarithmic point: Legendre's equation
at `x = 1`, Laguerre's and Hermite's equations), the solution of the
larger exponent there is taken with one at another singular point, and
where a symbolic parameter makes the two coincide on a lattice, the
lattice is a case: the second solution of Laguerre's equation is
Whittaker's `W_{-kappa, 0}(-x)` where `n` is a nonnegative integer (where
`W_{kappa, 0}(x)` is a multiple of the polynomial), and the second of
Hermite's equation is the odd `1F1` where `n/2` is a nonnegative integer.
The solution at the other point has the exponent `(1 + lambda)/2` there,
except where `1 + lambda` is a nonpositive integer: its `2F1` is not
defined there, and its limit is the first solution. For Legendre's
equation (`lambda = 2*n + 1` at infinity) the case is `2*n + 2` a
nonpositive integer, `n = -1, -3/2, -2, ...`, where the second solution is
the one of exponent `-n` at infinity: at `n = -1, -2, ...` the solution of
exponent `n + 1` is the polynomial `legendre(-n - 1, x)`, which is
`legendre(n, x)`. `solve_ode` adds the isolated values at which a `2F1`
of one of the branches is undefined (`n = 1/2` and `n = -3/2`, with
complete elliptic integrals), although the branch which holds there is
defined.

```python
>>> from sympy_extras.core import Function, Symbol, symbols
>>> from sympy_extras.solvers.special import special_solutions
>>> x = Symbol('x')
>>> a, b, n = symbols('a b n')
>>> y = Function('y')(x)
>>> special_solutions(x*y.diff(x, 2) + (b - x)*y.diff(x) - a*y, y)
[hyper((a,), (b,), x), x**(1 - b)*hyper((a - b + 1,), (2 - b,), x)]
>>> special_solutions(x*y.diff(x, 2) + (1 - x)*y.diff(x) + n*y, y)
[hyper((-n,), (1,), x), Piecewise((meijerg(((), (n + 3/2,)), ((1/2, 1/2), ()), -x)/sqrt(x), Contains(n, Naturals0)), (exp(x)*meijerg(((), (1/2 - n,)), ((1/2, 1/2), ()), x)/sqrt(x), True))]
>>> special_solutions(y.diff(x, 2) - 2*x*y.diff(x) + 2*n*y, y)
[hermite(n, x), Piecewise((x*hyper((1/2 - n/2,), (3/2,), x**2), Contains(n/2, Naturals0)), (hyper((-n/2,), (1/2,), x**2), True))]

```

The powers of the linear factors at the singular points are written `c -
x` at the positive points `c` and `x - c` at the others, so that they are
positive between the largest singular point below 0 and the smallest
above: `(1 - x)**(5/12)`, not `(x - 1)**(5/12)`, for the Gauss equation
on `(0, 1)`.

### Which functions write the solutions

A `2F1` of `(1 - u)/2` whose parameters are those of a classical family is
written `legendre`, `chebyshevt`, `chebyshevu` (for any parameters),
`gegenbauer` or `jacobi` (for symbolic ones) of `u`, of the degree `-a`
(the functions of non-integer degree included); of Euler's two forms of a
solution (the two exponents at the point sent to 1) the shorter is taken,
so that the second solution of Chebyshev's equation is `sqrt(1 - x)*sqrt(x
+ 1)*chebyshevu(n - 1, x)`. A `2F1` with numbers which the native
`hyperexpand` writes with complete elliptic integrals is written so. When
an equation of the second order has no hyperexponential solution and
these named functions give both solutions, they are taken before
Kovacic's algorithm, whose Liouvillian forms of the same solutions
(`exp(n*log(x + sqrt(x**2 - 1)))`) are longer.

The confluent `1F1` is kept for Kummer's and Laguerre's equations:
`laguerre(n, x)` and `assoc_laguerre` raise `ValueError` at a non-integer
`n`, so a solution with a symbolic `n` could not be evaluated after a
substitution. Whittaker's `W_{kappa, mu}(t)` is written `exp(t/2)*meijerg([],
[1 - kappa], [mu + 1/2, 1/2 - mu], [], t)` (the Mellin–Barnes integral of DLMF
§13.16), not `whitw`,
which has no SymPy counterpart. The parabolic cylinder equations get
`hermite(nu, s)`, of any index (the native `hermite` takes them all;
SymPy's raises at negative numbers).

```python
>>> from sympy_extras.solvers.linear_ode import dsolve_linear
>>> special_solutions((1 - x**2)*y.diff(x, 2) - 2*x*y.diff(x) + n*(n + 1)*y, y)
[legendre(n, x), Piecewise(((x + 1)**n*hyper((-n, -n), (-2*n,), 2/(x + 1)), Contains(-2*n - 2, Naturals0)), ((x + 1)**(-n - 1)*hyper((n + 1, n + 1), (2*n + 2,), 2/(x + 1)), True))]
>>> special_solutions(x*(1 - x**2)*y.diff(x, 2) + (1 - 3*x**2)*y.diff(x) - x*y, y)
[elliptic_k(x**2), elliptic_k(1 - x**2)]
>>> dsolve_linear((1 - x**2)*y.diff(x, 2) - x*y.diff(x) + n**2*y, y, special_values=False)
[chebyshevt(n, x), sqrt(1 - x)*sqrt(x + 1)*chebyshevu(n - 1, x)]

```

### Second solutions by reduction of order

With one solution `y1` known (a polynomial), the second is `y1*Integral(v)`
for the hyperexponential solution `v` of the reduced equation, whose poles
at the zeros of `y1` are ordinary points. Their part is integrated by
Hermite's reduction, `Integral(v) = U*S + Integral(U*T)` with `S, T`
rational and `U*T` without those poles, and the answer is written as
`U` times a rational function plus `y1` times the special functions of
the rest, without a rational content: for Hermite's equation of index 3
`2*(1 - x**2)*exp(x**2) + sqrt(pi)*(2*x**3 - 3*x)*erfi(x)`, not
`x**3 - 3*x/2` times a quotient by `8*x**2 - 4` with four terms, and no
`Ei` at the roots of a Laguerre polynomial.

```python
>>> dsolve_linear(y.diff(x, 2) - 2*x*y.diff(x) + 6*y, y)
[x**3 - 3*x/2, 2*(1 - x**2)*exp(x**2) + sqrt(pi)*(2*x**3 - 3*x)*erfi(x)]

```

### Real forms of complex solutions

For an equation whose coefficients do not contain `I`, two solutions
conjugate to each other (`I` replaced by `-I`) are replaced by their real
and imaginary parts written with sines and cosines, without a numerical
factor or a leading minus sign; they are combinations of the solutions, so
solutions for all the values of the parameters, and real for real ones. A
pair whose parts still contain `I` is kept.

```python
>>> dsolve_linear(y.diff(x, 2) + 2*y.diff(x)/x + y, y)
[cos(x)/x, sin(x)/x]

```

## Bessel and Whittaker functions of a rational argument (integration round 31, task D1)

### Bessel and Whittaker functions of a rational argument

`pullback_solutions(a, b, c, x)` (`solvers.special_pullbacks`) solves `a
y'' + b y' + c y = 0`, with rational coefficients, in Bessel functions of
the square root of a rational function `f` and in Whittaker functions of
a rational function `f` (Debeerst, van Hoeij and Koepf; van Hoeij and
Yuan). Several answers name the same solutions; the choices are these.

- **Modified functions.** `besseli` and `besselk` of `sqrt(-f)` when the
  leading coefficient of `f` (that of its numerator over that of its
  denominator) is negative, `besselj` and `bessely` of `sqrt(f)`
  otherwise: `K_1(2*sqrt(x))/sqrt(x)`, not `Y_1` of `2*I*sqrt(x)`. A
  leading coefficient with a parameter counts as negative when a minus
  sign can be extracted from it (`-a`), whatever the sign of `a`: both
  forms are solutions for every value.
- **The second Bessel solution** is `besselj` of `-nu` when `nu` is known
  not to be an integer, `bessely` otherwise (a symbolic `nu` included:
  `bessely` is a solution for every `nu`). After a gauge transformation
  (below) the two solutions are written with `Z_nu` and `Z_(nu - 1)`,
  with `Z` either `besselj` and `bessely` or `besseli` and `besselk`; an
  integer order may come out as another integer (`J_2'(x)` with `J_0`
  and `J_1`). A half-integer order (elementary functions) is still
  written with Bessel functions here; `dsolve_linear` finds the
  elementary forms first, by Kovacic's algorithm.
- **Whittaker functions** are written as `special_solutions` writes them:
  `M_{kappa, mu}(f)` as a `1F1` with the factor `exp(-f/2)*f**(mu +
  1/2)` taken into the exponential prefactor, the second solution
  `M_{kappa, -mu}` unless `2*mu` is a known integer, then `W_{kappa,
  mu}(f)` as a Meijer G-function (generic in a symbolic `mu`, as in
  [Parameters in special function solutions of linear
  equations](#parameters-in-special-function-solutions-of-linear-equations)).
  `kappa = 0` is left to the Bessel functions (`M_{0, mu}(f)` is `sqrt(f)
  I_mu(f/2)`), and of `f` and `-f` (`M_{kappa, mu}(f)` and `M_{-kappa,
  mu}(-f)` are proportional) the one of positive leading coefficient is
  written.
- **Scope.** Equations whose normal form is that of a pullback (related to
  it by an exponential product `y -> exp(Integral(u))*y`), any
  coefficients; for the Bessel functions also a gauge transformation `y =
  sqrt(R)*(A*w + B*w')` of a pullback `w` (derivatives of Bessel
  functions, apparent singular points), when the coefficients are
  rational numbers: with parameters or algebraic numbers this step is not
  tried (`None`), as the general algorithm for the map takes minutes
  there. Whittaker pullbacks are sought when the poles of `f` are rational
  points and infinity. `None` means that no answer was found, not that
  there is none.

```python
>>> from sympy_extras.core import Integer, Rational, Symbol, symbols
>>> from sympy_extras.solvers.special_pullbacks import pullback_solutions
>>> x, n = symbols('x n')
>>> pullback_solutions(x, Integer(2), Integer(-1), x)
[besseli(1, 2*sqrt(x))/sqrt(x), besselk(1, 2*sqrt(x))/sqrt(x)]
>>> pullback_solutions(x*(x**2 + 1)**2, (x**2 - 1)*(x**2 + 1), 4*x**3*((x**2 + 1)**2 - n**2), x)
[besselj(n, x**2 + 1), bessely(n, x**2 + 1)]
>>> nu = Rational(1, 3)
>>> pullback_solutions(x**2*(x**2 - nu**2), x*(x**2 - 3*nu**2), (x**2 - nu**2)**2 - x**2 - nu**2, x)
[3*besselj(-2/3, x) - besselj(1/3, x)/x, 3*bessely(-2/3, x) - bessely(1/3, x)/x]

```

## Nonlinear ODEs of order two and more (ODE round, task OB)

### The order of the reductions

`solve_ode` tries the reductions of `sympy_extras.solvers.nonlinear_ode`
after the classical hints and the first order solvers and before the point
symmetries, in a fixed order: the dependent variable missing, an exact
equation (a first integral), the independent variable missing, the
inversion `x = 1/t, y = u/t` when it makes the equation autonomous, a
scaling symmetry. The inversion comes before the scaling: `y'' =
y**2/x**5` is invariant under both, the inversion gives `u'' = u**2`, the
scaling an Abel equation. The first reduction which gives a solution is
taken: `y y'' + y'^2 - 1` is exact and autonomous, and its first integral `y y' - x = C1` gives `y =
+-sqrt(x**2 + 2*C1*x + 2*C2)`, the autonomous reduction the same family in
another form. Among the first integrals of an exact equation, those whose
equation is linear come first: `y y''' = y' y''` has `y y'' - y'^2 = C1`
(multiplier 1) and `y''/y = C1` (multiplier `1/y**2`), and the second gives
the exponentials `C2*exp(-C1*x) + C3*exp(C1*x)`. Trying every reduction and
keeping the shortest answer would cost the time of all of them.

```python
>>> from sympy_extras.core import Function, Symbol
>>> from sympy_extras.solvers.ode import solve_ode
>>> t = Symbol('t')
>>> u = Function('u')(t)
>>> solve_ode(u*u.diff(t, 2) + u.diff(t)**2 - 1, u)
[Eq(u(t), sqrt(2*C1*t + 2*C2 + t**2)), Eq(u(t), -sqrt(2*C1*t + 2*C2 + t**2))]

```

### Constants under a root are renamed

An explicit solution in which a constant `C` occurs under a root of the
constants alone (`sqrt(-1/C1)`, which the inversion of a logarithm gives)
is written with `C` replaced by `C`, `-C`, `C**2` or `-C**2` taken
positive, whichever simplifies to the fewest operations, and checked again
by substitution: `y'' = y y'` gives `-sqrt(2)*C1/tan(sqrt(2)*C1*(C2 +
x)/2)` rather than a quotient of exponentials in `sqrt(-1/C1)`. The family
is the same, the constants being arbitrary complex numbers; Mathematica
writes `sqrt(2)*sqrt(C1)*tan(...)`, without the rename. A constant
which occurs only in the arguments of exponentials is replaced by
`log(C)` in the same way: `(C1**2 + exp(2*C1*(C2 + x))/4)*exp(-C1*(C2 +
x))/C1**2` for the catenary `y y'' = y'^2 + 1`, rather than
`(exp(2*(C1*exp(C1) + C2 + x)*exp(-C1)) + 4)*exp(-(C2 + x)*exp(-C1))/4`.

```python
>>> solve_ode(u.diff(t, 2) - u*u.diff(t), u)
[Eq(u(t), -sqrt(2)*C1/tan(sqrt(2)*C1*(C2 + t)/2))]

```

### Singular solutions are left out

The reductions give the general solution only: the constant solutions `y
= c` of `y'' = y y'` (from `p = y' = 0`) and the other singular solutions
are not returned, as in SymPy's `dsolve`.

### Quadratures without an elementary antiderivative

When the quadrature `x = int dy/p(y)` of an autonomous equation has no
elementary antiderivative, the solution is the implicit relation with the
unevaluated integral, `Integral(Derivative(y(x), x)/sqrt(2*C1 + y(x)**4),
x) = C2 + x` for `y'' = 2*y**3` (SymPy's form), not a hypergeometric
function with the conditions of its convergence; Mathematica writes an
inverse function of an elliptic integral.

### Roots introduced by squaring

When the reductions invert an implicit relation (`p/sqrt(1 + p**2) = x +
C1` for the curvature equation `y'' = (1 + y'^2)**(3/2)`), a root is kept
only when it solves the relation at a quarter at least of the real sample
points at which it is real: `-X/sqrt(1 - X**2)` solves `p/sqrt(1 + p**2) =
X` off the real line and at `X = 0` only, and is dropped; `t = X**2` solves
`sqrt(t) = X` for `X > 0`, and is kept. With the numerical checks off
(`settings.numerical_checks`) every root is kept.

## First order and linear equations (SymPy #32046, group A)

### Floats in differential equations

A float in a differential equation is the rational number it stores, as
in the recurrences (above), `apart`, the matrices and `solve`: `dsolve`
solves the equation of these numbers and writes the numbers of the
solutions back as floats of the largest precision of the input
(sympy/sympy#32046 DH5: the characteristic roots of a polynomial with
float coefficients were not found, and `y'' + 2.0*y' + 1.0*y` gave a
family without `exp(-x)`). `0.1` is not `1/10`: `y'' + 0.2*y' + 0.01*y`
has two close exponentials, not `exp(-x/10)` and `x*exp(-x/10)`;
`nsimplify` the input to solve with the decimal fractions.

```python
>>> from sympy_extras.core import Float, Function, Symbol
>>> from sympy_extras.solvers.dsolve import dsolve
>>> x = Symbol('x')
>>> g = Function('g')(x)
>>> dsolve(g.diff(x, 2) + Float(2.0)*g.diff(x) + Float(1.0)*g, g)
[Eq(g(x), C1*exp(-x) + C2*x*exp(-x))]
>>> dsolve(g.diff(x, 2) + Float(0.2)*g.diff(x) + Float(0.01)*g, g)
[Eq(g(x), C1*exp(-0.100000000949766*x) + C2*exp(-0.0999999990502336*x))]

```

### Products of factors in `dsolve`

An equation which is a product is solved factor by factor only when every
factor with a derivative is solved: the solutions of some of them are no
general solution (sympy/sympy#32046 DF8: `(y' - y)*(y' - sin(x*y) -
cos(y))` gave `C1*exp(x)` alone), and the answer is `[]` instead. A
factor without derivatives adds its zeros `y = r(x)` when it is a
polynomial in `y` whose roots are found and the whole equation vanishes
there (not at a pole: `y = x` is no solution of `(y**2 - x**2)*y'/(y -
x)**2`); the zeros of other factors (`y = k*pi` for `sin(y)`) are not
given.

```python
>>> dsolve((g**2 - x**2)*g.diff(x)/(g - x)**2, g)
[Eq(g(x), -x), Eq(g(x), C1)]

```

### Equations not linear in the leading derivative

`dsolve_lie` solves an equation which is not linear in its leading
derivative `y^(n)` for it, and each branch `y^(n) = g_k` on its own; the
answer is the solutions of the branches which solve the equation, `[]`
when a branch has none. A branch which a family of another branch solves
where it is real is not solved again: `sin(C1 + x)` solves both `y' =
sqrt(1 - y**2)` and `y' = -sqrt(1 - y**2)`, and `sin(C1 - x)` would be the
same family. A single branch is an incomplete answer:
`y'**(3/2) + 1 = 0` has the two families `C1 + x*(-1 -+ sqrt(3)*I)/2`
(sympy/sympy#32046 DF4: the reduction by a symmetry kept the first root
of `y'`). A root which `solve` brings in by squaring and which does not
solve the equation (`y' = 1` for `sqrt(y') + 1`) is no branch.

### Integro-differential equations

An equation with `y` inside an integral is no differential equation in
`y`: the symmetry method would take the integral for a parameter, and
`y' = Integral(y, (x, 0, 1))` gave `x = C1 + Integral(y'/Integral(y, (x,
0, 1)), x)`, of which only `C1 = -1/2` solves the equation (its
solutions are `C1*(2*x + 1)`; sympy/sympy#32046 DF3). `dsolve_lie`, and
so `solve_ode`, return `[]`. A value `y(1)` is a parameter.

### Non-elementary integrals in Riccati solutions

A Riccati equation whose linear equation has a single hyperexponential
solution `u1` has the general solution with the integral `V` of `W/u1**2`
(`riccati_ode`); when Risch's algorithm proves `V` not elementary, its
antiderivative is looked for during a tenth of the time limit only (a
special function, which the methods that are not heuristic find at once,
or the unevaluated `Integral`). The heuristic search ran to the time limit
twice: `y' = y + 2*y**2 + c(x)` of sympy/sympy#32046 DR9 took 65 s under a
limit of 10 s, it takes 5 s with the same solution. A special-function
antiderivative found only after a longer search is left as the integral;
raise `settings.timeout` to find it.

## Tensors by components (SymPy #32077-#32081)

### The indices of a tensor by components

The indices of a `diffgeom.tensors.Tensor` are numbered from `0` to
`rank - 1` in every method (`contract`, `transpose`, `symmetrize`,
`raise_index`, `divergence`, `T[i, j]`); a negative number raises
`IndexError` instead of counting from the end as for Python lists. The
contraction did not check its indices, and `contract(0, -1)` of a tensor
of rank 2 kept the index `-1` as a free one: a tensor of rank 1 instead of
the trace (sympy/sympy#32077 TI3, the same defect as `tensorcontraction`
with a negative axis). One rule for every method, and the one the metric
operations already followed; to count from the end, write `T.rank - 1`.

```python
>>> from sympy_extras.core import symbols
>>> from sympy_extras.diffgeom import Metric
>>> from sympy_extras.diffgeom.tensors import Tensor
>>> tx, ty, ta, tb, tc, td = symbols('x y a b c d')
>>> T = Tensor(Metric([[1, 0], [0, 1]], [tx, ty]), [ta, tb, tc, td], 'ud')
>>> T.contract(0, T.rank - 1).components
(a + d,)
>>> try:
...     T.contract(0, -1)
... except IndexError as error:
...     print(error)
no index -1 in a tensor of rank 2

```

## Hypergeometric solutions by rational pullbacks (integration round 31, task D2)

### Which pullbacks are searched

`hypergeometric_pullback_solutions(a, b, c, x)` (`solvers.hypergeometric_pullbacks`)
finds the solutions `W(x) 2F1(A, B; C; f(x))` of `a y'' + b y' + c y = 0`
when the normal form `z'' = r z` of the equation is the pullback by `f` of
Riemann's equation (projective equivalence: `W` is any factor with `W'/W`
rational, an exponential included). `f` has rational coefficients and
degree at most `max_degree` (6 by default); the exponent differences of
Gauss's equation are rational or square roots of rationals. Not searched,
and answered `None`: pullbacks defined only over a number field, the
transformations `y -> r0 y + r1 y'` which change exponent differences by
integers (an operator gauge equivalent to a pullback without being
projectively equivalent to one), Gauss equations with reducible monodromy
(`e0 +- e1 +- einf` an odd integer: their solutions are elementary, for
Kovacic's algorithm). `None` therefore means that no pullback was found,
not that the equation has no `2F1` solution. A pullback of an irreducible
Gauss equation may still be reducible (the dihedral equations, two
exponent differences `1/2`): the `2F1` solutions are then right, and
Kovacic's algorithm finds elementary ones as well. The equations with
three singular points (degree 1) are those of `special_solutions`, which
should be tried first.

### The form of the answer

A pullback is found with the smallest degree; among the pullbacks of that
degree found by the cheapest distribution of the singular points, and
among the six forms of each (the Möbius transformations permuting `0, 1,
oo` act on `f` and permute the exponent differences), the answer is the
pair of solutions with the fewest factors in `W`, then `f` a polynomial,
then a non-integer exponent difference at `0`, then the shortest. Both
solutions are Kummer's at `0` when the exponent difference there is not
an integer (`2F1(A, B; C; f)` and `f**(1 - C) 2F1(A - C + 1, B - C + 1; 2
- C; f)`, up to `W`), otherwise the solution of exponent `0` at `0` and the
one at `1` (`2F1(A, B; A + B + 1 - C; 1 - f)`); of the two forms of each
related by Euler's transformation, the one with the simpler `W`. Different
pullbacks of the same degree can exist (`x**2*(3 - 2*x)` and `-(1 -
2*x)**3/(x*(3 - 2*x)**2)` for the exponent differences `(0, 0, 1/3)`;
a degree lower than expected: the equation of `2F1(2/5, 1/15; 2/3; x**3)`
is also a pullback of degree 2). `W` is a product of powers of
irreducible polynomials written positive at `x = 0` (and an exponential),
constant factors dropped, so that the solutions are real for small
positive `x` when they are real there at all; the `2F1` with half-integer
parameters are named with the complete elliptic integrals when that is
shorter.

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.solvers.hypergeometric_pullbacks import hypergeometric_pullback_solutions
>>> x = Symbol('x')
>>> hypergeometric_pullback_solutions(x*(x - 1)*(2*x - 3)*(2*x + 1), (2*x - 1)*(8*x**2 - 8*x - 3),
...                                   8*x*(x - 1), x)
[hyper((1/3, 2/3), (1,), x**2*(3 - 2*x)), hyper((1/3, 2/3), (1,), (1 - x)**2*(2*x + 1))]

```
## Third order linear equations (integration round 31, task D3)

### Which form of the solutions of a third order equation

`third_order_solutions` (`solvers.third_order`) tries, in this order, a
symmetric square of a second order equation, a generalized hypergeometric
equation (`0F2`, `1F2`, `2F2`, `3F2` of `lam*(x - c)**k` or `lam/x**k`),
and an equation gauge equivalent to a symmetric square (van Hoeij's
ReduceOrder 3 -> 2). An equation which is both a symmetric square and
hypergeometric gets the products of solutions of the second order
equation: Clausen's `3F2(2a, 2b, a + b; a + b + 1/2, 2a + 2b; x)` comes as
`2F1(a, b; a + b + 1/2; x)**2` and its companions, and the square of
Bessel's equation as `besselj(nu, x)**2, besselj(nu, x)*bessely(nu, x),
bessely(nu, x)**2` (its `1F2` form is logarithmic at `0` for integer
`2*nu`); the alternative would be the shorter `pF2` but with functions
less known. `hypergeometric_third_order` gives the `pF2` form directly.
An equation which is hypergeometric and only gauge equivalent to a
symmetric square (the derivatives of the products of Airy functions,
`y''' - 4*x*y' - 6*y = 0`) gets the `1F2` form, which is found without
the order six computations of the gauge case.

```python
>>> from sympy_extras.core import Integer, Symbol, symbols
>>> from sympy_extras.solvers.third_order import third_order_solutions, hypergeometric_third_order
>>> x, nu = symbols('x nu')
>>> third_order_solutions([4*x, 4*x**2 + 1 - 4*nu**2, 3*x, x**2], x)
[besselj(nu, x)**2, besselj(nu, x)*bessely(nu, x), bessely(nu, x)**2]
>>> third_order_solutions([Integer(-6), -4*x, Integer(0), Integer(1)], x)
[x**2*hyper((7/6,), (4/3, 5/3), 4*x**3/9), x*hyper((5/6,), (2/3, 4/3), 4*x**3/9), hyper((1/2,), (1/3, 2/3), 4*x**3/9)]

```

### Points of the conic in the gauge case

The gauge transformation of van Hoeij's ReduceOrder comes from a point of
a conic over `Q(x)` (or `Q(parameters)(x)`). Different points give
different second order equations, all projectively equivalent; of the
point found by the lattice method of van Hoeij and Cremona and its sign
changes `(+-X, +-Y, Z)`, the one whose second order operator has the
smallest degrees is taken (van Hoeij's example gives `D**2 - (4*x - 2)/x`,
as in the paper). A point over `Q(x)` is preferred; where a local
condition forbids one (a square root of a constant modulo a linear factor,
or of the leading coefficients at infinity, which is not rational) the
constants are extended by that square root, and the second order equation
has algebraic constants. A missing square root modulo a factor of degree
two or more is not adjoined: the conic is refused (`conic_point` returns
`None`, and so does `third_order_solutions` in that case) rather than
written over a number field of higher degree.

### Generic parameters in third order equations

The solutions are generic in the parameters, as those of
`special_solutions`: a symbolic exponent difference of a hypergeometric
equation is not an integer, and the basis `x**rho*pF2(...)` of each
exponent `rho` is returned even though two of them coincide (or one is
undefined) where the difference is an integer. Where the difference is a
known multiple of `k` at the point, the basis there needs logarithms and
nothing is returned from that point. The isolated values of the
parameters are left to the caller, as for `special_solutions`.

## Formal power series (series round, task FPS)

### Formal power series at essential singularities

`fps(f, x, x0)` is an identity: the function equals its independent terms
plus the sum of the coefficients times the powers of the local variable
(`x - x0`, `x0 - x`, `1/x`). A function with an essential singularity at
the point has no such series, and `fps` returns it unevaluated: any
function of an argument which is not bounded at the point, except the
logarithm and the inverse trigonometric and hyperbolic functions (whose
expansions there are algebraic-logarithmic: `atan(x)` at `oo` is
`pi/2 - 1/x + ...`), and any power whose exponent times the logarithm of
its base is not bounded.

```python
>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.functions import atan, erf, exp
>>> from sympy_extras.series.formal import fps
>>> x = Symbol('x')
>>> fps(exp(-x), x, oo), fps(erf(x), x, oo)
(exp(-x), erf(x))
>>> fps(atan(x), x, oo).truncate(4)
1/(3*x**3) - 1/x + pi/2 + O(x**(-4), (x, oo))

```

The reason: the limits of the derivatives of `exp(-1/w)` from the right
are all 0, so that the hypergeometric algorithm found the zero series for
`exp(-x)` at `oo` and the series `x` for `exp(-1/x) + x` at 0. The
alternative, SymPy's, is the series of the asymptotic expansion along the
real axis, the exponentially small part dropped (`1 + O(x**(-6))` for
`erf(x)` at `oo`): right in Poincaré's sense on the real axis only, and
not the series of the function in any sector of the complex plane. The
asymptotic expansions with their exponential factors are those of
`series` and `aseries`.

### Parameters in formal power series

The formula of the coefficients holds for the generic values of the
parameters: `fps(besselj(nu, x))` has the coefficient
`(-1)**(k/2)*2**(-k - nu)/(factorial(k/2)*gamma(k/2 + nu + 1))` of
`x**(k + nu)` for an even `k` (0 for an odd one), which is 0 where `gamma`
has a pole (`1/gamma` is entire),
and `fps(hyper([a, b], [c], x))` the coefficient
`rf(a, k)*rf(b, k)/(rf(c, k)*k!)`, refused for a `c` which is a known
nonpositive integer but not split into cases for a symbolic one. The
coefficients of the truncations which are products of rational functions
of the parameters are kept as products (the rising factorials of
`hyper([a, b], [c], x)` multiplied out and simplified took 46 s up to
`x**12`). `fps` returns the function unevaluated when no formula is found
within `settings.timeout` (scaled by `settings.time_scale`), each step of
the hypergeometric algorithm (an equation, a recurrence solved) within a
third of it. The alternative for a special value is to substitute it
first: `fps(besselj(1, x))` is a series in odd powers of `x`.


## Fourier series, residues and continued fractions (series round, task FA)

### Isolated values of the index in Fourier coefficients

The coefficients of `fourier_coefficients` and `fourier_series` are
formulas in the index `n`, a positive integer. Where a term of the
integrand resonates with `cos(n*x)` (`x*sin(x)` at `n = 1`, `cos(a*x)` at
`a = n`) the formula divides by zero; that value gets its own case,
`Eq(n, 1)` first, computed at the point rather than as a limit, as for the
isolated values of the parameters elsewhere. Values of `n` which are not
positive integers (`sin(x/2)`: `n = 1/2`) need no case. The alternative,
the formula alone (SymPy's), is wrong at those `n`.

```python
>>> from sympy_extras.core import Symbol, pi
>>> from sympy_extras.functions import cos, sin
>>> from sympy_extras.series.fouriercoefficients import fourier_coefficients
>>> x = Symbol('x')
>>> fourier_coefficients(x*sin(x), x, (-pi, pi)).an
Piecewise((-1/2, Eq(n, 1)), (-2*(-1)**n/(n**2 - 1), True))
>>> a = Symbol('a', positive=True)
>>> fourier_coefficients(cos(a*x), x, (-pi, pi)).an
Piecewise((1, Eq(a, n)), (2*(-1)**n*a*sin(pi*a)/(pi*a**2 - pi*n**2), True))

```

### Breakpoints of unknown order

A breakpoint with a parameter (`x < c` on `(0, 2*pi)`) whose place in the
interval is not decided by the assumptions on the symbols ends its piece
at `Min(c, 2*pi)` (and `Max` on the other side): the coefficients are
then right for every `c`, `c <= 0` and `c >= 2*pi` included. The
`assumptions` argument (statements such as `c < 2*pi`) decides it and gives
the plain formulas. The alternative, assuming the breakpoints in the
given order, is wrong outside it.

```python
>>> from sympy_extras.functions import piecewise
>>> c = Symbol('c', positive=True)
>>> step = piecewise((1, x < c), (0, True))
>>> fourier_coefficients(step, x, (0, 2*pi)).a0
Min(2*pi, c)/pi
>>> fourier_coefficients(step, x, (0, 2*pi), assumptions=[c < 2*pi]).a0
c/pi

```

### The sum of a Fourier series at a jump

`fourier_sum_at` and `FourierSeries.sum_at` give the value to which the
series converges (Dirichlet's theorem): the mean of the one-sided limits
of the periodic extension of the function, so at the ends of the interval
the mean of `f(a+)` and `f(b-)`; a point outside the interval is moved
into it by the period. The function's own value at a jump is another
number, which the series does not reach.

```python
>>> from sympy_extras.series.fouriercoefficients import fourier_sum_at
>>> fourier_sum_at(x, x, (-pi, pi), pi), fourier_sum_at(step, x, (0, 2*pi), c, [c < 2*pi])
(0, 1/2)

```

### Residues at branch points and at infinity

`residue` reads the coefficient of `1/(x - x0)` in the Laurent series. At
a branch point there is no Laurent series and no residue:
`NotImplementedError` is raised when a power with a non-integer exponent
or a logarithm of an expression which vanishes at the point changes the
expression across its cut (`sqrt(x)`, `sqrt(x**2)/x**2`); one whose cut
cancels (`cosh(sqrt(x))/x`) is meromorphic and has its residue. SymPy gave
`0` for `sqrt(x)`, the coefficient in the Puiseux series. At `oo`, `-oo`
or `zoo` the residue is that of the point at infinity of the Riemann
sphere, `-Res_0 f(1/w)/w**2`, so that the residues of a rational function
sum to zero.

```python
>>> from sympy_extras.core import oo
>>> from sympy_extras.functions import cosh, sqrt
>>> from sympy_extras.series.residues import residue
>>> residue(cosh(sqrt(x))/x, x, 0), residue(x/(x - 1), x, oo)
(1, -1)

```

### Residues at essential singularities

At an essential singularity of a product `A(x)*B(1/x)`, `A` meromorphic
and `B` entire, the residue is the convergent series of the products of
the Laurent coefficients. It is summed by the native summation; when that
finds no closed form the `Sum` is returned (it is the exact value), not an
error.

```python
>>> from sympy_extras.functions import exp
>>> residue(exp(x + 1/x), x, 0), residue(exp(1/x)/(1 - x), x, 0)
(besseli(1, 2), -1 + E)

```

### Residues at a symbolic point

`gamma` and `polygamma` have their poles at the nonpositive integers. At a
point with a symbol, a pole is taken when the argument there is declared a
nonpositive integer (`residue(gamma(x), x, -n)` for `n` a nonnegative
integer is `(-1)**n/n!`); a symbol not declared an integer is a generic
point, with no pole (residue `0`), as limits are generic; an integer of
unknown sign is refused (`NotImplementedError`), since the answer depends
on it.

```python
>>> from sympy_extras.functions import gamma
>>> n = Symbol('n', integer=True, nonnegative=True)
>>> residue(gamma(x), x, -n), residue(gamma(x), x, Symbol('b'))
((-1)**n/gamma(n + 1), 0)

```

## Numerical values of special functions (SymPy #32168, group C)

### Exact values of large arguments

The exact values which grow with the argument are computed up to a size
only: Bernoulli numbers and `zeta` at even integers and negative integers
up to an index of `10**4` (`zeta_functions.EXACT_BERNOULLI_LIMIT`), the
sums of `harmonic`, `digamma` of a rational and the shift of `zeta(s, a)`
and of `gamma` at a half-integer up to `10**4` terms
(`zeta_functions.EXACT_TERMS_LIMIT`), `rf`, `ff` and `binomial` of an
integer order up to `10**4` factors (`factorials.EXACT_PRODUCT_LIMIT`),
and `factorial` up to `10**5` (`factorials.EXACT_FACTORIAL_LIMIT`).
Beyond, the function stays unevaluated, and its numerical value comes from
mpmath: the exact value of `gamma(10**20 + 1/2)` has about `2*10**21`
digits and was built term by term without end, and `expand_func` of it
multiplied `10**20` factors (sympy/sympy#32168 EC23). SymPy computes them
without a bound, and so does an explicit call of the function which
writes the value (`zeta_functions.bernoulli_number`,
`zeta_functions.harmonic_number`, `math.factorial`).

```python
>>> from sympy_extras.core import Rational, expand_func
>>> from sympy_extras.functions import gamma, harmonic
>>> gamma(Rational(7, 2))
15*sqrt(pi)/8
>>> gamma(10**20 + Rational(1, 2))
gamma(200000000000000000001/2)
>>> harmonic(10**5).evalf()
12.0901461298634
>>> expand_func(gamma(10**20 + Rational(1, 2)))
sqrt(pi)*RisingFactorial(1/2, 100000000000000000000)

```

### Factorial powers of a non-integer order at a pole

`rf(x, k) = gamma(x + k)/gamma(x)` and `ff(x, k) = gamma(x + 1)/gamma(x -
k + 1)` of an order `k` which is not an integer are `zoo` where only the
numerator has a pole and 0 where only the denominator has one (SymPy
keeps the node, and its `evalf` gave a wrong finite value: sympy/sympy#32168
EC16). Where both have one, the quotient is the limit along the argument
and stays unevaluated. The node itself is `RisingFactorial(x, k)` or
`FallingFactorial(x, k)`.

```python
>>> from sympy_extras.core import Rational
>>> from sympy_extras.functions import ff, rf
>>> rf(Rational(1, 3), Rational(-7, 3)), rf(-2, Rational(1, 3))
(zoo, 0)
>>> ff(Rational(1, 3), Rational(7, 3)), ff(-2, Rational(1, 2))
(0, zoo)

```

### `gamma` of a large integer-valued float

`gamma(x)` of a float which is an integer is `factorial(x - 1)` only when
`x - 1` is exact in the precision of `x`: `gamma(1.0e16)` stays
unevaluated, since `1.0e16 - 1` rounds to `1.0e16` and `factorial(1.0e16)`
is `1.0e16` times too large (sympy/sympy#32168 EC7). SymPy gives
`factorial(1.0e16)`.

```python
>>> from sympy_extras.core import Float
>>> from sympy_extras.functions import gamma
>>> gamma(Float(1e16)), gamma(Float(1e15))
(gamma(1.0e+16), factorial(999999999999999.0))

```

### Values which mpmath does not confirm

Where a single call of mpmath is known to lose digits silently (`zeta(s,
a)` of a complex shift, `elliptic_k` and `elliptic_e` of a complex modulus,
`fresnels` and `fresnelc` of a large argument, the small values of
`hyper`), the value is computed again at a higher precision until two
agree (`functions._confirmed.confirmed`); a value which does not settle
within five doublings is no value, and `evalf` leaves the function
unevaluated rather than returning digits which may be wrong
(sympy/sympy#32168 EC8, EC13, EC14). A value of `hyper` far below its
first term which keeps shrinking as the precision grows, down to
`2**-1000`, is 0, the convention of `_numeric_zeros.value_or_zero`
(EC20): `hyperexpand` gives the exact value where it is needed.

```python
>>> from sympy_extras.core import Rational
>>> from sympy_extras.functions import hyper
>>> from sympy_extras.simplify.hyperexpand import hyperexpand
>>> hyper([Rational(4, 3)], [Rational(1, 3)], Rational(-1, 3)).evalf()
0.0
>>> hyperexpand(hyper([Rational(4, 3)], [Rational(1, 3)], Rational(-1, 3)))
0

```

### The sign of the argument of `besselj` and `besseli`

A minus sign is taken out of the argument of `besselj` and `besseli` as
`(-1)**nu*f(nu, -z)` for an integer order, and as SymPy's branch factor
`z**nu*(-z)**(-nu)*f(nu, -z)` for another order only where `z` is known
not to be zero; otherwise the function stays. SymPy writes the branch
factor for every order, which is `0/0` where the argument vanishes:
`besselj(1, 1 - x)` was `(1 - x)*besselj(1, x - 1)/(x - 1)`, `nan` at
`x = 1` where the value is 0 (found while fixing sympy/sympy#32168).

```python
>>> from sympy_extras.core import Rational, Symbol
>>> from sympy_extras.functions import besselj
>>> x, n = Symbol('x'), Symbol('n', integer=True)
>>> besselj(1, 1 - x), besselj(1, 1 - x).subs(x, 1)
(-besselj(1, x - 1), 0)
>>> besselj(n, -x)
(-1)**n*besselj(n, x)
>>> besselj(Rational(1, 3), 1 - x)
besselj(1/3, 1 - x)

```


## Laplace transforms left without a value

(Integration round 32, task MG1.) Two kinds of integrals of the Maxima and
REDUCE tests are left unevaluated on purpose.

`exp(-s*t)*asin(t)` and `exp(-s*t)*asin(1/sqrt(t))` over `(0, oo)`: the
argument of `asin` crosses its cut `(1, oo)`, where the value depends on
the side from which the cut is approached (`pi/2 - I*acosh(t)` from below,
SymPy's and this library's value on the cut, `pi/2 + I*acosh(t)` from above,
mpmath's). Maxima's own tests expect the unevaluated form; the Meijer G
table has `asin(t)*Heaviside(1 - t)` (the range `(0, 1)`), where the
function is real.

`x**2*besselj(2, x)` and `cos(x)*Si(x)` over `(0, oo)` diverge (the first
oscillates with the growing amplitude `x**(3/2)`, the integral of the
second to `X` is `sin(X)*Si(X) - Integral(sin(x)**2/x, (x, 0, X))`, which
goes to `-oo`). The Mellin formula of the first gives its Abel sum `3`
(the limit of the integral of `exp(-e*x)*x**2*besselj(2, x)` as `e -> 0`);
that is not the value of the integral, and no value is returned (REDUCE
returns both unevaluated as well).

```python
>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.functions import besselj
>>> from sympy_extras.integrals.meijerint import meijerint_definite
>>> x = Symbol('x')
>>> meijerint_definite(x**2*besselj(2, x), x, 0, oo) is None
True

```

## Parametric cases over the complex numbers (solvers round, task PC)

### Disjoint and joined cases

`parametric_cases` (and `solve(..., cases=True)` over the complex numbers)
gives a comprehensive triangular decomposition: every value of the
parameters is in at most one case, and in none where the system has no
solution. The cells of the decomposition which have the same solutions are
joined, also when one formula holds on a smaller cell only after its
parameters are put in (`b/a` at `b = 0` is the solution `0` of the cell
`b = 0, a != 0`). The condition of a joined case is one conjunction when
one is found which holds on its cells and on no other one, and the
disjunction of the conditions of its cells otherwise. The alternative, the
overlapping cases of one triangular decomposition (as before), is what is
returned when the decomposition needs more than 400 cells. One exception
to the disjointness: a cell with several families of solutions of which
one has an inequation in the unknowns (or is not solved) gives one case
for each family, with the same condition on the parameters, since the
inequation is part of the condition.

```python
>>> from sympy_extras.core import symbols
>>> from sympy_extras.solvers.parametric import parametric_cases
>>> a, b, p, q, x, y = symbols('a b p q x y')
>>> parametric_cases([a*x - b], [x])
[ParametricCase(Ne(a, 0), {(b/a,)}), ParametricCase(Eq(a, 0) & Eq(b, 0), {(x,)})]
>>> parametric_cases([x*(x - a)], [x])
[ParametricCase(True, {(0,), (a,)})]
>>> parametric_cases([a*x + y - 1, x + a*y - 1], [x, y])
[ParametricCase(Ne(a - 1, 0) & Ne(a + 1, 0), {(1/(a + 1), 1/(a + 1))}), ParametricCase(Eq(a, 1), {(1 - y, y)})]

```

### Cubics and quartics with parameters

An unknown whose polynomial in a case has degree three or four, with
coefficients in the parameters only, is written by the formulas of Cardano
and Ferrari, and the case is cut where the formula changes: `3*c3*c1 -
c2**2` for a cubic (Cardano's formula divides by its cube root), the
coefficient `Q` of the depressed quartic (`Q = 0`: a quadratic in `x**2`)
and the condition of the resolvent cubic. The formulas hold for every
branch of the roots. With `radicals=False` the equations are kept
(`solutions` is `None`), except in the cases where every parameter has a
fixed rational value, which get the exact roots of their system as a
system without parameters does. Root objects with parameters
(`CRootOf(x**3 + p*x + q, k)`) are not used over the complex numbers: the
complex roots cannot be numbered continuously in the coefficients (going
round a branch point permutes them), and `IndexedRoot` numbers real roots
only (see the real cases of `cylindrical_cases`).

```python
>>> [str(case.condition) for case in parametric_cases([x**3 + p*x + q], [x])]
['Ne(p, 0)', 'Eq(p, 0)']
>>> parametric_cases([x**3 - a], [x], radicals=False)
[ParametricCase(True, [Eq(-a + x**3, 0)])]

```
## Partial differential equations (solvers round, task PDE)

### The form of a general solution

`pdsolve` returns a general solution with arbitrary functions named `F, G,
H, K, ...`, the letters the equation does not use, as Maple's `_F1, _F2`
and Mathematica's `C[1], C[2]`. A first order quasilinear equation has an
explicit solution `Eq(u, ...)` when `n - 1` first integrals are free of
`u` and the last one has a single root in `u`; otherwise the solution is
the implicit relation `Eq(psi, F(phi_1, ...))` between first integrals,
with `u` on both sides (`Eq(u, F(t*u - x))` for `u_t + u u_x = 0`), not
one branch of it. Complex characteristics give complex arguments, as in
Mathematica: Laplace's equation has `F(x + I*y) + G(x - I*y)`, not a real
form (a real form needs the real and imaginary parts of arbitrary
functions, which are no longer arbitrary). A nonlinear first order
equation has a *complete integral* with the constants `a, b` (Charpit),
not a general solution: the general and singular solutions are envelopes
of it.

```python
>>> from sympy_extras.core import Function, symbols
>>> from sympy_extras.solvers.pde import pdsolve
>>> x, y, t = symbols('x y t')
>>> u = Function('u')(x, t)
>>> pdsolve(u.diff(t) + u*u.diff(x), u)
[Eq(u(x, t), F(t*u(x, t) - x))]
>>> v = Function('v')(x, y)
>>> pdsolve(v.diff(x, 2) + v.diff(y, 2), v)
[Eq(v(x, y), F(x + I*y) + G(x - I*y))]

```

### Cauchy problems: verified or nothing

The solution of a Cauchy problem is returned only when it satisfies the
equation and the data identically. The data are inverted along the
characteristics; an inversion which holds on part of the data only (a
root `sqrt(s**2)` which is `s` for `s > 0`) gives nothing, although the
problem has a solution near the half of the curve where the branch is
right: `y u_x - x u_y = 0` makes `u` a function of `x**2 + y**2`, and the
odd data `u(x, 0) = x` cannot be met on the whole line. The alternative,
the solution with a condition (`sqrt(x**2 + y**2)` for `x > 0`), is not
given.

```python
>>> from sympy_extras.solvers.pde_first_order import cauchy_problem
>>> w = Function('w')(x, y)
>>> cauchy_problem(y*w.diff(x) - x*w.diff(y), w, {w.subs(y, 0): x})
[]
>>> cauchy_problem(y*w.diff(x) - x*w.diff(y), w, {w.subs(y, 0): x**2})
[Eq(w(x, y), x**2 + y**2)]

```

### Types and canonical forms by regions

`classify_pde` gives the type of each region, with the conditions
simplified by quantifier elimination over the reals; when the coefficients
depend on `u` or its first derivatives, the conditions are on them (the
type of a quasilinear equation depends on the solution). `canonical_form`
takes the type of the equation, or of its open region when the only other
one is the set where it is parabolic (`x**2 u_xx - y**2 u_yy`, hyperbolic
off the axes); for an equation hyperbolic in one region and elliptic in
another (Tricomi's) the region must be named, `ValueError` otherwise. When
the change of variables is not inverted (or not verified after its
inversion), the coefficients of the canonical form stay in `x, y`, with
`inverted` false; the alternative, a refusal, would hide forms which are
still useful. Elliptic forms with variable coefficients are not computed.

### Separation of variables: the sign of the constant

`separate_variables` writes the separated equations as `f(x, X, X', ...) +
lambda*X = 0` for the first variable and `g(...) - lambda*V = 0` for the
others, after dividing by the coefficient of the highest derivative of the
first variable (the heat equation gives `X'' + lambda*X = 0` and `T' +
k*lambda*T = 0`, the textbook convention). The multiplier which makes the
equation separate is found among one over the coefficients of the
derivatives and 1 (`r**2` for Laplace's equation in polar coordinates,
which gives `r**2 R'' + r R' + lambda*R = 0` and `Theta'' - lambda*Theta =
0`, the opposite sign of the usual `lambda = n**2`: the convention follows
the first variable). The product solutions carry the cases of the isolated
values of `lambda` (`lambda = 0`) given by `solve_ode`.

### Complete integrals through Mayer's method

When the relations `F = 0, G = a` give `p, q` depending on `u`, `du = p dx
+ q dy` is integrated by Mayer's method; the second ordinary differential
equation may be made separable by splitting the powers of products
(`sqrt((C - a)/y)` as `sqrt(C - a)*sqrt(1/y)`), which is not an identity
for every sign: the complete integral is returned only when it is verified
by substitution, and it may be written for one sign of a variable
(`y*sqrt(1/y)`, which is `sqrt(y)` for `y > 0`, in the complete integral of
`x u_x**2 + y u_y**2 = u`).

### Complete integrals with Lambert's function

When no standard first integral is found, the polynomial first integrals
of degree one and two of Charpit's system in `x, y, u, p, q` are tried
(gaps round, task SI). For `u_x**2 + x u_y = u` it has `p + q - x/2 = a`;
then `p, q` depend on `u` through `w = 4 u - x**2 - 4 a x` only, and `dw =
(2 sqrt(w) - 4 a) (dx - dy)`, so that `sqrt(w) + 2 a log(sqrt(w) - 2 a) =
x - y + b`, which Lambert's function inverts. The complete integral is
written with the **principal branch** `LambertW(z)` and with the constant
factor of its argument taken as the new constant `b` (the argument
`-sqrt(exp(b/a)*exp(x/a)*exp(-y/a))/(2*a*E)` becomes
`b*exp(x/(2*a))*exp(-y/(2*a))`; the substituted form is returned only when
it is verified). The branch `LambertW(z, -1)` gives another complete
integral, not returned; it is real where `-1/e <= z < 0`.

```python
>>> from sympy_extras.core import Function, symbols
>>> from sympy_extras.solvers.charpit import complete_integral
>>> X, Y = symbols('x y')
>>> v = Function('u')(X, Y)
>>> complete_integral(v.diff(X)**2 + X*v.diff(Y) - v, v)
Eq(u(x, y), a**2*LambertW(b*exp(x/(2*a))*exp(-y/(2*a)))**2 + 2*a**2*LambertW(b*exp(x/(2*a))*exp(-y/(2*a))) + a**2 + a*x + x**2/4)

```

## The `solve` front end and systems (solvers round, task SY)

### Radicals of several bases take their principal values

An equation with rational powers of several bases (`sqrt(2*x + 3) -
sqrt(x + 1) = 1`) is solved over the complex numbers with every power at
its principal value, as `sqrt` and `**` evaluate: the candidates are the
roots of the eliminant (the iterated resultant of the equation and the
definitions `t**q = b` of the powers), and a candidate is kept only where
the branch of the powers which vanishes there is the principal one
(`solvers.solvers._unrad_several`). `(-1)**(1/3)` is `exp(I*pi/3)`, so
`x**(1/3) + (x - 2)**(1/3) = 0` has no solution, although `x = 1` is one
for the real cube roots; those are `real_root` (or `domain=Reals`, where
the powers of negative numbers are not real).

```python
>>> from sympy_extras.core import Rational, sqrt, symbols
>>> from sympy_extras.assumptions.solve import solve
>>> x, y, a = symbols('x y a')
>>> solve(sqrt(2*x + 3) - sqrt(x + 1) - 1, x)
{-1, 3}
>>> solve(x**Rational(1, 3) + (x - 2)**Rational(1, 3), x)
EmptySet
>>> solve(sqrt(x) + sqrt(x + 7) + sqrt(x + 15) - 8, x)
{4*CRootOf(9*x**4 - 382*x**3 + 5313*x**2 - 24696*x + 7056, 0)}

```

The roots of the cubic and quartic factors of the eliminant are written as
`CRootOf`, not with the formulas of Cardano and Ferrari: the nested roots of
complex numbers which these give for the last equation took the zero tests
of the answer over two minutes, against three seconds. A root is not kept
when this is not decided (two branches vanish at once for no structural
reason, a base on the cut of its root which no exact argument places):
the equation is then left unsolved, as before.

A system with radicals of its unknowns gets an unknown for each base and is
solved by regular chains, the principal roots kept the same way:

```python
>>> solve([sqrt(x) + y - 1, sqrt(y) + x - 1], [x, y])
{(0, 1), (1, 0), (3/2 - sqrt(5)/2, 3/2 - sqrt(5)/2)}

```

### A root under a condition on the parameters

Over the complex numbers, a root which solves the equation for some values
of the parameters only is returned under its exact condition, as
Mathematica's `ConditionalExpression` (the equation was left unsolved
before): `sqrt(x) = a` has the solution `a**2` where `a = 0` or `-pi/2 <
arg(a) <= pi/2`, and none elsewhere.

```python
>>> solve(sqrt(x) - a, x)
ConditionSet(x, Eq(a, 0) | ((arg(a) <= pi/2) & (-pi/2 < arg(a))), {a**2})

```

Where the condition is not found in a closed form, it is the equation at
the root (`ConditionSet(x, Eq(residual, 0), {root})`), which is exact but
not simpler; SymPy's `solve` returns such roots without a condition.
`solvers.solvers.solve_equation` gives the same root as a `Piecewise` of
the root under its condition and `nan`.

### Radicals with parameters and nested radicals

An equation with radicals of several bases and parameters, or with nested
radicals (`sqrt(x + sqrt(x))`), is solved by the tower of its radicals
(`solvers.radical_equations`, gaps round, task SR): the radicals are
eliminated from the outermost inwards, by reducing the equation modulo
`t**q = b` and taking the first subresultant, which gives the value of
each radical at a root of the eliminant as a rational function of the
root and of the inner radicals. A root of the eliminant is a solution
exactly where each of these values is the principal root of its base:
the condition of the root is that each value `u` of a `q`-th root is 0
or has `-pi/q < arg(u) <= pi/q`, and over the reals that it is real and
nonnegative. The condition is exact for every value of the parameters
(nothing is decided at sample values); where a value of a radical is a
number plus a multiple of a root, its zero is written on the radicand
(`Eq(a, 0)` for `1 - sqrt(4*a + 1)`). Over the complex numbers the
answer is a `ConditionSet` of the root under its condition, as for one
radical ([above](#a-root-under-a-condition-on-the-parameters)):

```python
>>> from sympy_extras.sets import Reals
>>> solve(sqrt(x) + sqrt(x + a) - 1, x)
ConditionSet(x, (Eq(a + 1, 0) | ((arg(a + 1) <= pi/2) & (-pi/2 < arg(a + 1)))) & (Eq(1 - a, 0) | ((arg(1 - a) <= pi/2) & (-pi/2 < arg(1 - a)))), {(a - 1)**2/4})
>>> solve(sqrt(x) + sqrt(x + a) - 1, x, domain=Reals)
ConditionSet(x, (a + 1 >= 0) & (1 - a >= 0), {(a - 1)**2/4})
>>> solve(sqrt(x + sqrt(x)) - 2, x)
{9/2 - sqrt(17)/2}

```

(`9/2 + sqrt(17)/2`, the other root of the eliminant, needs `sqrt(x) =
-1/2 - sqrt(17)/2`, which is not the principal root.) The isolated values
of a parameter at which a factor of the eliminant drops its degree get
their own cases, with the roots of the equation at that value
([isolated values of the parameters](#isolated-values-of-the-parameters)):
`sqrt(x) = a*x + 1` has the roots `(1 - 2*a +- sqrt(1 - 4*a))/(2*a**2)`,
not defined at `a = 0`, where `x = 1` is the solution.

```python
>>> from sympy_extras.solvers.solvers import solve_equation
>>> solve_equation(sqrt(x) - a*x - 1, x)[0]
Piecewise((1, Eq(a, 0)), (nan, True))

```

An eliminant free of the unknown but not of the parameters
(`sqrt(x + a) = sqrt(x)`, whose eliminant is `a`) has no root: the
equation has solutions only where it vanishes, and there the native
`solveset` (batch 40, task B40S) solves the equation at that value of the
parameter (every `x` at which it is defined, over the reals `[0, oo)`).
The factors free of the unknown of an eliminant (`a**2` in `a**2*(4 - x)`
for `a*sqrt(x) = 2*a`) and the values excluded by the conditions `Ne(e,
0)` of the generic roots get the same cases: those answers had no
solution at `a = 0`. A case is made where the values of the parameters
are found (a factor linear in a parameter, or a polynomial in one
parameter); otherwise the case keeps the equation under `Eq(e, 0)`. The
front end `solve` asks `solveset` for generic answers (`generic=True`),
for which the equation stays unsolved as before: its cases over the
complex numbers, restricted to the reals afterwards, would keep the
points where the radicals are not real.

```python
>>> from sympy_extras.solvers.solveset import solveset
>>> from sympy_extras.sets import Complexes
>>> solveset(sqrt(x + a) - sqrt(x), x, Complexes), solveset(sqrt(x + a) - sqrt(x), x, Reals)
(ConditionSet(x, Eq(a, 0), Complexes), ConditionSet(x, Eq(a, 0), Interval(0, oo)))
>>> solveset(a*sqrt(x) - 2*a, x, Complexes)
Union(ConditionSet(x, Eq(a, 0), Complexes), {4})

```

The limits: with parameters only the factors of degree at most two of the
eliminant are solved (the formulas of Cardano and Ferrari under the
conditions of the radicals are not simplified into a usable answer), so
`x**(1/3) + (x + a)**(1/3) = 1` and `sqrt(x) + sqrt(x + 1) + sqrt(x + a) =
3` stay unsolved; at most four radicals (`MAX_RADICALS`); a root whose
condition is not decided, or at which the first subresultant of a step
vanishes (the value of the radical is not determined by the root), leaves
the equation unsolved. A root at a value of the parameters which the
condition of a generic root leaves undecided (a pole of the root) gets no
case of its own unless it is one of the isolated values above, or, in the
native `solveset`, a value excluded by a condition `Ne(e, 0)`. The cube
roots with a parameter (`x**(1/3) + (x + a)**(1/3) = 1`, whose roots are
Cardano's `(1/2 + (s - a/4)**(1/3) - (s + a/4)**(1/3))**3`, `s =
sqrt(4*a**2 + 1)/8`, over the reals for `-1 <= a <= 1`) stay unsolved: the
conditions of the principal cube roots on the formulas of Cardano are not
decided exactly.

### Families of solutions inside other families

A family of solutions of a system which lies inside another one is
dropped: `[(x - 1)*y, (x - 1)*z]` has the families `(1, y, z)` and `(x, 0,
0)`, and `(1, 0, z)`, which the substitution method finds too, is not
listed. Families which overlap without one containing the other (`(1, y,
z)` and `(x, 0, 0)` meet at `(1, 0, 0)`) are both kept: a point may be in
two families, as in SymPy's `nonlinsolve`. A real solution set which the
cylindrical decomposition describes by an equation for every unknown is a
set of points.

```python
>>> z = symbols('z')
>>> solve([(x - 1)*y, (x - 1)*z], [x, y, z])
{(1, y, z), (x, 0, 0)}

```

### Zeros at the poles of a denominator

`1/tan(c)` is `0` at `c = pi/2`, where `tan` has a pole (`1/zoo` is `0`, as
`cot(pi/2)` is): these points are solutions of `1/tan(c) = 0`, and a root
of a factor at a pole of another factor is not one (`x*cot(x)` is `nan` at
`0`). The reciprocals of the functions with poles are written as the
functions which vanish there before the numerator is taken
(`solvers.solvers.poles_as_zeros`). The alternative, a point where a
subexpression is undefined is no solution, would contradict the value
which the expression has there.

```python
>>> from sympy_extras.functions import cot, sin, tan
>>> from sympy_extras.solvers.solvers import solve_equation, solve_system
>>> solve_equation(1/tan(x), x), solve_equation(x*cot(x), x)
([pi/2], [pi/2])

```

### The substitution method of `solve_system` and its options

`solve_system` (SymPy's `solve` of a system, with dictionaries) answers
an equation which is no polynomial in any unknown only when it has one
unknown and finitely many solutions, all of them: its answers are
complete for generic parameters, and the front end `solve` uses them as
such. `principal=True` solves such an equation for one of its unknowns
with the principal values of the inverse functions, as SymPy does (a
subset of the solutions). Likewise `solve_equation(..., cases=False)`
drops a root which positive values of the parameters refute, as SymPy's
`solve` does (`a**2` for `sqrt(x) + a = 0`, a root where `-pi/2 < arg(-a)
<= pi/2`), and `every_branch=True` keeps it, without its condition.

```python
>>> solve_system([sin(x), y - x], [x, y]) is None
True
>>> solve_system([sin(x), y - x], [x, y], principal=True)
[{x: 0, y: 0}, {x: pi, y: pi}]
>>> solve_equation(sqrt(x) + a, x, cases=False), solve_equation(sqrt(x) + a, x, cases=False, every_branch=True)
([], [a**2])

```

## Systems and single equations (SymPy #32176, group B)

### Zeros of a quotient at the zeros of its denominator

A zero of the numerator of a quotient which is also a zero of its
denominator is no solution: `(1 - cos(x)**2)/sin(x)` is `0/0`, undefined,
at every zero of `sin(x)`, so it has no zero, though it is `sin(x)` where
it is defined (SymPy's `solveset` gave `2*k*pi`). The transcendental solver
takes the poles of the equation out of the families it finds (by residue
classes of their indices, `solvers.transcendental._family_without`). This
is the rule of "Undefined points"; the alternative, the zeros of the
continuous extension, is the answer for the simplified expression. The
zeros at the poles of a function stay, as in "Zeros at the poles of a
denominator": `1/tan(x)` and `cos(x)/tan(x)` are `0` at `pi/2`, while
`sin(x)/tan(x)` is `0/0` at `0`.

```python
>>> from sympy_extras.core import Eq, I, pi, symbols, true, false
>>> from sympy_extras.functions import cos, cosh, cot, exp, sin, tan
>>> from sympy_extras.sets import Complexes, Reals
>>> from sympy_extras.solvers.solveset import solveset
>>> x, y = symbols('x y')
>>> solveset(Eq((1 - cos(x)**2)/sin(x), 0), x, Reals)
EmptySet
>>> solveset(Eq(sin(2*x)**2/sin(x), 0), x, Reals)
ImageSet(Lambda(_k, _k*pi + pi/2), Integers)
>>> solveset(Eq(sin(x)/tan(x), 0), x, Reals)
ImageSet(Lambda(_k, _k*pi + pi/2), Integers)

```

### Periodic functions of arguments which are not real

Over the reals, an equation in a periodic or hyperbolic function of an
argument which is not real (`cos(x + I)`) is solved over the complex
numbers and its real solutions kept, or split into its real and imaginary
parts, two real equations solved together; the functions were inverted as
if the argument were real and the answer was empty. Over the complex
numbers `g(u) = g(c)` for a number `c` is solved by `c` and its mirror
images (`pi - c` for `sin`, `-c` for `cos`, with the period of `g`), not by
the principal value of the inverse function. Inequalities between such
values are not solved.

```python
>>> solveset(Eq(cos(x + I), cos(I)), x, Reals)
ImageSet(Lambda(_k, 2*_k*pi), Integers)
>>> solveset(Eq(cosh(x + I), cosh(1 + I)), x, Reals)
{1}
>>> solveset(Eq(tan(x + I), tan(1 + I)), x, Complexes)
ImageSet(Lambda(_n, _n*pi + 1), Integers)

```

### Points of a system at an infinity or where an equation is undefined

A point of a system with an infinite coordinate (`zoo`, `oo`) is no
solution, nor is a point where an equation is undefined (`nan`): `cot(pi*x)`
has poles at `x = 1` and `x = -1`, so `[x**2 - 1, y - cot(pi*x)]` has no
solution (SymPy's `nonlinsolve` gave `(1, zoo)` and `(-1, zoo)`). The
alternative, the values which the substitution gives, are no numbers.

```python
>>> from sympy_extras.assumptions.solve import solve
>>> solve([x**2 - 1, y - cot(pi*x)], [x, y])
EmptySet

```

### A system of constants

A system whose equations are all identities (`True`, `0`, `Eq(x, x)`) is
solved by every point of the domain, the product of the domain once for
each unknown; one which is `False` (`1`, `Eq(1, 2)`) has no solution.
SymPy's `nonlinsolve` raised an error for both. The alternative, an error,
gives no answer where there is a simple one.

```python
>>> solve([true], [x, y]), solve([false], [x, y])
(ProductSet(Complexes, Complexes), EmptySet)

```

### Equations in the integer parameters of a family

The substitution method puts a family `x = k*pi` of one equation into the
others: what is left of an equation in the integer parameter alone
(`cos(k*pi/2) = 1`) is solved over the integers, by its zeros (the integer
members of a family `4*m`) or, for a polynomial, by `solve(...,
domain=Integers)`; the coefficients of each power of `pi` vanish separately
(`pi` is transcendental). Such an equation was taken for a nonzero
constant before, and the answer was empty. A slope with an integer
parameter (`y*(2*n*pi - 2*pi) = 0` at `x = 2*n*pi`) gives the case where it
vanishes (`n = 1`, every `y`). Where these equations are not decided the
system is left unsolved; with one parameter the family is kept with the
equations in its base set (`ConditionSet`). The alternative, a family
without the equations, would contain points which are no solutions.

```python
>>> solve([sin(x), cos(x/2) - 1, y - x], [x, y])
ImageSet(Lambda(_n, (4*_n*pi, 4*_n*pi)), Integers)
>>> solve([exp(x) - 1, exp(y) - 1, x*y + 4*pi**2], [x, y])
{(-2*I*pi, -2*I*pi), (2*I*pi, 2*I*pi)}
>>> solve([exp(x) - 1, x*y - 2*pi*I], [x, y])
ImageSet(Lambda(_n, (2*_n*I*pi, 1/_n)), Complement(Integers, {0}))

```

### Inequalities in several unknowns without a domain (noon round, task AX2)

An inequality is a statement between real numbers, and, as for one
unknown (`solve(x**2 < 1, x)` is `Interval.open(-1, 1)`), the unknowns
met in the inequalities of a system without equations are real: the
system is solved with `domain=Reals`, the set described cylindrically.
This is Mathematica's rule for `Solve` ("quantities appearing
algebraically in inequalities are real"). It applies when every unknown
is met in an inequality outside `re`, `im`, `Abs`, `arg` and `conjugate`
and every parameter is real; otherwise the system is refused
(`NotImplementedError`) as before. The alternative, the complex points at
which the two sides of each inequality are real numbers in that order
(`x = 1 + I`, `y = 1 - I` for `x + y > 1`), is not what an inequality is
written for; it was refused.

```python
>>> solve([x > y, y > 0], [x, y])
ConditionSet((x, y), (x > 0) & (y > 0) & (y < x), ProductSet(Reals, Reals))

```

### A system which no method solves (noon round, task AX2)

A system of equations which none of the methods solves (regular chains,
`nonlinsolve`, the unknowns of the radicals, the split by factors and
substitution) is its own solution set, a `ConditionSet` of its equations
over the product of the domain, as an equation in one unknown is; it
raised `NotImplementedError` ("the system cannot be solved"), as SymPy's
`nonlinsolve` does. The alternative, the error, gives nothing to
substitute into or to intersect with.

```python
>>> solve([x**y - 2, y**x - 3], [x, y])
ConditionSet((x, y), Eq(x**y - 2, 0) & Eq(y**x - 3, 0), ProductSet(Complexes, Complexes))

```


## Linear systems and coefficients (SymPy #32176, group A)

### Coefficients which are zero without being written 0

A coefficient in which the unknowns do not occur may be zero without being
written `0`: `(1 + I)**2 - 2*I`, `sin(1)**2 + cos(1)**2 - 1`, `sin(2) -
2*sin(1)*cos(1)`, `(a + 1)**2 - a**2 - 2*a - 1`. Before a solver divides by
such a coefficient, or drops it as a factor, it asks
`sympy_extras._numeric.vanishes`, which is the core's `equals(0)` under the
time limit: a coefficient proved zero is no coefficient (the term goes, the
degree drops), one shown not to be identically zero (a value at a point of
its symbols well above the noise) is divided by, and when neither is shown
the equation is left unsolved rather than answered with a division by zero
(`zoo`, or the root `-1/0`) or a lost family. An equation which is zero
identically has every number for solution in `solve`; `solve_equation`
answers `[]` for it, as for `0 = 0` (SymPy's convention for an identity).

```python
>>> from sympy_extras.core import I, symbols
>>> from sympy_extras.functions import cos, sin
>>> from sympy_extras.assumptions.solve import solve
>>> from sympy_extras.solvers.solvers import solve_equation, solve_system
>>> x, y, a = symbols('x y a')
>>> solve(((1 + I)**2 - 2*I)*x - 1, x), solve(((a + 1)**2 - a**2 - 2*a - 1)*x, x)
(EmptySet, Complexes)
>>> solve([sin(1)*x + sin(2)*y - 1, x + 2*cos(1)*y - 1], [x, y])
EmptySet
>>> solve_system([x + y - 1, x + (sin(a)**2 + cos(a)**2)*y - 1], [x, y])
[{x: 1 - y}]
>>> solve_equation(((a + 1)**2 - a**2 - 2*a - 1)*x, x)
[]

```

The alternative, taking every coefficient which is not written `0` for a
nonzero one (SymPy's `solve_linear`, `linsolve`), divides by zero on these
inputs (sympy/sympy#32176 SL3, SL5, SL6); a coefficient with parameters
which is shown not to be identically zero is still divided by, as in any
generic answer (`a*x = 1` has the solution `1/a`; `cases=True` gives the
case `a = 0`).

### Symbols which do not commute, in the solvers

The solvers work over the complex numbers, where the factors of a product
commute: an equation with symbols which do not commute (`A*X*B = 1` with
`Symbol('X', commutative=False)`) is not solved. `solve` raises
`NotImplementedError`, and `solve_equation`, `solve_system` and
`solve_linear_unique` return `None`. They used to take the factors for
commuting ones: `solve` answered `EmptySet` for `A*X*B = 1`, which
`X = A**(-1)*B**(-1)` solves, and `solve_linear_unique` gave `B*A**(-1)`
for `A*X = B` (sympy/sympy#32176 SL8; SymPy's `linear_coeffs` reorders
the factors likewise).

```python
>>> A, B, X = symbols('A B X', commutative=False)
>>> solve_equation(A*X - B, X) is None
True

```

## Kernels of a scale squared

(Integration round 32, task MG1.) An odd function divided by its scale is a
function of the square of the scale: `erf(sqrt(w)*sqrt(t))/sqrt(w)` is
`2*sqrt(t)*hyper((1/2,), (3/2,), -w*t)/sqrt(pi)` for every `w`. Its Laplace
transform `1/(p*sqrt(p + w))` is taken for both signs of `w` (for `w < 0`
the integrand is `erfi(sqrt(-w*t))/sqrt(-w)`, which grows like
`exp(-w*t)`), under `re(p) > 0` and `re(p + w) > 0`, the exact region of
convergence (DLMF 13.10.3). Likewise the Mellin transform of an even kernel
of a real scale `b` of unknown sign (`cos(b*t)`) is written with
`(b**2)**(-z/2)` rather than `Abs(b)**(-z)`, so that the value is
`s/(b**2 + s**2)`, one formula on both sides of `|b| = s`.

```python
>>> from sympy_extras.core import Symbol, oo, sqrt
>>> from sympy_extras.functions import erf, exp
>>> from sympy_extras.integrals.tables import table_integral
>>> t, p, w = Symbol('t'), Symbol('p', positive=True), Symbol('w')
>>> table_integral(exp(-p*t)*erf(sqrt(w)*sqrt(t))/sqrt(w), t, 0, oo, [p + w > 0])
ConditionalValue(1/(p*sqrt(p + w)))

```

### The flags of the unknowns, in `solve_system` and with floats

As SymPy's `solve`, `solve_system` drops a solution which contradicts the
assumptions of an unknown: `p**2 = 16` has no solution for a prime `p`.
With floats, the flags are checked at the exact roots of the equation
whose floats are the rational numbers they store, then the roots are
written with floats: `4.0` is not known not to be prime, so SymPy keeps it
as a root of `p**2 = 16.0` (sympy/sympy#32176 SP8) while it drops `4` for
`p**2 = 16`.

```python
>>> from sympy_extras.core import Float, Symbol
>>> p = Symbol('p', prime=True)
>>> solve_equation(p**2 - Float(16.0), p), solve_system([p**2 - 16, y - p], [p, y])
([], [])

```

## Values of `meijerint` on the sheets of the parameters

(SymPy #32178, group A.) The integral of `meijerint_definite` is a
G-function of a polar argument, `meijerg(..., a*polar_lift(c))`, right on
every sheet; its expansion by `hyperexpand` is written with principal
functions (`expint(1, a*c)`, `sqrt(b)`, `besseli(1/4, b**2/8)`), which agree
with it for positive parameters only. Where the parameters are not known to
be positive the expansion is compared numerically with the G-functions at
samples of complex values (`sympy_extras.integrals.meijer_sheets`): when
they agree everywhere it is returned under the condition of the integral;
otherwise the condition is restricted, in this order, to the sector where
the arguments of the cuts of the expansion keep an angle in `(-pi, pi)` (its
continuation from the positive parameters, `Abs(arg(a) + arg(c)) < pi`
here), to the principal sheets of the G-functions whose series have
logarithms (whose values off that sheet are not trusted), or to the positive
parameters, the first in which the expansion is right at the samples; when
none is, the Meijer route gives no value. A real parameter has no sector:
its value for negative values comes from the cases of the parameters
(above). The inversion theorems ([L] 5.10) are for a positive coefficient
in the argument of the G-function; another one is accepted when the
Mellin–Barnes integral converges on the Bromwich line,
`|arg(b)| + e*pi/2 <= delta*pi`, and a positive one is required for the
G-functions with `p >= q` (pieces of a logarithm). Alternative: the value
under the condition of the G-function integral alone, wrong off the
principal sheets (`expint(1, a*c)` at `a = 1 + 2*I`, `c = -2 + I`).

```python
>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.functions import erfc, exp
>>> from sympy_extras.integrals.meijerint import meijerint_definite, meijerint_inversion
>>> x, s, t, a, c = Symbol('x'), Symbol('s'), Symbol('t'), Symbol('a'), Symbol('c')
>>> meijerint_definite(exp(-a*x)/(x + c), x, 0, oo)[1]
(Abs(arg(1/c)) < pi) & (Abs(arg(a) + arg(c)) < pi) & ((re(a) > 0) | (Ne(a, 0) & Eq(re(a), 0)))
>>> meijerint_inversion(exp(a**2*s**2)*erfc(a*s), s, t)
(exp(-t**2/(4*a**2))*Heaviside(t)/(sqrt(pi)*a), Abs(arg(a)) <= pi/4)

```

## Powers, radicals and `collect` (SymPy #32180, group B)

### Complex exponents in `powdenest(force=True)`

`force=True` makes the symbols behave as positive numbers. A power of a
power `(b**e1)**e2` of a positive `b` is `b**(e1*e2)` when `e1` is real;
for a complex `e1` it is not: `sqrt(x**I)` is `exp(I*log(x)/2)` up to the
sign `(-1)**k`, with `k` the number of times `log(x)/(2*pi)` passes a
half-integer, and at `x = 30` it is `-30**(I/2)`. So with `force` the
inner exponent must be real once the symbols are taken positive: `x**y`
under a square root is denested, `x**I` and `exp(I*x)` are not. SymPy
denested every power of a power of a base not known negative
(sympy/sympy#32180 SW3). The other behaviour, a formal rewriting, is
`x**(I/2)` typed directly.

```python
>>> from sympy_extras.core import I, Symbol
>>> from sympy_extras.functions import exp, sqrt
>>> from sympy_extras.simplify.powsimp import powdenest
>>> x, y = Symbol('x'), Symbol('y')
>>> powdenest(sqrt(x**I), force=True), powdenest(sqrt(exp(I*x)), force=True), powdenest(sqrt(x**y), force=True)
(sqrt(x**I), sqrt(exp(I*x)), x**(y/2))

```

### Order terms in `collect`

`collect` returns an expression equal to its input, and `collect_dict`
a dictionary whose products `key*value` add up to it. An `Order` term is
added to every coefficient, as in SymPy, only when it is free of the
symbols of the patterns (then `x*O(y**2)` is `O(y**2)` and nothing
changes); otherwise it stays a term of its own, under the key `1` of
`collect_dict`, also with `distribute_order_term=False`. SymPy replaced a
pattern such as `x**2` by a symbol inside the `Order` too (`O(x**4)`
became `O(1)`, which absorbed every term: the result was `0`), and moved
`O(x**3)` into the coefficient of `x**2`, which claims `O(x**5)`; an input
of `Order` terms only was `0` (sympy/sympy#32180 SR1, SR5, SR6). The other
behaviour, the `Order` in a chosen coefficient, is written by hand.

```python
>>> from sympy_extras.core import O
>>> from sympy_extras.functions import cos
>>> from sympy_extras.simplify.radsimp import collect, collect_dict
>>> a, b = Symbol('a'), Symbol('b')
>>> collect(cos(x).series(x, 0, 4), x**2), collect(a*x**2 + b*x**2 + O(x**3), x**2)
(1 - x**2/2 + O(x**4), x**2*(a + b) + O(x**3))
>>> collect_dict(a*x**2 + b*x**2 + O(x**3), x**2), collect(x + x*y + O(y**2), x), collect(O(y**2), x)
({x**2: a + b, 1: O(x**3)}, x*(1 + y + O(y**2)), O(y**2))

```

### Square roots of products and of symbols in `sqrtdenest`

The denesting formulas take a radicand `a + b*sqrt(r)`. A term
`b*sqrt(u)*sqrt(v)` of the radicand is that form with `r = u*v` only when
`sqrt(u)*sqrt(v)` is `sqrt(u*v)`; for two negative radicands it is
`-sqrt(u*v)`, and the sign of `b` is changed. When a sign is not known
(`sqrt(p)*sqrt(4 - p**2)` with `p > 0`) the root is left as it is. Likewise
the numerical formula `(sqrt(a + d) + sign(b)*sqrt(a - d))/sqrt(2)` is
applied to a symbolic radicand only when the sign of `a + d` is known (and
that of `b` when `a + d` is negative): `sqrt(x - sqrt(x**2 - 4))` is
denested for a positive `x`, not for a real one, whose value at `x = -3`
has the opposite sign. SymPy took `sqrt(-1 - sqrt(2))*sqrt(1 - sqrt(2))`,
which is `-1`, for `sqrt(1)`, and `sign(x + 2)` for 1
(sympy/sympy#32180 SR2, SR3). The other behaviour, a denesting valid for
some values of the symbols, is obtained by declaring their signs.

```python
>>> from sympy_extras.simplify.sqrtdenest import sqrtdenest
>>> sqrtdenest(sqrt(4 + 2*sqrt(3)*sqrt(1 - sqrt(2))*sqrt(-1 - sqrt(2))))
-1 + sqrt(3)
>>> r, p = Symbol('r', real=True), Symbol('p', positive=True)
>>> sqrtdenest(sqrt(r - sqrt(r**2 - 4))), sqrtdenest(sqrt(p - sqrt(p**2 - 4)))
(sqrt(r - sqrt(r**2 - 4)), -sqrt(2)*sqrt(p - 2)/2 + sqrt(2)*sqrt(p + 2)/2)
>>> sqrtdenest(sqrt(p + I*sqrt(4 - p**2)))
sqrt(p + I*sqrt(4 - p**2))

```

## Simplification (SymPy #32180, group C)

### `nsimplify` of floats of more than 15 digits

The least precise float of the input sets the tolerance, as the docstring
of SymPy's `nsimplify` says: a float of 30 digits is read to 30 digits,
also in the base-10 conversion of `rational=True`. SymPy caps the default
tolerance at `1e-15`, so that its `nsimplify` of `1.00000000000000000001`
of 30 digits is `1`, and of `0.33333333333333333333` is `1/3`
(sympy/sympy#32180 SI7). A float which is `1/3` or `sqrt(2)` to all its
digits is still recognised. To get SymPy's answer, pass `tolerance=1e-15`.

```python
>>> from sympy_extras.core import Float
>>> from sympy_extras.simplify.simplify import nsimplify
>>> nsimplify(Float('1.00000000000000000001', 30)), nsimplify(Float('0.333333333333333333333333333333', 30))
(100000000000000000001/100000000000000000000, 1/3)
>>> nsimplify(Float('1.00000000000000000001', 30), tolerance=1e-15)
1

```

A number with an infinite part (`oo*I`, `1 + oo*I`, `oo + I`) keeps it,
with its floats made rational, as `oo` and `-oo` are kept (SymPy returns
`zoo`, which has no direction: SI8).

### Relations with an infinite coefficient

`simplify` moves no term of a relation across it when a side contains
`oo`, `-oo`, `zoo` or `nan`: the coefficient `oo` of `oo*x` belongs to the
term, and `oo*x - oo` is `nan` or `-oo`, never 0, where `Eq(oo*x, oo)`
holds for every `x > 0` (SymPy gives `False`: SI4). An equation between a
side which is never finite (an infinity, a product with an infinite
number, a sum with such a term) and a finite one is decided: `Eq(oo*x, 1)`
is `False` (`oo*x` is `oo`, `-oo` or `nan`), and `And` does not solve it
for `x` (SymPy's `Eq(x, 0)`: SI5).

```python
>>> from sympy_extras.core import Eq, Symbol, oo
>>> x = Symbol('x', real=True)
>>> Eq(oo*x, oo).simplify(), Eq(oo*x, 1).simplify()
(Eq(oo*x, oo), False)

```

### A substitution which leaves the reals, in the simplification of `And`

The equations of an `And` solved for a symbol are substituted into its
other relations; a relation which becomes one between numbers that are
not real (`1/x > 1` at `x = 0`, `sqrt(x) < y` at `x = -1`) or which gets
an undefined side (`sin(1/x) > 0` at `x = 0` is not `0 < nan`) is kept as
it was, rather than read as false: SymPy raises `TypeError` (SI12).

```python
>>> from sympy_extras.core import And, Eq, Gt, Symbol
>>> x = Symbol('x', real=True)
>>> And(Eq(x, 0), Gt(1/x, 1)).simplify()
Eq(x, 0) & (1/x > 1)

```

### The conditions of a `Piecewise` which hold at isolated points

The conditions of a `Piecewise` in one variable are rewritten as disjoint
intervals of it only when no relation holds at isolated points: the
intervals of `Abs(x) <= 0` or `(x - 3)*(x - 1)**2 >= 0` would lose `x = 0`
and `x = 1` (SymPy's `simplify` gives `3` for `Piecewise((1, Abs(x) <= 0),
(3, True))`: SI2), and the conditions are then simplified one by one, as
when a bound of a later condition is another symbol, where SymPy raises
`TypeError` (SI11).

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import Abs, piecewise
>>> from sympy_extras.simplify.simplify import simplify
>>> x, y = Symbol('x', real=True), Symbol('y', real=True)
>>> simplify(piecewise((1, Abs(x) <= 0), (3, True)))
Piecewise((1, Abs(x) <= 0), (3, True))
>>> simplify(piecewise((1, x > 2), (2, x >= y), (0, True)))
Piecewise((1, x > 2), (2, x >= y), (0, True))

```

### `simplify(..., doit=False)` and derivatives

With `doit=False` the derivatives and the substitutions (`Subs`) stay:
they are simplified as symbols, and their own arguments apart. In the
core a rebuilt `Derivative` is differentiated (its evaluation is its
`doit`), so that the other steps of `simplify` evaluated it, also in a
commutative product (SymPy evaluates it in a product which does not
commute, SI17). A derivative which contains the index of a sum or the
variable of an integral around it is not hidden from it, and may still be
evaluated. To evaluate them, keep the default `doit=True`: with it the
derivatives in the pieces of a `Piecewise` are evaluated too, as they were
here before (SymPy simplifies the pieces with `doit=False` and keeps them).

```python
>>> from sympy_extras.core import Derivative, Symbol
>>> from sympy_extras.simplify.simplify import simplify
>>> x, A = Symbol('x'), Symbol('A', commutative=False)
>>> simplify(A*Derivative(x**2, x) + A, doit=False), simplify(A*Derivative(x**2, x) + A)
(Derivative(x**2, x)*A + A, 2*x*A + A)

```

## Ranges and the sets of integers (SymPy #32183, group B)

There is no native `Range` or `ComplexRegion`: SymPy's are converted by
`from_sympy` to a `SymPySetNode`, whose membership, emptiness, finiteness
and bounds are SymPy's, and on which the native `is_subset`,
`intersection`, `union` and `complement` work. Where SymPy raises for a
fuzzy property of such a set (`Range(x, y).is_finite_set` raises
`ValueError('Invalid method for symbolic Range')`, sympy/sympy#32183
TF6), the wrapper's `is_finite_set` and `is_empty` are `None`, undecided,
so that the subset tests and the unions with it are undecided too rather
than raising. The alternative, passing SymPy's error on, made a fuzzy
predicate raise where its sibling (`is_empty`) answered `None`.

```python
>>> import sympy
>>> from sympy_extras.interop import from_sympy
>>> from sympy_extras.sets import Integers, finite_set, union
>>> r = from_sympy(sympy.Range(sympy.Symbol('x'), sympy.Symbol('y')))
>>> r.is_finite_set, r.is_subset(Integers), union(r, finite_set(1)).is_finite_set
(None, None, None)

```

The relation of the integers is SymPy's: `Eq(floor(x), x)` with the
bounds `-oo < x < oo` (`x >= 1` and `x >= 0` for `Naturals` and
`Naturals0`), which keep out the complex numbers whose parts are integers
(`floor(1 + I)` is `1 + I`) and the infinities. As for the intervals, the
relation is meant for a symbol: at a value which is not real, the
comparisons raise.

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.sets import Naturals0
>>> x = Symbol('x')
>>> Integers.as_relational(x), Naturals0.as_relational(x)
((-oo < x) & (x < oo) & Eq(floor(x), x), (x >= 0) & (x < oo) & Eq(floor(x), x))

```

## Images of the integers, lattices and condition sets (noon round, task ST)

An image `p*k + q` of the integers (a *family*; `p`, `q` free of `k`) is
a set the native sets reason about. The memberships which are not decided
are conditions rather than an unevaluated `Contains` of the image: the
index `(x - q)/p` in the base set, and where the step `p` may vanish (a
parameter `a`), the case `p = 0`, where the image is the point `{q}`.
SymPy leaves `Contains(x, ImageSet(...))` as it is. The parameters are
taken finite: a step whose numerator is a nonzero number (`pi/a`) is
nonzero. A number is decided in the integers by its value too (to 30
digits, the nearest integer proved), so that `log(3)/log(2)` is not an
integer and `log(8)/log(2)` is; a float stays undecided, as in SymPy.

```python
>>> from sympy_extras.core import I, Rational, Symbol, oo, pi
>>> from sympy_extras.sets import (Complexes, Integers, Naturals0, Reals, complement, condition_set, contains,
...                                image_set, intersection, interval, union)
>>> from sympy_extras.functions import log
>>> k, m, n, a, b, x = [Symbol(s) for s in 'k m n a b x'.split()]
>>> contains(x, image_set(k, 2*pi*k, Integers)), contains(log(3), image_set(k, log(2)*k, Integers))
(Contains(x/(2*pi), Integers), False)
>>> contains(3, image_set(k, a*k + b, Integers))
(Eq(3, b) & Eq(a, 0)) | (Ne(a, 0) & Contains((3 - b)/a, Integers))

```

A polynomial image of the integers, the natural numbers or the rationals
with rational coefficients decides the membership of a number by the
rational roots of `f - x`. A linear image of the integers in several
variables is written with fewer variables where its coefficients are
rational multiples of each other (`2*m + 3*n` is the integers; SymPy
leaves it), and a lattice `a*m + b*n + c` with numbers `a`, `b` linearly
independent over the reals decides a membership by the coordinates of
`x - c`.

```python
>>> contains(4, image_set(k, k**2, Integers)), image_set((m, n), 2*m + 3*n, Integers, Integers)
(True, Integers)
>>> contains(1 + 2*I, image_set((m, n), m + n*I, Integers, Integers))
True

```

Two families meet in a family, a point or nothing: the linear Diophantine
equation of their values is solved (SymPy calls `diophantine`, and raises
`KeyError` for `a*k & 2*a*m`). Where their offsets differ by a parameter,
the answer is a condition set whose condition is on the parameters only;
where their (proportional) steps may vanish, the case `a = 0` is a set of
its own when the generic answer does not hold there (`2*a*k & (2*a*m + a)`
is empty for `a != 0` and `{0}` at `a = 0`). A family meets the reals in
itself, one point or nothing, a bounded interval in the list of its points
(at most 1000, as the integer solutions of inequalities) and a half line
in the image of `Naturals0` from its first point; SymPy's `Range` has no
counterpart here, and SymPy's answer for the half line, `{0}` for
`ImageSet(Lambda(k, 2*k), Integers) & Interval(0, oo)`, is wrong. The
integers themselves in an interval stay `Intersection(Integers,
Interval(...))`, the counterpart of `Range` of
`sympy_extras.solvers.inequalities_integers`.

```python
>>> intersection(image_set(k, 2*k, Integers), image_set(k, 3*k, Integers))
ImageSet(Lambda(k, 6*k), Integers)
>>> intersection(image_set(k, a*k, Integers), image_set(k, a*k + 1, Integers))
ConditionSet(_x, Ne(a, 0) & Contains(1/a, Integers), ImageSet(Lambda(k, a*k), Integers))
>>> intersection(image_set(k, 2*k, Integers), interval(0, oo)), intersection(image_set(k, log(2) + 2*pi*I*k, Integers), Reals)
(ImageSet(Lambda(k, 2*k), Naturals0), {log(2)})

```

Unlike SymPy, `union` joins the families of one step whose offsets make up
all the residues of a smaller step (`2*pi*k` and `2*pi*k + pi` are
`pi*k`, as `solveset` writes its solutions), and leaves out a family which
is part of another; `complement` of a family in a coarser one is the
other residues (up to 12 families; where the step may vanish, under the
condition that it does not, since both families are then the same point),
and the points of a finite set which are not in an image, a named set or
a condition set are not subtracted (SymPy keeps
`Complement(ImageSet(...), {1})`).

```python
>>> union(image_set(k, 2*pi*k, Integers), image_set(k, 2*pi*k + pi, Integers))
ImageSet(Lambda(k, pi*k), Integers)
>>> complement(Integers, image_set(k, 3*k, Integers))
Union(ImageSet(Lambda(k, 3*k + 1), Integers), ImageSet(Lambda(k, 3*k + 2), Integers))

```

The named sets are ordered as in SymPy, `Naturals < Naturals0 < Integers
< Rationals < Reals < Complexes`, for `is_subset`, `intersection` and
`union`. A condition set meets a set in the condition set of the
intersection of its base set (SymPy's rule); two condition sets meet in
the condition set of both conditions, two with the same base set and
conditions on the parameters only (cases) unite in that of either, and
two memberships of one expression in that of the union (`Mod(x, 2*pi)`
in `(0, pi/4]` or in `(pi/4, pi/2)` is in `(0, pi/2)`; other conditions on
the unknown stay a union, which the solvers read as pieces), and a
condition set less a set is the
condition set of the complement of its base set (SymPy keeps all three
unevaluated). The unknown is renamed where it occurs in the other set.

```python
>>> intersection(condition_set(x, x > a, Reals), condition_set(x, x < b, interval(0, 1)))
ConditionSet(x, (x > a) & (x < b), Interval(0, 1))
>>> union(condition_set(x, a > 0, Complexes), condition_set(x, a <= 0, Complexes))
Complexes

```

## Matrices over typed domains (SymPy #32185, group B)

### `DomainMatrix` operations on two domains

`DomainMatrix` does not unify domains: `+`, `-`, `*`, `hstack` and
`solve_den` of two matrices over different domains raise `ValueError`, and
`convert_to` converts a matrix to another domain explicitly. SymPy unifies the
two domains (`ZZ` and `QQ` give `QQ`). Here a domain only accepts its own
elements, which are plain Python values shared by several domains (`int` for
`ZZ` and every `GF(p)`, the same sparse polynomials for `ZZ[x]` and `ZZ[y]`),
so that an element read in another domain can mean another thing: the sum of
`[[x]]` over `ZZ[x]` and `[[y]]` over `ZZ[y]` was `[[2*x]]`, and a right-hand
side over `GF(7)` was solved over `ZZ` (sympy/sympy#32185 DM13, DM10). The
product by a scalar is `scale(c)`, `c` an element of the domain; `A * c` is the
`TypeError` of the operator protocol, as `A / c` (DM7).

```python
>>> from sympy_extras.matrices import DomainMatrix
>>> from sympy_extras.polys.domains import GF, ZZ
>>> A = DomainMatrix([[1, 2], [3, 4]], ZZ)
>>> b = DomainMatrix([[1], [2]], GF(7))
>>> A.solve_den(b)
Traceback (most recent call last):
...
ValueError: matrices over ZZ and GF(7): convert one of them with convert_to
>>> A.convert_to(GF(7)).solve_den(b)
(DomainMatrix([[0], [4]], GF(7)), 1)

```

The alternative, unifying as SymPy does, needs a common domain for every pair
of domains, with the generators of two polynomial rings in a chosen order
(SymPy's order depended on the iteration order of a set, DM13); it is left to
the caller, who knows which domain is meant.
## Functions of matrices of floats (SymPy #32190, group A)

### Closed forms of functions of a matrix of floats carry guard digits

The floats of a matrix are the rational numbers they store: `matrix_exp`,
`matrix_power` and `matrix_function` compute `f(M)` exactly and write its
numbers back as floats of the precision of the entries. A closed form in a
parameter (`M**n`, `exp(t*M)`, `f` with a symbol besides its variable) is a
sum over the eigenvalues, and where two eigenvalues are close its terms are
large (the component matrices divide by their differences) and cancel once
the parameter is given a value. Its floats therefore carry guard digits:
`float_guard_digits(M)` more, `ceil(log10(kappa))` for `kappa` the sum of the
norms of the component matrices (none when `kappa` is at most 10, so that the
closed forms of well conditioned matrices keep the precision of the
entries). With 15 digits, `M**n` of the matrix below gave `79.5` for the entry
`80` of `M**5` at `n = 5` (sympy/sympy#32190 MX1); SymPy's `(M**n).subs(n, 5)`
has `79.0`. The alternatives were to keep the floats at the precision of the
entries (a closed form wrong in the third digit), to leave the closed form
with the exact rational numbers (no float would be left in a result for
floats), or to refuse closed forms of matrices of floats. A matrix with
symbols as well as floats gets no guard digits: its cancellation depends on
the values of the symbols, as everywhere for generic answers.

```python
>>> from sympy_extras.core import Float, Symbol
>>> from sympy_extras.matrices import ExprMatrix
>>> from sympy_extras.matrices.functions import float_guard_digits, matrix_power
>>> n = Symbol('n')
>>> M = ExprMatrix.from_rows([[Float(2.0), Float(1.0)], [0, Float(2.0000001)]])
>>> float_guard_digits(M)
8
>>> matrix_power(M, n)[0, 1]
-10000000.016365788750999*2.0**n + 10000000.016365788750999*2.0000000999999998363421**n
>>> matrix_power(M, n).subs(n, 5)[0, 1], matrix_power(M, 5)[0, 1]
(80.000008000000386587658, 80.0000080000004)

```

## `Piecewise` in calculus and solving (SymPy #32181, group B)

### The series of a `Piecewise`

The series of an expression with a `Piecewise` at a point is that of the
branch which holds next to the point on the side of the expansion: each
condition is decided from the leading term of its part in `x` (`x < y`
holds next to `0+` for `y > 0`, and fails at `y = 0`). When the branch
depends on the parameters, the series is the `Piecewise` of the series of
the branches under conditions free of `x`; a condition which is not
decided stays as it is, the `Piecewise` brought to the top first. SymPy
returns the `Piecewise` of the series of the branches, which the series of
a product, a power or a function reads as one term and cuts to its leading
term: the series of `Piecewise((exp(x), x < 1), (cos(x), True))*sin(x)` was
`x + O(x**3)` (sympy/sympy#32181 PI2). There is no other behaviour: the
series of each branch is `branch.series(...)`.

```python
>>> from sympy_extras.core import symbols, lt, true
>>> from sympy_extras.functions import piecewise, exp, cos, sin
>>> x, y = symbols('x y', real=True)
>>> (piecewise((exp(x), lt(x, 1)), (cos(x), true))*sin(x)).series(x, 0, 3)
x + x**2 + O(x**3)
>>> (piecewise((exp(x), lt(x, y)), (cos(x), true))*sin(x)).series(x, 0, 3)
Piecewise((x + x**2 + O(x**3), y > 0), (x + O(x**3), True))
>>> (piecewise((exp(x), lt(x*y, 0)), (cos(x), true))*sin(x)).series(x, 0, 3)
Piecewise((x + x**2 + O(x**3), x*y < 0), (x + O(x**3), True))

```

### The derivative of an integral of a `Piecewise`

`Integral(f, (x, a, b)).diff(y)` differentiates under the integral sign
and adds the jumps of the `Piecewise` of `f` at points which move with `y`,
as `DiracDelta` terms (`jump_part`): the derivative is that of the value of
the integral, where it exists. An end of the range which moves with `y`
takes the mean of the integrand on both sides of the end, a jump which sits
there counting for half in the `DiracDelta` (`Heaviside(0) = 1/2`). A
condition which is not a combination of relations polynomial in `x` leaves
the derivative unevaluated. SymPy holds the conditions constant, and the
derivative of `Integral(Piecewise((x*y, x < y), (0, True)), (x, 0, 2))`
was `y**2/2` for `0 < y < 2` instead of `3*y**2/2` (sympy/sympy#32181
PI4). The derivative almost everywhere under the integral sign is
`Integral(f.diff(y), (x, a, b))`, written by hand.

```python
>>> from sympy_extras.core import symbols, lt, true, Integer
>>> from sympy_extras.functions import piecewise
>>> from sympy_extras.integrals.integral import Integral
>>> x, y = symbols('x y', real=True)
>>> i = Integral(piecewise((x*y, lt(x, y)), (Integer(0), true)), x, Integer(0), Integer(2))
>>> i.diff(y)
Integral(x*y*DiracDelta(-x + y), (x, 0, 2)) + Integral(Piecewise((x, x < y), (0, True)), (x, 0, 2))
>>> i.diff(y).doit()
y**2*(-Heaviside(-y) + Heaviside(2 - y)) + Piecewise((y**2/2, (y >= 0) & (y <= 2)), (2, y > 2), (0, True))
>>> Integral(piecewise((Integer(1), lt(x, y)), (Integer(0), true)), x, Integer(0), y).diff(y)
Integral(DiracDelta(-x + y), (x, 0, y)) + 1/2

```

### Integrals of a `Piecewise` whose conditions move with a parameter

A definite integral of a `Piecewise` whose conditions put `x` against the
parameters at points which are not found (`x**2 + y**2 <= 1` has points
for `|y| <= 1` only) is computed branch by branch on the cells of the
cylindrical decomposition (`integrate_by_ranges`, the parameters first),
which gives the cases of the parameters, or left unevaluated; it never goes
to the methods on the whole range, which read the integrand as one
analytic function of the parameters (creative telescoping gave `0` for the
chord of the unit disc, sympy/sympy#32181 PI5, sympy/sympy#12631 and
sympy/sympy#27358). The numeric check of the value cuts the range at the
points of the conditions. The other route is
`sympy_extras.integrals.regions.integrate_by_ranges` with the condition
written out.

```python
>>> from sympy_extras.core import symbols, le, true, Integer
>>> from sympy_extras.functions import piecewise
>>> x, y = symbols('x y', real=True)
>>> disc = piecewise((Integer(1), le(x**2 + y**2, 1)), (Integer(0), true))
>>> disc.integrate((x, -2, 2))
Piecewise((0, Abs(y) >= 1), (2*sqrt(1 - y**2), True))
>>> disc.integrate((x, -2, 2), (y, -2, 2))
pi

```

### Equations with a `Piecewise` of the unknown

`solve_equation` solves an equation with a `Piecewise` of the unknown
branch by branch, as SymPy's `solve`: the roots of each branch which lie in
its region (its condition, and none of the conditions before it). A root
whose region depends on the parameters is the case `Piecewise((root,
region), (nan, True))`, as for other conditional roots; a branch which
vanishes on an interval gives `None` (no finite list of roots), and
`solveset` gives the set. The `Piecewise` was a node without roots before,
and a system with such an equation had no solution; SymPy's `nonlinsolve`
drops the equation from the system (sympy/sympy#32181 PI6, a case of SN1
of sympy/sympy#32176).

```python
>>> from sympy_extras.core import symbols, gt, true, Integer
>>> from sympy_extras.functions import piecewise
>>> from sympy_extras.solvers.solvers import solve_equation
>>> x, a = symbols('x a', real=True)
>>> solve_equation(piecewise((x, gt(x, 0)), (-x, true)) - 1, x)
[-1, 1]
>>> solve_equation(piecewise((x - 1, gt(x, 0)), (x - a, true)), x)
[1, Piecewise((a, a <= 0), (nan, True))]
>>> solve_equation(piecewise((Integer(0), gt(x, 0)), (x - 1, true)), x) is None
True

```

## Incomplete gamma and Bessel functions where two limits meet (gaps round, task LS)

### `uppergamma(a, z)` and `lowergamma(a, z)` with both arguments at infinity

When `a` and `z` go to `+oo` together, the regime is read from the limit
`tau` of `(z - a)/sqrt(2*a)`. For `tau = +-oo` (in particular `z/a` tending
to a number other than 1) the series are those of DLMF 8.11.6 and 8.11.7 in
powers of `(a + z)/(z - a)**2`, the other function being `gamma(a)` minus
them; for a finite `tau` (Temme's transition region: `uppergamma(x + 1, x)`,
`uppergamma(x, x + sqrt(x))`) the expansion in powers of `1/sqrt(a)` with
`erfc` and `exp` of Temme's normal variable (DLMF 8.12). Each function is
written as its own sum, with its exponential and power in front, so that
neither is a difference of two large numbers. An argument which is not real
for a real variable, or a regime which is not found, is refused. In limits
the two functions are rewritten as `_gammashift(kind, d, z)` (for `z - a` a
constant `d`; the power of the argument is taken out) and `_gammatail(lam,
a)` (for `z/a` a constant `lam`), which Gruntz's algorithm expands.

```python
>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.core.limits import limit
>>> from sympy_extras.functions import exp, lowergamma, uppergamma
>>> x = Symbol('x')
>>> lowergamma(x, x).series(x, oo, 2)
(sqrt(2)*sqrt(pi)/(24*x) + sqrt(2)*sqrt(pi)/2 + sqrt(1/x)/3 + 4*(1/x)**(3/2)/135 + O(x**(-2), (x, oo)))*(1/x)**(1/2 - x)*exp(-x)
>>> uppergamma(x, 2*x).series(x, oo, 3)
(2*x)**x*(10/x**2 - 2/x + 1 + O(x**(-3), (x, oo)))*exp(-2*x)/x
>>> limit((uppergamma(x + 1, x) - x*uppergamma(x, x))*exp(x)/x**x, x, oo)
1

```

### Bessel functions of a symbolic or complex order at 0

For `besselk`, `bessely`, `hankel1` and `hankel2` of an order `nu` which is
not a real number, the leading term at an argument going to 0 is that of
the part `(z/2)**(-nu)` for `re(nu) > 0` (DLMF 10.7.7, 10.30.2) and of the
part `(z/2)**nu` for `re(nu) < 0`; both hold at the integers. For `bessely`
the coefficient of the second part, `-cos(pi*nu)*gamma(-nu)/pi`, vanishes at
the half-odd orders: the generic term is given where `cos(pi*nu)` is not
known to be zero, as the limits are generic (`limit(..., cases=True)` gives
the cases). `nu = 0` keeps its logarithm; `re(nu) = 0` with `nu` not zero
is refused (the function oscillates in `log(z)`), and an unknown sign of
`re(nu)` raises `UnknownSignError`, which `limit(..., cases=True)` splits on.

The series writes each part as its power of `z/2` times a series to the
relative order asked, since the parts cannot be compared without the sign
of `re(nu)`. It is given for an order known not to be an integer only (at
the integers the coefficients have poles and the function has logarithmic
terms): `besselk(nu, x).series(x, 0)` for a positive `nu` is refused.
`besselj` and `besseli` of a negative symbolic order have their series at
every order, with `1/gamma(nu + k + 1)`.

```python
>>> from sympy_extras.core import Symbol, I
>>> from sympy_extras.core.limits import limit
>>> from sympy_extras.functions import besselk, bessely
>>> x = Symbol('x')
>>> bessely(Symbol('nu', negative=True), x).as_leading_term(x)
-x**nu*cos(pi*nu)*gamma(-nu)/(2**nu*pi)
>>> besselk(1 + I, x).as_leading_term(x)
2**I*x**(-1 - I)*gamma(1 + I)
>>> s = Symbol('s', positive=True, noninteger=True)
>>> besselk(s, x).series(x, 0, 3)
(x/2)**s*(gamma(-s)/2 + x**2*gamma(-s)/(8*(s + 1)) + O(x**3)) + (gamma(s)/2 + x**2*gamma(s)/(8*(1 - s)) + O(x**3))/(x/2)**s
>>> r = Symbol('r', real=True)
>>> limit(x**r*besselk(r, x), x, 0, cases=True)
Piecewise((2**(r - 1)*gamma(r), r > 0), (oo, True))

```

## Known bugs, batch 39 (group B)

### `nan` in an equation

`eq` and `ne` decide that `nan` is equal to nothing, not even to `nan`:
`eq(nan, nan)` and `eq(x, nan)` are `False`, `ne(nan, nan)` is `True`, as
SymPy's `Eq(nan, nan)` and `Eq(x, nan)` are. The structural test came first
before, and `eq(nan, nan)` was `True` while `eq(x, nan)` stayed unevaluated.
As nodes the two `nan` are still equal (`nan == nan` is `True`, and
`Eq(nan, nan, evaluate=False)`, the class `Eq`, stays as written): a caller
which asks whether two results are the same node compares them with `==`.

```python
>>> from sympy_extras.core import Eq, Symbol, eq, ne, nan
>>> x = Symbol('x')
>>> eq(nan, nan), ne(nan, nan), eq(x, nan), nan == nan, Eq(nan, nan)
(False, True, False, True, Eq(nan, nan))

```

## Normal forms and decompositions (noon round, task MN)

### Pivots of the symmetric indefinite factorisation

`pivoted_ldl` factors every symmetric (Hermitian) matrix as
`P M P^T = L D L^*`, `D` block diagonal with blocks of order 1 and 2, where
`ldl` needs nonzero leading principal minors. An exact matrix keeps the
pivots of `ldl` whenever it can, as `lu` does: the entry `(k, k)` when it is
not zero, else the first nonzero entry further down the diagonal (exchanged
with it), else a block of order 2 made with the first nonzero entry below
it, else a zero pivot of order 1 for a zero column; where `ldl` exists the
two agree. A matrix with floats is factored exactly, as the rationals the
floats store, with the partial pivoting of Bunch and Kaufman
(`alpha = (1 + sqrt(17))/8`, the moduli compared exactly), and the factors
are rounded: their product is the matrix up to rounding errors. The
alternatives were Bunch and Kaufman for every matrix of numbers (a
permutation and blocks of order 2 even where `ldl` exists) and rook
pivoting, which bounds the entries of `L` too (Bunch and Kaufman bounds the
growth of the entries of the matrices which remain only). `ldl` itself
keeps its API and its `ValueError`.

```python
>>> from sympy_extras.core import Float
>>> from sympy_extras.matrices import ExprMatrix
>>> from sympy_extras.matrices.decompositions import pivoted_ldl
>>> pivoted_ldl(ExprMatrix.from_rows([[0, 1], [1, 0]])).blocks
(2,)
>>> pivoted_ldl(ExprMatrix.from_rows([[0, 1], [1, 2]])).permutation
(1, 0)
>>> pivoted_ldl(ExprMatrix.from_rows([[Float(1e-20), Float(1.0)], [Float(1.0), Float(1.0)]])).permutation
(1, 0)

```

### The ring of a Smith or Hermite form of numbers

`smith_normal_form(M)` and `hermite_normal_form(M)` without the variable of
the polynomials take the entries as integers, and as Gaussian integers when
`I` is in them; an entry which is neither is a `ValueError` (over the field
of the rationals every form is trivial). The Smith invariants are positive
over `ZZ`, and over `ZZ_I` the associate with a positive real part and a
nonnegative imaginary part (SymPy's `canonical_unit`). In the Hermite form
the pivots are normalised in the same way and the entries above a pivot
`p` are its canonical remainders: in `[0, p)` over `ZZ` (as
`polys.lattice.hermite_normal_form`), of the form `p*z` with the real and
imaginary parts of `z` in `[-1/2, 1/2)` over `ZZ_I` (the quotient rounded
to the nearest Gaussian integer, halves up: one remainder in each class).
The form is the row form `U M = H` of this module (SymPy's
`hermite_normal_form` is the column form over `ZZ`, `H = M U` upper
triangular, with the entries to the right of a pivot reduced), and the zero
rows stay at the bottom, so that `H` has the shape of `M`.

```python
>>> from sympy_extras.core import I
>>> from sympy_extras.matrices.normalforms import smith_normal_form, hermite_normal_form
>>> smith_normal_form(ExprMatrix.from_rows([[2, 4, 4], [-6, 6, 12], [10, -4, -16]])).invariants
[2, 6, 12]
>>> smith_normal_form(ExprMatrix.from_rows([[2, 1 + I], [1 - I, 3]])).invariants
[1, 4]
>>> hermite_normal_form(ExprMatrix.from_rows([[3 + I, 2], [1, 2 - 5*I]]))[0]
ExprMatrix([[1, 2 - 5*I], [0, 13 + 9*I]])

```

### Normal forms with kernels which are not symbols

The normal forms read entries with `sin(t)`, `exp(t)` or `pi` as polynomials
in these kernels, as the linear algebra does, and submit to the zero test of
the structure theorem each coefficient which the reduction inverts or whose
vanishing lowers a degree: a coefficient proved zero is dropped (the entry
`(sin(t)**2 + cos(t)**2 - 1)*x**2 + x` has degree 1), one which is not
decided raises `NotImplementedError`. The forms are right as quantities; their
entries keep the kernels of the input and are not simplified by the relations
between them (`invariant_factors` of `diag(sin(t)**2 + cos(t)**2, 1)` is
`[x - sin(t)**2 - cos(t)**2, x - 1]`). The alternative, simplifying every
entry before, is left to the caller. `is_similar` compares the invariant
factors with the zero test, not as expressions.

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import cos, sin
>>> from sympy_extras.matrices.normalforms import invariant_factors, is_similar
>>> x_k, t_k = Symbol('x'), Symbol('t')
>>> invariant_factors(ExprMatrix.from_rows([[sin(t_k)**2 + cos(t_k)**2, 0], [0, 1]]), x_k)
[x - sin(t)**2 - cos(t)**2, x - 1]
>>> is_similar(ExprMatrix.from_rows([[sin(t_k)**2 + cos(t_k)**2, 0], [0, 1]]), ExprMatrix.eye(2))
True

```

### The cases of the parameters of a normal form

`parametric_cases` gives the Smith, Hermite and Popov forms over `K[x]` and
the Frobenius form at every value of the parameters. These forms are
canonical and their transformations are identities in the parameters; at a
point where the transformations of the generic answer are defined and
invertible, its pivots stay monic and its invariants keep dividing each
other, so that it is the form there. The candidate points are therefore the
zeros of the determinants of the transformations (which do not depend on
`x`) and the points where an entry is undefined; a candidate where the
generic form still holds gets no case. A point where the form is the same but
the generic transformation is singular gets a case with another
transformation (`[[a, -1, -3], [0, 2, -1], [a, -1, 0]]` at `a = 7/3`).

```python
>>> from sympy_extras.matrices.parametric import parametric_cases
>>> a_k = Symbol('a')
>>> [(c, D.invariants) for c, D in parametric_cases(ExprMatrix.from_rows([[a_k*x_k + 1, x_k], [x_k, a_k]]), 'smith_normal_form', x=x_k)]
[(Eq(a, 0), [1, x**2]), (Ne(a, 0), [1, -a**2*x - a + x**2])]

```

## Singular value decompositions of algebraic and transcendental numbers (noon round, task MS)

### Several algebraic numbers and `I`

`svd` writes a matrix of algebraic numbers over one real number field and
`I` (`number_field_matrix` in `sympy_extras.matrices.svd_numberfield`):
the field of a primitive element `c1*a1 + c2*a2 + ...` of the real numbers
of the matrix and of the real and imaginary parts of the others, with the
embedding which gives the numbers, and the Hermitian product for `I`
(`M = U*S*V^*`). The parts of a number which is not real must be written
in real radicals (`re((-2)**(1/3)) = 2**(1/3)/2`, `sqrt(1 + I)`): the
parts of a root of a polynomial which is not real (`CRootOf(x**3 - x - 1,
1)`) generate a field of twice the degree, in which the numbers are long
polynomials and a decomposition took minutes, so it is refused
(`NotImplementedError`). So is a field of a degree above 16, and a
decomposition which is not found within the time limit of the settings
(`settings.timeout`: the factorisations over a field of a high degree are
slow). The numbers of the result are written as combinations of products
of the generators (the numbers of the matrix) rather than as polynomials
in the primitive element, which are long and slow to expand.

```python
>>> from sympy_extras.core import I, Integer, sqrt
>>> from sympy_extras.matrices import ExprMatrix
>>> from sympy_extras.matrices.svd import svd
>>> svd(ExprMatrix.from_rows([[sqrt(Integer(2)), sqrt(Integer(3))*I]]))
(ExprMatrix([[1]]), ExprMatrix([[sqrt(5)]]), ExprMatrix([[sqrt(10)/5], [-sqrt(15)*I/5]]))

```

### Numbers which are not algebraic

A matrix of numbers some of which are not algebraic (`pi`, `E`, `log(2)`,
`cos(1)`) is decomposed with each of these numbers as a new real symbol,
as a matrix with symbols is; the decomposition holds at all the real
values of the symbols, so at the numbers. Its cases are decided at the
numbers, the nonzero singular values sorted in decreasing order and the
zero ones dropped, each comparison by a proof: the minimal polynomial of
an algebraic number for a zero, a certified sign (interval arithmetic)
otherwise. `NotImplementedError` when one of them is not decided: a
numerical guess would give a wrong order or a wrong rank where two
numbers agree to many digits. The decomposition is sought within the time
limit of the settings, as over a number field: several such numbers in a
3 by 3 matrix are as many symbols, and their cases can take minutes. The relations between the numbers
(`sin(1)**2 + cos(1)**2 = 1`) are not used, so the entries are not
simplified by them (the singular values of the rotation by the angle 1
are `sqrt(cos(1)**2 + sin(1)**2)`).

```python
>>> from sympy_extras.core import pi
>>> svd(ExprMatrix.from_rows([[3, 0], [0, pi]]))
(ExprMatrix([[0, 1], [1, 0]]), ExprMatrix([[pi, 0], [0, 3]]), ExprMatrix([[0, 1], [1, 0]]))

```

### Denominators and `exp(I*x)`

A matrix with denominators which have symbols is decomposed as `N = d*M`,
`d` the least common multiple of the denominators: `M = (sign(d)*U) *
(S/|d|) * V^*`, which holds wherever `M` is defined. The sign is written
`d/sqrt(d**2)` and `|d|` as `sqrt(d**2)` unless the assumptions of the
symbols give the sign of `d`; the singular values keep the order of those
of `N` (decreasing where it is decided for all the values of the symbols,
as everywhere with symbols). A matrix of numbers with denominators which
are not rational (`1/pi`) is cleared the same way when the sign of `d` is
certified. An exponential `exp(u + I*v)` is written `exp(u)*(cos(v) +
I*sin(v))`, real parts and imaginary parts of the entries for real
symbols (symbols are taken to be real, as everywhere in `svd`). An entry
with an expression which is not known to be real at all the real values
of the symbols (`sqrt(y)`, `1/sqrt(y)`, `log(y)`) is refused by `svd` and
`singular_values`: the conjugate of a symbol is the symbol, and the
formulas gave values which are not real (`singular_values` of `[[sqrt(y),
1]]` was `sqrt(y + 1)`, whose value at `y = -3` is not the singular value
2). Declare the symbol positive when it is.

```python
>>> from sympy_extras.core import Symbol
>>> p = Symbol('p', positive=True)
>>> svd(ExprMatrix.from_rows([[1/p, 0], [0, 1/p]]))
(ExprMatrix([[1, 0], [0, 1]]), ExprMatrix([[1/p, 0], [0, 1/p]]), ExprMatrix([[1, 0], [0, 1]]))

```

## Matrices and partial fractions (batch 40, task B40M)

### Order of the singular values with a symbol

The singular values of a matrix with symbols are in the order of their
formulas, decreasing where that order holds for all the values of the
symbols and in no particular order otherwise (`[[a, 0], [0, 2]]` gives
`sqrt(a**2)` and `2` at every `a`). `svd(M, ordered=True)` puts them in
decreasing order at every real value of one symbol: the real line is cut
at the real zeros of the discriminant of the squarefree part of the
characteristic polynomial of `M^* M`, where two singular values may cross;
the order on each interval is the one at a rational point inside it, and
at each point of the cases of the decomposition the one there, both
decided by certified signs; the columns of `U` and `V` are permuted with
the singular values, as cases `a <= r` of the `Piecewise` entries after
those of the points. It is opt-in because the cases multiply the size of
the entries, which the other users of `svd` do not read. It is refused
(`NotImplementedError`) with several symbols (the cells of the plane are
not intervals), with entries which are not rational functions of the
symbol (with `I`), beyond eight zeros of the discriminant, or when an
order is not decided.

```python
>>> from sympy_extras.core import Symbol
>>> from sympy_extras.matrices import ExprMatrix
>>> from sympy_extras.matrices.svd import svd
>>> a_o = Symbol('a')
>>> svd(ExprMatrix.from_rows([[a_o, 0], [0, 2]]), ordered=True)[1][0, 0]
Piecewise((2, Eq(a, 0)), (sqrt(a**2), a <= -2), (2, a <= 2), (sqrt(a**2), True))

```

A matrix of numbers with a denominator `p + I*q`, `p` and `q` real
numbers which are not all algebraic (`1/(1 + I*pi)`), is decomposed with
the denominator made real, `(p - I*q)/(p**2 + q**2)`; it was refused.

### Elementary divisors of matrices of functions

`elementary_divisors` of a matrix with functions of one argument (sines
and cosines of its integer multiples, exponentials, hyperbolic
functions), with `pi` and `E` (independent by Schanuel's conjecture) or
with radicals of a parameter gives the divisors over the field of the
rational functions of these kernels: it computes them over the rational
functions of new symbols (`u = tan(h/2)`, `w = exp(h)`, `t` with `t**2 =
a`), makes them monic and writes them back. This is right only when the
two fields are the same: `cos(t)` and `cos(2*t)` generate a field of
which `tan(t/2)` is an extension of degree 4, where the factors of the
characteristic polynomial may split further. The field generated by the
new values of the kernels is compared with the field of the new symbol by
Lüroth's degree (the gcd of the numerators of `f(y) - f(u)`), and
`NotImplementedError` is raised when it is smaller (`cos(t)` with
`cos(2*t)`, `sin(t)` with `cos(2*t)`, `cosh(t)` with `cosh(2*t)`;
`sin(t)` with `sin(2*t)` generate the whole field and are decomposed).

```python
>>> from sympy_extras.functions import cos, sin
>>> from sympy_extras.matrices.normalforms import elementary_divisors
>>> t_e, x_e = Symbol('t'), Symbol('x')
>>> elementary_divisors(ExprMatrix.from_rows([[sin(t_e), 1], [0, sin(t_e)]]), x_e)
[(x - sin(t), 2)]

```

### Cases of matrices at algebraic numbers and with `I`

`parametric_cases` of the spectral operations (eigenvalues, eigenvectors,
the Jordan form, the diagonalisation) gives a case at a real root of a
polynomial in one parameter which is not written in radicals
(`CRootOf(a**3 - a - 1, 0)`) or is the cosine of a rational multiple of
`pi` (`2*cos(2*pi/9)`): the matrix there is one over the number field of
that number, whose characteristic polynomial is factored by Trager's
algorithm and whose eigenvectors are found by elimination over it. Such
points were left in the generic condition (`Ne(a**3 - a - 1, 0)`) with no
case. The other operations keep the points written in radicals only.
Entries with `I` or square roots of rational numbers have the norms of
their pivots, leading coefficients and denominators as the polynomials
whose real zeros are the candidates (the parameters are real: a point
which is not real, `a = I`, is dropped as everywhere in the package;
`[[I*a, 1], [0, I]]` is not diagonalisable at `a = 1` only).

```python
>>> from sympy_extras.core import I
>>> from sympy_extras.matrices.parametric import parametric_cases
>>> parametric_cases(ExprMatrix.from_rows([[a_o, 1], [0, a_o**3 - 1]]), 'is_diagonalizable')
[(Eq(a, CRootOf(a**3 - a - 1, 0)), False), (Ne(a, CRootOf(a**3 - a - 1, 0)), True)]
>>> parametric_cases(ExprMatrix.from_rows([[I*a_o, 1], [0, I]]), 'is_diagonalizable')
[(Eq(a, 1), False), (Ne(a, 1), True)]

```
