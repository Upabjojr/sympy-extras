//! Port of `sympy_extras/ntheory/quadratic_forms.py`: quadratic forms.
//!
//! Quadratic forms over the integers and the rationals.
//!
//! Binary forms
//! ============
//!
//! A binary quadratic form `f = a*x**2 + b*x*y + c*y**2`
//! (`BinaryQuadraticForm`) has the discriminant `D = b**2 - 4*a*c`.
//! A matrix `M = (alpha, beta, gamma, delta)` of `SL2(Z)` (the rows
//! `(alpha, beta)` and `(gamma, delta)`) acts by `(f o M)(x, y) =
//! f(alpha*x + beta*y, gamma*x + delta*y)`; two forms are *equivalent*
//! (properly: determinant 1) when one is the other transformed by such a
//! matrix.
//!
//! * Definite forms (`D < 0`) are *reduced* when `|b| <= a <= c` and
//!   `b >= 0` when `|b| = a` or `a = c`; every class has exactly one reduced
//!   form (Gauss; \[Cohen\], Algorithm 5.4.2). The class number `h(D)` is
//!   the number of reduced primitive positive definite forms.
//! * Indefinite forms of nonsquare discriminant are reduced when `0 < b <
//!   sqrt(D)` and `sqrt(D) - b < 2*|a| < sqrt(D) + b`; the operator
//!   `rho` maps a form to an equivalent one, a reduced form to a reduced
//!   form, and the reduced forms of a class are one cycle of `rho`
//!   (\[Cohen\], Definition 5.6.4, Algorithm 5.6.5, Proposition 5.6.6).
//!   The narrow class number `h+(D)` counts the cycles; the class number
//!   of the order is `h+(D)` when its fundamental unit has norm `-1` and
//!   `h+(D)/2` otherwise.
//! * The proper automorphs of a primitive form are `((t - b*u)/2, -c*u,
//!   a*u, (t + b*u)/2)` for the solutions of `t**2 - D*u**2 = 4`:
//!   `+-1` (and the units of order 4 and 6 for `D = -4, -3`) for a
//!   definite form, `+-W**k` for an indefinite one, `W` from the
//!   fundamental solution, found by the continued fraction of `(D mod 2 +
//!   sqrt(D))/2` (\[Buell\], Chapter 3).
//! * The primitive representations `f(x, y) = n` correspond to the roots
//!   `B` of `B**2 = D` modulo `4*n`, `0 <= B < 2*|n|`, for which `f`
//!   is equivalent to `(n, B, (B**2 - D)/(4*n))`: the first column of the
//!   matrix of the equivalence is a representation, and the others with the
//!   same `B` are its images by the automorphs (\[Buell\], Theorem 2.6;
//!   \[Cohen\], Section 5.? on the representation by forms). The
//!   representations which are not primitive are `g*(x, y)` for the
//!   primitive ones of `n/g**2`.
//!
//! Sums of squares
//! ===============
//!
//! `squares_r` counts the representations `n = x1**2 + ... + xd**2`
//! by integers (signs and orders counted): Jacobi's formulas `r2(n) =
//! 4*(d1(n) - d3(n))`, `r4(n) = 8*sum(d | n, 4 does not divide d)`,
//! `r8(n) = 16*sum((-1)**(n + d)*d**3)`; `r3(n)` as the sum of `r2(n -
//! x**2)` over `x`; the others by the same recursion. Gauss's formula
//! `r3(n) = 12*(H(4*n) - 2*H(n))` with the Hurwitz class number
//! `hurwitz_class_number` checks them in the tests.
//!
//! The equation `x**2 - D*y**2 = N`
//! ==================================
//!
//! `pell_fundamental_solutions` returns one solution of each class of
//! `x**2 - D*y**2 = N`, `D > 0` not a square, by SymPy's algorithm for
//! `diop_DN` (the convergents of `sqrt(D)` for `1 < N**2 < D`,
//! Lagrange–Matthews–Mollin otherwise, \[Matthews\]), faster for a large
//! `D`: the period of the continued fraction of `sqrt(D)` is walked once
//! with small integers and its states kept; the expansion of `(z +
//! sqrt(D))/|m|` for each root `z` of `D` modulo `m` stops at its
//! first reduced state, which either is in the principal cycle (a solution,
//! at a known distance) or is not (none); the convergents are products of
//! the matrices `((a, 1), (1, 0))` of the partial quotients, multiplied in
//! a balanced tree. The expansion uses the floor of `(P + sqrt(D))/Q`
//! where SymPy's `PQa` takes that of `(P + isqrt(D))/Q`, which differs
//! for `Q < 0` dividing `P + isqrt(D)`: a fundamental solution may then
//! be the negative of SymPy's (`(67, 12)` for `D = 31`, `N = 25`,
//! where SymPy gives `(-67, -12)`). `diop_DN` uses this function for
//! `D > 10**6` and keeps SymPy's results below.
//!
//! Forms over the rationals
//! ========================
//!
//! The Hilbert symbol `(a, b)_p` is `1` when `a*x**2 + b*y**2 = z**2`
//! has a nonzero solution over the `p`-adic numbers (`p = 0`: the real
//! numbers, as in PARI) and `-1` otherwise (\[Serre\], Chapter III,
//! Theorem 1). A nondegenerate form of rank `n` with determinant `d` and
//! Hasse invariant `e = prod((a_i, a_j)_p, i < j)` of a diagonal form is
//! isotropic over `Q_p` if and only if: `-d` is a square (`n = 2`),
//! `(-1, -d)_p = e` (`n = 3`), `d` is not a square or `e = (-1,
//! -1)_p` (`n = 4`), always (`n >= 5`) (\[Serre\], Chapter IV, Theorem
//! 6); and by the Hasse–Minkowski theorem it is isotropic over `Q` if and
//! only if it is isotropic over every `Q_p` and over the reals. Only the
//! real place, `2` and the primes dividing the coefficients of a diagonal
//! integral form need a check (`anisotropic_place`).
//!
//! References
//! ==========
//!
//! * \[Cohen\] H. Cohen, *A Course in Computational Algebraic Number Theory*,
//!   Springer, 1993, Chapter 5.
//! * \[Buell\] D. A. Buell, *Binary Quadratic Forms*, Springer, 1989.
//! * \[Serre\] J.-P. Serre, *A Course in Arithmetic*, Springer, 1973,
//!   Chapters III and IV.
//! * \[Matthews\] K. Matthews, *The Diophantine equation x**2 - D*y**2 = N,
//!   D > 0*, Expositiones Math. 18 (2000), 323-331.
//! * \[Grosswald\] E. Grosswald, *Representations of Integers as Sums of
//!   Squares*, Springer, 1985 (Jacobi's formulas, Gauss's formula for
//!   three squares).

// ---------------------------------------------------------------------
// PORTED FROM SYMPY (through sympy_extras/ntheory/quadratic_forms.py):
// sympy/solvers/diophantine/diophantine.py (SymPy 1.14.0), diop_DN only
// Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
// see sympy_extras/LICENSE-SymPy.
// Changes: the continued fraction of sqrt(D) walked once with small integers, the
// convergents by products of matrices (pell_fundamental_solutions); the rest is original.
// ---------------------------------------------------------------------

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;

use crate::error::{arithmetic_error, value_error, PolyResult};
use crate::numbers::*;

use super::factor_::{divisors, factorint};
use super::primetest::{is_square, jacobi_symbol};
use super::residue_ntheory::sqrt_mod_all;

/// The matrix `((alpha, beta), (gamma, delta))` as `[alpha, beta, gamma,
/// delta]`.
pub type Matrix2 = [Int; 4];
/// A pair `(x, y)`.
pub type Vector2 = (Int, Int);

/// `IDENTITY`.
fn identity() -> Matrix2 {
    [Int::ONE, Int::ZERO, Int::ZERO, Int::ONE]
}

/// `_matmul`.
fn matmul(m: &Matrix2, n: &Matrix2) -> Matrix2 {
    let [a, b, c, d] = m;
    let [e, f, g, h] = n;
    [a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h]
}

/// The inverse of a matrix of determinant 1 (`_inverse`).
fn inverse(m: &Matrix2) -> Matrix2 {
    let [a, b, c, d] = m;
    [d.clone(), -b, -c, a.clone()]
}

/// `_apply`.
fn apply(m: &Matrix2, v: &Vector2) -> Vector2 {
    let [a, b, c, d] = m;
    (a * &v.0 + b * &v.1, c * &v.0 + d * &v.1)
}

fn divides(d: &Int, n: &Int) -> bool {
    mod_floor(n, d).is_zero()
}

/// The positive divisors of `n` and their negatives.
fn signed_divisors(n: &Int) -> PolyResult<Vec<Int>> {
    let mut result: Vec<Int> = divisors(n)?;
    let negatives: Vec<Int> = result.iter().map(|d| -d).collect();
    result.extend(negatives);
    Ok(result)
}

/// `n % m` for a small modulus.
fn residue(n: &Int, m: i64) -> i64 {
    i64::try_from(&mod_floor(n, &int(m))).expect("a small residue")
}

// ---------------------------------------------------------------------------
// binary forms

/// The representations of a number by a binary form: every one in `points`
/// (`automorph` `None`: a definite form, or a form of square discriminant),
/// or one in each orbit of the group `+-W**k` of the proper automorphs of an
/// indefinite form, `W` the `automorph`: then every representation is
/// `+-W**k*p` for one `p` of `points` and an integer `k`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Representations {
    pub points: Vec<Vector2>,
    pub automorph: Option<Matrix2>,
}

impl Representations {
    /// The representations with `|x|, |y| <= bound`.
    pub fn within(&self, bound: &Int) -> BTreeSet<Vector2> {
        let size_of = |v: &Vector2| abs(&v.0).max(abs(&v.1));
        let w: &Matrix2 = match &self.automorph {
            None => return self.points.iter().filter(|p| size_of(p) <= *bound).cloned().collect(),
            Some(w) => w,
        };
        let mut found: BTreeSet<Vector2> = BTreeSet::new();
        for start in &self.points {
            for step in [w.clone(), inverse(w)] {
                // the sizes along an orbit (combinations of lambda**k and lambda**-k) form a quasi-convex
                // sequence: once beyond the bound and growing, they stay beyond it
                let mut v: Vector2 = start.clone();
                let mut previous: Option<Int> = None;
                loop {
                    let size: Int = size_of(&v);
                    if size <= *bound {
                        found.insert(v.clone());
                        found.insert((-&v.0, -&v.1));
                    } else if previous.is_some_and(|p| size > p) {
                        break;
                    }
                    previous = Some(size);
                    v = apply(&step, &v);
                    if v == *start {
                        // the orbit of (0, 0), a representation of 0, which never ended
                        break;
                    }
                }
            }
        }
        found
    }
}

/// The form `a*x**2 + b*x*y + c*y**2` with integer coefficients.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BinaryQuadraticForm {
    pub a: Int,
    pub b: Int,
    pub c: Int,
}

impl std::fmt::Display for BinaryQuadraticForm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BinaryQuadraticForm(a={}, b={}, c={})", self.a, self.b, self.c)
    }
}

impl BinaryQuadraticForm {
    pub fn new(a: Int, b: Int, c: Int) -> BinaryQuadraticForm {
        BinaryQuadraticForm { a, b, c }
    }

    /// The value at `(x, y)` (`__call__`).
    pub fn value(&self, x: &Int, y: &Int) -> Int {
        &self.a * x * x + &self.b * x * y + &self.c * y * y
    }

    /// `b**2 - 4*a*c`.
    pub fn discriminant(&self) -> Int {
        &self.b * &self.b - int(4) * &self.a * &self.c
    }

    /// The greatest common divisor of the coefficients.
    pub fn content(&self) -> Int {
        gcd(&gcd(&self.a, &self.b), &self.c)
    }

    pub fn is_primitive(&self) -> bool {
        self.content().is_one()
    }

    pub fn is_positive_definite(&self) -> bool {
        is_negative(&self.discriminant()) && self.a > Int::ZERO
    }

    pub fn is_negative_definite(&self) -> bool {
        is_negative(&self.discriminant()) && is_negative(&self.a)
    }

    /// `D > 0` (the form takes both signs).
    pub fn is_indefinite(&self) -> bool {
        self.discriminant() > Int::ZERO
    }

    fn negated(&self) -> BinaryQuadraticForm {
        BinaryQuadraticForm::new(-&self.a, -&self.b, -&self.c)
    }

    /// The form `f(alpha*x + beta*y, gamma*x + delta*y)`.
    pub fn transform(&self, m: &Matrix2) -> BinaryQuadraticForm {
        let [al, be, ga, de] = m;
        let two: Int = int(2);
        let middle: Int = &two * &self.a * al * be + &self.b * (al * de + be * ga) + &two * &self.c * ga * de;
        BinaryQuadraticForm::new(self.value(al, ga), middle, self.value(be, de))
    }

    /// `_check_nonsquare`.
    fn check_nonsquare(&self) -> PolyResult<Int> {
        let d: Int = self.discriminant();
        if is_square(&d) {
            return Err(value_error(format!(
                "the form {} has a square discriminant {}",
                self, d
            )));
        }
        Ok(d)
    }

    /// Whether the form is reduced (see the module documentation; a negative
    /// definite form is reduced when its negative is).
    pub fn is_reduced(&self) -> PolyResult<bool> {
        let d: Int = self.check_nonsquare()?;
        if is_negative(&d) {
            let form: BinaryQuadraticForm = if is_negative(&self.a) {
                self.negated()
            } else {
                self.clone()
            };
            let size: Int = abs(&form.b);
            if !(size <= form.a && form.a <= form.c) {
                return Ok(false);
            }
            return Ok(!is_negative(&form.b) || (size != form.a && form.a != form.c));
        }
        let s: Int = isqrt(&d);
        let double: Int = int(2) * abs(&self.a);
        Ok(Int::ZERO < self.b && self.b <= s && &double + &self.b > s && &double - &self.b <= s)
    }

    /// The reduction operator of an indefinite form: `(c, r, (r**2 -
    /// D)/(4*c))` with `r = -b` modulo `2*c` (`-|c| < r <= |c|` when `|c| >
    /// sqrt(D)`, `sqrt(D) - 2*|c| < r < sqrt(D)` otherwise), and the matrix
    /// `(0, -1, 1, s)`, `r = -b + 2*c*s`, which maps the form to it
    /// (\[Cohen\], Definition 5.6.4).
    pub fn rho(&self) -> PolyResult<(BinaryQuadraticForm, Matrix2)> {
        let d: Int = self.check_nonsquare()?;
        if is_negative(&d) {
            return Err(value_error(format!("rho reduces indefinite forms: {}", self)));
        }
        let (b, c): (&Int, &Int) = (&self.b, &self.c);
        if c.is_zero() {
            return Err(value_error("a form with c = 0 has a square discriminant".to_string()));
        }
        let size: Int = abs(c);
        let m: Int = int(2) * &size;
        let s: Int = isqrt(&d);
        let r: Int = if size > s {
            let r: Int = mod_floor(&-b, &m);
            if r > size {
                r - m
            } else {
                r
            }
        } else {
            // the largest r = -b modulo 2|c| below sqrt(D)
            &s - mod_floor(&(&s + b), &m)
        };
        let shift: Int = div_floor(&(&r + b), &(int(2) * c));
        let last: Int = div_floor(&(&r * &r - d), &(int(4) * c));
        Ok((
            BinaryQuadraticForm::new(c.clone(), r, last),
            [Int::ZERO, -Int::ONE, Int::ONE, shift],
        ))
    }

    /// A reduced form equivalent to this one and the matrix `M` of `SL2(Z)`
    /// with `self.transform(M)` equal to it.
    pub fn reduction(&self) -> PolyResult<(BinaryQuadraticForm, Matrix2)> {
        let d: Int = self.check_nonsquare()?;
        if is_negative(&d) {
            if is_negative(&self.a) {
                let (negated, m) = self.negated().reduction()?;
                return Ok((negated.negated(), m));
            }
            return Ok(self.definite_reduction());
        }
        let mut form: BinaryQuadraticForm = self.clone();
        let mut matrix: Matrix2 = identity();
        while !form.is_reduced()? {
            let (next, step) = form.rho()?;
            form = next;
            matrix = matmul(&matrix, &step);
        }
        Ok((form, matrix))
    }

    /// `_definite_reduction`.
    fn definite_reduction(&self) -> (BinaryQuadraticForm, Matrix2) {
        // Cohen, Algorithm 5.4.2, with the matrix carried along
        let (mut a, mut b, mut c): (Int, Int, Int) = (self.a.clone(), self.b.clone(), self.c.clone());
        let mut matrix: Matrix2 = identity();
        let swap: Matrix2 = [Int::ZERO, -Int::ONE, Int::ONE, Int::ZERO];
        loop {
            if !(-&a < b && b <= a) {
                // b -> b + 2*a*k in (-a, a]: (x, y) -> (x + k*y, y)
                let double: Int = int(2) * &a;
                let k: Int = div_floor(&(&a - &b), &double);
                c = &a * &k * &k + &b * &k + c;
                b += double * &k;
                matrix = matmul(&matrix, &[Int::ONE, k, Int::ZERO, Int::ONE]);
            }
            if a > c {
                // (a, b, c) -> (c, -b, a): (x, y) -> (-y, x)
                std::mem::swap(&mut a, &mut c);
                b = -b;
                matrix = matmul(&matrix, &swap);
                continue;
            }
            if a == c && is_negative(&b) {
                b = -b;
                matrix = matmul(&matrix, &swap);
            }
            return (BinaryQuadraticForm::new(a, b, c), matrix);
        }
    }

    /// The reduced form of [`BinaryQuadraticForm::reduction`].
    pub fn reduced(&self) -> PolyResult<BinaryQuadraticForm> {
        Ok(self.reduction()?.0)
    }

    /// The cycle of the reduced forms equivalent to an indefinite form, from
    /// its reduced form by [`BinaryQuadraticForm::rho`].
    pub fn cycle(&self) -> PolyResult<Vec<BinaryQuadraticForm>> {
        if is_negative(&self.check_nonsquare()?) {
            return Err(value_error(format!("only indefinite forms have cycles: {}", self)));
        }
        let start: BinaryQuadraticForm = self.reduced()?;
        let mut form: BinaryQuadraticForm = start.rho()?.0;
        let mut result: Vec<BinaryQuadraticForm> = vec![start];
        while form != result[0] {
            crate::timeout::check()?;
            let next: BinaryQuadraticForm = form.rho()?.0;
            result.push(std::mem::replace(&mut form, next));
        }
        Ok(result)
    }

    /// A matrix `M` of `SL2(Z)` with `self.transform(M) == other`, or `None`
    /// when the forms are not properly equivalent.
    pub fn equivalence(&self, other: &BinaryQuadraticForm) -> PolyResult<Option<Matrix2>> {
        let d: Int = self.check_nonsquare()?;
        if other.discriminant() != d {
            return Ok(None);
        }
        let (r1, m1) = self.reduction()?;
        let (r2, m2) = other.reduction()?;
        if is_negative(&d) {
            return Ok(if r1 == r2 {
                Some(matmul(&m1, &inverse(&m2)))
            } else {
                None
            });
        }
        let mut form: BinaryQuadraticForm = r1.clone();
        let mut walk: Matrix2 = identity();
        loop {
            crate::timeout::check()?;
            if form == r2 {
                return Ok(Some(matmul(&matmul(&m1, &walk), &inverse(&m2))));
            }
            let (next, step) = form.rho()?;
            form = next;
            walk = matmul(&walk, &step);
            if form == r1 {
                return Ok(None);
            }
        }
    }

    /// Whether the forms are properly equivalent.
    pub fn is_equivalent(&self, other: &BinaryQuadraticForm) -> PolyResult<bool> {
        Ok(self.equivalence(other)?.is_some())
    }

    /// `_primitive_coefficients`.
    fn primitive_coefficients(&self) -> [Int; 4] {
        let g: Int = self.content();
        [
            &self.a / &g,
            &self.b / &g,
            &self.c / &g,
            self.discriminant() / (&g * &g),
        ]
    }

    /// Every proper automorph (`self.transform(M) == self`, determinant 1) of
    /// a definite form: 2, 4 or 6 of them.
    pub fn automorphs(&self) -> PolyResult<Vec<Matrix2>> {
        if self.check_nonsquare()? > Int::ZERO {
            return Err(value_error(
                "an indefinite form has infinitely many automorphs: see fundamental_automorph".to_string(),
            ));
        }
        let [a, b, c, d] = self.primitive_coefficients();
        let mut result: BTreeSet<Matrix2> = BTreeSet::new();
        for u in (-2..3).map(int) {
            let square: Int = int(4) + &d * &u * &u;
            if !is_square(&square) {
                continue;
            }
            let t: Int = isqrt(&square);
            for tt in [-&t, t] {
                result.insert(automorph(&a, &b, &c, &tt, &u));
            }
        }
        Ok(result.into_iter().collect())
    }

    /// The proper automorph `W` of an indefinite form which generates all of
    /// them with `-1`: `((t - b*u)/2, -c*u, a*u, (t + b*u)/2)` for the
    /// fundamental solution of `t**2 - D*u**2 = 4`.
    pub fn fundamental_automorph(&self) -> PolyResult<Matrix2> {
        if is_negative(&self.check_nonsquare()?) {
            return Err(value_error(
                "a definite form has finitely many automorphs: see automorphs".to_string(),
            ));
        }
        let [a, b, c, d] = self.primitive_coefficients();
        let (t, u) = fundamental_pell4(&d, 1)?;
        Ok(automorph(&a, &b, &c, &t, &u))
    }

    /// The representations `self(x, y) = n` (see [`Representations`]): all of
    /// them for a definite form or a form of square discriminant, one in each
    /// orbit of the automorphs for an indefinite one. `Value` when there are
    /// infinitely many of a form of square discriminant (`n = 0`, or `D = 0`)
    /// or of `n = 0` and an indefinite form.
    pub fn representations(&self, n: &Int) -> PolyResult<Representations> {
        let every = |points: Vec<Vector2>| Representations {
            points,
            automorph: None,
        };
        let d: Int = self.discriminant();
        if is_square(&d) {
            return Ok(every(self.split_representations(n)?.into_iter().collect()));
        }
        let definite: bool = is_negative(&d);
        let g: Int = self.content();
        if !divides(&g, n) {
            return Ok(Representations {
                points: Vec::new(),
                automorph: if definite {
                    None
                } else {
                    Some(self.fundamental_automorph()?)
                },
            });
        }
        let mut f: BinaryQuadraticForm = BinaryQuadraticForm::new(&self.a / &g, &self.b / &g, &self.c / &g);
        let mut m: Int = n / &g;
        if definite {
            if is_negative(&f.a) {
                f = f.negated();
                m = -m;
            }
            if is_negative(&m) {
                return Ok(every(Vec::new()));
            }
            if m.is_zero() {
                return Ok(every(vec![(Int::ZERO, Int::ZERO)]));
            }
        } else if m.is_zero() {
            // an indefinite form of nonsquare discriminant: (0, 0) only, the orbit of itself
            return Ok(Representations {
                points: vec![(Int::ZERO, Int::ZERO)],
                automorph: Some(f.fundamental_automorph()?),
            });
        }
        let mut points: BTreeSet<Vector2> = BTreeSet::new();
        for k in divisors(&m)? {
            let square: Int = &k * &k;
            if !divides(&square, &m) {
                continue;
            }
            for (x, y) in f.primitive_representations(&(&m / &square))? {
                points.insert((&k * x, &k * y));
            }
        }
        let points: Vec<Vector2> = points.into_iter().collect();
        if definite {
            return Ok(every(points));
        }
        Ok(Representations {
            points,
            automorph: Some(f.fundamental_automorph()?),
        })
    }

    /// The primitive representations of `n != 0` by a primitive form of
    /// nonsquare discriminant: all of them (definite), one in each orbit of
    /// `+-W**k` (indefinite) (`_primitive_representations`).
    fn primitive_representations(&self, n: &Int) -> PolyResult<Vec<Vector2>> {
        let d: Int = self.discriminant();
        let double: Int = int(2) * abs(n);
        let mut result: Vec<Vector2> = Vec::new();
        for b in sqrt_mod_all(&d, &(int(2) * &double))? {
            if b >= double {
                continue;
            }
            let c: Int = div_floor(&(&b * &b - &d), &(int(4) * n));
            let target: BinaryQuadraticForm = BinaryQuadraticForm::new(n.clone(), b, c);
            let [x, _, y, _] = match self.equivalence(&target)? {
                Some(m) => m,
                None => continue,
            };
            let first: Vector2 = (x, y);
            if is_negative(&d) {
                result.extend(self.automorphs()?.iter().map(|sigma| apply(sigma, &first)));
            } else {
                // the representative of +-first with a positive first nonzero coordinate
                result.push(if first > (Int::ZERO, Int::ZERO) {
                    first
                } else {
                    (-first.0, -first.1)
                });
            }
        }
        Ok(result)
    }

    /// The representations of `n` by a form of square discriminant `r**2`:
    /// `4*a*f = (2*a*x + (b + r)*y)*(2*a*x + (b - r)*y)`
    /// (`_split_representations`).
    fn split_representations(&self, n: &Int) -> PolyResult<BTreeSet<Vector2>> {
        let (a, b, c): (&Int, &Int, &Int) = (&self.a, &self.b, &self.c);
        let d: Int = self.discriminant();
        if d.is_zero() || n.is_zero() {
            return Err(value_error(format!(
                "{} = {} has infinitely many solutions or none to be listed",
                self, n
            )));
        }
        let mut result: BTreeSet<Vector2> = BTreeSet::new();
        if a.is_zero() && c.is_zero() {
            for e in signed_divisors(n)? {
                let (q, r) = div_mod_floor(n, &(b * &e));
                if r.is_zero() {
                    result.insert((e, q));
                }
            }
            return Ok(result);
        }
        if a.is_zero() {
            let swapped: BinaryQuadraticForm = BinaryQuadraticForm::new(c.clone(), b.clone(), a.clone());
            return Ok(swapped
                .split_representations(n)?
                .into_iter()
                .map(|(x, y)| (y, x))
                .collect());
        }
        let r: Int = isqrt(&d);
        let (two_r, two_a): (Int, Int) = (int(2) * &r, int(2) * a);
        let product: Int = int(4) * a * n;
        for u in signed_divisors(&product)? {
            let v: Int = div_floor(&product, &u);
            let (y, rest) = div_mod_floor(&(&u - v), &two_r);
            if !rest.is_zero() {
                continue;
            }
            let (x, rest) = div_mod_floor(&(u - (b + &r) * &y), &two_a);
            if rest.is_zero() && self.value(&x, &y) == *n {
                result.insert((x, y));
            }
        }
        Ok(result)
    }
}

/// `((t - b*u)/2, -c*u, a*u, (t + b*u)/2)`.
fn automorph(a: &Int, b: &Int, c: &Int, t: &Int, u: &Int) -> Matrix2 {
    let two: Int = int(2);
    [
        div_floor(&(t - b * u), &two),
        -(c * u),
        a * u,
        div_floor(&(t + b * u), &two),
    ]
}

/// The reduced forms of discriminant `D` (primitive ones only with
/// `primitive`): positive definite for `D < 0`, one in each class; every
/// reduced form for a nonsquare `D > 0`, a cycle of them in each class.
pub fn reduced_forms(d: &Int, primitive: bool) -> PolyResult<Vec<BinaryQuadraticForm>> {
    check_discriminant(d)?;
    let mut result: Vec<BinaryQuadraticForm> = Vec::new();
    let (two, four): (Int, Int) = (int(2), int(4));
    if is_negative(d) {
        let mut a: Int = Int::ONE;
        while int(3) * &a * &a <= -d {
            crate::timeout::check()?;
            let four_a: Int = &four * &a;
            let mut b: Int = -&a + Int::ONE;
            while b <= a {
                if divides(&two, &(&b - d)) {
                    let (c, rest) = div_mod_floor(&(&b * &b - d), &four_a);
                    if rest.is_zero() && c >= a && !(is_negative(&b) && a == c) {
                        let f: BinaryQuadraticForm = BinaryQuadraticForm::new(a.clone(), b.clone(), c);
                        if !primitive || f.is_primitive() {
                            result.push(f);
                        }
                    }
                }
                b += Int::ONE;
            }
            a += Int::ONE;
        }
        return Ok(result);
    }
    let s: Int = isqrt(d);
    let mut b: Int = Int::ONE;
    while b <= s {
        crate::timeout::check()?;
        if divides(&two, &(&b - d)) {
            let product: Int = div_floor(&(&b * &b - d), &four);
            for a in signed_divisors(&product)? {
                let c: Int = div_floor(&product, &a);
                let f: BinaryQuadraticForm = BinaryQuadraticForm::new(a, b.clone(), c);
                if f.is_reduced()? && (!primitive || f.is_primitive()) {
                    result.push(f);
                }
            }
        }
        b += Int::ONE;
    }
    result.sort_by_key(|f| (is_negative(&f.a), abs(&f.a), f.b.clone(), f.c.clone()));
    Ok(result)
}

/// `_check_discriminant`.
fn check_discriminant(d: &Int) -> PolyResult<()> {
    if residue(d, 4) > 1 || is_square(d) {
        return Err(value_error(format!(
            "{} is not the discriminant of a form of nonsquare discriminant",
            d
        )));
    }
    Ok(())
}

/// The number of classes of primitive forms of discriminant `D` (positive
/// definite ones for `D < 0`): for `D > 0` the class number of the order of
/// discriminant `D`, or with `narrow` the number of proper equivalence
/// classes of forms (the cycles of reduced forms).
pub fn class_number(d: &Int, narrow: bool) -> PolyResult<usize> {
    let forms: Vec<BinaryQuadraticForm> = reduced_forms(d, true)?;
    if is_negative(d) {
        return Ok(forms.len());
    }
    let mut remaining: BTreeSet<BinaryQuadraticForm> = forms.into_iter().collect();
    let mut cycles: usize = 0;
    while let Some(start) = remaining.iter().next().cloned() {
        cycles += 1;
        let mut form: BinaryQuadraticForm = start.clone();
        loop {
            crate::timeout::check()?;
            remaining.remove(&form);
            form = form.rho()?.0;
            if form == start {
                break;
            }
        }
    }
    if narrow {
        return Ok(cycles);
    }
    let (t, u) = fundamental_pell4(d, -1)?;
    Ok(if &t * &t - d * &u * &u == int(-4) {
        cycles
    } else {
        cycles / 2
    })
}

/// The Hurwitz class number `H(N)`: the number of classes of positive
/// definite forms (primitive or not) of discriminant `-N`, those of `a*(x**2
/// + y**2)` counted `1/2` and those of `a*(x**2 + x*y + y**2)` counted `1/3`;
/// 0 when `-N` is not a discriminant, `-1/12` for `N = 0`.
pub fn hurwitz_class_number(n: &Int) -> PolyResult<Rat> {
    if n.is_zero() {
        return Ok(rat(-1, 12));
    }
    if is_negative(n) || residue(&-n, 4) > 1 {
        return Ok(Rat::ZERO);
    }
    let mut total: Rat = Rat::ZERO;
    for f in reduced_forms(&-n, false)? {
        total += if f.a == f.b && f.b == f.c {
            rat(1, 3)
        } else if f.b.is_zero() && f.a == f.c {
            rat(1, 2)
        } else {
            Rat::ONE
        };
    }
    Ok(total)
}

/// The first `(t, u)`, `u > 0`, with `t**2 - D*u**2 = +-4` from the continued
/// fraction of `(D mod 2 + sqrt(D))/2`: the convergent at the end of its
/// first period (Robertson's PQa recurrences) (`_continued_fraction_unit`).
fn continued_fraction_unit(d: &Int) -> PolyResult<(Int, Int)> {
    let two: Int = int(2);
    let odd: Int = mod_floor(d, &two);
    let (mut p, mut q): (Int, Int) = (odd.clone(), two.clone());
    let s: Int = isqrt(d);
    let (mut a_prev, mut a_cur): (Int, Int) = (Int::ZERO, Int::ONE); // A_{i-2}, A_{i-1}
    let (mut b_prev, mut b_cur): (Int, Int) = (Int::ONE, Int::ZERO); // B_{i-2}, B_{i-1}
    loop {
        crate::timeout::check()?;
        let a_i: Int = div_floor(&(&p + &s), &q);
        let a_next: Int = &a_i * &a_cur + a_prev;
        a_prev = std::mem::replace(&mut a_cur, a_next);
        let b_next: Int = &a_i * &b_cur + b_prev;
        b_prev = std::mem::replace(&mut b_cur, b_next);
        p = a_i * &q - p;
        q = div_floor(&(d - &p * &p), &q);
        if q == two {
            return Ok((two * a_cur - odd * &b_cur, b_cur));
        }
    }
}

/// The least solution `t, u > 0` of `t**2 - D*u**2 = 4` for a nonsquare
/// discriminant `D > 0`; with `norm = -1`, of `t**2 - D*u**2 = -4` when there
/// is one (the fundamental unit `(t + u*sqrt(D))/2` of the order has norm
/// `-1`), else of `+4`.
pub fn fundamental_pell4(d: &Int, norm: i32) -> PolyResult<Vector2> {
    check_discriminant(d)?;
    if is_negative(d) {
        return Err(value_error("the discriminant must be positive".to_string()));
    }
    let (t, u) = continued_fraction_unit(d)?;
    let value: Int = &t * &t - d * &u * &u;
    if abs(&value) != int(4) {
        return Err(arithmetic_error(format!("({}, {}, {})", d, t, u)));
    }
    if is_negative(&value) && norm == 1 {
        return Ok((div_floor(&(&t * &t + d * &u * &u), &int(2)), t * u));
    }
    Ok((t, u))
}

/// The Kronecker symbol `(a/n)`: the Jacobi symbol extended to even and
/// negative `n`.
pub fn kronecker_symbol(a: &Int, n: &Int) -> PolyResult<i32> {
    if n.is_zero() {
        return Ok(i32::from(abs(a).is_one()));
    }
    let mut result: i32 = if is_negative(n) && is_negative(a) { -1 } else { 1 };
    let (v, n) = split(&abs(n), &int(2));
    if v > 0 {
        if !bit(a, 0) {
            return Ok(0);
        }
        if v % 2 == 1 && matches!(residue(a, 8), 3 | 5) {
            result = -result;
        }
    }
    if n.is_one() {
        return Ok(result);
    }
    Ok(result * jacobi_symbol(a, &n)?)
}

// ---------------------------------------------------------------------------
// sums of squares

/// `_r2`.
fn r2_of(n: &Int) -> Int {
    let mut result: Int = int(4);
    for (p, e) in factorint(n, None) {
        match residue(&p, 4) {
            3 if e % 2 == 1 => return Int::ZERO,
            1 => result *= Int::from(e + 1),
            _ => {}
        }
    }
    result
}

/// The number of representations of `n` as a sum of `d` squares of integers,
/// signs and orders counted (Mathematica's `SquaresR`).
pub fn squares_r(d: i64, n: &Int) -> PolyResult<Int> {
    if d < 0 {
        return Err(value_error("the number of squares must not be negative".to_string()));
    }
    if is_negative(n) {
        return Ok(Int::ZERO);
    }
    if n.is_zero() {
        return Ok(Int::ONE);
    }
    match d {
        0 => Ok(Int::ZERO),
        1 => Ok(if is_square(n) { int(2) } else { Int::ZERO }),
        2 => Ok(r2_of(n)),
        4 => {
            let mut total: Int = Int::ZERO;
            for k in divisors(n)? {
                if residue(&k, 4) != 0 {
                    total += k;
                }
            }
            Ok(int(8) * total)
        }
        8 => {
            let mut total: Int = Int::ZERO;
            for k in divisors(n)? {
                let cube: Int = &k * &k * &k;
                if bit(n, 0) == bit(&k, 0) {
                    total += cube;
                } else {
                    total -= cube;
                }
            }
            Ok(int(16) * total)
        }
        _ => squares_r_recursive(d, n),
    }
}

/// The largest number of values kept by [`squares_r_recursive`].
const SQUARES_R_CACHE: usize = 4096;

/// `_squares_r_recursive`.
fn squares_r_recursive(d: i64, n: &Int) -> PolyResult<Int> {
    thread_local! {
        static CACHE: RefCell<HashMap<(i64, Int), Int>> = RefCell::new(HashMap::new());
    }
    let key: (i64, Int) = (d, n.clone());
    if let Some(value) = CACHE.with(|c| c.borrow().get(&key).cloned()) {
        return Ok(value);
    }
    let mut total: Int = squares_r(d - 1, n)?;
    let mut x: Int = Int::ONE;
    loop {
        crate::timeout::check()?;
        let rest: Int = n - &x * &x;
        if is_negative(&rest) {
            break;
        }
        total += int(2) * squares_r(d - 1, &rest)?;
        x += Int::ONE;
    }
    CACHE.with(|c| {
        let mut cache = c.borrow_mut();
        if cache.len() >= SQUARES_R_CACHE {
            cache.clear();
        }
        cache.insert(key, total.clone());
    });
    Ok(total)
}

/// `squares_r(2, n)`: `4*(d1(n) - d3(n))`, `dk` the number of divisors `k`
/// modulo 4 (Jacobi).
pub fn r2(n: &Int) -> PolyResult<Int> {
    squares_r(2, n)
}

/// `squares_r(3, n)`; 0 exactly for `n = 4**a*(8*b + 7)` (Legendre).
pub fn r3(n: &Int) -> PolyResult<Int> {
    squares_r(3, n)
}

/// `squares_r(4, n)`: `8` times the sum of the divisors of `n` which 4 does
/// not divide (Jacobi).
pub fn r4(n: &Int) -> PolyResult<Int> {
    squares_r(4, n)
}

// ---------------------------------------------------------------------------
// forms over the rationals

/// `(v, u)` with `a = p**v*u` and `p` not dividing `u` (`_split`), `a != 0`.
fn split(a: &Int, p: &Int) -> (u64, Int) {
    let mut a: Int = a.clone();
    let mut v: u64 = 0;
    loop {
        let (q, r) = div_mod_floor(&a, p);
        if !r.is_zero() {
            return (v, a);
        }
        a = q;
        v += 1;
    }
}

/// The Hilbert symbol `(a, b)_p` of nonzero integers at the prime `p`, or at
/// the real place for `p = 0` (\[Serre\], Chapter III, Theorem 1).
pub fn hilbert_symbol(a: &Int, b: &Int, p: &Int) -> PolyResult<i32> {
    if a.is_zero() || b.is_zero() {
        return Err(value_error("the Hilbert symbol takes nonzero numbers".to_string()));
    }
    if p.is_zero() {
        return Ok(if is_negative(a) && is_negative(b) { -1 } else { 1 });
    }
    let (alpha, u) = split(a, p);
    let (beta, v) = split(b, p);
    if *p == int(2) {
        // (u - 1)/2 and (u**2 - 1)/8 modulo 2, for odd u
        let half = |u: &Int| u64::from(residue(u, 4) == 3);
        let eighth = |u: &Int| u64::from(matches!(residue(u, 8), 3 | 5));
        let e: u64 = half(&u) * half(&v) + (alpha % 2) * eighth(&v) + (beta % 2) * eighth(&u);
        return Ok(if e % 2 == 1 { -1 } else { 1 });
    }
    let mut result: i32 = if alpha % 2 == 1 && beta % 2 == 1 && residue(p, 4) == 3 {
        -1
    } else {
        1
    };
    if beta % 2 == 1 {
        result *= jacobi_symbol(&u, p)?;
    }
    if alpha % 2 == 1 {
        result *= jacobi_symbol(&v, p)?;
    }
    Ok(result)
}

/// Whether the nonzero integer `a` is a square in `Q_p` (the reals for `p =
/// 0`).
pub fn is_local_square(a: &Int, p: &Int) -> PolyResult<bool> {
    if a.is_zero() {
        return Err(value_error("0 is not a unit".to_string()));
    }
    if p.is_zero() {
        return Ok(!is_negative(a));
    }
    let (v, u) = split(a, p);
    if v % 2 == 1 {
        return Ok(false);
    }
    if *p == int(2) {
        return Ok(residue(&u, 8) == 1);
    }
    Ok(jacobi_symbol(&u, p)? == 1)
}

/// Whether the diagonal form with these nonzero integer coefficients has a
/// nonzero zero over `Q_p` (the reals for `p = 0`) (\[Serre\], Chapter IV,
/// Theorem 6).
pub fn is_locally_isotropic(a: &[Int], p: &Int) -> PolyResult<bool> {
    if a.iter().any(|c| c.is_zero()) {
        return Err(value_error("the coefficients must be nonzero".to_string()));
    }
    let n: usize = a.len();
    if p.is_zero() {
        return Ok(a.iter().any(is_negative) && a.iter().any(|c| !is_negative(c)));
    }
    if n <= 1 {
        return Ok(false);
    }
    let d: Int = a.iter().fold(Int::ONE, |d, c| d * c);
    if n == 2 {
        return is_local_square(&-d, p);
    }
    if n >= 5 {
        return Ok(true);
    }
    let mut e: i32 = 1;
    for i in 0..n {
        for j in i + 1..n {
            e *= hilbert_symbol(&a[i], &a[j], p)?;
        }
    }
    let minus: Int = -Int::ONE;
    if n == 3 {
        return Ok(hilbert_symbol(&minus, &-d, p)? == e);
    }
    Ok(!is_local_square(&d, p)? || e == hilbert_symbol(&minus, &minus, p)?)
}

/// `_squarefree_part`.
fn squarefree_part(n: &Int) -> Int {
    let mut result: Int = if is_negative(n) { -Int::ONE } else { Int::ONE };
    for (p, e) in factorint(&abs(n), None) {
        if e % 2 == 1 {
            result *= p;
        }
    }
    result
}

/// A place where the diagonal form with these nonzero integer coefficients
/// has no nonzero zero (`0` for the reals, a prime), or `None` when it has a
/// nonzero rational zero (Hasse–Minkowski).
pub fn anisotropic_place(coefficients: &[Int]) -> PolyResult<Option<Int>> {
    let a: Vec<Int> = coefficients.iter().map(squarefree_part).collect();
    if a.iter().any(|c| c.is_zero()) {
        return Err(value_error("the coefficients must be nonzero".to_string()));
    }
    let n: usize = a.len();
    if !is_locally_isotropic(&a, &Int::ZERO)? {
        return Ok(Some(Int::ZERO));
    }
    if n == 2 {
        let d: Int = -(&a[0] * &a[1]);
        if is_square(&d) {
            return Ok(None);
        }
        let d: Int = squarefree_part(&d);
        let largest: Option<Int> = factorint(&d, None).into_keys().filter(|p| *p > Int::ZERO).max();
        return Ok(Some(match largest {
            Some(p) if d > Int::ONE => p,
            _ => int(2),
        }));
    }
    if n >= 5 {
        return Ok(None);
    }
    let mut primes: BTreeSet<Int> = [int(2)].into_iter().collect();
    for c in &a {
        primes.extend(factorint(&abs(c), None).into_keys().filter(|p| *p > Int::ONE));
    }
    for p in primes {
        if !is_locally_isotropic(&a, &p)? {
            return Ok(Some(p));
        }
    }
    Ok(None)
}

/// Whether the diagonal form with these nonzero integer coefficients has a
/// nonzero rational zero.
pub fn is_isotropic(coefficients: &[Int]) -> PolyResult<bool> {
    Ok(anisotropic_place(coefficients)?.is_none())
}

/// A matrix of rational numbers by rows.
pub type RatMatrix = Vec<Vec<Rat>>;

/// The diagonal `d` and a matrix `T` (rows) of determinant `+-1` with
/// `T^t*G*T = diag(d)` for a symmetric rational matrix `G`: the form
/// `x^t*G*x` is `sum(d_i*w_i**2)` for `x = T*w`.
pub fn rational_diagonalization(gram: &[Vec<Rat>]) -> (Vec<Rat>, RatMatrix) {
    fn add_column(m: &mut RatMatrix, t: &mut RatMatrix, source: usize, target: usize, factor: &Rat) {
        for row in m.iter_mut() {
            let term: Rat = factor * &row[source];
            row[target] += term;
        }
        let added: Vec<Rat> = m[source].iter().map(|v| factor * v).collect();
        for (entry, term) in m[target].iter_mut().zip(added) {
            *entry += term;
        }
        for row in t.iter_mut() {
            let term: Rat = factor * &row[source];
            row[target] += term;
        }
    }

    let n: usize = gram.len();
    let mut m: RatMatrix = gram.to_vec();
    let mut t: RatMatrix = (0..n)
        .map(|i| (0..n).map(|j| if i == j { Rat::ONE } else { Rat::ZERO }).collect())
        .collect();
    for i in 0..n {
        if m[i][i].is_zero() {
            if let Some(j) = (i + 1..n).find(|&j| !m[i][j].is_zero()) {
                // x^t G x at e_i + t*e_j is t*(2*G_ij + t*G_jj), not 0 for one of t = 1, -1
                let sum: Rat = &m[i][j] + &m[i][j] + &m[j][j];
                let factor: Rat = if sum.is_zero() { -Rat::ONE } else { Rat::ONE };
                add_column(&mut m, &mut t, j, i, &factor);
            }
        }
        if m[i][i].is_zero() {
            continue;
        }
        for j in i + 1..n {
            if !m[i][j].is_zero() {
                let factor: Rat = -(&m[i][j] / &m[i][i]);
                add_column(&mut m, &mut t, i, j, &factor);
            }
        }
    }
    ((0..n).map(|i| m[i][i].clone()).collect(), t)
}

/// The integers `num*den` in the square classes of the entries
/// (`_integral_diagonal`).
fn integral_diagonal(diagonal: &[Rat]) -> Vec<Int> {
    diagonal.iter().map(|d| numer(d) * denom(d)).collect()
}

/// [`anisotropic_place`] of the form `x^t*G*x` of a symmetric rational
/// matrix; `None` (isotropic) for a degenerate one.
pub fn form_anisotropic_place(gram: &[Vec<Rat>]) -> PolyResult<Option<Int>> {
    let (diagonal, _) = rational_diagonalization(gram);
    if diagonal.iter().any(|d| d.is_zero()) {
        return Ok(None);
    }
    anisotropic_place(&integral_diagonal(&diagonal))
}

/// `None` when `x^t*G*x = m` has a rational solution (other than 0 for `m =
/// 0`), else a place where it has none.
pub fn represents_rationally(gram: &[Vec<Rat>], m: &Rat) -> PolyResult<Option<Int>> {
    if m.is_zero() {
        return form_anisotropic_place(gram);
    }
    let (diagonal, _) = rational_diagonalization(gram);
    // the kernel of a degenerate form adds nothing: its nondegenerate part has to represent m
    let mut nonzero: Vec<Rat> = diagonal.into_iter().filter(|d| !d.is_zero()).collect();
    if nonzero.is_empty() {
        return Ok(Some(Int::ZERO));
    }
    nonzero.push(-m);
    anisotropic_place(&integral_diagonal(&nonzero))
}

// ---------------------------------------------------------------------------
// x**2 - D*y**2 = N

/// One period of the continued fraction of `sqrt(D)`: the states `(P_k,
/// Q_k)`, `k = 1, ..., l`, of the complete quotients `(P_k + sqrt(D))/Q_k`
/// (`Q_l = 1`), the partial quotients `a_0, ..., a_l` and the position of
/// each state (`_PrincipalCycle`).
#[derive(Debug)]
struct PrincipalCycle {
    root: Int,
    quotients: Vec<Int>,
    states: Vec<Vector2>,
    length: usize,
    position: HashMap<Vector2, usize>,
}

impl PrincipalCycle {
    fn new(d: &Int) -> PolyResult<PrincipalCycle> {
        let s: Int = isqrt(d);
        let mut quotients: Vec<Int> = vec![s.clone()];
        let mut states: Vec<Vector2> = Vec::new();
        let (mut p, mut q): (Int, Int) = (s.clone(), d - &s * &s);
        loop {
            crate::timeout::check()?;
            states.push((p.clone(), q.clone()));
            let a: Int = div_floor(&(&p + &s), &q);
            let last: bool = q.is_one();
            p = &a * &q - p;
            quotients.push(a);
            if last {
                break;
            }
            q = div_floor(&(d - &p * &p), &q);
        }
        let position: HashMap<Vector2, usize> = states.iter().cloned().zip(1..).collect();
        Ok(PrincipalCycle {
            root: s,
            quotients,
            length: states.len(),
            states,
            position,
        })
    }

    /// The partial quotient at the index `k >= 1` (periodic).
    fn quotient(&self, k: usize) -> Int {
        self.quotients[(k - 1) % self.length + 1].clone()
    }
}

/// The cycles kept by [`principal_cycle`].
const CYCLES_CACHE: usize = 8;

/// `_principal_cycle` (the last cycles are kept).
fn principal_cycle(d: &Int) -> PolyResult<Rc<PrincipalCycle>> {
    thread_local! {
        static CACHE: RefCell<Vec<(Int, Rc<PrincipalCycle>)>> = const { RefCell::new(Vec::new()) };
    }
    let known = CACHE.with(|c| {
        let mut cache = c.borrow_mut();
        let i: usize = cache.iter().position(|(key, _)| key == d)?;
        let entry = cache.remove(i);
        cache.push(entry.clone());
        Some(entry.1)
    });
    if let Some(cycle) = known {
        return Ok(cycle);
    }
    let cycle: Rc<PrincipalCycle> = Rc::new(PrincipalCycle::new(d)?);
    CACHE.with(|c| {
        let mut cache = c.borrow_mut();
        if cache.len() >= CYCLES_CACHE {
            cache.remove(0);
        }
        cache.push((d.clone(), cycle.clone()));
    });
    Ok(cycle)
}

/// The product of the matrices `((a, 1), (1, 0))` of the quotients: `(A_i,
/// A_(i-1), B_i, B_(i-1))` for the convergents `A/B` of the partial quotients
/// `a_0, ..., a_i` (`_quotient_matrix`).
fn quotient_matrix(quotients: &[Int]) -> Matrix2 {
    match quotients {
        [] => identity(),
        [a] => [a.clone(), Int::ONE, Int::ONE, Int::ZERO],
        _ => {
            let (low, high) = quotients.split_at(quotients.len() / 2);
            matmul(&quotient_matrix(low), &quotient_matrix(high))
        }
    }
}

/// `_square_factor`.
fn square_factor(n: &Int) -> Int {
    let mut f: Int = Int::ONE;
    for (p, e) in factorint(&abs(n), None) {
        f *= p.pow((e / 2) as usize);
    }
    f
}

/// The partial quotients `a_0, ..., a_(i-1)` up to the first index `i >= 1`
/// with `|Q_i| = 1` of the continued fraction of `(z + sqrt(D))/m` (`m > 0`
/// dividing `D - z**2`), or `None` when `|Q_i| = 1` never occurs. The
/// expansion reaches a reduced state (`0 < P < sqrt(D) < P + Q`, `Q < P +
/// sqrt(D)`) after finitely many steps and is purely periodic from there;
/// `|Q_i| = 1` occurs exactly when that state is in the principal cycle, and
/// then within one period (`_first_unit_index`; the index is the number of
/// quotients).
fn first_unit_index(d: &Int, z: &Int, m: &Int, cycle: &PrincipalCycle) -> PolyResult<Option<Vec<Int>>> {
    let s: &Int = &cycle.root;
    let (mut p, mut q): (Int, Int) = (z.clone(), m.clone());
    let mut quotients: Vec<Int> = Vec::new();
    loop {
        crate::timeout::check()?;
        if !quotients.is_empty() && abs(&q).is_one() {
            return Ok(Some(quotients));
        }
        if q > Int::ZERO && p > Int::ZERO && p <= *s && q > s - &p && q <= s + &p {
            let state: Vector2 = (p, q);
            let j: usize = match cycle.position.get(&state) {
                Some(j) => *j,
                None => return Ok(None),
            };
            let steps: usize = if j < cycle.length {
                cycle.length - j
            } else {
                cycle.length
            };
            quotients.extend((0..steps).map(|t| cycle.quotient(j + t)));
            return Ok(Some(quotients));
        }
        // the floor of (P + sqrt(D))/Q; sqrt(D) is irrational
        let a: Int = if q > Int::ZERO {
            div_floor(&(&p + s), &q)
        } else {
            -div_floor(&(&p + s), &-&q) - Int::ONE
        };
        p = &a * &q - p;
        quotients.push(a);
        q = div_floor(&(d - &p * &p), &q);
    }
}

// PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_DN (D > 0 not a square, N != 0)
/// The fundamental solutions of `x**2 - D*y**2 = N` for `D > 0` not a square
/// and `N != 0`, one in each class, in the order of SymPy's `diop_DN`: every
/// solution is one of them, or its negative, times a power of the least
/// solution of `x**2 - D*y**2 = 1`. One may be the negative of SymPy's (see
/// the module documentation).
pub fn pell_fundamental_solutions(d: &Int, n: &Int) -> PolyResult<Vec<Vector2>> {
    if *d <= Int::ZERO || is_square(d) || n.is_zero() {
        return Err(value_error("D must be positive and not a square, N not 0".to_string()));
    }
    let cycle: Rc<PrincipalCycle> = principal_cycle(d)?;
    let length: usize = cycle.length;
    let square: Int = n * n;
    if Int::ONE < square && square < *d {
        let factors: BTreeMap<Int, Int> = divisors(&square_factor(n))?
            .into_iter()
            .map(|f| (div_floor(n, &(&f * &f)), f))
            .collect();
        let steps: usize = if length % 2 == 0 { length } else { 2 * length };
        // A_k**2 - D*B_k**2 = (-1)**(k + 1)*Q_(k+1)
        let found: Vec<usize> = (0..steps)
            .filter(|k| {
                let q: &Int = &cycle.states[k % length].1;
                if k % 2 == 1 {
                    factors.contains_key(q)
                } else {
                    factors.contains_key(&-q)
                }
            })
            .collect();
        let mut solutions: Vec<Vector2> = Vec::new();
        let mut quotients: Vec<Int> = vec![cycle.quotients[0].clone()];
        quotients.extend((1..=found.last().copied().unwrap_or(0)).map(|k| cycle.quotient(k)));
        let (mut matrix, mut done): (Matrix2, usize) = (identity(), 0);
        for k in found {
            crate::timeout::check()?;
            matrix = matmul(&matrix, &quotient_matrix(&quotients[done..=k]));
            done = k + 1;
            let (a, b): (&Int, &Int) = (&matrix[0], &matrix[2]);
            let f: &Int = factors
                .get(&(a * a - d * b * b))
                .ok_or_else(|| arithmetic_error("a wrong convergent".to_string()))?;
            solutions.push((f * a, f * b));
        }
        return Ok(solutions);
    }
    if abs(n).is_one() {
        let [g, _, b, _] = quotient_matrix(&cycle.quotients[..length]);
        if length % 2 == 0 {
            return Ok(if n.is_one() { vec![(g, b)] } else { Vec::new() });
        }
        if is_negative(n) {
            return Ok(vec![(g, b)]);
        }
        return Ok(vec![(&g * &g + d * &b * &b, int(2) * g * b)]);
    }
    let mut result: Vec<Vector2> = Vec::new();
    for f in divisors(&square_factor(n))? {
        let m: Int = div_floor(n, &(&f * &f));
        let am: Int = abs(&m);
        let half: Int = div_floor(&am, &int(2));
        for root in sqrt_mod_all(d, &am)? {
            let mut z: Int = mod_floor(&root, &am);
            if z > half {
                z -= &am;
            }
            let quotients: Vec<Int> = match first_unit_index(d, &z, &am, &cycle)? {
                Some(quotients) => quotients,
                None => continue,
            };
            let [a, _, b, _] = quotient_matrix(&quotients);
            let g: Int = &am * a - z * &b;
            if &g * &g - d * &b * &b == m {
                result.push((&f * g, &f * b));
            } else if let Some((u, v)) = pell_fundamental_solutions(d, &-Int::ONE)?.first() {
                result.push((&f * (&g * u + &b * d * v), &f * (&g * v + &b * u)));
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn form(a: i64, b: i64, c: i64) -> BinaryQuadraticForm {
        BinaryQuadraticForm::new(int(a), int(b), int(c))
    }

    fn pairs(v: &[(i64, i64)]) -> Vec<Vector2> {
        v.iter().map(|(a, b)| (int(*a), int(*b))).collect()
    }

    #[test]
    fn forms() {
        assert_eq!(form(7, 23, 19).reduced().unwrap(), form(1, 1, 1));
        assert_eq!(form(1, 4, -1).rho().unwrap(), (form(-1, 4, 1), [0, -1, 1, -4].map(int)));
        assert_eq!(form(1, 4, -1).cycle().unwrap(), vec![form(1, 4, -1), form(-1, 4, 1)]);
        let (f, g) = (form(2, 1, 3), form(3, 5, 4));
        assert!(f.equivalence(&form(2, -1, 3)).unwrap().is_none());
        assert_eq!(f.equivalence(&g).unwrap(), Some([0, 1, -1, -1].map(int)));
        assert_eq!(form(1, 0, -2).fundamental_automorph().unwrap(), [3, 4, 2, 3].map(int));
        assert_eq!(form(1, 0, 1).automorphs().unwrap().len(), 4);
        assert_eq!(form(1, 1, 1).representations(&int(7)).unwrap().points.len(), 12);
        let r: Representations = form(1, 0, -2).representations(&int(7)).unwrap();
        assert_eq!(r.points, pairs(&[(3, -1), (3, 1)]));
        let near: BTreeSet<Vector2> = form(1, 0, -2).representations(&int(-1)).unwrap().within(&int(20));
        assert_eq!(near.len(), 8);
    }

    #[test]
    fn class_numbers() {
        let h: Vec<usize> = [-3, -4, -15, -20, -23, -47, -163, 12, 229]
            .iter()
            .map(|d| class_number(&int(*d), false).unwrap())
            .collect();
        assert_eq!(h, vec![1, 1, 2, 2, 3, 5, 1, 1, 3]);
        assert_eq!(class_number(&int(12), true).unwrap(), 2);
        assert_eq!(hurwitz_class_number(&int(12)).unwrap(), rat(4, 3));
        assert_eq!(fundamental_pell4(&int(5), 1).unwrap(), (int(3), int(1)));
        assert_eq!(fundamental_pell4(&int(5), -1).unwrap(), (int(1), int(1)));
        let k: Vec<i32> = (1..8).map(|n| kronecker_symbol(&int(-4), &int(n)).unwrap()).collect();
        assert_eq!(k, vec![1, 0, -1, 0, 1, 0, -1]);
        assert_eq!(kronecker_symbol(&int(5), &int(2)).unwrap(), -1);
    }

    #[test]
    fn gauss_and_jacobi() {
        // r3(n) = 12*(H(4*n) - 2*H(n)), and r4, r8 by the recursion
        for n in 1..60 {
            let h = |m: i64| hurwitz_class_number(&int(m)).unwrap();
            let gauss: Rat = rat(12, 1) * (h(4 * n) - rat(2, 1) * h(n));
            assert_eq!(rat_from_int(&r3(&int(n)).unwrap()), gauss, "{}", n);
            for d in [4, 8] {
                assert_eq!(squares_r(d, &int(n)).unwrap(), squares_r_recursive(d, &int(n)).unwrap());
            }
        }
    }

    #[test]
    fn local_conditions() {
        let place = |v: &[i64]| anisotropic_place(&v.iter().map(|c| int(*c)).collect::<Vec<Int>>()).unwrap();
        assert_eq!(place(&[1, 1, -3]), Some(int(2)));
        assert_eq!(place(&[1, 1, -2]), None);
        assert_eq!(place(&[1, 1, 1, 1]), Some(int(0)));
        assert_eq!(place(&[1, 1, -3, -3]), Some(int(2)));
        assert_eq!(place(&[1, 2, 3, -5, 7]), None);
        assert_eq!(hilbert_symbol(&int(-1), &int(-1), &int(2)).unwrap(), -1);
        assert_eq!(hilbert_symbol(&int(2), &int(3), &int(3)).unwrap(), -1);
        assert_eq!(hilbert_symbol(&int(3), &int(3), &int(3)).unwrap(), -1);
        let (d, _) = rational_diagonalization(&[vec![rat(0, 1), rat(1, 1)], vec![rat(1, 1), rat(0, 1)]]);
        assert_eq!(d, vec![rat(2, 1), rat(-1, 2)]);
    }

    #[test]
    fn pell() {
        let solutions = |d: i64, n: i64| pell_fundamental_solutions(&int(d), &int(n)).unwrap();
        assert_eq!(solutions(13, -4), pairs(&[(3, 1), (393, 109), (36, 10)]));
        assert_eq!(solutions(61, 1), pairs(&[(1766319049, 226153980)]));
        assert_eq!(solutions(10_000_000_019, -3003), pairs(&[]));
    }
}
