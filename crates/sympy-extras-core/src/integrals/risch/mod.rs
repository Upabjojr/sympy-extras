//! The Risch algorithm, ported from `sympy_extras.integrals.risch`.

pub mod algebraic;
pub mod algebraic_exponential;
pub mod algebraic_primitive;
pub mod algebraic_solutions;
pub mod arcs;
pub mod cancellation;
pub mod cde;
pub mod constants;
pub mod hyperbolic;
pub mod logderivative;
pub mod nonlinear;
pub mod parametric;
pub mod polymatrix;
pub mod prde;
pub mod radical_tower;
pub mod rationaltools;
pub mod ratsols;
pub mod rde;
pub mod riccati;
#[allow(clippy::module_inception)]
pub mod risch;
pub mod specials;
pub mod tower;
