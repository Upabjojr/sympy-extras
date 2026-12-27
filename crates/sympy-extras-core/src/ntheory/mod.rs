//! Port of `sympy_extras.ntheory`: primality, prime generation, integer
//! factorisation, divisors, squares, square roots modulo an integer and
//! quadratic forms.

pub mod factor_;
pub mod generate;
pub mod primetest;
pub mod quadratic_forms;
pub mod residue_ntheory;

pub use factor_::{
    divisors, factorint, find_carmichael_numbers_in_range, find_first_n_carmichaels, is_carmichael, perfect_power,
    pollard_brent,
};
pub use generate::{nextprime, prevprime, primerange};
pub use primetest::{is_square, isprime, jacobi_symbol};
pub use residue_ntheory::{sqrt_mod, sqrt_mod_all};
