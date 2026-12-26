//! Exact integers and rational numbers of a large index: products by binary
//! splitting, Fibonacci numbers by doubling, harmonic numbers, Bernoulli and
//! Euler numbers from their values by Euler's product (rounded to the
//! integer which they are), partitions and the number of primes.
//!
//! Python leaves these to `math.factorial`, `math.comb` and mpmath's
//! `bernfrac` and `eulernum`, which are fast; a loop over the index is not.
//! A result which would not fit in the memory ([`check_result`]) is refused.
//!
//! References
//! ==========
//!
//! 1. B. C. Kellner, *Computing Bernoulli numbers quickly*, 2002 (the
//!    numerator from the zeta function and von Staudt's denominator).
//! 2. R. P. Brent, D. Harvey, *Fast computation of Bernoulli, tangent and
//!    secant numbers*, Springer Proceedings in Mathematics & Statistics 50
//!    (2013), 127-142.
//! 3. M. Deléglise, J. Rivat, *Computing pi(x): the Meissel, Lehmer,
//!    Lagarias, Miller, Odlyzko method*, Mathematics of Computation 65
//!    (1996), 235-245 (the sieve over the values of `floor(n/k)` is the
//!    elementary form).

use crate::core::evalf::{real_int, Real};
use crate::error::{not_ported, PolyResult};
use crate::numbers::{rat_from_parts, Int, Rat};

/// The most bits of a result which is computed: 256 MB.
const LARGEST_RESULT: f64 = 2147483648.0;

/// Refuses a number of about `bits` bits, which would exhaust the memory.
pub fn check_result(bits: f64, what: &str) -> PolyResult<()> {
    if bits > LARGEST_RESULT {
        return Err(not_ported(&format!("{} (a number of about {:.1e} bits)", what, bits)));
    }
    Ok(())
}

/// `product(first + step*k, k < count)` by binary splitting.
fn product(first: u64, step: u64, count: u64) -> Int {
    if count <= 16 {
        return (0..count).fold(Int::ONE, |p, k| p * Int::from(first + step * k));
    }
    crate::timeout::check_infallible();
    let half: u64 = count / 2;
    product(first, step, half) * product(first + step * half, step, count - half)
}

/// The binary logarithm of `n!`.
pub fn log2_factorial(n: f64) -> f64 {
    if n < 2.0 {
        return 0.0;
    }
    (n * (n.ln() - 1.0) + 0.5 * (2.0 * std::f64::consts::PI * n).ln() + 1.0 / (12.0 * n)) / std::f64::consts::LN_2
}

/// `n!`.
pub fn factorial(n: u64) -> PolyResult<Int> {
    check_result(log2_factorial(n as f64), "a factorial of a huge integer")?;
    Ok(product(1, 1, n))
}

/// `3*5*...*(2*k - 1)`.
pub fn odd_product(k: u64) -> PolyResult<Int> {
    check_result(log2_factorial(k as f64) + k as f64, "gamma of a huge half-integer")?;
    Ok(product(1, 2, k))
}

/// The binomial coefficient of two nonnegative integers.
pub fn comb(n: &Int, k: u64) -> PolyResult<Int> {
    let length: f64 = crate::numbers::bits(n) as f64;
    let size: f64 = (k as f64) * length - log2_factorial(k as f64);
    check_result(
        size.min(match u64::try_from(n) {
            Ok(n) => n as f64,
            Err(_) => f64::INFINITY,
        }),
        "a binomial coefficient of huge integers",
    )?;
    Ok(match u64::try_from(n) {
        Ok(n) if k <= n => product(n - k + 1, 1, k) / product(1, 1, k),
        Ok(_) => Int::ZERO,
        Err(_) => {
            // (k is small)
            let mut result: Int = Int::ONE;
            for i in 0..k {
                result = result * (n - Int::from(i)) / Int::from(i + 1);
            }
            result
        }
    })
}

/// The Fibonacci number `F_n` by doubling: `F_2k = F_k*(2*F_(k+1) - F_k)`,
/// `F_(2k+1) = F_k**2 + F_(k+1)**2`.
pub fn fibonacci(n: u64) -> PolyResult<Int> {
    check_result(0.6943 * n as f64, "a Fibonacci number of a huge index")?;
    let (mut a, mut b): (Int, Int) = (Int::ZERO, Int::ONE);
    for shift in (0..64 - n.leading_zeros()).rev() {
        crate::timeout::check_infallible();
        let doubled: Int = &a * (Int::from(2) * &b - &a);
        let next: Int = &a * &a + &b * &b;
        if (n >> shift) & 1 == 1 {
            b = doubled + &next;
            a = next;
        } else {
            a = doubled;
            b = next;
        }
    }
    Ok(a)
}

/// `sum(1/j**order, j = first, ..., first + count - 1)` as a quotient.
fn reciprocal_sum(first: u64, count: u64, order: usize) -> (Int, Int) {
    if count == 1 {
        return (Int::ONE, Int::from(first).pow(order));
    }
    crate::timeout::check_infallible();
    let half: u64 = count / 2;
    let (p, q) = reciprocal_sum(first, half, order);
    let (r, s) = reciprocal_sum(first + half, count - half, order);
    (p * &s + r * &q, q * s)
}

/// The generalized harmonic number `sum(1/j**order, j = 1, ..., n)`.
pub fn harmonic(n: u64, order: u64) -> PolyResult<Rat> {
    if n == 0 {
        return Ok(Rat::ZERO);
    }
    check_result(4.0 * order as f64 * log2_factorial(n as f64), "a huge harmonic number")?;
    let (p, q) = reciprocal_sum(1, n, order as usize);
    Ok(rat_from_parts(p, q))
}

fn primes_up_to(n: usize) -> Vec<u64> {
    let mut composite: Vec<bool> = vec![false; n + 1];
    let mut primes: Vec<u64> = Vec::new();
    for p in 2..=n {
        if composite[p] {
            continue;
        }
        primes.push(p as u64);
        let mut m: usize = p * p;
        while m <= n {
            composite[m] = true;
            m += p;
        }
    }
    primes
}

/// The nearest integer.
fn rounded(x: &Real) -> Int {
    x.round().to_int().value()
}

/// `product(1/(1 - character(p)*p**(-s)))` over the primes, to `prec` bits.
fn euler_product(s: u64, prec: usize, character: &dyn Fn(u64) -> i64) -> Real {
    let one: Real = real_int(&Int::ONE, prec);
    let last: f64 = (prec as f64 / s as f64).exp2().min(1.0e9);
    let mut below: Real = one.clone();
    for p in primes_up_to(last as usize + 2) {
        crate::timeout::check_infallible();
        let sign: i64 = character(p);
        if sign == 0 {
            continue;
        }
        let size: f64 = s as f64 * (p as f64).log2();
        if size > prec as f64 + 4.0 {
            break;
        }
        // (the bits of the power which matter)
        let enough: usize = (prec as f64 - size) as usize + 32;
        let inverse: Real = real_int(&Int::ONE, enough) / real_int(&Int::from(p), enough).powi(Int::from(s));
        let term: Real = &below * &inverse;
        below = if sign > 0 { below - term } else { below + term };
        below = below.with_precision(prec).value();
    }
    one / below
}

/// The denominator of `B_m` for an even `m` (von Staudt and Clausen): the
/// product of the primes `p` with `p - 1` a divisor of `m`.
fn bernoulli_denominator(m: u64) -> Int {
    let mut result: Int = Int::ONE;
    let mut use_divisor = |d: u64| {
        if crate::ntheory::isprime(&Int::from(d + 1)) {
            result *= Int::from(d + 1);
        }
    };
    let mut d: u64 = 1;
    while d * d <= m {
        if m % d == 0 {
            use_divisor(d);
            if d * d != m {
                use_divisor(m / d);
            }
        }
        d += 1;
    }
    result
}

/// `B_m` of an even `m >= 2` alone: `|B_m| = 2*m!/(2*pi)**m*zeta(m)` with a
/// known denominator, rounded to the numerator.
pub fn bernoulli(m: u64) -> PolyResult<Rat> {
    if m < 64 {
        return Ok(bernoulli_table(m as usize).swap_remove(m as usize));
    }
    let denominator: Int = bernoulli_denominator(m);
    let size: f64 = 1.0 + log2_factorial(m as f64) - m as f64 * (2.0 * std::f64::consts::PI).log2()
        + crate::numbers::bits(&denominator) as f64;
    check_result(8.0 * size, "a Bernoulli number of a huge index")?;
    let prec: usize = size.max(0.0) as usize + 96;
    let circle: Real = (Real::pi(prec) * Real::from(2)).powi(Int::from(m));
    let top: Real = real_int(&(factorial(m)? * &denominator * Int::from(2)), prec);
    let value: Int = rounded(&(top / circle * euler_product(m, prec, &|_| 1)));
    let numerator: Int = if m % 4 == 0 { -value } else { value };
    Ok(rat_from_parts(numerator, denominator))
}

/// The Euler number `E_k` of an even `k >= 2`: `|E_k| =
/// 2**(k + 2)*k!/pi**(k + 1)*beta(k + 1)` with Dirichlet's beta function,
/// rounded.
pub fn euler(k: u64) -> PolyResult<Int> {
    if k < 64 {
        // sum(binomial(k, j)*E_j, j even) = 0
        let mut known: Vec<Int> = vec![Int::ONE];
        for n in 1..=(k / 2) {
            let mut total: Int = Int::ZERO;
            for (j, e) in known.iter().enumerate() {
                total -= comb(&Int::from(2 * n), 2 * j as u64)? * e;
            }
            known.push(total);
        }
        return Ok(known.swap_remove(k as usize / 2));
    }
    let size: f64 = (k + 2) as f64 + log2_factorial(k as f64) - (k + 1) as f64 * std::f64::consts::PI.log2();
    check_result(8.0 * size, "an Euler number of a huge index")?;
    let prec: usize = size.max(0.0) as usize + 96;
    let circle: Real = Real::pi(prec).powi(Int::from(k + 1));
    let top: Real = real_int(&(factorial(k)? << (k + 2) as usize), prec);
    let character = |p: u64| -> i64 {
        match p % 4 {
            1 => 1,
            3 => -1,
            _ => 0,
        }
    };
    let value: Int = rounded(&(top / circle * euler_product(k + 1, prec, &character)));
    Ok(if k % 4 == 0 { value } else { -value })
}

/// The Bernoulli numbers `B_0, ..., B_n` by the tangent numbers.
pub fn bernoulli_table(n: usize) -> Vec<Rat> {
    let half: usize = n / 2;
    let mut tangent: Vec<Int> = vec![Int::ONE; half + 1];
    for k in 2..=half {
        tangent[k] = &tangent[k - 1] * Int::from(k - 1);
    }
    for k in 2..=half {
        crate::timeout::check_infallible();
        for j in k..=half {
            tangent[j] = &tangent[j - 1] * Int::from(j - k) + &tangent[j] * Int::from(j - k + 2);
        }
    }
    let mut table: Vec<Rat> = vec![Rat::ZERO; n + 1];
    table[0] = Rat::ONE;
    if n >= 1 {
        table[1] = crate::numbers::rat(-1, 2);
    }
    for k in 1..=half {
        // B_2k = (-1)**(k - 1)*2k*T_k/(4**k*(4**k - 1))
        let four: Int = Int::ONE << (2 * k);
        let top: Int = &tangent[k] * Int::from(2 * k);
        table[2 * k] = rat_from_parts(if k % 2 == 1 { top } else { -top }, &four * (&four - Int::ONE));
    }
    table
}

/// The bits of the table of all the partition numbers up to `p(n)`, of
/// `3.7*sqrt(n)` bits.
fn partition_table(n: u64) -> f64 {
    2.5 * (n as f64).powf(1.5) + 200.0 * n as f64
}

/// Whether the table of [`partitions`] is small enough (`_partitions_fit`):
/// `partition(n)` above it stays unevaluated.
pub fn partitions_fit(n: u64) -> bool {
    partition_table(n) <= LARGEST_RESULT
}

/// The number of partitions of `n` by Euler's pentagonal recurrence.
pub fn partitions(n: u64) -> PolyResult<Int> {
    check_result(partition_table(n), "the partitions of a huge integer")?;
    let n: usize = n as usize;
    let mut p: Vec<Int> = Vec::with_capacity(n + 1);
    p.push(Int::ONE);
    for m in 1..=n {
        if m % 1024 == 0 {
            crate::timeout::check_infallible();
        }
        let mut total: Int = Int::ZERO;
        let mut k: usize = 1;
        loop {
            let (first, second) = (k * (3 * k - 1) / 2, k * (3 * k + 1) / 2);
            if first > m {
                break;
            }
            let odd: bool = k % 2 == 1;
            for g in [first, second] {
                if g <= m {
                    if odd {
                        total += &p[m - g];
                    } else {
                        total -= &p[m - g];
                    }
                }
            }
            k += 1;
        }
        p.push(total);
    }
    Ok(p.swap_remove(n))
}

/// The number of the primes up to `n`, by the sieve of Eratosthenes over the
/// values of `floor(n/k)` only.
pub fn primepi(n: u64) -> PolyResult<u64> {
    check_result(128.0 * 2.0 * (n as f64).sqrt(), "primepi of a huge bound")?;
    if n < 2 {
        return Ok(0);
    }
    let root: u64 = {
        let mut r: u64 = (n as f64).sqrt() as u64;
        while r * r > n {
            r -= 1;
        }
        while (r + 1) * (r + 1) <= n {
            r += 1;
        }
        r
    };
    let size: usize = root as usize;
    // small[v] counts up to v, large[k] up to n/k: what is left after the sieve by the primes below p
    let mut small: Vec<u64> = (0..=root).map(|v| v.saturating_sub(1)).collect();
    let mut large: Vec<u64> = (0..=root).map(|k| n.checked_div(k).map_or(0, |v| v - 1)).collect();
    for p in 2..=size {
        if small[p] == small[p - 1] {
            continue;
        }
        crate::timeout::check_infallible();
        let (p64, below): (u64, u64) = (p as u64, small[p - 1]);
        let square: u64 = p64 * p64;
        if square > n {
            break;
        }
        let last: usize = (n / square).min(root) as usize;
        for k in 1..=last {
            let inner: usize = k * p;
            let rest: u64 = if inner <= size {
                large[inner]
            } else {
                small[(n / inner as u64) as usize]
            };
            large[k] -= rest - below;
        }
        let mut v: usize = size;
        while v as u64 >= square {
            small[v] -= small[v / p] - below;
            v -= 1;
        }
    }
    Ok(large[1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_values() {
        assert_eq!(factorial(20).unwrap(), Int::from(2432902008176640000u64));
        assert_eq!(odd_product(5).unwrap(), Int::from(945));
        assert_eq!(comb(&Int::from(40), 17).unwrap(), Int::from(88732378800u64));
        assert_eq!(fibonacci(90).unwrap(), Int::from(2880067194370816120u64));
        assert_eq!(fibonacci(0).unwrap(), Int::ZERO);
        assert_eq!(harmonic(4, 1).unwrap(), crate::numbers::rat(25, 12));
        assert_eq!(harmonic(3, 2).unwrap(), crate::numbers::rat(49, 36));
        assert_eq!(partitions(100).unwrap(), Int::from(190569292));
        assert_eq!(primepi(1_000_000).unwrap(), 78498);
        assert_eq!(primepi(2).unwrap(), 1);
        assert_eq!(primepi(30).unwrap(), 10);
    }

    #[test]
    fn bernoulli_and_euler() {
        let table: Vec<Rat> = bernoulli_table(60);
        assert_eq!(table[12], crate::numbers::rat(-691, 2730));
        for m in (2..=60).step_by(2) {
            assert_eq!(bernoulli(m as u64).unwrap(), table[m], "B_{}", m);
        }
        assert_eq!(euler(2).unwrap(), Int::from(-1));
        assert_eq!(euler(10).unwrap(), Int::from(-50521));
        assert_eq!(euler(16).unwrap(), Int::from(19391512145i64));
    }
}
