//! `sympy_extras._timeout`: [`attempt`] runs a computation and gives up
//! on the errors the Python gives up on (`NotImplementedError`,
//! `ValueError`, `TypeError`, `RecursionError`, the polynomial errors and
//! `ArithmeticError`, here every [`PolyError`] but `Index` and
//! `TimeLimit`), returning `None`; [`attempt_within`] does so within a
//! time limit too (`attempt(f, seconds)`).
//!
//! The limits are cooperative: a computation which may run long calls
//! [`check`] in its loops (the lifting of the cylindrical algebraic
//! decomposition, its projection), which fails with
//! [`PolyError::TimeLimit`] once a limit in force has expired. As in the
//! Python an enclosing limit which expires is not the time of the inner
//! computation being up: its error goes on to the `attempt` which set it.
//! The limits are multiplied by the `time_scale` of the settings. The rest
//! of the Python module prepares SymPy, which the Rust code does not use.
//!
//! The seconds of a limit are those of [`clock`]: the time of the monotonic
//! clock less the time the thread was kept waiting for a processor by the
//! other processes of the machine (on Linux, where the scheduler says it;
//! elsewhere the wall clock), so that a computation gets the same time on
//! a loaded machine as on a free one (the answer changed with the load).

use std::cell::{Cell, RefCell};
use std::time::Instant;

use crate::error::{PolyError, PolyResult};

thread_local! {
    /// The deadlines in force (instants of [`clock`]), the outermost first.
    static DEADLINES: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
    /// The origin of [`clock`] in this thread.
    static ORIGIN: Instant = Instant::now();
    /// The schedule statistics of this thread, opened once, with the run
    /// delay read at the origin; `None` where the system does not say.
    static SCHEDSTAT: RefCell<Option<(std::fs::File, f64)>> = RefCell::new(open_schedstat());
    /// The last time waited read (kept when the system stops saying).
    static LAST_WAITED: Cell<f64> = const { Cell::new(0.0) };
}

fn read_run_delay(file: &std::fs::File) -> Option<f64> {
    use std::os::unix::fs::FileExt;
    let mut buffer: [u8; 96] = [0; 96];
    let read: usize = file.read_at(&mut buffer, 0).ok()?;
    let text: &str = std::str::from_utf8(&buffer[..read]).ok()?;
    let nanoseconds: u64 = text.split_whitespace().nth(1)?.parse().ok()?;
    Some(nanoseconds as f64 / 1e9)
}

fn open_schedstat() -> Option<(std::fs::File, f64)> {
    let file = std::fs::File::open("/proc/thread-self/schedstat").ok()?;
    let start: f64 = read_run_delay(&file)?;
    Some((file, start))
}

/// The seconds this thread has waited for a processor since the origin of
/// [`clock`] (the second field of `/proc/thread-self/schedstat`: the time
/// spent runnable on a run queue, which a thread asleep is not); the last
/// value read where the system does not say (`_waited`).
fn waited() -> f64 {
    let read: Option<f64> = SCHEDSTAT.with(|s| {
        s.borrow()
            .as_ref()
            .and_then(|(file, start)| read_run_delay(file).map(|v| v - start))
    });
    match read {
        Some(v) => {
            LAST_WAITED.with(|l| l.set(v));
            v
        }
        None => LAST_WAITED.with(|l| l.get()),
    }
}

fn monotonic() -> f64 {
    ORIGIN.with(|o| o.elapsed().as_secs_f64())
}

/// The clock of the time limits, in seconds: the monotonic time less the
/// time this thread was kept waiting for a processor (`clock`).
pub fn clock() -> f64 {
    monotonic() - waited()
}

/// Whether a deadline in force has passed: on the monotonic clock first,
/// which is never behind [`clock`], so that the statistics are read only
/// near a deadline.
fn expired(deadlines: &[f64]) -> bool {
    let Some(first) = deadlines.iter().copied().reduce(f64::min) else {
        return false;
    };
    if monotonic() < first {
        return false;
    }
    let now: f64 = clock();
    deadlines.iter().any(|t| now >= *t)
}

/// `TimeLimitExceeded` when a limit in force has expired (the check of
/// the Python's alarm).
pub fn check() -> PolyResult<()> {
    if DEADLINES.with(|d| expired(&d.borrow())) {
        return Err(PolyError::TimeLimit("the time limit was exceeded".to_string()));
    }
    Ok(())
}

/// The seconds left of the innermost limit in force, in the units of the
/// settings (divided by `time_scale`; a little rather than nothing once
/// it has expired), `None` without a limit (`remaining_time`).
pub fn remaining_time() -> Option<f64> {
    let end: f64 = DEADLINES.with(|d| d.borrow().last().copied())?;
    let left: f64 = (end - clock()).max(1e-6);
    Some(left / crate::settings::settings().time_scale)
}

/// The payload of the unwinding of [`check_infallible`].
struct TimeLimitUnwind;

/// [`check`] for the routines which cannot fail (the dense resultants):
/// the expiry unwinds to the [`attempt_within`] which set the limit, as
/// the Python's alarm interrupts any computation. `resume_unwind` runs no
/// panic hook; nothing is printed.
pub fn check_infallible() {
    let any_deadline: bool = DEADLINES.with(|d| !d.borrow().is_empty());
    if any_deadline && check().is_err() {
        std::panic::resume_unwind(Box::new(TimeLimitUnwind));
    }
}

/// The errors Python's `attempt` takes as giving up; a part of the port
/// which is missing (`not_ported`) is no Python error and goes through, so
/// that it is reported instead of a different answer.
fn gives_up(e: &PolyError) -> bool {
    if let PolyError::NotImplemented(m) = e {
        if m.starts_with(crate::error::NOT_PORTED_PREFIX) {
            return false;
        }
    }
    // Python's attempt gives up on NotImplementedError, ValueError,
    // TypeError, RecursionError, ArithmeticError and the polynomial errors;
    // an IndexError or a PoleError (a BaseCoreError) goes on
    !matches!(e, PolyError::Index(_) | PolyError::TimeLimit(_) | PolyError::Pole(_))
}

/// The value of `f()`, or `None` when it gives up (`attempt` without a
/// time limit).
pub fn attempt<T>(f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    match f() {
        Ok(v) => Ok(Some(v)),
        Err(e) if gives_up(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The value of `f()` computed within `seconds` (scaled by the settings'
/// `time_scale`), or `None` when the time is up or it gives up
/// (`attempt(f, seconds)`); `seconds` `None` is no limit.
pub fn attempt_within<T>(seconds: Option<f64>, f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    attempt_or_expire(seconds, f, || {})
}

/// [`attempt_within`] which calls `on_expiry` when the time of `f` itself
/// was up, before `None` is returned: for the caller which must tell a
/// computation it did not finish from one which gave up (the cases of an
/// integral: a cell whose step was cut is taken up again, one whose method
/// has nothing is not) (`attempt(f, seconds, on_expiry=...)`).
pub fn attempt_or_expire<T>(
    seconds: Option<f64>,
    f: impl FnOnce() -> PolyResult<T>,
    on_expiry: impl FnOnce(),
) -> PolyResult<Option<T>> {
    let Some(s) = seconds else { return attempt(f) };
    let scaled: f64 = (s * crate::settings::settings().time_scale).max(0.0);
    let deadline: f64 = clock() + scaled;
    let depth: usize = DEADLINES.with(|d| {
        let mut d = d.borrow_mut();
        d.push(deadline);
        d.len() - 1
    });
    let result: PolyResult<T> = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(payload) if payload.is::<TimeLimitUnwind>() => {
            Err(PolyError::TimeLimit("the time limit was exceeded".to_string()))
        }
        Err(payload) => {
            DEADLINES.with(|d| d.borrow_mut().truncate(depth));
            std::panic::resume_unwind(payload)
        }
    };
    let enclosing_expired: bool = DEADLINES.with(|d| {
        let mut d = d.borrow_mut();
        d.truncate(depth);
        expired(&d)
    });
    match result {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::TimeLimit(m)) => {
            if !enclosing_expired && clock() >= deadline {
                on_expiry();
                Ok(None)
            } else {
                Err(PolyError::TimeLimit(m))
            }
        }
        Err(e) if gives_up(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The value of `f()` within `seconds` (no limit for `None` or a value which
/// is not positive): `None` when that time is up, the errors of `f` as they
/// are, the expiry of an enclosing limit too (the `with time_limit(...) as
/// deadline` of the Python, `TimeLimitExceeded.expired(deadline)`).
pub fn within_time_limit<T>(seconds: Option<f64>, f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    let limit: Option<f64> = seconds.filter(|s| *s > 0.0);
    let found: Option<PolyResult<T>> = attempt_within(limit, || match f() {
        Err(PolyError::TimeLimit(message)) => Err(PolyError::TimeLimit(message)),
        other => Ok(other),
    })?;
    match found {
        None => Ok(None),
        Some(result) => result.map(Some),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gives_up() {
        assert_eq!(attempt(|| Ok(3)).unwrap(), Some(3));
        let failed: PolyResult<i32> = Err(PolyError::ZeroDivision("1/0".to_string()));
        assert_eq!(attempt(|| failed).unwrap(), None);
        let index: PolyResult<i32> = Err(PolyError::Index("out".to_string()));
        assert!(attempt(|| index).is_err());
    }

    #[test]
    fn clock_runs() {
        // the clock of the limits is not ahead of the monotonic time and goes on (the run delay is
        // accounted at the switches of the scheduler: a hair back is allowed)
        let started: f64 = clock();
        let mut spin: u64 = 0;
        for i in 0..2_000_000u64 {
            spin = spin.wrapping_add(i * i);
        }
        assert!(spin > 0);
        let later: f64 = clock();
        assert!(later >= started - 0.05);
        assert!(later <= monotonic() + 1e-9);
    }

    #[test]
    fn time_limits() {
        let slow = || -> PolyResult<i32> {
            loop {
                check()?;
            }
        };
        assert_eq!(attempt_within(Some(0.05), slow).unwrap(), None);
        // the inner limit expires first: the outer computation goes on
        let outer = attempt_within(Some(5.0), || Ok((attempt_within(Some(0.05), slow)?, "went on"))).unwrap();
        assert_eq!(outer, Some((None, "went on")));
        // an expiry inside a routine which cannot fail unwinds to the attempt
        let infallible = || -> PolyResult<i32> {
            loop {
                check_infallible();
            }
        };
        assert_eq!(attempt_within(Some(0.05), infallible).unwrap(), None);
        // the outer limit expires: the inner attempt does not swallow it
        let inner_long = attempt_within(Some(0.05), || attempt_within(Some(5.0), slow)).unwrap();
        assert_eq!(inner_long, None);
    }

    #[test]
    fn expiry_told_from_giving_up() {
        let slow = || -> PolyResult<i32> {
            loop {
                check()?;
            }
        };
        let failed = || -> PolyResult<i32> { Err(PolyError::ZeroDivision("1/0".to_string())) };
        let cuts: Cell<usize> = Cell::new(0);
        let cut = || cuts.set(cuts.get() + 1);
        assert_eq!(attempt_or_expire(Some(5.0), failed, cut).unwrap(), None);
        assert_eq!(attempt_or_expire(Some(5.0), || Ok(3), cut).unwrap(), Some(3));
        assert_eq!(cuts.get(), 0);
        assert_eq!(attempt_or_expire(Some(0.05), slow, cut).unwrap(), None);
        assert_eq!(cuts.get(), 1);
        // the time of the enclosing limit is not that of the inner computation
        let inner = attempt_within(Some(0.05), || attempt_or_expire(Some(5.0), slow, cut)).unwrap();
        assert_eq!((inner, cuts.get()), (None, 1));
    }
}
