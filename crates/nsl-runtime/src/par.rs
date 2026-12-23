//! Runs a large CPU kernel on several threads.
//!
//! Only for loops whose items are independent, so that every split gives the
//! same bits: an elementwise map, the rows of a matrix product, the slices of
//! a softmax. A sum over the split axis does not qualify, because the order of
//! its additions would depend on the number of threads.

use std::ops::Range;
use std::sync::OnceLock;

/// Starting and joining a thread costs tens of microseconds, so a thread has
/// to bring at least this much work.
const MIN_NS_PER_THREAD: usize = 100_000;

/// Threads one kernel may use: `NSL_CPU_THREADS`, or the machine's core count
/// up to 16.
fn max_threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let asked = std::env::var("NSL_CPU_THREADS").ok().and_then(|v| v.trim().parse().ok());
        match asked {
            Some(n) if n > 0 => n,
            _ => std::thread::available_parallelism().map_or(1, |n| n.get().min(16)),
        }
    })
}

/// Calls `f` on ranges that together cover `0..items`, in parallel when the
/// work is worth it. `ns_per_item` is a rough cost of one item.
pub(crate) fn split(items: usize, ns_per_item: usize, f: impl Fn(Range<usize>) + Sync) {
    let worth = items.saturating_mul(ns_per_item) / MIN_NS_PER_THREAD;
    split_into(worth.min(items).min(max_threads()), items, f);
}

/// `split` with the number of threads given.
pub(crate) fn split_into(threads: usize, items: usize, f: impl Fn(Range<usize>) + Sync) {
    if threads <= 1 {
        return f(0..items);
    }
    let start = |t: usize| items * t / threads;
    std::thread::scope(|s| {
        for t in 1..threads {
            let (f, r) = (&f, start(t)..start(t + 1));
            s.spawn(move || f(r));
        }
        f(0..start(1));
    });
}

/// A buffer that several threads read, or write at different positions.
#[derive(Clone, Copy)]
pub(crate) struct Shared<T>(pub(crate) *mut T);

// SAFETY: `at` only computes an address. Whoever dereferences it promises that
// no two threads touch the same element unless both only read it.
unsafe impl<T: Send> Send for Shared<T> {}
unsafe impl<T: Send> Sync for Shared<T> {}

impl<T> Shared<T> {
    /// # Safety
    /// `i` must be inside the buffer.
    #[inline(always)]
    pub(crate) unsafe fn at(&self, i: usize) -> *mut T {
        unsafe { self.0.add(i) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn every_item_is_visited_once_for_any_split() {
        for items in [0, 1, 5, 64, 1000] {
            for threads in [0, 1, 2, 3, 7] {
                let seen: Vec<AtomicUsize> = (0..items).map(|_| AtomicUsize::new(0)).collect();
                split_into(threads, items, |r| {
                    for i in r {
                        seen[i].fetch_add(1, Ordering::Relaxed);
                    }
                });
                assert!(seen.iter().all(|n| n.load(Ordering::Relaxed) == 1), "{items} items, {threads} threads");
            }
        }
    }

    #[test]
    fn small_work_stays_on_the_calling_thread() {
        let me = std::thread::current().id();
        split(1000, 1, |_| assert_eq!(std::thread::current().id(), me));
    }
}
