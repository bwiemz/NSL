//! Keeps large buffers a program frees for its next allocations.
//!
//! glibc maps every allocation from 32 MiB up on its own and unmaps it when it
//! is freed (`keep_freed_memory` cannot raise that), so a loop that makes and
//! drops large tensors has the kernel fault each of them in afresh, which costs
//! more than filling them does.
//!
//! A freed buffer is kept and given to the next large allocation: as it is if
//! the size matches, else resized, which glibc does by moving its pages
//! (`mremap`) rather than copying them.
//!
//! What is kept does not raise the most memory that buffers of 1 MiB and more
//! take: kept and in use together stay within what was once in use at the same
//! time, the oldest kept buffer going first. It also stays within
//! `NSL_CPU_CACHE_MB`.

use std::alloc::{Layout, alloc, alloc_zeroed, dealloc, realloc};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Smallest buffer kept: the smallest that `keep_freed_memory` leaves glibc to
/// map on its own.
const LARGE: usize = 32 << 20;

/// Smallest buffer counted against the high-water mark. Without the ones too
/// small to keep, what is kept would add to them.
const COUNTED: usize = 1 << 20;

/// Most MiB kept unless `NSL_CPU_CACHE_MB` says otherwise.
const DEFAULT_LIMIT_MB: usize = 1024;

/// Most buffers kept.
const MOST_KEPT: usize = 16;

/// Whether `CACHE` is in use: in a program, not in a shared library, whose host
/// decides about its own memory.
static ON: AtomicBool = AtomicBool::new(false);
static CACHE: Mutex<Cache> = Mutex::new(Cache::new(0));

/// Only glibc moves a large buffer's pages when it resizes it. Others may copy
/// it, which needs both buffers at once.
const RESIZES_IN_PLACE: bool = cfg!(all(target_os = "linux", target_env = "gnu"));

/// An address and the size of its layout.
type Buffer = (usize, usize);

/// What is kept, and how much the counted buffers in use take and once took.
pub(super) struct Cache {
    /// The counted buffers in use, by address, with the sizes they were given:
    /// what a caller says it frees is not taken on trust, since the buffer may
    /// be handed out again.
    used: BTreeMap<usize, usize>,
    used_bytes: usize,
    /// Oldest first.
    kept: Vec<Buffer>,
    kept_bytes: usize,
    most_used: usize,
    limit: usize,
}

impl Cache {
    const fn new(limit: usize) -> Self {
        Cache { used: BTreeMap::new(), used_bytes: 0, kept: Vec::new(), kept_bytes: 0, most_used: 0, limit }
    }

    /// Accounts for `size` bytes coming into use. Returns the kept buffer to
    /// make them from, if any, and those to release. With `exact`, only a
    /// buffer of that very size is taken. `hold` records the buffer made.
    fn acquire(&mut self, size: usize, exact: bool) -> (Option<Buffer>, Vec<Buffer>) {
        let same = self.kept.iter().rposition(|&(_, had)| had == size);
        let pick = same.or_else(|| {
            if exact || size < LARGE {
                return None;
            }
            // A buffer of a quite different size is left for an allocation
            // of its own size, if a new one fits beside it.
            let similar = |&i: &usize| self.kept[i].1 / 2 <= size && size / 2 <= self.kept[i].1;
            let distance = |&i: &usize| self.kept[i].1.abs_diff(size);
            let fits = self.used_bytes + self.kept_bytes + size <= self.most_used;
            (0..self.kept.len()).filter(similar).min_by_key(distance).or_else(|| {
                if fits { None } else { (0..self.kept.len()).min_by_key(distance) }
            })
        });
        let found = pick.map(|i| {
            let buffer = self.kept.remove(i);
            self.kept_bytes -= buffer.1;
            buffer
        });
        self.count(size);
        (found, self.evict())
    }

    /// Counts `size` bytes as in use.
    fn count(&mut self, size: usize) {
        self.used_bytes += size;
        self.most_used = self.most_used.max(self.used_bytes);
    }

    /// Records a buffer whose size is already counted.
    fn hold(&mut self, (at, size): Buffer) {
        self.used.insert(at, size);
    }

    /// Takes the buffer at `at` out of those in use, if it is one of them.
    fn drop_used(&mut self, at: usize) -> Option<Buffer> {
        let size = self.used.remove(&at)?;
        self.used_bytes -= size;
        Some((at, size))
    }

    /// Accounts for the buffer at `at` being freed. Returns the buffers to
    /// release, this one among them if it is not kept, or `None` when it did
    /// not come from here.
    fn release(&mut self, at: usize) -> Option<Vec<Buffer>> {
        let Some(buffer) = self.drop_used(at) else {
            // Two allocations would be given the same memory.
            assert!(self.kept.iter().all(|&(kept, _)| kept != at), "nsl: a tensor buffer was freed twice");
            return None;
        };
        if buffer.1 < LARGE || buffer.1 > self.limit {
            return Some(vec![buffer]);
        }
        self.kept.push(buffer);
        self.kept_bytes += buffer.1;
        Some(self.evict())
    }

    /// Removes the oldest kept buffers until what is left is within the limit
    /// and, with what is in use, within what was once in use.
    fn evict(&mut self) -> Vec<Buffer> {
        let mut out = Vec::new();
        while !self.kept.is_empty()
            && (self.kept.len() > MOST_KEPT
                || self.kept_bytes > self.limit
                || self.used_bytes + self.kept_bytes > self.most_used)
        {
            let buffer = self.kept.remove(0);
            self.kept_bytes -= buffer.1;
            out.push(buffer);
        }
        out
    }

    /// Everything kept, which is no longer kept.
    fn empty(&mut self) -> Vec<Buffer> {
        self.kept_bytes = 0;
        std::mem::take(&mut self.kept)
    }
}

/// Starts keeping large buffers, unless `NSL_CPU_CACHE_MB` is 0.
pub(super) fn keep() {
    let limit = limit_of(std::env::var("NSL_CPU_CACHE_MB").ok().as_deref());
    if limit > 0 {
        lock(&CACHE).limit = limit;
        ON.store(true, Ordering::Relaxed);
    }
}

/// Bytes kept at most, for a value of `NSL_CPU_CACHE_MB`.
fn limit_of(value: Option<&str>) -> usize {
    let mb = value.and_then(|v| v.trim().parse().ok()).unwrap_or(DEFAULT_LIMIT_MB);
    mb.saturating_mul(1 << 20)
}

/// The cache to use for a buffer of `size` bytes, if it is one to count.
#[inline]
pub(super) fn for_size(size: usize) -> Option<&'static Mutex<Cache>> {
    (size >= COUNTED && ON.load(Ordering::Relaxed)).then_some(&CACHE)
}

fn lock(cache: &Mutex<Cache>) -> MutexGuard<'_, Cache> {
    cache.lock().unwrap_or_else(PoisonError::into_inner)
}

fn layout(size: usize) -> Layout {
    Layout::from_size_align(size, 8).unwrap()
}

/// # Safety
/// The buffers are allocations nothing uses, with the sizes given.
unsafe fn free_all(buffers: Vec<Buffer>) {
    for (at, size) in buffers {
        // SAFETY: the caller's promise.
        unsafe { dealloc(at as *mut u8, layout(size)) };
    }
}

/// `size` bytes of alignment 8 from a kept buffer or from the allocator, or
/// null when there are none to be had. With `zeroed` they are all zero.
///
/// # Safety
/// `size > 0`.
pub(super) unsafe fn allocate(cache: &Mutex<Cache>, size: usize, zeroed: bool) -> *mut u8 {
    // A new zeroed buffer costs no memory until it is written to, so only a
    // buffer of the very size is worth clearing.
    let (found, unwanted) = lock(cache).acquire(size, zeroed || !RESIZES_IN_PLACE);
    let new = || {
        // SAFETY: `size > 0`.
        unsafe { if zeroed { alloc_zeroed(layout(size)) } else { alloc(layout(size)) } }
    };
    // SAFETY: a kept buffer is an allocation of the size beside it that
    // nothing uses, and it is taken out of the cache.
    unsafe {
        free_all(unwanted);
        let at = match found {
            Some((at, had)) if had == size => {
                if zeroed {
                    std::ptr::write_bytes(at as *mut u8, 0, size);
                }
                at as *mut u8
            }
            Some((at, had)) => {
                let resized = realloc(at as *mut u8, layout(had), size);
                if resized.is_null() {
                    dealloc(at as *mut u8, layout(had));
                }
                resized
            }
            None => new(),
        };
        let at = if at.is_null() {
            // Out of memory: give back all that is kept and try once more.
            let kept = lock(cache).empty();
            free_all(kept);
            new()
        } else {
            at
        };
        let mut cache = lock(cache);
        if at.is_null() {
            cache.used_bytes -= size;
        } else {
            cache.hold((at as usize, size));
        }
        at
    }
}

/// Keeps or releases a counted buffer.
///
/// # Safety
/// `at` is an allocation of `size` bytes and alignment 8 that nothing uses
/// from here on.
pub(super) unsafe fn free(cache: &Mutex<Cache>, at: *mut u8, size: usize) {
    let unwanted = lock(cache).release(at as usize);
    // SAFETY: the caller's buffer and buffers that were kept.
    unsafe {
        match unwanted {
            Some(buffers) => free_all(buffers),
            // Allocated before buffers were kept.
            None => dealloc(at, layout(size)),
        }
    }
}

/// Accounts for a buffer of `old` bytes at `from` that the allocator resized
/// to `new` bytes at `to`.
pub(super) fn resized((from, old): (*mut u8, usize), (to, new): (*mut u8, usize)) {
    if !ON.load(Ordering::Relaxed) || (old < COUNTED && new < COUNTED) {
        return;
    }
    let unwanted = {
        let mut cache = lock(&CACHE);
        cache.drop_used(from as usize);
        if new >= COUNTED {
            cache.count(new);
            cache.hold((to as usize, new));
        }
        cache.evict()
    };
    // SAFETY: buffers that were kept.
    unsafe { free_all(unwanted) };
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: usize = 1 << 20;

    fn cache() -> Cache {
        Cache::new(1024 * MB)
    }

    /// Allocates, from a kept buffer if the cache has one, under made-up
    /// addresses: the policy only compares them.
    fn take(cache: &mut Cache, next: &mut usize, size: usize) -> (Buffer, Vec<Buffer>) {
        let (found, unwanted) = cache.acquire(size, false);
        let at = found.map_or_else(
            || {
                *next += 1;
                *next
            },
            |(at, _)| at,
        );
        cache.hold((at, size));
        ((at, size), unwanted)
    }

    fn give(cache: &mut Cache, buffer: Buffer) -> Vec<Buffer> {
        cache.release(buffer.0).expect("a buffer in use")
    }

    fn within_bounds(cache: &Cache) {
        assert_eq!(cache.kept_bytes, cache.kept.iter().map(|&(_, size)| size).sum::<usize>());
        assert_eq!(cache.used_bytes, cache.used.values().sum::<usize>());
        assert!(cache.kept.iter().all(|&(_, size)| size >= LARGE));
        assert!(cache.kept_bytes <= cache.limit && cache.kept.len() <= MOST_KEPT);
        assert!(cache.kept.is_empty() || cache.used_bytes + cache.kept_bytes <= cache.most_used);
    }

    #[test]
    fn a_freed_buffer_serves_the_next_of_its_size() {
        let (mut c, mut next) = (cache(), 0);
        let (a, _) = take(&mut c, &mut next, 64 * MB);
        let (b, _) = take(&mut c, &mut next, 128 * MB);
        assert!(give(&mut c, a).is_empty() && give(&mut c, b).is_empty());
        assert_eq!(take(&mut c, &mut next, 64 * MB), (a, vec![]));
        assert_eq!(take(&mut c, &mut next, 128 * MB), (b, vec![]));
        assert_eq!(c.kept, []);
        within_bounds(&c);
    }

    /// Sizes that keep changing are served by resizing what was freed, so the
    /// cache holds one buffer for them, not one per size.
    #[test]
    fn a_similar_size_is_made_from_the_kept_buffer() {
        let (mut c, mut next) = (cache(), 0);
        let (first, _) = take(&mut c, &mut next, 100 * MB);
        assert!(give(&mut c, first).is_empty());
        for size in [101, 99, 150, 80, 200, 120] {
            let (buffer, unwanted) = take(&mut c, &mut next, size * MB);
            assert_eq!((buffer.0, unwanted), (first.0, vec![]), "{size} MB");
            assert!(give(&mut c, buffer).is_empty());
            within_bounds(&c);
        }
    }

    /// A similar size is preferred to a closer one that is quite different.
    #[test]
    fn a_similar_buffer_is_preferred_to_a_closer_one() {
        let (mut c, mut next) = (cache(), 0);
        let (small, _) = take(&mut c, &mut next, 49 * MB);
        let (large, _) = take(&mut c, &mut next, 180 * MB);
        assert!(give(&mut c, small).is_empty() && give(&mut c, large).is_empty());
        let (buffer, _) = take(&mut c, &mut next, 100 * MB);
        assert_eq!(buffer.0, large.0);
    }

    /// A much smaller request leaves a large buffer for its own size when a
    /// new one fits under the high-water mark, and takes it when none does.
    #[test]
    fn a_buffer_of_a_quite_different_size_is_taken_only_to_make_room() {
        let (mut c, mut next) = (cache(), 0);
        let (big, _) = take(&mut c, &mut next, 400 * MB);
        let (other, _) = take(&mut c, &mut next, 100 * MB);
        assert!(give(&mut c, big).is_empty() && give(&mut c, other).is_empty());
        // Both are quite different, but 40 + 500 would pass the 500 once in
        // use: the closer one is taken.
        let (a, _) = take(&mut c, &mut next, 40 * MB);
        assert_eq!(a.0, other.0);
        // 400 MB stays: 40 + 400 + 40 is within the 500.
        let (b, unwanted) = take(&mut c, &mut next, 40 * MB);
        assert_eq!((b.0, unwanted), (next, vec![]));
        assert_eq!(c.kept, [(big.0, 400 * MB)]);
        within_bounds(&c);
        // 80 + 400 + 40 is not: the large buffer is resized to it.
        let (d, unwanted) = take(&mut c, &mut next, 40 * MB);
        assert_eq!((d.0, unwanted), (big.0, vec![]));
        within_bounds(&c);
    }

    /// Buffers too small to keep push kept ones out rather than add to them.
    #[test]
    fn small_buffers_push_kept_ones_out() {
        let (mut c, mut next) = (cache(), 0);
        let (a, _) = take(&mut c, &mut next, 51 * MB);
        let (b, _) = take(&mut c, &mut next, 51 * MB);
        assert!(give(&mut c, b).is_empty());
        let (small, unwanted) = take(&mut c, &mut next, 16 * MB);
        assert_eq!((small.0, unwanted), (next, vec![b]));
        // Too small to keep: released at once.
        assert_eq!(give(&mut c, small), [small]);
        assert!(give(&mut c, a).is_empty());
        within_bounds(&c);
    }

    #[test]
    fn what_is_kept_never_raises_the_high_water_mark() {
        let (mut c, mut next) = (cache(), 0);
        let mut live: Vec<Buffer> = Vec::new();
        let mut seed = 1u64;
        for step in 0..4000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let random = (seed >> 33) as usize;
            let before = c.most_used;
            if live.len() < 6 && (live.is_empty() || random % 2 == 0) {
                // A few sizes that recur, many that do not, and some too small
                // to keep.
                let size = match random % 4 {
                    0 => 40 * MB + random % (200 * MB),
                    1 => MB + random % (30 * MB),
                    _ => (32 << (random / 4 % 4)) * MB,
                };
                let (buffer, _) = take(&mut c, &mut next, size);
                live.push(buffer);
            } else {
                let buffer = live.swap_remove(random % live.len());
                give(&mut c, buffer);
                assert_eq!(c.most_used, before, "freeing raised the mark at {step}");
            }
            let used: usize = live.iter().map(|&(_, size)| size).sum();
            assert_eq!(c.used_bytes, used, "at {step}");
            assert!(c.most_used >= used);
            within_bounds(&c);
        }
        for buffer in live {
            give(&mut c, buffer);
            within_bounds(&c);
        }
    }

    #[test]
    fn the_limit_and_the_count_bound_what_is_kept() {
        let mut c = Cache::new(100 * MB);
        let mut next = 0;
        let (a, _) = take(&mut c, &mut next, 64 * MB);
        let (b, _) = take(&mut c, &mut next, 64 * MB);
        let (huge, _) = take(&mut c, &mut next, 101 * MB);
        assert!(give(&mut c, a).is_empty());
        // Over the limit: the older one goes.
        assert_eq!(give(&mut c, b), [a]);
        // Larger than the limit: it is not kept and pushes nothing out.
        assert_eq!(give(&mut c, huge), [huge]);
        assert_eq!(c.kept, [b]);

        let mut c = cache();
        let many: Vec<Buffer> = (0..MOST_KEPT + 3).map(|_| take(&mut c, &mut next, 33 * MB).0).collect();
        let out: Vec<Buffer> = many.iter().flat_map(|&buffer| give(&mut c, buffer)).collect();
        assert_eq!(out, many[..3]);
        within_bounds(&c);
    }

    #[test]
    #[should_panic(expected = "freed twice")]
    fn freeing_a_kept_buffer_again_is_reported() {
        let (mut c, mut next) = (cache(), 0);
        let (a, _) = take(&mut c, &mut next, 64 * MB);
        let (_b, _) = take(&mut c, &mut next, 64 * MB);
        give(&mut c, a);
        c.release(a.0);
    }

    /// A buffer from before buffers were kept is not one of the cache's.
    #[test]
    fn a_buffer_from_elsewhere_is_not_kept() {
        let mut c = cache();
        assert_eq!(c.release(1), None);
        assert_eq!((c.used_bytes, c.kept_bytes), (0, 0));
    }

    #[test]
    fn the_variable_sets_the_limit() {
        assert_eq!(limit_of(None), DEFAULT_LIMIT_MB << 20);
        assert_eq!(limit_of(Some("0")), 0);
        assert_eq!(limit_of(Some(" 64 ")), 64 << 20);
        assert_eq!(limit_of(Some("lots")), DEFAULT_LIMIT_MB << 20);
    }

    /// Real memory through the cache: a buffer comes back as it was or resized
    /// with its bytes, and a zeroed request is zero.
    #[test]
    fn kept_memory_is_reused_and_cleared_when_asked() {
        let cache = Mutex::new(Cache::new(1024 * MB));
        let size = LARGE + 4096;
        // SAFETY: each buffer is used within its size and freed once.
        unsafe {
            let first = allocate(&cache, size, false);
            std::ptr::write_bytes(first, 0xAB, size);
            free(&cache, first, size);
            let again = allocate(&cache, size, false);
            assert_eq!(again, first);
            assert_eq!(*again.add(size - 1), 0xAB);
            free(&cache, again, size);

            let zeroed = allocate(&cache, size, true);
            assert!(std::slice::from_raw_parts(zeroed, size).iter().all(|&b| b == 0));
            std::ptr::write_bytes(zeroed, 0xCD, size);
            free(&cache, zeroed, size);

            let larger = allocate(&cache, size + 8 * MB, false);
            std::ptr::write_bytes(larger, 0xEF, size + 8 * MB);
            assert_eq!(lock(&cache).kept, []);
            free(&cache, larger, size + 8 * MB);
            let smaller = allocate(&cache, size, false);
            assert_eq!(*smaller.add(size - 1), 0xEF);
            free(&cache, smaller, size);
            let kept = lock(&cache).empty();
            assert_eq!(kept.len(), 1);
            free_all(kept);
        }
    }
}
