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
//! What is kept does not raise the most memory that tensor buffers take: kept
//! and in use together stay within what was once in use at the same time, the
//! oldest kept buffer going first. Buffers under 1 MiB push kept ones out too:
//! they are not recorded one by one but summed, each thread passing its part on
//! a MiB at a time and what is left when it ends (`count_small`). Those under
//! 64 bytes (a tensor's shape and strides) are not counted at all, nor is what
//! the runtime allocates by other means, such as a tensor's header. What is
//! kept also stays within `NSL_CPU_CACHE_MB`, and under a limit on the address
//! space nothing is kept.
//!
//! A zero-filled buffer is left to the allocator, whose new pages take no
//! memory until they are written to. It is not made from a kept buffer, which
//! would have to be cleared all over, nor kept when freed, and its size does
//! not count towards what was once in use. It does push kept buffers out.
//!
//! While a buffer is kept, the whole pages at its start cannot be read or
//! written, and what comes before them is filled with ones. A pass over a freed
//! tensor of this size crashed when the buffer was unmapped at once, and it
//! still does, rather than reading what the buffer holds next; a read of its
//! first elements alone gives NaN. Where buffers cannot be closed like that
//! (not unix), a program keeps none.

use std::alloc::{Layout, alloc, alloc_zeroed, dealloc, realloc};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Smallest buffer kept: the smallest that `keep_freed_memory` leaves glibc to
/// map on its own.
const LARGE: usize = 32 << 20;

/// Smallest buffer the cache records by address. Smaller ones are only summed.
const COUNTED: usize = 1 << 20;

/// Smallest buffer summed. Every tensor op makes a few below it, its result's
/// shape and strides, which hold too little to be worth the time.
const SUMMED: usize = 64;

/// Most MiB kept unless `NSL_CPU_CACHE_MB` says otherwise.
const DEFAULT_LIMIT_MB: usize = 1024;

/// Most buffers kept.
const MOST_KEPT: usize = 16;

/// Bytes at the start of a kept buffer that are closed to reads and writes. A
/// pass over a freed tensor starts here. Closing all of it would cost as much
/// again as a tenth of a pass, for each reuse.
#[cfg(unix)]
const GUARDED: usize = 1 << 20;

/// Whether `CACHE` is in use: in a program, not in a shared library, whose host
/// decides about its own memory.
static ON: AtomicBool = AtomicBool::new(false);
static CACHE: Mutex<Cache> = Mutex::new(Cache::new(0));

/// Only glibc moves a large buffer's pages when it resizes it. Others may copy
/// it, which needs both buffers at once.
const RESIZES_IN_PLACE: bool = cfg!(all(target_os = "linux", target_env = "gnu"));

/// Bytes in buffers from `SUMMED` to under `COUNTED` in use, as far as the
/// threads have said.
static SMALL: AtomicIsize = AtomicIsize::new(0);

/// What a thread has allocated, less what it has freed, in such buffers and not
/// yet added to `SMALL`. It is added when the thread ends too: a DataLoader
/// starts new threads every epoch, and what each held back would add up.
struct Unsaid(Cell<isize>);

impl Drop for Unsaid {
    fn drop(&mut self) {
        tell(self.0.get());
    }
}

thread_local! {
    static UNSAID: Unsaid = const { Unsaid(Cell::new(0)) };
}

/// An address and the size of its layout.
type Buffer = (usize, usize);

/// What is kept, and how much the buffers in use take and once took.
pub(super) struct Cache {
    /// The counted buffers in use, by address, with the sizes they were given
    /// and whether they were asked for zero-filled: what a caller says it frees
    /// is not taken on trust, since the buffer may be handed out again.
    used: BTreeMap<usize, (usize, bool)>,
    used_bytes: usize,
    /// Those of `used_bytes` asked for zero-filled.
    zeroed_bytes: usize,
    /// Buffers under `COUNTED` in use, as last told.
    small_bytes: usize,
    /// Oldest first.
    kept: Vec<Buffer>,
    kept_bytes: usize,
    /// The most that buffers not asked for zero-filled, small ones among them,
    /// took at the same time.
    most_used: usize,
    limit: usize,
}

impl Cache {
    const fn new(limit: usize) -> Self {
        Cache {
            used: BTreeMap::new(),
            used_bytes: 0,
            zeroed_bytes: 0,
            small_bytes: 0,
            kept: Vec::new(),
            kept_bytes: 0,
            most_used: 0,
            limit,
        }
    }

    /// Accounts for `size` bytes coming into use. Returns the kept buffer to
    /// make them from, if any, and those to release. None is taken for a
    /// `zeroed` request, and unless `resizes` only one of that very size.
    /// `hold` records the buffer made.
    fn acquire(&mut self, size: usize, zeroed: bool, resizes: bool) -> (Option<Buffer>, Vec<Buffer>) {
        let same = self.kept.iter().rposition(|&(_, had)| had == size && !zeroed);
        let pick = same.or_else(|| {
            if zeroed || !resizes || size < LARGE {
                return None;
            }
            // A buffer of a quite different size is left for an allocation
            // of its own size, if a new one fits beside it.
            let similar = |&i: &usize| self.kept[i].1 / 2 <= size && size / 2 <= self.kept[i].1;
            let distance = |&i: &usize| self.kept[i].1.abs_diff(size);
            let fits = self.used_bytes + self.small_bytes + self.kept_bytes + size <= self.most_used;
            (0..self.kept.len()).filter(similar).min_by_key(distance).or_else(|| {
                if fits { None } else { (0..self.kept.len()).min_by_key(distance) }
            })
        });
        let found = pick.map(|i| {
            let buffer = self.kept.remove(i);
            self.kept_bytes -= buffer.1;
            buffer
        });
        self.count(size, zeroed);
        (found, self.evict())
    }

    /// Counts `size` bytes as in use.
    fn count(&mut self, size: usize, zeroed: bool) {
        self.used_bytes += size;
        if zeroed {
            self.zeroed_bytes += size;
        }
        self.raise_most_used();
    }

    /// Takes back what `count` added.
    fn uncount(&mut self, size: usize, zeroed: bool) {
        self.used_bytes -= size;
        if zeroed {
            self.zeroed_bytes -= size;
        }
    }

    fn raise_most_used(&mut self) {
        self.most_used = self.most_used.max(self.used_bytes - self.zeroed_bytes + self.small_bytes);
    }

    /// Takes `small` bytes as what the buffers under `COUNTED` in use come to,
    /// and returns the kept buffers to release for them.
    fn settle(&mut self, small: usize) -> Vec<Buffer> {
        self.small_bytes = small;
        self.raise_most_used();
        self.evict()
    }

    /// Records a buffer whose size is already counted.
    fn hold(&mut self, (at, size): Buffer, zeroed: bool) {
        self.used.insert(at, (size, zeroed));
    }

    /// Takes the buffer at `at` out of those in use, if it is one of them, and
    /// says whether it was asked for zero-filled.
    fn drop_used(&mut self, at: usize) -> Option<(Buffer, bool)> {
        let (size, zeroed) = self.used.remove(&at)?;
        self.uncount(size, zeroed);
        Some(((at, size), zeroed))
    }

    /// Accounts for the buffer at `at` being freed. Returns the buffers to
    /// release, this one among them if it is not kept, or `None` when it did
    /// not come from here.
    fn release(&mut self, at: usize) -> Option<Vec<Buffer>> {
        let Some((buffer, zeroed)) = self.drop_used(at) else {
            // Two allocations would be given the same memory.
            assert!(self.kept.iter().all(|&(kept, _)| kept != at), "nsl: a tensor buffer was freed twice");
            return None;
        };
        if zeroed || buffer.1 < LARGE || buffer.1 > self.limit {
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
                || self.used_bytes + self.small_bytes + self.kept_bytes > self.most_used)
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

/// Starts keeping large buffers, unless `NSL_CPU_CACHE_MB` is 0, the address
/// space is limited, or `set_open` cannot close what is kept (not unix).
pub(super) fn keep() {
    let limit = limit_of(std::env::var("NSL_CPU_CACHE_MB").ok().as_deref());
    if cfg!(unix) && limit > 0 && !address_space_is_limited() {
        lock(&CACHE).limit = limit;
        ON.store(true, Ordering::Relaxed);
    }
}

/// Whether the process runs under a limit on its address space or its data
/// (`ulimit -v`, `-d`). What is kept counts against both, and an allocation the
/// cache knows nothing of would fail for it.
#[cfg(unix)]
fn address_space_is_limited() -> bool {
    [libc::RLIMIT_AS, libc::RLIMIT_DATA].into_iter().any(|resource| {
        let mut limit = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        // SAFETY: getrlimit writes the struct it is given.
        let read = unsafe { libc::getrlimit(resource, &mut limit) };
        read == 0 && limit.rlim_cur != libc::RLIM_INFINITY
    })
}

#[cfg(not(unix))]
fn address_space_is_limited() -> bool {
    false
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

/// Closes the whole pages among the first `GUARDED` bytes of a buffer to reads
/// and writes, or opens them again. Returns whether it did. On closing, what
/// comes before the first of them, a page shared with the allocator's header,
/// is filled with ones, which a float reads as NaN.
///
/// # Safety
/// The buffer is an allocation that nothing uses while it is closed.
#[cfg(unix)]
unsafe fn set_open((at, size): Buffer, open: bool) -> bool {
    // SAFETY: reads a constant of the system.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let start = at.next_multiple_of(page);
    let end = (at + size.min(GUARDED)) / page * page;
    if !open {
        // SAFETY: bytes of the caller's allocation, which nothing uses.
        unsafe { std::ptr::write_bytes(at as *mut u8, 0xFF, (start - at).min(size)) };
    }
    let access = if open { libc::PROT_READ | libc::PROT_WRITE } else { libc::PROT_NONE };
    // SAFETY: whole pages inside the caller's allocation.
    end <= start || unsafe { libc::mprotect(start as *mut libc::c_void, end - start, access) == 0 }
}

/// Nothing to do: `keep` keeps nothing where buffers cannot be closed.
#[cfg(not(unix))]
unsafe fn set_open(_: Buffer, _: bool) -> bool {
    true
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
        // SAFETY: the caller's promise. The allocator may write into what it is
        // given back, so it is opened first; if that fails it is leaked.
        unsafe {
            if size < LARGE || set_open((at, size), true) {
                dealloc(at as *mut u8, layout(size));
            }
        }
    }
}

/// What `allocate` returns, and if that is null what it returns once nothing is
/// kept. For allocations the cache does not make itself.
pub(super) fn retrying(allocate: impl Fn() -> *mut u8) -> *mut u8 {
    or_released(&CACHE, allocate)
}

fn or_released(cache: &Mutex<Cache>, allocate: impl Fn() -> *mut u8) -> *mut u8 {
    let at = allocate();
    if !at.is_null() {
        return at;
    }
    let kept = lock(cache).empty();
    // SAFETY: buffers that were kept.
    unsafe { free_all(kept) };
    allocate()
}

/// Counts `bytes` more, negative for fewer, in a buffer under `COUNTED`. Once a
/// thread has a MiB of them to tell, what is kept makes room for them.
#[inline]
pub(super) fn count_small(bytes: isize) {
    if bytes.unsigned_abs() < SUMMED || !ON.load(Ordering::Relaxed) {
        return;
    }
    let due = UNSAID.try_with(|Unsaid(unsaid)| {
        unsaid.set(unsaid.get() + bytes);
        if unsaid.get().unsigned_abs() < COUNTED { 0 } else { unsaid.replace(0) }
    });
    // An ending thread may free a buffer after it has handed its part on.
    let due = due.unwrap_or(bytes);
    if due != 0 {
        tell(due);
    }
}

#[cold]
#[inline(never)]
fn tell(unsaid: isize) {
    SMALL.fetch_add(unsaid, Ordering::Relaxed);
    let unwanted = {
        let mut cache = lock(&CACHE);
        // Buffers freed here but never counted can take the sum below zero.
        cache.settle(SMALL.load(Ordering::Relaxed).max(0) as usize)
    };
    // SAFETY: buffers that were kept.
    unsafe { free_all(unwanted) };
}

/// `size` bytes of alignment 8 from a kept buffer or from the allocator, or
/// null when there are none to be had. With `zeroed` they are all zero.
///
/// # Safety
/// `size > 0`.
pub(super) unsafe fn allocate(cache: &Mutex<Cache>, size: usize, zeroed: bool) -> *mut u8 {
    let (found, unwanted) = lock(cache).acquire(size, zeroed, RESIZES_IN_PLACE);
    let new = || {
        // SAFETY: `size > 0`.
        let p = unsafe { if zeroed { alloc_zeroed(layout(size)) } else { alloc(layout(size)) } };
        #[cfg(target_os = "linux")]
        if zeroed && !p.is_null() && size >= LARGE {
            // Prevent Linux Transparent Huge Pages (`always`) from backing sparse
            // zero-filled tensors (e.g. one_hot / eye) with 2 MiB huge pages on
            // first write, which would fault the entire buffer into RSS.
            let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
            let start = (p as usize).next_multiple_of(page);
            let end = ((p as usize) + size) / page * page;
            if end > start {
                unsafe {
                    libc::madvise(
                        start as *mut libc::c_void,
                        end - start,
                        libc::MADV_NOHUGEPAGE,
                    );
                }
            }
        }
        p
    };
    // SAFETY: a kept buffer is an allocation of the size beside it that
    // nothing uses, and it is taken out of the cache.
    unsafe {
        free_all(unwanted);
        // A buffer that cannot be opened again is leaked.
        let found = found.filter(|&buffer| set_open(buffer, true));
        let at = match found {
            Some((at, had)) if had == size => at as *mut u8,
            Some((at, had)) => {
                let resized = realloc(at as *mut u8, layout(had), size);
                if resized.is_null() {
                    dealloc(at as *mut u8, layout(had));
                }
                resized
            }
            None => std::ptr::null_mut(),
        };
        let at = if at.is_null() { or_released(cache, new) } else { at };
        let mut cache = lock(cache);
        if at.is_null() {
            cache.uncount(size, zeroed);
        } else {
            cache.hold((at as usize, size), zeroed);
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
    let unwanted = {
        let mut cache = lock(cache);
        let unwanted = cache.release(at as usize);
        // Closed under the lock, so that no thread takes it before.
        if let Some(&buffer) = cache.kept.last().filter(|kept| kept.0 == at as usize) {
            // SAFETY: a kept buffer, which nothing uses. One that stays open
            // is only not guarded.
            unsafe { set_open(buffer, false) };
        }
        unwanted
    };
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
    if !ON.load(Ordering::Relaxed) {
        return;
    }
    if old < COUNTED {
        count_small(-(old as isize));
    }
    if new < COUNTED {
        count_small(new as isize);
    }
    if old < COUNTED && new < COUNTED {
        return;
    }
    let unwanted = {
        let mut cache = lock(&CACHE);
        // Resized pages that were never written still take no memory.
        let zeroed = cache.drop_used(from as usize).is_some_and(|(_, zeroed)| zeroed);
        if new >= COUNTED {
            cache.count(new, zeroed);
            cache.hold((to as usize, new), zeroed);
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
        take_as(cache, next, size, false)
    }

    fn take_as(cache: &mut Cache, next: &mut usize, size: usize, zeroed: bool) -> (Buffer, Vec<Buffer>) {
        let (found, unwanted) = cache.acquire(size, zeroed, true);
        let at = found.map_or_else(
            || {
                *next += 1;
                *next
            },
            |(at, _)| at,
        );
        cache.hold((at, size), zeroed);
        ((at, size), unwanted)
    }

    fn give(cache: &mut Cache, buffer: Buffer) -> Vec<Buffer> {
        cache.release(buffer.0).expect("a buffer in use")
    }

    fn within_bounds(cache: &Cache) {
        assert_eq!(cache.kept_bytes, cache.kept.iter().map(|&(_, size)| size).sum::<usize>());
        let used = |zeroed_only: bool| {
            cache.used.values().filter(|&&(_, zeroed)| zeroed || !zeroed_only).map(|&(size, _)| size).sum::<usize>()
        };
        assert_eq!((cache.used_bytes, cache.zeroed_bytes), (used(false), used(true)));
        assert!(cache.kept.iter().all(|&(_, size)| size >= LARGE));
        assert!(cache.kept_bytes <= cache.limit && cache.kept.len() <= MOST_KEPT);
        let taken = cache.used_bytes + cache.small_bytes + cache.kept_bytes;
        assert!(cache.kept.is_empty() || taken <= cache.most_used);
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

    /// The mark is the most that the buffers written to all over, those not
    /// asked for zero-filled, took at once, and what is kept stays under it
    /// with everything in use.
    #[test]
    fn what_is_kept_never_raises_the_high_water_mark() {
        let (mut c, mut next) = (cache(), 0);
        let mut live: Vec<(Buffer, bool)> = Vec::new();
        let (mut small, mut peak) = (0, 0);
        let mut seed = 1u64;
        for step in 0..4000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let random = (seed >> 33) as usize;
            if random % 11 == 0 {
                small = random % (100 * MB);
                c.settle(small);
            } else if live.len() < 6 && (live.is_empty() || random % 2 == 0) {
                // A few sizes that recur, many that do not, and some too small
                // to keep.
                let size = match random % 4 {
                    0 => 40 * MB + random % (200 * MB),
                    1 => MB + random % (30 * MB),
                    _ => (32 << (random / 4 % 4)) * MB,
                };
                let zeroed = random % 7 == 0;
                let (buffer, _) = take_as(&mut c, &mut next, size, zeroed);
                live.push((buffer, zeroed));
            } else {
                let (buffer, zeroed) = live.swap_remove(random % live.len());
                let released = give(&mut c, buffer);
                assert!(!zeroed || released == [buffer], "a zero-filled buffer kept at {step}");
            }
            let filled: usize = live.iter().filter(|&&(_, zeroed)| !zeroed).map(|&((_, size), _)| size).sum();
            peak = peak.max(filled + small);
            assert_eq!(c.used_bytes, live.iter().map(|&((_, size), _)| size).sum::<usize>(), "at {step}");
            assert_eq!(c.most_used, peak, "at {step}");
            within_bounds(&c);
        }
        for (buffer, _) in live {
            give(&mut c, buffer);
            within_bounds(&c);
        }
    }

    /// A zero-filled buffer is a new one and is not kept when freed: clearing a
    /// kept one would write every page of it.
    #[test]
    fn a_zero_filled_buffer_is_neither_made_from_a_kept_one_nor_kept() {
        let (mut c, mut next) = (cache(), 0);
        let (a, _) = take(&mut c, &mut next, 64 * MB);
        let (b, _) = take(&mut c, &mut next, 64 * MB);
        assert!(give(&mut c, a).is_empty());
        // Not `a`, though it has the size. It goes to make room.
        let (zeroed, unwanted) = take_as(&mut c, &mut next, 64 * MB, true);
        assert_eq!((zeroed.0, unwanted), (next, vec![a]));
        assert_eq!(give(&mut c, zeroed), [zeroed]);
        assert!(give(&mut c, b).is_empty());
        within_bounds(&c);
    }

    /// Little of a zero-filled buffer may ever be written, so its size does not
    /// say how much may be kept.
    #[test]
    fn a_zero_filled_buffer_does_not_raise_the_high_water_mark() {
        let (mut c, mut next) = (cache(), 0);
        let (sparse, _) = take_as(&mut c, &mut next, 400 * MB, true);
        assert_eq!(give(&mut c, sparse), [sparse]);
        assert_eq!(c.most_used, 0);
        let (a, _) = take(&mut c, &mut next, 100 * MB);
        assert!(give(&mut c, a).is_empty());
        let (_sparse, unwanted) = take_as(&mut c, &mut next, 400 * MB, true);
        assert_eq!((unwanted, c.most_used), (vec![a], 100 * MB));
        within_bounds(&c);
    }

    /// Buffers under `COUNTED`, told in sum, push kept ones out as they grow.
    #[test]
    fn many_small_buffers_push_kept_ones_out() {
        let (mut c, mut next) = (cache(), 0);
        let (a, _) = take(&mut c, &mut next, 64 * MB);
        let (b, _) = take(&mut c, &mut next, 64 * MB);
        assert!(give(&mut c, a).is_empty() && give(&mut c, b).is_empty());
        assert_eq!(c.settle(0), []);
        assert_eq!(c.settle(64 * MB), [a]);
        assert_eq!(c.settle(65 * MB), [b]);
        within_bounds(&c);
        // They count towards what was once in use.
        assert_eq!(c.settle(200 * MB), []);
        assert_eq!(c.most_used, 200 * MB);
    }

    #[test]
    fn a_failed_allocation_is_tried_again_with_nothing_kept() {
        let cache = Mutex::new(Cache::new(1024 * MB));
        // SAFETY: allocated and freed once.
        unsafe {
            let buffer = allocate(&cache, LARGE, false);
            free(&cache, buffer, LARGE);
        }
        assert_eq!(lock(&cache).kept.len(), 1);
        let tries = Cell::new(0);
        let at = or_released(&cache, || {
            tries.set(tries.get() + 1);
            // Fails for as long as the buffer is kept.
            if lock(&cache).kept.is_empty() { std::ptr::dangling_mut() } else { std::ptr::null_mut() }
        });
        assert!(!at.is_null());
        assert_eq!(tries.get(), 2);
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

    /// A kept buffer that stays open would give a read of a freed tensor what
    /// the buffer holds next.
    #[cfg(not(unix))]
    #[test]
    fn a_program_keeps_nothing_where_buffers_cannot_be_closed() {
        keep();
        assert!(!ON.load(Ordering::Relaxed));
    }

    /// What `/proc/self/maps` says may be done with the byte at `at`.
    #[cfg(target_os = "linux")]
    fn access(at: usize) -> String {
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        maps.lines()
            .find_map(|line| {
                let (range, rest) = line.split_once(' ')?;
                let (from, to) = range.split_once('-')?;
                let from = usize::from_str_radix(from, 16).ok()?;
                let to = usize::from_str_radix(to, 16).ok()?;
                (from <= at && at < to).then(|| rest[..3].to_string())
            })
            .expect("a mapped address")
    }

    /// A read of a freed tensor still crashes, or gives NaN, while its buffer
    /// waits.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_start_of_a_kept_buffer_is_closed_until_it_is_used_again() {
        let cache = Mutex::new(Cache::new(1024 * MB));
        // SAFETY: each buffer is used within its size and freed once.
        unsafe {
            let first = allocate(&cache, LARGE, false);
            let start = (first as usize).next_multiple_of(64 << 10);
            let past = first as usize + 2 * GUARDED;
            let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
            std::ptr::write_bytes(first, 1, LARGE);
            free(&cache, first, LARGE);
            assert_eq!((access(start), access(past)), ("---".to_string(), "rw-".to_string()));
            // What comes before the first whole page is open, and filled.
            if first as usize % page != 0 {
                assert_eq!(*first, 0xFF);
            }
            let again = allocate(&cache, LARGE, false);
            assert_eq!(again, first);
            assert_eq!(access(start), "rw-");
            std::ptr::write_bytes(again, 1, LARGE);
            free(&cache, again, LARGE);
            free_all(lock(&cache).empty());
        }
    }

    /// Real memory through the cache: a buffer comes back as it was or resized
    /// with its bytes, and a zeroed request is zero and is not kept.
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
            assert_eq!(lock(&cache).kept, []);

            let larger = allocate(&cache, size + 8 * MB, false);
            std::ptr::write_bytes(larger, 0xEF, size + 8 * MB);
            assert_eq!(lock(&cache).kept, []);
            free(&cache, larger, size + 8 * MB);
            let smaller = allocate(&cache, size, false);
            // Only glibc resizes a kept buffer. Elsewhere it is released, to
            // make room for the new one.
            assert_eq!(lock(&cache).kept, []);
            if RESIZES_IN_PLACE {
                assert_eq!(*smaller.add(size - 1), 0xEF);
            }
            free(&cache, smaller, size);
            let kept = lock(&cache).empty();
            assert_eq!(kept.len(), 1);
            free_all(kept);
        }
    }
}
