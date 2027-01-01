use std::alloc::{alloc, dealloc, Layout};
use std::cell::RefCell;
use std::collections::HashMap;

mod large;

// Thread-local registry mapping pointers from `nsl_alloc` to their sizes,
// so `nsl_free` can reconstruct the Layout for deallocation.
thread_local! {
    static ALLOC_REGISTRY: RefCell<HashMap<usize, usize>> = RefCell::new(HashMap::new());
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_alloc(size: i64) -> *mut u8 {
    if size <= 0 {
        return std::ptr::null_mut();
    }
    let layout = Layout::from_size_align(size as usize, 8).unwrap();
    // SAFETY: `size > 0`.
    let ptr = large::retrying(|| unsafe { alloc(layout) });
    if ptr.is_null() {
        crate::nsl_log!(ERROR, "nsl", "nsl: out of memory");
        std::process::abort();
    }
    ALLOC_REGISTRY.with(|reg| {
        reg.borrow_mut().insert(ptr as usize, size as usize);
    });
    ptr
}

// Safety: pointer was allocated by nsl_alloc; caller must not use it after free.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[unsafe(no_mangle)]
pub extern "C" fn nsl_free(ptr: *mut u8) {
    if ptr.is_null() {
        return;
    }
    let size = ALLOC_REGISTRY.with(|reg| reg.borrow_mut().remove(&(ptr as usize)));
    match size {
        Some(sz) => {
            let layout = Layout::from_size_align(sz, 8).unwrap();
            unsafe { dealloc(ptr, layout) };
        }
        None => {
            crate::nsl_log!(WARN, "nsl", "nsl: warning: nsl_free called on untracked pointer {:p}", ptr);
        }
    }
}

/// What `checked_alloc` and its relatives ask the system allocator for. Under
/// 8 bytes is asked for as 8: a size below the alignment takes the slower
/// `posix_memalign` path, and short strs are common.
fn small_layout(size: usize) -> Layout {
    Layout::from_size_align(size.max(8), 8).unwrap()
}

/// Internal helper: allocate uninitialized memory with given size
pub(crate) fn checked_alloc(size: usize) -> *mut u8 {
    if size == 0 {
        // Return a properly aligned dangling pointer instead of null.
        // This is safe to pass to copy_nonoverlapping with count=0.
        // Use align=8 dangling pointer to match our Layout alignment.
        return std::ptr::NonNull::<u64>::dangling().as_ptr() as *mut u8;
    }
    let ptr = match large::for_size(size) {
        // SAFETY: `size > 0`.
        Some(cache) => unsafe { large::allocate(cache, size, false) },
        None => {
            large::count_small(size as isize);
            // SAFETY: `size > 0`.
            large::retrying(|| unsafe { alloc(small_layout(size)) })
        }
    };
    if ptr.is_null() {
        crate::nsl_log!(ERROR, "nsl", "nsl: out of memory");
        std::process::abort();
    }
    #[cfg(test)]
    stats::cpu_alloc(size);
    #[cfg(feature = "test-hooks")]
    peak::record_alloc(size);
    ptr
}

/// Internal helper: allocate and zero memory
pub(crate) fn checked_alloc_zeroed(size: usize) -> *mut u8 {
    if size == 0 {
        // Return a properly aligned dangling pointer instead of null.
        // This is safe to pass to copy_nonoverlapping with count=0.
        // Use align=8 dangling pointer to match our Layout alignment.
        return std::ptr::NonNull::<u64>::dangling().as_ptr() as *mut u8;
    }
    let ptr = match large::for_size(size) {
        // SAFETY: `size > 0`.
        Some(cache) => unsafe { large::allocate(cache, size, true) },
        None => {
            large::count_small(size as isize);
            // SAFETY: `size > 0`.
            large::retrying(|| unsafe { std::alloc::alloc_zeroed(small_layout(size)) })
        }
    };
    if ptr.is_null() {
        crate::nsl_log!(ERROR, "nsl", "nsl: out of memory");
        std::process::abort();
    }
    #[cfg(test)]
    stats::cpu_alloc(size);
    #[cfg(feature = "test-hooks")]
    peak::record_alloc(size);
    ptr
}

/// Internal helper: reallocate memory
pub(crate) unsafe fn checked_realloc(ptr: *mut u8, old_size: usize, new_size: usize) -> *mut u8 {
    if ptr.is_null() || old_size == 0 {
        return checked_alloc(new_size);
    }
    if new_size == 0 {
        unsafe { checked_free(ptr, old_size) };
        // Use align=8 dangling pointer to match our Layout alignment.
        return std::ptr::NonNull::<u64>::dangling().as_ptr() as *mut u8;
    }
    let old_layout = small_layout(old_size);
    #[cfg(test)]
    {
        stats::cpu_free(old_size);
        stats::cpu_alloc(new_size);
    }
    #[cfg(feature = "test-hooks")]
    {
        peak::record_free(old_size);
        peak::record_alloc(new_size);
    }
    // A realloc that fails leaves the buffer as it was, to be tried again.
    // SAFETY: the caller's promise, and `new_size > 0`.
    let new_ptr = large::retrying(|| unsafe { std::alloc::realloc(ptr, old_layout, new_size.max(8)) });
    if new_ptr.is_null() {
        crate::nsl_log!(ERROR, "nsl", "nsl: out of memory");
        std::process::abort();
    }
    large::resized((ptr, old_size), (new_ptr, new_size));
    new_ptr
}

/// Internal helper: free memory with known size
pub(crate) unsafe fn checked_free(ptr: *mut u8, size: usize) {
    if !ptr.is_null() && size > 0 {
        #[cfg(test)]
        stats::cpu_free(size);
        #[cfg(feature = "test-hooks")]
        peak::record_free(size);
        match large::for_size(size) {
            // SAFETY: the caller's promise.
            Some(cache) => unsafe { large::free(cache, ptr, size) },
            None => {
                large::count_small(-(size as isize));
                // SAFETY: the caller's promise.
                unsafe { dealloc(ptr, small_layout(size)) }
            }
        }
    }
}

/// For each of four glibc allocator settings, the value a program runs with:
/// allocations up to 32 MiB come from the heap instead of being mapped and
/// unmapped one by one (32 MiB is glibc's ceiling), and up to 128 MiB of free
/// memory stays at its end. The padding it adds when the heap grows stays
/// small: close to an address-space limit, growing needs that much room too.
///
/// There are at most two arenas. glibc would otherwise give each allocating
/// thread its own, 64 MB of address space apiece, for allocations as small as a
/// matmul's packing buffers, and a program near an address-space limit then
/// runs out.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
const MALLOC_SETTINGS: [(libc::c_int, &str, &str, libc::c_int); 4] = [
    (libc::M_MMAP_THRESHOLD, "MALLOC_MMAP_THRESHOLD_", "glibc.malloc.mmap_threshold", 32 << 20),
    (libc::M_TRIM_THRESHOLD, "MALLOC_TRIM_THRESHOLD_", "glibc.malloc.trim_threshold", 128 << 20),
    (libc::M_TOP_PAD, "MALLOC_TOP_PAD_", "glibc.malloc.top_pad", 1 << 20),
    (libc::M_ARENA_MAX, "MALLOC_ARENA_MAX", "glibc.malloc.arena_max", 2),
];

/// Keeps freed tensor buffers in the process: by default glibc hands much of
/// that memory back to the kernel, and the next training step page-faults it in
/// again. A setting the user made through `MALLOC_*` or `GLIBC_TUNABLES` stays,
/// and another C library keeps its own. The buffers glibc would map on their
/// own, whatever its settings, are kept here instead (`large`).
pub(crate) fn keep_freed_memory() {
    large::keep();
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        let tunables = std::env::var_os("GLIBC_TUNABLES").unwrap_or_default();
        let is_set = |variable: &str| std::env::var_os(variable).is_some();
        for (parameter, value) in settings_left_to_us(is_set, &tunables.to_string_lossy()) {
            // SAFETY: mallopt takes any two integers and refuses what it cannot
            // apply.
            unsafe { libc::mallopt(parameter, value) };
        }
    }
}

/// The entries of `MALLOC_SETTINGS` the user has set neither as an environment
/// variable nor in `tunables`, a list of `name=value` separated by colons.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn settings_left_to_us(
    is_set: impl Fn(&str) -> bool,
    tunables: &str,
) -> impl Iterator<Item = (libc::c_int, libc::c_int)> {
    MALLOC_SETTINGS.into_iter().filter_map(move |(parameter, variable, tunable, value)| {
        let tuned = tunables.split(':').any(|entry| entry.split_once('=').is_some_and(|(name, _)| name == tunable));
        (!is_set(variable) && !tuned).then_some((parameter, value))
    })
}

/// CPU heap peak tracking — test-only, gated behind the `test-hooks`
/// cargo feature.  Used by the FASE item #5 peak-memory regression test
/// to measure the allocator high-watermark of a compiled NSL program.
///
/// Atomics, not thread-local: the compiled program may spawn auxiliary
/// threads and we want the max across all of them.
#[cfg(feature = "test-hooks")]
pub mod peak {
    use std::sync::atomic::{AtomicUsize, Ordering};

    pub static CURRENT_BYTES: AtomicUsize = AtomicUsize::new(0);
    pub static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

    pub fn record_alloc(size: usize) {
        let new_current = CURRENT_BYTES.fetch_add(size, Ordering::Relaxed) + size;
        PEAK_BYTES.fetch_max(new_current, Ordering::Relaxed);
    }

    pub fn record_free(size: usize) {
        CURRENT_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
}

#[cfg(feature = "test-hooks")]
#[unsafe(no_mangle)]
pub extern "C" fn nsl_cpu_peak_reset() {
    use std::sync::atomic::Ordering;
    peak::CURRENT_BYTES.store(0, Ordering::Relaxed);
    peak::PEAK_BYTES.store(0, Ordering::Relaxed);
}

#[cfg(feature = "test-hooks")]
#[unsafe(no_mangle)]
pub extern "C" fn nsl_cpu_peak_bytes() -> i64 {
    use std::sync::atomic::Ordering;
    peak::PEAK_BYTES.load(Ordering::Relaxed) as i64
}

/// Allocation statistics for fuzz testing. Only compiled in test builds.
/// Uses thread-local counters so parallel tests don't interfere with each other.
#[cfg(test)]
pub mod stats {
    use std::cell::Cell;

    thread_local! {
        static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
        static FREE_COUNT: Cell<usize> = const { Cell::new(0) };
        static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
        static FREE_BYTES: Cell<usize> = const { Cell::new(0) };
        static CUDA_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
        static CUDA_FREE_COUNT: Cell<usize> = const { Cell::new(0) };
        static CUDA_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
        static CUDA_FREE_BYTES: Cell<usize> = const { Cell::new(0) };
    }

    pub fn reset() {
        ALLOC_COUNT.with(|c| c.set(0));
        FREE_COUNT.with(|c| c.set(0));
        ALLOC_BYTES.with(|c| c.set(0));
        FREE_BYTES.with(|c| c.set(0));
        CUDA_ALLOC_COUNT.with(|c| c.set(0));
        CUDA_FREE_COUNT.with(|c| c.set(0));
        CUDA_ALLOC_BYTES.with(|c| c.set(0));
        CUDA_FREE_BYTES.with(|c| c.set(0));
    }

    pub fn cpu_alloc(size: usize) {
        ALLOC_COUNT.with(|c| c.set(c.get() + 1));
        ALLOC_BYTES.with(|c| c.set(c.get() + size));
    }

    pub fn cpu_free(size: usize) {
        FREE_COUNT.with(|c| c.set(c.get() + 1));
        FREE_BYTES.with(|c| c.set(c.get() + size));
    }

    pub fn cuda_alloc(size: usize) {
        CUDA_ALLOC_COUNT.with(|c| c.set(c.get() + 1));
        CUDA_ALLOC_BYTES.with(|c| c.set(c.get() + size));
    }

    pub fn cuda_free(size: usize) {
        CUDA_FREE_COUNT.with(|c| c.set(c.get() + 1));
        CUDA_FREE_BYTES.with(|c| c.set(c.get() + size));
    }

    pub fn alloc_count() -> usize { ALLOC_COUNT.with(|c| c.get()) }
    pub fn free_count() -> usize { FREE_COUNT.with(|c| c.get()) }
    pub fn alloc_bytes() -> usize { ALLOC_BYTES.with(|c| c.get()) }
    pub fn free_bytes() -> usize { FREE_BYTES.with(|c| c.get()) }
    pub fn cuda_alloc_count() -> usize { CUDA_ALLOC_COUNT.with(|c| c.get()) }
    pub fn cuda_free_count() -> usize { CUDA_FREE_COUNT.with(|c| c.get()) }
    pub fn cuda_alloc_bytes() -> usize { CUDA_ALLOC_BYTES.with(|c| c.get()) }
    pub fn cuda_free_bytes() -> usize { CUDA_FREE_BYTES.with(|c| c.get()) }
}

#[cfg(all(test, feature = "test-hooks"))]
mod tests {
    use super::*;

    #[test]
    fn cpu_peak_tracks_current_and_high_watermark() {
        // Reset so we're not influenced by other tests that ran before us.
        nsl_cpu_peak_reset();
        assert_eq!(nsl_cpu_peak_bytes(), 0);

        // Allocate 1 MB via the checked_alloc path.
        let a = checked_alloc(1_048_576);
        assert!(
            nsl_cpu_peak_bytes() >= 1_048_576,
            "peak after 1MB alloc: {}",
            nsl_cpu_peak_bytes()
        );

        // Allocate another 2 MB.
        let b = checked_alloc(2_097_152);
        assert!(
            nsl_cpu_peak_bytes() >= 3_145_728,
            "peak after +2MB alloc: {}",
            nsl_cpu_peak_bytes()
        );

        let peak_after_both = nsl_cpu_peak_bytes();

        // Free one.  Peak must NOT decrease (it's a high-watermark).
        unsafe {
            checked_free(a, 1_048_576);
        }
        assert_eq!(
            nsl_cpu_peak_bytes(),
            peak_after_both,
            "peak is a watermark; free must not lower it"
        );

        unsafe {
            checked_free(b, 2_097_152);
        }
        assert_eq!(nsl_cpu_peak_bytes(), peak_after_both);

        // Reset zeros the watermark.
        nsl_cpu_peak_reset();
        assert_eq!(nsl_cpu_peak_bytes(), 0);
    }
}

#[cfg(all(test, target_os = "linux", target_env = "gnu"))]
mod malloc_setting_tests {
    use super::*;

    fn left(variables: &[&str], tunables: &str) -> Vec<libc::c_int> {
        settings_left_to_us(|name| variables.contains(&name), tunables).map(|(parameter, _)| parameter).collect()
    }

    #[test]
    fn each_setting_is_left_to_the_user_who_made_it() {
        let [mmap, trim, pad, arenas] =
            [libc::M_MMAP_THRESHOLD, libc::M_TRIM_THRESHOLD, libc::M_TOP_PAD, libc::M_ARENA_MAX];
        assert_eq!(left(&[], ""), [mmap, trim, pad, arenas]);
        assert_eq!(left(&["MALLOC_MMAP_THRESHOLD_"], ""), [trim, pad, arenas]);
        assert_eq!(left(&["MALLOC_TRIM_THRESHOLD_"], ""), [mmap, pad, arenas]);
        assert_eq!(left(&["MALLOC_TOP_PAD_"], ""), [mmap, trim, arenas]);
        assert_eq!(left(&["MALLOC_ARENA_MAX"], ""), [mmap, trim, pad]);
        assert_eq!(left(&[], "glibc.malloc.mmap_threshold=1"), [trim, pad, arenas]);
        assert_eq!(left(&[], "glibc.malloc.trim_threshold=1"), [mmap, pad, arenas]);
        assert_eq!(left(&[], "glibc.malloc.arena_max=8"), [mmap, trim, pad]);
        assert_eq!(left(&[], "glibc.malloc.check=1:glibc.malloc.top_pad=0:glibc.cpu.x=1"), [mmap, trim, arenas]);
        assert_eq!(left(&["MALLOC_TOP_PAD_"], "glibc.malloc.trim_threshold=1"), [mmap, arenas]);
        // Other settings, and names that only look like one of the four.
        for tunables in ["glibc.malloc.top_pad", "glibc.malloc.top_padding=1", "x.glibc.malloc.top_pad=1"] {
            assert_eq!(left(&["MALLOC_ARENA_TEST"], tunables), [mmap, trim, pad, arenas], "{tunables}");
        }
    }
}
