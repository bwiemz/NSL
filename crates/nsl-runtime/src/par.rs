//! Runs a large CPU kernel on several threads.
//!
//! Only for loops whose items are independent, so that every split gives the
//! same bits: an elementwise map, the rows of a matrix product, the slices of
//! a softmax. A sum over the split axis does not qualify, because the order of
//! its additions would depend on the number of threads. It does qualify when
//! it is cut into blocks of a fixed size, one item each, whose sums are added
//! afterwards (`tensor::reduction::sum_all`).
//!
//! On Linux a program keeps a pool of workers for this: starting and joining
//! threads on every call costs more than many of the kernels do. A shared
//! library starts threads for each call instead, since its host may unload it,
//! and workers left inside would then run code that is gone. So does every
//! build elsewhere, where the two are not told apart.
//!
//! Workers allocate only a matmul's packing buffers and `topk`'s lanes. glibc
//! would give each thread that allocates an arena of its own, 64 MB of address
//! space that stays with it, and a program near an address-space limit then
//! runs out; a program therefore runs with two arenas at most (`memory.rs`).
//!
//! A job is cut into one chunk per thread asked for. The workers and the caller
//! each take the next chunk nobody has, so a worker that wakes late, or not at
//! all on a busy machine, holds nothing up: the caller does its share. Which
//! thread runs a chunk changes nothing in the result.

use std::any::Any;
use std::cell::{Cell, UnsafeCell};
use std::ops::Range;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

/// A thread has to bring at least this much work to be worth waking, or worth
/// starting where there is no pool.
const MIN_NS_PER_THREAD: usize = 100_000;

/// How long a thread with nothing to do keeps looking before it sleeps. Kernels
/// often follow each other closely, and waking a sleeping thread takes longer.
const SPIN: Duration = Duration::from_micros(50);

/// Most chunks a job of the pool can have: one bit of `Pool::claim` each. Asking
/// for more (`NSL_CPU_THREADS` above 32) starts threads for the call.
const MAX_CHUNKS: usize = 32;

/// Threads one kernel may use: `NSL_CPU_THREADS`, or the machine's core count
/// up to 16.
fn max_threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let asked = std::env::var("NSL_CPU_THREADS").ok().and_then(|v| v.trim().parse().ok());
        match asked {
            Some(n) if n > 0 => n,
            _ => cores().min(16),
        }
    })
}

fn cores() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// How many threads `split` shares this work among; 0 or 1 is the caller only.
pub(crate) fn threads_for(items: usize, ns_per_item: usize) -> usize {
    let worth = items.saturating_mul(ns_per_item) / MIN_NS_PER_THREAD;
    worth.min(items).min(max_threads())
}

/// Calls `f` on ranges that together cover `0..items`, in parallel when the
/// work is worth it. `ns_per_item` is a rough cost of one item.
pub(crate) fn split(items: usize, ns_per_item: usize, f: impl Fn(Range<usize>) + Sync) {
    split_into(threads_for(items, ns_per_item), items, f);
}

/// `split` with the number of threads given.
pub(crate) fn split_into(threads: usize, items: usize, f: impl Fn(Range<usize>) + Sync) {
    split_on(pool, threads, items, f);
}

/// `split_into` on the pool `pool` finds, if any.
fn split_on(
    pool: impl FnOnce() -> Option<&'static Pool>,
    threads: usize,
    items: usize,
    f: impl Fn(Range<usize>) + Sync,
) {
    // A split inside a chunk runs where it is: the threads are all at work.
    if threads <= 1 || IN_CHUNK.get() {
        return f(0..items);
    }
    let start = |t: usize| items * t / threads;
    let chunk = |t: usize| f(start(t)..start(t + 1));
    if !pool().is_some_and(|pool| pool.run(threads, &chunk)) {
        // No pool, or another thread's job has it.
        std::thread::scope(|s| {
            for t in 1..threads {
                let chunk = &chunk;
                s.spawn(move || in_chunk(|| chunk(t)));
            }
            in_chunk(|| chunk(0));
        });
    }
}

thread_local! {
    static IN_CHUNK: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` as part of a split, so that a split it makes stays on this thread.
fn in_chunk(f: impl FnOnce()) {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            IN_CHUNK.set(self.0);
        }
    }
    let _restore = Restore(IN_CHUNK.replace(true));
    f();
}

static KEEP_WORKERS: AtomicBool = AtomicBool::new(false);

/// Lets `split` keep its workers from one call to the next. Only for a program:
/// see the top of this file.
pub(crate) fn keep_workers() {
    KEEP_WORKERS.store(true, Ordering::Relaxed);
}

/// The process's pool, started by the first split that wants it.
fn pool() -> Option<&'static Pool> {
    static POOL: AtomicPtr<Pool> = AtomicPtr::new(std::ptr::null_mut());
    static STARTING: AtomicBool = AtomicBool::new(false);
    if !KEEP_WORKERS.load(Ordering::Relaxed) {
        return None;
    }
    let mut pool = POOL.load(Ordering::Acquire);
    if pool.is_null() {
        // Not a `OnceLock`: a process forked while a thread is in here would
        // wait for that thread for ever.
        if STARTING.swap(true, Ordering::Relaxed) {
            return None;
        }
        pool = std::ptr::from_ref(Pool::start(max_threads() - 1)).cast_mut();
        POOL.store(pool, Ordering::Release);
    }
    // SAFETY: a pool that was published is never freed.
    let pool = unsafe { &*pool };
    pool.in_its_process().then_some(pool)
}

/// Where one thread sleeps until there is something for it.
#[derive(Default)]
struct Bed {
    lock: Mutex<()>,
    bell: Condvar,
}

impl Bed {
    /// Returns once `done` does: looks for `spin`, then sleeps. Whoever makes
    /// `done` true calls `wake` afterwards.
    fn wait_until(&self, spin: Duration, done: impl Fn() -> bool) {
        if !spin.is_zero() {
            let start = Instant::now();
            while start.elapsed() < spin {
                for _ in 0..64 {
                    if done() {
                        return;
                    }
                    std::hint::spin_loop();
                }
                std::thread::yield_now();
            }
        }
        let mut asleep = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        while !done() {
            asleep = self.bell.wait(asleep).unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn wake(&self) {
        // The sleeper holds the lock from looking until it sleeps: once we have
        // had it, the sleeper hears the bell or will look again.
        drop(self.lock.lock().unwrap_or_else(PoisonError::into_inner));
        self.bell.notify_one();
    }
}

/// What the threads of a pool are working on.
#[derive(Clone, Copy)]
struct Job {
    /// Runs one chunk of what `chunk` points to.
    call: unsafe fn(*const (), usize),
    chunk: *const (),
}

/// # Safety
/// `chunk` points to an `F` that is alive.
unsafe fn call<F: Fn(usize)>(chunk: *const (), t: usize) {
    unsafe { (*chunk.cast::<F>())(t) }
}

struct Pool {
    /// The process that has the workers: a forked child has a copy of this and
    /// none of them.
    process: u32,
    spin: Duration,
    /// Workers that were started, numbered from 1.
    workers: AtomicUsize,
    /// The caller's bed, then worker `t`'s at `t`.
    beds: [Bed; MAX_CHUNKS],
    /// Held by the caller whose job the pool is running.
    busy: AtomicBool,
    /// The job's number in the high half. In the low half, bit `t` is set once
    /// chunk `t` is taken, so also for the chunks the job does not have.
    claim: AtomicU64,
    /// Chunks of the job that have not finished.
    pending: AtomicUsize,
    /// Written by the holder of `busy` before it publishes the job in `claim`,
    /// read by a thread that has taken one of its chunks.
    job: UnsafeCell<Job>,
    /// What the first chunk to panic panicked with.
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

// SAFETY: `job` is the one part that needs it. It is only written while no
// chunk is taken and unfinished: the writer holds `busy`, the previous holder
// saw `pending` reach zero, and every chunk of its job had been taken by then.
// It is only read between taking a chunk and finishing it. The pointer in it
// goes to a `Sync` closure that is alive until the job's caller has seen
// `pending` reach zero.
unsafe impl Sync for Pool {}

impl Pool {
    /// A pool of up to `workers` threads, fewer if they cannot be started. It
    /// is never freed: its workers live as long as the process.
    fn start(workers: usize) -> &'static Pool {
        let workers = workers.min(MAX_CHUNKS - 1);
        let pool: &'static Pool = Box::leak(Box::new(Pool {
            process: std::process::id(),
            // A thread that spins while others wait for a core is in their way.
            spin: if workers < cores() { SPIN } else { Duration::ZERO },
            workers: AtomicUsize::new(0),
            beds: std::array::from_fn(|_| Bed::default()),
            busy: AtomicBool::new(false),
            claim: AtomicU64::new(u64::from(u32::MAX)),
            pending: AtomicUsize::new(0),
            job: UnsafeCell::new(Job { call: |_, _| {}, chunk: std::ptr::null() }),
            panic: Mutex::new(None),
        }));
        let started = (1..=workers).take_while(|&me| start_worker(pool, me)).count();
        pool.workers.store(started, Ordering::Relaxed);
        pool
    }

    fn in_its_process(&self) -> bool {
        self.process == std::process::id()
    }

    /// The number of the latest job.
    fn latest(&self) -> u32 {
        (self.claim.load(Ordering::Acquire) >> 32) as u32
    }

    /// Takes a chunk of job `job` that nobody has, `preferred` if it is free,
    /// so that a thread tends to get the same part of the data each time.
    fn take(&self, job: u32, preferred: usize) -> Option<usize> {
        let mut claim = self.claim.load(Ordering::Acquire);
        loop {
            let taken = claim as u32;
            if (claim >> 32) as u32 != job || taken == u32::MAX {
                return None;
            }
            let t = if taken & (1 << preferred) == 0 { preferred } else { taken.trailing_ones() as usize };
            match self.claim.compare_exchange_weak(claim, claim | 1 << t, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(t),
                Err(now) => claim = now,
            }
        }
    }

    /// Runs chunk `t`, which this thread has taken. A worker passes `wake`, to
    /// tell the caller when the job's last chunk finishes.
    fn run_chunk(&self, t: usize, wake: bool) {
        // SAFETY: the chunk is taken and unfinished (see `Sync`).
        let job = unsafe { *self.job.get() };
        // SAFETY: `job.chunk` is what `job.call` was made for, and alive.
        let ran = panic::catch_unwind(AssertUnwindSafe(|| unsafe { (job.call)(job.chunk, t) }));
        if let Err(payload) = ran {
            self.panic.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(payload);
        }
        // Nothing of the job may be touched after this.
        if self.pending.fetch_sub(1, Ordering::AcqRel) == 1 && wake {
            self.beds[0].wake();
        }
    }

    /// What worker `me` does, for ever.
    fn work(&self, me: usize) -> ! {
        IN_CHUNK.set(true);
        let mut seen = 0;
        loop {
            self.beds[me].wait_until(self.spin, || self.latest() != seen);
            seen = self.latest();
            while let Some(t) = self.take(seen, me) {
                self.run_chunk(t, true);
            }
        }
    }

    /// Calls `chunk(t)` for every `t` below `chunks`, on the workers and on
    /// this thread, and returns when all have returned. If one panics, the
    /// panic goes on from here, also only then. `false`, with nothing called,
    /// if the pool is running another job or the job has too many chunks.
    fn run<F: Fn(usize) + Sync>(&self, chunks: usize, chunk: &F) -> bool {
        if chunks > MAX_CHUNKS || self.busy.swap(true, Ordering::Acquire) {
            return false;
        }
        // SAFETY: every chunk of the last job has finished, and none of this
        // one can be taken before `claim` is stored below.
        unsafe { *self.job.get() = Job { call: call::<F>, chunk: std::ptr::from_ref(chunk).cast() } };
        self.pending.store(chunks, Ordering::Relaxed);
        let job = self.latest().wrapping_add(1);
        // The chunks the job does not have start out taken.
        let absent = u32::MAX.checked_shl(chunks as u32).unwrap_or(0);
        self.claim.store(u64::from(job) << 32 | u64::from(absent), Ordering::Release);
        // Nothing from here to the end of the wait may unwind: the workers
        // borrow from this frame.
        let wanted = chunks.saturating_sub(1).min(self.workers.load(Ordering::Relaxed));
        for bed in &self.beds[1..=wanted] {
            bed.wake();
        }
        in_chunk(|| {
            while let Some(t) = self.take(job, 0) {
                self.run_chunk(t, false);
            }
        });
        self.beds[0].wait_until(self.spin, || self.pending.load(Ordering::Acquire) == 0);
        let panicked = self.panic.lock().unwrap_or_else(PoisonError::into_inner).take();
        self.busy.store(false, Ordering::Release);
        if let Some(payload) = panicked {
            panic::resume_unwind(payload);
        }
        true
    }
}

/// Starts worker `me` of `pool`. Not through `std::thread`, which allocates on
/// the thread it starts (see the top of this file).
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn start_worker(pool: &'static Pool, me: usize) -> bool {
    /// What a worker is told. Never freed: that too would be a use of the
    /// allocator by the worker.
    type Seat = (&'static Pool, usize);
    extern "C" fn run(seat: *mut libc::c_void) -> *mut libc::c_void {
        // SAFETY: `seat` is the leaked `Seat` passed to `pthread_create`.
        let &(pool, me) = unsafe { &*seat.cast::<Seat>() };
        pool.work(me)
    }
    let seat: *mut Seat = Box::leak(Box::new((pool, me)));
    let name = std::ffi::CString::new(format!("nsl-cpu-{me}")).unwrap_or_default();
    // SAFETY: the attributes are initialised before use and destroyed after.
    // `run` has the signature of a start routine, and only reads `seat`.
    unsafe {
        let mut attributes: libc::pthread_attr_t = std::mem::zeroed();
        if libc::pthread_attr_init(&mut attributes) != 0 {
            return false;
        }
        // The size `std` gives its threads, not the main thread's 8 MB.
        libc::pthread_attr_setstacksize(&mut attributes, 2 << 20);
        libc::pthread_attr_setdetachstate(&mut attributes, libc::PTHREAD_CREATE_DETACHED);
        let mut thread = 0;
        let started = libc::pthread_create(&mut thread, &attributes, run, seat.cast()) == 0;
        libc::pthread_attr_destroy(&mut attributes);
        if started {
            // The thread never ends, so the handle stays good.
            libc::pthread_setname_np(thread, name.as_ptr());
        }
        started
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn start_worker(pool: &'static Pool, me: usize) -> bool {
    std::thread::Builder::new().name(format!("nsl-cpu-{me}")).spawn(move || pool.work(me)).is_ok()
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
    use std::collections::HashSet;
    use std::sync::{mpsc, Barrier};
    use std::thread::ThreadId;

    /// Each item of `0..items` is in exactly one range `split` passes on.
    fn visits_every_item_once(split: impl Fn(usize, &(dyn Fn(Range<usize>) + Sync)), items: usize) -> bool {
        let seen: Vec<AtomicUsize> = (0..items).map(|_| AtomicUsize::new(0)).collect();
        split(items, &|r| {
            for i in r {
                seen[i].fetch_add(1, Ordering::Relaxed);
            }
        });
        seen.iter().all(|n| n.load(Ordering::Relaxed) == 1)
    }

    #[test]
    fn every_item_is_visited_once_for_any_split() {
        for items in [0, 1, 5, 64, 1000] {
            for threads in [0, 1, 2, 3, 7] {
                assert!(
                    visits_every_item_once(|n, f| split_into(threads, n, f), items),
                    "{items} items, {threads} threads"
                );
            }
        }
    }

    #[test]
    fn small_work_stays_on_the_calling_thread() {
        let me = std::thread::current().id();
        split(1000, 1, |_| assert_eq!(std::thread::current().id(), me));
    }

    /// The pool's ranges are the ones started threads get, whatever the number
    /// of workers: more chunks than workers, more workers than chunks, none.
    #[test]
    fn a_pool_cuts_a_job_as_started_threads_would() {
        let ranges = |pool: Option<&'static Pool>, threads: usize, items: usize| {
            let got = Mutex::new(Vec::new());
            split_on(|| pool, threads, items, |r| got.lock().unwrap().push((r.start, r.end)));
            let mut got = got.into_inner().unwrap();
            got.sort_unstable();
            got
        };
        for workers in [0, 1, 3, 40] {
            let pool = Pool::start(workers);
            assert_eq!(pool.workers.load(Ordering::Relaxed), workers.min(MAX_CHUNKS - 1));
            // 33 and 100 are more chunks than the pool can hold.
            for threads in [2, 3, 7, 31, 32, 33, 100] {
                for items in [0, 1, 5, 1000] {
                    assert_eq!(
                        ranges(Some(pool), threads, items),
                        ranges(None, threads, items),
                        "{workers} workers, {items} items, {threads} threads"
                    );
                }
            }
        }
    }

    /// With every chunk waiting for all the others, each has to be on a thread
    /// of its own: the caller and every worker. The same ones every time.
    #[test]
    fn a_pool_keeps_its_workers() {
        let pool = Pool::start(3);
        let together = Barrier::new(4);
        let mut threads: HashSet<ThreadId> = HashSet::new();
        for job in 0..200 {
            let ids = Mutex::new(Vec::new());
            assert!(pool.run(4, &|_| {
                together.wait();
                ids.lock().unwrap().push(std::thread::current().id());
            }));
            let ids: HashSet<ThreadId> = ids.into_inner().unwrap().into_iter().collect();
            assert_eq!(ids.len(), 4, "job {job}");
            threads.extend(ids);
        }
        assert_eq!(threads.len(), 4);
    }

    #[test]
    fn a_pool_runs_jobs_of_changing_sizes() {
        let pool = Pool::start(3);
        for job in 0..20_000usize {
            let chunks = [2, 4, 1, 9, 3][job % 5];
            let ran = AtomicUsize::new(0);
            assert!(pool.run(chunks, &|t| {
                ran.fetch_add(1 << t, Ordering::Relaxed);
            }));
            assert_eq!(ran.load(Ordering::Relaxed), (1 << chunks) - 1, "job {job}");
            // Now and then let the workers go to sleep.
            if job % 1000 == 0 {
                std::thread::sleep(SPIN * 4);
            }
        }
    }

    #[test]
    fn a_panic_in_a_chunk_reaches_the_caller_when_the_others_have_finished() {
        let pool = Pool::start(3);
        for bad in 0..4 {
            let finished = AtomicUsize::new(0);
            let panicked = panic::catch_unwind(AssertUnwindSafe(|| {
                split_on(|| Some(pool), 4, 4, |r| {
                    if r.start == bad {
                        panic!("chunk {bad}");
                    }
                    std::thread::sleep(Duration::from_millis(20));
                    finished.fetch_add(1, Ordering::SeqCst);
                });
            }));
            assert_eq!(finished.load(Ordering::SeqCst), 3, "chunk {bad}");
            let payload = panicked.expect_err("the panic was swallowed");
            assert_eq!(payload.downcast_ref::<String>(), Some(&format!("chunk {bad}")));
            assert!(!IN_CHUNK.get());
        }
        // Several panics in one job are one panic, and the pool goes on.
        let all = AssertUnwindSafe(|| split_on(|| Some(pool), 4, 4, |_| panic!("all")));
        assert!(panic::catch_unwind(all).is_err());
        assert!(visits_every_item_once(|n, f| split_on(|| Some(pool), 4, n, f), 100));
    }

    #[test]
    fn a_split_inside_a_chunk_stays_on_its_thread() {
        let pool = Pool::start(3);
        for outer in [Some(pool), None] {
            let ran = AtomicUsize::new(0);
            split_on(|| outer, 4, 4, |_| {
                let me = std::thread::current().id();
                // Both the pool and started threads would leave this thread.
                split_on(|| Some(pool), 4, 100, |r| {
                    assert_eq!(std::thread::current().id(), me);
                    assert_eq!(r, 0..100);
                    ran.fetch_add(1, Ordering::Relaxed);
                });
            });
            assert_eq!(ran.load(Ordering::Relaxed), 4);
            assert!(!IN_CHUNK.get());
        }
    }

    #[test]
    fn a_caller_finding_the_pool_busy_does_not_wait_for_it() {
        let pool = Pool::start(1);
        let (done, wait_done) = mpsc::channel();
        let wait_done = Mutex::new(wait_done);
        std::thread::scope(|s| {
            let (started, wait_started) = mpsc::channel();
            s.spawn(move || {
                wait_started.recv().unwrap();
                assert!(visits_every_item_once(|n, f| split_on(|| Some(pool), 2, n, f), 100));
                done.send(()).unwrap();
            });
            assert!(pool.run(2, &|t| {
                if t == 0 {
                    started.clone().send(()).unwrap();
                    let other = wait_done.lock().unwrap().recv_timeout(Duration::from_secs(60));
                    other.expect("the second caller waited for the first one's job");
                }
            }));
        });
    }

    #[test]
    fn many_callers_share_a_pool() {
        let pool = Pool::start(3);
        std::thread::scope(|s| {
            for caller in 0..6 {
                s.spawn(move || {
                    for job in 0..300 {
                        let items = (caller * 97 + job * 13) % 257;
                        assert!(visits_every_item_once(|n, f| split_on(|| Some(pool), 4, n, f), items));
                    }
                });
            }
        });
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn idle_workers_sleep() {
        let pool = Pool::start(3);
        let together = Barrier::new(4);
        let clocks = Mutex::new(Vec::new());
        let caller = std::thread::current().id();
        assert!(pool.run(4, &|_| {
            together.wait();
            if std::thread::current().id() != caller {
                let mut clock = 0;
                // SAFETY: this thread exists, and `clock` is writable.
                assert_eq!(unsafe { libc::pthread_getcpuclockid(libc::pthread_self(), &mut clock) }, 0);
                clocks.lock().unwrap().push(clock);
            }
        }));
        let clocks = clocks.into_inner().unwrap();
        assert_eq!(clocks.len(), 3);
        let used = || {
            let times = clocks.iter().map(|&clock| {
                let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
                // SAFETY: the workers live as long as the process.
                assert_eq!(unsafe { libc::clock_gettime(clock, &mut t) }, 0);
                Duration::new(t.tv_sec as u64, t.tv_nsec as u32)
            });
            times.sum::<Duration>()
        };
        std::thread::sleep(Duration::from_millis(50));
        let before = used();
        std::thread::sleep(Duration::from_millis(300));
        let spent = used() - before;
        assert!(spent < Duration::from_millis(10), "three idle workers used {spent:?}");
    }

    /// The child of a fork has the pool's memory but not its threads: it must
    /// not be given the pool, or it would share it with no one.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_forked_child_starts_its_own_threads() {
        let pool = Pool::start(3);
        let ran = AtomicUsize::new(0);
        let chunk = |t: usize| {
            ran.fetch_add(1 << t, Ordering::Relaxed);
        };
        assert!(pool.run(4, &chunk) && pool.in_its_process());
        // SAFETY: the child takes no lock that another thread of this process
        // can hold (glibc looks after the allocator's), and leaves with `_exit`.
        let child = unsafe { libc::fork() };
        assert!(child >= 0, "fork failed");
        if child == 0 {
            // A child that waits for a missing thread is killed, not left.
            unsafe { libc::alarm(20) };
            // What `pool()` does with the process's pool.
            let offered = || Some(pool).filter(|pool| pool.in_its_process());
            let ok = offered().is_none() && visits_every_item_once(|n, f| split_on(offered, 4, n, f), 100);
            unsafe { libc::_exit(if ok { 0 } else { 1 }) };
        }
        let mut status = 0;
        // SAFETY: `child` is this process's child.
        assert_eq!(unsafe { libc::waitpid(child, &mut status, 0) }, child);
        assert!(libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0, "child status {status:#x}");
    }
}
