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
//!
//! Kernels that follow one another closely, as in a training or decoding loop,
//! make a run. In one, idle workers look for work for longer before they sleep,
//! and `split_often` hands matrix products and copies out in much smaller shares
//! than it takes to be worth waking a sleeping thread.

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

/// What a thread has to bring to a `split_often` whose workers are looking for
/// work, as they are in a run of kernels: handing them a job then costs a few
/// microseconds.
const MIN_NS_PER_AWAKE_THREAD: usize = 10_000;

/// How long a thread with nothing to do keeps looking before it sleeps. Kernels
/// often follow each other closely, and waking a sleeping thread takes longer.
const SPIN: Duration = Duration::from_micros(50);

/// How long it looks in a run of kernels instead, and the furthest apart two
/// kernels of one run are. Waking takes from tens to hundreds of microseconds.
const LINGER: Duration = Duration::from_micros(200);

/// How old a run has to be, and how many kernels it has to have had, before the
/// workers are kept up for it and woken for a small one. A shorter burst would
/// pay for a wake it never gets back.
const WARM_UP: Duration = Duration::from_micros(500);
const WARM_KERNELS: u32 = 4;

/// A `split_often` that takes this much longer than twice its work would on one
/// thread, mostly waiting, was held up: a thread that had taken a chunk lost its
/// core to another program. The finer the cut, the more often that happens to a
/// caller that has to wait for every chunk.
const STALL: Duration = Duration::from_micros(500);

/// How long after it was held up `split_often` cuts as `split` does, and idle
/// workers look no longer than usual.
const BACK_OFF: Duration = Duration::from_millis(100);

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
    static N: OnceLock<usize> = OnceLock::new();
    // Asking reads files on Linux.
    *N.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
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

/// `split` for the kernels a loop spends its time in, matrix products and
/// copies, which follow one another a few microseconds apart. In a run of them
/// much smaller shares pay than where the workers have to be woken first, as
/// long as the threads have cores to themselves.
#[inline]
pub(crate) fn split_often(items: usize, ns_per_item: usize, f: impl Fn(Range<usize>) + Sync) {
    // Work too small to share is every small tensor's, and must not pay for
    // what follows.
    if items.saturating_mul(ns_per_item) < 2 * MIN_NS_PER_AWAKE_THREAD || !workers_can_linger() {
        return split(items, ns_per_item, f);
    }
    split_often_on(pool, max_threads(), items, ns_per_item, f)
}

/// `split_often` on the pool `pool` finds, if any, with up to `limit` threads.
fn split_often_on(
    pool: impl FnOnce() -> Option<&'static Pool>,
    limit: usize,
    items: usize,
    ns_per_item: usize,
    f: impl Fn(Range<usize>) + Sync,
) {
    let work = items.saturating_mul(ns_per_item);
    // Too little for two threads however ready they are.
    if work < 2 * MIN_NS_PER_AWAKE_THREAD || IN_CHUNK.get() {
        return split(items, ns_per_item, f);
    }
    let now = Instant::now();
    let pace = PACE.get();
    if pace.backing_off(now) {
        return split(items, ns_per_item, f);
    }
    let threads = threads_often(items, ns_per_item, pace.finer(now), limit);
    let chunk = |t: usize| f(items * t / threads..items * (t + 1) / threads);
    // The finer cut pays on the pool only, not on threads started for it. The
    // pool is found before the clock is read: the first kernel starts it, which
    // is no reason to back off.
    if let Some(pool) = (threads > 1).then(pool).flatten() {
        let began = Instant::now();
        if pool.run(threads, &chunk) {
            // `run` has noted the kernel.
            let ended = Instant::now();
            if held_up(ended - began, PACE.get().waited, work) {
                PACE.set(Pace { held_up: Some(ended), ..PACE.get() });
            }
            return;
        }
    }
    split(items, ns_per_item, &f);
    // Unless `split` handed it to the pool, it has not been noted.
    if PACE.get().run == pace.run {
        note_kernel(now, Instant::now());
    }
}

/// Whether a job shared among threads, `work` ns of it on one by estimate, took
/// so long that one of them cannot have been running: far longer than `work`,
/// more than half of it spent by the caller, done with its own chunks, waiting
/// for another thread's. Work that is only slower than estimated (a libm call an
/// element, say) keeps the caller as busy as the others.
fn held_up(took: Duration, waited: Duration, work: usize) -> bool {
    took > Duration::from_nanos(work as u64).saturating_mul(2).saturating_add(STALL)
        && waited.saturating_mul(2) > took
}

/// How many threads `split_often` shares this work among, cut finer or not, of
/// `limit` at most.
fn threads_often(items: usize, ns_per_item: usize, finer: bool, limit: usize) -> usize {
    let share = if finer { MIN_NS_PER_AWAKE_THREAD } else { MIN_NS_PER_THREAD };
    let worth = items.saturating_mul(ns_per_item) / share;
    worth.min(items).min(limit).min(MAX_CHUNKS)
}

/// Whether there can be workers that keep looking for work: only a program
/// keeps them, they sleep at once where there are not cores for all
/// (`Pool::start`), and a job of more than `MAX_CHUNKS` does not use them.
fn workers_can_linger() -> bool {
    KEEP_WORKERS.load(Ordering::Relaxed) && (2..=cores().min(MAX_CHUNKS)).contains(&max_threads())
}

/// What a thread knows about the kernels it ran last.
#[derive(Clone, Copy)]
struct Pace {
    /// The current run of kernels, each close behind the one before: when it
    /// began, when its latest one ended, and how many it has had.
    run: Option<(Instant, Instant, u32)>,
    /// Until when all the workers are looking for work, as far as this thread
    /// knows.
    awake_until: Option<Instant>,
    /// When a shared job was last held up.
    held_up: Option<Instant>,
    /// How long the caller of the latest job given to the pool waited for the
    /// other threads after its own chunks.
    waited: Duration,
}

impl Pace {
    const NEW: Pace = Pace { run: None, awake_until: None, held_up: None, waited: Duration::ZERO };

    /// Whether kernels have been following closely, up to `now`, for long
    /// enough that keeping the workers up for them pays.
    fn in_a_run(&self, now: Instant) -> bool {
        self.run.is_some_and(|(began, last, kernels)| {
            now.saturating_duration_since(last) < LINGER
                && now.saturating_duration_since(began) >= WARM_UP
                && kernels >= WARM_KERNELS
        })
    }

    /// Whether a kernel starting at `now` is worth cutting finer.
    fn finer(&self, now: Instant) -> bool {
        self.awake_until.is_some_and(|until| now < until) || self.in_a_run(now)
    }

    /// A kernel ran from `began` to `ended`.
    fn ran(&mut self, began: Instant, ended: Instant) {
        self.run = match self.run {
            Some((first, last, kernels)) if began.saturating_duration_since(last) < LINGER => {
                Some((first, ended, kernels.saturating_add(1)))
            }
            _ => Some((began, ended, 1)),
        };
    }

    fn backing_off(&self, now: Instant) -> bool {
        self.held_up.is_some_and(|then| now.saturating_duration_since(then) < BACK_OFF)
    }
}

/// Notes a kernel of this thread that did not go to the pool.
fn note_kernel(began: Instant, ended: Instant) {
    let mut pace = PACE.get();
    pace.ran(began, ended);
    PACE.set(pace);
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
    static PACE: Cell<Pace> = const { Cell::new(Pace::NEW) };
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
    /// Whether an idle thread looks for work before it sleeps.
    may_spin: bool,
    /// For how long after the latest job, in microseconds.
    linger_us: AtomicU64,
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
            may_spin: workers < cores(),
            linger_us: AtomicU64::new(SPIN.as_micros() as u64),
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

    /// How long a thread with nothing to do looks for work before it sleeps.
    fn spin(&self) -> Duration {
        let micros = if self.may_spin { self.linger_us.load(Ordering::Relaxed) } else { 0 };
        Duration::from_micros(micros)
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
            self.beds[me].wait_until(self.spin(), || self.latest() != seen);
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
        let began = Instant::now();
        let pace = PACE.get();
        // No longer than usual on a machine that has shown it is busy.
        let linger = if pace.in_a_run(began) && !pace.backing_off(began) { LINGER } else { SPIN };
        // Published with the job: a worker reads it after seeing the job.
        self.linger_us.store(linger.as_micros() as u64, Ordering::Relaxed);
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
        let workers = self.workers.load(Ordering::Relaxed);
        let wanted = chunks.saturating_sub(1).min(workers);
        for bed in &self.beds[1..=wanted] {
            bed.wake();
        }
        in_chunk(|| {
            while let Some(t) = self.take(job, 0) {
                self.run_chunk(t, false);
            }
        });
        let done = Instant::now();
        self.beds[0].wait_until(self.spin(), || self.pending.load(Ordering::Acquire) == 0);
        let ended = Instant::now();
        let mut pace = PACE.get();
        pace.waited = ended - done;
        // Workers still looking see this job too and look on; a sleeping one
        // that it was not given to sleeps on.
        let all_looking = wanted == workers || pace.awake_until.is_some_and(|until| began < until);
        pace.ran(began, ended);
        pace.awake_until = (self.may_spin && all_looking).then(|| ended + linger);
        PACE.set(pace);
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

    #[test]
    fn work_in_a_run_is_cut_finer() {
        // 40 us: under one thread's share on its own, four shares in a run.
        assert_eq!(threads_often(40, 1_000, false, 4), 0);
        assert_eq!(threads_often(40, 1_000, true, 4), 4);
        // Never more threads than items, nor than a pool has chunks for.
        assert_eq!(threads_often(3, 1_000_000, true, 4), 3);
        assert_eq!(threads_often(1000, 1_000_000, true, 40), MAX_CHUNKS);
        // Otherwise it is what `split` would do.
        for (items, ns) in [(48, 3_000), (100, 1), (7, 90_000), (1000, 5_000)] {
            let split = threads_for(items, ns).min(MAX_CHUNKS);
            assert_eq!(threads_often(items, ns, false, max_threads()), split, "{items} of {ns}");
        }
    }

    #[test]
    fn a_job_is_held_up_when_its_caller_waits_far_longer_than_one_thread_would_take() {
        let held = |took, waited, work| held_up(Duration::from_micros(took), Duration::from_micros(waited), work);
        // A lost core costs a time slice, milliseconds, spent waiting.
        assert!(held(4_000, 3_900, 40_000));
        // The wait for a sleeping worker is not that.
        assert!(!held(300, 250, 40_000));
        // Nor is work slower than estimated, which the caller does its share of.
        assert!(!held(15_000, 900, 40_000));
        assert!(!held(15_000, 14_000, 10_000_000));
        assert!(!held(0, 0, usize::MAX));
    }

    /// `start` and then `us` microseconds.
    fn after(start: Instant) -> impl Fn(u64) -> Instant {
        move |us| start + Duration::from_micros(us)
    }

    #[test]
    fn a_short_burst_is_not_a_run() {
        let at = after(Instant::now());
        let mut pace = Pace::NEW;
        assert!(!pace.finer(at(0)));
        // Two or three kernels close behind each other: not worth a wake.
        for k in 0..3 {
            pace.ran(at(30 * k), at(30 * k + 20));
            assert!(!pace.finer(at(30 * k + 25)), "after {} kernels", k + 1);
        }
        // Nor two long ones, however much time they took.
        let mut pace = Pace::NEW;
        pace.ran(at(0), at(900));
        pace.ran(at(910), at(1800));
        assert!(!pace.finer(at(1810)));
    }

    #[test]
    fn kernels_that_go_on_following_closely_are_a_run() {
        let at = after(Instant::now());
        let mut pace = Pace::NEW;
        for k in 0..40 {
            let began = 30 * k;
            assert_eq!(pace.finer(at(began)), began >= 500, "at {began} us");
            pace.ran(at(began), at(began + 20));
        }
        // A gap of `LINGER` ends it, and the next run starts from nothing.
        let later = 30 * 40 + 200;
        assert!(!pace.finer(at(later)));
        pace.ran(at(later), at(later + 20));
        assert!(!pace.finer(at(later + 25)));
    }

    #[test]
    fn workers_given_a_job_are_counted_on_while_they_look() {
        let at = after(Instant::now());
        let pace = Pace { awake_until: Some(at(100)), ..Pace::NEW };
        assert!(pace.finer(at(99)));
        assert!(!pace.finer(at(100)));
    }

    #[test]
    fn a_job_that_was_held_up_is_followed_by_a_pause_in_fine_cuts() {
        let at = after(Instant::now());
        let pace = Pace { held_up: Some(at(0)), ..Pace::NEW };
        assert!(pace.backing_off(at(99_999)));
        assert!(!pace.backing_off(at(100_000)));
        assert!(!Pace::NEW.backing_off(at(0)));
    }

    #[test]
    fn a_job_of_a_run_has_the_workers_linger() {
        let pool = Pool::start(1);
        let linger = || pool.linger_us.load(Ordering::Relaxed);
        PACE.set(Pace::NEW);
        assert!(pool.run(2, &|_| {}));
        assert_eq!(linger(), SPIN.as_micros() as u64);
        // The latest kernel is put in the future, so that a test thread that
        // loses its core here does not let the run end.
        let now = Instant::now();
        let latest = now + Duration::from_secs(60);
        PACE.set(Pace { run: Some((now - Duration::from_millis(5), latest, 10)), ..Pace::NEW });
        assert!(pool.run(2, &|_| {}));
        assert_eq!(linger(), LINGER.as_micros() as u64);
        // And the job is one more kernel of the run.
        assert_eq!(PACE.get().run.map(|(_, _, kernels)| kernels), Some(11));
        // Not on a thread that was just held up.
        PACE.set(Pace { held_up: Some(latest), ..PACE.get() });
        assert!(pool.run(2, &|_| {}));
        assert_eq!(linger(), SPIN.as_micros() as u64);
        PACE.set(Pace::NEW);
    }

    #[test]
    fn workers_are_counted_on_only_if_they_all_look_for_work() {
        let pool = Pool::start(2);
        let counted_on = || PACE.get().awake_until.is_some();
        PACE.set(Pace::NEW);
        // One of the two is given the job: the other may be asleep.
        assert!(pool.run(2, &|_| {}));
        assert!(!counted_on());
        assert!(pool.run(3, &|_| {}));
        assert_eq!(counted_on(), pool.may_spin);
        // Both were still looking when a job for one of them came.
        let soon = Instant::now() + Duration::from_secs(3600);
        PACE.set(Pace { awake_until: Some(soon), ..Pace::NEW });
        assert!(pool.run(2, &|_| {}));
        assert_eq!(counted_on(), pool.may_spin);
        PACE.set(Pace::NEW);
    }

    #[test]
    fn split_often_hands_work_to_the_pool_only_when_it_pays() {
        let pool = Pool::start(3);
        let soon = Instant::now() + Duration::from_secs(3600);
        let awake = Pace { awake_until: Some(soon), ..Pace::NEW };
        // Whether the pool was given a job says which way the work went.
        let used = |pace: Pace, ns: usize| {
            let before = pool.latest();
            PACE.set(pace);
            assert!(visits_every_item_once(|n, f| split_often_on(|| Some(pool), 4, n, ns, f), 5));
            pool.latest() != before
        };
        // 150 us of work: worth threads only if the workers are up, and not
        // just after being held up.
        assert!(used(awake, 30_000));
        assert!(!used(Pace::NEW, 30_000));
        assert!(!used(Pace { held_up: Some(soon), ..awake }, 30_000));
        // 15 us: never, and it does not count towards a run.
        assert!(!used(awake, 3_000));
        assert!(PACE.get().run.is_none());
        PACE.set(Pace::NEW);
    }

    #[test]
    fn a_shared_job_that_keeps_its_caller_waiting_marks_the_thread() {
        let pool = Pool::start(3);
        let soon = Instant::now() + Duration::from_secs(3600);
        PACE.set(Pace { awake_until: Some(soon), ..Pace::NEW });
        // 120 us of work. The caller's chunk ends once the workers have theirs,
        // which take 100 ms.
        let (started, began) = (AtomicUsize::new(0), Instant::now());
        split_often_on(|| Some(pool), 4, 4, 30_000, |chunk| {
            if chunk.start != 0 {
                started.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(100));
            }
            while chunk.start == 0 && started.load(Ordering::Relaxed) < 3 && began.elapsed() < Duration::from_secs(10) {
                std::thread::yield_now();
            }
        });
        assert!(PACE.get().held_up.is_some());
        PACE.set(Pace::NEW);
    }

    /// Shared, on its own because the pool is busy, or cut as `split` does.
    #[test]
    fn split_often_visits_every_item_once_on_any_path() {
        let pool = Pool::start(3);
        let now = Instant::now();
        let paces = [
            Pace::NEW,
            Pace { awake_until: Some(now + Duration::from_secs(60)), ..Pace::NEW },
            Pace { held_up: Some(now + Duration::from_secs(60)), ..Pace::NEW },
        ];
        for items in [1, 5, 64, 1000] {
            for pace in paces {
                PACE.set(pace);
                assert!(visits_every_item_once(|n, f| split_often_on(|| Some(pool), 4, n, 30_000, f), items), "{items}");
                PACE.set(pace);
                pool.busy.store(true, Ordering::Relaxed);
                assert!(visits_every_item_once(|n, f| split_often_on(|| Some(pool), 4, n, 30_000, f), items), "{items}");
                pool.busy.store(false, Ordering::Relaxed);
            }
        }
        PACE.set(Pace::NEW);
    }

    /// Without a pool, as in this test binary, `split_often` is `split`.
    #[test]
    fn split_often_visits_every_item_once() {
        for items in [0, 1, 5, 64, 1000] {
            for ns in [1, 1_000, 1_000_000] {
                assert!(visits_every_item_once(|n, f| split_often(n, ns, f), items), "{items} items of {ns} ns");
            }
        }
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
                std::thread::sleep(LINGER * 4);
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
