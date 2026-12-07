//! A tiny persistent thread pool tuned for the inference loop: hundreds of short
//! parallel-for calls per token. Workers spin briefly before sleeping so the
//! wake-up latency between consecutive matmuls stays in the microseconds.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

type TaskFn = dyn Fn(usize) + Sync;

struct Job {
    // Erased `&TaskFn`. Only dereferenced while the submitting call is blocked
    // waiting for `done == ntasks`, so the borrow is always alive.
    f: *const TaskFn,
    ntasks: usize,
    next: AtomicUsize,
    done: AtomicUsize,
}
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

impl Job {
    fn work(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.ntasks {
                return;
            }
            unsafe { (*self.f)(i) };
            self.done.fetch_add(1, Ordering::Release);
        }
    }
}

struct Shared {
    gen: AtomicU64,
    slot: Mutex<(u64, Option<Arc<Job>>, bool)>,
    cv: Condvar,
}

pub struct Pool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    threads: usize,
}

impl Pool {
    pub fn new(threads: usize) -> Pool {
        let threads = threads.max(1);
        let shared = Arc::new(Shared {
            gen: AtomicU64::new(0),
            slot: Mutex::new((0, None, false)),
            cv: Condvar::new(),
        });
        let handles = (1..threads)
            .map(|_| {
                let sh = shared.clone();
                std::thread::spawn(move || worker(sh))
            })
            .collect();
        Pool {
            shared,
            handles,
            threads,
        }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Run `f(0..ntasks)` across the pool and the calling thread.
    pub fn run(&self, ntasks: usize, f: &(dyn Fn(usize) + Sync)) {
        if ntasks == 0 {
            return;
        }
        if self.threads == 1 || ntasks == 1 {
            (0..ntasks).for_each(f);
            return;
        }
        let f: *const TaskFn =
            unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), *const TaskFn>(f) };
        let job = Arc::new(Job {
            f,
            ntasks,
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
        });
        {
            let mut s = self.shared.slot.lock().unwrap();
            s.0 += 1;
            s.1 = Some(job.clone());
            self.shared.gen.store(s.0, Ordering::Release);
        }
        self.shared.cv.notify_all();
        job.work();
        while job.done.load(Ordering::Acquire) < ntasks {
            std::hint::spin_loop();
        }
    }

    /// Parallel for over `n` items in contiguous chunks.
    pub fn chunks(&self, n: usize, min_chunk: usize, f: &(dyn Fn(usize, usize) + Sync)) {
        let tasks = (n / min_chunk.max(1)).clamp(1, self.threads * 4);
        let per = n.div_ceil(tasks);
        let tasks = n.div_ceil(per.max(1));
        self.run(tasks, &|t| {
            let s = t * per;
            let e = (s + per).min(n);
            if s < e {
                f(s, e)
            }
        });
    }
}

fn worker(sh: Arc<Shared>) {
    let mut seen = 0u64;
    loop {
        let mut spins = 0u32;
        while sh.gen.load(Ordering::Acquire) == seen && spins < 200_000 {
            std::hint::spin_loop();
            spins += 1;
        }
        let job = {
            let mut s = sh.slot.lock().unwrap();
            while s.0 == seen && !s.2 {
                s = sh.cv.wait(s).unwrap();
            }
            if s.2 {
                return;
            }
            seen = s.0;
            s.1.clone()
        };
        if let Some(j) = job {
            j.work();
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.slot.lock().unwrap().2 = true;
        self.shared.cv.notify_all();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn runs_every_task_exactly_once() {
        let pool = Pool::new(4);
        for round in 0..2000 {
            let n = 1 + round % 37;
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool.run(n, &|i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
        }
    }
}
