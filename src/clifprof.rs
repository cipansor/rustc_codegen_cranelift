//! Opt-in wall-clock accounting for Cranelift's own passes.
//!
//! clif installs a [`Profiler`](cranelift_codegen::timing::Profiler) that
//! routes pass timings into rustc's self-profile. That is the right thing when
//! `-Zself-profile` is used, but it costs a `SelfProfilerRef` guard per pass even
//! when the user did not ask for a profile. With `CLIF_IR_TIME=1` this
//! module installs a cheaper profiler instead: it accumulates nanoseconds per
//! pass in a thread-local array and prints one report per thread. Used to find
//! which Cranelift pass dominates compile time.

use std::any::Any;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use cranelift_codegen::timing::{NUM_PASSES, Pass, Profiler};

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Whether the cheap per-pass profiler should be installed.
pub(crate) fn enabled() -> bool {
    if ENABLED.load(Ordering::Relaxed) {
        return true;
    }
    let on = std::env::var_os("CLIF_IR_TIME").is_some();
    ENABLED.store(on, Ordering::Relaxed);
    on
}

thread_local! {
    static ACC: [Cell<u64>; NUM_PASSES] = [const { Cell::new(0) }; NUM_PASSES];
    // `Pass` has no enumeration in cranelift 0.138 (`ALL_PASSES` was removed),
    // so remember which variants were actually seen and report from that.
    static SEEN: [Cell<Option<Pass>>; NUM_PASSES] = [const { Cell::new(None) }; NUM_PASSES];
}

struct Guard {
    pass: Pass,
    start: Instant,
}

impl Drop for Guard {
    fn drop(&mut self) {
        let ns = self.start.elapsed().as_nanos() as u64;
        let idx = self.pass as usize;
        ACC.with(|a| a[idx].set(a[idx].get() + ns));
        SEEN.with(|seen| seen[idx].set(Some(self.pass)));
    }
}

pub(crate) struct PassProfiler;

impl Profiler for PassProfiler {
    fn start_pass(&self, pass: Pass) -> Box<dyn Any> {
        Box::new(Guard { pass, start: Instant::now() })
    }
}

/// Print the calling thread's per-pass totals in descending order.
pub(crate) fn report() {
    if !enabled() {
        return;
    }
    ACC.with(|acc| {
        SEEN.with(|seen| {
            let mut rows: Vec<(u64, Pass)> = (0..NUM_PASSES)
                .filter_map(|i| {
                    let ns = acc[i].replace(0);
                    let pass = seen[i].take()?;
                    (ns > 0).then_some((ns, pass))
                })
                .collect();
            rows.sort_unstable_by(|x, y| y.0.cmp(&x.0));
            let total: u64 = rows.iter().map(|r| r.0).sum();
            let mut s = format!("[cliftime] total={:.2}ms", total as f64 / 1e6);
            for (ns, pass) in rows {
                s.push_str(&format!(" {}={:.2}ms", pass.description(), ns as f64 / 1e6));
            }
            eprintln!("{s}");
        });
    });
}
