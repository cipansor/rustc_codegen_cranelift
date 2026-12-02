//! Process-wide tunables, read from the environment once.
//!
//! The CLIF passes run once per function, so a `std::env` lookup inside a pass
//! is paid thousands of times per crate. `std::env::var` locks a global map on
//! every call, which showed up as a measurable share of the pass cost. Every
//! knob is read exactly once here, on first use, and cached for the process.

use std::sync::OnceLock;

fn var(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

fn flag(name: &str) -> bool {
    std::env::var_os(name).is_some()
}

/// Whether the runtime-optimising pass pipeline and inliner should run. Set
/// once by the codegen backend from `-C opt-level` (`opt-level=0` -> `false`,
/// matching the standard "fastest build / debug" mode of rustc, LLVM and
/// cg_clif). Defaults to `true` if the backend never sets it.
static OPTIMIZE_FOR_RUNTIME: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Record the decision derived from `-C opt-level`. Called once during ISA
/// setup, before any function is compiled.
pub fn set_optimize_for_runtime(optimize: bool) {
    let _ = OPTIMIZE_FOR_RUNTIME.set(optimize);
}

/// Whether the runtime-optimising pass pipeline and inliner should run.
pub fn optimize_for_runtime() -> bool {
    *OPTIMIZE_FOR_RUNTIME.get().unwrap_or(&true)
}

/// Whether the store-forwarding pass runs at all (`CLIF_NO_STORE_FWD` off).
pub fn store_forward_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !flag("CLIF_NO_STORE_FWD"))
}

/// Whether the divisibility-test pass runs at all (`CLIF_NO_DIVTEST` off).
pub fn div_test_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !flag("CLIF_NO_DIVTEST"))
}

/// Whether the if-conversion pass runs at all (`CLIF_NO_IFCONV` off).
pub fn if_convert_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !flag("CLIF_NO_IFCONV"))
}

/// Per-function store-forwarding timing output (`CLIF_SF_TIME`).
pub fn store_forward_time() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| flag("CLIF_SF_TIME"))
}

/// Whether store forwarding reports what it did per function (`CLIF_SF_DEBUG`),
/// including a provenance walk that was truncated.
pub fn store_forward_debug() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| flag("CLIF_SF_DEBUG"))
}

/// Substring of function names the store-forwarding pass skips (`CLIF_SF_SKIP`).
pub fn store_forward_skip() -> Option<&'static str> {
    static V: OnceLock<Option<String>> = OnceLock::new();
    V.get_or_init(|| var("CLIF_SF_SKIP")).as_deref()
}

/// Whether the cross-block dataflow of store forwarding is enabled.
pub fn store_forward_cross_block() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !flag("CLIF_SF_NO_CBE"))
}

/// Whether `Rvalue::Repeat` may lower to a memset (`CLIF_NO_REPEAT_MEMSET`).
pub fn repeat_memset() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !flag("CLIF_NO_REPEAT_MEMSET"))
}

/// Instruction-count budget above which the cross-block dataflow is skipped.
pub fn store_forward_cbe_max() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| match var("CLIF_SF_CBE_MAX") {
        Some(v) => v.parse().unwrap_or(usize::MAX),
        None => crate::passes::store_forward::CBE_MAX_INSTS,
    })
}

/// Largest callee (in CLIF instructions) the inliner accepts (`CLIF_INLINE_MAX`).
pub fn inline_max_insts() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| match var("CLIF_INLINE_MAX") {
        Some(v) => v.parse().unwrap_or(crate::passes::inliner::MAX_CALLEE_INSTS),
        None => crate::passes::inliner::MAX_CALLEE_INSTS,
    })
}

/// Largest *leaf* callee (no calls of its own) the inliner accepts
/// (`CLIF_INLINE_LEAF_MAX`).
///
/// A leaf body is pure computation: once inlined, it exposes its arithmetic to
/// the caller's passes and lets the register allocator keep values in registers
/// across the former call boundary, which is where the runtime win comes from.
/// Non-leaf bodies mainly move a call around and can still be duplicated
/// cheaply, so they keep the smaller [`inline_max_insts`] cap.
pub fn inline_leaf_max_insts() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| match var("CLIF_INLINE_LEAF_MAX") {
        Some(v) => v.parse().unwrap_or(crate::passes::inliner::MAX_LEAF_INSTS),
        None => crate::passes::inliner::MAX_LEAF_INSTS,
    })
}

/// Maximum times one callee may be inlined per caller (`CLIF_INLINE_USES`).
pub fn inline_max_uses() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| match var("CLIF_INLINE_USES") {
        Some(v) => v.parse().unwrap_or(crate::passes::inliner::MAX_CALLEE_USES),
        None => crate::passes::inliner::MAX_CALLEE_USES,
    })
}

/// Whether trivial leaves bypass the per-caller use cap (`CLIF_INLINE_NO_TRIVIAL` off).
pub fn inline_trivial_leaf() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !flag("CLIF_INLINE_NO_TRIVIAL"))
}

/// Instruction cap for the trivial-leaf exemption (`CLIF_INLINE_TRIVIAL_MAX`).
pub fn inline_trivial_max_insts() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| match var("CLIF_INLINE_TRIVIAL_MAX") {
        Some(v) => v.parse().unwrap_or(crate::passes::inliner::TRIVIAL_LEAF_INSTS),
        None => crate::passes::inliner::TRIVIAL_LEAF_INSTS,
    })
}

/// Loop unroll factor (`CLIF_UNROLL`).
pub fn unroll_factor() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| match var("CLIF_UNROLL") {
        Some(v) => v.parse().unwrap_or(crate::passes::unroll::UNROLL_FACTOR),
        None => crate::passes::unroll::UNROLL_FACTOR,
    })
}

/// Partial-reassociation factor for loops whose other state is a reduction or a
/// recomputable atom (`CLIF_PARTIAL`).
pub fn partial_factor() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| match var("CLIF_PARTIAL") {
        Some(v) => v.parse().unwrap_or(crate::passes::unroll::PARTIAL_FACTOR),
        None => crate::passes::unroll::PARTIAL_FACTOR,
    })
}

/// Per-function IR dump in the unroller (`CLIF_UNROLL_DEBUG`).
pub fn unroll_debug() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| flag("CLIF_UNROLL_DEBUG"))
}

/// Lane-transform debug output (`CLIF_LANE_DEBUG`).
pub fn lane_debug() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| flag("CLIF_LANE_DEBUG"))
}

/// Disable the u64->f64 narrowing rewrite (`CLIF_NO_NARROW_FCVT`).
pub fn no_narrow_fcvt() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| flag("CLIF_NO_NARROW_FCVT"))
}

/// Whether the LCG lane transform runs (`CLIF_NO_LANES` off).
pub fn lanes_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !flag("CLIF_NO_LANES"))
}

/// Whether the unroller may model a bitwise op (`i | k`) as a recomputable atom
/// (`CLIF_NO_ATOM` disables it for bisecting).
pub fn atom_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !flag("CLIF_NO_ATOM"))
}

/// Whether if-conversion may speculate a saturating float conversion
/// (`CLIF_NO_IFCONV_SAT` disables). It is a handful of ALU ops on x86 and it
/// guards the common `acc ^= f as u64` arm; refusing it keeps the loop body
/// branchy.
pub fn if_convert_saturating() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !flag("CLIF_NO_IFCONV_SAT"))
}

/// Whether the unroller may clone the loop body (`CLIF_NO_UNROLL_CLONE` off).
pub fn unroll_clone() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !flag("CLIF_NO_UNROLL_CLONE"))
}

/// How many copies of the loop body the clone path emits (`CLIF_CLONE_FACTOR`,
/// default 4). Cloning amortizes the loop's test and back-jump over several
/// independent iterations, which is what keeps a latency-bound kernel's
/// execution units busy; it does not shorten a carried dependency chain, so the
/// affine paths keep their own (much larger) factor.
/// Widest lane count the LCG transform may split a loop into
/// (`CLIF_LANE_FACTOR`, default 6). The pass takes the largest even factor that
/// divides the trip count, so this only caps the search; each lane carries its
/// own accumulator and forcing term, which is what bounds it in practice.
pub fn lane_factor() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| match var("CLIF_LANE_FACTOR") {
        Some(v) => v.parse().unwrap_or(6).max(1),
        None => 6,
    })
}

pub fn clone_factor() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| match var("CLIF_CLONE_FACTOR") {
        Some(v) => v.parse().unwrap_or(crate::passes::unroll::CLONE_FACTOR),
        None => crate::passes::unroll::CLONE_FACTOR,
    })
}

/// Clone factor for a float reduction. The body of such a loop is a latency
/// chain, so the copies keep scaling until the reorder buffer is full; measured
/// on a `f32` dot product: 4 -> 6.6 ms, 8 -> 5.2, 12 -> 4.7, 16 -> 4.5, 24 -> 5.0.
pub fn float_clone_factor() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| match var("CLIF_FLOAT_CLONE_FACTOR") {
        Some(v) => v.parse().unwrap_or(crate::passes::unroll::FLOAT_CLONE_FACTOR),
        None => crate::passes::unroll::FLOAT_CLONE_FACTOR,
    })
}

/// Whether the unroller fuses a jump-only successor block into its predecessor
/// (`CLIF_NO_MERGE` disables it).
pub fn merge_blocks_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !flag("CLIF_NO_MERGE"))
}

/// Whether bounds checks in side-effect-free counted loops are removed by
/// clamping the loop bound to the length.
///
/// Off by default: the rewrite is not stable yet (it trips the egraph with a
/// dangling operand on some inputs), so `CLIF_BCE=1` opts in for experiments.
pub fn bounds_check_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| flag("CLIF_BCE"))
}

/// Whether loops that compute nothing are removed (`CLIF_NO_DEAD_LOOP`
/// disables it). rustc's drop elaboration emits a per-element loop for every
/// slice drop, even when the element needs no drop.
pub fn dead_loop_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !flag("CLIF_NO_DEAD_LOOP"))
}

/// Whether the unroller collapses trivial forwarding latches
/// (`CLIF_NO_COLLAPSE` off).
pub fn collapse_forwarders_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !flag("CLIF_NO_COLLAPSE"))
}

/// Whether rotation applies to every matching loop (`CLIF_ROTATE_ALL`), not
/// just call-bound ones.
pub fn rotate_all() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| flag("CLIF_ROTATE_ALL"))
}

/// Whether the loop-rotation pass runs (`CLIF_NO_ROTATE` disables it).
pub fn rotate_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !flag("CLIF_NO_ROTATE"))
}

/// Cranelift `opt_level` override (`CLIF_OPT_LEVEL`).
pub fn opt_level() -> Option<&'static str> {
    static V: OnceLock<Option<String>> = OnceLock::new();
    V.get_or_init(|| var("CLIF_OPT_LEVEL")).as_deref()
}

/// Inliner growth budget as a percentage of the caller size (`CLIF_INLINE_GROWTH`).
pub fn inline_growth_pct() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| match var("CLIF_INLINE_GROWTH") {
        Some(v) => v.parse().unwrap_or(crate::passes::inliner::GROWTH_PCT),
        None => crate::passes::inliner::GROWTH_PCT,
    })
}

/// Whether small `match`es lower to a compare chain instead of a jump table
/// (`CLIF_NO_SMALL_SWITCH` disables it).
pub fn small_switch_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !flag("CLIF_NO_SMALL_SWITCH"))
}

/// Whether small callees in the same codegen unit are inlined into their
/// callers (`CLIF_NO_CODEGEN_INLINE` disables it).
pub fn codegen_inline_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !flag("CLIF_NO_CODEGEN_INLINE"))
}

/// Whether the recursive-linear-recurrence pass runs (`CLIF_NO_REC_LOOP`
/// disables it).
pub fn rec_loop_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !flag("CLIF_NO_REC_LOOP"))
}

/// Whether the `sin`+`cos` fusion pass runs (`CLIF_NO_SINCOS` disables it).
pub fn sincos_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !flag("CLIF_NO_SINCOS"))
}

/// Whether x86 float truncation may go through a saturating int conversion
/// (`CLIF_NO_TRUNC_INT` disables it).
pub fn trunc_int_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !flag("CLIF_NO_TRUNC_INT"))
}

/// Extra inlining budget a caller may spend on hot callees only
/// (`CLIF_NO_HOT_INLINE` lifts the cap for bisecting).
pub fn hot_inline_budget() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        if flag("CLIF_NO_HOT_INLINE") { usize::MAX } else { crate::passes::inliner::HOT_CALLS }
    })
}

/// Per-call-site reporting of the bounds-check pass (`CLIF_BCE_DEBUG`).
pub fn bounds_check_debug() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| flag("CLIF_BCE_DEBUG"))
}
