//! First-party optimization passes and their `Pass` adapters.
//!
//! An adapter owns its disable switch and the cheap pre-scan of the function, so
//! a pass that cannot apply costs nothing: the switch is checked before any walk
//! and the opcode pre-scan before the pass's own setup (use-count maps, CFG
//! construction).

pub mod block_mem_forward;
pub mod bounds_check;
pub mod dead_loop;
pub mod div_test;
pub mod if_convert;
pub mod inliner;
pub mod memcpy_inline;
pub mod rec_loop;
pub mod rotate;
pub mod sincos;
pub mod store_forward;
pub mod unroll;

pub(crate) mod util;

use cranelift_codegen::ir::{self, Opcode};

use crate::pass::{Pass, PassCtx};
use crate::passtime;

/// Cheap necessary-condition prefilter: does any instruction use `want`? An
/// opcode-only walk is far cheaper than the per-pass setup (use-count maps,
/// CFG/dominator construction) the pass would otherwise run before finding
/// nothing, and the vast majority of functions do not contain the opcode a
/// given pass looks for.
fn has_opcode(func: &ir::Function, want: Opcode) -> bool {
    func.layout
        .blocks()
        .any(|b| func.layout.block_insts(b).any(|i| func.dfg.insts[i].opcode() == want))
}

pub struct BoundsCheckPass;

impl Pass for BoundsCheckPass {
    fn run(&mut self, pctx: &mut PassCtx<'_>) -> bool {
        if !crate::tunables::bounds_check_enabled() {
            return false;
        }
        bounds_check::run(&mut pctx.ctx.func)
    }
}

pub struct DeadLoopPass;

impl Pass for DeadLoopPass {
    fn run(&mut self, pctx: &mut PassCtx<'_>) -> bool {
        if !crate::tunables::dead_loop_enabled() {
            return false;
        }
        dead_loop::run(&mut pctx.ctx.func)
    }
}

pub struct RecLoopPass;

impl Pass for RecLoopPass {
    fn run(&mut self, pctx: &mut PassCtx<'_>) -> bool {
        if !crate::tunables::rec_loop_enabled() {
            return false;
        }
        // `rec_loop::try_match` already rejects non-recursive functions at the
        // entry terminator (O(1)); a full opcode pre-scan here would be *slower*
        // for call-free straight-line functions, so time it directly.
        passtime::time(passtime::REC_LOOP, || rec_loop::run(&mut pctx.ctx.func))
    }
}

pub struct StoreForwardPass;

impl Pass for StoreForwardPass {
    fn run(&mut self, pctx: &mut PassCtx<'_>) -> bool {
        if !crate::tunables::store_forward_enabled() {
            return false;
        }
        let endianness = pctx.module.isa().endianness();
        passtime::time(passtime::STORE_FORWARD, || {
            store_forward::run(&mut pctx.ctx.func, endianness, pctx.analyses);
        });
        // `store_forward::run` does not report whether it forwarded anything.
        true
    }
}

pub struct DivTestPass;

impl Pass for DivTestPass {
    fn run(&mut self, pctx: &mut PassCtx<'_>) -> bool {
        // Respect the disable switch before doing any work: a disabled pass must
        // cost nothing, not even the opcode pre-scan.
        if !crate::tunables::div_test_enabled() {
            return false;
        }
        // The pre-scan is inside the timer so the reported time includes it, and
        // the closure's result is the pass result: `div_test::run` reports
        // whether it rewrote anything, so a function with no candidate or a
        // rejected function both yield `false`.
        passtime::time(passtime::DIV_TEST, || {
            if has_opcode(&pctx.ctx.func, Opcode::Urem) {
                div_test::run(&mut pctx.ctx.func)
            } else {
                false
            }
        })
    }
}

pub struct IfConvertPass;

impl Pass for IfConvertPass {
    fn run(&mut self, pctx: &mut PassCtx<'_>) -> bool {
        if !crate::tunables::if_convert_enabled() {
            return false;
        }
        // A two-way diamond needs a head, two arms and a join (>=3 blocks) and a
        // `brif` head; skip otherwise. The block-count check and the opcode scan
        // are inside the timer so the reported time includes them, and the
        // closure's result is the pass result (`if_convert::run` reports whether
        // it converted a diamond).
        passtime::time(passtime::IF_CONVERT, || {
            if pctx.ctx.func.layout.blocks().nth(2).is_some()
                && has_opcode(&pctx.ctx.func, Opcode::Brif)
            {
                if_convert::run(&mut pctx.ctx.func, pctx.analyses)
            } else {
                false
            }
        })
    }
}

pub struct UnrollPass;

impl Pass for UnrollPass {
    fn run(&mut self, pctx: &mut PassCtx<'_>) -> bool {
        // `unroll::run` also does the loop-independent `narrow_uint_fcvt` rewrite,
        // which applies to any function, so it must not be skipped on small
        // functions.
        passtime::time(passtime::UNROLL, || unroll::run(&mut pctx.ctx.func, pctx.analyses));
        // `unroll::run` does not report whether it rewrote a loop.
        true
    }
}

pub struct RotatePass;

impl Pass for RotatePass {
    fn run(&mut self, pctx: &mut PassCtx<'_>) -> bool {
        if !crate::tunables::rotate_enabled() {
            return false;
        }
        // A single-block function has no back edge to rotate.
        if pctx.ctx.func.layout.blocks().nth(1).is_none() {
            return false;
        }
        passtime::time(passtime::ROTATE, || rotate::run(&mut pctx.ctx.func));
        // `rotate::run` does not report whether it rotated a loop.
        true
    }
}

pub struct SincosPass;

impl Pass for SincosPass {
    fn run(&mut self, pctx: &mut PassCtx<'_>) -> bool {
        if !crate::tunables::sincos_enabled() {
            return false;
        }
        // `sincos::run` already does one cheap walk to find sin/cos calls; a
        // separate Call pre-scan would add a walk, so time it directly.
        passtime::time(passtime::SINCOS, || {
            sincos::run(&mut *pctx.module, &mut pctx.ctx.func, pctx.analyses)
        })
    }
}

pub use block_mem_forward::BlockMemForwardPass;
pub use memcpy_inline::MemcpyInlinePass;
