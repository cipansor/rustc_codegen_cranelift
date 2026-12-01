//! Inline `%Memcpy` calls whose size is a small constant.
//!
//! `ptr::copy_nonoverlapping::<u8>(src, dst, size_of::<__m256i>())` reaches the
//! IR as a call to a `#[inline]` generic helper whose body passes a *runtime*
//! count to the `memcpy` libcall. The inliner copies that body into the caller,
//! but the libcall itself stays: a `%Memcpy` of 16 or 32 bytes per AVX2 kernel
//! iteration costs a call, a size check and a general-purpose byte loop, while
//! two 16-byte vector moves do the same work inline.
//!
//! The pass rewrites such a call into load/store pairs, widest first. It runs
//! before store forwarding so the destination slot stays visible to it.

use cranelift_codegen::cursor::{Cursor, FuncCursor};
use cranelift_codegen::ir::{self, InstBuilder, LibCall, MemFlagsData, Opcode, types};

use crate::pass::{Pass, PassCtx};

/// Largest copy that is worth inlining. Above this the libcall's byte loop wins
/// over unrolled vector moves.
const MAX_BYTES: u64 = 128;

pub struct MemcpyInlinePass;

impl Pass for MemcpyInlinePass {
    fn run(&mut self, pctx: &mut PassCtx<'_>) -> bool {
        let mut changed = false;
        let blocks: Vec<ir::Block> = pctx.ctx.func.layout.blocks().collect();
        for block in blocks {
            let insts: Vec<ir::Inst> = pctx.ctx.func.layout.block_insts(block).collect();
            // A volatile copy is emitted as `fence; call %Memcpy`; rewriting it
            // into plain moves would drop both the fence's ordering and the
            // volatility, so the rest of the block is left alone.
            let mut saw_fence = false;
            for inst in insts {
                let opcode = pctx.ctx.func.dfg.insts[inst].opcode();
                if opcode == Opcode::Fence {
                    saw_fence = true;
                    continue;
                }
                if saw_fence || opcode != Opcode::Call {
                    continue;
                }
                let ir::InstructionData::Call { func_ref, args, .. } =
                    pctx.ctx.func.dfg.insts[inst]
                else {
                    continue;
                };
                if pctx.ctx.func.dfg.ext_funcs[func_ref].name
                    != ir::ExternalName::LibCall(LibCall::Memcpy)
                {
                    continue;
                }
                let args: Vec<ir::Value> = args.as_slice(&pctx.ctx.func.dfg.value_lists).to_vec();
                let [dst, src, size] = args[..] else { continue };
                let Some(bytes) = super::util::iconst_bits(&pctx.ctx.func, size) else {
                    continue;
                };
                let vectors = crate::common::has_baseline_vectors(&*pctx.module);
                let Some(plan) = chunk_plan(bytes, vectors) else { continue };
                let mut pos = FuncCursor::new(&mut pctx.ctx.func).at_inst(inst);
                for (offset, ty) in plan {
                    let val = pos.ins().load(ty, MemFlagsData::new(), src, offset);
                    pos.ins().store(MemFlagsData::new(), val, dst, offset);
                }
                pos.func.layout.remove_inst(inst);
                changed = true;
            }
        }
        changed
    }
}

/// Split a constant copy size into `(offset, type)` moves, widest first.
///
/// clif's aggregate copies are 40, 56 or 72 bytes as often as they are a clean
/// multiple of 16 (`Option<Vec>`, `RawTableInner` bookkeeping), and the tail is
/// what forced the libcall there. `None` for a size not worth inlining.
fn chunk_plan(bytes: u64, vectors: bool) -> Option<Vec<(i32, types::Type)>> {
    if bytes == 0 || bytes > MAX_BYTES {
        return None;
    }
    let mut plan = Vec::new();
    let mut offset = 0u64;
    let mut left = bytes;
    // A baseline ISA without vector registers (riscv64, arm) cannot lower a
    // 16-byte move, so those sizes go through the integer chunks below.
    let chunk = if vectors { 16 } else { 8 };
    while left >= chunk {
        plan.push((offset as i32, if vectors { types::I8X16 } else { types::I64 }));
        offset += chunk;
        left -= chunk;
    }
    for (size, ty) in [(8, types::I64), (4, types::I32), (2, types::I16), (1, types::I8)] {
        if left >= size {
            plan.push((offset as i32, ty));
            offset += size;
            left -= size;
        }
    }
    (left == 0).then_some(plan)
}
