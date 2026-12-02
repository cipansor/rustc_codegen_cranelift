//! IR and CFG queries shared by more than one pass.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{self, Block, Value};

/// Successors of `b` when it ends in a `jump` or `brif`; `None` for any other
/// terminator.
pub(crate) fn term_successors(func: &ir::Function, b: Block) -> Option<Vec<Block>> {
    let term = func.layout.last_inst(b)?;
    let pool = &func.dfg.value_lists;
    match &func.dfg.insts[term] {
        ir::InstructionData::Jump { destination, .. } => Some(vec![destination.block(pool)]),
        ir::InstructionData::Brif { blocks, .. } => {
            Some(vec![blocks[0].block(pool), blocks[1].block(pool)])
        }
        _ => None,
    }
}

/// Every block referenced by a branch anywhere in `block`.
pub(crate) fn branch_targets(func: &ir::Function, block: Block) -> Vec<Block> {
    let dfg = &func.dfg;
    let mut out = Vec::new();
    for inst in func.layout.block_insts(block) {
        for call in dfg.insts[inst].branch_destination(&dfg.jump_tables, &dfg.exception_tables) {
            out.push(call.block(&dfg.value_lists));
        }
    }
    out
}

/// Whether `b` only computes values and branches: no call, store, trap or other
/// side effect.
pub(crate) fn block_is_pure(func: &ir::Function, b: Block) -> bool {
    for inst in func.layout.block_insts(b) {
        let op = func.dfg.insts[inst].opcode();
        if op.is_branch() {
            continue;
        }
        if op.is_call() || op.can_store() || op.can_trap() || op.other_side_effects() {
            return false;
        }
    }
    true
}

/// Whether `v` is a parameter of, or defined by an instruction in, one of
/// `blocks`. A `Union` value counts as defined: callers use this to reject
/// rewrites, so the conservative answer is "yes".
pub(crate) fn defined_in_blocks(func: &ir::Function, v: Value, blocks: &[Block]) -> bool {
    let dfg = &func.dfg;
    match dfg.value_def(dfg.resolve_aliases(v)) {
        ir::ValueDef::Param(b, _) => blocks.contains(&b),
        ir::ValueDef::Result(inst, _) => {
            func.layout.inst_block(inst).is_some_and(|b| blocks.contains(&b))
        }
        ir::ValueDef::Union(..) => true,
    }
}

/// The `icmp` that produces `v`, as `(condition, lhs, rhs)`.
pub(crate) fn icmp_parts(dfg: &ir::DataFlowGraph, v: Value) -> Option<(IntCC, Value, Value)> {
    let v = dfg.resolve_aliases(v);
    let ir::ValueDef::Result(inst, 0) = dfg.value_def(v) else { return None };
    match dfg.insts[inst] {
        ir::InstructionData::IntCompare { cond, args, .. } => Some((cond, args[0], args[1])),
        _ => None,
    }
}

/// The bits of the `iconst` that produces `v`.
pub(crate) fn iconst_bits(func: &ir::Function, v: Value) -> Option<u64> {
    let v = func.dfg.resolve_aliases(v);
    let ir::ValueDef::Result(inst, 0) = func.dfg.value_def(v) else { return None };
    match func.dfg.insts[inst] {
        ir::InstructionData::UnaryImm { opcode: ir::Opcode::Iconst, imm, .. } => {
            Some(imm.bits() as u64)
        }
        _ => None,
    }
}
