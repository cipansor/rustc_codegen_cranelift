//! Dead-loop elimination.
//!
//! rustc's drop elaboration turns the drop of a slice into a per-element loop
//! (`_7 = 0; loop { if _7 == len { break } drop((*_8)); _7 += 1 }`) even when the
//! element needs no drop, so `drop` of a `Vec<f32>` walks the whole length with
//! an empty body. `Vec`, `String`, `Box<[T]>` and array drops all take that path,
//! and in a program that drops a 4M-element vector it is a full O(n) spin loop.
//!
//! LLVM deletes such loops (`LoopDeletion`); CLIF has no equivalent pass, so
//! the backend emitted the counter verbatim. A loop is deleted here when it
//! computes nothing: no block in it has a side effect, every terminator stays
//! inside the loop or takes the single exit edge, and no value it defines is used
//! outside it. The preheader then jumps straight to the exit.

use std::collections::{BTreeMap, BTreeSet};

use cranelift_codegen::ir::{self, Block, Inst, Value};

use super::util::{block_is_pure, iconst_bits, term_successors};

fn predecessor_map(func: &ir::Function) -> BTreeMap<Block, Vec<Block>> {
    let mut map: BTreeMap<Block, Vec<Block>> = BTreeMap::new();
    for b in func.layout.blocks() {
        map.entry(b).or_default();
        if let Some(succs) = term_successors(func, b) {
            for s in succs {
                map.entry(s).or_default().push(b);
            }
        }
    }
    map
}

/// Conservative termination check: the header's `brif` must compare a header
/// parameter against a loop-invariant bound, and the back edge must advance that
/// parameter by exactly one. A non-unit step (e.g. `i += 2` toward an odd bound)
/// or a `>`-style test may never reach the exit, so such loops are left in place
/// rather than turned into a fall-through.
fn advances_counter_by_one(
    func: &ir::Function,
    h: Block,
    region: &BTreeSet<Block>,
    pool: &ir::ValueListPool,
) -> bool {
    use ir::condcodes::IntCC;
    let Some(term) = func.layout.last_inst(h) else { return false };
    let ir::InstructionData::Brif { arg, .. } = &func.dfg.insts[term] else { return false };
    let cond = func.dfg.resolve_aliases(*arg);
    let ir::ValueDef::Result(cinst, 0) = func.dfg.value_def(cond) else { return false };
    let ir::InstructionData::IntCompare { cond: cc, args, .. } = &func.dfg.insts[cinst] else {
        return false;
    };
    // Only "increasing toward the bound" comparisons can terminate with a +1
    // step, and only when `+1` cannot wrap past the exit: for
    // `while i <= u64::MAX { i = i.wrapping_add(1) }` the exit is unreachable,
    // so deleting the loop would turn a hang into a return. `<` is safe because
    // entering the body proves `iv < bound`; `<=` needs a constant bound below
    // the type's maximum, and `==`/`!=` need a constant to prove it is reached.
    if !matches!(
        cc,
        IntCC::Equal
            | IntCC::NotEqual
            | IntCC::UnsignedLessThan
            | IntCC::UnsignedLessThanOrEqual
            | IntCC::SignedLessThan
            | IntCC::SignedLessThanOrEqual
    ) {
        return false;
    }
    let params = func.dfg.block_params(h);
    let inv = |v: ir::Value| !defined_in_region(func, region, func.dfg.resolve_aliases(v));
    let is_param = |v: ir::Value| params.contains(&func.dfg.resolve_aliases(v));
    let iv = if is_param(args[0]) && inv(args[1]) {
        func.dfg.resolve_aliases(args[0])
    } else if is_param(args[1]) && inv(args[0]) {
        func.dfg.resolve_aliases(args[1])
    } else {
        return false;
    };
    let Some(pos) = params.iter().position(|p| func.dfg.resolve_aliases(*p) == iv) else {
        return false;
    };
    let bound = if func.dfg.resolve_aliases(args[0]) == iv { args[1] } else { args[0] };
    let bound_bits = iconst_bits(func, bound);
    let width = func.dfg.value_type(bound).bits();
    let terminates = match cc {
        IntCC::UnsignedLessThan | IntCC::SignedLessThan => true,
        IntCC::UnsignedLessThanOrEqual => {
            bound_bits.is_some_and(|c| c < u64::MAX >> (64 - width))
        }
        IntCC::SignedLessThanOrEqual => bound_bits
            .is_some_and(|c| (c as i64) < (i64::MAX >> (64 - width))),
        IntCC::Equal | IntCC::NotEqual => bound_bits.is_some(),
        _ => false,
    };
    if !terminates {
        return false;
    }
    for &b in region {
        if b == h {
            continue;
        }
        let Some(succs) = term_successors(func, b) else { continue };
        if !succs.contains(&h) {
            continue;
        }
        let Some(lterm) = func.layout.last_inst(b) else { return false };
        let ir::InstructionData::Jump { destination, .. } = &func.dfg.insts[lterm] else {
            return false;
        };
        if destination.block(pool) != h {
            return false;
        }
        let Some(new_iv) = destination.args(pool).filter_map(|a| a.as_value()).nth(pos) else {
            return false;
        };
        return is_add_one(func, iv, new_iv);
    }
    false
}

fn defined_in_region(func: &ir::Function, region: &BTreeSet<Block>, v: ir::Value) -> bool {
    match func.dfg.value_def(v) {
        ir::ValueDef::Param(b, _) => region.contains(&b),
        ir::ValueDef::Result(inst, _) => {
            func.layout.inst_block(inst).is_some_and(|b| region.contains(&b))
        }
        // `Union` (multi-result grouping) and any future variant: treat as
        // defined in the region so the termination check stays conservative.
        _ => true,
    }
}

fn is_add_one(func: &ir::Function, iv: ir::Value, v: ir::Value) -> bool {
    let v = func.dfg.resolve_aliases(v);
    let ir::ValueDef::Result(inst, 0) = func.dfg.value_def(v) else { return false };
    let ir::InstructionData::Binary { opcode: ir::Opcode::Iadd, args, .. } = &func.dfg.insts[inst]
    else {
        return false;
    };
    let one = |x: ir::Value| -> bool {
        let x = func.dfg.resolve_aliases(x);
        let ir::ValueDef::Result(i, 0) = func.dfg.value_def(x) else { return false };
        matches!(&func.dfg.insts[i], ir::InstructionData::UnaryImm { opcode: ir::Opcode::Iconst, imm, .. } if imm.bits() == 1)
    };
    (func.dfg.resolve_aliases(args[0]) == iv && one(args[1]))
        || (func.dfg.resolve_aliases(args[1]) == iv && one(args[0]))
}

/// Point `inst` at `target` with no arguments: the exit is entered with an empty
/// argument list, which is what the loop's own exit edge passes.
fn retarget(func: &mut ir::Function, inst: Inst, target: Block) {
    let mut pool = std::mem::take(&mut func.dfg.value_lists);
    if let ir::InstructionData::Jump { destination, .. } = &mut func.dfg.insts[inst] {
        *destination = ir::BlockCall::new(target, [], &mut pool);
    }
    func.dfg.value_lists = pool;
}

/// `(preheader, exit, body blocks)` when the loop at `h` computes nothing.
fn dead_loop(
    func: &ir::Function,
    h: Block,
    preds: &BTreeMap<Block, Vec<Block>>,
) -> Option<(Block, Block, Vec<Block>)> {
    let term = func.layout.last_inst(h)?;
    let ir::InstructionData::Brif { blocks, .. } = func.dfg.insts[term] else {
        return None;
    };
    let pool = &func.dfg.value_lists;
    let (side_a, side_b) = (0, 1);
    // One arm stays in the loop, the other is the only exit.
    for (body_side, exit_side) in [(side_a, side_b), (side_b, side_a)] {
        let body = blocks[body_side].block(pool);
        let exit = blocks[exit_side].block(pool);
        if body == exit || body == h || exit == h {
            continue;
        }
        if blocks[exit_side].args(pool).count() != 0 || !func.dfg.block_params(exit).is_empty() {
            continue;
        }
        // The header is removed as part of the region, so it must be
        // side-effect-free too: its condition may write memory (e.g.
        // `while { *out = 7; i < n } { .. }`), which must not be dropped.
        if !block_is_pure(func, h) {
            continue;
        }
        // Region = everything reachable from the body without entering the exit.
        let mut region: BTreeSet<Block> = BTreeSet::new();
        region.insert(h);
        let mut work = vec![body];
        let mut closed = true;
        while let Some(b) = work.pop() {
            if b == exit || b == h || region.contains(&b) {
                continue;
            }
            if !func.layout.is_block_inserted(b) || !block_is_pure(func, b) {
                closed = false;
                break;
            }
            let Some(succs) = term_successors(func, b) else {
                closed = false;
                break;
            };
            if succs.iter().any(|s| *s != exit && *s != h && !func.layout.is_block_inserted(*s)) {
                closed = false;
                break;
            }
            region.insert(b);
            for s in succs {
                if s != exit {
                    work.push(s);
                }
            }
        }
        if !closed {
            continue;
        }
        // The exit is reached only from the header, and every block of the loop
        // is entered only from inside it (plus the preheader for the header).
        let outside: Vec<Block> = preds
            .get(&h)
            .map(|p| p.iter().copied().filter(|b| !region.contains(b)).collect())
            .unwrap_or_default();
        if outside.len() != 1 {
            continue;
        }
        let preheader = outside[0];
        if region.contains(&preheader) || preheader == exit {
            continue;
        }
        let preheader_term = func.layout.last_inst(preheader)?;
        if !matches!(
            &func.dfg.insts[preheader_term],
            ir::InstructionData::Jump { destination, .. }
                if destination.block(pool) == h
        ) {
            continue;
        }
        let mut ok = true;
        for &b in &region {
            if b == h {
                continue;
            }
            if preds.get(&b).map(|p| p.iter().any(|x| !region.contains(x))).unwrap_or(true) {
                ok = false;
                break;
            }
            // A block may leave the loop only through the header's exit edge.
            let Some(succs) = term_successors(func, b) else {
                ok = false;
                break;
            };
            if b != h && succs.iter().any(|s| *s == exit) {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        // Nothing the loop computes may be read after it.
        let mut defined: BTreeSet<Value> = BTreeSet::new();
        for &b in &region {
            for &p in func.dfg.block_params(b) {
                defined.insert(func.dfg.resolve_aliases(p));
            }
            for inst in func.layout.block_insts(b) {
                for &r in func.dfg.inst_results(inst) {
                    defined.insert(func.dfg.resolve_aliases(r));
                }
            }
        }
        // `arguments()` does not include branch arguments, and clif threads
        // loop state through them, so both have to be scanned.
        let mut escapes = false;
        for b in func.layout.blocks() {
            if region.contains(&b) {
                continue;
            }
            for inst in func.layout.block_insts(b) {
                let data = &func.dfg.insts[inst];
                let direct = data.arguments(pool).iter().copied();
                let mut branch_args: Vec<Value> = Vec::new();
                let mut push = |call: &ir::BlockCall| {
                    branch_args.extend(call.args(pool).filter_map(|a| a.as_value()));
                };
                match data {
                    ir::InstructionData::Jump { destination, .. } => push(destination),
                    ir::InstructionData::Brif { blocks, .. } => {
                        push(&blocks[0]);
                        push(&blocks[1]);
                    }
                    _ => {}
                }
                if direct.chain(branch_args).any(|a| defined.contains(&func.dfg.resolve_aliases(a)))
                {
                    escapes = true;
                    break;
                }
            }
            if escapes {
                break;
            }
        }
        if escapes {
            continue;
        }
        // Only delete the loop when the counter provably reaches the exit.
        if !advances_counter_by_one(func, h, &region, pool) {
            continue;
        }
        return Some((preheader, exit, region.into_iter().collect()));
    }
    None
}

/// Returns whether any loop was removed.
pub fn run(func: &mut ir::Function) -> bool {
    let mut changed = false;
    'outer: loop {
        let preds = predecessor_map(func);
        for h in func.layout.blocks().collect::<Vec<_>>() {
            if !func.layout.is_block_inserted(h) {
                continue;
            }
            let Some((preheader, exit, region)) = dead_loop(func, h, &preds) else {
                continue;
            };
            if crate::tunables::unroll_debug() {
                eprintln!("[dead_loop] {:?} -> {:?} ({} blocks)", h, exit, region.len());
            }
            let Some(term) = func.layout.last_inst(preheader) else { continue };
            retarget(func, term, exit);
            for b in region {
                if func.layout.is_block_inserted(b) {
                    func.layout.remove_block_and_insts(b);
                }
            }
            changed = true;
            continue 'outer;
        }
        break;
    }
    changed
}
