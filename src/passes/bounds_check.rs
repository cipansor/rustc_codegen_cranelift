//! Bounds-check elimination for counted loops.
//!
//! `for i in 0..n { a[i] * b[i] }` carries one `i < a.len()` check per indexed
//! access, and rustc emits a separate check for every mention of `a[i]`, so the
//! loop pays four branches, four live length values and the register shuffling
//! they force. LLVM removes them; clif kept them.
//!
//! The loop bound is the key: the body only runs for `i < n`, so a check
//! `i < len` can only fail when `len < n`. Clamping the bound to
//! `m = min(n, len, ...)` makes every check inside the loop provably true, and
//! the clamped exit then reproduces the panic the original loop would have
//! raised at `i == len` by branching to the same cold block rustc emitted.
//!
//! Only side-effect-free loops are touched: the original raises its panic after
//! running the bodies of `[start, len)`, so skipping the failing iteration is
//! only invisible when that iteration would have computed nothing observable.

use std::collections::BTreeSet;

use cranelift_codegen::cursor::{Cursor, FuncCursor};
use cranelift_codegen::ir::{self, condcodes::IntCC, Block, Inst, InstBuilder, Opcode, Value};

fn successors(func: &ir::Function, b: Block) -> Option<Vec<Block>> {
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

fn icmp_parts(dfg: &ir::DataFlowGraph, v: Value) -> Option<(IntCC, Value, Value)> {
    let v = dfg.resolve_aliases(v);
    let inst = dfg.value_def(v).inst()?;
    match &dfg.insts[inst] {
        ir::InstructionData::IntCompare { args, cond, .. } => Some((*cond, args[0], args[1])),
        _ => None,
    }
}

/// A block whose only job is to report a panic: no parameters, ends in `trap`.
fn is_panic_block(func: &ir::Function, b: Block) -> bool {
    if !func.dfg.block_params(b).is_empty() {
        return false;
    }
    let Some(term) = func.layout.last_inst(b) else {
        return false;
    };
    func.dfg.insts[term].opcode() == Opcode::Trap
}

fn is_pure(func: &ir::Function, b: Block) -> bool {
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

/// Rebuild a panic block (rustc's `call panic_bounds_check(idx, len, loc); trap`)
/// with the index and length the dispatcher has, so the message stays identical
/// while the operands become available on the exit path.
fn clone_panic(
    func: &mut ir::Function,
    template: Block,
    after: Block,
    idx: Value,
    len: Value,
) -> Option<Block> {
    let mut callee = None;
    let mut loc_gv = None;
    let mut trap_code = None;
    for inst in func.layout.block_insts(template) {
        match &func.dfg.insts[inst] {
            ir::InstructionData::UnaryGlobalValue { global_value, .. } => {
                loc_gv = Some(*global_value)
            }
            ir::InstructionData::Call { func_ref, .. } => callee = Some(*func_ref),
            ir::InstructionData::Trap { code, .. } => trap_code = Some(*code),
            _ => {}
        }
    }
    let (callee, trap_code) = (callee?, trap_code?);
    let block = func.dfg.make_block();
    func.layout.insert_block_after(block, after);
    let mut cur = FuncCursor::new(func).at_bottom(block);
    let loc = match loc_gv {
        Some(gv) => cur.ins().symbol_value(ir::types::I64, gv),
        None => return None,
    };
    cur.ins().call(callee, &[idx, len, loc]);
    cur.ins().trap(trap_code);
    Some(block)
}

/// Re-emit an integer constant in `block` and return the new value.
fn hoist_const(func: &mut ir::Function, block: Block, v: Value) -> Option<Value> {
    let inst = func.dfg.value_def(v).inst()?;
    let ir::InstructionData::UnaryImm { opcode, imm } = func.dfg.insts[inst] else {
        return None;
    };
    if opcode != Opcode::Iconst {
        return None;
    }
    let ty = func.dfg.value_type(v);
    let mut cur = FuncCursor::new(func).at_bottom(block);
    Some(cur.ins().iconst(ty, imm))
}

/// `(slot, offset)` when the value is a `stack_addr` instruction.
fn stack_addr_parts(
    func: &ir::Function,
    v: Value,
) -> Option<(ir::StackSlot, ir::immediates::Offset32)> {
    let inst = func.dfg.value_def(v).inst()?;
    match &func.dfg.insts[inst] {
        ir::InstructionData::StackAddr { stack_slot, offset, .. } => Some((*stack_slot, *offset)),
        _ => None,
    }
}

/// Address operand of a plain (non-extending) load.
fn load_addr(func: &ir::Function, inst: Inst) -> Option<Value> {
    match &func.dfg.insts[inst] {
        ir::InstructionData::Load { arg, opcode, .. } if *opcode == Opcode::Load => Some(*arg),
        ir::InstructionData::LoadNoOffset { arg, opcode, .. } if *opcode == Opcode::Load => {
            Some(*arg)
        }
        _ => None,
    }
}

fn load_parts(
    func: &ir::Function,
    inst: Inst,
) -> Option<(Value, ir::MemFlagsData, ir::immediates::Offset32)> {
    match &func.dfg.insts[inst] {
        ir::InstructionData::Load { arg, flags, offset, opcode } if *opcode == Opcode::Load => {
            Some((*arg, func.dfg.mem_flags[*flags], *offset))
        }
        ir::InstructionData::LoadNoOffset { arg, flags, opcode } if *opcode == Opcode::Load => {
            Some((*arg, func.dfg.mem_flags[*flags], 0.into()))
        }
        _ => None,
    }
}

/// Turn the conditional branch `inst` into an unconditional jump to `target`.
fn make_jump(func: &mut ir::Function, inst: Inst, target: Block) {
    // Keep the edge's arguments: the target may declare parameters, and every
    // predecessor must pass exactly that many (`remove_constant_phis` asserts
    // it, and a mismatch silently drops the values).
    let args: Vec<ir::BlockArg> = match &func.dfg.insts[inst] {
        ir::InstructionData::Brif { blocks, .. } => {
            blocks[0].args(&func.dfg.value_lists).collect()
        }
        _ => Vec::new(),
    };
    let mut pool = std::mem::take(&mut func.dfg.value_lists);
    func.dfg.insts[inst] = ir::InstructionData::Jump {
        opcode: Opcode::Jump,
        destination: ir::BlockCall::new(target, args, &mut pool),
    };
    func.dfg.value_lists = pool;
}

fn dbg(h: Block, why: &str) {
    if std::env::var_os("CLIF_BCE_DEBUG").is_some() {
        eprintln!("[bce] {:?}: {why}", h);
    }
}


struct Check {
    inst: Inst,
    ok: Block,
    cold: Block,
    /// The length the check compares against, once hoisted out of the loop.
    len: Value,
    /// Set when the length is a load inside the loop that has to be re-emitted
    /// in the preheader before it can be used by the clamp.
    hoist: Option<Inst>,
}

fn try_eliminate(func: &mut ir::Function, h: Block) -> bool {
    let Some(hterm) = func.layout.last_inst(h) else {
        dbg(h, "no terminator");
        return false;
    };
    let ir::InstructionData::Brif { arg, blocks, .. } = func.dfg.insts[hterm] else {
        if std::env::var_os("CLIF_BCE_DEBUG").is_some() {
            eprintln!("[bce] {:?}: terminator is {:?}", h, func.dfg.insts[hterm].opcode());
        }
        return false;
    };
    let (body_b, exit_call) = {
        let pool = &func.dfg.value_lists;
        (blocks[0].block(pool), blocks[1])
    };
    let exit_b = exit_call.block(&func.dfg.value_lists);
    if body_b == exit_b || body_b == h || exit_b == h {
        dbg(h, "trivial");
        return false;
    }
    let Some((cc, cx, bound)) = icmp_parts(&func.dfg, arg) else {
        dbg(h, "guard is not an icmp");
        return false;
    };
    if !matches!(cc, IntCC::UnsignedLessThan | IntCC::NotEqual) {
        dbg(h, "guard cc");
        return false;
    }
    let ind = func.dfg.resolve_aliases(cx);
    let hparams: Vec<Value> = func.dfg.block_params(h).to_vec();
    if !hparams.iter().any(|p| func.dfg.resolve_aliases(*p) == ind) {
        dbg(h, "induction is not a header param");
        return false;
    }

    // Region: everything reachable from the body without leaving the loop.
    let mut region: BTreeSet<Block> = BTreeSet::new();
    region.insert(h);
    let mut work = vec![body_b];
    let mut panic_blocks: BTreeSet<Block> = BTreeSet::new();
    while let Some(b) = work.pop() {
        if b == exit_b || b == h || region.contains(&b) || panic_blocks.contains(&b) {
            continue;
        }
        if !func.layout.is_block_inserted(b) {
            dbg(h, "successor not inserted");
            return false;
        }
        if is_panic_block(func, b) {
            panic_blocks.insert(b);
            continue;
        }
        if !is_pure(func, b) {
            dbg(h, "impure block");
            return false;
        }
        let Some(succs) = successors(func, b) else {
            dbg(h, "region block has a non-jump terminator");
            return false;
        };
        region.insert(b);
        for s in succs {
            if s != exit_b {
                work.push(s);
            }
        }
    }
    // Only the header may leave the loop, and only through its own exit edge.
    for &b in &region {
        let Some(succs) = successors(func, b) else {
            dbg(h, "region block has a non-jump terminator (2)");
            return false;
        };
        for s in succs {
            if s == exit_b {
                if b != h {
                    dbg(h, "non-header exits the loop");
                    return false;
                }
            } else if !region.contains(&s) && !panic_blocks.contains(&s) {
                dbg(h, "region block jumps outside");
                return false;
            }
        }
    }

    // Nothing the loop defines may be read after it: the clamped exit reuses the
    // same exit block, so it must only see the loop's own state. The panic
    // blocks are exempt -- the dispatcher re-enters them and they read the
    // induction variable by design.
    // The header's own parameters are exempt: at the exit they hold exactly the
    // values the original loop would have produced (the clamp only stops early
    // on the panic path, which never reaches the exit).
    let mut defined: BTreeSet<Value> = BTreeSet::new();
    for &b in &region {
        if b != h {
            for &p in func.dfg.block_params(b) {
                defined.insert(func.dfg.resolve_aliases(p));
            }
        }
        for inst in func.layout.block_insts(b) {
            for &r in func.dfg.inst_results(inst) {
                defined.insert(func.dfg.resolve_aliases(r));
            }
        }
    }
    for b in func.layout.blocks() {
        if region.contains(&b) || panic_blocks.contains(&b) {
            continue;
        }
        let pool = &func.dfg.value_lists;
        for inst in func.layout.block_insts(b) {
            let data = &func.dfg.insts[inst];
            let mut used: Vec<Value> = data.arguments(pool).to_vec();
            match data {
                ir::InstructionData::Jump { destination, .. } => {
                    used.extend(destination.args(pool).filter_map(|a| a.as_value()));
                }
                ir::InstructionData::Brif { blocks, .. } => {
                    for c in blocks.iter() {
                        used.extend(c.args(pool).filter_map(|a| a.as_value()));
                    }
                }
                _ => {}
            }
            if used
                .iter()
                .any(|a| defined.contains(&func.dfg.resolve_aliases(*a)))
            {
                dbg(h, "loop value escapes");
                return false;
            }
        }
    }

    // The header needs exactly one preheader, and the bound must be available
    // there (the header may carry it as one of its own parameters).
    let mut outside: Vec<Block> = Vec::new();
    for b in func.layout.blocks() {
        if region.contains(&b) {
            continue;
        }
        if successors(func, b).map(|s| s.contains(&h)).unwrap_or(false) {
            outside.push(b);
        }
    }
    if outside.len() != 1 {
        dbg(h, "preheader count");
        return false;
    }
    let preheader = outside[0];
    let Some(pterm) = func.layout.last_inst(preheader) else {
        dbg(h, "preheader has no terminator");
        return false;
    };
    let pre_args: Vec<ir::BlockArg> = match func.dfg.insts[pterm] {
        ir::InstructionData::Jump { destination, .. }
            if destination.block(&func.dfg.value_lists) == h =>
        {
            destination.args(&func.dfg.value_lists).collect()
        }
        _ => {
            dbg(h, "preheader does not jump to the header");
            return false;
        }
    };
    let pre_of = |func: &ir::Function, v: Value| -> Option<Value> {
        let v = func.dfg.resolve_aliases(v);
        match hparams.iter().position(|p| func.dfg.resolve_aliases(*p) == v) {
            Some(idx) => pre_args.get(idx).and_then(|a| a.as_value()),
            None => Some(v),
        }
    };
    // The bound may be materialised inside the header itself (`iconst`), which
    // does not dominate the preheader: re-emit it there, refuse anything else.
    let bound_pre = match pre_of(func, bound) {
        Some(v) if !defined.contains(&func.dfg.resolve_aliases(v)) => v,
        _ => match hoist_const(func, preheader, func.dfg.resolve_aliases(bound)) {
            Some(v) => v,
            None => {
                dbg(h, "bound is not available in the preheader");
                return false;
            }
        },
    };

    // Collect the checks this pass can prove away.
    let mut checks: Vec<Check> = Vec::new();
    for &b in &region {
        for inst in func.layout.block_insts(b) {
            let ir::InstructionData::Brif { arg, blocks, .. } = func.dfg.insts[inst] else {
                continue;
            };
            let pool = &func.dfg.value_lists;
            let Some((ccc, ci, clen)) = icmp_parts(&func.dfg, arg) else {
                continue;
            };
            if ccc != cc || func.dfg.resolve_aliases(ci) != ind {
                continue;
            }
            let (ok, cold) = (blocks[0].block(pool), blocks[1].block(pool));

            if !panic_blocks.contains(&cold)
                || !func.dfg.block_params(ok).is_empty()
                || blocks[0].args(pool).count() != 0
            {
                dbg(h, "check shape");
                continue;
            }
            let clen = func.dfg.resolve_aliases(clen);
            let mut hoist = None;
            if defined.contains(&clen) {
                // A load inside the loop is fine: the loop stores nothing, so the
                // value is invariant and can be re-read in the preheader.
                let Some(load) = func.dfg.value_def(clen).inst() else {
                    continue;
                };
                let Some(arg) = load_addr(func, load) else {
                    continue;
                };
                if defined.contains(&func.dfg.resolve_aliases(arg))
                    && stack_addr_parts(func, func.dfg.resolve_aliases(arg)).is_none()
                {
                    continue;
                }
                hoist = Some(load);
            }
            checks.push(Check { inst, ok, cold, len: clen, hoist });
        }
    }
    if checks.is_empty() {
        return false;
    }
    if std::env::var_os("CLIF_BCE_DEBUG").is_some() {
        eprintln!("[bce] {:?}: {} checks, region {} blocks", h, checks.len(), region.len());
    }
    let mut hoisted: Vec<Option<Value>> = vec![None; checks.len()];
    for (i, c) in checks.iter_mut().enumerate() {
        match c.hoist {
            Some(load) => {
                let ty = func.dfg.value_type(c.len);
                let Some((arg, flags, offset)) = load_parts(func, load) else {
                    return false;
                };
                // The address is re-emitted when the frontend placed the
                // `stack_addr` inside the loop; it is invariant either way.
                let arg = match stack_addr_parts(func, func.dfg.resolve_aliases(arg)) {
                    Some((slot, off)) if defined.contains(&func.dfg.resolve_aliases(arg)) => {
                        let mut cur = FuncCursor::new(func).at_bottom(preheader);
                        cur.ins().stack_addr(ir::types::I64, slot, off)
                    }
                    _ => arg,
                };
                let mut cur = FuncCursor::new(func).at_bottom(preheader);
                let v = cur.ins().load(ty, flags, arg, offset);
                hoisted[i] = Some(v);
                c.len = v;
            }
            None => {}
        }
    }
    let mut lens: Vec<Value> = Vec::with_capacity(checks.len());
    for (i, c) in checks.iter().enumerate() {
        match hoisted[i] {
            Some(v) => lens.push(v),
            None => {
                let Some(v) = pre_of(func, c.len) else {
                    dbg(h, "length is not available in the preheader");
                    return false;
                };
                lens.push(v);
            }
        }
    }

    // m = min(bound, len_1, ...) in the preheader.
    func.layout.remove_inst(pterm);
    let m = {
        let mut cur = FuncCursor::new(func).at_bottom(preheader);
        let mut m = bound_pre;
        for &l in &lens {
            let c = cur.ins().icmp(IntCC::UnsignedLessThan, l, m);
            m = cur.ins().select(c, l, m);
        }
        cur.ins().jump(h, &pre_args);
        m
    };
    {
        let mut cur = FuncCursor::new(func).at_inst(hterm);
        let c = cur.ins().icmp(cc, ind, m);
        if let ir::InstructionData::Brif { arg, .. } = &mut cur.func.dfg.insts[hterm] {
            *arg = c;
        }
    }
    // The checks inside the loop are now always true.
    for c in &checks {
        make_jump(func, c.inst, c.ok);
    }

    // Exit path: `h` now falls into a dispatcher that reports the panic the
    // original loop would have raised, by branching to the cold block rustc
    // emitted for that check.
    let exit_args: Vec<ir::BlockArg> = exit_call.args(&func.dfg.value_lists).collect();
    let disp = func.dfg.make_block();
    func.layout.insert_block_after(disp, h);
    for a in &exit_args {
        let ty = match a {
            ir::BlockArg::Value(v) => func.dfg.value_type(*v),
            _ => ir::types::I64,
        };
        func.dfg.append_block_param(disp, ty);
    }
    let mut pool = std::mem::take(&mut func.dfg.value_lists);
    let disp_call = ir::BlockCall::new(disp, exit_args.clone(), &mut pool);
    func.dfg.value_lists = pool;
    if let ir::InstructionData::Brif { blocks, .. } = &mut func.dfg.insts[hterm] {
        blocks[1] = disp_call;
    }
    // The dispatcher only panics when the loop stopped short of the real bound.
    let chain: Vec<Block> = (0..checks.len()).map(|_| func.dfg.make_block()).collect();
    let mut after = disp;
    for b in &chain {
        func.layout.insert_block_after(*b, after);
        after = *b;
    }
    {
        let mut cur = FuncCursor::new(func).at_bottom(disp);
        let early = cur.ins().icmp(cc, ind, bound);
        cur.ins().brif(early, chain[0], &[], exit_b, &exit_args);
    }
    for (i, c) in checks.iter().enumerate() {
        let next = chain.get(i + 1).copied();
        let cold = clone_panic(func, c.cold, chain[i], ind, c.len);
        let mut cur = FuncCursor::new(func).at_bottom(chain[i]);
        let cond = match cc {
            IntCC::NotEqual => cur.ins().icmp(IntCC::Equal, ind, c.len),
            _ => cur.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, ind, c.len),
        };
        match (cold, next) {
            (Some(cold), Some(n)) => {
                cur.ins().brif(cond, cold, &[], n, &[]);
            }
            (Some(cold), None) => {
                cur.ins().brif(cond, cold, &[], exit_b, &exit_args);
            }
            (None, Some(n)) => {
                cur.ins().jump(n, &[]);
            }
            (None, None) => {
                cur.ins().jump(exit_b, &exit_args);
            }
        }
    }
    // The cold blocks rustc emitted are now orphaned; leaving them in the layout
    // would keep their operands (loop-local lengths) alive without a dominator.
    for c in &checks {
        let live = func.layout.blocks().any(|b| {
            successors(func, b)
                .map(|s| s.contains(&c.cold) && b != c.cold)
                .unwrap_or(false)
        });
        if !live && func.layout.is_block_inserted(c.cold) {
            func.layout.remove_block(c.cold);
        }
    }
    if std::env::var_os("CLIF_BCE_DEBUG").is_some() {
        let flags = cranelift_codegen::settings::Flags::new(cranelift_codegen::settings::builder());
        match cranelift_codegen::verifier::verify_function(func, &flags) {
            Ok(()) => eprintln!("[bce] {:?}: verifies", h),
            Err(e) => {
                eprintln!("[bce] {:?}: VERIFY FAILED: {}", h, e);
                let mut out = String::new();
                let _ = cranelift_codegen::write::write_function(&mut out, func);
                // Write to a private, per-process file created with O_EXCL so a
                // predictable path in a shared temp dir cannot be redirected by
                // another user's symlink (CWE-59). Best-effort, debug-only.
                let path = std::env::temp_dir()
                    .join(format!("bce_bad-{}.clif", std::process::id()));
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&path)
                {
                    use std::io::Write;
                    let _ = f.write_all(out.as_bytes());
                }
            }
        }
    }
    true
}

/// Returns whether any loop changed.
pub fn run(func: &mut ir::Function) -> bool {
    let dbg_on = std::env::var_os("CLIF_BCE_DEBUG").is_some();
    if dbg_on {
        eprintln!("[bce] fn {} blocks={}", func.name, func.layout.blocks().count());
    }
    let mut changed = false;
    'outer: loop {
        for h in func.layout.blocks().collect::<Vec<_>>() {
            if !func.layout.is_block_inserted(h) {
                continue;
            }
            if try_eliminate(func, h) {
                changed = true;
                continue 'outer;
            }
        }
        break;
    }
    if dbg_on && changed {
        eprintln!("[bce] fn {}: CHANGED", func.name);
    }
    changed
}
