//! Stack store-to-load forwarding on CLIF.
//!
//! clif materialises aggregates (`Option<u64>`, tuples, `Vec` headers, …) by
//! writing them into an explicit stack slot and reading them back with a load.
//! Cranelift's egraph only value-numbers loads that are `readonly`, `notrap` and
//! `can_move`, and a store to an explicit slot is not `readonly`, so a
//! `store`/`load` round-trip of the same address survives all the way into the
//! machine code. Inside a loop that puts the load on the carried dependency
//! chain, which is exactly the deficit measured against LLVM on the
//! `Option`-in-loop benchmark.
//!
//! This pass forwards such a store to the load that reads the same address and
//! then drops stores whose bytes nothing reads any more. Both rewrites are
//! restricted to stack slots whose address never escapes the function, so no
//! call or indirect store can observe the slot between the store and the load.

use std::collections::{HashMap as FxHashMap, HashSet as FxHashSet};

use cranelift_codegen::cursor::{Cursor, FuncCursor};
use cranelift_codegen::ir::{
    self, Block, Inst, InstBuilder, MemFlagsData, Opcode, StackSlot, Value, types,
};

/// A memory location a store writes or a load reads: either a private stack
/// slot or a non-escaping pointer value, each with a byte offset.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Base {
    Slot(StackSlot),
    Ptr(Value),
}

/// Byte range written or read at a base.
type Key = (Base, i64);

/// For each byte range, the SSA value last stored to it.
type Avail = FxHashMap<Key, (Value, types::Type)>;

/// A pointer value that provably points inside one stack slot, with an upper
/// bound on its displacement from the slot base.
///
/// Two such pointers derived from *different* slots cannot alias, which lets a
/// store through one keep the facts of the other. Without the bound the
/// displacement could leave the slot and land in a neighbour, so a fact is only
/// trusted when its access stays inside the slot.
#[derive(Clone, Copy)]
struct Confined {
    slot: StackSlot,
    bound: u64,
    size: u64,
}

impl Confined {
    fn covers(&self, off: i64, ty: types::Type) -> bool {
        off >= 0 && self.bound + off as u64 + u64::from(ty.bytes()) <= self.size
    }
}

/// Memoises the recursive address queries for the function being processed.
/// Both answers are safe to reuse at a smaller depth: a cached `Some` is a proof
/// that does not depend on the budget, and a cached `None` only ever makes the
/// pass more conservative.
#[derive(Default)]
struct AddrCache {
    bound: FxHashMap<Value, Option<u64>>,
}

#[derive(Default)]
struct ProvScratch {
    seen: FxHashSet<Value>,
    work: Vec<Value>,
}

thread_local! {
    static ADDR_CACHE: std::cell::RefCell<AddrCache> = std::cell::RefCell::default();
    static PROV_SCRATCH: std::cell::RefCell<ProvScratch> = std::cell::RefCell::default();
}

/// Values one provenance query may visit before the pass gives up on the
/// function. The walk follows SSA definitions, so it terminates by itself; the
/// cap only bounds a pathological input.
const PROV_MAX_NODES: usize = 4096;

/// Visit every stack slot `v` may derive from: the union over all operands of
/// the address arithmetic that built it.
///
/// Answering with only the *first* slot found is not enough for an escape
/// decision: `low + addr(b)`, where `low` is a casted offset computed from `a`'s
/// address, derives from both `a` and `b`, and a call receiving that sum can read
/// either slot. A depth budget is not enough either: the walk has to reach the
/// `stack_addr` however many operations sit between it and the use, and a shared
/// subexpression must not be skipped because a longer path reached it first.
/// The worklist therefore runs to completion over SSA definitions, visiting each
/// value once.
///
/// Returns false when [`PROV_MAX_NODES`] was exceeded, i.e. the set is
/// incomplete: the caller must then treat *no* slot as private rather than
/// assume the unvisited ones are absent.
fn for_each_provenance_slot(
    func: &ir::Function,
    v: Value,
    mut f: impl FnMut(StackSlot),
) -> bool {
    PROV_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let ProvScratch { seen, work } = &mut *scratch;
        seen.clear();
        work.clear();
        work.push(v);
        let mut visited = 0usize;
        while let Some(v) = work.pop() {
            let v = func.dfg.resolve_aliases(v);
            if !seen.insert(v) {
                continue;
            }
            visited += 1;
            if visited > PROV_MAX_NODES {
                return false;
            }
            let inst = match func.dfg.value_def(v) {
                // A parameter carries the slot its incoming arguments name. When
                // it names none, the set would be incomplete: report failure so
                // the caller gives up on the whole function.
                ir::ValueDef::Param(block, index) => {
                    match param_addr(func, block, index, 8) {
                        Some((slot, _)) => f(slot),
                        None => {
                            // The parameter names no single slot, so fall back
                            // to every value it may carry: the caller then sees
                            // each slot it could point into.
                            let param = func.dfg.block_params(block).get(index).copied();
                            for b in func.layout.blocks() {
                                for inst in func.layout.block_insts(b) {
                                    for dest in func.dfg.insts[inst].branch_destination(
                                        &func.dfg.jump_tables,
                                        &func.dfg.exception_tables,
                                    ) {
                                        if dest.block(&func.dfg.value_lists) != block {
                                            continue;
                                        }
                                        let arg = dest
                                            .args(&func.dfg.value_lists)
                                            .nth(index)
                                            .and_then(|a| a.as_value());
                                        if let Some(arg) = arg {
                                            let arg = func.dfg.resolve_aliases(arg);
                                            if Some(arg) != param {
                                                work.push(arg);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
                ir::ValueDef::Result(inst, 0) => inst,
                _ => continue,
            };
            let data = &func.dfg.insts[inst];
            match data {
                ir::InstructionData::StackAddr { stack_slot, .. } => f(*stack_slot),
                _ if pure_address_arith(data.opcode()) => {
                    work.extend(data.arguments(&func.dfg.value_lists).iter().copied());
                }
                _ => {}
            }
        }
        true
    })
}

/// Integer arithmetic that cannot leak an address out of the function: the
/// result is another address (or a value derived from one) that the pass can
/// still attribute to the same slot.
fn pure_address_arith(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::Iadd
            | Opcode::Isub
            | Opcode::Imul
            | Opcode::Band
            | Opcode::Bor
            | Opcode::Bxor
            | Opcode::Uextend
            | Opcode::Sextend
            | Opcode::Ireduce
            | Opcode::Bitcast
    )
}

/// Upper bound on the value of `v` when it is built from constants, masks and
/// add/subtract. `band(x, M)` is bounded by `M` whatever `x` is, which is what
/// makes the over-alignment idiom `iadd(sa, isub(K, band(sa, K - 1)))` analysable.
fn const_upper_bound(func: &ir::Function, v: Value, depth: u32) -> Option<u64> {
    ADDR_CACHE.with(|c| bound_rec(func, &mut c.borrow_mut(), v, depth))
}

fn bound_rec(
    func: &ir::Function,
    cache: &mut AddrCache,
    v: Value,
    depth: u32,
) -> Option<u64> {
    if depth == 0 {
        return None;
    }
    let dfg = &func.dfg;
    let v = dfg.resolve_aliases(v);
    if let Some(&hit) = cache.bound.get(&v) {
        return hit;
    }
    let result = match dfg.value_def(v) {
        ir::ValueDef::Result(inst, 0) => match &dfg.insts[inst] {
            ir::InstructionData::UnaryImm { opcode: ir::Opcode::Iconst, imm, .. } => {
                Some(imm.bits() as u64)
            }
            ir::InstructionData::Binary { opcode, .. } => {
                let args = dfg.insts[inst].arguments(&dfg.value_lists);
                let a = *args.first()?;
                let b = *args.get(1)?;
                let ba = bound_rec(func, cache, a, depth - 1);
                let bb = bound_rec(func, cache, b, depth - 1);
                match opcode {
                    ir::Opcode::Iadd => ba.zip(bb).and_then(|(x, y)| x.checked_add(y)),
                    ir::Opcode::Imul => ba.zip(bb).and_then(|(x, y)| x.checked_mul(y)),
                    // `x & M <= M` and `x & M <= x`, so a bound on either side
                    // bounds the result.
                    ir::Opcode::Band => match (ba, bb) {
                        (Some(x), Some(y)) => Some(x.min(y)),
                        (Some(x), None) | (None, Some(x)) => Some(x),
                        _ => None,
                    },
                    // `a - b <= a` because `b` is a non-negative integer here.
                    ir::Opcode::Isub => ba,
                    _ => None,
                }
            }
            _ => None,
        },
        _ => None,
    };
    cache.bound.insert(v, result);
    result
}

/// The stack slot `v` provably points into, plus an upper bound on how far past
/// the slot base it may point.
fn confined_slot(func: &ir::Function, v: Value, depth: u32) -> Option<(StackSlot, u64)> {
    if depth == 0 {
        return None;
    }
    let dfg = &func.dfg;
    let v = dfg.resolve_aliases(v);
    let ir::ValueDef::Result(inst, 0) = dfg.value_def(v) else { return None };
    let data = &dfg.insts[inst];
    match data {
        ir::InstructionData::StackAddr { stack_slot, offset, .. } => {
            Some((*stack_slot, i64::from(*offset) as u64))
        }
        ir::InstructionData::Binary { opcode: ir::Opcode::Iadd, .. } => {
            let args = data.arguments(&dfg.value_lists);
            let a = *args.first()?;
            let b = *args.get(1)?;
            if let Some((slot, off)) = confined_slot(func, a, depth - 1) {
                return Some((slot, off.checked_add(const_upper_bound(func, b, 8)?)?));
            }
            let (slot, off) = confined_slot(func, b, depth - 1)?;
            Some((slot, off.checked_add(const_upper_bound(func, a, 8)?)?))
        }
        _ => None,
    }
}

pub fn run(
    func: &mut ir::Function,
    endianness: ir::Endianness,
    analyses: &mut crate::analyses::Analyses,
) {
    if !crate::tunables::store_forward_enabled() {
        return;
    }
    run_body(func, endianness, analyses);
}

fn run_body(
    func: &mut ir::Function,
    endianness: ir::Endianness,
    analyses: &mut crate::analyses::Analyses,
) {
    reset_param_addr();
    ADDR_CACHE.with(|c| c.borrow_mut().bound.clear());

    let dbg = crate::tunables::store_forward_time() || crate::tunables::store_forward_debug();
    let t0 = std::time::Instant::now();
    if let Some(skip) = crate::tunables::store_forward_skip() {
        if func.name.to_string().contains(skip) {
            return;
        }
    }
    // A function with no stack slot has no aggregate round-trip to forward and no
    // dead store to drop: both halves of the pass key on a slot. Bailing before
    // `analyze` skips a full instruction walk over every such function, which on
    // a large crate is most of them (8843 functions, ~45 us each).
    if func.sized_stack_slots.is_empty() && func.dynamic_stack_slots.is_empty() {
        if crate::tunables::store_forward_debug() {
            eprintln!("[sf] {} no stack slot", func.name);
        }
        return;
    }
    let Some(Bases { private_slots: private, ptr_bases, loaded, confined, prov }) = analyze(func)
    else {
        // A truncated walk leaves the function untouched: correct, but the
        // optimization silently stops applying, so say so.
        if crate::tunables::store_forward_debug() {
            eprintln!("[sf] {} provenance walk truncated", func.name);
        }
        return;
    };
    let t1 = std::time::Instant::now();
    // Nothing the pass can track: no private slot and no non-escaping pointer
    // base means no store is forwardable and no dead store can be identified.
    if private.is_empty() && ptr_bases.is_empty() {
        if crate::tunables::store_forward_debug() {
            eprintln!("[sf] {} nothing trackable", func.name);
        }
        return;
    }
    // Facts that hold on every path into a block. Seeding each block with these
    // lets a store in one block reach a load in a dominated successor, which the
    // block-local walk below cannot see. A single-block function has no successor
    // to seed, so the dataflow is skipped.
    let entry = if !loaded.is_empty()
        && func.layout.blocks().nth(1).is_some()
        && crate::tunables::store_forward_cross_block()
        && cbe_within_budget(func)
    {
        cross_block_entry(func, &private, &ptr_bases, &loaded, &confined, &prov, analyses)
    } else {
        FxHashMap::default()
    };
    let t2 = std::time::Instant::now();
    let mut cross_forwarded = 0;
    if !loaded.is_empty() {
        for block in func.layout.blocks().collect::<Vec<_>>() {
            cross_forwarded += forward_block(
                func, block, &private, &ptr_bases, &loaded, &entry, endianness, &confined, &prov,
                dbg,
            );
        }
    }
    let t3 = std::time::Instant::now();
    drop_dead_stores(func, &private, &prov);
    if dbg {
        eprintln!(
            "[sf] {} insts={} setup={:?} cbe={:?} xblk={} fwd={:?} dead={:?}",
            func.name,
            func.dfg.num_insts(),
            t1 - t0,
            t2 - t1,
            cross_forwarded,
            t3 - t2,
            t3.elapsed(),
        );
    }
}

/// The stack slot a `stack_addr` value (already alias-resolved) refers to.
fn slot_of_resolved(dfg: &ir::DataFlowGraph, arg: Value) -> Option<StackSlot> {
    let ir::ValueDef::Result(def_inst, 0) = dfg.value_def(arg) else { return None };
    let ir::InstructionData::StackAddr { stack_slot, .. } = dfg.insts[def_inst] else {
        return None;
    };
    Some(stack_slot)
}

/// If `addr` is a `stack_addr` of a known slot, or a tracked pointer base,
/// return the base and the byte offset at which `inst` accesses it.
fn mem_key(
    func: &ir::Function,
    inst: Inst,
    addr: Value,
    private: &FxHashSet<StackSlot>,
) -> Option<Key> {
    let off = offset_of(func, inst)?;
    // A slot key is only usable when the slot is private: `tracked` rejects a
    // slot it does not know, so folding an address to a slot the pass cannot
    // track would lose the forwarding the pointer key still allows.
    if let Some((slot, base_off)) = const_addr(func, addr, 8).filter(|&(s, _)| private.contains(&s)) {
        // The effective range has to be representable and lie inside the slot.
        // Unchecked arithmetic here wraps: a folded displacement of `i64::MAX`
        // puts the end below zero, which passes the upper-bound test and keys the
        // access against bytes it never touches. A negative displacement must not
        // place the start before the slot either.
        let size = access_size(func, inst).map(i64::from);
        let start = base_off.checked_add(off).filter(|&start| start >= 0).zip(size).and_then(
            |(start, size)| {
                let end = start.checked_add(size)?;
                let fits = func
                    .sized_stack_slots
                    .get(slot)
                    .is_some_and(|data| end <= i64::from(data.size));
                fits.then_some(start)
            },
        );
        if let Some(start) = start {
            return Some((Base::Slot(slot), start));
        }
    }
    Some((Base::Ptr(func.dfg.resolve_aliases(addr)), off))
}

/// The number of bytes the access at `inst` reads or writes.
fn access_size(func: &ir::Function, inst: Inst) -> Option<u32> {
    let dfg = &func.dfg;
    let value = match dfg.insts[inst] {
        ir::InstructionData::Load { .. } => *dfg.inst_results(inst).first()?,
        ir::InstructionData::Store { .. } => {
            *dfg.insts[inst].arguments(&dfg.value_lists).first()?
        }
        _ => return None,
    };
    Some(dfg.value_type(value).bytes())
}

/// `(slot, byte offset)` when `value` is a constant expression over
/// `stack_addr`: `stack_addr`, `iadd` and `imul` of constants.
///
/// clif indexes aggregate fields as `iadd(stack_addr, imul(iconst, iconst))`, so
/// without folding the chain each field access gets its own pointer base and no
/// store matches the load that reads it back: the aggregate shape stays
/// unforwarded. Exact constants only — a bound cannot say two accesses hit the
/// same bytes.
thread_local! {
    /// Memoised [`param_addr`] answers, cleared once per function.
    static PARAM_ADDR: std::cell::RefCell<FxHashMap<Value, Option<(StackSlot, i64)>>> =
        std::cell::RefCell::default();
}

/// Clear the per-function parameter cache.
fn reset_param_addr() {
    PARAM_ADDR.with(|c| c.borrow_mut().clear());
}

/// The slot and offset a block parameter names.
///
/// A parameter is how the frontend threads a live address through control flow,
/// so without this every slot whose address reaches a phi looks like it escaped
/// and none of its stores can be forwarded. The answer is the unique slot and
/// offset every incoming argument resolves to, ignoring the parameter itself
/// (the loop back edge): `block(v)` fed by `stack_addr ss8` on entry and by `v`
/// on the back edge is `ss8` on every path.
fn param_addr(
    func: &ir::Function,
    block: Block,
    index: usize,
    depth: u32,
) -> Option<(StackSlot, i64)> {
    if depth == 0 {
        return None;
    }
    let param = *func.dfg.block_params(block).get(index)?;
    if let Some(hit) = PARAM_ADDR.with(|c| c.borrow().get(&param).cloned()) {
        return hit;
    }
    // A cycle through another parameter must answer `None` rather than recurse.
    PARAM_ADDR.with(|c| c.borrow_mut().insert(param, None));
    let dfg = &func.dfg;
    let mut found: Option<(StackSlot, i64)> = None;
    let mut ok = true;
    for b in func.layout.blocks() {
        for inst in func.layout.block_insts(b) {
            for dest in dfg.insts[inst].branch_destination(&dfg.jump_tables, &dfg.exception_tables)
            {
                if dest.block(&dfg.value_lists) != block {
                    continue;
                }
                let Some(arg) =
                    dest.args(&dfg.value_lists).nth(index).and_then(|a| a.as_value())
                else {
                    ok = false;
                    continue;
                };
                let arg = dfg.resolve_aliases(arg);
                if arg == param {
                    continue;
                }
                match const_addr(func, arg, depth - 1) {
                    Some(pair) => {
                        if found.is_some_and(|prev| prev != pair) {
                            ok = false;
                        }
                        found = Some(pair);
                    }
                    None => ok = false,
                }
            }
        }
    }
    let result = if ok { found } else { None };
    PARAM_ADDR.with(|c| c.borrow_mut().insert(param, result));
    result
}

fn const_addr(func: &ir::Function, v: Value, depth: u32) -> Option<(StackSlot, i64)> {
    if depth == 0 {
        return None;
    }
    let dfg = &func.dfg;
    let v = dfg.resolve_aliases(v);
    if let ir::ValueDef::Param(block, index) = dfg.value_def(v) {
        return param_addr(func, block, index, depth);
    }
    let ir::ValueDef::Result(inst, 0) = dfg.value_def(v) else { return None };
    match dfg.insts[inst] {
        ir::InstructionData::StackAddr { stack_slot, offset, .. } => {
            Some((stack_slot, i64::from(offset)))
        }
        ir::InstructionData::Binary { opcode: ir::Opcode::Iadd, .. } => {
            let args = dfg.insts[inst].arguments(&dfg.value_lists);
            let (a, b) = (*args.first()?, *args.get(1)?);
            if let Some((slot, off)) = const_addr(func, a, depth - 1) {
                return Some((slot, off.checked_add(const_int(func, b, 8)?)?));
            }
            let (slot, off) = const_addr(func, b, depth - 1)?;
            Some((slot, off.checked_add(const_int(func, a, 8)?)?))
        }
        _ => None,
    }
}

/// The value of `v` when it is built from `iconst`, `iadd` and `imul` only.
fn const_int(func: &ir::Function, v: Value, depth: u32) -> Option<i64> {
    if depth == 0 {
        return None;
    }
    let dfg = &func.dfg;
    let v = dfg.resolve_aliases(v);
    let ir::ValueDef::Result(inst, 0) = dfg.value_def(v) else { return None };
    match dfg.insts[inst] {
        ir::InstructionData::UnaryImm { opcode: ir::Opcode::Iconst, imm, .. } => Some(imm.bits()),
        ir::InstructionData::Binary { opcode, .. } => {
            let args = dfg.insts[inst].arguments(&dfg.value_lists);
            let a = const_int(func, *args.first()?, depth - 1)?;
            let b = const_int(func, *args.get(1)?, depth - 1)?;
            match opcode {
                ir::Opcode::Iadd => a.checked_add(b),
                ir::Opcode::Imul => a.checked_mul(b),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Is this key a location the pass is allowed to track?
fn tracked(key: &Key, private: &FxHashSet<StackSlot>, ptr_bases: &FxHashSet<Value>) -> bool {
    match key.0 {
        Base::Slot(s) => private.contains(&s),
        Base::Ptr(p) => ptr_bases.contains(&p),
    }
}

/// The two escape analyses plus the set of byte ranges any load reads.
///
/// All three need a walk over every instruction, so they are computed together:
/// three separate walks cost more than the rest of the pass on medium functions.
struct Bases {
    /// Stack slots whose address never escapes.
    private_slots: FxHashSet<StackSlot>,
    /// Pointer values that are only ever used as a load/store address.
    ptr_bases: FxHashSet<Value>,
    /// `(base, offset)` byte ranges a load reads.
    loaded: FxHashSet<Key>,
    /// For each tracked pointer base, the slot it provably points into.
    confined: FxHashMap<Value, Confined>,
    /// The slot each tracked access base addresses: a direct `stack_addr` names
    /// its slot, a derived pointer names the slot it was computed from.
    prov: FxHashMap<Base, StackSlot>,
}

/// `None` when a provenance walk was truncated: no slot may then be assumed
/// private, so the pass leaves the function alone.
fn analyze(func: &ir::Function) -> Option<Bases> {
    let dfg = &func.dfg;
    let mut escaping_slots: FxHashSet<StackSlot> = FxHashSet::default();
    let mut slots: FxHashSet<StackSlot> = FxHashSet::default();
    let mut addr_only: FxHashSet<Value> = FxHashSet::default();
    let mut escaping_ptr: FxHashSet<Value> = FxHashSet::default();
    // Candidate loads; filtered against the final private sets below.
    let mut loads: Vec<(Inst, Value)> = Vec::new();
    let mut stores: Vec<(Inst, Value)> = Vec::new();

    for block in func.layout.blocks() {
        for inst in func.layout.block_insts(block) {
            let opcode = dfg.insts[inst].opcode();
            let addr_index = address_index(opcode);
            for (i, &arg) in dfg.insts[inst].arguments(&dfg.value_lists).iter().enumerate() {
                // Resolve once: the provenance walk and the pointer
                // classification both need the alias-resolved value, and
                // resolving twice dominated the walk.
                let arg = dfg.resolve_aliases(arg);
                let is_addr = addr_index == Some(i);
                // Every slot the argument may derive from: `low + addr(b)` names
                // both, and a call can read either.
                let complete = for_each_provenance_slot(func, arg, |slot| {
                    slots.insert(slot);
                    // Integer arithmetic on an address does not leak it out of
                    // the function, so only a *non-arithmetic* use other than a
                    // load/store address makes the slot observable elsewhere.
                    if !is_addr && !pure_address_arith(opcode) {
                        escaping_slots.insert(slot);
                    }
                });
                if !complete {
                    return None;
                }
                if is_addr {
                    addr_only.insert(arg);
                } else {
                    escaping_ptr.insert(arg);
                }
                if opcode.can_store() && i == 1 {
                    stores.push((inst, arg));
                }
            }
            // Branch arguments are *not* part of `arguments()`. An address passed
            // through a block parameter (a phi) is indistinguishable from an
            // escaping address by this pass, so treat it as one: otherwise a load
            // that reads the slot through the parameter is invisible and the
            // store it depends on is wrongly deleted.
            for dest in dfg.insts[inst].branch_destination(&dfg.jump_tables, &dfg.exception_tables)
            {
                let target = dest.block(&dfg.value_lists);
                for (index, arg) in dest.args(&dfg.value_lists).enumerate() {
                    if let Some(v) = arg.as_value() {
                        let v = dfg.resolve_aliases(v);
                        // A parameter that names exactly one slot is tracked
                        // like the address itself; anything else has escaped.
                        if let Some((slot, _)) = param_addr(func, target, index, 8) {
                            slots.insert(slot);
                            continue;
                        }
                        // Provenance, not just a direct `stack_addr`: a derived
                        // pointer reaching a phi is invisible to `mem_key` from
                        // then on, so the slot must not be treated as private.
                        if !for_each_provenance_slot(func, v, |slot| {
                            slots.insert(slot);
                            escaping_slots.insert(slot);
                        }) {
                            return None;
                        }
                        escaping_ptr.insert(v);
                    }
                }
            }
            if opcode.can_load() {
                if let Some(addr) = dfg.insts[inst].arguments(&dfg.value_lists).first().copied() {
                    loads.push((inst, addr));
                }
            }
        }
    }

    // A pointer that is also an operand of another address computation is not a
    // tracked base (`record_store` treats its stores as untracked), so the
    // tracked-access test below must see the *final* pointer set. Testing the
    // candidate set accepted such a store as tracked, which kept the slot private
    // while forwarding could not invalidate it: a later direct load of the slot
    // then returned the value stored before it.
    addr_only.retain(|v| !escaping_ptr.contains(v));

    // An access whose address is derived from a slot but that the pass does not
    // track reads or writes that slot without a key: a dead-store decision based
    // on the tracked loads alone would then delete a store this load needs, and a
    // store it cannot see would make a forwarded fact stale. Such a slot is not
    // private.
    for (inst, addr) in stores.iter().chain(loads.iter()) {
        let tracked_access = mem_key(func, *inst, *addr, &slots)
            .map(|key| tracked(&key, &slots, &addr_only))
            .unwrap_or(false);
        if !tracked_access
            && !for_each_provenance_slot(func, *addr, |slot| {
                escaping_slots.insert(slot);
            })
        {
            return None;
        }
    }

    slots.retain(|s| !escaping_slots.contains(s));

    let mut loaded: FxHashSet<Key> = FxHashSet::default();
    for (inst, addr) in loads {
        if let Some(key) = mem_key(func, inst, addr, &slots) {
            if tracked(&key, &slots, &addr_only) {
                loaded.insert(key);
            }
        }
    }

    // Only worth computing when a pointer base survived: a private-slot store
    // never invalidates another slot's facts, so the alias question only comes up
    // between derived pointers.
    let mut confined: FxHashMap<Value, Confined> = FxHashMap::default();
    for &base in &addr_only {
        let Some((slot, bound)) = confined_slot(func, base, 8) else { continue };
        let Some(data) = func.sized_stack_slots.get(slot) else { continue };
        let size = u64::from(data.size);
        // A bound that already leaves the slot proves nothing about neighbours.
        if bound <= size {
            confined.insert(base, Confined { slot, bound, size });
        }
    }

    // Access bases, grouped by the slot they address. A slot reached through
    // several bases is still one slot: two bases may alias, and their offsets are
    // not comparable.
    let mut prov: FxHashMap<Base, StackSlot> = FxHashMap::default();
    for &slot in &slots {
        prov.insert(Base::Slot(slot), slot);
    }
    for &p in &addr_only {
        if let Some((slot, _)) = confined_slot(func, p, 8) {
            prov.insert(Base::Ptr(p), slot);
        }
    }

    Some(Bases { private_slots: slots, ptr_bases: addr_only, loaded, confined, prov })
}

/// Instructions that may write memory the pass does not track: calls, atomics,
/// fences and the like. A plain store is handled separately by [`record_store`].
fn clobbers_memory(opcode: Opcode) -> bool {
    opcode.is_call() || opcode.other_side_effects()
}

/// A memory effect that matters to the store dataflow.
enum SfEvent {
    /// A call, atomic, fence, …: drops every pointer fact.
    Clobber,
    /// A fence: drops every fact, including stack slots, so a store is never
    /// forwarded past the ordering point (matches `forward_block`).
    Fence,
    /// A store of `value` to `addr`; `inst` is kept for its type and opcode.
    Store { inst: Inst, value: Value, addr: Value },
}

/// The store events of a block, decoded once. The dataflow revisits blocks many
/// times, so resolving aliases and re-reading instruction data on every visit is
/// the dominant cost of the pass.
fn block_events(func: &ir::Function, block: Block) -> Vec<SfEvent> {
    let mut events = Vec::new();
    for inst in func.layout.block_insts(block) {
        let opcode = func.dfg.insts[inst].opcode();
        if opcode == ir::Opcode::Fence {
            events.push(SfEvent::Fence);
        } else if clobbers_memory(opcode) {
            events.push(SfEvent::Clobber);
        } else if opcode.can_store() {
            let args = func.dfg.insts[inst].arguments(&func.dfg.value_lists);
            if args.len() >= 2 {
                events.push(SfEvent::Store { inst, value: args[0], addr: args[1] });
            }
        }
    }
    events
}

/// Whether the function is small enough that the cross-block dataflow is worth
/// running.
///
/// The dataflow is a single reverse-postorder sweep whose cost is linear in the
/// instruction count, measured at ~120 ns per instruction. The old 300-instruction
/// cutoff was set before that was measured, and it excluded the largest functions
/// even though they are exactly where a store in one block feeds a load in the
/// next. A hot loop whose trip-count pointer is materialised in one block and
/// tested in another kept a store/load round trip on the carried dependency chain
/// as a result: on the image pipeline that cost 5% of runtime.
///
/// The cap is now high enough to cover every function clif emits for the
/// benchmarks (the largest is ~6.4k instructions, ~3 ms of dataflow) while still
/// bounding a pathological input.
fn cbe_within_budget(func: &ir::Function) -> bool {
    func.dfg.num_insts() <= crate::tunables::store_forward_cbe_max()
}

/// Largest function (in CLIF instructions) the cross-block dataflow runs on.
pub const CBE_MAX_INSTS: usize = 16_384;

/// Record the fact that `inst` stores its data operand to `avail`, invalidating
/// the facts it may overwrite.
fn record_store(
    func: &ir::Function,
    inst: Inst,
    value: Value,
    addr: Value,
    avail: &mut Avail,
    private: &FxHashSet<StackSlot>,
    ptr_bases: &FxHashSet<Value>,
    loaded: &FxHashSet<Key>,
    confined: &FxHashMap<Value, Confined>,
    prov: &FxHashMap<Base, StackSlot>,
) -> Option<Key> {
    let ty = func.dfg.value_type(value);
    let Some((base, off)) = mem_key(func, inst, addr, private).filter(|k| tracked(k, private, ptr_bases))
    else {
        // Store through an address the pass does not track: it may alias any
        // tracked pointer base, so every pointer fact is invalidated. A private
        // stack slot cannot be reached from an untracked address, so it stays.
        avail.retain(|&(b, _), _| matches!(b, Base::Slot(_)));
        return None;
    };
    // Invalidate every fact this store overwrites before deciding whether the
    // store itself is worth recording: a store the pass does not track (not in
    // `loaded`, or an atomic store) still writes the bytes, so a stale fact must
    // not survive it.
    let store_base_is_heap = match base {
        Base::Ptr(p) => {
            let mut found = false;
            for_each_provenance_slot(func, p, |_| found = true) && !found
        }
        Base::Slot(_) => false,
    };
    let (start, end) = (off, off + i64::from(ty.bytes()));
    avail.retain(|&(b, o), &mut (_, prev_ty)| {
        if b == base {
            let prev_end = o + i64::from(prev_ty.bytes());
            return end <= o || prev_end <= start;
        }
        // Different bases. The fact survives only when the two provably address
        // different stack slots and neither access can leave its own slot; two
        // bases of the same slot may alias, and their offsets are relative to
        // different displacements so they cannot be compared.
        match (prov.get(&base), prov.get(&b)) {
            (Some(sb), Some(sf)) if sb != sf => {
                let inside = |base: Base, off: i64, ty: types::Type| match base {
                    Base::Slot(_) => true,
                    Base::Ptr(p) => confined.get(&p).is_some_and(|c| c.covers(off, ty)),
                };
                inside(base, off, ty) && inside(b, o, prev_ty)
            }
            // A store through a pointer with no stack-slot provenance is a heap
            // store. It cannot reach a *private* stack slot (whose address never
            // escapes), so a private slot fact survives it. A slot whose address
            // escaped (e.g. passed to a call that may have published or returned
            // it) can be aliased by such a pointer, so its fact must be dropped.
            (None, Some(slot)) if store_base_is_heap && private.contains(slot) => true,
            _ => false,
        }
    });
    // An atomic store is a synchronisation point and cannot be forwarded across;
    // the invalidation above already dropped the pointer facts, so do not re-add
    // one.
    if matches!(base, Base::Ptr(_)) && func.dfg.insts[inst].opcode() != Opcode::Store {
        return None;
    }
    // A store no load can read is never forwarded, so it need not be recorded.
    if !loaded.contains(&(base, off)) {
        return None;
    }
    avail.insert((base, off), (value, ty));
    Some((base, off))
}

/// The address operand index of a load/store, i.e. the one argument that is a
/// pointer *read* rather than a pointer *captured*.
fn address_index(opcode: Opcode) -> Option<usize> {
    match opcode {
        Opcode::Load => Some(0),
        Opcode::Store => Some(1),
        _ => None,
    }
}

fn offset_of(func: &ir::Function, inst: Inst) -> Option<i64> {
    match func.dfg.insts[inst] {
        ir::InstructionData::Load { offset, .. } | ir::InstructionData::Store { offset, .. } => {
            Some(i64::from(offset))
        }
        _ => Some(0),
    }
}

/// If `addr` is a `stack_addr` of a known slot, return `(slot, offset)` where
/// `offset` is the byte offset from the slot base at which `inst` accesses it.
fn stack_key(func: &ir::Function, inst: Inst, addr: Value) -> Option<(StackSlot, i64)> {
    let addr = func.dfg.resolve_aliases(addr);
    let ir::ValueDef::Result(def_inst, 0) = func.dfg.value_def(addr) else { return None };
    let ir::InstructionData::StackAddr { stack_slot, offset, .. } = func.dfg.insts[def_inst] else {
        return None;
    };
    let off = i64::from(offset) + offset_of(func, inst)?;
    Some((stack_slot, off))
}

/// Forward stores to loads within a single block. A store is only remembered for
/// a private slot, so an intervening call or indirect store cannot invalidate it.
/// `entry` holds the facts that hold on every path into `block`.
fn forward_block(
    func: &mut ir::Function,
    block: Block,
    private: &FxHashSet<StackSlot>,
    ptr_bases: &FxHashSet<Value>,
    loaded: &FxHashSet<Key>,
    entry: &FxHashMap<Block, Avail>,
    endianness: ir::Endianness,
    confined: &FxHashMap<Value, Confined>,
    prov: &FxHashMap<Base, StackSlot>,
    count_cross: bool,
) -> usize {
    let mut avail: Avail = entry.get(&block).cloned().unwrap_or_default();
    // Counting is debug output only, so it must not cost a clone per block when
    // nobody reads the number. A load credited to the entry has to forward a fact
    // this block never stored itself: a local store of the same value replaces
    // the inherited fact and would have forwarded without the dataflow.
    let inherited = count_cross.then(|| avail.clone());
    let mut locally_stored: FxHashSet<Key> = FxHashSet::default();
    let mut from_entry = 0;
    // Set by a fence: the rest of the block may hold volatile accesses, which
    // this pass must neither forward into nor make forwardable.
    let mut sealed = false;

    for inst in func.layout.block_insts(block).collect::<Vec<_>>() {
        let opcode = func.dfg.insts[inst].opcode();

        if clobbers_memory(opcode) {
            if opcode == ir::Opcode::Fence {
                // A fence orders the accesses around it, and `volatile_load`
                // lowers to fence + trapping loads: a value stored before it
                // must not be forwarded into a load after it. Stores after it
                // may be volatile writes, so they must not become facts either:
                // forwarding their only reader would delete the write.
                avail.clear();
                sealed = true;
            } else {
                avail.retain(|&(b, _), _| matches!(b, Base::Slot(_)));
            }
            continue;
        }
        if sealed {
            continue;
        }
        if opcode.can_store() {
            let args = func.dfg.insts[inst].arguments(&func.dfg.value_lists);
            if args.len() >= 2 {
                let (value, addr) = (args[0], args[1]);
                let key = record_store(
                    func, inst, value, addr, &mut avail, private, ptr_bases, loaded, confined, prov,
                );
                if let (true, Some(key)) = (count_cross, key) {
                    locally_stored.insert(key);
                }
            }
        } else if opcode.can_load() {
            // A trapping load is the volatile read `volatile_load` emits;
            // forwarding a private stack store into it would delete the read.
            let flags = match &func.dfg.insts[inst] {
                ir::InstructionData::Load { flags, .. } => *flags,
                _ => continue,
            };
            if !func.dfg.mem_flags[flags].notrap() {
                continue;
            }
            let addr = func.dfg.insts[inst].arguments(&func.dfg.value_lists).first().copied();
            let Some(addr) = addr else { continue };
            let Some(key) = mem_key(func, inst, addr, private) else { continue };
            if !tracked(&key, private, ptr_bases) {
                continue;
            }
            let Some(&(value, ty)) = avail.get(&key) else { continue };
            let results = func.dfg.inst_results(inst);
            if results.len() != 1 {
                continue;
            }
            let result = results[0];
            let result_ty = func.dfg.value_type(result);
            if result_ty == ty {
                func.dfg.detach_inst_results(inst);
                func.dfg.change_to_alias(result, value);
                func.layout.remove_inst(inst);
                if credited(inherited.as_ref(), &locally_stored, key, value, ty) {
                    from_entry += 1;
                }
            } else if result_ty.bytes() == ty.bytes() && result_ty.is_vector() && ty.is_vector() {
                // A store and a load of the same bytes but different vector types is
                // exactly how a SIMD bitcast (`__m128i` <-> `Simd<i8, 16>`) compiles:
                // the value is stored as one lane type and read back as another.
                // Forward the stored value through a bitcast instead of leaving the
                // round-trip for the machine code.
                let mut pos = FuncCursor::new(func);
                pos.goto_inst(inst);
                let flags = MemFlagsData::new().with_endianness(endianness);
                let cast = pos.ins().bitcast(result_ty, flags, value);
                pos.func.dfg.detach_inst_results(inst);
                pos.func.dfg.change_to_alias(result, cast);
                pos.func.layout.remove_inst(inst);
                if credited(inherited.as_ref(), &locally_stored, key, value, ty) {
                    from_entry += 1;
                }
            }
        }
    }
    from_entry
}

/// Whether a forwarded load used a fact the block inherited rather than one it
/// stored itself. Only then did the cross-block dataflow do the work.
fn credited(
    inherited: Option<&Avail>,
    locally_stored: &FxHashSet<Key>,
    key: Key,
    value: Value,
    ty: types::Type,
) -> bool {
    match inherited {
        Some(inherited) => {
            !locally_stored.contains(&key) && inherited.get(&key) == Some(&(value, ty))
        }
        None => false,
    }
}

/// Run the block-local store transfer over `avail` without rewriting anything.
/// Used by the cross-block dataflow, which only needs the store facts.
fn transfer(
    func: &ir::Function,
    events: &[SfEvent],
    mut avail: Avail,
    private: &FxHashSet<StackSlot>,
    ptr_bases: &FxHashSet<Value>,
    loaded: &FxHashSet<Key>,
    confined: &FxHashMap<Value, Confined>,
    prov: &FxHashMap<Base, StackSlot>,
) -> Avail {
    // A fence seals the block exactly as it does in `forward_block`: the stores
    // after it may be volatile writes, so they must not become facts a successor
    // forwards into. Recording them here while the block-local walk refuses them
    // made the two halves of the pass disagree about the same store.
    let mut sealed = false;
    for event in events {
        match *event {
            SfEvent::Clobber => {
                avail.retain(|&(b, _), _| matches!(b, Base::Slot(_)));
            }
            SfEvent::Fence => {
                avail.clear();
                sealed = true;
            }
            SfEvent::Store { inst, value, addr } => {
                if sealed {
                    continue;
                }
                record_store(
                    func, inst, value, addr, &mut avail, private, ptr_bases, loaded, confined,
                    prov,
                );
            }
        }
    }
    avail
}

/// The store facts that hold on *every* path into each block, i.e. the meet over
/// all predecessors. A fact survives the meet only when every predecessor agrees
/// on the exact same SSA value, so the value stored is well defined at the merge
/// point and dominates it.
fn cross_block_entry(
    func: &ir::Function,
    private: &FxHashSet<StackSlot>,
    ptr_bases: &FxHashSet<Value>,
    loaded: &FxHashSet<Key>,
    confined: &FxHashMap<Value, Confined>,
    prov: &FxHashMap<Base, StackSlot>,
    analyses: &mut crate::analyses::Analyses,
) -> FxHashMap<Block, Avail> {
    // Timing is only collected when explicitly requested: `Instant::now()` in a
    // per-block loop is measurable compile time on its own.
    let timed = crate::tunables::store_forward_time();
    let now = |on: bool| on.then(std::time::Instant::now);
    let elapsed_ns = |t: Option<std::time::Instant>| t.map_or(0, |t| t.elapsed().as_nanos());

    let t_cfg = now(timed);
    let cfg = analyses.cfg(func);
    let blocks: Vec<Block> = func.layout.blocks().collect();
    let cfg_ns = elapsed_ns(t_cfg);
    // Decode each block's store events once; the dataflow below revisits blocks.
    let t_ev = now(timed);
    let events: FxHashMap<Block, Vec<SfEvent>> =
        blocks.iter().map(|&b| (b, block_events(func, b))).collect();
    let ev_ns = elapsed_ns(t_ev);
    // The entry block is also reached from outside the function, where no store
    // has run. The CFG does not model that edge, so a self-loop on the entry
    // block would otherwise leak facts from the back edge into its own entry.
    let entry_block = func.layout.entry_block();

    // The meet is an intersection, so a single predecessor that contributes no
    // facts — an unreached back edge, or a path that stores nothing — collapses
    // the whole result to empty. Returning early in that case avoids cloning a
    // map for most blocks in a real function.
    let meet = |out: &FxHashMap<Block, Avail>, block: Block| -> Avail {
        if Some(block) == entry_block {
            return Avail::default();
        }
        let preds: Vec<Block> = cfg.pred_iter(block).map(|p| p.block).collect();
        let Some((first, rest)) = preds.split_first() else { return Avail::default() };
        let Some(first) = out.get(first).filter(|a| !a.is_empty()) else {
            return Avail::default();
        };
        let mut acc = first.clone();
        for pred in rest {
            let Some(po) = out.get(pred) else { return Avail::default() };
            acc.retain(|k, v| po.get(k) == Some(v));
            if acc.is_empty() {
                break;
            }
        }
        acc
    };

    // One reverse-postorder sweep. For a reducible CFG — everything clif
    // emits — a block's predecessors other than back edges are visited before
    // it, so a single pass reaches the same facts as a fixed point. A back edge
    // is not yet available, so it contributes no facts: the result is a
    // conservative under-approximation, which is always safe for forwarding.
    let mut entry: FxHashMap<Block, Avail> = FxHashMap::default();
    let mut out: FxHashMap<Block, Avail> = FxHashMap::default();
    let mut meet_ns: u128 = 0;
    let mut trans_ns: u128 = 0;
    let mut max_avail: usize = 0;
    let mut meet_work: usize = 0;
    let t_loop = now(timed);
    for block in reverse_postorder(&cfg, entry_block, &blocks) {
        if Some(block) == entry_block {
            continue;
        }
        let t_m = now(timed);
        let in_avail = meet(&out, block);
        meet_ns += elapsed_ns(t_m);
        max_avail = max_avail.max(in_avail.len());
        meet_work += in_avail.len();
        entry.insert(block, in_avail.clone());
        let t_t = now(timed);
        let new_out =
            transfer(func, &events[&block], in_avail, private, ptr_bases, loaded, confined, prov);
        trans_ns += elapsed_ns(t_t);
        out.insert(block, new_out);
    }
    let loop_ns = elapsed_ns(t_loop);
    if timed {
        let nonempty = entry.values().filter(|a| !a.is_empty()).count();
        let facts: usize = entry.values().map(|a| a.len()).sum();
        eprintln!(
            "[cbe] {} blocks={} insts={} cfg={:.0}us events={:.0}us loop={:.0}us \
             meet={:.0}us transfer={:.0}us maxavail={} avail_sum={} \
             nonempty_blocks={} total_facts={}",
            func.name,
            blocks.len(),
            func.dfg.num_insts(),
            cfg_ns as f64 / 1000.0,
            ev_ns as f64 / 1000.0,
            loop_ns as f64 / 1000.0,
            meet_ns as f64 / 1000.0,
            trans_ns as f64 / 1000.0,
            max_avail,
            meet_work,
            nonempty,
            facts,
        );
    }
    entry
}

/// Blocks in reverse postorder, reachable from the entry block. Blocks that are
/// not reachable keep their default (empty) entry facts.
///
/// `Block` is a dense entity index, so the successor lists live in a `Vec`
/// indexed by it rather than a map: the DFS revisits this table once per edge,
/// and hashing a `Block` on every step was a measurable share of the sweep.
fn reverse_postorder(
    cfg: &cranelift_codegen::flowgraph::ControlFlowGraph,
    entry: Option<Block>,
    blocks: &[Block],
) -> Vec<Block> {
    let Some(entry) = entry else { return blocks.to_vec() };
    let num_blocks = blocks.iter().map(|b| b.as_u32() as usize + 1).max().unwrap_or(0);
    let mut succs: Vec<Vec<Block>> = vec![Vec::new(); num_blocks];
    for &b in blocks {
        succs[b.as_u32() as usize] = cfg.succ_iter(b).collect();
    }
    let mut visited = vec![false; num_blocks];
    let mut postorder: Vec<Block> = Vec::with_capacity(blocks.len());
    // Iterative DFS; the `(block, next-succ)` stack mirrors the recursion.
    let mut stack: Vec<(Block, usize)> = vec![(entry, 0)];
    visited[entry.as_u32() as usize] = true;
    while let Some(&mut (block, ref mut i)) = stack.last_mut() {
        let next = succs[block.as_u32() as usize].get(*i).copied();
        match next {
            Some(succ) => {
                *i += 1;
                let s = succ.as_u32() as usize;
                if !visited[s] {
                    visited[s] = true;
                    stack.push((succ, 0));
                }
            }
            None => {
                postorder.push(block);
                stack.pop();
            }
        }
    }
    postorder.reverse();
    postorder
}

/// Remove stores into private slots whose bytes are not read by any surviving
/// load. Because the slot cannot be observed from outside, such a store has no
/// effect.
fn drop_dead_stores(
    func: &mut ir::Function,
    private: &FxHashSet<StackSlot>,
    prov: &FxHashMap<Base, StackSlot>,
) {
    // Every store this pass can prove dead targets a private slot, so with none
    // the scan below would find nothing to remove.
    if private.is_empty() {
        return;
    }
    // Reads bucketed by slot: a store only has to be compared against the reads
    // of its own slot, not against every load in the function.
    let mut reads: FxHashMap<StackSlot, Vec<(i64, i64)>> = FxHashMap::default();
    // Slots read through a derived pointer. Those offsets are relative to a
    // displacement this pass does not know, so they cannot be compared with a
    // store's offset; the slot counts as read as a whole instead.
    let mut ptr_reads: FxHashSet<StackSlot> = FxHashSet::default();
    for block in func.layout.blocks() {
        for inst in func.layout.block_insts(block) {
            if !func.dfg.insts[inst].opcode().can_load() {
                continue;
            }
            let addr = func.dfg.insts[inst].arguments(&func.dfg.value_lists).first().copied();
            let Some(addr) = addr else { continue };
            let Some(key) = stack_key(func, inst, addr) else {
                if !for_each_provenance_slot(func, addr, |slot| {
                    ptr_reads.insert(slot);
                }) {
                    // An incomplete walk cannot say which slot this read names,
                    // so no store of this function may be called dead.
                    ptr_reads.extend(private.iter().copied());
                }
                continue;
            };
            let size = func
                .dfg
                .inst_results(inst)
                .first()
                .map(|&r| i64::from(func.dfg.value_type(r).bytes()))
                .unwrap_or(0);
            reads.entry(key.0).or_default().push((key.1, size));
        }
    }

    let mut dead: Vec<Inst> = Vec::new();
    for block in func.layout.blocks() {
        // Cranelift has no volatile bit: `volatile_store` lowers to `fence` plus
        // ordinary stores, so after a fence a store may be an observable write
        // and must survive even with no reader.
        let mut saw_fence = false;
        for inst in func.layout.block_insts(block) {
            let opcode = func.dfg.insts[inst].opcode();
            if opcode == ir::Opcode::Fence {
                saw_fence = true;
                continue;
            }
            if saw_fence || !opcode.can_store() {
                continue;
            }
            let args = func.dfg.insts[inst].arguments(&func.dfg.value_lists);
            let Some(addr) = args.get(1).copied() else { continue };
            let Some(key) = mem_key(func, inst, addr, private) else { continue };
            let Some(&slot) = prov.get(&key.0) else { continue };
            if !private.contains(&slot) {
                continue;
            }
            let size = i64::from(func.dfg.value_type(args[0]).bytes());
            let overlaps = match key.0 {
                // A direct slot access: compare byte ranges.
                Base::Slot(_) => {
                    ptr_reads.contains(&slot)
                        || reads.get(&slot).is_some_and(|rs| {
                            rs.iter().any(|&(off, len)| off < key.1 + size && key.1 < off + len)
                        })
                }
                // A derived pointer: its offset is relative to an unknown
                // displacement, so any read of the slot keeps the store alive.
                Base::Ptr(p) => {
                    let confined = confined_slot(func, p, 8);
                    ptr_reads.contains(&slot)
                        || reads.contains_key(&slot)
                        || confined.is_none()
                }
            };
            if !overlaps {
                dead.push(inst);
            }
        }
    }
    for inst in dead {
        func.layout.remove_inst(inst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A function holding one 16-byte stack slot and a single load from
    /// `stack_addr(slot) + displacement`, plus the load's address value. The
    /// load carries its own `load_offset`, which `mem_key` adds to the folded
    /// displacement.
    fn load_at(
        displacement: i64,
        load_offset: i32,
        load_ty: types::Type,
    ) -> (ir::Function, StackSlot, Inst, Value) {
        let mut func = ir::Function::new();
        let slot = func.create_sized_stack_slot(ir::StackSlotData::new(
            ir::StackSlotKind::ExplicitSlot,
            16,
            0,
        ));
        let block = func.dfg.make_block();
        func.layout.append_block(block);
        let (load, addr) = {
            let mut pos = FuncCursor::new(&mut func).at_bottom(block);
            let base = pos.ins().stack_addr(types::I64, slot, 0);
            let offset = pos.ins().iconst(types::I64, displacement);
            let addr = pos.ins().iadd(base, offset);
            let load = pos.ins().load(load_ty, MemFlagsData::trusted(), addr, load_offset);
            (load, addr)
        };
        let ir::ValueDef::Result(inst, 0) = func.dfg.value_def(load) else {
            panic!("a load result is defined by its own instruction")
        };
        (func, slot, inst, addr)
    }

    fn private(slots: &[StackSlot]) -> FxHashSet<StackSlot> {
        slots.iter().copied().collect()
    }

    fn key(func: &ir::Function, inst: Inst, addr: Value, private: &FxHashSet<StackSlot>) -> Key {
        mem_key(func, inst, addr, private).expect("a load always has a key")
    }

    /// Runs `mem_key` on one access and reports the key it folded to, if any.
    fn folded(displacement: i64, load_offset: i32, load_ty: types::Type) -> Option<Key> {
        let (func, slot, inst, addr) = load_at(displacement, load_offset, load_ty);
        let key = key(&func, inst, addr, &private(&[slot]));
        matches!(key.0, Base::Slot(_)).then_some(key)
    }

    /// The access must keep its pointer key, and that key must still carry the
    /// load's own offset: `forward_block` looks facts up by the full key, so a
    /// fallback that dropped the offset would forward the wrong stored value.
    fn assert_kept(displacement: i64, load_offset: i32, load_ty: types::Type) {
        let (func, slot, inst, addr) = load_at(displacement, load_offset, load_ty);
        let key = key(&func, inst, addr, &private(&[slot]));
        assert_eq!(
            key,
            (Base::Ptr(func.dfg.resolve_aliases(addr)), i64::from(load_offset)),
            "displacement {displacement} + offset {load_offset} of {} bytes",
            load_ty.bytes()
        );
    }

    #[test]
    fn folds_a_constant_displacement_that_stays_inside_the_slot() {
        let (func, slot, inst, addr) = load_at(8, 0, types::I64);
        assert_eq!(key(&func, inst, addr, &private(&[slot])), (Base::Slot(slot), 8));

        // The folded displacement and the load's own offset are added, so a
        // negative displacement is fine when the effective start is inside.
        assert!(matches!(folded(-4, 8, types::I8), Some((Base::Slot(_), 4))));
    }

    /// The end of the range has to be representable and inside the slot.
    #[test]
    fn keeps_the_pointer_key_when_the_end_overflows() {
        assert_kept(i64::MAX, 0, types::I8);
        assert_kept(i64::MAX - 7, 0, types::I64);
    }

    /// The start is `folded displacement + load offset`, and that addition can
    /// overflow on its own even when the displacement is not near the end.
    #[test]
    fn keeps_the_pointer_key_when_the_start_overflows() {
        assert_kept(i64::MAX, 8, types::I8);
        assert_kept(i64::MAX - 7, 8, types::I8);
        assert_kept(i64::MIN, -1, types::I8);
        assert_kept(i64::MIN, i32::MIN, types::I8);
    }

    /// A start before the slot must not fold, even though the arithmetic is
    /// representable.
    #[test]
    fn keeps_the_pointer_key_when_the_start_is_negative() {
        assert_kept(-8, 0, types::I8);
        assert_kept(4, -8, types::I8);
        assert_kept(i64::MIN, 0, types::I8);
    }

    #[test]
    fn keeps_the_pointer_key_when_the_access_leaves_the_slot() {
        assert_kept(12, 0, types::I64);
        assert_kept(16, 0, types::I8);
        assert_kept(8, 8, types::I8);
    }

    /// The access is inside the slot (start 4, end 12 of 16), so only the
    /// privacy guard can stop it from folding: a slot key the pass cannot track
    /// would throw away the pointer key's forwarding.
    #[test]
    fn keeps_the_pointer_key_for_a_slot_the_pass_does_not_track() {
        let (func, _slot, inst, addr) = load_at(0, 4, types::I64);
        assert_eq!(
            key(&func, inst, addr, &FxHashSet::default()),
            (Base::Ptr(func.dfg.resolve_aliases(addr)), 4)
        );
        // The same access does fold once the slot is private, so the assertion
        // above is about privacy and not about the bounds.
        let (func, slot, inst, addr) = load_at(0, 4, types::I64);
        assert_eq!(key(&func, inst, addr, &private(&[slot])), (Base::Slot(slot), 4));
    }

    /// A function with a pointer block parameter, one unrelated stack slot (the
    /// pass bails on a function without one), a store at each of `stores`, a
    /// load at each of `loads`, and a return of the sum of the loads. Returns
    /// the function, the stored values and the load results.
    fn pointer_access(
        stores: &[i32],
        loads: &[i32],
    ) -> (ir::Function, Vec<Value>, Vec<Value>) {
        let mut func = ir::Function::new();
        func.create_sized_stack_slot(ir::StackSlotData::new(
            ir::StackSlotKind::ExplicitSlot,
            8,
            0,
        ));
        let block = func.dfg.make_block();
        func.layout.append_block(block);
        let mut stored = Vec::new();
        let mut loaded = Vec::new();
        let mut pos = FuncCursor::new(&mut func).at_bottom(block);
        let ptr = pos.func.dfg.append_block_param(block, types::I64);
        for (i, &offset) in stores.iter().enumerate() {
            let value = pos.ins().iconst(types::I64, 11 * (i as i64 + 1));
            pos.ins().store(MemFlagsData::trusted(), value, ptr, offset);
            stored.push(value);
        }
        for &offset in loads {
            loaded.push(pos.ins().load(types::I64, MemFlagsData::trusted(), ptr, offset));
        }
        let mut sum = loaded[0];
        for &value in &loaded[1..] {
            sum = pos.ins().iadd(sum, value);
        }
        pos.ins().return_(&[sum]);
        (func, stored, loaded)
    }

    fn run_pass(func: &mut ir::Function) {
        let mut analyses = crate::Analyses::default();
        super::run(func, ir::Endianness::Little, &mut analyses);
    }

    fn load_insts(func: &ir::Function) -> Vec<Inst> {
        func.layout
            .blocks()
            .flat_map(|block| func.layout.block_insts(block))
            .filter(|&inst| func.dfg.insts[inst].opcode() == Opcode::Load)
            .collect()
    }

    #[test]
    fn forwards_a_pointer_access_at_a_nonzero_offset() {
        let (mut func, _stored, _loaded) = pointer_access(&[8], &[8]);
        run_pass(&mut func);
        assert!(load_insts(&func).is_empty(), "a load at the stored offset must be forwarded");
    }

    #[test]
    fn does_not_forward_across_pointer_offsets() {
        let (mut func, _stored, _loaded) = pointer_access(&[0], &[8]);
        run_pass(&mut func);
        assert_eq!(
            load_insts(&func).len(),
            1,
            "a load at offset 8 must not read the value stored at offset 0"
        );
    }

    /// Two stores at different offsets, two loads at those offsets, summed so
    /// both loads are observed: each has to forward the value stored at its own
    /// offset, which only happens if the key carries the offset.
    #[test]
    fn forwards_each_offset_from_its_own_store() {
        let (mut func, stored, _loaded) = pointer_access(&[0, 8], &[0, 8]);
        run_pass(&mut func);
        assert!(load_insts(&func).is_empty(), "both loads must be forwarded");

        let block = func.layout.blocks().next().unwrap();
        let returned = func.layout.block_insts(block).last().unwrap();
        assert_eq!(func.dfg.insts[returned].opcode(), Opcode::Return);
        let sum = func.dfg.insts[returned].arguments(&func.dfg.value_lists)[0];
        let sum = func.dfg.resolve_aliases(sum);
        let ir::ValueDef::Result(sum_inst, 0) = func.dfg.value_def(sum) else {
            panic!("the sum is an instruction result")
        };
        assert_eq!(func.dfg.insts[sum_inst].opcode(), Opcode::Iadd);
        let args = func.dfg.insts[sum_inst].arguments(&func.dfg.value_lists).to_vec();
        assert_eq!(
            func.dfg.resolve_aliases(args[0]),
            stored[0],
            "the load at offset 0 must forward the value stored at offset 0"
        );
        assert_eq!(
            func.dfg.resolve_aliases(args[1]),
            stored[1],
            "the load at offset 8 must forward the value stored at offset 8"
        );
    }
}
