//! Fuse `sinf(x)` + `cosf(x)` (or `sin`/`cos` for f64) with the same argument
//! into a single `sincosf`/`sincos` call, as LLVM does. The two libcalls share
//! the expensive argument reduction, so one `sincosf` is ~30% cheaper than
//! `sinf` + `cosf`. Only pairs inside one block, with nothing observable
//! between them, are fused: the fused call computes both results at the first
//! of the two sites, so a call in between (say `feclearexcept`) would observe
//! the sine's floating-point exceptions before the reset instead of after it.
use cranelift_codegen::cursor::{Cursor, FuncCursor};
use cranelift_codegen::ir::{
    self, AbiParam, InstBuilder, MemFlagsData, StackSlotData, StackSlotKind, Type, Value,
};
use cranelift_module::{Linkage, Module};

/// Whether an instruction can observe or change the floating-point environment,
/// i.e. whether the fused call must not be moved across it.
fn is_effectful(op: ir::Opcode) -> bool {
    op.is_call() || op.can_trap() || op.other_side_effects()
}

/// Returns whether any `sin`/`cos` pair was fused into one `sincos` call.
pub fn run(
    module: &mut dyn Module,
    func: &mut ir::Function,
    _analyses: &mut crate::analyses::Analyses,
) -> bool {
    // Apple's libm exports neither `sincos` nor `sincosf`, so fusing there turns
    // a correct call pair into an undefined symbol at link time.
    if module.isa().triple().operating_system.is_like_darwin() {
        return false;
    }
    let ptr_ty = module.isa().pointer_type();
    let call_conv = func.signature.call_conv;

    // Collect sin/cos call sites.
    struct Site {
        block: ir::Block,
        inst: ir::Inst,
        arg: Value,
        result: Value,
        ty: Type,
        /// Index of the call in its block, and the number of effectful
        /// instructions before it. Two calls can only be fused when the later
        /// one's count is exactly one more than the earlier one's, i.e. when
        /// the earlier call is the only effect between them.
        pos: usize,
        effects_before: usize,
    }

    /// Whether `b` (in `a`'s block) follows `a` with nothing effectful between.
    fn adjacent(a: &Site, b: &Site) -> bool {
        let (first, second) = if a.pos < b.pos { (a, b) } else { (b, a) };
        second.pos != first.pos && second.effects_before == first.effects_before + 1
    }
    // Collect sin/cos call sites. Discovery only reads the layout, so iterate it
    // directly rather than snapshotting the block/instruction lists into `Vec`s
    // (which would allocate for every function, call-free ones included).
    let mut sins: Vec<Site> = vec![];
    let mut coss: Vec<Site> = vec![];
    for block in func.layout.blocks() {
        let (mut pos, mut effects_before) = (0usize, 0usize);
        for inst in func.layout.block_insts(block) {
            let op = func.dfg.insts[inst].opcode();
            let this_pos = pos;
            let these_effects = effects_before;
            pos += 1;
            if is_effectful(op) {
                effects_before += 1;
            }
            let ir::InstructionData::Call { func_ref, args, .. } = func.dfg.insts[inst] else {
                continue;
            };
            let Some(name) = call_name(module, func, func_ref) else { continue };
            let is_sin = name == "sinf" || name == "sin";
            let is_cos = name == "cosf" || name == "cos";
            if !is_sin && !is_cos {
                continue;
            }
            let Some(arg0) = args.get(0, &func.dfg.value_lists) else { continue };
            let Some(&result) = func.dfg.inst_results(inst).first() else { continue };
            let site = Site {
                block,
                inst,
                arg: func.dfg.resolve_aliases(arg0),
                result,
                ty: func.dfg.value_type(arg0),
                pos: this_pos,
                effects_before: these_effects,
            };
            if is_sin { sins.push(site) } else { coss.push(site) }
        }
    }
    if sins.is_empty() || coss.is_empty() {
        return false;
    }

    // Pair each sin with a cos of the same argument whose block is dominated by
    // the sin's block. Collect pairs first so the DOM tree stays valid.
    let mut used = std::collections::HashSet::new();
    let mut pairs: Vec<(usize, usize)> = vec![];
    for (si, sin) in sins.iter().enumerate() {
        let Some((ci, _)) = coss.iter().enumerate().find(|(ci, cos)| {
            !used.contains(ci)
                && cos.arg == sin.arg
                && cos.ty == sin.ty
                && cos.block == sin.block
                && adjacent(sin, cos)
        }) else {
            continue;
        };
        used.insert(ci);
        pairs.push((si, ci));
    }
    if pairs.is_empty() {
        return false;
    }

    // Declare `sincosf` and/or `sincos` separately: a f32 pair and a f64 pair in
    // the same function need different callees.
    let mk_sig = |ty: Type| ir::Signature {
        params: vec![AbiParam::new(ty), AbiParam::new(ptr_ty), AbiParam::new(ptr_ty)],
        returns: vec![],
        call_conv,
    };
    let need_f32 = pairs.iter().any(|(si, _)| sins[*si].ty != ir::types::F64);
    let need_f64 = pairs.iter().any(|(si, _)| sins[*si].ty == ir::types::F64);
    let declare = |module: &mut dyn Module, func: &mut ir::Function, name: &str, ty: Type| {
        let sig = mk_sig(ty);
        module
            .declare_function(name, Linkage::Import, &sig)
            .ok()
            .map(|id| module.declare_func_in_func(id, func))
    };
    let f32_ref = if need_f32 { declare(module, func, "sincosf", ir::types::F32) } else { None };
    let f64_ref = if need_f64 { declare(module, func, "sincos", ir::types::F64) } else { None };
    let func_ref_of = |ty: Type| if ty == ir::types::F64 { f64_ref } else { f32_ref };

    let mut changed = false;
    for (si, ci) in pairs {
        let sin = &sins[si];
        let cos = &coss[ci];
        let Some(func_ref) = func_ref_of(sin.ty) else { continue };
        let bytes = sin.ty.bytes();
        let align_shift = bytes.trailing_zeros() as u8;
        let s_slot = func.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            bytes,
            align_shift,
        ));
        let c_slot = func.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            bytes,
            align_shift,
        ));
        // Both results are defined by this one call, so it has to precede every
        // use of either. When the cosine call comes first in the block, its
        // result can already be used before the sine call.
        let at = if cos.block == sin.block {
            let mut at = sin.inst;
            for inst in func.layout.block_insts(sin.block) {
                if inst == cos.inst {
                    at = cos.inst;
                    break;
                }
                if inst == sin.inst {
                    break;
                }
            }
            at
        } else {
            sin.inst
        };
        let mut pos = FuncCursor::new(func).at_inst(at);
        let s_addr = pos.ins().stack_addr(ptr_ty, s_slot, 0);
        let c_addr = pos.ins().stack_addr(ptr_ty, c_slot, 0);
        pos.ins().call(func_ref, &[sin.arg, s_addr, c_addr]);
        let s_val = pos.ins().load(sin.ty, MemFlagsData::trusted(), s_addr, 0);
        let c_val = pos.ins().load(sin.ty, MemFlagsData::trusted(), c_addr, 0);

        func.dfg.detach_inst_results(sin.inst);
        func.dfg.change_to_alias(sin.result, s_val);
        func.layout.remove_inst(sin.inst);

        func.dfg.detach_inst_results(cos.inst);
        func.dfg.change_to_alias(cos.result, c_val);
        func.layout.remove_inst(cos.inst);
        changed = true;
    }
    changed
}

/// Recover the declared name of a direct call's callee.
fn call_name(module: &dyn Module, func: &ir::Function, func_ref: ir::FuncRef) -> Option<String> {
    let ir::ExternalName::User(reff) = func.dfg.ext_funcs[func_ref].name else {
        return None;
    };
    let index = func.params.user_named_funcs()[reff].index;
    let func_id = cranelift_module::FuncId::from_u32(index);
    module.declarations().get_function_decl(func_id).name.clone()
}
