// tidy-alphabetical-start
// Note: please avoid adding other feature gates where possible
#![feature(rustc_private)]
// Only used to define intrinsics in `compiler_builtins.rs`.
#![cfg_attr(feature = "jit", feature(f16))]
#![cfg_attr(feature = "jit", feature(f128))]
// Note: please avoid adding other feature gates where possible
#![warn(rust_2018_idioms)]
#![warn(unreachable_pub)]
#![warn(unused_lifetimes)]
// tidy-alphabetical-end

extern crate rustc_abi;
extern crate rustc_ast;
extern crate rustc_attr_ir;
extern crate rustc_codegen_ssa;
extern crate rustc_const_eval;
extern crate rustc_data_structures;
extern crate rustc_errors;
extern crate rustc_hir;
extern crate rustc_index;
extern crate rustc_log;
extern crate rustc_middle;
extern crate rustc_session;
extern crate rustc_span;
#[cfg(feature = "jit")]
extern crate rustc_structures;
extern crate rustc_symbol_mangling;
extern crate rustc_target;

// This prevents duplicating functions and statics that are already part of the host rustc process.
#[allow(unused_extern_crates)]
extern crate rustc_driver;

use std::any::Any;
use std::env;
use std::sync::Arc;

use cranelift_codegen::isa::TargetIsa;
use cranelift_codegen::settings::{self, Configurable};
use rustc_codegen_ssa::traits::CodegenBackend;
use rustc_codegen_ssa::{CompiledModules, CrateInfo, TargetConfig, back};
use rustc_data_structures::unord::UnordSet;
use rustc_log::tracing::info;
use rustc_middle::dep_graph::IncrCompSession;
use rustc_session::config::{NATIVE_CPU, OutputFilenames};
use rustc_session::{CodegenBackendInit, EarlySession, Session};
use rustc_span::{Symbol, sym};
use rustc_target::spec::{Arch, CfgAbi, Env, Os};

pub use crate::config::*;
use crate::prelude::*;

mod abi;
mod allocator;
mod analyze;
mod base;
mod cast;
mod clifprof;
mod codegen_f16_f128;
mod codegen_i128;
mod common;
mod compiler_builtins;
mod config;
mod constant;
mod debuginfo;
mod discriminant;
mod driver;
mod global_asm;
mod inline_asm;
mod intrinsics;
mod linkage;
mod main_shim;
mod num;
mod optimize;
mod pointer;
mod pretty_clif;
mod toolchain;
mod unsize;
mod unwind_module;
mod value_and_place;
mod vtable;

// Cranelift optimization layer (same crate).
pub mod analyses;
pub mod pass;
pub mod passes;
pub mod passtime;
pub mod tunables;

pub use analyses::Analyses;
pub use pass::{Pass, PassCtx, PassManager};
pub(crate) use passes::inliner;
pub use passes::{
    BlockMemForwardPass, BoundsCheckPass, DeadLoopPass, DivTestPass, IfConvertPass,
    MemcpyInlinePass, RecLoopPass, RotatePass, SincosPass, StoreForwardPass, UnrollPass,
};

mod prelude {
    pub(crate) use cranelift_codegen::Context;
    pub(crate) use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
    pub(crate) use cranelift_codegen::ir::function::Function;
    pub(crate) use cranelift_codegen::ir::{
        AbiParam, Block, FuncRef, Inst, InstBuilder, MemFlagsData, Signature, SourceLoc, StackSlot,
        StackSlotData, StackSlotKind, TrapCode, Type, Value, types,
    };
    pub(crate) use cranelift_module::{self, DataDescription, FuncId, Linkage, Module};
    pub(crate) use rustc_abi::{BackendRepr, FIRST_VARIANT, FieldIdx, Scalar, Size, VariantIdx};
    pub(crate) use rustc_data_structures::fx::FxHashMap;
    pub(crate) use rustc_hir::def_id::{DefId, LOCAL_CRATE};
    pub(crate) use rustc_index::Idx;
    pub(crate) use rustc_middle::mir::{self, *};
    pub(crate) use rustc_middle::ty::layout::{LayoutOf, TyAndLayout};
    pub(crate) use rustc_middle::ty::{
        self, FloatTy, Instance, InstanceKind, IntTy, Ty, TyCtxt, UintTy,
    };
    pub(crate) use rustc_span::{Span, bug, span_bug};

    pub(crate) use crate::abi::*;
    pub(crate) use crate::base::{codegen_operand, codegen_place};
    pub(crate) use crate::cast::*;
    pub(crate) use crate::common::*;
    pub(crate) use crate::debuginfo::{DebugContext, UnwindContext};
    pub(crate) use crate::pointer::Pointer;
    pub(crate) use crate::value_and_place::{CPlace, CValue};
}

struct PrintOnPanic<F: Fn() -> String>(F);
impl<F: Fn() -> String> Drop for PrintOnPanic<F> {
    fn drop(&mut self) {
        if ::std::thread::panicking() {
            println!("{}", (self.0)());
        }
    }
}

pub struct CraneliftCodegenBackend {
    // Set by `init` if not already set. (E.g. by cg_clif.)
    pub config: Option<BackendConfig>,
}

impl CodegenBackend for CraneliftCodegenBackend {
    fn name(&self) -> &'static str {
        "cranelift"
    }

    fn init(&mut self, sess: &EarlySession) -> (CodegenBackendInit, TargetConfig) {
        use rustc_session::config::{InstrumentCoverage, LtoCli};

        match (sess.target.requires_lto, sess.early_lto()) {
            (true, _) | (false, LtoCli::Yes | LtoCli::Fat | LtoCli::NoParam | LtoCli::Thin) => {
                sess.dcx().fatal("LTO is not supported by rustc_codegen_cranelift")
            }
            (false, LtoCli::Unspecified | LtoCli::No) => {}
        }

        if sess.opts.cg.instrument_coverage() != InstrumentCoverage::No {
            sess.dcx()
                .fatal("`-Cinstrument-coverage` is LLVM specific and not supported by Cranelift");
        }

        // Set `config` if not already set.
        let config = self.config.get_or_insert_with(|| {
            BackendConfig::from_opts(&sess.opts.cg.llvm_args)
                .unwrap_or_else(|err| sess.dcx().fatal(err))
        });

        if config.jit_mode && !sess.opts.output_types.should_codegen() {
            sess.dcx().fatal("JIT mode doesn't work with `cargo check`");
        }

        let init = CodegenBackendInit {
            global_backend_features: vec![],
            // FIXME workaround for rust-lang/rustc_codegen_cranelift#1717
            replaced_rustc_intrinsics: vec![sym::fma],
            fallback_rustc_intrinsics: vec![sym::type_id_eq],
            thin_lto_supported: false,
        };

        // FIXME return the actually used target features. this is necessary for #[cfg(target_feature)]
        let target_features = match sess.target.arch {
            Arch::X86_64 if sess.target.os != Os::None => {
                // x86_64 mandates SSE2 support and rustc requires the x87 feature to be enabled
                vec![sym::fxsr, sym::sse, sym::sse2, Symbol::intern("x87")]
            }
            Arch::AArch64 => match &sess.target.os {
                Os::None => vec![],
                // On macOS the aes, sha2 and sha3 features are enabled by default and ring
                // fails to compile on macOS when they are not present.
                Os::MacOs => {
                    vec![sym::neon, Symbol::intern("fp-armv8"), sym::aes, sym::sha2, sym::sha3]
                }
                // AArch64 mandates Neon support
                _ => vec![sym::neon],
            },
            _ => vec![],
        };

        // FIXME(f16_f128): `rustc_codegen_llvm` currently disables support on Windows GNU
        // targets due to GCC using a different ABI than LLVM. Therefore `f16` and `f128`
        // won't be available when using a LLVM-built sysroot.
        let has_reliable_f16_f128 = !(sess.target.arch == Arch::X86_64
            && sess.target.os == Os::Windows
            && sess.target.env == Env::Gnu
            && sess.target.cfg_abi != CfgAbi::Llvm);

        // FIXME(f128): f128 math operations need f128 math symbols, which currently aren't always
        // filled in by compiler-builtins. The only libc that provides these currently is glibc.
        let has_reliable_f128_math = has_reliable_f16_f128 && sess.target.env == Env::Gnu;

        let config = TargetConfig {
            internal_target_features: UnordSet::from_iter(target_features),
            // `rustc_codegen_cranelift` polyfills functionality not yet
            // available in Cranelift.
            has_reliable_f16: has_reliable_f16_f128,
            has_reliable_f16_math: has_reliable_f16_f128,
            has_reliable_f16b: false,
            has_reliable_f128: has_reliable_f16_f128,
            has_reliable_f128_math,
        };

        (init, config)
    }

    fn print_version(&self) {
        println!("Cranelift version: {}", cranelift_codegen::VERSION);
    }

    fn has_mnemonic(&self, sess: &Session, mnemonic: &str) -> bool {
        // All Cranelift supported targets support ret except for s390x
        mnemonic == "ret" && sess.target.arch != Arch::S390x
    }

    fn target_cpu(&self, sess: &Session) -> String {
        // FIXME handle `-Ctarget-cpu=native`
        match sess.opts.cg.target_cpu {
            Some(ref name) => name,
            None => sess.target.cpu.as_ref(),
        }
        .to_owned()
    }

    fn codegen_crate(&self, tcx: TyCtxt<'_>) -> Box<dyn Any> {
        info!("codegen crate {}", tcx.crate_name(LOCAL_CRATE));
        let config = self.config.as_ref().unwrap();
        if config.jit_mode {
            #[cfg(feature = "jit")]
            driver::jit::run_jit(tcx, self.target_cpu(tcx.sess), config.jit_args.clone());

            #[cfg(not(feature = "jit"))]
            tcx.dcx().fatal("jit support was disabled when compiling rustc_codegen_cranelift");
        } else {
            let out = rustc_codegen_ssa::base::codegen_crate(driver::aot::AotDriver, tcx);
            crate::passtime::report("aot");
            Box::new(out)
        }
    }

    fn join_codegen(
        &self,
        ongoing_codegen: Box<dyn Any>,
        sess: &Session,
        incr_comp_session: Option<&mut IncrCompSession>,
        _outputs: &OutputFilenames,
        crate_info: &CrateInfo,
    ) -> CompiledModules {
        ongoing_codegen
            .downcast::<rustc_codegen_ssa::back::write::OngoingCodegen<driver::aot::AotDriver>>()
            .unwrap()
            .join(sess, incr_comp_session, crate_info)
    }
}

/// Determine if the Cranelift ir verifier should run.
///
/// Returns true when `-Zverify-llvm-ir` is passed, the `CG_CLIF_ENABLE_VERIFIER` env var is set to
/// 1 or when cg_clif is compiled with debug assertions enabled or false otherwise.
fn enable_verifier(sess: &Session) -> bool {
    sess.verify_llvm_ir()
        || cfg!(debug_assertions)
        || env::var("CG_CLIF_ENABLE_VERIFIER").as_deref() == Ok("1")
}

fn target_tuple(sess: &Session) -> target_lexicon::Triple {
    // Use versioned target tuple to make `OperatingSystem::MacOSX(...)`
    // contain a value, which we use when emitting `LC_BUILD_VERSION`.
    match back::versioned_llvm_target(sess).parse() {
        Ok(tuple) => tuple,
        Err(err) => sess.dcx().fatal(format!("target not recognized: {}", err)),
    }
}

fn build_isa(sess: &Session, jit: bool) -> Arc<dyn TargetIsa + 'static> {
    use target_lexicon::{Architecture, BinaryFormat};

    let target_tuple = crate::target_tuple(sess);

    let mut flags_builder = settings::builder();
    flags_builder
        .set(
            "is_pic",
            if jit && target_tuple.architecture != Architecture::X86_64 { "false" } else { "true" },
        )
        .unwrap();
    let enable_verifier = if enable_verifier(sess) { "true" } else { "false" };
    flags_builder.set("enable_verifier", enable_verifier).unwrap();
    flags_builder.set("regalloc_checker", enable_verifier).unwrap();

    let frame_ptr =
        { sess.target.options.frame_pointer }.ratchet(sess.opts.cg.force_frame_pointers);
    let preserve_frame_pointer = frame_ptr != rustc_target::spec::FramePointer::MayOmit;
    flags_builder
        .set("preserve_frame_pointers", if preserve_frame_pointer { "true" } else { "false" })
        .unwrap();

    let tls_model = match target_tuple.binary_format {
        BinaryFormat::Elf => "elf_gd",
        BinaryFormat::Macho => "macho",
        BinaryFormat::Coff => "coff",
        _ => "none",
    };
    flags_builder.set("tls_model", tls_model).unwrap();

    flags_builder.set("enable_llvm_abi_extensions", "true").unwrap();

    if let Some(align) = sess.opts.unstable_opts.min_function_alignment {
        flags_builder
            .set("log2_min_function_alignment", &align.bytes().ilog2().to_string())
            .unwrap();
    }

    use rustc_session::config::OptLevel;
    // `-C opt-level` is the single optimization-intensity knob (matching
    // rustc/LLVM and cg_clif): `0` skips the backend optimiser (egraph, LICM,
    // ...) AND, via `set_optimize_for_runtime`, the Cranelift pass layer and
    // inliner -- the standard "fastest build / debug" mode. `1/2/3/s/z` run
    // the full pipeline.
    let optimize = !matches!(sess.opts.optimize, OptLevel::No);
    crate::tunables::set_optimize_for_runtime(optimize);
    match sess.opts.optimize {
        OptLevel::No => {
            flags_builder.set("opt_level", "none").unwrap();
        }
        OptLevel::Less
        | OptLevel::More
        | OptLevel::Size
        | OptLevel::SizeMin
        | OptLevel::Aggressive => {
            // LLVM maps `-O3` to a speed-only objective; cg_clif used to always
            // ask Cranelift for `speed_and_size`, which lets the backend prefer
            // shorter encodings over the fastest ones. `CLIF_OPT_LEVEL`
            // overrides this for experimentation.
            let level = crate::tunables::opt_level().unwrap_or("speed_and_size");
            flags_builder.set("opt_level", level).unwrap();
        }
    }
    // The single-pass allocator builds ~0.7% faster but is markedly slower at
    // runtime, so it stays an explicit, opt-in choice independent of opt-level.
    if std::env::var_os("CLIF_FASTALLOC").is_some() {
        flags_builder.set("regalloc_algorithm", "single_pass").unwrap();
    }

    if let target_lexicon::OperatingSystem::Windows = target_tuple.operating_system {
        // FIXME remove dependency on this from the Rust ABI. cc bytecodealliance/wasmtime#9510
        flags_builder.enable("enable_multi_ret_implicit_sret").unwrap();
    }

    if let Architecture::S390x = target_tuple.architecture {
        // FIXME remove dependency on this from the Rust ABI. cc bytecodealliance/wasmtime#9510
        flags_builder.enable("enable_multi_ret_implicit_sret").unwrap();
    }

    if let Architecture::Aarch64(_) | Architecture::Riscv64(_) | Architecture::X86_64 =
        target_tuple.architecture
    {
        // Windows depends on stack probes to grow the committed part of the stack.
        // On other platforms it helps prevents stack smashing.
        flags_builder.enable("enable_probestack").unwrap();
        flags_builder.set("probestack_strategy", "inline").unwrap();
    } else {
        // __cranelift_probestack is not provided and inline stack probes are only supported on
        // AArch64, Riscv64 and x86_64.
        flags_builder.set("enable_probestack", "false").unwrap();
    }

    let flags = settings::Flags::new(flags_builder);

    let mut isa_builder = match sess.opts.cg.target_cpu.as_deref() {
        Some(NATIVE_CPU) => cranelift_native::builder_with_options(true).unwrap(),
        Some(value) => {
            let mut builder =
                cranelift_codegen::isa::lookup(target_tuple.clone()).unwrap_or_else(|err| {
                    sess.dcx().fatal(format!("can't compile for {}: {}", target_tuple, err));
                });
            if builder.enable(value).is_err() {
                sess.dcx()
                    .fatal("the specified target cpu isn't currently supported by Cranelift.");
            }
            builder
        }
        None => {
            let mut builder =
                cranelift_codegen::isa::lookup(target_tuple.clone()).unwrap_or_else(|err| {
                    sess.dcx().fatal(format!("can't compile for {}: {}", target_tuple, err));
                });
            if target_tuple.architecture == Architecture::X86_64 {
                // Only set the target cpu on x86_64 as Cranelift is missing
                // the target cpu list for most other targets.
                builder.enable(sess.target.cpu.as_ref()).unwrap();
            }
            builder
        }
    };

    if let Architecture::X86_64 = target_tuple.architecture {
        if sess.target.features.split(',').any(|feat| feat == "+cmpxchg16b") {
            isa_builder.enable("has_cmpxchg16b").unwrap();
        }
    }

    // Apply the target's features to the ISA builder. Without this the builder
    // only sees the CPU name, so `+avx2`/`+bmi2`/`+fma` are silently dropped and
    // code that relies on them (`memchr`, `aho-corasick`, `regex`) stays on the
    // SSE2 or scalar path. Unknown names (e.g. `crt-static`) are not ISA
    // features, so a failed `enable` is ignored.
    let cg_features = &sess.opts.cg.target_feature;
    let debug = std::env::var_os("CLIF_ISA_DEBUG").is_some();

    // rustc spells the x86 features `avx2` / `sse4.1`, CLIF's settings are
    // `has_avx2` / `has_sse41`, and one setting is spelled with an underscore.
    fn clif_setting(name: &str) -> String {
        match name {
            "avxvnni" => "has_avx_vnni".to_string(),
            other => format!("has_{}", other.replace('.', "")),
        }
    }

    // `internal_target_features` adds the `-Ctarget-feature` flags to the
    // target's own list; the raw strings are applied too so CLIF-specific
    // names still work.
    let enabled: Vec<&str> = sess
        .internal_target_features
        .iter()
        .map(|f| f.as_str())
        .chain(
            sess.target
                .features
                .split(',')
                .chain(cg_features.split(','))
                .filter_map(|f| f.strip_prefix('+')),
        )
        .collect();
    for &name in &enabled {
        let mut res = isa_builder.enable(name);
        if res.is_err() {
            res = isa_builder.enable(&clif_setting(name));
        }
        if debug {
            eprintln!("clif: target feature +{} -> {:?}", name, res);
        }
    }

    // CLIF gates every VEX/EVEX encoding on `has_avx`, while rustc applies
    // `-Ctarget-feature` without resolving the implied features: `+avx2` alone
    // leaves `has_avx` unset and the backend silently keeps the SSE2 lowering.
    if matches!(target_tuple.architecture, target_lexicon::Architecture::X86_64) {
        let wants_avx = enabled.iter().any(|f| *f == "fma" || f.starts_with("avx"));
        // AVX-512 implies AVX2, and AVX2 implies AVX; rustc applies the flags as
        // written, so the implications have to be closed here.
        let wants_avx512 = enabled.iter().any(|f| f.starts_with("avx512"));
        if wants_avx512 {
            let _ = isa_builder.set("has_avx2", "true");
        }
        if wants_avx || wants_avx512 {
            let _ = isa_builder.set("has_avx", "true");
        }
        if debug {
            eprintln!(
                "clif: avx widening -> avx={} avx2={}",
                wants_avx || wants_avx512,
                wants_avx512
            );
        }
    }

    for feat in sess.target.features.split(',').chain(cg_features.split(',')) {
        let Some(name) = feat.strip_prefix('-') else { continue };
        let res = isa_builder.set(&clif_setting(name), "false");
        if name == "c" {
            // rustc's `-c` turns off both halves of the RISC-V compressed
            // preset, which CLIF exposes as two settings; `set` rejects the
            // preset name itself, so neither would otherwise be cleared.
            let _ = isa_builder.set("has_zca", "false");
            let _ = isa_builder.set("has_zcd", "false");
        }
        if debug {
            eprintln!("clif: target feature -{} -> {:?}", name, res);
        }
    }

    match isa_builder.finish(flags) {
        Ok(target_isa) => target_isa,
        Err(err) => sess.dcx().fatal(format!("failed to build TargetIsa: {}", err)),
    }
}

/// This is the entrypoint for a hot plugged rustc_codegen_cranelift
#[unsafe(no_mangle)]
pub fn __rustc_codegen_backend() -> Box<dyn CodegenBackend> {
    Box::new(CraneliftCodegenBackend { config: None })
}
