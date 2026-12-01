//! A minimal pass manager and the context a pass runs in.

use cranelift_codegen::Context;
use cranelift_module::Module;

use crate::analyses::Analyses;

/// Everything a pass may touch: the function being optimized (inside `ctx`),
/// the module it will be emitted into, and the shared analysis cache.
pub struct PassCtx<'a> {
    pub ctx: &'a mut Context,
    pub module: &'a mut dyn Module,
    pub analyses: &'a mut Analyses,
}

pub trait Pass {
    fn name(&self) -> &'static str;

    /// Run the pass over `pctx.ctx.func`. Returns whether the function changed.
    fn run(&mut self, pctx: &mut PassCtx<'_>) -> bool;
}

#[derive(Default)]
pub struct PassManager<'a> {
    passes: Vec<Box<dyn Pass + 'a>>,
}

impl<'a> PassManager<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, pass: Box<dyn Pass + 'a>) -> &mut Self {
        self.passes.push(pass);
        self
    }

    pub fn passes(&self) -> impl Iterator<Item = &dyn Pass> {
        self.passes.iter().map(|p| p.as_ref())
    }

    pub fn run(&mut self, pctx: &mut PassCtx<'_>) {
        for pass in &mut self.passes {
            pass.run(pctx);
            pctx.analyses.invalidate();
        }
    }
}
