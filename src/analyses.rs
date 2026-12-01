//! Lazily computed, cacheable function analyses shared by the pass pipeline.
//!
//! Before this existed every pass that needed a CFG, a dominator tree or a loop
//! forest rebuilt it from scratch, and a pass that ran twice in a row rebuilt
//! the same analysis twice. The manager now keeps one copy per function and
//! invalidates it whenever a pass has rewritten the function.

use cranelift_codegen::dominator_tree::DominatorTree;
use cranelift_codegen::flowgraph::ControlFlowGraph;
use cranelift_codegen::ir::Function;
use cranelift_codegen::loop_analysis::LoopAnalysis;

#[derive(Default)]
pub struct Analyses {
    cfg: Option<ControlFlowGraph>,
    domtree: Option<DominatorTree>,
    loops: Option<LoopAnalysis>,
}

impl Analyses {
    pub fn new() -> Self {
        Self::default()
    }

    /// Drop every cached analysis. The manager calls this after a pass that
    /// reports it may have changed the function.
    pub fn invalidate(&mut self) {
        self.cfg = None;
        self.domtree = None;
        self.loops = None;
    }

    fn ensure_cfg(&mut self, func: &Function) {
        if self.cfg.is_none() {
            self.cfg = Some(ControlFlowGraph::with_function(func));
        }
    }

    fn ensure_domtree(&mut self, func: &Function) {
        if self.domtree.is_none() {
            self.ensure_cfg(func);
            let mut dom = DominatorTree::new();
            dom.compute(func, self.cfg.as_ref().unwrap());
            self.domtree = Some(dom);
        }
    }

    pub fn cfg(&mut self, func: &Function) -> &ControlFlowGraph {
        self.ensure_cfg(func);
        self.cfg.as_ref().unwrap()
    }

    /// The CFG and dominator tree together, for callers that need both at once.
    pub fn cfg_and_domtree(&mut self, func: &Function) -> (&ControlFlowGraph, &DominatorTree) {
        self.ensure_domtree(func);
        (self.cfg.as_ref().unwrap(), self.domtree.as_ref().unwrap())
    }

    pub fn domtree(&mut self, func: &Function) -> &DominatorTree {
        self.ensure_domtree(func);
        self.domtree.as_ref().unwrap()
    }

    pub fn loops(&mut self, func: &Function) -> &LoopAnalysis {
        if self.loops.is_none() {
            self.ensure_domtree(func);
            let mut loops = LoopAnalysis::new();
            loops.compute(func, self.cfg.as_ref().unwrap(), self.domtree.as_ref().unwrap());
            self.loops = Some(loops);
        }
        self.loops.as_ref().unwrap()
    }
}
