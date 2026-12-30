//! `deepseek41` as an `ojas_core::Model`: what `ojas run` / `ojas serve` drive on CUDA.
//!
//! The runner keeps its own position; this wrapper checks that the engine's positions follow it
//! (a prompt at position 0 starts a new sequence) and answers greedy decodes with the argmax of
//! the logits, or the logits themselves for sampling.

use std::cell::{Cell, RefCell};

use anyhow::{ensure, Result};

use super::runner::{argmax, CudaDs41, Ds41Opts};

pub struct CudaDs41Model {
    run: RefCell<CudaDs41>,
    /// Logits of the last position fed, until the next call.
    last: RefCell<Option<Vec<f32>>>,
    context: usize,
    broken: Cell<bool>,
}

impl CudaDs41Model {
    /// Load every layer of the file at `path` (shard 1 of the split file). Fails with the memory
    /// numbers when the card is too small.
    pub fn load(path: &str, context: usize) -> Result<Self> {
        let mut opts = Ds41Opts::default();
        opts.layers = 0;
        opts.max_ctx = context.max(256);
        let m = CudaDs41::load(path, opts)?;
        Ok(Self { run: RefCell::new(m), last: RefCell::new(None), context: context.max(256), broken: Cell::new(false) })
    }

    /// Per-run report: expert pool hit rates and Engram reads.
    pub fn report(&self) -> String {
        let m = self.run.borrow();
        format!("{}\n{}", m.pool_stats().report(), m.engram_report())
    }

    fn feed(&self, tokens: &[u32], pos: usize) -> Result<Vec<f32>> {
        ensure!(!self.broken.get(), "a previous call failed in the middle of the sequence; reset the session");
        let mut m = self.run.borrow_mut();
        if pos == 0 {
            m.reset();
        }
        ensure!(m.position() == pos, "deepseek41 decodes in order: at position {} but asked for {pos}", m.position());
        ensure!(pos + tokens.len() <= self.context, "context of {} positions is full", self.context);
        match m.forward(tokens, false) {
            Ok(mut v) => Ok(v.pop().unwrap()),
            Err(e) => {
                self.broken.set(true);
                Err(e)
            }
        }
    }

    fn note<T>(&self, what: &str, r: Result<T>) -> Option<T> {
        match r {
            Ok(v) => Some(v),
            Err(e) => {
                eprintln!("CudaDs41 {what}: {e:#}");
                None
            }
        }
    }
}

impl ojas_core::Model for CudaDs41Model {
    fn context_capacity(&self) -> usize { self.context }
    fn n_layers(&self) -> usize { self.run.borrow().n_layers() }
    fn hidden_dim(&self) -> usize { self.run.borrow().cfg.n_embd }
    fn prefill_step(&self) -> usize { 32 }
    fn prefill(&self, tokens: &[u32], base_pos: usize) {
        if tokens.is_empty() {
            return;
        }
        let r = self.feed(tokens, base_pos);
        *self.last.borrow_mut() = self.note("prefill", r);
    }
    fn reset_session(&self) {
        self.run.borrow_mut().reset();
        self.broken.set(false);
        *self.last.borrow_mut() = None;
    }
    fn forward_id(&self, token: u32, pos: usize) -> u32 {
        let r = self.feed(&[token], pos);
        match self.note("decode", r) {
            Some(l) => argmax(&l),
            None => u32::MAX,
        }
    }
    fn forward_logits(&self, token: u32, pos: usize) -> Option<Vec<f32>> {
        let r = self.feed(&[token], pos);
        self.note("decode", r)
    }
}
