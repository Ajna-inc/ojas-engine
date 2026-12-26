//! Any single-input ONNX graph of the vision IR run as a tensor function: image-like or flat input
//! in, every output out (f32). The route for networks exported from the reference framework modules (SAM's encoder
//! and mask decoder, MoGe, BiRefNet ...) when no purpose-built head exists. CPU or a CUDA card.

use anyhow::{ensure, Result};

use crate::{exec_cpu, import, passes, Device};

pub struct GraphModel {
    graph: crate::ir::Graph,
    cpu: Option<exec_cpu::CpuExecutor>,
    #[cfg(feature = "cuda")]
    gpu: Option<crate::exec_gpu::CudaExecutor>,
}

impl GraphModel {
    pub fn load(path: &str, threads: usize, device: Device) -> Result<GraphModel> {
        let model = ojas_formats::onnx::load(path)?;
        let mut graph = import(&model, &Default::default())?;
        passes::optimize(&mut graph);
        ensure!(graph.inputs.len() == 1, "graph model: one input expected, got {}", graph.inputs.len());
        #[cfg(feature = "cuda")]
        if let Device::Cuda(o) = device {
            passes::lower_for_gpu(&mut graph);
            let gpu = crate::exec_gpu::CudaExecutor::new(&graph, o)?;
            return Ok(GraphModel { graph, cpu: None, gpu: Some(gpu) });
        }
        let _ = device;
        let cpu = exec_cpu::CpuExecutor::new(&graph, threads);
        Ok(GraphModel { graph, cpu: Some(cpu), #[cfg(feature = "cuda")] gpu: None })
    }

    pub fn input_shape(&self) -> Vec<usize> {
        self.graph.shape(self.graph.inputs[0]).to_vec()
    }

    pub fn output_shapes(&self) -> Vec<Vec<usize>> {
        self.graph.outputs.iter().map(|&o| self.graph.shape(o).to_vec()).collect()
    }

    pub fn run(&mut self, input: &[f32]) -> Result<Vec<Vec<f32>>> {
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu.as_mut() {
            return g.run(input);
        }
        let ex = self.cpu.as_mut().expect("an executor");
        ex.run(&self.graph, &[input])
    }
}
