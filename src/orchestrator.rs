//! Module 9: CodaAGIOrchestrator — Central orchestration engine for the Coda AGI pipeline.
//!
//! IMPORTANT: Modules 23 (semantic_mutator) and 24 (meta_mutator) interact with
//! this orchestrator to mutate and extend the AGI processing pipeline.

use crate::fourier_engine::FourierEngine;
use crate::semantic_encoder::SemanticEncoder;
use crate::visual_tensor::VisualTensor3D;

/// Task execution status.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TaskStatus {
    Pending,
    Running,
    Completed,
    Failed,
}

/// Record of a completed or in-progress task.
#[derive(Debug, Clone)]
pub struct TaskRecord {
    pub description: String,
    pub status: TaskStatus,
    pub result_label: String,
}

/// Central orchestrator that coordinates the AGI processing pipeline.
///
/// Integrates FourierEngine, SemanticEncoder, and VisualTensor3D operations
/// to execute high-level cognitive tasks.
#[derive(Debug, Clone)]
pub struct CodaAGIOrchestrator {
    fourier: FourierEngine,
    semantic: SemanticEncoder,
    task_history: Vec<TaskRecord>,
    default_tensor_dims: (usize, usize, usize),
}

impl CodaAGIOrchestrator {
    /// Create a new orchestrator with default subsystems.
    pub fn new() -> Self {
        Self {
            fourier: FourierEngine::new(),
            semantic: SemanticEncoder::new(),
            task_history: Vec::new(),
            default_tensor_dims: (8, 8, 4), // 256 elements
        }
    }

    /// Create an orchestrator with custom tensor dimensions.
    pub fn with_dims(width: usize, height: usize, depth: usize) -> Self {
        Self {
            fourier: FourierEngine::new(),
            semantic: SemanticEncoder::new(),
            task_history: Vec::new(),
            default_tensor_dims: (width, height, depth),
        }
    }

    /// Execute a cognitive task described by natural language.
    ///
    /// The pipeline:
    /// 1. Semantically encode the task description
    /// 2. Project the encoding into a VisualTensor3D
    /// 3. Apply Fourier analysis for spectral features
    /// 4. Compute coherence energy
    /// 5. Return the result tensor
    pub fn execute_task(&mut self, task_desc: &str) -> Result<VisualTensor3D, String> {
        if task_desc.trim().is_empty() {
            return Err("Task description cannot be empty".to_string());
        }

        let mut record = TaskRecord {
            description: task_desc.to_string(),
            status: TaskStatus::Running,
            result_label: String::new(),
        };

        // Step 1: Semantic encoding
        let semantic_vec = self.semantic.encode(task_desc);

        // Step 2: Project into VisualTensor3D
        let (w, h, d) = self.default_tensor_dims;
        let total = w * h * d;
        let mut tensor_data = vec![0.0f32; total];

        // Distribute semantic vector across tensor dimensions with interference
        for (i, elem) in tensor_data.iter_mut().enumerate() {
            let sem_idx = i % semantic_vec.len();
            let phase = 2.0 * std::f32::consts::PI * (i as f32) / (total as f32);
            *elem = semantic_vec[sem_idx] * phase.cos()
                + semantic_vec[(sem_idx + 1) % semantic_vec.len()] * phase.sin() * 0.5;
        }

        let mut result = VisualTensor3D::from_data(tensor_data, w, h, d);
        result.label = format!("task:{}", task_desc.chars().take(32).collect::<String>());

        // Step 3: Fourier spectral analysis
        let spectrum = self.fourier.forward_fft(&result.data);
        let energy = self.fourier.compute_energy(&spectrum);

        // Step 4: Enhance tensor with spectral energy weighting
        if energy > 1e-10 {
            let energy_factor = (1.0 + energy.ln().max(0.0)) as f32;
            for val in result.data.iter_mut() {
                *val *= energy_factor;
            }
        }
        result.compute_coherence_energy();

        // Step 5: Update task record
        record.status = TaskStatus::Completed;
        record.result_label = result.label.clone();
        self.task_history.push(record);

        Ok(result)
    }

    /// Return the number of completed tasks.
    pub fn task_count(&self) -> usize {
        self.task_history.len()
    }

    /// Return a reference to the internal FourierEngine.
    pub fn fourier_engine(&self) -> &FourierEngine {
        &self.fourier
    }

    /// Return a mutable reference to the internal FourierEngine.
    pub fn fourier_engine_mut(&mut self) -> &mut FourierEngine {
        &mut self.fourier
    }

    /// Return a reference to the internal SemanticEncoder.
    pub fn semantic_encoder(&self) -> &SemanticEncoder {
        &self.semantic
    }

    /// Return a mutable reference to the internal SemanticEncoder.
    pub fn semantic_encoder_mut(&mut self) -> &mut SemanticEncoder {
        &mut self.semantic
    }

    /// Return the task history.
    pub fn task_history(&self) -> &Vec<TaskRecord> {
        &self.task_history
    }

    /// Compute semantic similarity between two text inputs.
    pub fn compute_similarity(&self, text_a: &str, text_b: &str) -> f32 {
        let vec_a = self.semantic.encode(text_a);
        let vec_b = self.semantic.encode(text_b);
        self.semantic.similarity(&vec_a, &vec_b)
    }
}

impl Default for CodaAGIOrchestrator {
    fn default() -> Self {
        Self::new()
    }
}
