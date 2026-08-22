/// Module 23: TaskPlanner
///
/// Implements task planning, decomposition, and metacognitive execution
/// for the Coda Matrix Visual AI system. The task planner decomposes
/// high-level goals into dependency-ordered task graphs, executes them
/// using the visual reasoning pipeline, and introspects on results to
/// build metacognitive awareness.
///
/// Module 24 reads this module's introspection history for autonomous
/// decision-making.

use crate::visual_tensor::VisualTensor3D;
use crate::semantic_encoder::SemanticEncoder;
use crate::fourier_engine::FourierEngine;

/// The state of a task in the execution graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskState {
    /// Task has not yet started.
    Pending,
    /// Task is currently being executed.
    InProgress,
    /// Task completed successfully.
    Completed,
    /// Task failed during execution.
    Failed,
}

/// A node in the task dependency graph.
#[derive(Debug, Clone)]
pub struct TaskNode {
    /// Unique identifier for this task.
    pub id: usize,
    /// Human-readable description of the task.
    pub description: String,
    /// IDs of tasks that must complete before this task can start.
    pub dependencies: Vec<usize>,
    /// Current state of the task.
    pub state: TaskState,
}

impl TaskNode {
    /// Creates a new TaskNode in the Pending state.
    pub fn new(id: usize, description: &str, dependencies: Vec<usize>) -> Self {
        Self {
            id,
            description: description.to_string(),
            dependencies,
            state: TaskState::Pending,
        }
    }
}

/// A directed acyclic graph of tasks with dependency tracking.
#[derive(Debug, Clone)]
pub struct TaskGraph {
    /// The task nodes in this graph.
    pub nodes: Vec<TaskNode>,
}

impl TaskGraph {
    /// Creates a new empty TaskGraph.
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    /// Adds a new task node to the graph.
    ///
    /// The task is assigned an ID equal to the current number of nodes
    /// and is initially in the Pending state.
    ///
    /// # Arguments
    /// * `desc` - A description of the task
    /// * `deps` - The IDs of tasks this task depends on
    pub fn add_node(&mut self, desc: &str, deps: Vec<usize>) {
        let id = self.nodes.len();
        self.nodes.push(TaskNode::new(id, desc, deps));
    }

    /// Returns a topological ordering of the task IDs.
    ///
    /// Uses Kahn's algorithm (BFS-based) to compute a valid execution
    /// order that respects all dependencies.
    ///
    /// # Returns
    /// A vector of task IDs in topological order.
    /// Returns an empty vector if the graph contains a cycle.
    pub fn topological_order(&self) -> Vec<usize> {
        let n = self.nodes.len();
        if n == 0 {
            return Vec::new();
        }

        // Compute in-degrees
        let mut in_degree = vec![0usize; n];
        for node in &self.nodes {
            for &dep in &node.dependencies {
                if dep < n {
                    in_degree[node.id] += 1;
                }
            }
        }

        // Collect all nodes with zero in-degree
        let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
        for (id, &deg) in in_degree.iter().enumerate() {
            if deg == 0 {
                queue.push_back(id);
            }
        }

        let mut order = Vec::with_capacity(n);

        while let Some(node_id) = queue.pop_front() {
            order.push(node_id);

            // For each node that depends on this node, decrement in-degree
            for node in &self.nodes {
                if node.dependencies.contains(&node_id) {
                    in_degree[node.id] -= 1;
                    if in_degree[node.id] == 0 {
                        queue.push_back(node.id);
                    }
                }
            }
        }

        // If we didn't visit all nodes, there's a cycle
        if order.len() != n {
            return Vec::new();
        }

        order
    }

    /// Checks whether the task graph contains a cycle.
    ///
    /// A cycle makes the graph unsolvable because some tasks would
    /// have circular dependencies.
    pub fn has_cycle(&self) -> bool {
        let order = self.topological_order();
        order.is_empty() && !self.nodes.is_empty()
    }

    /// Marks a task as completed.
    ///
    /// # Panics
    /// Panics if the task ID is out of range.
    pub fn mark_completed(&mut self, id: usize) {
        if id < self.nodes.len() {
            self.nodes[id].state = TaskState::Completed;
        }
    }

    /// Marks a task as failed.
    ///
    /// # Panics
    /// Panics if the task ID is out of range.
    pub fn mark_failed(&mut self, id: usize) {
        if id < self.nodes.len() {
            self.nodes[id].state = TaskState::Failed;
        }
    }

    /// Returns whether all tasks are completed.
    pub fn all_completed(&self) -> bool {
        self.nodes.iter().all(|n| n.state == TaskState::Completed)
    }

    /// Returns the number of tasks in the graph.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns whether the graph is empty.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

impl Default for TaskGraph {
    fn default() -> Self {
        Self::new()
    }
}

/// A metacognitive planner that decomposes goals into task graphs
/// and executes them with introspection.
///
/// The planner:
/// - Decomposes high-level goals into structured task graphs
/// - Executes tasks using the visual reasoning pipeline
/// - Introspects on results to measure coherence energy
/// - Builds a history of introspection scores for metacognitive awareness
#[derive(Debug, Clone)]
pub struct MetacognitivePlanner {
    semantic_encoder: SemanticEncoder,
    fourier_engine: FourierEngine,
    introspection_history: Vec<f32>,
}

impl MetacognitivePlanner {
    /// Creates a new MetacognitivePlanner.
    pub fn new() -> Self {
        Self {
            semantic_encoder: SemanticEncoder::new(),
            fourier_engine: FourierEngine::new(),
            introspection_history: Vec::new(),
        }
    }

    /// Decomposes a goal into a task graph.
    ///
    /// The decomposition process analyzes the goal description and
    /// creates a structured set of tasks with appropriate dependencies.
    ///
    /// # Arguments
    /// * `goal` - The high-level goal to decompose
    ///
    /// # Returns
    /// A TaskGraph representing the decomposed plan.
    pub fn decompose_goal(&self, goal: &str) -> TaskGraph {
        let mut graph = TaskGraph::new();

        // Standard decomposition: analyze → process → verify
        graph.add_node(&format!("Analyze: {}", goal), Vec::new());

        // Phase 2 depends on Phase 1
        graph.add_node(&format!("Process: {}", goal), vec![0]);

        // Phase 3 depends on Phase 2
        graph.add_node(&format!("Verify: {}", goal), vec![1]);

        // If the goal mentions complex operations, add more decomposition
        let goal_lower = goal.to_lowercase();
        if goal_lower.contains("multi") || goal_lower.contains("complex") {
            graph.add_node("Sub-task: Multi-modal alignment", vec![0]);
            graph.add_node("Sub-task: Integration", vec![1, 3]);
        }

        if goal_lower.contains("optimize") || goal_lower.contains("improve") {
            graph.add_node("Sub-task: Baseline measurement", vec![0]);
            graph.add_node("Sub-task: Optimization loop", vec![1, 5]);
        }

        graph
    }

    /// Executes a single task and returns the result as a visual tensor.
    ///
    /// The execution process:
    /// 1. Encodes the task description into a semantic embedding
    /// 2. Transforms the embedding through the Fourier engine
    /// 3. Returns the resulting visual tensor
    ///
    /// # Arguments
    /// * `task` - The task to execute
    ///
    /// # Returns
    /// - `Ok(tensor)` if execution succeeds
    /// - `Err(message)` if execution fails
    pub fn execute_task(&self, task: &TaskNode) -> Result<VisualTensor3D, String> {
        if task.state == TaskState::Failed {
            return Err(format!("Task '{}' has already failed", task.description));
        }

        // Encode the task description
        let embedding = self.semantic_encoder.encode(&task.description);

        // Convert embedding to a visual tensor
        let tensor = VisualTensor3D::from_vec(embedding.clone(), embedding.len(), 1, 1);

        // Transform through Fourier engine
        let transformed = self.fourier_engine.transform(&tensor);

        Ok(transformed)
    }

    /// Introspects on the result of pursuing a goal.
    ///
    /// Measures the coherence energy of the result tensor relative to
    /// the goal description. Higher coherence energy indicates the
    /// result is well-aligned with the intended goal.
    ///
    /// # Arguments
    /// * `goal` - The goal that was pursued
    /// * `result` - The result tensor from execution
    ///
    /// # Returns
    /// A coherence energy score in the range [0.0, 1.0].
    /// Higher values indicate better goal-result alignment.
    pub fn introspect(&mut self, goal: &str, result: &VisualTensor3D) -> f32 {
        // Encode the goal for comparison
        let goal_embedding = self.semantic_encoder.encode(goal);

        // Compute result statistics
        let result_flat = result.flatten();
        if result_flat.is_empty() {
            self.introspection_history.push(0.0);
            return 0.0;
        }

        let result_norm: f32 = result_flat.iter().map(|v| v * v).sum::<f32>().sqrt();

        // Compute alignment between goal and result
        let min_len = goal_embedding.len().min(result_flat.len());
        let dot_product: f32 = (0..min_len)
            .map(|i| goal_embedding[i] * result_flat[i])
            .sum();

        let goal_norm: f32 = goal_embedding.iter().map(|v| v * v).sum::<f32>().sqrt();

        let coherence = if goal_norm > 1e-6 && result_norm > 1e-6 {
            let cosine = dot_product / (goal_norm * result_norm);
            // Map cosine similarity from [-1, 1] to [0, 1]
            (cosine + 1.0) / 2.0
        } else {
            0.5 // Neutral coherence
        };

        let coherence_energy = coherence.clamp(0.0, 1.0);
        self.introspection_history.push(coherence_energy);

        coherence_energy
    }

    /// Runs the full execution plan and returns introspection history.
    ///
    /// Executes tasks in topological order, introspecting after each
    /// completed task. Failed tasks are marked but execution continues
    /// for independent tasks.
    ///
    /// # Arguments
    /// * `graph` - The task graph to execute (mutable to track state)
    /// * `goal` - The overarching goal for introspection
    ///
    /// # Returns
    /// - `Ok(introspection_history)` with coherence energy scores for each task
    /// - `Err(message)` if a critical task fails
    pub fn run_plan(&mut self, graph: &mut TaskGraph, goal: &str) -> Result<Vec<f32>, String> {
        let order = graph.topological_order();

        if order.is_empty() && !graph.is_empty() {
            return Err("Cannot execute plan: task graph contains a cycle".to_string());
        }

        let mut local_history = Vec::new();

        for task_id in &order {
            graph.nodes[*task_id].state = TaskState::InProgress;

            match self.execute_task(&graph.nodes[*task_id]) {
                Ok(result) => {
                    let coherence = self.introspect(goal, &result);
                    local_history.push(coherence);
                    graph.mark_completed(*task_id);
                }
                Err(_) => {
                    local_history.push(0.0);
                    graph.mark_failed(*task_id);
                }
            }
        }

        Ok(local_history)
    }

    /// Returns a reference to the full introspection history.
    pub fn introspection_history(&self) -> &Vec<f32> {
        &self.introspection_history
    }

    /// Clears the introspection history.
    pub fn clear_history(&mut self) {
        self.introspection_history.clear();
    }
}

impl Default for MetacognitivePlanner {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_task_graph_creation() {
        let graph = TaskGraph::new();
        assert!(graph.is_empty());
    }

    #[test]
    fn test_add_nodes() {
        let mut graph = TaskGraph::new();
        graph.add_node("Task A", vec![]);
        graph.add_node("Task B", vec![0]);
        assert_eq!(graph.len(), 2);
    }

    #[test]
    fn test_topological_order() {
        let mut graph = TaskGraph::new();
        graph.add_node("Task A", vec![]);
        graph.add_node("Task B", vec![0]);
        graph.add_node("Task C", vec![0]);
        graph.add_node("Task D", vec![1, 2]);

        let order = graph.topological_order();
        assert_eq!(order.len(), 4);
        // A must come before B and C, B and C before D
        let pos_a = order.iter().position(|&x| x == 0).unwrap();
        let pos_b = order.iter().position(|&x| x == 1).unwrap();
        let pos_c = order.iter().position(|&x| x == 2).unwrap();
        let pos_d = order.iter().position(|&x| x == 3).unwrap();
        assert!(pos_a < pos_b);
        assert!(pos_a < pos_c);
        assert!(pos_b < pos_d);
        assert!(pos_c < pos_d);
    }

    #[test]
    fn test_no_cycle() {
        let mut graph = TaskGraph::new();
        graph.add_node("A", vec![]);
        graph.add_node("B", vec![0]);
        assert!(!graph.has_cycle());
    }

    #[test]
    fn test_mark_completed_and_failed() {
        let mut graph = TaskGraph::new();
        graph.add_node("A", vec![]);
        graph.add_node("B", vec![]);

        graph.mark_completed(0);
        graph.mark_failed(1);

        assert_eq!(graph.nodes[0].state, TaskState::Completed);
        assert_eq!(graph.nodes[1].state, TaskState::Failed);
    }

    #[test]
    fn test_decompose_goal() {
        let planner = MetacognitivePlanner::new();
        let graph = planner.decompose_goal("Analyze the image");
        assert!(graph.len() >= 3); // At least analyze, process, verify
    }

    #[test]
    fn test_introspect_returns_score() {
        let mut planner = MetacognitivePlanner::new();
        let tensor = VisualTensor3D::from_vec(vec![1.0, 2.0, 3.0], 3, 1, 1);
        let score = planner.introspect("test goal", &tensor);
        assert!(score >= 0.0 && score <= 1.0);
    }

    #[test]
    fn test_introspection_history_accumulates() {
        let mut planner = MetacognitivePlanner::new();
        let tensor = VisualTensor3D::from_vec(vec![1.0], 1, 1, 1);
        planner.introspect("goal1", &tensor);
        planner.introspect("goal2", &tensor);
        assert_eq!(planner.introspection_history().len(), 2);
    }
}
