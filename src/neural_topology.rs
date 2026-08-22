//! Module 6: NeuralTopology — Graph-based neural network topology for signal propagation.
//!
//! Represents a directed weighted graph where nodes are neural units and
//! edges are synaptic connections. Signal propagation follows connection weights.

use std::collections::HashMap;

/// A single node in the neural topology graph.
#[derive(Debug, Clone)]
pub struct NeuralNode {
    pub id: usize,
    pub activation: f32,
    pub bias: f32,
}

/// A directed weighted connection between two nodes.
#[derive(Debug, Clone)]
pub struct NeuralConnection {
    pub from: usize,
    pub to: usize,
    pub weight: f32,
}

/// Directed graph topology for neural signal propagation.
#[derive(Debug, Clone)]
pub struct NeuralTopology {
    nodes: HashMap<usize, NeuralNode>,
    connections: Vec<NeuralConnection>,
    /// Adjacency list: node_id -> list of (target_id, weight) pairs
    adjacency: HashMap<usize, Vec<(usize, f32)>>,
    next_node_id: usize,
}

impl NeuralTopology {
    /// Create a new empty topology.
    pub fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            connections: Vec::new(),
            adjacency: HashMap::new(),
            next_node_id: 0,
        }
    }

    /// Add a new node with zero initial activation and bias.
    pub fn add_node(&mut self, id: usize) {
        self.nodes.insert(
            id,
            NeuralNode {
                id,
                activation: 0.0,
                bias: 0.0,
            },
        );
        self.adjacency.insert(id, Vec::new());
        if id >= self.next_node_id {
            self.next_node_id = id + 1;
        }
    }

    /// Add a node with a specific bias.
    pub fn add_node_with_bias(&mut self, id: usize, bias: f32) {
        self.nodes.insert(
            id,
            NeuralNode {
                id,
                activation: 0.0,
                bias,
            },
        );
        self.adjacency.insert(id, Vec::new());
        if id >= self.next_node_id {
            self.next_node_id = id + 1;
        }
    }

    /// Create a directed connection between two nodes with a given weight.
    pub fn connect(&mut self, from: usize, to: usize, weight: f32) {
        self.connections.push(NeuralConnection {
            from,
            to,
            weight,
        });
        self.adjacency
            .entry(from)
            .or_insert_with(Vec::new)
            .push((to, weight));
    }

    /// Propagate an input signal through the topology.
    ///
    /// Input values are assigned to nodes in order (node 0, 1, 2, ...).
    /// Each node computes: activation = tanh(sum(inputs * weights) + bias).
    /// Returns the final activation values of all nodes, sorted by id.
    pub fn propagate(&mut self, input: &Vec<f32>) -> Vec<f32> {
        // Reset all activations
        for node in self.nodes.values_mut() {
            node.activation = 0.0;
        }

        // Assign input to nodes (input[i] -> node with id i)
        for (i, &val) in input.iter().enumerate() {
            if let Some(node) = self.nodes.get_mut(&i) {
                node.activation = val;
            }
        }

        // Topological propagation: for each node, accumulate weighted inputs
        // from connected predecessors, then apply activation function
        let mut sorted_ids: Vec<usize> = self.nodes.keys().cloned().collect();
        sorted_ids.sort();

        for &node_id in &sorted_ids {
            let mut accumulated = 0.0f32;

            // Sum weighted inputs from all connections pointing to this node
            for conn in &self.connections {
                if conn.to == node_id {
                    if let Some(source) = self.nodes.get(&conn.from) {
                        accumulated += source.activation * conn.weight;
                    }
                }
            }

            // Add bias and apply activation function
            if let Some(node) = self.nodes.get_mut(&node_id) {
                // Only update non-input nodes (those beyond the input length)
                if node_id >= input.len() {
                    node.activation = (accumulated + node.bias).tanh();
                }
            }
        }

        // Return all activations in order
        sorted_ids
            .iter()
            .map(|&id| self.nodes.get(&id).map(|n| n.activation).unwrap_or(0.0))
            .collect()
    }

    /// Return the number of nodes.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Return the number of connections.
    pub fn connection_count(&self) -> usize {
        self.connections.len()
    }
}

impl Default for NeuralTopology {
    fn default() -> Self {
        Self::new()
    }
}
