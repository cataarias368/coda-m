/// Module 17: CausalGraph
///
/// Implements a causal reasoning graph for the Coda Matrix Visual AI system.
/// Represents cause-effect relationships between events and supports inference
/// of causes from observed effects, enabling the system to reason about
/// why things happen and predict likely causes from observations.

use std::collections::HashMap;

/// A node in the causal graph representing an event with its causal relationships.
#[derive(Debug, Clone)]
pub struct CausalNode {
    /// Unique identifier for this event.
    pub id: String,
    /// Events that directly cause this event.
    pub causes: Vec<String>,
    /// Events that this event directly causes.
    pub effects: Vec<String>,
}

impl CausalNode {
    /// Creates a new CausalNode with no causal relationships.
    pub fn new(id: &str) -> Self {
        Self {
            id: id.to_string(),
            causes: Vec::new(),
            effects: Vec::new(),
        }
    }

    /// Creates a new CausalNode with specified causes and effects.
    pub fn with_relations(id: &str, causes: Vec<String>, effects: Vec<String>) -> Self {
        Self {
            id: id.to_string(),
            causes,
            effects,
        }
    }

    /// Adds a cause to this node.
    pub fn add_cause(&mut self, cause: &str) {
        if !self.causes.contains(&cause.to_string()) {
            self.causes.push(cause.to_string());
        }
    }

    /// Adds an effect to this node.
    pub fn add_effect(&mut self, effect: &str) {
        if !self.effects.contains(&effect.to_string()) {
            self.effects.push(effect.to_string());
        }
    }
}

/// A directed acyclic graph representing causal relationships between events.
///
/// Supports adding causal nodes, inferring possible causes from observed
/// effects, and predicting the most likely cause of an observation.
#[derive(Debug, Clone)]
pub struct CausalGraph {
    nodes: HashMap<String, CausalNode>,
    inference_depth: usize,
}

impl CausalGraph {
    /// Creates a new empty CausalGraph.
    pub fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            inference_depth: 3,
        }
    }

    /// Creates a new CausalGraph with a custom inference depth.
    ///
    /// The inference depth controls how many hops the graph will traverse
    /// when inferring causes from effects.
    pub fn with_inference_depth(depth: usize) -> Self {
        Self {
            nodes: HashMap::new(),
            inference_depth: depth,
        }
    }

    /// Adds a causal node to the graph.
    ///
    /// If a node with the same ID already exists, its cause and effect
    /// relationships are merged with the existing node.
    pub fn add_node(&mut self, node: CausalNode) {
        let id = node.id.clone();
        self.nodes
            .entry(id)
            .and_modify(|existing| {
                for cause in &node.causes {
                    if !existing.causes.contains(cause) {
                        existing.causes.push(cause.clone());
                    }
                }
                for effect in &node.effects {
                    if !existing.effects.contains(effect) {
                        existing.effects.push(effect.clone());
                    }
                }
            })
            .or_insert(node);
    }

    /// Infers possible causes for a given observed effect.
    ///
    /// Traverses the causal graph to find all events that could have
    /// caused the specified effect, up to `inference_depth` hops.
    ///
    /// # Arguments
    /// * `effect` - The observed effect to find causes for
    ///
    /// # Returns
    /// A vector of possible cause identifiers, ordered by directness
    /// (direct causes appear before indirect ones).
    pub fn infer_cause(&self, effect: &str) -> Vec<String> {
        let mut causes = Vec::new();
        let mut visited = std::collections::HashSet::new();

        // Direct causes: find nodes whose effects include this effect
        if let Some(node) = self.nodes.get(effect) {
            for cause in &node.causes {
                if !visited.contains(cause) {
                    causes.push(cause.clone());
                    visited.insert(cause.clone());
                }
            }
        }

        // Also check all nodes to find ones that list this effect in their effects
        for (_, node) in &self.nodes {
            if node.effects.contains(&effect.to_string()) {
                if !visited.contains(&node.id) {
                    causes.push(node.id.clone());
                    visited.insert(node.id.clone());
                }
            }
        }

        // Indirect causes (recursive, depth-limited)
        let mut frontier: Vec<String> = causes.clone();
        for _depth in 1..self.inference_depth {
            let mut next_frontier = Vec::new();
            for cause_id in &frontier {
                if let Some(cause_node) = self.nodes.get(cause_id) {
                    for indirect_cause in &cause_node.causes {
                        if !visited.contains(indirect_cause) {
                            causes.push(indirect_cause.clone());
                            visited.insert(indirect_cause.clone());
                            next_frontier.push(indirect_cause.clone());
                        }
                    }
                }
            }
            frontier = next_frontier;
        }

        causes
    }

    /// Predicts the most likely cause of an observation.
    ///
    /// Uses heuristic scoring based on the number of effects a potential
    /// cause has (more specific causes are preferred) and the graph structure.
    ///
    /// # Arguments
    /// * `observation` - The observed event to predict a cause for
    ///
    /// # Returns
    /// The ID of the most likely cause, or a default "unknown" string
    /// if no causes can be inferred.
    pub fn predict_cause(&self, observation: &str) -> String {
        let possible_causes = self.infer_cause(observation);

        if possible_causes.is_empty() {
            return "unknown".to_string();
        }

        // Score each cause: prefer more specific (fewer effects) causes
        let mut best_cause = possible_causes[0].clone();
        let mut best_score = f32::NEG_INFINITY;

        for cause_id in &possible_causes {
            let specificity = match self.nodes.get(cause_id) {
                Some(node) => 1.0 / (1.0 + node.effects.len() as f32),
                None => 0.5,
            };

            // Direct causes get a bonus
            let direct_bonus = if let Some(obs_node) = self.nodes.get(observation) {
                if obs_node.causes.contains(cause_id) {
                    2.0
                } else {
                    1.0
                }
            } else {
                1.0
            };

            let score = specificity * direct_bonus;
            if score > best_score {
                best_score = score;
                best_cause = cause_id.clone();
            }
        }

        best_cause
    }

    /// Returns the number of nodes in the causal graph.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns whether the causal graph is empty.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Returns a reference to a node by ID, if it exists.
    pub fn get_node(&self, id: &str) -> Option<&CausalNode> {
        self.nodes.get(id)
    }
}

impl Default for CausalGraph {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_add_and_infer() {
        let mut graph = CausalGraph::new();
        graph.add_node(CausalNode::with_relations(
            "fire",
            vec!["spark".to_string()],
            vec!["smoke".to_string(), "heat".to_string()],
        ));
        graph.add_node(CausalNode::with_relations(
            "smoke",
            vec!["fire".to_string()],
            vec![],
        ));

        let causes = graph.infer_cause("smoke");
        assert!(causes.contains(&"fire".to_string()));
    }

    #[test]
    fn test_predict_cause() {
        let mut graph = CausalGraph::new();
        graph.add_node(CausalNode::with_relations(
            "rain",
            vec!["clouds".to_string()],
            vec!["wet_ground".to_string()],
        ));
        graph.add_node(CausalNode::with_relations(
            "wet_ground",
            vec!["rain".to_string()],
            vec![],
        ));

        let predicted = graph.predict_cause("wet_ground");
        assert_eq!(predicted, "rain");
    }

    #[test]
    fn test_predict_unknown() {
        let graph = CausalGraph::new();
        let predicted = graph.predict_cause("nonexistent");
        assert_eq!(predicted, "unknown");
    }
}
