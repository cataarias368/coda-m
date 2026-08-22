/// Module 19: SelfModel
///
/// Implements self-modeling and introspection for the Coda Matrix Visual AI system.
/// The self-model enables the system to reason about its own capabilities,
/// track its performance history, and adaptively improve through reflection.

use std::collections::VecDeque;

/// A self-model that tracks the system's identity, capabilities, and performance.
///
/// The self-model maintains:
/// - An identity string describing the system's nature
/// - A performance history for self-assessment
/// - Reflection records linking actions to outcomes
#[derive(Debug, Clone)]
pub struct SelfModel {
    identity: String,
    performance_history: VecDeque<f32>,
    reflection_log: Vec<ReflectionEntry>,
    assessment_window: usize,
}

/// A record of a reflection on a past action and its outcome.
#[derive(Debug, Clone)]
struct ReflectionEntry {
    action: String,
    outcome: f32,
    insight: String,
}

impl SelfModel {
    /// Creates a new SelfModel with the default identity.
    pub fn new() -> Self {
        Self {
            identity: "Coda Matrix Visual AI v1.0 — Autonomous Visual Reasoning System".to_string(),
            performance_history: VecDeque::new(),
            reflection_log: Vec::new(),
            assessment_window: 100,
        }
    }

    /// Creates a new SelfModel with a custom identity.
    pub fn with_identity(identity: &str) -> Self {
        Self {
            identity: identity.to_string(),
            performance_history: VecDeque::new(),
            reflection_log: Vec::new(),
            assessment_window: 100,
        }
    }

    /// Performs a self-assessment and returns a score in the range [0.0, 1.0].
    ///
    /// The assessment is based on the recent performance history:
    /// - If no history exists, returns a neutral 0.5 (uncertain)
    /// - Otherwise, computes the mean of recent outcomes, clamped to [0.0, 1.0]
    ///
    /// Higher scores indicate better recent performance.
    pub fn assess(&self) -> f32 {
        if self.performance_history.is_empty() {
            return 0.5; // Neutral assessment with no data
        }

        let recent: Vec<&f32> = self.performance_history.iter().rev().take(self.assessment_window).collect();
        let mean: f32 = recent.iter().map(|&&v| v).sum::<f32>() / recent.len() as f32;

        // Clamp to [0.0, 1.0]
        mean.clamp(0.0, 1.0)
    }

    /// Reflects on an action and its outcome, generating an insight string.
    ///
    /// The reflection process:
    /// 1. Records the outcome in the performance history
    /// 2. Analyzes whether the outcome was positive or negative
    /// 3. Generates a textual insight about what the outcome suggests
    /// 4. Stores the reflection for future reference
    ///
    /// # Arguments
    /// * `action` - A description of the action taken
    /// * `outcome` - The outcome of the action (0.0 = failure, 1.0 = success)
    ///
    /// # Returns
    /// A string containing the generated insight.
    pub fn reflect(&mut self, action: &str, outcome: f32) -> String {
        // Record performance
        self.performance_history.push_back(outcome.clamp(0.0, 1.0));

        // Trim history if it grows too large
        while self.performance_history.len() > self.assessment_window * 2 {
            self.performance_history.pop_front();
        }

        // Generate insight
        let insight = if outcome >= 0.8 {
            format!("Action '{}' was highly successful ({:.2}). This approach is effective and should be reused.", action, outcome)
        } else if outcome >= 0.5 {
            format!("Action '{}' was moderately successful ({:.2}). Consider refining the approach for better results.", action, outcome)
        } else if outcome >= 0.2 {
            format!("Action '{}' was largely unsuccessful ({:.2}). Significant changes to the approach are needed.", action, outcome)
        } else {
            format!("Action '{}' failed ({:.2}). This approach should be avoided or fundamentally redesigned.", action, outcome)
        };

        // Store reflection
        self.reflection_log.push(ReflectionEntry {
            action: action.to_string(),
            outcome,
            insight: insight.clone(),
        });

        insight
    }

    /// Returns the system's identity string.
    pub fn get_identity(&self) -> String {
        self.identity.clone()
    }

    /// Returns the number of reflections recorded.
    pub fn reflection_count(&self) -> usize {
        self.reflection_log.len()
    }

    /// Returns the performance trend (improving, stable, or declining).
    ///
    /// Compares the mean of the most recent quarter of the performance history
    /// against the mean of the preceding quarter.
    pub fn performance_trend(&self) -> &'static str {
        if self.performance_history.len() < 4 {
            return "insufficient_data";
        }

        let history: Vec<&f32> = self.performance_history.iter().collect();
        let mid = history.len() / 2;

        let first_half_mean: f32 = history[..mid].iter().map(|&&v| v).sum::<f32>() / mid as f32;
        let second_half_mean: f32 = history[mid..].iter().map(|&&v| v).sum::<f32>() / (history.len() - mid) as f32;

        let diff = second_half_mean - first_half_mean;
        if diff > 0.05 {
            "improving"
        } else if diff < -0.05 {
            "declining"
        } else {
            "stable"
        }
    }
}

impl Default for SelfModel {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_self_model() {
        let model = SelfModel::new();
        assert!(!model.get_identity().is_empty());
        assert!((model.assess() - 0.5).abs() < 1e-6); // Neutral with no data
    }

    #[test]
    fn test_reflect_records_outcome() {
        let mut model = SelfModel::new();
        let insight = model.reflect("visual_scan", 0.9);
        assert!(insight.contains("successful"));
        assert_eq!(model.reflection_count(), 1);
    }

    #[test]
    fn test_assess_updates_with_history() {
        let mut model = SelfModel::new();
        model.reflect("action1", 0.8);
        model.reflect("action2", 0.9);
        let assessment = model.assess();
        assert!(assessment > 0.7);
    }

    #[test]
    fn test_performance_trend() {
        let mut model = SelfModel::new();
        // Declining performance
        for i in 0..6 {
            model.reflect("action", 0.9 - i as f32 * 0.1);
        }
        assert_eq!(model.performance_trend(), "declining");
    }
}
