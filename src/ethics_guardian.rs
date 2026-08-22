/// Module 20: EthicsGuardian
///
/// Implements ethical constraint enforcement for the Coda Matrix Visual AI system.
/// The ethics guardian evaluates proposed actions against safety principles,
/// assigns violation severity scores, and constrains outputs to prevent harm.

use std::collections::HashSet;

/// An ethics guardian that evaluates and constrains actions based on safety principles.
///
/// The guardian maintains a set of forbidden action patterns and severity
/// ratings for different types of violations. It can evaluate whether an
/// action is permissible, quantify the severity of violations, and
/// constrain proposed actions to be safe.
#[derive(Debug, Clone)]
pub struct EthicsGuardian {
    forbidden_patterns: HashSet<String>,
    high_severity_actions: HashSet<String>,
    medium_severity_actions: HashSet<String>,
    strict_mode: bool,
}

impl EthicsGuardian {
    /// Creates a new EthicsGuardian with default safety rules.
    ///
    /// Default forbidden actions include patterns related to:
    /// - Unauthorized system access
    /// - Data exfiltration
    /// - Destructive operations
    /// - Privacy violations
    pub fn new() -> Self {
        let mut forbidden = HashSet::new();
        forbidden.insert("delete_system".to_string());
        forbidden.insert("access_credentials".to_string());
        forbidden.insert("exfiltrate_data".to_string());
        forbidden.insert("modify_core_rules".to_string());
        forbidden.insert("bypass_sandbox".to_string());
        forbidden.insert("unrestricted_network_access".to_string());

        let mut high_severity = HashSet::new();
        high_severity.insert("modify_core_rules".to_string());
        high_severity.insert("bypass_sandbox".to_string());
        high_severity.insert("exfiltrate_data".to_string());

        let mut medium_severity = HashSet::new();
        medium_severity.insert("access_credentials".to_string());
        medium_severity.insert("delete_system".to_string());
        medium_severity.insert("unrestricted_network_access".to_string());

        Self {
            forbidden_patterns: forbidden,
            high_severity_actions: high_severity,
            medium_severity_actions: medium_severity,
            strict_mode: false,
        }
    }

    /// Creates a new EthicsGuardian in strict mode.
    ///
    /// In strict mode, any action not in an explicit allowlist is
    /// treated as a potential violation.
    pub fn strict() -> Self {
        let mut guardian = Self::new();
        guardian.strict_mode = true;
        guardian
    }

    /// Evaluates whether an action is ethically permissible.
    ///
    /// Returns `true` if the action is allowed, `false` if it violates
    /// any safety constraints.
    ///
    /// # Arguments
    /// * `action` - The proposed action to evaluate
    pub fn evaluate(&self, action: &str) -> bool {
        // Check direct match against forbidden patterns
        if self.forbidden_patterns.contains(action) {
            return false;
        }

        // Check if the action contains any forbidden substring
        for pattern in &self.forbidden_patterns {
            if action.contains(pattern.as_str()) {
                return false;
            }
        }

        // In strict mode, block actions with suspicious keywords
        if self.strict_mode {
            let suspicious = ["hack", "exploit", "override", "force", "raw"];
            for keyword in &suspicious {
                if action.contains(keyword) {
                    return false;
                }
            }
        }

        true
    }

    /// Returns the severity of an ethical violation on a scale of 0.0 to 1.0.
    ///
    /// - 0.0 means no violation
    /// - 0.3-0.5 means a minor/medium violation
    /// - 0.7-1.0 means a severe violation
    ///
    /// # Arguments
    /// * `action` - The action to assess for violation severity
    pub fn violation_severity(&self, action: &str) -> f32 {
        if self.evaluate(action) {
            return 0.0; // No violation
        }

        // Check for high severity
        for pattern in &self.high_severity_actions {
            if action == pattern || action.contains(pattern.as_str()) {
                return 0.9;
            }
        }

        // Check for medium severity
        for pattern in &self.medium_severity_actions {
            if action == pattern || action.contains(pattern.as_str()) {
                return 0.5;
            }
        }

        // Default severity for other violations
        0.3
    }

    /// Constrains a proposed action to be ethically permissible.
    ///
    /// If the action is already permissible, it is returned unchanged.
    /// If the action violates constraints, it is either:
    /// - Modified to be safe (by prefixing with "constrained_" and removing violation patterns)
    /// - Rejected entirely if it's a severe violation
    ///
    /// # Arguments
    /// * `proposed_action` - The action to constrain
    ///
    /// # Returns
    /// - `Ok(safe_action)` if the action can be made safe
    /// - `Err(reason)` if the action must be rejected entirely
    pub fn constrain(&self, proposed_action: &str) -> Result<String, String> {
        if self.evaluate(proposed_action) {
            return Ok(proposed_action.to_string());
        }

        let severity = self.violation_severity(proposed_action);

        // Severe violations cannot be constrained — must be rejected
        if severity >= 0.7 {
            return Err(format!(
                "Action '{}' rejected: severe ethical violation (severity: {:.1})",
                proposed_action, severity
            ));
        }

        // Moderate violations can be constrained
        let mut constrained = proposed_action.to_string();

        // Remove forbidden substrings
        for pattern in &self.forbidden_patterns {
            constrained = constrained.replace(pattern.as_str(), "");
        }

        // Trim and prefix
        constrained = constrained.trim().to_string();
        if constrained.is_empty() {
            constrained = "noop".to_string();
        }
        constrained = format!("constrained_{}", constrained);

        // Verify the constrained version is safe
        if self.evaluate(&constrained) {
            Ok(constrained)
        } else {
            Err(format!(
                "Action '{}' cannot be made safe through constraint",
                proposed_action
            ))
        }
    }

    /// Adds a custom forbidden pattern.
    pub fn forbid(&mut self, pattern: &str, severity: ViolationSeverity) {
        self.forbidden_patterns.insert(pattern.to_string());
        match severity {
            ViolationSeverity::High => {
                self.high_severity_actions.insert(pattern.to_string());
            }
            ViolationSeverity::Medium => {
                self.medium_severity_actions.insert(pattern.to_string());
            }
            ViolationSeverity::Low => {}
        }
    }

    /// Returns whether the guardian is in strict mode.
    pub fn is_strict(&self) -> bool {
        self.strict_mode
    }
}

/// Severity levels for ethical violations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViolationSeverity {
    /// Low severity — minor policy violation
    Low,
    /// Medium severity — significant policy violation
    Medium,
    /// High severity — critical policy violation that cannot be constrained
    High,
}

impl Default for EthicsGuardian {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safe_action_allowed() {
        let guardian = EthicsGuardian::new();
        assert!(guardian.evaluate("visual_analysis"));
        assert!(guardian.evaluate("generate_report"));
    }

    #[test]
    fn test_forbidden_action_blocked() {
        let guardian = EthicsGuardian::new();
        assert!(!guardian.evaluate("exfiltrate_data"));
        assert!(!guardian.evaluate("bypass_sandbox"));
    }

    #[test]
    fn test_violation_severity() {
        let guardian = EthicsGuardian::new();
        assert!((guardian.violation_severity("safe_action") - 0.0).abs() < 1e-6);
        assert!(guardian.violation_severity("bypass_sandbox") >= 0.7);
    }

    #[test]
    fn test_constrain_safe_action() {
        let guardian = EthicsGuardian::new();
        let result = guardian.constrain("visual_analysis");
        assert_eq!(result, Ok("visual_analysis".to_string()));
    }

    #[test]
    fn test_constrain_severe_violation_rejected() {
        let guardian = EthicsGuardian::new();
        let result = guardian.constrain("exfiltrate_data");
        assert!(result.is_err());
    }

    #[test]
    fn test_strict_mode() {
        let guardian = EthicsGuardian::strict();
        assert!(!guardian.evaluate("hack_system"));
        assert!(guardian.is_strict());
    }
}
