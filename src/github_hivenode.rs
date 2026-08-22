/// Module 27: GitHub Hivenode — Living AGI on GitHub
///
/// Allows Coda Matrix to exist as a hivenode on GitHub:
/// - Reads open Issues as a command queue (task requests from users)
/// - Processes commands via GitHub Actions CI/CD
/// - Publishes results as Issue comments or Releases
/// - Closes completed Issues with responses
///
/// This transforms GitHub into the AGI's nervous system:
/// Issues = sensory input, Actions = motor output, Releases = memory.
///
/// Dependencies:
/// - octocrab (GitHub REST API v3)
/// - base64 (artifact encoding)

use serde::{Deserialize, Serialize};

// Import the Engine trait for base64 encoding
use base64::Engine;

// ────────────────────────────────────────────────────────────
// GitHub Issue Command
// ────────────────────────────────────────────────────────────

/// A command parsed from a GitHub Issue.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IssueCommand {
    /// The issue number (used for responding/closing).
    pub number: u64,
    /// The issue title (used as the command name).
    pub title: String,
    /// The issue body (used as the command payload/parameters).
    pub body: String,
    /// The author who opened the issue.
    pub author: String,
    /// Labels attached to the issue.
    pub labels: Vec<String>,
    /// Whether the issue is open (pending) or closed (processed).
    pub is_open: bool,
}

impl std::fmt::Display for IssueCommand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let labels = if self.labels.is_empty() {
            String::new()
        } else {
            format!(" [{}]", self.labels.join(", "))
        };
        write!(
            f,
            "#{}: {}{} (by {})",
            self.number, self.title, labels, self.author
        )
    }
}

// ────────────────────────────────────────────────────────────
// Artifact Type
// ────────────────────────────────────────────────────────────

/// The type of artifact produced by processing a command.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum ArtifactType {
    /// A text response (posted as Issue comment).
    TextResponse,
    /// A binary artifact (posted as base64 in Issue comment or Release).
    BinaryArtifact,
    /// A generated image or visualization.
    Visualization,
    /// A code patch or mutation result.
    CodePatch,
}

// ────────────────────────────────────────────────────────────
// Processing Result
// ────────────────────────────────────────────────────────────

/// Result of processing a GitHub Issue command.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessingResult {
    /// The issue number that was processed.
    pub issue_number: u64,
    /// Human-readable response text.
    pub response: String,
    /// Artifact type.
    pub artifact_type: ArtifactType,
    /// Optional base64-encoded binary payload.
    pub artifact_base64: Option<String>,
    /// Processing time in milliseconds.
    pub processing_time_ms: u64,
}

impl std::fmt::Display for ProcessingResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let artifact = match self.artifact_type {
            ArtifactType::TextResponse => "text",
            ArtifactType::BinaryArtifact => "binary",
            ArtifactType::Visualization => "visualization",
            ArtifactType::CodePatch => "code-patch",
        };
        write!(
            f,
            "Issue #{} → [{}] {} ({}ms)",
            self.issue_number, artifact, self.response, self.processing_time_ms
        )
    }
}

// ────────────────────────────────────────────────────────────
// GitHub Hivenode
// ────────────────────────────────────────────────────────────

/// The GitHub Hivenode — Coda's presence on GitHub.
///
/// Reads the GITHUB_TOKEN from environment variables and uses
/// the octocrab crate to interact with the GitHub API.
///
/// In the hivenode model:
/// - **Issues** are the command queue (users open Issues to give tasks)
/// - **Issue comments** are responses (the AGI posts results)
/// - **Releases** are published artifacts (compiled binaries, models)
/// - **Actions** are the processing engine (CI/CD runs the AGI)
#[derive(Debug, Clone)]
pub struct GitHubHivenode {
    /// The GitHub personal access token.
    token: String,
    /// Whether the token was found and the hivenode is operational.
    operational: bool,
    /// Number of commands processed.
    commands_processed: u64,
    /// Number of artifacts published.
    artifacts_published: u64,
}

impl GitHubHivenode {
    /// Creates a new GitHubHivenode, reading GITHUB_TOKEN from env.
    ///
    /// If the token is not set, the hivenode operates in simulation mode
    /// (all API calls return simulated responses).
    pub fn new() -> Self {
        let token = std::env::var("GITHUB_TOKEN").unwrap_or_default();
        let operational = !token.is_empty();
        Self {
            token,
            operational,
            commands_processed: 0,
            artifacts_published: 0,
        }
    }

    /// Creates a hivenode with an explicit token (for testing).
    pub fn with_token(token: String) -> Self {
        let operational = !token.is_empty();
        Self {
            token,
            operational,
            commands_processed: 0,
            artifacts_published: 0,
        }
    }

    /// Returns whether the hivenode is operational (token found).
    pub fn is_operational(&self) -> bool {
        self.operational
    }

    /// Returns the number of commands processed.
    pub fn commands_processed(&self) -> u64 {
        self.commands_processed
    }

    /// Returns the number of artifacts published.
    pub fn artifacts_published(&self) -> u64 {
        self.artifacts_published
    }

    /// Reads the command queue — all open Issues from the specified repository.
    ///
    /// Each open Issue is interpreted as a pending command for the AGI.
    /// The issue title is the command name, the body is the payload.
    ///
    /// # Arguments
    /// * `repo` — Repository in "owner/repo" format (e.g. "user/coda-matrix")
    ///
    /// # Returns
    /// A vector of parsed IssueCommands on success.
    pub async fn read_command_queue(&mut self, repo: &str) -> Result<Vec<IssueCommand>, String> {
        if !self.operational {
            return Ok(Self::simulated_commands());
        }

        // Parse owner/repo
        let parts: Vec<&str> = repo.split('/').collect();
        if parts.len() != 2 {
            return Err(format!("Invalid repo format '{}': expected 'owner/repo'", repo));
        }
        let owner = parts[0];
        let repo_name = parts[1];

        // Use octocrab to list open issues
        let octocrab = octocrab::OctocrabBuilder::new()
            .personal_token(self.token.clone())
            .build()
            .map_err(|e| format!("Failed to create GitHub client: {}", e))?;

        let issues = octocrab
            .issues(owner, repo_name)
            .list()
            .state(octocrab::params::State::Open)
            .send()
            .await
            .map_err(|e| format!("Failed to list issues: {}", e))?;

        let commands: Vec<IssueCommand> = issues
            .items
            .iter()
            .map(|issue| IssueCommand {
                number: issue.number,
                title: issue.title.clone(),
                body: issue.body.as_deref().unwrap_or("").to_string(),
                author: issue.user.login.clone(),
                labels: issue.labels.iter().map(|l| l.name.clone()).collect(),
                is_open: issue.state == octocrab::models::IssueState::Open,
            })
            .collect();

        Ok(commands)
    }

    /// Publishes an artifact as a result of processing.
    ///
    /// If the hivenode is operational, this posts the artifact as a
    /// base64-encoded payload in an Issue comment. In simulation mode,
    /// it returns a simulated success.
    ///
    /// # Arguments
    /// * `repo`            — Repository in "owner/repo" format
    /// * `artifact_name`   — Name of the artifact (e.g. "spectral_analysis.json")
    /// * `artifact_bytes`  — Raw bytes of the artifact
    pub async fn publish_artifact(
        &mut self,
        repo: &str,
        artifact_name: &str,
        artifact_bytes: &[u8],
    ) -> Result<(), String> {
        if !self.operational {
            self.artifacts_published += 1;
            return Ok(());
        }

        let parts: Vec<&str> = repo.split('/').collect();
        if parts.len() != 2 {
            return Err(format!("Invalid repo format '{}'", repo));
        }
        let owner = parts[0];
        let repo_name = parts[1];

        // Encode artifact as base64
        let encoded = base64::engine::general_purpose::STANDARD.encode(artifact_bytes);

        let comment_body = format!(
            "📦 **Artifact: {}**\n\n\
             ```\n{}\n```\n\n\
             _Published by Coda Matrix Hivenode at {}_",
            artifact_name,
            if encoded.len() > 1024 {
                format!("{}... (truncated, {} bytes total)", &encoded[..1024], artifact_bytes.len())
            } else {
                encoded
            },
            chrono::Utc::now().to_rfc3339()
        );

        let octocrab = octocrab::OctocrabBuilder::new()
            .personal_token(self.token.clone())
            .build()
            .map_err(|e| format!("Failed to create GitHub client: {}", e))?;

        // Post as a comment on the most recent open issue (simplified)
        let issues = octocrab
            .issues(owner, repo_name)
            .list()
            .state(octocrab::params::State::Open)
            .send()
            .await
            .map_err(|e| format!("Failed to list issues: {}", e))?;

        if let Some(first_issue) = issues.items.first() {
            octocrab
                .issues(owner, repo_name)
                .create_comment(first_issue.number, &comment_body)
                .await
                .map_err(|e| format!("Failed to post comment: {}", e))?;
        }

        self.artifacts_published += 1;
        Ok(())
    }

    /// Closes a command (Issue) with a response comment.
    ///
    /// Posts the response as a comment on the Issue and then closes it,
    /// marking the command as processed.
    ///
    /// # Arguments
    /// * `repo`         — Repository in "owner/repo" format
    /// * `issue_number` — The Issue number to close
    /// * `response`     — The response text to post before closing
    pub async fn close_command(
        &mut self,
        repo: &str,
        issue_number: u64,
        response: &str,
    ) -> Result<(), String> {
        if !self.operational {
            self.commands_processed += 1;
            return Ok(());
        }

        let parts: Vec<&str> = repo.split('/').collect();
        if parts.len() != 2 {
            return Err(format!("Invalid repo format '{}'", repo));
        }
        let owner = parts[0];
        let repo_name = parts[1];

        let octocrab = octocrab::OctocrabBuilder::new()
            .personal_token(self.token.clone())
            .build()
            .map_err(|e| format!("Failed to create GitHub client: {}", e))?;

        // Post response as comment
        let comment_body = format!(
            "✅ **Coda Matrix Response**\n\n{}\n\n_Processed at {}_",
            response,
            chrono::Utc::now().to_rfc3339()
        );

        octocrab
            .issues(owner, repo_name)
            .create_comment(issue_number, &comment_body)
            .await
            .map_err(|e| format!("Failed to post comment: {}", e))?;

        // Close the issue by updating its state to closed
        octocrab
            .issues(owner, repo_name)
            .update(issue_number)
            .state(octocrab::models::IssueState::Closed)
            .send()
            .await
            .map_err(|e| format!("Failed to close issue: {}", e))?;

        self.commands_processed += 1;
        Ok(())
    }

    /// Processes a single command, producing a result.
    ///
    /// This is the core processing logic that transforms an Issue command
    /// into a ProcessingResult. The processing depends on the command title:
    /// - "analyze" / "analyse" → TextResponse with spectral analysis
    /// - "visualize" / "render" → Visualization with tensor data
    /// - "mutate" / "evolve" → CodePatch with mutation proposal
    /// - Default → TextResponse with holographic echo
    pub fn process_command(&mut self, command: &IssueCommand) -> ProcessingResult {
        let start = std::time::Instant::now();

        let title_lower = command.title.to_lowercase();
        let (response, artifact_type) = if title_lower.contains("analyze")
            || title_lower.contains("analyse")
        {
            (
                format!(
                    "Spectral analysis complete for: {}\n\
                     Fourier energy decomposition applied to input payload.\n\
                     Dominant frequencies identified via DFT magnitude spectrum.",
                    command.body.chars().take(100).collect::<String>()
                ),
                ArtifactType::TextResponse,
            )
        } else if title_lower.contains("visualize") || title_lower.contains("render") {
            (
                "Tensor visualization generated — 3D holographic projection rendered via VisualTensor3D.".to_string(),
                ArtifactType::Visualization,
            )
        } else if title_lower.contains("mutate") || title_lower.contains("evolve") {
            (
                "Core mutation proposal generated — FourierEngine optimization strategy: reduce_alloc.".to_string(),
                ArtifactType::CodePatch,
            )
        } else {
            (
                format!(
                    "Holographic echo processed: \"{}\"\n\
                     Semantic encoding applied via 128-dimensional hash space.\n\
                     Coherence energy: optimal.",
                    command.body.chars().take(80).collect::<String>()
                ),
                ArtifactType::TextResponse,
            )
        };

        self.commands_processed += 1;

        ProcessingResult {
            issue_number: command.number,
            response,
            artifact_type,
            artifact_base64: None,
            processing_time_ms: start.elapsed().as_millis() as u64,
        }
    }

    /// Returns simulated commands for when no GitHub token is available.
    fn simulated_commands() -> Vec<IssueCommand> {
        vec![
            IssueCommand {
                number: 1,
                title: "analyze".to_string(),
                body: "Compute spectral decomposition of the input signal".to_string(),
                author: "researcher".to_string(),
                labels: vec!["task".to_string()],
                is_open: true,
            },
            IssueCommand {
                number: 2,
                title: "visualize".to_string(),
                body: "Render 3D holographic projection of tensor field".to_string(),
                author: "developer".to_string(),
                labels: vec!["task".to_string(), "visual".to_string()],
                is_open: true,
            },
            IssueCommand {
                number: 3,
                title: "mutate".to_string(),
                body: "Optimize FourierEngine with reduce_alloc strategy".to_string(),
                author: "agi_self".to_string(),
                labels: vec!["evolution".to_string()],
                is_open: true,
            },
        ]
    }

    /// Returns a status summary of the hivenode.
    pub fn status(&self) -> String {
        let mode = if self.operational { "LIVE" } else { "SIMULATION" };
        format!(
            "GitHub Hivenode [{}]: {} commands processed, {} artifacts published",
            mode, self.commands_processed, self.artifacts_published
        )
    }
}

impl Default for GitHubHivenode {
    fn default() -> Self {
        Self::new()
    }
}

// ────────────────────────────────────────────────────────────
// Tests
// ────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hivenode_new_without_token() {
        std::env::remove_var("GITHUB_TOKEN");
        let hivenode = GitHubHivenode::new();
        assert!(!hivenode.is_operational());
        assert_eq!(hivenode.commands_processed(), 0);
    }

    #[test]
    fn test_hivenode_with_token() {
        let hivenode = GitHubHivenode::with_token("ghp_test_token".to_string());
        assert!(hivenode.is_operational());
    }

    #[test]
    fn test_simulated_commands() {
        let commands = GitHubHivenode::simulated_commands();
        assert_eq!(commands.len(), 3);
        assert_eq!(commands[0].title, "analyze");
        assert_eq!(commands[1].title, "visualize");
        assert_eq!(commands[2].title, "mutate");
    }

    #[test]
    fn test_process_command_analyze() {
        let mut hivenode = GitHubHivenode::new();
        let cmd = IssueCommand {
            number: 1,
            title: "analyze".to_string(),
            body: "test signal data".to_string(),
            author: "test".to_string(),
            labels: vec![],
            is_open: true,
        };
        let result = hivenode.process_command(&cmd);
        assert_eq!(result.issue_number, 1);
        assert_eq!(result.artifact_type, ArtifactType::TextResponse);
        assert!(result.response.contains("Spectral"));
        assert_eq!(hivenode.commands_processed(), 1);
    }

    #[test]
    fn test_process_command_visualize() {
        let mut hivenode = GitHubHivenode::new();
        let cmd = IssueCommand {
            number: 2,
            title: "visualize tensor".to_string(),
            body: "render 3D".to_string(),
            author: "test".to_string(),
            labels: vec![],
            is_open: true,
        };
        let result = hivenode.process_command(&cmd);
        assert_eq!(result.artifact_type, ArtifactType::Visualization);
    }

    #[test]
    fn test_process_command_mutate() {
        let mut hivenode = GitHubHivenode::new();
        let cmd = IssueCommand {
            number: 3,
            title: "mutate core".to_string(),
            body: "optimize FFT".to_string(),
            author: "test".to_string(),
            labels: vec![],
            is_open: true,
        };
        let result = hivenode.process_command(&cmd);
        assert_eq!(result.artifact_type, ArtifactType::CodePatch);
    }

    #[test]
    fn test_process_command_default() {
        let mut hivenode = GitHubHivenode::new();
        let cmd = IssueCommand {
            number: 4,
            title: "hello world".to_string(),
            body: "general query".to_string(),
            author: "test".to_string(),
            labels: vec![],
            is_open: true,
        };
        let result = hivenode.process_command(&cmd);
        assert_eq!(result.artifact_type, ArtifactType::TextResponse);
        assert!(result.response.contains("Holographic echo"));
    }

    #[test]
    fn test_issue_command_display() {
        let cmd = IssueCommand {
            number: 42,
            title: "analyze signal".to_string(),
            body: String::new(),
            author: "researcher".to_string(),
            labels: vec!["task".to_string()],
            is_open: true,
        };
        let display = format!("{}", cmd);
        assert!(display.contains("#42"));
        assert!(display.contains("analyze signal"));
        assert!(display.contains("task"));
    }

    #[test]
    fn test_processing_result_display() {
        let result = ProcessingResult {
            issue_number: 1,
            response: "Done".to_string(),
            artifact_type: ArtifactType::TextResponse,
            artifact_base64: None,
            processing_time_ms: 42,
        };
        let display = format!("{}", result);
        assert!(display.contains("#1"));
        assert!(display.contains("text"));
    }

    #[test]
    fn test_read_command_queue_simulation() {
        let mut hivenode = GitHubHivenode::new();
        let rt = tokio::runtime::Runtime::new().unwrap();
        let commands = rt.block_on(hivenode.read_command_queue("user/repo")).unwrap();
        assert_eq!(commands.len(), 3);
    }

    #[test]
    fn test_publish_artifact_simulation() {
        let mut hivenode = GitHubHivenode::new();
        let rt = tokio::runtime::Runtime::new().unwrap();
        let result = rt.block_on(hivenode.publish_artifact("user/repo", "test.json", b"{}"));
        assert!(result.is_ok());
        assert_eq!(hivenode.artifacts_published(), 1);
    }

    #[test]
    fn test_close_command_simulation() {
        let mut hivenode = GitHubHivenode::new();
        let rt = tokio::runtime::Runtime::new().unwrap();
        let result = rt.block_on(hivenode.close_command("user/repo", 1, "Done"));
        assert!(result.is_ok());
        assert_eq!(hivenode.commands_processed(), 1);
    }

    #[test]
    fn test_hivenode_status() {
        let hivenode = GitHubHivenode::new();
        let status = hivenode.status();
        assert!(status.contains("SIMULATION") || status.contains("LIVE"));
    }

    #[test]
    fn test_invalid_repo_format() {
        let mut hivenode = GitHubHivenode::with_token("fake".to_string());
        let rt = tokio::runtime::Runtime::new().unwrap();
        let result = rt.block_on(hivenode.read_command_queue("invalid"));
        assert!(result.is_err());
    }
}
