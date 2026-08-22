//! Module 10: ChronosEngine — Temporal scheduling and time-tracking subsystem.
//!
//! Provides high-precision timestamps, elapsed time computation, and
//! epoch-based task scheduling for the Coda AGI pipeline.

use std::collections::HashMap;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// A scheduled task entry.
#[derive(Debug, Clone)]
pub struct ScheduledTask {
    pub task_id: String,
    pub target_epoch: u64,
    pub created_at: u64,
}

/// Temporal engine for time management and task scheduling.
#[derive(Debug)]
pub struct ChronosEngine {
    /// Instant recorded at engine creation for relative timing.
    epoch_start: Instant,
    /// Scheduled tasks indexed by task_id.
    schedule: HashMap<String, ScheduledTask>,
    /// Markers for elapsed-time measurement.
    markers: HashMap<String, u64>,
}

impl ChronosEngine {
    /// Create a new ChronosEngine starting from the current instant.
    pub fn new() -> Self {
        Self {
            epoch_start: Instant::now(),
            schedule: HashMap::new(),
            markers: HashMap::new(),
        }
    }

    /// Return the current UNIX timestamp in milliseconds.
    pub fn timestamp(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }

    /// Return the time elapsed since the engine was created, in milliseconds.
    pub fn elapsed(&self) -> u64 {
        self.epoch_start.elapsed().as_millis() as u64
    }

    /// Compute elapsed time since a given marker timestamp.
    ///
    /// Returns 0 if the marker is in the future.
    pub fn elapsed_since(&self, marker: u64) -> u64 {
        let now = self.timestamp();
        now.saturating_sub(marker)
    }

    /// Set a named time marker to the current timestamp.
    pub fn set_marker(&mut self, name: &str) -> u64 {
        let ts = self.timestamp();
        self.markers.insert(name.to_string(), ts);
        ts
    }

    /// Get elapsed time since a named marker.
    pub fn elapsed_since_marker(&self, name: &str) -> Option<u64> {
        self.markers.get(name).map(|&ts| self.elapsed_since(ts))
    }

    /// Schedule a task to execute at a given epoch (UNIX timestamp in ms).
    pub fn schedule_at(&mut self, epoch: u64, task_id: &str) {
        let now = self.timestamp();
        self.schedule.insert(
            task_id.to_string(),
            ScheduledTask {
                task_id: task_id.to_string(),
                target_epoch: epoch,
                created_at: now,
            },
        );
    }

    /// Return all task IDs whose scheduled epoch has been reached.
    pub fn due_tasks(&self) -> Vec<String> {
        let now = self.timestamp();
        self.schedule
            .values()
            .filter(|task| task.target_epoch <= now)
            .map(|task| task.task_id.clone())
            .collect()
    }

    /// Remove and return a completed task from the schedule.
    pub fn complete_task(&mut self, task_id: &str) -> Option<ScheduledTask> {
        self.schedule.remove(task_id)
    }

    /// Return the number of pending scheduled tasks.
    pub fn pending_count(&self) -> usize {
        self.schedule.len()
    }

    /// Return the number of named markers.
    pub fn marker_count(&self) -> usize {
        self.markers.len()
    }
}

impl Default for ChronosEngine {
    fn default() -> Self {
        Self::new()
    }
}

// Manual Clone impl because Instant doesn't derive Clone
impl Clone for ChronosEngine {
    fn clone(&self) -> Self {
        Self {
            epoch_start: Instant::now(), // fresh instant for clone
            schedule: self.schedule.clone(),
            markers: self.markers.clone(),
        }
    }
}
