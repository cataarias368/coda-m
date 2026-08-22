//! Module 49: MovieScript — JSON-Deserializable Movie Script
//!
//! Defines the `MovieScript` and `Scene` structs that represent
//! a full movie production script, deserializable from JSON.
//! This is the input format for `--direct-movie <file>`.
//!
//! # JSON Format
//!
//! ```json
//! {
//!   "title": "Mi Película Holográfica",
//!   "output_dir": "output_movie",
//!   "scenes": [
//!     {
//!       "name": "introduccion",
//!       "prompt": "Un amanecer sobre la ciudad holográfica",
//!       "duration_frames": 60,
//!       "dialogue": "Bienvenidos al mundo de Coda Matrix"
//!     },
//!     {
//!       "name": "desarrollo",
//!       "prompt": "La ciudad se transforma en espectro",
//!       "duration_frames": 90,
//!       "dialogue": ""
//!     }
//!   ]
//! }
//! ```
//!
//! # Key Design Decisions
//!
//! - `duration_frames` is **required** per scene — no default of 45.
//!   The `CinematicDirector` must respect each scene's own value.
//! - `dialogue` is optional audio text for lip sync (Module 47).
//! - `output_dir` specifies where frames are saved.

use serde::{Deserialize, Serialize};

// ═══════════════════════════════════════════════════════════════
//  Scene — Individual Scene Definition
// ═══════════════════════════════════════════════════════════════

/// A single scene in a movie script.
///
/// Each scene has its own `duration_frames` that the
/// `CinematicDirector` MUST respect (no default override).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Scene {
    /// Scene name (used for directory naming).
    pub name: String,
    /// Text prompt that drives cinematic generation.
    pub prompt: String,
    /// Number of frames to generate for this scene.
    /// This is MANDATORY — no default value.
    pub duration_frames: usize,
    /// Dialogue text for audio generation and lip sync (Module 47).
    /// Empty string means no audio for this scene.
    #[serde(default)]
    pub dialogue: String,
}

// ═══════════════════════════════════════════════════════════════
//  MovieScript — Full Movie Production Script
// ═══════════════════════════════════════════════════════════════

/// A complete movie production script, deserializable from JSON.
///
/// Contains metadata (title, output directory) and an ordered
/// list of scenes. The `CinematicDirector` processes scenes
/// sequentially, respecting each scene's `duration_frames`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MovieScript {
    /// Movie title.
    pub title: String,
    /// Output directory for generated frames.
    /// Defaults to "output_movie" if empty.
    #[serde(default = "default_output_dir")]
    pub output_dir: String,
    /// Ordered list of scenes to render.
    pub scenes: Vec<Scene>,
}

fn default_output_dir() -> String {
    "output_movie".to_string()
}

impl MovieScript {
    /// Create a new empty movie script with the given title.
    pub fn new(title: &str) -> Self {
        Self {
            title: title.to_string(),
            output_dir: default_output_dir(),
            scenes: Vec::new(),
        }
    }

    /// Add a scene to the script.
    pub fn add_scene(&mut self, name: &str, prompt: &str, duration_frames: usize, dialogue: &str) {
        self.scenes.push(Scene {
            name: name.to_string(),
            prompt: prompt.to_string(),
            duration_frames,
            dialogue: dialogue.to_string(),
        });
    }

    /// Calculate the total number of frames across all scenes.
    pub fn total_frames(&self) -> usize {
        self.scenes.iter().map(|s| s.duration_frames).sum()
    }

    /// Deserialize a MovieScript from a JSON string.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    /// Serialize the MovieScript to a JSON string.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Load a MovieScript from a file path.
    pub fn from_file(path: &str) -> Result<Self, String> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| format!("No se pudo leer archivo '{}': {}", path, e))?;
        Self::from_json(&content)
            .map_err(|e| format!("Error deserializando JSON '{}': {}", path, e))
    }

    /// Validate the script: ensure at least one scene, all durations > 0.
    pub fn validate(&self) -> Result<(), String> {
        if self.scenes.is_empty() {
            return Err("El script no tiene escenas. Se requiere al menos una.".to_string());
        }
        for (i, scene) in self.scenes.iter().enumerate() {
            if scene.duration_frames == 0 {
                return Err(format!(
                    "La escena '{}' (índice {}) tiene duration_frames = 0. Debe ser > 0.",
                    scene.name, i
                ));
            }
            if scene.prompt.is_empty() {
                return Err(format!(
                    "La escena '{}' (índice {}) no tiene prompt.",
                    scene.name, i
                ));
            }
        }
        Ok(())
    }
}

// ═══════════════════════════════════════════════════════════════
//  Tests
// ═══════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scene_serialization_roundtrip() {
        let scene = Scene {
            name: "intro".to_string(),
            prompt: "A sunrise over the city".to_string(),
            duration_frames: 60,
            dialogue: "Welcome".to_string(),
        };
        let json = serde_json::to_string(&scene).unwrap();
        let deserialized: Scene = serde_json::from_str(&json).unwrap();
        assert_eq!(scene, deserialized);
    }

    #[test]
    fn test_movie_script_new() {
        let script = MovieScript::new("Test Movie");
        assert_eq!(script.title, "Test Movie");
        assert_eq!(script.output_dir, "output_movie");
        assert!(script.scenes.is_empty());
    }

    #[test]
    fn test_movie_script_add_scene() {
        let mut script = MovieScript::new("Test");
        script.add_scene("intro", "A sunrise", 60, "Hello");
        script.add_scene("outro", "Sunset", 30, "");
        assert_eq!(script.scenes.len(), 2);
        assert_eq!(script.total_frames(), 90);
    }

    #[test]
    fn test_movie_script_total_frames() {
        let mut script = MovieScript::new("Test");
        script.add_scene("s1", "prompt1", 45, "");
        script.add_scene("s2", "prompt2", 30, "");
        script.add_scene("s3", "prompt3", 60, "");
        assert_eq!(script.total_frames(), 135);
    }

    #[test]
    fn test_movie_script_json_roundtrip() {
        let mut script = MovieScript::new("Holographic Journey");
        script.add_scene("scene1", "Cosmic dawn", 45, "Welcome to Coda");
        script.add_scene("scene2", "Spectral evolution", 90, "");

        let json = script.to_json().unwrap();
        let restored = MovieScript::from_json(&json).unwrap();

        assert_eq!(script, restored);
    }

    #[test]
    fn test_movie_script_from_json_string() {
        let json = r#"{
            "title": "Test",
            "output_dir": "my_output",
            "scenes": [
                {
                    "name": "intro",
                    "prompt": "Hello world",
                    "duration_frames": 30,
                    "dialogue": "Hi"
                }
            ]
        }"#;
        let script = MovieScript::from_json(json).unwrap();
        assert_eq!(script.title, "Test");
        assert_eq!(script.output_dir, "my_output");
        assert_eq!(script.scenes.len(), 1);
        assert_eq!(script.scenes[0].duration_frames, 30);
    }

    #[test]
    fn test_movie_script_validate_empty_scenes() {
        let script = MovieScript::new("Empty");
        assert!(script.validate().is_err());
    }

    #[test]
    fn test_movie_script_validate_zero_duration() {
        let mut script = MovieScript::new("Bad");
        script.add_scene("s1", "prompt", 0, "");
        assert!(script.validate().is_err());
    }

    #[test]
    fn test_movie_script_validate_empty_prompt() {
        let mut script = MovieScript::new("Bad");
        script.add_scene("s1", "", 30, "");
        assert!(script.validate().is_err());
    }

    #[test]
    fn test_movie_script_validate_ok() {
        let mut script = MovieScript::new("Good");
        script.add_scene("s1", "A dawn", 30, "");
        script.add_scene("s2", "An evolution", 60, "Narration");
        assert!(script.validate().is_ok());
    }

    #[test]
    fn test_movie_script_default_output_dir() {
        let json = r#"{
            "title": "No Output Dir",
            "scenes": [
                {"name": "s1", "prompt": "test", "duration_frames": 10, "dialogue": ""}
            ]
        }"#;
        let script = MovieScript::from_json(json).unwrap();
        assert_eq!(script.output_dir, "output_movie");
    }

    #[test]
    fn test_scene_dialogue_default_empty() {
        let json = r#"{
            "name": "s1",
            "prompt": "test",
            "duration_frames": 10
        }"#;
        let scene: Scene = serde_json::from_str(json).unwrap();
        assert_eq!(scene.dialogue, "");
    }

    #[test]
    fn test_from_file_missing() {
        let result = MovieScript::from_file("/tmp/nonexistent_movie_49.json");
        assert!(result.is_err());
    }
}
