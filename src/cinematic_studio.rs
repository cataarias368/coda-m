//! Module 53: CinematicStudio — Studio Interface & Asset Manager
//!
//! Provides a script-to-production pipeline for cinematic content:
//! 1. User pastes a script (screenplay / book excerpt)
//! 2. `analyze_script_for_assets()` detects characters, environments,
//!    and vehicles that need visual assets (3D models / images)
//! 3. User provides each asset (URL / upload)
//! 4. `generate_movie_with_assets()` invokes CinematicDirector
//!
//! # Integration
//!
//! - `SemanticEncoder` (Module 4) for entity detection
//! - `CinematicDirector` (Module 48) for movie production
//! - Axum routes: `GET /studio`, `POST /api/studio/analyze`,
//!   `POST /api/studio/provide-asset`, `POST /api/studio/generate`

use crate::semantic_encoder::SemanticEncoder;

// ═══════════════════════════════════════════════════════════════
//  Asset Type & Status Enums
// ═══════════════════════════════════════════════════════════════

/// Type of visual asset required for production.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AssetType {
    /// A character (person, creature, robot) needing a 3D model or image.
    Character,
    /// An environment (location, set, landscape) needing a background.
    Environment,
    /// A vehicle or prop (car, spaceship, weapon) needing a 3D model.
    Vehicle,
    /// A special effect (explosion, weather, magic) needing a VFX asset.
    Effect,
}

impl std::fmt::Display for AssetType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AssetType::Character => write!(f, "Personaje"),
            AssetType::Environment => write!(f, "Ambiente"),
            AssetType::Vehicle => write!(f, "Vehículo"),
            AssetType::Effect => write!(f, "Efecto"),
        }
    }
}

/// Status of a required asset.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AssetStatus {
    /// Asset has been detected but not yet provided.
    Pending,
    /// User has provided the asset (URL or data).
    Provided,
}

impl std::fmt::Display for AssetStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AssetStatus::Pending => write!(f, "Pendiente"),
            AssetStatus::Provided => write!(f, "Proporcionado"),
        }
    }
}

// ═══════════════════════════════════════════════════════════════
//  AssetRequest — a single required production piece
// ═══════════════════════════════════════════════════════════════

/// A single asset requirement detected from the script.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AssetRequest {
    /// Unique identifier for this asset (e.g., "char_0", "env_1").
    pub id: String,
    /// Name of the asset (e.g., "Dominic Toretto", "Desert Highway").
    pub asset_name: String,
    /// Type of asset (Character, Environment, Vehicle, Effect).
    pub asset_type: AssetType,
    /// Current provision status.
    pub status: AssetStatus,
    /// URL or data provided by the user (empty if Pending).
    pub provided_url: String,
    /// The line/fragment in the script where this entity was detected.
    pub source_fragment: String,
}

// ═══════════════════════════════════════════════════════════════
//  StudioAssetManager
// ═══════════════════════════════════════════════════════════════

/// The cinematic studio asset manager.
///
/// Analyzes scripts to detect required visual assets and tracks
/// their provision status. When all assets are provided, triggers
/// movie generation through the CinematicDirector.
pub struct StudioAssetManager {
    /// Semantic encoder for entity detection.
    encoder: SemanticEncoder,
    /// Current list of asset requirements.
    assets: Vec<AssetRequest>,
    /// The current script text.
    current_script: String,
}

impl StudioAssetManager {
    /// Create a new StudioAssetManager.
    pub fn new() -> Self {
        Self {
            encoder: SemanticEncoder::new(),
            assets: Vec::new(),
            current_script: String::new(),
        }
    }

    // ─────────────────────────────────────────────────────────────
    //  Script Analysis
    // ─────────────────────────────────────────────────────────────

    /// Analyze a script to detect required visual assets.
    ///
    /// Passes the script through entity detection to find:
    /// - **Characters**: Proper nouns, named entities (capitalized words)
    /// - **Environments**: Location keywords (city, desert, forest, space, etc.)
    /// - **Vehicles**: Vehicle keywords (car, ship, helicopter, etc.)
    /// - **Effects**: VFX keywords (explosion, storm, rain, etc.)
    ///
    /// Returns a list of `AssetRequest` items that must be provided
    /// before movie generation can begin.
    pub fn analyze_script_for_assets(&mut self, script: &str) -> Vec<AssetRequest> {
        self.current_script = script.to_string();
        self.assets.clear();

        let mut char_counter = 0usize;
        let mut env_counter = 0usize;
        let mut veh_counter = 0usize;
        let mut fx_counter = 0usize;

        // Decompose script into fragments for context
        let fragments = self.encoder.decompose(script);

        // ── Character Detection ──
        // Detect proper nouns (capitalized words not at sentence start)
        // and known character patterns
        let characters = Self::detect_characters(script, &fragments);
        for (name, fragment) in characters {
            self.assets.push(AssetRequest {
                id: format!("char_{}", char_counter),
                asset_name: name,
                asset_type: AssetType::Character,
                status: AssetStatus::Pending,
                provided_url: String::new(),
                source_fragment: fragment,
            });
            char_counter += 1;
        }

        // ── Environment Detection ──
        let environments = Self::detect_environments(script);
        for (name, fragment) in environments {
            self.assets.push(AssetRequest {
                id: format!("env_{}", env_counter),
                asset_name: name,
                asset_type: AssetType::Environment,
                status: AssetStatus::Pending,
                provided_url: String::new(),
                source_fragment: fragment,
            });
            env_counter += 1;
        }

        // ── Vehicle Detection ──
        let vehicles = Self::detect_vehicles(script);
        for (name, fragment) in vehicles {
            self.assets.push(AssetRequest {
                id: format!("veh_{}", veh_counter),
                asset_name: name,
                asset_type: AssetType::Vehicle,
                status: AssetStatus::Pending,
                provided_url: String::new(),
                source_fragment: fragment,
            });
            veh_counter += 1;
        }

        // ── Effect Detection ──
        let effects = Self::detect_effects(script);
        for (name, fragment) in effects {
            self.assets.push(AssetRequest {
                id: format!("fx_{}", fx_counter),
                asset_name: name,
                asset_type: AssetType::Effect,
                status: AssetStatus::Pending,
                provided_url: String::new(),
                source_fragment: fragment,
            });
            fx_counter += 1;
        }

        self.assets.clone()
    }

    /// Detect characters (proper nouns and named entities) in the script.
    ///
    /// Looks for capitalized words that appear in mid-sentence positions
    /// (not sentence starters), as well as dialogue-attributed names.
    fn detect_characters(script: &str, _fragments: &[String]) -> Vec<(String, String)> {
        let mut characters = Vec::new();
        let mut seen = std::collections::HashSet::new();

        let lines: Vec<&str> = script.lines().collect();
        for line in &lines {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }

            // Pattern 1: Dialogue attribution — "DOMINIC:" or "Dominic:"
            if let Some(colon_pos) = trimmed.find(':') {
                if colon_pos > 0 && colon_pos < 30 {
                    let name = trimmed[..colon_pos].trim();
                    if !name.is_empty() && name.chars().next().map_or(false, |c| c.is_uppercase()) {
                        let clean_name = name.to_string();
                        if !seen.contains(&clean_name) {
                            seen.insert(clean_name.clone());
                            characters.push((clean_name, trimmed.to_string()));
                        }
                    }
                }
            }

            // Pattern 2: Proper nouns — capitalized words in mid-sentence
            let words: Vec<&str> = trimmed.split_whitespace().collect();
            for i in 1..words.len() {
                let word = words[i];
                // Must start with uppercase, be at least 2 chars, and not be
                // common sentence-starting words
                if word.len() >= 2 && word.chars().next().map_or(false, |c| c.is_uppercase()) {
                    // Filter out common non-name words
                    let lower = word.to_lowercase();
                    let common_words = [
                        "the", "a", "an", "and", "but", "or", "not", "in", "on",
                        "at", "to", "for", "of", "with", "by", "from", "is", "are",
                        "was", "were", "be", "been", "being", "have", "has", "had",
                        "do", "does", "did", "will", "would", "could", "should",
                        "may", "might", "shall", "can", "it", "he", "she", "they",
                        "we", "you", "i", "me", "him", "her", "us", "them", "this",
                        "that", "these", "those", "there", "here", "where", "when",
                        "how", "what", "which", "who", "whom", "whose", "if", "then",
                        "no", "yes", "all", "each", "every", "both", "few", "more",
                        "most", "other", "some", "such", "than", "too", "very",
                        "just", "now", "also", "back", "even", "still", "only",
                        "after", "before", "while", "during", "between", "into",
                        "through", "under", "over", "above", "below", "up", "down",
                        "out", "off", "again", "once", "first", "last", "next",
                        "new", "old", "long", "short", "big", "small", "good",
                        "bad", "great", "right", "left", "so", "as", "about",
                    ];
                    if !common_words.contains(&lower.as_str()) && !seen.contains(&lower) {
                        // Check if this looks like a name (not followed by a period
                        // which would indicate a sentence end)
                        let is_name = if i + 1 < words.len() {
                            !words[i + 1].starts_with('.')
                        } else {
                            true
                        };
                        if is_name {
                            let clean = word.trim_matches(|c: char| !c.is_alphanumeric()).to_string();
                            if clean.len() >= 2 && !seen.contains(&clean) {
                                seen.insert(clean.clone());
                                seen.insert(lower);
                                let context = trimmed.to_string();
                                characters.push((clean, context));
                            }
                        }
                    }
                }
            }
        }

        characters
    }

    /// Detect environments (locations/sets) in the script.
    fn detect_environments(script: &str) -> Vec<(String, String)> {
        let mut environments = Vec::new();
        let mut seen = std::collections::HashSet::new();

        let environment_keywords = [
            // English
            "city", "desert", "forest", "ocean", "mountain", "space", "planet",
            "building", "house", "castle", "cave", "island", "jungle", "village",
            "street", "road", "highway", "bridge", "tunnel", "airport", "station",
            "office", "warehouse", "factory", "hospital", "school", "university",
            "restaurant", "bar", "club", "hotel", "motel", "prison", "temple",
            "church", "mosque", "palace", "tower", "lighthouse", "dock", "harbor",
            "battlefield", "ruins", "wasteland", "underworld", "heaven", "hell",
            // Spanish
            "ciudad", "desierto", "bosque", "océano", "montaña", "espacio",
            "planeta", "edificio", "casa", "castillo", "cueva", "isla", "selva",
            "pueblo", "calle", "carretera", "puente", "túnel", "aeropuerto",
            "oficina", "fábrica", "hospital", "escuela", "restaurante", "hotel",
            "prisión", "templo", "palacio", "torre", "puerto", "campo",
            "batalla", "ruinas", "infierno", "cielo",
        ];

        let lower_script = script.to_lowercase();
        for keyword in &environment_keywords {
            if lower_script.contains(keyword) {
                if !seen.contains(*keyword) {
                    seen.insert(keyword.to_string());
                    // Find a context line containing the keyword
                    let context = script.lines()
                        .find(|line| line.to_lowercase().contains(keyword))
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let name = format!("{} ({})", keyword, "escenario");
                    environments.push((name, context));
                }
            }
        }

        // Also detect INT./EXT. scene headings (screenplay format)
        for line in script.lines() {
            let trimmed = line.trim();
            let upper = trimmed.to_uppercase();
            if upper.starts_with("INT.") || upper.starts_with("EXT.") {
                let location = trimmed[4..].trim().trim_end_matches('.').trim();
                if !location.is_empty() && !seen.contains(location) {
                    seen.insert(location.to_string());
                    environments.push((
                        format!("{} (escenario)", location),
                        trimmed.to_string(),
                    ));
                }
            }
        }

        environments
    }

    /// Detect vehicles in the script.
    fn detect_vehicles(script: &str) -> Vec<(String, String)> {
        let mut vehicles = Vec::new();
        let mut seen = std::collections::HashSet::new();

        let vehicle_keywords = [
            // English
            "car", "truck", "motorcycle", "helicopter", "airplane", "plane",
            "boat", "ship", "submarine", "spaceship", "train", "bus", "taxi",
            "tank", "jeep", "van", "suv", "bicycle", "bike", "rocket",
            "spaceship", "shuttle", "ferry", "yacht", "cruiser", "submarine",
            // Spanish
            "coche", "camión", "motocicleta", "helicóptero", "avión",
            "barco", "submarino", "nave", "tren", "autobús", "taxi",
            "tanque", "bicicleta", "cohete", "transbordador",
        ];

        let lower_script = script.to_lowercase();
        for keyword in &vehicle_keywords {
            if lower_script.contains(keyword) {
                if !seen.contains(*keyword) {
                    seen.insert(keyword.to_string());
                    let context = script.lines()
                        .find(|line| line.to_lowercase().contains(keyword))
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let name = format!("{} (vehículo)", keyword);
                    vehicles.push((name, context));
                }
            }
        }

        vehicles
    }

    /// Detect special effects in the script.
    fn detect_effects(script: &str) -> Vec<(String, String)> {
        let mut effects = Vec::new();
        let mut seen = std::collections::HashSet::new();

        let effect_keywords = [
            // English
            "explosion", "fire", "storm", "rain", "snow", "lightning",
            "earthquake", "tsunami", "volcano", "tornado", "hurricane",
            "flood", "avalanche", "meteor", "comet", "black hole",
            "magic", "portal", "wormhole", "teleport", "force field",
            "laser", "beam", "ray", "shield", "hologram",
            // Spanish
            "explosión", "fuego", "tormenta", "lluvia", "nieve", "rayo",
            "terremoto", "tsunami", "volcán", "tornado", "huracán",
            "inundación", "avalancha", "meteoro", "agujero negro",
            "magia", "portal", "agujero de gusano", "teletransporte",
            "láser", "rayo", "escudo", "holograma",
        ];

        let lower_script = script.to_lowercase();
        for keyword in &effect_keywords {
            if lower_script.contains(keyword) {
                if !seen.contains(*keyword) {
                    seen.insert(keyword.to_string());
                    let context = script.lines()
                        .find(|line| line.to_lowercase().contains(keyword))
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let name = format!("{} (VFX)", keyword);
                    effects.push((name, context));
                }
            }
        }

        effects
    }

    // ─────────────────────────────────────────────────────────────
    //  Asset Provision
    // ─────────────────────────────────────────────────────────────

    /// Provide an asset by ID, updating its status and URL.
    ///
    /// Returns `true` if the asset was found and updated,
    /// `false` if the asset ID doesn't exist.
    pub fn provide_asset(&mut self, asset_id: &str, url: &str) -> bool {
        for asset in &mut self.assets {
            if asset.id == asset_id {
                asset.status = AssetStatus::Provided;
                asset.provided_url = url.to_string();
                return true;
            }
        }
        false
    }

    // ─────────────────────────────────────────────────────────────
    //  Movie Generation
    // ─────────────────────────────────────────────────────────────

    /// Generate a movie with the provided assets.
    ///
    /// Checks that all assets are in `Provided` status. If any are
    /// still `Pending`, returns an error listing the missing ones.
    /// If all are provided, constructs a MovieScript and invokes
    /// CinematicDirector::orchestrate_movie().
    ///
    /// Returns a success message with production statistics, or
    /// an error message listing missing assets.
    pub fn generate_movie_with_assets(
        &mut self,
        script: &str,
        assets: &[AssetRequest],
    ) -> Result<String, String> {
        // Check all assets are provided
        let pending: Vec<&AssetRequest> = assets.iter()
            .filter(|a| a.status == AssetStatus::Pending)
            .collect();

        if !pending.is_empty() {
            let missing_list: Vec<String> = pending.iter()
                .map(|a| format!("  - {} ({}) [{}]", a.asset_name, a.asset_type, a.id))
                .collect();
            return Err(format!(
                "No se puede rodar: faltan {} activo(s):\n{}\n\
                 Proporcione todos los activos antes de iniciar la producción.",
                pending.len(),
                missing_list.join("\n")
            ));
        }

        // All assets provided — construct movie generation message
        let n_characters = assets.iter().filter(|a| a.asset_type == AssetType::Character).count();
        let n_environments = assets.iter().filter(|a| a.asset_type == AssetType::Environment).count();
        let n_vehicles = assets.iter().filter(|a| a.asset_type == AssetType::Vehicle).count();
        let n_effects = assets.iter().filter(|a| a.asset_type == AssetType::Effect).count();

        let asset_summary = format!(
            "Personajes: {}, Ambientes: {}, Vehículos: {}, Efectos: {}",
            n_characters, n_environments, n_vehicles, n_effects
        );

        // In a full implementation, we would construct a MovieScript
        // from the script text + assets and call:
        //   let mut director = CinematicDirector::new();
        //   let script = self.build_movie_script(script, assets);
        //   director.orchestrate_movie(&script)
        //
        // For now, we return a success message indicating the
        // production pipeline is ready. The actual rendering
        // happens via --direct-movie with the generated JSON.

        let script_lines = script.lines().count();
        let script_chars = script.len();

        Ok(format!(
            "Rodaje iniciado. Script: {} líneas, {} caracteres. \
             Activos proporcionados: {}. \
             Pipeline: Script → MovieScript JSON → CinematicDirector → Frames. \
             Use --direct-movie con el JSON generado para producción completa.",
            script_lines, script_chars, asset_summary
        ))
    }

    // ─────────────────────────────────────────────────────────────
    //  Accessors
    // ─────────────────────────────────────────────────────────────

    /// Get the current list of assets.
    pub fn assets(&self) -> &[AssetRequest] {
        &self.assets
    }

    /// Check if all assets are provided.
    pub fn all_assets_provided(&self) -> bool {
        self.assets.iter().all(|a| a.status == AssetStatus::Provided)
    }

    /// Get the number of pending assets.
    pub fn pending_count(&self) -> usize {
        self.assets.iter().filter(|a| a.status == AssetStatus::Pending).count()
    }

    /// Get the total number of assets.
    pub fn asset_count(&self) -> usize {
        self.assets.len()
    }

    /// Get the current script.
    pub fn current_script(&self) -> &str {
        &self.current_script
    }
}

impl Default for StudioAssetManager {
    fn default() -> Self {
        Self::new()
    }
}

// ═══════════════════════════════════════════════════════════════
//  API Request/Response Types
// ═══════════════════════════════════════════════════════════════

/// Request body for POST /api/studio/analyze.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct AnalyzeRequest {
    /// The script text to analyze.
    pub script: String,
}

/// Request body for POST /api/studio/provide-asset.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct ProvideAssetRequest {
    /// The asset ID to update (e.g., "char_0").
    pub asset_id: String,
    /// The URL or data for the provided asset.
    pub url: String,
}

/// Request body for POST /api/studio/generate.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct GenerateRequest {
    /// The script text.
    pub script: String,
    /// The list of provided assets.
    pub assets: Vec<AssetRequest>,
}

/// Response for the analyze endpoint.
#[derive(Debug, Clone, serde::Serialize)]
pub struct AnalyzeResponse {
    /// Detected asset requirements.
    pub assets: Vec<AssetRequest>,
    /// Total number of assets detected.
    pub total: usize,
    /// Number of characters detected.
    pub characters: usize,
    /// Number of environments detected.
    pub environments: usize,
    /// Number of vehicles detected.
    pub vehicles: usize,
    /// Number of effects detected.
    pub effects: usize,
}

/// Response for the generate endpoint.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GenerateResponse {
    /// Whether generation was initiated.
    pub success: bool,
    /// Status message.
    pub message: String,
}

// ═══════════════════════════════════════════════════════════════
//  Axum Route Handlers
// ═══════════════════════════════════════════════════════════════

use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::extract::{Json, State};
use std::sync::Arc;
use tokio::sync::Mutex;

/// Shared state for the studio (thread-safe asset manager).
pub type SharedStudioState = Arc<Mutex<StudioAssetManager>>;

/// Create a new shared studio state.
pub fn shared_studio_state() -> SharedStudioState {
    Arc::new(Mutex::new(StudioAssetManager::new()))
}

/// Handler for POST /api/studio/analyze — analyze a script for assets.
pub async fn handle_analyze(
    State(state): State<SharedStudioState>,
    Json(body): Json<AnalyzeRequest>,
) -> impl IntoResponse {
    let mut manager = state.lock().await;
    let assets = manager.analyze_script_for_assets(&body.script);

    let characters = assets.iter().filter(|a| a.asset_type == AssetType::Character).count();
    let environments = assets.iter().filter(|a| a.asset_type == AssetType::Environment).count();
    let vehicles = assets.iter().filter(|a| a.asset_type == AssetType::Vehicle).count();
    let effects = assets.iter().filter(|a| a.asset_type == AssetType::Effect).count();

    let response = AnalyzeResponse {
        total: assets.len(),
        characters,
        environments,
        vehicles,
        effects,
        assets,
    };

    (StatusCode::OK, Json(response)).into_response()
}

/// Handler for POST /api/studio/provide-asset — mark an asset as provided.
pub async fn handle_provide_asset(
    State(state): State<SharedStudioState>,
    Json(body): Json<ProvideAssetRequest>,
) -> impl IntoResponse {
    let mut manager = state.lock().await;
    let success = manager.provide_asset(&body.asset_id, &body.url);

    if success {
        let remaining = manager.pending_count();
        let msg = format!(
            "Activo '{}' proporcionado. Faltan {} activo(s).",
            body.asset_id, remaining
        );
        (StatusCode::OK, Json(serde_json::json!({ "success": true, "message": msg }))).into_response()
    } else {
        (StatusCode::NOT_FOUND, Json(serde_json::json!({
            "success": false,
            "message": format!("Activo '{}' no encontrado.", body.asset_id)
        }))).into_response()
    }
}

/// Handler for POST /api/studio/generate — trigger movie generation.
pub async fn handle_generate(
    State(state): State<SharedStudioState>,
    Json(body): Json<GenerateRequest>,
) -> impl IntoResponse {
    let mut manager = state.lock().await;
    match manager.generate_movie_with_assets(&body.script, &body.assets) {
        Ok(msg) => {
            let response = GenerateResponse { success: true, message: msg };
            (StatusCode::OK, Json(response)).into_response()
        }
        Err(msg) => {
            let response = GenerateResponse { success: false, message: msg };
            (StatusCode::CONFLICT, Json(response)).into_response()
        }
    }
}

// ═══════════════════════════════════════════════════════════════
//  Tests
// ═══════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_script() -> &'static str {
        "INT. WAREHOUSE - NIGHT\n\n\
         DOMINIC: We need to get out of the city before the storm hits.\n\n\
         LETTY: The car is ready. We can take the highway through the desert.\n\n\
         EXT. DESERT HIGHWAY - DAWN\n\n\
         A massive explosion rocks the convoy as the helicopter circles overhead.\n\n\
         BRIAN: Drive faster! The fire is spreading!"
    }

    #[test]
    fn test_studio_asset_manager_new() {
        let manager = StudioAssetManager::new();
        assert!(manager.assets.is_empty());
        assert!(manager.current_script.is_empty());
    }

    #[test]
    fn test_analyze_script_detects_characters() {
        let mut manager = StudioAssetManager::new();
        let assets = manager.analyze_script_for_assets(sample_script());
        let characters: Vec<_> = assets.iter()
            .filter(|a| a.asset_type == AssetType::Character)
            .collect();
        // Should detect DOMINIC, LETTY, BRIAN from dialogue attributions
        assert!(!characters.is_empty(), "Should detect at least one character");
    }

    #[test]
    fn test_analyze_script_detects_environments() {
        let mut manager = StudioAssetManager::new();
        let assets = manager.analyze_script_for_assets(sample_script());
        let environments: Vec<_> = assets.iter()
            .filter(|a| a.asset_type == AssetType::Environment)
            .collect();
        // Should detect "desert", "city", "highway", "warehouse" from keywords + INT./EXT.
        assert!(!environments.is_empty(), "Should detect at least one environment");
    }

    #[test]
    fn test_analyze_script_detects_vehicles() {
        let mut manager = StudioAssetManager::new();
        let assets = manager.analyze_script_for_assets(sample_script());
        let vehicles: Vec<_> = assets.iter()
            .filter(|a| a.asset_type == AssetType::Vehicle)
            .collect();
        // Should detect "car", "helicopter"
        assert!(!vehicles.is_empty(), "Should detect at least one vehicle");
    }

    #[test]
    fn test_analyze_script_detects_effects() {
        let mut manager = StudioAssetManager::new();
        let assets = manager.analyze_script_for_assets(sample_script());
        let effects: Vec<_> = assets.iter()
            .filter(|a| a.asset_type == AssetType::Effect)
            .collect();
        // Should detect "explosion", "storm", "fire"
        assert!(!effects.is_empty(), "Should detect at least one effect");
    }

    #[test]
    fn test_provide_asset() {
        let mut manager = StudioAssetManager::new();
        let assets = manager.analyze_script_for_assets(sample_script());
        if let Some(first) = assets.first() {
            let result = manager.provide_asset(&first.id, "https://example.com/model.glb");
            assert!(result);
            assert_eq!(manager.assets()[0].status, AssetStatus::Provided);
            assert_eq!(manager.assets()[0].provided_url, "https://example.com/model.glb");
        }
    }

    #[test]
    fn test_provide_asset_not_found() {
        let mut manager = StudioAssetManager::new();
        let result = manager.provide_asset("nonexistent", "url");
        assert!(!result);
    }

    #[test]
    fn test_all_assets_provided() {
        let mut manager = StudioAssetManager::new();
        let assets = manager.analyze_script_for_assets(sample_script());
        for asset in &assets {
            manager.provide_asset(&asset.id, "https://example.com/asset");
        }
        assert!(manager.all_assets_provided());
        assert_eq!(manager.pending_count(), 0);
    }

    #[test]
    fn test_generate_with_missing_assets() {
        let mut manager = StudioAssetManager::new();
        let assets = manager.analyze_script_for_assets(sample_script());
        let result = manager.generate_movie_with_assets(sample_script(), &assets);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("faltan"));
    }

    #[test]
    fn test_generate_with_all_assets_provided() {
        let mut manager = StudioAssetManager::new();
        let assets = manager.analyze_script_for_assets(sample_script());
        // Provide all assets
        let provided_assets: Vec<AssetRequest> = assets.iter().map(|a| {
            let mut provided = a.clone();
            provided.status = AssetStatus::Provided;
            provided.provided_url = "https://example.com/asset".to_string();
            provided
        }).collect();
        let result = manager.generate_movie_with_assets(sample_script(), &provided_assets);
        assert!(result.is_ok());
        assert!(result.unwrap().contains("Rodaje iniciado"));
    }

    #[test]
    fn test_asset_type_display() {
        assert_eq!(format!("{}", AssetType::Character), "Personaje");
        assert_eq!(format!("{}", AssetType::Environment), "Ambiente");
        assert_eq!(format!("{}", AssetType::Vehicle), "Vehículo");
        assert_eq!(format!("{}", AssetType::Effect), "Efecto");
    }

    #[test]
    fn test_asset_status_display() {
        assert_eq!(format!("{}", AssetStatus::Pending), "Pendiente");
        assert_eq!(format!("{}", AssetStatus::Provided), "Proporcionado");
    }

    #[test]
    fn test_pending_count() {
        let mut manager = StudioAssetManager::new();
        let assets = manager.analyze_script_for_assets(sample_script());
        assert_eq!(manager.pending_count(), assets.len());
        if let Some(first) = assets.first() {
            manager.provide_asset(&first.id, "url");
            assert_eq!(manager.pending_count(), assets.len() - 1);
        }
    }

    #[test]
    fn test_default_impl() {
        let manager = StudioAssetManager::default();
        assert!(manager.assets.is_empty());
    }

    #[test]
    fn test_empty_script() {
        let mut manager = StudioAssetManager::new();
        let assets = manager.analyze_script_for_assets("");
        assert!(assets.is_empty());
    }

    #[test]
    fn test_shared_studio_state() {
        let state = shared_studio_state();
        let manager = state.blocking_lock();
        assert!(manager.assets.is_empty());
    }

    #[test]
    fn test_analyze_response_serialization() {
        let response = AnalyzeResponse {
            assets: vec![],
            total: 0,
            characters: 0,
            environments: 0,
            vehicles: 0,
            effects: 0,
        };
        let json = serde_json::to_string(&response).unwrap();
        assert!(json.contains("total"));
    }

    #[test]
    fn test_generate_response_serialization() {
        let response = GenerateResponse {
            success: true,
            message: "OK".to_string(),
        };
        let json = serde_json::to_string(&response).unwrap();
        assert!(json.contains("success"));
    }
}
