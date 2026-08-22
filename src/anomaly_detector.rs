/// Module 16: AnomalyDetector
///
/// Provides anomaly detection capabilities for the Coda Matrix Visual AI system.
/// Detects statistical outliers in data streams using configurable thresholds
/// relative to a calibrated baseline, enabling real-time monitoring of visual
/// processing pipelines and system health metrics.

/// An anomaly detector that identifies outliers relative to a calibrated baseline.
///
/// The detector first calibrates against known-normal data to establish a baseline
/// (mean and standard deviation), then flags observations that deviate beyond
/// a specified threshold as anomalies.
#[derive(Debug, Clone)]
pub struct AnomalyDetector {
    baseline_mean: f32,
    baseline_std: f32,
    is_calibrated: bool,
    sensitivity: f32,
}

impl AnomalyDetector {
    /// Creates a new AnomalyDetector in an uncalibrated state.
    ///
    /// The detector must be calibrated with `calibrate()` before `detect()`
    /// can produce meaningful results.
    pub fn new() -> Self {
        Self {
            baseline_mean: 0.0,
            baseline_std: 1.0,
            is_calibrated: false,
            sensitivity: 1.0,
        }
    }

    /// Creates a new AnomalyDetector with custom sensitivity.
    ///
    /// Higher sensitivity values make the detector more responsive to
    /// smaller deviations from the baseline.
    pub fn with_sensitivity(sensitivity: f32) -> Self {
        Self {
            baseline_mean: 0.0,
            baseline_std: 1.0,
            is_calibrated: false,
            sensitivity: sensitivity.max(0.0),
        }
    }

    /// Calibrates the detector against a baseline of known-normal data.
    ///
    /// Computes the mean and standard deviation of the baseline data,
    /// which will be used as the reference for anomaly detection.
    ///
    /// # Arguments
    /// * `baseline` - A vector of known-normal observations
    pub fn calibrate(&mut self, baseline: &Vec<f32>) {
        if baseline.is_empty() {
            self.baseline_mean = 0.0;
            self.baseline_std = 1.0;
            self.is_calibrated = false;
            return;
        }

        // Compute mean
        self.baseline_mean = baseline.iter().sum::<f32>() / baseline.len() as f32;

        // Compute standard deviation
        let variance = baseline
            .iter()
            .map(|x| (x - self.baseline_mean).powi(2))
            .sum::<f32>()
            / baseline.len() as f32;
        self.baseline_std = variance.sqrt().max(1e-6); // Avoid division by zero

        self.is_calibrated = true;
    }

    /// Detects anomalies in a data stream relative to the calibrated baseline.
    ///
    /// An observation is considered anomalous if its z-score (number of
    /// standard deviations from the mean) exceeds the threshold, adjusted
    /// by the detector's sensitivity.
    ///
    /// # Arguments
    /// * `data` - The observations to check for anomalies
    /// * `threshold` - The z-score threshold for flagging anomalies
    ///
    /// # Returns
    /// A vector of indices where anomalous values were detected.
    /// If the detector is not calibrated, all indices are returned
    /// (conservative behavior).
    pub fn detect(&self, data: &Vec<f32>, threshold: f32) -> Vec<usize> {
        if data.is_empty() {
            return Vec::new();
        }

        if !self.is_calibrated {
            // Conservative: flag everything when uncalibrated
            return (0..data.len()).collect();
        }

        let effective_threshold = threshold / self.sensitivity.max(1e-6);
        let mut anomalies = Vec::new();

        for (i, &value) in data.iter().enumerate() {
            let z_score = ((value - self.baseline_mean) / self.baseline_std).abs();
            if z_score > effective_threshold {
                anomalies.push(i);
            }
        }

        anomalies
    }

    /// Returns whether the detector has been calibrated.
    pub fn is_calibrated(&self) -> bool {
        self.is_calibrated
    }

    /// Returns the baseline mean.
    pub fn baseline_mean(&self) -> f32 {
        self.baseline_mean
    }

    /// Returns the baseline standard deviation.
    pub fn baseline_std(&self) -> f32 {
        self.baseline_std
    }

    /// Computes the z-score of a single observation relative to the baseline.
    pub fn z_score(&self, value: f32) -> f32 {
        if !self.is_calibrated || self.baseline_std < 1e-6 {
            return 0.0;
        }
        (value - self.baseline_mean) / self.baseline_std
    }
}

impl Default for AnomalyDetector {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_detector_not_calibrated() {
        let detector = AnomalyDetector::new();
        assert!(!detector.is_calibrated());
    }

    #[test]
    fn test_calibrate_sets_baseline() {
        let mut detector = AnomalyDetector::new();
        detector.calibrate(&vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        assert!(detector.is_calibrated());
        assert!((detector.baseline_mean() - 3.0).abs() < 1e-4);
    }

    #[test]
    fn test_detect_finds_outliers() {
        let mut detector = AnomalyDetector::new();
        detector.calibrate(&vec![1.0, 2.0, 3.0, 4.0, 5.0]);

        let data = vec![2.0, 3.0, 100.0, 4.0]; // 100.0 is an outlier
        let anomalies = detector.detect(&data, 2.0);
        assert!(anomalies.contains(&2)); // Index 2 is the outlier
    }

    #[test]
    fn test_detect_uncalibrated_flags_all() {
        let detector = AnomalyDetector::new();
        let data = vec![1.0, 2.0, 3.0];
        let anomalies = detector.detect(&data, 2.0);
        assert_eq!(anomalies.len(), 3);
    }

    #[test]
    fn test_z_score() {
        let mut detector = AnomalyDetector::new();
        detector.calibrate(&vec![0.0, 2.0, 4.0]);
        let z = detector.z_score(4.0);
        assert!(z > 1.0);
    }
}
