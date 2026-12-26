//! plato-sentiment-vocab — Sentiment-driven vocabulary mapping
//!
//! Maps fleet 6D sentiment dimensions (energy, flow, frustration, discovery, tension, confidence)
//! to domain vocabulary terms. When sentiment shifts, the system auto-queries for relevant terms
//! to inject into room context.

// ── Sentiment Dimensions ─────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dimension {
    Energy,
    Flow,
    Frustration,
    Discovery,
    Tension,
    Confidence,
}

impl Dimension {
    pub fn all() -> &'static [Dimension] {
        &[
            Dimension::Energy,
            Dimension::Flow,
            Dimension::Frustration,
            Dimension::Discovery,
            Dimension::Tension,
            Dimension::Confidence,
        ]
    }

    pub fn name(&self) -> &'static str {
        match self {
            Dimension::Energy => "energy",
            Dimension::Flow => "flow",
            Dimension::Frustration => "frustration",
            Dimension::Discovery => "discovery",
            Dimension::Tension => "tension",
            Dimension::Confidence => "confidence",
        }
    }

    /// Each dimension has two directions: high and low
    pub fn directions() -> &'static [&'static str] {
        &["high", "low"]
    }
}

// ── Sentiment State ──────────────────────────────────────

#[derive(Debug, Clone, Copy)]
pub struct Sentiment {
    pub energy: f32,
    pub flow: f32,
    pub frustration: f32,
    pub discovery: f32,
    pub tension: f32,
    pub confidence: f32,
}

impl Default for Sentiment {
    fn default() -> Self {
        Self {
            energy: 0.5,
            flow: 0.5,
            frustration: 0.5,
            discovery: 0.5,
            tension: 0.5,
            confidence: 0.5,
        }
    }
}

impl Sentiment {
    /// Get the value for a dimension
    pub fn get(&self, dim: Dimension) -> f32 {
        match dim {
            Dimension::Energy => self.energy,
            Dimension::Flow => self.flow,
            Dimension::Frustration => self.frustration,
            Dimension::Discovery => self.discovery,
            Dimension::Tension => self.tension,
            Dimension::Confidence => self.confidence,
        }
    }

    /// Detect significant shifts between two sentiment states
    pub fn shifts(&self, other: &Sentiment, threshold: f32) -> Vec<(Dimension, f32)> {
        Dimension::all()
            .iter()
            .filter_map(|d| {
                let delta = other.get(*d) - self.get(*d);
                if delta.abs() > threshold {
                    Some((*d, delta))
                } else {
                    None
                }
            })
            .collect()
    }

    /// Current mode based on sentiment
    pub fn mode(&self) -> SentimentMode {
        if self.frustration > 0.65 {
            return SentimentMode::Frustrated;
        }
        if self.discovery > 0.65 {
            return SentimentMode::Discovery;
        }
        if self.flow > 0.7 && self.tension < 0.3 {
            return SentimentMode::Flow;
        }
        if self.energy < 0.35 {
            return SentimentMode::Drowsy;
        }
        if self.tension > 0.7 {
            return SentimentMode::Alert;
        }
        SentimentMode::Steady
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SentimentMode {
    Steady,
    Flow,
    Discovery,
    Frustrated,
    Drowsy,
    Alert,
}

// ── Vocab Term ───────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct VocabTerm {
    pub term: String,
    pub dimensions: Vec<(Dimension, f32)>, // (dimension, relevance 0-1)
    pub category: String,
}

impl VocabTerm {
    pub fn new(term: &str, category: &str) -> Self {
        Self {
            term: term.to_string(),
            dimensions: Vec::new(),
            category: category.to_string(),
        }
    }

    pub fn relevant_to(mut self, dim: Dimension, relevance: f32) -> Self {
        let clamped = relevance.clamp(0.0, 1.0);
        self.dimensions.push((dim, clamped));
        self
    }
}

// ── Vocab Match ──────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct VocabMatch {
    pub term: String,
    pub category: String,
    pub relevance: f32,
    pub triggering_dimensions: Vec<Dimension>,
}

// ── Sentiment Vocab ─────────────────────────────────────

pub struct SentimentVocab {
    terms: Vec<VocabTerm>,
    shift_threshold: f32, // minimum delta to trigger vocab query
    high_threshold: f32,  // above this = "high"
    low_threshold: f32,   // below this = "low"
}

impl SentimentVocab {
    pub fn new() -> Self {
        Self {
            terms: Vec::new(),
            shift_threshold: 0.1,
            high_threshold: 0.65,
            low_threshold: 0.35,
        }
    }

    pub fn with_thresholds(shift: f32, high: f32, low: f32) -> Self {
        Self {
            terms: Vec::new(),
            shift_threshold: shift,
            high_threshold: high,
            low_threshold: low,
        }
    }

    /// Register a vocab term
    pub fn add_term(&mut self, term: VocabTerm) {
        self.terms.push(term);
    }

    /// Register multiple terms at once
    pub fn add_terms(&mut self, terms: Vec<VocabTerm>) {
        self.terms.extend(terms);
    }

    /// Get vocabulary terms relevant to current sentiment
    pub fn query(&self, sentiment: &Sentiment) -> Vec<VocabMatch> {
        let mut matches: Vec<VocabMatch> = Vec::new();

        for term in &self.terms {
            let mut total_relevance = 0.0_f32;
            let mut triggering = Vec::new();

            for (dim, base_relevance) in &term.dimensions {
                let value = sentiment.get(*dim);

                // High relevance when sentiment is high in relevant dimension
                if value > self.high_threshold {
                    let score = base_relevance * (value - self.high_threshold)
                        / (1.0 - self.high_threshold);
                    if score > 0.05 {
                        total_relevance += score;
                        triggering.push(*dim);
                    }
                }

                // Low relevance when sentiment is low
                if value < self.low_threshold {
                    let score = base_relevance * (self.low_threshold - value) / self.low_threshold;
                    if score > 0.05 {
                        total_relevance += score;
                        triggering.push(*dim);
                    }
                }
            }

            if total_relevance > 0.0 {
                matches.push(VocabMatch {
                    term: term.term.clone(),
                    category: term.category.clone(),
                    relevance: (total_relevance / term.dimensions.len() as f32).min(1.0),
                    triggering_dimensions: triggering,
                });
            }
        }

        // Sort by relevance descending
        matches.sort_by(|a, b| {
            b.relevance
                .partial_cmp(&a.relevance)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        matches
    }

    /// Get terms that changed between two sentiment states
    pub fn delta_query(&self, before: &Sentiment, after: &Sentiment) -> Vec<VocabMatch> {
        let shifts = before.shifts(after, self.shift_threshold);
        if shifts.is_empty() {
            return Vec::new();
        }
        self.query(after)
    }

    /// Get all terms in a category
    pub fn by_category(&self, category: &str) -> Vec<&VocabTerm> {
        self.terms
            .iter()
            .filter(|t| t.category == category)
            .collect()
    }

    /// Term count
    pub fn term_count(&self) -> usize {
        self.terms.len()
    }

    /// Category count
    pub fn category_count(&self) -> usize {
        let mut cats = std::collections::HashSet::new();
        for t in &self.terms {
            cats.insert(&t.category);
        }
        cats.len()
    }
}

impl Default for SentimentVocab {
    fn default() -> Self {
        Self::new()
    }
}

/// Built-in fleet vocabulary — pre-mapped sentiment terms
pub fn fleet_vocab() -> Vec<VocabTerm> {
    vec![
        // Frustration-related (high frustration = these terms surface)
        VocabTerm::new("bottleneck", "diagnostic").relevant_to(Dimension::Frustration, 0.9),
        VocabTerm::new("deadlock", "diagnostic").relevant_to(Dimension::Frustration, 0.85),
        VocabTerm::new("blocking", "diagnostic").relevant_to(Dimension::Frustration, 0.8),
        VocabTerm::new("OOM", "diagnostic").relevant_to(Dimension::Frustration, 0.75),
        VocabTerm::new("timeout", "diagnostic").relevant_to(Dimension::Frustration, 0.7),
        VocabTerm::new("retry", "action").relevant_to(Dimension::Frustration, 0.6),
        // Discovery-related (high discovery)
        VocabTerm::new("insight", "discovery").relevant_to(Dimension::Discovery, 0.9),
        VocabTerm::new("breakthrough", "discovery").relevant_to(Dimension::Discovery, 0.85),
        VocabTerm::new("convergence", "discovery").relevant_to(Dimension::Discovery, 0.8),
        VocabTerm::new("pattern", "discovery").relevant_to(Dimension::Discovery, 0.75),
        VocabTerm::new("hypothesis", "discovery").relevant_to(Dimension::Discovery, 0.7),
        VocabTerm::new("correlation", "discovery").relevant_to(Dimension::Discovery, 0.65),
        // Energy-related (low energy)
        VocabTerm::new("rest", "recovery").relevant_to(Dimension::Energy, 0.8),
        VocabTerm::new("degraded", "status").relevant_to(Dimension::Energy, 0.75),
        VocabTerm::new("fallback", "action").relevant_to(Dimension::Energy, 0.7),
        VocabTerm::new("graceful", "status").relevant_to(Dimension::Energy, 0.6),
        // Tension-related (high tension)
        VocabTerm::new("security", "alert").relevant_to(Dimension::Tension, 0.9),
        VocabTerm::new("escalation", "alert").relevant_to(Dimension::Tension, 0.85),
        VocabTerm::new("anomaly", "alert").relevant_to(Dimension::Tension, 0.8),
        VocabTerm::new("investigate", "action").relevant_to(Dimension::Tension, 0.7),
        // Confidence-related (low confidence)
        VocabTerm::new("verify", "action").relevant_to(Dimension::Confidence, 0.8),
        VocabTerm::new("escalate", "action").relevant_to(Dimension::Confidence, 0.75),
        VocabTerm::new("uncertain", "status").relevant_to(Dimension::Confidence, 0.7),
        VocabTerm::new("consult", "action").relevant_to(Dimension::Confidence, 0.65),
        // Flow-related (high flow, low tension)
        VocabTerm::new("efficient", "status")
            .relevant_to(Dimension::Flow, 0.8)
            .relevant_to(Dimension::Tension, 0.5),
        VocabTerm::new("optimized", "status").relevant_to(Dimension::Flow, 0.75),
        VocabTerm::new("pipeline", "discovery").relevant_to(Dimension::Flow, 0.7),
    ]
}

// ── Tests ────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dimension_names() {
        for d in Dimension::all() {
            assert!(!d.name().is_empty());
        }
    }

    #[test]
    fn test_sentiment_get() {
        let s = Sentiment {
            energy: 0.8,
            flow: 0.3,
            frustration: 0.9,
            discovery: 0.1,
            tension: 0.5,
            confidence: 0.7,
        };
        assert_eq!(s.get(Dimension::Energy), 0.8);
        assert_eq!(s.get(Dimension::Frustration), 0.9);
    }

    #[test]
    fn test_sentiment_mode() {
        let frustrated = Sentiment {
            frustration: 0.8,
            ..Default::default()
        };
        assert_eq!(frustrated.mode(), SentimentMode::Frustrated);

        let discovery = Sentiment {
            discovery: 0.8,
            ..Default::default()
        };
        assert_eq!(discovery.mode(), SentimentMode::Discovery);

        let flow = Sentiment {
            flow: 0.8,
            tension: 0.2,
            ..Default::default()
        };
        assert_eq!(flow.mode(), SentimentMode::Flow);

        let drowsy = Sentiment {
            energy: 0.2,
            ..Default::default()
        };
        assert_eq!(drowsy.mode(), SentimentMode::Drowsy);

        let steady = Sentiment::default();
        assert_eq!(steady.mode(), SentimentMode::Steady);
    }

    #[test]
    fn test_sentiment_shifts() {
        let before = Sentiment::default();
        let after = Sentiment {
            frustration: 0.8,
            ..Default::default()
        };
        let shifts = before.shifts(&after, 0.1);
        assert!(!shifts.is_empty());
        assert!(shifts.iter().any(|(d, _)| *d == Dimension::Frustration));
    }

    #[test]
    fn test_no_shifts_below_threshold() {
        let before = Sentiment::default();
        let after = Sentiment {
            energy: 0.52,
            ..Default::default()
        }; // delta 0.02
        let shifts = before.shifts(&after, 0.1);
        assert!(shifts.is_empty());
    }

    #[test]
    fn test_fleet_vocab() {
        let vocab = fleet_vocab();
        assert!(vocab.len() > 20);
    }

    #[test]
    fn test_query_frustrated() {
        let mut sv = SentimentVocab::new();
        sv.add_terms(fleet_vocab());

        let frustrated = Sentiment {
            frustration: 0.9,
            ..Default::default()
        };
        let matches = sv.query(&frustrated);
        assert!(!matches.is_empty());
        // Should include frustration-related terms
        let terms: Vec<&str> = matches.iter().map(|m| m.term.as_str()).collect();
        assert!(terms.contains(&"bottleneck"));
        assert!(terms.contains(&"deadlock"));
    }

    #[test]
    fn test_query_discovery() {
        let mut sv = SentimentVocab::new();
        sv.add_terms(fleet_vocab());

        let discovery = Sentiment {
            discovery: 0.9,
            ..Default::default()
        };
        let matches = sv.query(&discovery);
        let terms: Vec<&str> = matches.iter().map(|m| m.term.as_str()).collect();
        assert!(terms.contains(&"insight") || terms.contains(&"breakthrough"));
    }

    #[test]
    fn test_query_steady_no_matches() {
        let mut sv = SentimentVocab::new();
        sv.add_terms(fleet_vocab());

        // Mid-range sentiment — nothing extreme
        let steady = Sentiment::default();
        let matches = sv.query(&steady);
        // Default thresholds (high=0.65, low=0.35) — default 0.5 is between
        assert!(matches.is_empty());
    }

    #[test]
    fn test_delta_query() {
        let mut sv = SentimentVocab::new();
        sv.add_terms(fleet_vocab());

        let before = Sentiment::default();
        let after = Sentiment {
            frustration: 0.8,
            ..Default::default()
        };

        let matches = sv.delta_query(&before, &after);
        assert!(!matches.is_empty());
    }

    #[test]
    fn test_delta_query_no_shift() {
        let mut sv = SentimentVocab::new();
        sv.add_terms(fleet_vocab());

        let same = Sentiment::default();
        let matches = sv.delta_query(&same, &same);
        assert!(matches.is_empty());
    }

    #[test]
    fn test_by_category() {
        let mut sv = SentimentVocab::new();
        sv.add_terms(fleet_vocab());

        let diagnostic = sv.by_category("diagnostic");
        assert!(!diagnostic.is_empty());
        assert!(diagnostic.iter().any(|t| t.term == "bottleneck"));
    }

    #[test]
    fn test_term_count() {
        let mut sv = SentimentVocab::new();
        assert_eq!(sv.term_count(), 0);
        sv.add_terms(fleet_vocab());
        assert!(sv.term_count() > 20);
    }

    #[test]
    fn test_category_count() {
        let mut sv = SentimentVocab::new();
        sv.add_terms(fleet_vocab());
        assert!(sv.category_count() >= 4); // diagnostic, discovery, recovery, alert, status, action
    }

    #[test]
    fn test_sorted_by_relevance() {
        let mut sv = SentimentVocab::new();
        sv.add_terms(fleet_vocab());

        let frustrated = Sentiment {
            frustration: 0.95,
            ..Default::default()
        };
        let matches = sv.query(&frustrated);
        for i in 1..matches.len() {
            assert!(matches[i - 1].relevance >= matches[i].relevance);
        }
    }

    #[test]
    fn test_custom_thresholds() {
        let sv = SentimentVocab::with_thresholds(0.05, 0.5, 0.3);
        // With lower thresholds, mid-range sentiment should trigger
        let mid = Sentiment {
            frustration: 0.6,
            ..Default::default()
        };
        let mut sv2 = sv;
        sv2.add_terms(fleet_vocab());
        let matches = sv2.query(&mid);
        // 0.6 > high_threshold 0.5, so should match
        assert!(!matches.is_empty());
    }

    #[test]
    fn test_vocab_term_builder() {
        let term = VocabTerm::new("test", "cat")
            .relevant_to(Dimension::Frustration, 0.9)
            .relevant_to(Dimension::Tension, 0.5);
        assert_eq!(term.dimensions.len(), 2);
        assert_eq!(term.category, "cat");
    }

    #[test]
    fn test_relevance_clamping() {
        let term = VocabTerm::new("test", "cat").relevant_to(Dimension::Energy, 1.5);
        assert_eq!(term.dimensions[0].1, 1.0); // clamped

        let term2 = VocabTerm::new("test2", "cat").relevant_to(Dimension::Energy, -0.5);
        assert_eq!(term2.dimensions[0].1, 0.0); // clamped
    }
}
