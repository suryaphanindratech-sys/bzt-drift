"""Behavioral drift detection engine for drift-bft."""

import math
import statistics
from collections import deque

from .drift_types import BehavioralFeatures, Evidence


class DriftDetector:
    """Online behavioral drift detection using CUSUM and JS divergence."""

    def __init__(self, window_size: int = 100, sensitivity: float = 5.0):
        """Initialize drift detector."""
        self.window_size = window_size
        self.sensitivity = sensitivity

        # Baseline behavior for each replica
        self.baselines: dict[int, list[float]] = {}
        self.feature_windows: dict[int, deque] = {}
        self.cusum_stats: dict[int, list[float]] = {}
        self.drift_threshold = 0.1

    def update_features(self, replica_id: int, features: BehavioralFeatures):
        """Update behavioral features for a replica."""
        if replica_id not in self.feature_windows:
            self.feature_windows[replica_id] = deque(maxlen=self.window_size)
            self.cusum_stats[replica_id] = [0.0] * 5

            # Initialize baseline
            self.baselines[replica_id] = [0.0] * 5  # 5 features

        # Add to window
        feature_vector = features.to_vector()
        self.feature_windows[replica_id].append(feature_vector)

        # Update CUSUM statistics
        self._update_cusum(replica_id, feature_vector)

    def _update_cusum(self, replica_id: int, features: list[float]):
        """Update CUSUM statistics for drift detection."""
        if replica_id not in self.cusum_stats:
            self.cusum_stats[replica_id] = [0.0] * 5

        cusum_values = self.cusum_stats[replica_id]
        baseline = self.baselines[replica_id]

        for i in range(5):
            # Two-sided CUSUM
            diff = features[i] - baseline[i]
            cusum_values[i] = max(0, cusum_values[i] + diff - self.drift_threshold)

    def detect_drift(self, replica_id: int) -> tuple[bool, float]:
        """Detect behavioral drift and return drift score."""
        if (
            replica_id not in self.feature_windows
            or len(self.feature_windows[replica_id]) < 10
        ):
            return False, 0.0

        # Get recent features
        recent_features = list(self.feature_windows[replica_id])[-20:]
        baseline = self.baselines[replica_id]

        # Calculate Jensen-Shannon divergence
        js_divergence = self._calculate_js_divergence(recent_features, baseline)

        # Check CUSUM statistics
        max_cusum = (
            max(self.cusum_stats[replica_id])
            if replica_id in self.cusum_stats
            else 0.0
        )

        # Combined drift score
        drift_score = js_divergence + (max_cusum / self.sensitivity)

        # Detect drift if score exceeds threshold
        return drift_score > 0.2, drift_score

    def _calculate_js_divergence(self, recent_features: list[list[float]],
                                baseline: list[float]) -> float:
        """Calculate Jensen-Shannon divergence between recent and baseline."""
        if not recent_features:
            return 0.0

        # Convert to histograms
        hist_recent = self._create_histogram(recent_features)
        hist_baseline = self._create_histogram([baseline])

        # Calculate JS divergence
        js_div = 0.0
        all_keys = set(hist_recent.keys()).union(set(hist_baseline.keys()))

        for key in all_keys:
            p = hist_recent.get(key, 0.0)
            q = hist_baseline.get(key, 0.0)
            m = (p + q) / 2.0

            if p > 0:
                js_div += p * math.log2(p / m) if m > 0 else 0
            if q > 0:
                js_div += q * math.log2(q / m) if m > 0 else 0

        return js_div / 2.0

    def _create_histogram(
        self, features: list[list[float]]
    ) -> dict[tuple[float, ...], float]:
        """Create histogram from feature vectors."""
        if not features:
            return {}

        # Discretize features into bins
        hist = {}
        bin_size = 0.1

        for feature_vector in features:
            # Create discretized key
            key = tuple(int(f / bin_size) * bin_size for f in feature_vector)
            hist[key] = hist.get(key, 0.0) + 1.0

        # Normalize
        total = sum(hist.values())
        return {k: v / total for k, v in hist.items()}

    def update_baseline(self, replica_id: int):
        """Update baseline behavior for a replica."""
        if (
            replica_id not in self.feature_windows
            or len(self.feature_windows[replica_id]) < 10
        ):
            return

        # Calculate new baseline from recent stable behavior
        recent_features = list(self.feature_windows[replica_id])[-50:]
        baseline = [0.0] * 5

        for i in range(5):
            values = [f[i] for f in recent_features]
            baseline[i] = statistics.mean(values)

        self.baselines[replica_id] = baseline

        # Reset CUSUM statistics
        self.cusum_stats[replica_id] = [0.0] * 5


class TrustScoreCalculator:
    """Calculate trust scores based on behavioral drift."""

    def __init__(self, recovery_rate: float = 0.05):
        """Initialize trust score calculator."""
        self.recovery_rate = recovery_rate
        self.trust_scores: dict[int, float] = {}
        self.last_update: dict[int, float] = {}

    def calculate_trust_score(self, replica_id: int, drift_score: float,
                            current_time: float) -> float:
        """Calculate trust score with hysteresis recovery."""
        if replica_id not in self.trust_scores:
            self.trust_scores[replica_id] = 1.0
            self.last_update[replica_id] = current_time

        current_score = self.trust_scores[replica_id]
        time_elapsed = current_time - self.last_update[replica_id]

        # Apply drift penalty
        if drift_score > 0.2:
            penalty = min(0.5, drift_score)
            new_score = max(0.0, current_score - penalty)
        else:
            # Natural recovery over time
            recovery = min(0.1, self.recovery_rate * time_elapsed)
            new_score = min(1.0, current_score + recovery)

        # Update state
        self.trust_scores[replica_id] = new_score
        self.last_update[replica_id] = current_time

        return new_score

    def get_trust_scores(self) -> dict[int, float]:
        """Get all trust scores."""
        return self.trust_scores.copy()

    def reset_scores(self):
        """Reset all trust scores."""
        self.trust_scores.clear()
        self.last_update.clear()


class DriftMonitor:
    """Main drift monitoring system."""

    def __init__(self, n_replicas: int, window_size: int = 100):
        """Initialize drift monitor."""
        self.n_replicas = n_replicas
        self.detector = DriftDetector(window_size)
        self.trust_calculator = TrustScoreCalculator()
        self.evidence: dict[int, list[Evidence]] = {}

    def update_replica_behavior(self, replica_id: int, features: BehavioralFeatures,
                              current_time: float):
        """Update behavior for a replica and check for drift."""
        if replica_id >= self.n_replicas:
            return

        # Update features
        self.detector.update_features(replica_id, features)

        # Detect drift
        has_drift, drift_score = self.detector.detect_drift(replica_id)

        # Calculate trust score
        trust_score = self.trust_calculator.calculate_trust_score(
            replica_id, drift_score, current_time
        )

        # Record evidence if drift detected
        if has_drift:
            evidence = Evidence(
                replica=replica_id,
                view=int(current_time),  # Use time as view ID
                type="behavioral_drift",
                details={"drift_score": drift_score, "trust_score": trust_score}
            )
            if replica_id not in self.evidence:
                self.evidence[replica_id] = []
            self.evidence[replica_id].append(evidence)

        return trust_score

    def get_trust_scores(self) -> dict[int, float]:
        """Get current trust scores for all replicas."""
        return self.trust_calculator.get_trust_scores()

    def get_evidence(self, replica_id: int) -> list[Evidence]:
        """Get evidence for a replica."""
        return self.evidence.get(replica_id, [])

    def update_baselines(self):
        """Update baselines for all replicas."""
        for i in range(self.n_replicas):
            self.detector.update_baseline(i)
