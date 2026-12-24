"""Dynamic weight controller for drift-bft."""

import math
import random


class WeightController:
    """Dynamic weight controller with safety bounds."""

    def __init__(self, n_replicas: int, w_min: float = 0.1, w_max: float = 3.0,
                 delta_max: float = 0.5):
        """Initialize weight controller."""
        self.n_replicas = n_replicas
        self.w_min = w_min  # Minimum weight per replica
        self.w_max = w_max  # Maximum weight per replica
        self.delta_max = delta_max  # Maximum weight change per epoch

        # Current weights
        self.weights: dict[int, float] = {i: 1.0 for i in range(n_replicas)}

        # Weight history for analysis
        self.weight_history: dict[int, list[float]] = {
            i: [1.0] for i in range(n_replicas)
        }

    def update_weights(self, trust_scores: dict[int, float]) -> dict[int, float]:
        """Update weights based on trust scores with safety bounds."""
        new_weights = {}

        # Calculate target weights
        for replica_id, trust_score in trust_scores.items():
            # Map trust score [0, 1] to weight range [w_min, w_max]
            target_weight = self.w_min + (self.w_max - self.w_min) * trust_score

            # Apply maximum delta constraint
            current_weight = self.weights.get(replica_id, 1.0)
            weight_change = target_weight - current_weight
            max_change = self.delta_max

            if weight_change > max_change:
                new_weight = current_weight + max_change
            elif weight_change < -max_change:
                new_weight = current_weight - max_change
            else:
                new_weight = target_weight

            # Apply bounds
            new_weights[replica_id] = max(self.w_min, min(self.w_max, new_weight))

        # Update weights
        self.weights.update(new_weights)

        # Record history
        for replica_id in range(self.n_replicas):
            if replica_id not in self.weight_history:
                self.weight_history[replica_id] = []
            self.weight_history[replica_id].append(self.weights[replica_id])

        return self.weights.copy()

    def get_quorum_threshold(self) -> int:
        """Calculate weighted quorum threshold Q = floor((2 * total_weight) / 3) + 1."""
        total_weight = sum(self.weights.values())
        return math.floor((2 * total_weight) / 3) + 1

    def get_leader_weights(self) -> list[tuple[int, float]]:
        """Get weights sorted by leader rotation priority."""
        sorted_weights = sorted(self.weights.items(), key=lambda x: x[1], reverse=True)
        return sorted_weights

    def get_weight_distribution(self) -> dict[str, float]:
        """Get weight distribution statistics."""
        weights = list(self.weights.values())
        return {
            "min": min(weights),
            "max": max(weights),
            "mean": sum(weights) / len(weights),
            "std": math.sqrt(
                sum(
                    (w - sum(weights) / len(weights)) ** 2
                    for w in weights
                ) / len(weights)
            )
        }

    def verify_safety_invariants(self) -> list[str]:
        """Verify safety invariants for current weights."""
        violations = []

        # Check minimum weight
        for replica_id, weight in self.weights.items():
            if weight < self.w_min:
                violations.append(
                    f"Replica {replica_id} weight {weight} < w_min {self.w_min}"
                )

        # Check maximum weight
        for replica_id, weight in self.weights.items():
            if weight > self.w_max:
                violations.append(
                    f"Replica {replica_id} weight {weight} > w_max {self.w_max}"
                )

        # Check delta constraint
        for replica_id in range(self.n_replicas):
            if len(self.weight_history[replica_id]) >= 2:
                last_weight = self.weight_history[replica_id][-2]
                current_weight = self.weight_history[replica_id][-1]
                delta = abs(current_weight - last_weight)
                if delta > self.delta_max:
                    violations.append(
                        f"Replica {replica_id} delta {delta} > delta_max "
                        f"{self.delta_max}"
                    )

        # Check quorum threshold
        q = self.get_quorum_threshold()
        total_weight = sum(self.weights.values())
        if q > total_weight:
            violations.append(f"Quorum threshold {q} > total weight {total_weight}")

        return violations

    def get_weight_history(self, replica_id: int) -> list[float]:
        """Get weight history for a replica."""
        return self.weight_history.get(replica_id, [])

    def reset_weights(self):
        """Reset all weights to default."""
        self.weights = {i: 1.0 for i in range(self.n_replicas)}
        self.weight_history = {i: [1.0] for i in range(self.n_replicas)}


class LeaderSelector:
    """Leader selection with weighted round-robin."""

    def __init__(self, n_replicas: int, weight_controller: WeightController):
        """Initialize leader selector."""
        self.n_replicas = n_replicas
        self.weight_controller = weight_controller
        self.current_leader = 0
        self.leader_rotation_count = 0

    def select_leader(self, trust_scores: dict[int, float]) -> int:
        """Select next leader based on weighted round-robin."""
        # Update weights
        self.weight_controller.update_weights(trust_scores)

        # Get weighted leader list
        leader_weights = self.weight_controller.get_leader_weights()

        # Skip demoted replicas
        eligible_leaders = [(rid, w) for rid, w in leader_weights
                          if trust_scores.get(rid, 0) > 0.1]

        if not eligible_leaders:
            # Fallback to round-robin if no eligible leaders
            self.current_leader = (self.current_leader + 1) % self.n_replicas
            return self.current_leader

        # Weighted selection
        total_weight = sum(w for _, w in eligible_leaders)
        r = random.uniform(0, total_weight)

        cumulative = 0
        for replica_id, weight in eligible_leaders:
            cumulative += weight
            if r <= cumulative:
                self.current_leader = replica_id
                self.leader_rotation_count += 1
                return replica_id

        # Fallback
        self.current_leader = (self.current_leader + 1) % self.n_replicas
        return self.current_leader

    def get_leader_rotation_stats(self) -> dict[str, int]:
        """Get leader rotation statistics."""
        return {
            "total_rotations": self.leader_rotation_count,
            "current_leader": self.current_leader
        }
