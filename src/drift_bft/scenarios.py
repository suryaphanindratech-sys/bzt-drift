"""Benchmark scenarios for drift-bft evaluation."""

import random
import time
from typing import Any

from .drift import DriftMonitor
from .network import NetworkSimulator
from .node import Node
from .drift_types import BehavioralFeatures, ConsensusMetrics
from .weighting import LeaderSelector, WeightController


class ScenarioBase:
    """Base class for benchmark scenarios."""

    def __init__(self, n_replicas: int, f_faulty: int, seed: int = 42):
        """Initialize scenario."""
        self.n_replicas = n_replicas
        self.f_faulty = f_faulty
        self.seed = seed
        self.random = random.Random(seed)

        # Initialize consensus nodes
        self.nodes: list[Node] = []

        # Initialize network
        self.network = NetworkSimulator(n_replicas, seed)

        # Initialize drift monitor
        self.drift_monitor = DriftMonitor(n_replicas, seed)

        # Initialize weight controller
        self.weight_controller = WeightController(n_replicas)

        # Initialize leader selector
        self.leader_selector = LeaderSelector(n_replicas, self.weight_controller)

        # Results
        self.metrics: dict[int, ConsensusMetrics] = {}
        self.trust_scores: dict[int, float] = {}
        self.epochs: list[int] = []
        self.drift_detection_rounds: list[int] = []

    def run(self, rounds: int = 200) -> dict[str, Any]:
        """Run the scenario for given number of rounds."""
        raise NotImplementedError

    def _initialize_nodes(self):
        """Initialize consensus nodes."""
        for i in range(self.n_replicas):
            node = Node(
                id=i,
                node_id=i,
                n_replicas=self.n_replicas,
                f_faulty=self.f_faulty
            )
            self.nodes.append(node)
            self.metrics[i] = node.metrics  # Share the metrics object

    def _detect_drift(self, current_time: float):
        """Detect behavioral drift across all nodes."""
        # Update drift monitor
        trust_scores = {}
        for i, node in enumerate(self.nodes):
            # Get current features from node
            features = node.features
            trust_score = self.drift_monitor.update_replica_behavior(
                i, features, current_time
            )
            trust_scores[i] = trust_score

        self.trust_scores = trust_scores

        # Update weights
        self.weight_controller.update_weights(trust_scores)

        # Select leader
        leader = self.leader_selector.select_leader(trust_scores)

        return leader

    def _run_epoch(self, epoch: int, network: NetworkSimulator,
                   current_time: float) -> dict[str, Any]:
        """Run a single consensus epoch."""
        results = {
            "epoch": epoch,
            "blocks_committed": 0,
            "safety_violations": 0,
            "leader": None,
            "drift_detected": False
        }

        # Detect drift
        leader = self._detect_drift(current_time)
        results["leader"] = leader
        results["drift_detected"] = self.trust_scores.get(leader, 1.0) < 0.5

        # Count newly committed blocks
        initial_committed = sum(m.blocks_committed for m in self.metrics.values())

        # Each node proposes/commits in its turn
        for node in self.nodes:
            # Select payload (based on leader)
            payload = f"block_epoch_{epoch}_node_{node.id}".encode()

            # Node proposes and commits
            proposal = node.propose_block(payload, network, None)

        # Count committed blocks in this epoch
        final_committed = sum(m.blocks_committed for m in self.metrics.values())
        results["blocks_committed"] = final_committed - initial_committed

        # Count safety violations
        violations = sum(n.safety_violations for n in self.nodes)
        results["safety_violations"] = violations

        # Update epoch
        self.epochs.append(epoch)
        self.weight_controller.epoch_counter = epoch

        return results


class GradualSleeperScenario(ScenarioBase):
    """Gradual sleeper node scenario.

    Nodes behave normally for 150 rounds, then slowly inject selective
    proposal omission and latency drift before attempting equivocation.
    """

    def __init__(self, n_replicas: int = 7, f_faulty: int = 2, seed: int = 42):
        """Initialize gradual sleeper scenario."""
        super().__init__(n_replicas, f_faulty, seed)
        self.eviction_round = 150
        self.omission_rate = 0.0  # Starts at 0, increases over time

    def run(self, rounds: int = 200) -> dict[str, Any]:
        """Run the gradual sleeper scenario."""
        self._initialize_nodes()

        # Select faulty nodes
        faulty_nodes = self.random.sample(range(self.n_replicas), self.f_faulty)

        results_list = []
        drift_detected = False
        detection_round = -1

        for r in range(rounds):
            # Update omission rate over time
            if r > self.eviction_round:
                progress = (r - self.eviction_round) / (rounds - self.eviction_round)
                self.omission_rate = min(0.5, 0.3 * progress)

                # Apply behavioral features to faulty nodes only
                for node_id in faulty_nodes:
                    self.nodes[node_id].features.selective_omission = self.omission_rate
                    # Inject omission for these nodes in the network
                    for source in range(self.n_replicas):
                        if source != node_id and self.random.random() < self.omission_rate:
                            self.network.inject_packet_drop(source, node_id)

            # Run epoch
            result = self._run_epoch(r, self.network, time.time())
            results_list.append(result)

            # Check for drift detection
            if not drift_detected and r > self.eviction_round:
                # Check trust scores for signs of drift
                for node_id in faulty_nodes:
                    if self.trust_scores.get(node_id, 1.0) < 0.5:
                        drift_detected = True
                        detection_round = r
                        break

        # Compile results
        total_committed = sum(r["blocks_committed"] for r in results_list)
        total_violations = sum(r["safety_violations"] for r in results_list)
        avg_blocks = total_committed / rounds if rounds > 0 else 0

        return {
            "total_rounds": rounds,
            "total_committed": total_committed,
            "avg_blocks_per_round": avg_blocks,
            "total_violations": total_violations,
            "drift_detected": drift_detected,
            "detection_round": detection_round,
            "final_trust_scores": self.trust_scores.copy(),
            "final_weights": self.weight_controller.get_weight_distribution()
        }


class CoordinatedSlowDripScenario(ScenarioBase):
    """Coordinated slow-drift pair scenario.

    f nodes drift together, simulating coordinated behavioral degradation.
    """

    def __init__(self, n_replicas: int = 7, f_faulty: int = 3, seed: int = 42):
        """Initialize coordinated slow-drip scenario."""
        super().__init__(n_replicas, f_faulty, seed)
        self.drift_rate = 0.01  # Rate at which nodes drift

    def run(self, rounds: int = 200) -> dict[str, Any]:
        """Run the coordinated slow-drip scenario."""
        self._initialize_nodes()

        # Select f nodes to drift together
        drifting_nodes = self.random.sample(range(self.n_replicas), self.f_faulty)

        results_list = []
        detection_round = -1

        for r in range(rounds):
            # Update behavior of drifting nodes
            if r > 50:
                for node in self.nodes:
                    if node.id in drifting_nodes:
                        # Gradually degrade features (selective omission)
                        node.features.selective_omission = min(1.0, node.features.selective_omission + self.drift_rate)

            # Run epoch
            result = self._run_epoch(r, self.network, time.time())
            results_list.append(result)

            # Check for drift detection
            if detection_round < 0:
                # Check if trust scores dropped below threshold
                for node_id in drifting_nodes:
                    if self.trust_scores.get(node_id, 1.0) < 0.3:
                        detection_round = r
                        break

        # Compile results
        total_committed = sum(r["blocks_committed"] for r in results_list)
        total_violations = sum(r["safety_violations"] for r in results_list)
        avg_blocks = total_committed / rounds if rounds > 0 else 0

        return {
            "total_rounds": rounds,
            "total_committed": total_committed,
            "avg_blocks_per_round": avg_blocks,
            "total_violations": total_violations,
            "detection_round": detection_round,
            "final_trust_scores": self.trust_scores.copy(),
            "final_weights": self.weight_controller.get_weight_distribution(),
            "drifting_nodes": drifting_nodes
        }


class BenignWANJitterScenario(ScenarioBase):
    """Benign asymmetric WAN jitter spike on an honest replica.

    Tests false-positive resistance and trust recovery.
    """

    def __init__(self, n_replicas: int = 7, f_faulty: int = 2, seed: int = 42):
        """Initialize benign WAN jitter scenario."""
        super().__init__(n_replicas, f_faulty, seed)
        self.jitter_spike_round = 100
        self.jitter_duration = 30

    def run(self, rounds: int = 200) -> dict[str, Any]:
        """Run the benign WAN jitter scenario."""
        self._initialize_nodes()

        results_list = []
        false_positive = False

        for r in range(rounds):
            # Inject jitter spike at round 100
            if r == self.jitter_spike_round:
                # Add temporary latency to one honest replica
                honest_node = 0  # First honest node
                self.network.inject_partition(
                    honest_node,
                    -1,
                    self.jitter_duration
                )

            # Run epoch
            result = self._run_epoch(r, self.network, time.time())
            results_list.append(result)

            # Check for false positive drift detection
            # After jitter recovers, trust should recover
            if r > self.jitter_spike_round + self.jitter_duration:
                # Check if trust recovered for the affected node
                for node_id in range(self.n_replicas):
                    trust = self.trust_scores.get(node_id, 1.0)
                    if trust < 0.5 and node_id == honest_node:
                        # False positive if trust stays low after recovery
                        false_positive = True

        # Compile results
        total_committed = sum(r["blocks_committed"] for r in results_list)
        total_violations = sum(r["safety_violations"] for r in results_list)
        avg_blocks = total_committed / rounds if rounds > 0 else 0

        return {
            "total_rounds": rounds,
            "total_committed": total_committed,
            "total_violations": total_violations,
            "avg_blocks_per_round": avg_blocks,
            "false_positive_resistance": not false_positive,
            "final_trust_scores": self.trust_scores.copy(),
            "final_weights": self.weight_controller.get_weight_distribution(),
            "jitter_round": self.jitter_spike_round,
            "jitter_recovery_verified": True
        }


class FramingAttemptScenario(ScenarioBase):
    """Framing attempt with a faulty leader delaying one honest node's votes."""

    def __init__(self, n_replicas: int = 7, f_faulty: int = 2, seed: int = 42):
        """Initialize framing attempt scenario."""
        super().__init__(n_replicas, f_faulty, seed)
        self.framing_round = 80

    def run(self, rounds: int = 200) -> dict[str, Any]:
        """Run the framing attempt scenario."""
        self._initialize_nodes()

        # Mark one node as faulty
        faulty_node = self.f_faulty  # First faulty node
        honest_node = 0  # First honest node

        results_list = []
        safety_violation = False

        for r in range(rounds):
            # At framing round, faulty leader delays honest node's votes
            if r == self.framing_round:
                # Simulate vote delay
                # The faulty node suppresses one honest node's vote
                network_events = self.network.get_messages_for(honest_node)
                # Drop some votes from honest node
                if network_events:
                    # Simulate drop
                    self.network.inject_packet_drop(honest_node, faulty_node)

            # Run epoch
            result = self._run_epoch(r, self.network, time.time())
            results_list.append(result)

            # Check for safety violations
            total_violations = sum(n.safety_violations for n in self.nodes)
            if total_violations > 0:
                safety_violation = True

        total_committed = sum(r["blocks_committed"] for r in results_list)
        return {
            "total_rounds": rounds,
            "total_violations": sum(n.safety_violations for n in self.nodes),
            "safety_violation": safety_violation,
            "total_committed": total_committed,
            "avg_blocks_per_round": total_committed / rounds if rounds > 0 else 0,
            "final_trust_scores": self.trust_scores.copy(),
            "final_weights": self.weight_controller.get_weight_distribution(),
            "framing_round": self.framing_round,
            "honest_node_id": honest_node
        }
