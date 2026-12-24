"""Consensus replica state machine implementing safety rules and protocol."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .network import NetworkSimulator
from .drift_types import (
    BehavioralFeatures,
    Block,
    ConsensusMetrics,
    NewView,
    Phase,
    Proposal,
    QuorumCertificate,
    Vote,
)


class VotingLockState(Enum):
    """Voting lock states."""
    UNLOCKED = "unlocked"
    LOCKED_PREPARE = "locked_prepare"
    LOCKED_PRECOMMIT = "locked_precommit"


@dataclass
class Node:
    """Consensus replica state machine."""
    id: int
    node_id: int  # Unique identifier for the replica
    n_replicas: int
    f_faulty: int  # Max faults tolerated

    # Protocol state
    current_view: int = 0
    phase: Phase = Phase.PREPARE
    voting_lock: VotingLockState = VotingLockState.UNLOCKED

    # Block tracking
    committed_blocks: list[Block] = field(default_factory=list)
    view_changes: int = 0
    safety_violations: int = 0

    # Weighted QC tracking
    last_prepare_qc: QuorumCertificate | None = None
    last_precommit_qc: QuorumCertificate | None = None
    last_commit_qc: QuorumCertificate | None = None

    # Trust and weights
    trust_score: float = 1.0
    voting_weight: float = 1.0

    # Behavioral features for drift detection
    features: BehavioralFeatures = field(default_factory=lambda: BehavioralFeatures(
        vote_latency=[],
        selective_omission=0.0,
        late_vote_ratio=0.0,
        view_change_rate=0.0,
        invalid_message_rate=0.0,
        feature_window=50
    ))
    # Track vote latencies for drift detection
    _vote_latencies: list[float] = field(default_factory=list, repr=False)
    # Track epoch count for feature calculations
    epochs_completed: int = 0

    # Metrics
    metrics: ConsensusMetrics = field(default_factory=ConsensusMetrics)
    epoch_counter: int = 0

    def prepare_phase(self, block: Block, network: NetworkSimulator,
                     trust_calc) -> Proposal | None:
        """Execute prepare phase."""
        # Set voting lock if unlocked
        if self.voting_lock == VotingLockState.UNLOCKED:
            self.voting_lock = VotingLockState.LOCKED_PREPARE

        # Create proposal
        proposal = Proposal(block=block, replica=self.node_id)
        if not proposal.verify():
            raise ValueError("Failed to verify proposal signature")

        # Broadcast vote
        network.send_message(
            "proposal", proposal,
            source=self.node_id,
            destination=None  # broadcast
        )

        return proposal

    def precommit_phase(self, proposal: Proposal,
                       network: NetworkSimulator) -> Vote | None:
        """Execute precommit phase."""
        # Check voting lock
        if self.voting_lock == VotingLockState.LOCKED_PREPARE:
            # Verify proposal
            if not proposal.verify():
                # Check for equivocation
                self._check_equivocation(proposal)

            # Acquire precommit lock
            if self.voting_lock == VotingLockState.UNLOCKED:
                self.voting_lock = VotingLockState.LOCKED_PRECOMMIT

            # Create vote
            vote = Vote(
                block_hash=proposal.block.hash,
                phase=Phase.PRECOMMIT,
                view=self.current_view,
                replica=self.node_id
            )
            if not vote.verify():
                raise ValueError("Failed to verify vote signature")

            # Broadcast vote
            network.send_message(
                "vote", vote,
                source=self.node_id,
                destination=None  # broadcast
            )

            return vote

        return None

    def commit_phase(self, vote: Vote, network: NetworkSimulator,
                    trust_calc) -> bool:
        """Execute commit phase."""
        # Check if we have quorum
        # ... simplified commit logic

        # Verify vote is valid
        if not vote.verify():
            return False

        # Check that we have a quorum
        if self._check_quorum(vote):
            # Commit the block
            self.metrics.blocks_committed += 1

            # Release lock
            self.voting_lock = VotingLockState.UNLOCKED

            # Record latency
            commit_latency = self.metrics.total_latency / max(
                1, self.metrics.blocks_committed
            )
            self.metrics.add_commit(commit_latency)

            return True

        return False

    def _check_quorum(self, vote: Vote) -> bool:
        """Check if we have quorum for commit."""
        # Count votes from replicas with sufficient weight
        # ... simplified
        return True

    def _check_equivocation(self, proposal: Proposal):
        """Check for equivocation (duplicate votes)."""
        # In a real implementation, check for conflicting proposals/views

    def change_view(self, new_proposer: int, network: NetworkSimulator) -> NewView:
        """Execute view change."""
        # Create NewView
        last_qc = self.last_precommit_qc or self.last_prepare_qc
        if last_qc is None:
            # No QC, create first view
            last_qc = QuorumCertificate(
                block_hash=bytes(32),  # genesis
                phase=Phase.PREPARE,
                view=0,
                votes=[],
                signatures=[]
            )

        new_view = NewView(
            view=self.current_view + 1,
            proposer=new_proposer,
            last_qc=last_qc
        )
        if not new_view.verify():
            raise ValueError("Failed to verify NewView signature")

        # Broadcast NewView
        network.send_message(
            "new_view", new_view,
            source=self.node_id,
            destination=None  # broadcast
        )

        # Update state
        self.current_view = new_view.view
        self.view_changes += 1

        return new_view

    def propose_block(self, payload: bytes, network: NetworkSimulator,
                     trust_calc) -> Proposal | None:
        """Propose a new block."""
        # Create new block
        parent_hash = self._get_last_block_hash()
        last_height = len(self.committed_blocks)

        new_block = Block(
            height=last_height + 1,
            view=self.current_view,
            proposer=self.node_id,
            parent_hash=parent_hash,
            payload=payload
        )

        # Execute prepare phase
        proposal = self.prepare_phase(new_block, network, trust_calc)

        if proposal:
            # Execute precommit phase
            vote = self.precommit_phase(proposal, network)
            if vote:
                # Try commit phase
                committed = self.commit_phase(vote, network, trust_calc)
                if committed:
                    self.committed_blocks.append(new_block)
                    # Record latency for drift detection
                    if self.metrics.avg_latency > 0:
                        self._vote_latencies.append(self.metrics.avg_latency)
                        self.features.add_vote_latency(self.metrics.avg_latency)
                        # Update selective omission rate based on dropped votes
                        if self.view_changes > 0:
                            self.features.selective_omission = min(1.0,
                                (self.view_changes + 1) / (self.epochs_completed + 10))
                    self.epochs_completed += 1
                    return proposal

        return None

    def _get_last_block_hash(self) -> bytes:
        """Get hash of last committed block."""
        if not self.committed_blocks:
            return bytes(32)  # genesis hash
        return self.committed_blocks[-1].hash

    def update_trust(self, trust_score: float):
        """Update trust score."""
        self.trust_score = trust_score
        self.metrics.view_changes += 1

    def record_safety_violation(self):
        """Record a safety violation."""
        self.safety_violations += 1
        self.metrics.safety_violations += 1

    def to_dict(self) -> dict[str, Any]:
        """Serialize node state."""
        return {
            "id": self.id,
            "node_id": self.node_id,
            "current_view": self.current_view,
            "phase": self.phase.value,
            "voting_lock": self.voting_lock.value,
            "trust_score": self.trust_score,
            "voting_weight": self.voting_weight,
            "view_changes": self.view_changes,
            "safety_violations": self.safety_violations
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Node":
        """Deserialize node state."""
        node = cls(
            id=data["id"],
            node_id=data["node_id"],
            n_replicas=1,  # Will be set externally
            f_faulty=1  # Will be set externally
        )
        node.current_view = data.get("current_view", 0)
        node.phase = Phase(data.get("phase", "prepare"))
        node.voting_lock = VotingLockState(data.get("voting_lock", "unlocked"))
        node.trust_score = data.get("trust_score", 1.0)
        return node
