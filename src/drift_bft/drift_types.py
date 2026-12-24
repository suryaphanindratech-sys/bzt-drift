"""Core types and data structures for drift-bft consensus protocol."""

import hashlib
import hmac
import statistics
import struct
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Phase(Enum):
    """Consensus phases."""
    PREPARE = "prepare"
    PRECOMMIT = "precommit"
    COMMIT = "commit"


class ReplicaStateEnum(Enum):
    """Replica operational states."""
    ACTIVE = "active"
    SUSPECTED = "suspected"
    DEMOTED = "demoted"


@dataclass
class Block:
    """Consensus block with header and payload."""
    height: int
    view: int
    proposer: int
    parent_hash: bytes
    payload: bytes
    hash: bytes = field(init=False)

    def __post_init__(self):
        """Compute block hash."""
        content = (
            struct.pack("!I", self.height) +
            struct.pack("!I", self.view) +
            struct.pack("!I", self.proposer) +
            self.parent_hash +
            self.payload
        )
        self.hash = hashlib.sha256(content).digest()

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "height": self.height,
            "view": self.view,
            "proposer": self.proposer,
            "parent_hash": self.parent_hash.hex(),
            "payload": self.payload.hex(),
            "hash": self.hash.hex()
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Block":
        """Create block from dictionary."""
        return cls(
            height=data["height"],
            view=data["view"],
            proposer=data["proposer"],
            parent_hash=bytes.fromhex(data["parent_hash"]),
            payload=bytes.fromhex(data["payload"]),
            hash=bytes.fromhex(data["hash"])
        )


@dataclass
class Proposal:
    """Block proposal message."""
    block: Block
    replica: int
    signature: bytes = field(init=False)

    def __post_init__(self):
        """Compute proposal signature."""
        message = (
            struct.pack("!I", self.block.height) +
            struct.pack("!I", self.block.view) +
            struct.pack("!I", self.block.proposer) +
            self.block.parent_hash +
            self.block.payload
        )
        self.signature = hmac.new(
            get_replica_key(self.replica),
            message,
            hashlib.sha256
        ).digest()

    def verify(self) -> bool:
        """Verify proposal signature."""
        message = (
            struct.pack("!I", self.block.height) +
            struct.pack("!I", self.block.view) +
            struct.pack("!I", self.block.proposer) +
            self.block.parent_hash +
            self.block.payload
        )
        return hmac.compare_digest(
            self.signature,
            hmac.new(
                get_replica_key(self.replica),
                message,
                hashlib.sha256
            ).digest()
        )


@dataclass
class Vote:
    """Vote message for a block at a specific phase."""
    block_hash: bytes
    phase: Phase
    view: int
    replica: int
    signature: bytes = field(init=False)

    def __post_init__(self):
        """Compute vote signature."""
        message = (
            self.block_hash +
            struct.pack("!I", len(self.phase.value)) +
            self.phase.value.encode('utf-8') +
            struct.pack("!I", self.view) +
            struct.pack("!I", self.replica)
        )
        self.signature = hmac.new(
            get_replica_key(self.replica),
            message,
            hashlib.sha256
        ).digest()

    def verify(self) -> bool:
        """Verify vote signature."""
        message = (
            self.block_hash +
            struct.pack("!I", len(self.phase.value)) +
            self.phase.value.encode('utf-8') +
            struct.pack("!I", self.view) +
            struct.pack("!I", self.replica)
        )
        return hmac.compare_digest(
            self.signature,
            hmac.new(
                get_replica_key(self.replica),
                message,
                hashlib.sha256
            ).digest()
        )


@dataclass
class QuorumCertificate:
    """Quorum certificate for a block."""
    block_hash: bytes
    phase: Phase
    view: int
    votes: list[Vote]
    signatures: list[bytes]

    def __post_init__(self):
        """Verify quorum certificate validity."""
        if not self.votes:
            raise ValueError("QC must have at least one vote")

        for vote in self.votes:
            if not vote.verify():
                raise ValueError("Invalid vote in QC")

        if len(self.signatures) != len(self.votes):
            raise ValueError("Mismatched vote and signature counts")

    def get_signers(self) -> set[int]:
        """Get set of replicas that signed this QC."""
        return {vote.replica for vote in self.votes}

    def verify(self) -> bool:
        """Verify all votes in the QC."""
        return all(vote.verify() for vote in self.votes)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "block_hash": self.block_hash.hex(),
            "phase": self.phase.value,
            "view": self.view,
            "votes": [
                {
                    "block_hash": vote.block_hash.hex(),
                    "phase": vote.phase.value,
                    "view": vote.view,
                    "replica": vote.replica,
                    "signature": vote.signature.hex()
                }
                for vote in self.votes
            ],
            "signatures": [sig.hex() for sig in self.signatures]
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QuorumCertificate":
        """Create QC from dictionary."""
        votes = [
            Vote(
                block_hash=bytes.fromhex(v["block_hash"]),
                phase=Phase(v["phase"]),
                view=v["view"],
                replica=v["replica"],
                signature=bytes.fromhex(v["signature"])
            )
            for v in data["votes"]
        ]
        return cls(
            block_hash=bytes.fromhex(data["block_hash"]),
            phase=Phase(data["phase"]),
            view=data["view"],
            votes=votes,
            signatures=[bytes.fromhex(s) for s in data["signatures"]]
        )


@dataclass
class NewView:
    """NewView message for view change."""
    view: int
    proposer: int
    last_qc: QuorumCertificate
    signature: bytes = field(init=False)

    def __post_init__(self):
        """Compute NewView signature."""
        message = (
            struct.pack("!I", self.view) +
            struct.pack("!I", self.proposer) +
            self.last_qc.block_hash +
            struct.pack("!I", len(self.last_qc.phase.value)) +
            self.last_qc.phase.value.encode('utf-8') +
            struct.pack("!I", self.last_qc.view)
        )
        self.signature = hmac.new(
            get_replica_key(self.proposer),
            message,
            hashlib.sha256
        ).digest()

    def verify(self) -> bool:
        """Verify NewView signature."""
        message = (
            struct.pack("!I", self.view) +
            struct.pack("!I", self.proposer) +
            self.last_qc.block_hash +
            struct.pack("!I", len(self.last_qc.phase.value)) +
            self.last_qc.phase.value.encode('utf-8') +
            struct.pack("!I", self.last_qc.view)
        )
        return hmac.compare_digest(
            self.signature,
            hmac.new(
                get_replica_key(self.proposer),
                message,
                hashlib.sha256
            ).digest()
        )


@dataclass
class Evidence:
    """Evidence of misbehavior."""
    replica: int
    view: int
    type: str
    details: dict[str, Any]
    timestamp: float = field(default_factory=lambda: 0.0)


@dataclass
class BehavioralFeatures:
    """Behavioral feature vector for drift detection."""
    vote_latency: list[float] = field(default_factory=list)
    selective_omission: float = 0.0
    late_vote_ratio: float = 0.0
    view_change_rate: float = 0.0
    invalid_message_rate: float = 0.0
    feature_window: int = 100

    def add_vote_latency(self, latency: float):
        """Add vote latency to rolling window."""
        self.vote_latency.append(latency)
        if len(self.vote_latency) > self.feature_window:
            self.vote_latency.pop(0)

    def get_latency_delta(self) -> float:
        """Get delta between recent and historical latency."""
        if len(self.vote_latency) < 2:
            return 0.0
        recent = self.vote_latency[-10:]
        historical = self.vote_latency[:-10]
        if not historical:
            return 0.0
        return statistics.mean(recent) - statistics.mean(historical)

    def to_vector(self) -> list[float]:
        """Convert to feature vector."""
        return [
            self.get_latency_delta(),
            self.selective_omission,
            self.late_vote_ratio,
            self.view_change_rate,
            self.invalid_message_rate
        ]


@dataclass
class Replica:
    """Replica operational state."""
    id: int
    state: ReplicaStateEnum = ReplicaStateEnum.ACTIVE
    trust_score: float = 1.0
    weight: float = 1.0
    features: BehavioralFeatures = field(default_factory=BehavioralFeatures)
    last_vote_time: float = 0.0
    committed_blocks: set[int] = field(default_factory=set)

    def update_trust_score(self, new_score: float):
        """Update trust score with hysteresis."""
        self.trust_score = max(0.0, min(1.0, new_score))
        if self.trust_score < 0.3:
            self.state = ReplicaStateEnum.SUSPECTED
        elif self.trust_score < 0.1:
            self.state = ReplicaStateEnum.DEMOTED
        else:
            self.state = ReplicaStateEnum.ACTIVE


@dataclass
class ConsensusMetrics:
    """Consensus performance metrics."""
    blocks_committed: int = 0
    total_latency: float = 0.0
    safety_violations: int = 0
    view_changes: int = 0
    false_demotions: int = 0

    def add_commit(self, latency: float):
        """Record a commit with latency."""
        self.blocks_committed += 1
        self.total_latency += latency

    @property
    def avg_latency(self) -> float:
        """Average commit latency."""
        if self.blocks_committed == 0:
            return 0.0
        return self.total_latency / self.blocks_committed


# Replica authentication keys
_REPLICA_KEYS: dict[int, bytes] = {}

def get_replica_key(replica_id: int) -> bytes:
    """Get deterministic HMAC key for a replica."""
    if replica_id not in _REPLICA_KEYS:
        # Derive key from replica ID using HKDF-like construction
        seed = f"drift-bft-replica-{replica_id:03d}".encode()
        _REPLICA_KEYS[replica_id] = hashlib.sha256(seed).digest()
    return _REPLICA_KEYS[replica_id]
