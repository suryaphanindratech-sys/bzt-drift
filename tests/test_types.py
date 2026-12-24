"""Unit tests for core drift-bft types."""

from drift_bft.drift_types import (
    BehavioralFeatures,
    Block,
    ConsensusMetrics,
    NewView,
    Phase,
    Proposal,
    QuorumCertificate,
    Replica,
    Vote,
)
from drift_bft.weighting import WeightController


def test_block_creation_and_hashing():
    block = Block(height=1, view=0, proposer=0, parent_hash=b"\x00" * 32, payload=b"test payload")
    assert block.height == 1
    assert block.view == 0
    assert len(block.hash) == 32


def test_proposal_signature():
    block = Block(height=1, view=0, proposer=0, parent_hash=b"\x00" * 32, payload=b"test payload")
    proposal = Proposal(block=block, replica=0)
    assert proposal.verify() is True


def test_vote_signature():
    block = Block(height=1, view=0, proposer=0, parent_hash=b"\x00" * 32, payload=b"test payload")
    vote = Vote(block_hash=block.hash, phase=Phase.PRECOMMIT, view=0, replica=0)
    assert vote.verify() is True


def test_quorum_certificate():
    block = Block(height=1, view=0, proposer=0, parent_hash=b"\x00" * 32, payload=b"test payload")
    vote = Vote(block_hash=block.hash, phase=Phase.PRECOMMIT, view=0, replica=0)
    qc = QuorumCertificate(
        block_hash=block.hash,
        phase=Phase.PRECOMMIT,
        view=0,
        votes=[vote],
        signatures=[vote.signature],
    )
    assert qc.verify() is True


def test_new_view_signature():
    block = Block(height=1, view=0, proposer=0, parent_hash=b"\x00" * 32, payload=b"test payload")
    vote = Vote(block_hash=block.hash, phase=Phase.PRECOMMIT, view=0, replica=0)
    qc = QuorumCertificate(
        block_hash=block.hash,
        phase=Phase.PRECOMMIT,
        view=0,
        votes=[vote],
        signatures=[vote.signature],
    )
    new_view = NewView(view=1, proposer=0, last_qc=qc)
    assert new_view.verify() is True


def test_behavioral_features():
    features = BehavioralFeatures()
    features.add_vote_latency(100.0)
    features.add_vote_latency(150.0)
    delta = features.get_latency_delta()
    assert isinstance(delta, float)


def test_replica_state():
    state = Replica(id=0)
    state.update_trust_score(0.5)
    assert state.trust_score == 0.5


def test_consensus_metrics():
    metrics = ConsensusMetrics()
    metrics.add_commit(50.0)
    assert metrics.avg_latency == 50.0


def test_weight_controller():
    wc = WeightController(n_replicas=7)
    weights = wc.update_weights({i: 1.0 for i in range(7)})
    assert len(weights) == 7
    assert wc.get_quorum_threshold() > 0
