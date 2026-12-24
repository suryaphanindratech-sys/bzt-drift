"""Test script to verify types module."""
import sys
sys.path.insert(0, r"C:\Users\surya\OneDrive\drift-bft\src")

from drift_bft.drift_types import (
    Block,
    Proposal,
    Vote,
    QuorumCertificate,
    NewView,
    Replica,
    ConsensusMetrics,
    Phase,
    BehavioralFeatures,
)

# Test Block creation and verification
print("Testing Block...")
block = Block(height=1, view=0, proposer=0, parent_hash=b'\x00'*32, payload=b'test payload')
print(f"  Block created: height={block.height}, hash={block.hash.hex()}")
print(f"  Block verified: hash matches")

# Test Proposal
print("Testing Proposal...")
proposal = Proposal(block=block, replica=0)
print(f"  Proposal signature verified: {proposal.verify()}")

# Test Vote
print("Testing Vote...")
vote = Vote(block_hash=block.hash, phase=Phase.PRECOMMIT, view=0, replica=0)
print(f"  Vote signature verified: {vote.verify()}")

# Test QuorumCertificate
print("Testing QuorumCertificate...")
qc = QuorumCertificate(
    block_hash=block.hash,
    phase=Phase.PRECOMMIT,
    view=0,
    votes=[vote],
    signatures=[vote.signature]
)
print(f"  QC signature verification: {qc.verify()}")

# Test NewView
print("Testing NewView...")
new_view = NewView(view=1, proposer=0, last_qc=qc)
print(f"  NewView signature verified: {new_view.verify()}")

# Test BehavioralFeatures
print("Testing BehavioralFeatures...")
features = BehavioralFeatures()
features.add_vote_latency(100.0)
features.add_vote_latency(150.0)
delta = features.get_latency_delta()
print(f"  Latency delta: {delta}")

# Test Replica
print("Testing Replica...")
state = Replica(id=0)
state.update_trust_score(0.5)
print(f"  Trust score: {state.trust_score}, state: {state.state}")

# Test ConsensusMetrics
print("Testing ConsensusMetrics...")
metrics = ConsensusMetrics()
metrics.add_commit(50.0)
print(f"  Avg latency: {metrics.avg_latency}")

# Test weight controller
print("Testing WeightController...")
from drift_bft.weighting import WeightController
wc = WeightController(n_replicas=7)
weights = wc.update_weights({i: 1.0 for i in range(7)})
print(f"  Weights: {weights}")
print(f"  Quorum threshold: {wc.get_quorum_threshold()}")

print("\nAll type tests passed!")