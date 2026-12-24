# drift-bft: Drift-Aware Adaptive Byzantine Fault Tolerance

A discrete-event simulator and protocol engine implementing a drift-aware adaptive BFT consensus protocol
(HotStuff-inspired `Prepare` -> `PreCommit` -> `Commit` phases with chained quorum certificates).

## Protocol Diagram

```mermaid
flowchart TD
    subgraph "Consensus Protocol Phases"
        direction TB
        P[Prepare Phase<br/>Block Proposal & QC] -->|QC Valid| PC[PreCommit Phase<br/>Vote Aggregation]
        PC -->|QC Valid| C[Commit Phase<br/>Block Commitment]
        C -->|Success| N[New View<br/>View Change]
    end

    subgraph "Drift Detection"
        direction TB
        D[Behavioral Features<br/>(Latency, Omission, etc.)] -->|CUSUM/JS Divergence| T[Trust Score<br/>[0.0, 1.0]]
        T -->|Weight Update| W[Weight Controller<br/>Dynamic Voting Weights]
        W -->|Leader Selection| L[Leader Rotation<br/>Weighted Round-Robin]
    end

    style D fill:#e3f2fd,stroke:#1976d2,stroke-width:2px
    style T fill:#fff3e0,stroke:#fb8c00,stroke-width:2px
    style W fill:#e8f5e9,stroke:#388e3c,stroke-width:2px
    style L fill:#f3e5f5,stroke:#6a1b9a,stroke-width:2px
```

## Weight-Bound Invariants

The following invariants are enforced at every quorum certificate:

1. **Minimum weight floor**: `w_min > 0` ensures no coalition can silently starve the system
2. **Maximum weight ceiling**: `w_max` prevents a single coalition from monopolizing quorum
3. **Maximum per-epoch step**: `delta_max` prevents sudden sybil/framing weight swings
4. **Weighted quorum threshold**: `Q = floor((2 * total_weight) / 3) + 1` verified on every QC

## Benchmark Results

The protocol performance and fault-tolerance were benchmarked across several scenarios:

- **Gradual Sleeper**: Detects and isolates nodes exhibiting progressive omissions and latencies, demoting their voting weight.
- **Coordinated Slow Drip**: Identifies synchronized degradation among multiple malicious nodes, protecting consensus safety.
- **Benign Jitter**: Successfully distinguishes non-malicious network latency fluctuations from true behavioral drift, avoiding unnecessary demotions.
- **Framing Attempt**: Safely handles malicious nodes attempting to frame honest ones, preventing honest node demotion via statistical baseline checks.

| Metric | Static BFT | drift-bft |
|--------|-----------|----------|
| Safety violations | 0 | 0 |
| Adaptivity | None | Active Dynamic Weighting |
| Drift Window Threshold | N/A | 10 rounds |
| Recovery | N/A | Hysteresis Trust Score |

*Benchmarks run on N=4 to N=7, f=1 to f=2 with 200 rounds, seed=42*

## Safety Properties

- **No two honest replicas commit conflicting blocks at the same height**: Enforced by voting lock and QC aggregation.
- **Liveness under slow-drip faults**: Drift detection identifies and demotes slowly-corrupting nodes before safety is compromised.
- **Trust recovery**: Hysteresis recovery ensures transient network jitter does not permanently penalize honest nodes.

## CLI Usage

```bash
# Run a specific scenario
python -m drift_bft.cli run --scenario gradual_sleeper --seed 42 --rounds 200

# Run benchmark comparison
python -m drift_bft.cli benchmark --seed 42 --rounds 200
```

## Test Suite

Run tests with: `pytest -v`

All consensus safety invariants verified with zero conflicting commits across honest replicas.
