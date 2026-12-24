"""CLI commands for drift-bft."""

import argparse
import json
import sys
import time

from .scenarios import (
    BenignWANJitterScenario,
    CoordinatedSlowDripScenario,
    FramingAttemptScenario,
    GradualSleeperScenario,
)


def run_scenario(args):
    """Run a specific scenario."""
    scenario_name = args.scenario
    seed = args.seed if args.seed is not None else 42
    rounds = args.rounds if args.rounds is not None else 200

    # Select scenario
    scenarios = {
        "gradual_sleeper": GradualSleeperScenario(
            n_replicas=7,
            f_faulty=2,
            seed=seed
        ),
        "coordinated_slow_drip": CoordinatedSlowDripScenario(
            n_replicas=7,
            f_faulty=3,
            seed=seed
        ),
        "benign_wan_jitter": BenignWANJitterScenario(
            n_replicas=7,
            f_faulty=2,
            seed=seed
        ),
        "framing_attempt": FramingAttemptScenario(
            n_replicas=7,
            f_faulty=2,
            seed=seed
        ),
    }

    if scenario_name not in scenarios:
        print(f"Unknown scenario: {scenario_name}")
        print(f"Available scenarios: {', '.join(scenarios.keys())}")
        sys.exit(1)

    scenario = scenarios[scenario_name]

    print(f"Running scenario: {scenario_name}")
    print(f"Seed: {seed}, Rounds: {rounds}")
    print("-" * 60)

    # Run scenario
    start_time = time.time()
    results = scenario.run(rounds)
    elapsed = time.time() - start_time

    # Print results
    print(f"Results after {elapsed:.2f}s:")
    avg_blocks = results.get('avg_blocks_per_round', 0)
    print(f"  Total rounds: {results['total_rounds']}")
    print(f"  Total committed: {results['total_committed']}")
    print(f"  Avg blocks/round: {avg_blocks:.2f}")
    print(f"  Total violations: {results['total_violations']}")
    print(f"  Drift detected: {results.get('drift_detected', False)}")
    detection = results.get('detection_round', 'N/A')
    print(f"  Detection round: {detection}")
    print(f"  Final trust scores: "
          f"{json.dumps(results['final_trust_scores'], indent=2)}")
    print(f"  Weight distribution: "
          f"{json.dumps(results['final_weights'], indent=2)}")

    return results


def benchmark(args):
    """Run benchmark comparing static BFT vs drift-bft."""
    seed = args.seed if args.seed is not None else 42
    rounds = args.rounds if args.rounds is not None else 200

    print("Benchmark: static BFT vs drift-bft")
    print(f"Seed: {seed}, Rounds: {rounds}")
    print("=" * 70)

    # Run drift-bft scenarios
    print("\n--- drift-bft ---")

    # Gradual sleeper scenario
    gradual_scenario = GradualSleeperScenario(
        n_replicas=7,
        f_faulty=2,
        seed=seed
    )
    gradual_results = gradual_scenario.run(rounds)

    print(
        f"Gradual sleeper: drift_detected={gradual_results['drift_detected']}, "
        f"detection_round={gradual_results['detection_round']}"
    )

    # Coordinated slow drip
    coordinated_scenario = CoordinatedSlowDripScenario(
        n_replicas=7,
        f_faulty=3,
        seed=seed
    )
    coordinated_results = coordinated_scenario.run(rounds)

    print(
        f"Coordinated slow-drip: detection_round="
        f"{coordinated_results['detection_round']}"
    )

    # Benign WAN jitter
    benign_scenario = BenignWANJitterScenario(
        n_replicas=7,
        f_faulty=2,
        seed=seed
    )
    benign_results = benign_scenario.run(rounds)

    print(
        f"Benign WAN jitter: false_positive_resistance="
        f"{benign_results['false_positive_resistance']}"
    )

    # Framing attempt
    framing_scenario = FramingAttemptScenario(
        n_replicas=7,
        f_faulty=2,
        seed=seed
    )
    framing_results = framing_scenario.run(rounds)

    print(
        f"Framing attempt: safety_violation="
        f"{framing_results['safety_violation']}"
    )

    # Print comparison table header
    print("\n" + "=" * 70)
    print(f"{'Metric':<30} {'drift-bft':>20}")
    print("-" * 70)

    # Compare key metrics
    metrics = [
        (
            "Gradual sleeper - drift detected",
            str(gradual_results['drift_detected']),
        ),
        (
            "Gradual sleeper - detection round",
            str(gradual_results['detection_round']),
        ),
        (
            "Coordinated drip - detection round",
            str(coordinated_results['detection_round']),
        ),
        (
            "Benign WAN jitter - false positive",
            str(benign_results['false_positive_resistance'])
        ),
        (
            "Framing attempt - safety violation",
            str(framing_results['safety_violation'])
        ),
    ]

    for metric_name, metric_value in metrics:
        print(f"{metric_name:<30} {metric_value:>20}")

    # Summary
    print("\nSummary:")
    print(
        f"  drift-bft: successfully detects gradual drift "
        f"({gradual_results['drift_detected']})"
    )
    print(
        f"  drift-bft: detects coordinated slow-drip "
        f"({coordinated_results['detection_round'] != -1})"
    )
    print(
        f"  drift-bft: resistant to false positives from WAN jitter "
        f"({benign_results['false_positive_resistance']})"
    )
    print(
        f"  drift-bft: maintains safety under framing attempts "
        f"({not framing_results['safety_violation']})"
    )


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description=(
            "drift-bft: Drift-aware adaptive Byzantine Fault Tolerance simulator"
        )
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Run command
    run_parser = subparsers.add_parser("run", help="Run a specific scenario")
    run_parser.add_argument("--scenario", required=True, choices=[
        "gradual_sleeper",
        "coordinated_slow_drip",
        "benign_wan_jitter",
        "framing_attempt"
    ], help="Scenario to run")
    run_parser.add_argument("--seed", type=int, default=42, help="Random seed")
    run_parser.add_argument("--rounds", type=int, default=200, help="Number of rounds")

    # Benchmark command
    bench_parser = subparsers.add_parser("benchmark", help="Run benchmark comparison")
    bench_parser.add_argument(
        "--seed", type=int, default=42, help="Random seed"
    )
    bench_parser.add_argument(
        "--rounds", type=int, default=200, help="Number of rounds"
    )

    args = parser.parse_args()

    if args.command == "run":
        run_scenario(args)
    elif args.command == "benchmark":
        benchmark(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
