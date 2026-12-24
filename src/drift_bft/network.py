"""Discrete-event network simulator for drift-bft."""

import heapq
import math
import random
from dataclasses import dataclass
from typing import Any


@dataclass
class NetworkEvent:
    """Network event for discrete-event simulation."""
    timestamp: float
    event_type: str
    payload: Any
    source: int
    destination: int | None = None
    is_delivered: bool = False

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, NetworkEvent):
            return NotImplemented
        return self.timestamp < other.timestamp


@dataclass
class NetworkLink:
    """Network link between two replicas."""
    source: int
    destination: int
    base_latency: float  # milliseconds
    jitter_std: float  # milliseconds
    drop_probability: float = 0.0
    partition_probability: float = 0.0
    current_partition: bool = False


class NetworkSimulator:
    """Discrete-event network simulator."""

    def __init__(self, n_replicas: int, seed: int = 42):
        """Initialize network simulator."""
        self.n_replicas = n_replicas
        self.seed = seed
        self.random = random.Random(seed)

        # Event queue (min-heap)
        self.event_queue: list[NetworkEvent] = []
        self.current_time = 0.0

        # Network state
        self.links: dict[tuple[int, int], NetworkLink] = {}
        self.delivered_events: dict[int, list[NetworkEvent]] = {}
        self.pending_acks: dict[int, set[int]] = {}

        # Statistics
        self.dropped_messages = 0
        self.partitioned_messages = 0

        # Initialize default links
        self._initialize_links()

    def _initialize_links(self):
        """Initialize network links with log-normal latency."""
        for i in range(self.n_replicas):
            for j in range(self.n_replicas):
                if i != j:
                    # Base latency: 10-100ms with log-normal distribution
                    base_latency = self.random.lognormvariate(
                        math.log(20),  # mean log
                        0.5  # std dev log
                    )

                    # Jitter: 5-20ms
                    jitter_std = self.random.uniform(5, 20)

                    # Random drop probability (0-5%)
                    drop_prob = self.random.uniform(0, 0.05)

                    # Random partition probability (0-1%)
                    partition_prob = self.random.uniform(0, 0.01)

                    link = NetworkLink(
                        source=i,
                        destination=j,
                        base_latency=base_latency,
                        jitter_std=jitter_std,
                        drop_probability=drop_prob,
                        partition_probability=partition_prob
                    )
                    self.links[(i, j)] = link

    def send_message(
        self, event_type: str, payload: Any, source: int, destination: int | None = None
    ):
        """Send a message through the network."""
        if destination is not None and destination >= self.n_replicas:
            raise ValueError(f"Invalid destination replica: {destination}")

        # Check if link is partitioned
        if destination is not None:
            link = self.links.get((source, destination))
            if link and link.current_partition:
                self.partitioned_messages += 1
                return False

        # Simulate message drop
        link_key = (source, destination)
        if (
            destination is not None
            and self.random.random()
            < self.links[link_key].drop_probability
        ):
            self.dropped_messages += 1
            return False

        # Calculate delivery time
        delivery_time = self.current_time
        if destination is not None:
            link = self.links[(source, destination)]
            # Add jitter
            jitter = self.random.gauss(0, link.jitter_std)
            delivery_time += link.base_latency + jitter
            delivery_time = max(delivery_time, self.current_time)

        # Create event
        event = NetworkEvent(
            timestamp=delivery_time,
            event_type=event_type,
            payload=payload,
            source=source,
            destination=destination
        )

        # Add to event queue
        heapq.heappush(self.event_queue, event)

        return True

    def step(self) -> bool:
        """Step simulation to next event."""
        if not self.event_queue:
            return False

        # Get next event
        event = heapq.heappop(self.event_queue)

        # Update current time
        self.current_time = event.timestamp

        # Simulate temporary partitions
        self._simulate_partitions()

        # Deliver event
        if event.destination is not None:
            if event.destination not in self.delivered_events:
                self.delivered_events[event.destination] = []
            self.delivered_events[event.destination].append(event)
            event.is_delivered = True

        return True

    def run_until(self, timestamp: float):
        """Run simulation until given timestamp."""
        while self.event_queue and self.event_queue[0].timestamp <= timestamp:
            self.step()

    def get_messages_for(self, replica_id: int) -> list[NetworkEvent]:
        """Get all messages delivered to a replica."""
        if replica_id not in self.delivered_events:
            return []
        return self.delivered_events[replica_id].copy()

    def clear_messages(self, replica_id: int):
        """Clear delivered messages for a replica."""
        if replica_id in self.delivered_events:
            self.delivered_events[replica_id].clear()

    def _simulate_partitions(self):
        """Simulate temporary network partitions."""
        for link in self.links.values():
            # Check for partition recovery
            if link.current_partition and self.random.random() < 0.1:
                link.current_partition = False

            # Check for new partition
            elif (
                not link.current_partition
                and self.random.random()
                < link.partition_probability
            ):
                link.current_partition = True

    def get_link_stats(self) -> dict[str, dict[str, float]]:
        """Get network link statistics."""
        stats = {}
        for (i, j), link in self.links.items():
            key = f"{i}->{j}"
            stats[key] = {
                "base_latency": link.base_latency,
                "jitter_std": link.jitter_std,
                "drop_probability": link.drop_probability,
                "current_partition": link.current_partition
            }
        return stats

    def inject_packet_drop(self, source: int, destination: int):
        """Manually inject a packet drop."""
        if (source, destination) in self.links:
            self.dropped_messages += 1
            return True
        return False

    def inject_partition(self, source: int, destination: int, duration: float):
        """Manually inject a temporary partition."""
        if (source, destination) in self.links:
            link = self.links[(source, destination)]
            link.current_partition = True
            # Schedule partition recovery
            recovery_event = NetworkEvent(
                timestamp=self.current_time + duration,
                event_type="partition_recovery",
                payload=(source, destination),
                source=-1
            )
            heapq.heappush(self.event_queue, recovery_event)
            return True
        return False

    def get_network_state(self) -> dict[str, Any]:
        """Get current network state."""
        return {
            "current_time": self.current_time,
            "pending_events": len(self.event_queue),
            "delivered_events": sum(
                len(events) for events in self.delivered_events.values()
            ),
            "dropped_messages": self.dropped_messages,
            "partitioned_messages": self.partitioned_messages,
        }
