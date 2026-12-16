"""Reward calculation for the keep/switch environment."""

from __future__ import annotations

from typing import Any, Dict

from rl.state import APPROACH_ORDER


class RewardFunction:
    """Turns averaged traffic measurements into a single number."""

    def __init__(self, waiting_time_weight: float = 1.0,
                 queue_weight: float = 1.0,
                 fairness_weight: float = 0.0,
                 scale: float = 0.01):
        self.waiting_time_weight = float(waiting_time_weight)
        self.queue_weight = float(queue_weight)
        self.fairness_weight = float(fairness_weight)
        self.scale = float(scale)

    def __call__(self, averaged: Dict[str, Any]) -> Dict[str, float]:
        """Compute the reward and its components.

        `averaged` is {"queues": {approach: value}, "waiting": {...}} holding
        the mean over the decision interval.
        """
        queues = averaged["queues"]
        waiting = averaged["waiting"]

        total_queue = float(sum(queues[a] for a in APPROACH_ORDER))
        total_waiting = float(sum(waiting[a] for a in APPROACH_ORDER))
        worst_waiting = float(max(waiting[a] for a in APPROACH_ORDER))

        waiting_penalty = self.waiting_time_weight * total_waiting
        queue_penalty = self.queue_weight * total_queue
        fairness_penalty = self.fairness_weight * worst_waiting

        reward = -self.scale * (waiting_penalty + queue_penalty + fairness_penalty)

        return {
            "reward": float(reward),
            "total_waiting_time": total_waiting,
            "total_queue_length": total_queue,
            "worst_approach_waiting": worst_waiting,
            "waiting_penalty": float(-self.scale * waiting_penalty),
            "queue_penalty": float(-self.scale * queue_penalty),
            "fairness_penalty": float(-self.scale * fairness_penalty),
        }

    def describe(self) -> str:
        return ("reward = -{s} x ({w} x waiting + {q} x queue + {f} x worst_approach)"
                .format(s=self.scale, w=self.waiting_time_weight,
                        q=self.queue_weight, f=self.fairness_weight))
