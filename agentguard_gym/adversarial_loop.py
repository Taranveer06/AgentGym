from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from agentguard_gym.environment import AgentGuardEnvironment
from agentguard_gym.models import CyberTaskType


@dataclass
class EloTracker:
    defender_rating: float = 1200.0
    attacker_rating: float = 1200.0
    k_factor: float = 24.0

    def update(self, defender_win: bool) -> None:
        expected_defender = 1.0 / (1.0 + 10 ** ((self.attacker_rating - self.defender_rating) / 400.0))
        score = 1.0 if defender_win else 0.0
        delta = self.k_factor * (score - expected_defender)
        self.defender_rating += delta
        self.attacker_rating -= delta


@dataclass
class EpisodeLog:
    task: str
    rewards: List[float] = field(default_factory=list)
    done: bool = False


def run_fixed_policy_episode(
    env: AgentGuardEnvironment,
    task: CyberTaskType,
    policy_fn,
    seed: int = 42,
) -> EpisodeLog:
    obs = env.reset(seed=seed, task=task)
    log = EpisodeLog(task=task.value)
    while len(log.rewards) < 32:
        action: Dict[str, Any] = policy_fn(obs)
        step = env.step(action)
        log.rewards.append(step.reward.value)
        obs = step.observation
        if step.done:
            log.done = True
            break
    return log
