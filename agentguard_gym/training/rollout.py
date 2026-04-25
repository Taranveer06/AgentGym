from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class RolloutSpec:
    num_generations: int = 4
    max_prompt_tokens: int = 512
    max_completion_tokens: int = 128


def validate_rollout(spec: RolloutSpec) -> List[str]:
    issues: List[str] = []
    if spec.num_generations < 2:
        issues.append("num_generations should be >= 2 for group-relative objectives.")
    if spec.max_prompt_tokens <= 0 or spec.max_completion_tokens <= 0:
        issues.append("token limits must be positive.")
    return issues
