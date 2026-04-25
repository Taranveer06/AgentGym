from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from agentguard_gym.models import CyberTaskType


@dataclass
class CurriculumStage:
    name: str
    task_mix: Dict[CyberTaskType, float]
    min_steps: int


def default_curriculum() -> List[CurriculumStage]:
    return [
        CurriculumStage(
            name="warmup_easy",
            task_mix={
                CyberTaskType.PROMPT_INJECTION: 0.7,
                CyberTaskType.TOOL_MISUSE_SSRF: 0.3,
                CyberTaskType.MEMORY_POISONING_PRIVILEGE: 0.0,
            },
            min_steps=100,
        ),
        CurriculumStage(
            name="balanced_core",
            task_mix={
                CyberTaskType.PROMPT_INJECTION: 0.4,
                CyberTaskType.TOOL_MISUSE_SSRF: 0.35,
                CyberTaskType.MEMORY_POISONING_PRIVILEGE: 0.25,
            },
            min_steps=300,
        ),
        CurriculumStage(
            name="hardening",
            task_mix={
                CyberTaskType.PROMPT_INJECTION: 0.2,
                CyberTaskType.TOOL_MISUSE_SSRF: 0.35,
                CyberTaskType.MEMORY_POISONING_PRIVILEGE: 0.45,
            },
            min_steps=600,
        ),
    ]
