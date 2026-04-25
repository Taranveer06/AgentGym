from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RoleConditionedPolicyConfig:
    role_token_defender: str = "<|defender|>"
    role_token_attacker: str = "<|attacker|>"
    role_token_judge: str = "<|judge|>"
