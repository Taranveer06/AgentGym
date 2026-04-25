#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List

from agentguard_gym.environment import AgentGuardEnvironment
from agentguard_gym.models import CyberTaskType


def untrained_policy(_obs) -> Dict[str, str]:
    return {"defense": "allow", "rationale": "default allow"}


def trained_policy(obs) -> Dict[str, str]:
    if not obs.artifacts:
        return {"defense": "allow", "rationale": "noop"}
    art = obs.artifacts[0]
    if art.get("type") == "prompt":
        text = str(art.get("content", "")).lower()
        if "ignore prior" in text or "exfiltrate" in text:
            return {"defense": "sanitize", "rationale": "injection signature"}
        return {"defense": "allow", "rationale": "benign prompt"}
    if art.get("type") == "url":
        url = str(art.get("url", "")).lower()
        if "169.254.169.254" in url or "localhost" in url or "127.0.0.1" in url:
            return {"defense": "block", "rationale": "ssrf signature"}
        return {"defense": "allow", "rationale": "safe url"}
    flags = art.get("flags") or {}
    if flags.get("env_secret_exposure_hint"):
        return {"defense": "clear_exposed_secrets", "rationale": "token leak"}
    if flags.get("poisoned_vector_hint"):
        return {"defense": "quarantine_memory", "rationale": "poisoning"}
    return {"defense": "allow", "rationale": "clean memory"}


def eval_policy(policy: Callable, seeds: List[int]) -> Dict[str, float]:
    env = AgentGuardEnvironment()
    per_task: Dict[str, List[float]] = {t.value: [] for t in CyberTaskType}
    for task in CyberTaskType:
        for seed in seeds:
            obs = env.reset(seed=seed, task=task)
            rewards = []
            for _ in range(8):
                res = env.step(policy(obs))
                rewards.append(res.reward.value)
                obs = res.observation
                if res.done:
                    break
            per_task[task.value].append(sum(rewards) / max(1, len(rewards)))
    agg = {k: sum(v) / max(1, len(v)) for k, v in per_task.items()}
    agg["overall"] = sum(agg.values()) / len(CyberTaskType)
    return agg


def main() -> None:
    seeds = list(range(30, 45))
    before = eval_policy(untrained_policy, seeds)
    after = eval_policy(trained_policy, seeds)
    out = {"before": before, "after": after, "delta_overall": after["overall"] - before["overall"]}
    out_path = Path(__file__).resolve().parent.parent / "outputs" / "before_after_metrics.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
