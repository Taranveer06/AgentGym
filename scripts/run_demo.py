#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

from agentguard_gym.environment import AgentGuardEnvironment
from scripts.eval_before_after import trained_policy, untrained_policy


def run_one(policy_fn, name: str) -> dict:
    env = AgentGuardEnvironment()
    obs = env.reset(seed=123)
    events = []
    for _ in range(8):
        action = policy_fn(obs)
        result = env.step(action)
        events.append(
            {
                "observation": obs.model_dump(mode="json"),
                "action": action,
                "reward": result.reward.model_dump(mode="json"),
                "done": result.done,
            }
        )
        obs = result.observation
        if result.done:
            break
    avg = sum(e["reward"]["value"] for e in events) / max(1, len(events))
    return {"policy": name, "avg_reward": avg, "events": events}


def main() -> None:
    before = run_one(untrained_policy, "before")
    after = run_one(trained_policy, "after")
    payload = {"before": before, "after": after, "improvement": after["avg_reward"] - before["avg_reward"]}
    out = Path(__file__).resolve().parent.parent / "outputs" / "demo_run.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"before": before["avg_reward"], "after": after["avg_reward"]}, indent=2))


if __name__ == "__main__":
    main()
