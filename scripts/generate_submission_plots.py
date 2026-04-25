#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot_training_loss(outputs_dir: Path) -> Path:
    log_path = outputs_dir / "trl_train_log.json"
    data = json.loads(log_path.read_text(encoding="utf-8"))
    history = data.get("log_history", [])
    xs, ys = [], []
    for row in history:
        if "loss" in row and "step" in row:
            xs.append(row["step"])
            ys.append(row["loss"])
    if not xs:
        raise RuntimeError("No training loss points found in trl_train_log.json")
    plt.figure(figsize=(7, 4))
    plt.plot(xs, ys, marker="o")
    plt.xlabel("Training step")
    plt.ylabel("Loss")
    plt.title("TRL SFT Training Loss")
    plt.grid(alpha=0.3)
    out = outputs_dir / "trl_training_loss.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def plot_reward_improvement(outputs_dir: Path) -> Path:
    metric_path = outputs_dir / "before_after_metrics.json"
    data = json.loads(metric_path.read_text(encoding="utf-8"))
    tasks = ["prompt_injection", "tool_misuse_ssrf", "memory_poisoning_privilege", "overall"]
    before = [data["before"][t] for t in tasks]
    after = [data["after"][t] for t in tasks]

    x = list(range(len(tasks)))
    width = 0.36
    plt.figure(figsize=(8, 4.5))
    plt.bar([i - width / 2 for i in x], before, width=width, label="Before", color="#7c3aed")
    plt.bar([i + width / 2 for i in x], after, width=width, label="After", color="#22c55e")
    plt.xticks(x, tasks, rotation=15)
    plt.ylim(0.0, 1.0)
    plt.xlabel("Task")
    plt.ylabel("Average episode reward")
    plt.title("Reward Improvement (Before vs After)")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    out = outputs_dir / "reward_before_after.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def main() -> None:
    outputs_dir = Path(__file__).resolve().parent.parent / "outputs"
    outputs_dir.mkdir(exist_ok=True)
    p1 = plot_training_loss(outputs_dir)
    p2 = plot_reward_improvement(outputs_dir)
    print(f"Wrote: {p1}")
    print(f"Wrote: {p2}")


if __name__ == "__main__":
    main()
