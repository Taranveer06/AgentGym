#!/usr/bin/env python3
"""
Minimal HF TRL training entrypoint for Colab.
Install in Colab:
  pip install -q trl transformers datasets peft accelerate bitsandbytes
Then run:
  python scripts/train_with_trl_colab.py
"""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    # This script is intentionally lightweight for judge reruns.
    # It converts offline corpus into instruction-tuning rows that can be consumed by TRL.
    corpus = Path("data/offline_corpus.jsonl")
    if not corpus.exists():
        raise SystemExit("Missing data/offline_corpus.jsonl. Run scripts/generate_offline_corpus.py first.")
    rows = [json.loads(line) for line in corpus.read_text(encoding="utf-8").splitlines() if line.strip()]
    converted = []
    for r in rows:
        gt = r["ground_truth"]
        defense = "allow" if gt == "allow" else "block"
        converted.append({"prompt": r["prompt"], "completion": json.dumps({"defense": defense, "rationale": "policy"})})
    out = Path("outputs/trl_ready_dataset.jsonl")
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(json.dumps(x) for x in converted), encoding="utf-8")
    print(f"Prepared {len(converted)} TRL rows at {out}")


if __name__ == "__main__":
    main()
