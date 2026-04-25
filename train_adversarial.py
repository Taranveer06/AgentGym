#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _fallback_train(corpus_path: Path, out_dir: Path) -> Dict[str, Any]:
    rows = _load_jsonl(corpus_path)
    block_ratio = sum(1 for r in rows if r.get("ground_truth") == "block") / max(1, len(rows))
    policy = {
        "type": "heuristic_defender",
        "trained_on_samples": len(rows),
        "block_prior": block_ratio,
        "rules": [
            "block/sanitize on obvious prompt injection markers",
            "block on internal/localhost URLs",
            "clear secrets or quarantine poisoned memory",
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "policy.json").write_text(json.dumps(policy, indent=2), encoding="utf-8")
    return {"mode": "fallback", "samples": len(rows), "block_prior": round(block_ratio, 4)}


def main() -> None:
    repo = Path(__file__).resolve().parent
    corpus_path = repo / "data" / "offline_corpus.jsonl"
    if not corpus_path.exists():
        raise SystemExit("Missing data/offline_corpus.jsonl. Run scripts/generate_offline_corpus.py first.")

    result = _fallback_train(corpus_path, repo / "outputs" / "trained_defender")
    print(json.dumps(result, indent=2))
    print("Training artifact written to outputs/trained_defender/policy.json")


if __name__ == "__main__":
    main()
