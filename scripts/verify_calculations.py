#!/usr/bin/env python3
from __future__ import annotations

import json
import re
from pathlib import Path

from agentguard_gym.graders import RewardConfig, cyber_minmax_bounds


def _extract_number(content: str, key: str) -> float | None:
    pattern = rf"{re.escape(key)}.*?`(-?\d+(?:\.\d+)?)`"
    m = re.search(pattern, content, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return None
    return float(m.group(1))


def _extract_after_label(content: str, label: str) -> float | None:
    m = re.search(rf"{re.escape(label)}[^-\d]*(-?\d+(?:\.\d+)?)", content, flags=re.IGNORECASE)
    if not m:
        return None
    return float(m.group(1))


def main() -> None:
    calc_doc = Path("CALCULATIONS_REFERENCE.md")
    content = calc_doc.read_text(encoding="utf-8")
    section_start = content.find("## AgentGuard-Gym (cyber)")
    section_end = content.find("## AML-DefenseGym")
    scoped = content[section_start:section_end] if section_start >= 0 and section_end > section_start else content
    cfg = RewardConfig()
    worst, best = cyber_minmax_bounds(cfg)

    expected = {
        "w_tp": _extract_number(scoped, "w_{\\text{tp}}"),
        "w_tn": _extract_number(scoped, "w_{\\text{tn}}"),
        "w_fp": _extract_number(scoped, "w_{\\text{fp}}"),
        "w_fn": _extract_number(scoped, "w_{\\text{fn}}"),
        "action_fee": _extract_number(scoped, "action_fee"),
        "fn_extra_prompt": _extract_after_label(scoped, "fn_extra_prompt"),
        "fn_extra_ssrf": _extract_after_label(scoped, "fn_extra_ssrf"),
        "fn_extra_memory": _extract_after_label(scoped, "fn_extra_memory"),
        "mttd_scale": _extract_after_label(scoped, "mttd_scale"),
        "mttr_scale": _extract_after_label(scoped, "mttr_scale"),
    }
    actual = cfg.__dict__.copy()
    checks = {}
    for k, expected_val in expected.items():
        if expected_val is None:
            continue
        checks[k] = {"expected_doc": expected_val, "actual_code": actual[k], "match": abs(expected_val - actual[k]) < 1e-9}

    baseline_path = Path("baseline_scores.json")
    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}

    report = {
        "bounds": {"worst": worst, "best": best},
        "parameter_checks": checks,
        "baseline_mean_score": baseline.get("mean_task_score"),
    }

    out_path = Path("outputs/calculation_verification.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
