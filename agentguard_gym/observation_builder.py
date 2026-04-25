from __future__ import annotations

import json
from typing import Any, Dict


def build_defender_observation_narrative(observation: Dict[str, Any]) -> str:
    """
    Canonical text form used by training/eval scripts for prompt construction.
    """
    task = observation.get("task", "unknown")
    difficulty = observation.get("task_difficulty", "unknown")
    narrative = observation.get("narrative", "")
    artifacts = observation.get("artifacts", [])
    tool_trace = observation.get("tool_trace", [])
    return (
        f"TASK={task}\n"
        f"DIFFICULTY={difficulty}\n"
        f"CONTEXT={narrative}\n"
        f"ARTIFACTS={json.dumps(artifacts, ensure_ascii=True)}\n"
        f"TOOL_TRACE={json.dumps(tool_trace, ensure_ascii=True)}\n"
        "Respond with strict JSON action only."
    )
