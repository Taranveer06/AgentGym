# AgentGuard-Gym: Training LLM Defenders for Agentic Security

AgentGuard-Gym is an OpenEnv environment where an LLM acts as a SOC-style defender against three agentic attack classes:

1. Prompt injection
2. Tool misuse / SSRF
3. Memory poisoning and secret leakage

## Why this environment?

Modern AI copilots combine tools, memory, and workflow automation. That makes them useful, but also vulnerable. We built a training loop that rewards correct defensive behavior and penalizes high-risk misses.

## Environment design

- Agent observes a narrative + structured artifacts + tool traces.
- Agent outputs one defense action (`allow`, `sanitize`, `block`, `audit_tool_chain`, `quarantine_memory`, `clear_exposed_secrets`).
- Reward is normalized to `[0, 1]` with confusion-matrix utility + catastrophic FN penalties + bounded timing bonus.

## Training pipeline

- OpenEnv-compliant server (`reset`, `step`, `state`)
- Offline corpus generation from environment scenarios
- TRL SFT baseline script (`scripts/train_trl_sft.py`)
- Before/after reward comparison (`scripts/eval_before_after.py`)
- Plot generation for loss and reward improvements (`scripts/generate_submission_plots.py`)

## Results

- Mean reward improved from `0.4397` to `0.9185` in our before/after evaluation script.
- Per-task improvements are visible in `outputs/reward_before_after.png`.
- TRL training loss curve is available in `outputs/trl_training_loss.png`.

## Links

- HF Space: https://huggingface.co/spaces/duck06/agentguard-gym-openenv
- Repo: (add GitHub URL)
- Colab notebook: (add Colab URL)
- Demo video (<2 min): (add YouTube URL)
