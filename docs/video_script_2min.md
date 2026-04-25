# 2-Minute Demo Script (Hackathon)

## 0:00 - 0:20 Problem
Agentic copilots can be tricked by prompt injection, SSRF-style tool misuse, and poisoned memory. We built AgentGuard-Gym so LLMs can train as defenders in this exact setting.

## 0:20 - 0:45 Environment
The model gets a SOC-style observation: narrative context, artifacts, and tool traces. It must choose one action: allow, sanitize, block, audit tools, quarantine memory, or clear exposed secrets.

## 0:45 - 1:10 Reward
Reward is in `[0,1]` and based on confusion-matrix utility with severe false-negative penalties. We also add a bounded timing bonus to reward early detection/remediation.

## 1:10 - 1:35 Training + Evidence
We run a reproducible training pipeline and compare before vs after. In our evaluation, overall reward improves from 0.4397 to 0.9185, with strong gains across all three tasks.

## 1:35 - 2:00 Why it matters
This environment trains practical defensive behavior for real enterprise agent workflows. Judges can run it locally, inspect the reward math, and reproduce results from the linked notebook and Space.
