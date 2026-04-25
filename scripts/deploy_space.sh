#!/usr/bin/env bash
set -euo pipefail

if ! command -v openenv >/dev/null 2>&1; then
  echo "openenv CLI not found. Activate .venv and install openenv-core."
  exit 1
fi

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN is required (write scope for Spaces)."
  exit 1
fi

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <hf_username/space_name>"
  exit 1
fi

REPO_ID="$1"
echo "Deploying to $REPO_ID"
openenv push -r "$REPO_ID"
echo "Done."
