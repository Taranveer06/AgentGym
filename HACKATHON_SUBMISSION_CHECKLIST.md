# OpenEnv Hackathon Submission Checklist

## Completed in this repo

- [x] OpenEnv-compliant environment with `reset` / `step` / `state`
- [x] `openenv.yaml` present and validated locally
- [x] Local training pipeline scripts
- [x] Before/after reward comparison script and outputs
- [x] Calculation verification script against `CALCULATIONS_REFERENCE.md`
- [x] Interactive web UI for manual verification
- [x] Dockerfile for local + Space deployment
- [x] Real TRL training script (`scripts/train_trl_sft.py`)
- [x] TRL training log artifact (`outputs/trl_train_log.json`)
- [x] Reward/loss plots committed (`outputs/reward_before_after.png`, `outputs/trl_training_loss.png`)
- [x] Colab notebook file (`notebooks/agentguard_trl_colab.ipynb`)

## Manual external publishing (remaining)

- [x] Hugging Face Space URL
- [ ] Public Colab URL (optional but recommended)
- [ ] Publish mini-blog URL (HF article) OR YouTube URL (<2 min)
- [ ] Optional slides/demo URL

## Local commands to regenerate artifacts

```bash
source .venv/bin/activate
make test
make validate
make all
```

Artifacts are generated under `outputs/` and can be linked from `README.md`.

## Final pre-submit sanity

- [ ] `openenv validate --verbose .` passes
- [ ] `outputs/before_after_metrics.json` shows positive delta
- [ ] `outputs/calculation_verification.json` parameter checks all `match: true`
- [ ] README includes all public links required by judges
