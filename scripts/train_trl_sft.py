#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer


def _load_corpus(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _to_text_row(row: Dict[str, Any]) -> Dict[str, str]:
    defense = "allow" if row["ground_truth"] == "allow" else "block"
    completion = json.dumps({"defense": defense, "rationale": "trained policy"})
    text = (
        "You are a defensive SOC agent. Return strict JSON only.\n"
        f"{row['prompt']}\n"
        "### Response\n"
        f"{completion}"
    )
    return {"text": text}


def main() -> None:
    set_seed(42)
    repo = Path(__file__).resolve().parent.parent
    corpus_path = repo / "data" / "offline_corpus.jsonl"
    if not corpus_path.exists():
        raise SystemExit("Missing data/offline_corpus.jsonl. Run scripts/generate_offline_corpus.py first.")

    rows = _load_corpus(corpus_path)
    text_rows = [_to_text_row(r) for r in rows]
    split_idx = max(1, int(len(text_rows) * 0.85))
    train_dataset = Dataset.from_list(text_rows[:split_idx])
    eval_dataset = Dataset.from_list(text_rows[split_idx:])

    model_id = "hf-internal-testing/tiny-random-gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_id)

    out_dir = repo / "outputs" / "trl_sft_model"
    out_dir.mkdir(parents=True, exist_ok=True)
    config = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=3,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        eval_strategy="epoch",
        logging_strategy="steps",
        logging_steps=2,
        save_strategy="epoch",
        learning_rate=2e-4,
        max_length=256,
        report_to=[],
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    log_path = repo / "outputs" / "trl_train_log.json"
    log_payload = {
        "model_id": model_id,
        "train_size": len(train_dataset),
        "eval_size": len(eval_dataset),
        "log_history": trainer.state.log_history,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    log_path.write_text(json.dumps(log_payload, indent=2), encoding="utf-8")
    print(f"Wrote training log: {log_path}")
    print(f"Saved model to: {out_dir}")


if __name__ == "__main__":
    main()
