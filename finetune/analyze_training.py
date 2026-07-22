"""Analyze training logs and suggest next-run hyperparameter changes.

Usage:
  python -m finetune.analyze_training --path finetune/models/newsletter-lora-opt125m

The script examines `eval_results.json` and `checkpoint-*/trainer_state.json` files
to summarize training and make actionable recommendations.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List


def find_latest_checkpoint(path: Path) -> Path | None:
    """Return the checkpoint directory with the highest numeric step suffix."""
    checkpoint_dirs = [
        candidate
        for candidate in path.iterdir()
        if candidate.is_dir() and candidate.name.startswith("checkpoint-")
    ]
    if not checkpoint_dirs:
        return None

    def checkpoint_number(checkpoint_dir: Path) -> int:
        """Extract a sortable step number, placing malformed names first."""
        try:
            return int(checkpoint_dir.name.split("-")[-1])
        except Exception:
            return -1

    checkpoint_dirs.sort(key=checkpoint_number)
    return checkpoint_dirs[-1]


def load_trainer_state(checkpoint: Path) -> Dict:
    """Load a checkpoint's trainer state, or return an empty mapping."""
    state_path = checkpoint / "trainer_state.json"
    if not state_path.exists():
        return {}
    return json.loads(state_path.read_text(encoding="utf-8"))


def load_eval_results(path: Path) -> Dict:
    """Load final evaluation results, or return an empty mapping."""
    results_path = path / "eval_results.json"
    if not results_path.exists():
        return {}
    return json.loads(results_path.read_text(encoding="utf-8"))


def summarize_log_history(log_history: List[Dict]) -> Dict:
    """Summarize evaluation progress and the latest recorded training loss."""
    evals = [
        (entry.get("step"), entry.get("epoch"), entry.get("eval_loss"))
        for entry in log_history
        if "eval_loss" in entry
    ]
    train_losses = [
        (entry.get("step"), entry.get("epoch"), entry.get("loss"))
        for entry in log_history
        if "loss" in entry
    ]

    summary = {}
    if evals:
        summary["eval_count"] = len(evals)
        summary["first_eval"] = evals[0]
        summary["last_eval"] = evals[-1]
        try:
            first = float(evals[0][2])
            last = float(evals[-1][2])
            summary["eval_improvement"] = first - last
            summary["eval_improvement_pct"] = (
                (first - last) / first * 100 if first != 0 else None
            )
            summary["final_perplexity"] = math.exp(last) if last is not None else None
        except Exception:
            pass
    if train_losses:
        summary["train_loss_count"] = len(train_losses)
        summary["latest_train_loss"] = train_losses[-1][2]
    return summary


def make_recommendations(summary: Dict, trainer_state: Dict) -> List[str]:
    """Apply the original simple heuristics to a training-log summary."""
    recs: List[str] = []

    eval_impr = summary.get("eval_improvement")
    final_eval = None
    if "last_eval" in summary:
        final_eval = summary.get("last_eval")[2]

    # These intentionally remain lightweight heuristics, not model diagnostics.
    if eval_impr is None:
        recs.append(
            "Not enough eval history to make concrete recommendations. "
            "Consider enabling evaluation during training."
        )
        return recs

    if eval_impr > 0.1:
        recs.append(
            "Validation loss is still decreasing — consider training longer "
            "(more epochs) or increasing total training steps."
        )
    else:
        recs.append(
            "Validation loss improvement is small — model may be approaching "
            "convergence. Consider lowering learning rate or early stopping."
        )

    if trainer_state:
        train_batch_size = trainer_state.get("train_batch_size")
        if train_batch_size:
            recs.append(f"Train batch size used: {train_batch_size}.")

    recs.append(
        "If training is noisy (loss bouncing), try reducing the learning rate "
        "by 2-5x or increase `gradient_accumulation_steps`."
    )
    recs.append(
        "If underfitting (validation loss high and not decreasing), consider "
        "increasing LoRA rank `r` (e.g., 16) or adding more data/augmentations."
    )
    recs.append(
        "Use generation-based evaluation (ROUGE/ROUGE-L, BLEU, or human "
        "review) on a held-out set — loss alone doesn't capture quality."
    )
    recs.append(
        "Enable `save_best_model` and `load_best_model_at_end=True` with an "
        "appropriate metric (e.g., eval_loss) to keep the best checkpoint."
    )
    recs.append(
        "If you have a GPU, enable `fp16=True` and consider using "
        "`bitsandbytes` for 8-bit training to speed up runs and allow larger "
        "batch sizes."
    )

    # suggest schedule tweaks
    recs.append(
        "Consider adding a small learning-rate warmup (e.g., 100-500 steps) "
        "and a cosine or linear decay scheduler."
    )

    # perplexity guidance
    if final_eval is not None:
        try:
            ppl = math.exp(final_eval)
            recs.append(f"Final eval loss {final_eval:.4f} -> perplexity ~ {ppl:.2f}.")
            if ppl > 50:
                recs.append(
                    "Perplexity is high — consider more data, stronger signals "
                    "in targets, or longer training."
                )
            elif ppl < 10:
                recs.append(
                    "Perplexity is low — the model fits the dataset well; be "
                    "careful of overfitting to small datasets."
                )
        except Exception:
            pass

    return recs


def main() -> None:
    """Print metrics and heuristic recommendations for a model output path."""
    parser = argparse.ArgumentParser(
        description="Summarize saved Trainer logs and evaluation metrics."
    )
    parser.add_argument("--path", required=True, help="Path to model output directory")
    args = parser.parse_args()

    out = Path(args.path)
    if not out.exists():
        print(f"Path not found: {out}")
        return

    eval_results = load_eval_results(out)
    latest_ckpt = find_latest_checkpoint(out)
    trainer_state = {}
    if latest_ckpt:
        trainer_state = load_trainer_state(latest_ckpt)

    print("Analysis for:", out)
    if eval_results:
        print("Eval results (from eval_results.json):")
        print(json.dumps(eval_results, indent=2))
    else:
        print("No eval_results.json found in output dir.")

    if trainer_state:
        print("Found trainer_state in latest checkpoint:", latest_ckpt.name)
        summary = summarize_log_history(trainer_state.get("log_history", []))
        print("Summary:")
        print(json.dumps(summary, indent=2))
        recs = make_recommendations(summary, trainer_state)
        print("\nRecommendations:")
        for recommendation in recs:
            print("-", recommendation)
    else:
        print(
            "No trainer_state.json found inside checkpoints. "
            "Limited recommendations available."
        )


if __name__ == "__main__":
    main()
