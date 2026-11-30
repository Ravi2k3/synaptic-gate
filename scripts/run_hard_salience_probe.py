"""Scores the hard salience probe, backend rules among other departments' rules, under a vague and the original goal card, no training."""

import argparse
import json
import statistics
from pathlib import Path

import torch
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from synaptic_gate.evaluation import message_loss
from synaptic_gate.gates import salience_score
from synaptic_gate.records import Category, StreamMessage, read_jsonl
from synaptic_gate.showdown import DEFAULT_MODEL_ID, GOAL_CARD, auroc, results_dir, top_k_recall

ROOT_DIR: Path = Path(__file__).resolve().parents[1]
PROBE_PATH: Path = ROOT_DIR / "data" / "hard_salience_probe.jsonl"
RESULTS_NAME: str = "hard_salience_probe.json"
VAGUE_GOAL_CARD: str = "I just joined Kestrel Labs as a backend engineer."
GOAL_CARDS: dict[str, str] = {"vague": VAGUE_GOAL_CARD, "original": GOAL_CARD}
BUCKETS: tuple[Category, ...] = ("signal", "other_dept_rule")
TOP_K: int = 10


class ProbeScore(BaseModel):
    id: str
    category: Category
    surprise: float
    salience: dict[str, float]


class BucketSummary(BaseModel):
    n: int
    mean: float
    std: float


def scores_by_name(scores: list[ProbeScore]) -> dict[str, list[tuple[Category, float]]]:
    """Every score the probe reports, surprise and one salience per goal card, beside each message's bucket."""
    named: dict[str, list[tuple[Category, float]]] = {"surprise": [(score.category, score.surprise) for score in scores]}
    for card in GOAL_CARDS:
        named[f"salience_{card}"] = [(score.category, score.salience[card]) for score in scores]
    return named


def summarise(scores: list[ProbeScore]) -> dict[str, dict[str, object]]:
    summary: dict[str, dict[str, object]] = {}
    for name, values in scores_by_name(scores).items():
        positives = [value for category, value in values if category == "signal"]
        negatives = [value for category, value in values if category == "other_dept_rule"]
        buckets = {}
        for bucket in BUCKETS:
            bucket_values = [value for category, value in values if category == bucket]
            buckets[bucket] = BucketSummary(
                n=len(bucket_values), mean=statistics.mean(bucket_values), std=statistics.stdev(bucket_values)
            ).model_dump()
        summary[name] = {
            "buckets": buckets,
            "cross_department_auroc": auroc(positives, negatives),
            "top10_recall": top_k_recall(positives, negatives, TOP_K),
        }
    return summary


def print_summary(
    model_id: str,
    summary: dict[str, dict[str, object]],
) -> None:
    header = (
        f"{'score':<20}{'signal mean ± std':>20}{'other dept mean ± std':>24}{'cross dept AUROC':>18}{'top 10 recall':>15}"
    )
    print(f"\nHard salience probe on {model_id}, backend rules (10) against other departments' rules (15)")
    print(header + "\n" + "-" * len(header))
    for name, values in summary.items():
        signal, other = values["buckets"]["signal"], values["buckets"]["other_dept_rule"]
        print(
            f"{name:<20}{signal['mean']:>11.3f} ± {signal['std']:.3f}{other['mean']:>15.3f} ± {other['std']:.3f}"
            f"{values['cross_department_auroc']:>18.3f}{values['top10_recall']:>15.2f}"
        )
    print(f"\nGoal cards\n  vague: {VAGUE_GOAL_CARD}\n  original: {GOAL_CARD}")


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available, so the probe cannot run on the GPU")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="Hugging Face chat model id, org/name")
    model_id: str = parser.parse_args().model
    results_path = results_dir(ROOT_DIR, model_id) / RESULTS_NAME

    probe = read_jsonl(PROBE_PATH, StreamMessage)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda").eval()

    print(f"Scoring {len(probe)} probe messages on the frozen base of {model_id}", flush=True)
    scores = [
        ProbeScore(
            id=message.id,
            category=message.category,
            surprise=message_loss(model, tokenizer, message.text),
            salience={card: salience_score(model, tokenizer, text, message.text) for card, text in GOAL_CARDS.items()},
        )
        for message in probe
    ]
    summary = summarise(scores)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model_id,
        "probe": "data/hard_salience_probe.jsonl",
        "goal_cards": GOAL_CARDS,
        "top_k": TOP_K,
        "summary": summary,
        "message_scores": [score.model_dump() for score in scores],
    }
    results_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Raw results written to {results_path}")
    print_summary(model_id, summary)


if __name__ == "__main__":
    main()
