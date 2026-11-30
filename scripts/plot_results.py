"""Builds the four summary figures and the README tables from the saved result files alone."""

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from synaptic_gate.showdown import RunResult, results_dir  # noqa: E402

ROOT_DIR: Path = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR: Path = ROOT_DIR / "results" / "figures"
BYTES_PER_GB_OVER_MB: float = 1024.0
DPI: int = 200
DREAM_SUFFIX: str = "_dream"
ADVERSARIAL_METHODS: tuple[str, ...] = (
    "anchors_only_control",
    "random_top_k",
    "surprise_top_k",
    "salience_top_k",
    "surprise_salience_top_k",
    "signal_only_oracle",
)
DREAM_METHODS: tuple[str, ...] = ("surprise_top_k", "salience_top_k", "surprise_salience_top_k", "signal_only_oracle")
GATED_DREAM_METHODS: tuple[str, ...] = ("salience_top_k", "surprise_salience_top_k", "signal_only_oracle")
IN_CONTEXT_METHODS: tuple[str, ...] = ("no_memory", "in_context_all_100", "in_context_top15_two_stage")
LATENCY_MODELS: tuple[str, ...] = ("Qwen/Qwen3.5-4B", "microsoft/Phi-4-mini-instruct")
FRONTIER_DREAM: str = "salience_top_k"
PROBE_SCORES: tuple[str, ...] = ("surprise", "salience_vague", "salience_original")
PROBE_LABELS: dict[str, str] = {
    "surprise": "surprise",
    "salience_vague": "salience, vague goal card",
    "salience_original": "salience, original goal card",
}
PROBE_TOP_K: int = 10
PROBE_SIGNALS: int = 10
PROBE_TOTAL: int = 25

# Okabe and Ito, a palette that stays distinct under the common forms of colour blindness.
OKABE_ITO: dict[str, str] = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#999999",
}
METHOD_COLOURS: dict[str, str] = {
    "anchors_only_control": OKABE_ITO["grey"],
    "random_top_k": OKABE_ITO["yellow"],
    "surprise_top_k": OKABE_ITO["vermillion"],
    "salience_top_k": OKABE_ITO["blue"],
    "surprise_salience_top_k": OKABE_ITO["green"],
    "signal_only_oracle": OKABE_ITO["black"],
    "no_memory": OKABE_ITO["grey"],
    "in_context_all_100": OKABE_ITO["orange"],
    "in_context_top15_two_stage": OKABE_ITO["purple"],
}
PROBE_COLOURS: dict[str, str] = {
    "surprise": OKABE_ITO["vermillion"],
    "salience_vague": OKABE_ITO["sky"],
    "salience_original": OKABE_ITO["blue"],
}
METHOD_LABELS: dict[str, str] = {
    "anchors_only_control": "anchors only",
    "random_top_k": "random top 15",
    "surprise_top_k": "surprise top 15",
    "salience_top_k": "salience top 15",
    "surprise_salience_top_k": "surprise then salience top 15",
    "signal_only_oracle": "signal only oracle",
    "no_memory": "no memory",
    "in_context_all_100": "MEMORY.md, all 100",
    "in_context_top15_two_stage": "MEMORY.md, gated top 15",
}


class ModelSpec(BaseModel):
    id: str
    label: str


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(id="Qwen/Qwen3.5-0.8B", label="Qwen3.5-0.8B"),
    ModelSpec(id="Qwen/Qwen3.5-4B", label="Qwen3.5-4B"),
    ModelSpec(id="microsoft/Phi-4-mini-instruct", label="Phi-4-mini"),
)


class Spread(BaseModel):
    mean: float
    std: float


class RunStats(BaseModel):
    seeds: int
    keyword_loss: Spread
    accuracy: Spread
    general: Spread
    prefill_ms: Optional[float]


class InContextRow(BaseModel):
    notes: int
    accuracy: int
    keyword_loss: float
    general: int
    extra_tokens: float
    prefill_ms: Optional[float]
    peak_vram_mb: float


class ProbeRow(BaseModel):
    auroc: float
    top10_recall: float
    signal_mean: float
    other_mean: float


class ModelSummary(BaseModel):
    spec: ModelSpec
    aurocs: dict[str, dict[str, float]]
    declarative: dict[str, RunStats]
    dreaming: dict[str, RunStats]
    in_context: dict[str, InContextRow]
    probe: dict[str, ProbeRow]


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"The figures need {path}, which is missing")
    return json.loads(path.read_text(encoding="utf-8"))


def spread(values: list[float]) -> Spread:
    return Spread(mean=statistics.mean(values), std=statistics.stdev(values) if len(values) > 1 else 0.0)


def run_stats(runs: list[RunResult]) -> RunStats:
    prefills = [run.prefill_ms for run in runs if run.prefill_ms is not None]
    return RunStats(
        seeds=len(runs),
        keyword_loss=spread([statistics.mean(item.keyword_loss for item in run.onboarding) for run in runs]),
        accuracy=spread([float(sum(item.passed for item in run.onboarding)) for run in runs]),
        general=spread([float(sum(run.general.values())) for run in runs]),
        prefill_ms=statistics.mean(prefills) if prefills else None,
    )


def runs_by_method(payload: dict[str, Any]) -> dict[str, list[RunResult]]:
    by_method: dict[str, list[RunResult]] = {}
    for by_seed in payload["runs"].values():
        for method, run in by_seed.items():
            by_method.setdefault(method, []).append(RunResult.model_validate(run))
    return by_method


def load_model(spec: ModelSpec) -> ModelSummary:
    folder = results_dir(ROOT_DIR, spec.id)
    multiseed = read_json(folder / "adversarial_multiseed.json")
    # The 0.8B multi seed file predates the saved profile, so its AUROCs come from its adversarial showdown.
    aurocs = multiseed["profile"]["aurocs"] if "profile" in multiseed else read_json(folder / "adversarial_showdown.json")["aurocs"]
    declarative = runs_by_method(multiseed)
    dreaming = runs_by_method(read_json(folder / "dreaming_multiseed.json"))
    in_context = {run["method"]: run for run in read_json(folder / "in_context_baseline.json")["runs"]}
    probe = read_json(folder / "hard_salience_probe.json")["summary"]
    return ModelSummary(
        probe={
            score: ProbeRow(
                auroc=values["cross_department_auroc"],
                top10_recall=values["top10_recall"],
                signal_mean=values["buckets"]["signal"]["mean"],
                other_mean=values["buckets"]["other_dept_rule"]["mean"],
            )
            for score, values in probe.items()
        },
        spec=spec,
        aurocs=aurocs,
        declarative={method: run_stats(declarative[method]) for method in ADVERSARIAL_METHODS},
        dreaming={method: run_stats(dreaming[method + DREAM_SUFFIX]) for method in DREAM_METHODS},
        in_context={
            method: InContextRow(
                notes=in_context[method]["notes"],
                accuracy=sum(item["passed"] for item in in_context[method]["onboarding"]),
                keyword_loss=statistics.mean(item["keyword_loss"] for item in in_context[method]["onboarding"]),
                general=sum(in_context[method]["general"].values()),
                extra_tokens=in_context[method]["extra_prompt_tokens"],
                prefill_ms=in_context[method].get("prefill_ms"),
                # Files saved before the phase split hold only peak_vram_mb, which also counted loss scoring.
                peak_vram_mb=in_context[method].get("peak_gen_vram_mb", in_context[method]["peak_vram_mb"]),
            )
            for method in IN_CONTEXT_METHODS
        },
    )


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#DDDDDD",
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
        }
    )


def group_offsets(count: int, width: float) -> list[float]:
    return [(index - (count - 1) / 2) * width for index in range(count)]


def save(
    figure: Figure,
    out_dir: Path,
    name: str,
) -> None:
    figure.tight_layout()
    for suffix in (".png", ".svg"):
        figure.savefig(out_dir / f"{name}{suffix}", dpi=DPI, bbox_inches="tight")
    plt.close(figure)


def figure_one(
    models: list[ModelSummary],
    out_dir: Path,
) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 2]})
    positions = list(range(len(models)))
    width = 0.36
    for offset, (field, colour) in zip(
        group_offsets(2, width), (("surprise", OKABE_ITO["vermillion"]), ("salience", OKABE_ITO["blue"]))
    ):
        values = [model.aurocs[field]["kestrel_only"] for model in models]
        bars = left.bar([position + offset for position in positions], values, width, color=colour, label=field)
        left.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
    left.axhline(0.5, color=OKABE_ITO["black"], linestyle="--", linewidth=1, label="keyword matcher, 0.50")
    left.set_xticks(positions, [model.spec.label for model in models])
    left.set_ylim(0, 1.25)
    left.set_ylabel("AUROC, rules vs Kestrel branded distractors")
    left.set_title("Salience is not a keyword matcher")
    left.legend(loc="upper center", ncol=3, fontsize=7.5)

    width = 0.13
    for offset, method in zip(group_offsets(len(ADVERSARIAL_METHODS), width), ADVERSARIAL_METHODS):
        stats = [model.declarative[method].keyword_loss for model in models]
        bars = right.bar(
            [position + offset for position in positions],
            [item.mean for item in stats],
            width,
            yerr=[item.std for item in stats],
            capsize=2,
            color=METHOD_COLOURS[method],
            edgecolor="white",
            linewidth=0.5,
            label=METHOD_LABELS[method],
        )
        right.bar_label(bars, fmt="%.2f", padding=2, fontsize=6.5, rotation=90)
    right.set_xticks(positions, [model.spec.label for model in models])
    right.set_ylabel("keyword loss after sleep, lower is better (3 seeds, ± std)")
    right.set_title("Surprise picks noise, salience picks rules")
    right.legend(ncol=3, loc="upper left")
    right.set_ylim(0, max(model.declarative[method].keyword_loss.mean for model in models for method in ADVERSARIAL_METHODS) * 1.35)
    save(figure, out_dir, "fig1_noisy_tv_collapse")


def figure_two(
    models: list[ModelSummary],
    out_dir: Path,
) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.6, 1]})
    positions = list(range(len(models)))
    width = 0.1
    offsets = group_offsets(len(DREAM_METHODS) * 2, width)
    for index, method in enumerate(DREAM_METHODS):
        for variant, (source, alpha, hatch) in enumerate((("declarative", 0.45, "//"), ("dreaming", 1.0, None))):
            stats = [getattr(model, source)[method].accuracy for model in models]
            bars = left.bar(
                [position + offsets[index * 2 + variant] for position in positions],
                [item.mean for item in stats],
                width,
                yerr=[item.std for item in stats],
                capsize=2,
                color=METHOD_COLOURS[method],
                alpha=alpha,
                hatch=hatch,
                edgecolor="white",
                linewidth=0.5,
            )
            left.bar_label(bars, fmt="%.1f", padding=2, fontsize=6.5)
    left.set_xticks(positions, [model.spec.label for model in models])
    left.set_ylabel("free form accuracy, out of 20 (3 seeds, ± std)")
    left.set_ylim(0, 20)
    left.set_title("Dreaming raises free form recall")
    handles = [Patch(color=METHOD_COLOURS[method], label=METHOD_LABELS[method]) for method in DREAM_METHODS]
    handles += [
        Patch(facecolor="#BBBBBB", alpha=0.45, hatch="//", edgecolor="white", label="declarative sleep"),
        Patch(facecolor="#555555", label="dreaming sleep"),
    ]
    left.legend(handles=handles, ncol=3, loc="upper left")

    rows: list[tuple[str, str, str]] = [(method, "dreaming", f"{METHOD_LABELS[method]} dream") for method in GATED_DREAM_METHODS]
    rows += [(method, "in_context", METHOD_LABELS[method]) for method in IN_CONTEXT_METHODS[1:]]
    width = 0.15
    for offset, (method, source, label) in zip(group_offsets(len(rows), width), rows):
        if source == "dreaming":
            means = [model.dreaming[method].general.mean for model in models]
            errors = [model.dreaming[method].general.std for model in models]
        else:
            means = [float(model.in_context[method].general) for model in models]
            errors = [0.0 for _ in models]
        bars = right.bar(
            [position + offset for position in positions],
            means,
            width,
            yerr=errors,
            capsize=2,
            color=METHOD_COLOURS[method],
            hatch=None if source == "dreaming" else "..",
            edgecolor="white",
            linewidth=0.5,
            label=label,
        )
        right.bar_label(bars, fmt="%.1f", padding=2, fontsize=6.5, rotation=90)
    right.axhline(15, color=OKABE_ITO["black"], linestyle=":", linewidth=1)
    right.set_xticks(positions, [model.spec.label for model in models])
    right.set_ylim(0, 19.5)
    right.set_ylabel("general IQ, out of 15 (base model 15)")
    right.set_title("General skill after dreaming vs MEMORY.md")
    right.legend(ncol=2, loc="upper left")
    save(figure, out_dir, "fig2_dreaming_closes_the_gap")


def figure_three(
    models: list[ModelSummary],
    out_dir: Path,
) -> None:
    figure = plt.figure(figsize=(14, 5.4))
    grid = figure.add_gridspec(2, 2, width_ratios=[1.3, 1])
    left: Axes = figure.add_subplot(grid[:, 0])
    prefill_axis: Axes = figure.add_subplot(grid[0, 1])
    vram_axis: Axes = figure.add_subplot(grid[1, 1])

    markers = {"Qwen3.5-0.8B": "o", "Qwen3.5-4B": "s", "Phi-4-mini": "^"}
    for model in models:
        marker = markers[model.spec.label]
        for method in IN_CONTEXT_METHODS:
            row = model.in_context[method]
            left.scatter(row.extra_tokens, row.accuracy, s=70, marker=marker, color=METHOD_COLOURS[method], zorder=3)
        dream = model.dreaming[FRONTIER_DREAM].accuracy
        left.errorbar(
            0, dream.mean, yerr=dream.std, fmt=marker, markersize=8, color=OKABE_ITO["blue"], capsize=3, zorder=3
        )
    savings = "\n".join(
        f"{model.spec.label}: "
        f"{1 - model.in_context['in_context_top15_two_stage'].extra_tokens / model.in_context['in_context_all_100'].extra_tokens:.0%}"
        for model in models
    )
    left.text(
        0.36,
        0.97,
        f"gated MEMORY.md uses fewer tokens than all 100\n{savings}",
        transform=left.transAxes,
        va="top",
        fontsize=8,
    )
    left.set_xlabel("extra prompt tokens per query")
    left.set_ylabel("free form accuracy, out of 20")
    left.set_xlim(-200, max(model.in_context["in_context_all_100"].extra_tokens for model in models) * 1.15)
    left.set_ylim(-1, 21)
    left.set_title("Accuracy against prompt cost")
    handles = [Patch(color=METHOD_COLOURS[method], label=METHOD_LABELS[method]) for method in IN_CONTEXT_METHODS]
    handles.append(Patch(color=OKABE_ITO["blue"], label="salience top 15 dream, sleep LoRA (3 seeds)"))
    handles += [
        plt.Line2D([], [], marker=marker, linestyle="", color="#555555", label=label) for label, marker in markers.items()
    ]
    left.legend(handles=handles, loc="center right")

    chosen = [model for model in models if model.spec.id in LATENCY_MODELS]
    rows: list[tuple[str, str]] = [
        ("in_context_all_100", METHOD_LABELS["in_context_all_100"]),
        ("in_context_top15_two_stage", METHOD_LABELS["in_context_top15_two_stage"]),
        (FRONTIER_DREAM, "salience top 15 dream"),
    ]
    positions = list(range(len(chosen)))
    width = 0.25
    for offset, (method, label) in zip(group_offsets(len(rows), width), rows):
        if method == FRONTIER_DREAM:
            prefill = [model.dreaming[method].prefill_ms or 0.0 for model in chosen]
            # A sleep run's saved peak includes training, so inference VRAM is the no memory peak plus a small adapter.
            vram = [model.in_context["no_memory"].peak_vram_mb / BYTES_PER_GB_OVER_MB for model in chosen]
            colour = OKABE_ITO["blue"]
        else:
            prefill = [model.in_context[method].prefill_ms or 0.0 for model in chosen]
            vram = [model.in_context[method].peak_vram_mb / BYTES_PER_GB_OVER_MB for model in chosen]
            colour = METHOD_COLOURS[method]
        bars = prefill_axis.bar([position + offset for position in positions], prefill, width, color=colour, label=label)
        prefill_axis.bar_label(bars, fmt="%.0f", padding=2, fontsize=7.5)
        bars = vram_axis.bar([position + offset for position in positions], vram, width, color=colour)
        vram_axis.bar_label(bars, fmt="%.1f", padding=2, fontsize=7.5)
    for axis in (prefill_axis, vram_axis):
        axis.set_xticks(positions, [model.spec.label for model in chosen])
    prefill_axis.set_ylabel("prefill, ms")
    prefill_axis.set_ylim(0, max(model.in_context["in_context_all_100"].prefill_ms or 0.0 for model in chosen) * 1.3)
    prefill_axis.set_title("Prompt prefill and inference VRAM")
    prefill_axis.legend(loc="upper right", fontsize=7.5)
    vram_axis.set_ylabel("generation VRAM, GB")
    vram_axis.set_ylim(0, max(model.in_context["in_context_all_100"].peak_vram_mb for model in chosen) / BYTES_PER_GB_OVER_MB * 1.3)
    vram_axis.text(
        0.99, 0.97, "peak while answering, sleep uses the no memory peak", transform=vram_axis.transAxes, ha="right", va="top", fontsize=7
    )
    save(figure, out_dir, "fig3_memory_md_vs_sleep_tradeoff")


def figure_four(
    models: list[ModelSummary],
    out_dir: Path,
) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8))
    positions = list(range(len(models)))
    width = 0.26
    for offset, score in zip(group_offsets(len(PROBE_SCORES), width), PROBE_SCORES):
        aurocs = [model.probe[score].auroc for model in models]
        recalls = [model.probe[score].top10_recall * PROBE_TOP_K for model in models]
        bars = left.bar([position + offset for position in positions], aurocs, width, color=PROBE_COLOURS[score], label=PROBE_LABELS[score])
        left.bar_label(bars, fmt="%.3f", padding=2, fontsize=7.5)
        bars = right.bar([position + offset for position in positions], recalls, width, color=PROBE_COLOURS[score], label=PROBE_LABELS[score])
        right.bar_label(bars, fmt="%.0f", padding=2, fontsize=7.5)
    left.axhline(0.5, color=OKABE_ITO["black"], linestyle="--", linewidth=1, label="chance, 0.50")
    left.set_ylim(0, 1.25)
    left.set_ylabel("AUROC, backend rules vs other departments' rules")
    left.set_title("Hard probe, all 25 messages name Kestrel Labs")
    left.legend(loc="upper center", ncol=2, fontsize=7.5)
    right.axhline(PROBE_TOP_K * PROBE_SIGNALS / PROBE_TOTAL, color=OKABE_ITO["black"], linestyle="--", linewidth=1, label="random pick, 4")
    right.set_ylim(0, PROBE_TOP_K * 1.25)
    right.set_ylabel(f"backend rules among the top {PROBE_TOP_K}")
    right.set_title(f"Top {PROBE_TOP_K} picks out of 25")
    right.legend(loc="upper center", ncol=2, fontsize=7.5)
    for axis in (left, right):
        axis.set_xticks(positions, [model.spec.label for model in models])
    save(figure, out_dir, "fig4_hard_salience_probe")


def show(value: Spread, digits: int) -> str:
    return f"{value.mean:.{digits}f} ± {value.std:.{digits}f}"


def optional_ms(value: Optional[float]) -> str:
    return f"{value:.0f}" if value is not None else "not recorded"


def tables(models: list[ModelSummary]) -> str:
    labels = [model.spec.label for model in models]
    lines = ["# Summary tables", "", "Generated by `scripts/plot_results.py` from `results/**/*.json`. Sleep rows are 3 seed means ± std.", ""]
    lines += ["## AUROC of rules against distractors", "", "| model | surprise, all 90 | salience, all 90 | surprise, Kestrel only | salience, Kestrel only |", "|---|---|---|---|---|"]
    for model in models:
        aurocs = model.aurocs
        lines.append(
            f"| {model.spec.label} | {aurocs['surprise']['overall']:.3f} | {aurocs['salience']['overall']:.3f} | "
            f"{aurocs['surprise']['kestrel_only']:.3f} | {aurocs['salience']['kestrel_only']:.3f} |"
        )
    lines += ["", "## Declarative sleep keyword loss, lower is better", "", "| method | " + " | ".join(labels) + " |", "|---|" + "---|" * len(models)]
    for method in ADVERSARIAL_METHODS:
        lines.append(f"| {METHOD_LABELS[method]} | " + " | ".join(show(model.declarative[method].keyword_loss, 3) for model in models) + " |")
    lines += ["", "## Free form accuracy out of 20, declarative then dreaming", "", "| method | " + " | ".join(labels) + " |", "|---|" + "---|" * len(models)]
    for method in DREAM_METHODS:
        cells = [f"{show(model.declarative[method].accuracy, 1)} → {show(model.dreaming[method].accuracy, 1)}" for model in models]
        lines.append(f"| {METHOD_LABELS[method]} | " + " | ".join(cells) + " |")
    lines += ["", "## Keyword loss, declarative then dreaming", "", "| method | " + " | ".join(labels) + " |", "|---|" + "---|" * len(models)]
    for method in DREAM_METHODS:
        cells = [f"{model.declarative[method].keyword_loss.mean:.3f} → {model.dreaming[method].keyword_loss.mean:.3f}" for model in models]
        lines.append(f"| {METHOD_LABELS[method]} | " + " | ".join(cells) + " |")
    lines += ["", "## General IQ out of 15, declarative then dreaming", "", "| method | " + " | ".join(labels) + " |", "|---|" + "---|" * len(models)]
    for method in DREAM_METHODS:
        cells = [f"{model.declarative[method].general.mean:.1f} → {model.dreaming[method].general.mean:.1f}" for model in models]
        lines.append(f"| {METHOD_LABELS[method]} | " + " | ".join(cells) + " |")
    lines += ["", "## Hard probe, backend rules against other departments' rules", ""]
    lines += ["| model | score | backend rules mean | other rules mean | AUROC | backend rules in top 10 |", "|---|---|---|---|---|---|"]
    for model in models:
        for score in PROBE_SCORES:
            row = model.probe[score]
            lines.append(
                f"| {model.spec.label} | {PROBE_LABELS[score]} | {row.signal_mean:.3f} | {row.other_mean:.3f} | "
                f"{row.auroc:.3f} | {row.top10_recall * PROBE_TOP_K:.0f} |"
            )
    lines += ["", "## MEMORY.md against sleep", ""]
    lines += ["| model | method | accuracy /20 | keyword loss | general /15 | extra prompt tokens | prefill ms | generation VRAM GB |", "|---|---|---|---|---|---|---|---|"]
    for model in models:
        for method in IN_CONTEXT_METHODS:
            row = model.in_context[method]
            lines.append(
                f"| {model.spec.label} | {METHOD_LABELS[method]} | {row.accuracy} | {row.keyword_loss:.3f} | {row.general} | "
                f"{row.extra_tokens:.0f} | {optional_ms(row.prefill_ms)} | {row.peak_vram_mb / BYTES_PER_GB_OVER_MB:.1f} |"
            )
        dream = model.dreaming[FRONTIER_DREAM]
        lines.append(
            f"| {model.spec.label} | salience top 15 dream | {show(dream.accuracy, 1)} | {show(dream.keyword_loss, 3)} | "
            f"{show(dream.general, 1)} | 0 | {optional_ms(dream.prefill_ms)} | same as no memory |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    out_dir: Path = parser.parse_args().out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    models = [load_model(spec) for spec in MODELS]
    style()
    figure_one(models, out_dir)
    figure_two(models, out_dir)
    figure_three(models, out_dir)
    figure_four(models, out_dir)
    (out_dir / "summary_tables.md").write_text(tables(models), encoding="utf-8")
    print(f"Wrote four figures and summary_tables.md to {out_dir}")


if __name__ == "__main__":
    main()
