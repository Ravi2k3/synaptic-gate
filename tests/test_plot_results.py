import subprocess
import sys
from pathlib import Path

ROOT_DIR: Path = Path(__file__).resolve().parents[1]
SCRIPT: Path = ROOT_DIR / "scripts" / "plot_results.py"
FIGURES: tuple[str, ...] = (
    "fig1_noisy_tv_collapse",
    "fig2_dreaming_closes_the_gap",
    "fig3_memory_md_vs_sleep_tradeoff",
    "fig4_hard_salience_probe",
)


def test_plot_script_writes_every_figure_and_the_tables(tmp_path: Path) -> None:
    subprocess.run([sys.executable, str(SCRIPT), "--out-dir", str(tmp_path)], check=True)
    for name in FIGURES:
        for suffix in (".png", ".svg"):
            figure = tmp_path / f"{name}{suffix}"
            assert figure.exists(), figure
            assert figure.stat().st_size > 0, figure
    tables = (tmp_path / "summary_tables.md").read_text(encoding="utf-8")
    for model in ("Qwen3.5-0.8B", "Qwen3.5-4B", "Phi-4-mini"):
        assert model in tables
