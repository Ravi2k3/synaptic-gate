from pathlib import Path

import pytest

from synaptic_gate.showdown import Condition, RunResult, cached_run


def make_run(
    method: str = "salience_top_k",
    seed: int = 1,
) -> RunResult:
    return RunResult(
        condition=Condition(method=method, buffer_ids=["adv-001"], kept={"signal": 1}),
        buffer_steps=150,
        anchor_steps=150,
        onboarding=[],
        general={"gen-01": True},
        general_responses={"gen-01": "43"},
        lora_norm=17.0,
        wall_time_sec=99.0,
        peak_vram_mb=1838.0,
        seed=seed,
        latency_ms=4200.0,
    )


def test_a_finished_run_is_saved_and_reused_without_running_again(tmp_path: Path) -> None:
    path = tmp_path / "seed1_salience_top_k.json"
    calls: list[int] = []

    def compute() -> RunResult:
        calls.append(1)
        return make_run()

    first = cached_run(path, "salience_top_k", 1, compute)
    second = cached_run(path, "salience_top_k", 1, compute)
    assert calls == [1]
    assert path.exists()
    assert second == first


def test_a_failed_run_leaves_no_file_behind(tmp_path: Path) -> None:
    path = tmp_path / "seed1_salience_top_k.json"

    def compute() -> RunResult:
        raise RuntimeError("CUDA error: out of memory")

    with pytest.raises(RuntimeError):
        cached_run(path, "salience_top_k", 1, compute)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(("method", "seed"), [("random_top_k", 1), ("salience_top_k", 0)])
def test_a_saved_run_for_another_method_or_seed_is_refused(
    tmp_path: Path,
    method: str,
    seed: int,
) -> None:
    path = tmp_path / "run.json"
    cached_run(path, "salience_top_k", 1, make_run)
    with pytest.raises(ValueError):
        cached_run(path, method, seed, make_run)
