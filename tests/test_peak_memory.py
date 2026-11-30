import pytest
import torch

from synaptic_gate.showdown import measure_peak_mb, top_k_recall

BYTES_PER_MB: int = 1024**2
LARGE_MB: int = 512
SMALL_MB: int = 8


@pytest.mark.parametrize(
    ("positives", "negatives", "k", "expected"),
    [
        ([0.9, 0.8], [0.1, 0.2, 0.3], 2, 1.0),
        ([0.1, 0.2], [0.8, 0.9], 2, 0.0),
        ([0.9, 0.2], [0.5, 0.1], 2, 0.5),
        ([0.5, 0.5], [0.5, 0.5], 2, 0.0),
        ([0.9, 0.8, 0.7], [0.75], 3, 2 / 3),
    ],
)
def test_top_k_recall_counts_ties_against_the_positives(
    positives: list[float],
    negatives: list[float],
    k: int,
    expected: float,
) -> None:
    assert top_k_recall(positives, negatives, k) == pytest.approx(expected)


@pytest.mark.parametrize("k", [0, 6])
def test_top_k_recall_refuses_an_impossible_k(k: int) -> None:
    with pytest.raises(ValueError):
        top_k_recall([0.9, 0.8], [0.1, 0.2, 0.3], k)


def allocate(megabytes: int) -> int:
    block = torch.empty(megabytes * BYTES_PER_MB, dtype=torch.uint8, device="cuda")
    return block.numel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="peak memory needs the GPU")
def test_each_phase_reports_only_its_own_peak() -> None:
    _, large_peak = measure_peak_mb(lambda: allocate(LARGE_MB))
    result, small_peak = measure_peak_mb(lambda: allocate(SMALL_MB))
    assert result == SMALL_MB * BYTES_PER_MB
    assert large_peak >= LARGE_MB
    assert small_peak < large_peak - LARGE_MB / 2
