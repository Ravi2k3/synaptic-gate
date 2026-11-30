import pytest

from synaptic_gate.showdown import auroc


@pytest.mark.parametrize(
    ("positives", "negatives", "expected"),
    [
        ([0.9, 0.8], [0.1, 0.2, 0.3], 1.0),
        ([0.1, 0.2], [0.8, 0.9], 0.0),
        ([0.5, 0.5], [0.5, 0.5, 0.5], 0.5),
        ([0.9, 0.1], [0.5], 0.5),
        ([0.6], [0.6, 0.2], 0.75),
    ],
)
def test_auroc_counts_pairs_with_ties_as_half(
    positives: list[float],
    negatives: list[float],
    expected: float,
) -> None:
    assert auroc(positives, negatives) == pytest.approx(expected)


@pytest.mark.parametrize(("positives", "negatives"), [([], [0.1]), ([0.1], [])])
def test_auroc_needs_both_sides(
    positives: list[float],
    negatives: list[float],
) -> None:
    with pytest.raises(ValueError):
        auroc(positives, negatives)
