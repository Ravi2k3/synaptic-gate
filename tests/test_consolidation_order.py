import pytest

from synaptic_gate.plasticity import consolidation_order

SEED: int = 0


@pytest.mark.parametrize(("buffer_size", "total_steps"), [(3, 3), (3, 7), (10, 25), (5, 2), (1, 4)])
def test_each_full_pass_holds_every_message_once(
    buffer_size: int,
    total_steps: int,
) -> None:
    order = consolidation_order(buffer_size, total_steps, SEED)
    assert len(order) == total_steps
    full_passes, remainder = divmod(total_steps, buffer_size)
    for pass_index in range(full_passes):
        assert sorted(order[pass_index * buffer_size : (pass_index + 1) * buffer_size]) == list(range(buffer_size))
    last_pass = order[full_passes * buffer_size :]
    assert len(last_pass) == remainder
    assert len(set(last_pass)) == remainder


def test_order_is_seeded_and_shuffled() -> None:
    assert consolidation_order(10, 30, SEED) == consolidation_order(10, 30, SEED)
    assert consolidation_order(10, 30, SEED) != consolidation_order(10, 30, SEED + 1)
    assert consolidation_order(10, 10, SEED) != list(range(10))


@pytest.mark.parametrize(("buffer_size", "total_steps"), [(0, 5), (3, 0)])
def test_empty_work_is_rejected(
    buffer_size: int,
    total_steps: int,
) -> None:
    with pytest.raises(ValueError):
        consolidation_order(buffer_size, total_steps, SEED)
