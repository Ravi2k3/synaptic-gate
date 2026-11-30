import pytest

from synaptic_gate.plasticity import consolidation_order, sleep_schedule

SEED: int = 0


@pytest.mark.parametrize(("buffer_size", "anchor_count", "total_steps"), [(10, 10, 300), (100, 10, 300), (3, 5, 7)])
def test_buffer_and_anchor_steps_alternate_strictly(
    buffer_size: int,
    anchor_count: int,
    total_steps: int,
) -> None:
    schedule = sleep_schedule(buffer_size, anchor_count, total_steps, SEED)
    assert len(schedule) == total_steps
    assert [kind for kind, _ in schedule] == ["buffer" if step % 2 == 0 else "anchor" for step in range(total_steps)]


@pytest.mark.parametrize("buffer_size", [10, 100])
def test_anchor_share_is_half_whatever_the_buffer_size(buffer_size: int) -> None:
    schedule = sleep_schedule(buffer_size, 10, 300, SEED)
    assert sum(kind == "anchor" for kind, _ in schedule) == 150


def test_each_side_cycles_through_its_own_shuffled_passes() -> None:
    schedule = sleep_schedule(10, 4, 60, SEED)
    buffer_indices = [index for kind, index in schedule if kind == "buffer"]
    anchor_indices = [index for kind, index in schedule if kind == "anchor"]
    for start in range(0, 30, 10):
        assert sorted(buffer_indices[start : start + 10]) == list(range(10))
    for start in range(0, 28, 4):
        assert sorted(anchor_indices[start : start + 4]) == list(range(4))


def test_odd_total_gives_the_buffer_the_extra_step() -> None:
    schedule = sleep_schedule(10, 10, 7, SEED)
    assert sum(kind == "buffer" for kind, _ in schedule) == 4
    assert sum(kind == "anchor" for kind, _ in schedule) == 3


def test_without_anchors_the_schedule_is_the_plain_buffer_order() -> None:
    schedule = sleep_schedule(10, 0, 25, SEED)
    assert schedule == [("buffer", index) for index in consolidation_order(10, 25, SEED)]


def test_without_a_buffer_every_step_is_an_anchor_step() -> None:
    schedule = sleep_schedule(0, 10, 150, SEED)
    assert len(schedule) == 150
    assert all(kind == "anchor" for kind, _ in schedule)


def test_schedule_is_seeded() -> None:
    assert sleep_schedule(10, 10, 40, SEED) == sleep_schedule(10, 10, 40, SEED)
    assert sleep_schedule(10, 10, 40, SEED) != sleep_schedule(10, 10, 40, SEED + 1)


def test_buffer_and_anchor_orders_are_not_locked_together() -> None:
    schedule = sleep_schedule(10, 10, 20, SEED)
    buffer_indices = [index for kind, index in schedule if kind == "buffer"]
    anchor_indices = [index for kind, index in schedule if kind == "anchor"]
    assert buffer_indices != anchor_indices


@pytest.mark.parametrize(("buffer_size", "anchor_count", "total_steps"), [(0, 0, 5), (10, 10, 0)])
def test_empty_work_is_rejected(
    buffer_size: int,
    anchor_count: int,
    total_steps: int,
) -> None:
    with pytest.raises(ValueError):
        sleep_schedule(buffer_size, anchor_count, total_steps, SEED)
