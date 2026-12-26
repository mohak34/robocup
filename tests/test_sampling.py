import pytest

from robocup.sampling import WINDOW, SnapshotSampler


def test_performance_distribution_and_recent_outcomes() -> None:
    sampler = SnapshotSampler("performance", eval_seed=100)
    sampler.set_pool([0, 5, 10, 15])
    assert sampler.probabilities() == [0.25] * 4
    for seed in range(WINDOW):
        for name, diff in (("snapshot-0", -3), ("snapshot-5", 0), ("snapshot-10", 2)):
            sampler.record(name, seed=seed, done=True, goal_difference=diff)

    # One prior loss, half credit for draws, and 20% uniform exploration.
    weights = [17, 9, 1, 17]
    assert sampler.probabilities() == pytest.approx([0.05 + 0.8 * w / 44 for w in weights])
    assert sampler.diagnostics()["snapshot-5"]["draws"] == WINDOW
    for seed in range(WINDOW):
        sampler.record("snapshot-0", seed=seed, done=True, goal_difference=1)
    assert sampler.probabilities()[0] == sampler.probabilities()[2]
    assert sampler.diagnostics()["snapshot-0"]["losses"] == 0
    sampler.set_pool([5, 10, 15, 20])
    assert "snapshot-0" not in sampler.history
    assert sampler.history["snapshot-5"] == [0] * WINDOW
    assert sampler.history["snapshot-20"] == []


def test_only_completed_training_matches_against_snapshots_count() -> None:
    sampler = SnapshotSampler("performance", eval_seed=100)
    sampler.set_pool([0, 5])
    for seed in (-1, 100, 101):
        sampler.record("snapshot-0", seed=seed, done=True, goal_difference=1)
    for name in ("shape", "chase", "snapshot-10"):
        sampler.record(name, seed=0, done=True, goal_difference=1)
    sampler.record("snapshot-0", seed=0, done=False, goal_difference=1)
    assert sampler.history == {"snapshot-0": [], "snapshot-5": []}
    sampler.record("snapshot-0", seed=99, done=True, goal_difference=1)
    assert sampler.history["snapshot-0"] == [1]
    assert sampler.probabilities()[0] < sampler.probabilities()[1]


def test_history_restore_validates_pool_and_uses_its_order() -> None:
    sampler = SnapshotSampler("performance", eval_seed=100)
    invalid: list[list[int]] = [[], [-1], [0, 0], [5, 0], [True]]
    for indices in invalid:
        with pytest.raises(ValueError, match="snapshot indices"):
            sampler.set_pool(indices)
    sampler.set_pool([0, 5])
    sampler.restore({"snapshot-5": [1], "snapshot-0": [-1]})
    assert sampler.probabilities()[0] > sampler.probabilities()[1]
    for state in (None, [], {}, {"snapshot-0": [], "snapshot-10": []}):
        with pytest.raises(ValueError, match="sampler history"):
            sampler.restore(state)
    for bad in (None, "1", [True], [1.0], [2], [0] * (WINDOW + 1)):
        with pytest.raises(ValueError, match="sampler outcomes"):
            sampler.restore({"snapshot-0": [], "snapshot-5": bad})
