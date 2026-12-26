import random
import tomllib
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from robocup.env import OBS_DIM, STATE_DIM
from robocup.sampling import Sampling
from robocup.train import Config, Trainer, _checkpoint, inference, load_policy


@pytest.mark.parametrize("sampling", ["uniform", "performance"])
def test_snapshot_and_checkpoint_round_trip_without_updates(
    tmp_path: Path, sampling: Sampling
) -> None:
    config = Config(seed=7, hidden=8, pool_size=2, self_play=1, sampling=sampling)
    trainer = Trainer(config)
    trainer.iteration = 5
    trainer.freeze()
    trainer.sampler.record("snapshot-5", seed=0, done=True, goal_difference=1)
    trainer.iteration = 10
    trainer.freeze()
    trainer.freeze()
    assert trainer.sampler.history == {"snapshot-5": [1], "snapshot-10": []}
    assert trainer.sampler.probabilities() == pytest.approx(
        [0.5, 0.5] if sampling == "uniform" else [11 / 30, 19 / 30]
    )
    trainer.opponent()
    path = tmp_path / "local.pt"
    trainer.save(path)
    obs = np.zeros((3, OBS_DIM))
    expected = inference(trainer.model)(obs)
    reference = random.Random()
    reference.setstate(trainer.rng.getstate())
    choices = [trainer.opponent()[0] for _ in range(8)]
    if sampling == "performance":
        for choice in choices:
            reference.random()  # self-play gate
            assert choice == ("snapshot-5" if reference.random() < 11 / 30 else "snapshot-10")
    sampled = trainer.model.act(torch.zeros(3, OBS_DIM))[0]
    np.testing.assert_array_equal(load_policy(path)(obs), expected)
    restored = Trainer.restore(path)
    assert restored.config == config
    assert restored.iteration == 10
    assert restored.sampler.history == trainer.sampler.history
    assert [i for i, _ in restored.pool] == [5, 10]
    for _, frozen in restored.pool:
        assert not frozen.training
        for param, trainable in zip(frozen.parameters(), restored.model.parameters(), strict=True):
            assert not param.requires_grad
            assert param.data_ptr() != trainable.data_ptr()
    assert [restored.opponent()[0] for _ in range(8)] == choices
    assert restored.rng.getstate() == trainer.rng.getstate()
    torch.testing.assert_close(restored.model.act(torch.zeros(3, OBS_DIM))[0], sampled)
    torch.testing.assert_close(
        restored.model.value(torch.ones(STATE_DIM)), trainer.model.value(torch.ones(STATE_DIM))
    )
    assert restored.optimizer.state_dict() == trainer.optimizer.state_dict()


def test_legacy_checkpoint_and_uniform_random_stream(tmp_path: Path) -> None:
    trainer = Trainer(Config(hidden=8))
    trainer.iteration = 5
    trainer.freeze()
    path = tmp_path / "legacy.pt"
    trainer.save(path)
    data = _checkpoint(path)
    del data["config"]["sampling"], data["sampler"]
    torch.save(data, path)
    restored = Trainer.restore(path)
    assert restored.config.sampling == "uniform"
    assert restored.sampler.history == {"snapshot-0": [], "snapshot-5": []}
    rng = random.Random(restored.config.seed)
    for _ in range(24):
        assert restored.rng.randrange(restored.config.eval_seed) == rng.randrange(1000000)
        options = ("snapshot-0", "snapshot-5") if rng.random() < 0.7 else ("shape", "chase")
        assert restored.opponent()[0] == rng.choice(options)


def test_rejects_missing_sampler_and_duplicate_snapshot_ids(tmp_path: Path) -> None:
    path = tmp_path / "bad.pt"
    Trainer(Config(hidden=8, sampling="performance")).save(path)
    data = _checkpoint(path)
    history = data.pop("sampler")
    torch.save(data, path)
    with pytest.raises(ValueError, match="sampler history"):
        Trainer.restore(path)
    data["sampler"] = history
    data["pool"] *= 2
    torch.save(data, path)
    with pytest.raises(ValueError, match="snapshot indices"):
        Trainer.restore(path)


def test_experiment_config() -> None:
    with (Path(__file__).parents[1] / "configs/selfplay.toml").open("rb") as stream:
        assert Config.parse(tomllib.load(stream)) == Config()
    with pytest.raises(ValueError):
        Config(pool_size=0)
    with pytest.raises(ValueError):
        Config(self_play=1.5)
    with pytest.raises(ValueError, match="sampling"):
        Config.parse({"sampling": "unknown"})
