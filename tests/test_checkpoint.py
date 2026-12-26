import tomllib
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from robocup.env import OBS_DIM, STATE_DIM
from robocup.train import Config, Trainer, inference, load_policy


def test_snapshot_and_checkpoint_round_trip_without_updates(tmp_path: Path) -> None:
    config = Config(hidden=8, pool_size=2, self_play=1)
    trainer = Trainer(config)
    trainer.iteration = 5
    trainer.freeze()
    trainer.iteration = 10
    trainer.freeze()
    path = tmp_path / "local.pt"
    trainer.save(path)
    obs = np.zeros((3, OBS_DIM))
    expected = inference(trainer.model)(obs)
    choices = [trainer.opponent()[0] for _ in range(8)]
    sampled = trainer.model.act(torch.zeros(3, OBS_DIM))[0]
    np.testing.assert_array_equal(load_policy(path)(obs), expected)
    restored = Trainer.restore(path)
    assert restored.config == config
    assert restored.iteration == 10
    assert [i for i, _ in restored.pool] == [5, 10]
    for _, frozen in restored.pool:
        assert not frozen.training
        for param, trainable in zip(frozen.parameters(), restored.model.parameters(), strict=True):
            assert not param.requires_grad
            assert param.data_ptr() != trainable.data_ptr()
    assert [restored.opponent()[0] for _ in range(8)] == choices
    torch.testing.assert_close(restored.model.act(torch.zeros(3, OBS_DIM))[0], sampled)
    torch.testing.assert_close(
        restored.model.value(torch.ones(STATE_DIM)), trainer.model.value(torch.ones(STATE_DIM))
    )
    assert restored.optimizer.state_dict() == trainer.optimizer.state_dict()


def test_experiment_config() -> None:
    with (Path(__file__).parents[1] / "configs/selfplay.toml").open("rb") as stream:
        assert Config.parse(tomllib.load(stream)) == Config()
    with pytest.raises(ValueError):
        Config(pool_size=0)
    with pytest.raises(ValueError):
        Config(self_play=1.5)
