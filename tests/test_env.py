import numpy as np
import pytest

from robocup.env import OBS_DIM, SCENARIOS, STATE_DIM, Match, MatchConfig, possession
from robocup.evaluation import evaluate, play
from robocup.policies import chase, idle, shape
from robocup.types import HALF_X, Event


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_reset_reproduces_scripted_trajectory(scenario: str) -> None:
    game = Match(MatchConfig(steps=10, scenario=scenario), seed=17)
    start = game.observe()
    play(game, shape, chase)
    finish = game.state(0)
    stats = game.metrics(1)
    with pytest.raises(RuntimeError):
        game.step(np.zeros((2, 3, 4)))
    np.testing.assert_array_equal(game.reset(17), start)
    play(game, shape, chase)
    np.testing.assert_array_equal(game.state(0), finish)
    assert game.metrics(1) == stats
    assert game.returns.sum() == 0


def test_perception_is_partial_and_side_relative() -> None:
    game = Match()
    w = game.world
    w.pos[0] = [[-5, 0], [-1, 2], [-2, -1]]
    w.pos[1] = -w.pos[0]
    obs = game.observe()
    assert obs.shape == (2, 3, OBS_DIM)
    np.testing.assert_allclose(obs[0], obs[1])
    state = game.state(0)
    assert state.shape == (STATE_DIM,)
    np.testing.assert_allclose(state, game.state(1))
    w.pos[1, 0, 1] += 1
    assert not np.array_equal(state, game.state(0))
    np.testing.assert_array_equal(game.observe()[0, 0], obs[0, 0])
    actions = np.zeros((2, 3, 4))
    actions[:, :, 0] = 1
    game.step(actions)
    assert w.vel[0, 1, 0] > 0 > w.vel[1, 1, 0]


def test_invalid_actions_are_atomic() -> None:
    game = Match()
    state = game.state(0)
    for action in (np.ones((2, 3, 3)), np.full((2, 3, 4), np.nan), np.full((2, 3, 4), 1.01)):
        with pytest.raises(ValueError):
            game.step(action)
        assert game.tick == 0
        np.testing.assert_array_equal(game.state(0), state)


def test_goal_kickoff_and_terminal_score() -> None:
    game = Match(MatchConfig(steps=2, progress=0))
    for i in range(2):
        game.world.ball[:] = [HALF_X - 0.1, 0]
        game.world.ball_vel[:] = [3, 0]
        result = game.step(np.zeros((2, 3, 4)))
        assert result.done == bool(i)
        assert game.score == [i + 1, 0]
        assert result.world.ball[0] >= HALF_X
        np.testing.assert_array_equal(result.rewards, [1, -1])
        if not result.done:
            np.testing.assert_array_equal(game.world.ball, [0, 0])
            assert abs(game.world.pos[1, 2, 0]) < abs(game.world.pos[0, 2, 0])


def passing_lane() -> Match:
    game = Match(MatchConfig(steps=8, progress=0))
    game.world.pos[0] = [[-5, 0], [0, 2], [0, -0.37]]
    game.world.pos[1] = [[5, 0], [3, -2], [3, 2]]
    return game


def test_pass_requires_fired_kick_and_intended_receiver() -> None:
    game = passing_lane()
    action = np.zeros((2, 3, 4))
    action[0, 2, 3] = 1
    first = game.step(action)
    assert first.events == [Event("kick", 0, 2), Event("pass_attempt", 0, 2, 1)]
    assert first.rewards[0] == 0
    play(game, idle, idle)
    assert game.metrics(0)["pass_complete"] == 1
    assert game.returns[0] == game.config.pass_bonus

    blocked = passing_lane()
    blocked.world.pos[1, 2] = [0, 1]
    blocked.step(action)
    play(blocked, idle, idle)
    assert blocked.metrics(1)["interception"] == 1
    assert blocked.metrics(0)["pass_complete"] == 0

    incidental = passing_lane()
    incidental.world.ball_vel[1] = 7
    play(incidental, idle, idle)
    assert incidental.metrics(0)["touch"] > 0
    assert incidental.metrics(0)["pass_attempt"] == 0
    assert incidental.metrics(0)["pass_complete"] == 0


def test_goal_bound_kick_excluded_and_contested_ball_unowned() -> None:
    game = passing_lane()
    game.world.pos[0, 1] = [2, 0]
    assert possession(game.world) == (0, 2)
    game.world.pos[1, 1] = [0, 0.37]
    assert possession(game.world) is None
    action = np.zeros((2, 3, 4))
    action[0, 2, 2] = 1
    assert game.step(action).events == [Event("kick", 0, 2)]


def test_evaluation_pairs_sides_and_counts_draws() -> None:
    result = evaluate(idle, MatchConfig(steps=2), range(2), ["idle"])["idle"]
    assert result["matches"] == 4
    assert result["draw"] == 1
    assert result["win"] == result["pass_accuracy"] == 0
