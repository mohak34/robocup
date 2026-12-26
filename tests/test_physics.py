import numpy as np
import pytest

from robocup.physics import advance
from robocup.types import (
    BALL_R,
    COOLDOWN,
    DT,
    GOAL,
    HALF_X,
    HALF_Y,
    KICK_SPEED,
    REACH,
    ROBOT_R,
    SPEED,
    Array,
    Event,
    N,
    World,
)


@pytest.fixture
def world() -> World:
    pos = np.array([[[-3, -2], [-3, 0], [-3, 2]], [[3, -2], [3, 0], [3, 2]]], dtype=float)
    return World(
        pos, np.zeros_like(pos), np.zeros(2), np.zeros(2), np.zeros((2, N), dtype=np.int64)
    )


@pytest.fixture
def actions() -> Array:
    return np.zeros((2, N, 4))


def test_world_frame_acceleration_and_diagonal_cap(world: World, actions: Array) -> None:
    actions[:, 1, :2] = [1, 1]
    initial = world.pos[:, 1].copy()
    advance(world, actions)
    np.testing.assert_allclose(world.pos[:, 1] - initial, np.full((2, 2), DT / np.sqrt(2)))
    for _ in range(3):
        advance(world, actions)
    np.testing.assert_allclose(world.vel[:, 1], np.full((2, 2), SPEED / np.sqrt(2)))


def test_kick_threshold_range_and_cooldown(world: World, actions: Array) -> None:
    world.pos[0, 0] = [-REACH - 0.001, 0]
    actions[0, 0, 2] = 1
    assert advance(world, actions) == []
    world.pos[0, 0] = [-REACH, 0]
    actions[0, 0, 2] = 0.549
    assert advance(world, actions) == []
    actions[0, 0, 2] = 0.55
    assert advance(world, actions) == [Event("kick", 0, 0)]
    assert 0.5 * KICK_SPEED < world.ball_vel[0] < 0.55 * KICK_SPEED
    for remaining in range(COOLDOWN, 0, -1):
        assert world.cooldown[0, 0] == remaining
        world.ball[:] = world.ball_vel[:] = 0
        assert advance(world, actions) == []
    assert advance(world, actions) == [Event("kick", 0, 0)]


def test_contested_kick_has_no_team_order_advantage(world: World, actions: Array) -> None:
    world.pos[:, 2] = [[-0.47, 0], [0.47, 0]]
    actions[:, 2, 2:] = [[1, 1], [-1, -1]]
    assert advance(world, actions) == []
    world.pos[1, 2, 0] = 0.35
    assert advance(world, actions) == [Event("kick", 1, 2)]
    assert world.cooldown.sum() == world.cooldown[1, 2] == COOLDOWN
    assert world.ball_vel[1] < 0
    assert 0.9 * KICK_SPEED < np.linalg.norm(world.ball_vel) < KICK_SPEED


def test_shot_hits_defender_in_same_tick(world: World, actions: Array) -> None:
    world.pos[0, 2] = [-0.4, 0]
    world.pos[1, 0] = [0.36, 0]
    actions[0, 2, 2] = 1
    assert advance(world, actions) == [
        Event("kick", 0, 2),
        Event("touch", 1, 0),
        Event("touch", 0, 2),
    ]
    assert world.vel[0, 2, 0] < 0 < world.vel[1, 0, 0] <= SPEED
    assert world.pos[1, 0, 0] - world.ball[0] >= ROBOT_R + BALL_R


@pytest.mark.parametrize(("side", "team"), [(1, 0), (-1, 1)])
def test_goal_stops_tick_at_line(world: World, actions: Array, side: int, team: int) -> None:
    world.ball[:] = [side * (HALF_X - 0.05), GOAL - BALL_R - 0.01]
    world.ball_vel[0] = side * KICK_SPEED
    actions[0, 0, 0] = 1
    assert advance(world, actions) == [Event("goal", team)]
    assert HALF_X <= side * world.ball[0] < HALF_X + 0.08
    assert -3 < world.pos[0, 0, 0] < -3 + DT


@pytest.mark.parametrize("y", [GOAL - BALL_R / 2, GOAL + 0.1])
def test_post_and_end_board_rebound(world: World, actions: Array, y: float) -> None:
    world.ball[:] = [HALF_X - 0.2, y]
    world.ball_vel[0] = KICK_SPEED
    assert advance(world, actions) == []
    assert world.ball_vel[0] < 0
    assert (world.ball_vel[1] < 0) == (y < GOAL)


def test_pinned_ball_releases_without_repeated_touches(world: World, actions: Array) -> None:
    world.ball[1] = HALF_Y - BALL_R
    world.pos[1, 0] = [0, HALF_Y - 2 * BALL_R - ROBOT_R]
    actions[1, 0, 1] = 1
    assert advance(world, actions) == [Event("touch", 1, 0)]
    assert world.ball[1] <= HALF_Y - BALL_R
    assert world.ball[1] - world.pos[1, 0, 1] >= ROBOT_R + BALL_R - 1e-5
    actions[1, 0] = [0, -1, 1, 0]
    assert advance(world, actions) == [Event("kick", 1, 0)]
    assert 0.9 * KICK_SPEED < np.linalg.norm(world.ball_vel) < KICK_SPEED


def test_symmetric_three_robot_collision(world: World, actions: Array) -> None:
    world.pos[0] = [[-0.5, 1], [0, 1], [0.5, 1]]
    actions[0, :, 0] = [1, 0, -1]
    assert advance(world, actions) == []
    np.testing.assert_allclose(world.pos[0, :, 0], [-2 * ROBOT_R, 0, 2 * ROBOT_R], atol=1e-6)
    np.testing.assert_allclose(world.vel[0], 0, atol=1e-6)
