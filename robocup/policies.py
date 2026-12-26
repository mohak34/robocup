"""Scripted policies use precisely the inputs available to a decentralized actor."""

from collections.abc import Callable

import numpy as np

from .env import SCALE, SIGHT
from .types import HALF_X, KICK_SPEED, REACH, Array, N

Policy = Callable[[Array], Array]


def _unit(delta: Array) -> Array:
    return delta / max(float(np.linalg.norm(delta)), 1e-9)


def _lane(start: Array, end: Array, defenders: Array) -> float:
    """Minimum perpendicular clearance along the segment."""
    delta = end - start
    t = np.clip(((defenders - start) @ delta) / max(delta @ delta, 1e-9), 0, 1)
    return float(np.min(np.linalg.norm(defenders - start - t[:, None] * delta, axis=1), initial=6))


def _shape(row: Array) -> Array:
    me = int(np.argmax(row[5:8]))
    pos, ball = row[:2] * SCALE, row[8:10] * SCALE
    velocity = row[10:12] * KICK_SPEED
    slots = row[14:].reshape(-1, 6)
    locations = pos + slots[:, 1:3] * SIGHT
    teammates = {
        i: locations[j] for j, i in enumerate(k for k in range(N) if k != me) if slots[j, 0]
    }
    opponents = locations[N - 1 :][slots[N - 1 :, 0] > 0]
    distance = np.linalg.norm(ball - pos)
    intercept = ball + np.clip(distance / 6, 0, 0.45) * velocity
    action = np.zeros(4)
    if distance <= REACH and not row[4]:
        shots = [np.array([HALF_X, y]) for y in (-0.91, 0.91, 0.0)]
        aim = max(shots, key=lambda s: _lane(ball, s, opponents) - 0.02 * abs(s[1]))
        clearance = _lane(ball, aim, opponents)
        # Advance through a free teammate if a long shot is blocked or premature.
        for mate in sorted(teammates.values(), key=lambda v: -v[0]):
            length = np.linalg.norm(mate - ball)
            if (
                mate[0] > ball[0] + 0.65
                and 1 < length < 5.2
                and (clearance < 0.48 or ball[0] < 0)
                and _lane(ball, mate, opponents) > 0.55
            ):
                action[2:] = _unit(mate - ball) * min(0.98, 0.55 + length * 0.085)
                break
        else:
            action[2:] = _unit(aim - ball)
    if me == 0 and (ball[0] > -3.8 or abs(ball[1]) > 2.25):
        target = np.array([-5.28, np.clip(0.55 * intercept[1], -1.02, 1.02)])
    elif me != 0 and any(
        i != 0 and np.linalg.norm(mate - intercept) + 0.15 < np.linalg.norm(pos - intercept)
        for i, mate in teammates.items()
    ):
        # Run ahead on the opposite flank; close in when defending.
        target = np.array([np.clip(ball[0] + 2.3, -2.6, 4.45), -1.65 if ball[1] > 0 else 1.65])
        if velocity @ (pos - ball) > 0 and _lane(ball, ball + velocity, pos[None]) < 0.75:
            target = intercept
    else:
        target = intercept
    delta = target - pos
    action[:2] = delta / max(float(np.linalg.norm(delta)), 0.45)
    return action


def shape(obs: Array) -> Array:
    return np.stack([_shape(obs[i]) for i in range(N)])


def chase(obs: Array) -> Array:
    actions = np.zeros((N, 4))
    for i in range(N):
        row = obs[i]
        ball = row[8:10] * SCALE
        actions[i, :2] = _unit(ball - row[:2] * SCALE)
        actions[i, 2:] = _unit(np.array([HALF_X, 0.0]) - ball)
    return actions


def idle(obs: Array) -> Array:
    return np.zeros((N, 4))


BASELINES: dict[str, Policy] = {"shape": shape, "chase": chase, "idle": idle}
