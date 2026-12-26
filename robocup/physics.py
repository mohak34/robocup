"""One fixed football tick. Actions and velocities are already in pitch coordinates."""

from math import copysign, exp, hypot, sqrt

import numpy as np

from .types import (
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

_BALL = 2 * N
_I, _J = np.triu_indices(_BALL + 1, 1)
_GAP = np.where(_J == _BALL, ROBOT_R + BALL_R, 2 * ROBOT_R)
_CONTACT = _GAP + 1e-10
_LIMIT = np.array([HALF_X, HALF_Y]) - ROBOT_R
_LOWER = -_LIMIT
_INTERIOR = np.array([HALF_X, HALF_Y]) - np.array([ROBOT_R] * _BALL + [BALL_R])[:, None]
_MAX_SPEED = np.array([SPEED] * _BALL + [KICK_SPEED])
_SUBSTEPS = 10  # At most 0.10 m of relative travel per step, even on a head-on shot.
_H = DT / _SUBSTEPS
_DRAG = exp(-0.65 * _H)
_ACCEL = 10.0


def resolve_kick(world: World, kicks: Array) -> Event | None:
    """Advance cooldowns and fire at most one kick, before any body moves."""
    distance = np.linalg.norm(world.pos - world.ball, axis=-1)
    ready = (world.cooldown == 0) & (distance <= REACH + 1e-12)
    np.maximum(world.cooldown - 1, 0, out=world.cooldown)
    if not ready.any():
        return None
    power = np.linalg.norm(kicks, axis=-1)
    ready &= power >= 0.55
    if not ready.any():
        return None

    # Closest first, then hardest. A perfect tie is a standoff, independent of array order.
    power = np.minimum(power, 1.0)
    ready &= distance <= distance[ready].min() + 1e-12
    ready &= power >= power[ready].max() - 1e-12
    winners = np.argwhere(ready)
    if len(winners) == 1:
        team, player = map(int, winners[0])
        kick = kicks[team, player]
        world.ball_vel[:] = kick * (KICK_SPEED / max(1.0, hypot(*kick)))
        world.cooldown[team, player] = COOLDOWN
        return Event("kick", team, player)
    return None


def _boards(pos: Array, vel: Array) -> int | None:
    """Keep robots inside the pitch; only the ball may cross a goal line."""
    robots = pos[:_BALL]
    outside = np.abs(robots) > _LIMIT
    if outside.any():
        vel[:_BALL][outside & (robots * vel[:_BALL] > 0)] = 0
        np.clip(robots, _LOWER, _LIMIT, out=robots)

    ball, speed = pos[_BALL], vel[_BALL]
    x, y = ball
    if abs(y) > HALF_Y - BALL_R:
        ball[1] = copysign(HALF_Y - BALL_R, y)
        if y * speed[1] > 0:
            speed[1] *= -0.8
    if abs(x) <= HALF_X - BALL_R:
        return None
    if abs(y) <= GOAL - BALL_R:
        return int(x < 0) if abs(x) >= HALF_X else None

    # The board ends at a point post. Its exclusion zone is a quarter circle.
    dy = max(GOAL - abs(y), 0.0)
    dx = sqrt(max(0.0, BALL_R**2 - dy**2))
    if abs(x) > HALF_X - dx:
        ball[0] = copysign(HALF_X - dx, x)
        normal = np.array([copysign(dx, x), copysign(dy, y)]) / BALL_R
        speed -= 1.8 * max(0.0, speed @ normal) * normal
    return None


def _contacts(
    pos: Array, vel: Array, events: list[Event], previous: set[int], dp: Array, dv: Array
) -> set[int]:
    """Solve all touching pairs together so a scrum has no first-mover advantage."""
    touched: set[int] = set()
    scorer = _boards(pos, vel)
    for _ in range(16):
        if scorer is not None:
            break
        delta = pos[_J] - pos[_I]
        distance = np.sqrt(np.einsum("ij,ij->i", delta, delta))
        pairs = np.flatnonzero(distance <= _CONTACT)
        if not len(pairs):
            break
        dp.fill(0)
        dv.fill(0)
        for k in pairs:
            i, j = _I[k], _J[k]
            relative = vel[i] - vel[j]
            if distance[k] > 1e-12:
                normal = delta[k] / distance[k]
            else:
                norm = hypot(*relative)
                normal = relative / norm if norm else np.array([1.0, 0.0])
            ball = j == _BALL
            if ball:
                if i not in previous and i not in touched:
                    events.append(Event("touch", *divmod(int(i), N)))
                touched.add(int(i))
            # Robots have four times the ball's mass. Robot-robot contact is inelastic.
            share = 0.2 if ball else 0.5
            shift = max(0.0, _GAP[k] - distance[k]) * normal
            impulse = max(0.0, relative @ normal) * (1.5 if ball else 1.0) * normal
            dp[i] -= share * shift
            dp[j] += (1 - share) * shift
            dv[i] -= share * impulse
            dv[j] += (1 - share) * impulse
        pos += dp
        vel += dv
        vel /= np.maximum(1.0, np.linalg.norm(vel, axis=1) / _MAX_SPEED)[:, None]
        scorer = _boards(pos, vel)
        if np.max(np.abs(dp)) < 1e-7 and np.max(np.abs(dv)) < 1e-7:
            break
    if scorer is not None:
        events.append(Event("goal", scorer))
    return touched


def advance(world: World, actions: Array) -> list[Event]:
    """Mutate one tick, stopping at the first goal. A kick locks out the next COOLDOWN ticks.

    Kick eligibility is sampled once at tick start. Touches mark distinct robot-ball
    contacts within this tick, including sustained contact carried into the tick.
    """
    kick = resolve_kick(world, actions[..., 2:])
    events = [kick] if kick is not None else []
    integrate(world, actions[..., :2], events)
    return events


def _clear_tick(pos: Array, vel: Array) -> bool:
    # Until the first impact, each axis travels at most |v| * DT; drag only slows the ball.
    # Require separation on at least one axis for every pair, with room for rounding.
    travel = np.abs(vel) * DT + 1e-9
    if not np.all(np.abs(pos) + travel < _INTERIOR):
        return False
    gap = np.abs(pos[_J] - pos[_I])
    return bool(np.all(np.any(gap > _CONTACT[:, None] + travel[_I] + travel[_J], axis=1)))


def integrate(world: World, move: Array, events: list[Event]) -> None:
    """Integrate after kick resolution, appending any physical contacts and goal."""
    desired = move * (SPEED / np.maximum(1.0, np.linalg.norm(move, axis=-1, keepdims=True)))
    change = desired - world.vel
    world.vel += change / np.maximum(
        1.0, np.linalg.norm(change, axis=-1, keepdims=True) / (_ACCEL * DT)
    )

    pos = np.empty((_BALL + 1, 2))
    vel = np.empty_like(pos)
    pos[:_BALL], pos[_BALL] = world.pos.reshape(-1, 2), world.ball
    vel[:_BALL], vel[_BALL] = world.vel.reshape(-1, 2), world.ball_vel
    if _clear_tick(pos, vel):
        # Keep the same addition and drag sequence, even in free flight.
        for _ in range(_SUBSTEPS):
            pos += vel * _H
            vel[_BALL] *= _DRAG
    else:
        previous: set[int] = set()
        dp, dv = np.empty_like(pos), np.empty_like(vel)
        for _ in range(_SUBSTEPS):
            pos += vel * _H
            vel[_BALL] *= _DRAG
            previous = _contacts(pos, vel, events, previous, dp, dv)
            if events and events[-1].kind == "goal":
                break
    world.pos[:] = pos[:_BALL].reshape(world.pos.shape)
    world.vel[:] = vel[:_BALL].reshape(world.vel.shape)
    world.ball[:] = pos[_BALL]
    world.ball_vel[:] = vel[_BALL]
