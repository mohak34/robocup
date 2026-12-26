"""Fixed-duration 3v3 matches. All external vectors are in the acting team's frame."""

from dataclasses import dataclass

import numpy as np

from .physics import integrate, resolve_kick
from .types import (
    BALL_R,
    COOLDOWN,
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

SCENARIOS = ("kickoff", "passing", "breakaway", "random")
SIGHT = 5.0
SCALE = np.array([HALF_X, HALF_Y])
OBS_DIM = 14 + 6 * (2 * N - 1)
STATE_DIM = 2 * N * 5 + 4 + 2 + 4
PASS_WINDOW = 15
_SIGN = np.array([1.0, -1.0])[:, None, None]
_IDENTITY = np.eye(N)
# Flat robot indices, friendly team first and self omitted, in observation slot order.
_OTHERS = np.array(
    [
        [
            [side * N + j for side in (team, 1 - team) for j in range(N) if (side, j) != (team, i)]
            for i in range(N)
        ]
        for team in range(2)
    ]
)


@dataclass(frozen=True)
class MatchConfig:
    steps: int = 300
    scenario: str = "kickoff"
    progress: float = 0.08
    pass_bonus: float = 0.02

    def __post_init__(self) -> None:
        if self.scenario not in SCENARIOS or type(self.steps) is not int or self.steps < 1:
            raise ValueError("invalid scenario or match duration")
        for weight in (self.progress, self.pass_bonus):
            if not np.isfinite(weight) or weight < 0:
                raise ValueError("reward weights must be finite and nonnegative")


@dataclass(frozen=True)
class Transition:
    rewards: Array
    done: bool
    events: list[Event]
    owner: tuple[int, int] | None
    # Preserve the scoring frame even though the next observation is a fresh kickoff.
    world: World


def _start(rng: np.random.Generator, scenario: str, first: int) -> World:
    pos = np.array([[[-5.2, 0], [-2.5, 1.6], [-0.8, 0]], [[5.2, 0], [2, -1.5], [1.3, 0]]])
    ball = np.zeros(2)
    if scenario == "passing":
        pos[0] = [[-4.9, 0], [1.3, 1.9], [-1.9, -1.2]]
        pos[1] = [[5.2, 0], [1.4, -1.6], [-0.2, -2.2]]
        ball[:] = [-1.53, -1.2]
    elif scenario == "breakaway":
        pos[0] = [[-5, 0], [-1, 2], [2.5, 1.3]]
        pos[1] = [[5.3, 0], [0.4, -1], [1.1, 1]]
        ball[:] = [2.88, 1.3]
    elif scenario == "random":
        ball[:] = rng.uniform(-0.75 * SCALE, 0.75 * SCALE)
        placed = [ball]
        for robot in pos.reshape(-1, 2):
            while True:
                robot[:] = rng.uniform(-SCALE + ROBOT_R, SCALE - ROBOT_R)
                if np.min(np.linalg.norm(placed - robot, axis=1)) > 2 * ROBOT_R + BALL_R:
                    break
            placed.append(robot)
    else:
        pos += rng.uniform(-0.14, 0.14, pos.shape)
    if first:
        pos = -pos[::-1]
        ball = -ball
    if rng.integers(2):
        pos[..., 1] *= -1
        ball[1] *= -1
    return World(pos, np.zeros_like(pos), ball, np.zeros(2), np.zeros((2, N), dtype=np.int64))


def possession(w: World) -> tuple[int, int] | None:
    """Exclusive control radius; contested and loose frames have no owner."""
    near = np.flatnonzero(np.linalg.norm(w.pos - w.ball, axis=2) <= REACH)
    return divmod(int(near[0]), N) if len(near) == 1 else None


def pass_target(w: World, team: int, player: int, kick: Array) -> int | None:
    """Infer intent only for a fired kick aimed down a teammate's receiving lane."""
    speed = float(np.linalg.norm(kick))
    if speed < 0.55:
        return None
    direction = kick / speed
    if abs(direction[0]) > 1e-8:
        goal_x = HALF_X if team == 0 else -HALF_X
        t = (goal_x - w.ball[0]) / direction[0]
        if t > 0 and abs(w.ball[1] + t * direction[1]) < GOAL:
            return None
    offset = w.pos[team] - w.ball
    along = offset @ direction
    miss = np.linalg.norm(offset - along[:, None] * direction, axis=1)
    candidates = [
        i
        for i in range(N)
        if i != player and 0.9 <= along[i] <= 6 * min(speed, 1.0) and miss[i] <= 0.5
    ]
    return min(candidates, key=lambda i: along[i]) if candidates else None


class Match:
    def __init__(self, config: MatchConfig = MatchConfig(), seed: int = 0) -> None:
        self.config = config
        self._start_match(seed)

    def reset(self, seed: int) -> Array:
        self._start_match(seed)
        return self.observe()

    def _start_match(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.world = _start(self.rng, self.config.scenario, int(self.rng.integers(2)))
        self.tick = 0
        self.score = [0, 0]
        self.pending: tuple[int, int, int, int] | None = None
        self.counts = [
            {
                "kick": 0,
                "touch": 0,
                "pass_attempt": 0,
                "pass_complete": 0,
                "interception": 0,
                "possession": 0,
            }
            for _ in range(2)
        ]
        self.returns = np.zeros(2)

    def _clock(self, team: int) -> tuple[float, float]:
        return (
            1 - self.tick / self.config.steps,
            float(np.tanh((self.score[team] - self.score[1 - team]) / 3)),
        )

    def observe(self) -> Array:
        """Local observations [team, player, feature]. Hidden robot slots are all zero."""
        w = self.world
        obs = np.empty((2, N, OBS_DIM))
        obs[..., :2] = _SIGN * w.pos / SCALE
        obs[..., 2:4] = _SIGN * w.vel / SPEED
        obs[..., 4] = w.cooldown / COOLDOWN
        obs[..., 5:8] = _IDENTITY
        obs[..., 8:10] = _SIGN * w.ball / SCALE
        obs[..., 10:12] = _SIGN * w.ball_vel / KICK_SPEED
        obs[0, :, 12:14] = self._clock(0)
        obs[1, :, 12:14] = self._clock(1)

        slots = obs[..., 14:].reshape(2, N, 2 * N - 1, 6)
        delta = w.pos.reshape(-1, 2)[_OTHERS] - w.pos[:, :, None, :]
        visible = np.linalg.norm(delta, axis=-1) <= SIGHT
        sign = _SIGN[..., None]
        slots[..., 0] = visible
        slots[..., 1:3] = sign * delta / SIGHT
        slots[..., 3:5] = sign * w.vel.reshape(-1, 2)[_OTHERS] / SPEED
        slots[..., 5] = obs[..., 4].reshape(-1)[_OTHERS]
        slots[~visible] = 0
        return obs

    def state(self, team: int) -> Array:
        """Centralized critic only. Friendly robots precede opponents."""
        if team not in (0, 1):
            raise ValueError("team must be 0 or 1")
        w = self.world
        sign = 1 - 2 * team
        order = slice(None, None, sign)
        pending = np.zeros(4)
        if self.pending:
            side, passer, target, start = self.pending
            pending[:] = [
                1 if side == team else -1,
                passer / 2,
                target / 2,
                (self.tick - start) / PASS_WINDOW,
            ]
        return np.concatenate(
            [
                (sign * w.pos[order] / SCALE).ravel(),
                (sign * w.vel[order] / SPEED).ravel(),
                w.cooldown[order].ravel() / COOLDOWN,
                sign * w.ball / SCALE,
                sign * w.ball_vel / KICK_SPEED,
                self._clock(team),
                pending,
            ]
        )

    def _receive(self, team: int, player: int, events: list[Event]) -> None:
        if not self.pending:
            return
        side, passer, target, start = self.pending
        if (side, passer) == (team, player) and self.tick == start:
            return
        if side != team:
            events.append(Event("interception", team, player))
        elif player == target:
            events.append(Event("pass_complete", side, passer, target))
        self.pending = None

    def step(self, actions: Array) -> Transition:
        if self.tick >= self.config.steps:
            raise RuntimeError("match finished; reset before stepping")
        a = np.asarray(actions, dtype=np.float64)
        if a.shape != (2, N, 4) or not np.isfinite(a).all() or np.max(np.abs(a)) > 1:
            raise ValueError("expected finite actions [2,3,4] in [-1,1]")
        a = a * _SIGN
        w = self.world
        old_x = float(w.ball[0])
        self.tick += 1
        if self.pending and self.tick - self.pending[3] > PASS_WINDOW:
            self.pending = None
        events: list[Event] = []
        goal = None
        kick = resolve_kick(w, a[..., 2:])
        physical = []
        target = None
        if kick is not None:
            physical.append(kick)
            t, p = kick.team, kick.player
            # Kick resolution tolerates roundoff at REACH; pass attribution uses strict range.
            if np.linalg.norm(w.pos[t, p] - w.ball, axis=-1) <= REACH:
                target = pass_target(w, t, p, a[t, p, 2:])
        integrate(w, a[..., :2], physical)
        for e in physical:
            if e.kind in ("touch", "kick"):
                self._receive(e.team, e.player, events)
            events.append(e)
            if e.kind == "kick" and target is not None:
                self.pending = (e.team, e.player, target, self.tick)
                events.append(Event("pass_attempt", e.team, e.player, target))
            elif e.kind == "goal":
                goal = e.team
        owner = possession(w) if goal is None else None
        if owner:
            self._receive(*owner, events)
        rewards = self.account(events, owner, float(w.ball[0]) - old_x)
        done = self.tick == self.config.steps
        if goal is not None:
            self.pending = None
            if not done:
                self.world = _start(self.rng, "kickoff", 1 - goal)
        return Transition(rewards, done, events, owner, w)

    def account(
        self, events: list[Event], owner: tuple[int, int] | None, displacement: float
    ) -> Array:
        """Apply one tick of scoring and diagnostics, also used to audit stored trajectories."""
        if owner:
            self.counts[owner[0]]["possession"] += 1
        reward = self.config.progress * displacement / (2 * HALF_X)
        for e in events:
            if e.kind == "goal":
                self.score[e.team] += 1
                reward += 1 - 2 * e.team
            elif e.kind in self.counts[e.team] and e.kind != "possession":
                self.counts[e.team][e.kind] += 1
                if e.kind == "pass_complete":
                    reward += (1 - 2 * e.team) * self.config.pass_bonus
            else:
                raise ValueError(f"unexpected event: {e.kind}")
        rewards = np.array([reward, -reward])
        self.returns += rewards
        return rewards

    def metrics(self, team: int) -> dict[str, float]:
        c = self.counts[team]
        diff = self.score[team] - self.score[1 - team]
        return {
            "goals": self.score[team],
            "conceded": self.score[1 - team],
            "goal_difference": diff,
            "win": int(diff > 0),
            "draw": int(diff == 0),
            "return": float(self.returns[team]),
            **c,
            "possession_fraction": c["possession"] / max(1, self.tick),
            "pass_accuracy": c["pass_complete"] / max(1, c["pass_attempt"]),
        }
