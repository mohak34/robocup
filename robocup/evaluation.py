"""Deterministic matches and paired evaluation, independent of the learning backend."""

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

import numpy as np

from .env import Match, MatchConfig, Transition, possession
from .policies import BASELINES, Policy
from .types import N

if TYPE_CHECKING:
    from .replay import Frame


def play(
    game: Match,
    home: Policy,
    away: Policy,
    record: Callable[[Match, Transition], None] | None = None,
) -> None:
    actions = np.empty((2, N, 4), dtype=np.float64)
    while game.tick < game.config.steps:
        obs = game.observe()
        np.stack((home(obs[0]), away(obs[1])), out=actions)
        result = game.step(actions)
        if record:
            record(game, result)


def record_match(game: Match, home: Policy, away: Policy) -> list["Frame"]:
    """Copy the live world each tick, including the scoring frame before any restart."""
    from .replay import Frame

    w = game.world
    frames = [
        Frame(game.tick, w.pos.tolist(), w.ball.tolist(), game.score.copy(), [], possession(w))
    ]

    def record(game: Match, result: Transition) -> None:
        w = result.world
        frames.append(
            Frame(
                game.tick,
                w.pos.tolist(),
                w.ball.tolist(),
                game.score.copy(),
                result.events,
                result.owner,
            )
        )

    play(game, home, away, record)
    return frames


def summarize(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        raise ValueError("need at least one match")
    report = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
    report["matches"] = len(rows)
    report["pass_accuracy"] = sum(r["pass_complete"] for r in rows) / max(
        1, sum(r["pass_attempt"] for r in rows)
    )
    return report


def evaluate(
    policy: Policy,
    config: MatchConfig,
    seeds: range,
    opponents: Iterable[str] = ("chase", "shape"),
) -> dict[str, dict[str, float]]:
    results = {}
    for name in opponents:
        rows = []
        for seed in seeds:
            for team in (0, 1):
                game = Match(config, seed)
                pair = [BASELINES[name], BASELINES[name]]
                pair[team] = policy
                play(game, pair[0], pair[1])
                rows.append(game.metrics(team))
        results[name] = summarize(rows)
    return results
