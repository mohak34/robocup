"""Deterministic matches and paired evaluation, independent of the learning backend."""

from collections.abc import Callable, Iterable

import numpy as np

from .env import Match, MatchConfig, Transition
from .policies import BASELINES, Policy


def play(
    game: Match,
    home: Policy,
    away: Policy,
    record: Callable[[Match, Transition], None] | None = None,
) -> None:
    while game.tick < game.config.steps:
        obs = game.observe()
        result = game.step(np.stack([home(obs[0]), away(obs[1])]))
        if record:
            record(game, result)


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
