"""Side-balanced round-robin results for a fixed set of policies."""

from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import stdev

from .evaluation import summarize


@dataclass(frozen=True)
class GameResult:
    home: str
    away: str
    seed: int
    metrics: tuple[dict[str, float], dict[str, float]]


def _record(rows: list[dict[str, float]]) -> dict[str, float]:
    wins = int(sum(row["win"] for row in rows))
    draws = int(sum(row["draw"] for row in rows))
    losses = len(rows) - wins - draws
    points = 3 * wins + draws
    return {
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "loss": losses / len(rows),
        "points": points,
        "points_per_game": points / len(rows),
        "point_margin": 3 * (wins - losses) / len(rows),
        "goal_difference": sum(row["goal_difference"] for row in rows) / len(rows),
    }


def _report(by_seed: dict[int, list[dict[str, float]]]) -> tuple[dict[str, object], bool]:
    rows = [row for group in by_seed.values() for row in group]
    record = _record(rows)
    rates = ("points_per_game", "point_margin", "goal_difference")
    paired = []
    for seed, group in by_seed.items():
        unit = _record(group)
        paired.append({"seed": seed, **{key: unit[key] for key in rates}})
    n = len(paired)
    report = {
        **dict(sorted(summarize(rows).items())),
        **record,
        "per_seed": paired,
        "standard_error": {
            key: float(f"{stdev(row[key] for row in paired) / sqrt(n):.3g}") if n > 1 else None
            for key in rates
        },
    }
    return report, record["wins"] > record["losses"]


def _cycles(beats: dict[str, set[str]]) -> list[list[str]]:
    """Count each directed triangle once, plus longer cycles without a decisive chord."""
    cycles = []
    incoming: dict[str, set[str]] = {name: set() for name in beats}
    for name, beaten in beats.items():
        for opponent in beaten:
            incoming[opponent].add(name)
    for first, opponents in beats.items():
        # Only explore vertices that can return to the lexically smallest cycle member.
        reachable = set()
        stack = [first]
        while stack:
            for predecessor in incoming[stack.pop()]:
                if predecessor > first and predecessor not in reachable:
                    reachable.add(predecessor)
                    stack.append(predecessor)
        paths = [[first, other] for other in opponents & reachable]
        while paths:
            path = paths.pop()
            for end in beats[path[-1]] & reachable:
                if end in path:
                    continue
                if any(end in beats[p] or p in beats[end] for p in path[1:-1]):
                    continue
                if first in beats[end]:
                    cycles.append([*path, end])
                elif end not in opponents:
                    paths.append([*path, end])
    return sorted(cycles)


def standings(games: list[GameResult]) -> dict[str, object]:
    """Aggregate every ordered pair once per seed; each row is from its team's perspective."""
    if not games:
        raise ValueError("empty round robin")
    fixtures = {}
    fields = games[0].metrics[0].keys()
    if not {"win", "draw", "goal_difference", "pass_attempt", "pass_complete"} <= fields:
        raise ValueError("missing game metrics")
    for game in games:
        if not game.home.strip() or not game.away.strip() or game.home == game.away:
            raise ValueError("need two distinct policy names")
        if type(game.seed) is not int or game.seed < 0:
            raise ValueError("invalid game seed")
        key = (game.home, game.away, game.seed)
        if key in fixtures:
            raise ValueError(f"duplicate game: {key}")
        home, away = game.metrics
        if home.keys() != fields or away.keys() != fields:
            raise ValueError(f"inconsistent game metrics: {key}")
        if home["goal_difference"] != -away["goal_difference"]:
            raise ValueError(f"inconsistent goal differences: {key}")
        for row in game.metrics:
            diff = row["goal_difference"]
            if (
                not all(isfinite(value) for value in row.values())
                or row["win"] != (diff > 0)
                or row["draw"] != (diff == 0)
            ):
                raise ValueError(f"invalid game metrics: {key}")
        fixtures[key] = game.metrics

    names = sorted({name for game in games for name in (game.home, game.away)})
    seeds = sorted({game.seed for game in games})
    if len(fixtures) != len(names) * (len(names) - 1) * len(seeds):
        raise ValueError("incomplete round robin: need both sides of every pair on every seed")

    teams = {}
    head_to_head = {}
    beats: dict[str, set[str]] = {name: set() for name in names}
    for name in names:
        overall: dict[int, list[dict[str, float]]] = {seed: [] for seed in seeds}
        opponents = {}
        for other in names:
            if name == other:
                continue
            paired = {}
            for seed in seeds:
                rows = [fixtures[name, other, seed][0], fixtures[other, name, seed][1]]
                paired[seed] = rows
                overall[seed].extend(rows)
            opponents[other], won = _report(paired)
            if won:
                beats[name].add(other)
        teams[name], _ = _report(overall)
        head_to_head[name] = opponents

    cycles = _cycles(beats)
    edges = sum(map(len, beats.values()))
    return {
        "games": len(games),
        "seeds": seeds,
        "seed_count": len(seeds),
        "uncertainty": (
            "Sample standard errors of per-game means across independent seeds, grouping both "
            "sides and all included opponents. Undefined for one seed; few seeds or zero "
            "observed variation give little evidence about new seeds."
        ),
        "teams": teams,
        "head_to_head": head_to_head,
        "dominance": {
            "rule": "Strictly more head-to-head points (3/1/0). Observed chordless cycles only.",
            "edge_count": edges,
            "tied_pairs": len(names) * (len(names) - 1) // 2 - edges,
            "cycle_count": len(cycles),
            "cycles": cycles,
        },
    }
