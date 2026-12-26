import json

import pytest

from robocup.env import Match
from robocup.standings import GameResult, _cycles, standings


def game(home: str, away: str, seed: int, margin: int) -> GameResult:
    match = Match(seed=seed)
    match.score = [max(0, margin), max(0, -margin)]
    return GameResult(home, away, seed, (match.metrics(0), match.metrics(1)))


def sweep(winner: str, loser: str, seed: int = 0) -> list[GameResult]:
    return [game(winner, loser, seed, 1), game(loser, winner, seed, -1)]


def test_side_swaps_pooled_accuracy_and_paired_error() -> None:
    games = [
        game("a", "b", 9, -2),
        game("b", "a", 9, 0),
        game("a", "b", 3, 1),
        game("b", "a", 3, -3),
    ]
    games[0].metrics[0].update(pass_attempt=1, pass_complete=1, pass_accuracy=1)
    games[1].metrics[1].update(pass_attempt=3)
    data = json.dumps(standings(games), allow_nan=False)
    for result in games:
        for row in result.metrics:
            cached = dict(sorted(row.items()))
            row.clear()
            row.update(cached)
    assert data == json.dumps(standings(games[::-1]), allow_nan=False)
    report = json.loads(data)
    assert report["games"] == 4
    assert report["seeds"] == [3, 9]
    assert report["seed_count"] == 2
    a = report["head_to_head"]["a"]["b"]
    b = report["head_to_head"]["b"]["a"]
    assert a == report["teams"]["a"]
    assert (a["wins"], a["draws"], a["losses"], a["points"]) == (2, 1, 1, 7)
    assert (a["win"], a["draw"], a["loss"], a["points_per_game"]) == (0.5, 0.25, 0.25, 1.75)
    assert a["pass_accuracy"] == 0.25
    assert b["points"] == 4
    assert a["point_margin"] == -b["point_margin"] == 0.75
    assert a["goal_difference"] == -b["goal_difference"] == 0.5
    assert a["per_seed"] == [
        {"seed": 3, "points_per_game": 3, "point_margin": 3, "goal_difference": 2},
        {"seed": 9, "points_per_game": 0.5, "point_margin": -1.5, "goal_difference": -1},
    ]
    assert a["standard_error"] == {
        "points_per_game": 1.25,
        "point_margin": 2.25,
        "goal_difference": 1.5,
    }


def test_team_error_groups_opponents_sharing_the_same_seed() -> None:
    games = []
    for seed, winner, loser in [(1, "a", "b"), (2, "b", "a")]:
        games.extend(sweep(winner, loser, seed))
        games.extend(sweep(winner, "c", seed))
        games.extend(sweep("c", loser, seed))
    teams = standings(games)["teams"]
    assert isinstance(teams, dict)
    assert teams["a"]["matches"] == 8
    assert teams["a"]["standard_error"]["points_per_game"] == 1.5
    assert teams["c"]["standard_error"]["points_per_game"] == 0


def test_observed_cycle_has_one_orientation_and_no_single_seed_error() -> None:
    games = sweep("c", "b") + sweep("a", "c") + sweep("b", "a")
    result = standings(games)
    dominance = result["dominance"]
    assert isinstance(dominance, dict)
    assert dominance["cycles"] == [["a", "c", "b"]]
    assert dominance["cycle_count"] == 1
    assert dominance["edge_count"] == 3
    teams = result["teams"]
    assert isinstance(teams, dict)
    assert all(set(team["standard_error"].values()) == {None} for team in teams.values())


def test_tied_points_leave_longer_cycle_even_with_unequal_goals() -> None:
    games = sweep("a", "b") + sweep("b", "c") + sweep("c", "d") + sweep("d", "a")
    for home, away in [("a", "c"), ("b", "d")]:
        games.extend([game(home, away, 0, 4), game(away, home, 0, 1)])
    dominance = standings(games)["dominance"]
    assert isinstance(dominance, dict)
    assert dominance["edge_count"] == 4
    assert dominance["tied_pairs"] == 2
    assert dominance["cycles"] == [["a", "b", "c", "d"]]
    games[-2:] = sweep("b", "d")
    dominance = standings(games)["dominance"]
    assert isinstance(dominance, dict)
    assert dominance["cycles"] == [["a", "b", "d"]]


def test_layered_dominance_does_not_expand_every_acyclic_path() -> None:
    # Each tier beats the next, with all other pairs tied. No path returns upstream.
    graph = {
        f"{tier:02}-{i}": {f"{tier + 1:02}-{j}" for j in range(3) if tier < 19}
        for tier in range(20)
        for i in range(3)
    }
    graph["19-1"].add("17-0")
    assert _cycles(graph) == [["17-0", f"18-{i}", "19-1"] for i in range(3)]


def test_reject_incomplete_duplicate_or_invalid_games() -> None:
    pair = sweep("a", "b")
    for games in (
        [],
        pair[:1],
        pair + pair,
        pair + sweep("a", "c"),
        pair + sweep("a", "c") + sweep("b", "c", 1),
        [game("a", "a", 0, 1)],
        [game("a", "b", 0, 1), game("b", "a", 1, -1)],
    ):
        with pytest.raises(ValueError):
            standings(games)
    pair[0].metrics[0]["return"] = float("nan")
    with pytest.raises(ValueError, match="metrics"):
        standings(pair)
