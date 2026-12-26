"""Recent learner outcomes against the active frozen opponents, in pool order."""

from typing import Literal

Sampling = Literal["uniform", "performance"]
WINDOW = 16
UNIFORM_MIX = 0.2


class SnapshotSampler:
    def __init__(self, mode: Sampling, eval_seed: int) -> None:
        self.mode = mode
        self.eval_seed = eval_seed
        self.history: dict[str, list[int]] = {}

    def set_pool(self, indices: list[int]) -> None:
        """Keep survivors' results, evict departed snapshots and start new ones cold."""
        if (
            not indices
            or any(type(i) is not int or i < 0 for i in indices)
            or indices != sorted(set(indices))
        ):
            raise ValueError("expected strictly increasing snapshot indices")
        names = (f"snapshot-{i}" for i in indices)
        self.history = {name: self.history.get(name, []) for name in names}

    def record(self, name: str, *, seed: int, done: bool, goal_difference: float) -> None:
        if not done or not 0 <= seed < self.eval_seed or name not in self.history:
            return
        results = self.history[name]
        results.append(1 if goal_difference > 0 else -1 if goal_difference < 0 else 0)
        del results[:-WINDOW]

    def probabilities(self) -> list[float]:
        """Conditional on self-play. One prior loss gives unseen opponents full weight."""
        n = len(self.history)
        if self.mode == "uniform":
            return [1 / n] * n
        weights = [
            (1 + results.count(-1) + 0.5 * results.count(0)) / (1 + len(results))
            for results in self.history.values()
        ]
        total = sum(weights)
        return [UNIFORM_MIX / n + (1 - UNIFORM_MIX) * w / total for w in weights]

    def diagnostics(self) -> dict[str, dict[str, float]]:
        """Recent W/D/L from the learner's side and probabilities for the next draw."""
        return {
            name: {
                "wins": results.count(1),
                "draws": results.count(0),
                "losses": results.count(-1),
                "probability": p,
            }
            for (name, results), p in zip(self.history.items(), self.probabilities(), strict=True)
        }

    def restore(self, state: object) -> None:
        if not isinstance(state, dict) or state.keys() != self.history.keys():
            raise ValueError("sampler history must match the frozen pool")
        for results in state.values():
            if (
                not isinstance(results, list)
                or len(results) > WINDOW
                or any(type(r) is not int or r not in (-1, 0, 1) for r in results)
            ):
                raise ValueError("invalid sampler outcomes")
        # Checkpoint dict order must not change which model each probability selects.
        self.history = {name: state[name].copy() for name in self.history}
