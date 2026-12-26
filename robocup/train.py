"""CPU MAPPO with complete-match rollouts and a bounded frozen opponent pool."""

import argparse
import json
import math
import pickle
import random
import tomllib
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Self

import numpy as np
import torch
from torch import Tensor

from .env import OBS_DIM, STATE_DIM, Match, MatchConfig
from .evaluation import evaluate, summarize
from .mappo import ActorCritic, PPOConfig, gae, update
from .policies import BASELINES, Policy
from .sampling import Sampling, SnapshotSampler
from .storage import atomic_output
from .types import Array, N


@dataclass(frozen=True)
class Config:
    match: MatchConfig = field(default_factory=MatchConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    seed: int = 42
    hidden: int = 128
    matches: int = 4
    learning_rate: float = 0.0003
    gamma: float = 0.99
    lam: float = 0.95
    snapshot_every: int = 5
    pool_size: int = 8
    self_play: float = 0.7
    eval_every: int = 10
    eval_seed: int = 1000000
    eval_pairs: int = 3
    sampling: Sampling = "uniform"

    def __post_init__(self) -> None:
        for i in (
            self.hidden,
            self.matches,
            self.snapshot_every,
            self.pool_size,
            self.eval_every,
            self.eval_pairs,
            self.ppo.epochs,
            self.ppo.minibatch_size,
        ):
            if type(i) is not int or i < 1:
                raise ValueError("sizes, counts and periods must be positive integers")
        if (
            type(self.seed) is not int
            or type(self.eval_seed) is not int
            or not 0 <= self.seed < self.eval_seed < 2**63
            or self.matches * self.match.steps < 2
        ):
            raise ValueError("invalid seed range or fewer than two rollout steps")
        if self.sampling not in ("uniform", "performance"):
            raise ValueError("sampling must be uniform or performance")
        for x in (self.self_play, self.gamma, self.lam):
            if not 0 <= x <= 1:
                raise ValueError("self_play, gamma and lam must be in [0, 1]")
        for x in (self.learning_rate, self.ppo.max_grad_norm, self.ppo.clip):
            if not math.isfinite(x) or x <= 0:
                raise ValueError("learning rate, clip and max gradient norm must be positive")
        for x in (self.ppo.entropy_coef, self.ppo.value_coef):
            if not math.isfinite(x) or x < 0:
                raise ValueError("invalid loss coefficient")

    @classmethod
    def parse(cls, data: dict) -> Self:
        if not isinstance(data, dict):
            raise ValueError("expected a training configuration table")
        fields = data.copy()
        try:
            return cls(
                match=MatchConfig(**fields.pop("match", {})),
                ppo=PPOConfig(**fields.pop("ppo", {})),
                **fields,
            )
        except TypeError as exc:
            raise ValueError(f"invalid training configuration: {exc}") from exc


def inference(model: ActorCritic) -> Policy:
    actor = model.actor

    @torch.inference_mode()
    def policy(obs: Array) -> Array:
        action = actor(torch.as_tensor(obs, dtype=torch.float32)).tanh()
        return action.numpy().astype(np.float64)

    return policy


def _checkpoint(path: Path, *, mapped: bool = False) -> dict:
    # Only immutable inference inputs use file-backed storage. Old non-ZIP saves need eager IO.
    if mapped:
        with path.open("rb") as stream:
            mapped = stream.read(4) == b"PK\x03\x04"
    try:
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=mapped)
    except (EOFError, pickle.UnpicklingError, RuntimeError) as exc:
        raise ValueError(f"unreadable checkpoint {path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("unsupported checkpoint")
    # Validate dimensions before constructing a network from serialized metadata.
    try:
        width = data["config"]["hidden"]
        if type(width) is not int or width < 1:
            raise ValueError("invalid checkpoint width")
        for state in [data["model"], *(state for _, state in data["pool"])]:
            for branch, size in (("actor", OBS_DIM), ("critic", STATE_DIM)):
                if state[f"{branch}.0.weight"].shape != (width, size) or state[
                    f"{branch}.2.weight"
                ].shape != (width, width):
                    raise ValueError("checkpoint width disagrees with model tensors")
    except (TypeError, AttributeError, KeyError) as exc:
        raise ValueError("invalid checkpoint structure") from exc
    return data


def _finite_model(model: ActorCritic) -> None:
    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all():
            raise ValueError(f"non-finite model parameter: {name}")


def load_model(path: Path, snapshot: int | None = None) -> ActorCritic:
    """Copy one network out of a checkpoint without consuming the learner's random stream."""
    data = _checkpoint(path, mapped=True)
    state = data["model"]
    if snapshot is not None:
        matches = [params for step, params in data["pool"] if step == snapshot]
        if len(matches) != 1:
            raise ValueError(f"expected exactly one frozen snapshot at iteration {snapshot}")
        state = matches[0]
    with torch.random.fork_rng(devices=[]):
        model = ActorCritic(OBS_DIM, STATE_DIM, data["config"]["hidden"])
    model.load_state_dict(state)
    _finite_model(model)
    return model.eval().requires_grad_(False)


def load_policy(path: Path) -> Policy:
    return inference(load_model(path))


@dataclass
class Batch:
    obs: Tensor
    states: Tensor
    raw: Tensor
    log_probs: Tensor
    values: Tensor
    advantages: Tensor
    returns: Tensor


class Trainer:
    def __init__(self, config: Config) -> None:
        self.config = config
        torch.manual_seed(config.seed)
        self.rng = random.Random(config.seed)
        self.model = ActorCritic(OBS_DIM, STATE_DIM, config.hidden)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)
        self.iteration = 0
        self.pool: list[tuple[int, ActorCritic]] = []
        self.sampler = SnapshotSampler(config.sampling, config.eval_seed)
        self.freeze()

    def freeze(self) -> None:
        if self.pool and self.iteration < self.pool[-1][0]:
            raise ValueError("cannot freeze an earlier iteration")
        if self.pool and self.pool[-1][0] == self.iteration:
            return
        _finite_model(self.model)
        snapshot = deepcopy(self.model).eval().requires_grad_(False)
        self.pool.append((self.iteration, snapshot))
        self.pool = self.pool[-self.config.pool_size :]
        self.sampler.set_pool([i for i, _ in self.pool])

    def opponent(self) -> tuple[str, Policy]:
        if self.rng.random() < self.config.self_play:
            if self.config.sampling == "uniform":
                # choice and choices consume the generator differently, even at equal weights.
                index, model = self.rng.choice(self.pool)
            else:
                index, model = self.rng.choices(self.pool, weights=self.sampler.probabilities())[0]
            return f"snapshot-{index}", inference(model)
        name = self.rng.choice(("shape", "chase"))
        return name, BASELINES[name]

    @torch.no_grad()
    def collect(self) -> tuple[Batch, list[dict[str, float]], list[str]]:
        c = self.config
        length = c.match.steps
        steps = c.matches * length
        # Match-major storage: each CPU tensor owns its rollout, including after the next collect.
        observations = torch.empty((steps, N, OBS_DIM), dtype=torch.float32)
        states = torch.empty((steps, STATE_DIM), dtype=torch.float32)
        raw = torch.empty((steps, N, 4), dtype=torch.float32)
        logs = torch.empty((steps, N), dtype=torch.float32)
        rewards = torch.empty((c.matches, length), dtype=torch.float32)
        dones = torch.empty((c.matches, length), dtype=torch.bool)
        local, shared = observations.numpy(), states.numpy()
        reward_rows, done_rows = rewards.numpy(), dones.numpy()
        pair = np.empty((2, N, 4), dtype=np.float64)
        rows, opponents = [], []
        for i in range(c.matches):
            side = (self.iteration * c.matches + i) % 2
            seed = self.rng.randrange(c.eval_seed)
            game = Match(c.match, seed)
            name, other = self.opponent()
            opponents.append(name)
            # Keep the sampling order: performance weights change after every completed match.
            for tick in range(length):
                t = i * length + tick
                obs = game.observe()
                local[t] = obs[side]
                shared[t] = game.state(side)
                actions, latent, log_prob = self.model.act(observations[t])
                opponent_actions = other(obs[1 - side])
                if actions.shape != (N, 4) or opponent_actions.shape != (N, 4):
                    raise ValueError("both policies must return [3,4] actions")
                pair[side] = actions.numpy()
                pair[1 - side] = opponent_actions
                result = game.step(pair)
                raw[t] = latent
                logs[t] = log_prob
                reward_rows[i, tick] = result.rewards[side]
                done_rows[i, tick] = result.done
            row = game.metrics(side)
            rows.append(row)
            self.sampler.record(
                name, seed=seed, done=bool(done_rows[i, -1]), goal_difference=row["goal_difference"]
            )
        values = self.model.value(states)
        # Trace one column per complete match, then restore the actor's flattened row order.
        advantages, returns = gae(
            rewards.T,
            values.view(c.matches, length).T,
            dones.T,
            values.new_zeros((c.matches,)),
            c.gamma,
            c.lam,
        )
        return (
            Batch(
                observations,
                states,
                raw,
                logs,
                values,
                advantages.T.reshape(-1),
                returns.T.reshape(-1),
            ),
            rows,
            opponents,
        )

    def train_iteration(self) -> dict[str, object]:
        batch, rows, opponents = self.collect()
        stats = update(
            self.model,
            self.optimizer,
            batch.obs,
            batch.states,
            batch.raw,
            batch.log_probs,
            batch.values,
            batch.advantages,
            batch.returns,
            self.config.ppo,
        )
        del batch
        self.iteration += 1
        c = self.config
        if self.iteration % c.snapshot_every == 0:
            self.freeze()
        report: dict[str, object] = {
            "iteration": self.iteration,
            "steps": self.iteration * c.match.steps * c.matches,
            "opponents": opponents,
            "sampling": {"mode": c.sampling, "next": self.sampler.diagnostics()},
            "rollout": summarize(rows),
            "ppo": stats,
        }
        if self.iteration % c.eval_every == 0:
            seeds = range(c.eval_seed, c.eval_seed + c.eval_pairs)
            report["evaluation"] = evaluate(inference(self.model), c.match, seeds)
        return report

    def _validate_learner(self) -> None:
        _finite_model(self.model)
        for param, state in self.optimizer.state.items():
            if not isinstance(param, Tensor) or not isinstance(state, dict):
                raise ValueError("invalid Adam parameter state")
            if state and not {"step", "exp_avg", "exp_avg_sq"} <= state.keys():
                raise ValueError("incomplete Adam state")
            for name, value in state.items():
                if name in ("exp_avg", "exp_avg_sq") and (
                    not isinstance(value, Tensor) or value.shape != param.shape
                ):
                    raise ValueError(f"invalid Adam {name} shape")
                if isinstance(value, Tensor):
                    if not torch.isfinite(value).all():
                        raise ValueError(f"non-finite Adam state: {name}")

    def save(self, path: Path) -> None:
        """Save at an iteration boundary, when there are no live matches."""
        self._validate_learner()
        data = {
            "version": 1,
            "config": asdict(self.config),
            "iteration": self.iteration,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "pool": [(i, m.state_dict()) for i, m in self.pool],
            "sampler": self.sampler.history,
            "random": self.rng.getstate(),
            "torch_rng": torch.get_rng_state(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_output(path) as stream:
            torch.save(data, stream)

    @classmethod
    def restore(cls, path: Path) -> Self:
        data = _checkpoint(path)
        config = Config.parse(data["config"])
        iteration = data.get("iteration")
        if type(iteration) is not int or iteration < 0:
            raise ValueError("invalid checkpoint iteration")
        indices = [i for i, _ in data["pool"]]
        sampler = SnapshotSampler(config.sampling, config.eval_seed)
        sampler.set_pool(indices)
        if len(indices) > config.pool_size or indices[-1] > iteration:
            raise ValueError("invalid checkpoint pool size or snapshot iteration")
        # Legacy v1 checkpoints had neither a sampling mode nor results.
        if ("sampler" in data) != ("sampling" in data["config"]):
            raise ValueError("sampler history and sampling mode must be saved together")
        if "sampler" in data:
            sampler.restore(data["sampler"])
        with torch.random.fork_rng(devices=[]):
            trainer = cls(config)
        trainer.iteration = iteration
        trainer.sampler = sampler
        trainer.model.load_state_dict(data["model"])
        trainer.optimizer.load_state_dict(data["optimizer"])
        trainer._validate_learner()
        _, initial = trainer.pool.pop()
        for index, state in data["pool"]:
            frozen = deepcopy(initial) if trainer.pool else initial
            frozen.load_state_dict(state)
            _finite_model(frozen)
            trainer.pool.append((index, frozen))
        trainer.rng.setstate(data["random"])
        torch.set_rng_state(data["torch_rng"])
        return trainer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path)
    source.add_argument("--resume", type=Path)
    parser.add_argument("--until", type=int, required=True, help="total completed iterations")
    parser.add_argument("--out", type=Path, help="checkpoint path (defaults to resume path)")
    args = parser.parse_args()
    torch.set_num_threads(1)
    path: Path = args.out or args.resume
    if not path:
        parser.error("--out required for new run")
    if path.is_symlink() or (path.exists() and not path.is_file()):
        parser.error("checkpoint output must be a regular file")
    if path.exists() and path != args.resume:
        parser.error("checkpoint already exists; use --resume or another --out")
    try:
        if args.resume:
            trainer = Trainer.restore(args.resume)
        else:
            with args.config.open("rb") as stream:
                trainer = Trainer(Config.parse(tomllib.load(stream)))
        path.parent.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(f"cannot start training: {exc}")
    if args.until <= trainer.iteration:
        parser.error("--until must exceed current iteration")
    while trainer.iteration < args.until:
        report = json.dumps(trainer.train_iteration(), allow_nan=False)
        trainer.save(path)
        print(report, flush=True)


if __name__ == "__main__":
    main()
