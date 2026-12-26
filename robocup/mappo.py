"""Shared local policy and centralized team value for MAPPO."""

from dataclasses import dataclass
from math import log

import torch
from torch import Tensor, nn
from torch.distributions import Normal
from torch.nn.functional import softplus
from torch.optim import Optimizer


@dataclass(frozen=True)
class PPOConfig:
    epochs: int = 4
    minibatch_size: int = 64  # Timesteps, each containing the whole team.
    clip: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5


def _mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
        nn.Linear(hidden, outputs),
    )


def _log_prob(policy: Normal, raw: Tensor) -> Tensor:
    # Stable log(1 - tanh(raw)**2) even when tanh rounds to +/-1.
    log_det = 2 * (log(2) - raw - softplus(-2 * raw))
    return (policy.log_prob(raw) - log_det).sum(dim=-1)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, state_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.actor = _mlp(obs_dim, hidden, 4)
        self.log_std = nn.Parameter(torch.full((4,), -0.5))
        self.critic = _mlp(state_dim, hidden, 1)

    def _policy(self, obs: Tensor) -> Normal:
        return Normal(self.actor(obs), self.log_std.clamp(-5, 2).exp())

    def act(self, obs: Tensor, deterministic: bool = False) -> tuple[Tensor, Tensor, Tensor]:
        policy = self._policy(obs)
        raw = policy.mean if deterministic else policy.sample()
        return raw.tanh(), raw, _log_prob(policy, raw)

    def evaluate(self, obs: Tensor, raw: Tensor) -> tuple[Tensor, Tensor]:
        policy = self._policy(obs)
        # Estimate bounded-action entropy with a fresh sample from the current policy.
        return _log_prob(policy, raw), -_log_prob(policy, policy.rsample())

    def value(self, state: Tensor) -> Tensor:
        return self.critic(state).squeeze(-1)


@torch.no_grad()
def gae(
    rewards: Tensor, values: Tensor, dones: Tensor, bootstrap: Tensor, gamma: float, lam: float
) -> tuple[Tensor, Tensor]:
    """A done at t cuts both the bootstrap and the advantage trace after t."""
    advantages = torch.empty_like(values)
    trace = torch.zeros_like(bootstrap)
    next_value = bootstrap
    discounts = gamma * dones.logical_not()
    for t in reversed(range(len(values))):
        delta = rewards[t] + discounts[t] * next_value - values[t]
        trace = delta + discounts[t] * lam * trace
        advantages[t] = trace
        next_value = values[t]
    return advantages, advantages + values


def ppo_loss(
    log_probs: Tensor,
    old_log_probs: Tensor,
    values: Tensor,
    old_values: Tensor,
    advantages: Tensor,
    returns: Tensor,
    entropy: Tensor,
    config: PPOConfig,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Clip each player's ratio separately, sharing one advantage and value per timestep."""
    log_ratio = log_probs - old_log_probs
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - config.clip, 1 + config.clip)
    adv = advantages.unsqueeze(-1)
    policy_loss = -torch.minimum(ratio * adv, clipped * adv).mean()

    bounded = old_values + (values - old_values).clamp(-config.clip, config.clip)
    errors = torch.maximum((values - returns).square(), (bounded - returns).square())
    value_loss = 0.5 * errors.mean()
    entropy_mean = entropy.mean()
    loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy_mean
    metrics = {
        "loss": loss.detach(),
        "policy_loss": policy_loss.detach(),
        "value_loss": value_loss.detach(),
        "entropy": entropy_mean.detach(),
        "approx_kl": (ratio.detach() - 1 - log_ratio.detach()).mean(),
        "clip_fraction": (ratio != clipped).float().mean(),
    }
    return loss, metrics


def update(
    model: ActorCritic,
    optimizer: Optimizer,
    obs: Tensor,
    states: Tensor,
    raw: Tensor,
    log_probs: Tensor,
    values: Tensor,
    advantages: Tensor,
    returns: Tensor,
    config: PPOConfig,
) -> dict[str, float]:
    """Optimize a fixed rollout and average diagnostics by timestep across epochs."""
    steps = len(obs)
    if not steps or config.epochs < 1 or config.minibatch_size < 1:
        raise ValueError("Rollout length, epochs and minibatch_size must be positive")
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    totals: dict[str, Tensor] = {}
    for _ in range(config.epochs):
        order = torch.randperm(steps, device=obs.device)
        for idx in order.split(config.minibatch_size):
            new_log_probs, entropy = model.evaluate(obs[idx], raw[idx].detach())
            loss, metrics = ppo_loss(
                new_log_probs,
                log_probs[idx].detach(),
                model.value(states[idx]),
                values[idx].detach(),
                advantages[idx],
                returns[idx],
                entropy,
                config,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            metrics["grad_norm"] = nn.utils.clip_grad_norm_(
                model.parameters(), config.max_grad_norm, error_if_nonfinite=True
            )
            optimizer.step()
            for key, metric in metrics.items():
                totals[key] = totals.get(key, 0) + metric * len(idx)
    return {key: float(total) / (steps * config.epochs) for key, total in totals.items()}
