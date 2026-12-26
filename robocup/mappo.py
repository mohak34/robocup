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
    """Time-major, optionally batched. Done cuts both bootstrap and trace at that tick."""
    if rewards.shape != values.shape or dones.shape != values.shape or not values.ndim:
        raise ValueError("rewards, values and dones must share a time-major shape")
    if not len(values) or bootstrap.shape != values.shape[1:]:
        raise ValueError("expected one bootstrap value per trajectory")
    terminal = dones.bool()
    discounts = gamma * ~terminal
    following = torch.cat((values[1:], bootstrap.unsqueeze(0)), dim=0)
    following.masked_fill_(terminal, 0)
    deltas = rewards + discounts * following - values
    decay = discounts * lam
    advantages = torch.empty_like(values)
    trace = torch.zeros_like(bootstrap)
    for t in reversed(range(len(values))):
        trace = deltas[t] + decay[t] * trace.masked_fill(terminal[t], 0)
        advantages[t] = trace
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
    if (
        obs.ndim != 3
        or states.ndim != 2
        or len(states) != steps
        or raw.shape != (*obs.shape[:2], 4)
        or log_probs.shape != obs.shape[:2]
        or any(t.shape != (steps,) for t in (values, advantages, returns))
    ):
        raise ValueError("expected team observations, per-player actions and one value per tick")
    # The behavior policy and targets are constants across every epoch.
    obs, states, raw = obs.detach(), states.detach(), raw.detach()
    log_probs, values = log_probs.detach(), values.detach()
    advantages, returns = advantages.detach(), returns.detach()
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    params = list(model.parameters())
    totals: dict[str, Tensor] = {}
    for _ in range(config.epochs):
        order = torch.randperm(steps, device=obs.device)
        for idx in order.split(config.minibatch_size):
            optimizer.zero_grad(set_to_none=True)
            new_log_probs, entropy = model.evaluate(obs[idx], raw[idx])
            loss, metrics = ppo_loss(
                new_log_probs,
                log_probs[idx],
                model.value(states[idx]),
                values[idx],
                advantages[idx],
                returns[idx],
                entropy,
                config,
            )
            if not torch.isfinite(loss) or not torch.isfinite(metrics["approx_kl"]):
                raise FloatingPointError("non-finite PPO loss or likelihood ratio")
            loss.backward()
            metrics["grad_norm"] = nn.utils.clip_grad_norm_(
                params, config.max_grad_norm, error_if_nonfinite=True
            )
            optimizer.step()
            for key, metric in metrics.items():
                if key not in totals:
                    totals[key] = torch.zeros_like(metric)
                totals[key].add_(metric.detach() * len(idx))
    optimizer.zero_grad(set_to_none=True)
    return {key: float(total) / (steps * config.epochs) for key, total in totals.items()}
