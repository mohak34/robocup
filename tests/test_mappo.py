from math import log, pi

import pytest

torch = pytest.importorskip("torch")

from robocup.mappo import ActorCritic, PPOConfig, gae, ppo_loss


def test_shared_policy_and_team_value() -> None:
    model = ActorCritic(obs_dim=5, state_dim=9, hidden=8)
    obs = torch.zeros(2, 3, 5)
    actions, raw, log_probs = model.act(obs)
    assert actions.shape == raw.shape == (2, 3, 4)
    assert log_probs.shape == (2, 3)
    torch.testing.assert_close(actions, raw.tanh())
    replay, entropy = model.evaluate(obs, raw)
    torch.testing.assert_close(replay, log_probs)
    assert entropy.shape == log_probs.shape
    assert torch.isfinite(entropy).all()
    assert model.value(torch.zeros(2, 9)).shape == (2,)
    assert model.value(torch.zeros(9)).shape == ()

    actions, means, log_probs = model.act(obs, deterministic=True)
    single, _, _ = model.act(obs[0, 0], deterministic=True)
    torch.testing.assert_close(actions, single.expand_as(actions))
    # At the Gaussian mean, only the normalizer and tanh Jacobian remain.
    expected = -0.5 * log(2 * pi) - model.log_std - torch.log1p(-actions.square())
    torch.testing.assert_close(log_probs, expected.sum(dim=-1))
    saturated, _ = model.evaluate(obs, torch.full_like(means, 50.0))
    assert torch.isfinite(saturated).all()


def test_gae_stops_at_terminal_and_bootstraps_truncation() -> None:
    advantages, returns = gae(
        torch.tensor([1.0, 2.0, 3.0]),
        torch.tensor([0.5, 1.0, 2.0]),
        torch.tensor([False, True, False]),
        torch.tensor(4.0),
        gamma=0.9,
        lam=0.5,
    )
    torch.testing.assert_close(advantages, torch.tensor([1.85, 1.0, 4.6]))
    torch.testing.assert_close(returns, torch.tensor([2.35, 2.0, 6.6]))


def test_ppo_clips_per_player_and_uses_worse_value_error() -> None:
    ratios = torch.tensor([[1.5, 0.5, 1.0], [1.5, 0.5, 1.0]])
    loss, metrics = ppo_loss(
        log_probs=ratios.log(),
        old_log_probs=torch.zeros_like(ratios),
        values=torch.tensor([1.0, -1.0]),
        old_values=torch.zeros(2),
        advantages=torch.tensor([1.0, -1.0]),
        returns=torch.ones(2),
        entropy=torch.full_like(ratios, 0.75),
        config=PPOConfig(clip=0.2, entropy_coef=0.1, value_coef=0.5),
    )
    assert metrics["policy_loss"].item() == pytest.approx(0.1)
    assert metrics["value_loss"].item() == pytest.approx(1.16)
    assert metrics["clip_fraction"].item() == pytest.approx(2 / 3)
    assert metrics["approx_kl"].item() == pytest.approx(-log(0.75) / 3)
    assert loss.item() == pytest.approx(0.1 + 0.5 * 1.16 - 0.1 * 0.75)
