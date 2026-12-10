"""MDP router (Q-learning) and PPO actor-critic policy."""

from __future__ import annotations

import os
import time

import numpy as np
import pytest
import torch

from orchestrator.core.schemas import ComplexityFeatures
from orchestrator.routing.mdp_router import (
    MAX_ATTEMPTS,
    N_STATES,
    TIERS,
    MDPRouter,
    ReplayBuffer,
    RoutingEnvironment,
    Transition,
    call_cost,
    complexity_score,
    encode_state,
    price_usd,
    success_probability,
)
from orchestrator.routing.ppo_policy import (
    ActorCritic,
    PPOConfig,
    PPOTrainer,
    compute_gae,
    hindsight_relabel,
    observation,
    ppo_clip_loss,
)

EASY = ComplexityFeatures(
    token_length=30, logical_depth=0, temporal_constraints=0, compound_density=0.02
)
HARD = ComplexityFeatures(
    token_length=200, logical_depth=5, temporal_constraints=4, compound_density=0.3
)


# --------------------------------------------------------------------------- simulator


def test_complexity_score_bounds_and_monotonicity() -> None:
    assert complexity_score(EASY) < complexity_score(HARD) <= 1.0
    assert (
        complexity_score(
            ComplexityFeatures(
                token_length=0, logical_depth=0, temporal_constraints=0, compound_density=0.0
            )
        )
        == 0.0
    )


def test_prices_order_and_token_accounting() -> None:
    costs = [call_cost(t, 100)[0] for t in TIERS]
    assert costs == sorted(costs)
    usd, t_in, t_out = call_cost("mid_tier", 100)
    assert usd == pytest.approx(price_usd("mid_tier", t_in, t_out))
    assert t_in == 1000


def test_success_probability_shape() -> None:
    for d in (0.0, 0.5, 1.0):
        probs = [success_probability(t, d) for t in TIERS]
        assert probs == sorted(probs)
    assert success_probability("frontier_reasoning", 0.0) > 0.99
    assert success_probability("small_local", 1.0) < 0.01


def test_environment_episode_terminates_within_attempt_budget() -> None:
    env = RoutingEnvironment(seed=1)
    q = env.sample_query()
    out = env.step(q, "small_local", MAX_ATTEMPTS - 1)
    assert out.done
    assert out.cost_usd > 0


def test_state_encoding_is_dense_and_in_range() -> None:
    codes = {encode_state(f, a) for f in (EASY, HARD) for a in range(MAX_ATTEMPTS)}
    assert all(0 <= c < N_STATES for c in codes)
    assert len(codes) == 2 * MAX_ATTEMPTS


def test_replay_buffer_capacity_and_sampling() -> None:
    buf = ReplayBuffer(capacity=5, seed=0)
    for i in range(8):
        buf.push(Transition(i % N_STATES, 0, 0.0, 0, True))
    assert len(buf) == 5
    assert len(buf.sample(3)) == 3
    assert len(buf.sample(50)) == 5


# --------------------------------------------------------------------------- Q-learning


@pytest.mark.parametrize("exploration", ["epsilon_greedy", "boltzmann"])
def test_q_learning_beats_random_and_routes_by_difficulty(exploration: str) -> None:
    env_eval = RoutingEnvironment(seed=123)
    untrained = MDPRouter(seed=0).evaluate(env_eval, episodes=300)
    router = MDPRouter(exploration=exploration, seed=0)  # type: ignore[arg-type]
    router.train(RoutingEnvironment(seed=0), episodes=3000)
    trained = router.evaluate(RoutingEnvironment(seed=123), episodes=300)
    assert trained["mean_return"] > untrained["mean_return"]
    easy = router.select(EASY)
    hard = router.select(HARD)
    assert TIERS.index(easy.tier) <= TIERS.index(hard.tier)
    assert set(easy.action_values) == set(TIERS)


def test_boltzmann_probabilities_are_stable() -> None:
    router = MDPRouter(exploration="boltzmann", tau=0.01)
    router.q[0] = np.array([1000.0, 0.0, -1000.0])
    probs = router.boltzmann_probs(0)
    assert probs.sum() == pytest.approx(1.0)
    assert probs[0] == pytest.approx(1.0)
    assert router.act(0, explore=False) == 0


# --------------------------------------------------------------------------- PPO


def test_ppo_clip_loss_values() -> None:
    adv = torch.tensor([1.0, -1.0])
    old = torch.log(torch.tensor([0.5, 0.5]))
    # Ratio 1.5 with positive advantage is clipped to 1.2; ratio 1.5 with negative advantage is not.
    new = torch.log(torch.tensor([0.75, 0.75]))
    loss = ppo_clip_loss(new, old, adv, clip_eps=0.2)
    assert float(loss) == pytest.approx(-((1.2 * 1.0) + (1.5 * -1.0)) / 2)
    # Identical policies: loss = -mean(advantage).
    assert float(ppo_clip_loss(old, old, adv, 0.2)) == pytest.approx(0.0)


def test_ppo_clip_gradient_vanishes_outside_trust_region() -> None:
    old = torch.log(torch.tensor([0.5]))
    inside = torch.log(torch.tensor([0.55])).requires_grad_()
    ppo_clip_loss(inside, old, torch.tensor([1.0]), 0.2).backward()  # type: ignore[no-untyped-call]
    assert inside.grad is not None
    assert float(inside.grad.abs()) > 0
    outside = torch.log(torch.tensor([0.9])).requires_grad_()
    ppo_clip_loss(outside, old, torch.tensor([1.0]), 0.2).backward()  # type: ignore[no-untyped-call]
    assert outside.grad is not None
    assert float(outside.grad.abs()) == 0.0


def test_gradients_flow_to_actor_and_critic() -> None:
    trainer = PPOTrainer(PPOConfig(steps_per_iter=64, iterations=1, epochs=1, minibatch=64, seed=3))
    before = [p.detach().clone() for p in trainer.policy.parameters()]
    stats = trainer.update(trainer.collect())
    after = list(trainer.policy.parameters())
    actor_changed = any(not torch.equal(b, a) for b, a in zip(before[:6], after[:6], strict=True))
    critic_changed = any(not torch.equal(b, a) for b, a in zip(before[6:], after[6:], strict=True))
    assert actor_changed
    assert critic_changed
    assert set(stats) == {"policy_loss", "value_loss", "entropy"}


def test_gae_matches_hand_computation() -> None:
    rewards = torch.tensor([1.0, 0.0, 2.0])
    values = torch.tensor([0.5, 0.4, 0.3])
    dones = torch.tensor([0.0, 1.0, 1.0])
    adv, ret = compute_gae(rewards, values, dones, last_value=0.0, gamma=0.9, lam=0.8)
    d2 = 2.0 - 0.3
    d1 = 0.0 - 0.4
    d0 = 1.0 + 0.9 * 0.4 - 0.5
    assert adv.tolist() == pytest.approx([d0 + 0.9 * 0.8 * d1, d1, d2])
    assert ret.tolist() == pytest.approx((adv + values).tolist())


def test_hindsight_relabel_turns_failures_into_successes() -> None:
    trainer = PPOTrainer(PPOConfig(steps_per_iter=128, seed=5))
    rollout = trainer.collect()
    her = hindsight_relabel(rollout, trainer.policy, trainer.env)
    n_failed = int((rollout.success < 0.5).sum())
    assert her.obs.shape[0] == n_failed
    if n_failed:
        assert torch.all(her.success == 1.0)
        assert torch.allclose(her.obs[:, -1], her.achieved_quality)


def test_ppo_improves_reward_within_time_budget() -> None:
    torch.set_num_threads(1)
    trainer = PPOTrainer(PPOConfig(seed=0))
    baseline = trainer.evaluate(episodes=300)["mean_return"]
    t0 = time.perf_counter()
    history = trainer.train()
    elapsed = time.perf_counter() - t0
    trained = trainer.evaluate(episodes=300)["mean_return"]
    # Typically ~1.6 s on a laptop CPU; shared 2-vCPU CI runners get generous headroom.
    budget = 20.0 if os.getenv("CI") else 5.0
    assert elapsed < budget, f"PPO training took {elapsed:.2f}s (budget {budget:.0f}s)"
    assert trained > baseline
    assert np.mean(history[-5:]) > np.mean(history[:5])
    decision = trainer.select(HARD)
    assert decision.policy == "ppo_actor_critic"
    assert sum(decision.action_values.values()) == pytest.approx(1.0, abs=1e-3)


def test_observation_vector_is_normalised() -> None:
    obs = observation(HARD, MAX_ATTEMPTS - 1, 0.7)
    assert all(0.0 <= x <= 1.0 for x in obs)
    assert ActorCritic().value(torch.tensor([obs])).shape == (1,)
