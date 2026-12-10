"""Compact, readable PPO (actor-critic) for the routing environment.

Components
----------
* Actor (categorical over the three tiers) and critic MLPs on continuous query
  features - generalises across states where the tabular router cannot.
* Generalised Advantage Estimation:
  ``A_t = sum_l (gamma * lambda)^l * delta_{t+l}``,
  ``delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)``.
* Clipped surrogate objective
  ``L = -E[min(r_t * A_t, clip(r_t, 1 - eps, 1 + eps) * A_t)]``,
  plus value loss and an entropy bonus.
* Hindsight relabelling hook: a failed routing step that still reached quality
  ``q`` is re-labelled as a *success* for the goal "required quality <= q". The
  observation includes the required quality, so the agent learns the
  quality/cost frontier from failures as well as successes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from orchestrator.core.schemas import ComplexityFeatures, RoutingDecision
from orchestrator.routing.mdp_router import (
    MAX_ATTEMPTS,
    TIERS,
    QueryProfile,
    RoutingEnvironment,
    call_cost,
)

OBS_DIM = 6


def observation(f: ComplexityFeatures, attempt: int, required_quality: float) -> list[float]:
    """Normalised observation vector."""
    return [
        min(f.token_length / 250.0, 1.0),
        min(f.logical_depth / 5.0, 1.0),
        min(f.temporal_constraints / 4.0, 1.0),
        min(f.compound_density / 0.35, 1.0),
        attempt / (MAX_ATTEMPTS - 1),
        required_quality,
    ]


class ActorCritic(nn.Module):
    """Separate actor and critic heads (no shared trunk: more stable on tiny problems)."""

    def __init__(
        self, obs_dim: int = OBS_DIM, n_actions: int = len(TIERS), hidden: int = 64
    ) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def log_probs(self, obs: Tensor) -> Tensor:
        """Log-probabilities of every action (last dimension)."""
        out: Tensor = torch.log_softmax(self.actor(obs), dim=-1)
        return out

    def probs(self, obs: Tensor) -> Tensor:
        """Action probabilities."""
        return self.log_probs(obs).exp()

    def value(self, obs: Tensor) -> Tensor:
        """State value."""
        out: Tensor = self.critic(obs).squeeze(-1)
        return out


def action_log_prob(all_log_probs: Tensor, actions: Tensor) -> Tensor:
    """Select the log-probability of each taken action."""
    return all_log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)


def compute_gae(
    rewards: Tensor, values: Tensor, dones: Tensor, last_value: float, gamma: float, lam: float
) -> tuple[Tensor, Tensor]:
    """Generalised Advantage Estimation. Returns ``(advantages, returns)``."""
    r, v, d = rewards.tolist(), values.tolist(), dones.tolist()
    n = len(r)
    out = [0.0] * n
    gae = 0.0
    for t in reversed(range(n)):
        next_value = last_value if t == n - 1 else v[t + 1]
        not_done = 1.0 - d[t]
        delta = r[t] + gamma * next_value * not_done - v[t]
        gae = delta + gamma * lam * not_done * gae
        out[t] = gae
    adv = torch.tensor(out, dtype=torch.float32)
    return adv, adv + values


def ppo_clip_loss(
    new_logp: Tensor, old_logp: Tensor, advantages: Tensor, clip_eps: float
) -> Tensor:
    """Negative clipped surrogate objective (to be minimised)."""
    ratio = torch.exp(new_logp - old_logp)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    return -torch.min(unclipped, clipped).mean()


@dataclass
class Rollout:
    """On-policy batch."""

    obs: Tensor
    actions: Tensor
    log_probs: Tensor
    rewards: Tensor
    dones: Tensor
    values: Tensor
    achieved_quality: Tensor
    success: Tensor
    advantages: Tensor | None = None
    """Per-step GAE advantages, when computed at collection time."""


@dataclass
class PPOConfig:
    """PPO hyper-parameters (defaults train in well under a second on CPU)."""

    steps_per_iter: int = 512
    num_envs: int = 32
    iterations: int = 25
    epochs: int = 3
    minibatch: int = 256
    gamma: float = 0.95
    lam: float = 0.9
    clip_eps: float = 0.2
    lr: float = 3e-3
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    hindsight: bool = True
    seed: int = 0


def hindsight_relabel(rollout: Rollout, policy: ActorCritic, env: RoutingEnvironment) -> Rollout:
    """Relabel failed steps with the goal they *did* achieve (HER-style, 'final' strategy).

    For each failed step the required-quality entry of the observation is replaced
    by the achieved quality, the reward is recomputed as a success, and the
    behaviour log-probabilities are recomputed under the relabelled observation so
    the PPO ratio stays well-defined.
    """
    failed = (rollout.success < 0.5).nonzero(as_tuple=True)[0]
    if failed.numel() == 0:
        return rollout
    obs = rollout.obs[failed].clone()
    obs[:, -1] = rollout.achieved_quality[failed]
    actions = rollout.actions[failed]
    # Success reward = original reward with the failure penalty replaced by +1.
    penalty = torch.where(
        rollout.dones[failed] > 0.5,
        torch.full_like(rollout.rewards[failed], -env.human_penalty),
        torch.full_like(rollout.rewards[failed], -env.retry_penalty),
    )
    rewards = rollout.rewards[failed] - penalty + 1.0
    with torch.no_grad():
        log_probs = action_log_prob(policy.log_probs(obs), actions)
        values = policy.value(obs)
    return Rollout(
        obs=obs,
        actions=actions,
        log_probs=log_probs,
        rewards=rewards,
        dones=torch.ones_like(rewards),  # relabelled goal is reached: episode ends
        values=values,
        achieved_quality=rollout.achieved_quality[failed],
        success=torch.ones_like(rewards),
    )


class PPOTrainer:
    """Collects rollouts from :class:`RoutingEnvironment` and optimises the policy."""

    def __init__(self, config: PPOConfig | None = None) -> None:
        self.cfg = config or PPOConfig()
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        self.env = RoutingEnvironment(seed=self.cfg.seed)
        self.policy = ActorCritic()
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.lr)
        self.history: list[float] = []

    def collect(self) -> Rollout:
        """Run the policy in ``num_envs`` parallel episode streams for ``steps_per_iter`` steps.

        Observations of all streams are evaluated in one batched forward pass per time
        step; advantages are computed per stream (bootstrapping from the value of the
        stream's next observation) and the result is flattened stream-major.
        """
        k = self.cfg.num_envs
        horizon = max(1, self.cfg.steps_per_iter // k)
        queries: list[QueryProfile] = [self.env.sample_query() for _ in range(k)]
        attempts = [0] * k
        obs_t = torch.zeros(horizon, k, OBS_DIM)
        act_t = torch.zeros(horizon, k, dtype=torch.long)
        logp_t = torch.zeros(horizon, k)
        val_t = torch.zeros(horizon, k)
        rew_t = torch.zeros(horizon, k)
        done_t = torch.zeros(horizon, k)
        qual_t = torch.zeros(horizon, k)
        succ_t = torch.zeros(horizon, k)
        for t in range(horizon):
            batch = torch.tensor(
                [
                    observation(q.features, a, q.required_quality)
                    for q, a in zip(queries, attempts, strict=True)
                ],
                dtype=torch.float32,
            )
            with torch.no_grad():
                all_logp = self.policy.log_probs(batch)
                actions = torch.multinomial(all_logp.exp(), 1).squeeze(-1)
                obs_t[t], act_t[t] = batch, actions
                logp_t[t], val_t[t] = action_log_prob(all_logp, actions), self.policy.value(batch)
            for i, a_idx in enumerate(actions.tolist()):
                out = self.env.step(queries[i], TIERS[a_idx], attempts[i])
                rew_t[t, i], qual_t[t, i] = out.reward, out.achieved_quality
                done_t[t, i], succ_t[t, i] = float(out.done), float(out.success)
                if out.done:
                    queries[i], attempts[i] = self.env.sample_query(), 0
                else:
                    attempts[i] += 1
        final_obs = torch.tensor(
            [
                observation(q.features, a, q.required_quality)
                for q, a in zip(queries, attempts, strict=True)
            ],
            dtype=torch.float32,
        )
        with torch.no_grad():
            last_values = self.policy.value(final_obs).tolist()
        adv_t = torch.zeros(horizon, k)
        for i in range(k):
            adv_t[:, i], _ = compute_gae(
                rew_t[:, i], val_t[:, i], done_t[:, i], last_values[i], self.cfg.gamma, self.cfg.lam
            )

        def flat(x: Tensor) -> Tensor:
            return x.transpose(0, 1).reshape(horizon * k, *x.shape[2:])

        return Rollout(
            obs=flat(obs_t),
            actions=flat(act_t),
            log_probs=flat(logp_t),
            rewards=flat(rew_t),
            dones=flat(done_t),
            values=flat(val_t),
            achieved_quality=flat(qual_t),
            success=flat(succ_t),
            advantages=flat(adv_t),
        )

    def update(self, rollout: Rollout) -> dict[str, float]:
        """PPO epochs over one rollout (optionally augmented with hindsight data)."""
        if rollout.advantages is not None:
            adv = rollout.advantages
        else:
            adv, _ = compute_gae(
                rollout.rewards, rollout.values, rollout.dones, 0.0, self.cfg.gamma, self.cfg.lam
            )
        ret = adv + rollout.values
        obs, actions, old_logp = rollout.obs, rollout.actions, rollout.log_probs
        if self.cfg.hindsight:
            her = hindsight_relabel(rollout, self.policy, self.env)
            if her is not rollout:
                her_adv = her.rewards - her.values  # one-step episodes: A = r - V
                obs = torch.cat([obs, her.obs])
                actions = torch.cat([actions, her.actions])
                old_logp = torch.cat([old_logp, her.log_probs])
                adv = torch.cat([adv, her_adv])
                ret = torch.cat([ret, her.rewards])
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = obs.shape[0]
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        updates = 0
        for _ in range(self.cfg.epochs):
            perm = torch.randperm(n)
            for start in range(0, n, self.cfg.minibatch):
                idx = perm[start : start + self.cfg.minibatch]
                all_logp = self.policy.log_probs(obs[idx])
                new_logp = action_log_prob(all_logp, actions[idx])
                policy_loss = ppo_clip_loss(new_logp, old_logp[idx], adv[idx], self.cfg.clip_eps)
                value_loss = ((self.policy.value(obs[idx]) - ret[idx]) ** 2).mean()
                entropy = -(all_logp.exp() * all_logp).sum(-1).mean()
                loss = (
                    policy_loss + self.cfg.value_coef * value_loss - self.cfg.entropy_coef * entropy
                )
                self.optimizer.zero_grad()
                loss.backward()  # type: ignore[no-untyped-call]
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()
                stats["policy_loss"] += policy_loss.item()
                stats["value_loss"] += value_loss.item()
                stats["entropy"] += entropy.item()
                updates += 1
        return {k: v / max(updates, 1) for k, v in stats.items()}

    def train(self) -> list[float]:
        """Full training loop; returns mean reward per iteration."""
        for _ in range(self.cfg.iterations):
            rollout = self.collect()
            self.history.append(float(rollout.rewards.mean()))
            self.update(rollout)
        return self.history

    def evaluate(self, episodes: int = 300, greedy: bool = True) -> dict[str, float]:
        """Mean return / success / USD of the current policy."""
        env = RoutingEnvironment(seed=self.cfg.seed + 999)
        ret = succ = usd = 0.0
        for _ in range(episodes):
            query, attempt, done = env.sample_query(), 0, False
            while not done:
                tier_idx = self.act(query.features, attempt, query.required_quality, greedy)
                out = env.step(query, TIERS[tier_idx], attempt)
                ret += out.reward
                usd += out.cost_usd
                succ += 1.0 if out.success else 0.0
                done, attempt = out.done, attempt + 1
        return {
            "mean_return": ret / episodes,
            "success_rate": succ / episodes,
            "usd_per_query": usd / episodes,
        }

    def act(
        self,
        f: ComplexityFeatures,
        attempt: int,
        required_quality: float = 0.5,
        greedy: bool = True,
    ) -> int:
        """Choose a tier index."""
        with torch.no_grad():
            probs = self.policy.probs(torch.tensor(observation(f, attempt, required_quality)))
            return int(probs.argmax()) if greedy else int(torch.multinomial(probs, 1))

    def select(self, f: ComplexityFeatures, attempt: int = 0) -> RoutingDecision:
        """Routing decision for a live query."""
        with torch.no_grad():
            probs = self.policy.probs(torch.tensor(observation(f, attempt, 0.5)))
        tier = TIERS[int(probs.argmax())]
        usd, _, _ = call_cost(tier, f.token_length)
        return RoutingDecision(
            tier=tier,
            policy="ppo_actor_critic",
            action_values={t: round(float(p), 4) for t, p in zip(TIERS, probs, strict=True)},
            estimated_cost_usd=round(usd, 6),
        )
