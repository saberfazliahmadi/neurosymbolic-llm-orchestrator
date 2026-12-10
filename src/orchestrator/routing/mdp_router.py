"""Cost-quality LLM tier routing as a Markov Decision Process.

Formulation
-----------
* **State** - discretised query complexity (token length, logical depth, temporal
  constraint count, German compound density) plus the *attempt index*.
* **Actions** - ``small_local`` (8B on-prem), ``mid_tier``, ``frontier_reasoning``.
* **Transitions** - the chosen model answers; the symbolic verifier accepts or
  rejects. Rejection moves to the next attempt (cascade); a third rejection ends in
  human escalation.
* **Reward** - ``+1`` for a verified answer minus USD cost (scaled) and latency
  penalty; ``-1`` for falling through to a human.

Because the verifier provides a reliable failure signal, a cheap model can be
tried first on easy queries and escalated only when needed - the learned policy
discovers this cascade instead of hard-coding thresholds.

The tabular Q-learner uses experience replay and either epsilon-greedy or
Boltzmann (softmax, temperature ``tau``) exploration.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from orchestrator.core.schemas import ComplexityFeatures, RoutingDecision, Tier

TIERS: tuple[Tier, ...] = ("small_local", "mid_tier", "frontier_reasoning")
MAX_ATTEMPTS = 3


@dataclass(frozen=True)
class TierProfile:
    """Simulated capability and price of an LLM tier (USD per 1k tokens)."""

    capability: float
    usd_per_1k_in: float
    usd_per_1k_out: float
    latency_s: float


# Prices are illustrative list-price magnitudes (self-hosted 8B ~ electricity only).
TIER_PROFILES: dict[Tier, TierProfile] = {
    "small_local": TierProfile(0.62, 0.00005, 0.00005, 0.4),
    "mid_tier": TierProfile(0.80, 0.00015, 0.0006, 1.2),
    "frontier_reasoning": TierProfile(0.97, 0.0025, 0.0100, 3.5),
}

CONTEXT_TOKENS = 900  # retrieved policy chunks + system prompt
OUTPUT_TOKENS = 260  # structured extraction JSON


def complexity_score(f: ComplexityFeatures) -> float:
    """Scalar difficulty in [0, 1] used by the simulator."""
    return (
        0.20 * min(f.token_length / 160.0, 1.0)
        + 0.40 * min(f.logical_depth / 4.0, 1.0)
        + 0.25 * min(f.temporal_constraints / 3.0, 1.0)
        + 0.15 * min(f.compound_density / 0.25, 1.0)
    )


def price_usd(tier: Tier, tokens_in: int, tokens_out: int) -> float:
    """List price of a call with the given token counts."""
    p = TIER_PROFILES[tier]
    return tokens_in / 1000 * p.usd_per_1k_in + tokens_out / 1000 * p.usd_per_1k_out


def call_cost(tier: Tier, prompt_tokens: int) -> tuple[float, int, int]:
    """``(usd, tokens_in, tokens_out)`` for one extraction call (prompt + retrieved context)."""
    tokens_in = prompt_tokens + CONTEXT_TOKENS
    return price_usd(tier, tokens_in, OUTPUT_TOKENS), tokens_in, OUTPUT_TOKENS


def success_probability(tier: Tier, difficulty: float, required_quality: float = 0.5) -> float:
    """P(achieved quality >= required) with quality ~ N(cap - 0.55 * difficulty, 0.04^2)."""
    mean = TIER_PROFILES[tier].capability - 0.55 * difficulty
    z = (mean - required_quality) / 0.04
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


@dataclass(frozen=True)
class QueryProfile:
    """One routing episode's query."""

    features: ComplexityFeatures
    required_quality: float = 0.5

    @property
    def difficulty(self) -> float:
        """Scalar difficulty."""
        return complexity_score(self.features)


@dataclass(frozen=True)
class StepOutcome:
    """Result of one routing step."""

    reward: float
    done: bool
    success: bool
    achieved_quality: float
    cost_usd: float


class RoutingEnvironment:
    """Stochastic simulator of model quality, verification, cost and latency."""

    cost_scale = 20.0
    latency_penalty = 0.02
    retry_penalty = 0.10
    human_penalty = 1.0

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def sample_query(self) -> QueryProfile:
        """Draw a query from the workload mix (many easy, some very hard)."""
        r = self.rng.random()
        if r < 0.45:
            f = ComplexityFeatures(
                token_length=self.rng.randint(15, 70),
                logical_depth=self.rng.randint(0, 1),
                temporal_constraints=0,
                compound_density=self.rng.uniform(0.0, 0.08),
            )
        elif r < 0.80:
            f = ComplexityFeatures(
                token_length=self.rng.randint(50, 140),
                logical_depth=self.rng.randint(1, 3),
                temporal_constraints=self.rng.randint(0, 1),
                compound_density=self.rng.uniform(0.02, 0.2),
            )
        else:
            f = ComplexityFeatures(
                token_length=self.rng.randint(100, 260),
                logical_depth=self.rng.randint(3, 5),
                temporal_constraints=self.rng.randint(1, 4),
                compound_density=self.rng.uniform(0.1, 0.35),
            )
        return QueryProfile(f)

    def step(self, query: QueryProfile, tier: Tier, attempt: int) -> StepOutcome:
        """Call ``tier`` on ``query``; the verifier accepts iff quality >= requirement."""
        p = TIER_PROFILES[tier]
        quality = min(1.0, max(0.0, self.rng.gauss(p.capability - 0.55 * query.difficulty, 0.04)))
        usd, _, _ = call_cost(tier, query.features.token_length)
        reward = -self.cost_scale * usd - self.latency_penalty * p.latency_s
        success = quality >= query.required_quality
        if success:
            return StepOutcome(reward + 1.0, True, True, quality, usd)
        if attempt + 1 >= MAX_ATTEMPTS:
            return StepOutcome(reward - self.human_penalty, True, False, quality, usd)
        return StepOutcome(reward - self.retry_penalty, False, False, quality, usd)


def encode_state(f: ComplexityFeatures, attempt: int) -> int:
    """Discretise features into one of 3*3*2*2*3 = 108 states."""
    tok = 0 if f.token_length < 60 else (1 if f.token_length < 140 else 2)
    depth = 0 if f.logical_depth <= 1 else (1 if f.logical_depth <= 2 else 2)
    temporal = 1 if f.temporal_constraints > 0 else 0
    compound = 1 if f.compound_density >= 0.12 else 0
    attempt = min(attempt, MAX_ATTEMPTS - 1)
    return (((tok * 3 + depth) * 2 + temporal) * 2 + compound) * MAX_ATTEMPTS + attempt


N_STATES = 3 * 3 * 2 * 2 * MAX_ATTEMPTS


@dataclass(frozen=True)
class Transition:
    """Replay-buffer entry."""

    state: int
    action: int
    reward: float
    next_state: int
    done: bool


class ReplayBuffer:
    """Uniform experience replay (breaks temporal correlation, reuses rare hard cases)."""

    def __init__(self, capacity: int = 20_000, seed: int = 0) -> None:
        self._buf: deque[Transition] = deque(maxlen=capacity)
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self._buf)

    def push(self, t: Transition) -> None:
        """Store a transition."""
        self._buf.append(t)

    def sample(self, k: int) -> list[Transition]:
        """Uniform minibatch."""
        return self._rng.sample(list(self._buf), k=min(k, len(self._buf)))


ExplorationPolicy = Literal["epsilon_greedy", "boltzmann"]


class MDPRouter:
    """Tabular Q-learning router with replay and selectable exploration."""

    def __init__(
        self,
        exploration: ExplorationPolicy = "epsilon_greedy",
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 0.3,
        epsilon_min: float = 0.02,
        epsilon_decay: float = 0.999,
        tau: float = 0.2,
        batch_size: int = 32,
        seed: int = 0,
    ) -> None:
        self.q: npt.NDArray[np.float64] = np.zeros((N_STATES, len(TIERS)))
        self.exploration: ExplorationPolicy = exploration
        self.alpha, self.gamma = alpha, gamma
        self.epsilon, self.epsilon_min, self.epsilon_decay = epsilon, epsilon_min, epsilon_decay
        self.tau = tau
        self.batch_size = batch_size
        self.replay = ReplayBuffer(seed=seed)
        self.rng = random.Random(seed)
        self.trained_episodes = 0

    # ------------------------------------------------------------------ policies
    def boltzmann_probs(self, state: int) -> npt.NDArray[np.float64]:
        """Softmax over Q-values with temperature ``tau`` (numerically stable)."""
        logits = self.q[state] / max(self.tau, 1e-6)
        logits = logits - logits.max()
        e = np.exp(logits)
        return np.asarray(e / e.sum(), dtype=np.float64)

    def act(self, state: int, explore: bool = True) -> int:
        """Choose an action index."""
        if not explore:
            return int(np.argmax(self.q[state]))
        if self.exploration == "epsilon_greedy":
            if self.rng.random() < self.epsilon:
                return self.rng.randrange(len(TIERS))
            return int(np.argmax(self.q[state]))
        probs = self.boltzmann_probs(state)
        return int(self.rng.choices(range(len(TIERS)), weights=probs.tolist())[0])

    # ------------------------------------------------------------------ learning
    def _update(self, batch: list[Transition]) -> None:
        for t in batch:
            target = (
                t.reward if t.done else t.reward + self.gamma * float(self.q[t.next_state].max())
            )
            self.q[t.state, t.action] += self.alpha * (target - self.q[t.state, t.action])

    def train(self, env: RoutingEnvironment, episodes: int = 3000) -> list[float]:
        """Run Q-learning; returns per-episode returns."""
        returns: list[float] = []
        for _ in range(episodes):
            query = env.sample_query()
            attempt, total, done = 0, 0.0, False
            while not done:
                s = encode_state(query.features, attempt)
                a = self.act(s)
                out = env.step(query, TIERS[a], attempt)
                s_next = encode_state(query.features, attempt + 1)
                self.replay.push(Transition(s, a, out.reward, s_next, out.done))
                total += out.reward
                done = out.done
                attempt += 1
                if len(self.replay) >= self.batch_size:
                    self._update(self.replay.sample(self.batch_size))
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            returns.append(total)
            self.trained_episodes += 1
        return returns

    def evaluate(self, env: RoutingEnvironment, episodes: int = 500) -> dict[str, float]:
        """Greedy-policy success rate, mean return and mean USD per query."""
        succ = ret = usd = 0.0
        for _ in range(episodes):
            query = env.sample_query()
            attempt, done = 0, False
            while not done:
                a = self.act(encode_state(query.features, attempt), explore=False)
                out = env.step(query, TIERS[a], attempt)
                ret += out.reward
                usd += out.cost_usd
                done = out.done
                succ += 1.0 if out.success else 0.0
                attempt += 1
        return {
            "success_rate": succ / episodes,
            "mean_return": ret / episodes,
            "usd_per_query": usd / episodes,
        }

    # ------------------------------------------------------------------ inference
    def select(self, features: ComplexityFeatures, attempt: int = 0) -> RoutingDecision:
        """Greedy tier selection for a live query."""
        s = encode_state(features, attempt)
        a = int(np.argmax(self.q[s]))
        tier = TIERS[a]
        usd, _, _ = call_cost(tier, features.token_length)
        return RoutingDecision(
            tier=tier,
            policy=f"q_learning[{self.exploration}]",
            action_values={t: round(float(v), 4) for t, v in zip(TIERS, self.q[s], strict=True)},
            estimated_cost_usd=round(usd, 6),
        )


def pretrained_router(episodes: int = 4000, seed: int = 0) -> MDPRouter:
    """Router trained offline on the simulator (deterministic given ``seed``)."""
    router = MDPRouter(seed=seed)
    router.train(RoutingEnvironment(seed=seed), episodes=episodes)
    return router
