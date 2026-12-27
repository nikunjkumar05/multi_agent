"""Phase 5 — offline REINFORCE topology policy (plan line 171).

One-shot contextual policy ``π_θ(t | T, B, band)``:

* features = deterministic hashed bag-of-words task embedding (pluggable
  embedder supported) + ``log B`` + one-hot budget band;
* one-hidden-layer tanh MLP with a softmax head over the four paper arms;
* Eq.6-style objective on the complete arm matrix:
  ``-E_{contexts}[Σ_a πθ(a|s)·R(s,a)] - β·H(πθ)``.  Enumerating all four
  paper arms is the exact one-shot REINFORCE expectation over actions, so no
  importance sampling is needed; the literal per-logged-row weighted
  log-likelihood is unbounded when failure rewards are negative (documented in
  ``docs/paper-fidelity.md``);
* best checkpoint selected by highest held-out expected composite reward;
* deterministic seeding / serialization to ``artifacts/policy.json``.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .. import config as config_module
from ..budget import BudgetBand
from ..config import settings
from .dataset import (
    BANDS,
    TOPOLOGY_ARMS,
    ContextReward,
    RolloutSample,
    context_reward_matrix,
    mean_arm_rewards,
    normalize_band,
    train_validation_split,
)

FloatArray = NDArray[np.float64]
Embedder = Callable[[str], Sequence[float]]
DEFAULT_POLICY_PATH = Path("artifacts") / "policy.json"
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_POLICY_CACHE: dict[Path, Policy] = {}


@dataclass(frozen=True)
class PolicyConfig:
    """Policy architecture + optimizer constants (all sourced from Settings)."""

    embedding_dim: int = field(default_factory=lambda: settings.rl_embedding_dim)
    hidden_dim: int = field(default_factory=lambda: settings.rl_hidden_dim)
    learning_rate: float = field(default_factory=lambda: settings.rl_learning_rate)
    epochs: int = field(default_factory=lambda: settings.rl_epochs)
    entropy_beta: float = field(default_factory=lambda: settings.rl_beta)
    seed: int = field(default_factory=lambda: settings.rl_seed)
    validation_fraction: float = field(
        default_factory=lambda: settings.rl_validation_fraction
    )

    def __post_init__(self) -> None:
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be > 0")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be > 0")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if self.epochs <= 0:
            raise ValueError("epochs must be > 0")
        if self.entropy_beta < 0:
            raise ValueError("entropy_beta must be >= 0")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be in (0, 1)")

    def as_dict(self) -> dict[str, int | float]:
        return {
            "embedding_dim": self.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "entropy_beta": self.entropy_beta,
            "seed": self.seed,
            "validation_fraction": self.validation_fraction,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PolicyConfig:
        return cls(
            embedding_dim=int(payload["embedding_dim"]),
            hidden_dim=int(payload["hidden_dim"]),
            learning_rate=float(payload["learning_rate"]),
            epochs=int(payload["epochs"]),
            entropy_beta=float(payload["entropy_beta"]),
            seed=int(payload["seed"]),
            validation_fraction=float(payload["validation_fraction"]),
        )


def hashed_bow_embedding(task_text: str, dim: int) -> FloatArray:
    """Deterministic hashed bag-of-words embedding (L2-normalized)."""
    if dim <= 0:
        raise ValueError("embedding dimension must be > 0")
    vec: FloatArray = np.zeros(dim, dtype=np.float64)
    tokens = _TOKEN_RE.findall(task_text.lower())
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest, "little") % dim
        vec[index] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


def _softmax_vector(logits: FloatArray) -> FloatArray:
    shifted = logits - float(np.max(logits))
    exps = np.exp(shifted)
    total = float(np.sum(exps))
    if total <= 0.0 or not math.isfinite(total):
        raise FloatingPointError("non-finite policy logits")
    return exps / total


def _softmax_rows(logits: FloatArray) -> FloatArray:
    row_max = np.max(logits, axis=1, keepdims=True)
    shifted = logits - row_max
    exps = np.exp(shifted)
    denom = np.sum(exps, axis=1, keepdims=True)
    return exps / denom


class Policy:
    """Softmax MLP topology policy over the four paper arms."""

    arms: tuple[str, ...] = TOPOLOGY_ARMS

    def __init__(
        self,
        config: PolicyConfig | None = None,
        *,
        embedder: Embedder | None = None,
    ) -> None:
        self.config = config if config is not None else PolicyConfig()
        self.embedder = embedder
        self.feature_dim = self.config.embedding_dim + 1 + len(BANDS)
        rng = np.random.default_rng(self.config.seed)
        hidden = self.config.hidden_dim
        limit1 = math.sqrt(6.0 / (self.feature_dim + hidden))
        limit2 = math.sqrt(6.0 / (hidden + len(TOPOLOGY_ARMS)))
        self.w1: FloatArray = np.asarray(
            rng.uniform(-limit1, limit1, size=(self.feature_dim, hidden)),
            dtype=np.float64,
        )
        self.b1: FloatArray = np.zeros(hidden, dtype=np.float64)
        self.w2: FloatArray = np.asarray(
            rng.uniform(-limit2, limit2, size=(hidden, len(TOPOLOGY_ARMS))),
            dtype=np.float64,
        )
        self.b2: FloatArray = np.zeros(len(TOPOLOGY_ARMS), dtype=np.float64)

    def clone(self) -> Policy:
        other = Policy(self.config, embedder=self.embedder)
        other.w1 = self.w1.copy()
        other.b1 = self.b1.copy()
        other.w2 = self.w2.copy()
        other.b2 = self.b2.copy()
        return other

    def _embed(self, task_text: str) -> FloatArray:
        dim = self.config.embedding_dim
        if self.embedder is None:
            return hashed_bow_embedding(task_text, dim)
        raw = np.asarray(self.embedder(task_text), dtype=np.float64)
        if raw.shape != (dim,):
            raise ValueError(
                f"custom embedder returned shape {raw.shape}, expected ({dim},)"
            )
        if not bool(np.all(np.isfinite(raw))):
            raise ValueError("custom embedder returned non-finite values")
        return raw

    def feature_vector(
        self,
        task_text: str,
        budget: float,
        band: str | BudgetBand = "healthy",
    ) -> FloatArray:
        """State feature: [hashed task embedding, log B, one-hot band]."""
        if not math.isfinite(budget) or budget <= 0.0:
            raise ValueError("budget must be finite and > 0")
        band_key = normalize_band(band)
        emb = self._embed(task_text)
        x: FloatArray = np.zeros(self.feature_dim, dtype=np.float64)
        x[: self.config.embedding_dim] = emb
        x[self.config.embedding_dim] = math.log(budget)
        band_index = BANDS.index(band_key)
        x[self.config.embedding_dim + 1 + band_index] = 1.0
        return x

    def _forward(self, x: FloatArray) -> tuple[FloatArray, FloatArray]:
        hidden = np.asarray(
            np.tanh(x @ self.w1 + self.b1),
            dtype=np.float64,
        )
        logits = np.asarray(hidden @ self.w2 + self.b2, dtype=np.float64)
        return hidden, logits

    def probs_array(
        self,
        task_text: str,
        budget: float,
        band: str | BudgetBand = "healthy",
    ) -> FloatArray:
        x = self.feature_vector(task_text, budget, band)
        _, logits = self._forward(x)
        return _softmax_vector(logits)

    def probabilities(
        self,
        task_text: str,
        budget: float,
        band: str | BudgetBand = "healthy",
    ) -> dict[str, float]:
        p = self.probs_array(task_text, budget, band)
        return {arm: float(p[i]) for i, arm in enumerate(TOPOLOGY_ARMS)}

    def select_topology(
        self,
        task_text: str,
        budget: float,
        band: str | BudgetBand = "healthy",
        *,
        deterministic: bool = True,
        rng: np.random.Generator | None = None,
    ) -> str:
        """Choose an arm; deterministic argmax by default for run replay."""
        p = self.probs_array(task_text, budget, band)
        if deterministic:
            return TOPOLOGY_ARMS[int(np.argmax(p))]
        sampler = rng if rng is not None else np.random.default_rng(self.config.seed)
        index = int(sampler.choice(len(TOPOLOGY_ARMS), p=p))
        return TOPOLOGY_ARMS[index]

    # ---- persistence -----------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "arms": list(TOPOLOGY_ARMS),
            "bands": list(BANDS),
            "embedding": "hashed_bag_of_words" if self.embedder is None else "custom",
            "config": self.config.as_dict(),
            "feature_dim": self.feature_dim,
            "weights": {
                "w1": self.w1.tolist(),
                "b1": self.b1.tolist(),
                "w2": self.w2.tolist(),
                "b2": self.b2.tolist(),
            },
        }

    def save(self, path: str | Path = DEFAULT_POLICY_PATH) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(
            json.dumps(self.state_dict(), sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp.replace(target)
        return target

    @classmethod
    def load(
        cls,
        path: str | Path = DEFAULT_POLICY_PATH,
        *,
        embedder: Embedder | None = None,
    ) -> Policy:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError("policy checkpoint must be a JSON object")
        arms = raw.get("arms")
        if arms != list(TOPOLOGY_ARMS):
            raise ValueError(
                f"checkpoint arms must be exactly {list(TOPOLOGY_ARMS)}, got {arms!r}"
            )
        bands = raw.get("bands")
        if bands != list(BANDS):
            raise ValueError(
                f"checkpoint bands must be exactly {list(BANDS)}, got {bands!r}"
            )
        embedding = raw.get("embedding")
        if embedding == "custom" and embedder is None:
            raise ValueError("custom-embedder checkpoint requires embedder=... on load")
        cfg_raw = raw.get("config")
        if not isinstance(cfg_raw, dict):
            raise TypeError("checkpoint missing config object")
        cfg = PolicyConfig.from_dict(cfg_raw)
        policy = cls(cfg, embedder=embedder)
        weights = raw.get("weights")
        if not isinstance(weights, dict):
            raise TypeError("checkpoint missing weights object")

        def _array(name: str, shape: tuple[int, ...]) -> FloatArray:
            value = weights.get(name)
            arr = np.asarray(value, dtype=np.float64)
            if arr.shape != shape:
                raise ValueError(
                    f"checkpoint weight {name!r} has shape {arr.shape}, expected {shape}"
                )
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"checkpoint weight {name!r} is non-finite")
            return arr

        hidden = cfg.hidden_dim
        feature_dim = policy.feature_dim
        policy.w1 = _array("w1", (feature_dim, hidden))
        policy.b1 = _array("b1", (hidden,))
        policy.w2 = _array("w2", (hidden, len(TOPOLOGY_ARMS)))
        policy.b2 = _array("b2", (len(TOPOLOGY_ARMS),))
        return policy


# ---------------------------------------------------------------------------
# Evaluation & baselines
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PolicyEvaluation:
    expected_reward: float
    deterministic_reward: float
    mean_entropy: float
    n_contexts: int


def _context_matrices(
    policy: Policy,
    contexts: Sequence[ContextReward],
) -> tuple[FloatArray, FloatArray]:
    if not contexts:
        raise ValueError("cannot evaluate without contexts")
    features = [
        policy.feature_vector(c.task_text, c.budget, c.band) for c in contexts
    ]
    x = np.asarray(features, dtype=np.float64)
    rewards = np.asarray(
        [[c.rewards[arm] for arm in TOPOLOGY_ARMS] for c in contexts],
        dtype=np.float64,
    )
    return x, rewards


def _probs_matrix(policy: Policy, x: FloatArray) -> FloatArray:
    hidden = np.asarray(np.tanh(x @ policy.w1 + policy.b1), dtype=np.float64)
    logits = np.asarray(hidden @ policy.w2 + policy.b2, dtype=np.float64)
    return _softmax_rows(logits)


def _expected_reward_from_matrices(
    policy: Policy,
    x: FloatArray,
    rewards: FloatArray,
) -> float:
    probs = _probs_matrix(policy, x)
    return float(np.mean(np.sum(probs * rewards, axis=1)))


def evaluate_policy(
    policy: Policy,
    samples: Sequence[RolloutSample],
) -> PolicyEvaluation:
    """Held-out expected/deterministic composite reward (complete arm matrix)."""
    contexts = context_reward_matrix(list(samples))
    x, rewards = _context_matrices(policy, contexts)
    probs = _probs_matrix(policy, x)
    expected = float(np.mean(np.sum(probs * rewards, axis=1)))
    argmax = np.argmax(probs, axis=1)
    deterministic = float(np.mean(rewards[np.arange(len(contexts)), argmax]))
    logp = np.log(np.clip(probs, 1e-300, None))
    entropy = float(np.mean(-np.sum(probs * logp, axis=1)))
    return PolicyEvaluation(
        expected_reward=expected,
        deterministic_reward=deterministic,
        mean_entropy=entropy,
        n_contexts=len(contexts),
    )


def expected_policy_reward(policy: Policy, samples: Sequence[RolloutSample]) -> float:
    return evaluate_policy(policy, samples).expected_reward


def greedy_strongest_arm(train_samples: Sequence[RolloutSample]) -> str:
    """Pick the globally highest-mean-reward arm on training rows (tie in arm order)."""
    means = mean_arm_rewards(list(train_samples))
    if not means:
        raise ValueError("cannot pick greedy arm from empty training samples")
    best_arm = TOPOLOGY_ARMS[0]
    best_value = float("-inf")
    for arm in TOPOLOGY_ARMS:
        if arm in means and means[arm] > best_value:
            best_arm = arm
            best_value = means[arm]
    return best_arm


def baseline_val_rewards(
    train_samples: Sequence[RolloutSample],
    val_samples: Sequence[RolloutSample],
) -> tuple[float, float, str]:
    """Return (uniform_random_val_reward, greedy_strongest_val_reward, arm)."""
    contexts = context_reward_matrix(list(val_samples))
    if not contexts:
        raise ValueError("cannot evaluate baselines without validation contexts")
    uniform = float(
        np.mean(
            [
                sum(c.rewards[arm] for arm in TOPOLOGY_ARMS) / len(TOPOLOGY_ARMS)
                for c in contexts
            ]
        )
    )
    greedy_arm = greedy_strongest_arm(train_samples)
    greedy = float(np.mean([c.rewards[greedy_arm] for c in contexts]))
    return uniform, greedy, greedy_arm


# ---------------------------------------------------------------------------
# Training (one-shot REINFORCE, Eq.6)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    loss: float
    entropy: float
    val_expected_reward: float


@dataclass(frozen=True)
class TrainingResult:
    policy: Policy
    best_epoch: int
    best_val_expected_reward: float
    uniform_val_expected_reward: float
    greedy_val_expected_reward: float
    greedy_arm: str
    history: tuple[EpochMetrics, ...]
    n_train_rows: int
    n_validation_contexts: int
    config: PolicyConfig
    checkpoint_path: str | None = None


def _reinforce_step(
    policy: Policy,
    x: FloatArray,
    arm_rewards: FloatArray,
    cfg: PolicyConfig,
) -> tuple[float, float]:
    """One full-batch Eq.6 REINFORCE step over a complete arm matrix.

    Gradient ascent on ``E_contexts[Σ_a π(a|s)·R(s,a)]`` is the exact
    one-shot REINFORCE gradient because every context in D carries all four
    paper arms.  No importance sampling is used.  All matrix operations are
    deterministic; returns (loss, mean entropy).
    """
    n = x.shape[0]
    hidden = np.asarray(np.tanh(x @ policy.w1 + policy.b1), dtype=np.float64)
    logits = np.asarray(hidden @ policy.w2 + policy.b2, dtype=np.float64)
    row_max = np.max(logits, axis=1, keepdims=True)
    shifted = logits - row_max
    log_denom = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    logp = shifted - log_denom
    probs = np.exp(logp)

    entropy_per = -np.sum(probs * logp, axis=1)
    mean_entropy = float(np.mean(entropy_per))
    expected_reward = np.sum(probs * arm_rewards, axis=1)
    loss = -float(np.mean(expected_reward)) - cfg.entropy_beta * mean_entropy

    # d(-Σ_a π_a R_a)/dlogits_k = π_k · (E_π[R] - R_k).
    dlogits = probs * (expected_reward[:, None] - arm_rewards) / float(n)
    if cfg.entropy_beta > 0.0:
        # d(-β·mean(H))/dlogits_k = β/N · π_k · (log π_k + H).
        dlogits += (cfg.entropy_beta / float(n)) * probs * (
            logp + entropy_per[:, None]
        )

    grad_w2 = hidden.T @ dlogits
    grad_b2 = np.sum(dlogits, axis=0)
    dhidden = dlogits @ policy.w2.T
    dpre = dhidden * (1.0 - hidden * hidden)
    grad_w1 = x.T @ dpre
    grad_b1 = np.sum(dpre, axis=0)

    lr = cfg.learning_rate
    policy.w1 = np.asarray(policy.w1 - lr * grad_w1, dtype=np.float64)
    policy.b1 = np.asarray(policy.b1 - lr * grad_b1, dtype=np.float64)
    policy.w2 = np.asarray(policy.w2 - lr * grad_w2, dtype=np.float64)
    policy.b2 = np.asarray(policy.b2 - lr * grad_b2, dtype=np.float64)
    return loss, mean_entropy


def train_policy(
    dataset: Sequence[RolloutSample],
    config: PolicyConfig | None = None,
    *,
    validation_dataset: Sequence[RolloutSample] | None = None,
    checkpoint_path: str | Path | None = None,
    embedder: Embedder | None = None,
) -> TrainingResult:
    """Train Eq.6 REINFORCE on static D and keep the best held-out θ*.

    If ``validation_dataset`` is omitted, contexts are split by ``seed`` using
    :func:`bamas.rl.dataset.train_validation_split` (grouped by context id so
    no trajectory leaks).  Model selection compares expected composite reward
    on that held-out arm matrix; no importance sampling is used anywhere.
    """
    cfg = config if config is not None else PolicyConfig()
    rows = list(dataset)
    if not rows:
        raise ValueError("training dataset is empty")

    if validation_dataset is not None:
        train_rows = rows
        val_rows = list(validation_dataset)
        if not val_rows:
            raise ValueError("validation dataset is empty")
    else:
        train_rows, val_rows = train_validation_split(
            rows,
            validation_fraction=cfg.validation_fraction,
            seed=cfg.seed,
        )

    policy = Policy(cfg, embedder=embedder)
    train_contexts = context_reward_matrix(train_rows)
    x_train, r_train = _context_matrices(policy, train_contexts)
    val_contexts = context_reward_matrix(val_rows)
    x_val, r_val = _context_matrices(policy, val_contexts)
    uniform_val, greedy_val, greedy_arm = baseline_val_rewards(
        train_rows, val_rows
    )

    best_policy = policy.clone()
    best_score = _expected_reward_from_matrices(policy, x_val, r_val)
    best_epoch = 0
    history: list[EpochMetrics] = []

    for epoch in range(1, cfg.epochs + 1):
        loss, entropy = _reinforce_step(policy, x_train, r_train, cfg)
        val_score = _expected_reward_from_matrices(policy, x_val, r_val)
        history.append(
            EpochMetrics(
                epoch=epoch,
                loss=loss,
                entropy=entropy,
                val_expected_reward=val_score,
            )
        )
        if val_score > best_score:
            best_score = val_score
            best_policy = policy.clone()
            best_epoch = epoch

    saved_path: str | None = None
    if checkpoint_path is not None:
        saved_path = str(best_policy.save(checkpoint_path))

    return TrainingResult(
        policy=best_policy,
        best_epoch=best_epoch,
        best_val_expected_reward=best_score,
        uniform_val_expected_reward=uniform_val,
        greedy_val_expected_reward=greedy_val,
        greedy_arm=greedy_arm,
        history=tuple(history),
        n_train_rows=len(train_rows),
        n_validation_contexts=len(val_contexts),
        config=cfg,
        checkpoint_path=saved_path,
    )


# ---------------------------------------------------------------------------
# Execution-time default policy cache
# ---------------------------------------------------------------------------


def _default_seed(config: PolicyConfig | None) -> int:
    if config is not None:
        return config.seed
    return int(config_module.settings.rl_seed)


def load_policy(
    path: str | Path = DEFAULT_POLICY_PATH,
    *,
    embedder: Embedder | None = None,
) -> Policy:
    return Policy.load(path, embedder=embedder)


def load_or_train_policy(
    path: str | Path = DEFAULT_POLICY_PATH,
    *,
    config: PolicyConfig | None = None,
) -> Policy:
    """Load checkpoint at ``path`` or train+save the default synthetic policy.

    Used by ``execute.run_task`` when no topology override is supplied.  The
    cache is keyed by resolved path so repeated runs in a process are cheap.
    """
    target = Path(path)
    key = target.resolve()
    cached = _POLICY_CACHE.get(key)
    if cached is not None:
        return cached

    if target.is_file():
        policy = Policy.load(target)
    else:
        from .dataset import build_synthetic_dataset

        dataset = build_synthetic_dataset(seed=_default_seed(config))
        try:
            result = train_policy(dataset, config, checkpoint_path=target)
        except OSError:
            result = train_policy(dataset, config)
        policy = result.policy

    _POLICY_CACHE[key] = policy
    return policy


def clear_policy_cache() -> None:
    """Test/helper hook for switching default policy checkpoints in-process."""
    _POLICY_CACHE.clear()
