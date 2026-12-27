"""Single source of truth for settings + price table.
Price snapshot: 2026-03. Verify prices before making cost claims.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict

# model -> (input $/1M, output $/1M). Snapshot 2026-03.
PRICE_TABLE: dict[str, tuple[float, float]] = {
    "deepseek-v3": (0.27, 1.10),
    "gpt-4.1-nano": (0.10, 0.40),
}
PRICE_TABLE_DATE = "2026-03"

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "bamas"
    app_version: str = "0.1.0"

    # Phase 7 — CLI / optional service / persistence.
    database_url: str = "sqlite:///./bamas.db"  # DATABASE_URL; postgresql:// opt-in
    openai_api_key: str = ""                    # OPENAI_API_KEY
    openai_base_url: str = "https://api.openai.com/v1"  # any OpenAI-compatible /v1
    openai_timeout_s: float = 60.0
    bamas_model_map: str = ""                   # JSON map, e.g. {"deepseek-v3":"..."}

    # Fraction of budget consumed at which behaviour changes
    band_downgrade_at: float = 0.70   # HEALTHY -> TIER_DOWNGRADE
    band_degrade_at: float = 0.90     # TIER_DOWNGRADE -> STRUCTURAL_DEGRADE
    band_critical_at: float = 1.00    # -> CRITICAL
    pre_llm_skip_at: float = 0.90     # N6: skip LLM call at >= 90% spent
    circuit_breaker_at: float = 1.10  # hard stop at 110%
    parallel_cap_fraction: float = 0.80  # N8: split only 80% of headroom across branches

    # Phase 4 — mid-execution degradation (N2, plan lines 159–166)
    fast_path_at: float = 0.80       # >=80% => jump straight to linear
    stop_at: float = 0.95            # >=95% => budget-exhausted stop
    max_degradations: int = 5        # hard cap on degradation transitions
    degrade_wall_clock_s: float = 300.0  # global degradation-loop wall clock
    audit_ring_size: int = 1024      # in-memory audit ring buffer capacity

    # Phase 5 — offline REINFORCE topology policy (plan lines 168–175).
    # Eq.5 composite reward constants (paper omits numeric values).
    rl_w_perf: float = 1.0
    rl_w_cost: float = 1.0
    rl_c_succ: float = 1.0
    rl_c_fail: float = 1.0
    rl_c_overflow: float = 2.0
    rl_g: float = 1.0

    # Eq.6 policy/optimizer constants (paper omits numeric values).
    rl_beta: float = 0.01            # entropy bonus coefficient
    rl_learning_rate: float = 0.15   # full-batch REINFORCE step size
    rl_epochs: int = 400             # training epochs per candidate
    rl_embedding_dim: int = 64       # hashed bag-of-words embedding size
    rl_hidden_dim: int = 32          # one hidden layer (softmax MLP)
    rl_seed: int = 0                 # deterministic initialization / splits
    rl_validation_fraction: float = 0.25  # context-group held-out split

settings = Settings()