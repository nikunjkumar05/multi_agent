"""Model tiering from a dated Chatbot Arena snapshot (paper p.2: LMSys as proxy).
APPROXIMATE snapshot, 2026-03 — refresh from lmarena.ai and bump the date
before relying on absolute scores. Only relative ordering matters for tiering.
"""

ARENA_SNAPSHOT_DATE = "2026-03"

ARENA_SCORES: dict[str, float] = {
    "deepseek-v3": 1318.0,
    "gpt-4.1-nano": 1275.0,
}


def rank_pool(models: list[str]) -> list[str]:
    """Best -> worst by Arena score. Unknown models rank last (score 0)."""
    return sorted(models, key=lambda m: ARENA_SCORES.get(m, 0.0), reverse=True)


def assign_tiers(models: list[str]) -> dict[str, str]:
    """Dense tiers A1..An (A1 = best). Ties share a tier."""
    ranked = rank_pool(models)
    tiers: dict[str, str] = {}
    tier_idx = 0
    prev_score: float | None = None
    for pos, m in enumerate(ranked):
        score = ARENA_SCORES.get(m, 0.0)
        if prev_score is not None and score < prev_score:
            tier_idx = pos  # dense ranking step
        tiers[m] = f"A{tier_idx + 1}"
        prev_score = score
    return tiers


def tier_number(tier: str) -> int:
    """'A1' -> 1 (the ILP in Phase 2 wants integer indices)."""
    return int(tier[1:])