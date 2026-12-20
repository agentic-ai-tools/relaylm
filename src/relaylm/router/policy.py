"""Router-neutral routing policy, read from relaylm's config.

Users set `routing.*` in ~/.config/relaylm/config.yml; each router backend
translates it to its own config, so the settings survive a router swap.
"""

from typing import Any

# A prompt with any of these goes to the cloud model. Chosen because the
# LiteLLM heuristic alone scored hard coding tasks (refactors, migrations,
# concurrency bugs) as SIMPLE/MEDIUM and kept them local.
DEFAULT_COMPLEX_KEYWORDS = (
    "refactor",
    "migrate",
    "migration",
    "architecture",
    "design a",
    "root cause",
    "race condition",
    "deadlock",
    "concurrency",
    "concurrent",
    "distributed",
    "investigate",
    "prove",
    "memory leak",
    "whole codebase",
    "entire codebase",
    "across the codebase",
)


TIERS = ("SIMPLE", "MEDIUM", "COMPLEX", "REASONING")
# Between registry sizes: 14.8B models keep the SIMPLE+MEDIUM split the router
# was tuned on; only the 32.8B models also take COMPLEX.
STRONG_LOCAL_PARAMS_B = 14.0
LARGE_LOCAL_PARAMS_B = 30.0
# Slowest decode speed at which a tier is still worth answering locally.
# shortcut: fixed per tier; make them config keys if users disagree.
SIMPLE_MIN_TOK_S = 2.0
MEDIUM_MIN_TOK_S = 5.0
COMPLEX_MIN_TOK_S = 5.0


def local_tiers(params_b: float, on_gpu: bool) -> list[str]:
    """Complexity tiers the local model serves when a cloud provider exists."""
    if on_gpu and params_b >= LARGE_LOCAL_PARAMS_B:
        return list(TIERS[:3])
    if on_gpu and params_b >= STRONG_LOCAL_PARAMS_B:
        return list(TIERS[:2])
    return list(TIERS[:1])


def speed_tiers(params_b: float, tok_s: float) -> list[str]:
    """Tiers the size allows (device ignored) and the decode speed reaches."""
    sizes = (0.0, STRONG_LOCAL_PARAMS_B, LARGE_LOCAL_PARAMS_B)
    speeds = (SIMPLE_MIN_TOK_S, MEDIUM_MIN_TOK_S, COMPLEX_MIN_TOK_S)
    if tok_s < SIMPLE_MIN_TOK_S:
        return []
    return [
        tier
        for tier, size, speed in zip(TIERS, sizes, speeds, strict=False)
        if params_b >= size and tok_s >= speed
    ]


def resolve_local_tiers(
    config: dict[str, Any],
    params_b: float,
    on_gpu: bool,
    tok_s: float | None = None,
) -> list[str]:
    """`routing.local_tiers`, else the split by speed, else by size and device."""
    value = (config.get("routing") or {}).get("local_tiers")
    if value is None:
        if tok_s is not None:
            return speed_tiers(params_b, tok_s)
        return local_tiers(params_b, on_gpu)
    if isinstance(value, list) and all(isinstance(t, str) for t in value):
        chosen = {t.strip().upper() for t in value}
        if chosen <= set(TIERS):
            return [t for t in TIERS if t in chosen]
    raise ValueError(
        "routing.local_tiers in config.yml must be a list of: " + ", ".join(TIERS)
    )


def complex_keywords(config: dict[str, Any]) -> list[str]:
    """`routing.complex_keywords`, or the defaults when unset. [] disables."""
    value = (config.get("routing") or {}).get("complex_keywords")
    if value is None:
        return list(DEFAULT_COMPLEX_KEYWORDS)
    if not isinstance(value, list) or not all(isinstance(k, str) for k in value):
        raise ValueError(
            "routing.complex_keywords in config.yml must be a list of strings"
        )
    return [k.strip() for k in value if k.strip()]
