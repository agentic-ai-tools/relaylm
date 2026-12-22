"""Engines AMI can plan for, by name. Only this package starts processes."""

from collections.abc import Collection, Sequence
from pathlib import Path

from relaylm.ami import estimator, planner
from relaylm.ami.analyzer import ModelArchitecture
from relaylm.ami.backends.base import InferenceBackend
from relaylm.ami.backends.cloud import CloudBackend
from relaylm.ami.backends.colibri import ColibriBackend
from relaylm.ami.backends.vllm import ContainerBackend
from relaylm.ami.profiler import MemoryTopology

# The order breaks ties between equally fast backends.
_NAMES = ("vllm", "llamacpp", "colibri", "cloud")


def list_backends() -> list[str]:
    return list(_NAMES)


def get_backend(name: str, model_dir: Path | None = None) -> InferenceBackend:
    """`model_dir`: where Colibrì also looks for model files (`--model-dir`)."""
    if name in ("vllm", "llamacpp"):
        return ContainerBackend(name)
    if name == "colibri":
        return ColibriBackend(model_dir=model_dir)
    if name == "cloud":
        return CloudBackend()
    raise ValueError(f"Unknown backend {name!r}; known: {', '.join(_NAMES)}")


# No estimate: the backend can run the plan, at an unknown speed.
Choice = tuple[InferenceBackend, planner.Plan, estimator.Estimate | None]


def pick(
    arch: ModelArchitecture,
    topo: MemoryTopology,
    context: int,
    engines: Sequence[tuple[InferenceBackend, estimator.History | None]],
    tried: Collection[tuple[str, str]] = (),
) -> tuple[Choice | None, dict[str, str]]:
    """The backend and plan with the best low speed that a backend can run,
    and why each backend that runs none of the plans cannot (FS-006.3.16). An
    unknown speed is no refusal: it ranks below any known one (FS-006.3.33).

    `engines` pairs each backend with its own measured speeds; their order
    breaks ties.
    """
    # shortcut: a plan known to be slow hides one of unknown speed; list both
    # when users meet that case.
    plans = [p for p in planner.plan_policies(arch, topo, context).values() if p]
    choices: list[Choice] = []
    reasons: dict[str, str] = {}
    for backend, history in engines:
        limit = backend.capabilities().max_context
        best: tuple[planner.Plan, estimator.Estimate | None] | None = None
        why: set[str] = set()
        for plan in plans:
            if (backend.name, plan.policy) in tried:
                why.add(f"{plan.policy} already tried")
            elif limit and plan.context > limit:
                why.add(f"at most {limit} tokens of context")
            elif reason := backend.can_run(arch, plan):
                why.add(reason)
            else:
                est = estimator.estimate(plan, arch, topo, history)
                if best is None or planner.rank(plan, est) > planner.rank(*best):
                    best = (plan, est)
        if best:
            choices.append((backend, *best))
        else:
            reasons[backend.name] = "; ".join(sorted(why)) or "no plan fits"
    # max() keeps the first of equal speeds, so the order of engines breaks ties.
    choice = max(choices, key=lambda c: planner.rank(c[1], c[2])) if choices else None
    return choice, reasons
