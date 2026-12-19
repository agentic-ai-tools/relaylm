"""Engines AMI can plan for, by name. Only this package starts processes."""

from relaylm.ami.backends.base import InferenceBackend
from relaylm.ami.backends.cloud import CloudBackend
from relaylm.ami.backends.colibri import ColibriBackend
from relaylm.ami.backends.vllm import ContainerBackend

# The order breaks ties between equally fast backends.
_NAMES = ("vllm", "llamacpp", "colibri", "cloud")


def list_backends() -> list[str]:
    return list(_NAMES)


def get_backend(name: str) -> InferenceBackend:
    if name in ("vllm", "llamacpp"):
        return ContainerBackend(name)
    if name == "colibri":
        return ColibriBackend()
    if name == "cloud":
        return CloudBackend()
    raise ValueError(f"Unknown backend {name!r}; known: {', '.join(_NAMES)}")
