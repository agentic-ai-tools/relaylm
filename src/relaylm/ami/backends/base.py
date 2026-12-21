"""The interface AMI plans for: every engine starts, answers and stops alike."""

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from relaylm.ami.analyzer import ModelArchitecture
from relaylm.ami.endpoints import InferenceEndpoint
from relaylm.ami.planner import Plan


@dataclass(frozen=True)
class Capabilities:
    policies: tuple[str, ...]
    out_of_core_moe: bool
    tool_calls: bool
    max_context: int  # 0: whatever the model allows


@dataclass(frozen=True)
class LaunchSpec:
    args: list[str]  # a command, or container arguments
    env: dict[str, str]
    port: int
    signature: str = field(default="")


class InferenceBackend(Protocol):
    name: str

    def capabilities(self) -> Capabilities: ...
    def can_run(self, arch: ModelArchitecture, plan: Plan) -> str | None: ...
    def configure(self, arch: ModelArchitecture, plan: Plan) -> LaunchSpec: ...
    def start(self, launch: LaunchSpec) -> None: ...
    def health(self) -> bool: ...
    def stop(self) -> None: ...
    def endpoint(self) -> str: ...
    # The engine version a policy runs, to keep its measured speeds apart.
    def version(self, policy: str) -> str | None: ...
    # What it serves once started, for the router (FS-010.3.3); None before.
    def served(self) -> InferenceEndpoint | None: ...


def answers(endpoint: str) -> bool:
    """True when the OpenAI URL lists its models."""
    try:
        with urllib.request.urlopen(f"{endpoint}/models", timeout=5) as resp:
            return bool(200 <= resp.status < 300)
    except (OSError, ValueError):
        return False


def _json(url: str, body: dict[str, Any] | None = None, timeout: float = 30) -> Any:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def probe_tool_calls(endpoint: str, timeout: float = 300) -> bool:
    """One chat request with a trivial tool: True only if the reply calls it."""
    try:
        model = _json(f"{endpoint}/models")["data"][0]["id"]
        reply = _json(
            f"{endpoint}/chat/completions",
            {
                "model": model,
                "messages": [
                    {"role": "user", "content": "What is the weather in Paris?"}
                ],
                "tools": [_WEATHER_TOOL],
                "max_tokens": 256,
            },
            timeout,
        )
        return bool(reply["choices"][0]["message"].get("tool_calls"))
    # An engine without tools answers 400; any odd reply counts as no.
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        return False


def agent_refusal(backend: InferenceBackend) -> str | None:
    """Why a coding agent cannot use this backend, or None."""
    if backend.capabilities().tool_calls:
        return None
    return f"{backend.name} cannot make tool calls"
