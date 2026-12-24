from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CodingAgent:
    name: str
    display_name: str
    detected: bool
    version: str | None = None
    install_path: str | None = None
    detected_via: str | None = None


@dataclass
class ConfigChange:
    path: str
    operation: str
    value: Any


@dataclass
class ConfigBackup:
    file_path: Path | None = None
    timestamp: str | None = None
    reason: str = "autoconfig-pre-write"


@dataclass
class AutoconfigResult:
    agents: list[CodingAgent]
    changes: list[ConfigChange] = field(default_factory=list)
    backup: ConfigBackup | None = None
    summary: str = ""


@dataclass
class RevertResult:
    success: bool
    message: str = ""


@dataclass
class AgentConfigResult:
    agent: str
    status: str  # "written", "unchanged" or "manual" (file has comments)
    path: Path
    backup: Path | None = None
    snippet: str = ""
