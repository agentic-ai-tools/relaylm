"""Cloud providers: reached through the router, so there is nothing to start."""

from relaylm.ami.analyzer import ModelArchitecture
from relaylm.ami.backends.base import Capabilities, LaunchSpec, answers
from relaylm.ami.planner import Plan


class CloudBackend:
    name = "cloud"

    def capabilities(self) -> Capabilities:
        return Capabilities((), False, True, 0)

    def can_run(self, arch: ModelArchitecture, plan: Plan) -> str | None:
        return "cloud models run no local plan"

    def configure(self, arch: ModelArchitecture, plan: Plan) -> LaunchSpec:
        raise ValueError(self.can_run(arch, plan))

    def start(self, launch: LaunchSpec) -> None:
        pass

    def health(self) -> bool:
        return answers(self.endpoint())

    def stop(self) -> None:
        pass

    def version(self, policy: str) -> str | None:
        return None

    def served(self) -> None:
        return None  # a cloud provider is no local endpoint for the router

    def endpoint(self) -> str:
        from relaylm.cloud.run import router_target
        from relaylm.config.loader import load_config

        return f"{router_target(load_config())[0]}/v1"
