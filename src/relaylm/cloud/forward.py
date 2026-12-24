"""`--target bedrock`: forward each call to AWS unchanged but for its signature.

The app signed its request for the loopback proxy (often with placeholders),
so the proxy re-signs it with the developer's own session: their
`AWS_BEARER_TOKEN_BEDROCK` if set, otherwise SigV4 from botocore's credential
chain (environment, profile, SSO). Replies and errors come back as Bedrock
sent them. A failure is never answered by the local model (FR-009a).
"""

import http.client
import json
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any

from relaylm.cloud.env import PLACEHOLDER

# Re-created on the way out: signing, length and host belong to the new request.
_DROP = {"authorization", "x-api-key", "host", "content-length", "connection"}
_INSTALL = (
    "Install the cloud extra for --target bedrock: "
    "uv tool install --reinstall 'relaylm[cloud]'."
)


class Forwarder:
    def __init__(
        self,
        region: str,
        *,
        bearer: str | None = None,
        credentials: Any = None,
        timeout: float = 600.0,
    ) -> None:
        self.region = region
        self.bearer = bearer
        self.credentials = credentials  # botocore Credentials, refreshed by botocore
        self.timeout = timeout
        self.hosts = {
            "bedrock": f"https://bedrock-runtime.{region}.amazonaws.com",
            "bedrock-mantle": f"https://bedrock-mantle.{region}.api.aws",
        }

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "Forwarder":
        """The developer's session, from `env` with RelayLM's settings stripped.

        Raises RuntimeError when botocore, a region or credentials are missing,
        so `cloud run` fails before starting the command.
        """
        try:
            import botocore.session
            from botocore.exceptions import BotoCoreError
        except ImportError as exc:
            raise RuntimeError(_INSTALL) from exc
        # botocore's own order, so the app and the forwarder sign as one profile.
        profile = env.get("AWS_DEFAULT_PROFILE") or env.get("AWS_PROFILE")
        session = botocore.session.Session(profile=profile)
        try:
            region = (
                env.get("AWS_REGION")
                or env.get("AWS_DEFAULT_REGION")
                or session.get_config_variable("region")
            )
            if not region:
                raise RuntimeError(
                    "No AWS region for --target bedrock: set AWS_REGION, or a "
                    "region in your AWS profile."
                )
            if bearer := env.get("AWS_BEARER_TOKEN_BEDROCK"):
                return cls(region, bearer=bearer)
            credentials = session.get_credentials()
        except BotoCoreError as exc:  # e.g. an expired SSO token
            raise RuntimeError(
                f"Your AWS session is not usable ({exc}). Run `aws sso login` "
                "(or refresh your credentials) and try again."
            ) from exc
        if credentials is None or str(credentials.access_key).startswith(PLACEHOLDER):
            raise RuntimeError(
                "No AWS credentials found for --target bedrock. Run `aws sso login`, "
                "set AWS_PROFILE, or export credentials."
            )
        return cls(region, credentials=credentials)

    def target(self, path: str) -> tuple[str, str]:
        """(upstream URL, SigV4 service) for a proxy path."""
        mantle = path.startswith(("/anthropic/", "/openai/"))
        service = "bedrock-mantle" if mantle else "bedrock"
        return self.hosts[service] + path, service

    def _headers(
        self,
        method: str,
        url: str,
        service: str,
        raw: bytes,
        headers: Mapping[str, str],
    ) -> dict[str, str]:
        out = {
            k: v
            for k, v in headers.items()
            if k.lower() not in _DROP and not k.lower().startswith("x-amz-")
        }
        if self.bearer:
            out["Authorization"] = f"Bearer {self.bearer}"
            return out
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        request = AWSRequest(method=method, url=url, data=raw, headers=out)
        SigV4Auth(
            self.credentials.get_frozen_credentials(), service, self.region
        ).add_auth(request)
        return dict(request.headers.items())

    def send(
        self, method: str, path: str, raw: bytes, headers: Mapping[str, str]
    ) -> tuple[int, bytes, dict[str, str]]:
        """(status, body, headers) as Bedrock answered; a 503 if unreachable."""
        url, service = self.target(path)
        try:
            send = self._headers(method, url, service, raw, headers)
        except Exception as exc:  # credentials expired mid-run, refresh failed
            return _error(
                403,
                "ExpiredTokenException",
                f"Re-signing for Bedrock failed ({exc}). Run `aws sso login`.",
            )
        req = urllib.request.Request(url, data=raw or None, headers=send, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.status, resp.read(), dict(resp.headers.items())
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read(), dict(exc.headers.items())
        except TimeoutError:
            return _error(408, "ModelTimeoutException", "Bedrock took too long.")
        except (OSError, http.client.HTTPException) as exc:  # or cut off mid-reply
            return _error(
                503, "ServiceUnavailableException", f"Bedrock is not reachable: {exc}"
            )


def _error(status: int, code: str, message: str) -> tuple[int, bytes, dict[str, str]]:
    headers = {"Content-Type": "application/json", "x-amzn-ErrorType": code}
    return status, json.dumps({"message": message}).encode(), headers
