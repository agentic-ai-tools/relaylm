"""Whether an HTTP server answers."""

import http.client
import urllib.request

# What asking a server that is down, or is not an HTTP server, raises.
UNANSWERED = (OSError, http.client.HTTPException, ValueError)


def http_ok(url: str, timeout: float = 5, key: str | None = None) -> bool:
    """True when `url` answers 2xx, sent `key` as a bearer token when given."""
    headers = {} if key is None else {"Authorization": f"Bearer {key}"}
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return bool(200 <= resp.status < 300)
    except UNANSWERED:
        return False
