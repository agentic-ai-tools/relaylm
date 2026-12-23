"""Check whether a Hugging Face model can be downloaded before starting vLLM.

Gated models (Llama, Gemma, Mistral, ...) need the user to accept a license
on the model page and pass HF_TOKEN. Without this check vLLM pulls a 10 GB
image, starts, and only then dies with a 401 buried in container logs.
"""

import urllib.error
import urllib.parse
import urllib.request
from typing import Literal

Access = Literal["ok", "gated", "missing", "unknown"]


def check_access(
    model_id: str, token: str | None, filename: str = "config.json"
) -> Access:
    """Probe a file of the model the same way the server will download it.

    vLLM reads config.json; llama.cpp reads the one GGUF file it serves.

    "gated": exists but this token may not download it.
    "missing": no such repo, or private.
    "unknown": network trouble; callers should carry on and let vLLM try.
    """
    url = (
        "https://huggingface.co/"
        f"{urllib.parse.quote(model_id, safe='/')}/resolve/main/"
        f"{urllib.parse.quote(filename)}"
    )
    req = urllib.request.Request(url, method="HEAD")
    if token:
        # Hub only: a download redirects to another host, and urllib copies
        # ordinary headers to a redirect.
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=10):
            return "ok"
    except urllib.error.HTTPError as exc:
        # HF answers 401 both for gated repos and (to anonymous callers) for
        # repos that don't exist; only this header tells them apart.
        if exc.headers.get("X-Error-Code") == "GatedRepo":
            return "gated"
        if exc.code in (401, 403, 404):
            return "missing"
        return "unknown"
    except (urllib.error.URLError, OSError):
        return "unknown"


def gated_help(model_id: str, has_token: bool) -> str:
    steps = f"  1. Open https://huggingface.co/{model_id} and accept the license.\n"
    if has_token:
        steps += "  2. Make sure your HF_TOKEN belongs to that account.\n"
    else:
        steps += (
            "  2. Create a token at https://huggingface.co/settings/tokens and run\n"
            "     export HF_TOKEN=hf_...\n"
        )
    return f"'{model_id}' is a gated model; your account needs access.\n{steps}"
