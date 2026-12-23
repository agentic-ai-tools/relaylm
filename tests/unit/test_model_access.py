import urllib.error
from email.message import Message
from unittest.mock import MagicMock, patch

import pytest

from relaylm.models.access import check_access, gated_help


def _http_error(code: int, error_code: str | None = None) -> urllib.error.HTTPError:
    headers = Message()
    if error_code:
        headers["X-Error-Code"] = error_code
    return urllib.error.HTTPError("u", code, "x", headers, None)


def _ok() -> MagicMock:
    resp = MagicMock()
    resp.__enter__ = lambda self: self
    resp.__exit__ = lambda *_: False
    return resp


@pytest.mark.parametrize(
    ("side_effect", "expected"),
    [
        (_http_error(401, "GatedRepo"), "gated"),
        (_http_error(403, "GatedRepo"), "gated"),
        # Anonymous request for a repo that doesn't exist: 401, no code.
        (_http_error(401), "missing"),
        (_http_error(404, "RepoNotFound"), "missing"),
        (_http_error(500), "unknown"),
        (urllib.error.URLError("offline"), "unknown"),
    ],
)
def test_maps_errors(side_effect: Exception, expected: str) -> None:
    with patch("urllib.request.urlopen", side_effect=side_effect):
        assert check_access("meta-llama/Llama-3.2-1B-Instruct", None) == expected


def test_ok_and_sends_token_to_config_url() -> None:
    with patch("urllib.request.urlopen", return_value=_ok()) as urlopen:
        assert check_access("Qwen/Qwen3-0.6B", "hf_abc") == "ok"
    req = urlopen.call_args.args[0]
    assert req.full_url == (
        "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/config.json"
    )
    assert req.get_header("Authorization") == "Bearer hf_abc"
    assert req.get_method() == "HEAD"


def test_no_auth_header_without_token() -> None:
    with patch("urllib.request.urlopen", return_value=_ok()) as urlopen:
        check_access("Qwen/Qwen3-0.6B", None)
    assert urlopen.call_args.args[0].get_header("Authorization") is None


def test_help_mentions_license_page_and_token() -> None:
    msg = gated_help("meta-llama/Llama-3.2-1B-Instruct", has_token=False)
    assert "https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct" in msg
    assert "HF_TOKEN" in msg


def test_probes_given_file() -> None:
    with patch("urllib.request.urlopen", return_value=_ok()) as urlopen:
        check_access("Qwen/Qwen3-4B-GGUF", None, "Qwen3-4B-Q4_K_M.gguf")
    assert urlopen.call_args.args[0].full_url == (
        "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf"
    )


def test_token_is_not_sent_on_to_a_redirect() -> None:
    with patch("urllib.request.urlopen", return_value=_ok()) as urlopen:
        check_access("Qwen/Qwen3-4B-GGUF", "hf_abc", "m.gguf")
    # urllib copies `headers` to the redirected request, and only those.
    assert "Authorization" not in urlopen.call_args.args[0].headers
