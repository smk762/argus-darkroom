from __future__ import annotations

import argparse
import importlib.util
import urllib.error
import urllib.request
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location("demo_smoke", Path(__file__).parent.parent / "demo" / "smoke.py")
assert _SPEC and _SPEC.loader
smoke = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(smoke)


def test_the_smoke_script_takes_only_an_http_server_url() -> None:
    assert smoke.server_url("http://127.0.0.1:8106/") == "http://127.0.0.1:8106"
    assert smoke.server_url("https://darkroom.example") == "https://darkroom.example"
    for url in ("file:///etc/passwd", "ftp://127.0.0.1/", "127.0.0.1:8106", "http://"):
        with pytest.raises(argparse.ArgumentTypeError):
            smoke.server_url(url)


def test_post_refuses_a_non_http_scheme(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the opener must not run")

    monkeypatch.setattr(smoke.HTTP_ONLY, "open", boom)
    for base in ("file:///etc/passwd", "ftp://127.0.0.1", "data:text/plain,hi"):
        with pytest.raises(ValueError, match="non-http"):
            smoke.post(base, "/generate/stream", {"user_prompt": "x"})


def test_post_sends_an_http_url(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    class _Body:
        status = 200

        def read(self) -> bytes:
            return b"ok"

        def __enter__(self) -> _Body:
            return self

        def __exit__(self, *_args: object) -> bool:
            return False

    def fake_open(request: urllib.request.Request, timeout: float) -> _Body:
        seen["url"] = request.full_url
        seen["data"] = request.data
        seen["timeout"] = timeout
        return _Body()

    monkeypatch.setattr(smoke.HTTP_ONLY, "open", fake_open)
    assert smoke.post("http://127.0.0.1:8106", "/generate/stream", {"user_prompt": "x"}) == (200, "ok")
    assert seen == {
        "url": "http://127.0.0.1:8106/generate/stream",
        "data": b'{"user_prompt": "x"}',
        "timeout": 60,
    }


def test_the_opener_speaks_http_only(tmp_path: Path) -> None:
    handlers = smoke.HTTP_ONLY.handlers
    for wanted in (urllib.request.HTTPHandler, urllib.request.HTTPSHandler, urllib.request.UnknownHandler):
        assert any(isinstance(handler, wanted) for handler in handlers)
    # By class, so a subclass under another name is caught too.
    local = (urllib.request.FileHandler, urllib.request.FTPHandler, urllib.request.DataHandler)
    assert not any(isinstance(handler, local) for handler in handlers)
    # And by behaviour: whatever the handlers are called, these schemes do not open.
    secret = tmp_path / "secret.txt"
    secret.write_text("local file")
    for url in (secret.as_uri(), "ftp://127.0.0.1:1/secret.txt", "data:text/plain,hi"):
        with pytest.raises(urllib.error.URLError, match="unknown url type"):
            smoke.HTTP_ONLY.open(url, timeout=1)
