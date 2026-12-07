from __future__ import annotations

import argparse
import importlib.util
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


def test_the_opener_speaks_http_only() -> None:
    names = {type(handler).__name__ for handler in smoke.HTTP_ONLY.handlers}
    assert {"HTTPHandler", "HTTPSHandler", "UnknownHandler"} <= names
    assert "FileHandler" not in names
    assert "FTPHandler" not in names
