from __future__ import annotations

import argparse
import importlib.util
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
