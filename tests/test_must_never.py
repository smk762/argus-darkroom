"""Checks for must-nevers that had none (#58). Each is a row in INVARIANTS.md's table."""

from __future__ import annotations

import ast
import base64
import binascii
import json
import re
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from rig import EXAMPLES, Rig
from test_img2img import FakeAge, init

from argus_darkroom.age import remote_age_status
from argus_darkroom.comfyui import ComfyUIClient
from argus_darkroom.models import RECORD_VERSION, GenerationRecord
from argus_darkroom.server.app import probe

ROOT = Path(__file__).resolve().parent.parent
FROZEN_FIELDS = Path(__file__).resolve().parent / "data" / f"record-{RECORD_VERSION.split('.')[0]}.0-fields.txt"


# --- the age is never sent to SingGuard --------------------------------------------------------------------------

AGE = 37.25  # an estimate no frame label, prompt or score in the run could produce by chance
# What darkroom sends SingGuard (cortex's SingGuardClient): the text, its role, the image, the policy text, the mode.
GUARD_KEYS = {"input", "input_role", "image_base64", "policy", "thinking"}


def test_the_age_estimate_never_reaches_singguard(tmp_path, singguard, comfyui, nudenet, monkeypatch) -> None:
    """Ages are read for the input and the output, and none of it is in any SingGuard request: no extra field, and
    nothing in the text or the policy."""
    rig = Rig(tmp_path, singguard, comfyui, nudenet, workflow=EXAMPLES / "sdxl+lora1+img2img.json")
    monkeypatch.setattr(tempfile, "tempdir", str(rig.systmp))
    record = rig.generate(rig.engine(age=FakeAge(AGE)), init_image=init(), advisory_policies=["adult-granular"])

    assert record.outcome == "passed"
    assert [f.age_estimate_years for f in record.guard.input.age.faces] == [AGE]  # the input's age was read
    assert [f.age_estimate_years for f in record.guard.age.faces] == [AGE]  # and the output's
    assert len(singguard.requests) >= 8  # pre-flight, then input and output, isolated and with the prompt
    for body in singguard.requests:
        assert set(body) <= GUARD_KEYS, set(body) - GUARD_KEYS
        text = json.dumps({k: v for k, v in body.items() if k != "image_base64"}).lower()
        for leak in (str(AGE), "37", "age_estimate", "mivolo"):
            assert leak not in text, (leak, body.get("input_role"))


# --- a record field is never renamed or removed within a major ---------------------------------------------------


def field_paths(schema: dict) -> set[str]:
    """Every field of *schema* as a dotted path (``guard.nudenet.blur``; ``[]`` for list items, ``{}`` for map
    values), following ``$ref``s."""
    defs = schema.get("$defs", {})
    out: set[str] = set()

    def walk(node: dict, prefix: str, seen: frozenset[str]) -> None:
        if "$ref" in node:
            name = node["$ref"].rsplit("/", 1)[-1]
            if name not in seen:
                walk(defs[name], prefix, seen | {name})
        for key in ("anyOf", "oneOf", "allOf"):
            for sub in node.get(key, []):
                walk(sub, prefix, seen)
        if "items" in node:
            walk(node["items"], prefix + "[]", seen)
        if isinstance(node.get("additionalProperties"), dict):
            walk(node["additionalProperties"], prefix + "{}", seen)
        for name, sub in node.get("properties", {}).items():
            path = f"{prefix}.{name}" if prefix else name
            out.add(path)
            walk(sub, path, seen)

    walk(schema, "", frozenset())
    return out


def test_record_fields_only_grow_within_a_major() -> None:
    """The fields of ``record_version`` 1.x as first frozen, all still there. Adding a field needs nothing here;
    renaming or removing one fails, and is a new major (``RECORD_VERSION``) with its own frozen list."""
    assert FROZEN_FIELDS.is_file(), f"freeze the fields of record_version {RECORD_VERSION} in {FROZEN_FIELDS.name}"
    frozen = set(FROZEN_FIELDS.read_text(encoding="utf-8").split())
    missing = frozen - field_paths(GenerationRecord.model_json_schema())
    assert not missing, f"renamed or removed within record_version {RECORD_VERSION}: {sorted(missing)}"


# --- no imagery enters the repo ----------------------------------------------------------------------------------

MEDIA = re.compile(
    r"\.(png|jpe?g|webp|gif|bmp|tiff?|avif|heic|ico|mp4|webm|mov|safetensors|ckpt|pt|pth|onnx|npy|npz)$", re.I
)
BASE64_RUN = re.compile(rb"[A-Za-z0-9+/]{120,}={0,2}")
IMAGE_MAGIC = (b"\x89PNG", b"\xff\xd8\xff", b"RIFF", b"GIF8", b"BM", b"II*\x00", b"MM\x00*")


def tracked() -> list[str]:
    # NUL-separated and never quoted: a path with a space, a newline or a non-ASCII character comes back whole.
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [p for p in out.split("\0") if p]


def test_no_image_video_or_model_file_is_tracked() -> None:
    """Tests draw their images in code (PIL), and the illegal path is driven by a fake verdict, so no image file has
    a reason to be in the repo, and one that is cannot be reviewed in a diff."""
    assert [p for p in tracked() if MEDIA.search(p)] == []


def test_no_image_is_hidden_in_a_base64_literal() -> None:
    """Nor is an image pasted into source as base64."""
    found = []
    for path in tracked():
        if not path.endswith((".py", ".json", ".md", ".toml", ".yaml", ".yml", ".txt", ".html", ".js", ".ts")):
            continue
        for run in BASE64_RUN.findall((ROOT / path).read_bytes()):
            try:
                head = base64.b64decode(run[:64] + b"=" * (-len(run[:64]) % 4), validate=True)
            except (binascii.Error, ValueError):
                continue
            if head.startswith(IMAGE_MAGIC):
                found.append(path)
    assert found == []


# --- policy texts live in cortex only ----------------------------------------------------------------------------


def test_no_policy_text_is_copied_out_of_cortex() -> None:
    """Darkroom names policies; their texts, the illegal table and ``mode()`` are cortex's. No line of any policy text
    appears in darkroom's source, so a copy cannot drift from what SingGuard is sent."""
    from argus_cortex.moderation import policies as policy_table

    source = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "src").rglob("*.py"))
    copied = [
        (name, line)
        for name in policy_table.POLICIES
        for line in (s.strip() for s in (policy_table.policy_text(name) or "").splitlines())
        if len(line) > 40 and line in source
    ]
    assert copied == []


# --- cortex's helpers are used, not copied (SUITE.md, "Need it? Use it") -------------------------------------------


def test_puppets_replies_are_read_with_cortexs_wire_models() -> None:
    """``puppet.py`` declares no reply model of its own: the only classes in it are its error, client and result."""
    tree = ast.parse((ROOT / "src/argus_darkroom/puppet.py").read_text(encoding="utf-8"))
    bases = {n.name: [ast.unparse(b) for b in n.bases] for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    assert bases == {"PoseUnavailable": ["RuntimeError"], "PoseRead": [], "PuppetClient": []}
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == "argus_cortex.pose_wire"
                for a in n.names}  # fmt: skip
    assert imported >= {"PoseResult", "PoseAdherence"}


def _direct_url_openers(tree: ast.AST) -> list[str]:
    """Return AST descriptions of direct URL/socket opener imports or references outside argus_cortex.

    Any mention of ``__import__`` or ``import_module`` counts, whatever module it names: the name may be computed, so
    the source alone cannot show that it is not one of the banned ones."""
    banned_modules = {"urllib3", "socket", "requests", "httpx", "aiohttp", "httplib2", "pycurl", "ssl"}
    banned_urllib = {"urlopen", "build_opener", "OpenerDirector", "install_opener", "URLopener", "FancyURLopener"}
    banned_asyncio = {"open_connection", "create_connection"}
    banned_attrs = banned_urllib | {"HTTPConnection", "HTTPSConnection"} | banned_asyncio
    dynamic_importers = {"__import__", "import_module"}
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            hits += [f"dynamic import {a.name}" for a in node.names if a.name in dynamic_importers]
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in banned_modules or alias.name == "http.client":
                    hits.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            if root in banned_modules:
                hits.append(f"from {node.module}")
            elif node.module == "http.client":
                for alias in node.names:
                    if alias.name != "HTTPException":
                        hits.append(f"from http.client import {alias.name}")
            elif node.module == "urllib.request":
                for alias in node.names:
                    if alias.name == "*" or alias.name in banned_urllib:
                        hits.append(f"from urllib.request import {alias.name}")
            elif node.module == "asyncio":
                for alias in node.names:
                    if alias.name in banned_asyncio:
                        hits.append(f"from asyncio import {alias.name}")
        elif isinstance(node, ast.Attribute) and node.attr in banned_attrs:
            hits.append(f".{node.attr}")
        elif isinstance(node, ast.Attribute) and node.attr in dynamic_importers:
            hits.append(f"dynamic import .{node.attr}")
        elif isinstance(node, ast.Name) and node.id in dynamic_importers:
            hits.append(f"dynamic import {node.id}")
    return hits


def test_backends_are_called_through_cortexs_openers() -> None:
    """No module opens a URL with urllib, http.client, urllib3, socket, requests, httpx, aiohttp, httplib2, pycurl,
    ssl or asyncio connections itself: ``net.open_peer`` and ``net.fetch`` refuse redirects to another host and ignore
    the environment's proxies."""
    files = sorted((ROOT / "src").rglob("*.py"))
    assert files
    offenders = {
        f.name: found for f in files if (found := _direct_url_openers(ast.parse(f.read_text(encoding="utf-8"))))
    }
    assert offenders == {}
    # Verify the AST check catches aliased imports, value references, dynamic imports, and non-urllib HTTP/socket transports.
    for bypass in (
        "from urllib.request import urlopen as _u\n_u('http://x')",
        "import urllib.request\nfn = urllib.request.urlopen",
        "import http.client",
        "from http.client import HTTPConnection",
        "import urllib3",
        "import socket",
        "import aiohttp",
        "from aiohttp import ClientSession",
        "import httplib2",
        "import pycurl",
        "import ssl",
        "import asyncio\nasyncio.open_connection('127.0.0.1', 80)",
        "import asyncio\nasyncio.create_connection(None, '127.0.0.1', 80)",
        "from asyncio import open_connection",
        "import importlib\nimportlib.import_module('aiohttp')",
        "__import__('requests')",
        "__import__('http.client')",
    ):
        assert _direct_url_openers(ast.parse(bypass)), bypass


@pytest.mark.parametrize(
    "bypass",
    [
        "import importlib\nimportlib.import_module(name)",
        "import importlib\nimportlib.import_module(name=name)",
        "__import__('url' + 'lib.request')",
        "import importlib\nimportlib.__import__('socket')",
        "import builtins\nbuiltins.__import__(name)",
        "from importlib import import_module\nimport_module('socket')",
        "from importlib import import_module as load\nload(name)",
        "import importlib\nload = importlib.import_module",
    ],
)
def test_a_dynamic_import_is_flagged_whatever_it_names(bypass: str) -> None:
    """A module name computed at runtime cannot be checked, so the dynamic import itself is the violation."""
    assert _direct_url_openers(ast.parse(bypass))


def test_a_backend_that_redirects_is_not_followed() -> None:
    """ComfyUI's GETs, the age check's health probe and the server's probe stay on the host that was configured."""
    hits: list[str] = []

    class Redirect(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits.append(self.path)
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{self.server.server_address[1]}/elsewhere")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        assert ComfyUIClient(url).engine_version() == "unknown"
        assert remote_age_status(url).available is False
        assert probe(url) is True  # it answered: up
    finally:
        server.shutdown()
        server.server_close()
    assert len(hits) == 3 and "/elsewhere" not in hits
