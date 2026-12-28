"""Fake ComfyUI: the HTTP API on one port and the websocket on another, in the pattern of ``FakeSingGuard``.

It keeps a ``history`` like the real thing (an entry, with the submitted graph, is written when a prompt stops and stays
until deleted), so tests can assert that darkroom cleared it. The PNG it returns is a flat grey square, never real content.
"""

from __future__ import annotations

import io
import json
import struct
import threading
import urllib.parse
import uuid
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

# (fake, prompt_id, graph) -> messages to send: dicts become JSON text frames, bytes go as binary frames
Script = Callable[["FakeComfyUI", str, dict], list]

PREVIEW_HEADER = struct.pack(">II", 1, 1)  # event type PREVIEW_IMAGE, format JPEG
IMAGE_HEADER = struct.pack(">II", 1, 2)  # format PNG


def grey_png(size: int = 64) -> bytes:
    """Grey with one lighter pixel, because a frame of one colour is a blank render."""
    image = Image.new("RGB", (size, size), (128, 128, 128))
    image.putpixel((0, 0), (129, 129, 129))
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


def blank_png(size: int = 64) -> bytes:
    """What a render of NaNs comes back as."""
    buf = io.BytesIO()
    Image.new("RGB", (size, size), (0, 0, 0)).save(buf, "PNG")
    return buf.getvalue()


def event(kind: str, **data: object) -> dict:
    return {"type": kind, "data": data}


def default_script(fake: FakeComfyUI, prompt_id: str, graph: dict) -> list:
    save = next(i for i, n in graph.items() if n["class_type"] == "SaveImageWebsocket")
    return [
        event("execution_start", prompt_id=prompt_id),
        event("executing", node="3", prompt_id=prompt_id),
        PREVIEW_HEADER + b"latent preview, not the image",
        event("progress", value=1, max=2, node="3", prompt_id=prompt_id),
        event("progress", value=2, max=2, node="3", prompt_id=prompt_id),
        event("executing", node=save, prompt_id=prompt_id),
        IMAGE_HEADER + (fake.depth_png if is_depth(graph) else fake.png),
        event("executing", node=None, prompt_id=prompt_id),
    ]


def is_depth(graph: dict) -> bool:
    return any(n["class_type"] == "DarkroomDepthAnything" for n in graph.values())


def gradient_png(width: int = 32, height: int = 32) -> bytes:
    """What the depth node sends back: grey, brighter (nearer) to the bottom, as RGB like ComfyUI's IMAGE."""
    image = Image.new("RGB", (width, height))
    for y in range(height):
        for x in range(width):
            v = 40 + y * 160 // max(height - 1, 1)
            image.putpixel((x, y), (v, v, v))
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


class FakeComfyUI:
    def __init__(
        self,
        script: Script = default_script,
        output_nodes: frozenset[str] = frozenset({"SaveImageWebsocket"}),
        unknown_nodes: frozenset[str] = frozenset(),
    ) -> None:
        self.script = script
        self.output_nodes = output_nodes
        self.unknown_nodes = unknown_nodes
        self.png = grey_png()
        self.depth_png = gradient_png()  # sent for a depth graph; at another size than the image, as the model may
        self.version = "0.3.test"
        self.reject_with: dict | None = None
        self.history: dict[str, dict] = {}
        self.graphs: list[dict] = []
        self.calls: list[tuple[str, str]] = []
        self.interrupted: list[str] = []  # prompt ids deleted from the queue
        self.interrupts: list[dict] = []  # every POST /interrupt body
        self.busy_with: str | None = None  # another client's prompt running: ours then wait in queue_pending
        self.queued: list[str] = []  # our prompts not yet finished, deleted or interrupted
        self.stop_delay = 0.0  # seconds a failed or interrupted prompt takes to stop, as a real one's current node does
        self.lose_prompt_reply = False  # POST /prompt queues the prompt, then drops the connection without an answer
        self._entries: dict[str, dict] = {}  # what the history will hold for each prompt
        self._lock = threading.Lock()
        self._conns: dict[str, object] = {}
        self._registered = threading.Condition()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, status: int, body: object) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                fake.calls.append(("GET", self.path))
                if self.path == "/system_stats":
                    self._send(200, {"system": {"comfyui_version": fake.version}})
                elif self.path == "/history":
                    self._send(200, fake.history)
                elif self.path == "/queue":
                    if fake.busy_with is not None:
                        running, pending = [fake.busy_with], fake.queued
                    else:
                        running, pending = fake.queued[:1], fake.queued[1:]
                    self._send(
                        200,
                        {
                            "queue_running": [fake._queue_entry(pid) for pid in running],
                            "queue_pending": [fake._queue_entry(pid) for pid in pending],
                        },
                    )
                elif self.path.startswith("/object_info/"):
                    cls = urllib.parse.unquote(self.path.removeprefix("/object_info/"))
                    if cls in fake.unknown_nodes:
                        self._send(200, {})
                    else:
                        entry = {"output_node": cls in fake.output_nodes}
                        if cls == "KSampler":
                            entry["input"] = {
                                "required": {
                                    "sampler_name": [["euler", "dpmpp_2m"]],
                                    "scheduler": [["normal", "karras"]],
                                }
                            }
                        self._send(200, {cls: entry})
                else:
                    self._send(404, {})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                fake.calls.append(("POST", self.path))
                if self.path == "/prompt":
                    if fake.reject_with is not None:
                        self._send(400, fake.reject_with)
                        return
                    prompt_id = str(uuid.uuid4())
                    fake.graphs.append(body["prompt"])
                    fake._entries[prompt_id] = {
                        "prompt": [1, prompt_id, body["prompt"], {"client_id": body["client_id"]}, []]
                    }
                    with fake._lock:
                        fake.queued.append(prompt_id)
                    threading.Thread(
                        target=fake._run, args=(body["client_id"], prompt_id, body["prompt"]), daemon=True
                    ).start()
                    if fake.lose_prompt_reply:
                        self.close_connection = True
                        return
                    self._send(200, {"prompt_id": prompt_id, "number": 1, "node_errors": {}})
                elif self.path == "/history":
                    for prompt_id in body.get("delete", []):
                        fake.history.pop(prompt_id, None)
                    self._send(200, {})
                elif self.path == "/queue":
                    fake.interrupted += body.get("delete", [])
                    # As in ComfyUI, a delete drops pending prompts only; the running one needs /interrupt.
                    with fake._lock:
                        running = fake.queued[:1] if fake.busy_with is None else []
                        gone = body.get("delete", []) + running
                        fake.queued = running + [pid for pid in fake.queued if pid not in gone]
                    self._send(200, {})
                elif self.path == "/interrupt":
                    fake.interrupts.append(body)
                    # As in ComfyUI, /interrupt stops only the running prompt (named or not): a pending one stays
                    # queued and runs later, so a client that only interrupts a queued prompt leaks it.
                    running = fake.queued[:1] if fake.busy_with is None else []
                    if running and body.get("prompt_id") in (None, running[0]):
                        fake._stop(running[0])
                    self._send(200, {})
                else:
                    self._send(404, {})

            def log_message(self, *args: object) -> None:
                pass

        def ws_handler(conn) -> None:
            client_id = urllib.parse.parse_qs(urllib.parse.urlsplit(conn.request.path).query)["clientId"][0]
            with fake._registered:
                fake._conns[client_id] = conn
                fake._registered.notify_all()
            try:
                for _ in conn:
                    pass
            except ConnectionClosed:
                pass

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._ws = serve(ws_handler, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self._http.server_address[1]}"
        self.ws_url = f"ws://127.0.0.1:{self._ws.socket.getsockname()[1]}/ws"
        self._threads = [
            threading.Thread(target=self._http.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True),
            threading.Thread(target=self._ws.serve_forever, daemon=True),
        ]

    def _queue_entry(self, prompt_id: str) -> list:
        entry = self._entries.get(prompt_id)
        return entry["prompt"] if entry else [0, prompt_id, {}, {}, []]

    def _finish(self, prompt_id: str) -> None:
        """Take a prompt off the queue and write its history entry, together, as ComfyUI does."""
        with self._lock:
            if prompt_id in self.queued:
                self.queued = [pid for pid in self.queued if pid != prompt_id]
                if prompt_id in self._entries:
                    self.history[prompt_id] = self._entries[prompt_id]

    def _stop(self, prompt_id: str) -> None:
        """A failed or interrupted prompt: done after ``stop_delay``."""
        if self.stop_delay:
            threading.Timer(self.stop_delay, self._finish, [prompt_id]).start()
        else:
            self._finish(prompt_id)

    def _run(self, client_id: str, prompt_id: str, graph: dict) -> None:
        with self._registered:
            self._registered.wait_for(lambda: client_id in self._conns, timeout=5)
            conn = self._conns.get(client_id)
        if conn is None:
            return
        try:
            for message in self.script(self, prompt_id, graph):
                kind, data = (message.get("type"), message.get("data")) if isinstance(message, dict) else (None, None)
                ours = isinstance(data, dict) and data.get("prompt_id") == prompt_id
                if ours and kind == "executing" and data["node"] is None:
                    self._finish(prompt_id)  # done before it says so
                conn.send(message if isinstance(message, bytes) else json.dumps(message))
                if ours and kind in ("execution_error", "execution_interrupted"):
                    self._stop(prompt_id)  # says so before it is done
        except ConnectionClosed:
            pass

    def __enter__(self) -> FakeComfyUI:
        for t in self._threads:
            t.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._http.shutdown()
        self._http.server_close()
        self._ws.shutdown()
