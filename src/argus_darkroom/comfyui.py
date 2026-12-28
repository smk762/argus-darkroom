"""A minimal ComfyUI client: render one graph and get the image back over the websocket, in memory only.

The flow, in the order ComfyUI needs it:

1. open ``/ws?clientId=...`` **first**, so no message for the run is missed;
2. ``POST /prompt`` the graph;
3. read the socket: ``progress`` text messages, ``executing`` messages (which node is running, and ``node: null``
   when the run is done), and binary frames. A frame sent while the ``SaveImageWebsocket`` node is the running
   node is the image: an 8-byte header (event type, format), then the PNG. Latent previews are binary frames too
   and are ignored;
4. ``POST /history {"delete": [prompt_id]}``, always, so the prompt text does not stay behind in ComfyUI. ComfyUI writes
   the entry when the prompt stops, so after a run that failed or was given up the delete waits for that.

HTTP is stdlib; the websocket is ``websockets``' sync client. Proxy settings in the environment are ignored: the
image and the prompt go straight to the configured server.
"""

from __future__ import annotations

import json
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from http.client import HTTPException

import structlog
from argus_cortex.net import UrlRefused, open_peer
from websockets.exceptions import WebSocketException
from websockets.sync.client import ClientConnection, connect

logger = structlog.get_logger()

HEADER_BYTES = 8
# Every run uses a client id with this prefix. ComfyUI keeps it in the history entry, which is how a purge finds
# the prompts darkroom sent (and only those) if a delete was ever missed.
CLIENT_PREFIX = "argus-darkroom-"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DEFAULT_TIMEOUT = 600.0  # one generation, from submit to image
HTTP_TIMEOUT = 30.0
RECV_POLL = 5.0  # how long one websocket read waits before the deadline is re-checked
# After a failed run: how long to look for a prompt whose id never arrived, and then to wait for it to stop.
SETTLE_TIMEOUT = 30.0
SETTLE_POLL = 0.2
# The events that move a run along or end it. Each is acted on only when it names our prompt.
_RUN_EVENTS = frozenset({"executing", "progress", "execution_error", "execution_interrupted"})


class GenerationError(RuntimeError):
    """The image could not be generated. The message is recorded as the outcome reason."""


class _Refused(GenerationError):
    """ComfyUI answered 4xx: it did not take the request."""


Progress = Callable[[int, int], None]  # (step, of)


def _client_id(entry: object) -> str:
    """The client id ComfyUI stored with a history entry (``prompt`` is ``[number, id, graph, extra_data, ...]``)."""
    prompt = entry.get("prompt") if isinstance(entry, dict) else None
    extra = prompt[3] if isinstance(prompt, list) and len(prompt) > 3 else None
    client = extra.get("client_id") if isinstance(extra, dict) else None
    return client if isinstance(client, str) else ""


@dataclass(frozen=True)
class RenderResult:
    image: bytes  # PNG, in memory only
    prompt_id: str


class ComfyUIClient:
    def __init__(
        self,
        base_url: str,
        timeout: float = DEFAULT_TIMEOUT,
        http_timeout: float = HTTP_TIMEOUT,
        ws_url: str | None = None,
    ) -> None:
        parts = urllib.parse.urlsplit(base_url.strip())
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ValueError("the ComfyUI URL must be an http(s) URL")
        self.base_url = base_url.strip().rstrip("/")
        # Normally derived from base_url. A deployment that serves the websocket elsewhere can say where.
        scheme = "wss" if parts.scheme == "https" else "ws"
        self.ws_url = (ws_url or f"{scheme}://{parts.netloc}{parts.path.rstrip('/')}/ws").rstrip("/")
        self.timeout = timeout
        self.http_timeout = http_timeout

    # -- HTTP -------------------------------------------------------------------------------------------

    def _request(self, method: str, path: str, body: object | None = None) -> object:
        data = None if body is None else json.dumps(body).encode()
        url = self.base_url + path
        # The constructor checks the base URL. This is the function that builds the request.
        if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
            raise GenerationError(f"refusing a non-http(s) URL: {url!r}")
        req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
        try:
            with open_peer(req, timeout=self.http_timeout) as resp:
                raw = resp.read()
        except UrlRefused as exc:  # its text is not repeated: the URL may hold a credential
            raise GenerationError("the ComfyUI URL is not a plain http(s) URL") from exc
        except urllib.error.HTTPError as exc:
            detail = exc.read(2000).decode("utf-8", "replace")
            exc.close()
            kind = _Refused if exc.code < 500 else GenerationError
            raise kind(f"ComfyUI returned HTTP {exc.code} for {method} {path}: {detail}".strip()) from exc
        except (urllib.error.URLError, HTTPException, TimeoutError, OSError) as exc:
            raise GenerationError(f"ComfyUI request failed: {exc}") from exc
        try:
            return json.loads(raw) if raw else None
        except ValueError as exc:
            raise GenerationError(f"ComfyUI returned a body that is not JSON for {method} {path}") from exc

    def engine_version(self) -> str:
        """The ComfyUI version from ``/system_stats``; ``unknown`` when it does not say."""
        try:
            stats = self._request("GET", "/system_stats")
        except GenerationError:
            return "unknown"
        system = stats.get("system") if isinstance(stats, dict) else None
        version = system.get("comfyui_version") if isinstance(system, dict) else None
        return version if isinstance(version, str) and version else "unknown"

    def output_classes(self, class_types: set[str]) -> dict[str, bool]:
        """For each class, whether ComfyUI says it is an output node. Raises if ComfyUI does not know a class."""
        out: dict[str, bool] = {}
        for class_type in sorted(class_types):
            info = self._request("GET", f"/object_info/{urllib.parse.quote(class_type, safe='')}")
            entry = info.get(class_type) if isinstance(info, dict) else None
            if not isinstance(entry, dict):
                raise GenerationError(f"ComfyUI does not know the node {class_type!r}")
            out[class_type] = bool(entry.get("output_node"))
        return out

    def sampling_choices(self) -> dict[str, list[str]]:
        """The samplers and schedulers ComfyUI's ``KSampler`` accepts, so a form offers only values that run.
        Empty lists when ComfyUI does not say."""
        try:
            info = self._request("GET", "/object_info/KSampler")
            required = info["KSampler"]["input"]["required"]
            return {
                "samplers": [str(name) for name in required["sampler_name"][0]],
                "schedulers": [str(name) for name in required["scheduler"][0]],
            }
        except (GenerationError, KeyError, IndexError, TypeError):
            return {"samplers": [], "schedulers": []}

    def delete_history(self, prompt_id: str) -> None:
        """Drop the prompt from ComfyUI's history. Best effort: it must not hide the run's own error."""
        try:
            self._request("POST", "/history", {"delete": [prompt_id]})
        except GenerationError as exc:
            logger.warning("comfyui.history_delete_failed", prompt_id=prompt_id, error=str(exc))

    def purge_history(self) -> int:
        """Delete every prompt in ComfyUI's history that darkroom sent, whatever run it belonged to.

        Other clients' prompts are left alone. Returns how many were deleted; raises :class:`GenerationError`
        when ComfyUI cannot be reached.
        """
        history = self._request("GET", "/history")
        ours = [
            prompt_id
            for prompt_id, entry in (history.items() if isinstance(history, dict) else [])
            if _client_id(entry).startswith(CLIENT_PREFIX)
        ]
        if ours:
            self._request("POST", "/history", {"delete": ours})
        return len(ours)

    def interrupt(self, prompt_id: str) -> None:
        """Drop *prompt_id* from the queue, and stop it only if it is the prompt running. Best effort.

        ComfyUI is shared: a bare ``/interrupt`` stops whatever is running, which may be another client's job (ours
        still queued behind it, or just finished). So it is sent only when ``/queue`` shows ours running, and names
        the prompt.

        **A race this cannot close.** A ComfyUI that reads ``prompt_id`` from the body stops that prompt or nothing.
        An older one ignores the body and stops whatever is running when the request lands: if ours finishes and
        another client's job starts between the ``/queue`` read just before and the ``/interrupt``, that job is
        stopped. ComfyUI has no way to ask which kind it is, and no atomic "stop this prompt if it is running", so
        the window is kept to those two requests and accepted. The other choice, never interrupting, leaves a
        prompt nobody will collect holding the shared GPU for its whole run.
        """
        try:
            self._request("POST", "/queue", {"delete": [prompt_id]})
        except GenerationError as exc:
            logger.warning("comfyui.interrupt_failed", prompt_id=prompt_id, error=str(exc))
        try:
            queue = self._request("GET", "/queue")
        except GenerationError as exc:
            logger.warning("comfyui.interrupt_failed", prompt_id=prompt_id, error=str(exc))
            return
        running = queue.get("queue_running") if isinstance(queue, dict) else None
        if not any(isinstance(e, list) and len(e) > 1 and e[1] == prompt_id for e in running or []):
            return
        try:
            self._request("POST", "/interrupt", {"prompt_id": prompt_id})
        except GenerationError as exc:
            logger.warning("comfyui.interrupt_failed", prompt_id=prompt_id, error=str(exc))

    def _queue(self) -> list[list]:
        """The prompts ComfyUI is running or has pending, each ``[number, id, graph, extra_data, ...]``."""
        queue = self._request("GET", "/queue")
        if not isinstance(queue, dict):
            return []
        entries = [*(queue.get("queue_running") or []), *(queue.get("queue_pending") or [])]
        return [e for e in entries if isinstance(e, list) and len(e) > 1]

    def _find_prompt(self, client_id: str) -> str | None:
        """The id of the prompt sent as *client_id* (one per run), queued, running or finished; ``None`` if ComfyUI has
        none. For a ``POST /prompt`` whose answer never came: ComfyUI may have taken it all the same.

        ComfyUI can be slow to answer for the same reason the reply was lost, so a failed look is tried again until
        :data:`SETTLE_TIMEOUT`. One clean miss is not enough: the prompt may be on its way into the queue.
        """
        deadline = time.monotonic() + SETTLE_TIMEOUT
        misses = 0
        while True:
            try:
                for entry in self._queue():
                    if _client_id({"prompt": entry}) == client_id:
                        return str(entry[1])
                # The queue first: a prompt that finishes between the two reads is then in the history.
                history = self._request("GET", "/history")
                for prompt_id, entry in history.items() if isinstance(history, dict) else []:
                    if _client_id(entry) == client_id:
                        return prompt_id
                misses += 1
            except GenerationError as exc:
                logger.warning("comfyui.find_prompt_failed", client_id=client_id, error=str(exc))
            if misses > 1 or time.monotonic() >= deadline:
                return None
            time.sleep(SETTLE_POLL)

    def _wait_until_stopped(self, prompt_id: str) -> None:
        """Wait, up to :data:`SETTLE_TIMEOUT`, until *prompt_id* is neither running nor pending.

        ``/interrupt`` only asks: the prompt stops at its next check, and an ``execution_error`` is sent before the
        prompt is done. ComfyUI writes the history entry as it takes the prompt off the queue, so a delete sent before
        that removes nothing and the entry appears after it.
        """
        deadline = time.monotonic() + SETTLE_TIMEOUT
        while True:
            try:
                if not any(entry[1] == prompt_id for entry in self._queue()):
                    return
            except GenerationError as exc:
                logger.warning("comfyui.wait_failed", prompt_id=prompt_id, error=str(exc))
                return
            if time.monotonic() >= deadline:
                logger.warning("comfyui.still_running", prompt_id=prompt_id, waited_s=SETTLE_TIMEOUT)
                return
            time.sleep(SETTLE_POLL)

    def _clean_up(self, prompt_id: str | None, client_id: str, stop: bool) -> None:
        """Leave nothing of a run that gave no image: *stop* it if it may still be going, then drop its history."""
        if prompt_id is None:
            prompt_id = self._find_prompt(client_id)
            if prompt_id is None:
                return
        if stop:
            self.interrupt(prompt_id)
        self._wait_until_stopped(prompt_id)
        self.delete_history(prompt_id)

    # -- render -----------------------------------------------------------------------------------------

    def render(self, graph: dict, save_node_id: str, on_progress: Progress | None = None) -> RenderResult:
        """Run *graph* and return the PNG sent by node *save_node_id*, held in memory only.

        The prompt is deleted from ComfyUI's history whether the run succeeds or not, and stopped if the run ends
        while it may still be queued or running. Raises :class:`GenerationError`.
        """
        client_id = CLIENT_PREFIX + secrets.token_hex(8)
        deadline = time.monotonic() + self.timeout
        prompt_id: str | None = None
        image: bytes | None = None
        sent = False  # ComfyUI may have the prompt, whether or not it told us the id
        stop = True  # and may still be running it, with nobody left to take the image
        try:
            with connect(
                f"{self.ws_url}?clientId={client_id}",
                max_size=None,  # a PNG frame is well over the 1 MiB default
                open_timeout=self.http_timeout,
                # No keepalive pings. ComfyUI answers them on its event loop, which stalls for minutes while a large
                # checkpoint loads, so a 20s ping timeout dropped healthy runs. The render deadline bounds a hang.
                ping_interval=None,
                proxy=None,
            ) as ws:
                sent = True
                resp = self._request("POST", "/prompt", {"prompt": graph, "client_id": client_id})
                prompt_id = self._prompt_id(resp)
                image = self._read(ws, prompt_id, save_node_id, deadline, on_progress)
        except _Refused:
            sent = False
            raise
        except (WebSocketException, OSError) as exc:
            raise GenerationError(f"ComfyUI websocket failed: {exc}") from exc
        except GenerationError:
            # With an id and time left, the run ended by itself (an error event, or no usable image).
            stop = prompt_id is None or time.monotonic() >= deadline
            raise
        finally:
            # Any other exception (the caller's on_progress raising, Ctrl-C) comes through here too, with stop set.
            if image is not None and prompt_id is not None:
                self.delete_history(prompt_id)  # finished: ComfyUI wrote the entry before it said so
            elif sent:
                self._clean_up(prompt_id, client_id, stop)
        return RenderResult(image=image, prompt_id=prompt_id)

    @staticmethod
    def _prompt_id(resp: object) -> str:
        if not isinstance(resp, dict):
            raise GenerationError("ComfyUI answered /prompt with something unexpected")
        if resp.get("node_errors"):
            raise GenerationError(f"ComfyUI rejected the workflow: {json.dumps(resp['node_errors'])[:1000]}")
        prompt_id = resp.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            raise GenerationError("ComfyUI returned no prompt_id")
        return prompt_id

    def _read(
        self, ws: ClientConnection, prompt_id: str, save_node_id: str, deadline: float, on_progress: Progress | None
    ) -> bytes:
        current: str | None = None
        images: list[bytes] = []
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise GenerationError(f"ComfyUI did not finish within {self.timeout:g}s")
            try:
                message = ws.recv(timeout=min(RECV_POLL, remaining))
            except TimeoutError:
                continue
            if isinstance(message, bytes):
                if current == save_node_id and len(message) > HEADER_BYTES:
                    images.append(message[HEADER_BYTES:])
                continue  # a latent preview, or something not from the save node
            try:
                event = json.loads(message)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue  # JSON, but not an event
            kind, data = event.get("type"), event.get("data") or {}
            if not isinstance(data, dict):
                continue
            if kind in _RUN_EVENTS and data.get("prompt_id") != prompt_id:
                # Another client's run, or an event that does not say whose it is. ComfyUI broadcasts a run's
                # events to every client when that prompt was queued without a client id, and every ComfyUI this
                # client supports names the prompt on these four, so one without a prompt_id is never ours.
                continue
            if kind == "executing":
                current = data.get("node")
                if current is None:
                    return self._the_image(images)
            elif kind == "progress" and on_progress is not None:
                if isinstance(data.get("value"), int) and isinstance(data.get("max"), int):
                    on_progress(data["value"], data["max"])
            elif kind == "execution_error":
                detail = data.get("exception_message") or data.get("exception_type") or "unknown error"
                raise GenerationError(f"ComfyUI failed in node {data.get('node_type', '?')}: {str(detail).strip()}")
            elif kind == "execution_interrupted":
                raise GenerationError("ComfyUI run was interrupted")

    @staticmethod
    def _the_image(images: list[bytes]) -> bytes:
        if not images:
            raise GenerationError("ComfyUI finished without sending an image")
        if len(images) > 1:
            raise GenerationError(f"ComfyUI sent {len(images)} images; one image per run is expected")
        if not images[0].startswith(PNG_SIGNATURE):
            raise GenerationError("ComfyUI sent an image that is not a PNG")
        return images[0]
