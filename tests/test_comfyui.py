"""The ComfyUI client against a fake: image over the websocket, history cleared, failures reported."""

from __future__ import annotations

import time

import pytest
from fake_comfyui import IMAGE_HEADER, PREVIEW_HEADER, FakeComfyUI, event, grey_png

from argus_darkroom import comfyui as comfyui_module
from argus_darkroom.comfyui import ComfyUIClient, GenerationError

GRAPH = {
    "3": {"class_type": "KSampler", "inputs": {}},
    "9": {"class_type": "SaveImageWebsocket", "inputs": {"images": ["3", 0]}},
}


def client(fake: FakeComfyUI, **kw) -> ComfyUIClient:
    return ComfyUIClient(fake.url, ws_url=fake.ws_url, **kw)


def scripted(*messages):
    return lambda fake, pid, graph: [m(pid) if callable(m) else m for m in messages]


def test_the_image_comes_back_over_the_websocket_and_history_is_cleared(comfyui) -> None:
    result = client(comfyui).render(GRAPH, "9")
    assert result.image == comfyui.png
    assert comfyui.graphs == [GRAPH]
    assert comfyui.history == {}


def test_latent_previews_are_not_the_image(comfyui) -> None:
    assert client(comfyui).render(GRAPH, "9").image == comfyui.png != PREVIEW_HEADER + b"latent preview"


def test_progress_is_reported(comfyui) -> None:
    steps: list[tuple[int, int]] = []
    client(comfyui).render(GRAPH, "9", lambda step, of: steps.append((step, of)))
    assert steps == [(1, 2), (2, 2)]


def test_history_is_cleared_when_the_run_fails() -> None:
    script = scripted(
        lambda pid: event("execution_error", prompt_id=pid, node_type="KSampler", exception_message="out of memory\n")
    )
    with FakeComfyUI(script) as fake, pytest.raises(GenerationError, match="KSampler: out of memory"):
        client(fake).render(GRAPH, "9")
    assert fake.history == {}


def test_the_websocket_sends_no_keepalive_pings(comfyui, monkeypatch) -> None:
    # A stalled ComfyUI event loop (a large checkpoint loading) leaves pings unanswered; a ping timeout then failed a
    # run that ComfyUI went on to finish. The render deadline is what bounds a hang.
    seen: list[dict] = []

    def spy(*args, **kwargs):
        seen.append(kwargs)
        return real_connect(*args, **kwargs)

    real_connect = comfyui_module.connect
    monkeypatch.setattr(comfyui_module, "connect", spy)
    assert client(comfyui).render(GRAPH, "9").image == comfyui.png
    assert seen and seen[0]["ping_interval"] is None


def test_a_rejected_workflow_is_a_generation_error(comfyui) -> None:
    comfyui.reject_with = {
        "error": {"type": "prompt_outputs_failed_validation"},
        "node_errors": {"3": {"errors": ["bad"]}},
    }
    with pytest.raises(GenerationError, match="HTTP 400.*node_errors"):
        client(comfyui).render(GRAPH, "9")
    assert comfyui.history == {}


def test_a_run_that_never_finishes_times_out_interrupts_and_clears_history() -> None:
    with FakeComfyUI(scripted(lambda pid: event("executing", node="3", prompt_id=pid))) as fake:
        with pytest.raises(GenerationError, match="did not finish"):
            client(fake, timeout=0.5).render(GRAPH, "9")
        assert len(fake.interrupted) == 1
        assert fake.interrupts == [{"prompt_id": fake.interrupted[0]}]  # ours was running: stop it, by name
        assert fake.history == {}


def test_a_timeout_while_another_clients_job_runs_does_not_interrupt_it() -> None:
    # Ours is still queued behind someone else's prompt: a bare /interrupt would kill their run, not ours.
    with FakeComfyUI(scripted(lambda pid: event("executing", node="3", prompt_id=pid))) as fake:
        fake.busy_with = "someone-else"
        with pytest.raises(GenerationError, match="did not finish"):
            client(fake, timeout=0.5).render(GRAPH, "9")
        assert len(fake.interrupted) == 1  # ours dropped from the queue
        assert fake.interrupts == []
        assert fake.history == {}


def test_the_fake_interrupts_only_the_running_prompt_as_comfyui_does() -> None:
    # A pending prompt survives /interrupt in ComfyUI: only /queue {delete} drops it. A client that only
    # interrupted a queued prompt would leak a generation, and the fake must let a test see that.
    def interrupt(fake: FakeComfyUI, body: dict) -> None:
        client(fake)._request("POST", "/interrupt", body)

    with FakeComfyUI() as fake:
        fake.busy_with, fake.queued = "someone-else", ["ours"]
        interrupt(fake, {"prompt_id": "ours"})
        assert fake.queued == ["ours"]  # pending behind another client's run: still queued
        fake.busy_with, fake.queued = None, ["ours", "next"]
        interrupt(fake, {"prompt_id": "next"})
        assert fake.queued == ["ours", "next"]  # pending behind our running one: still queued
        interrupt(fake, {"prompt_id": "ours"})
        assert fake.queued == ["next"]
        interrupt(fake, {})
        assert fake.queued == []  # a bare /interrupt stops whatever runs


def test_a_dropped_websocket_stops_the_prompt_it_can_no_longer_hear() -> None:
    def drop(fake, pid, graph):
        for conn in list(fake._conns.values()):
            conn.close()
        return []

    with FakeComfyUI(drop) as fake:
        with pytest.raises(GenerationError, match="websocket failed"):
            client(fake).render(GRAPH, "9")
        assert len(fake.interrupted) == 1
        assert fake.interrupts == [{"prompt_id": fake.interrupted[0]}]
        assert fake.history == {}


def test_a_progress_callback_that_raises_stops_the_prompt() -> None:
    # The caller gave up mid-run (a cancel, a client that went away). The prompt must not keep the shared GPU.
    class Cancelled(Exception):
        pass

    def cancel(value: int, total: int) -> None:
        raise Cancelled

    script = scripted(
        lambda pid: event("executing", node="3", prompt_id=pid),
        lambda pid: event("progress", value=1, max=2, node="3", prompt_id=pid),
    )
    with FakeComfyUI(script) as fake:
        with pytest.raises(Cancelled):
            client(fake).render(GRAPH, "9", on_progress=cancel)
        assert len(fake.interrupted) == 1
        assert fake.interrupts == [{"prompt_id": fake.interrupted[0]}]
        assert fake.history == {}


NEVER_ENDS = scripted(lambda pid: event("executing", node="3", prompt_id=pid))


def test_history_is_deleted_only_once_an_interrupted_prompt_has_stopped() -> None:
    # /interrupt returns at once; the prompt stops later, and ComfyUI writes its history entry then.
    with FakeComfyUI(NEVER_ENDS) as fake:
        fake.stop_delay = 0.5
        with pytest.raises(GenerationError, match="did not finish"):
            client(fake, timeout=0.3).render(GRAPH, "9")
        time.sleep(0.7)  # past the stop, whether or not render waited for it
        assert fake.queued == [] and fake.history == {}


def test_history_is_deleted_only_once_a_failed_prompt_has_stopped() -> None:
    # execution_error is sent before the prompt is done, so its entry too is written after the event.
    script = scripted(
        lambda pid: event("execution_error", prompt_id=pid, node_type="KSampler", exception_message="OOM")
    )
    with FakeComfyUI(script) as fake:
        fake.stop_delay = 0.5
        with pytest.raises(GenerationError, match="OOM"):
            client(fake).render(GRAPH, "9")
        time.sleep(0.7)
        assert fake.queued == [] and fake.history == {}
        assert fake.interrupts == []  # it had ended by itself


def test_a_prompt_that_will_not_stop_is_waited_for_only_so_long(monkeypatch) -> None:
    monkeypatch.setattr(comfyui_module, "SETTLE_TIMEOUT", 0.3)
    with FakeComfyUI(NEVER_ENDS) as fake:
        fake.stop_delay = 60
        started = time.monotonic()
        with pytest.raises(GenerationError, match="did not finish"):
            client(fake, timeout=0.2).render(GRAPH, "9")
        assert time.monotonic() - started < 5
        assert ("POST", "/history") in fake.calls  # still tried


def test_a_prompt_whose_reply_was_lost_is_stopped_and_cleared() -> None:
    # ComfyUI queued it, but the answer with its id never came.
    with FakeComfyUI(NEVER_ENDS) as fake:
        fake.lose_prompt_reply = True
        with pytest.raises(GenerationError, match="request failed"):
            client(fake).render(GRAPH, "9")
        assert len(fake.graphs) == 1
        assert len(fake.interrupts) == 1
        assert fake.queued == [] and fake.history == {}


def test_a_prompt_whose_reply_was_lost_and_then_finished_is_cleared() -> None:
    # The /prompt answer never came, but the prompt had already finished into history. Cleanup must drop that
    # entry (it is the only way to find a lost id) and must leave another client's entry alone.
    left = {"prompt": [1, "left", {}, {"client_id": "someone-else"}, []]}
    with FakeComfyUI(scripted()) as fake:
        fake.lose_prompt_reply = True
        fake.history["left"] = left
        lost: list[str] = []

        class _FinishedNotQueued(list):
            def append(self, prompt_id: str) -> None:
                # client(fake) just sent this client_id. Finished: in history, not still queued, or the queue
                # path would hide whether the history entry itself is cleared.
                client_id = fake._entries[prompt_id]["prompt"][3]["client_id"]
                fake.history[prompt_id] = {"prompt": [1, prompt_id, {}, {"client_id": client_id}, []]}
                lost.append(prompt_id)

        fake.queued = _FinishedNotQueued()
        with pytest.raises(GenerationError, match="request failed"):
            client(fake).render(GRAPH, "9")
        assert lost and lost[0] not in fake.history
        assert fake.history == {"left": left}
        assert fake.queued == []


def test_a_refused_prompt_is_not_looked_for(comfyui) -> None:
    comfyui.reject_with = {"error": "invalid prompt"}
    with pytest.raises(GenerationError, match="HTTP 400"):
        client(comfyui).render(GRAPH, "9")
    assert comfyui.calls == [("POST", "/prompt")]


def test_json_frames_that_are_not_events_are_skipped() -> None:
    script = scripted(
        [1, 2],
        "text",
        None,
        {"type": "executing", "data": "9"},
        {"type": "progress", "data": [1, 2]},
        lambda pid: event("executing", node="9", prompt_id=pid),
        IMAGE_HEADER + grey_png(),
        lambda pid: event("executing", node=None, prompt_id=pid),
    )
    with FakeComfyUI(script) as fake:
        assert client(fake).render(GRAPH, "9").image == fake.png
        assert fake.interrupted == []


@pytest.mark.parametrize(
    ("messages", "match"),
    [
        ([lambda pid: event("executing", node=None, prompt_id=pid)], "without sending an image"),
        (
            [lambda pid: event("executing", node="9", prompt_id=pid), IMAGE_HEADER + grey_png(), IMAGE_HEADER + grey_png(),
             lambda pid: event("executing", node=None, prompt_id=pid)],
            "2 images",
        ),
        (
            [lambda pid: event("executing", node="9", prompt_id=pid), IMAGE_HEADER + b"JFIF not a png",
             lambda pid: event("executing", node=None, prompt_id=pid)],
            "not a PNG",
        ),
        (
            # a frame while some other node runs is not the save node's image
            [lambda pid: event("executing", node="3", prompt_id=pid), IMAGE_HEADER + grey_png(),
             lambda pid: event("executing", node=None, prompt_id=pid)],
            "without sending an image",
        ),
        ([lambda pid: event("execution_interrupted", prompt_id=pid)], "interrupted"),
    ],
)  # fmt: skip
def test_bad_runs_are_errors_and_still_clear_history(messages, match) -> None:
    with FakeComfyUI(scripted(*messages)) as fake:
        with pytest.raises(GenerationError, match=match):
            client(fake).render(GRAPH, "9")
        assert fake.history == {}


def test_another_clients_messages_are_ignored() -> None:
    script = scripted(
        event("executing", node=None, prompt_id="someone-else"),
        lambda pid: event("executing", node="9", prompt_id=pid),
        IMAGE_HEADER + grey_png(),
        lambda pid: event("executing", node=None, prompt_id=pid),
    )
    with FakeComfyUI(script) as fake:
        assert client(fake).render(GRAPH, "9").image == fake.png


@pytest.mark.parametrize(
    "stray",
    [
        event("executing", node=None),  # would end our run early, before its image
        event("execution_error", node_type="KSampler", exception_message="someone else's OOM"),
        event("execution_interrupted"),
    ],
)
def test_run_events_that_name_no_prompt_are_not_ours(stray) -> None:
    # ComfyUI broadcasts a run's events to every client when that prompt was queued without a client id.
    seen: list[tuple[int, int]] = []
    script = scripted(
        stray,
        event("progress", value=7, max=9),
        lambda pid: event("executing", node="9", prompt_id=pid),
        IMAGE_HEADER + grey_png(),
        lambda pid: event("progress", value=1, max=1, prompt_id=pid),
        lambda pid: event("executing", node=None, prompt_id=pid),
    )
    with FakeComfyUI(script) as fake:
        assert client(fake).render(GRAPH, "9", on_progress=lambda s, n: seen.append((s, n))).image == fake.png
    assert seen == [(1, 1)]


def test_unreachable_comfyui_is_a_generation_error() -> None:
    with pytest.raises(GenerationError):
        ComfyUIClient("http://127.0.0.1:1", http_timeout=1).render(GRAPH, "9")


def test_engine_version(comfyui) -> None:
    assert client(comfyui).engine_version() == "0.3.test"
    assert ComfyUIClient("http://127.0.0.1:1", http_timeout=1).engine_version() == "unknown"


def test_output_classes(comfyui) -> None:
    assert client(comfyui).output_classes({"KSampler", "SaveImageWebsocket"}) == {
        "KSampler": False,
        "SaveImageWebsocket": True,
    }


def test_the_websocket_url_is_derived_from_the_base_url() -> None:
    assert ComfyUIClient("http://host:8188").ws_url == "ws://host:8188/ws"
    assert ComfyUIClient("https://host/comfy/").ws_url == "wss://host/comfy/ws"
    with pytest.raises(ValueError):
        ComfyUIClient("host:8188")


def test_request_refuses_a_non_http_scheme() -> None:
    client = ComfyUIClient("http://host:8188")
    client.base_url = "file:///tmp"
    with pytest.raises(GenerationError, match="non-http"):
        client._request("GET", "/system_stats")
