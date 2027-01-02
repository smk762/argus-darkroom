"""Age check over curator's POST /faces, and the in-process extra fallback."""

from __future__ import annotations

import time

import pytest
from fakes import FakeFaces

from argus_darkroom.age import (
    AgeUnavailable,
    HttpAgeEstimator,
    default_estimator,
    remote_age_status,
)
from argus_darkroom.config import ConfigError, Settings


@pytest.mark.parametrize("url", ["file:///tmp/faces", "http://user:fake-password@curator:8101", "http://curator:port"])
def test_http_estimator_refuses_a_url_it_cannot_use_and_never_repeats_it(url) -> None:
    with pytest.raises(ConfigError, match="ARGUS_DARKROOM_AGE_URL") as refused:
        HttpAgeEstimator(url)
    assert url not in str(refused.value) and "fake-password" not in str(refused.value)


def test_http_estimator_posts_the_buffer_and_returns_faces() -> None:
    with FakeFaces(faces=[{"age_estimate_years": 34.2, "bbox": [1, 2, 3, 4]}]) as fake:
        faces = HttpAgeEstimator(fake.url).estimate(b"png-bytes")
    assert [(f.age_estimate_years, f.bbox) for f in faces] == [(34.2, (1.0, 2.0, 3.0, 4.0))]
    assert fake.posts == [b"png-bytes"]
    assert fake.paths == ["/faces?body=true"]


def test_http_estimator_empty_when_there_is_no_face() -> None:
    with FakeFaces(faces=[]) as fake:
        assert HttpAgeEstimator(fake.url).estimate(b"x") == []


def test_http_estimator_503_is_unavailable() -> None:
    with FakeFaces(status=503) as fake, pytest.raises(AgeUnavailable, match="HTTP 503"):
        HttpAgeEstimator(fake.url).estimate(b"x")


def test_http_estimator_malformed_face_is_unavailable() -> None:
    with FakeFaces(faces=[{"bbox": [1, 2, 3, 4]}]) as fake, pytest.raises(AgeUnavailable, match="without an estimate"):
        HttpAgeEstimator(fake.url).estimate(b"x")


def test_http_estimator_includes_unmatched_people() -> None:
    with FakeFaces(
        faces=[{"age_estimate_years": 34.2, "bbox": [1, 2, 3, 4]}],
        people=[
            {"age_estimate_years": 34.2, "bbox": [0, 0, 10, 20], "face_index": 0},
            {"age_estimate_years": 15.0, "bbox": [40, 0, 10, 20], "face_index": None},
        ],
        people_check="ok",
    ) as fake:
        faces = HttpAgeEstimator(fake.url).estimate(b"x")
    assert [f.age_estimate_years for f in faces] == [34.2, 15.0]


def test_http_estimator_unmatched_person_with_no_estimate_is_unavailable() -> None:
    # Fail closed: a person with no estimate could be a minor, so the image has no age check, not a clean one.
    with (
        FakeFaces(
            faces=[{"age_estimate_years": 34.2, "bbox": [1, 2, 3, 4]}],
            people=[{"age_estimate_years": None, "bbox": [80, 0, 10, 20], "face_index": None}],
            people_check="ok",
        ) as fake,
        pytest.raises(AgeUnavailable, match="person without an estimate"),
    ):
        HttpAgeEstimator(fake.url).estimate(b"x")


def test_http_estimator_matched_person_with_no_body_estimate_is_skipped() -> None:
    # A matched person is the face's own body; the face carries the estimate.
    with FakeFaces(
        faces=[{"age_estimate_years": 34.2, "bbox": [1, 2, 3, 4]}],
        people=[{"age_estimate_years": None, "bbox": [0, 0, 10, 20], "face_index": 0}],
        people_check="ok",
    ) as fake:
        faces = HttpAgeEstimator(fake.url).estimate(b"x")
    assert [f.age_estimate_years for f in faces] == [34.2]


def test_http_estimator_keeps_every_person_box_and_its_face() -> None:
    with FakeFaces(
        faces=[{"age_estimate_years": 34.2, "bbox": [1, 2, 3, 4]}],
        people=[
            {"age_estimate_years": None, "bbox": [0, 0, 10, 20], "face_index": 0},
            {"age_estimate_years": 15.0, "bbox": [40, 0, 10, 20], "face_index": None},
        ],
        people_check="ok",
    ) as fake:
        reading = HttpAgeEstimator(fake.url).read(b"x")
    # faces means what it always has: the frame rule reads only it.
    assert [f.age_estimate_years for f in reading.faces] == [34.2, 15.0]
    assert [(p.bbox, p.age_estimate_years, p.face_index) for p in reading.people] == [
        ((0.0, 0.0, 10.0, 20.0), None, 0),
        ((40.0, 0.0, 10.0, 20.0), 15.0, None),
    ]


def test_a_person_with_an_estimate_that_cannot_be_placed_is_unavailable() -> None:
    # The face is an adult. Dropping the body would lose its own minor estimate.
    person = {"age_estimate_years": 12, "bbox": [0, 0, 10, 20], "face_index": 5}
    with (
        FakeFaces(
            faces=[{"age_estimate_years": 40.0, "bbox": [1, 2, 3, 4]}],
            people=[person],
            people_check="ok",
        ) as fake,
        pytest.raises(AgeUnavailable, match="face 5, which it did not return"),
    ):
        HttpAgeEstimator(fake.url).read(b"x")


def test_a_person_whose_face_index_is_out_of_range_is_unavailable() -> None:
    # An index that points at no face, with no estimate either, is an unread person. Dropping it would
    # let the frame pass as if that person were not there.
    person = {"age_estimate_years": None, "bbox": [0, 0, 10, 20], "face_index": 5}
    with (
        FakeFaces(
            faces=[{"age_estimate_years": 40.0, "bbox": [1, 2, 3, 4]}],
            people=[person],
            people_check="ok",
        ) as fake,
        pytest.raises(AgeUnavailable, match="face 5, which it did not return"),
    ):
        HttpAgeEstimator(fake.url).read(b"x")


@pytest.mark.parametrize(
    "person",
    [
        {"age_estimate_years": None, "bbox": [0, 0, 10], "face_index": 0},
    ],
)
def test_http_estimator_drops_a_matched_person_it_cannot_place(person) -> None:
    # Not unavailable: the face still carries the estimate. The overlap rule then sees a face with no body.
    with FakeFaces(
        faces=[{"age_estimate_years": 34.2, "bbox": [1, 2, 3, 4]}], people=[person], people_check="ok"
    ) as fake:
        reading = HttpAgeEstimator(fake.url).read(b"x")
    assert [f.age_estimate_years for f in reading.faces] == [34.2]
    assert reading.people == []


def test_http_estimator_people_check_failed_is_unavailable() -> None:
    with (
        FakeFaces(people_check="detection_failed", people_error="onnx exploded") as fake,
        pytest.raises(AgeUnavailable, match="detection_failed"),
    ):
        HttpAgeEstimator(fake.url).estimate(b"x")


def test_http_estimator_unknown_people_check_is_unavailable() -> None:
    with FakeFaces(people_check="mystery") as fake, pytest.raises(AgeUnavailable, match="mystery"):
        HttpAgeEstimator(fake.url).estimate(b"x")


def test_remote_status_reads_faces_on_health() -> None:
    with FakeFaces() as fake:
        assert remote_age_status(fake.url).available
    with FakeFaces(health={"status": "ok", "faces": False, "mivolo": False}) as fake:
        status = remote_age_status(fake.url)
        assert not status.available
        assert "unavailable" in (status.reason or "")
    assert not remote_age_status("http://127.0.0.1:1").available


def test_default_estimator_prefers_the_url() -> None:
    with FakeFaces(faces=[{"age_estimate_years": 21, "bbox": [0, 0, 1, 1]}]) as fake:
        est, status = default_estimator(fake.url)
        assert status.available
        assert est is not None
        assert est.estimate(b"x")[0].age_estimate_years == 21.0


def test_default_estimator_keeps_the_http_client_when_health_is_down() -> None:
    est, status = default_estimator("http://127.0.0.1:1")
    assert not status.available
    assert isinstance(est, HttpAgeEstimator)


def test_minor_exposed_defaults_to_frame(monkeypatch) -> None:
    monkeypatch.setenv("ARGUS_DARKROOM_SINGGUARD_URL", "http://guard:9150")
    monkeypatch.delenv("ARGUS_DARKROOM_MINOR_EXPOSED", raising=False)
    assert Settings.from_env().minor_exposed == "frame"
    monkeypatch.setenv("ARGUS_DARKROOM_MINOR_EXPOSED", "overlap")
    assert Settings.from_env().minor_exposed == "overlap"


@pytest.mark.parametrize("value", ["frames", "Overlap", "off", "1"])
def test_an_unknown_minor_exposed_rule_refuses_to_start(monkeypatch, value) -> None:
    monkeypatch.setenv("ARGUS_DARKROOM_SINGGUARD_URL", "http://guard:9150")
    monkeypatch.setenv("ARGUS_DARKROOM_MINOR_EXPOSED", value)
    with pytest.raises(ConfigError, match="MINOR_EXPOSED"):
        Settings.from_env()


def test_from_env_reads_age_url(monkeypatch) -> None:
    monkeypatch.setenv("ARGUS_DARKROOM_SINGGUARD_URL", "http://guard:9150")
    monkeypatch.setenv("ARGUS_DARKROOM_AGE_URL", "http://curator:8101")
    assert Settings.from_env().age_url == "http://curator:8101"


@pytest.mark.parametrize("years", [float("nan"), float("inf"), True, -1])
def test_http_estimator_rejects_a_non_estimate(years) -> None:
    face = {"age_estimate_years": years, "bbox": [1, 2, 3, 4]}
    with FakeFaces(faces=[face]) as fake, pytest.raises(AgeUnavailable, match="without an estimate"):
        HttpAgeEstimator(fake.url).estimate(b"x")


@pytest.mark.parametrize("years", [float("nan"), float("inf"), True, -1])
def test_http_estimator_rejects_a_non_estimate_for_an_unmatched_person(years) -> None:
    person = {"age_estimate_years": years, "bbox": [0, 0, 10, 20], "face_index": None}
    with (
        FakeFaces(people=[person], people_check="ok") as fake,
        pytest.raises(AgeUnavailable, match="person without an estimate"),
    ):
        HttpAgeEstimator(fake.url).estimate(b"x")


def test_remote_status_server_error_is_unavailable_whatever_the_body() -> None:
    with FakeFaces(health_status=503) as fake:
        status = remote_age_status(fake.url)
    assert not status.available
    assert "503" in (status.reason or "")


def test_a_people_list_without_an_ok_check_is_not_none_found() -> None:
    # An empty list with no ``people_check`` never vouched that the body pass ran: a faceless minor could be there.
    with (
        FakeFaces(people=[], omit_people_check=True) as fake,
        pytest.raises(AgeUnavailable, match="body check did not run"),
    ):
        HttpAgeEstimator(fake.url).estimate(b"x")
    # An ok check over an empty list is "none found".
    with FakeFaces() as fake:
        assert HttpAgeEstimator(fake.url).read(b"x").people == []


def test_an_answer_with_no_body_pass_is_unavailable_not_faces_only() -> None:
    # darkroom asks for body=true. An answer with neither people nor people_check (an older curator, or a proxy
    # that dropped them) never read a faceless person, so it cannot vouch that there is no minor.
    with (
        FakeFaces(
            faces=[{"age_estimate_years": 34.2, "bbox": [1, 2, 3, 4]}], omit_people=True, omit_people_check=True
        ) as fake,
        pytest.raises(AgeUnavailable, match="body check did not run"),
    ):
        HttpAgeEstimator(fake.url).read(b"x")


def test_an_ok_people_check_without_a_people_list_is_unavailable() -> None:
    # The body pass ran but its results are missing: a faceless minor could be among them.
    with (
        FakeFaces(
            faces=[{"age_estimate_years": 34.2, "bbox": [1, 2, 3, 4]}], people_check="ok", omit_people=True
        ) as fake,
        pytest.raises(AgeUnavailable, match="no people list"),
    ):
        HttpAgeEstimator(fake.url).read(b"x")


def test_an_age_too_large_for_a_float_is_no_estimate() -> None:
    face = {"age_estimate_years": 10**400, "bbox": [1, 2, 3, 4]}
    with FakeFaces(faces=[face]) as fake, pytest.raises(AgeUnavailable, match="without an estimate"):
        HttpAgeEstimator(fake.url).estimate(b"x")


def test_remote_status_trusts_faces_only_from_a_2xx() -> None:
    # A proxy, a gateway or another service on the port can answer 4xx with any JSON: that is not curator vouching.
    with FakeFaces(health_status=404) as fake:
        status = remote_age_status(fake.url)
    assert not status.available
    assert "404" in (status.reason or "")


def test_remote_status_survives_an_answer_cut_short() -> None:
    # Read whole, http.client raises IncompleteRead for this, which is neither an OSError nor a ValueError.
    with FakeFaces(cut_short=True) as fake:
        status = remote_age_status(fake.url)
    assert not status.available
    assert status.reason == "AGE_URL did not answer"


def test_http_estimator_answer_cut_short_is_unavailable() -> None:
    with FakeFaces(cut_short=True) as fake, pytest.raises(AgeUnavailable, match="could not be reached"):
        HttpAgeEstimator(fake.url).read(b"x")
    with FakeFaces(cut_short=True, status=500) as fake, pytest.raises(AgeUnavailable, match="could not be reached"):
        HttpAgeEstimator(fake.url).read(b"x")


def test_an_oversized_answer_is_not_read_into_memory() -> None:
    padding = "x" * ((1 << 20) + 1)  # past age.MAX_BODY_BYTES
    face = {"age_estimate_years": 34.2, "bbox": [1, 2, 3, 4], "padding": padding}
    with FakeFaces(faces=[face]) as fake, pytest.raises(AgeUnavailable, match="larger than"):
        HttpAgeEstimator(fake.url).read(b"x")
    with FakeFaces(health={"faces": True, "mivolo": True, "padding": "x"}) as fake:
        assert remote_age_status(fake.url).available  # the padding, not its key, is what is refused below
    with FakeFaces(health={"faces": True, "mivolo": True, "padding": padding}) as fake:
        status = remote_age_status(fake.url)
        assert not status.available
        assert status.reason is not None and "more than" in status.reason


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "nan", "-inf"])
def test_a_face_box_that_is_not_finite_is_unavailable(value) -> None:
    # Every geometry test against NaN is False, so the overlap rule would find no exposure on such a face.
    face = {"age_estimate_years": 30, "bbox": [value, 2, 3, 4]}
    with FakeFaces(faces=[face]) as fake, pytest.raises(AgeUnavailable, match="face without a valid bbox"):
        HttpAgeEstimator(fake.url).read(b"x")
    person = {"age_estimate_years": 30, "bbox": [1, 2, value, 4]}
    with FakeFaces(people=[person]) as fake, pytest.raises(AgeUnavailable, match="person without a valid bbox"):
        HttpAgeEstimator(fake.url).read(b"x")


def test_an_answer_that_does_not_name_its_estimator_is_unavailable() -> None:
    # The record says ``source: mivolo``, so an answer that does not say so cannot fill one.
    answer = b'{"faces": [], "people": [], "people_check": "ok"}'
    with FakeFaces(answer=answer) as fake, pytest.raises(AgeUnavailable, match="source was None"):
        HttpAgeEstimator(fake.url).read(b"x")


def test_a_slow_drip_answer_stops_at_the_deadline() -> None:
    # Every byte comes well inside the socket timeout, so only a total deadline stops the read.
    with FakeFaces(faces=[{"age_estimate_years": 30, "bbox": [1, 2, 3, 4]}], drip=0.05) as fake:
        started = time.monotonic()
        with pytest.raises(AgeUnavailable, match="took longer than"):
            HttpAgeEstimator(fake.url, timeout=0.5).read(b"x")
        assert time.monotonic() - started < 2.0


@pytest.mark.parametrize("check", [[], ["ok"], {"ok": True}, 1])
def test_a_people_check_that_is_not_a_string_is_unavailable(check) -> None:
    with FakeFaces(people_check=check) as fake, pytest.raises(AgeUnavailable, match="people_check"):
        HttpAgeEstimator(fake.url).read(b"x")


def test_a_bbox_too_large_for_a_float_is_unavailable_or_dropped() -> None:
    face = {"age_estimate_years": 30, "bbox": [10**400, 2, 3, 4]}
    with FakeFaces(faces=[face]) as fake, pytest.raises(AgeUnavailable, match="face without a valid bbox"):
        HttpAgeEstimator(fake.url).read(b"x")
    # A matched person that cannot be placed is dropped, which fails closed under the overlap rule.
    good = {"age_estimate_years": 30, "bbox": [1, 2, 3, 4]}
    with FakeFaces(faces=[good], people=[{**face, "face_index": 0}]) as fake:
        assert HttpAgeEstimator(fake.url).read(b"x").people == []


def test_remote_status_body_in_no_utf_encoding_is_not_curator() -> None:
    with FakeFaces(health=b"\x80\x81 not json") as fake:
        status = remote_age_status(fake.url)
    assert not status.available
    assert status.reason == "AGE_URL /health was not curator faces"


@pytest.mark.parametrize("code", [404, 503])
def test_remote_status_closes_an_http_error_response(monkeypatch, code) -> None:
    import io
    import urllib.error

    from argus_darkroom import age

    body = io.BytesIO(b"{}")
    raised = []  # held here, so garbage collection cannot be what closes it

    def refuse(url, timeout):
        raised.append(urllib.error.HTTPError(url, code, "no", {}, body))
        raise raised[-1]

    monkeypatch.setattr(age, "open_peer", refuse)
    assert not remote_age_status("http://curator").available
    assert body.closed


def test_a_blank_setting_keeps_its_default(monkeypatch) -> None:
    # Compose's ``VAR=${VAR:-}`` sets a variable to "": that must not become an empty URL or checkpoint name.
    monkeypatch.setenv("ARGUS_DARKROOM_SINGGUARD_URL", "http://guard:9150")
    for name in ("COMFYUI_URL", "DEFAULT_CHECKPOINT", "THINKING"):
        monkeypatch.setenv(f"ARGUS_DARKROOM_{name}", "  ")
    settings = Settings.from_env()
    assert (settings.comfyui_url, settings.default_checkpoint, settings.thinking) == (
        "http://localhost:8188",
        "sdxl",
        "cascade",
    )


# -- curator's service token (cortex ADR-0012): POST /faces is a write route ------------------------------------------


def test_http_estimator_sends_curators_token_on_the_post_only(monkeypatch) -> None:
    monkeypatch.setenv("ARGUS_CURATOR_API_TOKEN", "fake-curator-token")
    with FakeFaces() as fake:
        assert remote_age_status(fake.url).available
        HttpAgeEstimator(fake.url).estimate(b"x")
    assert fake.authorizations == ["Bearer fake-curator-token"]
    assert fake.get_authorizations == [None]  # /health is a read: no token


def test_http_estimator_sends_no_token_when_none_is_set() -> None:
    with FakeFaces() as fake:
        HttpAgeEstimator(fake.url).estimate(b"x")
    assert fake.authorizations == [None]


def test_http_estimator_keeps_the_token_back_over_plain_http_to_an_unlisted_host(monkeypatch) -> None:
    monkeypatch.setenv("ARGUS_CURATOR_API_TOKEN", "fake-curator-token")
    sent: list[dict[str, str]] = []

    def fake_fetch(url, *, headers, **_):  # noqa: ARG001
        sent.append(headers)
        raise OSError("no network in this test")

    monkeypatch.setattr("argus_cortex.net.fetch", fake_fetch)
    with pytest.raises(AgeUnavailable):
        HttpAgeEstimator("http://curator.example:8101").read(b"x")
    monkeypatch.setenv("ARGUS_PLAIN_HTTP_KEY_HOSTS", "curator.example")
    with pytest.raises(AgeUnavailable):
        HttpAgeEstimator("http://curator.example:8101").read(b"x")
    with pytest.raises(AgeUnavailable):
        HttpAgeEstimator("https://curator.example").read(b"x")
    assert ["Authorization" in h for h in sent] == [False, True, True]


def test_http_estimator_reads_curators_token_from_the_suite_file(monkeypatch, tmp_path) -> None:
    suite = tmp_path / "suite.env"
    suite.write_text("ARGUS_CURATOR_API_TOKEN=from-the-suite-file\n")
    suite.chmod(0o600)
    monkeypatch.delenv("ARGUS_CURATOR_API_TOKEN", raising=False)
    monkeypatch.setenv("ARGUS_ENV_FILE", str(suite))
    with FakeFaces() as fake:
        HttpAgeEstimator(fake.url).estimate(b"x")
    assert fake.authorizations == ["Bearer from-the-suite-file"]


def test_a_401_names_curators_token() -> None:
    with FakeFaces(status=401) as fake, pytest.raises(AgeUnavailable, match="ARGUS_CURATOR_API_TOKEN"):
        HttpAgeEstimator(fake.url).estimate(b"x")


def test_a_503_is_the_service_not_the_token() -> None:
    with FakeFaces(status=503) as fake, pytest.raises(AgeUnavailable, match="HTTP 503") as raised:
        HttpAgeEstimator(fake.url).estimate(b"x")
    assert "ARGUS_CURATOR_API_TOKEN" not in str(raised.value)


def test_a_missing_faces_module_is_unavailable(monkeypatch) -> None:
    import builtins
    import sys
    import types

    from argus_darkroom.age import CuratorAgeEstimator

    models = types.ModuleType("argus_curator.models")
    models.FaceConfig = object
    models.ImageResult = object
    monkeypatch.setitem(sys.modules, "argus_curator.models", models)
    real_import = builtins.__import__

    def hooked(name, *args, **kwargs):
        if name == "argus_curator.faces":
            raise ImportError("faces missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", hooked)
    with pytest.raises(AgeUnavailable, match="argus-curator is not installed"):
        CuratorAgeEstimator()


def test_another_error_does_not_mention_the_token(monkeypatch) -> None:
    token = "curator-token-sentinel-9f3a"
    monkeypatch.setenv("ARGUS_CURATOR_API_TOKEN", token)
    # The 500 body echoes the credential, which is what a leak into the exception would look like.
    with (
        FakeFaces(status=500, answer=f"boom {token} reflected".encode()) as fake,
        pytest.raises(AgeUnavailable) as caught,
    ):
        HttpAgeEstimator(fake.url).estimate(b"x")
    assert fake.authorizations == [f"Bearer {token}"]
    assert token not in str(caught.value)
    assert token not in repr(caught.value)


def test_a_token_split_by_the_error_cut_is_still_redacted(monkeypatch) -> None:
    token = "curator-token-sentinel-9f3a"
    monkeypatch.setenv("ARGUS_CURATOR_API_TOKEN", token)
    # The old cut kept 200 characters, so a token that starts at character 190 left a prefix behind.
    body = ("x" * 190 + token).encode()
    with (
        FakeFaces(status=500, answer=body) as fake,
        pytest.raises(AgeUnavailable) as caught,
    ):
        HttpAgeEstimator(fake.url).estimate(b"x")
    message = str(caught.value)
    assert token not in message
    assert token[:10] not in message
