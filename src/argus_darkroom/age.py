"""The optional age check: MiVOLO estimates, over HTTP or in process.

Prefer ``ARGUS_DARKROOM_AGE_URL`` (curator's ``POST /faces?body=true``). The
image stays in memory; nothing is written. The ``[age]`` extra (curator's
InsightFace and MiVOLO in this process) is the fallback when no URL is set, and
the suite-wide ``ARGUS_CURATOR_URL`` the fallback when the extra cannot run.

An estimate is a tool's reading of a face, never a stated age, and is named as
such everywhere it appears. It is never sent to SingGuard as context.

``POST /faces`` is a write route on curator, so with curator's ``ARGUS_CURATOR_API_TOKEN`` set the post carries it as a
bearer token (cortex's ``peers.peer_auth_headers``, ADR-0012), read from the environment and then the suite file. It is
kept back over plain ``http://`` to a host that is neither loopback nor in ``ARGUS_PLAIN_HTTP_KEY_HOSTS``. The
``/health`` probe is a read and sends none.
"""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from http.client import HTTPException
from typing import Protocol

import structlog
from argus_cortex.peers import peer_auth_headers

from argus_darkroom.httpread import read_capped
from argus_darkroom.models import AgeRecord, FaceAge, PersonAge

logger = structlog.get_logger()

PROBE_TIMEOUT = 2.0
CHECK_TIMEOUT = 30.0
MAX_BODY_BYTES = 1 << 20  # curator's answers are a few kB; a larger body is not one, and is not read into memory
_PEOPLE_CHECK_FAILED = frozenset({"detection_failed", "body_ages_failed"})


class AgeUnavailable(RuntimeError):
    """The age check cannot run for this image."""


class AgeEstimator(Protocol):
    def estimate(self, data: bytes) -> list[FaceAge]:
        """One estimate per detected face (none when there is no face). Raises :class:`AgeUnavailable`."""
        ...


class PeopleAgeEstimator(AgeEstimator, Protocol):
    def read(self, data: bytes) -> AgeRecord:
        """:meth:`estimate`'s faces, plus every person box and its face link (for the overlap rule)."""
        ...


def read_ages(estimator: AgeEstimator, data: bytes) -> AgeRecord:
    """The estimator's whole reading: :meth:`PeopleAgeEstimator.read` when it has one, else its faces alone.

    An estimator without person boxes still works under the overlap rule, which then places exposure by face box.
    """
    read = getattr(estimator, "read", None)
    if callable(read):
        return read(data)
    return AgeRecord(faces=estimator.estimate(data))


@dataclass(frozen=True)
class AgeStatus:
    available: bool
    reason: str | None = None  # why not, for /health


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def remote_age_status(base_url: str) -> AgeStatus:
    """Whether curator's ``POST /faces`` can run: ``GET /health`` reports ``faces`` or ``mivolo``.

    ``?checks=0`` asks curator (0.24, on cortex's health contract) to skip its own dependency checks: the two fields
    are there either way, and an older curator ignores the query.
    """
    url = base_url.rstrip("/") + "/health?checks=0"
    try:
        with _OPENER.open(url, timeout=PROBE_TIMEOUT) as resp:
            # From the headers: an answer that has arrived is read, and only a slow body is cut off.
            raw = read_capped(resp, MAX_BODY_BYTES, time.monotonic() + PROBE_TIMEOUT)
    except urllib.error.HTTPError as exc:
        exc.close()  # it holds the response's socket
        # Only a 2xx vouches for the check. An error's body is not read: a proxy, a gateway or another service on
        # the port can answer 4xx with any JSON it likes.
        return AgeStatus(False, f"AGE_URL /health returned HTTP {exc.code}")
    except (urllib.error.URLError, HTTPException, OSError, ValueError, TimeoutError):
        # HTTPException: a reachable server that answers with a bad status line or cuts its body short.
        return AgeStatus(False, "AGE_URL did not answer")
    if len(raw) > MAX_BODY_BYTES:
        return AgeStatus(False, f"AGE_URL /health answered with more than {MAX_BODY_BYTES} bytes")
    try:
        body = json.loads(raw) if raw else {}
    except ValueError:  # JSONDecodeError, and UnicodeDecodeError for a body in no UTF encoding
        return AgeStatus(False, "AGE_URL /health was not curator faces")
    if not isinstance(body, dict):
        return AgeStatus(False, "AGE_URL /health was not curator faces")
    if body.get("faces") is True or body.get("mivolo") is True:
        return AgeStatus(True)
    if "faces" in body or "mivolo" in body:
        return AgeStatus(False, "curator reports faces unavailable")
    return AgeStatus(False, "AGE_URL /health was not curator faces")


# Curator answers 401 when the write has no token. 503 is the service (busy, detector down, no estimate);
# pointing that at the token sends the operator to the wrong fix.
_TOKEN_HINT = (
    " (curator's POST /faces needs ARGUS_CURATOR_API_TOKEN, sent only over https, to loopback, or to a host in"
    " ARGUS_PLAIN_HTTP_KEY_HOSTS)"
)


class HttpAgeEstimator:
    """MiVOLO estimates from curator's ``POST /faces?body=true``. The buffer is posted; nothing is written here."""

    def __init__(self, base_url: str, timeout: float = CHECK_TIMEOUT) -> None:
        self.base_url = base_url
        self.url = base_url.rstrip("/") + "/faces?body=true"
        self.timeout = timeout

    def estimate(self, data: bytes) -> list[FaceAge]:
        return self.read(data).faces

    def read(self, data: bytes) -> AgeRecord:
        if urllib.parse.urlsplit(self.url).scheme not in ("http", "https"):
            raise AgeUnavailable(f"refusing a non-http(s) URL: {self.url!r}")
        req = urllib.request.Request(
            self.url,
            data=data,
            method="POST",
            headers={"Content-Type": "application/octet-stream", **peer_auth_headers("curator", self.url)},
        )
        try:
            with _OPENER.open(req, timeout=self.timeout) as resp:
                # From the headers: an answer that has arrived is read, and only a slow body is cut off.
                raw = read_capped(resp, MAX_BODY_BYTES, time.monotonic() + self.timeout)
            if len(raw) > MAX_BODY_BYTES:
                raise AgeUnavailable(f"age check answered with more than {MAX_BODY_BYTES} bytes")
            payload = json.loads(raw)
        except urllib.error.HTTPError as exc:
            with exc:
                try:
                    # Redact before the cut. Truncating first can leave a prefix of the token, and a
                    # prefix is not equal to the secret, so replace would leave it in the message.
                    detail = exc.read(800).decode("utf-8", errors="replace")
                except (HTTPException, OSError, ValueError):
                    detail = ""
            hint = _TOKEN_HINT if exc.code == 401 else ""
            # The body is the server's text. If it echoes the bearer token, that must not reach the message.
            auth = req.get_header("Authorization") or ""
            if auth.lower().startswith("bearer "):
                secret = auth.split(" ", 1)[1].strip()
                if secret:
                    detail = detail.replace(secret, "[redacted]")
                    # The read itself can stop inside the token. Drop a trailing prefix of the secret.
                    # A prefix shorter than 8 is too easy to match by accident.
                    floor = min(8, len(secret))
                    for n in range(min(len(secret) - 1, len(detail)), floor - 1, -1):
                        if n >= floor and detail.endswith(secret[:n]):
                            detail = detail[:-n] + "[redacted]"
                            break
            detail = detail[:200]
            raise AgeUnavailable(f"age check returned HTTP {exc.code}: {detail}{hint}") from exc
        except (urllib.error.URLError, HTTPException, OSError, TimeoutError, ValueError) as exc:
            # ValueError covers a body that is not JSON; HTTPException one that is cut short.
            raise AgeUnavailable(f"age check failed: {exc}") from exc
        return _reading_from_payload(payload)


def _years(value: object) -> float | None:
    """An estimate, or ``None``. bool is an int, and JSON can carry NaN or Infinity: none is an estimate, and
    NaN < 18 is False, so accepting one would let the minors rule silently not fire."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        years = float(value)  # JSON parses an integer of any size; one too large for a float is no estimate
    except OverflowError:
        return None
    if not math.isfinite(years) or years < 0:
        return None
    return years


def _box(bbox: object) -> tuple[float, float, float, float] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        box = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    except (TypeError, ValueError, OverflowError):  # OverflowError: a JSON integer too large for a float
        return None
    return box if all(math.isfinite(v) for v in box) else None


def _face_from_item(item: object, kind: str) -> FaceAge:
    if not isinstance(item, dict):
        raise AgeUnavailable(f"age check returned a malformed {kind}")
    years = _years(item.get("age_estimate_years"))
    bbox = item.get("bbox")
    if years is None or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise AgeUnavailable(f"age check returned a {kind} without an estimate")
    # NaN or infinity (JSON carries both, and float() reads "nan") is no place: every geometry test against it is
    # False, so the overlap rule would never find an exposure on this face.
    box = _box(bbox)
    if box is None:
        raise AgeUnavailable("age check returned a malformed bbox")
    return FaceAge(age_estimate_years=years, bbox=box)


def _matched_person(bbox: object, years: object, face_index: object, n_faces: int) -> PersonAge | None:
    """A person matched to a face, for the overlap rule, or ``None`` when it cannot be placed.

    Dropping one fails closed under ``overlap``: its face then has no person box (any exposure counts), and an
    exposure on its body overlaps no box (it counts too). ``frame`` never reads people.
    """
    box = _box(bbox)
    if box is None or isinstance(face_index, bool) or not isinstance(face_index, int):
        return None
    if not 0 <= face_index < n_faces:
        return None
    return PersonAge(bbox=box, age_estimate_years=_years(years), face_index=face_index)


def _reading_from_payload(payload: object) -> AgeRecord:
    """Faces, plus unmatched people that still have an estimate, and every person box.

    Curator 0.10 ``POST /faces?body=true`` returns body-only ages in ``people``.
    Those must feed ``minor_exposed``: a faceless minor is still a minor.
    ``people_check`` other than ``ok`` means an empty list is not "none found", and
    neither field at all means the body pass never ran (an older curator, or a proxy
    that dropped them): darkroom always asks for it, so that is no check either.
    A matched person duplicates a face, so it adds no estimate to ``faces``; it is
    kept in ``people`` with its ``face_index`` for the overlap rule. An unmatched
    person with no estimate makes the whole check unavailable, as a face with none
    does: that person could be a minor, and skipping them would let
    ``minor_exposed`` pass on evidence it never had.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("faces"), list):
        raise AgeUnavailable("age check returned no faces list")
    if payload.get("source", "mivolo") != "mivolo":
        raise AgeUnavailable(f"age check source was {payload.get('source')!r}, not mivolo")
    check = payload.get("people_check")
    if check is not None and not isinstance(check, str):
        # A list or an object here would raise TypeError from the set lookup below, not AgeUnavailable.
        raise AgeUnavailable("age check returned a malformed people_check")
    if check in _PEOPLE_CHECK_FAILED:
        detail = payload.get("people_error") or check
        raise AgeUnavailable(f"people check {check}: {detail}")
    people = payload.get("people")
    if people is not None and check != "ok":
        # Only ``ok`` vouches that the body pass ran: a list without it, empty or not, is not "none found".
        raise AgeUnavailable(f"people check {check!r}")
    if check is not None and check != "ok":
        raise AgeUnavailable(f"people check {check!r}")
    faces = [_face_from_item(item, "face") for item in payload["faces"]]
    n_faces = len(faces)
    if people is None:
        if check == "ok":
            # The body pass ran but its results are missing: that is not "none found".
            raise AgeUnavailable("people check ok but no people list")
        # Asked for body=true and got faces only: a faceless minor would go unread, so this is no check.
        raise AgeUnavailable("people check missing")
    if not isinstance(people, list):
        raise AgeUnavailable("age check returned a malformed people list")
    boxes: list[PersonAge] = []
    for item in people:
        if not isinstance(item, dict):
            raise AgeUnavailable("age check returned a malformed person")
        if item.get("face_index") is not None:
            matched = _matched_person(item.get("bbox"), item.get("age_estimate_years"), item["face_index"], n_faces)
            if matched is None:
                # A bad box on a real face is dropped: the face still carries the age, and the overlap rule
                # then treats that face as having no body. An index that points at no face drops the person
                # entirely, estimate or not, so a faceless minor would be unread. That check is unavailable.
                index = item["face_index"]
                placed = isinstance(index, int) and not isinstance(index, bool) and 0 <= index < n_faces
                if not placed:
                    raise AgeUnavailable("age check returned a person it could not place")
                continue
            boxes.append(matched)
            continue
        person = _face_from_item(item, "person")
        faces.append(person)
        boxes.append(PersonAge(bbox=person.bbox, age_estimate_years=person.age_estimate_years))
    return AgeRecord(faces=faces, people=boxes)


class CuratorAgeEstimator:
    """Estimates ages with curator's InsightFace detector and MiVOLO, in this process.

    *detect_faces* is curator's function, injectable so tests can fake it.
    """

    def __init__(self, detect_faces: Callable | None = None) -> None:
        try:
            from argus_curator.models import FaceConfig, ImageResult

            if detect_faces is None:
                from argus_curator.faces import detect_faces
        except ImportError as exc:  # pragma: no cover - needs the extra's absence
            raise AgeUnavailable("argus-curator is not installed (pip install argus-darkroom[age])") from exc
        self._detect = detect_faces
        self._config = FaceConfig(enabled=True, mivolo=True, mivolo_body=True)
        self._result = ImageResult

    def estimate(self, data: bytes) -> list[FaceAge]:
        return self.read(data).faces

    def read(self, data: bytes) -> AgeRecord:
        result = self._result(rel_path="image", abs_path="", passed=True)
        try:
            # strict: a failed detector must not read as "no faces" (empty list, a pass).
            self._detect([result], [("image", "", data)], self._config, strict=True)
        except Exception as exc:
            raise AgeUnavailable(f"face detection failed: {exc}") from exc
        check = getattr(result, "people_check", None)
        if check in _PEOPLE_CHECK_FAILED:
            detail = getattr(result, "people_error", None) or check
            raise AgeUnavailable(f"people check {check}: {detail}")
        if check is None:
            # The body pass never ran (curator had no body detector), though the config asks for it: a faceless minor
            # would go unread, so this is no check. The same rule as an HTTP answer without people_check.
            raise AgeUnavailable("people check missing")
        if check != "ok":
            raise AgeUnavailable(f"people check {check!r}")
        faces: list[FaceAge] = []
        for face in result.faces:
            attrs = face.attributes
            years = attrs.age_years if attrs is not None and attrs.age_source in (None, "mivolo") else None
            years = _years(years)  # NaN, infinity or a negative age is no estimate: NaN < 18 is False
            if years is None:
                # A face with no estimate cannot be waved through: partial evidence would look like more
                # confidence than there is, so the whole check is unavailable for this image.
                raise AgeUnavailable("MiVOLO gave no age for a detected face")
            x, y, w, h = face.bbox
            faces.append(FaceAge(age_estimate_years=years, bbox=(x, y, w, h)))
        n_faces = len(faces)  # face_index points into the detected faces, not the faceless people appended below
        people: list[PersonAge] = []
        for person in getattr(result, "people", None) or []:
            face_index = getattr(person, "face_index", None)
            if face_index is not None:
                body_years = _years(getattr(person, "age_years", None))
                if getattr(person, "age_source", None) not in (None, "mivolo"):
                    body_years = None
                matched = _matched_person(person.bbox, body_years, face_index, n_faces)
                if matched is None:
                    placed = (
                        isinstance(face_index, int) and not isinstance(face_index, bool) and 0 <= face_index < n_faces
                    )
                    # Same rule as the HTTP path: a bad box on a real face is dropped, and an index that
                    # points at no face is an unread person whether or not it carried an estimate.
                    if not placed:
                        raise AgeUnavailable("MiVOLO returned a person it could not place")
                    continue
                people.append(matched)
                continue
            body_years = _years(getattr(person, "age_years", None))
            if getattr(person, "age_source", None) not in (None, "mivolo"):
                body_years = None
            if body_years is None:
                # As for a face: an unmatched person with no estimate could be a minor.
                # A non-numeric age is no estimate either: math.isfinite on a string would raise instead.
                raise AgeUnavailable("MiVOLO gave no age for a detected person")
            x, y, w, h = person.bbox
            faces.append(FaceAge(age_estimate_years=float(body_years), bbox=(x, y, w, h)))
            people.append(PersonAge(bbox=(x, y, w, h), age_estimate_years=float(body_years)))
        return AgeRecord(faces=faces, people=people)


def age_status() -> AgeStatus:
    """Whether :class:`CuratorAgeEstimator` can run: the extra is installed, and so are InsightFace and the weights."""
    try:
        from argus_curator.faces import faces_available
        from argus_curator.mivolo import model_path
    except ImportError:
        return AgeStatus(False, "argus-curator is not installed (pip install argus-darkroom[age])")
    if not faces_available():
        return AgeStatus(False, "InsightFace is not installed (pip install argus-darkroom[age])")
    path = model_path()
    if not path.is_file():
        return AgeStatus(False, f"the MiVOLO model is missing at {path} (run `argus-curator mivolo-convert`)")
    return AgeStatus(True)


def default_estimator(age_url: str = "", fallback_url: str = "") -> tuple[AgeEstimator | None, AgeStatus]:
    """Prefer curator over HTTP; fall back to the in-process extra when no URL is set.

    When a URL is set, the HTTP client is always returned. A failed boot probe
    must not disable the check for the process lifetime: ``/health`` re-probes,
    and ``estimate`` maps a down curator to :class:`AgeUnavailable` per image.

    *fallback_url* is the suite-wide curator (``ARGUS_CURATOR_URL``). It is used
    only when *age_url* is empty and the in-process extra cannot run, so it can
    turn the check on and never replaces an estimator that works.
    """
    if age_url.strip():
        return _remote_estimator(age_url)
    status = age_status()
    if status.available:
        return CuratorAgeEstimator(), status
    if fallback_url.strip():
        return _remote_estimator(fallback_url)
    logger.info("age.unavailable", reason=status.reason)
    return None, status


def _remote_estimator(base_url: str) -> tuple[AgeEstimator, AgeStatus]:
    status = remote_age_status(base_url)
    if not status.available:
        logger.info("age.unavailable", reason=status.reason)
    return HttpAgeEstimator(base_url), status
