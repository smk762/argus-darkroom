"""The optional age check: MiVOLO estimates, over HTTP or in process.

Prefer ``ARGUS_DARKROOM_AGE_URL`` (curator's ``POST /faces?body=true``). The
image stays in memory; nothing is written. The ``[age]`` extra (curator's
InsightFace and MiVOLO in this process) is the fallback when no URL is set, and
the suite-wide ``ARGUS_CURATOR_URL`` the fallback when the extra cannot run.

An estimate is a tool's reading of a face, never a stated age, and is named as
such everywhere it appears. It is never sent to SingGuard as context.

``POST /faces`` is a write route on curator, so with curator's ``ARGUS_CURATOR_API_TOKEN`` set the post carries it as a
bearer token (cortex's ``AgeClient``, ADR-0012), read from the environment and then the suite file. It is
kept back over plain ``http://`` to a host that is neither loopback nor in ``ARGUS_PLAIN_HTTP_KEY_HOSTS``. The
``/health`` probe is a read and sends none.
"""

from __future__ import annotations

import json
import math
import urllib.error
from collections.abc import Callable
from dataclasses import dataclass
from http.client import HTTPException
from typing import Protocol

import structlog
from argus_cortex.limits import TooLarge, read_response
from argus_cortex.moderation import ModerationConfigError
from argus_cortex.moderation.age import AgeClient, AgeReading, AgeUnavailable, parse_age_years
from argus_cortex.net import open_peer

from argus_darkroom import declared
from argus_darkroom.config import ConfigError
from argus_darkroom.models import AgeRecord, FaceAge, PersonAge

logger = structlog.get_logger()

PROBE_TIMEOUT = 2.0
CHECK_TIMEOUT = 30.0
MAX_BODY_BYTES = 1 << 20  # curator's answers are a few kB; a larger body is not one, and is not read into memory
_PEOPLE_CHECK_FAILED = frozenset({"detection_failed", "body_ages_failed"})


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


def remote_age_status(base_url: str) -> AgeStatus:
    """Whether curator's ``POST /faces`` can run: ``GET /health`` reports ``faces`` or ``mivolo``.

    Not cortex's ``AgeClient.status``: that one takes a 4xx answer's word too, and here only a 2xx vouches.

    ``?checks=0`` asks curator (0.24, on cortex's health contract) to skip its own dependency checks: the two fields
    are there either way, and an older curator ignores the query.
    """
    url = base_url.rstrip("/") + "/health?checks=0"
    try:
        with open_peer(url, timeout=PROBE_TIMEOUT) as resp:
            # From the headers: an answer that has arrived is read, and only a slow body is cut off.
            raw = read_response(resp, MAX_BODY_BYTES, deadline=PROBE_TIMEOUT)
    except urllib.error.HTTPError as exc:
        exc.close()  # it holds the response's socket
        # Only a 2xx vouches for the check. An error's body is not read: a proxy, a gateway or another service on
        # the port can answer 4xx with any JSON it likes.
        return AgeStatus(False, f"AGE_URL /health returned HTTP {exc.code}")
    except TooLarge:
        return AgeStatus(False, f"AGE_URL /health answered with more than {MAX_BODY_BYTES} bytes")
    except (urllib.error.URLError, HTTPException, OSError, ValueError, TimeoutError):
        # HTTPException: a reachable server that answers with a bad status line or cuts its body short.
        return AgeStatus(False, "AGE_URL did not answer")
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
    """MiVOLO estimates from curator's ``POST /faces?body=true``, through cortex's ``AgeClient``: it reads the answer
    and refuses one that cannot vouch for the image. The buffer is posted; nothing is written here.

    Raises :class:`~argus_darkroom.config.ConfigError` for a URL that cannot be used, one with a password in it
    included."""

    def __init__(self, base_url: str, timeout: float = CHECK_TIMEOUT) -> None:
        self.base_url = base_url
        try:
            # Twice the timeout in all: curator may queue for its GPU lease before it answers, then send the body.
            self._client = AgeClient(base_url, timeout=timeout, deadline=2 * timeout)
        except ModerationConfigError as exc:  # its message never holds the URL
            raise ConfigError(f"{declared.AGE_URL.name} (or {declared.CURATOR_URL.name}): {exc}") from None

    def estimate(self, data: bytes) -> list[FaceAge]:
        return self.read(data).faces

    def read(self, data: bytes) -> AgeRecord:
        try:
            return _record(self._client.read(data, require_bbox=True))
        except AgeUnavailable as exc:
            if getattr(exc.__cause__, "status", None) == 401:
                raise AgeUnavailable(f"{exc}{_TOKEN_HINT}") from exc
            raise


def _record(reading: AgeReading) -> AgeRecord:
    """The record of an answer cortex accepted (with ``require_bbox``): its faces, then every person matched to no
    face, and every person box.

    An unmatched person counts as a face, so ``minor_exposed`` sees them: a faceless minor is still a minor. A matched
    person repeats a face, so it adds no estimate, and is kept in ``people`` for the overlap rule. One whose box cannot
    be read is dropped, which fails closed there: its face then has no person box, and any exposure counts.
    """
    faces = [FaceAge(age_estimate_years=f.age_estimate_years, bbox=f.bbox) for f in reading.faces]
    faces += [
        FaceAge(age_estimate_years=p.age_estimate_years, bbox=p.bbox) for p in reading.people if p.face_index is None
    ]
    people = [PersonAge(**p.model_dump()) for p in reading.people if p.bbox is not None]
    return AgeRecord(faces=faces, people=people)


def _box(bbox: object) -> tuple[float, float, float, float] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        box = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    except (TypeError, ValueError, OverflowError):  # OverflowError: a JSON integer too large for a float
        return None
    return box if all(math.isfinite(v) for v in box) else None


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
    return PersonAge(bbox=box, age_estimate_years=parse_age_years(years), face_index=face_index)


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
            years = parse_age_years(years)  # NaN, infinity or a negative age is no estimate: NaN < 18 is False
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
                body_years = parse_age_years(getattr(person, "age_years", None))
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
            body_years = parse_age_years(getattr(person, "age_years", None))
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
