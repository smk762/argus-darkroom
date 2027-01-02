"""argus-puppet over HTTP: the keypoints of a pose photo, and the skeleton drawn from them.

A pose input is a photo or keypoints. Darkroom asks argus-puppet two things:

* ``POST /pose``, for a photo only, once it has passed its own scan (never before): every person's whole-body
  keypoints in it. Puppet writes nothing for this route.
* ``POST /render``: keypoints (read from the photo, or the request's own) drawn as an OpenPose-convention control
  image at the generation's size. Only numbers go in, so the drawing cannot carry any picture's appearance.

Darkroom draws no skeleton itself and loads no pose model: both are puppet's. The URL comes from the settings only
(``ARGUS_DARKROOM_PUPPET_URL``, then the suite-wide ``ARGUS_PUPPET_URL``), that one host is the only one called, and
redirects are not followed. Its answers are read with ``argus_cortex.pose_wire``, the contract puppet writes them to.
Nothing here is written to disk, and no error carries a piece of an answer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from urllib.parse import urlsplit

from argus_cortex.gpu_wire import PriorityClass
from argus_cortex.pose_wire import PoseAdherence, PoseResult
from argus_cortex.wire import VersionError

from argus_darkroom.models import (
    MAX_POSE_PEOPLE,
    ModelRef,
    PoseAdherenceMatch,
    PoseAdherenceRecord,
    PoseEstimatorRef,
    PosePerson,
)

READ_TIMEOUT = 60.0  # per read: a cold puppet loads two models first
DEADLINE = 180.0  # the whole call, a wait for puppet's GPU lease included
MAX_POSE_REPLY = 8 * 1024 * 1024  # a PoseResult of 20 people is about 100 KiB
MAX_ADHERENCE_REPLY = 1024 * 1024  # a PoseAdherence of 20 matches is a few KiB
MAX_CONTROL_REPLY = 32 * 1024 * 1024  # a skeleton PNG is mostly black: far under this at any size darkroom renders
OTHER_MAJOR = "argus-puppet answers in a version of its wire contract that this darkroom does not read"


class PoseUnavailable(RuntimeError):
    """argus-puppet could not read or draw the pose. The message never holds a piece of its answer."""


@dataclass(frozen=True)
class PoseRead:
    """What argus-puppet found in a pose photo: every person (largest first, as it lists them) and what read them."""

    people: tuple[PosePerson, ...]
    estimator: PoseEstimatorRef

    def drawn(self, primary_only: bool) -> tuple[PosePerson, ...]:
        """The people a request draws: the primary subject alone, or everyone up to :data:`MAX_POSE_PEOPLE`."""
        if primary_only:
            return tuple(p for p in self.people if p.primary)[:1] or self.people[:1]
        return self.people[:MAX_POSE_PEOPLE]


class PuppetClient:
    def __init__(self, base_url: str, timeout: float = READ_TIMEOUT, deadline: float = DEADLINE) -> None:
        parts = urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("the argus-puppet URL is not an absolute http(s) URL")
        self.base_url = base_url.rstrip("/")
        port = parts.port or (443 if parts.scheme == "https" else 80)
        host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
        # Puppet is an internal service: its one host may be private. No other host is ever called.
        self._allow = (f"{host}:{port}",)
        self.timeout = timeout
        self.deadline = deadline

    def _post(self, path: str, content: bytes, content_type: str, max_bytes: int, headers: dict[str, str]) -> bytes:
        from argus_cortex.net import FetchFailed, UrlRefused, fetch

        try:
            reply = fetch(
                self.base_url + path,
                method="POST",
                content=content,
                headers={"Content-Type": content_type, **headers},
                allow_hosts=self._allow,
                timeout=self.timeout,
                deadline=self.deadline,
                max_bytes=max_bytes,
                max_redirects=0,
            ).raise_for_status()
        except FetchFailed as exc:
            busy = " (busy, or its model or GPU is not ready)" if exc.status == 503 else ""
            raise PoseUnavailable(f"argus-puppet answered HTTP {exc.status} to {path}{busy}") from exc
        except (UrlRefused, OSError) as exc:
            # The reason names the host at most; never a body.
            raise PoseUnavailable(f"argus-puppet could not be reached for {path}: {type(exc).__name__}") from exc
        if not reply.ok:
            raise PoseUnavailable(f"argus-puppet answered HTTP {reply.status} to {path}; a redirect is not followed")
        return reply.body

    def read(self, png: bytes, size: tuple[int, int], priority: PriorityClass | None = None) -> PoseRead:
        """The people in *png* (a checked pose photo of *size*). Raises :class:`PoseUnavailable`, also when the answer
        is not about an image of *size*: its keypoints would then be in another frame."""
        headers = {"X-Argus-Priority": priority} if priority else {}
        body = self._post("/pose?name=pose.png", png, "image/png", MAX_POSE_REPLY, headers)
        try:
            answer = PoseResult.model_validate_json(body)
        except VersionError as exc:  # a RuntimeError, so pydantic does not wrap it
            raise PoseUnavailable(OTHER_MAJOR) from exc
        except ValueError as exc:  # pydantic's ValidationError is one
            raise PoseUnavailable("argus-puppet's answer to /pose is not a pose result") from exc
        if (answer.width, answer.height) != size:
            raise PoseUnavailable(
                f"argus-puppet read an image of {answer.width}x{answer.height}, not the {size[0]}x{size[1]} it was sent"
            )
        found = answer.estimator
        try:
            return PoseRead(
                people=tuple(PosePerson(keypoints=p.keypoints, primary=p.primary) for p in answer.people),
                estimator=PoseEstimatorRef(
                    package_version=found.package_version,
                    wire_version=answer.puppet_version,
                    detector=ModelRef(name=found.detector.name, sha256=found.detector.sha256),
                    pose=ModelRef(name=found.pose.name, sha256=found.pose.sha256),
                ),
            )
        except ValueError as exc:
            raise PoseUnavailable("argus-puppet's answer to /pose is not a pose result") from exc

    def draw(
        self,
        people: tuple[PosePerson, ...],
        frame: tuple[int, int],
        canvas: tuple[int, int],
        *,
        body: bool = True,
        hands: bool = True,
        face: bool = True,
        fit: str = "contain",
    ) -> bytes:
        """*people* (keypoints in a photo of *frame*) drawn as an OpenPose-convention PNG of *canvas*. Only numbers
        are sent. The bytes that come back are not trusted to be a drawing: see ``images.load_control``. Raises
        :class:`PoseUnavailable`."""
        request = {
            "pose": {"keypoints": [person.keypoints for person in people], "width": frame[0], "height": frame[1]},
            "options": {
                "body": body,
                "hands": hands,
                "face": face,
                "width": canvas[0],
                "height": canvas[1],
                "fit": fit,
            },
        }
        return self._post("/render", json.dumps(request).encode(), "application/json", MAX_CONTROL_REPLY, {})

    def adherence(
        self,
        target: tuple[PosePerson, ...],
        frame: tuple[int, int],
        image: bytes,
        size: tuple[int, int],
        *,
        threshold: float | None = None,
        priority: PriorityClass | None = None,
    ) -> PoseAdherenceRecord:
        """Whether *image* (a released output of *size*) holds the pose of *target* (keypoints in *frame*).

        Puppet reads the image's pose (``POST /pose``) and compares the two (``POST /adherence``, puppet wire 1.4).
        An image with nobody in it does not adhere, and is not sent on to be compared. Raises
        :class:`PoseUnavailable`.
        """
        found = self.read(image, size, priority)
        if not found.people:
            return PoseAdherenceRecord(
                adheres=False,
                threshold=threshold,
                target_people=len(target),
                matches=[PoseAdherenceMatch(target=i) for i in range(len(target))],
                estimator=found.estimator,
            )
        request: dict = {
            "target": {"keypoints": [p.keypoints for p in target], "width": frame[0], "height": frame[1]},
            "output": {
                "keypoints": [p.keypoints for p in found.people[:MAX_POSE_PEOPLE]],
                "width": size[0],
                "height": size[1],
            },
        }
        if threshold is not None:
            request["threshold"] = threshold
        body = self._post("/adherence", json.dumps(request).encode(), "application/json", MAX_ADHERENCE_REPLY, {})
        try:
            answer = PoseAdherence.model_validate_json(body)
        except VersionError as exc:  # a RuntimeError, so pydantic does not wrap it
            raise PoseUnavailable(OTHER_MAJOR) from exc
        except ValueError as exc:
            raise PoseUnavailable("argus-puppet's answer to /adherence is not a pose adherence") from exc
        if answer.target_people > len(target):  # one match is recorded per person: never more than were sent
            raise PoseUnavailable(
                "argus-puppet's answer to /adherence is not a pose adherence for the people it was sent"
            )
        # The record keeps the fields it has always had; the rest of the answer is dropped.
        try:
            return PoseAdherenceRecord(**answer.model_dump(exclude={"estimator"}), estimator=found.estimator)
        except ValueError as exc:
            raise PoseUnavailable("argus-puppet's answer to /adherence is not a pose adherence") from exc
