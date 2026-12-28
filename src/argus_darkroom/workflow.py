"""The ComfyUI workflow template: loaded, checked, and rendered for one run.

A template is a ComfyUI **API-format** graph, ``{node_id: {"class_type": str, "inputs": {...}}}``, with
placeholder strings where a run's values go. The placeholders are argus-proof's, so a proof template
works here once its ``SaveImage`` is swapped for ``SaveImageWebsocket``:

* scalars: ``$base_checkpoint`` ``$vae`` ``$positive`` ``$negative`` ``$seed`` ``$steps`` ``$cfg``
  ``$guidance`` ``$sampler`` ``$scheduler`` ``$width`` ``$height`` ``$clip_skip`` (sent as ComfyUI's negative
  ``stop_at_clip_layer``, never above -2: see :func:`clip_layer`);
* LoRAs: ``$lora`` / ``$lora_weight`` for the first, ``$lora_2`` / ``$lora_2_weight`` for the second, and so on;
* image-to-image: ``$init_image`` (the checked input, as base64, the ``image`` input of the one
  ``DarkroomLoadImageBase64`` node) and ``$denoise``. A template has both or neither;
* inpainting: those two and ``$init_mask`` (the mask, as base64, the ``mask`` input of the one
  ``DarkroomLoadMaskBase64`` node). A template with ``$init_mask`` is an inpainting template;
* pose: ``$pose_image`` (the skeleton argus-puppet drew from a checked photo, as base64, the ``image`` input of the
  one ``DarkroomLoadImageBase64`` node of its own), ``$controlnet`` (the ControlNet file) and ``$pose_strength``. A
  template has all three or none. A pose goes with any of the above: text-to-image, image-to-image or inpainting.

Only a value that is exactly a placeholder is replaced, so a prompt is never interpolated into other text and
ints and floats stay typed.

**One template or a set.** ``ARGUS_DARKROOM_WORKFLOW`` names a file, used for every checkpoint, or a directory of
``<family>[+lora<N>][+img2img|+inpaint][+pose].json`` files (:func:`load_workflows`). A run then gets the template for its
checkpoint's family (the checkpoint's top-level folder under ``checkpoints/``), its number of LoRAs and its mode (text-
to-image, image-to-image, inpainting when the input has a mask, or pose when the request has a pose input), or a :class:`WorkflowError` when there is none:
never a template made for another family, LoRA count or mode.

**Nothing is written before the verdict.** The one output node is ``SaveImageWebsocket``, which sends the
image over the websocket and writes nothing. A template with any other node that writes to disk is refused
**at load**, not when it runs (see :func:`load_workflow`).

**Every input image is checked.** The only way an image gets into a run is ``$init_image``, which darkroom fills
with an input it has scanned. A node that loads an image from ComfyUI's own disk (``LoadImage`` and the like) would
bring in one nobody checked, so it is refused at load too. An inpainting mask is not checked: it selects a region of
the checked input and carries no imagery of its own. A pose template's ``$pose_image`` is filled with a skeleton
drawing, never the pose photo: the photo is checked like any input, and only its keypoints go on.
"""

from __future__ import annotations

import copy
import json
import posixpath
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

from argus_cortex.hashing import sha256_hex

from argus_darkroom.models import LoRARef, SamplingParams

SAVE_NODE = "SaveImageWebsocket"
# The image-to-image loader (``comfyui/darkroom_load_image_base64.py``): base64 in, IMAGE out, no disk.
LOADER_NODE = "DarkroomLoadImageBase64"
INIT_IMAGE = "$init_image"
DENOISE = "$denoise"
# The inpainting mask loader (same file): base64 in, MASK out, no disk.
MASK_LOADER_NODE = "DarkroomLoadMaskBase64"
INIT_MASK = "$init_mask"
# Pose conditioning: the skeleton drawing (through LOADER_NODE), the ControlNet file and its strength.
POSE_IMAGE = "$pose_image"
POSE_STRENGTH = "$pose_strength"
CONTROLNET = "$controlnet"

# What a template renders from. A pose can steer any of the three: ``pose`` is text-to-image with a pose, and
# ``img2img+pose`` / ``inpaint+pose`` are an input image (and a mask) with one.
Mode = Literal["txt2img", "img2img", "inpaint", "pose", "img2img+pose", "inpaint+pose"]
MODES: tuple[Mode, ...] = get_args(Mode)
_MODE_KIND = {
    "txt2img": "workflow",
    "img2img": "image-to-image workflow",
    "inpaint": "inpainting workflow",
    "pose": "pose workflow",
    "img2img+pose": "image-to-image workflow with a pose",
    "inpaint+pose": "inpainting workflow with a pose",
}


def with_pose(mode: str, pose: bool) -> Mode:
    """*mode* (``txt2img``, ``img2img`` or ``inpaint``) with or without a pose."""
    if not pose:
        return mode  # type: ignore[return-value]
    return "pose" if mode == "txt2img" else f"{mode}+pose"  # type: ignore[return-value]


# Any node whose class name says it saves, previews, exports or writes is refused. That covers ComfyUI's own
# (SaveImage, PreviewImage, SaveAnimatedWEBP, SaveLatent, SaveVideo, ...) and custom nodes that follow the usual
# naming. ComfyUI is also asked at run time whether any other node is an output node
# (``ComfyUIClient.output_classes``), for the ones the name does not give away.
_WRITING_WORDS = ("save", "preview", "export", "write")

_LORA = re.compile(r"^\$lora(?:_(\d+))?(_weight)?$")
# A file in a workflow directory: ``sdxl.json``, ``sdxl+lora1.json``, ``flux-klein.json``.
_SET_MEMBER = re.compile(
    r"^(?P<family>[^+/]+?)(?:\+lora(?P<loras>[1-9]\d*))?(?:\+(?P<mode>img2img|inpaint))?(?P<pose>\+pose)?$"
)


class WorkflowError(ValueError):
    """The workflow template cannot be used."""


def writes_to_disk(class_type: str) -> bool:
    """Whether *class_type* is, or by its name looks like, a node that writes a file.

    :data:`SAVE_NODE` is not one, though its name says "save": ``SaveImageWebsocket`` streams the image back over
    ComfyUI's websocket and writes nothing. Templates are the operator's files, never a request's.
    """
    if class_type == SAVE_NODE:
        return False
    lowered = class_type.casefold()
    return any(word in lowered for word in _WRITING_WORDS)


# A node whose class name says it loads an image, a latent or video frames from ComfyUI's disk (LoadImage,
# LoadImageMask, LoadLatent, LoadVideo, VHS_LoadVideo, "Load Image Batch", "Image Load", ...) brings in pixels darkroom
# never checked. Names are compared with everything but letters and digits removed: custom nodes use spaces and dashes.
_LOADING_WORDS = ("loadimage", "imageload", "loadlatent", "loadvideo")
_NOT_ALNUM = re.compile(r"[^a-z0-9]")


def loads_unchecked_image(class_type: str) -> bool:
    """Whether *class_type* is, or by its name looks like, a node that loads an image darkroom did not check."""
    lowered = _NOT_ALNUM.sub("", class_type.casefold())
    return class_type != LOADER_NODE and any(word in lowered for word in _LOADING_WORDS)


@dataclass(frozen=True)
class Workflow:
    template: dict
    sha256: str
    save_node_id: str
    # The file's stem, recorded with every run that uses it.
    name: str = "workflow"
    # The checkpoint family it is for. None: every checkpoint (a single-file ARGUS_DARKROOM_WORKFLOW).
    family: str | None = None
    lora_slots: int = 0
    # The scalar placeholders it fills, so a client can tell which request values it uses.
    slots: frozenset[str] = frozenset()
    # txt2img; img2img: it renders from an input image ($init_image, $denoise); inpaint: from an input image and a
    # mask ($init_mask too); pose: text-to-image steered by a pose ControlNet ($pose_image, $controlnet,
    # $pose_strength); img2img+pose and inpaint+pose: an input image (and a mask) steered by one.
    mode: Mode = "txt2img"

    @property
    def img2img(self) -> bool:
        """Plain image-to-image (an inpainting template is not)."""
        return self.mode == "img2img"

    @property
    def class_types(self) -> set[str]:
        return {node["class_type"] for node in self.template.values()}

    def describe(self) -> dict:
        return {
            "name": self.name,
            "family": self.family,
            "loras": self.lora_slots,
            "mode": self.mode,
            "img2img": self.img2img,
            "slots": sorted(self.slots),
        }


def checkpoint_family(checkpoint: str) -> str | None:
    """The checkpoint's family: its top-level folder under ``checkpoints/``. None for a file at the top.

    The name is normalised first, as the models root resolves it, so ``sdxl/../flux/f`` is in ``flux``, not ``sdxl``.
    """
    head, sep, _ = posixpath.normpath(checkpoint).partition("/")
    return head if sep and head else None


@dataclass(frozen=True)
class WorkflowSet:
    """The loaded templates. :meth:`select` picks the one for a run."""

    workflows: tuple[Workflow, ...]

    def select(self, checkpoint: str, loras: int, mode: Mode = "txt2img") -> Workflow:
        """The template for *checkpoint* with *loras* LoRAs in *mode*. Raises :class:`WorkflowError` when none fits."""
        if mode not in MODES:
            raise WorkflowError(f"unknown mode {mode!r}")
        family = checkpoint_family(checkpoint)
        for workflow in self.workflows:
            if workflow.family in (None, family) and workflow.lora_slots == loras and workflow.mode == mode:
                return workflow
        if family is None and all(w.family is not None for w in self.workflows):
            raise WorkflowError(
                f"checkpoint {checkpoint!r} is not in a family folder (checkpoints/<family>/...), so no workflow "
                "can be chosen for it"
            )
        counts = self.lora_counts(checkpoint, mode)
        kind = _MODE_KIND[mode]
        offered = f"it renders with {', '.join(map(str, counts))} LoRA(s)" if counts else f"it has no {kind}"
        what = f"the {family!r} family" if family else "this checkpoint"
        raise WorkflowError(f"no {kind} renders {what} with {loras} LoRA(s): {offered}")

    def lora_counts(self, checkpoint: str, mode: Mode = "txt2img") -> list[int]:
        """The LoRA counts *checkpoint* can be rendered with in *mode*. Empty when no workflow fits."""
        family = checkpoint_family(checkpoint)
        return sorted({w.lora_slots for w in self.workflows if w.family in (None, family) and w.mode == mode})

    @property
    def names(self) -> list[str]:
        return [w.name for w in self.workflows]


@dataclass(frozen=True)
class RenderParams:
    positive: str
    negative: str
    seed: int
    sampling: SamplingParams
    checkpoint: str
    vae: str | None = None
    loras: tuple[LoRARef, ...] = ()
    # Image-to-image: the checked input as base64, and the denoise. None for text-to-image.
    init_image: str | None = None
    denoise: float | None = None
    # Inpainting: the mask as base64. None otherwise.
    init_mask: str | None = None
    # Pose: the skeleton drawing as base64, the ControlNet's name and its strength. None otherwise.
    pose_image: str | None = None
    controlnet: str | None = None
    pose_strength: float | None = None

    def __repr__(self) -> str:  # never the input's pixels, in a log or a traceback
        init = None if self.init_image is None else f"<{len(self.init_image)} base64 chars>"
        mask = None if self.init_mask is None else f"<{len(self.init_mask)} base64 chars>"
        pose = None if self.pose_image is None else f"<{len(self.pose_image)} base64 chars>"
        return (
            f"RenderParams(seed={self.seed}, checkpoint={self.checkpoint!r}, init_image={init}, init_mask={mask}, "
            f"pose_image={pose})"
        )


def template_sha256(template: dict) -> str:
    """The sha256 of the template in canonical form, so formatting changes do not change the identity."""
    return sha256_hex(json.dumps(template, sort_keys=True, separators=(",", ":")).encode())


def parse_workflow(
    template: object, source: str = "workflow", name: str = "workflow", family: str | None = None
) -> Workflow:
    """Check *template* and wrap it. Raises :class:`WorkflowError`; see :func:`load_workflow`."""
    if not isinstance(template, dict) or not template:
        raise WorkflowError(f"{source} is not a non-empty ComfyUI API-format graph")
    save_ids: list[str] = []
    loader_ids: list[str] = []
    mask_loader_ids: list[str] = []
    for node_id, node in template.items():
        if not isinstance(node, dict) or not isinstance(node.get("class_type"), str):
            raise WorkflowError(f"{source}: node {node_id!r} has no class_type")
        if not isinstance(node.get("inputs", {}), dict):
            raise WorkflowError(f"{source}: node {node_id!r} has no inputs object")
        class_type = node["class_type"]
        if writes_to_disk(class_type):
            raise WorkflowError(
                f"{source}: node {node_id!r} ({class_type}) writes to disk. Nothing may be written before the "
                f"verdict; use {SAVE_NODE}"
            )
        if loads_unchecked_image(class_type):
            raise WorkflowError(
                f"{source}: node {node_id!r} ({class_type}) loads an image darkroom never checked. An input image "
                f"reaches a run only through {LOADER_NODE} and {INIT_IMAGE} (or {POSE_IMAGE}, a pose skeleton)"
            )
        if class_type == SAVE_NODE:
            save_ids.append(str(node_id))
        if class_type == LOADER_NODE:
            loader_ids.append(str(node_id))
        if class_type == MASK_LOADER_NODE:
            mask_loader_ids.append(str(node_id))
    if len(save_ids) != 1:
        raise WorkflowError(f"{source} needs exactly one {SAVE_NODE} node (found {len(save_ids)})")

    placeholders = {v for node in template.values() for v in node.get("inputs", {}).values() if isinstance(v, str)}
    if "$positive" not in placeholders:
        # A checked prompt that never reaches the sampler would make every check meaningless.
        raise WorkflowError(f"{source} has no $positive slot, so the checked prompt would not be what is rendered")
    # $negative is optional (Flux ignores one): a run with a negative prompt is refused by a template without it.
    names: set[int] = set()
    weights: set[int] = set()
    for value in placeholders:
        if match := _LORA.fullmatch(value):
            (weights if match.group(2) else names).add(int(match.group(1) or 1))
    lora_slots = len(names)
    if names != weights or names != set(range(1, lora_slots + 1)):
        raise WorkflowError(
            f"{source}: LoRA slots must be $lora, $lora_2, ... with no gaps, each with its _weight slot"
        )
    mode = _check_input_slots(template, source, placeholders, loader_ids, mask_loader_ids)
    return Workflow(
        template=template,
        sha256=template_sha256(template),
        save_node_id=save_ids[0],
        name=name,
        family=family,
        lora_slots=lora_slots,
        slots=frozenset(placeholders & _SCALAR_VALUES.keys()),
        mode=mode,
    )


def _uses(template: dict, placeholder: str) -> list[tuple[str, str]]:
    return [
        (str(node_id), key)
        for node_id, node in template.items()
        for key, value in node.get("inputs", {}).items()
        if value == placeholder
    ]


def _check_input_slots(
    template: dict, source: str, placeholders: set[str], loader_ids: list[str], mask_loader_ids: list[str]
) -> Mode:
    """The template's mode, once its input slots are known to be sound.

    An image-to-image template has exactly one :data:`LOADER_NODE`, whose ``image`` is ``$init_image``, and that is
    the only ``$init_image`` in it; and it has a ``$denoise``. An inpainting template has all that and exactly one
    :data:`MASK_LOADER_NODE`, whose ``mask`` is ``$init_mask``, the only one. A text-to-image template has none of
    these slots and no loader (a loader with a fixed image would bring in one nobody checked); only an inpainting
    template has a mask loader.

    A template with a pose has one more :data:`LOADER_NODE`, whose ``image`` is ``$pose_image``, the only one, with
    a ``$controlnet`` and a ``$pose_strength``. It may be text-to-image, image-to-image or inpainting besides; the
    rules above then hold for its other loader. Every loader's image is a placeholder darkroom fills (the checked
    input, or a skeleton drawing), so there is no way in for a picture nobody checked.
    """
    pose_slots = {POSE_IMAGE, CONTROLNET, POSE_STRENGTH} & placeholders
    if pose_slots:
        if len(pose_slots) != 3:
            raise WorkflowError(
                f"{source}: a pose template needs {POSE_IMAGE}, {CONTROLNET} and {POSE_STRENGTH} together"
            )
        uses = _uses(template, POSE_IMAGE)
        if len(uses) != 1 or uses[0][1] != "image" or uses[0][0] not in loader_ids:
            raise WorkflowError(f"{source}: {POSE_IMAGE} must appear once, as the image of a {LOADER_NODE} node")
        # The skeleton has its own loader. Any other loader is the input image's, and is checked as one below.
        loader_ids = [node_id for node_id in loader_ids if node_id != uses[0][0]]
    return with_pose(_check_base_slots(template, source, placeholders, loader_ids, mask_loader_ids), bool(pose_slots))


def _check_base_slots(
    template: dict, source: str, placeholders: set[str], loader_ids: list[str], mask_loader_ids: list[str]
) -> str:
    """``txt2img``, ``img2img`` or ``inpaint``, from the input-image slots; *loader_ids* without a pose's loader."""
    if INIT_MASK in placeholders:
        if len(mask_loader_ids) != 1:
            raise WorkflowError(
                f"{source}: an inpainting template needs exactly one {MASK_LOADER_NODE} (found {len(mask_loader_ids)})"
            )
        if _uses(template, INIT_MASK) != [(mask_loader_ids[0], "mask")]:
            raise WorkflowError(f"{source}: {INIT_MASK} must appear once, as the mask of the {MASK_LOADER_NODE} node")
        if INIT_IMAGE not in placeholders:
            raise WorkflowError(f"{source} has {INIT_MASK} but no {INIT_IMAGE}: a mask needs an input image")
        _check_image_slots(template, source, placeholders, loader_ids)
        return "inpaint"
    if mask_loader_ids:
        raise WorkflowError(f"{source}: a {MASK_LOADER_NODE} node needs {INIT_MASK} as its mask")
    return "img2img" if _check_image_slots(template, source, placeholders, loader_ids) else "txt2img"


def _check_image_slots(template: dict, source: str, placeholders: set[str], loader_ids: list[str]) -> bool:
    """Whether the template renders from an input image, once its image slots are known to be sound."""
    uses = _uses(template, INIT_IMAGE)
    if INIT_IMAGE not in placeholders:
        if loader_ids:
            raise WorkflowError(f"{source}: a {LOADER_NODE} node needs {INIT_IMAGE} as its image")
        if DENOISE in placeholders:
            raise WorkflowError(f"{source} has a {DENOISE} slot but no {INIT_IMAGE}: it is not image-to-image")
        return False
    if len(loader_ids) != 1:
        raise WorkflowError(
            f"{source}: an image-to-image template needs exactly one {LOADER_NODE} (found {len(loader_ids)})"
        )
    if uses != [(loader_ids[0], "image")]:
        raise WorkflowError(f"{source}: {INIT_IMAGE} must appear once, as the image of the {LOADER_NODE} node")
    if DENOISE not in placeholders:
        raise WorkflowError(f"{source} is image-to-image but has no {DENOISE} slot")
    return True


_HAS = {
    "txt2img": f"has no {INIT_IMAGE}",
    "img2img": f"has {INIT_IMAGE} and no {INIT_MASK}",
    "inpaint": f"has {INIT_MASK}",
    "pose": f"has {POSE_IMAGE}",
    "img2img+pose": f"has {INIT_IMAGE} and {POSE_IMAGE}",
    "inpaint+pose": f"has {INIT_MASK} and {POSE_IMAGE}",
}
_SAYS = {
    "txt2img": "says neither +img2img, +inpaint nor +pose",
    "img2img": "says image-to-image (+img2img)",
    "inpaint": "says inpainting (+inpaint)",
    "pose": "says pose (+pose)",
    "img2img+pose": "says image-to-image with a pose (+img2img+pose)",
    "inpaint+pose": "says inpainting with a pose (+inpaint+pose)",
}


def load_workflow(path: str | Path, family: str | None = None) -> Workflow:
    """Load a template and refuse it if it could write anything before the verdict.

    Refused: any node that writes to disk (``SaveImage``, ``PreviewImage``, other ``Save*`` / ``*Preview*`` /
    ``*Export*`` / ``*Write*`` nodes), any node that loads an image other than :data:`LOADER_NODE`, no
    :data:`SAVE_NODE` or more than one, a template with no ``$positive`` slot, LoRA slots with a gap or a name without
    its weight, image-to-image slots that are not exactly one loader with ``$init_image`` and a ``$denoise``,
    inpainting slots that are not those plus exactly one mask loader with ``$init_mask``, and pose slots that are not
    exactly one loader with ``$pose_image``, a ``$controlnet`` and a ``$pose_strength``.
    """
    path = Path(path)
    try:
        template = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise WorkflowError(f"cannot read workflow {path}: {exc}") from exc
    return parse_workflow(template, str(path), name=path.stem, family=family)


def load_workflows(path: str | Path) -> WorkflowSet:
    """A single template for every checkpoint (*path* is a file), or the set in a directory.

    In a directory each ``*.json`` must be named ``<family>.json`` (no LoRA slots) or ``<family>+lora<N>.json``
    (exactly N), with ``+img2img`` at the end for an image-to-image template, ``+inpaint`` for an inpainting one and
    ``+pose`` for a pose one (and only for those), and every one must load: a misnamed or broken template refuses the whole set, not just
    itself.
    Other files are ignored, and so are hidden ones (``._flux.json``, which macOS leaves on a mounted volume).
    """
    path = Path(path)
    if not path.is_dir():
        return WorkflowSet((load_workflow(path),))
    found = []
    for file in sorted(path.glob("*.json")):
        if file.name.startswith("."):
            continue
        match = _SET_MEMBER.fullmatch(file.stem)
        if match is None:
            raise WorkflowError(
                f"{file}: a workflow in a directory is named <family>.json or <family>+lora<N>.json, with +img2img "
                "or +inpaint for an image-to-image or inpainting one, and +pose at the end for one with a pose"
            )
        workflow = load_workflow(file, family=match.group("family"))
        expected = int(match.group("loras") or 0)
        if workflow.lora_slots != expected:
            raise WorkflowError(f"{file} has {workflow.lora_slots} LoRA slot(s) but its name says {expected}")
        named = with_pose(match.group("mode") or "txt2img", match.group("pose") is not None)
        if workflow.mode != named:
            raise WorkflowError(f"{file} {_HAS[workflow.mode]} but its name {_SAYS[named]}")
        found.append(workflow)
    if not found:
        raise WorkflowError(f"{path} holds no workflow (*.json)")
    return WorkflowSet(tuple(sorted(found, key=lambda w: (w.family or "", MODES.index(w.mode), w.lora_slots))))


def clip_layer(clip_skip: int) -> int:
    """ComfyUI's ``stop_at_clip_layer`` for *clip_skip*, read as A1111 reads it for SDXL: 1 and 2 are both -2.

    SDXL conditions on the penultimate text-encoder layer, which is ComfyUI's own default. -1 would run the last
    layer, which SDXL never uses, and some checkpoints ship it as all NaN: the render then comes back blank.
    """
    return -max(clip_skip, 2)


# Every scalar placeholder and where a run's value for it comes from: the one list both a template's ``slots`` and
# :func:`render` go by.
_SCALAR_VALUES: dict[str, Callable[[RenderParams], object]] = {
    "$base_checkpoint": lambda p: p.checkpoint,
    "$vae": lambda p: p.vae,
    "$positive": lambda p: p.positive,
    "$negative": lambda p: p.negative,
    "$seed": lambda p: p.seed,
    "$steps": lambda p: p.sampling.steps,
    "$cfg": lambda p: p.sampling.cfg,
    "$guidance": lambda p: p.sampling.guidance,
    "$sampler": lambda p: p.sampling.sampler,
    "$scheduler": lambda p: p.sampling.scheduler,
    "$width": lambda p: p.sampling.width,
    "$height": lambda p: p.sampling.height,
    "$clip_skip": lambda p: clip_layer(p.sampling.clip_skip),
    INIT_IMAGE: lambda p: p.init_image,
    DENOISE: lambda p: p.denoise,
    INIT_MASK: lambda p: p.init_mask,
    POSE_IMAGE: lambda p: p.pose_image,
    CONTROLNET: lambda p: p.controlnet,
    POSE_STRENGTH: lambda p: p.pose_strength,
}


def _scalars(params: RenderParams) -> dict[str, object]:
    return {slot: value(params) for slot, value in _SCALAR_VALUES.items()}


def render(workflow: Workflow, params: RenderParams) -> dict:
    """The concrete graph for *params*.

    Raises :class:`WorkflowError` when a slot has no value, when the template's LoRA and VAE slots do not
    line up one-for-one with what was asked for, or when the run sets a value the template would ignore (a
    negative prompt, ``guidance``, a ``clip_skip`` above 2), so nothing is silently dropped while the record
    claims it was used.
    """
    scalars = _scalars(params)
    loras = {i: lora for i, lora in enumerate(params.loras, start=1)}
    seen: set[str] = set()
    seen_names: set[int] = set()
    seen_weights: set[int] = set()

    def resolve(value: object) -> object:
        if not isinstance(value, str) or not value.startswith("$"):
            return value
        if value in scalars:
            if scalars[value] is None:
                raise WorkflowError(f"the workflow uses {value} but this run has no value for it")
            seen.add(value)
            return scalars[value]
        match = _LORA.fullmatch(value)
        if match:
            index, is_weight = int(match.group(1) or 1), bool(match.group(2))
            lora = loras.get(index)
            if lora is None:
                raise WorkflowError(f"the workflow uses {value} but this run has {len(loras)} LoRA(s)")
            (seen_weights if is_weight else seen_names).add(index)
            return lora.weight if is_weight else lora.name
        return value  # an unknown "$..." string is a literal

    graph = copy.deepcopy(workflow.template)
    for node in graph.values():
        inputs = node.get("inputs", {})
        for key, value in inputs.items():
            inputs[key] = resolve(value)

    unused = []
    for index in loras:
        stem = "$lora" if index == 1 else f"$lora_{index}"
        if index not in seen_names:
            unused.append(stem)
        if index not in seen_weights:
            unused.append(f"{stem}_weight")
    if unused:
        raise WorkflowError(
            f"the workflow has no slot for {', '.join(unused)}: every LoRA needs a name and a weight slot"
        )
    if params.init_image is not None and INIT_IMAGE not in seen:
        raise WorkflowError(f"this run has an input image but the workflow has no {INIT_IMAGE} slot")
    if params.init_mask is not None and INIT_MASK not in seen:
        raise WorkflowError(f"this run has a mask but the workflow has no {INIT_MASK} slot")
    if params.pose_image is not None and POSE_IMAGE not in seen:
        raise WorkflowError(f"this run has a pose input but the workflow has no {POSE_IMAGE} slot")
    if params.denoise is not None and DENOISE not in seen:
        raise WorkflowError(f"this run sets denoise but the workflow has no {DENOISE} slot")
    if params.vae is not None and "$vae" not in seen:
        raise WorkflowError("this run sets a VAE but the workflow has no $vae slot")
    if params.negative.strip() and "$negative" not in seen:
        raise WorkflowError("this run has a negative prompt but the workflow has no $negative slot")
    if params.sampling.guidance is not None and "$guidance" not in seen:
        raise WorkflowError("this run sets guidance but the workflow has no $guidance slot")
    if clip_layer(params.sampling.clip_skip) != clip_layer(1) and "$clip_skip" not in seen:
        raise WorkflowError("this run sets clip_skip above 2 but the workflow has no $clip_skip slot")
    return graph
