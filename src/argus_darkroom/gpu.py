"""GPU leases from the suite's broker (argus-iris), through argus-cortex's coordinator.

Darkroom runs no model on a GPU itself: ComfyUI renders and Ollama expands. Each of those calls holds a lease, so the
broker can queue it by priority, place it on a node and make room first:

* one per render on ``comfyui`` (kind ``generate``), and one per depth map (kind ``depth``);
* one per prompt expansion on ``ollama:<model>`` (kind ``expand``).

A grant's ``base_url`` is where to send the work; ``None`` means darkroom's own configured URL. Leases are never
nested, so a local ``flock`` fallback cannot deadlock against itself.

The coordinator comes from the host-wide ``ARGUS_GPU_*`` environment (:func:`argus_cortex.gpu.coordinator_from_env`):
``ARGUS_GPU_BROKER_URL`` (and ``ARGUS_GPU_BROKER_TOKEN``) select the broker, whose tenant and kind defaults come from
``gpu-tenant.yaml`` (found in the working directory or ``/app``); unset is ``none``, no gating. The broker falls back
to ``ARGUS_GPU_BROKER_FALLBACK`` (``lease`` by default) when iris cannot be reached. The server registers the manifest
at startup (:func:`argus_cortex.gpu.aregistered` in its lifespan).

The figures below are the ones declared in ``gpu-tenant.yaml``; ``tests/test_gpu.py`` keeps the two in step. The broker
uses its learned p95 per kind when that is larger.

**A lease failure is not an OOM.** :class:`~argus_cortex.gpu.GpuLeaseRefused`,
:class:`~argus_cortex.gpu.GpuLeaseTimeout` and :class:`~argus_cortex.gpu_broker.BrokerError` become a ``failed``
record with the broker's reason. Nothing retries them.
"""

from __future__ import annotations

from argus_cortex import gpu as cortex_gpu
from argus_cortex import settings
from argus_cortex.gpu import LEASE_ERRORS, Footprint, GpuCoordinator, coordinator_from_env
from argus_cortex.gpu_wire import PRIORITY_CLASSES, PriorityClass

from argus_darkroom import declared
from argus_darkroom.redact import redact_token

__all__ = [
    "DEFAULT_PRIORITY",
    "DEPTH",
    "EXPAND",
    "GENERATE",
    "LEASE_ERRORS",
    "MAX_IN_FLIGHT",
    "PRIORITY_HEADER",
    "TARGET_COMFYUI",
    "TENANT",
    "Footprint",
    "default_coordinator",
    "lease_failure",
    "ollama_target",
    "parse_priority",
    "queues",
]

TENANT = "argus-darkroom"
TARGET_COMFYUI = "comfyui"
PRIORITY_HEADER = "X-Argus-Priority"
DEFAULT_PRIORITY: PriorityClass = "interactive"
# Darkroom's work is never realtime: a caller asking for it gets interactive, the highest class darkroom leases at.
_CLAMP: dict[str, PriorityClass] = {"realtime": "interactive"}
# Generations allowed in flight at once when the broker queues them. Past this a new one is still a 409.
MAX_IN_FLIGHT = 8

# Darkroom cannot stop a render part way, so nothing here is preemptible (gpu-tenant.yaml says the same).
# An SDXL checkpoint in ComfyUI, and its latents.
GENERATE = Footprint("generate", vram_mb=9000, model_mb=6500, preemptible=False)
# Depth Anything V2 Small.
DEPTH = Footprint("depth", vram_mb=1500, model_mb=500, preemptible=False)
# An 8B model in Ollama, and its KV cache.
EXPAND = Footprint("expand", vram_mb=6000, model_mb=5200, preemptible=False)


def ollama_target(model: str) -> str:
    return f"ollama:{model.strip()}"


def parse_priority(raw: str | None) -> PriorityClass:
    """The priority class a caller asked for (``X-Argus-Priority``); :data:`DEFAULT_PRIORITY` when it asked for none.

    Raises :class:`ValueError` for a name that is not a class.
    """
    value = (raw or "").strip().lower()
    if not value:
        return DEFAULT_PRIORITY
    if value not in PRIORITY_CLASSES:
        raise ValueError(f"{PRIORITY_HEADER} must be one of {', '.join(PRIORITY_CLASSES)}, not {raw!r}")
    return _CLAMP.get(value, value)  # type: ignore[return-value]


def default_coordinator() -> GpuCoordinator:
    return coordinator_from_env()


def queues(coordinator: GpuCoordinator) -> bool:
    """Whether *coordinator* queues work itself, so the server may hold several generations waiting on it."""
    return coordinator.name == "broker"


def lease_failure(exc: Exception) -> str:
    """cortex's message for a lease that was not granted, without the broker's token.

    cortex puts the start of the broker's reply in a :class:`BrokerError`, and the reply may repeat the token.
    """
    return redact_token(cortex_gpu.lease_failure(exc), settings.get(declared.GPU_BROKER_TOKEN.name))
