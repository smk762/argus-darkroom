"""Every variable darkroom reads, declared once (cortex ADR-0010). ``.env.example`` is generated from :data:`SETTINGS`,
and CI fails when the two differ::

    python -m argus_cortex.settings --env-example argus_darkroom.declared:SETTINGS

Darkroom's own variables are ``ARGUS_DARKROOM_<NAME>``, read from the process environment, else the Argus suite file.
:mod:`argus_darkroom.config` turns them into ``Settings``. No name has an alias: the server always used these. The
short names compose's ``.env`` used (``SINGGUARD_URL``, ``READ_ONLY``, ...) never reached the process, and
``compose.yaml`` still falls back to them.

Also declared, so that ``.env.example`` documents them:

* the suite's own names, which argus-cortex reads for darkroom (``ARGUS_<PEER>_URL``, ``ARGUS_GPU_*``, ...);
* what only ``compose.yaml`` reads (``MODELS_ROOT``, ``DARKROOM_PUBLIC_URL``, ``SAFELIGHT_CONTEXT``).

Not declared: ``ARGUS_PEER`` and ``ARGUS_BUILD``, which describe one container and are set by what builds or runs it.
"""

from __future__ import annotations

from argus_cortex.peers import peer_env, peer_token_env
from argus_cortex.settings import Setting, service_env

_COMPOSE = "Read by compose.yaml only"
_GUARD = "Guards"
_BACKENDS = "Backends, reached by URL"
_POLICY = "Policy"
_FILES = "Models, workflows and records"
_SERVER = "Server"
_SUITE = "Shared by every Argus service: best kept in the suite file"
_GPU = "GPU leases (argus-iris)"


def _own(name: str, help: str, **kw) -> Setting:  # noqa: A002, ANN003 - Setting's own field names
    return Setting(service_env("darkroom", name), help, **kw)


# ── compose.yaml only ────────────────────────────────────────────────
COMPOSE_MODELS_ROOT = Setting(
    "MODELS_ROOT",
    "Required by compose: the host's ComfyUI models root (the folder that holds checkpoints/ and loras/), mounted\n"
    "read-only at /models. Use the directory ComfyUI actually lists: if it loads models via extra_model_paths.yaml,\n"
    "that folder, not models/.",
    example="/path/to/ComfyUI/models",
    section=_COMPOSE,
)
COMPOSE_PUBLIC_URL = Setting(
    "DARKROOM_PUBLIC_URL",
    "Where the browser reaches darkroom. Baked into the safelight image when it is built. compose.yaml publishes\n"
    "darkroom on 127.0.0.1:8106 and safelight on 127.0.0.1:3000, and no variable moves that bind: darkroom is not\n"
    "for public hosting.",
    default="http://localhost:8106",
    section=_COMPOSE,
)
COMPOSE_SAFELIGHT_CONTEXT = Setting(
    "SAFELIGHT_CONTEXT",
    "Safelight's repo, as a build context, until it publishes an image. Unset: the argus-safelight checkout beside\n"
    "this one.",
    section=_COMPOSE,
)

# ── Guards ───────────────────────────────────────────────────────────
SINGGUARD_URL = _own(
    "SINGGUARD_URL",
    "Required, here or as ARGUS_SINGGUARD_URL: SingGuard (argus-retina's /api/guard/check). Darkroom never runs\n"
    "unguarded: without a SingGuard URL (or with `off`, or one that is not a URL) the server starts closed. Every\n"
    "generation and check answers 503 and GET /health says which variable to set.",
    example="http://host.docker.internal:8134",
    section=_GUARD,
)
NUDENET_URL = _own(
    "NUDENET_URL",
    "NudeNet. Unset: ARGUS_NUDENET_URL. Neither: SFW generation is refused, since every SFW output would be omitted.\n"
    "Point it at the suite's shared 640m server (argus-cortex#79) once it is up. Each record names the detector that\n"
    "scored it (guard.nudenet.detector), since 640m and 320n score the same image differently.",
    example="http://host.docker.internal:8130",
    section=_GUARD,
)
AGE_URL = _own(
    "AGE_URL",
    "Curator's POST /faces?body=true (InsightFace + MiVOLO, body crop and unmatched people). Unset: the in-process\n"
    "[age] extra and, where that cannot run (the image has none), ARGUS_CURATOR_URL. Its token is\n"
    "ARGUS_CURATOR_API_TOKEN, below.",
    example="http://host.docker.internal:8101",
    section=_GUARD,
)
MINOR_EXPOSED = _own(
    "MINOR_EXPOSED",
    "How the minor-exposed rule places exposure: frame (any age estimate under 18 plus exposure anywhere) | overlap\n"
    "(exposure on a young person's box, or on no box). Anything else refuses to start.",
    default="frame",
    section=_GUARD,
)

# ── Backends ─────────────────────────────────────────────────────────
COMFYUI_URL = _own(
    "COMFYUI_URL",
    "ComfyUI, which renders. Unset: ARGUS_COMFYUI_URL, then the default (in compose, port 8188 on the host).\n"
    "For every URL here: blank falls through to the suite-wide name, `off` keeps the backend unconfigured whatever\n"
    "the suite says, and a value that is not an absolute http(s) URL stops darkroom starting (for SingGuard, starts\n"
    "it closed): a typo never turns a check off.",
    default="http://localhost:8188",
    example="http://host.docker.internal:8188",
    section=_BACKENDS,
)
COMFYUI_ALLOWED_HOSTS = _own(
    "COMFYUI_ALLOWED_HOSTS",
    "Extra ComfyUI hosts (host, host:port or http(s)://host[:port], comma separated) that a GPU broker lease may\n"
    "send renders to, in addition to the configured COMFYUI_URL's host. Any other lease URL is refused and not\n"
    "persisted.",
    example="gpu-node-2.lan:8188,http://10.0.0.12:8188",
    section=_BACKENDS,
)
OLLAMA_URL = _own(
    "OLLAMA_URL",
    "Prompt expansion: needs a URL (unset: ARGUS_OLLAMA_URL) and a model.",
    example="http://host.docker.internal:11434",
    section=_BACKENDS,
)
OLLAMA_MODEL = _own("OLLAMA_MODEL", "The Ollama model that expands prompts. Unset: no expansion.", section=_BACKENDS)
PUPPET_URL = _own(
    "PUPPET_URL",
    "Pose input (a request's `pose`): argus-puppet reads the checked photo's keypoints and draws the skeleton a pose\n"
    "ControlNet renders from. Unset: ARGUS_PUPPET_URL. Neither: a request with a pose is refused.",
    example="http://host.docker.internal:8220",
    section=_BACKENDS,
)
POSE_CONTROLNET = _own(
    "POSE_CONTROLNET",
    "The ControlNet a pose input uses when the request names none: a file under the models root's controlnet/.",
    section=_BACKENDS,
)

# ── Policy ───────────────────────────────────────────────────────────
ALLOW_NSFW = _own(
    "ALLOW_NSFW",
    "1 lets an NSFW policy enforce (and makes adult-granular the default). Unset or 0: SFW only. A mistyped value\n"
    "refuses to start.",
    default="0",
    section=_POLICY,
)
POLICY = _own(
    "POLICY",
    "The enforcing policy when a request names none. Unset: default, or adult-granular with ALLOW_NSFW.",
    example="default",
    section=_POLICY,
)
THINKING = _own(
    "THINKING", "How SingGuard reasons: cascade | fast | fast-slow | slow.", default="cascade", section=_POLICY
)

# ── Files ────────────────────────────────────────────────────────────
MODELS_ROOT = _own(
    "MODELS_ROOT",
    "ComfyUI's models folder as darkroom sees it: checkpoints, LoRAs, VAEs and ControlNets are listed and hashed\n"
    "from it. The image sets /models; compose does not pass this through (set MODELS_ROOT, above).",
    example="/path/to/ComfyUI/models",
    section=_FILES,
)
DEFAULT_CHECKPOINT = _own(
    "DEFAULT_CHECKPOINT",
    "The checkpoint a form starts on: an exact name, or a folder under checkpoints/ for the first model in it.",
    default="sdxl",
    section=_FILES,
)
WORKFLOW = _own(
    "WORKFLOW",
    "A workflow template used for every checkpoint, or a directory of them chosen per request. The image sets\n"
    "/app/examples/workflows; compose does not pass this through.",
    example="examples/workflows",
    section=_FILES,
)
OUTPUT_ROOT = _own(
    "OUTPUT_ROOT",
    "Where records and images go. The image sets /data; compose does not pass this through.",
    default="darkroom-output",
    section=_FILES,
)

# ── Server ───────────────────────────────────────────────────────────
READ_ONLY = _own(
    "READ_ONLY",
    "1 refuses every write: generation, pre-flight and record changes. Records stay readable. A mistyped value\n"
    "refuses to start.",
    default="0",
    section=_SERVER,
)
CORS_ORIGINS = _own(
    "CORS_ORIGINS",
    "Origins of the UI allowed to read and write, comma separated: safelight's address as the browser sees it. `*`\n"
    "allows reads only. Unset: localhost and 127.0.0.1 on ports 3000 and 3097 (in compose, port 3000 only).",
    example="http://localhost:3000,http://127.0.0.1:3000",
    section=_SERVER,
)
TRUSTED_HOSTS = _own(
    "TRUSTED_HOSTS",
    "DNS names callers reach darkroom by, comma separated, without a port: a LAN host name, a reverse proxy's name, the\n"
    "container's name on a shared Docker network. IP addresses, localhost and host.docker.internal always work. A\n"
    "request under any other name gets a 403, so that a web page cannot read darkroom through a name it controls. A page\n"
    "served from darkroom's own address under a listed name may also write: list only names you control.",
    example="darkroom,gpu-box.lan",
    section=_SERVER,
)
DEVMODE = _own(
    "DEVMODE",
    "1 adds POST /purge and the purge button in safelight: it deletes every record and image. Leave it off. The write\n"
    "routes have no authentication, so this is a purge switch for a process only you can reach.",
    default="0",
    section=_SERVER,
)

# ── Suite-wide names, read through argus-cortex ──────────────────────
SUITE_URLS = tuple(
    Setting(
        peer_env(peer), f"{what} for every service on this host; {service_env('darkroom', own)} wins.", section=_SUITE
    )
    for peer, own, what in (
        ("singguard", "SINGGUARD_URL", "SingGuard"),
        ("nudenet", "NUDENET_URL", "NudeNet"),
        ("comfyui", "COMFYUI_URL", "ComfyUI"),
        ("ollama", "OLLAMA_URL", "Ollama"),
        ("puppet", "PUPPET_URL", "argus-puppet"),
    )
)
CURATOR_URL = Setting(
    peer_env("curator"),
    "Curator, the last fallback for the age check: after ARGUS_DARKROOM_AGE_URL and the in-process extra. Compose\n"
    "does not pass it through: set it in the suite file.",
    section=_SUITE,
)
CURATOR_API_TOKEN = Setting(
    peer_token_env("curator"),
    "Curator's service token (argus-cortex ADR-0012). POST /faces is a write route on curator: with its token set, a\n"
    "post without it is refused (401), and the age check is skipped for that image. For compose set it in\n"
    "/etc/argus/suite.env (compose does not pass it through, so it stays out of `docker inspect`); for a run on the\n"
    "host, in ~/.config/argus/suite.env or the shell. Unset sends no token.",
    secret=True,
    section=_SUITE,
)
PLAIN_HTTP_KEY_HOSTS = Setting(
    "ARGUS_PLAIN_HTTP_KEY_HOSTS",
    "Hosts (host or host:port, comma separated) that may receive a token over plain http. A token for any other\n"
    "http:// host that is not loopback is kept back, with a warning naming the host. An age URL on\n"
    "http://host.docker.internal needs it listed for the curator token to be sent; so does an ARGUS_GPU_BROKER_URL by\n"
    "IP for the broker token. https:// URLs need nothing here.",
    example="host.docker.internal",
    section=_SUITE,
)

# ── GPU leases ───────────────────────────────────────────────────────
GPU_BROKER_URL = Setting(
    "ARGUS_GPU_BROKER_URL",
    "Set, argus-iris (the suite's GPU broker) grants a lease for each render and each prompt expansion, queues them by\n"
    "priority and may send the work to another node's ComfyUI or Ollama. A second generation then waits in iris's\n"
    "queue instead of getting a 409. Darkroom registers its gpu-tenant.yaml (in the image at /app/gpu-tenant.yaml) at\n"
    "startup. Unset is no gating. Where iris listens, by IP, e.g. http://<GPU_BROKER_HOST>:8120: the container does\n"
    "not resolve LAN host names.",
    section=_GPU,
)
GPU_BROKER_TOKEN = Setting(
    "ARGUS_GPU_BROKER_TOKEN",
    "The suite's shared caller token (Authorization: Bearer). For compose set it in /etc/argus/suite.env (compose does\n"
    "not pass it through, so it stays out of `docker inspect`); for a run on the host, in ~/.config/argus/suite.env or\n"
    "the shell.",
    secret=True,
    section=_GPU,
)
GPU_LEASE_TIMEOUT_S = Setting(
    "ARGUS_GPU_LEASE_TIMEOUT_S",
    "How long a generation waits for its lease before it fails, in seconds.",
    default="300",
    section=_GPU,
)

SETTINGS = (
    COMPOSE_MODELS_ROOT,
    COMPOSE_PUBLIC_URL,
    COMPOSE_SAFELIGHT_CONTEXT,
    SINGGUARD_URL,
    NUDENET_URL,
    AGE_URL,
    MINOR_EXPOSED,
    COMFYUI_URL,
    COMFYUI_ALLOWED_HOSTS,
    OLLAMA_URL,
    OLLAMA_MODEL,
    PUPPET_URL,
    POSE_CONTROLNET,
    ALLOW_NSFW,
    POLICY,
    THINKING,
    MODELS_ROOT,
    DEFAULT_CHECKPOINT,
    WORKFLOW,
    OUTPUT_ROOT,
    READ_ONLY,
    CORS_ORIGINS,
    TRUSTED_HOSTS,
    DEVMODE,
    *SUITE_URLS,
    CURATOR_URL,
    CURATOR_API_TOKEN,
    PLAIN_HTTP_KEY_HOSTS,
    GPU_BROKER_URL,
    GPU_BROKER_TOKEN,
    GPU_LEASE_TIMEOUT_S,
)
