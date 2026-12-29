"""Server and engine configuration from the ``ARGUS_DARKROOM_*`` variables declared in :mod:`argus_darkroom.declared`.

Each is read from the environment, then the suite file.

The URL of another service (SingGuard, NudeNet, ComfyUI, Ollama, curator, puppet) is found with ``argus_cortex.peers``:
darkroom's own variable first, then the suite-wide ``ARGUS_<PEER>_URL``, each from the environment and then the suite
file. A URL that is set but malformed is a :class:`ConfigError`, never "not configured": a typo must not turn a
check off.

No usable SingGuard URL is a :class:`GuardNotConfigured`. Nothing that generates or checks can be built then: the CLI
exits, and the server stays up as :class:`Unguarded`, which holds no backend URL at all and refuses every request that
would need the guard (``server.app.unguarded_app``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from argus_cortex.moderation import THINKING_MODES
from argus_cortex.moderation import policies as policy_table
from argus_cortex.peers import PeerRefused, peer_env, resolve_peer
from argus_cortex.server import env_flag
from argus_cortex.settings import Setting

from argus_darkroom import declared
from argus_darkroom.models import MinorExposedRule

# Safelight's origins, published (3000) and `make dev` (3097): read from them by default, and the only ones trusted to
# write unless others are named.
LOCAL_ORIGINS = tuple(f"http://{host}:{port}" for port in (3000, 3097) for host in ("localhost", "127.0.0.1"))
# Docker's name for the host, which a container on this machine calls darkroom by (argus-mint's compose default). Always
# answered: Docker sets it inside the container, and no public name can be it. A page served from it may write only if
# ARGUS_DARKROOM_TRUSTED_HOSTS lists it.
DOCKER_HOST = "host.docker.internal"


# How the minor-exposed rule places exposure (ARGUS_DARKROOM_MINOR_EXPOSED); the first is the default.
MINOR_EXPOSED_RULES: tuple[MinorExposedRule, ...] = ("frame", "overlap")


class ConfigError(ValueError):
    """The configuration cannot be run."""


# Where the SingGuard URL may come from, by name. Messages carry these and never a value: a URL can hold a credential.
GUARD_VARIABLES = (declared.SINGGUARD_URL.name, peer_env("singguard"))
GUARD_HINT = (
    f"Set {GUARD_VARIABLES[0]} or the suite-wide {GUARD_VARIABLES[1]}, in the environment (compose's .env) or the "
    "suite file, and restart: darkroom never runs unguarded"
)


class GuardNotConfigured(ConfigError):
    """No usable SingGuard URL: unset everywhere, ``off``, or malformed. Names the variables, never a value."""


def _validate(minor_exposed: str, thinking: str, policy: str, allow_nsfw: bool) -> None:
    if minor_exposed not in MINOR_EXPOSED_RULES:
        raise ConfigError(
            f"{declared.MINOR_EXPOSED.name} is {minor_exposed!r}: it must be one of {', '.join(MINOR_EXPOSED_RULES)}"
        )
    if thinking not in THINKING_MODES:
        raise ConfigError(f"{declared.THINKING.name} must be one of {', '.join(THINKING_MODES)}")
    try:
        policy_table.policy_text(policy)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    if policy_table.mode(policy) == "nsfw" and not allow_nsfw:
        raise ConfigError(
            f"{declared.POLICY.name} {policy!r} is NSFW: start with {declared.ALLOW_NSFW.name}=1 to enforce it"
        )


@dataclass(frozen=True)
class Unguarded:
    """What the server keeps when no SingGuard is configured: enough to answer ``/health`` and serve what was already
    released, and nothing an engine could be built from. It holds no backend URL, so nothing made from it can reach
    ComfyUI, Ollama, NudeNet or the age check."""

    problem: str  # what is wrong, in a few words: variable names only
    output_root: Path
    minor_exposed: MinorExposedRule
    policy: str
    thinking: str
    allow_nsfw: bool
    devmode: bool
    read_only: bool
    cors_origins: tuple[str, ...]
    trusted_hosts: tuple[str, ...] = ()

    @property
    def reason(self) -> str:
        """The whole message, for the log, a 503 body and the CLI: what is wrong and which variables to set."""
        return f"SingGuard is not configured: {self.problem}. {GUARD_HINT}"


@dataclass(frozen=True)
class Settings:
    singguard_url: str
    comfyui_url: str = "http://localhost:8188"
    comfyui_allowed_hosts: tuple[str, ...] = ()
    ollama_url: str = ""  # empty turns prompt expansion off
    ollama_model: str = ""
    nudenet_url: str = ""  # empty: SFW generation is unavailable
    age_url: str = ""  # curator's POST /faces?body=true; empty falls back to the in-process [age] extra
    # The suite-wide curator (ARGUS_CURATOR_URL), used for the age check only when age_url is empty and the in-process
    # extra cannot run: it can turn the check on, never replace an estimator that works.
    age_fallback_url: str = ""
    # argus-puppet, which reads a pose photo's keypoints and draws the skeleton; empty: pose input is unavailable
    puppet_url: str = ""
    # The ControlNet a pose input uses when the request names none: a file under the models root's controlnet/.
    pose_controlnet: str = ""
    # frame: any age estimate under 18 plus exposure anywhere; overlap: exposure placed on a young person's box
    minor_exposed: MinorExposedRule = "frame"
    policy: str = "default"
    thinking: str = "cascade"
    output_root: Path = Path("darkroom-output")
    models_root: Path | None = None
    # The checkpoint a form starts on: an exact name, or a folder under checkpoints/ for the first model in it.
    default_checkpoint: str = "sdxl"
    # A template file used for every checkpoint, or a directory of them chosen per request (workflow.load_workflows).
    workflow: Path | None = None
    allow_nsfw: bool = False
    devmode: bool = False
    read_only: bool = False  # refuse every write; /health reports it
    # The demo server (demo/run.py, fake backends). Set only there, never from the environment, so a client can tell
    # the demo from a server that renders on a GPU: a test that generates checks /health before it sends anything.
    demo: bool = False
    # Origins allowed to read and, if named, to write. ``*`` allows anonymous reads from anywhere, never writes.
    cors_origins: tuple[str, ...] = LOCAL_ORIGINS
    # The DNS names the server answers to, beside IP addresses, localhost and DOCKER_HOST. A page on one may write.
    trusted_hosts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.singguard_url.strip():
            raise GuardNotConfigured(f"{declared.SINGGUARD_URL.name} is empty: darkroom never runs unguarded")
        _validate(self.minor_exposed, self.thinking, self.policy, self.allow_nsfw)

    @property
    def expansion_enabled(self) -> bool:
        return bool(self.ollama_url.strip() and self.ollama_model.strip())

    @property
    def pose_available(self) -> bool:
        """A pose input needs argus-puppet to read the photo and draw the skeleton."""
        return bool(self.puppet_url.strip())

    @property
    def sfw_available(self) -> bool:
        """SFW output is gated on NudeNet, so without it no SFW request can be served."""
        return bool(self.nudenet_url.strip())

    @classmethod
    def from_env(cls) -> Settings:
        """Read the declared settings. Flags go through cortex's ``env_flag``: a mistyped value is a :class:`ConfigError`.

        Peer URLs go through ``argus_cortex.peers``: darkroom's variable, then ``ARGUS_<PEER>_URL``. A blank one
        falls through, ``off`` stops the lookup (the peer is not configured), and a malformed one is a
        :class:`ConfigError` that names the variable and never the value. No usable SingGuard URL is a
        :class:`GuardNotConfigured`.
        """
        found = cls.for_server()
        if isinstance(found, Unguarded):
            raise GuardNotConfigured(found.reason)
        return found

    @classmethod
    def for_server(cls) -> Settings | Unguarded:
        """:meth:`from_env` for the long-running server: with no usable SingGuard URL it returns an
        :class:`Unguarded`, so the server can stay up and say why it refuses. Every other configuration error still
        raises."""

        def get(setting: Setting) -> str:
            """The value, else its default, else "". Blank (``VAR=${VAR:-}`` in compose) is unset."""
            return setting.get() or ""

        def peer(name: str, setting: Setting) -> tuple[str, bool]:
            """The peer's URL ("" when not configured), and whether darkroom's own variable named it."""
            own = setting.name
            try:
                found = resolve_peer(name, own, default=setting.default)
            except PeerRefused as exc:
                raise ConfigError(str(exc)) from None  # names the variable only: a URL can carry a credential
            return (found.url, found.source.endswith(":" + own)) if found else ("", False)

        def flag(setting: Setting) -> bool:
            """cortex's ``env_flag``: a set but unrecognised value stops the start-up rather than reading as off."""
            try:
                return env_flag(setting)
            except ValueError as exc:
                raise ConfigError(str(exc)) from None

        allow_nsfw = flag(declared.ALLOW_NSFW)
        # No default: `off` and "nothing set" both leave it empty. A malformed one is not configured either, and is
        # never read as a URL.
        unguarded = ""
        try:
            singguard_url, _ = peer("singguard", declared.SINGGUARD_URL)
        except ConfigError as exc:
            singguard_url, unguarded = "", str(exc)
        if not singguard_url and not unguarded:
            unguarded = "no URL is set, or it is off"
        minor_exposed = get(declared.MINOR_EXPOSED)
        policy = get(declared.POLICY) or ("adult-granular" if allow_nsfw else "default")
        thinking = get(declared.THINKING)
        output_root = Path(get(declared.OUTPUT_ROOT))
        devmode = flag(declared.DEVMODE)
        read_only = flag(declared.READ_ONLY)
        cors_origins = tuple(o.strip() for o in get(declared.CORS_ORIGINS).split(",") if o.strip()) or LOCAL_ORIGINS
        named_hosts = (h.strip() for h in get(declared.TRUSTED_HOSTS).split(","))
        trusted_hosts = tuple(h for h in named_hosts if h)
        comfyui_url, _ = peer("comfyui", declared.COMFYUI_URL)
        if not comfyui_url:
            raise ConfigError(f"{declared.COMFYUI_URL.name} is off: darkroom renders through ComfyUI")
        comfyui_allowed_hosts = tuple(h.strip() for h in get(declared.COMFYUI_ALLOWED_HOSTS).split(",") if h.strip())
        nudenet_url = peer("nudenet", declared.NUDENET_URL)[0]
        ollama_url = peer("ollama", declared.OLLAMA_URL)[0]
        curator_url, own_age_url = peer("curator", declared.AGE_URL)
        puppet_url = peer("puppet", declared.PUPPET_URL)[0]
        if unguarded:
            # The rest was read so that a second mistake is reported now, not after the first is fixed. None of the
            # backend URLs is kept.
            _validate(minor_exposed, thinking, policy, allow_nsfw)
            return Unguarded(
                problem=unguarded,
                output_root=output_root,
                minor_exposed=minor_exposed,
                policy=policy,
                thinking=thinking,
                allow_nsfw=allow_nsfw,
                devmode=devmode,
                read_only=read_only,
                cors_origins=cors_origins,
                trusted_hosts=trusted_hosts,
            )
        return cls(
            singguard_url=singguard_url,
            comfyui_url=comfyui_url,
            comfyui_allowed_hosts=comfyui_allowed_hosts,
            ollama_url=ollama_url,
            ollama_model=get(declared.OLLAMA_MODEL),
            nudenet_url=nudenet_url,
            age_url=curator_url if own_age_url else "",
            age_fallback_url="" if own_age_url else curator_url,
            puppet_url=puppet_url,
            pose_controlnet=get(declared.POSE_CONTROLNET),
            minor_exposed=minor_exposed,
            policy=policy,
            thinking=thinking,
            output_root=output_root,
            models_root=Path(p) if (p := get(declared.MODELS_ROOT)) else None,
            default_checkpoint=get(declared.DEFAULT_CHECKPOINT),
            workflow=Path(p) if (p := get(declared.WORKFLOW)) else None,
            allow_nsfw=allow_nsfw,
            devmode=devmode,
            read_only=read_only,
            cors_origins=cors_origins,
            trusted_hosts=trusted_hosts,
        )
