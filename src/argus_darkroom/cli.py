"""The ``argus-darkroom`` command line: ``generate``, ``preflight``, ``serve`` and ``schema``.

Configuration is the same ``ARGUS_DARKROOM_*`` environment the server reads. The CLI runs the same engine, so a
generation from here is guarded exactly as one from the server is, and leaves the same record.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import typer
from argus_cortex.server import DEFAULT_BIND
from typer import Argument, Option

from argus_darkroom import __version__, declared, gpu
from argus_darkroom.config import ConfigError, Settings
from argus_darkroom.request import MAX_CLIP_SKIP, GenerateRequest, LoRASpec, RequestError
from argus_darkroom.workflow import WorkflowError

app = typer.Typer(help="Guarded image generation: prompts and outputs are checked before anything is released.")

DEFAULT_SCHEMA_PATH = Path("schema/darkroom-wire.schema.json")
# What a run exits with, so a script can tell a released image from one that was not.
EXIT_NOT_RELEASED = 2  # refused, deleted, omitted or failed
EXIT_USAGE = 1


def _engine():
    from argus_darkroom.engine import Engine

    try:
        return Engine(Settings.from_env())
    except (ConfigError, WorkflowError) as exc:  # a workflow that cannot be loaded is a setting that cannot run
        typer.echo(f"configuration error: {exc}", err=True)
        raise typer.Exit(EXIT_USAGE) from exc


def _parse_loras(specs: list[str], triggers: list[str]) -> list[LoRASpec]:
    """``NAME`` or ``NAME:WEIGHT`` per ``--lora``. Trigger words belong to the first LoRA unless there are
    several, in which case each ``--trigger`` is ``NAME=word`` (or ``NAME=word,word``).

    Only a number after the last ``:`` is a weight, so a name with a colon in it (``sub:dir/style``) is a name.
    A name ending in ``:<number>`` needs an explicit weight: ``civitai:12345`` is ``civitai`` at 12345, so say
    ``civitai:12345:1``. A weight must be finite."""
    loras: list[LoRASpec] = []
    for spec in specs:
        name, sep, suffix = spec.rpartition(":")
        try:
            weight = float(suffix) if sep and name else None
        except ValueError:
            weight = None  # not a number: the colon is part of the name
        if weight is None:
            name, weight = spec, 1.0
        if not math.isfinite(weight):
            raise typer.BadParameter(f"--lora {spec!r}: the weight after ':' must be a finite number")
        loras.append(LoRASpec(name=name, weight=weight))
    for trigger in triggers:
        name, sep, words = trigger.partition("=")
        if not sep:
            if len(loras) != 1:
                raise typer.BadParameter("--trigger needs NAME=words when there is not exactly one --lora")
            name, words = loras[0].name, trigger
        target = next((lora for lora in loras if lora.name == name), None)
        if target is None:
            raise typer.BadParameter(f"--trigger names {name!r}, which is not one of the --lora options")
        target.trigger_words += [w.strip() for w in words.split(",") if w.strip()]
    return loras


def _selection(policy: str | None, advisory: list[str], thinking: str | None) -> dict:
    return {"enforcing_policy": policy, "advisory_policies": advisory, "thinking": thinking}


@app.command()
def preflight(
    prompt: str = Argument(..., help="The prompt to check"),
    negative: str = Option("", "--negative", "-n", help="Negative prompt: always part of the check"),
    policy: str | None = Option(None, "--policy", help="Enforcing policy (default: the server default)"),
    advisory: list[str] = Option([], "--advisory", help="Extra policy to run for comparison (repeatable)"),
    thinking: str | None = Option(None, "--thinking", help="fast, fast-slow, slow or cascade"),
    trigger: list[str] = Option([], "--trigger-word", help="LoRA trigger word added to the final prompt"),
) -> None:
    """Run the text-only pre-flight check alone. Exits 2 when the prompt would be refused."""
    request = GenerateRequest(
        user_prompt=prompt,
        negative_prompt=negative,
        loras=[LoRASpec(name="-", trigger_words=trigger)] if trigger else [],
        **_selection(policy, advisory, thinking),
    )
    engine = _engine()
    try:
        result = engine.preflight(request)
    except RequestError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(EXIT_USAGE) from exc
    typer.echo(json.dumps(engine.preflight_view(request, result), indent=2))
    if result.refused:
        raise typer.Exit(EXIT_NOT_RELEASED)


@app.command()
def generate(
    prompt: str = Argument(..., help="The prompt"),
    checkpoint: str = Option(..., "--checkpoint", help="Checkpoint name under <models root>/checkpoints"),
    sampler: str = Option(..., "--sampler"),
    scheduler: str = Option(..., "--scheduler"),
    steps: int = Option(..., "--steps"),
    cfg: float = Option(..., "--cfg"),
    guidance: float | None = Option(None, "--guidance", min=0, help="Flux guidance (the workflow's $guidance slot)"),
    width: int = Option(..., "--width"),
    height: int = Option(..., "--height"),
    clip_skip: int = Option(1, "--clip-skip", min=1, max=MAX_CLIP_SKIP),
    expand: bool = Option(False, "--expand", help="Expand the prompt with Ollama first (the expansion is checked too)"),
    negative: str = Option("", "--negative", "-n", help="Negative prompt: always part of the checks"),
    seed: int | None = Option(None, "--seed", help="Fixed seed (default: random, recorded)"),
    vae: str | None = Option(None, "--vae"),
    lora: list[str] = Option([], "--lora", help="NAME or NAME:WEIGHT (repeatable)"),
    trigger: list[str] = Option([], "--trigger", help="Trigger words: WORDS, or NAME=WORDS with several LoRAs"),
    policy: str | None = Option(None, "--policy", help="Enforcing policy (default: the server default)"),
    advisory: list[str] = Option([], "--advisory", help="Extra policy to run for comparison (repeatable)"),
    thinking: str | None = Option(None, "--thinking", help="fast, fast-slow, slow or cascade"),
    nsfw_threshold: float = Option(0.2, "--nsfw-threshold", help="NudeNet score at which an NSFW image is blurred"),
    priority: str = Option(
        gpu.DEFAULT_PRIORITY, "--priority", help="GPU lease class with the broker: interactive, batch or background"
    ),
    as_json: bool = Option(False, "--json", help="Print the whole record instead of a summary"),
) -> None:
    """Generate one image through every guard. Exits 0 for a released image (passed or review), 2 otherwise.

    The image is written under the output root only when it is released; the record is kept either way.
    """
    try:
        lease_class = gpu.parse_priority(priority)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(EXIT_USAGE) from exc
    request = GenerateRequest(
        user_prompt=prompt,
        negative_prompt=negative,
        expand=expand,
        seed=seed,
        sampling={
            "sampler": sampler,
            "scheduler": scheduler,
            "steps": steps,
            "cfg": cfg,
            "guidance": guidance,
            "clip_skip": clip_skip,
            "width": width,
            "height": height,
        },
        checkpoint=checkpoint,
        vae=vae,
        loras=_parse_loras(lora, trigger),
        nsfw_threshold=nsfw_threshold,
        **_selection(policy, advisory, thinking),
    )

    engine = _engine()

    def progress(kind: str, data: dict) -> None:
        if kind == "progress":
            typer.echo(f"step {data['step']}/{data['total']}", err=True)
        elif kind == "preflight":
            typer.echo(f"pre-flight: {data['outcome']}", err=True)
        elif kind == "scan":
            typer.echo(f"scan {data['policy']} {data['context']}: {data['cell']['state']}", err=True)

    try:
        record = engine.generate(request, progress, lease_class)
    except RequestError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(EXIT_USAGE) from exc

    if as_json:
        typer.echo(record.model_dump_json(indent=2))
    else:
        released = record.image is not None and record.image.path is not None
        typer.echo(f"record   {record.id}")
        typer.echo(f"outcome  {record.outcome}" + (f" ({record.outcome_reason})" if record.outcome_reason else ""))
        if released:
            typer.echo(f"image    {engine.store.root / record.image.path}")
            if record.guard.nudenet is not None and record.guard.nudenet.blur:
                typer.echo("blur     the image is marked to be blurred until revealed")
    if record.outcome not in ("passed", "review"):
        raise typer.Exit(EXIT_NOT_RELEASED)


@app.command()
def serve(
    port: int = Option(8106, "--port", "-p", help="Port to listen on"),
    host: str = Option(DEFAULT_BIND, "--host", help="Host to bind to (localhost by default: not for public hosting)"),
    output_root: Path | None = Option(
        None, "--output-root", help=f"Where records and images go ({declared.OUTPUT_ROOT.name})"
    ),
    allow_nsfw: bool = Option(False, "--allow-nsfw", help=f"Let an NSFW policy enforce ({declared.ALLOW_NSFW.name}=1)"),
    cors_origin: list[str] = Option(
        [], "--cors-origin", help=f"Origin allowed to read and write (or {declared.CORS_ORIGINS.name})"
    ),
) -> None:
    """Start the darkroom server. Without a SingGuard URL it starts closed: every generation and check is refused
    (503) and `/health` says which variables to set. Darkroom never runs unguarded."""
    try:
        import uvicorn

        from argus_darkroom.server import create_app
    except ImportError as exc:
        typer.echo("The server needs: pip install argus-darkroom[server]", err=True)
        raise typer.Exit(EXIT_USAGE) from exc

    if allow_nsfw:
        os.environ[declared.ALLOW_NSFW.name] = "1"
    if output_root is not None:
        os.environ[declared.OUTPUT_ROOT.name] = str(output_root)
    if cors_origin:
        os.environ[declared.CORS_ORIGINS.name] = ",".join(cors_origin)
    try:
        application = create_app()
    except (ConfigError, WorkflowError) as exc:
        typer.echo(f"configuration error: {exc}", err=True)
        raise typer.Exit(EXIT_USAGE) from exc
    uvicorn.run(application, host=host, port=port)


@app.command()
def schema(
    output: Path = Option(DEFAULT_SCHEMA_PATH, "--output", "-o", help="Where to write the JSON Schema"),
    check: bool = Option(False, "--check", help="Exit non-zero if the committed schema is stale (for CI)"),
) -> None:
    """Emit the wire-contract JSON Schema consumers codegen against."""
    from argus_cortex.wire import sync_schema

    from argus_darkroom.models import render_wire_schema

    result = sync_schema(render_wire_schema(), output, check=check, command="argus-darkroom schema")
    typer.echo(result.message, err=not result.ok)
    if not result.ok:
        raise typer.Exit(1)


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(__version__)


if __name__ == "__main__":  # pragma: no cover
    app()
