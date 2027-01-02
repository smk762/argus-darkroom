# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security

- `ARGUS_DARKROOM_READ_ONLY` in the suite settings file now works under compose. `compose.yaml` passed `0` when it was
  unset, and that won over the file. **A host whose `/etc/argus/suite.env` already sets it to `1` becomes read-only when
  it takes this `compose.yaml`, but only if its `.env` sets neither `ARGUS_DARKROOM_READ_ONLY` nor the old `READ_ONLY`**;
  a mistyped value in the file then stops the start. To keep such a host writable, set `ARGUS_DARKROOM_READ_ONLY=0` in
  `.env`. **A `.env` copied from `.env.example` in 0.5.0 or earlier has `READ_ONLY=0`, which still wins over the suite
  file, so that host stays writable.** Remove that line or leave its value blank to let the suite file decide.
- A request whose `Host` is a DNS name darkroom does not know is refused with a 403, reads included, so a web page cannot
  read your images by pointing a name of its own at your machine (DNS rebinding). **If anything reaches darkroom by a
  name** (a LAN host name, a reverse proxy, a container name on a shared Docker network), **list the name in
  `ARGUS_DARKROOM_TRUSTED_HOSTS` when you upgrade.** IP addresses, `localhost` and `host.docker.internal` need nothing.
- A request body over 68 MiB is refused with a 413 instead of being read into memory.
- Compose no longer passes `ARGUS_GPU_BROKER_TOKEN` to the container, where `docker inspect` showed it. **If you set it
  in `.env`, move it to `/etc/argus/suite.env`** (`root:argus`, mode 640) before you upgrade: without it a broker that
  needs a token refuses every lease, and **every render fails**.
- A GPU broker that repeats the token in a refusal no longer gets it into the record or the SSE stream.

### Changed

- A redirect from ComfyUI, Ollama or curator is no longer followed. If one of them sits behind a proxy that redirects
  (`http` to `https`, say), set its URL to the final address.
- argus-puppet's answers are read with `argus_cortex.pose_wire`, which is stricter: one that breaks puppet's contract
  fails the pose input, or is noted on the pose check, instead of being read in part.
- The docs and `.env.example` name argus-retina (`:8134`) as the SingGuard server. A URL you have already set is not
  affected.

## [0.6.0] - 2026-12-27

### Security

- Compose no longer passes `ARGUS_CURATOR_API_TOKEN` to the container, where `docker inspect` showed it. **If you set it
  in `.env`, move it to `/etc/argus/suite.env`** (`root:argus`, mode 640) before you upgrade: without it a curator that
  needs a token refuses the request, and **the age check is skipped**.
- An error reply from the age server that repeats the token is redacted before it is cut to length. The cut could
  leave the start of the token in the message.

### Changed

- Records, images and depth maps are written with mode 600, readable by the server's user only (uid 10001 in the
  image). A host user or another container that read them from the output directory now needs that uid, or root.
- Every variable darkroom reads is declared in `argus_darkroom.declared`, and `.env.example` is generated from it
  (argus-cortex ADR-0010, argus-cortex#409); CI fails when the two differ. The server's variables keep their
  `ARGUS_DARKROOM_*` names. In compose's `.env` those names now work too and win over the short ones (`SINGGUARD_URL`,
  `NUDENET_URL`, `READ_ONLY`, ...), which are still read, so an existing `.env` needs no renaming. `ARGUS_DARKROOM_*`
  variables exported in the shell that runs `docker compose` now reach the container as well.
- `.env.example` is all comments: a copy sets nothing until a line is uncommented. It used to set `SINGGUARD_URL` and
  `AGE_URL` to ports on the host, so a new setup must set `ARGUS_DARKROOM_SINGGUARD_URL` or it starts closed, and
  `ARGUS_DARKROOM_AGE_URL` (or the suite-wide `ARGUS_CURATOR_URL`) or it runs with no age check.
- Every `ARGUS_DARKROOM_*` setting can be set in the suite file, where only the backend URLs and the three flags could
  be. The environment still wins, and a value that is refused there is refused in the file.
- Compose passes `ARGUS_DARKROOM_POLICY` to the container.
- CI calls argus-ci v1.5.0 and runs the tests in four processes (`test-workers: 4`), so a PR waits less for them.
- Compose mounts the suite settings directory `/etc/argus` read-only and joins gid 8120, so the container reads
  `/etc/argus/suite.env` (`root:argus`, mode 640). The old opt-in single-file mount is gone; `compose.suite.yaml`
  remains only as a compatibility overlay (argus-darkroom#90, argus-cortex#209).
- Requires argus-cortex 0.23 (`>=0.23.0,<0.24`; was 0.20) and, for the `age` extra, argus-curator 0.28 (was 0.26). A
  set but unrecognised `ALLOW_NSFW`, `DEVMODE` or `READ_ONLY` (`=enabled`) is now a configuration error that stops
  the start, naming the variable, where it used to warn and read as off. Model-file and depth-map hashes use
  `argus_cortex.hashing` in place of local copies. CI calls argus-ci v1.4.0; its new rules' existing hits are in
  `.suite-rules-baseline.json`.
- Python 3.11 is dropped (#133): 3.12 is the minimum, CI and the release install check run 3.12 and 3.13, and the
  image builds on `python:3.13-slim`.

## [0.5.0] - 2026-12-18

### Added

- Property tests (#128, [Hypothesis](https://hypothesis.readthedocs.io/), a dev dependency): the outcome table against
  a model of it for any policies, score, age record and minor rule; curator's age reply; the prompt, its frame and the
  expansion; capped HTTP reads; record ids; and a state machine over the record store. CI runs a fixed set of examples,
  a local run new ones, and `HYPOTHESIS_PROFILE=deep` a long hunt. Their rows are in `INVARIANTS.md`.

### Fixed

- **Outcome: a NudeNet score that is not a finite number is no score.** `decide` and `minor_exposed` now read NaN or
  an infinity exactly like a missing score (`None`): under an SFW policy the image is omitted (`sfw-unchecked`), under
  an NSFW policy it is blurred, and the minor-exposed rule does not fire on it (it rests on SingGuard, as with no
  NudeNet answer). Before, NaN compared false against both the SFW floor and the blur threshold, so it was read as a
  low score. argus-cortex's NudeNet client already drops such scores, so no run through it changes.
- A LoRA trigger word made only of the separator (`,`) is no longer taken as present when the prompt is empty and an
  earlier trigger word was added; the final prompt now carries every trigger word, and assembling it again changes
  nothing.

### Changed

- Package metadata: PyPI keywords and Trove `Topic ::` classifiers, so PyPI lists the package under its subject. They reach PyPI with the next release.

## [0.4.0] - 2026-12-10

**For operators.** Existing configuration keeps working: every variable darkroom read before still wins. What can
change on a host is listed under "Behaviour changes" below.

### Added

- **Pose input** (argus-puppet#1, phase 4): a request's `pose` steers a text-to-image generation into a body pose,
  through a pose ControlNet. The pose is given as a photo (`data_base64`: darkroom extracts it) or as keypoints
  (`keypoints`, `width`, `height`, optional `source_sha256`: darkroom enforces the pose it is given), exactly one;
  with `controlnet`, `strength`, `body`, `hands`, `face`, `primary_only` and `fit`.
  A photo is an input image like any other: after the text pre-flight it gets every check an output gets and goes on
  only when it passes (`refused`, `pose image: <reason>` otherwise); then argus-puppet reads the people's keypoints
  from it. Keypoints are numbers with nothing to scan, and the output is judged as usual. Either way argus-puppet
  draws the keypoints in the OpenPose convention at the generation's size, and that drawing is all ComfyUI gets. A
  request cannot send a control image. Darkroom checks puppet's answers (133 finite points per person in the photo's
  frame; a PNG of the generation's size with at most 256 colours) and a pose that cannot be read or drawn is a
  `failed` record (`pose: <why>`), never a render without it. Neither a photo nor the drawing is written.
  - Templates: `<family>[+lora<N>]+pose.json`, with `$pose_image`, `$controlnet` and `$pose_strength`; examples
    `sdxl+pose` and `sdxl+lora1+pose`. No new ComfyUI node: the drawing uses `DarkroomLoadImageBase64`.
  - Settings: `ARGUS_DARKROOM_PUPPET_URL` (then the suite-wide `ARGUS_PUPPET_URL`) and
    `ARGUS_DARKROOM_POSE_CONTROLNET` (a file under the models root's `controlnet/`); compose's `.env` takes
    `PUPPET_URL` and `POSE_CONTROLNET`. Without a puppet URL a request with a `pose` is a 400.
  - Record (`record_version` stays `1.0`; fields are only added): `request.pose` (`source`: `photo` or `keypoints`; a photo's hashes; the ControlNet
    as `{name, sha256}`, the options, `people` with every keypoint that was drawn, puppet's `estimator`, and the
    drawing's `control` hash and size) and `guard.pose_input` (a photo's scan; null for keypoints).
  - API: SSE events `pose_scan` and `pose`; `/health` gains `pose_available`, `backends.puppet` and an informational
    `puppet` check (it never degrades the status); `/models` gains `controlnets`, `default_pose_controlnet` and each
    checkpoint's `pose_lora_counts`; a workflow's `mode` may be `pose`.
- **A pose with an input image, and in a region** (argus-puppet#1): `pose` now goes with `init_image`, with or
  without a mask, so a figure can be inpainted into part of a picture in a chosen pose. Templates:
  `<family>[+lora<N>]+img2img+pose.json` and `+inpaint+pose.json` (examples for `sdxl`), with a loader of its own for
  `$pose_image`; a workflow's `mode` may be `img2img+pose` or `inpaint+pose`, and `/models` gains
  `img2img_pose_lora_counts` and `inpaint_pose_lora_counts`. New `pose.area` (`{x, y, width, height}`, in the
  generation's pixels): the skeleton is fitted into it and the rest of the control image is black. The record's
  `request.pose.area` keeps it. The input image is scanned before anything is drawn.
- **Pose adherence** (argus-puppet#1): after a pose image is released (`passed` or `review`), argus-puppet reads the
  pose in it and compares it with the pose that was drawn (`POST /adherence`, argus-puppet wire 1.4), and the record
  gains `pose_adherence`: `adheres`, `threshold`, `distance`, per-person `matches` (with `mirrored` for a figure that
  came out flipped), the estimator, or an `error` when the check could not run. A measurement, never a verdict: no
  outcome changes, and an image that is not released is sent nowhere. `pose.verify` (default true) turns it off;
  `pose.verify_threshold` sets the distance. New SSE event `pose_adherence`, just before `complete`.
- **Suite-wide backend URLs** (argus-cortex 0.16 `peers`, argus-cortex#209). Each backend is found by darkroom's own
  variable, then the suite-wide one: `ARGUS_DARKROOM_SINGGUARD_URL` then `ARGUS_SINGGUARD_URL`, and likewise
  `ARGUS_NUDENET_URL`, `ARGUS_COMFYUI_URL` and `ARGUS_OLLAMA_URL`. Each is read from the environment, then from the
  suite file (`~/.config/argus/suite.env`, mode 600; `/etc/argus/suite.env` in a container). Compose's `.env` takes
  either name.
- **`GET /health` is the suite's `ServiceHealth`** (argus-cortex#212): `service`, `version`, `status`, `started_at`,
  `wire` (`record_version`), `checks`, `read_only`, `peer`, `build`, `service_version`. Every field it had is still
  there with the same meaning (`backends`, `age_unavailable`, `minor_exposed`, `policies`, `default_policy`,
  `thinking`, `nsfw_allowed`, `sfw_available`, `nudenet_detector`, `expansion_enabled`, `workflow_loaded`,
  `workflows`, `devmode`, `read_only`, `demo`, `generating`, `gpu`), and it still answers 200. `status` is `degraded`
  when ComfyUI, SingGuard, a configured NudeNet or a configured remote age check does not answer; a configured
  Ollama is reported and never degrades. Backends are probed on every request, as before. `GET /health?checks=0`
  probes nothing and repeats what the last full answer found (all false before one).
- Compose labels for argus-iris's directory: `argus.peer: darkroom`, `argus.service: argus-darkroom`,
  `argus.health: /health`, `argus.port: "8106"`, and `ARGUS_PEER=darkroom` so `/health` reports it.
  The `safelight` UI container is marked not a peer (`# nosemgrep: service-peer-label`), for argus-ci's
  `service-peer-label` rule.
- `compose.suite.yaml`, an opt-in override that mounts the suite file read-only at `/etc/argus/suite.env`
  (`COMPOSE_FILE=compose.yaml:compose.suite.yaml`). Known limit (argus-cortex#218): the image runs as an unprivileged
  user, so today the mounted file must be owned by root.

### Behaviour changes

- **The in-process age check needs the body pass** (the `[age]` extra). A curator result whose body pass never ran
  (`people_check` unset: no body detector) is now no check, as it already was over HTTP: a faceless minor would go
  unread. Such an image records its age as unavailable instead of "checked, no minor".
- **The age check sends curator's service token** (argus-cortex 0.20, ADR-0012). Curator now refuses a write without
  its token, and `POST /faces?body=true` is one: with `ARGUS_CURATOR_API_TOKEN` set on curator, darkroom's age check
  answered 401 and every image went unchecked for age (`age.failed`). The post now carries
  `Authorization: Bearer <ARGUS_CURATOR_API_TOKEN>`, read from the environment, then the suite file, through cortex's
  `peers.peer_auth_headers`; `GET /health` sends none. A 401 or 503 from curator now names the variable. Compose
  passes `ARGUS_CURATOR_API_TOKEN` and `ARGUS_PLAIN_HTTP_KEY_HOSTS` through.
- **No token goes over plain `http://` to a host nobody listed** (argus-cortex 0.20). The curator token, and now the
  GPU broker's `ARGUS_GPU_BROKER_TOKEN` too, are kept back from an `http://` host that is neither loopback nor in
  `ARGUS_PLAIN_HTTP_KEY_HOSTS`, with a warning naming the host. **Upgrading:** compose's default
  `AGE_URL=http://host.docker.internal:8101` and a broker reached as `http://<IP>:8120` need their host in
  `ARGUS_PLAIN_HTTP_KEY_HOSTS`, or https.
- **The mounted suite file must be `root:argus` mode 640** (argus-cortex ADR-0011): cortex 0.20 refuses a root-owned
  file other users can read in any other group. `compose.suite.yaml` adds the container to gid 8120 to read it.

- **With no SingGuard URL the server starts closed instead of exiting** (#79). Under compose's
  `restart: unless-stopped` the exit was a restart loop with the reason only in the container's log. Now, when the
  URL is unset everywhere, `off`, or malformed, `argus-darkroom serve` stays up with no engine and no backend
  client, logs one error naming the variables to set, and:
  - `GET /health` answers 200 with `status: "degraded"`, a failed required `singguard` check ("SingGuard is not
    configured: ...") and two new fields, `guard_configured: false` and `guard_unconfigured` (the reason; variable
    names only, never a value). `guard_configured` is `true` on a guarded server. Every other field is still there,
    with `backends` all false.
  - `POST /generate/stream`, `POST /preflight`, `POST /depth/{id}`, `GET /models`, `GET /policies`, `POST /purge`,
    `POST /purge/{id}` and any path the server does not have answer **503** `{"detail": "SingGuard is not
    configured: ... Set ARGUS_DARKROOM_SINGGUARD_URL ... or the suite-wide ARGUS_SINGGUARD_URL ..."}`. The stream
    route answers before any event. Nothing reaches ComfyUI, Ollama, NudeNet or the age check.
  - What was already judged and released can still be read and removed: `GET /records`, `GET /record/{id}`,
    `GET /image/{id}`, `GET /depth/{id}`, `GET /archive` and `DELETE /record/{id}`.

  Darkroom still never runs unguarded: fix the variable and restart. The CLI's `generate` and `preflight` still exit
  1 at once, and any other configuration error (a malformed NudeNet URL, an unknown policy) still stops the server
  starting. A SingGuard that is configured but unreachable behaves as before.
- **A suite-wide URL now reaches darkroom when its own variable is unset or blank.** With `ARGUS_NUDENET_URL` set
  for the host, a darkroom with no `NUDENET_URL` reaches NudeNet: SFW generation becomes available (gated on it),
  and NSFW-policy images get their exposure score, blur decision and the minor-exposed rule. With
  `ARGUS_SINGGUARD_URL` set, darkroom starts without `SINGGUARD_URL`. `ARGUS_COMFYUI_URL` replaces the default
  ComfyUI, and `ARGUS_OLLAMA_URL` with `OLLAMA_MODEL` set turns prompt expansion on.
- **The age check falls back to the suite-wide curator** (`ARGUS_CURATOR_URL`) only when `AGE_URL` is empty and the
  in-process `[age]` extra cannot run. It can turn the age check on where there was none; it never replaces
  `AGE_URL` or a working in-process estimator.
- **A malformed backend URL stops darkroom starting**, naming the variable and never the value. It used to start,
  and every call to that backend failed (a failed check, so nothing got through unchecked, but the cause was only in
  the log). A URL must be absolute `http(s)` with a host and no query or fragment. This includes a suite-wide
  `ARGUS_CURATOR_URL` that is a browser path prefix (`/api/curator`), as studio and halo use the name
  (argus-cortex#209): set `ARGUS_DARKROOM_AGE_URL` (a URL, or `off`) where that name is in darkroom's environment.
- **`off` (or `none`) in a backend variable means "not configured"**, whatever the suite-wide name says. It never
  passes anything unchecked: `SINGGUARD_URL=off` leaves the server closed (see above), `NUDENET_URL=off` refuses SFW generation,
  `COMFYUI_URL=off` is a configuration error, and `AGE_URL=off` leaves the in-process extra in charge.
- **Compose no longer stops at `SINGGUARD_URL` being unset**: it may come from `ARGUS_SINGGUARD_URL` or the mounted
  suite file. With none of them, the container starts closed (see above): "darkroom never runs unguarded" is now
  held by darkroom itself and not by compose.
- The age check's health probe asks curator for `GET /health?checks=0`.
- The age check's health probe trusts `faces` / `mivolo` only from a 2xx answer. Any HTTP error is "unavailable",
  naming the status; a 4xx whose body said `faces: true` used to count as available.
- An answer over 1 MiB from curator (`/health`, `/faces`) or from Ollama (`/api/chat`) is refused instead of read
  into memory: the age check is then unavailable (`age: null`, nothing deleted for it) and the expansion fails.
- `GET /health` is no longer in `/openapi.json` (cortex's route is registered outside the schema).
- `.env.example` drops `ARGUS_GPU_BROKER_FALLBACK` (compose still defaults it to `lease`).

### Changed

- The release workflow tags an image `latest` only when its tag is the newest final release: a pushed pre-release, or
  a backport pushed after a newer release, no longer moves `latest`. Only the two PyPI jobs hold `id-token: write`,
  and the image is built from the commit its revision label names, not from the tag's name.
- `uv.lock` is committed and CI checks it against `pyproject.toml` (`uv lock --check`). Installs still take the
  pyproject ranges; after changing a dependency, run `uv lock` and commit the file.
- CI calls argus-ci at its `v1.0.0` release, pinned by commit SHA, instead of the moving `@v1` tag; Dependabot proposes each later argus-ci release as a PR.
- argus-cortex is pinned `>=0.20.0,<0.21`, and argus-curator, in the `age` and `dev` extras, `>=0.26,<0.27`: curator
  0.25 caps cortex below 0.19, so this needs the curator release on cortex 0.20.

- **`ARGUS_GPU_BROKER_URL` and `ARGUS_GPU_BROKER_TOKEN` are all the GPU broker needs** (argus-cortex 0.15,
  argus-cortex#204, argus-iris#47). The URL alone selects argus-iris; the tenant and kind defaults come from
  `gpu-tenant.yaml`, which the image ships at `/app/gpu-tenant.yaml`, where cortex looks for it.
  `ARGUS_GPU_COORDINATOR`, `ARGUS_GPU_TENANT_MANIFEST` and `ARGUS_GPU_TENANT` are gone from `.env.example`, and the
  last two from compose; `.env.example` leaves the URL empty, so a copy of it gates nothing. All three are still
  read when set. An explicit `ARGUS_GPU_COORDINATOR` still wins: compose passes it through blank, so an `.env`
  copied from an older example (`none` beside a placeholder broker URL) keeps running ungated. A leftover
  `ARGUS_GPU_TENANT` or `ARGUS_GPU_TENANT_MANIFEST` is still read by cortex; darkroom no longer sets them because
  the shipped `gpu-tenant.yaml` is the default.
- **The server registers with iris at startup** (`argus_cortex.gpu.aregistered` in its lifespan), keeps it
  registered, and signs off at shutdown, so the broker knows darkroom's kinds before its first lease. It never holds
  up startup, and does nothing without a broker URL.
- Record ids are checked by argus-cortex's `fs.safe_name` (ai-code-auditor#60), with darkroom's own pattern (32
  lowercase hex characters) in place of its default, so the check is exactly as strict as before.

## [0.3.0] - 2026-11-19

### Added

- **`sdxl+lora2+inpaint.json`**: SDXL inpainting with two LoRAs, for argus-mint's teaser renders (an identity LoRA
  plus a project style LoRA, smk762/argus-mint#47). It is `sdxl+lora1+inpaint` with the second `LoraLoader`
  (`$lora_2` / `$lora_2_weight`) chained after the first, as `sdxl+lora2` chains it. `/models` now lists
  `inpaint_lora_counts` `[0, 1, 2]` for SDXL checkpoints; a two-LoRA mask run was a 400 before. A deployment with its
  own `WORKFLOW` directory must copy the file in.
- `/health` reports `demo`: true only for `make demo` (`demo/run.py`, fake backends), never set from the environment.
  A client test that generates (safelight's workflow contract test) refuses any server that does not say it is the
  demo, so it never renders on a GPU (smk762/argus-safelight#58).
- `scripts/nudenet_compare.py` (#54), run by hand: scores darkroom's stored images (`--records`) and/or a hand-sorted
  `blur/`/`clear/` folder (`--labelled`) on an old and a new NudeNet server, and sweeps the new one's cutoff against
  the old 0.2 (`EXPOSED_FLOOR`, `DEFAULT_NSFW_THRESHOLD`). Reports names and scores, never image bytes.

- **The NudeNet detector is recorded with its score** (#54). `guard.nudenet` gains `detector` (`640m`, `320n`, or
  `null`) and `detector_model` (the weights file the server named), from cortex's `NudeNetClient.info()`, asked after
  each successful score, for outputs and input images alike. 640m and 320n score the same image differently, so
  records from before and after the suite's move to one shared 640m server (argus-cortex#79) can be told apart.
  Metadata only: a server that does not say, or whose `/health` fails, scores and decides exactly as before.
  `record_version` stays 1.0 and the wire schema is regenerated. `/health` gains `nudenet_detector`.

- **GPU leases from argus-iris** (#53). Each render and depth map holds a lease on `comfyui` and each prompt expansion
  one on `ollama:<model>`, through argus-cortex's coordinator (`ARGUS_GPU_COORDINATOR`, `ARGUS_GPU_BROKER_URL`,
  `ARGUS_GPU_BROKER_TOKEN`, `ARGUS_GPU_TENANT_MANIFEST`, `ARGUS_GPU_BROKER_FALLBACK`; unset gates nothing, as before).
  The work goes to the URL a grant names, else darkroom's own. The priority class comes from the caller's
  `X-Argus-Priority` (`interactive` by default; mint's sample runs send `batch`), or `generate --priority`.
- With the broker, up to 8 generations and depth runs are in flight at once, each waiting for its lease, so a second
  generation queues behind iris instead of getting a 409. Without it, one at a time as before. A purge still waits
  for none to run.
- `gpu-tenant.yaml`, validated by cortex's `TenantManifest`: kinds `generate` and `depth` on `comfyui`, `expand` on
  Ollama. The image ships it at `/app/gpu-tenant.yaml`, compose's default manifest path.
- `/health` gains `gpu` (`coordinator`, `in_flight`, `limit`).
- A refused lease, one not granted in time, or a broker error is a `failed` record that says so. Nothing retries it as
  an OOM.

- **Depth maps** (for argus-mask's plate backdrops). `POST /depth/{id}` makes a depth map of a record's stored image
  with Depth Anything V2 Small (Apache-2.0) and returns the record's new `depth`; `GET /depth/{id}` serves it as an
  8-bit greyscale PNG at the image's size, near bright and far dark, min to max, no metadata. Idempotent; shares the
  generation lock (409 while one runs); 404 for no such record, 409 when the record has no stored image, 502 when
  ComfyUI fails. A write, so cross-site and read-only refuse it. No pre-flight or scan: the image was already judged
  and released, and nothing new goes in.
- The record gains an optional `depth` (`model`, `model_license`, `sha256`, `width`, `height`, `created_at`, `workflow`,
  `engine_version`); `record_version` stays 1.0 and the wire schema is regenerated. The PNG is kept as
  `<id>.depth.png` beside the image, is in `/archive` as `depth/<id>.png`, and goes when the image is removed
  (`DELETE /record/{id}`, `depth` back to `null`) or purged.
- `comfyui/darkroom_depth.py` (`DarkroomDepthAnything`), a vendored ComfyUI node: copy it into `custom_nodes/` and
  download the model once into `models/depth/Depth-Anything-V2-Small-hf`. It loads only the Small model, from that
  local folder, and refuses Base and Large (CC-BY-NC-4.0). The depth graph is built into the package, never a
  generation template.

- `ARGUS_DARKROOM_MINOR_EXPOSED` picks how the `minor-exposed` rule places exposure: `frame` (the default, unchanged:
  any age estimate under 18 plus a NudeNet exposed score of 0.2 or more) or `overlap` (argus-curator's original rule:
  an exposed NudeNet detection deletes when its box overlaps a person, else face, box estimated under 18, or no box at
  all, and fails closed when a young face has no body or the exposure has no box). Any other value refuses to start.
  `/health` reports it as `minor_exposed`.
- The record's `guard.age` (and `guard.input.age`) gains `people`, every person box with its estimate and the face it
  was matched to, and `minor_exposed_rule`. Both are optional: older records load as `[]` and `"frame"`.
  `guard.nudenet` (and `guard.input.nudenet`) gains `detections`: every NudeNet detection's label, score and box
  (never pixels), so an `overlap` decision can be recomputed from the record. Older records load as `[]`.
  `record_version` stays 1.0; the wire schema is regenerated.
- The age estimators keep curator's matched person boxes (`HttpAgeEstimator.read`, `CuratorAgeEstimator.read`).
  `estimate` still returns the faces alone.

### Changed

- argus-cortex `>=0.7,<0.8`, with the `[remote]` (broker client) and `[yaml]` (manifest) extras, for
  `NudeNetClient.info()`; and argus-curator `>=0.17,<0.18`, the first curator on cortex 0.7, for the `[age]` extra and
  the tests (#54). This release went through cortex 0.6 and curator 0.16 (argus-curator#157) on the way; neither
  shipped. Curator 0.15 and later carry more face measurements; darkroom reads only the age estimates and boxes, so
  nothing else changes.
- Record ids and workflow placeholder and file names are checked with `fullmatch` (argus-cortex's `fullmatch`
  codemod, ai-code-auditor#56), so they match the whole string: `$` also matches before a final newline, so an id
  followed by `\n` used to pass `valid_id`.

### Fixed

- `GET /archive` leaves out a record deleted (`DELETE /record/{id}` or a purge) while the archive streams, instead of cutting the zip short after its 200. A removed image or depth map was already left out; the record file itself was not.
- The spec said darkroom applied curator's `minor_exposed` rule; it applied the whole-frame rule. It now describes
  both rules and the default.
- `overlap` places exposure only by the boxes of a NudeNet detector that names itself on `/health`. With one that does
  not (the upstream 320n image, whose boxes are offset by its letterbox padding), the image is judged by `frame`, and
  `minor_exposed_rule` says so.
- A depth run that finds the gate full says "a generation or depth map is already running", not that a generation is.
  `POST /depth/{id}` reads the stored image off the event loop.
- A LoRA trigger word that starts or ends with a symbol (`<sks>`) is found beside a word and not appended twice.

## [0.2.0] - 2026-11-14

### Added

- **Image-to-image.** A request may carry `init_image` (`data_base64`: PNG, JPEG or WebP, at most 16 MiB and 4096 px
  per edge; `denoise`: 0.05 to 1.0, default 0.5). The input gets the same checks as an output (SingGuard isolated and
  with the prompt under every policy, NudeNet, the age estimate) after the text pre-flight and before anything reaches
  ComfyUI, and goes on only if its outcome is `passed`. Anything else refuses the attempt (`refused`,
  `outcome_reason` `input image: <reason>`, `critical` as for an output). The SSE stream carries one `input_scan`
  event per input cell.
- The input is never written to disk: it travels to ComfyUI as base64 inside the graph, read by a vendored custom node,
  `comfyui/darkroom_load_image_base64.py` (`DarkroomLoadImageBase64`), and the graph is deleted from ComfyUI's history
  after the run. Darkroom keeps only its hashes: `request.init_image` and `guard.input` in the record (new optional
  fields; `record_version` stays 1.0).
- Image-to-image templates, named `<family>[+lora<N>]+img2img.json`, with `$init_image` and `$denoise`. Examples
  `sdxl+img2img` and `sdxl+lora1+img2img`. `/models` gives each checkpoint's `img2img_lora_counts` and each
  workflow's `img2img` flag.

- **Inpainting.** `init_image` may carry `mask_base64` (PNG, JPEG or WebP, the image's limits, exactly the input's
  size once upright; white repaints, black keeps). Only the masked region is repainted; the example templates composite
  the result over the scaled input, so every pixel outside the (8 px grown) mask is the input's. The input is judged
  exactly as for image-to-image. The mask is a region selector with no imagery, so it is not scanned; it is cut at 128
  into a 1-bit PNG, sent inside the graph like the input, and never written. A mask that does not decode, is the wrong
  size or masks nothing is a 400. Records gain `request.init_image.mask` (`sha256`, `source_sha256`,
  `masked_fraction`; additive, `record_version` stays 1.0).
- `DarkroomLoadMaskBase64`, in the same vendored file as `DarkroomLoadImageBase64`: copy the file into ComfyUI's
  `custom_nodes/` again and restart ComfyUI.
- Inpainting templates, named `<family>[+lora<N>]+inpaint.json`, with `$init_image`, `$init_mask` and `$denoise`;
  examples `sdxl+inpaint` and `sdxl+lora1+inpaint`. A mask with no inpainting template is a 400. `/models` gives each
  checkpoint's `inpaint_lora_counts` and each workflow's `mode` (`txt2img`, `img2img`, `inpaint`).

### Changed

- A workflow's `img2img` flag in `/models` is true for plain image-to-image only, not for inpainting.
  `WorkflowSet.select` and `lora_counts` take a `mode` instead of an `img2img` flag.
- A template with a node that loads an image from ComfyUI's disk (`LoadImage` and the like) is refused at load: an
  image reaches a run only as a checked input.
- **argus-cortex `>=0.4.6,<0.6`** (was `<0.5`). The Docker image and a plain `pip install argus-darkroom[server,cli]` get
  cortex 0.5. The `[age]` and `[dev]` extras stay on 0.4.x while argus-curator caps cortex below 0.5. darkroom uses
  nothing 0.5 changed, and the tests and `make smoke` pass on both 0.4.7 and 0.5.0.
- **Docs:** the README lists every CLI option and the real exit codes (a malformed option also exits 2), and gives the
  full `/policies` and `/models` shapes (#45).

### Fixed

- The ComfyUI websocket no longer sends keepalive pings. ComfyUI answers them on its event loop, which can stall for
  minutes while a large checkpoint loads under memory pressure, so a 20 s ping timeout failed SD3.5 runs that ComfyUI
  went on to finish (`ComfyUI websocket failed: sent 1011 (internal error) keepalive ping timeout`). The render
  deadline (600 s) still bounds a hung ComfyUI.

## [0.1.3] - 2026-11-09

### Added

- **A workflow per checkpoint family and LoRA count (#29).** `ARGUS_DARKROOM_WORKFLOW` may now name a directory of
  `<family>.json` and `<family>+lora<N>.json` templates. Each request gets the one for its checkpoint's top-level
  folder and number of LoRAs. When nothing fits, the request is a 400, never a substitute. A single file still serves
  every checkpoint. The Docker image now defaults to the examples directory, so LoRAs are optional and the Flux, Flux
  Klein and SD3.5 checkpoints can render.
- Example templates `sdxl+lora2`, `flux`, `flux+lora1`, `flux+lora2`, `flux-klein` and `sd35`.
- `sampling.guidance` fills a template's new `$guidance` slot (Flux's `FluxGuidance`). `request.workflow` in records
  names the template used.
- `/models` gives each checkpoint's `family` and `lora_counts`, and lists the `workflows` with their slots.
  `/health` lists the workflow names.

### Changed

- `$negative` is optional in a template. A request with a negative prompt, `guidance` or a `clip_skip` above 2 is a
  400 when the chosen template has no slot for it. Pre-flight still checks the negative prompt.
- `examples/workflows/sdxl_lora.json` is now `sdxl+lora1.json`. Its content and hash are unchanged.
- Under the Docker image's new default, a checkpoint renders only from a folder a template is named for (`sdxl/`,
  `flux/`, `flux-klein/`, `sd35/`). One at the top of `checkpoints/` or in another folder (`pony/`, say) is now a 400,
  where `sdxl.json` used to serve it. Set `ARGUS_DARKROOM_WORKFLOW` to a single file to keep one template for all.

## [0.1.2] - 2026-11-08

### Added

- **GitHub Releases.** Tagging a version now creates its GitHub Release once PyPI has it, with notes from this file.

### Changed

- **Safelight's dev origin is trusted by default.** `CORS_ORIGINS` now defaults to ports 3000 and 3097, the port
  safelight's `make dev` serves on. Compose still defaults to 3000 only.

### Fixed

- **SDXL renders use SDXL's own text-encoder layer.** `clip_skip` 1 sent `stop_at_clip_layer: -1`, the last CLIP
  layer, which SDXL never uses. Some checkpoints ship that layer as all NaN, so every render came back blank (#19).
  `clip_skip` is now read as A1111 reads it for SDXL: 1 and 2 both send -2, ComfyUI's default. Every SDXL render with
  `clip_skip` 1 changes, so rerunning an older record with its seed gives a different image.
- A request's `clip_skip` must be from 1 to 12. Records outside that range still load.
- `DELETE /record/{id}` can no longer bring back a record that a devmode purge deleted while the removal was running.

## [0.1.1] - 2026-11-07

### Added

- **`POST /purge/{id}`.** A devmode route that deletes one record and its image (#18).
- **`DEFAULT_CHECKPOINT`.** `GET /models` now names `default_checkpoint`, the checkpoint a form starts on, `sdxl` by
  default. It is null on an install with no `sdxl` folder (#21).

### Fixed

- A render that comes back as one exact colour is now recorded as `failed`, not `passed`, and is neither scanned nor
  kept. A dark scene is not failed for being dark (#19).
- `GET /models` no longer lists the parts of a diffusers folder as checkpoints (#20).
- `POST /purge/{id}` can remove a record that no longer validates, and clears files left by a crash.
- If removing an image fails, the record stays, so the image is not orphaned.
- `GET /models` no longer walks the models folder on the event loop.
- Compose publishes safelight's real port, 3097 rather than 3000 (#17). The demo trusts that origin too.

## [0.1.0] - 2026-11-06

First release of argus-darkroom: guarded image generation for the Argus suite. A prompt is checked before anything is
generated, each output is checked before it is released or destroyed, and a record is kept for every attempt.

### Added

- **Pre-flight.** SingGuard checks the final prompt, including any expansion and the negative prompt, before ComfyUI
  renders.
- **Output scans.** Each image is checked twice by SingGuard, once alone and once with its prompt, and scored by
  NudeNet. Nothing is written until the verdict, and a deleted or omitted image is never written.
- **Records.** Every attempt has a versioned JSON record, read through `/records`, `/record/{id}` and `/archive`.
- **Policies by name.** `default`, `adult`, `adult-granular`, `adult-cautious` and `adult-cinematic`, from argus-cortex.
  A request can't carry policy text.
- **Optional age check.** MiVOLO estimates from curator, over `AGE_URL` or in process with the `[age]` extra. It adds to
  SingGuard's minors rule and never replaces it. If the check is unavailable, the record shows `age: null` and the scan
  carries on.
- **Read-only mode.** `ARGUS_DARKROOM_READ_ONLY` answers 403 to every write. `/health` reports it as `read_only`.
- **HTTP API, CLI and Docker image.** The server binds to localhost by default and refuses to start without
  `SINGGUARD_URL`.
