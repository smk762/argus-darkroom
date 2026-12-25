# argus-darkroom

Guarded image generation. This file holds only what no check catches. What must never happen, with the check that
enforces it, is in [INVARIANTS.md](INVARIANTS.md): a failing test there names its row. When a rule with no check bites,
add a check and a row there, not more prose here. The design is in `spec.md`, running it in `README.md`, and how a
module works in its docstring.

## Argus suite
<!-- argus-suite: keep this block; argus-ci checks for it -->
This repo is part of the Argus suite. The suite map below lists every sibling and what it owns; check it before
building something a sibling may already do. **On every release, update this repo's row and capabilities in
argus-cortex's SUITE.md** (a PR to argus-cortex in the same release).

@../argus-core/SUITE.md

Not checked out? Read https://github.com/smk762/argus-cortex/blob/main/SUITE.md

## Working

```bash
make install && make test && make lint
uv run --no-sync argus-darkroom schema --check   # after any change to models.py: run `schema`, commit the file
# after any change to declared.py: run this without --check, commit .env.example
uv run --no-sync python -m argus_cortex.settings --env-example argus_darkroom.declared:SETTINGS --check
```

- Work in a worktree from `origin/dev` and open PRs into `dev` (see Branches below). Run lint, tests and
  `schema --check` locally before every PR; CI runs them again on the PR.
- Use `docker compose`, not `docker-compose`.
- argus-safelight codes against the HTTP shapes in the README's API table (`/health`, `/policies`, `/models`, `/records`
  paging, SSE event bodies). Change one and `make demo` plus `make smoke` show whether the UI still works; update
  safelight's `types.ts` in step.
- Tests use fake servers on real sockets (`tests/fakes.py`, `tests/fake_comfyui.py`, `tests/rig.py`). Prefer extending
  them to mocking.
- A Dependabot PR that bumps a third-party action fails `pins` (`MISSING PIN`) until you read the upstream diff
  between the two SHAs and commit `git bolt lock`'s change to `.bolt/pins.lock` on its branch (argus-ci ADR-0013).
- `scripts/` and `comfyui/` are run or installed by hand (see their docstrings); neither is a test or in the package.

## Branches

`dev` is the default branch and the base for every PR. Cut feature branches from `origin/dev` and bring them up to date
by merging `origin/dev`, never `main`. Never push work to `main` or open a PR against it, except the release PR from
`dev`: `main` must never be ahead of `dev`, with one exception. A release fast-forwards `main` to a `dev` commit that
passed CI (`git push origin origin/dev:main`), then tags it. If `main` is protected, the release is a reviewed PR from
`dev` into `main`, and merging it leaves a merge commit on `main` alone. That merge commit is the one exception to the
rule: it leaves `main` one commit ahead of `dev` with an identical tree. Leave it there and don't merge `main` back into
`dev`. Anything else on `main` that `dev` lacks is a mistake (`git diff origin/dev origin/main` must be empty). Once
`main` carries such a commit it can't be fast-forwarded, so later releases are PRs too.
