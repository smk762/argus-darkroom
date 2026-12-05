# Release workflow uses actions pinned to mutable tags or branches inste

## Night conductor remediation

I could not read the repository, so nothing here is confirmed from source. I had no file-system or tool access to . in this session. All 15 scanner hits are of one kind: GitHub Actions `uses:` references pinned to a mutable tag or branch instead of a commit SHA. I grouped them into two findings, one per workflow file, and kept the scanner's MEDIUM rating. Neither is covered by open issues #33, #43 or #81-#92. The release workflow matters more, because a hijacked action in a release job could reach publishing credentials or artifacts. Without the source I could not check which actions are first-party versus third-party, which refs are actually mutable, or what permissions, secrets and triggers each job has. No application-code findings were produced, and none were invented. Re-run with repository access to confirm, adjust severity and look for application-level bugs.

### Finding
```json
{
  "category": "supply-chain / CI action pinning",
  "file": ".github/workflows/release.yml",
  "line": 27,
  "symbol": "jobs.*.steps[].uses (lines 27, 30, 44, 48, 60, 64, 78, 82, 99, 103, 114, 147, 151)",
  "severity": "MEDIUM",
  "title": "Release workflow uses actions pinned to mutable tags or branches instead of commit SHAs",
  "call_path": [
    "release trigger (tag push / release / workflow_dispatch - unverified)",
    "release.yml job steps",
    "uses: <owner>/<action>@<tag-or-branch>",
    "the action owner can repoint that tag to new code, which then runs with the job's GITHUB_TOKEN and secrets"
  ],
  "missing_evidence": "I have not read the file. I still need to check: (1) the actual action names and refs, since first-party actions/* are lower risk than third-party ones; (2) the job permissions (contents: write, packages: write, id-token: write); (3) which secrets are in scope, such as registry or PyPI tokens; (4) whether any refs are already SHAs that the scanner flagged wrongly. Raise to HIGH if a third-party action at a mutable ref runs in a job with publish credentials or OIDC id-token: write."
}
```

### Agent work pack
- id: `pack-argus-darkroom-f6b84cc290` (look it up in the audit API's pack list)

Draft PR — do not auto-merge.

