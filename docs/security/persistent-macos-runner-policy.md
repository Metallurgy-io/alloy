# Retired local macOS CI infrastructure

**Local Actions runners and their dispatch workflows are retired.** Routine CI uses disposable GitHub-hosted runners; see the [current CI contract](../ci-parallel-verification.md). No source or package check may depend on a personal Mac, its disks, credentials, or VM controller.

The policy below records the historical deployment and credential-recovery obligations. It is not authorization to reactivate a runner. Preserve historical credential recovery as open until independently resolved. Never wipe or erase the personal Mac. Existing model/recovery/evidence assets must not be deleted as part of runner retirement.

---

# macOS runner isolation and recovery policy

## Deployed boundary

**Disposable VM deployment verified; historical credential recovery remains open.**
The repository is `Metallurgy-io/alloy` (GitHub repository ID `1444688331`).
Pull-request heads execute on fresh GitHub-hosted Apple Silicon runners. Approved
`main` jobs use a new single-job macOS VM cloned from a sealed base. No GitHub
runner executes directly on the personal Mac. The historical host runner, ID 6,
remains offline with both of its old launch services disabled.

**Never wipe or erase the personal Mac.** A new guest does not establish that
credentials or host state exposed to historical PR jobs have been recovered.

## Administrative controls

Organization runner group 3, `alloy-persistent-macos`, has selected-repository
access to **only** `Metallurgy-io/alloy`. Its name is retained for compatibility;
it contains temporary VM runners, not an active persistent host runner.
`restricted_to_workflows` must remain true with exactly these references:

- `Metallurgy-io/alloy/.github/workflows/ci.yaml@refs/heads/main`
- `Metallurgy-io/alloy/.github/workflows/approval-storage-evidence.yaml@refs/heads/main`
- `Metallurgy-io/alloy/.github/workflows/m3-native-observations.yaml@refs/heads/main`

Workflow paths without `@refs/heads/main` are insufficient. Pull requests,
feature branches, tags, and unapproved workflow paths must not acquire a runner
from this group, even if they request `alloy-persistent-trusted`.

Main ruleset 28771381 requires pull requests and the GitHub Actions check
`mac-pr-native-isolated` (integration 15368), with no bypass actors. Keep these
restrictions active. Successful unrelated checks do not replace this check.

The `persistent-macos` environment allows only the `main` branch (not tags),
requires a review by `LayerDynamics`, and permits no administrator bypass.
Main is protected by repository rulesets; the environment uses an explicit
branch allowlist rather than legacy branch-protection detection. Self-review remains permitted so
the sole configured operator can approve an authorized dispatch. This is an
operator approval gate, not independent two-person review. Environment approval
applies to every job referencing the environment, including main pushes. Do not
store personal credentials in the environment or automatically approve jobs.

Read back these controls through GitHub's authenticated APIs after changes:

```sh
gh api orgs/Metallurgy-io/actions/runner-groups/3
gh api orgs/Metallurgy-io/actions/runner-groups/3/repositories
gh api orgs/Metallurgy-io/actions/runner-groups/3/runners
gh api repos/Metallurgy-io/alloy/rulesets/28771381
gh api repos/Metallurgy-io/alloy/environments/persistent-macos
```

The controller checks group membership and workflow restrictions before each
cycle. The environment gate supplements the group restriction; workflow YAML
and a label alone are not the administrative access boundary.

## Protected supervision and VM lifecycle

Host supervision is outside the candidate checkout at
`/Library/AlloyCI/vm-controller/v1/`. The root-owned controller and manifest are
read-only to the runner account, with root-owned, non-writable ancestors.
System Python runs in isolated mode. Installed tool and asset hashes are
checked against the protected manifest; replacing a tool or base image requires
a reviewed manifest update and administrator installation.

The controller admits only the three approved main workflows. Each admitted
cycle must:

1. Acquire the shared host lease and verify the old host runner is offline.
2. Verify the sealed base, model image and runtime tool hashes.
3. Clone a fresh UUID-named guest on the external APFS VM volume, boot with
   restricted network access, and attach model data read-only. No host directory
   shares, clipboard, USB accessories, personal credentials or cross-job writable
   caches are allowed.
4. Register a one-job ephemeral runner in group 3 with the expected label and
   validate its registration identity before accepting a job.
5. Stop the guest, remove only that cycle's runner registration and VM, and
   independently verify both are absent. Retain the terminal job conclusion and
   cleanup identity. Incomplete cleanup must fail closed.

VM disks remain on the external `defdisk`-backed `/Volumes/AlloyCIVM` image.
Never delete the sealed base, model assets, feasibility VM, personal files or
another cycle's VM as job cleanup. Do not start either historical host runner
service or use repository pre-push service hooks to activate it. The pre-push
hook performs verification without starting a runner. The legacy repository
runner-service wrapper rejects `start` and `install`; read-only status and
retirement commands remain available through protected supervision.

A successful guest lifecycle does not establish the integrity of the personal
host running the controller. Record a supported host-controller trust/recovery
disposition without erasing the personal computer, and recover historical
credentials separately before closing the finding.

## Required validation

PR job `mac-pr-native-isolated` checks the exact PR head on an isolated hosted
Apple Silicon runner without persistent credentials, host mounts or shared
writable caches. Native workspace, CLI, builtin and plugin gates remain required.
Both Mac aggregate checks fail on a failed/cancelled native prerequisite or
missing required evidence. Trusted-main jobs retain pinned real-model and
installed-package acceptance in disposable guests.

Keep the numerical limits, all latency samples, storage durability and security
checks intact. VM-unavailable physical counters must be reported unavailable;
that does not qualify physical GPU-counter behavior.

| Evidence | Verified state or remaining requirement |
| --- | --- |
| Administrative restriction | Group 3 repository/workflow pins and main ruleset verified; environment protections applied and read back on 2026-12-05 |
| Isolated PR success | PRs 133 and 135 passed required hosted native checks before protected merges |
| Failure propagation | Retain a failed isolated native assertion, failed aggregates, and GitHub merge-block state; cancellation and missing-evidence cases require their own proof |
| Protected-main approval/storage | Run [47575680904](https://github.com/Metallurgy-io/alloy/actions/runs/47575680904) passed Linux and macOS at `940d884fefd412be69d375d4d6ae01c1b288d71b`; all 29 Mac collector commands exited 0 |
| Exact cleanup | That run used runner 21 / VM `alloy-job-fb9d4439880d4613b1ca336904a4ca3a`; runner registration and VM directory independently verified absent after completion |
| Admission exclusion | Earlier forbidden feature-ref probes received no runner while an approved main workflow acquired a temporary VM runner; retain the original probe records |
| Historical credential recovery | Open: inventory active credentials, authorize service-specific revocations/rotations, and retain non-secret provider acknowledgements |
| Host-controller trust | Open: document the supported trust/recovery disposition; a clean guest alone does not recover historical host exposure |

The passing run establishes a working job/cleanup cycle. It does not prove that
all main integration/model checks pass, permanently resolve intermittent
latency, or close historical credential recovery. Keep Daybreak finding
`acf_cac9db33e17ddc68471896088101befc` in progress until the remaining closure
requirements have evidence.

## Credential recovery approvals

Inventory credential metadata without printing token values or private keys.
Before disruptive actions, identify the service/account, credential or public-key
fingerprint, replacement/deployment plan and expected interruption. Obtain
explicit approval for revoking GitHub sessions/tokens, removing SSH authorizations,
rotating cloud keys/sessions, revoking registry/publishing tokens or signing out
application sessions. Presence of a configuration file is potential exposure,
not evidence of theft or proof that every listed credential is active.

Never put replacement personal credentials inside the base VM. New jobs receive
only the short-lived registration and job credentials needed for their run.
