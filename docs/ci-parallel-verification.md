# Fast PR checks and full release qualification

The user-approved contract separates source integration from release qualification. Routine pull requests do not wait for a personal Mac, hosted Metal compilation, or a Homebrew source build. No workflow uses a self-hosted runner.

## Required before merge

`ci.yaml` runs CLI/monitor/package-driver tests, every Python script test, CI contract tests and formatting, plus the existing four Linux ARM64 source/reproducibility shards. The always-running `ci-required` aggregate requires CLI and every Linux shard. Failed, cancelled, skipped or missing source checks cannot pass. Main branch protection requires this GitHub Actions check on an up-to-date branch.

The local pre-push hook runs formatting, Python/Ruby tests and CLI/package-driver tests. It does not repeat native product qualification. This is an executed hook, not a bypass. A cold Linux core shard measured 10m38s in the initial hosted run; CLI measured 49s. Queue and compiler time vary; no unmeasured sub-minute or fixed end-to-end claim is made.

## Required before release

`qualification.yaml` runs once a maintainer selects a release candidate on main. Start it with `gh workflow run qualification.yaml --ref main`. Routine merges use the required PR checks and do not start a full release build. It retains the entire previous full suite: independent same-device reference capture, serial workspace tests, distinct parallel regimes, strict lint/docs, named storage/security gates, W4/W5, complete Linux storage evidence, reproducibility and actual Homebrew source build/installation. CPU/Metal checks run from the installed package after its original build tree is made unavailable. Native and installation operations share one disposable hosted Mac allocation.

`release-qualified` requires every full-suite dependency to succeed. `release_gate.py` verifies the exact main commit, trusted qualification workflow, completed successful run, complete current-attempt job inventory and all required successful job names. A green fast PR run cannot satisfy this gate. Failed, pending, cancelled, skipped, missing, foreign-candidate and stale-attempt evidence is rejected.

`release.yaml` is a manual staging entry point from main. Supply the full candidate SHA, successful qualification run ID and a new version tag. It verifies qualification with read permissions, rechecks immediately before writing, refuses an existing tag, and creates only a **draft** release containing the qualification receipt. No release is automatically published by a push or tag event. Public publication remains an explicit operator action after the separate physical/model acceptance requirements. Version tags must be protected against update/deletion to preserve the qualified identity.

## Physical and model acceptance

A green native/package qualification does not establish physical power counters, full-checkpoint inference, M9 memory, or the 14-profile M3 campaign. Existing thresholds and maintained operator drivers remain unchanged:

- `scripts/homebrew/ci.mjs` without `--package-only` requires physical IOReport counters and the pinned real model; `--package-only` explicitly records model qualification as not run.
- The real-model streaming, restart and tool-loop drivers remain in `ts/cli/scripts/`.
- `scripts/large_model_acceptance.sh` retains the real 4B/14B M9 memory bounds.
- `scripts/ci/m3_native_matrix.py` retains numerical, behavioral and qualification thresholds. See the [physical operator procedure](../scripts/ci/README.md).

Installed package checks accept unavailable counters only for an OS-identified VirtualMac reporting the exact known unsupported-channel error, null timing/power counters and no CPU clusters. Broken samplers and fabricated zero readings fail. Physical mode retains real finite counters, positive duration and current-user requirements.

## Measured failures remain failures

Run48852185083 passed its cold inference build/tests in7m25s, then failed P2-16: maximum58.205ms against the unchanged50ms limit. That is a release blocker, not an infrastructure waiver. The earlier W5 broker-recovery EIO remains unexplained; instrumentation records its return branch/native cleanup diagnostics without weakening status, identity, capacity or timeout requirements. Passing diagnostic replays do not establish a causal repair.

The local VM controller is unloaded and persistently disabled, no repo runner is registered, all owned VMs are stopped and the CI disk image is detached. Historical images, model assets, recovery archives and evidence are retained.
