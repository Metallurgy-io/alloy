# CI and qualification contract

Routine CI uses disposable GitHub-hosted Linux ARM64 and macOS Apple Silicon runners. No workflow dispatches to a personal Mac, local runner, mounted model volume, or persistent VM controller.

## Before merge and on main

1. `cli` discovers every `scripts/tests/test_*.py` module, tests the CI contract, and runs CLI, monitor, package and real-model-driver unit tests.
2. Four Linux ARM64 shards retain pin/corpus checks, bindgen, API inventory, reproducible native builds, strict lint/docs, engine/FFI/source tests and W4/W5 acceptance. The Linux aggregate requires every shard.
3. `mac-pr-native-isolated` runs for pull requests and main, on the exact candidate. It retains independent hash-pinned MLX reference capture, complete native workspace/storage/security checks, W4 and W5. Failures remain failures; there is no retry-until-pass policy.
4. `mac-installed-package` requires an explicit successful installation output from the native job. Native and package operations share one disposable hosted Mac allocation to avoid competing capacity requests; the package operation independently builds and installs the exact candidate using Homebrew, makes the original build tree unavailable, then exercises the installed binaries, manifest hashes, bundled helpers, CPU and Metal operations, diagnostics and cleanup. This contract deliberately requires no model download or personal storage.
5. `approval-storage-linux-arm64` retains the complete Linux approval/storage collector inside this workflow, so the merge gate enforces its outcome too.
6. `ci-required` always runs and requires all five contracts to succeed. Missing, skipped, cancelled and failed results cannot pass. Configure main's required status checks to include this GitHub Actions check; retaining the existing native check adds protection while migrating.

Pull-request revisions cancel superseded runs because the hosted VMs are disposable. Main pushes remain ordered. Jobs carry candidate provenance and retain failure evidence for 30 days. No credentials persist in checkout and no native build cache is shared across untrusted revisions.

## Physical and model qualification

A green source/package CI run does **not** qualify physical power monitoring, full-checkpoint inference, M9 memory, or the 14-profile M3 campaign. Those are release acceptance measurements, with unchanged bounds. The old local-runner workflows are removed; the maintained operator entry points remain:

- `scripts/homebrew/ci.mjs` (default, without `--package-only`) requires physical IOReport counters and the pinned real Qwen3 model. It retains the installed-model stream, tool/plugin and cleanup checks.
- `ts/cli/scripts/qwen3_end_to_end_stream.sh`, `session_restart_real_model.sh` and `phase2_tool_loop_real_model.sh` retain real streaming, restart/KV/history and plugin/tool-loop acceptance.
- `scripts/large_model_acceptance.sh` retains the real 4B/14B M9 contract and its memory limits.
- `scripts/ci/m3_native_matrix.py` retains numerical, behavioral and qualification thresholds. See [operator instructions](../scripts/ci/README.md).

Run these explicitly on an authorized physical machine with pinned assets, under the normal host lease, against an immutable candidate. Archive the terminal receipts and exact binary/model hashes before making release claims. No scheduled personal-machine runner or full model campaign is started automatically.

Installed package CI accepts unavailable IOReport counters only when the OS identifies a VirtualMac and the native sampler reports the exact known unsupported-channel error, with null timing/power counters and no CPU cluster samples. A broken sampler, malformed report, fabricated zeros, or unavailable counters on physical hardware fails. Default physical acceptance still requires real finite power readings, positive sample duration and the current effective UID.

## Open findings

The prior main W5 broker recovery EIO has not been explained or fixed. Equivalent baseline and instrumented broker suites passed; diagnostics now preserve the failure branch and native sweep syscall/identity evidence if it recurs. The test and capacity/security thresholds remain enforced by hosted native CI. Passing replays cannot close this finding.

Retiring the local service requires unloading and disabling `io.metallurgy.alloy-vm-controller`, confirming no active runner/VM remains, and retaining recovery/model assets. Do not erase the personal Mac, model assets, evidence or preserved work to uninstall a runner.
