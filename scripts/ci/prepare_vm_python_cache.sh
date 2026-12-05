#!/bin/bash
# setup-python's macOS binaries require this fixed installation prefix.
# Prepare it only inside a disposable macOS VM, never on a physical Mac.
set -euo pipefail
model="$(/usr/sbin/sysctl -n hw.model)"
if [[ ! "$model" =~ ^VirtualMac[0-9]+,[0-9]+$ ]]; then
  echo "Refusing Python tool-cache preparation outside a macOS VM: $model" >&2
  exit 1
fi
sudo -n /usr/bin/install -d -m 0700 -o "$(id -un)" -g "$(id -gn)" /Users/runner/hostedtoolcache
