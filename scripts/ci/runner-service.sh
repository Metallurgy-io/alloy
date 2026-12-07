#!/bin/sh
set -eu
# This compatibility entry point must never reactivate the retired host runner.
case "${1:-}" in
  start|install)
    echo "The persistent host runner is retired. Use the protected VM controller; this command cannot activate a host runner." >&2
    exit 1
    ;;
esac
control=/Library/AlloyCI/releases/98da78d31311024191fac8e02751f2bfd3a5457a/runner-service.sh
if [ ! -f "$control" ]; then
  echo "Protected runner supervision is not installed: $control" >&2
  exit 1
fi
exec /bin/bash "$control" "$@"
