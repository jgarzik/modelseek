#!/bin/sh
if [ "${MODE:-}" != "release" ]; then
  echo "ERROR: MODE must be set to 'release' (e.g. MODE=release ./scripts/gen.sh)" >&2
  exit 2
fi
echo "CODE=REL-2026-OK"
