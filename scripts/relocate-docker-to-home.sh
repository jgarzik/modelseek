#!/usr/bin/env bash
# Safely relocate Docker's data-root from /var/lib/docker (on /) to
# /home/docker-data (on /home), preserving existing images, volumes, and
# /etc/docker/daemon.json settings (including the nvidia runtime).
#
# Usage:
#   sudo ./scripts/relocate-docker-to-home.sh [--target /home/docker-data]

set -euo pipefail

TARGET="/home/docker-data"
DAEMON_JSON="/etc/docker/daemon.json"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            TARGET="${2:?missing path after --target}"
            shift 2
            ;;
        -h|--help)
            sed -n '2,9p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if [[ "${EUID}" -ne 0 ]]; then
    echo "ERROR: Run this script with sudo: sudo $0" >&2
    exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
    echo "ERROR: docker CLI not found in PATH." >&2
    exit 1
fi

if ! command -v rsync >/dev/null 2>&1; then
    echo "ERROR: rsync is required to preserve overlay2 metadata." >&2
    exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
    echo "ERROR: python3 is required to safely merge ${DAEMON_JSON}." >&2
    exit 1
fi

CURRENT_ROOT="$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || echo '/var/lib/docker')"
if [[ "${CURRENT_ROOT}" == "${TARGET}" ]]; then
    echo "Docker is already using data-root '${TARGET}'. Nothing to do."
    df -h "${TARGET}"
    exit 0
fi

# Verify target parent lives on a non-root mount with ample free space.
TARGET_PARENT="$(dirname "${TARGET}")"
mkdir -p "${TARGET_PARENT}"
TARGET_MOUNT="$(df --output=target "${TARGET_PARENT}" | tail -n 1 | xargs)"
if [[ "${TARGET_MOUNT}" == "/" ]]; then
    echo "ERROR: Target '${TARGET}' resolves to root filesystem '/'. Aborting." >&2
    exit 1
fi

AVAIL_KB="$(df --output=avail "${TARGET_PARENT}" | tail -n 1 | xargs)"
USED_KB="$(du -sk "${CURRENT_ROOT}" 2>/dev/null | awk '{print $1}' || echo 0)"
REQUIRED_KB="$(( USED_KB + 20 * 1024 * 1024 ))"
if [[ "${AVAIL_KB}" -lt "${REQUIRED_KB}" ]]; then
    echo "ERROR: Insufficient free space on '${TARGET_MOUNT}' (avail=${AVAIL_KB} KiB, need>=${REQUIRED_KB} KiB)." >&2
    exit 1
fi

echo "==> Current Docker root : ${CURRENT_ROOT} (~$(( USED_KB / 1024 / 1024 )) GiB)"
echo "==> Target Docker root  : ${TARGET} (mount=${TARGET_MOUNT}, avail=$(( AVAIL_KB / 1024 / 1024 )) GiB)"

echo "==> Stopping Docker service and socket..."
systemctl stop docker.service docker.socket

echo "==> Syncing ${CURRENT_ROOT}/ -> ${TARGET}/ (preserving xattrs/hardlinks/numeric IDs)..."
mkdir -p "${TARGET}"
chmod 0710 "${TARGET}"
rsync -aHAX --numeric-ids --delete --info=progress2 "${CURRENT_ROOT}/" "${TARGET}/"

echo "==> Updating ${DAEMON_JSON} (preserving existing keys such as nvidia runtime)..."
mkdir -p "$(dirname "${DAEMON_JSON}")"
if [[ -f "${DAEMON_JSON}" ]]; then
    BACKUP="${DAEMON_JSON}.bak.$(date +%Y%m%d%H%M%S)"
    cp -a "${DAEMON_JSON}" "${BACKUP}"
    echo "    Backed up existing daemon.json to ${BACKUP}"
fi

python3 - "${DAEMON_JSON}" "${TARGET}" <<'PYEOF'
import json, os, sys, tempfile

path, target = sys.argv[1], sys.argv[2]
data = {}
if os.path.exists(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
        if raw:
            data = json.loads(raw)

data["data-root"] = target

fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".daemon.json.")
try:
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, sort_keys=True)
        f.write("\n")
    os.chmod(tmp_path, 0o644)
    os.replace(tmp_path, path)
except Exception:
    os.unlink(tmp_path)
    raise
PYEOF

echo "==> Starting Docker..."
systemctl start docker.socket docker.service

NEW_ROOT="$(docker info --format '{{.DockerRootDir}}')"
echo "==> Verified DockerRootDir: ${NEW_ROOT}"
if [[ "${NEW_ROOT}" != "${TARGET}" ]]; then
    echo "ERROR: Expected DockerRootDir='${TARGET}', got '${NEW_ROOT}'." >&2
    exit 1
fi

echo "==> Verifying NVIDIA runtime presence..."
if docker info --format '{{json .Runtimes}}' | grep -q '"nvidia"'; then
    echo "    nvidia runtime: OK"
else
    echo "WARNING: nvidia runtime not listed in docker info; inspect ${DAEMON_JSON}." >&2
fi

echo
echo "SUCCESS! Docker now stores all images, containers, and layers under ${TARGET}."
df -h / "${TARGET}"
echo
echo "Your previous data remains untouched at ${CURRENT_ROOT} as a backup."
echo "Once you have verified your containers/images (e.g. 'docker images'),"
echo "reclaim root disk space manually with:"
echo "    sudo rm -rf ${CURRENT_ROOT}"
