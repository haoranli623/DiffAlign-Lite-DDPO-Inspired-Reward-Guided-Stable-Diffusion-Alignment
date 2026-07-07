#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="/mnt/NAS/data/hl5757/diffalign_sd15"
source "${ROOT_DIR}/scripts/activate_env.sh"
PYTHON_BIN="${PYTHON_BIN:-python3.10}"
exec "${PYTHON_BIN}" -m accelerate.commands.launch "$@"
