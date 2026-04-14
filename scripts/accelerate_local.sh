#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="/mnt/NAS/data/hl5757/diffalign_sd15"
source "${ROOT_DIR}/scripts/activate_env.sh"
exec "python3" -m accelerate.commands.launch "$@"
