#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
LOCAL_PREFIX="${ROOT_DIR}/.pkg_cuda124"
SITE_PACKAGES="$("${PYTHON_BIN}" - <<PY
import sysconfig
prefix = r"${LOCAL_PREFIX}"
print(sysconfig.get_path("purelib", vars={"base": prefix, "platbase": prefix}))
PY
)"
BIN_DIR="$("${PYTHON_BIN}" - <<PY
import sysconfig
prefix = r"${LOCAL_PREFIX}"
print(sysconfig.get_path("scripts", vars={"base": prefix, "platbase": prefix}))
PY
)"
CONSTRAINTS_FILE="${ROOT_DIR}/.setup_constraints.txt"

cd "${ROOT_DIR}"

cat > "${ROOT_DIR}/scripts/activate_env.sh" <<EOF
#!/usr/bin/env bash
ROOT_DIR="${ROOT_DIR}"
export DIFFALIGN_ROOT="\${ROOT_DIR}"
export PYTHONNOUSERSITE=1
unset PYTHONHOME
export PYTHONPATH="${SITE_PACKAGES}:\${ROOT_DIR}:\${PYTHONPATH:-}"
export PATH="${BIN_DIR}:\${PATH}"
export HF_HOME="\${ROOT_DIR}/data/raw/hf_home"
export HF_DATASETS_CACHE="\${ROOT_DIR}/data/raw/hf_home/datasets"
export HUGGINGFACE_HUB_CACHE="\${ROOT_DIR}/data/raw/hf_home/hub"
export TRANSFORMERS_CACHE="\${ROOT_DIR}/data/raw/hf_home/transformers"
EOF
chmod +x "${ROOT_DIR}/scripts/activate_env.sh"

cat > "${ROOT_DIR}/scripts/accelerate_local.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="${ROOT_DIR}"
source "\${ROOT_DIR}/scripts/activate_env.sh"
exec "${PYTHON_BIN}" -m accelerate.commands.launch "\$@"
EOF
chmod +x "${ROOT_DIR}/scripts/accelerate_local.sh"

cat > "${CONSTRAINTS_FILE}" <<EOF
torch==2.6.0+cu124
torchvision==0.21.0+cu124
EOF

"${PYTHON_BIN}" -m pip install --disable-pip-version-check --prefix "${LOCAL_PREFIX}" \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  torch==2.6.0 torchvision==0.21.0
"${PYTHON_BIN}" -m pip install --disable-pip-version-check --prefix "${LOCAL_PREFIX}" \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  -r requirements.txt \
  -c "${CONSTRAINTS_FILE}"

rm -f "${CONSTRAINTS_FILE}"

mkdir -p "${ROOT_DIR}/data/raw/hf_home"

cat <<EOF
Environment ready.
Activate with:
  source ${ROOT_DIR}/scripts/activate_env.sh

Use Python as:
  ${PYTHON_BIN}

Use Accelerate as:
  ${ROOT_DIR}/scripts/accelerate_local.sh
EOF
