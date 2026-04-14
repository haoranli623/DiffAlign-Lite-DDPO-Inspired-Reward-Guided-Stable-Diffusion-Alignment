#!/usr/bin/env bash
ROOT_DIR="/mnt/NAS/data/hl5757/diffalign_sd15"
export DIFFALIGN_ROOT="${ROOT_DIR}"
export PYTHONNOUSERSITE=1
unset PYTHONHOME
export PYTHONPATH="/mnt/NAS/data/hl5757/diffalign_sd15/.pkg_cuda124/local/lib/python3.10/dist-packages:${ROOT_DIR}:${PYTHONPATH:-}"
export PATH="/mnt/NAS/data/hl5757/diffalign_sd15/.pkg_cuda124/local/bin:${PATH}"
export HF_HOME="${ROOT_DIR}/data/raw/hf_home"
export HF_DATASETS_CACHE="${ROOT_DIR}/data/raw/hf_home/datasets"
export HUGGINGFACE_HUB_CACHE="${ROOT_DIR}/data/raw/hf_home/hub"
export TRANSFORMERS_CACHE="${ROOT_DIR}/data/raw/hf_home/transformers"
