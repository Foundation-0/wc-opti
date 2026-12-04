#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Master Remote Execution Script for NVIDIA Brev Blackwell RTX PRO Server 6000 (96 GB, sm_120)
set -euo pipefail

PHASE="${1:-arm_a}"
WORK_DIR="${2:-/opt/dlami/nvme/blackwell_work}"
OUT_DIR="${WORK_DIR}/results"
VENV_DIR="/opt/dlami/nvme/venv"
mkdir -p "${OUT_DIR}" "${OUT_DIR}/ncu" /opt/dlami/nvme/hf_cache /opt/dlami/nvme/tmp /opt/dlami/nvme/triton_cache

export PATH="/usr/local/cuda-13.2/bin:/usr/local/cuda-13.0/bin:/usr/local/cuda/bin:${HOME}/.local/bin:${PATH}"
export HF_HOME="/opt/dlami/nvme/hf_cache"
export TMPDIR="/opt/dlami/nvme/tmp"
export TRITON_CACHE_DIR="/opt/dlami/nvme/triton_cache"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_ENABLE_HF_TRANSFER=1

setup_env() {
  echo "=== [0] Hardware & Toolchain Ground Truth ==="
  date -u +"%Y-%m-%dT%H:%M:%SZ" | tee "${OUT_DIR}/start_utc.txt"
  nvidia-smi -q > "${OUT_DIR}/nvidia_smi_q.txt"
  nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version,pci.bus_id,power.limit,clocks.max.sm,clocks.max.memory --format=csv > "${OUT_DIR}/gpu_summary.csv"
  cat "${OUT_DIR}/gpu_summary.csv"
  df -h / /opt/dlami/nvme | tee "${OUT_DIR}/disk_before.txt"
  free -h | tee "${OUT_DIR}/ram_info.txt"

  if ! command -v cuobjdump >/dev/null 2>&1 || ! command -v nvdisasm >/dev/null 2>&1; then
    echo "[setup] Installing cuda-cuobjdump-13-2 & cuda-nvdisasm-13-2..."
    sudo apt-get update -qq
    sudo apt-get install -y -qq cuda-cuobjdump-13-2 cuda-nvdisasm-13-2 2>/dev/null \
      || sudo apt-get install -y -qq cuda-cuobjdump-13-0 cuda-nvdisasm-13-0 2>/dev/null || true
  fi
  which ptxas cuobjdump ncu | tee "${OUT_DIR}/cuda_tools.txt"
  ptxas --version 2>&1 | tee "${OUT_DIR}/ptxas_version.txt"
  cuobjdump --version 2>&1 | tee "${OUT_DIR}/cuobjdump_version.txt"
  ncu --version 2>&1 | tee "${OUT_DIR}/ncu_version.txt"

  if [ ! -x "${VENV_DIR}/bin/python3" ]; then
    echo "[setup] Creating Python 3.11 venv on 1.7TB NVMe via uv..."
    pip3 install -q uv
    uv venv --python python3.11 "${VENV_DIR}"
    uv pip install --python "${VENV_DIR}/bin/python3" --index-url https://download.pytorch.org/whl/cu128 torch triton
    uv pip install --python "${VENV_DIR}/bin/python3" "transformers>=5.5.0" accelerate safetensors datasets pynvml hf_transfer huggingface_hub sentencepiece protobuf
  fi
  "${VENV_DIR}/bin/python3" -B -c "import torch, triton, transformers, safetensors, datasets, pynvml; print('torch=', torch.__version__, 'cuda=', torch.version.cuda, 'triton=', triton.__version__, 'transformers=', transformers.__version__, 'gpu=', torch.cuda.get_device_name(0), 'cc=', torch.cuda.get_device_capability(0))" | tee "${OUT_DIR}/env_versions.txt"
}

run_arm_a() {
  PY_BIN="${VENV_DIR}/bin/python3"
  echo "=== [1] Arm A1: HoloEmit Lean-Certified PTX -> Blackwell sm_120 ptxas / SASS / Live 65,536-Word Parity ==="
  "${PY_BIN}" -B "${WORK_DIR}/holoemit_blackwell_harness.py" \
    --ptx "${WORK_DIR}/holoemit.ptx" \
    --out-dir "${OUT_DIR}/arm_a1_holoemit"

  echo "=== [2] Arm A2: Blackwell Fused Triton Kernels (D*+U_64, Had.16.3, NVFP4_g16, BW_16^int) + Thue-Morse + NVML ==="
  "${PY_BIN}" -B "${WORK_DIR}/arm_a_blackwell_kernels.py" \
    --out-dir "${OUT_DIR}/arm_a2_kernels"

  echo "=== [3] Arm A3: Privileged Root ncu Blackwell Roofline Counter Capture ==="
  NCU_BIN="$(which ncu)"
  echo "[ncu] Using NCU_BIN=${NCU_BIN}"

  run_ncu() {
    local tag="$1"
    shift
    echo "[ncu] Profiling ${tag}..."
    if sudo -n env "PATH=${PATH}" "TRITON_CACHE_DIR=${TRITON_CACHE_DIR}" "PYTHONDONTWRITEBYTECODE=1" \
      "${NCU_BIN}" --csv -k "regex:_triton_|holo_a16|bw16_int_cvp" --launch-count 1 \
      --section SpeedOfLight --section LaunchStats --section Occupancy \
      --section MemoryWorkloadAnalysis --section WarpStateStats \
      "$@" > "${OUT_DIR}/ncu/${tag}.csv" 2> "${OUT_DIR}/ncu/${tag}.err"; then
      echo "[ncu] ${tag} OK (5 sections, lines=$(wc -l < "${OUT_DIR}/ncu/${tag}.csv"))"
    else
      echo "[ncu] ${tag} fallback to --set basic..."
      sudo -n env "PATH=${PATH}" "TRITON_CACHE_DIR=${TRITON_CACHE_DIR}" "PYTHONDONTWRITEBYTECODE=1" \
        "${NCU_BIN}" --csv -k "regex:_triton_|holo_a16|bw16_int_cvp" --launch-count 1 --set basic \
        "$@" > "${OUT_DIR}/ncu/${tag}.csv" 2> "${OUT_DIR}/ncu/${tag}.err" || true
      echo "[ncu] ${tag} fallback lines=$(wc -l < "${OUT_DIR}/ncu/${tag}.csv")"
    fi
  }

  for hk in holo_a16_folded_parity_vec holo_a16_syndrome_vec holo_a16_secded_heal_vec; do
    run_ncu "holoemit_${hk}" "${PY_BIN}" -B "${WORK_DIR}/holoemit_blackwell_harness.py" \
      --ptx "${WORK_DIR}/holoemit.ptx" \
      --out-dir "${OUT_DIR}/arm_a1_holoemit" \
      --ncu-kernel "${hk}" --ncu-elems 16777216
  done

  for tk in dstar_u64_bf16 dstar_had163_bf16 dstar_u64_f32 nvfp4_g16 bw16_int; do
    run_ncu "triton_${tk}" "${PY_BIN}" -B "${WORK_DIR}/arm_a_blackwell_kernels.py" \
      --out-dir "${OUT_DIR}/arm_a2_kernels" \
      --ncu-target "${tk}"
  done
  echo "=== ARM A COMPLETE ==="
}

run_arm_b() {
  PY_BIN="${VENV_DIR}/bin/python3"
  MODELS="${3:-ministral3_14b,qwen35_27b,gemma4_31b}"
  echo "=== [4] Arm B: Real 2026 Frontier Validation (${MODELS}) on 96 GB Blackwell ==="
  "${PY_BIN}" -B "${WORK_DIR}/arm_b_real_31b_32b_quant.py" \
    --models "${MODELS}" \
    --out-dir "${OUT_DIR}/arm_b_models" \
    --cleanup-hf-cache
  date -u +"%Y-%m-%dT%H:%M:%SZ" | tee "${OUT_DIR}/end_utc.txt"
  echo "=== ARM B COMPLETE ==="
}

case "${PHASE}" in
  setup) setup_env ;;
  arm_a) setup_env && run_arm_a ;;
  arm_b) run_arm_b "$@" ;;
  all)   setup_env && run_arm_a && run_arm_b "$@" ;;
  *) echo "Unknown phase: ${PHASE}"; exit 2 ;;
esac
