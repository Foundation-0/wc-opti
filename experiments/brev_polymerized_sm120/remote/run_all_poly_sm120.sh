#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Master Remote Execution Script for EXP-BREV-POLYMERIZED-SM120 on NVIDIA Brev Blackwell sm_120
# Post-run R2 hardening (P2-8, P2-11): no re-execution; frozen results/ were produced by the live sm_120 run.
set -euo pipefail

PHASE="${1:-all}"
if [ -n "${2:-}" ]; then
  WORK_DIR="${2}"
elif [ -d "/opt/dlami/nvme" ]; then
  WORK_DIR="/opt/dlami/nvme/poly_sm120_work"
else
  WORK_DIR="/tmp/poly_sm120_work"
fi
OUT_DIR="${WORK_DIR}/results"
VENV_DIR="${WORK_DIR}/venv"
mkdir -p "${OUT_DIR}" "${OUT_DIR}/arm1_holoemit_xt07" "${OUT_DIR}/arm2_models_xt08" "${OUT_DIR}/arm3_so3_xt09" "${OUT_DIR}/ncu" \
  "${WORK_DIR}/hf_cache" "${WORK_DIR}/tmp" "${WORK_DIR}/triton_cache"

export PATH="/usr/local/cuda-13.2/bin:/usr/local/cuda-13.0/bin:/usr/local/cuda/bin:${HOME}/.local/bin:${PATH}"
export HF_HOME="${WORK_DIR}/hf_cache"
export TMPDIR="${WORK_DIR}/tmp"
export TRITON_CACHE_DIR="${WORK_DIR}/triton_cache"
export PYTHONDONTWRITEBYTECODE=1
export HF_XET_HIGH_PERFORMANCE=1

setup_env() {
  echo "=== [0] Hardware & Toolchain Ground Truth ==="
  date -u +"%Y-%m-%dT%H:%M:%SZ" | tee "${OUT_DIR}/start_utc.txt"
  nvidia-smi -q > "${OUT_DIR}/nvidia_smi_q.txt"
  nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version,pci.bus_id,power.limit,clocks.max.sm,clocks.max.memory --format=csv > "${OUT_DIR}/gpu_summary.csv"
  cat "${OUT_DIR}/gpu_summary.csv"
  df -h / "${WORK_DIR}" | tee "${OUT_DIR}/disk_before.txt"
  free -h | tee "${OUT_DIR}/ram_info.txt"

  if ! command -v cuobjdump >/dev/null 2>&1 || ! command -v nvdisasm >/dev/null 2>&1; then
    echo "[setup] Installing CUDA 13.x cuda-cuobjdump & cuda-nvdisasm..."
    sudo apt-get update -qq
    sudo apt-get install -y -qq cuda-cuobjdump-13-2 cuda-nvdisasm-13-2 \
      || sudo apt-get install -y -qq cuda-cuobjdump-13-0 cuda-nvdisasm-13-0
  fi
  which ptxas cuobjdump ncu 2>&1 | tee "${OUT_DIR}/cuda_tools.txt" || true
  ptxas --version 2>&1 | tee "${OUT_DIR}/ptxas_version.txt"
  cuobjdump --version 2>&1 | tee "${OUT_DIR}/cuobjdump_version.txt"
  ncu --version 2>&1 | tee "${OUT_DIR}/ncu_version.txt" || true

  if [ ! -x "${VENV_DIR}/bin/python3" ]; then
    echo "[setup] Creating Python 3.11 venv via uv..."
    if ! command -v uv >/dev/null 2>&1; then
      pip3 install -q uv
    fi
    uv venv --python python3.11 "${VENV_DIR}"
    uv pip install --python "${VENV_DIR}/bin/python3" --index-url https://download.pytorch.org/whl/cu128 torch triton
    uv pip install --python "${VENV_DIR}/bin/python3" "transformers>=5.20.0" accelerate safetensors datasets pynvml hf_transfer huggingface_hub sentencepiece protobuf scipy
  fi
  "${VENV_DIR}/bin/python3" -B -c "import torch, triton, transformers, safetensors, datasets, pynvml, scipy; print('torch=', torch.__version__, 'cuda=', torch.version.cuda, 'triton=', triton.__version__, 'transformers=', transformers.__version__, 'gpu=', torch.cuda.get_device_name(0), 'cc=', torch.cuda.get_device_capability(0))" | tee "${OUT_DIR}/env_versions.txt"
}

run_arm1() {
  PY_BIN="${VENV_DIR}/bin/python3"
  echo "=== [1] Arm 1 (XT-07): Live Lean-Proved holoemit U_64 + Tier-1 PTX on sm_120 + RM(1,4)/bent4 ==="
  "${PY_BIN}" -B "${WORK_DIR}/arm1_holoemit_u64_xt07.py" \
    --wht-ptx "${WORK_DIR}/wht_u64_sm120.ptx" \
    --tier1-ptx "${WORK_DIR}/tier1_sm120.ptx" \
    --out-dir "${OUT_DIR}/arm1_holoemit_xt07"

  NCU_BIN="$(which ncu 2>/dev/null || true)"
  if [ -n "${NCU_BIN}" ]; then
    echo "=== [1b] Privileged ncu Roofline Capture on Lean holoemit U_64 & bent4 PTX ==="
    for hk in holo_wht_u64_batched holo_wht_u64_bent4_batched holo_wht_u64_bent6_batched; do
      echo "[ncu] Profiling ${hk}..."
      if sudo -n env "PATH=${PATH}" "PYTHONDONTWRITEBYTECODE=1" \
        "${NCU_BIN}" --csv -k "regex:${hk}" --launch-count 1 \
        --section SpeedOfLight --section LaunchStats --section Occupancy \
        --section MemoryWorkloadAnalysis --section WarpStateStats \
        "${PY_BIN}" -B "${WORK_DIR}/arm1_holoemit_u64_xt07.py" \
          --wht-ptx "${WORK_DIR}/wht_u64_sm120.ptx" \
          --tier1-ptx "${WORK_DIR}/tier1_sm120.ptx" \
          --out-dir "${OUT_DIR}/ncu" \
          --cubin-path "${OUT_DIR}/arm1_holoemit_xt07/holo_wht_u64_batched_sm120.cubin" \
          --ncu-kernel "${hk}" --ncu-tiles 1048576 \
        > "${OUT_DIR}/ncu/${hk}.csv" 2> "${OUT_DIR}/ncu/${hk}.err"; then
        echo "[ncu] ${hk} OK (lines=$(wc -l < "${OUT_DIR}/ncu/${hk}.csv"))"
      else
        echo "[ncu] ${hk} fallback --set basic..."
        sudo -n env "PATH=${PATH}" "PYTHONDONTWRITEBYTECODE=1" \
          "${NCU_BIN}" --csv -k "regex:${hk}" --launch-count 1 --set basic \
          "${PY_BIN}" -B "${WORK_DIR}/arm1_holoemit_u64_xt07.py" \
            --wht-ptx "${WORK_DIR}/wht_u64_sm120.ptx" \
            --tier1-ptx "${WORK_DIR}/tier1_sm120.ptx" \
            --out-dir "${OUT_DIR}/ncu" \
            --cubin-path "${OUT_DIR}/arm1_holoemit_xt07/holo_wht_u64_batched_sm120.cubin" \
            --ncu-kernel "${hk}" --ncu-tiles 1048576 \
          > "${OUT_DIR}/ncu/${hk}.csv" 2> "${OUT_DIR}/ncu/${hk}.err"
      fi
    done
  fi
}

run_arm3() {
  PY_BIN="${VENV_DIR}/bin/python3"
  echo "=== [2] Arm 3 (XT-09): Exact SO(3) Cayley + Palindromic Strang-BCH vs Euler/RedrawFilter + OT-W2 ==="
  "${PY_BIN}" -B "${WORK_DIR}/arm3_so3_cayley_strang_xt09.py" \
    --out-dir "${OUT_DIR}/arm3_so3_xt09"
}

run_arm2() {
  PY_BIN="${VENV_DIR}/bin/python3"
  MODELS="${3:-nemotron_3p5_lightning_30b,qwen35_27b,gemma4_31b}"
  echo "=== [3] Arm 2 (XT-08): 2026 Models True Packed INT4/NVFP4 + Free-Gauge + Constellation + Live Sinkhorn-JVP (${MODELS}) ==="
  "${PY_BIN}" -B "${WORK_DIR}/arm2_2026_models_constellation_ot.py" \
    --models "${MODELS}" \
    --out-dir "${OUT_DIR}/arm2_models_xt08" \
    --cleanup-hf-cache
  date -u +"%Y-%m-%dT%H:%M:%SZ" | tee "${OUT_DIR}/end_utc.txt"
}

case "${PHASE}" in
  setup) setup_env ;;
  arm1)  setup_env && run_arm1 ;;
  arm3)  run_arm3 ;;
  arm2)  run_arm2 "$@" ;;
  all)   setup_env && run_arm1 && run_arm3 && run_arm2 "$@" ;;
  *) echo "Unknown phase: ${PHASE}"; exit 2 ;;
esac
