#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Nebius Cloud H100/H200/B200 HALO v1.3.0 waterfall launcher with persistent cache mount.
set -euo pipefail

GPU="${GPU:-H200}"
ROW="${ROW:-inkling2-mini-sft-lora-1gpu}"
STAGES="${STAGES:-baseline,glu,frozen_bank,silitok,all}"
POINTS="${POINTS:-1024x1}"
TIMEOUT_S="${TIMEOUT_S:-600}"
CACHE_DIR="${CACHE_DIR:-/var/tmp/wc-opti-cache}"
HALO_COMMIT="2e91de0e3aab1387d608845ecc3ec119c7924775"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --row) ROW="$2"; shift 2 ;;
    --stages) STAGES="$2"; shift 2 ;;
    --points) POINTS="$2"; shift 2 ;;
    --timeout) TIMEOUT_S="$2"; shift 2 ;;
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

case "${GPU^^}" in
  H100|H200) IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0" ;;
  B200|B300) IMAGE="public.ecr.aws/whitecircle/halo:blackwell-1.3.0" ;;
  *) echo "Unsupported HALO GPU SKU: ${GPU}" >&2; exit 2 ;;
esac

if (( TIMEOUT_S <= 0 || TIMEOUT_S > 1740 )); then
  echo "TIMEOUT_S must be in (0, 1740] (<30m rerun cap), got ${TIMEOUT_S}" >&2
  exit 2
fi

if (( DRY_RUN == 1 )); then
  cat <<EOF
{
  "schema": "wc-opti-nebius-plan/v1",
  "gpu": "${GPU^^}",
  "image": "${IMAGE}",
  "halo_pinned_commit": "${HALO_COMMIT}",
  "row": "${ROW}",
  "stages": "${STAGES}",
  "points": "${POINTS}",
  "timeout_s": ${TIMEOUT_S},
  "cache_mount": "${CACHE_DIR}:/vol",
  "report_to": "none"
}
EOF
  exit 0
fi

mkdir -p "${CACHE_DIR}"/{hf,uv,inductor,triton,scratch,runs,ref-root}
exec timeout "${TIMEOUT_S}" docker run --rm --gpus all --ipc=host \
  -v "${CACHE_DIR}:/vol" \
  -e HF_HOME=/vol/hf \
  -e HF_DATASETS_CACHE=/vol/hf/datasets \
  -e UV_CACHE_DIR=/vol/uv \
  -e TORCHINDUCTOR_CACHE_DIR=/vol/inductor \
  -e TRITON_CACHE_DIR=/vol/triton \
  -e HALO_SCRATCH=/vol/scratch \
  -e PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint bash "${IMAGE}" -lc \
  "git clone --depth 1 --branch competition https://github.com/whitecircle/halo.git /vol/halo-src 2>/dev/null || true; \
   git -C /vol/halo-src checkout ${HALO_COMMIT}; \
   cd /vol/halo-src && python3 -B scripts/benchmarks/reference/compare.py measure ${ROW} --points=${POINTS} --root=/vol/ref-root --out=/vol/runs/${ROW}"
