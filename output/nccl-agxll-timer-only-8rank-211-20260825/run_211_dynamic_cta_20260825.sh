#!/usr/bin/env bash
set -euo pipefail

source /workspace/nccl_device_env.sh

REPORT=/workspace/nccl-tests/reports/agxll_phase_timer_only_dynamic_cta_8rank_211_20260825_D0_R2_nvls0
MPI=/workspace/.nccl-gin-runtime/ompi4/bin/mpirun
PERF=/workspace/nccl-tests/build_mpi/all_reduce_perf
NCCL_ROOT=/workspace/nccl-2.30.7-1/build

test -x "$MPI"
test -x "$PERF"
mkdir -p "$REPORT/per_rank"

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NCCL_NVLS_ENABLE=0
export NCCL_SYM_KERNEL=AllReduce_AGxLL_R
unset NCCL_SYM_CTAS
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,TUNING
export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export LD_LIBRARY_PATH="$NCCL_ROOT/lib:${LD_LIBRARY_PATH:-}"

{
  echo "host=$(hostname)"
  echo "date=$(date --iso-8601=seconds)"
  echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  echo "NCCL_NVLS_ENABLE=$NCCL_NVLS_ENABLE"
  echo "NCCL_SYM_KERNEL=$NCCL_SYM_KERNEL"
  echo "NCCL_SYM_CTAS=${NCCL_SYM_CTAS-unset}"
  echo "mode=D0_R2"
  echo "warmup=5"
  echo "iterations=10"
  echo "cta_override=none"
  sha256sum "$NCCL_ROOT/lib/libnccl.so.2.30.7" "$PERF"
  ldd "$PERF"
} > "$REPORT/run_config.txt"

cat > "$REPORT/command.txt" <<'EOF'
NCCL_NVLS_ENABLE=0 NCCL_SYM_KERNEL=AllReduce_AGxLL_R NCCL_SYM_CTAS=<unset>
mpirun --allow-run-as-root --bind-to none --map-by slot -np 8
  --output-filename <report>/per_rank/<size>/out
  /workspace/nccl-tests/build_mpi/all_reduce_perf
  -b <bytes> -e <bytes> -g 1 -d float -o sum
  -w 5 -n 10 -m 1 -N 1 -a 3 -c 1 -D 0 -R 2
EOF

nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv > "$REPORT/container_preflight.csv" || true

sizes=(8 4096 8192 16384 32768 67108864)
labels=(8B 4KB 8KB 16KB 32KB 64MB)

for i in "${!sizes[@]}"; do
  bytes=${sizes[$i]}
  label=${labels[$i]}
  size_dir="$REPORT/per_rank/$label"
  mkdir -p "$size_dir"
  echo "BEGIN $label bytes=$bytes $(date --iso-8601=seconds)" | tee "$size_dir/status.txt"
  "$MPI" --allow-run-as-root --bind-to none --map-by slot -np 8 \
    --output-filename "$size_dir/out" \
    -x CUDA_VISIBLE_DEVICES \
    -x NCCL_NVLS_ENABLE \
    -x NCCL_SYM_KERNEL \
    -x NCCL_DEBUG \
    -x NCCL_DEBUG_SUBSYS \
    -x LD_LIBRARY_PATH \
    "$PERF" \
    -b "$bytes" -e "$bytes" -g 1 -d float -o sum \
    -w 5 -n 10 -m 1 -N 1 -a 3 -c 1 -D 0 -R 2 \
    2>&1 | tee "$size_dir/mpirun.log"
  echo "END $label $(date --iso-8601=seconds)" | tee -a "$size_dir/status.txt"
done

nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv > "$REPORT/container_postflight.csv" || true
echo "$REPORT"
