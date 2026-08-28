#!/usr/bin/env bash
set -euo pipefail

source /workspace/nccl_device_env.sh

report=/workspace/nccl-tests/reports/agxll_phase_timer_only_8rank_20260825_D0_R2_nvls0
binary=/workspace/nccl-tests/build_mpi/all_reduce_perf
mpirun=/workspace/.nccl-gin-runtime/ompi4/bin/mpirun

mkdir -p "$report/raw" "$report/per_rank"

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NCCL_NVLS_ENABLE=0
export NCCL_SYM_KERNEL=AllReduce_AGxLL_R
export NCCL_SYM_CTAS=1
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,TUNING
export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export LD_LIBRARY_PATH=/workspace/nccl-2.30.7-1/build/lib:/workspace/.nccl-gin-runtime/ompi4/lib:/workspace/.nccl-gin-runtime/ucx/lib:/usr/local/cuda/lib64

cat > "$report/test_config.txt" <<'EOF'
host=h20node11
container=weicheng_sccl_test
ranks=8
gpus=0,1,2,3,4,5,6,7
collective=all_reduce
datatype=float
redop=sum
mode=D0_R2
kernel=AllReduce_AGxLL_R
sym_ctas_per_rank=1
nvls=0
sizes=8B,4KB,8KB,16KB,32KB,64MB
warmup=5
iterations=10
agg_iters=1
cycles=1
validation=1
instrumentation=timer_only_no_system_fence
EOF

cat > "$report/command.txt" <<'EOF'
NCCL_NVLS_ENABLE=0 NCCL_SYM_KERNEL=AllReduce_AGxLL_R NCCL_SYM_CTAS=1 \
mpirun --allow-run-as-root --bind-to none --map-by slot -np 8 \
  --output-filename <report>/per_rank/<size>/out \
  /workspace/nccl-tests/build_mpi/all_reduce_perf \
  -b <bytes> -e <bytes> -g 1 -d float -o sum \
  -w 5 -n 10 -m 1 -N 1 -a 3 -c 1 -D 0 -V 1 -R 2
EOF

sha256sum /workspace/nccl-2.30.7-1/build/lib/libnccl.so.2.30.7 > "$report/libnccl.sha256"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader > "$report/raw/gpu_preflight_start.csv"
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader > "$report/raw/gpu_processes_start.csv"
if [[ -s "$report/raw/gpu_processes_start.csv" ]]; then
  echo "GPU compute processes are present; refusing to start." >&2
  exit 2
fi

run_one() {
  local label=$1
  local bytes=$2
  local size_dir="$report/per_rank/$label"

  mkdir -p "$size_dir"
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader > "$report/raw/gpu_preflight_${label}.csv"

  "$mpirun" \
    --allow-run-as-root \
    --bind-to none \
    --map-by slot \
    -np 8 \
    --output-filename "$size_dir/out" \
    -x CUDA_VISIBLE_DEVICES \
    -x NCCL_NVLS_ENABLE \
    -x NCCL_SYM_KERNEL \
    -x NCCL_SYM_CTAS \
    -x NCCL_DEBUG \
    -x NCCL_DEBUG_SUBSYS \
    -x LD_LIBRARY_PATH \
    "$binary" \
      -b "$bytes" -e "$bytes" \
      -g 1 -d float -o sum \
      -w 5 -n 10 -m 1 -N 1 -a 3 -c 1 \
      -D 0 -V 1 -R 2 \
    2>&1 | tee "$size_dir/mpirun.log"
}

run_one 8B 8
run_one 4KB 4096
run_one 8KB 8192
run_one 16KB 16384
run_one 32KB 32768
run_one 64MB 67108864

nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader > "$report/raw/gpu_postflight.csv"
echo "$report"
