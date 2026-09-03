#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export LD_LIBRARY_PATH=/workspace/nccl/build/lib:/workspace/.nccl-gin-runtime/ompi4/lib:/usr/local/cuda/lib64
export NCCL_NVLS_ENABLE=0
export NCCL_SYM_KERNEL=AllReduce_AGxLL_R
export NCCL_AGXLL_TRACE=1
export NCCL_AGXLL_TRACE_CAPACITY=262144

for size in 8 4096 8192 16384 32768; do
  export NCCL_AGXLL_TRACE_FILE="/workspace/nccl-tests/agxll_trace_${size}B"
  echo "=== ${size} bytes ==="

  env -u NCCL_SYM_CTAS \
    /workspace/.nccl-gin-runtime/ompi4/bin/mpirun \
    --allow-run-as-root --bind-to none --map-by slot -np 8 \
    -x CUDA_VISIBLE_DEVICES -x LD_LIBRARY_PATH \
    -x NCCL_NVLS_ENABLE -x NCCL_SYM_KERNEL \
    -x NCCL_AGXLL_TRACE -x NCCL_AGXLL_TRACE_CAPACITY -x NCCL_AGXLL_TRACE_FILE \
    /workspace/nccl-tests/build_mpi/all_reduce_perf \
    -b "${size}" -e "${size}" -f 2 -g 1 -d float -o sum \
    -w 5 -n 10 -D 0 -R 2 -c 1
done
