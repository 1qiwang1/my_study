#!/usr/bin/env bash
set -euo pipefail

env -u NCCL_SYM_CTAS \
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  LD_LIBRARY_PATH=/workspace/nccl/build/lib:/workspace/.nccl-gin-runtime/ompi4/lib:/workspace/.nccl-gin-runtime/ucx/lib:/usr/local/cuda/lib64 \
  NCCL_NVLS_ENABLE=0 \
  NCCL_SYM_KERNEL=AllReduce_AGxLL_R \
  /workspace/.nccl-gin-runtime/ompi4/bin/mpirun \
  --allow-run-as-root --bind-to none --map-by slot -np 8 \
  -x CUDA_VISIBLE_DEVICES -x LD_LIBRARY_PATH \
  -x NCCL_NVLS_ENABLE -x NCCL_SYM_KERNEL \
  /workspace/nccl-tests/build_mpi/all_reduce_perf \
  -b 4 -e 1M -f 2 -g 1 -d float -o sum \
  -w 100 -n 1000 -N 2 -G 0 -I 0 -c 1 -D 0 -R 2
