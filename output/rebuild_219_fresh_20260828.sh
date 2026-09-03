#!/usr/bin/env bash
set -euo pipefail

CUDA_HOME=/usr/local/cuda
MPI_HOME=/workspace/.nccl-gin-runtime/ompi4
NCCL_SRC=/workspace/nccl
NCCL_HOME=/workspace/nccl/build
TESTS_SRC=/workspace/nccl-tests
TESTS_BUILD=/workspace/nccl-tests/build_mpi
GENCODE='-gencode=arch=compute_90,code=sm_90'

[[ "$(realpath "$NCCL_SRC")" == /workspace/nccl ]]
[[ "$(realpath "$TESTS_SRC")" == /workspace/nccl-tests ]]
[[ ! -e "$NCCL_HOME" ]]
[[ ! -e "$TESTS_BUILD" ]]
[[ -x "$MPI_HOME/bin/mpirun" ]]

make -C "$NCCL_SRC" -j"$(nproc)" src.build \
  CUDA_HOME="$CUDA_HOME" NVCC_GENCODE="$GENCODE" \
  2>&1 | tee /workspace/nccl_build_20260828.log

make -C "$TESTS_SRC" -j8 MPI=1 \
  MPI_HOME="$MPI_HOME" CUDA_HOME="$CUDA_HOME" NCCL_HOME="$NCCL_HOME" \
  NVCC_GENCODE="$GENCODE" BUILDDIR="$TESTS_BUILD" \
  2>&1 | tee /workspace/nccl_tests_build_20260828.log

export LD_LIBRARY_PATH="$NCCL_HOME/lib:$MPI_HOME/lib:/workspace/.nccl-gin-runtime/ucx/lib:$CUDA_HOME/lib64"

echo '=== ARTIFACTS ==='
sha256sum "$NCCL_HOME/lib/libnccl.so.2" "$TESTS_BUILD/all_reduce_perf"
ldd "$TESTS_BUILD/all_reduce_perf" | grep libnccl

echo '=== WORKSPACE COPIES ==='
find /workspace -type f -name 'libnccl.so.2.*' -print
find /workspace -type f -name all_reduce_perf -print
