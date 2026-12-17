#!/usr/bin/env bash
# Reproducibly build the official vla.cpp v1.0.0 CUDA runtime for RTX 5090.
set -Eeuo pipefail

CODE_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$CODE_ROOT/scripts/env.sh"
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
export NVCC_PREPEND_FLAGS=""
conda activate /cluster/data/users/yjy/FlowSpec/tools/vla_cpp_env

CUDA_ENV=/cluster/data/users/yjy/FlowSpec/tools/vla_cpp_env
PYTHON=/cluster/data/users/yjy/FlowSpec/environments/flowspec/bin/python
VLA_SRC=/cluster/data/users/yjy/FlowSpec/artifacts/external_vla_cpp/source
LLAMA_SRC=/cluster/data/users/yjy/FlowSpec/artifacts/external_vla_cpp/llama.cpp-v1.0.0
BUILD=/cluster/data/users/yjy/FlowSpec/artifacts/external_vla_cpp/build-cuda-v1

export PATH="$CUDA_ENV/bin:$PATH"
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export NVCC_PREPEND_FLAGS="-ccbin=$CXX"
export CMAKE_MAKE_PROGRAM="$CUDA_ENV/bin/ninja"

test -x "$CUDA_ENV/bin/nvcc"
test -f "$VLA_SRC/CMakeLists.txt"
test -f "$LLAMA_SRC/ggml/src/ggml-cuda/ggml-cuda.cu"

# FETCHCONTENT_SOURCE_DIR_LLAMA bypasses FetchContent's PATCH_COMMAND, so
# apply the version-matched vla.cpp hook explicitly before CMake configure.
"$PYTHON" "$VLA_SRC/scripts/patch_ggml_cuda_ext_hook.py" "$LLAMA_SRC"
grep -q "vla.cpp: CUDA extension hook" "$LLAMA_SRC/ggml/src/ggml-cuda/ggml-cuda.cu"

if [[ -f "$BUILD/CMakeCache.txt" ]] && ! grep -q '^CMAKE_GENERATOR:INTERNAL=Ninja \
  -DCMAKE_MAKE_PROGRAM="$CMAKE_MAKE_PROGRAM" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$CC" \
  -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_CUDA_COMPILER="$CUDA_ENV/bin/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER="$CXX" \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DFETCHCONTENT_SOURCE_DIR_LLAMA="$LLAMA_SRC" \
  -DGGML_CUDA=ON \
  -DVLA_COMPILED=OFF \
  -DVLA_SPM=OFF \
  -DVLA_BUILD_SERVER=OFF \
  -DVLA_BUILD_TESTS=OFF

cmake --build "$BUILD" --target vla-bench -j"${JOBS:-8}"
test -x "$BUILD/bin/vla-bench"
echo "VLA_CPP_V1_BUILD=$BUILD"
echo "VLA_CPP_V1_BENCH=$BUILD/bin/vla-bench"
 "$BUILD/CMakeCache.txt"; then
  rm -rf "$BUILD"
fi

cmake -S "$VLA_SRC" -B "$BUILD" -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$CMAKE_MAKE_PROGRAM" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$CC" \
  -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_CUDA_COMPILER="$CUDA_ENV/bin/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER="$CXX" \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DFETCHCONTENT_SOURCE_DIR_LLAMA="$LLAMA_SRC" \
  -DGGML_CUDA=ON \
  -DVLA_COMPILED=OFF \
  -DVLA_SPM=OFF \
  -DVLA_BUILD_SERVER=OFF \
  -DVLA_BUILD_TESTS=OFF

cmake --build "$BUILD" --target vla-bench -j"${JOBS:-8}"
test -x "$BUILD/bin/vla-bench"
echo "VLA_CPP_V1_BUILD=$BUILD"
echo "VLA_CPP_V1_BENCH=$BUILD/bin/vla-bench"
