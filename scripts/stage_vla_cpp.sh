#!/bin/bash
# Stage a published CUDA 12.8 release without changing the cluster environment.
set -Eeuo pipefail
source /cluster/home/yjy/FlowSpec/scripts/env.sh
D="$FLOWSPEC_DATA/artifacts/external_vla_cpp"
mkdir -p "$D"
cd "$D"
TAG=v1.0.0
BASE=https://github.com/VinRobotics/vla.cpp/releases/download/$TAG
if ! test -d source/.git; then
  git clone --depth 1 --branch "$TAG" https://github.com/VinRobotics/vla.cpp.git source
fi
git -C source rev-parse HEAD > source_commit.txt
for NAME in vla.cpp-$TAG-linux-x86_64-cuda-12.8.tar.gz cudart-vla.cpp-$TAG-linux-x86_64-cuda-12.8.tar.gz; do
  if ! test -s "$NAME"; then
    curl -fL --retry 1 --connect-timeout 10 --max-time 180 "$BASE/$NAME" -o "$NAME.part"
    mv "$NAME.part" "$NAME"
  fi
  sha256sum "$NAME"
done
mkdir -p runtime
for NAME in vla.cpp-$TAG-linux-x86_64-cuda-12.8.tar.gz cudart-vla.cpp-$TAG-linux-x86_64-cuda-12.8.tar.gz; do
  tar -xzf "$NAME" -C runtime
done
find runtime -name vla-bench -o -name libcudart.so.12
grep -n -E 'gguf|argparse|add_argument|from_pretrained|hf_hub' source/scripts/convert_smolvla_to_gguf.py | head -70
