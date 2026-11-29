#!/bin/bash
# Download official SmolVLA weights to the Data disk (login node has network).
# huggingface.co is blocked on this cluster -> use hf-mirror.
set -e
source /cluster/home/yjy/FlowSpec/scripts/env.sh
ENV="$FLOWSPEC_DATA/environments/flowspec"
DEST="$FLOWSPEC_CHECKPOINTS/smolvla_base"
REPO="${REPO:-lerobot/smolvla_base}"
export HF_ENDPOINT="https://hf-mirror.com"

if [ -f "$DEST/config.json" ] && [ -d "$DEST" ] && [ "$(ls -A "$DEST" | wc -l)" -gt 3 ]; then
  echo "weights already present at $DEST (skip). REUSE=1 to skip."
  exit 0
fi
mkdir -p "$DEST"
echo ">>> downloading $REPO -> $DEST (via $HF_ENDPOINT)"
"$ENV/bin/python" - <<PY
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id="$REPO", local_dir="$DEST",
                      allow_patterns=["*.json","*.safetensors","*.bin","*.pt","*.txt","*.model"])
print("downloaded to", p)
PY
echo "=== files ==="; ls -la "$DEST"; du -sh "$DEST"
