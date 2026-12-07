#!/usr/bin/env bash
# Download a model from the Hugging Face Hub into models/<name>.
#   scripts/download.sh smollm2      # SmolLM2-360M-Instruct   (~720 MB)
#   scripts/download.sh qwen         # Qwen2.5-0.5B-Instruct   (~990 MB)
#   scripts/download.sh llama        # Llama-3.2-1B-Instruct   (~2.5 GB, gated: accept the licence and set HF_TOKEN)
set -euo pipefail
case "${1:-smollm2}" in
  smollm2) repo=HuggingFaceTB/SmolLM2-360M-Instruct ;;
  qwen)    repo=Qwen/Qwen2.5-0.5B-Instruct ;;
  llama)   repo=meta-llama/Llama-3.2-1B-Instruct ;;
  *) repo="$1" ;;
esac
dir="models/$(basename "$repo")"
mkdir -p "$dir"
auth=()
[[ -n "${HF_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer $HF_TOKEN")
for f in config.json generation_config.json tokenizer.json model.safetensors; do
  echo "fetching $f"
  curl -fL --progress-bar "${auth[@]}" -o "$dir/$f" "https://huggingface.co/$repo/resolve/main/$f"
done
echo "done: $dir"
