#!/bin/sh
# Downloads the language model and converts it for the PSP.
# Usage: tools/fetch_model.sh [output dir]
set -eu
out=${1:-models}
here=$(dirname "$0")
name=Veyra2-Mango-30M-Instruct
revision=43d0d1121a1aff83ce3ceee4f9783e0f3e88813f
url=https://huggingface.co/veyra-ai/$name/resolve/$revision

mkdir -p "$out/$name"
for f in config.json tokenizer.json model.safetensors; do
    [ -s "$out/$name/$f" ] && continue
    curl -fL --retry 4 -o "$out/$name/$f.part" "$url/$f"
    mv "$out/$name/$f.part" "$out/$name/$f"
done
python3 "$here/convert.py" "$out/$name" "$out/mango30M.lpsp"
