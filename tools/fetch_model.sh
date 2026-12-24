#!/bin/sh
# Downloads a TinyStories model and converts it for the PSP.
# Usage: tools/fetch_model.sh [stories15M|stories42M|stories260K] [output dir]
set -eu
name=${1:-stories15M}
out=${2:-models}
here=$(dirname "$0")
hf=https://huggingface.co/karpathy/tinyllamas/resolve/main
gh=https://raw.githubusercontent.com/karpathy/llama2.c/master

case $name in
stories260K) model=$hf/stories260K/stories260K.bin tok=$hf/stories260K/tok512.bin ;;
stories15M | stories42M) model=$hf/$name.bin tok=$gh/tokenizer.bin ;;
*) echo "unknown model: $name" >&2; exit 1 ;;
esac

fetch() {
    [ -s "$2" ] && return
    curl -fL --retry 4 -o "$2.part" "$1"
    mv "$2.part" "$2"
}
mkdir -p "$out"
fetch "$model" "$out/$name.bin"
fetch "$tok" "$out/$(basename "$tok")"
python3 "$here/convert.py" "$out/$name.bin" "$out/$(basename "$tok")" "$out/$name.lpsp"
