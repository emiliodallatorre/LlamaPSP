#!/bin/sh
# Builds the PPSSPP emulator without a user interface, for automated tests.
# Usage: tools/build_ppsspp.sh VERSION OUTPUT_DIR
set -eu
src=$(mktemp -d)
sudo apt-get update -qq
sudo apt-get install -y -qq ninja-build libgl1-mesa-dev libglu1-mesa-dev
git clone -q --depth 1 --branch "$1" --recurse-submodules --shallow-submodules -j 4 \
    https://github.com/hrydgard/ppsspp.git "$src"
# HEADLESS_CROSS leaves out the desktop program, which needs SDL3.
cmake -G Ninja -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release \
    -DHEADLESS=ON -DHEADLESS_CROSS=ON -DUSE_FFMPEG=OFF -DUSE_DISCORD=OFF
ninja -C "$src/build" PPSSPPHeadless
mkdir -p "$2"
cp "$src/build/PPSSPPHeadless" "$2/"
cp -r "$src/assets" "$2/"
rm -rf "$src"
