#!/bin/sh
# Runs the PSP self-test in the headless PPSSPP emulator, and checks that the PSP
# build gives the same answer as the host build.
# Usage: tools/selftest.sh path/to/PPSSPPHeadless
set -eu
ppsspp=$1
dir=build/selftest
rm -rf "$dir"
mkdir -p "$dir"
cp build/psp/LlamaPSP-selftest/EBOOT.PBP "$dir/"
cp models/mango30M.lpsp "$dir/model.lpsp"

"$ppsspp" --graphics=null --timeout=120 "$dir/EBOOT.PBP" | tee "$dir/output.txt"
grep -q '^SELFTEST OK' "$dir/output.txt"

build/host/llamapsp models/mango30M.lpsp -p "What is the capital of Italy?" -t 0 -n 24 >"$dir/host.txt" 2>/dev/null
echo >>"$dir/host.txt"
sed -n '/^ANSWER /,/^SELFTEST/p' "$dir/output.txt" |
    sed 's/^ANSWER //; /^SELFTEST/d' >"$dir/psp.txt"
diff "$dir/host.txt" "$dir/psp.txt"
echo "The PSP and the host give the same answer."
