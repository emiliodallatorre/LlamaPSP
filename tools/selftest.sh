#!/bin/sh
# Runs the PSP self-test in the headless PPSSPP emulator, and checks that the PSP
# build writes the same story as the host build.
# Usage: tools/selftest.sh path/to/PPSSPPHeadless
set -eu
ppsspp=$1
dir=build/selftest
rm -rf "$dir"
mkdir -p "$dir"
cp build/psp/LlamaPSP-selftest/EBOOT.PBP "$dir/"
cp models/stories260K.lpsp "$dir/model.lpsp"

"$ppsspp" --graphics=null --timeout=120 "$dir/EBOOT.PBP" | tee "$dir/output.txt"
grep -q '^SELFTEST OK' "$dir/output.txt"

build/host/llamapsp models/stories260K.lpsp -t 0 -n 60 >"$dir/host.txt" 2>/dev/null
echo >>"$dir/host.txt"
sed -n '/^STORY /,/^SELFTEST/p' "$dir/output.txt" |
    sed 's/^STORY //; /^SELFTEST/d' >"$dir/psp.txt"
diff "$dir/host.txt" "$dir/psp.txt"
echo "The PSP and host stories match."
