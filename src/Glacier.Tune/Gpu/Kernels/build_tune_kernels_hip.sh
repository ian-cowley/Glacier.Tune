#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

HIPCC="${HIPCC:-$(command -v hipcc || true)}"
if [ -z "$HIPCC" ] && [ -x /usr/bin/hipcc ]; then
    HIPCC=/usr/bin/hipcc
fi

if [ -z "$HIPCC" ]; then
    echo "[ERROR] hipcc not found in PATH or /usr/bin/hipcc." >&2
    exit 1
fi

# -mcode-object-version=4 guarantees compatibility across Linux ROCm 7.x
# and all Windows AMD HIP runtimes (amdhip64.dll 5.7, amdhip64_6.dll, amdhip64_7.dll).
echo "[INFO] Compiling tune_bwd.cu (Wave32: gfx1150, gfx1100, gfx1200; Wave64: gfx90a, gfx942)..."
"$HIPCC" --genco -O3 -D__HIP_PLATFORM_AMD__ -mcode-object-version=4 \
  --offload-arch=gfx1150 \
  --offload-arch=gfx1100 \
  --offload-arch=gfx1200 \
  --offload-arch=gfx90a \
  --offload-arch=gfx942 \
  -I. -x hip tune_bwd.cu -o tune_bwd.hsaco

echo "[SUCCESS] Built tune_bwd.hsaco ($(wc -c < tune_bwd.hsaco) bytes)."
