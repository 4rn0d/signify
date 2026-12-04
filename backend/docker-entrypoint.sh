#!/bin/sh
# Prepares the container, then runs the server (CMD).
set -e

# 1. Word weights: link the privately shared .keras files from /weights to
#    the paths model/models/aslc_gru_rtmpose.meta.json expects. Without them
#    the server still serves letters and says why in /health.
if ls /weights/aslc_gru_rtmpose_*.keras >/dev/null 2>&1; then
  for file in /weights/aslc_gru_rtmpose_*.keras; do
    ln -sf "$file" "/app/model/models/$(basename "$file")"
  done
else
  echo "No word weights in /weights: letters only (see backend/README.md)."
fi

# 2. CUDA / cuDNN / TensorRT come from pip wheels (nvidia-*-cu12,
#    tensorrt_libs), outside the loader's search path. gpu_setup.py only
#    handles the Windows layout (bin/ + PATH); on Linux it is lib/ +
#    LD_LIBRARY_PATH, which must be set before the process starts.
SITE=$(python -c "import site; print(site.getsitepackages()[0])")
LIBS=$(find "$SITE/nvidia" -maxdepth 2 -type d -name lib 2>/dev/null | tr '\n' ':')
[ -d "$SITE/tensorrt_libs" ] && LIBS="$LIBS$SITE/tensorrt_libs:"
export LD_LIBRARY_PATH="$LIBS${LD_LIBRARY_PATH:-}"

exec "$@"
