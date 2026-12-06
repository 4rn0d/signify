# Sign server (backend/server.py) with the letter AND word models, NVIDIA GPU.
#
# Build context = repo root (the server imports model/src/*):
#   docker build -f backend/Dockerfile -t signify-server .
#
# The image holds NO word weights: they are trained on ASL Citizen (Microsoft
# Research licence, no redistribution) and the repo is public. Mount them at
# /weights (see deploy/compose.yaml); the entrypoint links them into place.
FROM python:3.11-slim-bookworm

# libgl1 / libglib2.0-0: OpenCV and MediaPipe load them even headless.
# libegl1 / libgles2: MediaPipe Tasks (HandLandmarker) dlopens libEGL.so.1
# at start-up, GPU delegate or not.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      libgl1 libglib2.0-0 libegl1 libgles2 \
 && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    # TensorFlow would otherwise reserve all the VRAM, which Odin shares
    # with Jellyfin / ErsatzTV (NVENC).
    TF_FORCE_GPU_ALLOW_GROWTH=true \
    TF_CPP_MIN_LOG_LEVEL=2

WORKDIR /app

COPY backend/requirements.txt backend/requirements.txt
COPY model/requirements.txt model/requirements.txt
RUN pip install -r backend/requirements.txt \
 && pip install \
      rtmlib onnxruntime-gpu==1.22.0 \
      nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cuda-runtime-cu12 \
      nvidia-cuda-nvrtc-cu12 nvidia-cufft-cu12 nvidia-curand-cu12 \
      nvidia-nvjitlink-cu12 \
 # rtmlib pulls in the CPU onnxruntime, which silently replaces the GPU
 # build (model/README.md). Same repair as on Windows.
 && pip uninstall -y onnxruntime \
 && pip install --force-reinstall --no-deps onnxruntime-gpu==1.22.0

# TensorRT (~3 GB) is optional: without it the pose detector runs on CUDA
# (webcam_demo_rtm.py falls back by itself), at the cost of a small accuracy
# drop, since the word model was trained on TensorRT features (4.4% of
# frames differ). Its own layer, so turning it on doesn't redo the above.
#   build: args: WITH_TENSORRT: "1"   (deploy/compose.yaml)
ARG WITH_TENSORRT=0
RUN if [ "$WITH_TENSORRT" = "1" ]; then \
      pip install --extra-index-url https://pypi.nvidia.com/ "tensorrt-cu12~=10.0"; \
    fi

COPY backend backend
COPY model/src model/src
COPY model/models model/models
COPY backend/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

# RTMPose checkpoints and the TensorRT engine cache land in ~/.cache/rtmlib:
# mount it so restarts skip the download and the engine compilation.
VOLUME ["/root/.cache"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5m --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["python", "backend/server.py", "--host", "0.0.0.0", "--port", "8000"]
