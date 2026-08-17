# DeepEP unified Dockerfile — targets H200 SXM (sm_90) and B200 SXM (sm_100)
#
# Build args:
#   GPU_TARGET   h200 | b200   (required — no default, must be explicit)
#   MAX_JOBS     parallel nvcc jobs (default 4, raise if build machine has RAM to spare)
#
# Examples:
#   docker build --build-arg GPU_TARGET=b200 -t deepep:b200 .
#   docker build --build-arg GPU_TARGET=h200 -t deepep:h200 .
#
# Design notes:
#   - NVSHMEM: PyPI wheel (nvidia-nvshmem-cu13==3.4.5) for both targets. Pinned
#     to 3.4.5 to match PyTorch 25.10's bundled libtorch_nvshmem.so; installing
#     a newer version (e.g. 3.7.1) causes an ABI mismatch at runtime:
#       "undefined symbol: nvshmem_selected_device_transport, version NVSHMEM"
#   - GDRCopy: v2.5 for both. The test binaries (copybw, pplat) hardcode
#     -gencode compute_60 which nvcc in CUDA 13 refuses, so we build lib only.
#   - TMA / aggressive PTX: setup.py asserts DISABLE_AGGRESSIVE_PTX_INSTRS=1
#     for any TORCH_CUDA_ARCH_LIST != "9.0", blocking TMA on sm_100. For B200
#     we sed-patch both the assert and the forced env override out so the env
#     var is respected. H200 is arch 9.0 so no patch needed.
#   - build_ext --inplace: pip install -e . in legacy editable mode defers
#     compilation to first import, meaning the container ships without .so
#     files. Running build_ext explicitly bakes the patched flags in at build
#     time. Running it for both targets keeps the paths symmetric.

ARG GPU_TARGET
ARG MAX_JOBS=4

FROM nvcr.io/nvidia/pytorch:25.10-py3

ARG GPU_TARGET
ARG MAX_JOBS

# Validate GPU_TARGET early so the error is obvious
RUN if [ "$GPU_TARGET" != "h200" ] && [ "$GPU_TARGET" != "b200" ]; then \
      echo "ERROR: GPU_TARGET must be 'h200' or 'b200', got: '$GPU_TARGET'"; \
      exit 1; \
    fi

# ---- System dependencies ----
# Full apt-get upgrade first: container scanning flags CVEs across ~90
# base-image OS packages (openssl, gnupg, git, glibc, curl, binutils, ...).
# Runs before any CUDA/NVSHMEM/DeepEP step below, all of which are pip
# wheels or manual builds outside apt — so this can't touch the CUDA
# toolkit or PyTorch, and DeepEP's .so ends up linked against the upgraded
# (not the stale) libc/libssl, which is the safer order anyway.
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends \
    libibverbs-dev \
    librdmacm-dev \
    rdma-core \
    ibverbs-utils \
    infiniband-diags \
    libmlx5-1 \
    wget \
    xz-utils \
    && rm -rf /var/lib/apt/lists/*

# ---- GDRCopy v2.5 (lib only; test binaries require compute_60 which CUDA 13 rejects) ----
ADD https://github.com/NVIDIA/gdrcopy/archive/refs/tags/v2.5.tar.gz /tmp/gdrcopy.tar.gz
RUN tar -xzf /tmp/gdrcopy.tar.gz -C /tmp/ && \
    cd /tmp/gdrcopy-2.5/ && \
    make -j$(nproc) prefix=/opt/gdrcopy CUDA=/usr/local/cuda lib lib_install && \
    rm -rf /tmp/gdrcopy-2.5 /tmp/gdrcopy.tar.gz

# ---- NVSHMEM 3.4.5 via PyPI ----
# Pinned to match PyTorch 25.10's bundled libtorch_nvshmem.so ABI.
RUN pip install nvidia-nvshmem-cu13==3.4.5

# ---- DeepEP (HEAD of hybrid-ep branch) ----
WORKDIR /workspace
RUN git clone --branch hybrid-ep --depth 1 https://github.com/deepseek-ai/DeepEP.git

ENV MAX_JOBS=${MAX_JOBS}

# NVSHMEM device headers need CCCL's <cuda/std/tuple> which isn't on the
# default include path with CUDA 13 on x86_64.
ENV CPLUS_INCLUDE_PATH="/usr/local/cuda/targets/x86_64-linux/include/cccl"

# ---- Build DeepEP with target-specific CUDA arch and TMA flags ----
RUN cd /workspace/DeepEP && \
    if [ "$GPU_TARGET" = "b200" ]; then \
      # B200 (sm_100): patch out the guard in setup.py that forces
      # DISABLE_AGGRESSIVE_PTX_INSTRS=1 for any arch != "9.0", then build
      # with TMA enabled (DISABLE_AGGRESSIVE_PTX_INSTRS=0).
      sed -i \
        -e 's/assert int(os.getenv(.DISABLE_AGGRESSIVE_PTX_INSTRS., 1)) == 1/pass  # patched for sm_100/' \
        -e "s/if os.environ\['TORCH_CUDA_ARCH_LIST'\].strip() != '9.0':/if False:  # patched: allow aggressive PTX for sm_100/" \
        setup.py && \
      TORCH_CUDA_ARCH_LIST="10.0" DISABLE_AGGRESSIVE_PTX_INSTRS=0 \
        python setup.py build_ext --inplace && \
      TORCH_CUDA_ARCH_LIST="10.0" DISABLE_AGGRESSIVE_PTX_INSTRS=0 \
        pip install --no-build-isolation -e .; \
    else \
      # H200 (sm_90): TMA works natively, no patching needed.
      TORCH_CUDA_ARCH_LIST="9.0" \
        python setup.py build_ext --inplace && \
      TORCH_CUDA_ARCH_LIST="9.0" \
        pip install --no-build-isolation -e .; \
    fi

LABEL maintainer="Crusoe Cloud SE Team"
LABEL deepep.gpu_target="${GPU_TARGET}"
LABEL nvshmem.version="3.4.5"
LABEL gdrcopy.version="v2.5"
LABEL license="MIT"
LABEL org.opencontainers.image.licenses="MIT"

WORKDIR /workspace/DeepEP
