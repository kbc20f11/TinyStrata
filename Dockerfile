# Experimental TinyStrata image: CUDA engine and API only (no web UI, no HIP or SYCL, no model weights).
#
#   docker build -t tinystrata:experimental .
#   docker run --gpus all --shm-size=1g -p 127.0.0.1:18080:18080 \
#     -v tinystrata-runtime:/opt/tinystrata-work/runtime tinystrata:experimental
#
# The host needs an NVIDIA driver new enough for the CUDA version below and the NVIDIA Container Toolkit.
# Settings, logs and downloaded models live in the volume and survive replacing the container.
# Arguments after the image name are passed to run.py (see `docker run --rm tinystrata:experimental --help`).
ARG CUDA_IMAGE=nvidia/cuda:13.4.3-devel-ubuntu24.04
ARG RUNTIME_IMAGE=ubuntu:24.04

FROM ${CUDA_IMAGE} AS build
# One image for Ampere, Ada and Blackwell. Compiling for an architecture is not a test on it.
ARG CUDA_ARCHITECTURES="86;89;120"
ARG JOBS=""
# NCCL is removed because the image encoder's ggml links it whenever it is present in the build image.
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential ca-certificates cmake git ninja-build python3 \
 && apt-get remove -y --allow-change-held-packages 'libnccl*'
WORKDIR /src
COPY CMakeLists.txt install.sh run.py LICENSE NOTICE ./
COPY cmake cmake
COPY include include
COPY src src
COPY tests tests
COPY third_party third_party
# --portable: the image runs on other PCs than the one that built it.
RUN ./install.sh --no-venv --portable --arch "${CUDA_ARCHITECTURES}" --build-dir /build ${JOBS:+--jobs "$JOBS"} \
 && test -x /build/tinystrata-vision \
 && cmake --install /build --prefix /out
# Only the CUDA libraries the executables link to, copied unmodified, each with the EULA text shipped in its
# NVIDIA package (those terms apply to them, not TinyStrata's MIT license). libcuda.so.1 comes from the host
# driver through the Container Toolkit. A missing license file fails the build.
RUN mkdir -p /out/cuda/lib /out/share/licenses/NVIDIA-CUDA \
 && cp -a /usr/local/cuda/lib64/libcudart.so.13* /usr/local/cuda/lib64/libcublas.so.13* \
          /usr/local/cuda/lib64/libcublasLt.so.13* /out/cuda/lib/ \
 && cp /usr/share/doc/cuda-cudart-13-*/copyright /out/share/licenses/NVIDIA-CUDA/cudart-EULA.txt \
 && cp /usr/share/doc/libcublas-13-*/copyright /out/share/licenses/NVIDIA-CUDA/cublas-EULA.txt

FROM ${RUNTIME_IMAGE}
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates libgomp1 python3 python3-venv tini \
 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt \
 && rm /tmp/requirements.txt
COPY --from=build /out/bin /opt/tinystrata/bin
COPY --from=build /out/share /opt/tinystrata/share
COPY --from=build /out/cuda/lib /opt/cuda-runtime/lib
COPY run.py LICENSE NOTICE /opt/tinystrata/
COPY serve /opt/tinystrata/serve
COPY third_party/licenses /opt/tinystrata/share/licenses/third_party
COPY --chmod=0755 docker/entrypoint.sh /usr/local/bin/tinystrata-entrypoint
RUN echo /opt/cuda-runtime/lib > /etc/ld.so.conf.d/cuda-runtime.conf && ldconfig \
 && for f in /opt/tinystrata/bin/*; do \
      missing="$(ldd "$f" | grep 'not found' | grep -v 'libcuda\.so\.1' || true)"; \
      [ -z "$missing" ] || { echo "$f: $missing" >&2; exit 1; }; \
    done \
 && useradd --uid 10001 --create-home tinystrata \
 && install -d -o tinystrata -g tinystrata /opt/tinystrata-work /opt/tinystrata-work/runtime
ENV PATH=/opt/venv/bin:$PATH \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
LABEL org.opencontainers.image.title="TinyStrata (experimental)" \
      org.opencontainers.image.source="https://github.com/kbc20f11/TinyStrata" \
      org.opencontainers.image.description="TinyStrata CUDA engine and API. TinyStrata is MIT; the bundled NVIDIA CUDA libraries stay under the CUDA EULA in /opt/tinystrata/share/licenses/NVIDIA-CUDA."
USER tinystrata
WORKDIR /opt/tinystrata
VOLUME ["/opt/tinystrata-work/runtime"]
EXPOSE 18080
# tini forwards `docker stop`'s SIGTERM even while a model is still loading.
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/tinystrata-entrypoint"]
