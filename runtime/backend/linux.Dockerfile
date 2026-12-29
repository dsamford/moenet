# Build environment of the native Linux worker and libmoenet_hip.so. See docs/native-backends.md.
# Every input is fixed: the base image by digest, Ubuntu's packages by archive date, AMD's key by
# SHA-256 and ROCm by version. The same source then gives the same files.
FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09
ARG SNAPSHOT=20261220T000000Z
ARG ROCM=10.1
ARG ROCM_PACKAGE=10.1.0-3
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && apt-get update --snapshot "$SNAPSHOT" \
    && apt-get install -y --no-install-recommends --snapshot "$SNAPSHOT" g++ gpg curl
RUN curl -fsSL -o /tmp/amd.asc https://stable.repo.amd.com/rocm/gpg/packages.gpg \
    && echo "090a4bf906822c5eb450ae8024b728b9281f2fccb0304641eb75018e4ec6a6dd  /tmp/amd.asc" | sha256sum -c - \
    && mkdir -p /etc/apt/keyrings && gpg --dearmor -o /etc/apt/keyrings/amdrocm.gpg /tmp/amd.asc \
    && echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/amdrocm.gpg] https://stable.repo.amd.com/rocm/core/packages/ubuntu2404 stable main" \
        > /etc/apt/sources.list.d/amdrocm.list \
    && apt-get update --snapshot "$SNAPSHOT" \
    && apt-get install -y --no-install-recommends --snapshot "$SNAPSHOT" "amdrocm-runtime-dev$ROCM=$ROCM_PACKAGE" "amdrocm-runtime$ROCM=$ROCM_PACKAGE" \
        "amdrocm-llvm$ROCM=$ROCM_PACKAGE" "amdrocm-llvm-dev$ROCM=$ROCM_PACKAGE" "amdrocm-sysdeps$ROCM=$ROCM_PACKAGE" "amdrocm-base$ROCM=$ROCM_PACKAGE" \
    && rm -rf /var/lib/apt/lists/*
ENV ROCM=$ROCM PATH=/opt/rocm/core-$ROCM/bin:$PATH
