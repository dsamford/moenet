# Build environment of the packages for Windows and Linux. Made from
# runtime/backend/linux.Dockerfile, see build.sh. All inputs are fixed.
FROM nvidia/cuda:13.2.0-devel-ubuntu24.04@sha256:f9492f2eea77fbc3d0c14fa8738f35946b42da72917bf5959d284ca39b4f209a AS cuda

FROM moenet-native-build
ARG SNAPSHOT=20261220T000000Z
RUN apt-get update --snapshot "$SNAPSHOT" \
    && apt-get install -y --no-install-recommends --snapshot "$SNAPSHOT" g++-mingw-w64-x86-64-posix python3 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=cuda /usr/local/cuda/bin/ptxas /opt/cuda/bin/ptxas
COPY --from=cuda /usr/local/cuda/nvvm /opt/cuda/nvvm
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
RUN curl -fsSL -o /tmp/rustup-init https://static.rust-lang.org/rustup/archive/1.28.2/x86_64-unknown-linux-gnu/rustup-init \
    && echo "20a06e644b0d9bd2fbdbfd52d42540bdde820ea7df86e92e533c073da0cdd43c  /tmp/rustup-init" | sha256sum -c - \
    && chmod +x /tmp/rustup-init \
    && /tmp/rustup-init -y --no-modify-path --profile minimal --default-toolchain 1.97.1 \
    && rm /tmp/rustup-init \
    && rustup target add --toolchain 1.97.1 x86_64-pc-windows-gnu \
    && rustup toolchain install nightly-2026-08-12 --profile minimal --component rust-src \
    && rm -f /opt/cargo/bin/rustup-init
