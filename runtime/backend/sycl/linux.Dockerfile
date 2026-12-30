# Build environment of libmoenet_sycl.so. See docs/native-sycl.md.
# Every input is fixed: the base image by digest, Ubuntu's packages by archive date, Intel's key and
# ocloc by SHA-256 and oneAPI by version. The same source then gives the same file.
FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09
ARG SNAPSHOT=20261220T000000Z
ARG ONEAPI=2026.2
ARG ONEAPI_PACKAGE=2026.2.0-863
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && apt-get update --snapshot "$SNAPSHOT" \
    && apt-get install -y --no-install-recommends --snapshot "$SNAPSHOT" g++ gpg curl
# ocloc compiles for the named cards ahead of time. It needs no GPU and no driver.
RUN mkdir /tmp/ocloc && cd /tmp/ocloc \
    && igc=https://github.com/intel/intel-graphics-compiler/releases/download/v2.42.6 \
    && curl -fsSL -o core.deb "$igc/intel-igc-core-2_2.42.6%2B23070_amd64.deb" \
    && curl -fsSL -o opencl.deb "$igc/intel-igc-opencl-2_2.42.6%2B23070_amd64.deb" \
    && curl -fsSL -o ocloc.deb https://github.com/intel/compute-runtime/releases/download/26.40.40196.8/intel-ocloc_26.40.40196.8-0_amd64.deb \
    && printf '%s  %s\n' \
        e20539632f2d99875d8f8b225d5da58b31f98baa54bb47c6328aa98ec473ab9d core.deb \
        7f5593cf828503ffb8450967768bde9209e22753bc576296e846b5a751011fa3 opencl.deb \
        b2868d6d7958cc5ca28fa9b48a7d39961760ee39ef07673d5b58894dd53d6b4e ocloc.deb | sha256sum -c - \
    && apt-get install -y --no-install-recommends --snapshot "$SNAPSHOT" ./core.deb ./opencl.deb ./ocloc.deb && ldconfig && rm -r /tmp/ocloc
RUN curl -fsSL -o /tmp/intel.asc https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
    && echo "db932ba032a71f732dc415eef5f4f185fc7ae768487d7a357bc2772746b6c48c  /tmp/intel.asc" | sha256sum -c - \
    && mkdir -p /etc/apt/keyrings && gpg --dearmor -o /etc/apt/keyrings/oneapi.gpg /tmp/intel.asc \
    && echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/oneapi.gpg] https://apt.repos.intel.com/oneapi all main" > /etc/apt/sources.list.d/oneapi.list \
    && printf 'Package: intel-oneapi-*\nPin: version %s\nPin-Priority: 1001\n' "$ONEAPI_PACKAGE" > /etc/apt/preferences.d/oneapi \
    && apt-get update --snapshot "$SNAPSHOT" \
    && apt-get install -y --no-install-recommends --snapshot "$SNAPSHOT" "intel-oneapi-compiler-dpcpp-cpp-$ONEAPI=$ONEAPI_PACKAGE" \
    && rm -rf /var/lib/apt/lists/*
ENV ONEAPI=$ONEAPI PATH=/opt/intel/oneapi/compiler/$ONEAPI/bin:$PATH
