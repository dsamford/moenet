# The browser for `moenet-pilot page check`. Put the static `moenet-page`
# binary beside this file and build it as any local image:
#   docker build -t moenet-page page
# The image must hold a Chromium as /usr/local/bin/chromium. BASE replaces the
# first stage where such an image already exists.
ARG BASE=browser
FROM debian:bookworm-slim AS browser
RUN apt-get update && apt-get install -y --no-install-recommends chromium fonts-liberation && ln -s /usr/bin/chromium /usr/local/bin/chromium && rm -rf /var/lib/apt/lists/*
FROM ${BASE}
COPY moenet-page /usr/local/bin/moenet-page
ENTRYPOINT []
CMD ["moenet-page"]
