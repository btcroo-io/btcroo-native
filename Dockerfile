FROM public.ecr.aws/debian/debian:12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libcurl4 \
    && rm -rf /var/lib/apt/lists/*

ARG BINARY_PATH=btcroo-native
ARG VERSION=dev
ARG REVISION=unknown

LABEL org.opencontainers.image.title="btcroo-native" \
      org.opencontainers.image.description="Open-source NVIDIA CUDA Pollard Kangaroo solver for BTCroo (Bitcoin Puzzle #140)" \
      org.opencontainers.image.url="https://btcroo.io" \
      org.opencontainers.image.source="https://github.com/btcroo-io/btcroo-native" \
      org.opencontainers.image.documentation="https://github.com/btcroo-io/btcroo-native#readme" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}"

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

COPY ${BINARY_PATH} /usr/local/bin/btcroo-native
COPY docker/entrypoint.sh /usr/local/bin/btcroo-entrypoint
COPY LICENSE SECURITY.md /usr/share/licenses/btcroo-native/

RUN groupadd -g 10001 -r btcroo \
    && useradd -u 10001 -g 10001 -r -d /data -s /usr/sbin/nologin btcroo \
    && mkdir -p /data \
    && chown 10001:10001 /data \
    && chmod 0750 /data \
    && chmod 0755 /usr/local/bin/btcroo-native /usr/local/bin/btcroo-entrypoint \
    && chmod 0644 /usr/share/licenses/btcroo-native/LICENSE /usr/share/licenses/btcroo-native/SECURITY.md

USER 10001:10001
WORKDIR /data
VOLUME ["/data"]

ENTRYPOINT ["/usr/local/bin/btcroo-entrypoint"]
