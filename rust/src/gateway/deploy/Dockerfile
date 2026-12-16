# Build with the Rust workspace as the context (linux/amd64 or linux/arm64).
FROM rust:1.95-slim-bookworm AS builder
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates git libssl-dev pkg-config && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY Cargo.toml Cargo.lock ./
COPY proto ./proto
COPY src ./src
RUN OPENSSL_NO_VENDOR=1 cargo build --locked --release -p irwkv-gateway

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libssl3 && rm -rf /var/lib/apt/lists/*
COPY --from=builder /build/target/release/irwkv-gateway /usr/local/bin/
USER 65532:65532
ENTRYPOINT ["irwkv-gateway"]
