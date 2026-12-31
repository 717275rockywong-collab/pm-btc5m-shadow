FROM rust:1-slim-bookworm AS builder
RUN apt-get update && apt-get install -y --no-install-recommends cmake pkg-config build-essential && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY Cargo.toml Cargo.lock ./
# Cache dependencies cleanly
RUN mkdir -p src && echo "fn main() {}" > src/main.rs && cargo build --release && rm -rf src

COPY src ./src
RUN touch src/main.rs && cargo build --release

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY --from=builder /app/target/release/pm-btc5m-shadow /usr/local/bin/pm-btc5m-shadow
RUN mkdir -p /data/raw

ENV DATA_DIR=/data
ENV PORT=8080
ENV RUST_LOG=info

EXPOSE 8080
CMD ["pm-btc5m-shadow"]
