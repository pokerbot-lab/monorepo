# syntax=docker/dockerfile:1
FROM golang:1.25-bookworm AS build
WORKDIR /src
ENV GOPRIVATE=github.com/pokerbot-lab/*
COPY go.mod go.sum ./
RUN --mount=type=ssh,required=true --mount=type=secret,id=known_hosts,required=true \
    GIT_SSH_COMMAND="ssh -o UserKnownHostsFile=/run/secrets/known_hosts -o StrictHostKeyChecking=yes" \
    GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=url.git@github.com:pokerbot-lab/.insteadOf \
    GIT_CONFIG_VALUE_0=https://github.com/pokerbot-lab/ go mod download
COPY cmd/hawk-api ./cmd/hawk-api
COPY internal ./internal
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/hawk-api ./cmd/hawk-api

FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates tzdata \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/hawk-api /app/bin/hawk-api
WORKDIR /app
ENTRYPOINT ["/app/bin/hawk-api"]
