# syntax=docker/dockerfile:1.7

FROM node:22-bookworm-slim AS node-runtime

FROM python:3.12-slim-trixie

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
COPY --from=node-runtime /usr/local/bin/node /usr/local/bin/node
COPY --from=node-runtime /usr/local/lib/node_modules /usr/local/lib/node_modules

WORKDIR /app

RUN ln -sf /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -sf /usr/local/lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
    && node --version \
    && npm --version

COPY ui/package.json ui/package-lock.json /app/ui/

WORKDIR /app/ui
RUN --mount=type=cache,target=/root/.npm,sharing=locked \
    npm ci \
      --no-audit \
      --no-fund \
      --fetch-retries=5 \
      --fetch-retry-mintimeout=10000 \
      --fetch-retry-maxtimeout=60000 \
      --fetch-timeout=300000

WORKDIR /app
COPY . /app/

ENV PATH="/root/.local/bin:$PATH"

RUN uv sync --locked

RUN uv tool install llamactl

EXPOSE 4501

ENTRYPOINT ["/app/scripts/start.sh"]
