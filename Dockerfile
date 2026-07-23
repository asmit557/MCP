# syntax=docker/dockerfile:1.6
#
# Nexus MCP — production image.
#
# Multi-stage build so the runtime layer contains only the wheel + its
# runtime deps (no build tools, no test artefacts).  Non-root user for
# safety; ``/data`` is the mount point for the SQLite DB, config, and
# logs so users can bind-mount a host directory across restarts.
#
# Build:
#   docker build -t nexus-mcp:1.0.0 .
#
# Run (HTTP transport + dashboard on host port 8765):
#   docker run --rm -p 8765:8765 \
#     -v $HOME/.nexus:/data \
#     -e NEXUS_SERVER__TRANSPORT=http \
#     -e OPENAI_API_KEY=... \
#     nexus-mcp:1.0.0

# =========================================================================
# Build stage — produce a wheel from the source tree
# =========================================================================
FROM python:3.11-slim AS builder

# Reproducible-ish build; skip the pip version chatter.
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --upgrade pip build \
 && python -m build --wheel --outdir /wheels

# =========================================================================
# Runtime stage — slim image + wheel install
# =========================================================================
FROM python:3.11-slim AS runtime

# Runtime env: unbuffered stdio, no bytecode caches (writable volumes only),
# and a dedicated data dir under /data.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NEXUS_SERVER__DATA_DIR=/data

# Non-root user so a compromised process can't chmod its way around.
RUN groupadd --system nexus \
 && useradd --system --gid nexus --create-home --home-dir /home/nexus nexus \
 && mkdir -p /data \
 && chown -R nexus:nexus /data /home/nexus

WORKDIR /home/nexus

COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl \
 && rm -rf /wheels

USER nexus

# Persistent state.  Everything Nexus writes (SQLite DB, config, logs,
# vectors, sandbox workdirs) lives under /data.  Mount a host directory
# here to survive container restarts.
VOLUME ["/data"]

# Dashboard + federation HTTP surface.  MCP stdio has no port; users
# who want stdio-only can just skip the ``-p 8765:8765`` flag.
EXPOSE 8765

# Cheap liveness check — uses the ``/healthz`` endpoint when the HTTP
# transport is enabled.  Docker's ``HEALTHCHECK`` is best-effort; users
# with Kubernetes should point their probe at ``/healthz`` and
# ``/readyz`` directly.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request as u, sys; \
                   sys.exit(0 if u.urlopen('http://127.0.0.1:8765/healthz', timeout=3).status == 200 else 1)" \
    || exit 1

# Default: run the MCP server.  Override with ``docker run ... nexus <cmd>``
# to invoke other subcommands (``doctor``, ``config check``, ``backup``,
# ``docs generate``, etc.).
ENTRYPOINT ["nexus"]
CMD ["serve"]
