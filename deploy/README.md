# Deploying Nexus

Three supported production surfaces, in order of increasing complexity:

1. **Direct install** (`pip install nexus-mcp`) — best for local dev,
   single-user desktops, and Claude Desktop integration.
2. **systemd** (`deploy/nexus.service`) — headless single-host servers.
3. **Docker Compose** (`deploy/docker-compose.yml`) — reproducible
   builds, easy backups, container hygiene.

---

## 1. Direct install

```bash
pip install nexus-mcp                 # base install
pip install "nexus-mcp[all]"          # opt-in extras (RAG, vectors, agents, graph, multimodal)
nexus init                            # bootstrap ~/.nexus/, register with Claude Desktop
nexus doctor                          # verify config, backends, deps
nexus serve                           # start the MCP server
```

Cloud provider credentials go in `~/.nexus/.env` — see
[`.env.example`](../.env.example).

## 2. systemd

Suitable for a Linux VM / bare metal host that runs Nexus as a
background service.

```bash
# 1. Install into the system Python (or a virtualenv reachable from
#    /usr/bin/env — pipx works fine too).
sudo pip install "nexus-mcp[all]"

# 2. Create the runtime user + state directory.
sudo useradd --system --home /var/lib/nexus --shell /usr/sbin/nologin nexus
sudo mkdir -p /var/lib/nexus /etc/nexus
sudo chown nexus:nexus /var/lib/nexus

# 3. Drop the API-key env file (mode 0600).
sudo install -m 0600 -o root -g nexus /dev/null /etc/nexus/nexus.env
# then populate /etc/nexus/nexus.env with the same shape as .env.example

# 4. Install and start the unit.
sudo cp deploy/nexus.service /etc/systemd/system/nexus.service
sudo systemctl daemon-reload
sudo systemctl enable --now nexus
sudo systemctl status nexus

# 5. Verify.
curl http://127.0.0.1:8765/healthz
curl http://127.0.0.1:8765/readyz
curl http://127.0.0.1:8765/metrics | head
```

Logs go to journald; view with `journalctl -u nexus -f`.

The unit is sandboxed by default (`ProtectSystem=strict`,
`NoNewPrivileges`, `PrivateTmp`, etc.).  If you enable the Docker
sandbox backend for code execution, loosen the sandbox rules that
prevent socket access to `/var/run/docker.sock`.

## 3. Docker Compose

The image is a multi-stage `python:3.11-slim` build with a non-root
runtime user.  Persistent state lives on a named volume so upgrades
are just `docker compose pull && docker compose up -d`.

```bash
cd deploy

# 1. Populate .env from the template (never commit .env).
cp ../.env.example .env
$EDITOR .env

# 2. Build + start.
docker compose up -d

# 3. Verify.
docker compose ps
curl http://127.0.0.1:8765/healthz
```

### Backups

The DB lives on the `nexus_data` volume.  Take an atomic snapshot from
inside the container:

```bash
docker compose exec nexus nexus backup /data/backups/nexus.db
```

Then copy the resulting file off the volume with `docker cp` or a
`sidecar` container.

### Metrics

`/metrics` is Prometheus-format on port 8765.  A minimal scrape
config:

```yaml
- job_name: nexus
  static_configs:
    - targets: [nexus:8765]
  metrics_path: /metrics
```

---

## Kubernetes

Nexus doesn't ship a Helm chart in 1.0, but it deploys cleanly as a
single-replica `Deployment` + `Service` + `PersistentVolumeClaim`.
Wire `/healthz` to `livenessProbe` and `/readyz` to `readinessProbe`;
scrape `/metrics` from your existing Prometheus.
