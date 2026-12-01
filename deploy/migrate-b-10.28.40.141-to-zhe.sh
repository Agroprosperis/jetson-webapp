#!/usr/bin/env bash
# Migrate Tilletia data (variant B: DB + model sources + results without video)
# from test PC 10.28.40.141 -> zhe-ai01 (10.28.56.101).
set -euo pipefail

SRC_HOST="${SRC_HOST:-10.28.40.141}"
SRC_USER="${SRC_USER:-g-zhe-lab04}"
DST_HOST="${DST_HOST:-10.28.56.101}"
DST_USER="${DST_USER:-s-lab-ai}"
ARCHIVE="/tmp/tilletia-migrate-b.tar"
REMOTE_ARCHIVE="/tmp/tilletia-migrate-b.tar"

ssh_src() { ssh -o BatchMode=yes -o ConnectTimeout=15 "${SRC_USER}@${SRC_HOST}" "$@"; }
ssh_dst() { ssh -o BatchMode=yes -o ConnectTimeout=15 "${DST_USER}@${DST_HOST}" "$@"; }

echo "==> 0. Detect source data root"
SRC_ROOT="$(ssh_src 'bash -s' <<'EOF'
set -euo pipefail
if [[ -d /var/lib/tilletia-app/runs ]] && [[ -f /var/lib/tilletia-app/runs/tilletia.sqlite3 || -d /var/lib/tilletia-app/model ]]; then
  echo /var/lib/tilletia-app
elif [[ -d "$HOME/jetson-webapp/data/runs" ]]; then
  echo "$HOME/jetson-webapp/data"
else
  echo "ERROR: cannot find data root" >&2
  ls -la /var/lib/tilletia-app "$HOME/jetson-webapp/data" 2>&1 || true
  exit 1
fi
EOF
)"
echo "SRC_ROOT=${SRC_ROOT}"

echo "==> 1. SQLite online backup + pack on source"
ssh_src "bash -s" <<EOF
set -euo pipefail
SRC_ROOT='${SRC_ROOT}'
if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx tilletia-app; then
  docker exec tilletia-app python3 -c "import sqlite3; s=sqlite3.connect('/app/runs/tilletia.sqlite3'); d=sqlite3.connect('/app/runs/tilletia-backup.sqlite3'); s.backup(d); d.close(); s.close()"
elif command -v sudo >/dev/null && sudo -n docker ps --format '{{.Names}}' 2>/dev/null | grep -qx tilletia-app; then
  sudo docker exec tilletia-app python3 -c "import sqlite3; s=sqlite3.connect('/app/runs/tilletia.sqlite3'); d=sqlite3.connect('/app/runs/tilletia-backup.sqlite3'); s.backup(d); d.close(); s.close()"
else
  echo "WARNING: tilletia-app container not reachable; will try host sqlite3 if present"
  if [[ -f "\$SRC_ROOT/runs/tilletia.sqlite3" ]] && command -v sqlite3 >/dev/null; then
    sqlite3 "\$SRC_ROOT/runs/tilletia.sqlite3" ".backup '\$SRC_ROOT/runs/tilletia-backup.sqlite3'"
  elif [[ -f "\$SRC_ROOT/runs/tilletia.sqlite3" ]]; then
    sudo sqlite3 "\$SRC_ROOT/runs/tilletia.sqlite3" ".backup '\$SRC_ROOT/runs/tilletia-backup.sqlite3'"
  else
    echo "ERROR: no sqlite backup possible" >&2
    exit 1
  fi
fi
ls -la "\$SRC_ROOT/runs/tilletia-backup.sqlite3"
# Build file list: required backup db + optional token/json + model + output_hq
cd "\$SRC_ROOT"
INCLUDE=()
INCLUDE+=(runs/tilletia-backup.sqlite3)
for f in runs/tilletia.token runs/smtp.json runs/roboflow.json; do
  [[ -e "\$f" ]] && INCLUDE+=("\$f")
done
[[ -d model ]] && INCLUDE+=(model)
[[ -d output_hq ]] && INCLUDE+=(output_hq)
rm -f ${REMOTE_ARCHIVE}
sudo tar -C "\$SRC_ROOT" -cf ${REMOTE_ARCHIVE} \\
  --exclude='*.engine' --exclude='*.engine.compile.json' \\
  --exclude='*.mkv' --exclude='*-raw.mkv' \\
  --exclude='*.mp4' --exclude='*.avi' --exclude='*.mov' \\
  "\${INCLUDE[@]}"
sudo chmod 0644 ${REMOTE_ARCHIVE}
ls -lh ${REMOTE_ARCHIVE}
EOF

echo "==> 2. Copy archive via this machine"
scp -o BatchMode=yes "${SRC_USER}@${SRC_HOST}:${REMOTE_ARCHIVE}" "${ARCHIVE}"
ls -lh "${ARCHIVE}"
scp -o BatchMode=yes "${ARCHIVE}" "${DST_USER}@${DST_HOST}:${REMOTE_ARCHIVE}"

echo "==> 3. Restore on destination"
ssh_dst "bash -s" <<'EOF'
set -euo pipefail
DST=/var/lib/tilletia-app
ARCHIVE=/tmp/tilletia-migrate-b.tar
sudo systemctl stop tilletia-app.service || true
sudo tar -C "$DST" -czf /tmp/zhe-pre-migrate.tgz runs model output_hq 2>/dev/null || true
sudo tar -C "$DST" -xf "$ARCHIVE"
if [[ -f "$DST/runs/tilletia-backup.sqlite3" ]]; then
  sudo mv -f "$DST/runs/tilletia-backup.sqlite3" "$DST/runs/tilletia.sqlite3"
fi
sudo chmod 0600 "$DST/runs/tilletia.sqlite3"
if command -v sqlite3 >/dev/null; then
  sudo sqlite3 "$DST/runs/tilletia.sqlite3" 'PRAGMA integrity_check;'
else
  sudo docker run --rm -v "$DST/runs:/runs" alpine:3.20 sh -c 'apk add --no-cache sqlite >/dev/null && sqlite3 /runs/tilletia.sqlite3 "PRAGMA integrity_check;"'
fi
# Pull latest app code if repo present
if [[ -d /opt/tilletia-app/.git ]]; then
  sudo git config --global --add safe.directory /opt/tilletia-app || true
  sudo bash -lc 'cd /opt/tilletia-app && git fetch --all --prune && git reset --hard origin/main && git log -1 --oneline'
fi
sudo systemctl start tilletia-app.service
sleep 12
systemctl is-active tilletia-app.service
docker ps
curl -fsS -o /dev/null -w "login:%{http_code}\n" http://127.0.0.1:8000/login
EOF

echo "==> Done (variant B). Next: re-enter SMTP/Roboflow in Settings if needed, then compile engines in Model Catalog."
echo "Archive left at ${ARCHIVE} and on both hosts at ${REMOTE_ARCHIVE}"
