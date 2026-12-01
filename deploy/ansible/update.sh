#!/usr/bin/env bash
# Usage: ./update.sh <host> [--stage-motion]
#   ./update.sh zhe-ai01 --stage-motion
set -euo pipefail

HOST="${1:?host from inventory.ini, e.g. zhe-ai01}"
STAGE_MOTION="${2:-}"

cd "$(dirname "$0")"

CMD='cd /opt/tilletia-app && git pull -q && git log -1 --oneline'
if [[ "$STAGE_MOTION" == "--stage-motion" ]]; then
  CMD="$CMD && printf '1\n' > /etc/tilletia-app/stage-motion"
fi
CMD="$CMD && systemctl restart tilletia-app.service && sleep 20 && systemctl is-active tilletia-app.service && echo stage-motion=\$(docker exec tilletia-app printenv TILLETIA_STAGE_MOTION)"

ansible -i inventory.ini "$HOST" --become --ask-become-pass -T 30 -m shell -a "$CMD"
