#!/usr/bin/env bash
# Usage: ./add-user.sh <hosts> <username> <password> <role> [--no-password-change]
#   ./add-user.sh tilletia syefimenko syefimenko admin
#   ./add-user.sh rde-ai01,pde-ai01 erp erp viewer --no-password-change
# <hosts> is an inventory host, a comma list, or the group "tilletia".
# A new user must change the password at first login unless --no-password-change is given
# (service accounts). An existing user is left as is.
set -euo pipefail

HOSTS="${1:?hosts from inventory.ini, e.g. tilletia or rde-ai01}"
NAME="${2:?username}"
PASSWORD="${3:?password}"
ROLE="${4:?role: admin, engineer, user or viewer}"
KEEP_PASSWORD=False
if [[ "${5:-}" == "--no-password-change" ]]; then
  KEEP_PASSWORD=True
fi

cd "$(dirname "$0")"

PY="import auth
user = auth.get_user_by_username('$NAME')
if user is None:
    user = auth.create_user('$NAME', '$PASSWORD', ['$ROLE'])
    if $KEEP_PASSWORD:
        auth.update_user(user['id'], force_password_change=False)
    print('created', end=' ')
else:
    print('exists', end=' ')
user = auth.get_user_by_username('$NAME')
print(user['username'], 'roles', user['roles'], 'force_password_change', user['force_password_change'])"

ansible -i inventory.ini "$HOSTS" --become --ask-become-pass -T 30 -m shell \
  -a "docker exec tilletia-app python -c \"$PY\" && curl -s -o /dev/null -w 'login http %{http_code}\n' -H 'Content-Type: application/json' -d '{\"username\":\"$NAME\",\"password\":\"$PASSWORD\"}' http://127.0.0.1:8000/auth/login"
