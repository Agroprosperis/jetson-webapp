#!/usr/bin/env bash
# Usage: ./add-user.sh <host> <username> <password> <role>
#   ./add-user.sh rde-ai01 erp erp viewer
# Service account: no forced password change on first login. An existing user is left as is.
set -euo pipefail

HOST="${1:?host from inventory.ini, e.g. rde-ai01}"
NAME="${2:?username}"
PASSWORD="${3:?password}"
ROLE="${4:?role: admin, engineer, user or viewer}"

cd "$(dirname "$0")"

PY="import auth
user = auth.get_user_by_username('$NAME') or auth.create_user('$NAME', '$PASSWORD', ['$ROLE'])
auth.update_user(user['id'], force_password_change=False)
user = auth.get_user_by_username('$NAME')
print('user', user['username'], 'roles', user.get('roles'), 'force_password_change', user['force_password_change'])"

ansible -i inventory.ini "$HOST" --become --ask-become-pass -T 30 -m shell \
  -a "docker exec tilletia-app python -c \"$PY\" && curl -s -o /dev/null -w 'login http %{http_code}\n' -H 'Content-Type: application/json' -d '{\"username\":\"$NAME\",\"password\":\"$PASSWORD\"}' http://127.0.0.1:8000/auth/login"
