#!/usr/bin/env sh
set -eu

if [ "${RUN_MIGRATIONS:-1}" != "0" ]; then
  alembic -c backend/alembic.ini upgrade head
fi

if [ "$#" -gt 0 ]; then
  exec "$@"
fi

# --forwarded-allow-ips="*" is only safe because the platform proxy is the only way in.
exec uvicorn --factory mw_api.main:create_app \
  --host 0.0.0.0 \
  --port "${PORT:-8000}" \
  --workers 1 \
  --proxy-headers \
  --forwarded-allow-ips="*" \
  --no-access-log
