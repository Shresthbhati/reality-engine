#!/bin/sh
# Entrypoint for the Reality Engine API container.
#
# Named volumes created by the Docker daemon are root-owned, but the API runs as the non-root
# `appuser` and must write its SQLite database and artifact store under /data/reality. Chown the
# persistent data dir as root here, then drop privileges and run the entry command (CMD).
set -eu
chown -R appuser:reality /data/reality 2>/dev/null || true
exec su -s /bin/sh appuser -c "$*"
