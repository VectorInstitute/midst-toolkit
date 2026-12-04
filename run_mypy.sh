#!/bin/sh
# Mypy stores incremental state in SQLite. The repo lives on NFS; a project-local
# .mypy_cache often hits sqlite3.OperationalError: locking protocol (mypy exits 2
# with "INTERNAL ERROR"). Keep the cache on node-local storage instead.
cache_dir="${MYPY_CACHE_DIR:-${TMPDIR:-/tmp}/midst-toolkit-mypy-cache-${USER:-unknown}}"
mkdir -p "$cache_dir"
exec mypy --config-file ./mypy.ini --cache-dir "$cache_dir" .
