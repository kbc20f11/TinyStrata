#!/usr/bin/env bash
# Prepare the saved profile with run.py, then replace this shell with the API server so that the
# server itself receives `docker stop`'s SIGTERM and can shut the engine down.
# run.py starts the server as a child process and does not forward SIGTERM to it.
set -euo pipefail
cd /opt/tinystrata

for arg in "$@"; do
  case "$arg" in -h|--help|--configure-only) exec python -B run.py "$@" ;; esac
  # run.py persists the explicit key. Keep it authoritative for this launch.
  case "$arg" in --api-key|--api-key=*) unset TINYSTRATA_API_KEY ;; esac
done

# Inside a container the API must listen on all interfaces; limit exposure where the port is published.
# Later arguments win, so each of these can be overridden after the image name.
if ! out="$(python -B run.py --backend cuda --host 0.0.0.0 --port 18080 "$@" --configure-only)"; then
  printf '%s\n' "$out"
  exit 1
fi
printf '%s\n' "$out"
config="$(printf '%s\n' "$out" | sed -n 's/^TinyStrata config: //p' | tail -n1)"
[ -n "$config" ] || { echo "error: run.py did not report a configuration path" >&2; exit 1; }
port="$(python -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["port"])' "$config")"
exec python -B -m serve.server --engine tinystrata --config "$config" --port "$port"
