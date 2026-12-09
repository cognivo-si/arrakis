#!/usr/bin/env bash
# Stop only the demo processes this tooling started (pid files). Postgres and LM Studio stay up.
source "$(dirname "$0")/lib.sh"

stopped=0
for name in web api ml; do
  file="$RUN/$name.pid"
  [ -f "$file" ] || continue
  pid="$(cat "$file")"
  if kill -0 "$pid" 2>/dev/null; then
    kill_tree "$pid"
    ok "stopped $name (pid $pid)"
    stopped=1
  fi
  rm -f "$file"
done
[ "$stopped" = 1 ] || warn "nothing to stop (no running demo processes started by make)"
echo "Postgres (docker) and LM Studio are left running."
