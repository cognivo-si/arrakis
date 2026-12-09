#!/usr/bin/env bash
# Show what is running for the demo.
source "$(dirname "$0")/lib.sh"
TOKEN="$(service_token)"

row() {  # name port url [curl args]
  local name="$1" port="$2" url="$3"; shift 3
  local pid code
  pid="$(port_pid "$port")"
  code="$(curl -s -o /dev/null -w '%{http_code}' -m 3 "$@" "$url" || true)"
  printf '%-10s :%-5s pid=%-7s http=%s\n' "$name" "$port" "${pid:--}" "$code"
}
row "LM Studio" 1234 "$LM_URL/models"
row "ML" "$ML_PORT" "http://127.0.0.1:$ML_PORT/readyz" -H "Authorization: Bearer $TOKEN"
row "Go API" "$API_PORT" "http://localhost:$API_PORT/readyz"
row "Web" "$WEB_PORT" "http://localhost:$WEB_PORT"
echo
curl -s -m 3 "http://127.0.0.1:$ML_PORT/readyz" -H "Authorization: Bearer $TOKEN" | jq -c . 2>/dev/null || true
