#!/usr/bin/env bash
# Quick end-to-end check of the running demo. FULL=1 adds one real answer through Go (~20 s).
source "$(dirname "$0")/lib.sh"
TOKEN="$(service_token)"
ML="http://127.0.0.1:$ML_PORT" API="http://localhost:$API_PORT" WEB="http://localhost:$WEB_PORT"
fail=0
check() { if eval "$2"; then ok "$1"; else warn "FAIL: $1"; fail=1; fi; }

check "LM Studio lists $LLM_MODEL" \
  "curl -s -m 3 '$LM_URL/models' | jq -e --arg m '$LLM_MODEL' '.data[]|select(.id==\$m)' >/dev/null"
check "ML ready with release $RELEASE_ID" \
  "curl -s -m 3 '$ML/readyz' -H 'Authorization: Bearer $TOKEN' | grep -q '$RELEASE_ID'"
check "ML refuses requests without a token (401)" \
  "[ \"\$(curl -s -o /dev/null -w '%{http_code}' -m 3 '$ML/readyz')\" = 401 ]"

say "Search check (Analyze)"
for Q in "Ish beruvchi oktabr oyi uchun ish haqimni toʻlamadi" \
         "Svetoforning qizil chirogʻida oʻtib ketsam qanday jarima bor" \
         "Ijaraga olgan kvartiramdan meni chiqarib yubormoqchi"; do
  body="$(jq -n --arg q "$Q" --arg r "$RELEASE_ID" \
    '{request_id:"smoke",release_id:$r,question:$q,locale:"uz_latn",facts:[],top_k:3}' |
    curl -s -m 10 "$ML/internal/v1/analyze" -H "Authorization: Bearer $TOKEN" \
      -H 'Content-Type: application/json' --data-binary @-)"
  if echo "$body" | jq -e '.candidates | length > 0' >/dev/null 2>&1; then
    ok "$Q"
    echo "$body" | jq -r '.candidates[] | "      " + .provision_version_id'
  else
    warn "FAIL: no candidates for: $Q  ($body)"; fail=1
  fi
done

check "Go API ready" "curl -s -m 3 -o /dev/null -w '%{http_code}' '$API/readyz' | grep -q '^2'"
check "Web app answers" "curl -s -m 5 -o /dev/null -w '%{http_code}' '$WEB' | grep -q '^2'"

if [ "${FULL:-0}" = 1 ]; then
  say "One real turn through Go (takes ~15-25 s)"
  jar="$(mktemp)"
  start=$(date +%s)
  reply="$(jq -n '{message:"Telefon buzildi",answer_locale:"uz_latn",actions:[],state_token:null}' |
    curl -s -m 90 -c "$jar" -b "$jar" "$API/v1/guide" -H "Origin: $WEB" \
      -H 'Content-Type: application/json' --data-binary @-)"
  rm -f "$jar"
  if echo "$reply" | jq -e . >/dev/null 2>&1; then
    ok "guide answered in $(( $(date +%s) - start )) s"
    echo "$reply" | jq 'del(.state_token)' | head -40
  else
    warn "FAIL: guide reply: ${reply:0:300}"; fail=1
    [ "$SIGN_IN" = true ] && warn "sign-in is on; FULL=1 needs SIGN_IN=false"
  fi
fi

echo
[ "$fail" = 0 ] && ok "all checks passed" || die "some checks failed (logs in $RUN)"
