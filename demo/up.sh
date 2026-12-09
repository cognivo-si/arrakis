#!/usr/bin/env bash
# Start the whole local demo: LM Studio check, Postgres, release, ML service, Go API, web app.
source "$(dirname "$0")/lib.sh"

# ---------------------------------------------------------------- 0. preflight
say "Preflight"
for tool in docker go uv npm curl jq lsof; do
  command -v "$tool" >/dev/null || die "missing tool: $tool"
done
[ -f "$GO_DIR/.env" ] || die "missing $GO_DIR/.env (cp .env.example .env and fill it in)"
[ -d "$DATA" ] || die "data folder missing: $DATA (set HUQUQIM_DATA=/path/to/huquqim-ai-data)"
if [ ! -d "$GO_DIR/web/node_modules" ]; then
  say "Installing web dependencies (first run only)"
  npm ci --prefix "$GO_DIR/web" >"$RUN/npm.log" 2>&1 || { show_log npm; die "npm ci failed"; }
fi
require_free_port "$ML_PORT" ml
require_free_port "$API_PORT" api
require_free_port "$WEB_PORT" web
TOKEN="$(service_token)"
ok "tools, .env and ports :$ML_PORT :$API_PORT :$WEB_PORT"

# ---------------------------------------------------------------- 1. LM Studio + Qwen
say "LM Studio ($LLM_MODEL)"
if ! curl -s -m 3 "$LM_URL/models" >/dev/null; then
  LMS0="$(command -v lms || echo "$HOME/.lmstudio/bin/lms")"
  [ -x "$LMS0" ] || die "LM Studio server is not running at $LM_URL; open LM Studio and start the server"
  "$LMS0" server start >/dev/null 2>&1 || true
  wait_http "$LM_URL/models" 30 || die "LM Studio server did not start at $LM_URL"
fi
LMS="$(command -v lms || echo "$HOME/.lmstudio/bin/lms")"
LLM_CONTEXT="${LLM_CONTEXT:-16384}"
if [ -x "$LMS" ]; then
  # LM Studio's default here is a 262k context with 4 parallel slots: that reserves several GB
  # and makes every reply slow. One demo user needs one slot and ~16k tokens.
  if ! "$LMS" ps 2>/dev/null | awk -v m="$LLM_MODEL" -v c="$LLM_CONTEXT" '$1 == m && $6 == c && $7 == 1 {ok=1} END {exit !ok}'; then
    say "Loading $LLM_MODEL with context $LLM_CONTEXT, 1 slot, full GPU"
    "$LMS" unload "$LLM_MODEL" >/dev/null 2>&1 || true
    "$LMS" load "$LLM_MODEL" -c "$LLM_CONTEXT" --parallel 1 --gpu max -y >"$RUN/lmstudio.log" 2>&1 \
      || { show_log lmstudio; die "could not load $LLM_MODEL in LM Studio"; }
  fi
fi
curl -s "$LM_URL/models" | jq -e --arg m "$LLM_MODEL" '.data[] | select(.id == $m)' >/dev/null \
  || die "$LLM_MODEL is not available in LM Studio; download or load it"
say "Warming up $LLM_MODEL (first load can take a minute)"
reply="$(curl -s -m 180 "$LM_URL/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$LLM_MODEL\",\"reasoning_effort\":\"none\",\"max_tokens\":8,
       \"messages\":[{\"role\":\"user\",\"content\":\"Salom\"}]}" \
  | jq -r '.choices[0].message.content // empty' || true)"
[ -n "$reply" ] || die "$LLM_MODEL did not answer; check LM Studio"
ok "Qwen answers"

# ---------------------------------------------------------------- 2. Postgres + migrations
say "Postgres"
(cd "$GO_DIR" && docker compose --env-file .env -f db/docker-compose.yml up -d --wait postgres) \
  >"$RUN/postgres.log" 2>&1 || { show_log postgres; die "Postgres did not start"; }
(
  cd "$GO_DIR" && set -a && . ./.env && set +a && cd api &&
  go run github.com/pressly/goose/v3/cmd/goose@v3.30.2 -dir ../db/migrations postgres "$DATABASE_URL" up
) >"$RUN/migrate.log" 2>&1 || { show_log migrate; die "migrations failed"; }
ok "database up, migrations applied"

# ---------------------------------------------------------------- 3. release (29 laws)
say "Release $RELEASE_ID"
if [ ! -f "$RELEASE_DIR/manifest.json" ]; then
  [ -f "$BROAD/provisions.jsonl" ] || die "broad corpus missing: $BROAD"
  (cd "$GO_DIR/api" && go run ./cmd/releasebuild -corpus "$BROAD/provisions.jsonl" \
     -out "../db/releases/local/$RELEASE_ID" -release-id "$RELEASE_ID") \
    >"$RUN/release.log" 2>&1 || { show_log release; die "release build failed"; }
fi
(
  cd "$GO_DIR" && set -a && . ./.env && set +a && cd api &&
  go run ./cmd/importer validate "../db/releases/local/$RELEASE_ID" &&
  go run ./cmd/importer import "../db/releases/local/$RELEASE_ID" &&
  go run ./cmd/importer activate "$RELEASE_ID"
) >"$RUN/import.log" 2>&1 || { show_log import; die "release import failed"; }
ok "$RELEASE_ID imported and active"

# ---------------------------------------------------------------- 4. ML search index
say "ML search index"
if [ ! -f "$BM25_INDEX/manifest.json" ]; then
  # ML copy of the release with only the related corpus: Go's draft provisions are
  # unreviewed and the ML index (correctly) refuses unreviewed rows in provisions.jsonl.
  rm -rf "$ML_RELEASE" && mkdir -p "$ML_RELEASE"
  cp "$RELEASE_DIR/related_corpus.jsonl" "$RELEASE_DIR/rules.jsonl" "$RELEASE_DIR/channels.jsonl" "$ML_RELEASE/"
  : >"$ML_RELEASE/provisions.jsonl"
  python3 - "$RELEASE_DIR/manifest.json" "$ML_RELEASE" <<'PY'
import hashlib, json, pathlib, sys
manifest = json.load(open(sys.argv[1]))
for entry in manifest["files"]:
    if entry["path"] == "provisions.jsonl":
        entry["rows"], entry["sha256"] = 0, hashlib.sha256(b"").hexdigest()
(pathlib.Path(sys.argv[2]) / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
PY
  (cd "$ML_DIR" && uv run --locked python -m huquqim_ml.cli build-index "$ML_RELEASE" "$BM25_INDEX") \
    >"$RUN/index.log" 2>&1 || { show_log index; die "ML index build failed"; }
fi
if [ "$HYBRID" = "1" ]; then
  [ -f "$HYBRID_INDEX/manifest.json" ] || die "no hybrid index: run make huquqim-ai-hybrid-index first"
  INDEX="$HYBRID_INDEX"; SEARCH="hybrid (BM25 + bge-m3)"
else
  INDEX="$BM25_INDEX"; SEARCH="BM25 keyword"
fi
ok "$SEARCH index: $INDEX"

# ---------------------------------------------------------------- 5. ML service
say "ML service on :$ML_PORT"
export HUQUQIM_SERVICE_TOKEN="$TOKEN"
export HUQUQIM_INDEX_DIR="$INDEX" HUQUQIM_RELEASE_ID="$RELEASE_ID"
export HUQUQIM_MODEL_BASE_URL="$LM_URL" HUQUQIM_MODEL="$LLM_MODEL"
export HUQUQIM_MODEL_REVISION="lmstudio-qwen3.5-9b-q4_k_m" HUQUQIM_MODEL_SERVER=lmstudio
export HUQUQIM_GENERATE_TIMEOUT_MS=60000 HUQUQIM_ANALYZE_TIMEOUT_MS=3000
export HUQUQIM_QUERY_EXPANSION="${QUERY_EXPANSION:-1}"   # everyday words -> legal terms (draft glossary)
# A laptop reads long prompts slowly: send Qwen the best 4 articles, each cut to 2,500 characters.
export HUQUQIM_MAX_PASSAGES="${MAX_PASSAGES:-4}" HUQUQIM_MAX_PASSAGE_CHARS="${MAX_PASSAGE_CHARS:-2500}"
EXTRA=()
if [ "$HYBRID" = "1" ]; then
  export HUQUQIM_RETRIEVER=hybrid HUQUQIM_DENSE_MODEL_DIR="$ENCODER" HUQUQIM_DENSE_DEVICE="${DENSE_DEVICE:-mps}"
  EXTRA=(--extra dense)
fi
start_bg ml "$ML_DIR" uv run --locked ${EXTRA[@]+"${EXTRA[@]}"} uvicorn huquqim_ml.serve:create_app_from_env \
  --factory --host 127.0.0.1 --port "$ML_PORT" --no-access-log
wait_http "http://127.0.0.1:$ML_PORT/readyz" 180 -H "Authorization: Bearer $TOKEN" \
  || { show_log ml; die "ML service not ready"; }
# The first search loads the encoder; do it now so the first real question is not the slow one.
jq -n --arg r "$RELEASE_ID" '{request_id:"warmup",release_id:$r,question:"ish haqi",locale:"uz_latn",facts:[],top_k:3}' |
  curl -s -o /dev/null -m 30 "http://127.0.0.1:$ML_PORT/internal/v1/analyze" -H "Authorization: Bearer $TOKEN" \
    -H 'Content-Type: application/json' --data-binary @- || true
ok "ML ready (search warmed up)"

# ---------------------------------------------------------------- 6. Go API
say "Go API on :$API_PORT"
(cd "$GO_DIR/api" && go build -o "$RUN/api-bin" ./cmd/api) >"$RUN/api-build.log" 2>&1 \
  || { show_log api-build; die "Go API build failed"; }
(
  cd "$GO_DIR" && set -a && . ./.env && set +a
  export LISTEN_ADDR="localhost:$API_PORT" ALLOWED_ORIGIN="http://localhost:$WEB_PORT"
  export GENERAL_ANSWERS=true GUIDED_ANSWERS=false ALLOW_DRAFT_RULES=true COOKIE_SECURE=false
  export ANALYZE_URL="http://127.0.0.1:$ML_PORT" ANALYZE_TOKEN="$TOKEN" GENERATE_TIMEOUT=60s ANALYZE_TIMEOUT=3s
  export REQUIRE_SIGN_IN="$SIGN_IN"
  start_bg api "$GO_DIR/api" "$RUN/api-bin"
)
wait_http "http://localhost:$API_PORT/readyz" 60 || { show_log api; die "Go API not ready"; }
ok "API ready"

# ---------------------------------------------------------------- 7. web app
say "Web app on :$WEB_PORT"
(
  export NEXT_PUBLIC_API_BASE_URL="http://localhost:$API_PORT" GENERAL_ANSWERS=true GUIDED_ANSWERS=false
  start_bg web "$GO_DIR" npm --prefix web run dev -- --hostname localhost --port "$WEB_PORT"
)
wait_http "http://localhost:$WEB_PORT" 120 || { show_log web; die "web app not ready"; }
ok "web ready"

cat <<EOF

  Huquqim AI demo is running
  ------------------------------------------------------------
  Open:        http://localhost:$WEB_PORT
  Search:      $SEARCH over 29 laws (release $RELEASE_ID)
  LLM:         $LLM_MODEL via LM Studio (answers take ~15-25 s on this Mac)
  Sign-in:     REQUIRE_SIGN_IN=$SIGN_IN
  Logs:        $RUN/{ml,api,web}.log
  Check:       make huquqim-ai-test
  Stop:        make huquqim-ai-stop

EOF
[ "${OPEN:-1}" = "1" ] && open "http://localhost:$WEB_PORT" || true
