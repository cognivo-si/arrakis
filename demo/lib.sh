#!/usr/bin/env bash
# Shared settings and helpers for the local Huquqim demo (make huquqim-ai).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # this repository
ML_DIR="$ROOT"
GO_DIR="$ROOT/app"                  # Go API + Next.js web app
# Corpus, models and indexes live outside Git, next to the repository by default.
DATA="${HUQUQIM_DATA:-$(cd "$ROOT/.." && pwd)/huquqim-ai-data}"
RUN="$ROOT/.huquqim-run"            # logs, pid files, built binaries

ML_PORT="${ML_PORT:-8082}"
API_PORT="${API_PORT:-8090}"
WEB_PORT="${WEB_PORT:-3002}"
LM_URL="${LM_URL:-http://127.0.0.1:1234/v1}"
LLM_MODEL="${LLM_MODEL:-qwen/qwen3.5-9b}"
RELEASE_ID="${RELEASE_ID:-demo-draft-r3}"
HYBRID="${HYBRID:-0}"               # 1 = BM25 + bge-m3 search (needs make huquqim-ai-hybrid-index)
SIGN_IN="${SIGN_IN:-false}"         # true = require Google/email sign-in in the demo

BROAD="$DATA/lexuz/broad/sha256-16157a8bc6678d4af55354bb409efae438af0bda96a2f580ed4aed1f2325885b"
ENCODER="$DATA/models/bge-m3/5617a9f61b028005a4858fdac845db406aefb181"
RELEASE_DIR="$GO_DIR/db/releases/local/$RELEASE_ID"
ML_RELEASE="$DATA/index/$RELEASE_ID-related-release"
BM25_INDEX="$DATA/index/$RELEASE_ID-bm25"
HYBRID_INDEX="$DATA/index/$RELEASE_ID-hybrid"

mkdir -p "$RUN"

say()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
ok()   { printf '\033[1;32m ok\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m !!\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31mERR\033[0m %s\n' "$*" >&2; exit 1; }

service_token() {
  local token
  token="$(grep '^ANALYZE_TOKEN=' "$GO_DIR/.env" | cut -d= -f2-)"
  [ -n "$token" ] || die "ANALYZE_TOKEN is empty in $GO_DIR/.env"
  printf '%s' "$token"
}

port_pid() { lsof -ti "tcp:$1" -sTCP:LISTEN 2>/dev/null | head -1 || true; }

# Refuse to start on a port someone else holds; never kill foreign processes.
require_free_port() {
  local port="$1" name="$2" pid
  pid="$(port_pid "$port")"
  [ -z "$pid" ] && return 0
  if [ -f "$RUN/$name.pid" ] && kill -0 "$(cat "$RUN/$name.pid")" 2>/dev/null; then
    die "$name already running on :$port (make huquqim-ai-stop first)"
  fi
  die "port $port ($name) is used by PID $pid: $(ps -o command= -p "$pid" | cut -c1-100)
     Stop that process yourself (Ctrl+C in its terminal), or choose another port
     (ML_PORT=, API_PORT=, WEB_PORT= on the make command line)."
}

# wait_http URL SECONDS [curl args...] -> waits for any HTTP 2xx
wait_http() {
  local url="$1" secs="$2"; shift 2
  local i code
  for ((i = 0; i < secs; i++)); do
    code="$(curl -s -o /dev/null -w '%{http_code}' -m 3 "$@" "$url" || true)"
    case "$code" in 2??) return 0 ;; esac
    sleep 1
  done
  return 1
}

# start_bg NAME DIR COMMAND...  (env is inherited from the caller)
start_bg() {
  local name="$1" dir="$2"; shift 2
  (cd "$dir" || exit 1; nohup "$@" >"$RUN/$name.log" 2>&1 & echo $! >"$RUN/$name.pid")
}

tree_pids() {  # a pid and all its descendants
  local pid="$1" child
  echo "$pid"
  for child in $(pgrep -P "$pid" 2>/dev/null || true); do tree_pids "$child"; done
}

# Stop a process tree and wait until it is really gone (up to 15 s, then force).
kill_tree() {
  local pids i alive p
  pids="$(tree_pids "$1")"
  kill $pids 2>/dev/null || true
  for ((i = 0; i < 30; i++)); do
    alive=""
    for p in $pids; do kill -0 "$p" 2>/dev/null && alive="$alive $p"; done
    [ -z "$alive" ] && return 0
    sleep 0.5
  done
  kill -9 $alive 2>/dev/null || true
}

show_log() { warn "last lines of $RUN/$1.log:"; tail -n 30 "$RUN/$1.log" >&2 || true; }
