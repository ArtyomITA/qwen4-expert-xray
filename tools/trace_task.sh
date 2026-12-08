#!/usr/bin/env bash
# Records the expert routing of Qwen4-35B-A3B on a set of prompts with llama.cpp's MoE cache trace (LLAMA_MOE_CACHE_TRACE).
# Every expert stays in RAM (-cmoe) so that all 40 layers are traced; the expert cache only saves disk reads,
# the trace holds every choice of the router. One server start per trace; every answer is saved next to it.
# Usage: bash tools/trace_task.sh <name> <prompt.txt...>
#   env: BIN (llama.cpp bin dir), MODEL (first GGUF), PLE (n-gram table), OUT (default traces),
#        N (tokens per prompt, 700), EFFORT (low|off|high, default low), CACHE_MIB (3500)
set -u
NAME=$1; shift
BIN=${BIN:-llama.cpp/build/bin}
MODEL=${MODEL:-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}
PLE=${PLE:-Qwen4-35B-A3B-ngram-Q8_0.gguf}
OUT=${OUT:-traces}; N=${N:-700}; PORT=${PORT:-8093}
mkdir -p "$OUT"
TR="$OUT/f1-$NAME.trace"; LOG="$OUT/server_$NAME.log"
SERVER="$BIN/llama-server"; [[ -x $SERVER ]] || SERVER="$BIN/llama-server.exe"
TRP=$TR; command -v cygpath > /dev/null && TRP=$(cygpath -w "$TR")
rm -f "$TR"
LLAMA_MOE_CACHE_TRACE="$TRP" "$SERVER" -m "$MODEL" --ple "$PLE" --port "$PORT" --no-webui \
  -ngl 99 -fa on -np 1 -t 6 -c 16384 --fit off --cache-ram 0 --no-mmproj --jinja \
  -cmoe --moe-cache-mib "${CACHE_MIB:-3500}" > "$LOG" 2>&1 &
PID=$!
until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
  kill -0 $PID 2>/dev/null || { echo "server exited, see $LOG"; tail -20 "$LOG"; exit 1; }
  sleep 1
done
for p in "$@"; do
  REQ=$(P="$p" N="$N" python -c "import json,os; print(json.dumps({'messages':[{'role':'user','content':open(os.environ['P'],encoding='utf-8').read()}],'max_tokens':int(os.environ['N']),'temperature':1.0,'top_p':0.95,'top_k':20,'seed':42,'reasoning_effort':os.environ.get('EFFORT','low')}))")
  curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "$REQ" \
    | tee "$OUT/f1-$NAME-$(basename "$p" .txt).json" \
    | python -c "import sys,json; t=json.load(sys.stdin)['timings']; print(f\"$(basename "$p"): {t['predicted_n']} tokens, {t['predicted_per_second']:.2f} tok/s\")"
done
kill $PID; wait $PID 2>/dev/null
ls -la "$TR"
