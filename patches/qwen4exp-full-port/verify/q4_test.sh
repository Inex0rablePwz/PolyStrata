#!/usr/bin/env bash
# Isolated qwen4exp port smoke test, one GPU window on the 3080 Ti, bound by UUID.
#   stage 1: llama.cpp reference  - llama-server on 127.0.0.1:19998, /completion, greedy, raw prompt
#   stage 2: the port             - strata-poly CLI, same token ids, greedy
# A watchdog keeps the 180B strata engine's auto-restarts off the card for the window: it SIGTERMs only the
# process matching "terminal/engine/strata --serve --pack".  llama-swap (:8080), the python servers,
# everything on the 3060 and terminal/strata-iq3_xxs.json are not touched (the config is only hashed).
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"   # the harness lives with the prompt/ids; scratch output under run/
UUID=GPU-160a10ef-6095-54fd-d6f5-9cf0968396f8
DIR=/home/inex/models/Qwen4-35B-A3B-UD-Q5_K_M
MODEL=$DIR/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf
POLY=/home/inex/PolyStrata/terminal/build-poly/strata-poly
LLAMA=/home/inex/llama.cpp/build/bin/llama-server
PY=/home/inex/PolyStrata/terminal/.venv/bin/python
CFG=/home/inex/PolyStrata/terminal/strata-iq3_xxs.json
OUT=${Q4_OUT:-$HERE/run}
mkdir -p "$OUT"
ENGINE_PAT='terminal/engine/strata --serve --pack'

log() { echo "[$(date +%H:%M:%S)] $*"; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$UUID" 2>/dev/null || echo 99999; }

kill_engine() {   # SIGTERM only the engine binary whose command line matches, never a shell quoting the pattern
  for p in $(pgrep -f "$ENGINE_PAT" 2>/dev/null); do
    [[ "$(cat /proc/$p/comm 2>/dev/null)" == strata* ]] && kill -TERM "$p" 2>/dev/null
  done
}

wait_free() {   # polls up to $1 times, 5 s apart, killing engine restarts that grab the card
  for ((i = 0; i < ${1:-36}; i++)); do
    (( $(used) < 1500 )) && return 0
    kill_engine
    sleep 5
  done
  return 1
}

rm -f "$OUT/DONE" "$OUT/poly.out" "$OUT/poly.err" "$OUT/ref.json"
sha256sum "$CFG" > "$OUT/cfg_before.txt"

watchdog() { while :; do sleep 10; kill_engine; done; }
watchdog & WD=$!

log "3080 Ti at $(used) MiB; waiting for it to free"
if ! wait_free 48; then
    log "ABORT: the 3080 Ti never freed"
    kill $WD 2>/dev/null
    echo "DONE rc=2 nofree $(date)" > "$OUT/DONE"
    exit 2
fi

# ---- stage 1: the llama.cpp reference (the flags of the earlier documented smoke run) ----
log "starting llama-server :19998"
"$LLAMA" --model "$MODEL" --host 127.0.0.1 --port 19998 -ngl 99 -ot ".ffn_.*_exps.=CPU" \
    -c 4096 -b 2048 -ub 512 -fa on --threads 6 --threads-batch 12 --prio 2 --spec-type none \
    > "$OUT/llama.log" 2>&1 &
LLA=$!
up=0
for ((i = 0; i < 150; i++)); do
    sleep 2
    curl -s -m 3 http://127.0.0.1:19998/health 2>/dev/null | grep -q ok && { up=1; break; }
done
if (( up )); then
    curl -s -m 180 http://127.0.0.1:19998/completion -H 'Content-Type: application/json' \
        -d "{\"prompt\": \"$(cat "$HERE/prompt.txt")\", \"max_tokens\": 256, \"temperature\": 0}" > "$OUT/ref.json"
    log "reference answer captured"
else
    echo '{"error": "llama-server never became healthy - see llama.log"}' > "$OUT/ref.json"
    log "WARN: llama-server never became healthy"
fi
kill -TERM $LLA 2>/dev/null
wait $LLA 2>/dev/null
log "llama.cpp stage done: card at $(used) MiB"

# ---- stage 2: the port ----
if ! wait_free 60; then log "WARN: card still busy before the port run; trying anyway"; fi
log "starting strata-poly"
timeout 1500 "$POLY" --model "$MODEL" --tokens "$(cat "$HERE/ids.txt")" --max-new 256 --max-context 4096 --dump-layers \
    > "$OUT/poly.out" 2> "$OUT/poly.err"
rc=$?
log "strata-poly exit $rc"
$PY "$HERE/q4_tok.py" decode "$MODEL" "$OUT/poly.out" > "$OUT/poly.txt" 2> "$OUT/decode.err"

sha256sum "$CFG" > "$OUT/cfg_after.txt"
{
    echo "=== reference (llama.cpp, 127.0.0.1:19998) ==="
    cat "$OUT/ref.json"
    echo
    echo "=== port (strata-poly CLI) ==="
    head -c 1200 "$OUT/poly.txt"
    echo
    echo "=== port blk0/blk1 stage dumps ==="
    grep -E "blk=(0|1) " "$OUT/poly.err" | head -12
    echo "=== port log, key lines ==="
    grep -iE "strata-poly|qwen4exp|error|expert cache|INFO" "$OUT/poly.err" | tail -14
    echo "=== GPU after ==="
    nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader
    echo "=== cfg sha before/after ==="
    cat "$OUT/cfg_before.txt" "$OUT/cfg_after.txt"
} > "$OUT/summary.txt" 2>&1

kill $WD 2>/dev/null
log "DONE rc=$rc"
echo "DONE rc=$rc $(date)" > "$OUT/DONE"
