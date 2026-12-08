#!/usr/bin/env bash
# Official llamaperf-bench 1.1.0 against the published Hugging Face bundle
# (AgentAtelier/Qwen3.8-27b-rx6800), two arms on one lease:
#   dflash : PRESET=a4-dflash  (published config: DFlash2 + SAM + adaptive draft)
#   nospec : PRESET=minimal    (same trunk + tokenizer, SAM=0, no DFlash2, no MTP)
#
# No benchmark tuning: standard-1 defaults (450 words / 256 tokens / 1 warmup /
# 5 runs) and the client's own --depth-runs default (3) at 4k,16k,32k,64k.
#
#   gpu-lease run -- bash <this file>
set -Eeuo pipefail

G2=<workspace>/goss2
PUB=<goss-repo>
OUT="$G2/results/llamaperf_20261208T2130Z"
BENCH="$OUT/llamaperf-bench.mjs"
PORT=18099
BASE="http://127.0.0.1:$PORT"
mkdir -p "$OUT"

unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HSA_OVERRIDE_GFX_VERSION
export ROCR_VISIBLE_DEVICES=1 HSA_ENABLE_COREDUMP=0

GPU=""
for d in /sys/class/drm/card*/device; do
    if [[ -r "$d/device" ]] && [[ "$(<"$d/device")" == 0x73bf ]]; then GPU=$d; break; fi
done
[[ -n $GPU ]] || { echo "RX 6800 sysfs not found" >&2; exit 4; }
vram_now() { cat "$GPU/mem_info_vram_used"; }
gtt_now()  { cat "$GPU/mem_info_gtt_used"; }

SRV_PID=""; SAMP_PIDS=()
cleanup() {
    for p in "${SAMP_PIDS[@]:-}"; do [[ -n $p ]] && kill -TERM "$p" 2>/dev/null || true; done
    if [[ -n $SRV_PID ]]; then kill -TERM "$SRV_PID" 2>/dev/null || true; wait "$SRV_PID" 2>/dev/null || true; fi
    SAMP_PIDS=(); SRV_PID=""
}
trap cleanup EXIT

wait_health() {
    local dir=$1 srv=$2
    for _ in $(seq 600); do
        if curl -fsS --noproxy '*' -m 3 "$BASE/health" > "$dir/health.json" 2>/dev/null; then
            if python3 -c "import json,sys;h=json.load(open('$dir/health.json'));sys.exit(0 if h.get('status')=='ok' and not h.get('loading',True) else 1)" 2>/dev/null; then
                return 0
            fi
        fi
        kill -0 "$srv" 2>/dev/null || { echo "SERVER_DIED $dir" | tee -a "$OUT/run.log"; tail -30 "$dir/server.log" | tee -a "$OUT/run.log"; return 1; }
        sleep 2
    done
    echo "SERVER_TIMEOUT $dir" | tee -a "$OUT/run.log"; return 1
}

sample_loop() {  # $1 = csv
    local csv=$1
    echo "epoch,vram_used_bytes,gtt_used_bytes" > "$csv"
    while true; do echo "$(date +%s.%3N),$(vram_now),$(gtt_now)" >> "$csv"; sleep 0.5; done
}

run_arm() {
    local tag=$1; shift
    local dir="$OUT/$tag"; mkdir -p "$dir/probe"
    local pre_gtt pre_vram
    pre_gtt=$(gtt_now); pre_vram=$(vram_now)
    echo "=== arm $tag start $(date -u +%Y-%m-%dT%H:%M:%SZ) pre_gtt=$pre_gtt pre_vram=$pre_vram ===" | tee -a "$OUT/run.log"
    printf '%s\n' "$@" | tee "$dir/env.txt"

    env "$@" "$PUB/presets/launch.sh" > "$dir/server.log" 2>&1 &
    SRV_PID=$!
    wait_health "$dir" "$SRV_PID"
    cp "$dir/health.json" "$dir/health_at_bench.json"
    cat "$dir/health.json" | tee -a "$OUT/run.log"; echo | tee -a "$OUT/run.log"

    bash "$G2/results/decode_mem_20261206/clock_sampler.sh" "$dir/clocks.csv" & SAMP_PIDS+=($!)
    sample_loop "$dir/vram_gtt.csv" & SAMP_PIDS+=($!)
    sleep 2

    # Model id: prefer the Hugging Face bundle name if the server accepts it.
    local MODEL_ID
    MODEL_ID=$(curl -fsS --noproxy '*' -m 5 "$BASE/v1/models" | python3 -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])')
    echo "server_model_id=$MODEL_ID" | tee -a "$OUT/run.log"
    local hf_id=AgentAtelier/Qwen3.8-27b-rx6800 probe_code
    probe_code=$(curl -s -o /dev/null -w '%{http_code}' --noproxy '*' -m 120 -X POST "$BASE/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"$hf_id\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":2,\"temperature\":0}")
    local BENCH_MODEL
    if [[ $probe_code == 200 ]]; then BENCH_MODEL=$hf_id; else BENCH_MODEL=$MODEL_ID; fi
    echo "bench_model_arg=$BENCH_MODEL (hf-id probe HTTP $probe_code)" | tee -a "$OUT/run.log"

    # 1. canonical standard-1 text report (this is exactly what --submit sends)
    set +e
    node "$BENCH" --endpoint "$BASE/v1" --model "$BENCH_MODEL" > "$dir/llamaperf_standard1.txt" 2> "$dir/llamaperf_standard1.log"
    local rc1=$?
    # 2. same workload, exact (unrounded) JSON, plus the depth sweep
    node "$BENCH" --endpoint "$BASE/v1" --model "$BENCH_MODEL" \
        --depths 4k,16k,32k,64k --depth-runs 3 --json > "$dir/llamaperf_depths.json" 2> "$dir/llamaperf_depths.log"
    local rc2=$?
    set -e
    echo "llamaperf rc: standard1=$rc1 depths_json=$rc2" | tee -a "$OUT/run.log"

    # 3. token-accounting / streaming probe, last so it cannot perturb the runs above
    python3 "$OUT/probe_accounting.py" --port "$PORT" --max-tokens 256 --out "$dir/probe" \
        > "$dir/probe/stdout.txt" 2>&1 || echo "PROBE_FAILED $tag" | tee -a "$OUT/run.log"

    cat "$dir/llamaperf_standard1.txt" | tee -a "$OUT/run.log"
    python3 - "$dir" <<'PY' | tee -a "$OUT/run.log"
import json,sys,pathlib
d=pathlib.Path(sys.argv[1])
try:
    j=json.load(open(d/"llamaperf_depths.json"))
except Exception as e:
    print("could not parse depths json:",e); raise SystemExit(0)
print("median:",json.dumps(j["median"]))
print("range gen_tps:",min(r["genTps"] for r in j["results"]),"to",max(r["genTps"] for r in j["results"]))
for dep in j["depths"]:
    print(f"depth {dep['targetTokens']:>6} ok={len(dep['runs'])} fail={len(dep['failures'])} median={json.dumps(dep['median'])}")
    for f in dep["failures"]: print("  FAIL:",f["error"])
PY

    kill -TERM "$SRV_PID" 2>/dev/null || true; wait "$SRV_PID" 2>/dev/null || true; SRV_PID=""
    for p in "${SAMP_PIDS[@]}"; do kill -TERM "$p" 2>/dev/null || true; wait "$p" 2>/dev/null || true; done
    SAMP_PIDS=()
    sleep 2
    local post_gtt post_vram
    post_gtt=$(gtt_now); post_vram=$(vram_now)
    echo "=== arm $tag end $(date -u +%Y-%m-%dT%H:%M:%SZ) gtt_delta=$((post_gtt-pre_gtt)) vram_delta=$((post_vram-pre_vram)) peak_vram=$(awk -F, 'NR>1&&$2>m{m=$2}END{print m}' "$dir/vram_gtt.csv") peak_gtt=$(awk -F, 'NR>1&&$3>m{m=$3}END{print m}' "$dir/vram_gtt.csv") ===" | tee -a "$OUT/run.log"
}

START_GTT=$(gtt_now)
echo "=== LLAMAPERF RUN START $(date -u +%Y-%m-%dT%H:%M:%SZ) gtt=$START_GTT bench_sha=$(sha256sum "$BENCH" | cut -d' ' -f1) ===" | tee "$OUT/run.log"

run_arm dflash PORT="$PORT" PRESET=a4-dflash SAM=1 ADAPTIVE_DRAFT=1 POOL=65536
run_arm nospec PORT="$PORT" PRESET=minimal SAM=0 ADAPTIVE_DRAFT=0 POOL=65536

echo "=== LLAMAPERF RUN END $(date -u +%Y-%m-%dT%H:%M:%SZ) total_gtt_delta=$(( $(gtt_now) - START_GTT )) ===" | tee -a "$OUT/run.log"
