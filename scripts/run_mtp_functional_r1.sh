#!/usr/bin/env bash
# Durable MTP-1 functional recovery after instrumentation-induced abort.
set -euo pipefail
ROOT=/opt/hy3/projects/hy3-balanced-chat8
RUN=$ROOT/runs/20260715T092038Z-mtp-opt-r1
C=$ROOT/campaign
P=$RUN/performance/mtp
M=$RUN/metrics
LOG=$RUN/logs/driver.log
mkdir -p "$P" "$M" "$RUN/logs"
exec >>"$LOG" 2>&1
fail(){ printf '%s FAILED %s\n' "$(date -u +%FT%TZ)" "$*"; touch "$RUN/MTP_OPT_FAILED"; exit 1; }
cleanup(){ [[ -d "$P" ]] && touch "$P/STOP" 2>/dev/null || true; }
trap 'rc=$?; cleanup; ((rc==0)) || touch "$RUN/MTP_OPT_FAILED"' EXIT INT TERM
printf '%s DRIVER_STARTED\n' "$(date -u +%FT%TZ)"
for h in hy3-head.local hy3-worker.local; do
  [[ -z "$(ssh "$h" "docker ps --filter name=hy3-v025 --format '{{.Names}}'")" ]] || fail preexisting_hy3_container_$h
done
OWNER_SESSION=hy3-mtp-opt-r1-owner
tmux has-session -t "$OWNER_SESSION" 2>/dev/null && fail owner_session_exists
tmux new-session -d -s "$OWNER_SESSION" "GPU_SYNC_CHECK_MODE='' KV_CACHE_MEMORY_BYTES=1024M MAX_NUM_SEQS=1 MAX_NUM_BATCHED_TOKENS=2048 exec '$C/profile_owner_mtp_opt.sh' mtp r1-mtp1-o0 0.735 '$RUN'"
for _ in $(seq 1 360); do
  [[ -e "$P/OWNER_FAILED" ]] && fail owner_failed
  [[ -e "$P/READY" ]] && break
  sleep 5
done
[[ -e "$P/READY" ]] || fail owner_ready_timeout
owner_alive(){ [[ -e "$P/READY" && ! -e "$P/OWNER_FAILED" ]] && curl -fsS --max-time 5 http://hy3-head.local:8004/v1/models >/dev/null; }
owner_alive || fail unhealthy_after_ready
curl -fsS http://hy3-head.local:8004/metrics > "$M/mtp_start.prom"
printf '%s OWNER_READY\n' "$(date -u +%FT%TZ)"
python3 "$C/forced_decode_gate.py" --url http://hy3-head.local:8004/v1/chat/completions --length 32 --repeats 3 --out "$P/warmup-32" || fail warmup_32
owner_alive || fail unhealthy_after_warmup
python3 "$C/forced_decode_gate.py" --url http://hy3-head.local:8004/v1/chat/completions --length 128 --repeats 3 --out "$P/forced-128" || fail forced_128
curl -fsS http://hy3-head.local:8004/metrics > "$M/mtp_working.prom"
python3 "$C/mtp_acceptance_delta.py" --start "$M/mtp_start.prom" --end "$M/mtp_working.prom" --out "$P/acceptance-working.json" --require-positive || fail acceptance_working
owner_alive || fail unhealthy_after_128
touch "$RUN/MTP_WORKING"
printf '%s MTP_WORKING\n' "$(date -u +%FT%TZ)"
for n in 512 1024; do
  python3 "$C/forced_decode_gate.py" --url http://hy3-head.local:8004/v1/chat/completions --length "$n" --repeats 3 --out "$P/forced-$n" || fail forced_$n
  curl -fsS http://hy3-head.local:8004/metrics > "$M/mtp_forced_${n}.prom"
  owner_alive || fail unhealthy_after_$n
  printf '%s FORCED_PASS length=%s\n' "$(date -u +%FT%TZ)" "$n"
done
python3 "$C/mtp_representative_gate.py" --url http://hy3-head.local:8004/v1/chat/completions --out "$P/representative-100" || fail representative_100
owner_alive || fail unhealthy_after_representative
python3 "$C/http_concurrency_gate.py" --url http://hy3-head.local:8004/v1/chat/completions --concurrency 1 --runs 3 --output-tokens 128 --out "$P/concurrency/c1" || fail c1
curl -fsS http://hy3-head.local:8004/metrics > "$M/mtp_end.prom"
python3 "$C/mtp_acceptance_delta.py" --start "$M/mtp_start.prom" --end "$M/mtp_end.prom" --out "$P/acceptance.json" --require-positive || fail acceptance_final
owner_alive || fail unhealthy_before_llama_benchy
ssh hy3-head.local "/opt/hy3/venvs/llama-benchy/bin/llama-benchy --base-url http://127.0.0.1:8004/v1 --model hy3-w4a4-v3 --served-model-name hy3-w4a4-v3 --tokenizer /opt/hy3/models/Hy3-NVFP4-w4a4-v3 --pp 256 512 --tg 128 512 --exact-tg --depth 0 512 1024 --runs 3 --no-cache --latency-mode generation --concurrency 1 --save-result /tmp/hy3-mtp-opt-r1-llama-benchy.json --format json --save-total-throughput-timeseries --exit-on-first-fail" 2>&1 | tee "$P/llama-benchy.log" || fail llama_benchy
scp -q hy3-head.local:/tmp/hy3-mtp-opt-r1-llama-benchy.json "$P/llama-benchy.json" || fail llama_benchy_copy
[[ -s "$P/llama-benchy.json" ]] || fail llama_benchy_empty
touch "$P/STOP"
for _ in $(seq 1 90); do [[ -e "$P/OWNER_COMPLETE" ]] && break; sleep 2; done
[[ -e "$P/OWNER_COMPLETE" ]] || fail owner_stop_timeout
trap - EXIT INT TERM
touch "$RUN/MTP_FUNCTIONAL_COMPLETE"
printf '%s MTP_FUNCTIONAL_COMPLETE\n' "$(date -u +%FT%TZ)"
