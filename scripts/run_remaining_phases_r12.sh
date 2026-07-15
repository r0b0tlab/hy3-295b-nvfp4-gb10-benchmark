#!/usr/bin/env bash
# Durable ordered r12 continuation after canonical quality + HumanEval.
set -euo pipefail
ROOT=/opt/hy3/projects/hy3-balanced-chat8; RUN=$ROOT/runs/20260711T223000Z-v025-r7-resume; C=$ROOT/campaign; LOG=$RUN/logs/remaining-phases.log
mkdir -p "$RUN/performance" "$RUN/metrics"; exec >>"$LOG" 2>&1
fail(){ printf '%s FAILED %s\n' "$(date -u +%FT%TZ)" "$*"; touch "$RUN/REMAINING_PHASES_FAILED"; exit 1; }
trap 'rc=$?; ((rc==0)) || touch "$RUN/REMAINING_PHASES_FAILED"' EXIT
printf '%s DRIVER_STARTED\n' "$(date -u +%FT%TZ)"
while [[ ! -e "$RUN/HUMANEVAL_COMPLETE" ]]; do [[ ! -e "$RUN/POSTQUALITY_FAILED" ]] || fail postquality_failed; sleep 60; done
python3 -c 'import json,pathlib; r=pathlib.Path("/opt/hy3/projects/hy3-balanced-chat8/runs/20260711T223000Z-v025-r7-resume"); s=json.load(open(r/"quality/humaneval/summary-full.json")); assert s["n"]==164 and s["sandbox_infrastructure_ok"]; assert (r/"quality_final_summary.json").exists()'
printf '%s HUMAN_EVAL_VALIDATED\n' "$(date -u +%FT%TZ)"
start_owner(){ prof=$1; id=$2; util=$3; sess="hy3-${id}-local-owner"; tmux new-session -d -s "$sess" "exec '$C/profile_owner_r12.sh' '$prof' '$id' '$util' '$RUN'"; p="$RUN/performance/$prof"; for x in $(seq 1 360); do [[ -e "$p/OWNER_FAILED" ]] && fail ${prof}_owner_failed; [[ -e "$p/READY" ]] && return 0; sleep 5; done; fail ${prof}_owner_ready_timeout; }
owner_alive(){ prof=$1; [[ -e "$RUN/performance/$prof/READY" && ! -e "$RUN/performance/$prof/OWNER_FAILED" ]] && curl -fsS --max-time 5 http://hy3-head.local:8004/v1/models >/dev/null; }
stop_owner(){ prof=$1; touch "$RUN/performance/$prof/STOP"; for x in $(seq 1 60); do [[ -e "$RUN/performance/$prof/OWNER_COMPLETE" ]] && return 0; sleep 2; done; fail ${prof}_owner_stop_timeout; }
# Base O0/eager, explicit FP8 KV, no MTP. Utilization is not raised for concurrency.
start_owner base r9-base-perf 0.720
curl -fsS http://hy3-head.local:8004/metrics > "$RUN/metrics/base_start.prom"
highest=0
for c in 1 2 4 8 16 32; do
 owner_alive base || fail base_unhealthy_before_c$c
 if (( c > 1 )); then
   if ! python3 - "$RUN/performance/base/concurrency/c1/run-1.json" "$RUN/performance/base/capacity.json" "$c" "$RUN/performance/base/concurrency_ceiling.json" <<'PY'
import json,sys
rows=json.load(open(sys.argv[1])); cap=json.load(open(sys.argv[2]))['measured_kv_token_capacity']; c=int(sys.argv[3]); per=max(x['usage']['prompt_tokens']+128 for x in rows); active=per*c
out={'attempted_concurrency':c,'measured_kv_token_capacity':cap,'measured_tokens_per_request_contract':per,'requested_active_token_contract':active,'safe_to_advance':active<=cap}
if active>cap: open(sys.argv[4],'w').write(json.dumps(out,indent=2)+'\n')
raise SystemExit(0 if active<=cap else 3)
PY
   then printf '%s CONCURRENCY_CAPACITY_STOP c=%s\n' "$(date -u +%FT%TZ)" "$c"; break; fi
 fi
 python3 "$C/http_concurrency_gate.py" --url http://hy3-head.local:8004/v1/chat/completions --concurrency "$c" --runs 3 --output-tokens 128 --out "$RUN/performance/base/concurrency/c$c" || fail concurrency_c${c}
 curl -fsS http://hy3-head.local:8004/metrics > "$RUN/metrics/base_c${c}_end.prom"
 owner_alive base || fail base_unhealthy_after_c$c
 highest=$c
 printf '%s CONCURRENCY_PASS c=%s\n' "$(date -u +%FT%TZ)" "$c"
done
printf '{"highest_safe_passing_concurrency":%s,"profile":"base_o0_eager_non_mtp"}\n' "$highest" > "$RUN/performance/base/highest_safe_concurrency.json"
touch "$RUN/BASE_PERFORMANCE_COMPLETE"; stop_owner base
# Separate MTP-1 profile at the lowest authorized viable utilization.
start_owner mtp r10-mtp1-u0735 0.735
curl -fsS http://hy3-head.local:8004/metrics > "$RUN/metrics/mtp_start.prom"
for n in 128 512 1024; do
 owner_alive mtp || fail mtp_unhealthy_before_$n
 python3 "$C/forced_decode_gate.py" --url http://hy3-head.local:8004/v1/chat/completions --length "$n" --repeats 2 --out "$RUN/performance/mtp/forced-$n" || fail forced_decode_$n
 curl -fsS http://hy3-head.local:8004/metrics > "$RUN/metrics/mtp_forced_${n}_end.prom"
 owner_alive mtp || fail mtp_unhealthy_after_$n
done
python3 - "$RUN/metrics/mtp_start.prom" "$RUN/metrics/mtp_forced_1024_end.prom" "$RUN/performance/mtp/acceptance.json" <<'PY'
import json,re,sys

def vals(p):
 d={}
 for line in open(p):
  if line.startswith('#'): continue
  m=re.match(r'([^ {]+)(?:\{[^}]*\})?\s+([0-9.eE+-]+)$',line.strip())
  if m and 'spec_decode' in m.group(1): d[m.group(1)]=d.get(m.group(1),0)+float(m.group(2))
 return d
a,b=vals(sys.argv[1]),vals(sys.argv[2]); keys=set(a)|set(b); delta={k:b.get(k,0)-a.get(k,0) for k in keys}; accepted=sum(v for k,v in delta.items() if 'accepted_tokens' in k); drafted=sum(v for k,v in delta.items() if 'draft' in k and 'accepted' not in k); out={'delta':delta,'accepted_tokens':accepted,'draft_tokens':drafted,'acceptance_rate':accepted/drafted if drafted else None}; open(sys.argv[3],'w').write(json.dumps(out,indent=2,sort_keys=True)+'\n'); assert accepted>0 and drafted>0,out
PY
owner_alive mtp || fail mtp_unhealthy_before_llama_benchy
ssh hy3-head.local "/opt/hy3/venvs/llama-benchy/bin/llama-benchy --base-url http://127.0.0.1:8004/v1 --model hy3-w4a4-v3 --served-model-name hy3-w4a4-v3 --tokenizer /opt/hy3/models/Hy3-NVFP4-w4a4-v3 --pp 256 512 --tg 128 512 --exact-tg --depth 0 512 1024 --runs 3 --no-cache --latency-mode generation --concurrency 1 --save-result /tmp/hy3-r12-llama-benchy.json --format json --save-total-throughput-timeseries --exit-on-first-fail" 2>&1 | tee "$RUN/performance/mtp/llama-benchy.log" || fail llama_benchy
scp -q hy3-head.local:/tmp/hy3-r12-llama-benchy.json "$RUN/performance/mtp/llama-benchy.json" || fail llama_benchy_copy
[[ -s "$RUN/performance/mtp/llama-benchy.json" ]] || fail llama_benchy_empty
curl -fsS http://hy3-head.local:8004/metrics > "$RUN/metrics/mtp_end.prom"
owner_alive mtp || fail mtp_unhealthy_after_llama_benchy
touch "$RUN/MTP_PERFORMANCE_COMPLETE"; stop_owner mtp
touch "$RUN/EVIDENCE_COMPLETE"; printf '%s EVIDENCE_COMPLETE\n' "$(date -u +%FT%TZ)"
