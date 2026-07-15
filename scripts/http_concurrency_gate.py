#!/usr/bin/env python3
"""Atomic exact-output HTTP concurrency stage for Hy3 W4A4 v3.
Static provenance: r0b0tlab.hy3.w4a4.v3.concurrent.v1
"""
import argparse, concurrent.futures, json, pathlib, statistics, time, urllib.request

def one(url, model, prompt, output_tokens, ident):
    body={"model":model,"messages":[{"role":"user","content":prompt+f"\nRequest nonce {ident}. Continue with factual prose."}],"temperature":0,"max_tokens":output_tokens,"min_tokens":output_tokens,"ignore_eos":True}
    req=urllib.request.Request(url,data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    t=time.perf_counter()
    with urllib.request.urlopen(req,timeout=1800) as r: raw=json.load(r)
    elapsed=time.perf_counter()-t
    msg=raw["choices"][0]["message"]
    text=(msg.get("content") or msg.get("reasoning") or "").strip()
    usage=raw.get("usage",{})
    return {"id":ident,"ok":bool(text) and usage.get("completion_tokens",0)>=output_tokens,"elapsed_s":elapsed,"usage":usage,"finish_reason":raw["choices"][0].get("finish_reason"),"response":raw}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--url",required=True); ap.add_argument("--model",default="hy3-w4a4-v3"); ap.add_argument("--concurrency",type=int,required=True); ap.add_argument("--runs",type=int,default=3); ap.add_argument("--output-tokens",type=int,default=128); ap.add_argument("--out",required=True); a=ap.parse_args()
    out=pathlib.Path(a.out); out.mkdir(parents=True,exist_ok=True)
    prompt=("Explain one practical property of deterministic distributed inference in clear technical language. "*60).strip()
    stages=[]
    for run in range(a.runs):
        t=time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
            rows=list(ex.map(lambda i:one(a.url,a.model,prompt,a.output_tokens,f"c{a.concurrency}-r{run}-q{i}"),range(a.concurrency)))
        wall=time.perf_counter()-t
        rawp=out/f"run-{run}.json"; tmp=rawp.with_suffix(".json.tmp"); tmp.write_text(json.dumps(rows,indent=2)+"\n"); tmp.replace(rawp)
        completion=sum(x["usage"].get("completion_tokens",0) for x in rows); ok=sum(x["ok"] for x in rows)
        stages.append({"run":run,"ok":ok,"total":len(rows),"wall_s":wall,"completion_tokens":completion,"aggregate_output_tok_s":completion/wall,"mean_request_tok_s":statistics.mean(x["usage"].get("completion_tokens",0)/x["elapsed_s"] for x in rows),"mean_request_wall_s":statistics.mean(x["elapsed_s"] for x in rows)})
        print(json.dumps(stages[-1]),flush=True)
        if ok != len(rows): raise SystemExit(2)
    stable=stages[1:] if len(stages)>1 else stages
    summary={"profile":"base_o0_eager_non_mtp","concurrency":a.concurrency,"runs":stages,"stable_runs":len(stable),"aggregate_output_tok_s_mean":statistics.mean(x["aggregate_output_tok_s"] for x in stable),"per_request_tok_s_mean":statistics.mean(x["mean_request_tok_s"] for x in stable),"wall_s_mean":statistics.mean(x["wall_s"] for x in stable),"output_tokens_mean":statistics.mean(x["completion_tokens"] for x in stable),"success":all(x["ok"]==x["total"] for x in stages)}
    p=out/"summary.json"; tmp=p.with_suffix(".json.tmp"); tmp.write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n"); tmp.replace(p)
if __name__=="__main__": main()
