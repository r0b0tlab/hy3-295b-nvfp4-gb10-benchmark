#!/usr/bin/env python3
"""Forced-length decode safety gate with atomic raw responses."""
import argparse,json,pathlib,time,urllib.request
ap=argparse.ArgumentParser(); ap.add_argument('--url',required=True); ap.add_argument('--length',type=int,required=True); ap.add_argument('--repeats',type=int,default=2); ap.add_argument('--out',required=True); a=ap.parse_args()
out=pathlib.Path(a.out); out.mkdir(parents=True,exist_ok=True); rows=[]
for i in range(a.repeats):
 body={"model":"hy3-w4a4-v3","messages":[{"role":"user","content":f"Write a coherent technical discussion of reliable inference systems. Part {i}."}],"temperature":0,"max_tokens":a.length,"min_tokens":a.length,"ignore_eos":True}
 req=urllib.request.Request(a.url,data=json.dumps(body).encode(),headers={"Content-Type":"application/json"}); t=time.perf_counter()
 with urllib.request.urlopen(req,timeout=3600) as r: raw=json.load(r)
 dt=time.perf_counter()-t; text=(raw['choices'][0]['message'].get('content') or raw['choices'][0]['message'].get('reasoning') or '').strip(); n=raw.get('usage',{}).get('completion_tokens',0); row={"index":i,"length":a.length,"ok":bool(text) and n>=a.length,"elapsed_s":dt,"usage":raw.get('usage',{}),"response":raw}; p=out/f'{i:03d}.json'; tmp=p.with_suffix('.json.tmp'); tmp.write_text(json.dumps(row,indent=2)+'\n'); tmp.replace(p); rows.append(row); print(i,n,dt,flush=True)
 if not row['ok']: raise SystemExit(2)
s={"length":a.length,"repeats":a.repeats,"passed":all(x['ok'] for x in rows),"completion_tokens":sum(x['usage'].get('completion_tokens',0) for x in rows),"elapsed_s":sum(x['elapsed_s'] for x in rows)}; p=out/'summary.json'; tmp=p.with_suffix('.json.tmp'); tmp.write_text(json.dumps(s,indent=2)+'\n'); tmp.replace(p)
