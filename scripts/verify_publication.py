#!/usr/bin/env python3
"""Fail-closed source consistency and publication hygiene verifier."""
import hashlib, json, re, subprocess, sys
from pathlib import Path
P=Path(sys.argv[1]).resolve(); a=json.loads((P/'benchmarks/aggregate.json').read_text()); h=(P/'docs/index.html').read_text(); r=(P/'README.md').read_text(); ag=(P/'AGENTS.md').read_text(); hf=(P/'HF_README.md').read_text()
expected={'gsm8k','arc_challenge','piqa','winogrande','truthfulqa_mc1','mmlu_abstract_algebra','mmlu_business_ethics','mmlu_clinical_knowledge','mmlu_college_biology','mmlu_computer_security','mmlu_conceptual_physics','mmlu_high_school_world_history','mmlu_international_law','ifeval','humaneval'}
assert set(a['quality'])==expected,(set(a['quality'])^expected)
assert all((P/x).is_file() for x in ('README.md','AGENTS.md','HF_README.md','LICENSE','runtime/runtime.json'))
assert 'Machine-readable files under `benchmarks/` and `runtime/` are authoritative.' in ag
headings=[line for line in hf.splitlines() if re.match(r'^#{1,2} ',line)]
assert headings[:2]==['# Hy3-295B-NVFP4','## Credits and Attribution'],headings[:3]
for x in ('base_model: tencent/Hy3','base_model:quantized:tencent/Hy3','## Artifact identity and quantization','## Quality — base O0/eager, non-MTP','## Performance profiles','## Reproduction and verification','## Notes and limitations','## License','## Citation','@software{vllm','@software{flashinfer'):
    assert x in hf,x
assert a['base_performance']['concurrency'], 'empty concurrency evidence'
assert a['profiles']=={'quality':'base_o0_eager_non_mtp','performance_base':'base_o0_eager_non_mtp','mtp':'mtp1_o0_eager_sync','context':'base_ar_o0_eager_sync'},a['profiles']
mtp=a['mtp_performance']; ctx=a['base_ar_context']
assert mtp['status']=='passed' and mtp['c1']['profile']=='mtp1_o0_eager_sync' and mtp['c1']['success']
assert abs(mtp['c1']['aggregate_output_tok_s_mean']-11.036312107592718)<1e-12
assert abs(mtp['acceptance']['acceptance_rate']-0.529690808979246)<1e-15
assert set(mtp['forced_decode'])=={'128','512','1024'} and all(x['passed'] and x['repeats']==3 for x in mtp['forced_decode'].values())
assert mtp['representative_stability']['passed'] and mtp['representative_stability']['completed']==100
assert mtp['llama_benchy']['completed'] and mtp['llama_benchy']['version']=='0.4.0'
assert ctx['status']=='pass' and ctx['profile']=='base_ar_o0_eager_sync'
assert ctx['configured_window']==49152 and ctx['measured_kv_token_capacity']==49968 and ctx['kv_cache']=='3904M'
assert {x['position'] for x in ctx['retrieval']}=={'begin','middle','end'} and all(x['passed'] for x in ctx['retrieval'])
assert all('runs' not in row for row in a['base_performance']['concurrency']) and 'runs' not in mtp['c1'] and 'runs' not in ctx['c1_decode_canary']
assert not (P/'benchmarks/telemetry').exists() and not (P/'benchmarks/prometheus').exists()
assert '<tbody></tbody>' not in h.replace(' ',''), 'empty table'
assert h.count('<div')==h.count('</div>') and h.count('<article')==h.count('</article>')
assert '@media(min-width:760px)' in h and 'grid-template-columns:1fr' in h
assert 'http://' not in h and 'https://' not in h, 'report must be self-contained'
for x in ('HYV3ForCausalLM','modelopt_mixed','FLASHINFER_CUTLASS','FP8'):
    assert x in h and x in r, x
for x in ('52.97%','11.04','49,152','49,968','3,904','beginning, middle, and end'):
    assert x in r and x in hf,x
for x in ('corrected MTP-1','Practical base-AR context','mtp1_o0_eager_sync'):
    assert x in h,x
match=re.search(r'const DATA=(\{.*\});const q=',h,re.S); assert match
embedded=json.loads(match.group(1)); assert embedded==a
for f in P.rglob('*'):
    if not f.is_file() or '.git' in f.parts or f.name=='verify_publication.py': continue
    s=f.read_text(errors='ignore')
    forbidden=[r'192\.168\.',r'/home/',r'r0b0tdgx',r'gn100',r'Qwen',r'Laguna',r'DeepSeek',r'DSpark',r'hf_[A-Za-z0-9]{20,}',r'github_pat_',r'ghp_[A-Za-z0-9]']
    bad=[x for x in forbidden if re.search(x,s,re.I)]
    assert not bad, f'{f}: forbidden {bad}'
manifest={parts[1]:parts[0] for line in (P/'MANIFEST.sha256').read_text().splitlines() if (parts:=line.split('  ',1))}
for rel,want in manifest.items(): assert hashlib.sha256((P/rel).read_bytes()).hexdigest()==want, rel
actual={str(f.relative_to(P)) for f in P.rglob('*') if f.is_file() and '.git' not in f.parts and f.name!='MANIFEST.sha256'}
assert actual==set(manifest), (sorted(actual-set(manifest)),sorted(set(manifest)-actual))
print(json.dumps({'verified':True,'files':len(manifest),'quality_tasks':len(a['quality']),'concurrency_rows':len(a['base_performance']['concurrency']),'mtp_profile':mtp['c1']['profile'],'mtp_c1_tok_s':mtp['c1']['aggregate_output_tok_s_mean'],'mtp_acceptance':mtp['acceptance']['acceptance_rate'],'base_ar_context_window':ctx['configured_window']},indent=2))
