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
assert '<tbody></tbody>' not in h.replace(' ',''), 'empty table'
assert h.count('<div')==h.count('</div>') and h.count('<article')==h.count('</article>')
assert '@media(min-width:760px)' in h and 'grid-template-columns:1fr' in h
assert 'http://' not in h and 'https://' not in h, 'report must be self-contained'
for x in ('HYV3ForCausalLM','modelopt_mixed','FLASHINFER_CUTLASS','FP8'):
    assert x in h and x in r, x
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
print(json.dumps({'verified':True,'files':len(manifest),'quality_tasks':len(a['quality']),'concurrency_rows':len(a['base_performance']['concurrency'])},indent=2))
