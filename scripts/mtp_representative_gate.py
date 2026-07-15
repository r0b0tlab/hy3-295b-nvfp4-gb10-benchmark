#!/usr/bin/env python3
"""Representative mixed-length stability gate for Hy3 MTP qualification."""
import argparse
import json
from pathlib import Path
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('--url', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
lengths = [64] * 40 + [256] * 30 + [512] * 20 + [1024] * 10
started = time.time()
completed = 0
completion_tokens = 0
for i, length in enumerate(lengths):
    path = out / f'{i:03d}.json'
    if path.exists():
        row = json.loads(path.read_text())
        if row.get('index') == i and row.get('length') == length and row.get('ok'):
            completed += 1
            completion_tokens += int(row.get('usage', {}).get('completion_tokens', 0))
            continue
        raise SystemExit(f'invalid preserved row: {path}')
    prompt = (
        f'Reliability qualification case {i}. Write a coherent technical discussion of '
        'distributed inference reliability, monitoring, and fault isolation. Continue until '
        'the requested token budget is exhausted.'
    )
    body = {
        'model': 'hy3-w4a4-v3',
        'messages': [{'role': 'user', 'content': prompt}],
        'temperature': 0,
        'max_tokens': length,
        'min_tokens': length,
        'ignore_eos': True,
    }
    req = urllib.request.Request(
        a.url,
        data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json'},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3600) as response:
        raw = json.load(response)
    elapsed = time.perf_counter() - t0
    usage = raw.get('usage', {})
    n = int(usage.get('completion_tokens', 0))
    text = (raw['choices'][0]['message'].get('content') or raw['choices'][0]['message'].get('reasoning') or '').strip()
    row = {
        'index': i,
        'length': length,
        'ok': bool(text) and n >= length,
        'elapsed_s': elapsed,
        'usage': usage,
        'response': raw,
    }
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(row, indent=2) + '\n')
    tmp.replace(path)
    if not row['ok']:
        raise SystemExit(f'failed row {i}: completion_tokens={n}')
    completed += 1
    completion_tokens += n
    print(f'{completed}/100 length={length} completion_tokens={n} elapsed_s={elapsed:.3f}', flush=True)
summary = {
    'n': len(lengths),
    'completed': completed,
    'completion_tokens': completion_tokens,
    'elapsed_s': time.time() - started,
    'length_distribution': {'64': 40, '256': 30, '512': 20, '1024': 10},
    'passed': completed == len(lengths),
}
tmp = out / 'summary.json.tmp'
tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
tmp.replace(out / 'summary.json')
