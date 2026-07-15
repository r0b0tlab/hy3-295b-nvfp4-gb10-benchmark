#!/usr/bin/env python3
"""Time-boxed near-window retrieval gate for the Hy3 base-AR profile."""
import argparse
import json
from pathlib import Path
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('--base-url', required=True)
ap.add_argument('--window', type=int, required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
base = a.base_url.rstrip('/')
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
MODEL = 'hy3-w4a4-v3'
FILLER = 'Reliable distributed inference requires explicit evidence, bounded resources, and deterministic validation. '
TARGET = a.window - 256
MAX_OUT = 128


def post(path, payload, timeout=1800):
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.status, json.load(response), time.perf_counter() - t0


def count(text):
    _, body, _ = post('/tokenize', {'model': MODEL, 'messages': [{'role': 'user', 'content': text}]}, 120)
    if isinstance(body.get('count'), int):
        return body['count']
    tokens = body.get('tokens') or body.get('token_ids')
    if isinstance(tokens, list):
        return len(tokens)
    raise RuntimeError(f'unsupported tokenize response: {body}')


def build(code, position):
    question = '\nReturn only the exact verification code from this document.'
    low, high = 0, max(1, TARGET // 2)
    def make(n):
        if position == 'begin': left = 0
        elif position == 'middle': left = n // 2
        else: left = n
        return FILLER * left + f' The verification code is {code}. ' + FILLER * (n-left) + question
    while count(make(high)) < TARGET:
        low, high = high, high * 2
    best, best_n, best_count = '', 0, 0
    while low <= high:
        mid = (low + high) // 2
        text = make(mid)
        n = count(text)
        if n <= TARGET:
            best, best_n, best_count = text, mid, n
            low = mid + 1
        else:
            high = mid - 1
    if best_count < int(TARGET * 0.99):
        raise RuntimeError(f'could not fill window: target={TARGET} count={best_count} repeats={best_n}')
    return best, best_count

rows = []
for position in ('begin','middle','end'):
    code = f'HY3-AR-{position.upper()}-{a.window}'
    prompt, tokenized = build(code, position)
    status, body, elapsed = post('/v1/chat/completions', {
        'model': MODEL,
        'messages': [{'role': 'user', 'content': prompt}],
        'temperature': 0,
        'max_tokens': MAX_OUT,
    })
    choice = (body.get('choices') or [{}])[0]
    content = ((choice.get('message') or {}).get('content') or '').strip()
    usage = body.get('usage') or {}
    row = {
        'position': position,
        'code': code,
        'tokenized_prompt_tokens': tokenized,
        'reported_prompt_tokens': usage.get('prompt_tokens'),
        'completion_tokens': usage.get('completion_tokens'),
        'elapsed_s': elapsed,
        'finish_reason': choice.get('finish_reason'),
        'content': content,
        'passed': status == 200 and code in content,
    }
    rows.append(row)
    print(json.dumps({k: row[k] for k in ('position','tokenized_prompt_tokens','reported_prompt_tokens','elapsed_s','passed')}), flush=True)
    if not row['passed']:
        break
result = {
    'profile': 'base_ar_o0_eager_sync',
    'configured_window': a.window,
    'target_prompt_tokens': TARGET,
    'max_output_tokens': MAX_OUT,
    'rows': rows,
    'passed': len(rows) == 3 and all(r['passed'] for r in rows),
}
tmp = out.with_suffix(out.suffix + '.tmp')
tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
tmp.replace(out)
raise SystemExit(0 if result['passed'] else 2)
