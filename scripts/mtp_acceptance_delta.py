#!/usr/bin/env python3
"""Calculate MTP speculative acceptance deltas from two Prometheus snapshots."""
import argparse
import json
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--start', required=True)
ap.add_argument('--end', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--require-positive', action='store_true')
a = ap.parse_args()


def values(path: str) -> dict[str, float]:
    result: dict[str, float] = {}
    for line in Path(path).read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        m = re.match(r'([^ {]+)(?:\{[^}]*\})?\s+([0-9.eE+-]+)$', line.strip())
        if m and 'spec_decode' in m.group(1):
            result[m.group(1)] = result.get(m.group(1), 0.0) + float(m.group(2))
    return result

start = values(a.start)
end = values(a.end)
keys = set(start) | set(end)
delta = {k: end.get(k, 0.0) - start.get(k, 0.0) for k in sorted(keys)}
# Use the canonical cumulative token counters exactly once.  Summing substring
# matches double-counts accepted tokens via the per-position counter and, for
# K=1, double-counts drafts via the draft-count counter.
accepted_key = 'vllm:spec_decode_num_accepted_tokens_total'
drafted_key = 'vllm:spec_decode_num_draft_tokens_total'
accepted = delta.get(accepted_key, 0.0)
drafted = delta.get(drafted_key, 0.0)
result = {
    'delta': delta,
    'accepted_tokens': accepted,
    'draft_tokens': drafted,
    'acceptance_rate': accepted / drafted if drafted else None,
}
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
tmp = out.with_suffix(out.suffix + '.tmp')
tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
tmp.replace(out)
if a.require_positive and not (accepted > 0 and drafted > 0):
    raise SystemExit(f'non-positive MTP counters: {result}')
