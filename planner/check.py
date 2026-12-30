"""Compare browser reservations to the worker ledger using a fixed seed."""
import json
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pages import PageTable

rng = random.Random(431)
cases = [
    dict(cache=rng.randint(30, 480), slots=rng.randint(1, 16),
         rows=[[rng.randint(1, 2048), rng.randint(1, 512)]
               for _ in range(rng.randint(1, 16))])
    for _ in range(2000)
]
for size in (1, 15, 16, 17, 2048):
    for output in (1, 2, 512):
        for cache in (30, 31, 480):
            cases.append(dict(cache=cache, slots=16, rows=[[size, output]] * 16))

script = """
import {plan, encode, decode} from './site/capacity.mjs';
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
const results = JSON.parse(readFileSync(0,'utf8')).map(s=>{
  const p = plan(s);
  assert.deepEqual(plan(decode(encode(s))), p);
  const target = plan({...s, cache:p.minCache, slots:p.targetSlots});
  assert.equal(target.waiting,0);
  if (p.minCache>30) assert(plan({...s, cache:p.minCache-1, slots:16}).waiting>0);
  return [p.fit,p.used,p.pages];
});
console.log(JSON.stringify(results));
"""
results = json.loads(subprocess.check_output(
    ['node', '--input-type=module', '-e', script], cwd=HERE,
    input=json.dumps(cases), text=True))
for case, result in zip(cases, results, strict=True):
    table = PageTable(case['cache'] * 1024 // 192)
    for length, output in case['rows'][:case['slots']]:
        limit = length + output - 1
        if not table.fits(limit):
            break
        table.admit(length, limit)
    expected = [len(table.rows), table.reserved, table.count]
    if expected != result:
        raise AssertionError((case, expected, result))
print(f'All {len(cases)} cases match PageTable.')
