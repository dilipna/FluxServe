"""Generate or check the public chart data from the release traces."""
import json
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from verify_schedule import validate, measure, MODES

DATA = ROOT / "results/ac"


def charts():
    runs = json.loads((DATA / 'e2e_speed.json').read_text())['runs']
    batches, arrivals = {}, {}
    for name in ('4xshort', '4x2000', '1x2000'):
        batch = batches[name] = {}
        for backend in ('torch', 'cuda'):
            trials = [r['workloads'][name] for r in runs if r['attention'] == backend]
            low, mid, high = sorted(t['wall_s'] for t in trials)
            tokens, = {t['total_tokens'] for t in trials}
            batch[backend] = dict(low=low, mid=mid, high=high, tokens=tokens)
    for name in ('arrival', 'arrival_logs'):
        meta, *rows = map(json.loads, (DATA / (name+'.jsonl')).read_text().splitlines())
        validate(meta, rows, True)
        for length in sorted({r['length'] for r in rows}):
            group = [r for r in rows if r['length'] == length]
            entry = arrivals[length] = dict(streams=group[0]['streams'], policies={})
            for mode in MODES:
                trials = [measure(r) for r in group if r['mode'] == mode]
                if len(trials) != 5:
                    raise ValueError('expected five trials')
                entry['policies'][mode] = [round(median(col), 1) for col in list(zip(*trials))[:2]]
    return 'export default ' + json.dumps(dict(batches=batches, arrivals=arrivals), indent=2) + ';\n'


if __name__ == '__main__':
    path = HERE / 'site/evidence.mjs'
    if sys.argv[1:] == ['--write']:
        path.parent.mkdir(exist_ok=True)
        path.write_text(charts(), encoding='utf8')
    elif path.read_text(encoding='utf8') != charts():
        sys.exit('Run python planner/evidence.py --write to refresh charts.')
    print('Verified planner chart data.')
