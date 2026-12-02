"""Index HCU Tensor calls observed by the pytest route trace plugin."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument('--results', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
results = json.loads(args.results.read_text(encoding='utf-8'))
symbols = defaultdict(lambda: {'calls': 0, 'files': [], 'samples': []})
missing = []
for item in results['files']:
    path = Path(item['trace'])
    if not path.is_file():
        missing.append(item['file'])
        continue
    trace = json.loads(path.read_text(encoding='utf-8'))
    for symbol, info in trace.get('calls', {}).items():
        row = symbols[symbol]
        row['calls'] += info['count']
        row['files'].append({'file': item['file'], 'exit_code': item['exit_code']})
        for sample in info.get('samples', []):
            for tensor in sample.get('tensors', []):
                signature = {key: tensor.get(key) for key in ('arg', 'shape', 'dtype', 'stride', 'device')}
                if signature not in row['samples']:
                    row['samples'].append(signature)
data = {'sglang_commit': results.get('sglang_commit'),
        'adapter_commit': results.get('adapter_commit'),
        'wheel': results['sgl_kernel_wheel'],
        'files': len(results['files']), 'traces_missing': missing,
        'observed_python_symbols': len(symbols),
        'symbols': dict(sorted(symbols.items()))}
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'observed_python_symbols': len(symbols), 'traces_missing': len(missing), 'out': str(args.out)}))
