"""Render an auditable daily SGLang operator discovery report.

Static discovery never counts as an HCU execution or compatibility pass.
"""

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def location(row):
    sites = row['call_sites']
    calls = [site for site in sites if site['kind'] in {'call', 'torch-ops', 'getattr-literal', 'kernel-attr'}]
    site = (calls or sites)[0] if sites else None
    return f"{site['file']}:{site['line']}" if site else 'unknown'


def digest(row):
    return sorted((site['file'], site['line'], site['kind'], tuple(site['conditions'])) for site in row['call_sites'])


parser = argparse.ArgumentParser()
parser.add_argument('--discovery', type=Path, required=True)
parser.add_argument('--amd-tests', type=Path, required=True)
parser.add_argument('--previous', type=Path)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
current = json.loads(args.discovery.read_text(encoding='utf-8'))
tests = json.loads(args.amd_tests.read_text(encoding='utf-8'))
prior = json.loads(args.previous.read_text(encoding='utf-8')) if args.previous and args.previous.exists() else None
rows = {row['symbol']: row for row in current['rows']}
old_rows = {row['symbol']: row for row in prior['rows']} if prior else {}
added = sorted(rows.keys() - old_rows.keys()) if prior else []
removed = sorted(old_rows.keys() - rows.keys()) if prior else []
changed = sorted(name for name in rows.keys() & old_rows.keys() if digest(rows[name]) != digest(old_rows[name])) if prior else []
providers = Counter(row['provider'] for row in rows.values())
lines = [
    '# SGLang HCU adapter 每日算子发现报告',
    '',
    f"- 生成时间 UTC：{datetime.now(timezone.utc).isoformat()}",
    f"- SGLang commit：`{current['sglang_commit']}`",
    f"- adapter commit：`{current['adapter_commit']}`",
    f"- 静态候选表达式：{len(rows)}；直接调用等：{current['summary']['direct_call_symbols']}；仅导入等：{current['summary']['import_only_symbols']}",
    f"- AMD 注册测试文件：{tests['file_count']}；测试函数：{tests['test_functions']}",
    f"- 动态属性位置：{current['summary']['dynamic_sites']}；源码解析错误：{current['summary']['parse_errors']}",
    '',
    '**结论：本报告只证明源码发现与变化检测，不读取同一次 CI 的 wheel 探测和 HCU 执行结果；全部候选在本表均为“待设备验证”。请另查 compatibility-matrix.csv 和 amd-suite-report.md。候选数不是 HCU 必需算子数。**',
    '',
    '## Provider 分布',
    '',
    '| Provider | 候选数 |',
    '|---|---:|',
]
lines.extend(f'| `{name}` | {count} |' for name, count in sorted(providers.items()))
lines.extend(['', '## 与前次成功运行比较', ''])
if prior:
    lines.extend([f"前次 SGLang commit：`{prior['sglang_commit']}`；adapter commit：`{prior['adapter_commit']}`。",
                  f'新增 {len(added)}，删除 {len(removed)}，调用位置或条件变化 {len(changed)}。', ''])
    for title, names in [('新增', added), ('删除', removed), ('调用变化', changed)]:
        lines.append(f'### {title}（{len(names)}）')
        lines.append('')
        lines.extend(f'- `{name}`' for name in names)
        lines.append('')
else:
    lines.extend(['无可用的前次成功运行 discovery.json；本次建立基线，未臆造新增/回归。', ''])
lines.extend(['## 全部静态候选（逐项待 HCU 验证）', '',
              '| 接口候选 | Provider | 上游首个使用位置 | adapter 静态导出 | adapter 位置 |',
              '|---|---|---|---|---|'])
for name, row in sorted(rows.items()):
    lines.append(f"| `{name}` | `{row['provider']}` | `{location(row)}` | {row['source_export_status']} | `{row['adapter_source_location']}` |")
lines.extend(['', '## AMD 注册测试文件', '',
              'AMD 注册只用于发现候选测试；是否在当前 HCU/GPU 架构可执行仍需逐项核对。', ''])
lines.extend(f"- `{item['file']}`（{item['test_function_count']} 个测试函数）" for item in tests['files'])
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(json.dumps({'candidates': len(rows), 'added': len(added), 'removed': len(removed), 'changed': len(changed), 'report': str(args.out)}))
