"""Summarize per-file AMD-registered HCU test results without promoting skips to passes."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument('--results', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
data = json.loads(args.results.read_text(encoding='utf-8'))
counts = Counter()
for item in data['files']:
    for token in item['pytest_summary_tokens']:
        match = re.match(r'(\d+) (passed|failed|skipped|xfailed|xpassed|errors?)', token)
        if match:
            counts[match.group(2)] += int(match.group(1))
lines = [
    '# SGLang AMD 注册算子测试运行记录', '',
    f"- SGLang 源码：`{data['sglang_source']}`；commit：`{data.get('sglang_commit', '未记录，见 discovery.json')}`",
    f"- adapter commit：`{data.get('adapter_commit', '未记录，见 discovery.json')}`",
    f"- sgl-kernel wheel：`{data['sgl_kernel_wheel']}`",
    f"- hcu-adapter wheel：`{data['hcu_adapter_wheel']}`",
    f"- 平台语义：`{data.get('platform_semantics', 'cuda')}`；GPU：`{data['gpu']}`",
    f"- 已运行文件：{len(data['files'])}；pytest 汇总 token：{dict(counts)}", '',
    '**计数是参数化用例数，并非独立算子数。跳过、未收集、超时和失败均不是通过；本报告不自动归咎于 adapter。**', '',
    '| 上游测试文件 | 退出码 | 状态 | pytest 摘要 | 日志 | trace |',
    '|---|---:|---|---|---|---|',
]
for item in data['files']:
    lines.append(f"| `{item['file']}` | {item['exit_code']} | {item['status']} | {' '.join(item['pytest_summary_tokens']) or '无摘要'} | `{item['log']}` | `{item['trace']}` |")
lines.extend(['', '逐接口适配结论须结合源码可达性、合法 dtype/size、参考行为及调用路由人工确认；本表只提供逐文件原始证据索引。', ''])
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text('\n'.join(lines), encoding='utf-8')
print(json.dumps({'files': len(data['files']), 'pytest_counts': dict(counts), 'report': str(args.out)}))
