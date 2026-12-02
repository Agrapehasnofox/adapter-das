"""Focused checks for daily discovery and result comparison."""

import ast
import csv
import importlib.util
import json
from pathlib import Path


module_path = Path(__file__).with_name("sglang_hcu_daily_verify.py")
if not module_path.is_file():
    module_path = Path(__file__).resolve().parents[2] / "tools/sglang_hcu_daily_verify.py"
spec = importlib.util.spec_from_file_location("sglang_hcu_daily_verify", module_path)
daily = importlib.util.module_from_spec(spec)
spec.loader.exec_module(daily)


def test_scan_resolves_alias_and_preserves_branch_condition():
    tree = ast.parse(
        "from sgl_kernel import top_k_renorm_prob as renorm\n"
        "if is_cuda():\n"
        "    renorm(probs, k)\n"
    )
    scanner = daily.Scanner("model.py")
    scanner.visit(tree)
    calls = [row for row in scanner.references if row["kind"] == "call"]
    assert len(calls) == 1
    assert calls[0]["symbol"] == "sgl_kernel.top_k_renorm_prob"
    assert calls[0]["conditions"] == ["is_cuda()"]


def test_diff_reports_added_removed_and_changed(tmp_path):
    previous, current, output = [tmp_path / name for name in ("before.csv", "after.csv", "diff.json")]
    for path, rows in (
        (previous, [("removed", "待确认"), ("changed", "待确认")]),
        (current, [("added", "待确认"), ("changed", "不适配")]),
    ):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("symbol", "adaptation_status"))
            writer.writerows(rows)
    args = type("Args", (), {"previous": previous, "current": current, "out": output})
    assert daily.diff(args) == 0
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["added"] == ["added"]
    assert result["removed"] == ["removed"]
    assert result["changed"][0]["fields"]["adaptation_status"] == {
        "previous": "待确认", "current": "不适配"
    }
