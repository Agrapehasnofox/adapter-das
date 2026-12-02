"""Inventory SGLang operator tests registered for AMD CI, without running them."""

import argparse
import ast
import json
from pathlib import Path


def call_name(node):
    return node.func.id if isinstance(node.func, ast.Name) else ""


parser = argparse.ArgumentParser()
parser.add_argument("--sglang", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
root = args.sglang.resolve()
files = []
for path in sorted((root / "test/registered/kernels/ops").rglob("test_*.py")):
    rel = path.relative_to(root).as_posix()
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
    amd = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and call_name(node) == "register_amd_ci":
            amd.append({key.arg: ast.unparse(key.value) for key in node.keywords if key.arg})
    if not amd:
        continue
    tests = [node.name for node in ast.walk(tree)
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")]
    files.append({"file": rel, "amd_registration": amd, "test_functions": sorted(set(tests)),
                  "test_function_count": len(set(tests))})
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps({"files": files, "file_count": len(files),
                                "test_functions": sum(row["test_function_count"] for row in files)},
                               ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"files": len(files), "test_functions": sum(row["test_function_count"] for row in files)}, ensure_ascii=False))
