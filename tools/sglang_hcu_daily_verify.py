"""Discover SGLang operator references and probe the selected installed wheels.

This tool deliberately does not call arbitrary operators: a Python signature cannot
determine valid tensor contents, layout, or expected numerics. Untested candidates
remain unverified in the matrix instead of being reported as passed.
"""

import argparse
import ast
import csv
import importlib
import importlib.metadata
import inspect
import json
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


# Package namespaces are scope, never a fixed operator manifest. Every symbol is
# discovered afresh from the selected SGLang tree on each invocation.
PROVIDERS = ("sgl_kernel", "aiter", "flashinfer", "flash_attn", "deep_gemm", "tilelang")


def root_of(name):
    return name.split(".", 1)[0]


def dotted(node):
    names = []
    while isinstance(node, ast.Attribute):
        names.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return ".".join([node.id, *reversed(names)])
    return None


def git_head(root):
    return subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()


class Scanner(ast.NodeVisitor):
    def __init__(self, file):
        self.file = file
        self.aliases = {}
        self.references = []
        self.dynamic = []
        self.conditions = []

    def record(self, symbol, line, kind):
        if root_of(symbol) in PROVIDERS or symbol.startswith("torch.ops.sgl_kernel."):
            self.references.append({
                "symbol": symbol, "file": self.file, "line": line,
                "kind": kind, "conditions": list(self.conditions),
            })

    def visit_If(self, node):
        condition = ast.unparse(node.test)
        self.conditions.append(condition)
        for child in node.body:
            self.visit(child)
        self.conditions.pop()
        self.conditions.append("not (" + condition + ")")
        for child in node.orelse:
            self.visit(child)
        self.conditions.pop()

    def visit_Import(self, node):
        for alias in node.names:
            if root_of(alias.name) in PROVIDERS:
                name = alias.asname or alias.name.split(".", 1)[0]
                self.aliases[name] = alias.name if alias.asname else name
                self.record(alias.name, node.lineno, "import")

    def visit_ImportFrom(self, node):
        if node.module and root_of(node.module) in PROVIDERS:
            for alias in node.names:
                if alias.name == "*":
                    self.dynamic.append({"file": self.file, "line": node.lineno, "kind": "star-import"})
                    continue
                symbol = node.module + "." + alias.name
                self.aliases[alias.asname or alias.name] = symbol
                self.record(symbol, node.lineno, "import-from")

    def visit_Call(self, node):
        name = dotted(node.func)
        if name:
            head, _, tail = name.partition(".")
            if head in self.aliases:
                self.record(self.aliases[head] + ("." + tail if tail else ""), node.lineno, "call")
            elif name.startswith("torch.ops.sgl_kernel."):
                self.record(name, node.lineno, "torch-ops")
        if name == "getattr" and len(node.args) >= 2:
            base = dotted(node.args[0])
            if base in self.aliases:
                attr = node.args[1]
                if isinstance(attr, ast.Constant) and isinstance(attr.value, str):
                    self.record(self.aliases[base] + "." + attr.value, node.lineno, "getattr-literal")
                else:
                    self.dynamic.append({"file": self.file, "line": node.lineno, "kind": "getattr-dynamic", "base": self.aliases[base]})
        self.generic_visit(node)

    def visit_Assign(self, node):
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "kernel_attr":
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    self.record("sgl_kernel." + node.value.value, node.lineno, "kernel-attr")
        self.generic_visit(node)


def scan_tree(root, subdir, *, exclude_aot=False):
    refs, dynamic, errors = [], [], []
    for path in sorted((root / subdir).rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if exclude_aot and rel.startswith("python/sglang/kernels/aot/"):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        except (SyntaxError, UnicodeError) as exc:
            errors.append({"file": rel, "error": str(exc)})
            continue
        scanner = Scanner(rel)
        scanner.visit(tree)
        refs.extend(scanner.references)
        dynamic.extend(scanner.dynamic)
    return refs, dynamic, errors


def source_export(adapter, symbol):
    if not symbol.startswith("sgl_kernel."):
        return "vendor-or-bridge-needs-runtime", ""
    module, _, name = symbol.rpartition(".")
    rel = module.replace(".", "/")
    paths = [adapter / (rel + ".py"), adapter / rel / "__init__.py"]
    path = next((p for p in paths if p.is_file()), None)
    if not path:
        return "module-not-in-adapter-source", ""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.ImportFrom):
                names.update(a.asname or a.name for a in node.names)
            elif isinstance(node, ast.Assign):
                names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        status = "source-export-candidate" if name in names else "not-statically-exported"
        return status, path.relative_to(adapter).as_posix()
    except (SyntaxError, UnicodeError):
        return "source-parse-error", path.relative_to(adapter).as_posix()


def discover(args):
    sglang, adapter, out = args.sglang.resolve(), args.adapter.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    refs, dynamic, errors = scan_tree(sglang, "python/sglang", exclude_aot=True)
    test_refs, _, test_errors = scan_tree(sglang, "test/registered")
    native_source = adapter / "csrc/common_extension_hcu.cc"
    native_schemas = {}
    if native_source.is_file():
        for match in re.finditer(r'm\.def\(\s*"([^"(]+)\(', native_source.read_text(encoding="utf-8")):
            native_schemas[match.group(1)] = native_source.relative_to(adapter).as_posix()
    by_symbol = defaultdict(list)
    tests = defaultdict(set)
    for ref in refs:
        by_symbol[ref["symbol"]].append(ref)
    for ref in test_refs:
        tests[ref["symbol"]].add(ref["file"])
    rows = []
    for symbol, sites in sorted(by_symbol.items()):
        export, implementation = source_export(adapter, symbol)
        rows.append({
            "symbol": symbol,
            "provider": root_of(symbol),
            "source_export_status": export,
            "adapter_source_location": implementation,
            "native_registration_source": (
                native_schemas.get(symbol.rsplit(".", 1)[-1], "not-found-in-native-source")
                if symbol.startswith(("sgl_kernel.", "torch.ops.sgl_kernel.")) else "not-applicable"
            ),
            "call_sites": sites,
            "upstream_test_files": sorted(tests[symbol]),
            "hcu_reachability": "unclassified",
            "execution_status": "unverified-no-input-fixture-or-route-proof",
        })
    call_kinds = {"call", "torch-ops", "getattr-literal", "kernel-attr"}
    direct_calls = [row for row in rows if any(site["kind"] in call_kinds for site in row["call_sites"])]
    result = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "sglang_commit": git_head(sglang), "adapter_commit": git_head(adapter),
        "scope": "AST import/call/torch.ops/kernel_attr candidates; not proven HCU reachable",
        "summary": {"candidate_symbols": len(rows), "references": len(refs),
                    "direct_call_symbols": len(direct_calls),
                    "direct_sgl_kernel_symbols": sum(row["provider"] == "sgl_kernel" for row in direct_calls),
                    "direct_torch_ops_sgl_kernel_symbols": sum(row["symbol"].startswith("torch.ops.sgl_kernel.") for row in direct_calls),
                    "import_only_symbols": len(rows) - len(direct_calls),
                    "dynamic_sites": len(dynamic), "parse_errors": len(errors) + len(test_errors),
                    "native_schemas_found": len(native_schemas)},
        "rows": rows, "dynamic_sites": dynamic, "parse_errors": errors + test_errors,
    }
    (out / "discovery.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (out / "matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["symbol", "provider", "source_export_status", "adapter_source_location", "call_sites",
                  "native_registration_source", "upstream_test_files", "hcu_reachability", "execution_status"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "call_sites": json.dumps(row["call_sites"], ensure_ascii=False),
                             "upstream_test_files": ";".join(row["upstream_test_files"])})
    print(json.dumps(result["summary"], ensure_ascii=False))
    return 1 if result["parse_errors"] else 0


def probe(args):
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    versions = {}
    for distribution in ("sgl-kernel", "hcu-adapter", "torch", "sglang", "aiter", "lightop", "triton"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = "not-installed"
    results = []
    for row in inventory["rows"]:
        symbol = row["symbol"]
        item = {"symbol": symbol, "result": "unresolved", "signature": "unknown", "module_file": "unknown"}
        try:
            if symbol.startswith("torch.ops."):
                import torch
                obj = torch
                for part in symbol.split(".")[1:]:
                    obj = getattr(obj, part)
            else:
                module, _, name = symbol.rpartition(".")
                try:
                    obj = getattr(importlib.import_module(module), name)
                except ModuleNotFoundError:
                    obj = importlib.import_module(symbol)
            item["result"] = "resolved-not-executed"
            try:
                item["signature"] = str(inspect.signature(obj))
            except (TypeError, ValueError):
                pass
            module = inspect.getmodule(obj)
            item["module_file"] = getattr(module, "__file__", "unknown")
        except Exception as exc:
            item["error"] = f"{type(exc).__name__}: {exc}"[:500]
        results.append(item)
    native_names = sorted({r["symbol"].rsplit(".", 1)[-1] for r in inventory["rows"]
                           if r.get("native_registration_source") not in (None, "not-found-in-native-source", "not-applicable")})
    native_registration = {}
    if native_names:
        try:
            import torch
            import sgl_kernel._native as native
            native.native_available()
            for name in native_names:
                try:
                    native_registration[name] = bool(torch._C._dispatch_has_kernel(f"sgl_kernel::{name}"))
                except Exception as exc:
                    native_registration[name] = f"{type(exc).__name__}: {exc}"[:300]
        except Exception as exc:
            native_registration["probe_error"] = f"{type(exc).__name__}: {exc}"[:300]
    report = {"generated_utc": datetime.now(timezone.utc).isoformat(),
              "inventory_sglang_commit": inventory["sglang_commit"],
              "inventory_adapter_commit": inventory["adapter_commit"],
              "versions": versions, "results": results, "native_registration": native_registration,
              "note": "Resolution and signature only. No tensor call or HCU route proof."}
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"total": len(results), "resolved_not_executed": sum(r["result"] == "resolved-not-executed" for r in results),
                      "unresolved": sum(r["result"] == "unresolved" for r in results),
                      "native_registered": sum(v is True for v in native_registration.values())}, ensure_ascii=False))
    return 0


def compare(args):
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    source = json.loads(args.source_probe.read_text(encoding="utf-8"))
    image = json.loads(args.image_probe.read_text(encoding="utf-8"))
    for probe_report in (source, image):
        if probe_report["inventory_sglang_commit"] != inventory["sglang_commit"]:
            raise ValueError("SGLang commit mismatch between inventory and probe")
    evidence = {}
    if args.evidence:
        evidence = json.loads(args.evidence.read_text(encoding="utf-8"))
    source_rows = {r["symbol"]: r for r in source["results"]}
    image_rows = {r["symbol"]: r for r in image["results"]}
    fields = [
        "symbol", "provider", "sglang_commit", "adapter_commit",
        "sglang_call_sites", "upstream_test_files", "adapter_source_location", "native_registration_source",
        "source_wheel_version", "source_adapter_wheel_version", "source_resolution", "source_signature", "source_module_file",
        "image_wheel_version", "image_adapter_wheel_version", "image_resolution", "image_signature", "image_module_file",
        "source_native_registered", "image_native_registered",
        "hcu_reachability", "dtype", "shape_size", "stride_layout", "input_constraints",
        "reference", "executed_backend", "l1_result", "l15_result", "adaptation_status",
        "failure_reason", "repro_command", "evidence_path", "coverage_status",
    ]
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = defaultdict(int)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in inventory["rows"]:
            symbol = item["symbol"]
            left, right = source_rows[symbol], image_rows[symbol]
            note = evidence.get(symbol, {})
            row = {key: "未验证" for key in fields}
            row.update(
                symbol=symbol, provider=item["provider"],
                sglang_commit=inventory["sglang_commit"],
                adapter_commit=inventory["adapter_commit"],
                sglang_call_sites=json.dumps(item["call_sites"], ensure_ascii=False),
                upstream_test_files=";".join(item["upstream_test_files"]),
                adapter_source_location=item["adapter_source_location"] or "未静态定位",
                native_registration_source=item.get("native_registration_source", "未探测"),
                source_wheel_version=source["versions"]["sgl-kernel"],
                source_adapter_wheel_version=source["versions"]["hcu-adapter"],
                source_resolution=left["result"], source_signature=left["signature"],
                source_module_file=left["module_file"],
                image_wheel_version=image["versions"]["sgl-kernel"],
                image_adapter_wheel_version=image["versions"]["hcu-adapter"],
                image_resolution=right["result"], image_signature=right["signature"],
                image_module_file=right["module_file"],
                source_native_registered=str(source.get("native_registration", {}).get(symbol.rsplit(".", 1)[-1], "未探测")),
                image_native_registered=str(image.get("native_registration", {}).get(symbol.rsplit(".", 1)[-1], "未探测")),
                hcu_reachability="待确认",
                adaptation_status="待确认",
                coverage_status="静态候选；无逐项执行或路由证据",
            )
            for key, value in note.items():
                if key not in fields:
                    raise ValueError(f"unknown evidence field {key!r} for {symbol}")
                row[key] = value
            if left["result"] == "unresolved" or right["result"] == "unresolved":
                if row["failure_reason"] == "未验证":
                    row["failure_reason"] = "运行时仅解析失败；需先判断 HCU 可达性，不直接归责 adapter"
            counts[row["adaptation_status"]] += 1
            writer.writerow(row)
    print(json.dumps({"rows": sum(counts.values()), "adaptation_status": dict(counts)}, ensure_ascii=False))
    return 0


def diff(args):
    def read(path):
        with path.open(encoding="utf-8", newline="") as handle:
            return {row["symbol"]: row for row in csv.DictReader(handle)}

    previous, current = read(args.previous), read(args.current)
    keys = ("adaptation_status", "hcu_reachability", "source_resolution", "image_resolution",
            "source_signature", "image_signature", "coverage_status", "sglang_call_sites")
    changed = []
    for symbol in sorted(previous.keys() & current.keys()):
        fields = {key: {"previous": previous[symbol].get(key), "current": current[symbol].get(key)}
                  for key in keys if previous[symbol].get(key) != current[symbol].get(key)}
        if fields:
            changed.append({"symbol": symbol, "fields": fields})
    result = {"previous": str(args.previous), "current": str(args.current),
              "added": sorted(current.keys() - previous.keys()),
              "removed": sorted(previous.keys() - current.keys()), "changed": changed}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"added": len(result["added"]), "removed": len(result["removed"]),
                      "changed": len(changed)}, ensure_ascii=False))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    discover_parser = sub.add_parser("discover")
    discover_parser.add_argument("--sglang", type=Path, required=True)
    discover_parser.add_argument("--adapter", type=Path, required=True)
    discover_parser.add_argument("--out", type=Path, required=True)
    probe_parser = sub.add_parser("probe")
    probe_parser.add_argument("--inventory", type=Path, required=True)
    probe_parser.add_argument("--out", type=Path, required=True)
    compare_parser = sub.add_parser("compare")
    compare_parser.add_argument("--inventory", type=Path, required=True)
    compare_parser.add_argument("--source-probe", type=Path, required=True)
    compare_parser.add_argument("--image-probe", type=Path, required=True)
    compare_parser.add_argument("--evidence", type=Path)
    compare_parser.add_argument("--out", type=Path, required=True)
    diff_parser = sub.add_parser("diff")
    diff_parser.add_argument("--previous", type=Path, required=True)
    diff_parser.add_argument("--current", type=Path, required=True)
    diff_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "discover":
        return discover(args)
    if args.command == "probe":
        return probe(args)
    if args.command == "compare":
        return compare(args)
    return diff(args)


if __name__ == "__main__":
    sys.exit(main())
