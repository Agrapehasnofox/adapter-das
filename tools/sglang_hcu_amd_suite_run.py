"""Manually run SGLang's currently registered AMD operator test files."""

import argparse
import importlib.metadata
import json
import os
import re
import signal
import subprocess
from datetime import datetime, timezone
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("--inventory", type=Path, required=True)
parser.add_argument("--sglang", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--mode", choices=("single", "multi"), default="single")
parser.add_argument("--gpu", default="7")
parser.add_argument("--platform-semantics", choices=("cuda", "hip"), default="hip")
args = parser.parse_args()

inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
args.out = args.out.resolve()
adapter_root = Path(__file__).resolve().parents[1]
args.out.mkdir(parents=True, exist_ok=True)
results_path = args.out / "results.json"
results = {"started_utc": datetime.now(timezone.utc).isoformat(),
           "sglang_source": str(args.sglang.resolve()),
           "sglang_commit": subprocess.check_output(["git", "-C", str(args.sglang), "rev-parse", "HEAD"], text=True).strip(),
           "adapter_commit": subprocess.check_output(["git", "-C", str(adapter_root), "rev-parse", "HEAD"], text=True).strip(),
           "sgl_kernel_wheel": importlib.metadata.version("sgl-kernel"),
           "hcu_adapter_wheel": importlib.metadata.version("hcu-adapter"),
           "mode": args.mode, "gpu": args.gpu,
           "platform_semantics": args.platform_semantics, "files": []}
if results_path.exists():
    previous = json.loads(results_path.read_text(encoding="utf-8"))
    if (previous.get("sglang_commit"), previous.get("adapter_commit"), previous["sgl_kernel_wheel"], previous["hcu_adapter_wheel"], previous["mode"], previous.get("platform_semantics", "cuda")) != (
        results["sglang_commit"], results["adapter_commit"], results["sgl_kernel_wheel"], results["hcu_adapter_wheel"], results["mode"], results["platform_semantics"]
    ):
        raise RuntimeError("existing result belongs to a different wheel or mode")
    results = previous
done = {item["file"] for item in results["files"]}

for item in inventory["files"]:
    registrations = item["amd_registration"]
    multi = any("4-gpu" in str(reg) or "8-gpu" in str(reg) for reg in registrations)
    if multi != (args.mode == "multi") or item["file"] in done:
        continue
    estimates = []
    for reg in registrations:
        try:
            estimates.append(int(reg["est_time"]))
        except (KeyError, ValueError):
            pass
    timeout = max(240, min(900, 4 * max(estimates or [60])))
    slug = item["file"].replace("test/registered/kernels/ops/", "").replace("/", "_").removesuffix(".py")
    log_path = args.out / f"{slug}.log"
    trace_path = args.out / f"{slug}.trace.json"
    env = os.environ.copy()
    env.update({"HCU_ADAPTER_HOST": "sglang",
                "PYTHONPATH": f"{adapter_root / 'tools'}:{args.sglang / 'python'}",
                "HIP_VISIBLE_DEVICES": args.gpu, "CUDA_VISIBLE_DEVICES": args.gpu,
                "HCU_PLATFORM_SEMANTICS": args.platform_semantics,
                "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND": "python",
                "SGLANG_RUST_BUILD_MODE": "never",
                "TVM_FFI_DISABLE_TORCH_C_DLPACK": "1",
                "HCU_DAILY_TRACE_OUT": str(trace_path)})
    cmd = ["python3", "-m", "pytest", str(args.sglang / item["file"]),
           "-q", "--import-mode=importlib", "-p", "no:cacheprovider",
           "-p", "sglang_hcu_route_trace", "--tb=line", "-rs"]
    started = datetime.now(timezone.utc).isoformat()
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND: " + " ".join(cmd) + "\n")
        log.write("WHEEL: " + results["sgl_kernel_wheel"] + " / " + results["hcu_adapter_wheel"] + "\n")
        log.flush()
        process = subprocess.Popen(cmd, cwd="/tmp", env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
            status = "finished"
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            code, status = 124, "timeout"
            log.write(f"\nTIMEOUT after {timeout}s\n")
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
    summary = re.findall(r"(?:\d+ (?:passed|failed|skipped|xfailed|xpassed|error|errors))(?:, | in |$)", tail)
    results["files"].append({"file": item["file"], "command": cmd,
                             "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
                             "exit_code": code, "status": status, "timeout_seconds": timeout,
                             "pytest_summary_tokens": summary, "log": str(log_path),
                             "trace": str(trace_path) if trace_path.exists() else "missing"})
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"file": item["file"], "exit_code": code,
                      "status": status, "summary": summary}, ensure_ascii=False), flush=True)
