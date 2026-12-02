"""Pytest plugin: observe sgl_kernel Python calls with tensor inputs.

Set HCU_DAILY_TRACE_OUT to a writable JSON path and load with
``-p sglang_hcu_route_trace``. Shape/stride metadata only; no tensor data or
device synchronization is read. Native/vendor calls need separate evidence.
"""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch


_calls = defaultdict(lambda: {"count": 0, "samples": []})
_previous_profile = None


def _profile(frame, event, arg):
    if event != "call":
        return
    filename = frame.f_code.co_filename.replace("\\", "/")
    if "/sgl_kernel/" not in filename:
        return
    tensors = []
    for name, value in frame.f_locals.items():
        if isinstance(value, torch.Tensor):
            tensors.append({
                "arg": name, "shape": list(value.shape), "dtype": str(value.dtype),
                "stride": list(value.stride()), "device": str(value.device),
            })
    if not tensors or not any(t["device"].startswith("cuda") for t in tensors):
        return
    symbol = frame.f_globals.get("__name__", "unknown") + "." + frame.f_code.co_name
    item = _calls[symbol]
    item["count"] += 1
    if len(item["samples"]) < 5:
        item["samples"].append({"file": filename, "line": frame.f_code.co_firstlineno,
                                "tensors": tensors})


def pytest_sessionstart(session):
    global _previous_profile
    if not os.environ.get("HCU_DAILY_TRACE_OUT"):
        return
    _previous_profile = sys.getprofile()
    sys.setprofile(_profile)


def pytest_sessionfinish(session, exitstatus):
    if not os.environ.get("HCU_DAILY_TRACE_OUT"):
        return
    sys.setprofile(_previous_profile)
    output = Path(os.environ["HCU_DAILY_TRACE_OUT"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"pytest_exitstatus": exitstatus, "calls": dict(_calls)},
                                 ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
