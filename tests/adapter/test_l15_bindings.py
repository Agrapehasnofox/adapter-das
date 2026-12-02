# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Upstream binding manifests pin the release bytes, never a local checkout.

Every L1.5/L1.6 gate refuses a tree whose python/pyproject.toml or
python/sglang/version.py differs from the binding manifest, so a binding must
be the sha256 of the release's git blobs. #152 re-hashed the v0.5.22
manifests from a Windows checkout with core.autocrlf=true and thereby bound
them to CRLF bytes that no Linux tree carries (a0edfad9... / 65e0e4a3...);
every v0.5.22 gate failed with "upstream binding mismatch" from then on.
These pins are the offline reproduction of that regression.

Verify a pin against upstream history with:
    git cat-file blob <tag>:python/pyproject.toml | sha256sum
"""

import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = ROOT / "tests" / "manifests"
BINDING_FILES = ("python/pyproject.toml", "python/sglang/version.py")
# sha256 of the tag's blobs: v0.5.22 = baa9befa.
RELEASES = {
    "l15_v0522.json": (
        "6bf7a1f03c235ed0404d91067987995e6f1e06ea8182c206853a7f4cdb830f3c",
        "b10f7d9ea276972352b1e9de0eb0bbb47d8ebe64c29469e15ea016a12019bb22",
    ),
}
# The exact-nodeid snapshots carry the same binding as the release manifest.
V0522_SNAPSHOTS = (
    "l15_v0522_classified.json",
    "l15_v0522_candidate_baseline.json",
    "l15_v0522_classification_report.json",
)


def _load(name):
    return json.loads((MANIFESTS / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["l15_v0522.json"])
def test_release_binding_pins_the_tag_blobs(name):
    upstream = _load(name)["upstream"]
    assert upstream["project"] == "sglang"
    assert tuple(upstream["binding_files"]) == BINDING_FILES
    assert tuple(upstream["binding_files"].values()) == RELEASES[name]
    assert set(upstream["tree_markers"]) >= {"python/sglang", "test/registered"}


@pytest.mark.parametrize("name", V0522_SNAPSHOTS)
def test_v0522_snapshots_share_the_release_binding(name):
    assert _load(name)["upstream"]["binding_files"] == _load("l15_v0522.json")["upstream"]["binding_files"]


def test_family_matrix_default_binding_is_the_release_binding():
    matrix = _load("l15_family_matrix_v1.json")
    binding = json.loads((ROOT / matrix["upstream_manifest"]).read_text(encoding="utf-8"))
    assert tuple(binding["upstream"]["binding_files"].values()) == RELEASES["l15_v0522.json"]
