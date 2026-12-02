"""Fetch the last completed daily operator artifact for source/coverage diff."""

import argparse
import io
import json
import os
import urllib.request
import zipfile
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
repo = os.environ['GITHUB_REPOSITORY']
token = os.environ['GITHUB_TOKEN']
current_run = int(os.environ['GITHUB_RUN_ID'])
base = f'https://api.github.com/repos/{repo}'


def get(path):
    request = urllib.request.Request(
        base + path,
        headers={'Authorization': f'Bearer {token}', 'Accept': 'application/vnd.github+json'},
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        return response.read()


try:
    runs = json.loads(get('/actions/workflows/hcu-nightly-test.yml/runs?status=completed&per_page=10'))['workflow_runs']
    for run in runs:
        if run['id'] == current_run:
            continue
        artifacts = json.loads(get(f"/actions/runs/{run['id']}/artifacts"))['artifacts']
        artifact = next((item for item in artifacts if item['name'].startswith('hcu-daily-operator-') and not item['expired']), None)
        if artifact is None:
            continue
        archive = zipfile.ZipFile(io.BytesIO(get(f"/actions/artifacts/{artifact['id']}/zip")))
        args.out.mkdir(parents=True, exist_ok=True)
        copied = []
        for member in archive.namelist():
            if 'previous' in Path(member).parts:
                continue
            for suffix, name in (('discovery/discovery.json', 'discovery.json'),
                                 ('compatibility-matrix.csv', 'compatibility-matrix.csv')):
                if member.endswith(suffix):
                    (args.out / name).write_bytes(archive.read(member))
                    copied.append(name)
        print(json.dumps({'previous_run': run['id'], 'files': sorted(set(copied))}))
        break
    else:
        print(json.dumps({'previous_run': None, 'reason': 'no completed daily artifact'}))
except (OSError, KeyError, ValueError, zipfile.BadZipFile) as error:
    print(json.dumps({'previous_run': None, 'reason': str(error)}))
