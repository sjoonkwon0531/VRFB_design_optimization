#!/bin/bash
# usage: bash scripts/run_campaign.sh <tag>   (run from the repository root)
# Repairs a cut-short last line of runs/<tag>.jsonl, then resumes runs/<tag>.jobs.json.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
export PKG=$ROOT RESDIR=${SAVE_DIR:-$ROOT/res}
mkdir -p "$RESDIR"
python3 - "$ROOT/runs/$1.jsonl" <<'PY'
import sys, json, os
p = sys.argv[1]
if os.path.exists(p):
    good = []
    for l in open(p):
        try:
            json.loads(l); good.append(l if l.endswith('\n') else l + '\n')
        except Exception:
            pass
    open(p, 'w').writelines(good); print('kept', len(good), 'complete records')
PY
python3 "$ROOT/code/campaign.py" "$ROOT/runs/$1.jobs.json" "$ROOT/runs/$1.jsonl"
