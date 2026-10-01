#!/usr/bin/env python
"""Write ``artifacts/environment.lock``: the exact resolved software environment.

    uv run python scripts/10_freeze_env.py                 # write the lock
    uv run python scripts/10_freeze_env.py --print         # show it, write nothing
    uv run python scripts/10_freeze_env.py --json          # machine-readable summary

Called automatically by ``scripts/cloud/bootstrap.sh`` after installing
dependencies. See ``plantseg_xfer.environment`` for why the lock exists: it is
both the evidence the thesis reports and the mechanism that stops a pod restart
from silently changing torch halfway through the experiment matrix.

Exit code is 0 even when no GPU is present -- this must work on the Mac too.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from plantseg_xfer.environment import (describe, installed_packages,  # noqa: E402
                                       render_lock, write_lock)
from plantseg_xfer.paths import PROJECT_ROOT                          # noqa: E402

DEFAULT_OUT = PROJECT_ROOT / "artifacts" / "environment.lock"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help=f"default: {DEFAULT_OUT}")
    ap.add_argument("--print", dest="show", action="store_true",
                    help="print the lock to stdout instead of writing it")
    ap.add_argument("--json", action="store_true", help="print a summary as JSON")
    args = ap.parse_args()

    out = Path(args.out) if args.out else DEFAULT_OUT
    facts = describe()
    packages = installed_packages()

    if args.show:
        print(render_lock(packages, facts), end="")
        return

    summary = write_lock(out, packages=packages, facts=facts)

    if args.json:
        print(json.dumps(summary, indent=2))
        return

    device = summary.get("device") or "no CUDA device"
    print(f"wrote {out.relative_to(PROJECT_ROOT)}")
    print(f"  platform : {summary['platform']}  ({summary['machine']})")
    print(f"  python   : {summary['python']}")
    print(f"  torch    : {summary['torch']}  (cuda {summary['cuda']})")
    print(f"  device   : {device}")
    if summary.get("driver"):
        print(f"  driver   : {summary['driver']}")
    print(f"  packages : {summary['n_packages']} pinned")


if __name__ == "__main__":
    main()
