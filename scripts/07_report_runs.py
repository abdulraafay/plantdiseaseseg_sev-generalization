#!/usr/bin/env python
"""Status board for the experiment matrix.

    uv run python scripts/07_report_runs.py
    uv run python scripts/07_report_runs.py --tier core --json

Reads ``runs/<id>/status.json`` (written incrementally by the trainer) and
reports progress against the plan: what is done, what is mid-flight, what has
not started. This is the *monitoring* view -- the statistical aggregation of
results (means, CIs, worst-crop, generalisation gap) is a separate step.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from plantseg_xfer.experiments import plan, select        # noqa: E402
from plantseg_xfer.paths import PROJECT_ROOT, runs_dir    # noqa: E402


def read_status(run_id: str, root: Path) -> dict:
    path = root / run_id / "status.json"
    if not path.exists():
        return {"state": "not_started"}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"state": "unreadable"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", default=None, choices=["core", "recommended", "full"])
    ap.add_argument("--exp", default=None, help="filter by experiment id(s), e.g. E4 or E1,E2,E3")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--runs-dir", default=None)
    args = ap.parse_args()

    root = Path(args.runs_dir) if args.runs_dir else runs_dir()
    specs = select(plan(), tier=args.tier, exp=args.exp)

    rows = []
    for spec in specs:
        status = read_status(spec.run_id, root)
        state = status.get("state", "not_started")
        if spec.status != "ready":
            state = "pending"
        rows.append({
            "run_id": spec.run_id,
            "exp": spec.exp,
            "tier": spec.tier,
            "state": state,
            "iteration": status.get("iteration", 0),
            "max_iters": status.get("max_iters", spec.max_iters),
            "best_score": status.get("best_score"),
            "best_iteration": status.get("best_iteration"),
            "seconds": status.get("seconds"),
            "t4_hours": round(spec.t4_hours, 2),
        })

    if args.json:
        print(json.dumps(rows, indent=2))
        return

    order = {"running": 0, "unreadable": 1, "not_started": 2, "done": 3, "pending": 4}
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["state"]] = counts.get(r["state"], 0) + 1

    print(f"{'run_id':<48}{'state':<13}{'iter':>10}{'best':>9}{'h':>7}")
    print("-" * 87)
    for r in sorted(rows, key=lambda r: (order.get(r["state"], 9), r["run_id"])):
        best = f"{r['best_score']:.4f}" if isinstance(r["best_score"], (int, float)) else "-"
        hours = f"{r['seconds'] / 3600:.1f}" if isinstance(r["seconds"], (int, float)) else "-"
        print(f"{r['run_id']:<48}{r['state']:<13}"
              f"{str(r['iteration']) + '/' + str(r['max_iters']):>10}{best:>9}{hours:>7}")
    print("-" * 87)
    summary = "  ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"{len(rows)} runs: {summary}")

    remaining = sum(r["t4_hours"] for r in rows if r["state"] in ("not_started", "running"))
    print(f"remaining compute (rough): {remaining:.1f} T4-hours")


if __name__ == "__main__":
    main()
