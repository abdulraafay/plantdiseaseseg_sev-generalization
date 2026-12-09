#!/usr/bin/env python
"""Unblock the E5 retrain: park the stale run metadata, preserving everything.

The 14 E5 (LOCO, DeepLabV3+) checkpoints were lost when the RunPod VM was
dropped, but the run *directories* survived and their ``status.json`` still says
``"state": "done"``. ``scripts/cloud/run_matrix.sh`` skips any run whose status
says done and has no ``--force``, so a straight retrain would silently do
nothing. This script clears that state without destroying any evidence:

  * copies every small file from each ``runs/E5_*/`` into
    ``artifacts/parked/e5_lost_run_2026-10-19/<run-id>/`` -- this is the record
    of the numbers the thesis reports in Chapter 4;
  * moves ``status.json`` and ``history.jsonl`` out of the run directory, so the
    runner retrains the fold and the new training curve is not appended to the
    old one (``history.jsonl`` is append-only by design);
  * leaves ``eval_test.json`` / ``metrics.json`` in place -- the retrain
    overwrites them, and the parked copy above is what survives.

Nothing is deleted. ``--restore`` puts the moved files back.

    uv run python scripts/32_park_lost_e5_runs.py            # dry run, default
    uv run python scripts/32_park_lost_e5_runs.py --apply
    uv run python scripts/32_park_lost_e5_runs.py --restore
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS = PROJECT_ROOT / "runs"
PARKED = PROJECT_ROOT / "artifacts" / "parked" / "e5_lost_run_2026-10-19"

# kept in the run dir (the retrain overwrites them; the parked copy is the record)
COPY_ONLY = ["status.json", "history.jsonl", "eval_test.json", "metrics.json",
             "config.resolved.yaml", "env.json"]
# must leave the run dir, or the runner skips the fold / the curve is polluted
MOVE_OUT = ["status.json", "history.jsonl"]


def e5_dirs() -> list[Path]:
    return sorted(p for p in RUNS.glob("E5_*") if p.is_dir())


def key_metrics(d: Path) -> dict:
    try:
        m = json.load(open(d / "eval_test.json"))["metrics"]
    except Exception:
        return {}
    return {k: m.get(k) for k in ("foreground_dice", "miou", "mae", "r2")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="actually move files")
    ap.add_argument("--restore", action="store_true", help="undo a previous --apply")
    args = ap.parse_args()

    dirs = e5_dirs()
    if not dirs:
        raise SystemExit("no runs/E5_* directories found")

    if args.restore:
        n = 0
        for d in dirs:
            src = PARKED / d.name
            for f in MOVE_OUT:
                if (src / f).exists():
                    shutil.move(str(src / f), str(d / f))
                    n += 1
        print(f"restored {n} file(s) back into {len(dirs)} E5 run dirs")
        return

    print(f"{len(dirs)} E5 run dirs; parking into {PARKED.relative_to(PROJECT_ROOT)}\n")
    table = []
    for d in dirs:
        before = key_metrics(d)
        stale = (d / "status.json").exists() and '"state": "done"' in (d / "status.json").read_text()
        table.append((d.name, before, stale))
        if args.apply:
            dest = PARKED / d.name
            dest.mkdir(parents=True, exist_ok=True)
            for f in COPY_ONLY:
                if (d / f).exists():
                    shutil.copy2(d / f, dest / f)
            for f in MOVE_OUT:
                if (d / f).exists():
                    shutil.move(str(d / f), str(dest / f))
        print(f"  {'PARKED' if args.apply else 'WOULD PARK'}  {d.name}"
              f"   stale-done={stale}   dice={before.get('foreground_dice')}  r2={before.get('r2')}")

    (PARKED).mkdir(parents=True, exist_ok=True)
    with open(PARKED / "manifest.json", "w") as fh:
        json.dump([{"run": n, "parked_metrics": m, "stale_done": s} for n, m, s in table],
                  fh, indent=1)
    print(f"\nwrote {PARKED.relative_to(PROJECT_ROOT)}/manifest.json")
    if not args.apply:
        print("\nDRY RUN -- nothing changed. Re-run with --apply to park, --restore to undo.")


if __name__ == "__main__":
    main()
