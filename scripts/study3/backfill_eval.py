"""Evaluate a study-3 milestone file under one condition and append records marked source=backfill (owner amendment
A2). Needs only the online parameters in <ckpt>/milestones/step-N.npz and the run's config.json.

  python scripts/study3/backfill_eval.py --run-dir $AE_RESULTS/s1-lr0.0001 --milestone $S3/ckpt/<run>/milestones/step-100000.npz \
      --condition sticky_off [--out DIR]
"""
import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(REPO, "src"), REPO]

from pdc_mta import train as TR  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, help="the run's output folder (holds config.json)")
    p.add_argument("--milestone", required=True, help="milestones/step-N.npz")
    p.add_argument("--condition", required=True, choices=("sticky_on", "sticky_off"))
    p.add_argument("--out", default=None, help="folder for the records (default: --run-dir)")
    a = p.parse_args(argv)
    print(json.dumps(TR.backfill_eval(a.run_dir, a.milestone, a.condition, a.out)), flush=True)


if __name__ == "__main__":
    main()
