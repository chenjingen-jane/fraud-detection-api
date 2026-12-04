"""Compare new data against the training reference.

    python check_drift.py --current data/new_batch.csv
"""
import argparse

import pandas as pd

from fraud.drift import drift_report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reference", default="artifacts/reference.csv")
    p.add_argument("--current", required=True)
    args = p.parse_args()
    ref, cur = pd.read_csv(args.reference), pd.read_csv(args.current)
    report = drift_report(ref, cur[ref.columns])
    print(report.head(10).to_string(index=False))
    n = int((report.status == "DRIFT").sum())
    print(f"\n{n} feature(s) drifted" + (" - consider retraining" if n else ""))


if __name__ == "__main__":
    main()
