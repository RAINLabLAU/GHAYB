"""
summarize.py
------------
Collects every results/<model>/judge_summary.csv written by judge.py and
prints accuracy tables across models:
  - overall accuracy per model x technique
  - accuracy per model x category (averaged over techniques)

Both tables are also saved under results/ as CSV files.

Usage:
    python summarize.py                    # majority verdict (default)
    python summarize.py --verdict unanimous
"""

import argparse
import glob
import os

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

TECHNIQUE_ORDER = ["zero_shot", "chain_of_thought", "self_consistency", "plan_and_solve"]


def main(verdict: str) -> None:
    paths = sorted(glob.glob(os.path.join(RESULTS_DIR, "*", "judge_summary.csv")))
    if not paths:
        raise SystemExit(
            f"No judge_summary.csv found under {RESULTS_DIR}/. Run judge.py first."
        )
    summary = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    acc_col = f"{verdict}_acc"

    by_tech = summary[summary["scope"] == "technique"].pivot_table(
        index="model", columns="technique", values=acc_col
    )
    by_tech = by_tech[[t for t in TECHNIQUE_ORDER if t in by_tech.columns]]
    by_tech["average"] = by_tech.mean(axis=1)
    by_tech = (by_tech * 100).round(1).sort_values("average", ascending=False)

    by_cat = summary[summary["scope"] == "technique_x_category"].pivot_table(
        index="model", columns="category", values=acc_col, aggfunc="mean"
    )
    by_cat = (by_cat * 100).round(1).loc[by_tech.index]

    pd.set_option("display.width", 200)
    print(f"\nAccuracy (%) by technique — {verdict} verdict, {len(paths)} model(s)\n")
    print(by_tech.to_string())
    print(f"\nAccuracy (%) by category, averaged over techniques — {verdict} verdict\n")
    print(by_cat.to_string())

    by_tech.to_csv(os.path.join(RESULTS_DIR, f"accuracy_by_technique_{verdict}.csv"))
    by_cat.to_csv(os.path.join(RESULTS_DIR, f"accuracy_by_category_{verdict}.csv"))
    print(f"\nSaved tables to {RESULTS_DIR}/accuracy_by_*_{verdict}.csv\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aggregate judge results across models")
    parser.add_argument(
        "--verdict",
        choices=["majority", "unanimous"],
        default="majority",
        help="Which aggregated judge verdict to report (default: majority).",
    )
    main(parser.parse_args().verdict)
