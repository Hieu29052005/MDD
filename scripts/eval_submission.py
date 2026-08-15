"""MDD Challenge 2025 — score any submission CSV against a labeled reference.

Usage:
    python3 scripts/eval_submission.py \
        --ref   MDD-Challenge-2025-public-test/metadata/public_test_phones.csv \
        --pred  predictions_public.csv \
        --col-pred predict

The reference must contain `canonical` and `transcript` columns; the prediction
file needs the same row count (matching order or an `id` column).
"""

from __future__ import annotations

import argparse
import csv
import sys

from metrics import compute_metrics


def load(path: str, cols: list) -> dict:
    rows = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            key = r.get("id") or len(rows)
            rows[key] = {c: (r.get(c, "").strip() if c in r else "") for c in cols}
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Score a submission")
    ap.add_argument("--ref", required=True, help="labeled reference CSV")
    ap.add_argument("--pred", required=True, help="prediction CSV")
    ap.add_argument("--col-pred", default="predict", help="prediction column name")
    ap.add_argument("--by-id", action="store_true", help="match rows by `id` column")
    args = ap.parse_args()

    ref = load(args.ref, ["canonical", "transcript"])
    pred_rows = load(args.pred, [args.col_pred])

    if args.by_id:
        missing = set(ref) - set(pred_rows)
        if missing:
            print(f"missing predictions for ids: {sorted(missing)[:10]}", file=sys.stderr)
            sys.exit(1)
        order = list(ref)
    else:
        if len(pred_rows) != len(ref):
            print(f"row count mismatch: ref={len(ref)} pred={len(pred_rows)}", file=sys.stderr)
            sys.exit(1)
        order = list(ref)

    canonical = [ref[i]["canonical"] for i in order]
    transcript = [ref[i]["transcript"] for i in order]
    predicted = [pred_rows[i][args.col_pred] for i in order]

    res = compute_metrics(canonical, transcript, predicted)
    print(f"{'score':>10s}: {res['score']:.4f}")
    for k in ("f1", "der", "per", "precision", "recall"):
        print(f"{k:>10s}: {res[k]:.4f}")


if __name__ == "__main__":
    main()
