"""MDD Challenge 2025 — phoneme-level scoring.

Score = 0.5 * F1 + 0.4 * (1 - DER) + 0.1 * (1 - PER)

Implementation mirrors the officially validated compute_metrics used in
mdd-combined-methods.ipynb (baseline predict=canonical -> 0.497, oracle
predict=transcript -> 1.000). Keep this file byte-identical in semantics.

Usage:
    python3 scripts/metrics.py --baseline     # sanity: predict = canonical
    python3 scripts/metrics.py --oracle       # sanity: predict = transcript
    python3 scripts/metrics.py ref.csv pred.csv   # score any file pair
"""

from __future__ import annotations

import argparse
import csv
from typing import List, Sequence


def _nw(s1: Sequence[str], s2: Sequence[str]):
    """Needleman-Wunsch global alignment (GAP=-1, MATCH=1, MIS=-1)."""
    GAP, MATCH, MIS = -1, 1, -1
    n, m = len(s1), len(s2)
    M = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        M[i][0] = GAP * i
    for j in range(n + 1):
        M[0][j] = GAP * j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            s = MATCH if s1[j - 1] == s2[i - 1] else (
                GAP if (s1[j - 1] == "<eps>" or s2[i - 1] == "<eps>") else MIS)
            M[i][j] = max(M[i - 1][j - 1] + s, M[i - 1][j] + GAP, M[i][j - 1] + GAP)
    a1, a2, i, j = [], [], m, n
    while i > 0 and j > 0:
        s = MATCH if s1[j - 1] == s2[i - 1] else (
            GAP if (s1[j - 1] == "<eps>" or s2[i - 1] == "<eps>") else MIS)
        if M[i][j] == M[i - 1][j - 1] + s:
            a1.append(s1[j - 1]); a2.append(s2[i - 1]); i -= 1; j -= 1
        elif M[i][j] == M[i][j - 1] + GAP:
            a1.append(s1[j - 1]); a2.append("<eps>"); j -= 1
        else:
            a1.append("<eps>"); a2.append(s2[i - 1]); i -= 1
    while j > 0:
        a1.append(s1[j - 1]); a2.append("<eps>"); j -= 1
    while i > 0:
        a1.append("<eps>"); a2.append(s2[i - 1]); i -= 1
    return list(reversed(a1)), list(reversed(a2))


def _ops(a1: Sequence[str], a2: Sequence[str]) -> List[str]:
    return ["D" if r != "<eps>" and h == "<eps>" else
            "I" if r == "<eps>" and h != "<eps>" else
            "C" if r == h else "S"
            for r, h in zip(a1, a2)]


def _align(str1: str, str2: str):
    s1 = [t for t in str1.replace("*", "").split() if t]
    s2 = [t for t in str2.replace("*", "").split() if t]
    a1, a2 = _nw(s1, s2)
    return a1, a2, _ops(a1, a2)


def compute_metrics(canonical_list: List[str], transcript_list: List[str],
                    predict_list: List[str]) -> dict:
    """Score = 0.5*F1 + 0.4*(1-DER) + 0.1*(1-PER) — theo đúng tiêu chí challenge."""
    cor_cor = cor_nocor = 0
    sub_sub = sub_sub1 = sub_nosub = 0
    ins_ins = ins_ins1 = ins_noins = 0
    del_del = del_del1 = del_nodel = 0
    per_sub = per_del = per_ins = per_ref = 0

    for ref, human, pred in zip(canonical_list, transcript_list, predict_list):
        rh_a1, rh_a2, op_rh = _align(ref, human)
        ho_a1, ho_a2, op_ho = _align(human, pred)
        ro_a1, ro_a2, op_ro = _align(ref, pred)

        per_sub += op_ho.count("S")
        per_del += op_ho.count("D")
        per_ins += op_ho.count("I")
        per_ref += sum(1 for o in op_ho if o in ("S", "D", "C"))

        ri = 0
        for i, (r, o1) in enumerate(zip(rh_a1, op_rh)):
            if r == "<eps>":
                continue
            while ri < len(ro_a1) and ro_a1[ri] == "<eps>":
                ri += 1
            if ri < len(ro_a1) and r == ro_a1[ri]:
                o2 = op_ro[ri]
                if o1 == "D":
                    if o2 == "D":
                        del_del += 1
                    elif o2 != "C":
                        del_del1 += 1
                    else:
                        del_nodel += 1
                ri += 1

        hi = 0
        for i, (h, o1) in enumerate(zip(rh_a2, op_rh)):
            if h == "<eps>":
                continue
            while hi < len(ho_a1) and ho_a1[hi] == "<eps>":
                hi += 1
            if hi < len(ho_a1) and h == ho_a1[hi]:
                o2 = op_ho[hi]
                pred_ph = ho_a2[hi] if hi < len(ho_a2) else "<eps>"
                ref_ph = rh_a1[i] if i < len(rh_a1) else "<eps>"
                if o1 == "C":
                    if o2 == "C":
                        cor_cor += 1
                    else:
                        cor_nocor += 1
                elif o1 == "S":
                    if o2 == "C":
                        sub_sub += 1
                    elif pred_ph != ref_ph:
                        sub_sub1 += 1
                    else:
                        sub_nosub += 1
                elif o1 == "I":
                    if o2 == "C":
                        ins_ins += 1
                    elif o2 != "D":
                        ins_ins1 += 1
                    else:
                        ins_noins += 1
                hi += 1

    TR = sub_sub + sub_sub1 + del_del + del_del1 + ins_ins + ins_ins1
    FR = cor_nocor
    FA = sub_nosub + ins_noins + del_nodel
    DE = sub_sub1 + del_del1 + ins_ins1
    prec = TR / (TR + FR) if (TR + FR) > 0 else 0.0
    rec = TR / (TR + FA) if (TR + FA) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    der = DE / TR if TR > 0 else 0.0
    per = (per_sub + per_del + per_ins) / per_ref if per_ref > 0 else 0.0
    return {"score": 0.5 * f1 + 0.4 * (1 - der) + 0.1 * (1 - per),
            "f1": f1, "der": der, "per": per,
            "precision": prec, "recall": rec}


def _load_csv(path: str, *cols: str) -> List[str]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [[r[c].strip() for r in rows] for c in cols]


def main() -> None:
    ap = argparse.ArgumentParser(description="MDD Challenge 2025 phoneme-level scoring")
    ap.add_argument("files", nargs="*", help="[ref.csv pred.csv] or none for sanity demos")
    ap.add_argument("--baseline", action="store_true", help="predict = canonical sanity check")
    ap.add_argument("--oracle", action="store_true", help="predict = transcript sanity check")
    ap.add_argument("--silent", action="store_true", help="print only the score")
    args = ap.parse_args()

    if len(args.files) == 2:
        ref, pred = args.files
        canonical, transcript = _load_csv(ref, "canonical", "transcript")
        predicted = _load_csv(pred, "predict")[0]
        if len(predicted) != len(canonical):
            raise SystemExit(f"row count mismatch: {len(canonical)} vs {len(predicted)}")
    else:
        ap.error("provide ref.csv pred.csv (or use --baseline/--oracle on public_test_phones.csv)")

    res = compute_metrics(canonical, transcript, predicted)
    if args.silent:
        print(f"{res['score']:.4f}")
    else:
        for k, v in res.items():
            print(f"  {k:10s}: {v:.4f}")


if __name__ == "__main__":
    main()
