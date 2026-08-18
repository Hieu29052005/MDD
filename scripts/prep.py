"""MDD Challenge 2025 — data preparation.

Loads the three datasets, builds the phoneme vocab (+<pad>), assigns a
speaker id from the filename, produces a speaker-stratified 90/10 train/dev
split, runs sanity checks, and saves the artifacts the Kaggle notebook needs.

Vocab is built from ALL labeled strings (train + public canonical/transcript +
private canonical): 122 phonemes = 121 seen in train + ``uə-2`` which only
appears in the public/private test sets. Every test token must be mappable.

Speaker regexes (verified against the actual data):
  children  :  ``^[A-Za-z]+_[0-9]+_[A-Za-z]+_S[0-9]+_`` or ``^[A-Za-z]+_[A-Za-z]+_[0-9]+_S[0-9]+_``
  adults    :  word-prefix of the utterance (e.g. ``bia-dat``, ``nang-giai``)

Usage:
    python3 scripts/prep.py \
        --train     MDD-Challenge-2025-training-set/metadata/train_phones.csv \
        --public    MDD-Challenge-2025-public-test/metadata/public_test_phones.csv \
        --private   MDD-Challenge-2025-private-test/metadata/private_test_submission.csv \
        --out       mdd_data
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter
from typing import Dict, List

import numpy as np

PAD = "<pad>"

# --- speaker regexes (ordered: children first, then adults) ---
CHILD_PATTERNS = [
    re.compile(r"^([A-Za-z]+_\d+_[A-Za-z]+_S\d+)_"),
    re.compile(r"^([A-Za-z]+_[A-Za-z]+_\d+_S\d+)_"),
]
ADULT_PATTERN = re.compile(r"^([A-Za-z][A-Za-z-]*[A-Za-z])_")


def speaker_of(filename: str) -> str:
    base = os.path.basename(filename).rsplit(".", 1)[0]
    for pat in CHILD_PATTERNS:
        m = pat.match(base)
        if m:
            return m.group(1)
    m = ADULT_PATTERN.match(base)
    return m.group(1) if m else base


def is_adult_speaker(speaker: str) -> bool:
    """Adults are named like ``tuyen`` / ``di-dua`` (letters/hyphens only);
    children always carry a ``_S<num>`` school-id segment."""
    return bool(re.match(r"^[A-Za-z]+(-[A-Za-z]+)*$", speaker))


def load_phones(path: str) -> List[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({"id": r["id"].strip(), "path": r["path"].strip(),
                         "canonical": r["canonical"].strip(),
                         "transcript": r["transcript"].strip()})
    return rows


def load_private(path: str) -> List[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({"id": r["id"].strip(), "path": r["path"].strip(),
                         "canonical": r["canonical"].strip()})
    return rows


def tokens_of(phoneme_str: str) -> List[str]:
    return [t for t in phoneme_str.replace("*", "").split() if t]


def build_vocab(*phoneme_strs: str) -> List[str]:
    counter: Counter = Counter()
    for s in phoneme_strs:
        counter.update(tokens_of(s))
    return [PAD] + sorted(counter)


def speaker_stratified_split(rows: List[dict], val_frac: float = 0.1, seed: int = 42):
    """90/10 split by speaker so no speaker appears in both sets."""
    by_spk: Dict[str, List[int]] = {}
    for i, r in enumerate(rows):
        by_spk.setdefault(speaker_of(r["path"]), []).append(i)
    spks = sorted(by_spk)
    rng = np.random.RandomState(seed)
    rng.shuffle(spks)

    total = len(rows)
    n_val = round(total * val_frac)
    val_idx: List[int] = []
    train_idx: List[int] = []
    val_n = 0
    for spk in spks:
        idxs = by_spk[spk]
        if val_n < n_val and val_n + len(idxs) <= n_val:
            val_idx.extend(idxs)
            val_n += len(idxs)
        else:
            train_idx.extend(idxs)
    # fallback: if greedy left <n_val, top-up with whole speakers
    while val_n < n_val:
        spk = spks.pop(0)
        if by_spk[spk][0] in train_idx:
            for i in by_spk[spk]:
                train_idx.remove(i)
            val_idx.extend(by_spk[spk])
            val_n += len(by_spk[spk])
    return train_idx, val_idx


def write_csv(path: str, rows: List[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="MDD data preparation")
    ap.add_argument("--train", required=True)
    ap.add_argument("--public", required=True)
    ap.add_argument("--private", required=True)
    ap.add_argument("--out", default="mdd_data")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    train = load_phones(args.train)
    public = load_phones(args.public)
    private = load_private(args.private)
    print(f"train={len(train)} public={len(public)} private={len(private)}")

    # --- vocab from every labeled phoneme string ---
    all_ph = [r["canonical"] for r in train + public + private]
    all_ph += [r["transcript"] for r in train + public]
    vocab = build_vocab(*all_ph)
    assert len(vocab) == 123 and vocab[0] == PAD, \
        f"expected 122 phonemes + <pad>, got {len(vocab) - 1} phonemes"
    assert "uə-2" in vocab, "test-only phoneme uə-2 must be in vocab"
    with open(os.path.join(args.out, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump({t: i for i, t in enumerate(vocab)}, f, ensure_ascii=False, indent=1)
    print(f"vocab: {len(vocab)} tokens (pad + {len(vocab) - 1} phonemes)")

    # --- speaker stats ---
    spk_n = Counter(speaker_of(r["path"]) for r in train)
    adult_spks = [s for s in spk_n if is_adult_speaker(s)]
    adult_samples = sum(spk_n[s] for s in adult_spks)
    print(f"train speakers={len(spk_n)} (adult speakers={len(adult_spks)}, "
          f"adult samples={adult_samples})")

    # --- speaker-stratified train/dev split ---
    train_idx, val_idx = speaker_stratified_split(train, args.val_frac, args.seed)
    train_spk = {speaker_of(train[i]["path"]) for i in train_idx}
    val_spk = {speaker_of(train[i]["path"]) for i in val_idx}
    assert train_spk.isdisjoint(val_spk), "speaker leak between train/dev!"
    train_rows = [train[i] for i in train_idx]
    val_rows = [train[i] for i in val_idx]
    print(f"split: train={len(train_rows)} dev={len(val_rows)} (no shared speakers)")

    # --- sanity checks ---
    train_ids = {r["id"] for r in train}
    pub_ids = {r["id"] for r in public}
    priv_ids = {r["id"] for r in private}
    assert train_ids.isdisjoint(pub_ids) and train_ids.isdisjoint(priv_ids), "duplicate ids across sets"
    assert len(public) == 718, "public_test_phones.csv should have 718 rows"
    assert len(private) == 856, "private should have 856 rows"
    pub_canon = {r["canonical"] for r in public}
    overlap = sum(1 for r in private if r["canonical"] in pub_canon)
    print(f"private samples with canonical seen in public: {overlap}/856")

    dup_priv = [c for c, n in Counter(r["canonical"] for r in private).items() if n > 1]
    print(f"private distinct canonical sequences: {len(Counter(r['canonical'] for r in private))} (dups={len(dup_priv)})")

    # --- save artifacts ---
    write_csv(os.path.join(args.out, "train_phones.csv"), train_rows)
    write_csv(os.path.join(args.out, "dev_phones.csv"), val_rows)
    write_csv(os.path.join(args.out, "public_phones.csv"), public)
    write_csv(os.path.join(args.out, "private_phones.csv"), private)
    with open(os.path.join(args.out, "data_manifest.json"), "w", encoding="utf-8") as f:
        json.dump({
            "train": len(train_rows), "dev": len(val_rows),
            "public": len(public), "private": len(private),
            "vocab_size": len(vocab), "seed": args.seed,
            "private_public_canonical_overlap": overlap,
        }, f, indent=1)
    print(f"\nartifacts written to {args.out}/")


if __name__ == "__main__":
    main()
