# MDD Challenge 2025 — LingWav2Vec2 Pipeline

Mispronunciation Detection & Diagnosis (Vietnamese, phoneme-level) using
**LingWav2Vec2** — the top-1 model of the VLSP 2023 VMD challenge, which ran on
the exact `VMD-VLSP23` corpus this competition uses.

**Metric** (phoneme-level): `Score = 0.5*F1 + 0.4*(1-DER) + 0.1*(1-PER)`
- Baseline (predict = canonical) = **0.497**
- Oracle (predict = transcript) = **1.000**
- Target ≈ **0.65–0.72**

---

## Repository layout

```
MDD Challenge/
├── PLAN.md                      # full plan (Vietnamese): recipe, roadmap, strategy
├── mdd_pipeline_v2.ipynb        # self-contained Kaggle notebook (the pipeline)
├── scripts/
│   ├── metrics.py               # challenge metric, validated locally
│   ├── prep.py                  # CSV loading, vocab, speaker split, sanity checks
│   └── eval_submission.py       # score any results.csv against a labeled reference
└── README.md                    # this file
```

## Local scripts

```bash
# sanity checks for the metric (baseline 0.497, oracle 1.000)
python3 scripts/metrics.py --ref  MDD-Challenge-2025-public-test/metadata/public_test_phones.csv \
                           --pred <prediction.csv>            # or use --baseline / --oracle

# build vocab + speaker-stratified train/dev split + artifacts
python3 scripts/prep.py \
    --train   MDD-Challenge-2025-training-set/metadata/train_phones.csv \
    --public  MDD-Challenge-2025-public-test/metadata/public_test_phones.csv \
    --private MDD-Challenge-2025-private-test/metadata/private_test_submission.csv \
    --out     mdd_data

# score a submission
python3 scripts/eval_submission.py --ref <labeled_ref.csv> --pred <results.csv> --by-id
```

## How to run the Kaggle notebook

1. Upload the three competition datasets to Kaggle and set their slugs in the
   **Config** cell (`SLUGS` in `mdd_pipeline_v2.ipynb`).
2. Run the notebook top to bottom once to smoke-test (subset epochs / small subset).
3. Train each backbone by setting `BACKBONE` to one of:
   - `vietnamese-250h` → `nguyenvulebinh/wav2vec2-base-vietnamese-250h`
   - `wav2vec2-base-100h` → `facebook/wav2vec2-base-100h`
   - `hubert-base-ls960` → `facebook/hubert-base-ls960`
   then re-running the **Training** cell. Checkpoints land in `/kaggle/working/ckpts/`
   (`<BACKBONE>_best.pt` + `<BACKBONE>_last.pt`) — download/keep these between sessions.
4. Re-run the **Inference** cell for each backbone (saves `predictions_<b>_<split>.csv`
   and, with `CACHE_LOGITS=True`, `logits_<b>_<split>.pt` for the frame-level ensemble).
5. Run the **Ensemble** cell (softmax-frame-averaging over cached logits; falls back to
   token-level majority vote over the prediction CSVs).
6. Run the **Submission** cell → `results.csv` (`id, path, predict`, 856 rows, private
   order) → zip → upload to AIHub.

### Increasing the score (final round)

- `TRAIN_MODE = "train+public"` then `"train+public+pseudo"` and re-train.
- Set `OVERSAMPLE_ADULT = 3.0` (private test ≈ 60% adult speakers, train has only 137).
- Enable `USE_TONAL = True` for the 7-class tonal head variant.
- Add more ensemble members (Focal CTC on/off, `N_LAYER` 2/3/4) — the ensemble cell
  averages whatever `logits_<backbone>_private.pt` files exist.

## Key technical choices

- **LingWav2Vec2** (Interspeech 2024, MIT): canonical phoneme IDs attend to the audio
  frames via `LinguisticBlock`s (CrossAttn + RMSNorm + SwiGLU FFN); CTC over a 122-class
  phoneme vocab (121 phonemes + `<pad>`; the test sets add `uə-2`, so vocab is built from
  all labeled data).
- **Non-freezed CNN** (reference ablation: freezing is suboptimal).
- **Focal CTC** (α=0.99, γ=2) to counter the rare-error imbalance.
- **SpecAugment** `mask_time_prob=0.075, mask_time_length=10, mask_feature_prob=0.012,
  mask_feature_length=64` (best PER 0.0908 in the reference).
- lr 2e-5, warmup 10% + cosine, AdamW(β=0.9/0.98), fp16 AMP, batch 8 ×2 GPUs
  (DataParallel), early stop by dev **challenge score**.
- **Speaker-stratified** 90/10 dev split (no speaker overlap) via filename regex.
- Speed perturbation uniform(0.9, 1.1) at train; TTA at 0.95/1.0/1.05 at inference.

## Citation

> Thinh Nguyen, Thanh Tran. *LingWav2Vec2: Linguistic-augmented wav2vec 2.0 for
> Vietnamese Mispronunciation Detection.* INTERSPEECH 2024.
> https://github.com/tuanio/ling-wav2vec2 (MIT license)

Pretrained backbones:
- `facebook/wav2vec2-base-100h`
- `nguyenvulebinh/wav2vec2-base-vietnamese-250h`
- `facebook/hubert-base-ls960`
