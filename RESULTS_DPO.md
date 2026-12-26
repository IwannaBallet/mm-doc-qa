# Stage 3: LoRA DPO on page-image QA (small version)

Model Qwen2.5-VL-3B-Instruct, condition C (page image only), 4-bit NF4 + LoRA r16 on the language model.
Free Kaggle T4 x2. Same 150 TAT-DQA test questions as stage 1; preference data comes from dev questions whose
documents are not among the test documents (924 eligible, pool of 400, 250 sampled at k=4 within the time budget).

## Run 1 (Dec 25-26): DPO made the model worse

| | base | DPO v1 |
|---|---|---|
| EM (150 q) | .347 | .213 |
| F1 | .447 | .297 |
| arithmetic EM (64 q) | .297 | .125 |
| span EM (63 q) | .349 | .238 |
| scale-only errors | 12 | 28 |
| answers that leave `scale` empty when the gold has one (of 83) | 16 | 74 |
| answers that are bare JSON, no reasoning (of 150) | 21 | 93 |
| mean output tokens | 144.5 | 70.4 |

Flips: 10 wrong->right, 30 right->wrong; exact McNemar p = .0022. Training: 281 pairs (175 natural, 106 scale),
1 epoch, 36 optimizer steps in 234 min; DPO loss .683 -> .595, reward accuracy .59 -> .75. The model learned the
preference data well, so the data taught the wrong thing.

### Why (checked on the saved pairs and outputs, `scripts/analyze_dpo_failure.py`)

1. **Chosen answers with an empty scale field.** Chosen answers were picked with the lenient scorer, which accepts
   the unit inside the answer text ("1,169 million" + `"scale": ""`). At least 43 of 281 chosen answers (25 natural, 18 scale) had a scale field that
   differs from the gold. For those, the scale pairs put a filled `scale` field on the rejected side
   (e.g. `""` vs `"thousand"`, `""` vs `"billion"`), so DPO learned "an empty scale is preferred".
   After training, 74 of 83 answers with a gold scale left the field empty.
2. **Reasoning was cut.** Plain DPO on summed log-probabilities lowered both chosen and rejected likelihoods and the
   model drifted to short bare-JSON answers (93 of 150, 21 before). Natural chosen answers were also a little
   shorter than rejected ones (mean 59.6 vs 68.9 words). Arithmetic questions lost the most (.297 -> .125).
   This second cause is the likely mechanism; it was not isolated by an ablation.

## Run 2 (Dec 26): fixes

Same samples and baseline as run 1 (no new sampling), so the comparison is like for like.

- `--strict-chosen`: a chosen answer must also carry the gold scale in its `scale` field.
- `--sft-weight 0.5`: RPO-style term, mean token NLL of the chosen answer added to the DPO loss, to keep the
  reasoning format.
- learning rate 1e-5 (was 2e-5).

Results: pending (Kaggle run started Dec 26).
