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

Kaggle run Dec 26 (269 min in all). Strict chosen selection left 250 pairs (154 natural, 96 scale), 1 epoch,
32 optimizer steps in 217 min; loss .839 -> .747, reward accuracy .52 -> .85.

| | base | DPO v1 | DPO v2 |
|---|---|---|---|
| EM (150 q) | .347 | .213 | .307 |
| F1 | .447 | .297 | .388 |
| arithmetic EM (64 q) | .297 | .125 | .219 |
| span EM (63 q) | .349 | .238 | .333 |
| multi-span EM (20 q) | .45 | .40 | .45 |
| scale-only errors | 12 | 28 | 18 |
| wrong->right / right->wrong | - | 10 / 30 | 8 / 14 |
| exact McNemar p | - | .0022 | .29 |
| mean output tokens | 144.5 | 70.4 | 121.4 |

The fixes cut the drop from 13.3 to 4.0 points, and the v2 change against the base is not significant. DPO still did
not improve the model. The remaining loss is mostly on arithmetic questions, and scale-only errors are still above
the base (18 vs 12).

## What this says and what comes next

- With 250 to 281 self-sampled pairs and a sample accuracy of about 21%, preference data from a 3B model's own
  answers is thin and noisy; the first run showed that one scorer choice can flip what the pairs teach.
- The SFT term kept more of the reasoning (121 vs 70 tokens) and most of the accuracy, but not all of it.
- Not tried yet, in order: more pairs from the train split, a reward on the final number (GRPO-style) instead of
  pairwise preference, and checking whether the arithmetic loss comes from shorter reasoning.

## Run 3 (Dec 27-28): plan fixed before running

Chris chose one more run before submitting, by Dec 31. Everything below was written before any run 3 result.

- Data: the 250 v1 dev questions plus new questions from the TAT-DQA train split (no train document is a test
  document; the v1 pool is excluded), sampled k=4 on both GPUs for about 4 hours. Strict chosen rule from run 2.
- Step 1, SFT: LoRA fine-tuning on the model's own correct answers (rejection sampling, one per question),
  1 epoch, lr 1e-4.
- Step 2, DPO from the SFT adapter: reference = the SFT model (log-probs stored once before training), at most
  500 pairs (about twice run 2), NLL weight 0.5, lr 1e-5, 1 epoch.
- Selection: a 60-question dev set whose documents are in neither the test sample nor any pool. Whichever of SFT
  and SFT+DPO has the higher EM there is the headline (a tie goes to SFT). Test EM for base, SFT and SFT+DPO is
  reported either way, with McNemar tests against the base. No setting is changed after seeing a test number.
- Scripts: `scripts/kaggle_dpo_v3a_driver.py` (sampling, SFT, reference log-probs), `scripts/kaggle_dpo_v3b_driver.py`
  (DPO, evaluation), `scripts/ref_logps.py`; CPU tests `tests/dpo_cpu_test.py`, `tests/kaggle_v3_driver_test.py`.

## Run 3 results (Dec 27-28)

Run on free Kaggle T4 x2: part A (sampling, SFT, reference log-probs) about 7.5 hours, part B (DPO, evaluation,
selection) about 5.5 hours.

- Data: 900 new train-split questions (13,251 eligible, test documents excluded) plus the v1 dev pool, 827 questions
  sampled k=4 within the time limit. Sample EM 0.233; 340 questions had a strictly correct answer, 306 had both a
  correct and a wrong answer. Pairs: 533 natural + 340 scale; the first 500 were used for DPO.
- SFT: 340 own correct answers, 43 steps, 100 minutes, NLL 0.253 -> 0.243.
- DPO from SFT (reference = SFT): 63 steps, 278 minutes, loss 0.774 -> 0.694, reward accuracy 0.78 -> 0.81,
  final margin 0.23.

Test sample (150 questions, condition C, page image):

| | base | SFT | SFT+DPO |
|---|---|---|---|
| EM | .347 | .353 | .373 |
| F1 | .447 | .439 | .457 |
| arithmetic EM | .297 | .266 | .328 |
| span EM | .349 | .349 | .397 |
| multi-span EM | .45 | .60 | .40 |
| count EM | .667 | .667 | .667 |
| scale-only errors | 12 | 15 | 13 |
| parse rate | .993 | .993 | 1.0 |
| mean output tokens | 144.5 | 132.2 | 115.0 |

McNemar (exact): base -> SFT 16 wrong->right / 15 right->wrong, p = 1.0; base -> SFT+DPO 18 / 14, p = .60;
SFT -> SFT+DPO 14 / 11, p = .69.

Selection by the rule fixed before running: SFT+DPO, select-set EM .528 vs SFT .389 (F1 .655 vs .548).

Deviation from the plan: the selection set has 36 questions, not 60. After excluding the test documents and every
document in both pools, only 36 dev questions were left (14 span, 15 arithmetic, 7 multi-span). The rule itself was
applied as written. On a set this small one question is 2.8 points, and the gap between select EM (.528) and test
EM (.373) shows how much a small selection set overstates the picked model.

What this says: for the first time training did not fall below the base. SFT+DPO is +2.7 EM points and +3.1 points
on arithmetic, with shorter outputs, but the difference is not significant, so the honest claim is "no harm, a
possible small gain", not an improvement. Next, in order: a reward on the final number (GRPO-style) and a larger,
cleaner selection set.
