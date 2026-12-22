# Final-week experiments: where we are, why SVReg failed, what to run

Written 2026-12-16 on branch `exp-final` (from `svreg`, with `two-scale-lieaug`, `large-lieaug` and
`add-score-py` merged). Numbers come from wandb `preventing-collapse/experiment`; run ids are given
so each can be checked. Nothing on this branch has run on a GPU yet.

## 1. Where we are

30-epoch runs, last epoch. PR = participation ratio of the validation embeddings (1 = one direction).
"Clip" rows are one vector per sample, the mean of the feature map: this is what the probes read.

> **Note added 2026-12-21: the probe columns of the first five rows are test-split numbers.** The probe
> runs `vr1pn2bv`, `zamiw01d`, `a2bklkox`, `5qh12piz` and `tdd4txr9` (2026-12-11 and 12-12; also
> `db5ifs0v` of 2026-12-10, which is not in the table) ran from commits that do not contain `ec2ef79`,
> the commit that gave the probe its validation-only mode. That code fits on train, selects on valid
> and reports on the test files. Checked in wandb: `git merge-base --is-ancestor ec2ef79 <run commit>`
> fails for all six, their configs have no `probe.report_split` and count 1,924 test windows
> (development-mode probes record `report_split: valid-half` and 888 windows). The numbers are kept
> here as a record; they must not be used to select a criterion, a checkpoint or a hyperparameter.
> Point 2 below ("Two-scale is the best criterion so far") was written from this table. The later
> comparisons, including those of the shipped encoders (`artifacts/README.md`), use development-mode
> probes and `score.py` on the validation split. The raw-statistics row is a development-mode number.

| Criterion | Train run | Token PR | Clip PR | Clip std | Pred. loss | Ridge R² α / ζ | kNN R² α / ζ | Probe run |
|---|---|---|---|---|---|---|---|---|
| VICReg | `3e93aaia` (curves: `miluvtza`) | 126 of 128 | 1.3 | 0.04 | 0.065 | 0.887 / 0.523 | 0.873 / 0.425 | `vr1pn2bv` |
| SIGReg on clip vectors | `s3anykzf` | 2.7 | 2.6 | 0.64 | 0.052 | 0.931 / 0.607 | 0.890 / 0.286 | `zamiw01d` |
| Two-scale (VICReg + clip SIGReg) | `w57gsipo` | 124 | 7.0 | 0.25 | 0.308 | 0.927 / 0.683 | 0.938 / 0.592 | `a2bklkox` |
| Two-scale + Lie augmentation | `vi0yw3fb` | 124 | 7.1 | 0.25 | 0.320 | 0.919 / 0.690 | 0.936 / 0.667 | `5qh12piz` |
| Spectral var5-spec5, 1.5x width, Lie aug. | `lnxmfqab` | 29 of 192 | 1.7 | 0.15 | 0.012 | 0.886 / 0.673 | 0.522 / 0.412 | `tdd4txr9` |
| Raw input statistics, no encoder | | | | | | 0.987 / 0.813 | 0.972 / 0.799 | in every probe run |

Probe columns use mean pooling. The raw-statistics row is from the development-mode probes of
issue #4 (1 minus the normalised MSE). The other probe runs were made with the probe of `main`:
their configs have no `probe.final` key. (Corrected 2026-12-21: this paragraph said the split could
not be told from wandb. It can: these five runs reported on the test split, see the note above the
table.) Before these rows go into the report, re-probe the five encoders in
development mode (`hpc/submit_final.sh probe RUN`) so that every row uses one split.

What the table and the curves say:

1. **VICReg keeps the positions diverse and lets the clip vector collapse.** Token PR is 126 of 128,
   clip PR is 1.3. Over training the clip PR falls from 106 (epoch 0) to 18 (epoch 2), 2.6 (epoch 9)
   and 1.3 (epoch 29), while the prediction loss falls from 2.05 to 0.065 (`miluvtza`).
2. **Two-scale is the best criterion so far** on both probes, and the only one with a clip PR above 3.
   Its clip PR rises to 7.0 by epoch 21 and stays there; its prediction loss is still falling slowly
   at the end (0.336 at epoch 21, 0.308 at epoch 29).
3. **Lie augmentation changes kNN on ζ (0.592 to 0.667) and little else.** One seed each.
4. **No encoder beats per-channel statistics of the raw input on ζ.** This is the number to beat.
5. **A 30-epoch run is 1,020 optimizer updates.** Batch 8 is accumulated to 256, so an epoch is 34
   updates. "More epochs" and "smaller global batch" are two ways to buy updates; only the first
   costs compute.

## 2. Why SVReg did not work

All ten 6-epoch SVReg screens met their variance floor and collapsed in rank (issue #4): token
RankMe 5 to 19 of 128, clip PR 1.0 to 1.8, with a mean projected std of 1.0 to 3.8.

**The floor was satisfied without rank.** The term averages `max(0, 1 - std_u)^2` over random unit
directions `u`. The variance along a random direction in `d` dimensions is close to `trace(Σ) / d`
for almost every `u`, whatever the spectrum of Σ. An encoder that puts a variance of `d` on a few
directions passes nearly every random check. The test
`test_few_large_directions_pass_random_slices_but_not_principal_directions` reproduces this: rank 2 in
16 dimensions at scale 40 gives a random-direction penalty below 0.02. Coordinate axes do not fix
it, because the axes can all be copies of one direction (the axes runs ended at lower rank).

**The clip-level estimate had 8 rows.** `level=pooled` takes the std over the clips of one
micro-batch, and the batch is 8. Eight rows span at most 7 directions of 128, so no clip-level term
computed this way can ask for more than rank 7. Gradient accumulation averages gradients, not
statistics.

**Nothing bounded the scale.** The JEPA here has no normalisation of the embedding and no
stop-gradient: growing a few directions is cheap for the prediction loss once those directions are
predictable.

I do not know what the other teams' SVReg set-up is. The three points above are where ours differs
from the settings in which a sliced floor is usually reported to work (a low-dimensional latent, a
large batch, or a normalised embedding); which of them matters here is what the screens below test.

**What changed in `preventing_collapse/svreg.py`:**

- `directions: eig` puts the floor on the principal directions of the sample itself, all
  `min(N - 1, C)` of them. The floor then holds for every singular value, so it cannot be met with
  fewer dimensions. Gradients go through the projections, the directions are detached.
- `vicreg_std_coeff`, `vicreg_cov_coeff` add upstream's VICReg terms on the positions. With
  `level=pooled` this is the two-scale layout with SVReg in the place of SIGReg at the clip level.
- `pooled_stats: meanstd` regularizes the mean-and-std clip vector.
- `configs/train_activematter_svreg_clip.yaml` uses 32 clips per micro-batch (8 accumulation steps,
  same number of updates) and a clip floor of 0.5, not 1.0: token variance is the variance of the
  clip means plus the variance inside a clip, and a floor of 1.0 asks for all of it to lie between
  clips. The value 0.5 and the weight 40 are reasoned, not tuned.

## 3. What is new on this branch

| Id (`hpc/submit_final.sh list`) | What it is | Where |
|---|---|---|
| `svreg-clip` | VICReg on positions + SVReg (principal directions) on clip means, batch 32 | `svreg.py`, `train_activematter_svreg_clip.yaml` |
| `svreg-clip-rand` | Same with random directions: separates "eig" from "VICReg + batch 32" | override |
| `svreg-tok-eig` | SVReg alone, principal directions on positions | override |
| `infonce-pool` | InfoNCE between predicted and target clip vectors, 31 negatives | `losses.py`, `train_activematter_infonce.yaml` |
| `aninfonce-pool` | AnInfoNCE (arXiv 2407.00143, Eq. 3): learned diagonal metric Λ | same, `anisotropic=true` |
| `infonce-tok` | InfoNCE over positions (1,568 candidates per micro-batch) | override |
| `barlow` | Barlow Twins cross-correlation of predictions and targets, over positions | `losses.py`, `train_activematter_barlow.yaml` |
| `byol` | No term; target from a moving average of the encoder, no gradient | `losses.py`, `ema.py`, `train_activematter_byol.yaml` |
| `twoscale-b32` | Two-scale with 32 clips per micro-batch | override |
| `twoscale-lie-b32` | The same with Lie augmentation | `train_activematter_conjoint.yaml` at reference width |
| `conjoint` | Two-scale + Lie augmentation + 1.5x width + batch 32 | `train_activematter_conjoint.yaml` |
| `twoscale-u4` | Two-scale with a global batch of 64: 4,080 updates in 30 epochs, learning rate unchanged | override |

Notes on the three literature criteria:

- **AnInfoNCE.** The paper gives no parametrisation of Λ. Here `Λ_d = exp(θ_d) / (2τ)` with θ = 0 at
  the start, which makes Eq. 3 equal to InfoNCE at temperature τ on unit vectors, so the two runs
  start from the same loss. Λ is trained with the model (it is stored on the predictor). The paper's
  theory is about augmentations of one input; here the positive is the next frames, so its
  identifiability result is not claimed for this setting.
- **Barlow Twins** is invariant to the scale of each dimension and the prediction loss falls when
  embeddings shrink. Nothing in it holds the scale up; `bt_std` is logged for this reason.
- **BYOL** changes the architecture (a second, moving-average encoder for the target; it has no
  gradient and no parameters of its own to train). The model is still an encoder and a predictor
  trained by prediction in embedding space. The probe reads the online encoder. With 1,020 updates
  the moving-average rate starts at 0.99, not BYOL's 0.996.

## 4. Why batch 32 is in the plan

Two-scale's clip PR stopped at 7.0 and 7.1 in both runs. Its clip-level SIGReg is computed on 8
clips, which span at most 7 directions. This may be a coincidence; `twoscale-b32` tests it for the
price of one run. Memory at batch 8 is 12.3 GB (reference width) and 18.5 GB (1.5x width), so batch
32 needs about 49 GB and 74 GB: it fits the H200 (140 GB) and not the A100 (40 GB).

One confound: two-scale multiplies its clip statistic by the number of clips (`clip_scale_by_n`, as
in LeJEPA), so at batch 32 the clip term also weighs four times as much. If `twoscale-b32` differs
from `twoscale`, a batch-8 run with `train.clip_coeff=4` separates the two explanations.

## 5. What to run, in this order

Measured on the H200 at batch 8, reference width: 0.30 s per step, 6 epochs in 0.85 h, 30 epochs in
4.3 h, a development probe in 0.2 to 0.35 h. 1.5x width was 1.7 times slower on the A100.

| Step | Command | Runs | GPU-hours | Decides |
|---|---|---|---|---|
| 0 | `hpc/submit_final.sh probe $USER-vicreg-s0 1 3 5 9 15 29` | 6 probes | 2 | Whether probe error follows the falling clip PR, i.e. whether VICReg peaks before epoch 30. No training. |
| 1 | `hpc/submit_final.sh smoke new` | 9 x 200 steps | 1 | That every new code path runs on the GPU and fits in memory. |
| 2 | `hpc/submit_final.sh screen s1 twoscale` | 10 x 6 epochs | 9 + 3 for probes | Which of the new criteria are alive. |
| 3 | `hpc/submit_final.sh full twoscale-b32`, `full twoscale-lie-b32`, `full conjoint`, and `full ID` for at most two survivors of step 2 | 5 x 30 epochs | 25 + 2 | The conjoint result and the batch-size question. |
| 4 | `hpc/submit_final.sh long ID` for the best of step 3, and `full twoscale-u4` | 1 x 60 epochs, 1 x 30 | 9 to 15, + 4 | Whether more updates help, bought with epochs or with a smaller global batch. |

About 55 to 60 GPU-hours in total. Steps 0, 1 and 2 can be queued together; the three named runs of
step 3 do not depend on step 2 and can be queued with them if the queue is long.

Rules, fixed before looking at results:

- A screen is judged at its last epoch by the development probe (ridge and kNN, mean of α and ζ,
  `meanstd` pooling) against the `twoscale` screen. Clip PR in the first epochs is not a kill
  signal: VICReg has 18 at epoch 2 and ends at 1.3, two-scale has 3.1 and ends at 7.0.
- Stop a run early only for scale collapse (`repr/val/ctx/std_mean` below 0.05) or a non-finite loss.
- A 6-epoch run has 204 updates. A criterion that is merely behind at 6 epochs is not shown to be
  worse; one that has collapsed is.
- One seed per configuration until step 3 has a winner; then seeds 1 and 2 for the winner and for
  VICReg, because the report needs an error bar on the headline comparison more than a fourth method.
- Test split: only `final-probe`, once per encoder, after everything above is decided.

## 6. Not verified

- CUDA execution, memory at batch 32, and step time of every new id (step 1 is for this).
- Resuming a BYOL or AnInfoNCE run from `last.pt`. The moving-average encoder and Λ are stored in the
  predictor's state, which `last.pt` contains; the unit tests check that they are in that state, not a
  real interrupted job.
- `perf.compile` with BYOL is refused; the launcher uses `perf=gb10_safe` (no compile, no AMP).
- Whether "what Andrew said" means the 1.5x width, the spectral term, or something from a
  conversation I have not seen. `conjoint` uses the width. The spectral term is not in it.
