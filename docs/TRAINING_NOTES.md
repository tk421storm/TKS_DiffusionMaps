# Training notes

Explanations of how the layout model is trained and how to read a run. Numbers are from v4_mdm (2026-11-08).

## Class weights and logit adjustment

Two decisions work together. Training gives rare categories such as doors a heavy weight so the model learns
them. That weight also skews the model's guesses, so at generation time the logit adjustment removes most of
the skew.

### Why doors get 15.6x weight

Doors are rare but critical. In the v4 training windows, door cells are 390 times rarer than empty cells (0.22% of
cells against 84%).
Ordinary training scores every cell the same, so a model can get about 99.7% of cells right while never placing
a door. That is a cheap, safe strategy for the model, and it ruins the layout: rooms with no door are
unreachable.

Image parallel: a portrait model whose loss is averaged over pixels. The eyes cover maybe 0.5% of the image; if
the model blurs them into skin the loss barely changes, yet the face looks wrong. Doors are the eyes of a floor
plan: a tiny area that decides whether the result is correct. Image models use face-focused or perceptual
losses for this; ours uses class weights.

Weights are proportional to frequency^-power, capped at 20, and scaled so an average cell weighs 1
(`train/data.py` `class_weights`). v4 uses power 0.25 for every category (`weight_power`) except doors, which get
0.5 (`weight_power_class`); v1 used 0.5 for everything. From the v4 log:

| Category | Weight |
|---|---|
| empty | 0.76 |
| floor | 1.48 |
| wall | 1.62 |
| bedroom | 2.32 |
| turret | 5.76 |
| door | 15.62 |

A wrong door costs about 20 times a wrong empty cell. The powers below 1 are a compromise: full inverse frequency
(power 1) would make a door weigh 390 empty cells, and the training signal would be mostly doors. Doors get the
stronger 0.5 because a missing door breaks a room; the other rare categories (turrets, traps, room types) only
get 0.25.

### What a logit is

The model is MaskGIT-style (the method Google first used for images), not pixel-noise diffusion like Stable
Diffusion. The map is a 64x64 grid of tokens, each one of 29 categories. Generation starts with every cell
masked; over 16 steps the model predicts every masked cell, keeps its most confident predictions, and predicts
again.

For each cell the network outputs 29 raw scores, one per category: the logits. Softmax turns them into
probabilities. A gap of 1 between two logits means about 2.7x the odds; a gap of 2 about 7.4x. A cell in a wall
line between two rooms might come out as:

```
logits:   wall 3.1   door 2.4   floor 0.2   ...
softmax:  wall 62%   door 31%   floor 3%    ...
```

This is the same thing a language model produces for its next word, and what a VQ image model such as Muse
produces for each image patch.

### Why the weighting skews the logits

With weighted cross-entropy, the best possible prediction is not the true probability but the true probability
multiplied by the class weight, renormalized. The model does exactly what the weighted loss asks. In logit
terms every door logit is pushed up by log(15.62) = 2.75 and every empty logit down by about 0.27, so the model
thinks doors are about 20x more likely than they are.

In training this is what makes the model attend to doors. In generation it causes drift: by epoch 50, raw
(unadjusted) v4 samples had doors in 21% of cells (real 0.24%). The sampler probably makes it worse: extra
doors committed in an early step become context for the next step, a situation the model never saw in real
bases.

### The adjustment

At generation time the skew is subtracted back out (`train/diffusion.py` `sample`, `logit_bias`):

```
logits += -adjust * log(class_weight)
```

| Category | Shift at adjust 0.5 |
|---|---|
| door | -1.37 |
| wall | -0.24 |
| empty | +0.14 |

Relative to empty, door odds are multiplied by about 0.22. The wall-line cell above becomes roughly wall 83%,
door 11%: a door still wins where the model is sure (the one clear gap in a long wall), not everywhere it is
merely plausible.

Adjust 1.0 cancels the weighting exactly on paper, but gave layouts that were too sparse (measured on v1 and
v4). A likely reason: rare categories also come out less confident, so the sampler commits them later and they
lose cells to common ones. 0.5 matches real blueprints best for v4 (valid doors 0.84 vs real 0.86, median room
area 21 vs 24).

Image parallel: the classifier-free guidance (CFG) scale. CFG is also a sampling-time change to the raw output,
with no retraining, and has a sweet spot found by trying values. `adjust` 0 gives too many doors (like an
oversaturated image), 1.0 too few (washed out), 0.5 looks right. An LLM API's "logit bias" option is the same
operation, set per category.

Where it lives:
- Weights: `train/data.py` `class_weights`; loss: `train/diffusion.py` `masked_loss`.
- Bias at sampling: `train/diffusion.py` `sample`.
- Export: `train/export_onnx.py --adjust` writes the bias into `model_meta.json`; `Source/LayoutModel.cs` applies
  the same numbers in game.
- Training-time samples: `"sample_adjust": 0.5` in the training config makes the progress charts use the same
  correction, so they show what the game gets rather than the raw drift.

## Judging a long ("forever") run

`runs/<name>/progress.html` is rebuilt after every epoch. Its charts answer different questions.

**Validation loss is the cleanest "still learning" signal.** It is measured on the EMA weights with fixed masks
and a fixed seed, so it has no sampling noise and epochs are directly comparable.
- Still falling: improving.
- Flat for several evaluations: stagnating at this learning rate.
- Rising while train loss keeps falling: overfitting (memorizing the training windows). The last checkpoint is
  then worse than an earlier one; `ckpt_best.pt` keeps the lowest validation loss.

**Accuracy at 1.0 masked** is closest to generation from scratch (v4 epoch 50: 0.849). Accuracy at 0.5 is near
its ceiling (0.983) and shows little.

**Sample metrics (generated vs real)** measure the full 16-step generation, which loss does not. They come from
64 samples per evaluation, so single points jump around: judge the trend over 3 to 5 evaluations, and look at
whether the solid line's gap to the dashed (real) line is shrinking. They only mean something with
`sample_adjust` set to the export value (0.5); without it they show the raw drift described above. Loss and
sample metrics can disagree: loss can keep improving while samples don't.

**Distance to real** (below the sample metrics) puts all the generated-vs-real gaps into one number. For each
metric it takes the factor between generated and real (always at least 1, capped at 10), averages the factors
geometrically, and shows the result as "% off". The page also lists which metrics make up the distance at the
last evaluation, largest first.
- The shaded band is the noise of one evaluation's sample (10th to 90th percentile over resamples of the
  generated windows). Two points whose bands overlap aren't clearly different.
- The dashed line is the distance for random sets of real windows of the same size. A perfect model lands about
  there, not at 0, so the gap between the solid and dashed lines is what training can still win.
- Band and floor need metrics files written by train.py from 2026-11-08 on; v4_mdm shows the line only.
- v4_mdm for reference: raw training samples went from 49% off (epoch 5) to 144% (epoch 50), the door drift. The
  exported model at epoch 50 is 23.5% off on flat ground and 20.2% on rock with adjust 0.5; adjust 0.75 gives 27%,
  1.0 gives 51%. The chart agrees with the adjust value picked by hand.

Reading the two together: validation loss falling or the distance falling (past its band) means improving.
Both flat over 3 to 5 evaluations means stagnating, which is the time for a cool-down.

### Cool-down

**Constant learning rate costs some quality.** A forever run never lowers the learning rate. At a constant rate the
weights keep moving around the best point instead of settling in it; lowering the rate lets them settle, which
typically gives a clear last drop in loss (v1 to v4 got this from their cosine decay at the end). A forever run's
checkpoint at any epoch is therefore a bit worse than the same weights after a short decay.

`--cooldown N` does that decay as a branch:

```
bash tools/run_wsl_gpu.sh runs/<name>_cool.log '~/venvs/dm/bin/python' -u train/train.py configs/<config>.json --cooldown 5
```

- It starts from the run's `ckpt_last.pt` (epoch NNN) and writes `runs/<name>_cool_eNNN/`. The learning rate goes
  from `lr` to 0 over N epochs (cosine).
- The source run is untouched. Afterwards it can carry on with `--resume`, and a later cool-down from a later
  epoch makes another branch to compare against.
- The branch copies the source's log and metrics up to NNN, so its progress page shows the whole history with the
  decay at the end.
- Install the branch, not the source: `bash tools/install_model.sh <name>_cool_eNNN 0.5`.
- A stopped cool-down continues with `train.py runs/<name>_cool_eNNN/config.json --resume`.
- One GPU: stop the forever run first (`--stop-after`, or `wsl --shutdown`, which loses only the epoch in
  progress), run the cool-down, then resume the forever run if wanted.

When to use it:
- The charts have flattened and you want the model to ship or to look at in game. This is the main case.
- To check whether a plateau is real: if a cool-down gains little over the source epoch, the model is near what
  this architecture and data can do, and more epochs won't help; the next gain has to come from data or model
  changes. If it gains a lot, the run still had room and the forever run is worth continuing.
- Not every epoch: a cool-down of 5 epochs costs about an hour at v4 size (about 12 minutes per epoch). Every
  few hours of forever training, or at a plateau, is enough.

5 epochs is a reasonable default; at 124,000 windows that is about 9,700 steps of decay. Very short decays
(1 epoch) give less of the gain.

**What needs the game.** The metrics check structure (rooms, doors in wall lines, room sizes, edge structure),
not whether a base reads as a believable colony once repaired, furnished and placed on real terrain. Install a
checkpoint (`bash tools/install_model.sh <run> 0.5`) when the charts show a clear change or a plateau, and look
in game then; there is no need to check every epoch.
