# DiffusionMaps history

A dated log of experiments, results and decisions. Newest entries at the bottom.
Run outputs in `runs/` are not in git; the files needed to read each entry are copied into `docs/history/<run>/`.

## 2026-10-27: feasibility and dataset

- Data source: cached RealRuins snapshots (3,533 unique `.bp` files). Details of the format and its limits are in
  `tools/README.md`; dataset design in `tools/PLAN_window_exporter.md`.
- Decisions:
  - flat-ground faction bases only (mountain bases set aside, because vanilla faction bases always sit on flat, unroofed ground)
  - 48x48 windows cut from whole snapshots
  - categories empty / wall / door / floor / bridge / fence / wall_mounted
  - unconditional model first, inpainting later
- Set `data/sets/v1_48` (`configs/v1.json`, edge policy `mask`): 6,489 windows, 6,088 train / 401 val, split by colony.
  Edge policy `reject` would leave only 2,364.
- GPU: AMD RX 7900 XTX through WSL2 + ROCDXG on Windows 10 (not officially supported, but it works). PyTorch 2.9.1 + ROCm 7.2.1.
  51x faster than CPU. GPU processes can hang on exit; `tools/run_wsl_gpu.sh` works around it.

## 2026-10-27: v1 model (`v1_mdm`)

Files: `docs/history/v1_mdm/` (config, full training log, metrics per logit-adjust strength, ONNX check, sample sheets, `model_meta.json`).

### Setup

- MaskGIT-style masked discrete diffusion. U-Net with base 64 and mults [1,2,4], 2 res blocks per level and attention at 12x12;
  conditioned on the masked fraction (FiLM). 16.47M parameters.
- Loss: cross-entropy on masked cells, class weights freq^-0.5 capped at 20, cells cut at window edges excluded.
  8-way rotation/flip augmentation on the GPU.
- AdamW lr 3e-4, cosine schedule, batch 64, 150 epochs, EMA 0.999. About 20 s per epoch (the first epoch took 263 s to compile kernels),
  about 1 hour total.
- Sampling: 16 steps, cosine unmasking schedule, temperature 1.0, confidence noise 4.5.

### Training

| Epoch | Val loss | Hidden cells correct at 50% masked | at 90% masked |
|---|---|---|---|
| 1 | 1.803 | 32.5% | 61.3% |
| 10 | 0.633 | 96.2% | 91.5% |
| 50 | 0.428 | 97.8% | 93.4% |
| 100 | 0.413 | 97.9% | 93.7% |
| 150 | **0.407** | **98.0%** | 93.8% |

Val loss was still slowly falling at 150, with no sign of overfitting (train loss 0.423).

### The over-generation problem and logit adjustment

The raw model (no correction) produced far too much rare stuff. At epoch 150: 48 rooms per window with a median of 2 cells,
26% bridge, 11% wall_mounted, only 24% empty. Cause: the class weights teach it to over-predict rare categories, and
sampling compounds this over 16 steps. The loss looked fine throughout.

Fix without retraining: at sampling, add `logit_bias = -a * log(class_weight)` to the logits. Sweep at epoch 150, 64 samples each:

| Metric | Real | a=0 | a=0.5 | **a=0.6** | a=0.7 | a=0.8 |
|---|---|---|---|---|---|---|
| Empty cells | 89.4% | 24.3% | 73.0% | 78.9% | 83.6% | 86.5% |
| Wall cells | 3.4% | 8.0% | 6.6% | 5.1% | 3.9% | 3.0% |
| Floor cells | 6.8% | 22.5% | 16.7% | 14.4% | 11.5% | 9.8% |
| Bridge cells | 0.08% | 26.4% | 3.2% | 1.3% | 0.85% | 0.57% |
| Rooms per window | 2.75 | 48.3 | 4.6 | **3.3** | 2.1 | 1.4 |
| Median room size | 25 | 2 | 16.5 | 19 | 20 | 25 |
| Doors set in a wall line | 88% | 51% | 86% | **87%** | 83% | 86% |
| Rooms with a door | 97% | 44% | 81% | 77% | 75% | 74% |
| Floor inside rooms | 48% | 46% | 24% | 21% | 20% | 19% |
| Stray wall pieces | 1.4% | 1.2% | 0.9% | 0.9% | 1.3% | 1.5% |

a=1.0 (full correction, checked at epoch 41) is far too sparse: 0.6 rooms per window. **0.6 was chosen**, as the best balance of room
count and door placement. It is stored in `model_meta.json`.

Sample sheets: `docs/history/v1_mdm/samples_e150_a0.6.png` (chosen) and `samples_e150_raw.png` (no correction).

### ONNX (the in-game path)

- Opset 17, ONNX Runtime 1.23.2, 63 MB.
- Logits vs PyTorch: max difference 1.15e-5, 100% same argmax.
- Deterministic 16-step sampling, PyTorch vs numpy + ORT reference sampler (`export_onnx.ort_sample`): 100% identical.
- CPU, batch 1: 24 ms per forward and 0.41 s per sample on all threads; 86 ms and 1.33 s on one thread.

### Analysis

What works:
- Structure: walls form rooms, rooms share walls, and doors sit in wall lines as often as in real data (87% vs 88%).
  Stray walls are rarer than in real data. The samples read as plausible RimWorld bases: rows of bedroom-sized rooms, multi-room buildings, paths.
- The network learned the data well (98% of hidden cells correct at 50% masked). The remaining problems are in the balance of what it
  generates, not in what it learned.

Weaknesses, with likely causes:
- **Too much outdoor floor** (14% vs 7% of cells, only 21% inside rooms vs 48%). The single bias per class cannot separate indoor from
  outdoor floor. Candidates: milder class weights, or no weight on floor.
- **Rooms without doors** (77% vs 97%). Doors are rare and placed late. Candidates: a separate door bias, more sampling steps, or a
  repair pass in game.
- **Some walls don't close.** No metric for this yet; add a wall-closure check.
- **Bridges appear as blobs on dry land.** The model has no information about water, so it needs terrain conditioning.
- **Wall-mounted objects almost never appear** (0.02% vs 0.03%, and only 72% placed correctly). Too rare for the shared bias.
- Rooms are slightly small (median 19 vs 25 cells).

Lessons:
- Track generation metrics during training, not only the loss. The loss improved steadily while raw samples got worse (rooms per window 3 → 29 → 48).
- Logit adjustment is a cheap, retraining-free knob, and it carries straight into ONNX through `model_meta.json`.

### Next options (not yet chosen)

1. Improve v1: milder class weights, wall-closure metric, 24 steps, per-class bias for floor and door.
2. Inpainting test: fix obstacle cells and check that the model builds around them. This is the step toward filling vanilla's settlement rect.
3. In-game: a minimal C# GenStep running the ONNX model.

## 2026-10-28: step 1a, the model runs inside RimWorld 1.6

A minimal C# mod (`DiffusionMaps.csproj`, `Source/`) loads `Models/v1_mdm/model.onnx` with ONNX Runtime 1.23.2 (NuGet
`Microsoft.ML.OnnxRuntime.Managed`, net48) and samples layouts from dev-mode actions (category "DiffusionMaps").

- The native `onnxruntime.dll` is shipped in `Native/win-x64/` and loaded by full path (`OnnxNative.cs`) before first use.
  It can't go in `Assemblies/`: RimWorld loads every DLL there as .NET and stops at the first failure. Loading it ourselves also
  avoids the old Windows ML copy in `System32`.
- Under Unity Mono (RimWorld 1.6.4871) the managed package and its dependencies (System.Memory, System.Buffers,
  System.Numerics.Vectors, System.Runtime.CompilerServices.Unsafe) loaded without errors.
- `Source/LayoutModel.cs` is a C# port of the MaskGIT sampler with no game code, so it can be shared with a 1.7 build.
  Deterministic sampling matches the Python reference (`train/ort_reference.py`) on all 2,304 cells, both outside the game
  (`tools/csharp_check`, .NET Framework 4.8) and in game. Doing the log-softmax in float32 like numpy was necessary:
  with doubles, near-ties in confidence ordered differently and 8 cells differed.

In-game timings (i7-10700K, main thread):

| | Time |
|---|---|
| First model load | 0.91 s |
| One layout, all threads | 0.34 to 0.43 s |
| One layout, 1 thread | 1.35 s |

Conclusion: the ONNX route works on 1.6, and is fast enough to generate during map generation. Next: step 1b (vanilla settlement
next to a generated layout, placed as real walls, doors and floors) and step 2 (vanilla layout export for three-way metrics,
plus the inpainting test).

## 2026-10-28: step 1b, compare tool (vanilla settlement next to ours)

Dev actions (map only, category "DiffusionMaps"):
- **Compare with vanilla settlement...**: pick a faction, then click. Vanilla's settlement generator (`BaseGen` symbol `settlement`, as
  `GenStep_Settlement` calls it, no pawns) builds a 36x36 base left of the click, and ours builds one to the right with the same faction.
- **Place diffusion layout...**: builds only ours.

`Source/LayoutPlacer.cs` builds a layout:
- clears plants, items and buildings (both sides, since real map generation adds plants after the settlement)
- fixes obstacle cells (water, marsh, natural rock, mountain roof) as empty before sampling
- places walls, doors and fences in the faction's cheap wall material and floor in its basic floor, both chosen with vanilla's
  `BaseGenUtility`
- places vents for wall_mounted cells, and lays bridge cells as floor
- roofs enclosed rooms

First in-game test (7 pairs, `Player.log`): obstacle handling works, with up to 579 cells fixed and built around. But our layouts were
very sparse (1-2 small buildings, almost no floor), and some rooms had no door or unclosed walls.

![Step 1b compare: vanilla settlement on the left, v1 layout on the right](images/diffusion-step01b.JPG)

*Vanilla on the left, ours on the right. Ours: a few small, partly open buildings, with water fixed as empty and built around.*

![Step 1b compare near a mountain](images/diffusion-step01-mountains.JPG)

*The same compare beside a mountain (top left). Ours, on the right, is again sparse: a handful of small buildings.*

## 2026-10-28: inpainting test, density and seed shapes (`train/inpaint_test.py`)

Cause of the sparse layouts: the 1b tool fixed the 6-cell ring of the 48x48 window outside the 36x36 square as empty. The model reads
the known-empty context as "this is an empty area". The test reproduces the in-game setting in Python (48 samples per variant,
measured on the 36x36 square). Files: `docs/history/v1_mdm/inpaint/`.

| 36x36 square | Real (centre crop) | Ring | No ring, best crop | 1 corner seed | 2 corners | 4 corners | 7 corners |
|---|---|---|---|---|---|---|---|
| Wall/door cells | 114 | 36 | 122 | 217 | 251 | 335 | 454 |
| Floor | 22% | 0.1% | 20% | 34% | 37% | 41% | 36% |
| Complete rooms | 2.1 | 1.0 | 3.2 | 5.5 | 7.6 | 12.5 | 20.7 |
| Rooms with a door | 95% | 75% | 81% | 82% | 80% | 74% | 60% |
| Wall cells cut by the square's edge | 6.2 | 0 | 0.8 | 7.9 | 9.4 | 12.2 | 16.7 |
| Seeds completed into a room | | | | 65% | 78% | 77% | 76% |

- **No ring** brings back real player-base density. Choosing the best 36x36 crop of the 48x48 window cuts almost no walls.
- **Seeding** (fixing a few wall cells for the model to complete, the user's idea) is a strong density control: even one L-shaped corner
  almost doubles the structure, and 4 or more fill the square like a city block. A faction base probably needs 1-2. Vanilla's room count is
  still to be measured.

Seed shapes, one or two per square (the user asked whether diagonal walls break up the square look):

| | Real | No seeds | 1 corner | 1 diag pair | 2 diag pairs | 1 staircase | 2 staircases | corner + diag |
|---|---|---|---|---|---|---|---|---|
| Wall/door cells | 114 | 122 | 217 | 185 | 240 | 186 | 242 | 256 |
| Complete rooms | 2.1 | 3.2 | 5.5 | 4.0 | 6.2 | 4.1 | 7.2 | 7.2 |
| Median room size | 24 | 20 | 16 | 15 | 15 | 11 | 7 | 16 |
| Rooms with a door | 95% | 81% | 82% | 71% | 80% | 56% | 54% | 79% |
| Doors set in a wall line | 87% | 84% | 86% | 86% | 84% | 75% | 70% | 83% |
| Turns (share of wall cells) | 10.7% | 8.9% | 7.4% | 8.3% | 9.0% | 12.8% | 13.2% | 7.4% |
| Diagonal-only joints per square | 0.9 | 1.4 | 1.6 | 1.9 | 3.0 | 3.4 | 4.6 | 2.1 |

- A diagonal pair (two walls touching corner to corner) is mostly completed as a **cut corner**, giving octagon-like rooms, at about
  the same quality as corner seeds.
- A **staircase** (a 4-connected diagonal) gives visibly curved and round walls, more turns than real data, but worse rooms: smaller
  rooms, many without a door, and some scribbled wall fragments.
- All shapes raise the number of walls touching only corner to corner. RimWorld rooms connect through cell sides, so such a joint does
  not seal a room. The repair pass has to fill one cell of each joint.

Plan for the C# side (agreed):
- no ring: only real obstacles fixed
- best crop when there are no seeds
- seed count and shape in the menu
- repair pass: close rooms cut by the edge, turn one-cell gaps that close a room into doors, add a door to doorless rooms, fill
  diagonal joints, remove stray walls, fill 1-2 cell pockets
- log vanilla's side in the same format, to measure its density

## 2026-10-28: generation and repair in C#, seeds in the dev menu

Code (no game dependencies, so `tools/csharp_check` tests it outside the game):
- `Source/LayoutGenerator.cs` changes how a layout is generated:
  - no empty ring: only real obstacles (water, marsh, rock, mountain roof, off-map) are fixed as empty
  - seeds are placed in the middle 24x24
  - the 36x36 square is the crop of the 48x48 window that cuts the fewest walls, while still containing every seed, so it can shift
    up to 6 cells
  - bridges are ruled out while sampling (logit bias -30), since on dry ground they were floor blobs
- `Source/LayoutRepair.cs` runs these steps in order:
  1. close rooms cut by the crop edge, or clear them when only a sliver is inside
  2. fill corner-to-corner joints
  3. remove stray walls
  4. turn one-cell gaps that would close off a room into doors
  5. fill sealed 1-2 cell pockets
  6. add doors until every room can be reached from outside (preferring outside, then a reachable room)
- `Source/LayoutGrid.cs`: regions, `LayoutStats` (the train/metrics.py measures for one grid), ASCII rendering.
- Dev menu: faction, then seed count 0-4, then shape (corner, diagonal pair, staircase, mixed). The compare tool reads vanilla's
  side back from the map and logs both sides' measures and ASCII side by side.
- Roofs go on enclosed rooms up to 150 cells. Fenced pens stay open.

Repair test outside the game (`LayoutCheck . repair 16`, 16 layouts per setting):

| Setting | Rooms, model then after repair | Rooms with a door before repair | Unreachable after |
|---|---|---|---|
| 0 seeds | 3.4 → 5.4 | 74% | 0 |
| 2 corners | 11.4 → 14.6 | 73% | 3 rooms in 16 layouts, behind double walls |
| 2 diagonal pairs | 7.6 → 12.1 | 76% | 0 |
| 1 staircase | 6.7 → 8.8 | 72% | 0 |
| 2 mixed | 9.7 → 14.0 | 81% | 0 |

No stray walls or corner-to-corner joints remain in any of the 80 layouts.

In game (25 compares, built layouts, averages):

| | Vanilla (n=7) | 0 seeds (3) | 1 corner (4) | 1 staircase (5) | 3 mixed (7) | 3 diagonal (6) |
|---|---|---|---|---|---|---|
| Wall-like cells | 155 | 80 | 124 | 71 | 242 | 273 |
| Floor cells | 268 | 50 | 239 | 49 | 259 | 431 |
| Rooms | 7.0 | 3.7 | 6.5 | 1.4 | 12.6 | 12.5 |

- Vanilla settlements average about 7 rooms per 36x36 square. One corner seed matches that density, and 3 seeds are about double.
- The user's view: 2 mixed (corner + diagonal) seeds give the most interesting shapes.
- Obstacles: the model builds around water well, but it also keeps away from mountains. Players hug mountains and dig into them.
  Cause: obstacles are fixed as *empty*, so the model sees open ground, not rock, and the training set excluded mountain-adjacent
  buildings.
- Staircase seeds were the weakest in game: few rooms, little floor.

## 2026-10-28: step A, mountains without retraining (`train/mountain_test.py`)

Synthetic mountains (smoothed noise plus a slope, covering 20-45% of the window from one side), 32 windows, measured on the centred
36x36 square with the remaining rock counted as wall. Ways of giving rock to the model:
- **empty**: what the game does now
- **wall**: all rock fixed as wall
- **dig2**: as wall, but the outer 2 cells of rock are left free; built cells there count as mined out
- **shell**: only rock's outermost cells fixed as wall, the inside as empty

Files: `docs/history/v1_mdm/mountain/`.

| 2 mixed seeds | empty | wall | dig2 | shell |
|---|---|---|---|---|
| Built wall-like cells | 71 | 260 | 287 | 175 |
| Floor | 3.5% | 44% | 50% | 16% |
| Complete rooms | 2.9 | 8.2 | 8.8 | 5.9 |
| Rooms with a door (before repair) | 65% | 15% | 18% | 22% |
| Open cells along the rock face that are built on | 1% | 97% | 94% | 73% |
| Rooms using rock as part of their outline | 0.03 | 0.75 | 0.78 | 2.1 |
| Rock cells mined out | | | 166 | |

- **empty**: the model treats rock like the empty ring. It builds almost nothing near mountains, which is why it stays away from them in
  game.
- **wall** and **dig2**: a mass of fixed wall reads as "inside a huge building". The model paves half the square, thickens the rock face
  with a 1-3 cell wall band, and leaves most rooms without a door. In dig2 it "digs" every freed cell, but only to make that band. This is
  not digging in any useful sense.
- **shell** is the only variant that hugs rock in a plausible way: rooms use the rock face as a wall (2 per square), with moderate floor.
  The weak points are doorless rooms (the repair pass handles those), rooms following the rock's curves, and an occasional cluster of
  scribbled walls.
- Conclusion: without retraining, the shell gives hugging but no digging. Real digging needs a model that has seen mountain bases.

## 2026-10-28: rock shell in game (`GenerateOptions.rockShell`, dev action "Toggle rock shell")

C# version of the shell variant. Natural rock is kept separate from other obstacles:
- its outermost cells are fixed as wall and its inside as empty
- after sampling it stays rock (`Categories.Rock`), which repair treats as a permanent wall
- a door goes through rock only as a last resort (mined)

Water, marsh and cave floor stay fixed as empty.

Outside the game (`LayoutCheck . rock 10`, smooth wavy cliff, 2 mixed seeds), shell off vs on:
- built wall cells: 54 vs 103
- rooms: 2.0 vs 1.7
- rooms using rock: 0 vs 0.3

In game: 8 compares near mountains, 2 mixed seeds, shell on. After repair, against vanilla's ~155 wall-like cells and ~7 rooms:

| | Mean | Range |
|---|---|---|
| Built wall-like cells | 285 | 103-419 |
| Floor cells | 43 | 0-185 (0-9 in 6 of 8) |
| Rooms | 9.3 | 3-19 |
| Rooms with no door before repair | 76% | |
| Rooms still unreachable after repair | 1.0 | 0-3 |

- The user's view: layouts do hug the mountains, but almost all of them have large walled-in spaces against the rock. Overall the
  result feels not much better than noise.
- The ASCII logs show the same failure as the Python wall and dig variants, only milder. Next to rock, the model draws solid
  masses of wall several cells thick, with almost no floor, and the rooms between them have no doors. The same masses appear beside
  large non-rock obstacles: one layout had no rock, only 45 water/marsh cells.
- Reading: big fixed regions of any kind are far outside what v1 saw in training, because it never saw a constraint during training
  and never saw a building next to a mountain. Repair can make rooms reachable, but it can't turn a wall mass into a building.
- Conclusion: prompting tricks have reached their limit. Mountains and obstacles need a model trained with them as an input (v2).

## 2026-10-28: more data (set `v1_48_more`)

The RealRuins cache had grown to 8,501 blueprints, mostly downloaded on 2026-10-28. All new files (including the per-world subfolders) were
copied into `data/raw`, which now holds 8,508 unique blueprints (v1 used 3,533). `extract.py` processed 4,975 new files with 0 errors.
`windows.py configs/v1.json --out data/sets/v1_48_more` uses the same config as v1; the v1 set is left as trained.

| | v1 (`v1_48`) | all (`v1_48_more`) |
|---|---|---|
| Blueprints | 3,533 | 8,508 |
| Colonies | 1,249 | 3,065 |
| Truncated uploads | 2,285 (65%) | 5,444 (64%) |
| Free-standing buildings | 8,607 | 20,816 |
| Mountain-adjacent buildings | 3,825 | 9,260 |
| Unroofed enclosures | 1,131 | 2,803 |
| Windows (train / val) | 6,489 (6,088 / 401) | 15,704 (14,848 / 856) |
| Snapshots that give a window | 1,439 | 3,414 |
| Masked fraction | 0.10 | 0.10 |

The new data has the same make-up as the old: the same truncation rate, ratio of building classes, and windows per blueprint.
Mountain-adjacent buildings, about a third of all buildings, are still excluded by the v1 config (windows with any mountain
cell are dropped).

## 2026-10-28: v1 baseline on more data (`runs/v1_more_mdm`, `configs/train_v1_more.json`)

This is the v1 config unchanged (16.5M-parameter MaskGIT U-Net, 150 epochs, batch 64), trained on `v1_48_more`. It ran at about 37 s per
epoch (v1: about 20 s), about 1.6 hours in total. The WSL exit hang occurred again and the runner cleared it.

- Best validation loss: 0.3826 (v1: 0.407). The validation sets differ (856 vs 401 windows), so this is only a rough comparison.
- Without the logit adjustment, generated samples are as poor as v1's (62 rooms per window, median room size 2). The class-weight
  problem is unchanged.

Both checkpoints sampled with the same seed, 64 samples each (`train/sweep_adjust.sh`). Real-data reference:

| Metric | Real | v1 a=0.5 | **more a=0.5** | v1 a=0.6 | **more a=0.6** | v1 a=0.7 | **more a=0.7** |
|---|---|---|---|---|---|---|---|
| Empty cells | 89.5% | 73.0% | 74.5% | 78.9% | 80.5% | 83.6% | 84.7% |
| Wall cells | 3.5% | 6.6% | 7.0% | 5.1% | 5.1% | 3.9% | 4.1% |
| Floor cells | 6.6% | 16.7% | 16.0% | 14.4% | 13.1% | 11.5% | 10.4% |
| Rooms per window | 2.74 | 4.6 | 5.4 | 3.3 | 3.1 | 2.1 | 2.5 |
| Median room size | 25 | 16.5 | 15 | 19 | 20 | 20 | 20 |
| Doors set in a wall line | 90% | 86% | 87% | 87% | 87% | 83% | 88% |
| Rooms with a door | 95% | 81% | 82% | 77% | **86%** | 75% | **87%** |
| Floor inside rooms | 53% | 24% | 30% | 21% | 25% | 20% | 22% |
| Stray wall pieces | 1.4% | 0.9% | 1.1% | 0.9% | 1.1% | 1.3% | 0.8% |

(The real-data columns from the two sets differ by less than 0.02 on every metric except floor inside rooms: 48% vs 53%.)

Files: `docs/history/v1_more_mdm/` (sample sheet at a=0.6, metrics at a=0.5/0.6/0.7, training log and config).

- With 2.4 times the data, the model improves moderately but not fundamentally. Rooms are more often closed with a door (77% → 86% at
  a=0.6), there is slightly less floor outside rooms, and a=0.7 now keeps the room count near real (2.5) without losing doors.
- The sample sheet looks much like v1's. The same faults remain: floor blobs outside buildings, bridge patches, occasional
  loose wall lines.
- The faults that look like noise in game come mostly from things more data doesn't change:
  - the class weighting, which the logit bias corrects only coarsely
  - large fixed regions the model never saw in training (see the rock shell entry)
- Next: v2 changes to the training itself rather than more of the same data:
  - rock/obstacle input channel
  - mountain-adjacent buildings
  - random fixed regions during training
  - milder class weights, so the sampling bias matters less

## 2026-10-29: v2 data set (`configs/v2.json`, `data/sets/v2_48`; plan in `docs/PLAN_v2.md`)

New in the exporter:
- `tools/rooms.py`: room types from room contents. The rules live in the config's `rooms` section.
- `categories.py`: `thing_patterns`, used for cover, traps and turrets.
- `windows.py`:
  - a rock grid, saved per window as `cond` (1 = rock)
  - mountain windows allowed (`allow_mountain`, `max_rock_fraction` 0.6); rock is left out of the loss
- `report.py`: shows rock as `R`.

Rock is taken to be mountain-mask cells that are roofed, unbuilt and not enclosed by walls. Rock also bounds rooms, so rooms dug
into a mountain are typed too.

28 categories:
- base: empty, wall, door, floor, fence, wall_mounted
- defences: embrasure, cover, trap, turret
- 18 room types

Bridges are dropped; bridge terrain counts as floor.

| | v1_48_more | **v2_48** |
|---|---|---|
| Windows (train / val) | 15,704 (14,848 / 856) | **37,661** (35,689 / 1,972) |
| Windows with rock | 0 | 22,264 |
| Snapshots that give a window | 3,414 | 5,494 |
| Rock cells | | 8.5% |
| Masked cells (cut buildings) | 10% | 8.5% |

Rooms typed over all snapshots: 121,771. The shares are close to the probe's:

| Type | Share |
|---|---|
| bedroom | 34.6% |
| room_empty | 16.0% |
| room_untyped | 8.7% |
| storage | 6.3% |
| barracks | 4.7% |
| kitchen | 3.9% |
| workshop | 3.4% |
| utility | 3.3% |
| bathroom | 3.2% |
| dining | 2.6% |
| freezer | 2.2% |
| hospital | 2.3% |
| rec | 2.1% |
| lab | 1.9% |
| barn | 1.7% |
| temple | 1.1% |
| crypt | 1.0% |
| nursery | 0.6% |

- `room_empty` is twice the probe's share, for two reasons:
  - rooms holding only ignored things (lamps, chairs, conduits) now count as empty, not untyped
  - rock now closes about 5,700 extra rooms in mountains, many of them small and unfurnished
- Freezers include wall-mounted cooler mods (`Cooler_Over`); passive coolers are excluded.
- Cell shares in train:
  - empty 79.4%, floor 7.5%, wall 5.2%, door 0.3%
  - cover 0.16%, trap 0.07%, turret 0.03%, embrasure, fence and wall_mounted about 0.045% each
  - all room types together 7.2%, with bedroom the largest at 1.4%
- ASCII spot checks look right: rows of bedrooms, rooms against rock, dining hall with kitchen and freezer, turret rows behind embrasures.

## 2026-10-29: v2a, room types on flat data (`configs/train_v2a.json`, `runs/v2a_mdm`)

Same model and schedule as v1_more_mdm (16.47M params, 150 epochs, ~37 s/epoch, 1.6 h). Changes:
- data `data/sets/v2_48_flat` (`configs/v2_flat.json`): the same 15,704 flat windows as v1_48_more, with the 28 v2 categories
- `weight_power` 0.25 instead of 0.5 (weights 0.75 for empty to 10.65 for nursery)
- `train/metrics.py`: embrasure counts as wall; new room-type metrics (`room_typed_cells`, `room_type_pure`,
  `room_type_outside`); `train/render.py`: colours for the new categories

Best val loss 0.4043 (not comparable with v1: more classes, other weights).

Samples (64, seed 42) at several logit-adjust strengths; real = val set:

| | real | a=0 | a=0.5 | a=0.75 | a=1.0 | v1_more a=0.6 |
|---|---|---|---|---|---|---|
| freq_empty | 0.885 | 0.602 | 0.807 | 0.880 | 0.917 | 0.805 |
| freq_wall | 0.034 | 0.076 | 0.046 | 0.031 | 0.023 | 0.051 |
| freq_floor | 0.032 | 0.143 | 0.078 | 0.051 | 0.038 | 0.131 (incl. rooms) |
| freq_door | 0.0019 | 0.0034 | 0.0016 | 0.0008 | 0.0004 | 0.0029 |
| rooms_per_window | 2.67 | 4.14 | 2.72 | 1.41 | 1.09 | 3.14 |
| rooms_with_door | 0.951 | 0.687 | 0.626 | 0.533 | 0.386 | 0.861 |
| door_valid | 0.897 | 0.840 | 0.825 | 0.813 | 0.817 | 0.870 |
| stray_wall | 0.015 | 0.010 | 0.013 | 0.014 | 0.017 | 0.011 |
| room_typed_cells | 0.850 | 0.966 | 0.942 | 0.955 | 0.839 | |
| room_type_pure | 1.0 | 0.948 | 0.967 | 1.0 | 1.0 | |
| room_type_outside | 0.008 | 0.290 | 0.273 | 0.258 | 0.385 | |

- a=0.5 is the best match: room count and size are right (2.72 per window, median 25 cells).
- **Better than v1:** rooms are much cleaner. Most are crisp rectangles filled with one type, in sensible groups (rows of
  bedrooms, kitchen + dining + freezer, big barracks). 94-97% of typed rooms are one type. Floor outside rooms is still
  blobby (paths and patios), but there's less of it, and floor no longer mixes into rooms.
- **Worse than v1: doors.** Only 63% of enclosed regions touch a door at a=0.5 (v1: 86%). Typed rooms alone: 65% (a=0.5),
  73% (a=0). The door share drops quickly as the bias rises. A likely cause is the lower door weight from `weight_power` 0.25.
- **Leaky rooms:** 27% of room-type cells are not enclosed. In the samples checked by eye these are mostly rooms with a
  one-cell gap in the wall, not types painted in the open (not measured). The type fill shows where the walls should be, so a repair pass could close the gaps (wall between a typed cell
  and an empty one).
- Defences show up as thin rows of traps and cover, plus the odd turret. Too few to judge.

Files: `docs/history/v2a_mdm/` (config, loss log, metrics at a=0/0.5/0.75/1.0, a=0.5 sample sheet and ASCII).

## 2026-10-29: v2b, condition input, rock windows, block masks, density, door weight (`configs/train_v2b.json`, `runs/v2b_mdm`)

v2a plus the rest of the v2 plan (`docs/PLAN_v2.md`, sections 2-5). Same 16.47M-param U-Net, 100 epochs, 2.8 h. Changes:
- data: the full `v2_48` set, 37,661 windows (35,689 / 1,972), 22,264 of them with rock. v2a used the 15,704 flat ones.
- condition input (0 free, 1 rock, 2 unbuildable), embedded and added to the token embedding. Condition cells are never hidden
  in training and are fixed as `empty` in sampling. Unbuildable ground is synthetic (`train/masks.py`): blobs on open ground in
  half the windows, a quarter of those with an off-map strip along one side.
- block masks: half the windows hide cells only inside one rectangle or blob covering 30-90% of the window (inpainting).
- density input: 5 equal-count buckets of the structure share, plus "unknown" for 20% of windows.
- `weight_power_class: {"door": 0.5}`: door weight 12.56 (v2a: 3.07); everything else stays at 0.25.
- `train.py` also writes sample sheets and metrics on val windows with rock; `sample.py --rock`, `--density`; new metric
  `typed_with_door`.
- `tools/sample_sweep.py`: several `sample.py` settings in one process. Each GPU process can hang on exit under WSL, and
  the runner only clears the last one, so a shell loop of GPU jobs stalls after the first.

Epochs ran at about 91 s; the first 15 were slower (134-209 s) while the PC was short of memory. The first test start after
the PC crash sat in epoch 1 for over 10 minutes and was stopped; the rerun was normal. Best val loss 0.4238 at epoch 100,
still falling slowly (not comparable with v2a: more data, other door weight).

Samples (64, seed 42); real = train + val. Flat: free generation. Rock: 64 val windows with rock, their condition grid given.

| | real | a=0.5 | a=0.75 | a=1.0 | v2a a=0.5 | real rock | rock a=0.5 | rock a=0.75 | rock a=1.0 |
|---|---|---|---|---|---|---|---|---|---|
| freq_empty | 0.882 | 0.765 | 0.842 | 0.906 | 0.807 | 0.888 | 0.809 | 0.859 | 0.893 |
| freq_wall | 0.034 | 0.045 | 0.036 | 0.025 | 0.046 | 0.036 | 0.048 | 0.040 | 0.033 |
| freq_floor | 0.033 | 0.117 | 0.076 | 0.043 | 0.078 | 0.022 | 0.066 | 0.047 | 0.032 |
| freq_door | 0.0020 | 0.0039 | 0.0015 | 0.0006 | 0.0016 | 0.0020 | 0.0040 | 0.0018 | 0.0008 |
| rooms_per_window | 2.70 | 2.94 | 1.78 | 1.30 | 2.72 | 3.37 | 4.02 | 3.03 | 2.81 |
| room_area_median | 25 | 20 | 30 | 24 | 25 | 20 | 17 | 20 | 16 |
| rooms_with_door | 0.953 | **0.888** | 0.781 | 0.554 | 0.626 | 0.729 | 0.778 | 0.603 | 0.422 |
| typed_with_door | 0.973 | 0.909 | 0.814 | 0.614 | | 0.893 | 0.910 | 0.763 | 0.551 |
| door_valid | 0.906 | 0.835 | 0.839 | 0.821 | 0.825 | 0.777 | 0.768 | 0.704 | 0.669 |
| stray_wall | 0.013 | 0.009 | 0.010 | 0.017 | 0.013 | 0.011 | 0.006 | 0.007 | 0.007 |
| floor_enclosed | 0.107 | 0.014 | 0.030 | 0.015 | 0.015 | 0.068 | 0.015 | 0.046 | 0.047 |
| room_type_pure | 1.0 | 0.981 | 0.979 | 0.971 | 0.967 | 1.0 | 0.935 | 0.964 | 0.937 |
| room_type_outside | 0.005 | 0.284 | 0.278 | 0.251 | 0.273 | 0.019 | 0.180 | 0.193 | 0.126 |

- a=0.5 is again the best match. Higher strengths lose doors and rooms quickly.
- **Doors fixed:** 89% of rooms have a door at a=0.5 (v2a: 63%, v1_more at a=0.6: 86%). The door weight was the cause.
- **Rock works:** with the condition grid of real rock windows given, the model fills the mined-out spaces in the rock
  with walled, typed rooms (kitchen, workshop, bedrooms) or builds beside the rock, and leaves the rock alone. (Those
  spaces are free cells in the grid; mining into solid rock is tested in the evaluation below, dig3.) No wall masses as with the v1 rock shell. Room count and size
  are close to real (4.0 vs 3.4 per window, median 17 vs 20 cells).
- Rooms stay as clean as in v2a: 98% of typed rooms hold one type.
- **Still open, as in v2a:** too much loose floor outside rooms (11.7% of cells vs 3.3% real; only 1.4% of floor enclosed vs
  10.7%), in large brown blobs and paths. 28% of room-type cells are not enclosed (leaky rooms).
- Not yet tested: the unbuildable condition (water), inpainting with block masks, the density input. That is step 4.

Files: `docs/history/v2b_mdm/` (config, loss log, metrics at a=0.5/0.75/1.0 flat and rock, a=0.5 sample sheets and ASCII).

## 2026-10-30: v2 evaluation, step 4 (`train/eval_v2.py`, `runs/eval_v2`)

v1_more (logit adjust a=0.6), v2a (a=0.5) and v2b (a=0.5) on the same scenes, 64 each, in one GPU process. Cross-model
metrics use the v1 categories (room types count as floor, embrasure as wall), so "floor" below includes rooms. Real:
v2_48 val windows. Mountain and water are measured on the centred 36x36 square, with rock counted as wall.
Files: `docs/history/eval_v2/` (all metrics, selected sheets).

**Free generation**

| | real | v1_more | v2a | v2b |
|---|---|---|---|---|
| Rooms per window | 3.02 | 4.16 | 2.20 | 2.69 |
| Median room size | 28 | 15 | 25 | 20 |
| Rooms with a door | 0.96 | 0.74 | 0.61 | **0.86** |
| Floor + room cells | 0.123 | 0.140 | 0.115 | 0.184 |
| Floor inside rooms | 0.46 | 0.25 | 0.31 | 0.21 |

**Mountains** (step A's synthetic mountains, 2 mixed seeds). v1_more and v2a get the rock shell, as in game now. v2b gets
the condition grid (`cond`), or the condition grid with the outer 3 rock cells left free (`dig3`); built cells there count
as mined out, the rest stays rock. Real: val windows with rock (no seeds).

| | real | v1_more shell | v2a shell | v2b cond | v2b dig3 |
|---|---|---|---|---|---|
| Rooms per window | 1.86 | 4.89 | 6.05 | 3.00 | 3.94 |
| Median room size | 18 | 8 | 4 | 17 | 19.5 |
| Rooms with a door | 0.74 | 0.56 | 0.22 | 0.80 | 0.82 |
| Built wall-like cells | 67 | 172 | 208 | 102 | 125 |
| Open cells along the rock face that are built on | 0.28 | 0.73 | 0.83 | 0.12 | 0.26 |
| Rooms using rock as part of their outline | 0.44 | 1.86 | 2.28 | 0.30 | 0.45 |
| Rock cells mined out | | | | | 37 |

- The shell is worse with v2a than with v1: walls trace the rock outline and close blob-shaped slivers (median 4 cells),
  and only 22% of them have a door.
- v2b with the condition grid builds normal, typed buildings with doors. With rock fixed it keeps a little away from the
  face (12% of face cells built vs 28% real). **dig3** matches real hugging closely (26%, 0.45 rooms on rock) and mines
  about 37 cells per square into the rock edge. dig3 is the way to give rock in game.
- Without seeds every variant builds less; the seed count still sets density (or the density input, below).

**Water** (synthetic lakes and rivers): the test doesn't separate the models. None of them walls the shore (0-2% of shore
cells), with water given as empty or, for v2b, as condition 2. The v1 problem in game (wall along water) isn't reproduced
by these shapes; check in game instead. v2b again has the most rooms with a door (0.87 with 2 seeds vs v2a 0.31).

**Inpainting** (real flat windows, the middle 32x32 regenerated; seam = walls entering the hole that are continued):

| | real | v1_more | v2a | v2b | v2b on rock windows (real) |
|---|---|---|---|---|---|
| Rooms per window | 5.97 | 3.81 | 4.73 | 4.78 | 4.08 (4.98) |
| Rooms with a door | 0.98 | 0.93 | 0.77 | **0.94** | 0.71 (0.80) |
| Seam continued | | 0.87 | 0.83 | 0.85 | 0.92 |

- All three complete context well. Block-mask training didn't make v2b clearly better than v1 here; v1 was already good at
  this hole size. v2b does fix v2a's missing doors.

**Room types** (free generation; rooms per 100 windows / median size / with a door): v2b is close to real for the common
types (bedroom 67/20/0.93 vs real 80/20/1.00; barracks 16/49/0.90 vs 16/42/1.00; kitchen 16/16/1.00 vs 10/18/1.00; dining
12/92/0.88 vs 11/81/0.81). Rare types are too few to judge (64 windows); rec rooms are short (3 vs 10), bathrooms missing.

**Density input** (v2b, no seeds): the structure share follows the bucket (mean 0.015 / 0.033 / 0.049 / 0.077 / 0.122 for
buckets 0-4, each within its range), rooms per window 0.9 / 2.2 / 2.9 / 4.3 / 8.0. It works as a density control; the
game can use bucket 2-3 for vanilla's ~7 rooms per 36x36 instead of extra seeds.

**Conclusions**
- v2b is the model to take into the game (step 5): rock through the condition grid with dig3, density through the input.
- The remaining flaw is loose floor: v2b paves 18% of cells against 12% real, and only 21% of it lies in rooms (real 46%).
  Options: a logit bias against floor, or drop unenclosed floor in the game's placer.

## 2026-10-30: v2b in the mod, step 5 code (`Models/v2b_mdm`)

- `train/export_onnx.py`: exports the `cond` and `density` inputs when the model has them, and writes `chars`,
  `cond_classes`, `density_buckets` and `density_edges` to `model_meta.json`. Fixed: the logit bias now uses
  `weight_power_class` (v2b's door bias was off). PyTorch vs ONNX Runtime: argmax agreement 100%, deterministic samples
  100% identical. CPU: 31 ms per forward, 0.5 s per layout (all threads), as v1.
- Reference files are one base-36 character per cell (28 categories no longer fit in a digit); condition models are
  sampled on a fixed reference scene (rock in the 10 east columns, water in the south-west corner, density 2).
  `LayoutCheck`: 2304/2304 cells identical for v2b and still for v1 (`--model v1_mdm`).
- `LayoutModel`: optional condition grid and density bucket. `Categories`: room types (every category outside the base
  set) are paved open cells, embrasures count as wall.
- `LayoutGenerator`: condition models get rock as 1 and other obstacles (water, marsh, caves, off the map) as 2, no shell.
  `digDepth` (default 3) leaves the rock this close to open ground free; built cells there are mined, the rest stays
  rock. `density` passes a bucket (default unknown).
- `LayoutPlacer`: mines rock under anything built or paved; room types get the faction floor (hospitals and labs sterile
  tile); cover -> sandbags, trap -> spike trap, turret -> mini-turret, embrasure -> wall (no embrasure in the base game).
- Dev actions: "Cycle dig depth (0, 3, 5)", "Cycle density (unknown, 0-4)"; the shell toggle is for v1 models only.
  The mod now loads `Models/v2b_mdm`.

Outside the game (`LayoutCheck . repair 12`, after repair; vanilla in game: ~155 wall-like cells, ~7 rooms):

| | wall-like | paved | rooms | with door | unreachable |
|---|---|---|---|---|---|
| no seeds | 135 | 322 | 4.8 | 4.8 | 0 |
| 2 corner | 235 | 496 | 8.9 | 8.9 | 0 |
| 2 mixed | 230 | 561 | 9.6 | 9.6 | 0 |

`LayoutCheck . rock 10` (wavy cliff, 2 mixed seeds): dig depth 0 / 3 / 5 give 0.3 / 0.7 / 0.5 rooms using rock and 0 /
13.5 / 22 rock cells dug; rock survives everywhere else. Without seeds v2b is already near vanilla's density; with seeds
it is denser than v1 was. The leaky rooms show here too (typed cells in a wall gap); repair doesn't close them yet.

## 2026-11-02 to 11-03: blueprint checks in game, 30,000 more blueprints, set v3_48 (`configs/v3.json`, plan in `docs/PLAN_v3.md`)

- `Source/Blueprints.cs`, `Source/BlueprintActions.cs`: the mod reads RealRuins blueprints (`BlueprintReader`, also
  `LayoutCheck . blueprints`). Dev actions: "Blueprint wealth and defs" writes `data/blueprint_wealth.csv` (market value,
  rows kept, unknown defs, beds, research per blueprint) and `data/blueprint_defs.csv` (what the loaded defs say about
  every def seen); the terrain check regenerates each blueprint's source map on the current world and compares its
  mountains with the blueprint's roofs.
- Terrain: vanilla and a 51-mod list don't reproduce any blueprint's terrain. With Geological Landforms and Biome
  Transitions, 9 of 10 judgeable 1.6 uploads match (score at least 0.6, best 0.95), older eras 2 of 65; one world only.
  The open terrain items (map-removal crash, more worlds, terrain as condition input) are in the plan.
- Data: the RealRuins author allowed pulling every blueprint (raw files and everything derived stay in the ignored
  `data/`). `tools/rr_fetch.py` chose and downloaded 30,000: 12,000 1.6 uploads from worlds with at least 20 colonies
  (at most 100 per world, cheapest for terrain), 12,000 other 1.6, 6,000 1.5; temperate forest at most 35%. 29,999
  saved, 1 gone, to `T:\Rimworld` through the junction `data/raw/rr_fetch`. Every 1.6 file is truncated, but only 3% lose
  more than 10% of their rows.
- Unknown defs: hidden pipes, conduits, ducts and cables are ignored (2.0 M things), defs named as walls count as granite
  walls (2.5 M). Training categories already took modded walls and doors from the blueprints' own flags; terrain named
  "floor" is now always floor. `snapshot_filter` in the set config keeps blueprints with at least 90% of rows, at most
  20% unknown things and at least 20 buildings: 30,861 of 38,507.
- Extract version 2: thing ids are uint32 (87,167 thing names now; uint16 wrapped silently at 65,536, now a hard stop).
  `extract.py` reads subfolders of `data/raw`.
- Split bug: `rr_snapshot.load` dropped the `<world>` element of truncated files, so they had no colony and all went to
  the train side. In v2_48 that was 64% of the blueprints (val 5% instead of 10%, from few colonies); fixed.
- Hallways: open, untyped rooms at most 2 wide and 6 long with 2 doors, or 4 wide and 8 long with 3 doors (category 28),
  4% of rooms.
- Set v3_48: 115,229 train and 12,626 val windows from 21,477 blueprints (v2_48: 35,689 and 1,972). Category shares are
  close to v2's; hallway 0.11% of cells.
- In game: `RoomFurnisher` puts the least furniture each room type needs for the game to give it its role (bed, two beds,
  fueled stove, table, shelf...); the generate dev action logs `room roles:` (not yet tested in game). Density defaults
  to bucket 4.

## 2026-11-03 to 11-04: v3 training, evaluation, export (`runs/v3_mdm`, `Models/v3_mdm`, files in `docs/history/v3_mdm`)

Training (`configs/train_v3.json`): v2b's settings on set v3_48, 50 epochs (3.2x v2's windows, 1.6x its steps), 4.2 hours
on the RX 7900 XTX (about 300 s per epoch). Best val loss 0.3983 at epoch 50, still falling slowly (0.3984 at 45). Not
comparable with v2b's 0.4238: the val set changed. `train/diffusion.py`: `eval_loss` runs in chunks of 1,024 windows, as
the new val set ran out of GPU memory in one pass (same result).

Evaluation: 64 samples per setting with `train/sample.py --adjust`, against v2b at epoch 100 and real windows. As for
v2b, unadjusted samples spread doors and traps; 0.5 is still the best strength (rooms with a door 0.81 at 0.75, 0.63
at 1.0).

| a = 0.5, flat | v3 | v2b | real |
|---|---|---|---|
| rooms per window | 3.5 | 2.9 | 2.9 |
| median room area | 22 | 20 | 24 |
| rooms with a door | 0.92 | 0.89 | 0.90 |
| doors in a valid spot | 0.84 | 0.84 | 0.89 |
| loose floor share | 0.10 | 0.12 | 0.03 |
| room-type cells outside a room | 0.21 | 0.28 | 0.03 |
| hallway share of cells | 0.0009 | - | 0.0009 |

On rock (a = 0.5): rooms with a door 0.76 (v2b 0.78, real 0.75), doors in a valid spot 0.62 (v2b 0.77, real 0.72).

Export (`export_onnx.py --adjust 0.5`): argmax agreement 100% (max logit difference 3.7e-4), deterministic samples 100%
identical; CPU 25 ms per forward, 0.3 s per layout (all threads). `LayoutCheck`: 2304/2304 cells identical. The mod and
`LayoutCheck` now load `Models/v3_mdm`; hallway is a room type there with no furniture.

`LayoutCheck . repair 12`, after repair, v3 against v2b:

| | v3 wall-like | v3 rooms | v2b wall-like | v2b rooms | unreachable before repair, v3 / v2b |
|---|---|---|---|---|---|
| no seeds | 121 | 4.3 | 135 | 4.8 | 0.3 / 0.8 |
| 2 corner | 248 | 10.5 | 235 | 8.9 | 1.8 / 0.8 |
| 2 mixed | 214 | 9.8 | 230 | 9.6 | 1.3 / 1.1 |
| density 0 / 2 / 4 | 38 / 106 / 252 | 1.4 / 4.2 / 11.3 | 37 / 100 / 244 | 1.4 / 2.3 / 8.6 | |

Every room has a door after repair for both. v3 makes more, smaller rooms at high density and more diagonal joints
before repair (1.1-3.9 per layout against 0.7-2.3). `LayoutCheck . rock 10`: dig depth 3 gives 7.2 rooms, 0.7 using
rock, 11.9 rock cells dug (v2b 8.4, 0.7, 13.5).

**Conclusions**
- v3 goes into the game for testing: hallways at the real share, fewer leaky room types, slightly less loose floor.
- Weak points: doors on rock (0.62 valid), loose floor still about 3x real.
- In game still to check: hallways, the furniture pass (`room roles:`), density bucket 4 now giving about 11 rooms.

## 2026-11-04: room program after generation (`Source/RoomPlanner.cs`, directions in `docs/PLAN_v3.md`)

In game, 20 v3 layouts at density 4: the furniture pass gave every furnished room its role, but 84 of 115 were
bedrooms; a kitchen came up in 4 layouts, storage or a freezer in 5, dining in 7, utility never. The data has no prison
label (RealRuins doesn't record prisoner beds).

`RoomPlanner` gives each layout a base program after repair, changing only room types, not walls or doors:
- one dining room (the largest), kitchen (about 16 cells, next to dining), storage (larger, next to the kitchen), prison
  (about 12 cells, away from dining) and utility (the smallest room); the model's own type for a room counts in its favour;
- then a bedroom per colonist; with fewer rooms than colonists the largest become barracks (a bed per 7 cells, at most 8);
- the rest keeps the model's type, except spare bedrooms and barracks, which become a rec room and then workshops;
  hallways are left alone;
- `LayoutGenerator` resamples up to 4 times until the whole program fits, else keeps the most complete layout.

`RoomFurnisher`: the plan names the rooms and sets barracks beds; prison = 2 beds flagged for prisoners (role
PrisonBarracks); utility gets a battery. Dev action "Cycle colonists for the room plan (off, 3, 6, 10)", default 6; the
generate log gets a `program:` line.

`LayoutCheck . program 20` (v3, density 4, no seeds):

| colonists | whole program | attempts | typed rooms | relabelled | short |
|---|---|---|---|---|---|
| 3 | 20/20 | 1.5 | 10.0 | 6.6 | - |
| 6 | 19/20 | 1.6 | 10.4 | 6.7 | beds once |
| 10 | 18/20 | 1.7 | 10.7 | 7.8 | beds twice |

About two thirds of the typed rooms get a new type: the model's geometry is kept and its labels are mostly overruled.
Not yet tested in game.

In game (first runs with the plan): the prison gets its role (PrisonBarracks) and the battery is placed. Still seen:
rooms with small gaps, two doors side by side on one wall, loose walls.

Repair, three new steps (`Source/LayoutRepair.cs`):
- `CloseLeaks`: one-cell gaps in wall lines (and room cells on the crop edge) are closed together; where an area is then
  a closed room of at least 3 cells, mostly room-type cells, they stay closed (first gap a door if the room has none,
  the rest wall). Other gaps open again.
- `LooseWallsToCover`: wall pieces bordering no room become cover (barricades for pre-industrial factions, sandbags
  otherwise) instead of being removed: whole fragments of up to 12 cells not touching rock or fences, and stubs of up to
  2 cells sticking out from a room's wall. Doors among them become gaps. Long walls around open areas stay.
- `MergeDoors`: doors within 2 cells of each other joining the same two areas: the first stays, the others become wall.

`LayoutCheck . repair 12` (12 layouts each): no seeds 15 leaks closed, 59 loose wall cells made cover, 12 doors walled;
density 4 1, 78 and 20. Rooms, doors and reachability unchanged (0 unreachable); rock check ok; room plan unchanged.

Dev menus: "Place diffusion layout" and "Compare with vanilla" now ask for colonists (3, 6, 10, or no room plan) instead
of wall seeds; the cycle action for colonists is gone. Seeds remain in `GenerateOptions` and `LayoutCheck`.

Defence in the model: categories cover (sandbags, barricades, barriers), trap (traps, IEDs, spikes, razor wire), turret
(turrets, mortars) and embrasure are learned and already placed (sandbags or barricades, spike traps, mini-turrets,
embrasures as wall). They are rare: real windows 0.09% cover, 0.04% trap, 0.01% turret, 0.01% embrasure cells, about
2 cells per 36x36 layout; v3 at a = 0.5 makes cover at the real rate but traps at 0.4x and turrets at 0.3x. Turret and
trap kinds are not kept (a mortar comes out as a mini-turret).

Second in-game round: side-by-side doors gone; still gaps (one next to a door, a 3-wide opening into a hallway) and
loose walls that didn't become cover (lines of 3+ cells, or with a door, hanging off a building). Repair, revised:
- `CloseLeaks`: a leak is now a straight run of 1-3 open cells with a wall, door or rock at both ends, room-type cells on
  one side and other open cells (or the crop edge) on the other. Kept closed when the room side is then a closed room.
- `LooseWallsToCover`: lines of up to 12 cells hanging off a room's wall or rock (doors in them included) become cover,
  as do free fragments of up to 12 cells. Junctions and longer lines stay.
- `MisplacedDoors` (new, before `ConnectRooms`): doors outside a wall line become wall (or ground); `ConnectRooms` then
  adds doors where a room needs one.
- `MergeDoors`: all outside areas and off-grid count as one area, so pairs between two outside areas merge too.

Floor (`Source/FloorPlanner.cs`, after repair, `GenerateOptions.pathFloors`, on by default): the model's floor outside
rooms is dropped unless walls or rock surround the cell on 3 of 4 sides within 12 cells (inside leaky buildings,
courtyards); then 1-wide paths are paved joining every door that opens outside (Dijkstra from the network to the
nearest door, cheaper over the model's floor). The generate log gets a `floors:` line. Order of generation: sample,
repair, floors, room plan (types), placement, furniture (already after cleanup).

`LayoutCheck . repair 12`, density 4: paved cells 690 before repair, 506 after (678 with the model's floor); 11.6 rooms,
all with a door, 0 unreachable; per layout 10 loose wall cells made cover, 1.4 misplaced doors, 2 door pairs merged.
Rock check ok; room plan 58/60 complete; C# sampler still identical to the reference.

Dev menus: a "raw model output" choice (`GenerateOptions.raw`) builds the sampled crop as is: no repair, floor step, room
plan or furniture. Sampling is unchanged (rock and obstacle conditions, logit adjustment, bridges ruled out), and the
crop is still the one cutting the fewest walls.

Size: our side is now the model's whole window, 48x48 for v3 (`GenerateOptions.size` 0 = window; a smaller size still
crops). The 36 crop only matched vanilla's settlement size (34-38); vanilla's side of the comparison stays 36, and the
two are logged one after the other. `LayoutCheck . repair 12` at 48: no seeds 4.6 rooms, density 3 6.6, density 4 12.8
(vanilla about 7), all with a door, 0 unreachable; edge walls from cutting 0 (nothing is cut now). Rock check ok;
room plan 60/60 complete (3, 6, 10 colonists).
Cropping removed altogether: layouts are the model's whole window (`GenerateOptions.size`, `BestCrop`, `CloseCutRooms`
and the placer's shifting are gone; `LayoutRepair.Repair` takes the window). Same check results as above.

Base size in the data (2,653 random blueprints, bounding box of all segmented buildings): median side 60 cells
(p25 38, p75 95, p90 134); 38% fit in 48x48, 54% in 64, 76% in 96, 88% in 128. Training windows (48, stride 8) are
slices of these bases, with buildings cut by the window edge masked out of the loss; so the model learned what a 48x48
piece of a base looks like, not what a whole base looks like.

## 2026-11-04: v4 prepared, 64 window with a "whole base" flag (`configs/v4.json`, `configs/train_v4.json`, set `data/sets/v4_64`)

Options 1 and 2 of "Whole bases" in `docs/PLAN_v3.md` together. Two stages (a coarse whole-base plan, then detail)
is probably the right answer for bases bigger than the window; it is noted as the step after this.

Set (`tools/windows.py`, step 6; same extract and filters as v3_48, window 48 -> 64):
- The base of a snapshot is every structure component of at least 12 cells that holds a segmented building (loose walls
  and fences don't count). It is whole if its bounding box fits in 64 with 2 empty cells around it, none of its pieces is
  of a disallowed class, and on truncated snapshots it ends at least 8 rows below the cut.
- Slices that already hold it with that margin get `whole = 1`; otherwise one more window is placed around it at a
  random offset (seeded by the snapshot id). Smaller pieces the window cuts are masked as usual.
- 22,723 snapshots with windows; 7,379 have a whole base (5,915 found among the slices, 1,464 added). Rejected:
  13,329 too big, 3,858 too near the cut, 3,511 disallowed class, 2,738 no base.
- 137,655 windows (v3_48: 127,855), 11,939 whole (8.7%); train 124,114 (10,749 whole), val 13,541 (1,190 whole).

Model and training: a `whole` input (0 slice, 1 whole base, 2 unknown) embedded into the step embedding, like density.
`train_v4.json` = `train_v3.json` plus `whole_input`, `whole_repeat` 2 (whole windows twice per epoch, about 16% of
samples), `whole_drop` 0.1. Eval samples and the real reference use whole windows with the flag on, as the game does.
New metric `edge_structure`: share of wall-like cells within 2 cells of the window edge (a whole base keeps off it).
Export: `whole` ONNX input and `whole_input` in model_meta.json; `LayoutModel` passes 1. v3 models are unaffected
(C# sampler still identical to v3's reference). 16.5M parameters as before; attention at 16x16 instead of 12x12.

`train.py --resume` continues from `ckpt_last.pt` (now also holding optimizer, LR schedule and random state, written
atomically); `--stop-after N` ends cleanly after epoch N. Checked on a small CPU run: 1 epoch + resume gives the same
weights as 2 epochs straight.

First v4 start (2026-11-06/07): no epoch finished in 12 hours, so no checkpoint. Training steps were fine (325 ms per
batch, about 12 min per epoch); the validation pass after the epoch was the stall. In chunks of 1,024 windows at 64x64
it ran about 50x slower per window than in chunks of 64 (ROCm under WSL), so a full pass would have taken hours.
`eval_loss` now runs in chunks of the training batch: full v4 pass 2.8 min. train.py prints a progress line every 500
steps, and the epoch record has `sec_train` next to `sec`.

## 2026-11-07 to 11-08: v4 training, evaluation, export (`runs/v4_mdm`, `Models/v4_mdm`, files in `docs/history/v4_mdm`)

50 epochs, 11-13 min each (about 10 hours). Validation loss 0.460 after epoch 1, 0.353 at 46-50 (best 46);
accuracy with half the window masked 0.983, whole window masked 0.849.

Training-time samples (no logit adjustment) drifted as v3's did, only further: door cells 2.3% of the window at epoch 5,
21% at 50 (real 0.24%); 75 "rooms" of median area 2 per window. The weighted loss (door weight 15.6) makes rare
categories over-predicted, and logit adjustment takes that back out. With it, on the epoch-50 EMA weights (64 windows,
whole-base flag on; real = whole-base windows):

| | real | adjust 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|
| rooms per window | 6.0 | 5.2 | 3.1 | 2.0 |
| median room area | 24 | 21 | 21 | 20 |
| doors in a wall line | 0.86 | 0.84 | 0.84 | 0.86 |
| door cells | 0.24% | 0.40% | 0.14% | 0.06% |
| wall-like cells within 2 of the edge | 1.9% | 0.5% | 0.5% | 0.5% |
| typed rooms with a door | 0.91 | 0.95 | 0.82 | 0.68 |

On rock (adjust 0.5): 7.2 rooms (real 6.6), area 20 (20), doors valid 0.69 (0.72). Bases are compact and closed and
keep off the window edge, as the whole-base flag asks. Exported from `ckpt_last.pt` with adjust 0.5, as v3.

Export bug: the window came from the training config, which has none, so v4 first exported as 48 (meta and checks at
48; the convolutional model ran anyway). `export_onnx.py` now reads it from the set's manifest, and checkpoints store
it. Correct export: logits within 1.2e-3 of ONNX Runtime, deterministic sampling 100% identical, CPU 0.7 s per layout
(all threads), 2.4 s on one thread. The C# sampler matches the reference: 4,096/4,096 cells.

LayoutCheck at 64 (no seeds, density 4): 25.3 rooms after repair, all with a door, 0 unreachable; room program 20/20
complete (10 colonists). Rock check: no rock overwritten, but 2 rooms in 30 rock layouts stay unreachable (v3: 0); the
check now reports the two kinds separately.

Tools:
- `train/plot_run.py`: `runs/<name>/progress.html`, rewritten after every epoch: loss, accuracy, learning rate, and
  generated vs real sample metrics (flat and rock), with the latest sample sheet.
- `sample_adjust` (training config): evaluation samples with the exported model's logit adjustment, so the charts follow
  what the game gets.
- `"forever": true`: no end and no cosine decay (warmup, then constant LR). `ckpt_last.pt` is the model;
  `tools/install_model.sh <run> [adjust]` exports it, copies it to `Models/<run>` and writes the C# reference (CPU,
  can run while training continues).
- `tools/run_wsl_gpu.sh` echoes the log to its console.

## 2026-11-08: cool-down branches and the distance-to-real chart (explained in `docs/TRAINING_NOTES.md`)

- `train.py --cooldown N`: branches a run's `ckpt_last.pt` into `runs/<name>_cool_eNNN/` and decays the learning rate
  from `lr` to 0 over N epochs. The source run stays as it was and can continue with `--resume`. The branch copies
  the source's log and metrics, so its progress page shows the full history.
- Distance to real (progress page, after the sample metrics): the geometric mean of the generated/real factors over
  the sample metrics, as "% off". There is a noise band (bootstrap over the generated samples) and a floor (the
  distance of random real sets of sample_n windows). `train.py` stores both in each metrics file as `generated_boot`
  and `real_subsets`, 20 of each.
- v4_mdm distances (line only, files from before this change): raw training samples 49% at epoch 5, 144% at epoch 50.
  Exported model, epoch 50: adjust 0.5 23.5% flat and 20.2% rock; adjust 0.75 27%; adjust 1.0 51%.
- Tested on a 1,280-window copy of v4_64 on CPU: forever, stop at 3, cool-down 2 (stopped after 1, resumed), then
  the source resumed. The learning rate went 3e-4, 1.5e-4, 0. The test files were deleted.

## 2026-11-08: furniture and defense survey, v5 plan (`docs/PLAN_v5.md`)

- `tools/furniture_survey.py`: furniture per typed room and defense distance to the base, over the 30,861 filtered
  blueprints (outputs in `data/furniture/`). `tools/rooms.py` `assign` can return its room labels.
- `tools/furniture_classes.py` + `configs/furniture_v1.json`: draft furniture classes, 54 classes covering 90.6% of
  loaded furniture pieces; review table `data/furniture/classes_review.md`.
- Found: the bathroom rule in every set config since v2 types hydroponics rooms as bathrooms (15% of bathrooms).
- Defense: about half of cover and traps sit more than 2 cells from the base; whole-base windows keep 2 cells of margin.
- Data question: v4 doesn't overfit (train loss 0.389, val 0.353 at epoch 50) with the v1-sized model on 20 times v1's
  windows, so more blueprints of the same kind are unlikely to improve walls; model size, training length and sampling
  are the levers. Details in the plan.
- Training notes corrected: v4's class weights use power 0.25, doors 0.5 (not 0.5 for all).

## 2026-11-08: furniture model f1_mdm trained, installed for an in-game test (`runs/f1_mdm`, `Models/f1_mdm`)

- Set f1_32 (402k train / 42k val rooms, `tools/furniture_set.py`), 20 epochs, 63k steps, 3.7 h on the GPU.
  Val loss 1.935 (epoch 1), 1.502 (6), 1.451 (10), 1.413 (16), 1.4037 (20); accuracy on masked cells at ratio 0.5
  0.843 from epoch 14 on. Train loss stays above val (dropout, harder masks): no overfitting. The last 4 epochs gained
  0.009, so more epochs would help only a little; the gap to real rooms is in sampling (below), not in the loss.
- Sweep over the logit adjustment, epoch 20, 1,024 val rooms, 16 steps (`train/furniture_sweep.py`, `runs/f1_mdm/sweep`):

  | | real | adjust 0 | 0.5 | 0.75 | 1.0 |
  |---|---|---|---|---|---|
  | pieces per room | 7.09 | 12.88 | 6.74 | 4.47 | 2.95 |
  | rooms without furniture | 13% | 13% | 20% | 24% | 29% |
  | room cells with furniture | 27% | 51% | 28% | 19% | 12% |
  | covered cells without a piece | 0 | 3.9% | 5.0% | 4.4% | 5.4% |
  | doors blocked | 4.6% | 14.7% | 4.8% | 3.1% | 1.9% |
  | furniture next to a wall | 59% | 52% | 57% | 60% | 62% |
  | class fit | 0.106 | 0.169 | 0.192 | 0.190 | 0.183 |
  | distance to real | | 61% | 45% | 63% | 79% |

  The adjustment mostly sets how much is empty: 0.5 gets the amount right. Remaining gaps at 0.5: the classes are
  more typical of the room type than in real rooms (the sampler picks the likely class), lights and climate pieces
  come out at half their real share (share of lights 6% vs 11%), and 5% of covered cells belong to no anchor.
- Export (`tools/install_model.sh f1_mdm 0.5`): 64 MB, CPU 0.25 s per room (all threads), 0.65 s on 1 thread.
  `export_onnx.py` now writes the furniture meta (task, classes, room types, tokens with kind/class/rotation, cond
  meaning). `ort_reference.py` writes decimal ids for models with more than 36 categories. The C# sampler matches the
  Python reference on 1024/1024 cells.
- `tools/furniture_defs.py` writes `Models/f1_mdm/class_defs.json`: per class the defs seen in rooms with their share
  (up to 40 per class, 99% of the class's pieces; 1,207 defs). Def names and shares only.
- In the mod (`Source/FurnitureModel.cs`, `RoomFurnisher.FurnitureFromModel`): each enclosed room up to 30 cells per
  side gets a 32x32 window centred on its bounding box, cond (room, wall/rock, door, other) and its type (the program's
  "prison" goes in as barracks). The pieces are read off the grid (an anchor plus the covered cells of its class joined
  to it). For each piece, in a weighted random order of its class's loaded defs (no research above the faction's tech
  level), the largest def whose footprint at the anchor and rotation lies within the piece's cells is placed, if the
  cells are free, the terrain takes it, its interaction cell is free, nothing impassable goes next to a door, and the
  room's open floor stays connected. Prison beds are flagged for prisoners, hospital beds medical. Then the rules run
  only where the room still lacks its role (or the program wants more beds than the model placed).
  Dev menu: "Toggle furniture model"; the compare/place log shows rooms sampled, time, and the first 6 rooms as ASCII.
- `LayoutCheck <root> furniture [name] [n]`: the same window, sampling and piece reading outside the game on planned
  v4 layouts. 3 layouts: 54 rooms, 286 pieces, 217 ms per room; bedrooms 2.9 pieces, dining 23, rec 9, kitchens 4.4.

## 2026-11-23 to 11-24: terrain reproduction at scale, water, the v4 model on real terrain (plan in `docs/PLAN_v6.md`)

- In-game fixes found while testing furniture: wall attachments (wall lamps etc.) are placed only facing a wall (a
  lamp with no wall broke the power net every frame); Hospitality guest beds are skipped (setting them for prisoners
  swaps the building mid-placement). Terrain check: the map removal no longer throws (`MapDrawer` of a never drawn
  map), each run writes `runs/terrain_check_<seed>_<coverage>_<time>.txt` with a match score, and it also reads the
  blueprints RealRuins downloads in game.
- Batches: "Terrain check: next batch" takes up to 300 blueprints of the RealRuins builds that reproduce, not checked
  yet, biome matching. Unattended: `-terrainbatch=<save>` loads the save, runs a batch and quits;
  `tools/terrain_batches.ps1` restarts the game (it leaks memory over a batch). Four batches overnight on village 50%,
  about 13 s per blueprint.
- Results (`tools/terrain_score.py`): village 50% 1,312 compared, 743 judgeable, 372 match; over all worlds
  2.2.2.41710 214/412 and 2.2.2.34661 185/367, the 1.6 launch build 1/32. Scores split in two (most above 0.8 or below
  0.4).
- Water: only bridges go on water, so solid cells on water here contradict the map. As a test of its own it is weak
  (agrees with the mountain verdict 140 of 206 times; mountain matches fail it on shallow water), so it only vetoes:
  377 verified blueprints (`data/terrain_verified.txt`).
- Per window (64x64, stride 32, null = terrain turned 180 degrees): mountain matches 3% by chance, so windows from
  blueprints that failed overall can still be used (265 more, 1,280 from verified blueprints); water matches 15% by
  chance.
- v4 on verified terrain (`train/terrain_quick_check.py`, 30 windows, game inputs): players put 33% of their walls on
  the original mountain (22% deeper than the 3-cell dig band), the model 13% (none deep), with 40% fewer walls in
  dense mountain windows. Freeing all rock makes the model ignore it: training rock is only rock players left, so it
  never learned where to dig. This is the case for the terrain input (PLAN_v6 step 3).
- Index: `data/gamemap.csv` holds 578k uploads of the two builds; the next worlds by size are blood, town, white, guts.

## 2026-11-24: exposed sides and killboxes, for the defense model (`docs/PLAN_v6.md`, carried over)

- Exposed sides (`tools/exposure_survey.py`, 100,915 slice windows): a side where the base thins out beyond the window
  carries the player-designed outside (17.0 embrasures per 1,000 wall cells against 9.7; 34% of walls facing out
  against 19%) but not more defense (paired within windows 8.3 against 12.0 cells per side). 24-38% of defense sits
  inside the base's hull, the rest rings it all round. Exposed sides go to the layout model; the defense model gets
  its spread from C# (a budget per exposed section).
- Embrasures: about 40 defs, 370,000 pieces, already a layout category; the game lays them as plain walls.
- Killboxes (`tools/killbox_detect.py`; the user decided to mark killbox regions "concentrated" and keep the rest of
  each base). Four rounds, each checked on picture cards (snapshots, pictures and labels in `docs/history/killbox/<date>_*/`):
  1. Whole base, most defense in one spot near a door: flagged small bases whose few traps sit together.
  2. Plus "few ways in" and "walled in": rejected clear killboxes, since most bases aren't fully walled.
  3. Regions instead of bases, a packed turret + trap test and density against an even spread: found every killbox
     the user saw, but on 48 random cards only 20 were killboxes; the rest were trap fields or turret clusters in
     front of an entrance (ordinary concentrated defense).
  4. Those 48 labels split on where the defense sits: killboxes have their turrets and traps inside the base's hull
     (median 100% against 3%) in a walled corridor or room (walls 19% of the region against 8%). Tests added: at
     least 40% inside, at least 10% wall. On the labelled cards: 17 of 20 kept, 4 of 28 let through. Over all data
     2,565 killbox regions in 2,018 of 11,921 bases with defense (17%). Checked next on a fresh random sample.
- Round 4 on a fresh sample (seed 11): the user found it almost flawless (2-3 marginal matches). One card was a
  gravship parked away from ruins on a temporary map, which led to the gravship check.
- Gravships (`tools/gravship_detect.py`, Odyssey): 8,442 of 38,507 snapshots hold one, 5,594 of them nothing else
  (players upload the ship itself). The hull has to be filled to find the ship: players floor over the substructure
  and a snapshot keeps only the top terrain. Of the rest, 1,801 sit at a permanent base and 1,047 among ruins only
  (temporary maps). Report in `docs/history/gravship/2026-11-24_v1/`.
- Gravships v2: the user found 13 cards showing only part of a ship. Players floor over the substructure and wall parts
  with ordinary walls, so ships are now grown over the structure joined to them (whole when free-standing; the seed's
  convex outline plus rooms touching only the ship when joined to a base). 504 snapshots moved from base or ruins to
  ship only. Report and before/after of the flagged cards in `docs/history/gravship/2026-11-24_v2_grown/`.
- Gravship filter complete (user: 1-2 false positives on v2). Fleshmass (Anomaly) found on one card covering most of a
  map; it is now ground like rock (`natural_edifices`, configs/v5.json).
- v5 preview set: `tools/windows.py` now drops ship-only snapshots, masks ships and killbox regions out of the loss,
  and labels each window's four exposed sides. 130,693 windows; `tools/window_report.py` draws a set as training sees
  it (report in `docs/history/sets/2026-11-24_v5_preview/`).
- Exposure labels v2 after the user's check: rock sides were "exposed" (nothing built beyond) and a whole base inside
  a small capture was "unknown" (strips beyond the captured rectangle). Now: a blocked value, a 32-cell look, ground
  beyond the capture counts as open unless the base reaches that edge, whole-base windows exposed all round.
- Cut pieces kept in the loss where they cross a side labelled base (the user's choice), and rock stretched beyond the
  captured rectangle (the user's card A24). Out of the loss 6.7% -> 1.2%; windows 130,693 -> 233,385.
  Report `docs/history/sets/2026-11-24_v5_preview_keepcut/`.
- Grid size off by two since the first commit: RealRuins blueprints hold cells 0 .. width - 2, `rr_snapshot.py` read
  width + 1. Every grid had two empty columns east and two empty rows north (rock cut off in a straight line short of
  the edge, found by the user on six cards; buildings at the real edge never counted as clipped). Extract version 3,
  everything downstream rerun. Before/after in `docs/history/sets/2026-11-24_v5_preview_edgefix/`.
- Extract v4: mountains cut by the capture edge were dropped as "roof lined by walls" (the user's card A6, exposed by
  the size fix); the capture edge now counts as unwalled. Rock 8.1% -> 9.7% of cells in the v5 preview.
- Exposure per quarter of each side (the user's proposal): `exposed_q`; 52% of sides mix labels along their length.
  Report `docs/history/sets/2026-11-24_v5_preview_quarters/`.
- Blocked now applies in windows with little base too (the user's cards A4 and A12 were unknown all round against
  rock). Windows unknown on every quarter 15% -> 4.5%.
- Edge quarters adopted (user): `exposed_q` is the model's edge input as a grid along the window edges (`edge_input`,
  train/data.py `edge_index`), and cut pieces are kept by quarter. Layout cells stored as uint8 on the device. CPU
  smoke test and ONNX check passed; no training yet.
- Quality, first version (the user's choice: wealth only, fair across tech levels): wealth percentile within the
  base's tech level, four buckets, meant as an in-game input like density. Report
  `docs/history/quality/2026-11-24_v1_wealth/`.
- Quality v2 (the user asked for wealth and density together): base density (structure share of the base outline)
  runs against wealth (-0.40) and ranks wall fragments and broken perimeter walls highest. Kept as a record in
  `docs/history/quality/2026-11-24_v2_wealth_density/`.
- Quality v3 (user): installed wealth only (buildings and floors; items and minified things left out). Size-driven
  (0.92 with building count); base density unchanged against it (-0.43). Report
  `docs/history/quality/2026-11-24_v3_installed_wealth/`.
- Quality v4: per window (user). Installed wealth in the window by tech level, and a room measure (share of walls and
  doors touching a room); base density dropped. The two correlate 0.17. Report
  `docs/history/quality/2026-11-24_v4_window_wealth_rooms/`.
- Door bug: `door >= wall` in categories.py made every Autodoor (and PH double/triple doors) a wall in every set so
  far, since a few of their cells lack isDoor; fixed with DOOR_SHARE 0.98. v5 also closes one-cell wall gaps and
  reads coolers, vents, heaters and windows as walls (user). Quality v5: enclosed rooms, roofed or not.
- Room measure v6 (user): walled area in the window instead of the share of walls touching a room; the share gave
  1.0 to a window holding one small box (R4-9). Checked on the R4 and HL cards first.
- Quality input (user): one combined score, rooms 1.0 against wealth 0.8, quartile buckets. Work so far committed to
  branch `v5-data-quality`.
- v5 training set up: quality input (`quality.npz` in the set), `configs/train_v5.json` fine-tuning from v4 with the
  edge and quality inputs. `tools/overnight_v5.ps1`: training, then (in the game) a test of three untested RealRuins
  builds on village 50% first (mod option `-terrainbuilds`; 98 uploads), then terrain batches of 100 on a new world,
  blood 50% (`-terrainbatchsize`; smaller, as the game and training share memory). Village's blueprints backed up to
  `data/raw/rr_game/` first, as a new world's download could replace them.

## 2026-11-25: overnight results, v5 in the game

- Overnight run finished by 05:20 (the machine's restart at 06:10 was Windows Update). Builds test (84 of 98 village
  uploads judged): 2.2.2.36610 0/32, 41846 0/19, 41915 0/16 mountain matches, so only 41710 and 34661 reproduce
  terrain. Blood 50%: 800 checked, 237 of 404 judgeable matched (59%; village 46%), 221 verified; the verified list is
  598 blueprints. About 326 eligible blood uploads left.
- v5_mdm trained 20 epochs (6.3 h): val loss 0.3746 after epoch 1, 0.3635 at 20, flat from 15. Not comparable with
  v4's 0.3528 (new set: more door and wall cells in the loss). Distance to real 95% off at 20 (86.5% at 10; noise band
  84-101%); samples asked for quality 3, so not comparable with v4's either.
- Exported (logits within 1.3e-4 of PyTorch, deterministic sampling identical, 0.7 s per sample on all threads) and
  installed as Models/v5_mdm, the mod's model now. The C# sampler takes the edge grid and quality; LayoutCheck's
  deterministic sample matches ort_reference.py (now with the reference edges and quality 3) on 4096/4096 cells.
- In the game: edge labels from the map (`EdgeLabels`): per quarter, rock on half the band plus strip = blocked,
  buildings on 10% of the strip beyond = base (a game rule: training never had base beside a whole base), else exposed.
  Dev tool "Generate base..." opens an options window (faction, room plan, quality, 2x2 quality sweep, edges, density,
  whole base, dig depth, furniture, vanilla beside it). Mod setting "Display edge values" rings each square with walls
  3 cells out, painted per label (blue base, green exposed, white unknown, red blocked).
- Comparison report `train/compare_v5.py` -> `docs/history/v5_mdm/2026-11-25_v5_vs_v4/`.

### Door speckle: a logit offset (2026-11-25)
In game, v5's doors were a mess. Training weighted doors 12.5x (door power 0.5), which raises their logits by about
ln 12.5 = 2.5, and nothing undid that at sampling. `train/door_sweep.py` (report: `history/v5_mdm/2026-11-25_door_sweep/`)
added an offset to the door logit only, at quality 3 with 256 samples per column:

| door offset | door share | doors/room | door_valid | rooms w/ door | rooms | median room | structure |
|---|---|---|---|---|---|---|---|
| 0 | 0.186 | 2.73 | 0.38 | 1.00 | 55.8 | 4 | 0.243 |
| -1.0 | 0.014 | 2.53 | 0.85 | 0.89 | 20.9 | 25 | 0.142 |
| **-1.5** | 0.006 | 1.31 | 0.89 | 0.74 | 19.2 | 28 | 0.139 |
| -2.0 | 0.003 | 0.70 | 0.89 | 0.54 | 18.4 | 29 | 0.138 |
| real q3 | 0.005 | 1.24 | 0.85 | 0.84 | 16.9 | 25 | 0.098 |

At offset 0 three quarters of the "structure" was door, which is why v5 looked overbuilt. -1.5 matches the real bases on
every door measure. Rooms left without a door get one from LayoutRepair. Full logit adjustment (every class) also cleans
up the doors, but it shrinks the bases (adjust 1.0: 11 rooms, walled area 399). -1.5 is now the default
(`GenerateOptions.DefaultDoorBias`), and the dev dialog has a "Door bias" row.

## 2026-11-29: v6, from scratch on the clean data

- **In-game fixes after testing v5:** ground no wall can stand on (water, marsh, mud, marshy soil) counts toward a
  blocked edge quarter along with rock (training only had rock); the edge display's ring is unfogged and its quarters
  are split by a one-cell gap.
- **Set `v6_64`** (`configs/v6.json`): v5's cut with hydroponics no longer typed as bathroom (`Basin(?!.*Hydro)`
  matched HydroponicsBasin; bathroom rooms 18,340 -> 14,928). 202,328 train / 22,070 val windows.
  `tools/verify_windows.py` shows every input of random windows for checking by eye.
- **Training** (`configs/train_v6.json`): from scratch, 36 epochs (about 11.5 h), doors weighted like other categories
  (3.0, v5 had 12.5). Val loss 0.379 -> 0.327, flat from about epoch 33 (not comparable with v5's: other weights).
  Distance to real 55% (v5 102%), with rock 36% (v5 95%).
- **Doors** (`history/v6_mdm/2026-11-29_door_sweep/`): offset 0 already gives 1.6 doors per room; -0.25 matches real
  q3 (door share 0.006 vs 0.005, 1.25 vs 1.24 doors per room), with 0.71 of rooms having a door (real 0.84; repair adds
  the rest). -0.25 is the new default.
- **Quality and edges** (`history/v6_mdm/2026-11-29_v6_vs_v5/`): quality is monotone; q0 and q1 are near real, q2 and
  q3 have about twice real walled area (q3 1,144 vs 618). Edge labels still change little without rock.
- **Installed:** `Models/v6_mdm` (no logit adjustment); C# sampling matches the reference (4096/4096).
- **Not in v6:** verified terrain (63 of the 598 verified blueprints are extracted: 463 training windows) and about
  11,000 newer downloads (need the in-game wealth action first).

