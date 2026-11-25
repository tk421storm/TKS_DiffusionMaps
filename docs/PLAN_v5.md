# v5 plan: furniture and defense models

Open items moved to `docs/PLAN_v6.md` on 2026-11-24; this plan stays as the record.

Written 2026-11-08. Two new models after the layout model, each filling a finished shape:

1. Layout model (v4, as now): walls, doors, room types.
2. Room program (`Source/RoomPlanner.cs`, rule-based, as now).
3. **Furniture model**: one room at a time; walls, doors and room type are fixed, the model places furniture.
4. **Defense model**: the whole base plus its surroundings; the built base is fixed, the model places turrets, traps,
   cover and embrasures. How much is a C# budget (faction tech, wealth); where is the model.
5. Repair and placement in C#, as now. The rules (`RoomFurnisher`) stay as the safety net: they fill whatever a room
   still needs for its role.

Each model uses the existing tools: extraction from `data/extract`, MaskGIT training (`train/`), ONNX export, the C#
sampler, `LayoutCheck`.

## Survey (2026-11-08, `tools/furniture_survey.py`, outputs in `data/furniture/`)

Over the 30,861 blueprints that pass `snapshot_filter`, rooms typed exactly as for the training windows:

- 459,877 typed rooms. Things inside them: 3.25 M pieces of furniture with in-game facts, 3.7 M items, 1.0 M other
  buildings (structure, power), 2.0 M of defs not loaded when `data/blueprint_defs.csv` was made (modded; names only).
- Rooms with furniture: 98% of bedrooms, barracks, dining, rec, kitchens, labs, hospitals; 84% of storage, 82% of
  freezers, 78% of utility. Median pieces per room: bedroom 4, barracks 10, dining 18, rec 11, workshop 7, lab 7.
- Room size (largest side of the bounding box): 64% at most 8 cells, 91% at most 16, 97% at most 24, 99% at most 32.
- 2,725 loaded furniture defs; the top 100 cover 82% of pieces, the top 400 98%.

### Furniture classes (draft, for review)

`configs/furniture_v1.json`: 56 name rules (first match wins), then the def's in-game facts (bed, table, seat, work
table), applied by `tools/furniture_classes.py`. Review table: `data/furniture/classes_review.md` (per class: pieces,
footprints, room types, main defs; then the largest unclassed and ignored defs). Def list: `data/furniture/def_classes.csv`.

54 classes. 90.6% of loaded furniture pieces get a class, 1.3% stay unclassed, the rest are ignored on purpose (hidden
pipes, rubble, mats, ceiling fans, trade beacons, party and marriage spots). 778,000 pieces of modded defs get a class
by name. The unclassed modded defs are almost all items and resources (apparel, ores, bones).

| Group | Classes (pieces in typed rooms) |
|---|---|
| Sleeping | bed_single 264k, bed_double 71k, bed_hospital 43k, animal_bed 85k, crib 11k, deathrest 4k |
| Seating and tables | chair 427k, couch 15k, pew 13k, table 51k (1-2 cells), table_large 18k (4+ cells), end_table 138k, desk 15k |
| Bedroom | dresser 124k |
| Light and decor | wall_lamp 417k, lamp 142k, plant_pot 46k, art 82k |
| Storage | storage 529k, bookcase 21k, tool_cabinet 26k |
| Kitchen | stove 31k, butcher 18k, barrel 24k, fridge 26k, hopper 16k |
| Work | workbench 107k (3x1), workbench_large 20k, craft_spot 3k |
| Research and medical | research_bench 13k (3x2), research_bench_large 18k (5x2), research_facility 30k, medical_facility 37k, machine 122k (mixed: Biotech, Anomaly, Odyssey machines) |
| Recreation | game_small 41k, game_table 15k, screen 17k, instrument 11k |
| Bathroom | toilet 28k, stall 21k, shower 17k, bath 10k, sink 28k |
| Utility | climate 180k (heaters, coolers, radiators, oxygen pumps), battery 97k, generator 19k, tank 43k |
| Other | hydroponics 110k, ritual 42k, casket 31k, urn 12k, animal_feed 2k |

Review decisions (2026-11-08):
- Gravship parts (anything `Grav*`, not `Grave`) are ignored.
- `machine` stays one class (C# picks a utility or lab machine).
- `wall_lamp` and `lamp` are one class, `light` (wall lamps stand on an interior cell, like lamps). Decor stays with
  the model.
- Ruin defs are kept for now.
- `defense` pieces inside rooms are left to the defense model.
Result: 52 classes. Rotation: every class gets 4 anchor tokens (N E S W); classes with pieces bigger than 1x1 also
get a covered token. 256 tokens.

### Footprints of defs without a known size

Of the classed pieces in rooms, 17% belong to defs not loaded in the game that made `data/blueprint_defs.csv`.
- `tools/def_sizes.py` reads sizes from the ThingDef XML of the game, local mods and the workshop folder (loaded or
  not): +66,000 pieces.
- `tools/infer_sizes.py` infers the rest from where the pieces stand. Per def and candidate size (1-6 x 1-6), it
  counts how often that rect, placed by RimWorld's rule, would hit a wall, door, rock or another piece. The true size
  hits about as often as 1x1 (5-15%: wall-mounted mod things, stacked pieces). One size too large hits far more
  (beds: 10% at 1x2, 86% at 1x3). Rule: the largest size whose hit rate is at most 1.2 x the lowest + 0.03.
  Checked on defs of known size, it gets 95.7% of 4.5 M pieces right; the misses mostly undersize large benches.
  2,161 defs inferred (645,000 pieces in rooms).
- Sizes, first found: facts, XML, NxM in the name, inferred, then 1x1 for classes that are 95% or more 1x1.

### Set f1_32 (`tools/furniture_set.py`, `configs/f1.json`)

One example per typed room, a 32x32 crop centred on its bounding box.
- cond: 0 room, 1 wall/rock, 2 door, 3 other.
- Room type as the density input.
- Rooms typed with the hydroponics fix.
- Pieces written largest first. A piece landing on a cell already taken is dropped (7%, mostly lights over
  furniture).
- Turning the grid by 90 degrees keeps every anchor an anchor with rotation + 1; `--selftest` checks this for all
  sizes up to 5x5. Mirror images would move the anchor of even-sized pieces, so training augments with turns only.
- 444,727 rooms (402k train, 42k val; same colony split as v4), 3.15 M pieces.
- Dropped: 6,223 rooms with a side over 30, 8,927 holding a piece of unknown size.

Training (`configs/train_f1.json`): the same U-Net, base 64, attention at 16x16 and 8x8, 32x32 windows, batch 128,
20 epochs. Evaluation fills 256 val rooms (walls, doors, room type given) at adjust 0.5. `train/furniture_metrics.py`
reports:
- pieces per room, empty rooms, occupied cells
- covered cells without an anchor, blocked doors, furniture next to walls
- class fit: how typical the classes are for the room type
- shares of common classes
The progress page takes the metric list from the metrics files.

Also fixed for all models: class weights now count the token frequencies training sees after augmentation, and
categories that never occur get a logit bias of -30. Before, they got a weight-0 clamp that boosted them at sampling
time.

### Defense

Cells of turret, trap, cover and embrasure, by distance to the base (walls, doors and room cells; 0 = inside a room
or in the wall line):

| | 0 | 1 | 2 | 3 | 4-5 | 6-7 | 8-11 | 12-15 | 16+ | more than 2 out | more than 8 out |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cover (513k cells) | 3% | 26% | 15% | 9% | 14% | 8% | 10% | 5% | 10% | 56% | 15% |
| trap (284k) | 2% | 36% | 10% | 7% | 12% | 7% | 8% | 5% | 13% | 52% | 18% |
| turret (138k) | 9% | 38% | 16% | 7% | 10% | 6% | 6% | 3% | 7% | 37% | 9% |
| embrasure (243k) | 100% (in the wall line) | | | | | | | | | | |

- 34% of blueprints have no defense at all; 46% have at least 10 defense cells, 20% at least 50.
- The v4 whole-base windows keep only 2 cells of margin around the base, so about half the outdoor defense is cut.
  The defense model needs about 12 cells of margin (85-90% of defense cells).
- v4 places 4-6 times too few turrets and cover and almost no traps (per 10,000 cells, real against generated at
  adjust 0.5: turret 2.9 / 0.5, trap 2.5 / 0.0, cover 9.3 / 2.0).

### Data bug found: hydroponics rooms typed as bathrooms

The bathroom rule `Basin(?!.*Hydro)` only looks after "Basin", so `HydroponicsBasin` (48,000 pieces) makes its room a
bathroom. On 3,000 blueprints, the fixed rule `(?<!Hydroponics)Basin` turns 15% of bathrooms (228 of 1,565) into
untyped rooms, and the remaining bathrooms are smaller (90th percentile side 9 instead of 12). Every set config from
v2 to v4 has it; the mod's C# doesn't use this rule. Fix in the next set config; v4's config stays as trained.

## Is there enough data?

For the layout model, more blueprints of the same kind are unlikely to improve walls much:

- The model hasn't changed since v1 (16.5 M parameters) while the windows grew 20 times (6,489 for v1, 134,863 for v4).
- v4 doesn't overfit: at epoch 50 the train loss is 0.389 and the val loss 0.353 (train is higher because of
  dropout and the harder training masks). A model short of data shows the opposite: val loss rising above train
  as it memorizes. Val loss was still falling slowly at the end (0.3536 at 40, 0.3528 at 45 and 50).
- v1 to v1_more (2.4 times the blueprints) gave moderate gains (rooms with a door 77% to 86%) and left the same faults.
- More are available: `data/gamemap.csv` lists 4.7 M blueprints; we have 38,507.

What more likely improves walls: a larger model (attention runs only at 16x16 in a 64 window), longer training (the
forever run with a cool-down), and the sampler (steps; see below).

Where more blueprints would help: the defense model (one example per whole base with defense: about 14,000
blueprints have at least 10 defense cells, fewer with a full margin) and rare furniture classes (deathrest, cribs,
animal feed). Download more for those if training shows overfitting (val loss rising).

## Steps

### Furniture model
- [x] Review the classes (decisions above).
- [x] Extraction with footprints (XML and inferred sizes for modded defs). Interaction cells not yet: not in the def
      facts. The placer checks them in game.
- [x] Set f1_32.
- [x] Train f1_mdm and evaluate (20 epochs, val loss 1.404; adjust 0.5 best, distance 45%; HISTORY 2026-11-08).
- [x] C#: class -> def (loaded defs, faction tech), footprint and interaction checks, `RoomFurnisher` fills the rest.
- [ ] Test in game: look at rooms of each type; check defs that come out odd (consoles, machines, Odyssey/gravship
      parts) and spawn failures in the log.
- [ ] Later: fewer orphan covered cells (5%), lights and climate at half their real share, stuff choice per piece.

### Defense model
- [ ] Set: whole bases with a 12-cell margin (window 64 for small bases or 80-96), the built base fixed, a defense
      amount bucket as input (like density) so C# sets the budget.
- [ ] Tokens: turret, trap, cover, embrasure (in a wall line), covered.
- [ ] Count the examples; download more blueprints if there are too few.
- [ ] Afterwards drop the defense categories from the layout model's set (frees it for structure).

### Layout model (side items)
- [ ] Fix the hydroponics rule in the next set config.
- [x] Sampling steps, v4 epoch 50, adjust 0.5, 64 samples on the same seed (`runs/v4_mdm/steps_s*`):

  | | real | 16 steps | 32 | 64 |
  |---|---|---|---|---|
  | flat: distance to real | | 20.1% | 24.7% | 34.6% |
  | flat: rooms per window | 6.0 | 5.5 | 4.2 | 3.8 |
  | flat: median room area | 24 | 23 | 24.5 | 30 |
  | flat: stray walls | 1.6% | 1.2% | 0.6% | 0.5% |
  | flat: doors in a wall line | 0.86 | 0.85 | 0.88 | 0.88 |
  | rock: distance to real | | 27.1% | 19.7% | 23.3% |

  More steps give cleaner walls (half the stray pieces, doors slightly better placed) but sparser bases: fewer,
  larger rooms on flat ground. Not a free gain; 16 stays. 32 steps with a lower adjustment (to win back the
  rooms) is worth one sweep later.
