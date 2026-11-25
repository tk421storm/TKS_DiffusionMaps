# v3 plan: more data, hallways, terrain

Written 2026-11-02. To do before the next training.

Open items moved to `docs/PLAN_v6.md` on 2026-11-24; this plan stays as the record.

## Data

- [x] Download the selection: 24,000 1.6 uploads and 6,000 1.5 uploads (`tools/rr_fetch.py`, `tools/README.md`). 29,999 saved, 1 missing.
- [x] Rerun the blueprint wealth action on the new files: 38,507 rows, every download parsed.
- [x] Unknown defs in the wealth action: hidden pipes, conduits, ducts and cables are ignored (no value, not unknown); defs named
      as walls are valued as granite block walls. Unknown floors have no value and don't affect the filter.
- [x] Rerun the wealth action with that change, then build with `snapshot_filter` in `configs/v3.json` (rows kept at least 90%,
      unknown defs at most 20%, at least 20 buildings): 30,861 of 38,507 kept (26,519 before the change). Set v3_48: 115,229
      train and 12,626 val windows from 21,477 blueprints (v2_48: 35,689 and 1,972).
- [x] Train/val split fixed: reading a truncated file dropped its `<world>` element, so 92% of blueprints had no colony and
      all went to one side (v2 sets too: their val was 5%, not 10%). `rr_snapshot.load` keeps it; the extract index was patched.
- [x] Training categories: modded walls and doors already come through as walls and doors from the blueprint's own flags.
      Terrain with "floor" in its name is now always floor (11 modded floors were read as natural ground).
- [x] Extract version 2: thing ids are uint32 (the downloads took the thing vocabulary past 65,535 names).
- [x] Extract, then build the set from `configs/v3.json` and train from `configs/train_v3.json`: val loss 0.3983 after 50
      epochs, exported to `Models/v3_mdm` (results in `docs/HISTORY.md`).

## Hallways

- [x] `hallway` category, rule in `tools/rooms.py`, thresholds in `configs/v3.json`: 4.0% of rooms on a sample of 1,418 snapshots.
- [x] Hallway cells come through the v3 set (0.11% of cells) and the training (samples 0.09%, real windows 0.09%).
- [ ] Check hallways in the in-game placement.

## Complete bases (room program)

Goal: every generated base has a kitchen, dining room, storage, utility, a prison and sleeping for its pawns. In game
(20 runs of v3) 73% of furnished rooms were bedrooms; a kitchen came up in 4 runs, storage in 5, utility never, and the
data has no prison label. Directions, cheapest first:

1. [x] Assign room types after generation (`Source/RoomPlanner.cs`): match the program to the enclosed rooms by size,
       model type and neighbours; resample when it doesn't fit. Prison = barracks with 2 prisoner beds; utility = a battery.
       `LayoutCheck . program`: whole program in 57 of 60 layouts (3, 6, 10 colonists); 3 short of beds.
   - [ ] Test in game (`program:` and `room roles:` log lines, prisoner beds, battery).
2. [ ] Shift the model's room mix while sampling: per-type logit bias (bedrooms down, dining and storage up), so it
       builds fewer, larger rooms for step 1 to work with. A setting, no training.
3. [ ] Seed room-type cells (inpainting) where placement matters, such as kitchen next to dining. Only if 1 and 2 leave
       the arrangement wrong; wall seeds showed seeds add rooms on top of the model's own.
4. [ ] Program as a model input (counts per type), one training run. Only if the above isn't enough.

Open: utility gets a battery for now (no vanilla role); prison doors are ordinary doors.

Repair seen in game with the plan: small gaps, doors side by side, loose walls.
- [x] Close room leaks, merge side-by-side doors, loose walls become cover (`LayoutRepair`, see HISTORY).
- [x] Second round: leaks up to 3 cells, loose lines hanging off buildings, misplaced doors (see HISTORY).
- [x] Floor outside rooms from the buildings (`FloorPlanner`): model floor kept only where sheltered, paths between doors.
- [ ] Check in game: gaps, doors, where the cover lands, paths.
- [ ] Defence pass, if the model's defences stay too sparse (about 2 cells per layout): place turrets and traps by rule,
      like the furniture pass.

## Whole bases (next training)

Training windows are 48x48 slices of bases (median base 60 cells across, only 38% fit in 48), so the model generates a
slice of a base: buildings run off the window edge and nothing tells it to finish the base. Tiles can't be scaled down
like an image (walls, doors and beds are 1 cell), so whole bases have to come from the data or the window. Options:

1. [ ] "Whole base" input flag: add windows that contain a whole base (all its buildings, centred, empty margin) with
       the flag on, keep the slices with the flag off; generate with it on. Same model size and cost; slices still teach
       local structure, whole windows teach closing the base off. At 48: 38% of blueprints have a whole-base window.
2. [ ] Bigger window (64: 54% of bases fit; 96: 76%). Cost grows with the area (64: about 1.8x, 96: 4x per window).
3. [ ] Two stages: a coarse plan of the whole base at low resolution (zones, buildings, room types per 4x4 block), then
       the detail model fills it window by window. The "shrink the face" idea, applied to the plan, not the tiles.
4. [ ] Outpainting: grow a base window by window from a centre, each new window conditioned on the overlap. Works with
       the current model, but nothing plans the whole.

Start with 1 (cheap, keeps all the data), possibly at 64; check in game how complete the bases look.

v4 (prepared 2026-11-04) is 1 and 2 together: set v4_64 (configs/v4.json, window 64, `whole_base` section) and
configs/train_v4.json (`whole_input`, whole windows twice per epoch, flag unknown for 10% of windows). The game always
asks for a whole base. Two stages (3) is the likely right answer for bases larger than the window; it stays the next
step after v4 is checked in game.

- [x] Set: whole-base windows and the `whole` array (tools/windows.py step 6)
- [x] Flag through model, training, sampling, export and the C# runtime (`whole` input, `whole_input` in the meta)
- [x] `edge_structure` metric (wall-like cells within 2 of the window edge): whole bases should keep off the edge
- [x] Train v4_mdm, compare with v3 (edge_structure, rooms, completeness), export
- [ ] Check v4 in game at 64

## Terrain

Result on world "david", 50% coverage: with Geological Landforms and Biome Transitions on, 9 of 10 judgeable 1.6 uploads match, and
2 of 65 older ones. The score is the share of unmined roof on generated mountain minus the share of open ground on it; a match is
at least 0.6.

- [x] Fix the map-removal crash in the terrain check (`MapDrawer.Dispose`, `Source/BlueprintActions.cs`). It costs the compared
      blueprints their summary lines and leaves a broken map being drawn.
- [ ] Keep one output folder per mod setup, so runs stop overwriting each other.
- [x] Add the match score to the terrain check summary (also `tools/terrain_score.py`, which rescores older runs).
- [ ] Rerun vanilla and the landform mods side by side, to see how many 1.6 uploads need the mods.
- [ ] Test other worlds, including non-default settings, before relying on the match rate. 2026-11-23, village 100%: 24 of
      61 judgeable 1.6 uploads match. The RealRuins build decides most of it (both worlds): 2.2.2.41710 20/31, 2.2.2.34661
      10/21, the launch build 2.2.2.16198 1/26, 2.2.2.23658 1/18, 2.1.x 0/27. 2026-11-24, village 50% (four unattended
      batches of 300 from the matching builds, about 13 s each): 1,312 compared, 743 judgeable, 372 match; 569 flat (no
      roof-only cells). Over all worlds 2.2.2.41710 207/403, 2.2.2.34661 183/361. Scores split in two: 299 at 0.8 or more,
      most of the rest -0.2 to 0.4. 129 matching blueprints left on village 50%.
- [x] Run batches unattended: `-terrainbatch=<save>` loads the save, runs one batch and quits; `tools/terrain_batches.ps1`
      restarts the game until the world is done (log in `runs/terrain_batches.log`).
- [ ] Generate worlds automatically from the selection's seed and coverage.
- [ ] Stop map generation once terrain is done. A full map takes about 8 s, about 27 hours for 12,000.
- [x] Water in the check: solid cells (buildings, floors, stored land terrain) on water here contradict the map, since
      only bridges go on water. Water score in `tools/terrain_score.py` and the in-game summary. 2026-11-24: water and
      mountain verdicts agree 140 of 206 times; mountain matches fail it on shallow water (rivers and coasts regenerate
      less exactly, some mods fill water), so water only vetoes. `--verified` writes `data/terrain_verified.txt`: mountain
      match and not contradicted by water, 377 blueprints.
- [x] Quick check of the installed v4 model on verified terrain (`train/terrain_quick_check.py`, 30 windows, 4 samples,
      game inputs). Players put 33% of their walls on the original mountain, 22% deeper than the game's 3-cell dig band;
      the model 13%, none deep, and about 40% fewer walls in dense mountain windows. Freeing all rock doesn't help: the
      model then ignores the mountain (in rock 30%, about chance), because training rock is only the rock players left
      (roof-only cells), so it never learned where to dig. Players' walls sit near the rock face at 1.05x chance, the
      model's at 0.75x. Water: too few windows (4 of 30) to say. The terrain input is what's missing for mountains.
- [ ] Verify per window instead of per blueprint (scratch test 2026-11-24, 64x64 windows at stride 32 with 20+ walls, newer
      builds only, null = terrain turned 180 degrees). Mountain: verified blueprints give 1,280 usable windows; blueprints
      that failed overall still give 265 matching windows (20% of their judgeable windows vs 3% by chance). Water can't
      verify a window alone (15% match by chance, 23% on failed blueprints) but can veto it, or mark only the water
      unknown. Next: make it a tool and calibrate the threshold for windows from failed blueprints.
- [ ] Turn matching terrain into the condition input (original rock incl. mined, water apart from other unbuildable
      ground, unknown for blueprints without verified terrain), gated per blueprint by `data/terrain_verified.txt`.
- [ ] Decide how training treats blueprints without terrain (1.5 and older, flat tiles, non-matches).
