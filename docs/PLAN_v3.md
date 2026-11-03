# v3 plan: more data, hallways, terrain

Written 2026-11-02. To do before the next training.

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
- [ ] Extract, then build the set from `configs/v3.json` and train from `configs/train_v3.json`.

## Hallways

- [x] `hallway` category, rule in `tools/rooms.py`, thresholds in `configs/v3.json`: 4.0% of rooms on a sample of 1,418 snapshots.
- [ ] Check that hallway cells come through the v3 set, the training and the in-game placement.

## Terrain

Result on world "david", 50% coverage: with Geological Landforms and Biome Transitions on, 9 of 10 judgeable 1.6 uploads match, and
2 of 65 older ones. The score is the share of unmined roof on generated mountain minus the share of open ground on it; a match is
at least 0.6.

- [ ] Fix the map-removal crash in the terrain check (`MapDrawer.Dispose`, `Source/BlueprintActions.cs`). It costs the compared
      blueprints their summary lines and leaves a broken map being drawn.
- [ ] Keep one output folder per mod setup, so runs stop overwriting each other.
- [ ] Add the match score to the terrain check summary.
- [ ] Rerun vanilla and the landform mods side by side, to see how many 1.6 uploads need the mods.
- [ ] Test other worlds, including non-default settings, before relying on the match rate.
- [ ] Generate worlds automatically from the selection's seed and coverage.
- [ ] Stop map generation once terrain is done. A full map takes about 8 s, about 27 hours for 12,000.
- [ ] Turn matching terrain into the condition input (rock, water), gated per blueprint by the score.
- [ ] Decide how training treats blueprints without terrain (1.5 and older, flat tiles, non-matches).
