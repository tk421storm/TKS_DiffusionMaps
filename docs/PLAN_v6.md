# v6 plan: terrain-aware layouts

Written 2026-11-24. Takes over the open items of `docs/PLAN_v3.md` and `docs/PLAN_v5.md`. Those stay as the record of
what was done; their open items are listed here (section "Carried over") and tracked here from now on.

Goal: the layout model gets the map's real terrain (the mountain before mining, water, unbuildable ground) and learns
where players dig into rock, build around water and bridge it. Today it can't: training rock is only the rock players
left (roof-only cells), so the model never saw where they dug.

## What already works (no changes needed)

From earlier plans; build on these, don't redo them:

- **Condition input** (`docs/PLAN_v2.md` sections 2-3): a per-cell `cond` grid with its own embedding, block masks in
  training, density and whole-base flags beside it. Model, training, ONNX export and the C# runtime all read the
  number of classes from `model_meta.json`, so more classes are a config change, not a new mechanism.
- **Data** (`docs/PLAN_v3.md`, Data): 38,507 blueprints, `snapshot_filter`, extract version 2, train/val split by
  colony. Hallways, room program (`RoomPlanner`), repair and `FloorPlanner` are done.
- **Whole bases** (PLAN_v3, v4): 64 window and the whole-base flag; `Models/v4_mdm` is installed.
- **Furniture** (PLAN_v5): `f1_mdm` trained and installed, `RoomFurnisher` fills the rest.
- **Terrain check** (PLAN_v3, Terrain):
  - The in-game check regenerates each blueprint's map (dev action, `Source/BlueprintActions.cs`).
  - Outputs go to `data/terrain/` (terrain grids) and `data/terrain_check/` (side by side).
  - Batches run unattended: `-terrainbatch=<save>` with `tools/terrain_batches.ps1`.
  - `tools/terrain_score.py` gives the mountain score and the water veto, and `--verified` writes
    `data/terrain_verified.txt`.
- **Baseline for terrain**: `train/terrain_quick_check.py` measures the installed model against players' walls on
  verified terrain (game inputs, dig band settable).
- **RealRuins data**: the raw `.bp` downloads (re-downloadable by id, kept out for space) and the database dump behind
  `data/gamemap.csv` (given privately, promised to stay out of git) stay in the gitignored `data/`. Large derived data
  (extracts, window sets) stays there too, for space. Reports, pictures and small tables made from the data can go in
  git: report snapshots go to `docs/history/<topic>/<date>_<name>/` (clarified 2026-11-24).

## Where we are (2026-11-24)

- **Reproduction needs the landform mods and a newer RealRuins build.** With Geological Landforms and Biome
  Transitions, uploads from RealRuins 2.2.2.41710 (214 of 412 judgeable) and 2.2.2.34661 (185 of 367) reproduce their
  terrain. The 1.6 launch build and older ones almost never do.
- **Verified so far:** 377 blueprints (village 50% and 100%, david 50%).
- **Per window** (scratch test, 64x64 windows at stride 32 with 20+ walls):
  - 1,280 usable windows come from verified blueprints.
  - 265 more come from blueprints that failed overall: 20% of their judgeable windows match, against 3% by chance
    (terrain turned 180 degrees).
  - Water alone matches 15% by chance, so it only vetoes.
- **The v4 model on verified terrain** (30 windows):
  - Players put 33% of their walls on the original mountain, 22% deeper than the game's 3-cell dig band. The model
    puts 13% there, none of it deep.
  - The model builds about 40% fewer walls in dense mountain windows.
  - Freeing all rock makes the model ignore the mountain.
  - Too few windows near water to say anything.
- **Download index:** `data/gamemap.csv` lists 578k uploads from the two matching builds.
  - Village (1,387) was the largest world. Next are blood 1,249, town 1,137, white 1,048, guts 984, and more than ten
    worlds with 840-960 each, all at coverage 50 and map size 250.
  - Three 1.6 builds are untested (only 1-2 judged each): 2.2.2.41846 (96k uploads), 2.2.2.36610 (76k), 2.2.2.41915
    (75k).

## Steps

### 0. Game version

Steam started updating RimWorld to 1.7 (5014) on 2026-11-24. All terrain data so far is from 1.6, and the newest upload
in the index is from 2026-10-29 (1.6).

- [ ] Once the update is done: build (the in-game water column is written but not compiled), check that the mod and
      the dev actions load.
- [ ] Decide how to run terrain batches: keep a 1.6 install (Steam betas) or check that 1.7 with the landform mods
      still reproduces 1.6 uploads. Test: one batch of already verified village blueprints, which should match again.
      This depends on the landform mods supporting 1.7.

### 1. More terrain data

- [ ] Test the three untested builds with one batch on village 50% (they are not in `MatchingBuilds` yet; make the
      list a setting). If they match like 41710 and 34661, the pool grows by about 45%.
- [ ] Finish village 50% (129 left).
- [ ] Next worlds from `data/gamemap.csv`, largest first: blood, town, white, guts (coverage 50, map 250). For each:
      create the world with the landform mods, settle, save, let RealRuins download, run `tools/terrain_batches.ps1`.
      About one night per world for roughly 300 verified blueprints.
- [ ] Generate worlds automatically from seed and coverage (from PLAN_v3).
- [ ] Stop map generation once terrain is done. Faster batches (from PLAN_v3).
- [ ] One output folder per mod setup (from PLAN_v3).
- [ ] Later: vanilla against the landform mods side by side (from PLAN_v3). Needed only if the mods must be optional
      in game.

### 2. Per-window verification

- [ ] `tools/terrain_windows.py`, from the scratch test. Per blueprint, a terrain grid plus a per-cell "known" mask:
  - mountain verified per window;
  - water vetoed per window, either dropping the window or marking only its water unknown;
  - everything else unknown.
- [ ] Calibrate the mountain threshold for windows from failed blueprints against the 180-degree null (now 0.6, about
      50 of 265 could be chance).
- [ ] Count the usable windows after the calibration and step 1.

### 3. Condition input v2 (next set and fine-tune)

- [ ] Classes: 0 free, 1 rock (original mountain, mined parts included), 2 unbuildable (soft ground, cave roof,
      outside the map), 3 water, 4 unknown.
- [ ] Decouple "fixed" from the condition. Today every non-zero cond cell is fixed as empty (`ort_sample`, C#
      `LayoutModel.Sample`, training masks). Under v2 only unbuildable is fixed: the model may build on rock (digging)
      and on water (bridges, `GenerateOptions.allowBridges`).
- [ ] Decide what blueprints without verified terrain get. The proposal is unknown everywhere: their roof-only rock is
      exactly the bias we want to remove. Alternative: rock where roof-only, unknown elsewhere. Check both on the
      quick-check windows if the first loses mountain behaviour.
- [ ] Hydroponics rule fix (PLAN_v5, `(?<!Hydroponics)Basin`) in the same set config.
- [ ] Fine-tune from v4 (cond embedding grows to 5 rows; the new rows start fresh), verified windows oversampled. Train
      from scratch only if the fine-tune doesn't take the input.

### 4. Evaluation

- [ ] `train/terrain_quick_check.py` on held-out verified windows (val colonies only): walls in rock, deep in rock,
      near the rock face, near and on water, walls per window. Target: close to the players' numbers.
- [ ] 16 against 32 sampling steps (PLAN_v5: rock windows were closest to real at 32).
- [ ] No loss on flat ground: distance to real, rooms, edge structure against v4.

### 5. Game

- [ ] `LayoutPlacer` gives the real terrain: all natural rock as rock with no dig band (the model decides), water as
      water, and the rest of today's obstacles as unbuildable. `digDepth` stays for v2b-v4 models.
- [ ] Mined rock: cells the model builds on get mined out, as with the dig band now.
- [ ] LayoutCheck parity with Python, then an in-game test on mountain and river tiles.

## Carried over

Open items from earlier plans, unchanged:

- **In-game checks**, waiting for step 0:
  - furniture model: rooms of each type, odd defs, spawn failures; also the fixes for wall attachments, guest beds,
    sparse rooms and def weights (PLAN_v5);
  - room program (`program:` and `room roles:` lines, prisoner beds, battery), hallways, repair (gaps, doors, cover,
    paths), v4 at 64 (PLAN_v3).
- **Room mix**: per-type logit bias while sampling, room-type seeds, program as input, cheapest first (PLAN_v3,
  complete bases 2-4).
- **Furniture, later**: fewer orphan covered cells, lights and climate at half their real share, stuff choice per piece
  (PLAN_v5).
- **Defense model** (PLAN_v5):
  - the set (whole bases with a 12-cell margin, budget bucket);
  - its tokens;
  - the count of examples;
  - then the defense categories leave the layout set.

  Defense depends on terrain (killboxes in mountains, chokepoints at water), so it should take the cond v2 input and
  use verified terrain where there is some. Until then, a rule pass if the model's defense stays too sparse
  (PLAN_v3).
- **Exposed sides** (proposed 2026-11-24): four inputs per window, one per side (N, E, S, W): 1 exposed (beyond that
  edge the base thins out, so this is the player-designed outside), 0 more base, 2 unknown.
  - **Layout model**: generate with chosen sides exposed, so those sides get finished exteriors. This generalises the
    whole-base flag, which is all four exposed.
  - **Defense model**: the same four values were meant to say which sides to defend; the check below doesn't support
    that.
  - **Labels**: structure share in a strip beyond each edge (about 16 cells) against a threshold. Beyond the snapshot
    rectangle the label is unknown, not exposed: RealRuins didn't capture that ground. Sides against rock or the map
    edge could get their own value later.
  - **Augmentation**: turns and flips have to permute the four values with the grid.
  - **In game**: sides facing a cliff, the map edge or another generated window are not exposed; the rest are.
  - **Checked 2026-11-24** (`tools/exposure_survey.py`, 30,861 snapshots, 100,915 slice windows at 64, strip 16):
    - Common enough to learn: 75% of windows have at least one exposed side; 21% of sides are unknown.
    - Exposed sides hold the player-designed outside: 17.0 embrasures per 1,000 wall cells against 9.7 on sides with
      more base, and 34% of their band's walls face out against 19%.
    - They don't hold more defense. Per side (band plus strip), exposed 4.6 cells against 8.3. Paired within the same
      window: 8.3 against 12.0, with the exposed side ahead in only 33% of windows. Labels from the base's hull
      (courtyards count as base) give the same result.
    - The reason (scratch `defense_hull.py`): 24-38% of defense sits inside the hull (courtyards, compounds, between
      buildings), and the rest rings the hull (cover: 30% within 3 cells, 23% at 3-8, 22% beyond 8), all the way
      around rather than toward the window's open side.
    - So: exposed sides suit the **layout model** (exterior walls, embrasures). For the **defense model**, the sides
      are not a "defend here" signal. Direction more likely follows terrain and approach (the mountain side needs
      none); test that on verified terrain windows.
- **Defense spread, no killboxes** (decided 2026-11-24): generated defense spreads evenly around the exposed parts of
  the generated layout. It must not copy killboxes, where players leave one door open so the pathing funnels raids into
  a heavily defended spot.
  - The amount **and where it goes** come from C#. A budget (faction tech, wealth) is split over the exposed sections
    of the layout's hull by their length. The model fills each section locally by inpainting: how cover, traps and
    turrets sit against a wall. It never decides that one section gets everything.
  - Training: decided 2026-11-24 to mark killbox **regions** "concentrated" and keep the rest of each base as it is,
    sampling with "spread". Detection: `tools/killbox_detect.py`.
    - A region is a killbox when it packs at least 8 turrets and traps within 6 cells, its defense within 10 cells
      is at least 3x as dense as an even spread over the base's defensive ring, and a way in (outer door or gap in
      the outline) is within 12 cells.
    - First run: 6,110 killbox regions in 4,019 of 11,921 bases with at least 5 turrets and traps (34%).
    - Report for checking by eye: `data/killbox/report.html`.
    - Dropped after looking at the pictures: "few ways in" and "walled in" tests (most bases aren't fully walled, so
      they rejected clear killboxes), and whole-base tests (share of all defense, rest of the outline bare), which
      missed killboxes in large bases that also defend elsewhere.
    - User labels on 48 random detections: 20 killboxes, the rest trap fields or turret clusters in front of an
      entrance. Killboxes sit inside the base's hull in a walled corridor or room, so two tests were added: at least
      40% of the turrets and traps inside the hull, at least 10% of the region wall (17 of 20 kept, 4 of 28 let
      through). Now 2,565 regions in 2,018 bases (17%). Snapshots and labels in `docs/history/killbox/<date>_*/`, the rounds
      in `docs/HISTORY.md`.
    - [x] Checked on a fresh random sample (`docs/history/killbox/2026-11-24_v5_inside_walled/report.html`, seed 11):
      the user found it almost flawless, 2-3 marginal matches; one card (B8) was a gravship, see below.
- **Gravships** (`tools/gravship_detect.py`, report `docs/history/gravship/<date>_*/`): a ship's layout is not a base's.
  Ship cells: substructure terrain and gravship hull / thrusters, closed and filled (players floor over the
  substructure, so the ship's rooms are what the hull encloses). First run: 8,442 of 38,507 snapshots hold a gravship
  (11.6M cells), 5,594 of them nothing else; 1,801 at a permanent base (rooms outside the ship, mostly roofed), 1,047
  with only ruins outside (temporary maps). Save Our Ship 2 ships in 329 more.
    - v1 labels (user): 13 cards showed only part of a ship (floored-over substructure, ordinary walls). v2 grows
      each ship over the structure joined to it: 6,100 ship only, 1,469 at a base, 904 with ruins only; ship cells
      12.3M -> 13.4M. Report `docs/history/gravship/2026-11-24_v2_grown/`.
    - [x] v2 checked by the user: 1-2 false positives, Save Our Ship 2 detection good. Filter complete.
    - [x] In `tools/windows.py` (`configs/v5.json`, section "gravship"): ship-only snapshots left out (4,544 of
      those passing the filter), ship cells out of the loss and not structure (`data/gravship/masks.npz`).
- **Fleshmass** (Anomaly; found on gravship card B5 of v2, where it covered most of the map in strands): not
  player-built. `natural_edifices` in `configs/v5.json` (fleshmass, nerve bundles, hearts, noctolith and mod
  variants): category empty, treated as rock (bounds rooms, cond 1, out of the loss). 21,000 cells in the v5 preview.
- **v5 preview set** (`data/sets/v5_64_preview`, 2026-11-24): v4 plus fleshmass as ground, gravships, killbox regions
  out of the loss (disc of 14 cells), and `exposed` [N, 4] (N, E, S, W: 0 base, 1 exposed, 2 unknown) and
  `killbox` [N] per window.
    - Exposure v2 after the user's check of the first report (a rock side labelled exposed; a whole base with
      barricades all round labelled unknown on three sides): four values (0 base, 1 exposed, 2 unknown, 3 blocked),
      strip 32 cells; blocked when rock fills the window's 16-cell edge band and the captured strip beyond; ground
      outside the captured rectangle is open ground unless the base runs up to that capture edge (or the download was
      cut); windows with under 100 base cells all unknown (15%); whole-base windows exposed on every side not
      blocked. Report `docs/history/sets/2026-11-24_v5_preview_exposure2/`.
    - Decided with the user 2026-11-24: cut pieces stay in the loss when every side they cross is labelled base,
      and are masked when they cross an exposed, unknown or blocked side (`keep_cut_on_base`). And beyond the
      captured rectangle the last captured rock is stretched outward (`stretch_rock`; the user's card A24, a window
      past a rock edge, was "exposed" and is now blocked). Result: out of the loss 6.7% -> 1.2%, wall and door cells
      in the loss 17.3M -> 45.6M, windows 130,693 -> 233,385 (big-base interiors now pass), whole-base 10,755.
      Report `docs/history/sets/2026-11-24_v5_preview_keepcut/` (sections G-I).
    - Edge fix (user's cards A30, A9, A8, A6, A3, C3: rock stopping in a straight line short of the north and east
      edges): not a RealRuins version, our parser. Blueprints hold cells 0 .. width - 2 (97-100% in every version);
      `tools/rr_snapshot.py` read width + 1 since the first commit, so every grid had two empty columns east and rows
      north (no roof, so no rock, and buildings at the real edge were never `clipped_at_edge`). Extract version 3
      re-extracted all 38,507; gravships, killboxes (2,551 regions) and the set redone: 230,899 windows, whole-base
      10,614, blocked sides 24,799 -> 29,321. Report and before/after of the cards in
      `docs/history/sets/2026-11-24_v5_preview_edgefix/`.
    - Mountain at the capture edge (user's card A6, a base dug into a mountain lost its mountain after the edge fix):
      `segment.mountain_labels` drops roof blobs whose edge is mostly wall-lined, and the grid border did not count
      as edge, so a mountain cut by the capture read as a leaking constructed roof. The border now counts as unwalled
      edge (extract v4, all re-extracted): rock 8.1% -> 9.7% of cells, blocked sides 29,321 -> 38,216, 225,782
      windows, 2,529 killbox regions.
    - Proposal (user, 2026-11-24): side labels per quarter, `exposed_q` [N, 4, 4] (N and S west to east, E and W
      south to north), same rules per 16-cell segment against the whole window's base share. 52% of sides have mixed
      quarters; quarter labels 30% base, 42% exposed, 22% unknown, 7% blocked. Report (section J: mixed sides)
      `docs/history/sets/2026-11-24_v5_preview_quarters/`.
    - Blocked before the little-base rule (user's cards A4, A12: windows with under 100 base cells were unknown on
      every side even against rock): rock is terrain and needs no base, so blocked applies first; only base and
      exposed need min_base. Windows unknown all round 15% -> 4.5%. Report
      `docs/history/sets/2026-11-24_v5_preview_quarters2/`.
    - [x] Decided 2026-11-24 (user): quarters are the model input, and keep_cut_on_base tests the quarters a cut
      piece leaves through (`edge_quarters`; 226,422 windows, out of the loss 1.2%). Training: `edge_input` (band,
      e.g. 8) in the train config turns `exposed_q` into a grid (`data.edge_index`: cells within the band of an edge
      carry their quarter's label + 1), embedded and added to the token embedding like cond, so turns and flips
      need nothing extra; `edge_drop` 0.1; whole-base samples get every quarter exposed. ONNX input `edge` (int64
      [batch, H, W]); smoke test on CPU passed (ONNX vs PyTorch 1.7e-5). Layout cells are now uint8 on the device
      (225k windows: 0.9 GB instead of 7.4 GB). Report `docs/history/sets/2026-11-24_v5_preview_quarter_keepcut/`.
    - [ ] C#: `LayoutModel.Sample` / `LayoutPlacer` build the edge grid (blocked where the map is rock or edge,
      base where another generated window borders, else exposed).
    - [ ] Quality: guide training toward better bases and windows (the user, 2026-11-24; replaces "the share of
      big-base interiors"). Wealth was only ever used in the snapshot filter, never as a weight.
    - Decided 2026-11-24 (user): a quality input, like density (a bucket per window in training, chosen in game),
      first from wealth alone. `tools/quality_score.py`: wealth percentile among bases of the same tech level
      (highest research; none = neolithic; medians 12k medieval, 45k industrial, 248k spacer, 372k ultra), quartile
      buckets. Log wealth correlates 0.82 with log building count. Report `docs/history/quality/2026-11-24_v1_wealth/`.
    - User check: wealth alone misses some (Q1-11, Q1-12: large spacer bases with 1,500-2,800 buildings ranked low,
      because spacer bases are judged against a 121k bottom-quarter edge). Report v2 adds base density (structure
      cells / the base's outline) and a combined score: density runs against wealth (-0.40) and rewards scraps (a
      wall line or a broken perimeter wall is nearly all structure inside its own outline). Not usable as it is.
      Report `docs/history/quality/2026-11-24_v2_wealth_density/`.
    - v3 (user): wealth = installed buildings + floors only (items left out: stockpiles, and the RealRuins bug that
      fills ruins with random high-value objects; minified things are items in the wealth action, so they are out
      too). Medians: 1.1k neolithic, 4.1k medieval, 18k industrial, 88k spacer, 115k ultra. 36% of bases change
      bucket; correlation with building count rises to 0.92; density still runs against it (-0.43). User cards:
      B37DBD16 bucket 1 -> 2, 12986D21 stays 1. Report `docs/history/quality/2026-11-24_v3_installed_wealth/`.
    - v4 (user: per window, add the room measure, drop density): `tools/window_quality.py`. Window wealth =
      installed buildings + floors on the window's loss cells, percentile within tech level (medians 1.6k neolithic,
      3.2k medieval, 6.5k industrial, 14k spacer, 18k ultra). Room = share of the window's walls, doors, embrasures
      and wall-mounted cells touching a (roofed) room. Correlation 0.17: they measure different things (amount
      built vs. finished). 32 min for 226k windows. Report `docs/history/quality/2026-11-24_v4_window_wealth_rooms/`.
    - v5 (user, HL cards): room = walls touching an enclosed space, roofed or not. In the set: one-cell wall gaps
      closed with walls (`close_gaps`; 86% hold nothing in the blueprints, 897k cells), coolers, vents, heaters and
      windows read as walls (wall_mounted now empty), and a door rule bug fixed (categories.py DOOR_SHARE: every
      Autodoor and modded double door was a wall, as 18 of 528k cells lacked isDoor). Set: 224,398 windows,
      door cells in the loss 2.01M -> 2.21M. Room scores sit high (quartile edges 0.55 / 0.76 / 0.92), so
      decent windows at 0.5 land in the bottom quarter; correlation with wealth 0.09. Variants tested on the HL
      cards: count only wall cells with an open face (thick walls), enclosed spaces up to 2,500 cells (halls).
      Report `docs/history/quality/2026-11-24_v5_enclosed_rooms/`.
    - R4 check (user: R4-9 at 1.0): the room value is a share of the window's walls, so a window with one small box
      and nothing else scores 1.0 (R4-9: 28 wall cells, one 35-cell box). 9 of the 15 R4 cards are near-empty
      windows. Proposed instead: walled area = cells of the window inside spaces walled in on every side (roofed or
      not, 4-2,500 cells, walls/doors at least half of the border, so rock pockets drop out). On R4: 35-180 cells
      for the sparse windows, 596-1,270 for the built-up ones (R4-4, 5, 7, 12, 15).
      `docs/history/quality/2026-11-24_v5_enclosed_rooms/R4_room_measure*.png`.
    - Walled area adopted (user, 2026-11-24, after the R4 and HL checks:
      `docs/history/quality/2026-11-24_v5_enclosed_rooms/R4_walled_area.png`, `HL_walled_area.png`). Room =
      cells inside walled spaces (4-2,500 cells, roofed or not, walls/doors at least half the border). A shared
      wall now counts for both spaces (it had made R4-7's corridor look rock-bounded). Full rescore:
      `docs/history/quality/2026-11-24_v6_walled_area/`.
    - Full rescore: walled-area quartile edges 91 / 221 / 514 cells, 0.8% of windows have none; correlation with
      the wealth score 0.74 (the share measure had 0.09). Corners shrink to ~1k windows each (W4 R1 1,217,
      W1 R4 975). HL now = rich windows with open or broken walls; LH = walled but plain (bare rooms, big walled
      curves cut by the window).
    - Quality input decided (user, 2026-11-24): one combined score, (1.0 room + 0.8 wealth percentile) / 1.8,
      ranked into quartiles (`quality_score`, `quality_bucket`; `window_quality.py --combine --room-weight
      --wealth-weight` recomputes it in seconds, the balance may change). Correlates 0.95 with room, 0.92 with
      wealth; no window moves more than two buckets from either.
    - [x] Quality in the set: `window_quality.py` writes `<set>/quality.npz` (bucket per window plus the sources it
      was scored on; training refuses a recut set). Training: `quality_buckets` 4, `quality_drop` 0.2,
      `sample_quality` 3 (evaluation samples ask for the best bucket, so their distances are not directly comparable
      with v4's). ONNX input `quality` (int64 [batch], 4 = unknown).
    - [x] `configs/train_v5.json`: fine-tune from v4 (`init_from` runs/v4_mdm/ckpt_last.pt, EMA weights; only the edge
      and quality embeddings start fresh), lr 2e-4, 20 epochs, evaluation every 5. CPU smoke test passed (loss 0.85
      at v4 weights, ONNX within 3.4e-4).
    - [x] C#: `LayoutModel` feeds `edge` and `quality`; edge labels read from the map (`EdgeLabels`); v5 installed
      (2026-11-25), dev window "Generate base..." and the "Display edge values" setting to check the labels in game.
    - [x] In-game test of v5: door speckle and marsh read as open ground; both fixed (HISTORY, 2026-11-25 and 29).
    - [x] v6 trained from scratch on the clean set and installed (HISTORY, 2026-11-29).
    - [ ] In-game test of v6.
    - [ ] Extract the newer downloads (needs the "Blueprint wealth and defs" action first), then the verified terrain
      covers enough windows to start cond v2 (step 3).
    - Overnight 2026-11-24: `tools/overnight_v5.ps1` trains v5 in the background while RimWorld first runs one batch
      on village 50% with the untested builds (`-terrainbuilds`, new; `terrain_batches.ps1 -Builds`; 98 eligible
      uploads, about 10 checked in the evening), then terrain batches of 100 on the new world blood 50%
      (`-terrainbatchsize`, new). Village's blueprints are backed up in `data/raw/rr_game/village-250-50` (not in git),
      so blood's download can't remove them; the next extraction will also pick up those copies and 1,100 loose
      game-folder blueprints that were missing from `data/raw`.
    - Dropped (user, 2026-11-24): a limit on how much of a window may lie outside the capture. A sliver can hold good
      building data, and the edge labels tell the model what is beyond. 130,693 windows (v4 137,655) from 26,317 snapshots; 4,308 windows lost a killbox region,
  3,559 a ship. Picture report `docs/history/sets/2026-11-24_v5_preview/`. Not yet: cond v2 (step 3), the training
  code for the new inputs (turns and flips must permute the four sides).
  - The layout model shouldn't learn killbox funnels either (long corridors from one outer door). Check the same measure
    on its windows.
- **Embrasures** (checked 2026-11-24):
  - The layout model has them: category `embrasure` (structure). Any def with "Embrasure" in its name that the
    blueprint flags as a wall counts.
  - About 40 defs in the data, about 370,000 pieces. The largest are CE_Embrasure 69k, ED_Embrasure 48k,
    SeamlessEmbrasure_Letterbox 21k, Embrasure 19k and DankPyon_CastleWallEmbrasures 19k; castle, palisade and bunker
    variants follow. Not rare, but spread over many mods.
  - In game `LayoutPlacer` lays them as plain walls ("no embrasure in the base game").
  - [ ] Place a loaded embrasure def when there is one. The installed `Mods/Embrasures` adds `CCP_Embrasure`
    ("Matching Embrasures - Forked"). Pick the first loaded def from a list of known names, otherwise any wall-like def
    named "Embrasure"; a wall if none.
- **Sampling**: 32 steps with a lower adjustment, one sweep (PLAN_v5).
- **Bases larger than the window**: two stages (coarse plan, then detail), the step after whole bases (PLAN_v3,
  option 3).
- `Models/f1_mdm/class_defs.json` (def shares derived from RealRuins data): fine for git under the 2026-11-24 rule
  (derived, not raw blueprints or the dump); commit it with the f1 model files.

## Faction bases: the settlement brief (2026-11-29)

Vanilla gives faction generation the faction (tech level, ideology, xenotypes), the tile, a defender budget and the bed
count that budget buys; it has no prisons and only barracks.

- [x] `SettlementBrief` (Source/SettlementBrief.cs): population and xenotypes, climate, hydroponics / cooling / heating
  flags, rooms, and a `SecurityBrief` (tech level, points, loot value) for the later security step. Farms are a post step.
- [x] Room rules in XML (`1.6/Defs/SettlementRooms.xml`, `RoomRuleDef`): mixed sleeping quarters (decided with the user).
- [x] Dev action "Settlement brief (log)..." run on 33 factions: 10-21 rooms, 5-24 beds, 283-564+ floor cells; every
  faction gets a temple, 24 get slave quarters; no sanguophages rolled.
- [x] RoomPlanner takes the brief (required first, larger first; a room 75% of the asked size will do), the furnisher
  places a rule's `things`, "Generate base..." has "settlement brief" as its default room plan.
- [x] Fit of v6 to the 33 briefs, 64 layouts each (`LayoutCheck . brief <file>`), density 4 (the densest):

  | quality | typed rooms (16.3 asked) | all required, 1 layout | all required, best of 4 | everything, best of 4 |
  |---|---|---|---|---|
  | 3 | 14.3 | 53% | 96% | 66% |
  | 2 | 10.6 | 29% | 79% | 33% |
  | 1 | 8.1 | 10% | 35% | 16% |

  Most often missing: bedrooms (0.9 a layout), then the optional rooms. The limit is how many rooms the model draws.
- [ ] Check the furnished brief rooms in game.
- [ ] v7: give the model the room list as an input. Test run v7r_mdm (overnight 2026-11-29, `tools/overnight_v7.ps1`):
  fine-tune from v6 with `rooms` (rooms per type, `train/rooms.py`: enclosed, 4-150 cells, typed by the most common
  room-type cell, as RoomPlanner sees them; capped at 12; all unknown for 20% of windows, each type unknown for 25%).
  The table starts at zero, so the run begins exactly at v6 (CPU smoke test). Every 4 epochs `rooms_follow_eNNN.json`:
  64 whole val windows sampled with their own counts and without, error against the counts. Whole bases average 5.1
  counted rooms, quality-3 whole bases 12.4 (27% have 16 or more; the briefs ask 10-21).
- [x] Water in game (user, 2026-11-29: impassable like rock first, no new category): water and soft ground that a heavy
  bridge can take go to the model as rock, so the dig band applies; where the layout builds on them a heavy bridge goes
  under it. Unbridgeable ground, caves and off-map cells stay blocked. Edges already counted water as blocked.
  Not yet seen in game.
- [ ] Overnight 2026-11-29: terrain batches on the rest of blood 50% (backed up to `data/raw/rr_game/blood-250-50`),
  then town 50%. Verified now 597, 138 with 2%+ water, 41 with 10%+.
- [ ] Hook into faction base generation in place of vanilla's.
