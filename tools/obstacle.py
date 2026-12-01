"""The "before" obstacle layer of a snapshot (v8): natural rock and water as the map was before the player dug in or
bridged; cells a pawn can't walk without digging or bridging. Built by windows.py (config "obstacle" section) from a
stage-1 extract.

- standing rock: the mountain blobs, by the fixed rule (tools/rock_rebuild.py: also a roof blob with roofed cells 7+
  cells from every wall and thing; the old segment.mountain_labels rule dropped dug-in bases whose tunnels line the blob
  with walls: 60% of the true rock found, 74% with the fix, 2026-11-30)
- before: verified blueprints (data/terrain_verified.txt, in-game terrain check) take the true terrain from
  data/terrain/<name>.txt: rock (M m r C c), water (W w) and soft ground (','), all one obstacle (the user, 2026-11-30:
  rock is dug, water is bridged; both are something to build around and into). The rest: the rebuild of
  tools/rock_rebuild.py (standing rock closed 10 times within roofed cells, plus roofed rooms whose walls mostly touch
  rock, 6 passes; on the verified maps it finds 82% of the true rock against 60% before, 96% of it right).
known = 1 where the true terrain was used.
"""
import os
import types

import numpy as np
from scipy import ndimage

import rock_rebuild
import rr_snapshot

HERE = os.path.dirname(os.path.abspath(__file__))
REBUILD = (10, "roofed_rooms6")
TRUTH = set("MmrCcWw,")


class Obstacles:
    def __init__(self, vocab, cfg):
        ed = vocab["edifice"]["names"]
        te = vocab["terrain"]["names"]
        self.smooth = np.array([bool(n) and n.startswith("Smoothed") for n in ed], bool)
        self.bridge = np.array([bool(n) and "Bridge" in n for n in te], bool)
        self.natural = np.array([bool(n) and (n in rr_snapshot.NATURAL_TERRAIN
                                              or n.endswith(rr_snapshot.NATURAL_TERRAIN_SUFFIXES)) for n in te], bool)
        root = os.path.join(HERE, "..")
        self.terrain_dir = os.path.join(root, cfg.get("terrain_dir", "data/terrain"))
        vf = os.path.join(root, cfg.get("verified", "data/terrain_verified.txt"))
        self.verified = set(l.strip() for l in open(vf, encoding="utf-8") if l.strip()) if os.path.exists(vf) else set()
        self.use_truth = cfg.get("truth", True)

    def grids(self, e):
        """The extract as the rr_snapshot.Grids attributes rock_rebuild works on."""
        flag = e["edifice_flag"]
        g = types.SimpleNamespace()
        g.smooth = self.smooth[e["edifice_id"]] & ((flag & 1) > 0)
        g.wall = (flag & 1) > 0
        g.door = (flag & 2) > 0
        g.raw_rock = np.zeros_like(g.wall)
        g.barrier = g.wall | g.door
        g.roof = e["roof"].astype(bool)
        tid = e["terrain_id"]
        g.floor = (tid > 0) & ~self.natural[tid]
        g.bridge = self.bridge[tid]
        g.things = g.barrier.copy()
        t = e["things"]
        if len(t):
            g.things[t["z"], t["x"]] = True
        g.height, g.width = g.wall.shape
        valid = e["valid"].astype(bool)
        g.usable_height = int(valid.any(1).nonzero()[0].max()) + 1 if valid.any() else 0
        g.truncated = g.usable_height < g.height
        g.natural_terrain_cells = 0
        return g

    def truth(self, sid, shape):
        """(obstacle mask, rows covered) from the in-game terrain check, or None."""
        if not self.use_truth or sid not in self.verified:
            return None
        p = os.path.join(self.terrain_dir, sid + ".txt")
        if not os.path.exists(p):
            return None
        lines = [l for l in open(p, encoding="utf-8").read().split("\n")[1:] if l]
        H, W = shape
        out = np.zeros(shape, bool)
        for z, l in enumerate(lines[:H]):
            row = np.array([c in TRUTH for c in l[:W]], bool)
            out[z, :len(row)] = row
        return out, min(len(lines), H)

    def layers(self, sid, e):
        """(mountain blobs by the fixed rule, grown like extract's; before obstacle; known flag)."""
        g = self.grids(e)
        rock0 = rock_rebuild.after_rock(g, "new")
        mountain = rock0.copy()
        if mountain.any():
            mountain = ndimage.binary_dilation(mountain, rock_rebuild.K8, iterations=2)
        g.free = rock_rebuild.free_buildings(g)
        before = rock_rebuild.rebuild(g, rock0, *REBUILD)
        t = self.truth(sid, before.shape)
        known = 0
        if t is not None:
            mask, rows = t
            before[:rows] = mask[:rows]
            known = 1
        return mountain, before, known
