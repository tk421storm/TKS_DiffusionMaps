"""Window set loading for training: everything goes to the device once, augmentation happens there.

Keeping the whole set on the GPU matters under WSL: per-step host->device copies hung the GPU bridge
(vmbus_teardown_gpadl) on Windows 10. v1 is ~6k windows x 48x48, about 14 MB plus masks.

v2 sets also hold `cond` (0 free, 1 rock); older sets get all zeros. Density: each window's share of structure
cells, bucketed by edges taken from the train set (`density_edges`).
v4 sets also hold `whole` (1 = the window holds a whole base, 0 = a slice); older sets get all zeros.
v5 sets also hold `exposed_q` (N, 4, 4): per window side (N, E, S, W) and quarter (N and S west to east, E and W
south to north) 0 base, 1 exposed, 2 unknown, 3 blocked (tools/windows.py). With set_edge(band) the batches carry an
edge grid (B, H, W): cells within `band` of an edge hold their nearest quarter's label + 1, the rest 0. As a grid it
turns and flips with the window, so augmentation needs nothing extra.
v7: <set>/rooms.npz (train/rooms.py) holds per window the rooms per type; with set_rooms the batches carry them
(B, R), counts capped, unchanged by turns and flips.
v8 sets also hold `terrain_known` (1 = the window's obstacle layer is the true terrain); <set>/water.npz
(train/water.py) holds per window its water cells (true terrain only), for set_repeat's water_repeat.
Furniture sets (manifest "task": "furniture", tools/furniture_set.py) hold `rtype` (room type), used as the density
input as it is (no bucketing); their train cells stay int16 on the device (400k rooms) and become int64 per batch.
They augment with the 4 turns only, and a turn also turns the anchor tokens (manifest "token_rot").
"""
import json
import os

import numpy as np
import torch


class WindowSet:
    def __init__(self, set_dir, split, device):
        d = np.load(os.path.join(set_dir, split + ".npz"))
        self.manifest = json.load(open(os.path.join(set_dir, "manifest.json"), encoding="utf-8"))
        cats = self.manifest["config"]["categories"]
        self.num_classes = max(c["id"] for c in cats) + 1
        self.mask_token = self.num_classes            # extra token id for "masked / unknown"
        self.names = {c["id"]: c["name"] for c in cats}
        self.chars = {c["id"]: c.get("char", "?") for c in cats}
        self.structure_ids = [c["id"] for c in cats if c.get("structure")]
        self.task = self.manifest.get("task", "layout")
        self.cells_np = d["cells"]
        self.loss_mask_np = d["loss_mask"]
        compact = self.task == "furniture" and split == "train"
        # stored small on the device (layout sets: uint8, 8x less than int64; v5 has 225k windows), widened per batch
        small = np.int16 if compact else (np.uint8 if self.num_classes + 1 <= 255 else np.int64)
        self.cells = torch.from_numpy(d["cells"].astype(small)).to(device)
        self.token_rot = None
        if self.manifest.get("augment") == "rot4":
            self.token_rot = torch.tensor(self.manifest["token_rot"], dtype=torch.long, device=device)
        self.loss_mask = torch.from_numpy(d["loss_mask"]).to(device)
        self.cond_np = d["cond"] if "cond" in d.files else np.zeros_like(d["cells"])
        self.cond = torch.from_numpy(self.cond_np).to(device)
        self.whole_np = d["whole"].astype(np.int64) if "whole" in d.files else np.zeros(len(d["cells"]), np.int64)
        self.whole = torch.from_numpy(self.whole_np).to(device)
        self.known_np = d["terrain_known"].astype(np.int64) if "terrain_known" in d.files else None
        self.known = torch.from_numpy(self.known_np).to(device) if self.known_np is not None else None
        self.water_np = None
        wpath = os.path.join(set_dir, "water.npz")
        if os.path.exists(wpath):
            wz = np.load(wpath)
            if np.array_equal(wz[split + "_source"], d["source"]):
                self.water_np = wz[split]
        self.order = torch.arange(len(d["cells"]), device=device)   # indices one epoch goes through (set_repeat)
        self.exposed_q_np = d["exposed_q"].reshape(len(d["cells"]), 16) if "exposed_q" in d.files else None
        self.exposed_q = (torch.from_numpy(self.exposed_q_np.astype(np.int64)).to(device)
                          if self.exposed_q_np is not None else None)
        self.edge_idx = None
        self.quality = None
        qpath = os.path.join(set_dir, "quality.npz")
        self.quality_np = None
        if os.path.exists(qpath):
            q = np.load(qpath)
            if not np.array_equal(q[split + "_source"], d["source"]):
                raise SystemExit(f"{qpath} was scored on another cut of the set: rerun tools/window_quality.py")
            self.quality_np, self.quality_buckets = q[split].astype(np.int64), int(q["buckets"])
        self.rooms = None
        self.rooms_np = None
        rpath = os.path.join(set_dir, "rooms.npz")
        if os.path.exists(rpath):
            r = np.load(rpath)
            if np.array_equal(r[split + "_source"], d["source"]):
                self.rooms_np, self.room_cap = r[split].astype(np.int64), int(r["cap"])
                self.room_types = [str(t) for t in r["types"]]
        self.structure_share = np.isin(self.cells_np, self.structure_ids).mean(axis=(1, 2))
        self.density = None
        self.rtype_np = d["rtype"].astype(np.int64) if "rtype" in d.files else None
        if self.rtype_np is not None:
            self.density = torch.from_numpy(self.rtype_np).to(device)
        self.device = device

    def __len__(self):
        return len(self.order)

    def set_edge(self, band):
        """Batches (and edge_grid) carry the edge grid from exposed_q, `band` cells deep."""
        if self.exposed_q is None:
            raise SystemExit("edge_input needs a set with exposed_q (v5 sets, tools/windows.py)")
        self.edge_idx = torch.from_numpy(edge_index(self.cells.shape[-1], band)).to(self.device)

    def edge_grid(self, idx):
        """(len(idx), H, W) int64: quarter label + 1 within the band, 0 elsewhere."""
        q = torch.cat([self.exposed_q[idx] + 1, torch.zeros(len(idx), 1, dtype=torch.long, device=self.device)], 1)
        H = self.edge_idx.shape[0]
        return q[:, self.edge_idx.reshape(-1)].reshape(len(idx), H, H)

    def set_quality(self, buckets):
        """Batches carry the window's quality bucket (tools/window_quality.py: walled area and wealth, quartiles)."""
        if self.quality_np is None:
            raise SystemExit("quality_buckets needs <set>/quality.npz (python -I tools/window_quality.py --combine)")
        if buckets != self.quality_buckets:
            raise SystemExit(f"quality_buckets {buckets}, but the set's quality.npz has {self.quality_buckets}")
        self.quality = torch.from_numpy(self.quality_np).to(self.device)

    def set_rooms(self, cap):
        """Batches carry the window's room counts per type (train/rooms.py), capped at cap."""
        if self.rooms_np is None:
            raise SystemExit("room_cap needs <set>/rooms.npz of this cut of the set (python -I train/rooms.py <set>)")
        if cap > self.room_cap:
            raise SystemExit(f"room_cap {cap}, but rooms.npz was capped at {self.room_cap}")
        self.rooms = torch.from_numpy(np.minimum(self.rooms_np, cap)).to(self.device)

    def set_repeat(self, whole_repeat, water_repeat=1, water_min=32):
        """Each whole-base window appears whole_repeat times per epoch (they are rarer than slices), each window with
        at least water_min water cells (water.npz) water_repeat times; a window that is both takes the larger."""
        n = np.ones(len(self.whole_np), np.int64)
        n[self.whole_np == 1] = max(1, int(whole_repeat))
        if water_repeat > 1:
            if self.water_np is None:
                raise SystemExit("water_repeat needs <set>/water.npz of this cut of the set (python -I train/water.py <set>)")
            wet = self.water_np >= water_min
            n[wet] = np.maximum(n[wet], int(water_repeat))
        self.order = torch.from_numpy(np.repeat(np.arange(len(n)), n)).to(self.device)

    def class_weights(self, power, cap, power_by_name=None):
        """Per-category loss weights ~ frequency^-power over cells that count for the loss, capped, mean 1 per cell.
        power_by_name: optional {category name: power} overriding `power` for single categories."""
        counts = np.bincount(self.cells_np[self.loss_mask_np].ravel(), minlength=self.num_classes).astype(np.float64)
        if self.token_rot is not None:      # the frequencies training sees: averaged over the 4 turns
            rot = self.token_rot.cpu().numpy()
            turned = np.zeros_like(counts)
            for k in range(4):
                np.add.at(turned, rot[k], counts)
            counts = turned / 4
        freq = counts / counts.sum()
        pw = np.full(self.num_classes, float(power))
        for i, nm in self.names.items():
            pw[i] = (power_by_name or {}).get(nm, pw[i])
        w = np.where(freq > 0, np.maximum(freq, 1e-12) ** -pw, 0.0)
        w = w / (freq * w).sum()                      # expected weight of a random cell = 1
        w = np.minimum(w, cap)
        return torch.tensor(w, dtype=torch.float32, device=self.device), freq

    def density_edges(self, buckets):
        """Bucket edges at equal-count quantiles of the structure share (call on the train set)."""
        return np.quantile(self.structure_share, np.arange(1, buckets) / buckets).tolist()

    def set_density(self, edges):
        self.density = torch.from_numpy(np.digitize(self.structure_share, edges).astype(np.int64)).to(self.device)

    def batches(self, batch, generator, augment=True):
        """One epoch of shuffled batches of (cells, loss_mask, cond, density bucket or None, whole flag, edge grid or
        None, quality bucket or None, room counts or None, terrain known or None); each batch gets one random rotation/flip (8 symmetries)."""
        perm = self.order[torch.randperm(len(self), device=self.device, generator=generator)]
        for i in range(0, len(self) - batch + 1, batch):
            idx = perm[i:i + batch]
            x, m, c = self.cells[idx].long(), self.loss_mask[idx], self.cond[idx]
            e = self.edge_grid(idx) if self.edge_idx is not None else None
            if augment:
                n_sym = 4 if self.token_rot is not None else 8
                k = int(torch.randint(0, n_sym, (1,), generator=_cpu_gen(generator)).item())
                x, m, c = dihedral(x, k), dihedral(m, k), dihedral(c, k)
                if e is not None:
                    e = dihedral(e, k)
                if self.token_rot is not None:
                    x = self.token_rot[k][x]
            yield (x, m, c, (self.density[idx] if self.density is not None else None), self.whole[idx], e,
                   self.quality[idx] if self.quality is not None else None,
                   self.rooms[idx] if self.rooms is not None else None,
                   self.known[idx] if self.known is not None else None)


def edge_index(W, band):
    """(W, W) int64 map from a cell (row 0 = south) to its exposed_q slot side * 4 + quarter (sides N, E, S, W; N and
    S quarters west to east, E and W south to north), or 16 for cells deeper than `band` from every edge. A cell near
    two edges takes the nearer one (ties: N or S)."""
    z, x = np.indices((W, W))
    d = np.stack([W - 1 - z, W - 1 - x, z, x])           # distance to the N, E, S, W edge line
    side = np.argmin(np.stack([d[0], d[1] + 0.5, d[2], d[3] + 0.5]), 0)
    along = np.where((side == 0) | (side == 2), x, z)
    idx = side * 4 + along * 4 // W
    return np.where(d.min(0) < band, idx, 16).astype(np.int64)


def logit_bias(weights, adjust):
    """Logit adjustment -adjust * log(class weight). Categories that never occur in training (weight 0) get -30, so
    they are never sampled (clamping their weight instead would push them up)."""
    w = np.asarray(weights, np.float64)
    return np.where(w > 0, -adjust * np.log(np.maximum(w, 1e-12)), -30.0).astype(np.float32)


_cpu_gens = {}


def _cpu_gen(gpu_gen):
    # The symmetry choice is drawn on the CPU so it needs no device->host sync per batch.
    g = _cpu_gens.get(id(gpu_gen))
    if g is None:
        g = torch.Generator().manual_seed(gpu_gen.initial_seed())
        _cpu_gens[id(gpu_gen)] = g
    return g


def dihedral(x, k):
    """k in 0..7: rotate by 90*(k%4) degrees, then mirror if k>=4. Works on (B, H, W)."""
    x = torch.rot90(x, k % 4, dims=(-2, -1))
    return torch.flip(x, dims=(-1,)) if k >= 4 else x
