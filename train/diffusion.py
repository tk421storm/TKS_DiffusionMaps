"""Masked discrete diffusion (MaskGIT-style): training loss and the iterative sampler.

Training: hide a random fraction gamma(r) = cos(pi/2 * r), r ~ U(0,1), of the cells (replace them by the
mask token) and predict the originals. Loss = class-weighted cross-entropy over hidden cells whose
loss_mask is set (cells of buildings cut by the window edge never count).

Sampling: start with every free cell masked; each of `steps` rounds predicts all cells, samples a
category per masked cell, and keeps the most confident ones so that gamma((k+1)/steps) of the
originally masked cells remain hidden. `fixed` cells (inpainting / obstacles) are never masked.

v2b: `cond` (0 free, 1 rock, 2 unbuildable) and `density` go to the model; v4 adds `whole` (0 slice, 1 whole base,
2 unknown); v5 adds `edge` (the edge-label grid, model.py), passed only when given. Cells with cond > 0 are never hidden in
training and are fixed as `empty` in sampling. `region` (block masks) limits which cells training may hide.
v8 (`dig`): cond 1 is the "before" obstacle layer (rock and water before the base was built). Its cells are hidden
like free ones in training and start hidden in sampling, so the model learns where to dig and bridge; untouched
obstacle cells (empty) count in the loss as empty (rock usually stays rock), whatever the set's loss mask says. Only
cond 2 (unbuildable) stays fixed. `known` (v8): terrain known flag (model.py), passed only when given.
"""
import math

import torch
import torch.nn.functional as F


def gamma(r):
    return torch.cos(r * math.pi / 2)


def masked_loss(model, x0, loss_mask, weights, mask_token, generator=None, cond=None, density=None, region=None,
                whole=None, edge=None, quality=None, rooms=None, known=None, dig_empty=None):
    """dig_empty: the empty category id turns on v8 digging (module docstring); None = cond > 0 fixed."""
    B = x0.shape[0]
    r = torch.rand(B, device=x0.device, generator=generator)
    p = gamma(r).clamp(min=1.0 / x0[0].numel())
    hidden = torch.rand(x0.shape, device=x0.device, generator=generator) < p[:, None, None]
    if region is not None:
        hidden &= region
    if cond is not None:
        hidden &= (cond != 2) if dig_empty is not None else (cond == 0)
        if dig_empty is not None:
            loss_mask = loss_mask | ((cond == 1) & (x0 == dig_empty))
    xin = torch.where(hidden, torch.full_like(x0, mask_token), x0)
    logits = model(xin, hidden.float().mean(dim=(1, 2)), _long(cond), density, whole,
                   **_edge(edge, quality, rooms, known))
    ce = F.cross_entropy(logits, x0, weight=weights, reduction="none")      # already weighted per target
    sel = (hidden & loss_mask).float()
    return (ce * sel).sum() / (weights[x0] * sel).sum().clamp(min=1.0)


@torch.no_grad()
def eval_loss(model, x0, loss_mask, weights, mask_token, ratios, seed, cond=None, density=None, chunk=64, whole=None,
              edge=None, quality=None, rooms=None, known=None, dig_empty=None):
    """Loss at fixed masked fractions with a fixed random pattern, so evaluations are comparable. The pattern is drawn
    for the whole set at once and the forward passes run in chunks of `chunk` windows (the v3 val set doesn't fit in
    one pass); the result is the same as one pass. Keep `chunk` at the training batch: on ROCm under WSL, 64x64
    windows in chunks of 128-1024 ran about 50x slower per window than in chunks of 64 (a full v4 pass took hours,
    2.8 min at 64)."""
    g = torch.Generator(device=x0.device).manual_seed(seed)
    out = {}
    for p in ratios:
        hidden = torch.rand(x0.shape, device=x0.device, generator=g) < p
        if cond is not None:
            hidden &= (cond != 2) if dig_empty is not None else (cond == 0)
        ce_sum = w_sum = hit_sum = n_sum = 0.0
        for a in range(0, x0.shape[0], chunk):
            s = slice(a, a + chunk)
            xs, hs = x0[s].long(), hidden[s]
            lm = loss_mask[s]
            if cond is not None and dig_empty is not None:
                lm = lm | ((cond[s] == 1) & (xs == dig_empty))
            xin = torch.where(hs, torch.full_like(xs, mask_token), xs)
            logits = model(xin, hs.float().mean(dim=(1, 2)), _long(cond[s]) if cond is not None else None,
                           density[s] if density is not None else None, whole[s] if whole is not None else None,
                           **_edge(edge(s) if callable(edge) else (edge[s] if edge is not None else None),
                                   quality[s] if quality is not None else None,
                                   rooms[s] if rooms is not None else None,
                                   known[s] if known is not None else None))
            ce = F.cross_entropy(logits, xs, weight=weights, reduction="none")
            sel = (hs & lm).float()
            ce_sum = ce_sum + (ce * sel).sum()
            w_sum = w_sum + (weights[xs] * sel).sum()
            hit_sum = hit_sum + ((logits.argmax(1) == xs).float() * sel).sum()
            n_sum = n_sum + sel.sum()
        out[p] = (ce_sum / w_sum.clamp(min=1.0), hit_sum / n_sum.clamp(min=1.0))
    return out


@torch.no_grad()
def sample(model, n, size, num_classes, steps=16, temperature=1.0, conf_noise=4.5,
           fixed=None, generator=None, device="cuda", deterministic=False, logit_bias=None,
           cond=None, density=None, empty_id=0, whole=None, edge=None, quality=None, rooms=None,
           rooms_guidance=1.0, known=None, dig=False, dig_bias=0.0):
    """Returns (n, H, W) int64 category grids.

    fixed: optional (tokens (n,H,W), keep (n,H,W) bool) - cells where keep is True start (and stay) set.
    deterministic: argmax instead of sampling and no confidence noise (used for the ONNX comparison).
    logit_bias: optional (C,) added to the logits; -log(class weights) undoes the bias that
        class-weighted training puts on rare categories (logit adjustment).
    cond: optional (n,H,W) condition grid; its non-zero cells are fixed as empty_id. density: optional (n,) buckets.
    whole: optional (n,) flags (v4): 1 = generate a whole base. edge: optional (n,H,W) edge-label grid (v5).
    rooms: optional (n, R) room counts (v7). rooms_guidance g != 1 (classifier-free guidance; training drops the counts
        now and then, so the model also predicts without them): logits = unknown + g * (counts - unknown), two passes.
    known: optional (n,) terrain flag (v8): 0 rebuilt, 1 true terrain, 2 unknown.
    dig (v8): obstacle cells (cond 1) start hidden, so the model may build into rock and over water; only cond 2 is fixed.
    dig_bias (v8, with dig): added to the empty logit on obstacle cells; > 0 leaves more obstacle untouched ("hug the
        mountain"), < 0 digs more ("carve into it").
    """
    H, W = size
    mask_token = num_classes
    x = torch.full((n, H, W), mask_token, dtype=torch.long, device=device)
    if fixed is not None:
        x = torch.where(fixed[1], fixed[0], x)
    if cond is not None:
        cond = _long(cond)
        fix = (cond == 2) if dig else (cond > 0)      # v8 dig: obstacle cells start hidden, the model may build there
        x = torch.where(fix, torch.full_like(x, empty_id), x)
    start = (x == mask_token).flatten(1).sum(1)               # per-sample number of free cells
    for k in range(steps):
        masked = x == mask_token
        logits = model(x, masked.float().mean(dim=(1, 2)), cond, density, whole,
                       **_edge(edge, quality, rooms, known)).permute(0, 2, 3, 1)
        if rooms is not None and rooms_guidance != 1.0:
            free = model(x, masked.float().mean(dim=(1, 2)), cond, density, whole,
                         **_edge(edge, quality, None, known)).permute(0, 2, 3, 1)
            logits = free + rooms_guidance * (logits - free)
        if logit_bias is not None:
            logits = logits + logit_bias
        if dig and dig_bias and cond is not None:
            logits[..., empty_id] += dig_bias * (cond == 1).float()
        logp = torch.log_softmax(logits / max(temperature, 1e-6), dim=-1)
        if deterministic:
            conf, pick = logp.max(dim=-1)
        else:
            pick = torch.multinomial(logp.exp().reshape(-1, num_classes), 1, generator=generator).reshape(n, H, W)
            conf = torch.gather(logp, -1, pick[..., None])[..., 0]
            u = torch.rand(conf.shape, device=device, generator=generator).clamp(1e-20, 1.0)
            conf = conf + conf_noise * (1.0 - (k + 1) / steps) * -torch.log(-torch.log(u))   # Gumbel
        conf = torch.where(masked, conf, torch.full_like(conf, float("inf")))
        keep_hidden = torch.floor(math.cos((k + 1) / steps * math.pi / 2) * start.float()).long()
        flat = conf.flatten(1)
        kth = flat.sort(dim=1).values.gather(1, keep_hidden.clamp(max=flat.shape[1] - 1)[:, None])
        stay = (flat < kth).reshape(n, H, W) & (keep_hidden > 0)[:, None, None]
        x = torch.where(masked & ~stay, pick, x)
    return x


def _long(c):
    return c.long() if c is not None else None


def _edge(edge, quality=None, rooms=None, known=None):
    """Older models have no edge, quality, rooms or known argument, so each is passed only when there is one."""
    out = {} if edge is None else {"edge": edge.long()}
    if quality is not None:
        out["quality"] = quality.long()
    if rooms is not None:
        out["rooms"] = rooms.long()
    if known is not None:
        out["known"] = known.long()
    return out
