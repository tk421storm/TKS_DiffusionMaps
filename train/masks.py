"""v2b training masks, made on the device per batch: synthetic unbuildable ground and block masks.

Unbuildable (condition 2): smooth noise blobs plus, sometimes, an off-map strip along one side. Only blob parts
that lie wholly on open ground survive: a connected part that touches (8-neighbourhood) any built cell, floor or
room cell is dropped as a whole. Holes cut around buildings would give their outlines away, and in game an obstacle
is solid anyway.

Block masks: one rectangle or smooth blob per window covering a random 30-90% of it. Only cells inside the block
can be hidden; the rest is context, as in inpainting.
"""
import torch
import torch.nn.functional as F


def smooth_noise(n, H, W, generator, device):
    """(n, H, W) smooth random field: low-resolution noise, bilinearly upsampled. One random scale per call."""
    r = int(torch.randint(3, 8, (1,), device=device, generator=generator).item())
    z = torch.rand((n, 1, r, r), device=device, generator=generator)
    return F.interpolate(z, size=(H, W), mode="bilinear", align_corners=False)[:, 0]


def top_fraction(field, frac):
    """Per window: True on the highest `frac` share of `field` cells. frac: (n,) in 0..1."""
    n = field.shape[0]
    flat = field.reshape(n, -1)
    k = (frac * flat.shape[1]).long().clamp(1, flat.shape[1])
    thr = flat.sort(dim=1, descending=True).values.gather(1, (k - 1)[:, None])
    return (flat >= thr).reshape(field.shape)


def drop_touching(blob, busy, iters):
    """Remove every 4-connected part of `blob` that is 8-adjacent to a `busy` cell (flood fill by max-pooling)."""
    b = blob[:, None].float()
    bad = F.max_pool2d(busy[:, None].float(), 3, 1, 1) * b
    for _ in range(iters):            # fixed count: an early-exit test would sync with the host every step
        bad = torch.maximum(bad, _four(bad)) * b
    return blob & (bad[:, 0] == 0)


def _four(x):
    p = F.pad(x, (1, 1, 1, 1))
    return torch.maximum(torch.maximum(p[..., :-2, 1:-1], p[..., 2:, 1:-1]),
                         torch.maximum(p[..., 1:-1, :-2], p[..., 1:-1, 2:]))


def unbuildable(cells, cond, empty_id, p, generator, frac=(0.05, 0.35), edge_p=0.25):
    """Adds condition 2 to a share `p` of the windows. Returns the new cond (uint8)."""
    n, H, W = cells.shape
    dev = cells.device
    use = torch.rand(n, device=dev, generator=generator) < p
    if not use.any():
        return cond
    f = frac[0] + (frac[1] - frac[0]) * torch.rand(n, device=dev, generator=generator)
    blob = top_fraction(smooth_noise(n, H, W, generator, dev), f)
    # off-map strip: one side, 1..12 cells deep
    edge = torch.rand(n, device=dev, generator=generator) < edge_p
    depth = torch.randint(1, 13, (n,), device=dev, generator=generator)
    side = torch.randint(0, 4, (n,), device=dev, generator=generator)
    ys = torch.arange(H, device=dev)[None, :, None]
    xs = torch.arange(W, device=dev)[None, None, :]
    d, s = depth[:, None, None], side[:, None, None]
    strip = ((s == 0) & (ys < d)) | ((s == 1) & (ys >= H - d)) | ((s == 2) & (xs < d)) | ((s == 3) & (xs >= W - d))
    blob = blob | (strip & edge[:, None, None])
    blob &= (cells == empty_id) & (cond == 0) & use[:, None, None]
    busy = cells != empty_id      # built cells, dug ones (v8: built on cond 1) included; rock cells are empty anyway
    blob = drop_touching(blob, busy, iters=H + W)
    return torch.where(blob, torch.full_like(cond, 2), cond)


def block(n, H, W, p, generator, device, frac=(0.3, 0.9)):
    """(n, H, W) bool: True where cells may be hidden. A share `p` of the windows get one block; the rest all True."""
    use = torch.rand(n, device=device, generator=generator) < p
    f = frac[0] + (frac[1] - frac[0]) * torch.rand(n, device=device, generator=generator)
    # rectangles: random aspect, area f*H*W, random position
    aspect = torch.exp((torch.rand(n, device=device, generator=generator) - 0.5) * 1.4)
    h = (f * H * W * aspect).sqrt().round().clamp(1, H).long()
    w = (f * H * W / h).round().clamp(1, W).long()
    y0 = (torch.rand(n, device=device, generator=generator) * (H - h + 1)).long()
    x0 = (torch.rand(n, device=device, generator=generator) * (W - w + 1)).long()
    ys = torch.arange(H, device=device)[None, :, None]
    xs = torch.arange(W, device=device)[None, None, :]
    rect = ((ys >= y0[:, None, None]) & (ys < (y0 + h)[:, None, None]) &
            (xs >= x0[:, None, None]) & (xs < (x0 + w)[:, None, None]))
    blob = top_fraction(smooth_noise(n, H, W, generator, device), f)
    is_rect = torch.rand(n, device=device, generator=generator) < 0.5
    region = torch.where(is_rect[:, None, None], rect, blob)
    return region | ~use[:, None, None]
