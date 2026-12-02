"""Ball detector (pure numpy, runs inside the Android app through Chaquopy).

The target is the pale-teal / white "PANDA" soccer ball.  Detection is done by
colour (teal hue) + shape (roughly round blob), so no ML model is needed.

Public API used by the Kotlin side:
    detect(rgb_bytes, width, height) -> "found,cx,cy,radius,score"   (all 0..1, normalised)
    calibrate(rgb_bytes, width, height, x, y) -> "ok" | "fail"       (tap on the ball to learn its colour)
    reset() -> None                                                  (go back to the default colour)
"""
from collections import deque

import numpy as np

# ---- default colour of the ball (OpenCV-independent: hue in degrees 0..360) ----
DEFAULT_HUE_LO = 95.0
DEFAULT_HUE_HI = 175.0
MIN_SAT = 0.17
MIN_VAL = 0.20

CELL = 3  # the colour mask is pooled into CELL x CELL pixel cells before labelling

_state = {
    "hue_lo": DEFAULT_HUE_LO,
    "hue_hi": DEFAULT_HUE_HI,
    "last": None,  # (cx, cy, r) of the previous detection, normalised
    "miss": 0,
}


# --------------------------------------------------------------------------- helpers
def _to_array(buf, w, h):
    try:
        arr = np.frombuffer(buf, dtype=np.uint8)
    except Exception:  # very old jarray fallback
        arr = np.array(list(buf), dtype=np.int16).astype(np.uint8)
    return arr[: w * h * 3].reshape(h, w, 3)


def _hsv(rgb):
    a = rgb.astype(np.float32) * (1.0 / 255.0)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = a.max(axis=-1)
    mn = a.min(axis=-1)
    d = mx - mn
    dd = np.where(d == 0, 1e-6, d)
    h = np.where(
        mx == r,
        ((g - b) / dd) % 6.0,
        np.where(mx == g, (b - r) / dd + 2.0, (r - g) / dd + 4.0),
    ) * 60.0
    h = np.where(d == 0, 0.0, h)
    s = d / np.where(mx == 0, 1e-6, mx)
    return h, s, mx


def _color_mask(rgb):
    h, s, v = _hsv(rgb)
    lo, hi = _state["hue_lo"], _state["hue_hi"]
    if lo <= hi:
        hm = (h >= lo) & (h <= hi)
    else:  # range wraps around 0/360
        hm = (h >= lo) | (h <= hi)
    return hm & (s >= MIN_SAT) & (v >= MIN_VAL)


def _pool(mask):
    """Count mask pixels in CELL x CELL blocks -> small integer grid."""
    h, w = mask.shape
    gh, gw = h // CELL, w // CELL
    m = mask[: gh * CELL, : gw * CELL].reshape(gh, CELL, gw, CELL)
    return m.sum(axis=(1, 3)).astype(np.int32)


def _dilate(grid, n=1):
    out = grid.copy()
    for _ in range(n):
        p = np.pad(out, 1)
        out = (
            p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:]
            | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
            | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
        )
    return out


def _components(active):
    """8-connected component labelling on a small boolean grid. Returns list of cell lists."""
    gh, gw = active.shape
    seen = np.zeros_like(active, dtype=bool)
    comps = []
    ys, xs = np.nonzero(active)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if seen[y0, x0]:
            continue
        seen[y0, x0] = True
        q = deque([(y0, x0)])
        cells = []
        while q:
            y, x = q.popleft()
            cells.append((y, x))
            for dy in (-1, 0, 1):
                ny = y + dy
                if ny < 0 or ny >= gh:
                    continue
                for dx in (-1, 0, 1):
                    nx = x + dx
                    if 0 <= nx < gw and active[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
        comps.append(cells)
    return comps


# --------------------------------------------------------------------------- public API
def reset():
    _state["hue_lo"] = DEFAULT_HUE_LO
    _state["hue_hi"] = DEFAULT_HUE_HI
    _state["last"] = None
    _state["miss"] = 0


def calibrate(buf, w, h, x, y):
    """Learn the ball colour from the pixels around the tapped point (x, y in 0..1)."""
    rgb = _to_array(buf, w, h)
    cx, cy = int(x * w), int(y * h)
    rad = max(4, int(0.05 * w))
    patch = rgb[max(0, cy - rad): cy + rad + 1, max(0, cx - rad): cx + rad + 1]
    if patch.size == 0:
        return "fail"
    ph, ps, pv = _hsv(patch)
    ok = (ps >= MIN_SAT) & (pv >= MIN_VAL)
    if ok.sum() < 8:
        return "fail"
    hues = ph[ok]
    hist, edges = np.histogram(hues, bins=36, range=(0, 360))
    # smooth circularly so a peak that straddles a bin edge is not split
    k = np.array([1, 2, 1], dtype=np.float32)
    hs = np.convolve(np.concatenate([hist[-1:], hist, hist[:1]]).astype(np.float32), k, "valid")
    peak = (np.argmax(hs) + 0.5) * 10.0
    # circular distance from the peak -> keep the hues belonging to the dominant colour
    dist = np.abs(((hues - peak) + 180.0) % 360.0 - 180.0)
    core = hues[dist < 35.0]
    if core.size < 6:
        return "fail"
    centre = peak + float(np.median(((core - peak) + 180.0) % 360.0 - 180.0))
    spread = float(np.percentile(np.abs(((core - centre) + 180.0) % 360.0 - 180.0), 90))
    half = min(45.0, max(22.0, spread + 12.0))
    _state["hue_lo"] = (centre - half) % 360.0
    _state["hue_hi"] = (centre + half) % 360.0
    _state["last"] = None
    return "ok"


def detect(buf, w, h):
    """Find the ball in an RGB frame. Returns 'found,cx,cy,radius,score' (normalised 0..1)."""
    rgb = _to_array(buf, w, h)
    mask = _color_mask(rgb)
    grid = _pool(mask)  # teal pixels per cell
    cell_area = float(CELL * CELL)
    active = grid >= max(2, int(0.2 * cell_area))  # a cell counts if >=20% teal
    if not active.any():
        return _miss()

    joined = _dilate(active, 1)
    gh, gw = grid.shape
    best = None
    last = _state["last"]

    for cells in _components(joined):
        arr = np.array(cells)
        ys, xs = arr[:, 0], arr[:, 1]
        # only count the cells that really contain teal (not the dilation halo)
        real = active[ys, xs]
        n_real = int(real.sum())
        if n_real < 3:
            continue
        ry, rx = ys[real], xs[real]
        y0, y1, x0, x1 = ry.min(), ry.max() + 1, rx.min(), rx.max() + 1
        bw, bh = (x1 - x0), (y1 - y0)
        aspect = min(bw, bh) / float(max(bw, bh))
        if aspect < 0.55:
            continue
        size = max(bw, bh)
        if size / float(gw) > 0.85:  # the whole screen is not a ball
            continue
        # round blobs fill ~78% of their bounding box, a rectangle ~100%; a ball with
        # white panels is sparser, so only reject the extremes
        fill = n_real / float(bw * bh)
        if fill < 0.18:
            continue
        # a ball has a ring-like patchwork of teal, so the teal should touch all four
        # sides of its box fairly evenly (rejects thin lines / scattered speckles)
        score = (n_real ** 0.5) * aspect ** 2 * (0.5 + min(fill, 0.8))
        cx = (x0 + x1) / 2.0 / gw
        cy = (y0 + y1) / 2.0 / gh
        r = max(bw, bh) / float(gw) / 2.0  # radius as a fraction of the frame width
        if last is not None:
            d = ((cx - last[0]) ** 2 + (cy - last[1]) ** 2) ** 0.5
            score *= 1.0 + max(0.0, 0.6 - d * 2.0)  # prefer the blob we were already following
        if best is None or score > best[0]:
            best = (score, cx, cy, r, aspect, fill, n_real)

    if best is None:
        return _miss()

    score, cx, cy, r, aspect, fill, n_real = best
    # a very small blob must be strongly round to be believed
    if n_real < 6 and aspect < 0.7:
        return _miss()

    if last is not None and _state["miss"] < 5:  # light smoothing to stop jitter
        cx = 0.6 * cx + 0.4 * last[0]
        cy = 0.6 * cy + 0.4 * last[1]
        r = 0.6 * r + 0.4 * last[2]
    _state["last"] = (cx, cy, r)
    _state["miss"] = 0
    conf = max(0.0, min(1.0, aspect * (0.4 + min(fill, 0.8)) * min(1.0, n_real / 12.0)))
    return "1,%.4f,%.4f,%.4f,%.3f" % (cx, cy, r, conf)


def _miss():
    _state["miss"] += 1
    last = _state["last"]
    # keep showing the previous position for a few frames to avoid flicker
    if last is not None and _state["miss"] <= 3:
        return "1,%.4f,%.4f,%.4f,0.200" % last
    _state["last"] = None
    return "0,0,0,0,0"
