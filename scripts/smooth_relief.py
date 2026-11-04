"""Carving-grade smoothing for the chakra relief height field.

Operates purely on Z of the top-surface lattice, so the design's X/Y layout is
untouched.  Three stages:
  1. despeckle  - 3x3 median kills single-pixel stipple from the photo high-pass
  2. rolling-ball open+close - enforces a minimum curvature radius everywhere,
     exactly like a ball-nose cutter of that radius could reach
  3. polish     - small gaussian removes morphological faceting
Finally the 0..15mm depth range is restored so the carve stays to spec.
"""
import numpy as np

PX_MM = 0.25  # lattice pitch


def _pad(a, r):
    return np.pad(a, r, mode="edge")


def _ball_offsets(R_px):
    """(du, dv, w) for a sphere of radius R_px; w is drop below centre, in px units."""
    r = int(np.floor(R_px))
    out = []
    for v in range(-r, r + 1):
        for u in range(-r, r + 1):
            d2 = u * u + v * v
            if d2 <= R_px * R_px:
                out.append((u, v, R_px * (1.0 - np.sqrt(1.0 - d2 / (R_px * R_px)))))
    return out


def _erode(H, offs, r, zscale):
    P = _pad(H, r)
    NY, NX = H.shape
    out = np.full_like(H, np.inf)
    for u, v, w in offs:
        np.minimum(out, P[r + v:r + v + NY, r + u:r + u + NX] + np.float32(w * zscale), out=out)
    return out


def _dilate(H, offs, r, zscale):
    P = _pad(H, r)
    NY, NX = H.shape
    out = np.full_like(H, -np.inf)
    for u, v, w in offs:
        np.maximum(out, P[r - v:r - v + NY, r - u:r - u + NX] - np.float32(w * zscale), out=out)
    return out


def _median3(H):
    P = _pad(H, 1)
    NY, NX = H.shape
    stack = np.empty((9, NY, NX), np.float32)
    k = 0
    for v in range(3):
        for u in range(3):
            stack[k] = P[v:v + NY, u:u + NX]
            k += 1
    return np.median(stack, axis=0).astype(np.float32)


def _gauss(H, sigma):
    if sigma <= 0:
        return H
    r = max(1, int(round(4 * sigma)))
    t = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (t / sigma) ** 2)
    k /= k.sum()
    NY, NX = H.shape
    P = np.pad(H, ((0, 0), (r, r)), mode="edge")
    out = np.zeros_like(H)
    for i, w in enumerate(k):
        out += w * P[:, i:i + NX]
    P = np.pad(out, ((r, r), (0, 0)), mode="edge")
    out = np.zeros_like(H)
    for i, w in enumerate(k):
        out += w * P[i:i + NY, :]
    return out


def smooth(H, ball_mm=1.5, despeckle=True, polish_px=1.0, keep_range=True):
    """Return a rounded copy of height field H (metres)."""
    lo, hi = float(H.min()), float(H.max())
    S = H.copy()
    if despeckle:
        S = _median3(S)
    if ball_mm > 0:
        R_px = ball_mm / PX_MM
        r = int(np.floor(R_px))
        offs = _ball_offsets(R_px)
        zscale = PX_MM / 1000.0  # px -> metres, so the ball is a true sphere in 3D
        S = _dilate(_erode(S, offs, r, zscale), offs, r, zscale)   # opening: round peaks
        S = _erode(_dilate(S, offs, r, zscale), offs, r, zscale)   # closing: round valleys
    S = _gauss(S, polish_px)
    if keep_range:
        s_lo, s_hi = float(S.min()), float(S.max())
        if s_hi - s_lo > 1e-9:
            S = (S - s_lo) * ((hi - lo) / (s_hi - s_lo)) + lo
    return S.astype(np.float32)


def sharpness_report(H, label=""):
    """Mean |laplacian| and 99.9th-percentile slope - proxies for 'edginess'."""
    lap = np.abs(4 * H[1:-1, 1:-1] - H[:-2, 1:-1] - H[2:, 1:-1] - H[1:-1, :-2] - H[1:-1, 2:])
    gx = np.abs(np.diff(H, axis=1)) / (PX_MM / 1000.0)
    gy = np.abs(np.diff(H, axis=0)) / (PX_MM / 1000.0)
    g = max(float(np.percentile(gx, 99.9)), float(np.percentile(gy, 99.9)))
    return "%-10s curvature(mean|lap|, um)=%7.3f  p99.9 slope=%6.2f  Zrange mm=%.2f" % (
        label, float(lap.mean()) * 1e6, g, (float(H.max()) - float(H.min())) * 1000)


def _envelope(a, sigma):
    """Local RMS of a, measured over a broad window."""
    return np.sqrt(np.maximum(_gauss(a * a, sigma), 1e-20))


def soften(H, round_mm=1.0, ball_mm=0.4, base_mm=8.0, restore=1.0, gain_cap=3.0,
           despeckle=True):
    """Round every profile to a smooth curvature while keeping the design's depth.

    round_mm  - curvature radius the carving is rounded to (the main dial)
    ball_mm   - small rolling ball first, to drop sub-tool-size specks entirely
    base_mm   - scale above which the macro form is passed through untouched
    restore   - 0..1, how much of the lost line amplitude to put back
                (1.0 = lines stay as deep as before, just rounded)
    """
    lo, hi = float(H.min()), float(H.max())
    S = _median3(H) if despeckle else H.copy()

    if ball_mm > 0:
        R_px = ball_mm / PX_MM
        r = max(1, int(np.floor(R_px)))
        offs = _ball_offsets(R_px)
        zs = PX_MM / 1000.0
        S = _dilate(_erode(S, offs, r, zs), offs, r, zs)
        S = _erode(_dilate(S, offs, r, zs), offs, r, zs)

    sig_r = round_mm / PX_MM
    sig_b = base_mm / PX_MM
    base = _gauss(S, sig_b)
    d = S - base
    d_r = _gauss(d, sig_r)

    if restore > 0:
        env_w = max(sig_b, 4 * sig_r)
        g = _envelope(d, env_w) / _envelope(d_r, env_w)
        g = np.clip(g, 1.0, gain_cap)
        g = 1.0 + restore * (g - 1.0)
        d_r = d_r * g

    S = base + d_r
    s_lo, s_hi = float(S.min()), float(S.max())
    S = (S - s_lo) * ((hi - lo) / (s_hi - s_lo)) + lo
    return S.astype(np.float32)


def hillshade(H, az=135.0, elev=30.0, exag=1.0):
    """Raking-light shaded view of the height field -> uint8-ish float 0..1."""
    px = PX_MM / 1000.0
    gy, gx = np.gradient(H.astype(np.float32), px)
    gx *= exag
    gy *= exag
    nz = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    nx, ny = -gx * nz, -gy * nz
    a = np.radians(az)
    e = np.radians(elev)
    lx, ly, lz = np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)
    s = nx * lx + ny * ly + nz * lz
    return np.clip(s * 0.85 + 0.25, 0, 1)


def save_png(arr01, path, name="preview"):
    """Write a float 0..1 2-D array as a PNG through Blender's image API."""
    import bpy
    h, w = arr01.shape
    img = bpy.data.images.new(name, width=w, height=h, alpha=False, float_buffer=False)
    rgba = np.empty((h, w, 4), np.float32)
    rgba[..., 0] = rgba[..., 1] = rgba[..., 2] = arr01[::-1]  # Blender is bottom-up
    rgba[..., 3] = 1.0
    img.pixels.foreach_set(rgba.reshape(-1))
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    return path
