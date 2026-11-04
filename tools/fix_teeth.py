"""Regularize the TOP arc of the chakra outer teeth by rotational-cloning a clean
adjacent arc over the disrupted region, in polar space. Outputs a NEW file for review."""
import cv2, numpy as np
from pathlib import Path
EX = Path(__file__).resolve().parents[1] / "examples" / "warrior-with-chakra"

REF = str(EX / "input" / "reference.png")
OUT = str(EX / "input" / "reference_fixed.png")

# ---- tunables ----
CX, CY = 700.0, 288.0       # chakra center
MAXR   = 300.0              # polar max radius (px)
A      = 4096               # angular resolution (rows)
RT0, RT1 = 246, 297         # THIN outer-spike band only (petals stay untouched)
BAD_DEG  = (280.0, 336.0)   # disrupted TOP arc (CW: 0=right,90=down,180=left,270=up)
SRC_SIDE = -1               # -1 = clean source from the arc just CCW (top-left) of BAD
FEATHER_DEG = 10.0          # angular blend width at each seam
RFEATHER = 10               # radial feather (px) at band edges
ALIGN_COLS = (45, 175)      # inner clean rings used to radius-align each copied row
ALIGN_MAXK = 22             # max radial shift (px) when aligning

img = cv2.imread(REF, cv2.IMREAD_COLOR).astype(np.float32)
h, w = img.shape[:2]

def d2r(d): return (d % 360.0) / 360.0 * A

pol = cv2.warpPolar(img, (int(MAXR), A), (CX, CY), MAXR,
                    cv2.INTER_CUBIC + cv2.WARP_POLAR_LINEAR)

# --- estimate tooth angular period (rows) via autocorrelation of a radial-edge profile ---
bandcols = pol[:, RT0:RT1, :].mean(axis=2)                       # (A, band)
prof = np.abs(np.diff(bandcols, axis=1)).mean(axis=1)           # (A,) radial edge energy per angle
prof = prof - prof.mean()
ac = np.correlate(np.concatenate([prof, prof]), prof, mode='valid')[:A//4]
# first strong peak after a minimum gap
lo = 8
peak = lo + int(np.argmax(ac[lo:]))
P = peak
print("tooth period rows:", P, " (deg:", round(P/A*360, 2), ")")

# MIRROR mode: reflect clean top-left teeth onto disrupted top-right about AXIS_DEG.
AXIS_DEG = 270.0                      # 12 o'clock (top) symmetry axis
axis = d2r(AXIS_DEG)
out_deg = 322.0                       # how far past the axis to repair (toward 2 o'clock)
dst_end = d2r(out_deg)
dst_idx = (np.arange(int(round(axis)), int(round(dst_end))) % A)
src_idx = ((2 * int(round(axis)) - dst_idx) % A)      # mirrored source angle

# weights: full strength at axis (continuous there), feather down at the outer seam
L = len(dst_idx)
wgt = np.ones(L, np.float32)
fr = int(FEATHER_DEG / 360.0 * A)
if fr > 0:
    ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, fr)))
    wgt[:fr] = ramp[::-1] * 0 + 1.0   # keep full near axis
    wgt[-fr:] = ramp[::-1]            # feather only at outer seam
n_teeth = L

# radial mask (feathered) across teeth band
rad = np.zeros(int(MAXR), np.float32)
rad[RT0:RT1] = 1.0
if RFEATHER > 0:
    k = np.ones(RFEATHER) / RFEATHER
    rad = np.convolve(rad, k, mode='same')

# inner-ring profile per row (for radius alignment) — clean at every angle
inner = pol[:, ALIGN_COLS[0]:ALIGN_COLS[1], :].mean(axis=2)     # (A, cols)
inner = inner - inner.mean(axis=1, keepdims=True)

def best_shift(a, b, maxk):
    # integer radial shift k applied to a to best match b (central overlap only)
    best_k, best_s = 0, -1e18
    n = len(a)
    for k in range(-maxk, maxk + 1):
        if k >= 0:
            s = -np.mean((a[:n-k] - b[k:]) ** 2) if k < n else -1e18
        else:
            s = -np.mean((a[-k:] - b[:n+k]) ** 2)
        if s > best_s:
            best_s, best_k = s, k
    return best_k

newpol = pol.copy()
for di, si, aw in zip(dst_idx, src_idx, wgt):
    k = best_shift(inner[si], inner[di], ALIGN_MAXK)            # align src ring radius to dst
    src_row = np.roll(pol[si], k, axis=0)                       # shift whole radial row
    blend = (aw * rad)[:, None]                                 # (MAXR,1)
    newpol[di] = src_row * blend + pol[di] * (1 - blend)

# inverse warp back to cartesian
cart = cv2.warpPolar(newpol, (w, h), (CX, CY), MAXR,
                     cv2.INTER_CUBIC + cv2.WARP_POLAR_LINEAR + cv2.WARP_INVERSE_MAP)

# build composite mask: where we actually changed pixels (in cartesian)
mpol = np.zeros((A, int(MAXR)), np.float32)
for di, aw in zip(dst_idx, wgt):
    mpol[di] = aw * rad
mcart = cv2.warpPolar(mpol, (w, h), (CX, CY), MAXR,
                      cv2.INTER_CUBIC + cv2.WARP_POLAR_LINEAR + cv2.WARP_INVERSE_MAP)
mcart = cv2.GaussianBlur(np.clip(mcart, 0, 1), (0, 0), 2.0)[..., None]

out = cart * mcart + img * (1 - mcart)
out = np.clip(out, 0, 255).astype(np.uint8)
cv2.imwrite(OUT, out)

# review crop of the top arc
crop = out[0:170, 470:930]
crop = cv2.resize(crop, None, fx=2.2, fy=2.2, interpolation=cv2.INTER_CUBIC)
cv2.imwrite(str(EX / "input" / "_top_fixed_preview.png"), crop)
print("saved", OUT, "teeth replaced:", n_teeth)
