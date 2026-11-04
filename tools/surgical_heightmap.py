"""Apply ONLY the local height change from the teeth edit onto the existing verified
heightmap. Everything outside the edited region stays identical to the good heightmap."""
import cv2, numpy as np
from pathlib import Path
EX = Path(__file__).resolve().parents[1] / "examples" / "warrior-with-chakra"

ORIG  = str(EX / "input" / "reference.png")
FIX   = str(EX / "input" / "reference_fixed.png")
DEPTH = str(EX / "maps" / "depth.png")
HCUR  = str(EX / "maps" / "heightmap.png")   # current good map
OUT   = str(EX / "maps" / "heightmap.png")   # overwritten in place - commit/back up first

depth = cv2.imread(DEPTH, cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0
H, W = depth.shape

def detail_of(refpath, m_ref=None):
    bgr = cv2.resize(cv2.imread(refpath, cv2.IMREAD_COLOR), (W, H), interpolation=cv2.INTER_CUBIC)
    lum = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    hp = lambda s: lum - cv2.GaussianBlur(lum, (0, 0), s)
    d = 0.6 * hp(18.0) + 0.4 * hp(5.0)
    m = (np.percentile(np.abs(d), 99) + 1e-6) if m_ref is None else m_ref
    return np.clip(d / (2 * m), -0.5, 0.5), m

# shared detail-scale so the two maps differ only where the image differs
det_o, m = detail_of(ORIG)
det_f, _ = detail_of(FIX, m_ref=m)

# shared height normalization (use orig's extremes for both)
raw_o = depth + 0.45 * det_o
raw_f = depth + 0.45 * det_f
lo, hi = raw_o.min(), raw_o.max()
H_o = (raw_o - lo) / (hi - lo + 1e-8)
H_f = (raw_f - lo) / (hi - lo + 1e-8)
delta = H_f - H_o                      # nonzero only where the image changed

# mask: where the image actually changed (from pixel diff), feathered
o = cv2.resize(cv2.imread(ORIG, cv2.IMREAD_COLOR), (W, H)).astype(np.float32)
f = cv2.resize(cv2.imread(FIX,  cv2.IMREAD_COLOR), (W, H)).astype(np.float32)
diff = np.abs(o - f).sum(2)
mask = (diff > 6).astype(np.float32)
mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
mask = cv2.GaussianBlur(mask, (0, 0), 6.0)
mask = np.clip(mask, 0, 1)
print("changed px:", int((diff > 6).sum()), " mask coverage %%: %.3f" % (100 * mask.mean()))

Hcur = cv2.imread(HCUR, cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0
final = np.clip(Hcur + delta * mask, 0, 1)

# verify locality
ch = np.abs(final - Hcur)
print("max change: %.4f  pixels changed >0.5/65535: %d  (of %d)" %
      (ch.max(), int((ch > (0.5/65535)).sum()), ch.size))

cv2.imwrite(OUT, (final * 65535).astype(np.uint16))
cv2.imwrite(str(EX / "maps" / "heightmap_preview.png"),
            (final * 255).astype(np.uint8))
print("surgical heightmap written")
