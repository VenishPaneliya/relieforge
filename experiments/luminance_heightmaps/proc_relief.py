import cv2, numpy as np

img = cv2.imread("reference_img.jpeg")          # BGR
H, W = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ---------- watermark mask (thin bright strokes in central band) ----------
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
band = np.zeros((H,W), np.uint8)
y0,y1 = int(0.46*H), int(0.62*H)
x0,x1 = int(0.06*W), int(0.96*W)
band[y0:y1, x0:x1] = 255
mask = ((tophat > 18).astype(np.uint8)*255) & band
mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)), iterations=2)

clean = cv2.inpaint(img, mask, 4, cv2.INPAINT_TELEA)
cv2.imwrite("reference_clean.png", clean)
cv2.imwrite("_wm_mask.png", mask)

# ---------- heightmap from cleaned luminance ----------
g = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.float32)
g = cv2.bilateralFilter(g, 7, 30, 30)            # smooth noise, keep edges
# gentle local-contrast boost so carving detail reads
blur = cv2.GaussianBlur(g,(0,0),9)
g = np.clip(g + 0.5*(g-blur), 0, 255)
g = (g-g.min())/(g.max()-g.min()+1e-6)
# slight gamma to lift mid relief
g = g**0.85
h16 = (g*65535).astype(np.uint16)
cv2.imwrite("heightmap_relief.png", h16)
print("WxH", W, H, "| wrote reference_clean.png, heightmap_relief.png, _wm_mask.png")
print("mask px:", int((mask>0).sum()))
