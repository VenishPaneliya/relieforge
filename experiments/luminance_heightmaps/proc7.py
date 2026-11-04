import cv2, numpy as np
img = cv2.imread("reference_img.jpeg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
m = cv2.imread("_wm_mask.png",0)
gray = cv2.inpaint(gray.astype(np.uint8), m, 5, cv2.INPAINT_TELEA).astype(np.float32)

# frequency separation
glow = cv2.GaussianBlur(gray,(0,0),10)          # gross form (low freq)
glow_n = (glow-glow.min())/(glow.max()-glow.min()+1e-6)
detail = gray - glow                            # fine carving (high freq), signed
detail = np.clip(detail, -28, 28)/28.0          # -1..1
# mid-freq for medium ridges
mid = cv2.GaussianBlur(gray,(0,0),3) - glow
mid = np.clip(mid,-35,35)/35.0

MAIN_MM, MID_MM, DET_MM = 36.0, 7.0, 2.5
H = glow_n*MAIN_MM + mid*MID_MM + detail*DET_MM
rng = float(H.max()-H.min())
Hn = (H-H.min())/(rng+1e-6)
cv2.imwrite("heightmap_relief.png",(Hn*65535).astype(np.uint16))

# clean color (no noise enhancement)
color = cv2.inpaint(img, m, 4, cv2.INPAINT_TELEA)
color = cv2.bilateralFilter(color, 5, 30, 30)
cv2.imwrite("color_clean.png", color)
print("carve range mm: %.1f  (set displace strength = %.4f m)" % (rng, rng/1000))
