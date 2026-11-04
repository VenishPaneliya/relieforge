import cv2, numpy as np
img = cv2.imread("reference_img.jpeg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
m = cv2.imread("_wm_mask.png",0)

# ---- COLOR: inpaint watermark, keep detail ----
color = cv2.inpaint(img, m, 4, cv2.INPAINT_TELEA)
color = cv2.detailEnhance(color, sigma_s=8, sigma_r=0.15)
cv2.imwrite("color_clean.png", color)

# ---- HEIGHT: moderate edge-preserving (keep detail, no shards) ----
g = cv2.inpaint(gray, m, 5, cv2.INPAINT_TELEA)
g = cv2.edgePreservingFilter(cv2.cvtColor(g,cv2.COLOR_GRAY2BGR), flags=cv2.RECURS_FILTER, sigma_s=45, sigma_r=0.30)
g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY).astype(np.float32)
g = cv2.GaussianBlur(g,(0,0),1.0)
g = (g-g.min())/(g.max()-g.min()+1e-6)
g = g**0.92
cv2.imwrite("heightmap_relief.png",(g*65535).astype(np.uint16))
print("wrote color_clean.png + moderate heightmap_relief.png")
