import cv2, numpy as np
img = cv2.imread("reference_img.jpeg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
m = cv2.imread("_wm_mask.png",0)
g = cv2.inpaint(gray, m, 5, cv2.INPAINT_TELEA)

# strong edge-preserving smoothing -> smooth ridges, crisp boundaries
g = cv2.edgePreservingFilter(cv2.cvtColor(g,cv2.COLOR_GRAY2BGR), flags=cv2.RECURS_FILTER, sigma_s=80, sigma_r=0.45)
g = cv2.edgePreservingFilter(g, flags=cv2.RECURS_FILTER, sigma_s=60, sigma_r=0.4)
g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY).astype(np.float32)
g = cv2.GaussianBlur(g,(0,0),1.6)           # kill residual grain (no sharpening!)
g = (g-g.min())/(g.max()-g.min()+1e-6)
g = g**0.9
cv2.imwrite("heightmap_relief.png",(g*65535).astype(np.uint16))
print("smooth heightmap written", g.shape, "min/max", float(g.min()), float(g.max()))
