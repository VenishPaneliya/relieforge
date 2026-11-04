import cv2, numpy as np
img = cv2.imread("reference_img.jpeg")
H,W = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ---- generous watermark mask across its bounding band ----
band = np.zeros((H,W), np.uint8)
y0,y1 = int(0.46*H), int(0.62*H)
x0,x1 = int(0.06*W), int(0.96*W)
band[y0:y1, x0:x1] = 255
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15))
th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
m = (((th>6)|(bh>6)).astype(np.uint8)*255) & band
m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9,9),np.uint8), iterations=2)
m = cv2.dilate(m, np.ones((5,5),np.uint8), iterations=2)

# inpaint geometry (grayscale) to erase text
gfix = cv2.inpaint(gray, m, 6, cv2.INPAINT_NS)
# extra smoothing only inside mask region
gsm = cv2.GaussianBlur(gfix,(0,0),5)
mm = (cv2.GaussianBlur(m,(0,0),3)/255.0)
g = gfix*(1-mm) + gsm*mm
g = g.astype(np.float32)

# denoise + local contrast for crisp carving
g = cv2.bilateralFilter(g,7,25,25)
blur = cv2.GaussianBlur(g,(0,0),8)
g = np.clip(g + 0.45*(g-blur),0,255)
g = (g-g.min())/(g.max()-g.min()+1e-6)
g = g**0.85
cv2.imwrite("heightmap_relief.png",(g*65535).astype(np.uint16))
cv2.imwrite("_wm_mask.png", m)
print("mask px", int((m>0).sum()), "-> heightmap_relief.png")
