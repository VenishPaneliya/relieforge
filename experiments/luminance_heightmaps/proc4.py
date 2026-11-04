import cv2, numpy as np
img = cv2.imread("reference_img.jpeg")
H,W = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
m = cv2.imread("_wm_mask.png",0)
gfix = cv2.inpaint(gray, m, 5, cv2.INPAINT_TELEA)
g = cv2.bilateralFilter(gfix.astype(np.float32),7,20,20)
blur = cv2.GaussianBlur(g,(0,0),7)
g = np.clip(g + 0.25*(g-blur),0,255)      # mild detail, won't amplify residue
g = (g-g.min())/(g.max()-g.min()+1e-6)
g = g**0.9
cv2.imwrite("heightmap_relief.png",(g*65535).astype(np.uint16))
print("heightmap_relief.png written", g.shape)
