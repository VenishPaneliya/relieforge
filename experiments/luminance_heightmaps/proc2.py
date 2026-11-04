import cv2, numpy as np
img = cv2.imread("reference_img.jpeg")
H,W = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

# ---- flatten watermark band in heightmap ----
y0,y1 = int(0.45*H), int(0.63*H)
med = cv2.medianBlur(gray.astype(np.uint8), 11).astype(np.float32)
# feathered vertical blend weight for the band
w = np.zeros((H,1), np.float32)
yy = np.arange(H)
import math
for i in yy:
    if y0 <= i <= y1:
        # cosine feather to 1 in middle of band
        t = (i-y0)/(y1-y0)
        w[i,0] = np.sin(t*math.pi)   # 0 at edges,1 middle
w = np.clip(w,0,1)
g = gray*(1-w) + med*w

# ---- denoise + local contrast ----
g = cv2.bilateralFilter(g.astype(np.float32), 7, 25, 25)
blur = cv2.GaussianBlur(g,(0,0),8)
g = np.clip(g + 0.45*(g-blur),0,255)
g = (g-g.min())/(g.max()-g.min()+1e-6)
g = g**0.85
cv2.imwrite("heightmap_relief.png",(g*65535).astype(np.uint16))

# ---- gold mask from original color (yellow & saturated) ----
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
Hh,Ss,Vv = hsv[:,:,0].astype(int), hsv[:,:,1], hsv[:,:,2]
gold = ((Hh>=14)&(Hh<=34)&(Ss>95)&(Vv>70)).astype(np.uint8)*255
gold = cv2.morphologyEx(gold, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
gold = cv2.morphologyEx(gold, cv2.MORPH_CLOSE, np.ones((7,7),np.uint8))
gold = cv2.GaussianBlur(gold,(0,0),1.5)
cv2.imwrite("gold_mask.png", gold)
print("gold fraction %.1f%%" % (100*(gold>128).mean()))
print("done: heightmap_relief.png, gold_mask.png")
