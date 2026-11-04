import cv2, numpy as np
depth = cv2.imread("depth_raw.png", cv2.IMREAD_UNCHANGED).astype(np.float32)/65535.0
img = cv2.imread("reference_img.jpeg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
m = cv2.imread("_wm_mask.png",0)
gray = cv2.inpaint(gray, m, 5, cv2.INPAINT_TELEA).astype(np.float32)

depth = cv2.GaussianBlur(depth,(0,0),2.5)
depth_n = (depth-depth.min())/(depth.max()-depth.min()+1e-6)

coarse = cv2.GaussianBlur(gray,(0,0),5) - cv2.GaussianBlur(gray,(0,0),16)
coarse = cv2.GaussianBlur(np.clip(coarse,-30,30)/30.0,(0,0),1.5)

# figure boost: lift the closest (figure) regions
def ss(e0,e1,x): t=np.clip((x-e0)/(e1-e0),0,1); return t*t*(3-2*t)
fig = ss(0.5,0.82,depth_n)
fig = cv2.GaussianBlur(fig,(0,0),3)

MAIN, COARSE, FIG = 36.0, 5.0, 12.0
Hm = depth_n*MAIN + coarse*COARSE + fig*FIG
Hm = cv2.GaussianBlur(Hm,(0,0),1.2)
rng=float(Hm.max()-Hm.min()); Hn=(Hm-Hm.min())/(rng+1e-6)
cv2.imwrite("heightmap_relief.png",(Hn*65535).astype(np.uint16))
print("carve range mm: %.1f strength=%.4f" % (rng, rng/1000))
