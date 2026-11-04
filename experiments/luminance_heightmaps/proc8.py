import cv2, numpy as np
depth = cv2.imread("depth_raw.png", cv2.IMREAD_UNCHANGED).astype(np.float32)/65535.0
img = cv2.imread("reference_img.jpeg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
m = cv2.imread("_wm_mask.png",0)
gray = cv2.inpaint(gray, m, 5, cv2.INPAINT_TELEA).astype(np.float32)

H,W = depth.shape
# gentle contrast on depth, keep smooth
depth = cv2.GaussianBlur(depth,(0,0),2)
depth_n = (depth-depth.min())/(depth.max()-depth.min()+1e-6)

# luminance frequency layers for fine detail
glow = cv2.GaussianBlur(gray,(0,0),10)
mid  = cv2.GaussianBlur(gray,(0,0),3) - glow
hi   = gray - cv2.GaussianBlur(gray,(0,0),1.5)
def sn(x,c):
    x=np.clip(x,-c,c)/c; return x
mid_s = sn(mid,30); hi_s = sn(hi,20)

MAIN, MID, HI = 32.0, 9.0, 3.0     # mm
Hm = depth_n*MAIN + mid_s*MID + hi_s*HI
rng = float(Hm.max()-Hm.min())
Hn = (Hm-Hm.min())/(rng+1e-6)
cv2.imwrite("heightmap_relief.png",(Hn*65535).astype(np.uint16))
print("combined carve range mm: %.1f  strength=%.4f" % (rng, rng/1000))
