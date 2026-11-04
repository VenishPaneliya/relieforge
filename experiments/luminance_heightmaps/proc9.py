import cv2, numpy as np
depth = cv2.imread("depth_raw.png", cv2.IMREAD_UNCHANGED).astype(np.float32)/65535.0
img = cv2.imread("reference_img.jpeg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
m = cv2.imread("_wm_mask.png",0)
gray = cv2.inpaint(gray, m, 5, cv2.INPAINT_TELEA).astype(np.float32)

H,W = depth.shape
depth = cv2.GaussianBlur(depth,(0,0),2.5)
depth_n = (depth-depth.min())/(depth.max()-depth.min()+1e-6)

# ONLY coarse carved-form detail (swirl ridges / big grooves), grain removed
coarse = cv2.GaussianBlur(gray,(0,0),5) - cv2.GaussianBlur(gray,(0,0),16)
coarse = np.clip(coarse,-30,30)/30.0
coarse = cv2.GaussianBlur(coarse,(0,0),1.5)        # de-grain

MAIN, COARSE = 42.0, 5.0
Hm = depth_n*MAIN + coarse*COARSE
Hm = cv2.GaussianBlur(Hm,(0,0),1.2)                # anti-alias to stop picket-fence
rng = float(Hm.max()-Hm.min())
Hn = (Hm-Hm.min())/(rng+1e-6)
cv2.imwrite("heightmap_relief.png",(Hn*65535).astype(np.uint16))

# grain map for material bump (shading only, not geometry)
grain = gray - cv2.GaussianBlur(gray,(0,0),2.0)
grain = (grain-grain.min())/(grain.max()-grain.min()+1e-6)
cv2.imwrite("grain_bump.png",(grain*255).astype(np.uint8))
print("carve range mm: %.1f strength=%.4f" % (rng, rng/1000))
