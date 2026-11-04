import cv2, numpy as np
img = cv2.imread("reference_img.jpeg")
H,W = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# band where watermark sits
band = np.zeros((H,W), np.uint8)
y0,y1 = int(0.45*H), int(0.63*H)
x0,x1 = int(0.05*W), int(0.97*W)
band[y0:y1, x0:x1] = 255

# tophat (bright text cores) + blackhat (dark edges) -> full glyph mask
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))
th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
m = ((th>8)|(bh>8)).astype(np.uint8)*255
m = m & band
m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)), iterations=2)
m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)), iterations=2)

clean = cv2.inpaint(img, m, 5, cv2.INPAINT_NS)
clean = cv2.inpaint(clean, m, 3, cv2.INPAINT_TELEA)
cv2.imwrite("reference_clean.png", clean)
cv2.imwrite("_wm_mask.png", m)
print("mask px:", int((m>0).sum()))
