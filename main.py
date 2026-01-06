import cv2
import numpy as np

#输入要读取的图片 path="..."
path = "page1.jpg"
img = cv2.imread(path)
if img is None:
    print("没找到图片")
    exit()

#缩放
ratio = img.shape[1] / 500.0
h = int(img.shape[0] / ratio)
img = cv2.resize(img, (500, h))
orig = img.copy()

#边缘检测
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
edged = cv2.Canny(blur, 30, 120)
kernel = np.ones((3, 3), np.uint8)
edged = cv2.dilate(edged, kernel, iterations=2)
cv2.imwrite("step1.jpg", edged)

#轮廓提取
cnts, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]

doc_cnt = None
for c in cnts:
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)
    if len(approx) == 4:
        doc_cnt = approx
        break

if doc_cnt is not None:
    cv2.drawContours(img, [doc_cnt], -1, (0, 255, 0), 2)
    cv2.imwrite("step2.jpg", img)

    #透视变换
    pts = doc_cnt.reshape(4, 2) * ratio
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    (tl, tr, br, bl) = rect

    w = max(int(np.linalg.norm(br - bl)), int(np.linalg.norm(tr - tl)))
    h = max(int(np.linalg.norm(tr - br)), int(np.linalg.norm(tl - bl)))

    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(cv2.imread(path), M, (w, h))
    cv2.imwrite("step3.jpg", warped)

    #二值化
    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    res = cv2.adaptiveThreshold(warped_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 61, 10)
    cv2.imwrite("step4.jpg", res)

    print("成功，请到文件夹查看结果")
else:
    print("失败")