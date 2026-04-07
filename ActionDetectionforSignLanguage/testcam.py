import cv2

for i in range(6):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    print(f"Camera index {i} -> opened: {cap.isOpened()}")
    if cap.isOpened():
        ret, frame = cap.read()
        print(f"   frame read: {ret}")
        cap.release()
