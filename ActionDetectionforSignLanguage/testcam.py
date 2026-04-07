import cv2

for i in range(6):
    cap = cv2.VideoCapture(i)
    print(f"Camera index {i} -> opened: {cap.isOpened()}")
    if cap.isOpened():
        ret, frame = cap.read()
        print(f"   frame read: {ret}")
        if ret:
            print(f"   frame shape: {frame.shape}")
        cap.release()
