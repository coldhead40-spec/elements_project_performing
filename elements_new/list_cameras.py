"""Find out which camera number is which.   python list_cameras.py

Saves camera_0.jpg, camera_1.jpg ... Open the pictures to see which one is the physical webcam
and which one is DroidCam. IMPORTANT: close TouchDesigner (or switch its Video Device In to
Active = Off) first, otherwise the camera it is using will show up as 'not available'.
"""
import os
import cv2

for i in range(6):
    ok, frame = False, None
    try:
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(i)
        if cap.isOpened():
            for _ in range(15):                   # first frames are often empty/dark
                ok, frame = cap.read()
            cap.release()
    except cv2.error:                             # index does not exist on this PC
        pass
    if ok and frame is not None:
        cv2.imwrite(f"camera_{i}.jpg", frame)
        print(f"camera {i}: OK  {frame.shape[1]}x{frame.shape[0]}  -> camera_{i}.jpg")
    else:
        print(f"camera {i}: not available (or in use by another program)")
