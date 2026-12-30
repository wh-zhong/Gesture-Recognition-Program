# Goal here is to isolate the hand from the background using OpenCV colour thresholding and contour detection

import cv2
import numpy as np

cap = cv2.VideoCapture(0)

lower = upper = None

while True:
    # ok determines if the webcam was able to read the frame
    # frame is the actual frame that was read from the webcam
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1) # mirror the frame so it matches the user's movements

    # Draw a rectangle on the frame to indicate the area where the user should place their hand for gesture recognition
    # The rectangle is drawn from the top-left corner (50, 100) to the bottom-right corner
    # (300, 350) with a green color (0, 255, 0) and a thickness of 2 pixels.
    cv2.rectangle(frame, (50, 100), (300, 350), (0, 255, 0), 2)

    # Extract the region of interest (ROI) from the frame, which is the area inside the rectangle where the
    #  user should place their hand for gesture recognition.
    roi = frame[100:350, 50:300].copy()

    ycrcb = cv2.cvtColor(cv2.GaussianBlur(roi, (5, 5), 0), cv2.COLOR_BGR2YCrCb)
    mask = np.zeros(roi.shape[:2], np.uint8)

    cv2.rectangle(roi, (100, 100), (150, 150), (255, 0, 0), 1)  # sample patch

    if lower is not None:
        mask = cv2.inRange(ycrcb, lower, upper)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # remove specks
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # fill holes

    # result = cv2.bitwise_and(roi, roi, mask=mask) # apply the mask to the ROI to isolate the hand

    cv2.imshow("Webcam Test", frame)
    cv2.imshow("ROI", roi)
    cv2.imshow("Result", mask)

    # 0xFF is a bitwise AND operation that ensures only the last 8 bits of the key pressed are considered. 
    # This is necessary because cv2.waitKey() returns a 32-bit integer, but we only want to check the last 
    # 8 bits for the ASCII value of the key pressed.
    # The ord() function returns the ASCII value of the character 'q', which is 113.
    key = cv2.waitKey(1) & 0xFF
    if key == ord('c'):
        _, cr, cb = np.median(ycrcb[100:150, 100:150].reshape(-1, 3), axis=0)
        lower = np.array([0, max(cr - 10, 0), max(cb - 10, 0)], np.uint8)
        upper = np.array([255, min(cr + 10, 255), min(cb + 10, 255)], np.uint8)
    elif key == ord('q'):
        break
# Release the webcam and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()