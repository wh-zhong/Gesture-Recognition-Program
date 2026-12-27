# Goal here is to isolate the hand from the background using OpenCV colour thresholding and contour detection

import cv2

cap = cv2.VideoCapture(0)

cv2.namedWindow("Trackbars") # create a window for the trackbars

# first parameter is the name of the trackbar, second parameter is the name of the window where the trackbar will be displayed,
# third parameter is the initial value of the trackbar, fourth parameter is the maximum value of the trackbar, 
# and fifth parameter is a callback function that will be called whenever the trackbar value changes.'
cv2.createTrackbar("Lower Hue", "Trackbars", 0, 179, lambda x: None)
cv2.createTrackbar("Upper Hue", "Trackbars", 20, 179, lambda x: None)

cv2.createTrackbar("Lower Saturation", "Trackbars", 0, 255, lambda x: None)
cv2.createTrackbar("Upper Saturation", "Trackbars", 150, 255, lambda x: None)

cv2.createTrackbar("Lower Value", "Trackbars", 0, 255, lambda x: None)
cv2.createTrackbar("Upper Value", "Trackbars", 0, 255, lambda x: None)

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

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV) # convert the ROI from BGR to HSV color space

    lower_hue = cv2.getTrackbarPos("Lower Hue", "Trackbars")
    upper_hue = cv2.getTrackbarPos("Upper Hue", "Trackbars")
    lower_saturation = cv2.getTrackbarPos("Lower Saturation", "Trackbars")
    upper_saturation = cv2.getTrackbarPos("Upper Saturation", "Trackbars")
    lower_value = cv2.getTrackbarPos("Lower Value", "Trackbars")
    upper_value = cv2.getTrackbarPos("Upper Value", "Trackbars")

    # first argument is the source image, second argument is the lower bound of the HSV values for skin color,
    # third argument is the upper bound of the HSV values for skin color, and fourth argument is the destination image
    # where the result will be stored.
    mask = cv2.inRange(hsv, (lower_hue, lower_saturation, lower_value), (upper_hue, upper_saturation, upper_value)) # threshold the ROI to isolate skin color
    result = cv2.bitwise_and(roi, roi, mask=mask) # apply the mask to the ROI to isolate the hand

    # Values that worked best
    # (0, 31, 71) to (28, 255, 255)

    cv2.imshow("Webcam Test", frame)
    cv2.imshow("ROI", roi)
    cv2.imshow("Result", result)

    # 0xFF is a bitwise AND operation that ensures only the last 8 bits of the key pressed are considered. 
    # This is necessary because cv2.waitKey() returns a 32-bit integer, but we only want to check the last 
    # 8 bits for the ASCII value of the key pressed.
    # The ord() function returns the ASCII value of the character 'q', which is 113.
    if cv2.waitKey(1) & 0xFF == ord('q'): # press 'q' to quit the program
        break
# Release the webcam and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()