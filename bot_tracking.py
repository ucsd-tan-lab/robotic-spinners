import numpy as np
import cv2 as cv
import apriltag

# Open video file or webcam (0 for default camera)
cap = cv.VideoCapture(0)  # Replace 0 with 'video.mp4' for a file

if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

options = apriltag.DetectorOptions(families="tag36h11")
detector = apriltag.Detector(options)

frame_count = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break
        
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    circles = cv.HoughCircles(
        gray, cv.HOUGH_GRADIENT, dp=1.2, minDist=50,
        param1=50, param2=30, minRadius=20, maxRadius=200
    )

    if circles is not None:
        if frame_count % 5 == 0:
            circles = np.round(circles[0, :1]).astype("int")
            for (x, y, r) in circles:
                cv.circle(frame, (x, y), r, (255, 0, 0), 2)
                cv.circle(frame, (x, y), 2, (255, 0, 0), 3)

            detections = detector.detect(gray)
            for detect in detections:
                (ptA, ptB, ptC, ptD) = detect.corners
                ptB = (int(ptB[0]), int(ptB[1]))
                ptC = (int(ptC[0]), int(ptC[1]))
                ptD = (int(ptD[0]), int(ptD[1]))
                ptA = (int(ptA[0]), int(ptA[1]))
                cv.line(frame, ptA, ptB, (0, 255, 0), 2)
                cv.line(frame, ptB, ptC, (0, 255, 0), 2)
                cv.line(frame, ptC, ptD, (0, 255, 0), 2)
                cv.line(frame, ptD, ptA, (0, 255, 0), 2)
                (cX, cY) = (int(detect.center[0]), int(detect.center[1]))
                cv.circle(frame, (cX, cY), 5, (0, 0, 255), -1)

                for (x, y, r) in circles:
                    distance = np.sqrt((cX - x) ** 2 + (cY - y) ** 2)
                    if distance <= r:
                        cv.circle(frame, (x, y), r, (0, 255, 255), 2)
                        cv.putText(frame, "AprilTag in Circle", (x - r, y - r - 10),
                                cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

                tagFamily = detect.tag_family.decode("utf-8")
                cv.putText(frame, tagFamily, (ptA[0], ptA[1] - 15),
                        cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv.imshow('Camera', frame)
    
    # Exit on pressing 'q'
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

    frame_count += 1

# Cleanup
cap.release()
cv.destroyAllWindows()