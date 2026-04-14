import cv2 as cv
import numpy as np
import math
from pupil_apriltags import Detector

# --- Parameters ---
image_path = "C:/Users/Active Matter Lab/Pictures/Camera Roll/clusters.jpg" # Replace with your image file path
tag_size = 0.049  # Tag size in meters
camera_params = [600, 600, 320, 240]  # fx, fy, cx, cy — dummy values; use calibrated ones if you have them

# --- Load image ---
image = cv.imread(image_path)
if image is None:
    raise ValueError(f"Image not found at {image_path}")

gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

# --- Create detector ---
detector = Detector(
    families="tag36h11",
    nthreads=1,
    quad_decimate=1.0,
    quad_sigma=0.0,
    refine_edges=1,
    decode_sharpening=0.25,
    debug=0
)

# --- Detect tags ---
detections = detector.detect(gray, estimate_tag_pose=True, camera_params=camera_params, tag_size=tag_size)

# --- Draw results ---
for d in detections:
    tag_id = d.tag_id
    if hasattr(d, 'pose_t'):
        x_m, y_m, z_m = d.pose_t.flatten()
        R = d.pose_R
        yaw = math.atan2(R[1, 0], R[0, 0])
        print(f"Tag {tag_id}: x={x_m:.2f} m, y={y_m:.2f} m, yaw={yaw:.2f} rad")

    # Draw the tag on the image
    pts = [(int(p[0]), int(p[1])) for p in d.corners]
    for i in range(4):
        cv.line(image, pts[i], pts[(i+1)%4], (0, 255, 0), 2)
    cv.circle(image, (int(d.center[0]), int(d.center[1])), 5, (0, 0, 255), -1)
    cv.putText(image, f"ID: {tag_id}", (pts[0][0], pts[0][1] - 10), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

# --- Show result ---
cv.imshow("AprilTag Detection", image)
cv.waitKey(0)
cv.destroyAllWindows()
