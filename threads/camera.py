import time
import csv
import os
import math
from datetime import datetime

import numpy as np
import cv2 as cv
from pupil_apriltags import Detector
from multiprocessing import Process


class CameraProcess(Process):
    def __init__(self, cam_q, stop_event, robot_states):
        super().__init__()
        self.camera_q = cam_q
        self.stop_event = stop_event
        self.robot_states = robot_states
    def run(self):
        cap = cv.VideoCapture(0)
        cv.namedWindow('AprilTag detections', cv.WINDOW_NORMAL)
        cv.resizeWindow('AprilTag detections', 1280, 960)  

        if not cap.isOpened():
            raise IOError('Cannot open camera / file')
        ret, first = cap.read()
        if not ret:
            raise IOError('Could not grab first frame')

        detector = Detector(
            families="tag36h11",
            nthreads=1,
            quad_decimate=1.0,
            quad_sigma=0.0,
            refine_edges=1,
            decode_sharpening=0.25,
            debug=0
        )
        
        camera_data = np.load('camera_calibration.npz')
        camera_matrix = camera_data['camera_matrix']
        fx = camera_matrix[0, 0]
        fy = camera_matrix[1, 1]
        cx = camera_matrix[0, 2]
        cy = camera_matrix[1, 2]
        
        tag_data = {}
        
        previous_time = time.perf_counter()
        previous_com = None
        
        log_dir = "tag_logs"
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = os.path.join(log_dir, f"tag_positions_{timestamp}.csv")
        
        with open(log_filename, 'w', newline='') as csvfile:
            fieldnames = ['timestamp', 'tag_id', 'x_position', 'y_position', 'angle']
            csv_writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            csv_writer.writeheader()
            
            while cap.isOpened() and not self.stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    break

                gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                detections = detector.detect(gray, estimate_tag_pose=True, camera_params=[fx, fy, cx, cy], tag_size=0.049)
                
                current_timestamp = time.time()

                for d in detections:
                    tag_id = d.tag_id
                    
                    if hasattr(d, 'pose_t'):
                        x_m, y_m, z_m = d.pose_t.flatten()
                    else:
                        continue
                    
                    R = d.pose_R
                    yaw = math.atan2(R[1, 0], R[0, 0])                

                    csv_writer.writerow({
                        'timestamp': current_timestamp,
                        'tag_id': tag_id,
                        'x_position': x_m,
                        'y_position': y_m,
                        'angle': yaw
                    })
                    csvfile.flush()

                    pts = [(int(p[0]), int(p[1])) for p in d.corners]
                    for i in range(4):
                        cv.line(frame, pts[i], pts[(i+1) % 4], (0, 255, 0), 2)
                    cv.circle(frame, (int(d.center[0]), int(d.center[1])), 4, (0, 0, 255), -1)
                    cv.putText(frame, f"ID:{tag_id}", (pts[0][0], pts[0][1] - 10),
                    cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                    tag_data[tag_id] = {
                        "position": (x_m, y_m),
                        "angle": yaw
                    }
                
                positions = np.array([v["position"] for v in tag_data.values() if "position" in v])
                if positions.shape[0]:
                    current_time = time.perf_counter()
                    com = positions.mean(axis=0)
                    dt = current_time - previous_time
                    if previous_com is not None and dt >= 1:
                        vel = (com - previous_com) / dt
                        previous_time = current_time
                    else:
                        vel = (0.0, 0.0)
                    
                    previous_com = com
                    
                    tag_data["global"] = {
                        "com": com,
                        "com_vel": vel
                    }
                                    
                self.camera_q.put(tag_data.copy())

                cv.imshow('AprilTag detections', frame)
                if cv.waitKey(1) & 0xFF == ord('q'):
                    break

        cap.release()
        cv.destroyAllWindows()

