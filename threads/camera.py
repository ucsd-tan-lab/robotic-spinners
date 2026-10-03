import math
import numpy as np
import cv2 as cv
from pupil_apriltags import Detector
from multiprocessing import Process

import os
from contextlib import contextmanager


@contextmanager             #Trying to prevent annoying AprilTag messages
def silence_c_stderr():
    # Open a pointer to dev/null
    devnull = os.open(os.devnull, os.O_WRONLY)
    # Duplicate stderr's file descriptor so we can restore it later
    old_stderr = os.dup(2)
    try:
        # Redirect stderr (fd 2) to dev/null
        os.dup2(devnull, 2)
        yield
    finally:
        # Restore stderr
        os.dup2(old_stderr, 2)
        os.close(devnull)
        os.close(old_stderr)


class CameraProcess(Process):
    def __init__(self, cam_q, stop_event, robot_states):
        super().__init__()
        self.camera_q = cam_q
        self.stop_event = stop_event
        self.robot_states = robot_states
    
    def run(self):
        cap = cv.VideoCapture(0)                                        # 0 if there is only one camera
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
            quad_decimate=1.0,      # modifying these parameters could help with detections in different conditions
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
        
        
            
        while cap.isOpened() and not self.stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                break


            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            
            with silence_c_stderr():
                detections = detector.detect(gray, estimate_tag_pose=True, camera_params=[fx, fy, cx, cy], tag_size=0.049)


            tag_data = {}

            for d in detections:
                tag_id = d.tag_id
                
                if hasattr(d, 'pose_t'):
                    x_m, y_m, z_m = d.pose_t.flatten()
                else:
                    continue
                
                R = d.pose_R
                yaw = math.atan2(R[1, 0], R[0, 0])                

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
            
            
                                
            self.camera_q.put(tag_data.copy())

            cv.imshow('AprilTag detections', frame)
            if cv.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv.destroyAllWindows()

