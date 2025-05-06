import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
import random
import time
import json
from pupil_apriltags import Detector
from multiprocessing import Process
from collections import deque


class CameraProcess(Process):
    def __init__(self, cam_q, stop_event):
        super().__init__()
        self.camera_q = cam_q
        self.stop_event = stop_event
        
    def run(self):
        cap = cv.VideoCapture(0)
        cv.namedWindow('AprilTag detections', cv.WINDOW_NORMAL)
        cv.resizeWindow('AprilTag detections', 1280, 960)  

        if not cap.isOpened():
            raise IOError('Cannot open camera / file')

        detector = Detector(
            families="tag36h11",
            nthreads=1,
            quad_decimate=1.0,
            quad_sigma=0.0,
            refine_edges=1,
            decode_sharpening=0.25,
            debug=0
        )

        ret, first = cap.read()
        if not ret:
            raise IOError('Could not grab first frame')

        H, W = first.shape[:2]

        plt.ion()
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.set_title('Bot positions')
        ax.set_xlabel('x (pixels)'); ax.set_ylabel('y (pixels)')
        ax.set_xlim(0, W); ax.set_ylim(H, 0)
        ax.grid(True)

        tag_data = {}

        camera_data = np.load('camera_calibration.npz')
        camera_matrix = camera_data['camera_matrix']
        dist_coeffs = camera_data['dist_coeffs']

        fx = camera_matrix[0, 0]
        fy = camera_matrix[1, 1]
        cx = camera_matrix[0, 2]
        cy = camera_matrix[1, 2]

        def get_color():
            return [random.random() for _ in range(3)]

        last_write_time = time.time()
        write_interval = 0.5

        while cap.isOpened() and not self.stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            detections = detector.detect(gray, estimate_tag_pose=True, camera_params=[fx, fy, cx, cy], tag_size=0.049)

            for d in detections:
                tag_id = d.tag_id
                cX, cY = int(d.center[0]), int(d.center[1])
                pts = [(int(p[0]), int(p[1])) for p in d.corners]
                for i in range(4):
                    cv.line(frame, pts[i], pts[(i+1) % 4], (0, 255, 0), 2)
                cv.circle(frame, (cX, cY), 4, (0, 0, 255), -1)
                cv.putText(frame, f"ID:{tag_id}", (pts[0][0], pts[0][1] - 10),
                cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                position = {"id": tag_id, "position": (cX, cY)}
                self.camera_q.put(position)
                if hasattr(d, 'pose_t'):
                    x, y, z = d.pose_t.flatten()
                    print(f"Tag {tag_id} position: x={x:.3f} m, y={y:.3f} m, z={z:.3f} m")

                if tag_id not in tag_data:
                    color = get_color()
                    tag_data[tag_id] = {
                        'x': [], 'y': [],
                        'trail': ax.plot([], [], '-', lw=1, color=color)[0],
                        'dot': ax.plot([], [], 'o', ms=6, color=color)[0],
                        'prev_angle': None,
                        'prev_time': None,
                        'ang_vel': 0.0,
                        'angle_history': deque()
                    }
                    
                tag_data[tag_id]['x'].append(cX)
                tag_data[tag_id]['y'].append(cY)
                tag_data[tag_id]['trail'].set_data(tag_data[tag_id]['x'], tag_data[tag_id]['y'])
                tag_data[tag_id]['dot'].set_data([cX], [cY])

                cornerA, cornerB = d.corners[0], d.corners[1]
                delta_x = cornerB[0] - cornerA[0]
                delta_y = cornerB[1] - cornerA[1]
                angle_rad = np.arctan2(delta_y, delta_x)
                angle_deg = np.degrees(angle_rad)

                now = time.time()
                angle_history = tag_data[tag_id]['angle_history']
                angle_history.append((now, angle_deg))

                while len(angle_history) > 1 and now - angle_history[0][0] > 0.5:
                    angle_history.popleft()

                ang_vel = tag_data[tag_id]['ang_vel']
                if len(angle_history) >= 2:
                    t0, a0 = angle_history[0]
                    t1, a1 = angle_history[-1]
                    dt = t1 - t0
                    dtheta = (a1 - a0 + 180) % 360 - 180
                    if dt > 0:
                        ang_vel = dtheta / dt
                        tag_data[tag_id]['ang_vel'] = ang_vel

                tag_data[tag_id]['prev_angle'] = angle_deg
                tag_data[tag_id]['prev_time'] = now

                cv.putText(frame, f"{ang_vel:.1f} deg/s", (pts[0][0], pts[0][1] - 30),
                        cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)


            if time.time() - last_write_time > write_interval:
                export_data = {}
                for tag_id, data in tag_data.items():
                    if data['x'] and data['y']:
                        export_data[tag_id] = {
                            'position': {
                                'x': data['x'][-1],
                                'y': data['y'][-1]
                            },
                            'angular_velocity_deg_per_sec': data['ang_vel']
                        }
                with open("tracking_output.json", "w") as f:
                    json.dump(export_data, f, indent=4)
                last_write_time = time.time()

            fig.canvas.draw_idle()
            plt.pause(0.001)

            fig.canvas.draw_idle()
            plt.pause(0.001)

            cv.imshow('AprilTag detections', frame)
            if cv.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv.destroyAllWindows()
        plt.ioff(); plt.show()

