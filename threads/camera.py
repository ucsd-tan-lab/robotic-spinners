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
        ax.set_title('Bot positions (meters)')
        ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
        ax.set_xlim(1, -1); ax.set_ylim(1, -1)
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

            current_tag_ids = set()
            for d in detections:
                tag_id = d.tag_id
                current_tag_ids.add(tag_id)
                if hasattr(d, 'pose_t'):
                    x_m, y_m, z_m = d.pose_t.flatten()
                else:
                    continue

                pts = [(int(p[0]), int(p[1])) for p in d.corners]
                for i in range(4):
                    cv.line(frame, pts[i], pts[(i+1) % 4], (0, 255, 0), 2)
                cv.circle(frame, (int(d.center[0]), int(d.center[1])), 4, (0, 0, 255), -1)
                cv.putText(frame, f"ID:{tag_id}", (pts[0][0], pts[0][1] - 10),
                cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                position = {"id": tag_id, "position": (x_m, y_m, z_m)}
                self.camera_q.put(position)
                print(f"Tag {tag_id} position: x={x_m:.3f} m, y={y_m:.3f} m, z={z_m:.3f} m")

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
                    
                tag_data[tag_id]['x'].append(x_m)
                tag_data[tag_id]['y'].append(y_m)
                tag_data[tag_id]['trail'].set_data(tag_data[tag_id]['x'], tag_data[tag_id]['y'])
                tag_data[tag_id]['dot'].set_data([x_m], [y_m])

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

            # --- Swarm CoM and related calculations in meters ---
            positions = np.array([
                [tag_data[tag_id]['x'][-1], tag_data[tag_id]['y'][-1]]
                for tag_id in current_tag_ids
                if tag_id in tag_data and tag_data[tag_id]['x'] and tag_data[tag_id]['y']
            ])
            if len(positions) > 0:
                com_x, com_y = np.mean(positions, axis=0)
                
                if not hasattr(self, 'prev_com'):
                    self.prev_com = (com_x, com_y)
                    self.prev_com_time = time.time()
                    com_vx, com_vy = 0.0, 0.0
                else:
                    dt = time.time() - self.prev_com_time
                    if dt > 0:
                        com_vx = (com_x - self.prev_com[0]) / dt
                        com_vy = (com_y - self.prev_com[1]) / dt
                    else:
                        com_vx, com_vy = 0.0, 0.0
                    self.prev_com = (com_x, com_y)
                    self.prev_com_time = time.time()
                
                goal = np.array([0.0, 0.0])  # e.g., origin as goal

                if hasattr(self, 'goal_marker'):
                    self.goal_marker.remove()
                if hasattr(self, 'goal_text'):
                    self.goal_text.remove()
                self.goal_marker, = ax.plot([goal[0]], [goal[1]], 'go', ms=12, label='Goal')
                self.goal_text = ax.text(goal[0], goal[1], f"Goal\n({goal[0]:.3f}, {goal[1]:.3f})",
                                         color='green', fontsize=8, ha='center', va='bottom')

                for tag_id, data in tag_data.items():
                    if data['x'] and data['y']:
                        rx, ry = data['x'][-1], data['y'][-1]
                        rel_angle = np.degrees(np.arctan2(ry - com_y, rx - com_x))
                        d_robot_goal = np.linalg.norm([rx - goal[0], ry - goal[1]])
                        d_com_goal = np.linalg.norm([com_x - goal[0], com_y - goal[1]])
                        delta_d = d_robot_goal - d_com_goal
                        data['com_x'] = com_x
                        data['com_y'] = com_y
                        data['com_vx'] = com_vx
                        data['com_vy'] = com_vy
                        data['rel_angle'] = rel_angle
                        data['delta_d'] = delta_d

                if hasattr(self, 'com_marker'):
                    self.com_marker.remove()
                if hasattr(self, 'com_text'):
                    self.com_text.remove()
                self.com_marker, = ax.plot([com_x], [com_y], 'r*', ms=15, label='CoM')
                self.com_text = ax.text(com_x, com_y, f"CoM\n({com_x:.3f}, {com_y:.3f})\nV=({com_vx:.3f},{com_vy:.3f})", 
                                        color='red', fontsize=8, ha='left', va='bottom')

                for tag_id, data in tag_data.items():
                    if data['x'] and data['y']:
                        rx, ry = data['x'][-1], data['y'][-1]
                        if 'info_text' in data and data['info_text'] is not None:
                            data['info_text'].remove()
                        data['info_text'] = ax.text(
                            rx, ry,
                            f"θ={data['rel_angle']:.1f}°\nδd={data['delta_d']:.3f}",
                            color='blue', fontsize=7, ha='right', va='top'
                        )

            if time.time() - last_write_time > write_interval:
                export_data = {}
                for tag_id, data in tag_data.items():
                    if data['x'] and data['y']:
                        export_data[tag_id] = {
                            'position': {
                                'x': data['x'][-1],
                                'y': data['y'][-1]
                            },
                            'angular_velocity_deg_per_sec': data['ang_vel'],
                            'com': {
                                'x': data.get('com_x', None),
                                'y': data.get('com_y', None),
                                'vx': data.get('com_vx', None),
                                'vy': data.get('com_vy', None)
                            },
                            'relative_angle_deg': data.get('rel_angle', None),
                            'delta_d': data.get('delta_d', None)
                        }
                with open("tracking_output.json", "w") as f:
                    json.dump(export_data, f, indent=4)
                last_write_time = time.time()

            fig.canvas.draw_idle()
            plt.pause(0.001)

            cv.imshow('AprilTag detections', frame)
            if cv.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv.destroyAllWindows()
        plt.ioff(); plt.show()

