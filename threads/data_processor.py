import ast
import logging
import threading
import time
import os
from datetime import datetime
import csv

logger = logging.getLogger(__name__)

class Data_Processor_Thread(threading.Thread):
    def __init__(self, robot_states, mqtt_q, camera_q, shutdown_event):
        super().__init__()
        self._stop_event = shutdown_event
        self.robot_states = robot_states
        self.camera_q = camera_q
        self.mqtt_q = mqtt_q
    
    def run(self):
        os.makedirs("tag_logs", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_exists = False
        log_filename = os.path.join("tag_logs", f"trajectories_{timestamp}.csv")
        fieldnames = ['timestamp', 'tag_id', 'x_position', 'y_position', 'angle', 'PWM']
        logger.info("Data Processor thread started")


        while not self._stop_event.is_set():
            # data: {ID: {"position": (x, y), "angle": (theta)}, "global": {"com": (com_x, com_y), "com_vel": (com_vel_x, com_vel_y)}}
            
            while not self.camera_q.empty():
                data = self.camera_q.get()
                for key in data.keys():
                    if key == "global": 
                        self.robot_states.update_global("com", data[key]["com"])            #global states of the swarm
                        self.robot_states.update_global("com_vel", data[key]["com_vel"])
                    else:
                        self.robot_states.update_state(key, "position", data[key]["position"])   #local states for each robot   
                        self.robot_states.update_state(key, "angle", data[key]["angle"])
            
            while not self.mqtt_q.empty():
                data = ast.literal_eval(self.mqtt_q.get())
                if "status" in data:
                    self.robot_states.update_state(int(data["id"]), "status", data["status"])           #not yet used
                elif "angular" in data:
                    self.robot_states.update_state(int(data["id"]), "angular", data["angular"])         #not yet used
                elif "PWM" in data:
                    self.robot_states.update_state(int(data["id"]), "PWM", data["PWM"])         #PWM for each robot
                else:
                    print("Unknown Message???")



            #Take a snapshot of all active robot states and log them at this timestep
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            active_robots = self.robot_states.get_all_robots() # Returns a shallow copy of self._states
            
            if active_robots:
                with open(log_filename, 'a', newline='') as csvfile:
                    csv_writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                    
                    if not file_exists:
                        csv_writer.writeheader()
                        file_exists = True
                    
                    for tag_id, states in active_robots.items():
                        position = states.get("position")
                        angle = states.get("angle")
                        pwm = states.get("PWM", 0)      #return 0 if we haven't received PWM signal from this bot yet
                        
                        csv_writer.writerow({
                            'timestamp': current_time,
                            'tag_id': tag_id,
                            'x_position': position[0] if isinstance(position, (list, tuple)) else None,
                            'y_position': position[1] if isinstance(position, (list, tuple)) and len(position) > 1 else None,
                            'angle': angle[0] if isinstance(angle, (list, tuple)) else angle,
                            'PWM': pwm
                        })

                    csvfile.flush()
                        
             
            time.sleep(0.1)         # Set time such that queue doesn't get blocked by too much data











        