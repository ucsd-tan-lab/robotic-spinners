import ast
import logging
import threading
import time


logger = logging.getLogger(__name__)

class Data_Processor_Thread(threading.Thread):
    def __init__(self, robot_states, mqtt_q, camera_q, shutdown_event):
        super().__init__()
        self._stop_event = shutdown_event
        self.robot_states = robot_states
        self.camera_q = camera_q
        self.mqtt_q = mqtt_q
        
    def run(self):
        logger.info("Data Processor thread started")
        while not self._stop_event.is_set():
            # data: {ID: {"position": (x, y, z)}, "global": {"com": (com_x, com_y), "com_vel": (com_vel_x, com_vel_y)}}
            while not self.camera_q.empty():
                data = self.camera_q.get()
                for key in data.keys():
                    if key == "global":
                        self.robot_states.update_global("com", data[key]["com"])
                        self.robot_states.update_global("com_vel", data[key]["com_vel"])
                    else:
                        self.robot_states.update_state(key, "position", data[key]["position"])
            while not self.mqtt_q.empty():
                data = ast.literal_eval(self.mqtt_q.get())
                if "status" in data:
                    self.robot_states.update_state(data["id"], "status", data["status"])
                elif "angular" in data:
                    self.robot_states.update_state(data["id"], "angular", data["angular"])
                # might need pwm here
                # elif "PWM" in data:
                #     self.robot_states.update_state(data["id"], "PWM", data["PWM"])
                else:
                    print("Unknown Message???")
            print("Robots", self.robot_states.get_all_robots())
            print("Global", self.robot_states.get_global())
                
            # Set time such that queue doesn't get blocked by too much data
            time.sleep(0.1)
        