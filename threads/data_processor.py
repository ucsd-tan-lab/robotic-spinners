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
            while not self.camera_q.empty():
                data = self.camera_q.get()
                if "position" in data:
                    self.robot_states.update_state(data["id"], "position", data["position"])
                else:
                    print("Unknown Message???")
            while not self.mqtt_q.empty():
                data = ast.literal_eval(self.mqtt_q.get())
                if "status" in data:
                    self.robot_states.update_state(data["id"], "status", data["status"])
                elif "angular" in data:
                    self.robot_states.update_state(data["id"], "angular", data["angular"])
                else:
                    print("Unknown Message???")
                
            # Set time such that queue doesn't get blocked by too much data
            time.sleep(0.1)
        