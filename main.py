import eventlet
eventlet.monkey_patch()         # modify Python's standard library modules at runtime to make them cooperative with Eventlet's event loop

import warnings
warnings.filterwarnings(
    "ignore", category=FutureWarning, message=".*torch.distributed.reduce_op.*"         # Monkey patch throws annoying warnings when it reads deprecated warnings in pytorch libraries
)

import threading
import multiprocessing
import logging
from queue import Queue
import sys

from threads.mqtt import MQTT_Thread
from threads.data_processor import Data_Processor_Thread
from threads.camera import CameraProcess
from threads.real_time_RL import Real_Time_RL_Thread
from robot_states import RobotStates
from app.backend.app import app, socketio
from app.backend.websocket import WebsocketHandler


log_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(threadName)s - %(message)s')
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(log_formatter)

root_logger = logging.getLogger()
root_logger.setLevel(logging.DEBUG)
root_logger.addHandler(console_handler)

logger = logging.getLogger(__name__)

# Store Data
robot_states = RobotStates()

# Queues
camera_to_main_queue = multiprocessing.Queue()
mqtt_to_main_queue = Queue()    # Sends actions to the robots
main_to_mqtt_queue = Queue()    # Collects current states from robots

# Thread Items
stop_threads = threading.Event()
stop_process = multiprocessing.Event()
threads = []


enable_real_time_rl = True # Set True if we want real time reinforcement learning. Set False if you want to run controllable bots as usual. -Andrew
pool_cen_x = -0.95        #calibrations
pool_cen_y = -0.53
pool_scale = 24.0

if __name__ == "__main__":
    logger.info("*************************************")
    logger.info("      Application Starting Up        ")
    logger.info("*************************************")
    
    try:
        logger.info("Creating and starting threads...")
        threads.append(MQTT_Thread(main_to_mqtt_queue, mqtt_to_main_queue, stop_threads))
        threads.append(Data_Processor_Thread(robot_states, mqtt_to_main_queue, camera_to_main_queue, stop_threads))
        if(enable_real_time_rl):
            threads.append(Real_Time_RL_Thread(robot_states, main_to_mqtt_queue, stop_threads, pool_cen_x, pool_cen_y, pool_scale))
            logger.info("Reinforcement learning thread activating...")
        for thread in threads:
            thread.start()
            
        logger.info("Creating and starting camera process...")    
        camera = CameraProcess(camera_to_main_queue, stop_process, robot_states)
        camera.start()    
            
        logger.info("Starting Flask-SocketIO server...")
        WebsocketHandler(socketio, robot_states, main_to_mqtt_queue, stop_threads)
        socketio.run(app, host="0.0.0.0", port=5000)
    except KeyboardInterrupt:
        stop_threads.set()
        stop_process.set()
        # Should add join()