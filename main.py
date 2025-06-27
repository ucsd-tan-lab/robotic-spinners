import threading
import multiprocessing
import logging
from queue import Queue
import sys
import os

from threads.mqtt import MQTT_Thread
from threads.data_processor import Data_Processor_Thread
from threads.camera import CameraProcess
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
mqtt_to_main_queue = Queue()
main_to_mqtt_queue = Queue()

# Thread Items
stop_threads = threading.Event()
stop_process = multiprocessing.Event()
threads = []


if __name__ == "__main__":
    logger.info("*************************************")
    logger.info("      Application Starting Up        ")
    logger.info("*************************************")
    
    try:
        logger.info("Creating and starting threads...")
        threads.append(MQTT_Thread(main_to_mqtt_queue, mqtt_to_main_queue, stop_threads))
        threads.append(Data_Processor_Thread(robot_states, mqtt_to_main_queue, camera_to_main_queue, stop_threads))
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