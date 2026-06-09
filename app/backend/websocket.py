import json
import logging
import time


logger = logging.getLogger(__name__)

class WebsocketHandler:
    def __init__(self, socketio, robot_states, command_queue, shutdown_event):
        self._emitter_task = None
        self._socketio = socketio
        self._stop_event = shutdown_event
        self.robot_states = robot_states
        self.command_queue = command_queue

        self.register_handlers()
        self.start_emit_loop()

    def register_handlers(self):
        @self._socketio.on("connect")
        def handle_connect():
            logger.info("Web client connected")

        @self._socketio.on("disconnect")
        def handle_disconnect():
            logger.info("Web client disconnected")
            
        @self._socketio.on("command")
        def handle_command(data: dict):
            logger.info(f"Received command via websocket: {data}")
            self.command_queue.put(data)
    
    def start_emit_loop(self):
        if not self._emitter_task:
            logger.info("Starting background emitter task")
            self._emitter_task = self._socketio.start_background_task(self.emit_loop)
            
    def emit_loop(self):
        logger.info("Background emitter loop started")
        last_print_time = 0
        # previous_data_json = None
        while not self._stop_event.is_set():
            data = self.robot_states.get_all_robots()
            current_time = time.time()
            if current_time - last_print_time > 5.0:
                #print(data)                                     # {0: {'position':, 'angle':, 'PWM':}}
                last_print_time = current_time
                
            # data_json = json.dumps(data, sort_keys=True, separators=(',', ':'))
            # if previous_data_json != data_json:
            self._socketio.emit("robot_update", data)
            # previous_data_json = data_json
            self._socketio.sleep(0.1)
        logger.info("Background emitter loop stopped")
