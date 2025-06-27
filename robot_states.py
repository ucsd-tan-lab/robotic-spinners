"""
robot_states.py

Contains all the known robot states:
{robot_id: {position: (x, y), angular_velocity: float, status: bool}}
"""

import threading

class RobotStates:
    def __init__(self):
        self._lock = threading.Lock()
        self._states = {}
        self._global_states = {}
    
    def update_global(self, key, value):
        with self._lock:
            self._global_states[key] = value
            
    def get_global(self):
        with self._lock:
            return self._global_states.copy()
        
    def update_state(self, robot_id, key, value):
        with self._lock:
            if robot_id not in self._states:
                self._states[robot_id] = {}
            self._states[robot_id][key] = value
        
    def get_all_robots(self):
        with self._lock:
            return self._states.copy()
    
    def get_robot(self, robot_id):
        with self._lock:
            return self._states[robot_id].copy()
    
    def get_state(self, robot_id):
        with self._lock:
            return self._states.get(robot_id, {}).copy()