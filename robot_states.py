import threading
import time
from collections import deque
import numpy as np


class RobotStates:
    """
    Stores the latest state of every robot and estimates position, velocity,
    angle, and angular velocity using sliding-window linear regression.
    """

    HISTORY_LENGTH = 30     #Camera is roughly 30 fps, so 10 frames gives us a third of a second.
    MAX_PREDICTION_AGE = 1.0

    def __init__(self):
        self._lock = threading.Lock()
        self._states = {}

        # robot_id -> deque of (timestamp, (x, y))
        self._position_history = {}

        # robot_id -> deque of (timestamp, theta)
        self._angle_history = {}

        # Last calculated motion estimates.
        self._last_velocity = {}
        self._last_omega = {}


    def update_state(self, robot_id, key, value):
        with self._lock:
            if robot_id not in self._states:
                self._states[robot_id] = {}

            self._states[robot_id][key] = value

            timestamp = time.monotonic()

            if key == "position":
                if robot_id not in self._position_history:
                    self._position_history[robot_id] = deque(
                        maxlen=self.HISTORY_LENGTH
                    )

                self._position_history[robot_id].append(
                    (timestamp, tuple(value))
                )

            elif key == "angle":
                if robot_id not in self._angle_history:
                    self._angle_history[robot_id] = deque(
                        maxlen=self.HISTORY_LENGTH
                    )

                self._angle_history[robot_id].append(
                    (timestamp, float(value))
                )

    @staticmethod
    def _normalize_angle(angle):
        """
        Normalize an angle to the interval [-pi, pi).
        """
        return (angle + np.pi) % (2 * np.pi) - np.pi

    def _fit_linear(self, timestamps, values, now):
        """
        Fit:

            value = intercept + slope * time

        and return:

            predicted_value, slope
        """
        t0 = timestamps[0]

        times = np.array(
            [timestamp - t0 for timestamp in timestamps],
            dtype=float
        )

        values = np.asarray(values, dtype=float)

        A = np.column_stack((
            np.ones(len(times)),
            times
        ))

        coefficients, _, _, _ = np.linalg.lstsq(
            A,
            values,
            rcond=None
        )

        target_time = now - t0
        target = np.array([1.0, target_time])

        predicted_value = target @ coefficients
        slope = coefficients[1]

        return predicted_value, slope

    def _estimate_position_and_velocity(self, robot_id, now):
        history = self._position_history.get(robot_id)

        if not history:
            return None, self._last_velocity.get(robot_id, (0.0, 0.0))

        latest_timestamp, latest_position = history[-1]
        latest_age = now - latest_timestamp

        # Freeze position, but retain the last calculated velocity.
        if latest_age > self.MAX_PREDICTION_AGE:
            return (
                latest_position,
                self._last_velocity.get(robot_id, (0.0, 0.0))
            )

        recent = [
            (timestamp, position)
            for timestamp, position in history
            if now - timestamp <= self.MAX_PREDICTION_AGE
        ]

        if len(recent) < 2:
            return (
                recent[-1][1],
                self._last_velocity.get(robot_id, (0.0, 0.0))
            )

        timestamps = [timestamp for timestamp, _ in recent]
        positions = [position for _, position in recent]

        x_values = [position[0] for position in positions]
        y_values = [position[1] for position in positions]

        predicted_x, velocity_x = self._fit_linear(
            timestamps,
            x_values,
            now
        )

        predicted_y, velocity_y = self._fit_linear(
            timestamps,
            y_values,
            now
        )

        velocity = (
            float(velocity_x),
            float(velocity_y)
        )

        # Cache the latest calculated velocity.
        self._last_velocity[robot_id] = velocity

        return (
            (float(predicted_x), float(predicted_y)),
            velocity
        )


    def _estimate_angle_and_omega(self, robot_id, now):
        history = self._angle_history.get(robot_id)

        if not history:
            return None, self._last_omega.get(robot_id, 0.0)

        latest_timestamp, latest_angle = history[-1]
        latest_age = now - latest_timestamp

        # Freeze theta, but retain the last calculated omega.
        if latest_age > self.MAX_PREDICTION_AGE:
            return (
                self._normalize_angle(latest_angle),
                self._last_omega.get(robot_id, 0.0)
            )

        recent = [
            (timestamp, angle)
            for timestamp, angle in history
            if now - timestamp <= self.MAX_PREDICTION_AGE
        ]

        if len(recent) < 2:
            return (
                self._normalize_angle(recent[-1][1]),
                self._last_omega.get(robot_id, 0.0)
            )

        timestamps = [timestamp for timestamp, _ in recent]
        raw_angles = [angle for _, angle in recent]

        # Unwrap before fitting.
        unwrapped_angles = np.unwrap(raw_angles)

        predicted_angle, omega = self._fit_linear(
            timestamps,
            unwrapped_angles,
            now
        )

        omega = float(omega)

        # Cache the latest calculated angular velocity.
        self._last_omega[robot_id] = omega

        return (
            float(self._normalize_angle(predicted_angle)),
            omega
        )



    def get_all_robots(self):
        with self._lock:
            now = time.monotonic()
            result = {}

            for robot_id, state in self._states.items():
                robot_state = state.copy()

                position, velocity = (
                    self._estimate_position_and_velocity(
                        robot_id,
                        now
                    )
                )

                theta, omega = self._estimate_angle_and_omega(
                    robot_id,
                    now
                )

                if position is not None:
                    robot_state["position"] = position

                robot_state["velocity"] = velocity

                if theta is not None:
                    robot_state["angle"] = theta

                robot_state["omega"] = omega

                result[robot_id] = robot_state

            return result

