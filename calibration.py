"""
Calibration & Coordinate Mapping Module.
Handles static gyroscope bias calibration and IMU-to-world coordinate system alignment.
"""

import numpy as np
import logging
from typing import Optional
from data_parser import IMUFrame

logger = logging.getLogger(__name__)

# Number of frames for static calibration
CALIBRATION_FRAME_COUNT = 200


class GyroCalibrator:
    """
    Static zero-bias calibration for gyroscope.
    Collects the first N frames and computes arithmetic mean as bias offset.
    """

    def __init__(self, num_frames: int = CALIBRATION_FRAME_COUNT):
        self._num_frames = num_frames
        self._samples: list[tuple[float, float, float]] = []
        self._bias = np.zeros(3, dtype=np.float64)  # [bx, by, bz] in dps
        self._calibrated = False

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated

    @property
    def bias_dps(self) -> np.ndarray:
        """Gyro bias in degrees per second."""
        return self._bias.copy()

    @property
    def progress(self) -> float:
        """Calibration progress 0.0 ~ 1.0."""
        if self._calibrated:
            return 1.0
        return len(self._samples) / self._num_frames

    def feed(self, frame: IMUFrame) -> bool:
        """
        Feed a frame for calibration.
        Returns True when calibration is complete.
        """
        if self._calibrated:
            return True

        self._samples.append((frame.gyro_x_dps, frame.gyro_y_dps, frame.gyro_z_dps))

        if len(self._samples) >= self._num_frames:
            arr = np.array(self._samples, dtype=np.float64)
            self._bias = np.mean(arr, axis=0)
            self._calibrated = True
            logger.info(
                f"Gyro calibration complete. Bias: "
                f"X={self._bias[0]:.4f}, Y={self._bias[1]:.4f}, Z={self._bias[2]:.4f} dps"
            )
            return True

        return False

    def compensate(self, gyro_dps: np.ndarray) -> np.ndarray:
        """
        Apply zero-bias compensation.
        Input and output are in dps.
        """
        if not self._calibrated:
            return gyro_dps
        return gyro_dps - self._bias

    def reset(self):
        """Reset calibration state."""
        self._samples.clear()
        self._bias = np.zeros(3, dtype=np.float64)
        self._calibrated = False


class CoordinateMapper:
    """
    Maps IMU sensor coordinates to the world/rendering coordinate system.

    Hardware assumption:
        - IMU Z-axis is perpendicular to the racket face.
        - Default mapping (configurable):
            IMU X -> World X (racket width direction)
            IMU Y -> World Y (racket handle direction / up along shaft)
            IMU Z -> World Z (perpendicular to racket face)

    The rotation matrix can be configured to match actual IMU mounting orientation.
    """

    def __init__(self, rotation_matrix: Optional[np.ndarray] = None):
        """
        Args:
            rotation_matrix: 3x3 rotation matrix from IMU frame to world frame.
                            If None, identity mapping is used.
        """
        if rotation_matrix is not None:
            self._rotation = np.array(rotation_matrix, dtype=np.float64).reshape(3, 3)
        else:
            # Default: identity mapping (IMU axes = World axes)
            self._rotation = np.eye(3, dtype=np.float64)

    def set_rotation(self, rotation_matrix: np.ndarray):
        """Update the coordinate mapping rotation matrix."""
        self._rotation = np.array(rotation_matrix, dtype=np.float64).reshape(3, 3)

    def map_gyro(self, gyro: np.ndarray) -> np.ndarray:
        """Map gyro vector from IMU frame to world frame."""
        return self._rotation @ gyro

    def map_accel(self, accel: np.ndarray) -> np.ndarray:
        """Map accelerometer vector from IMU frame to world frame."""
        return self._rotation @ accel

    def map_frame(self, frame: IMUFrame, bias_dps: np.ndarray = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Full pipeline: extract, compensate bias, map coordinates.

        Args:
            frame: Parsed IMU frame.
            bias_dps: Gyro bias in dps to subtract (from calibrator).

        Returns:
            (gyro_rads, accel_g) both in world coordinates.
            gyro is in rad/s, accel is in g.
        """
        import math

        # Extract gyro in dps
        gyro_dps = np.array([frame.gyro_x_dps, frame.gyro_y_dps, frame.gyro_z_dps], dtype=np.float64)

        # Apply bias compensation
        if bias_dps is not None:
            gyro_dps = gyro_dps - bias_dps

        # Convert to rad/s
        gyro_rads = gyro_dps * (math.pi / 180.0)

        # Extract accel in g
        accel_g = np.array([frame.accel_x_g, frame.accel_y_g, frame.accel_z_g], dtype=np.float64)

        # Apply coordinate rotation
        gyro_rads = self.map_gyro(gyro_rads)
        accel_g = self.map_accel(accel_g)

        return gyro_rads, accel_g
