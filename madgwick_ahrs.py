"""
6-DOF Madgwick AHRS Algorithm implementation.
Fuses gyroscope and accelerometer data to estimate orientation as a quaternion.
No magnetometer input (yaw has no absolute reference).
"""

import math
import numpy as np


class MadgwickAHRS:
    """
    Madgwick's gradient descent based AHRS algorithm (6-DOF, no magnetometer).

    Reference:
        S. Madgwick, "An efficient orientation filter for inertial and
        inertial/magnetic sensor arrays", 2010.

    Quaternion convention: [w, x, y, z] (scalar-first)
    """

    def __init__(self, sample_period: float = 0.01, beta: float = 0.1):
        """
        Args:
            sample_period: Expected time between measurements in seconds (1/Hz).
            beta: Algorithm gain. Higher = more accelerometer trust, faster convergence
                  but more noise. Lower = smoother but slower to correct drift.
                  Typical range: 0.01 ~ 0.5
        """
        self.sample_period = sample_period
        self.beta = beta
        # Initial quaternion: identity (no rotation)
        self.quaternion = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def update(self, gyro: np.ndarray, accel: np.ndarray):
        """
        Update the orientation estimate with new sensor readings.

        Args:
            gyro: Gyroscope readings [gx, gy, gz] in rad/s
                  (must already be bias-compensated).
            accel: Accelerometer readings [ax, ay, az] in g
                   (does not need to be normalized, will be normalized internally).
        """
        q = self.quaternion.copy()
        gx, gy, gz = gyro[0], gyro[1], gyro[2]
        ax, ay, az = accel[0], accel[1], accel[2]

        q0, q1, q2, q3 = q[0], q[1], q[2], q[3]

        # Rate of change of quaternion from gyroscope
        q_dot = 0.5 * np.array([
            -q1 * gx - q2 * gy - q3 * gz,
             q0 * gx + q2 * gz - q3 * gy,
             q0 * gy - q1 * gz + q3 * gx,
             q0 * gz + q1 * gy - q2 * gx
        ], dtype=np.float64)

        # Compute feedback only if accelerometer measurement valid
        # (avoids NaN in normalization)
        accel_norm = math.sqrt(ax * ax + ay * ay + az * az)
        if accel_norm > 0.0:
            # Normalize accelerometer
            ax /= accel_norm
            ay /= accel_norm
            az /= accel_norm

            # Auxiliary variables to avoid repeated arithmetic
            _2q0 = 2.0 * q0
            _2q1 = 2.0 * q1
            _2q2 = 2.0 * q2
            _2q3 = 2.0 * q3
            _4q0 = 4.0 * q0
            _4q1 = 4.0 * q1
            _4q2 = 4.0 * q2
            _8q1 = 8.0 * q1
            _8q2 = 8.0 * q2
            q0q0 = q0 * q0
            q1q1 = q1 * q1
            q2q2 = q2 * q2
            q3q3 = q3 * q3

            # Gradient decent algorithm corrective step
            s0 = _4q0 * q2q2 + _2q2 * ax + _4q0 * q1q1 - _2q1 * ay
            s1 = _4q1 * q3q3 - _2q3 * ax + 4.0 * q0q0 * q1 - _2q0 * ay - _4q1 + _8q1 * q1q1 + _8q1 * q2q2 + _4q1 * az
            s2 = 4.0 * q0q0 * q2 + _2q0 * ax + _4q2 * q3q3 - _2q3 * ay - _4q2 + _8q2 * q1q1 + _8q2 * q2q2 + _4q2 * az
            s3 = 4.0 * q1q1 * q3 - _2q1 * ax + 4.0 * q2q2 * q3 - _2q2 * ay

            # Normalize step magnitude
            s_norm = math.sqrt(s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3)
            if s_norm > 0.0:
                s0 /= s_norm
                s1 /= s_norm
                s2 /= s_norm
                s3 /= s_norm

            # Apply feedback step
            q_dot[0] -= self.beta * s0
            q_dot[1] -= self.beta * s1
            q_dot[2] -= self.beta * s2
            q_dot[3] -= self.beta * s3

        # Integrate rate of change to yield quaternion
        q += q_dot * self.sample_period

        # Normalize quaternion
        q_norm = math.sqrt(q[0]**2 + q[1]**2 + q[2]**2 + q[3]**2)
        if q_norm > 0.0:
            q /= q_norm

        self.quaternion = q

    def get_quaternion(self) -> np.ndarray:
        """Return current orientation as quaternion [w, x, y, z]."""
        return self.quaternion.copy()

    def get_euler_degrees(self) -> tuple:
        """
        Convert current quaternion to Euler angles (roll, pitch, yaw) in degrees.
        Uses aerospace convention (ZYX rotation order).

        Returns:
            (roll, pitch, yaw) in degrees
        """
        w, x, y, z = self.quaternion

        # Roll (rotation around X axis)
        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        # Pitch (rotation around Y axis)
        sinp = 2.0 * (w * y - z * x)
        sinp = max(-1.0, min(1.0, sinp))  # Clamp for asin safety
        pitch = math.asin(sinp)

        # Yaw (rotation around Z axis)
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        return (
            math.degrees(roll),
            math.degrees(pitch),
            math.degrees(yaw)
        )

    def reset(self):
        """Reset orientation to identity quaternion."""
        self.quaternion = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    @staticmethod
    def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
        """
        Convert quaternion [w, x, y, z] to a 4x4 rotation matrix
        suitable for OpenGL transforms.
        """
        w, x, y, z = q

        # 3x3 rotation matrix
        r00 = 1 - 2 * (y * y + z * z)
        r01 = 2 * (x * y - w * z)
        r02 = 2 * (x * z + w * y)
        r10 = 2 * (x * y + w * z)
        r11 = 1 - 2 * (x * x + z * z)
        r12 = 2 * (y * z - w * x)
        r20 = 2 * (x * z - w * y)
        r21 = 2 * (y * z + w * x)
        r22 = 1 - 2 * (x * x + y * y)

        # 4x4 homogeneous transform matrix (column-major for OpenGL)
        mat = np.array([
            [r00, r01, r02, 0],
            [r10, r11, r12, 0],
            [r20, r21, r22, 0],
            [0,   0,   0,   1]
        ], dtype=np.float32)

        return mat
