
import numpy as np


class KalmanFilter:

    def __init__(self, bbox, dt=0.1):

        # State:
        # [center_x, center_y, width, height,
        #  velocity_x, velocity_y, velocity_w, velocity_h]

        x1, y1, x2, y2 = bbox

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        width = x2 - x1
        height = y2 - y1

        self.state = np.array([
            center_x,
            center_y,
            width,
            height,
            0,
            0,
            0,
            0
        ], dtype=float)

        self.dt = dt

        # State transition matrix
        self.F = np.eye(8)

        for i in range(4):
            self.F[i, i + 4] = dt

        # Measurement matrix
        # We measure position and box dimensions,
        # but not velocity directly.

        self.H = np.zeros((4, 8))

        self.H[0, 0] = 1
        self.H[1, 1] = 1
        self.H[2, 2] = 1
        self.H[3, 3] = 1

        # Initial uncertainty
        self.P = np.diag([
            10, 10, 10, 10,
            100, 100, 25, 25
        ]).astype(float)

        # Measurement noise
        self.R = np.diag([
            10, 10, 25, 25
        ]).astype(float)

        # Process noise
        self.Q = np.diag([
            1, 1, 1, 1,
            25, 25, 4, 4
        ]).astype(float) * dt

    def predict(self, dt=None):

        if dt is not None:
            self.dt = dt

        # Update transition matrix for elapsed time
        self.F = np.eye(8)

        for i in range(4):
            self.F[i, i + 4] = self.dt

        # Predict state
        self.state = self.F @ self.state

        # Predict uncertainty
        self.P = (
            self.F @ self.P @ self.F.T + self.Q
        )

        # Prevent invalid box dimensions
        self.state[2] = max(1, self.state[2])
        self.state[3] = max(1, self.state[3])

        return self.get_bbox()

    def update(self, bbox):

        x1, y1, x2, y2 = bbox

        measurement = np.array([
            (x1 + x2) / 2,
            (y1 + y2) / 2,
            x2 - x1,
            y2 - y1
        ], dtype=float)

        # Measurement residual
        innovation = (
            measurement - self.H @ self.state
        )

        # Innovation covariance
        S = (
            self.H @ self.P @ self.H.T + self.R
        )

        # Kalman gain
        K = np.linalg.solve(
            S.T,
            (self.P @ self.H.T).T
        ).T

        # Correct state
        self.state = (
            self.state + K @ innovation
        )

        # Update covariance using Joseph form
        I = np.eye(8)

        A = I - K @ self.H

        self.P = (
            A @ self.P @ A.T
            + K @ self.R @ K.T
        )

        self.state[2] = max(1, self.state[2])
        self.state[3] = max(1, self.state[3])

        return self.get_bbox()

    def get_bbox(self):

        cx, cy, w, h = self.state[:4]

        x1 = cx - w / 2
        y1 = cy - h / 2

        x2 = cx + w / 2
        y2 = cy + h / 2

        return np.array([
            x1, y1, x2, y2
        ])
