import numpy as np
from numpy.linalg import inv, solve

from .Vel_motion import motion_model, compute_jacobian, extended_motion_model, compute_ext_jacobian
from .Sensor_model import (landmark_measurement_model, compute_jacobian_H, 
                        h_odom, compute_H_odom, h_imu, compute_H_imu,landmark_measurement_model_ext, compute_jacobian_H_ext)

class EKF:
    def __init__(self, dim_x = 1, dim_u = 1):

    # ---------------------------------------
    # EKF variables 
    # ---------------------------------------
        self.I = np.eye(dim_x)  # Identity matrix of size dim_x

        self.mu = np.zeros((dim_x))  # Current state
        self.sigma = np.eye(dim_x)  # Current covariance

        self.Mt = [[0.1, 0.0], [0.0, 0.1]]  # Motion noise 

    def prediction(self, u, sigma_u):

        """
        Update the state prediction using the control input u and compute the relative uncertainty ellipse
        Parameters
        ----------

        u : np.array
            command for this step.

        sigma_u : np.array
            std dev for each component of the command signal


        Modified variables:
            self.mu: the state prediction
            self.Sigma: the covariance matrix of the state prediction
        """

        # Save previous state
        mu_prev = self.mu.copy()

        # Predict the state using the motion model
        self.mu = motion_model(mu_prev,u, sigma_u, dt = 0.05)  # Update the state prediction using the motion model

        # Compute the Jacobian matrices Gt and Vt based on the motion model
        Gt, Vt = compute_jacobian(mu_prev,u, dt = 0.05)

        # Update the covariance matrix of the state prediction
        self.sigma = Gt @ self.sigma @ Gt.T + Vt @ self.Mt @ Vt.T

        # Normalize theta
        self.mu[2] = np.arctan2(np.sin(self.mu[2]),np.cos(self.mu[2]))

    
    def correction(self, z, Qt, landmarks):
        
        """
        Update the state prediction using the measurement z and compute the relative uncertainty ellipse
        Parameters

        Works for multiple landmarks detection
        ----------

        z : np.array
            measurement for this step.

        Qt : np.array
            std dev for each component of the measurement signal

        landmark : np.array
            position of the landmark in the world frame

        Modified variables:
            self.mu: the state prediction
            self.Sigma: the covariance matrix of the state prediction
        """

        N = len(landmarks)

        if N == 0:
            return 

        z_hat = []
        H_list = []

        for landmark in landmarks:

            # Compute the predicted measurement using the landmark measurement model
            z_i_hat = landmark_measurement_model(self.mu, landmark)

            # Compute the Jacobian of the measurement model with respect to the state
            H_i = compute_jacobian_H(self.mu, landmark)

            z_hat.append(z_i_hat)
            H_list.append(H_i)

        # Stack  measurements and Jacobians 
        z_hat = np.concatenate(z_hat)
        H = np.vstack(H_list)

        # Measurement noise covariance
        R = np.kron(np.eye(N), Qt)

        # Innovation
        innovation = np.array(z).flatten() - z_hat

        # Normalize bearing innovations (they are angles, so must be normalized to the interval [-pi,pi])
        # This implemnetation selects all the odd indexes of the vector (1,3,5,...)
        innovation[1::2] = np.arctan2(np.sin(innovation[1::2]),np.cos(innovation[1::2]))

        # Innovation covariance
        S = H @ self.sigma @ H.T + R

        # Kalman gain
        K = np.linalg.solve(S,H @ self.sigma).T

        # Update state
        self.mu = self.mu + K @ innovation

        # Normalize robot orientation
        self.mu[2] = np.arctan2(np.sin(self.mu[2]), np.cos(self.mu[2]))

        # Update covariance 
        A = self.I - K @ H # Suggested in the repository 

        self.sigma = (A @ self.sigma @ A.T + K @ R @ K.T)

# --------------------------------------------------------------------------------
# Extended Space implementation
# --------------------------------------------------------------------------------

class Extend_EKF:
    def __init__(self, dim_x = 1, dim_u = 1):

    # ---------------------------------------
    # EKF variables 
    # ---------------------------------------
        self.I = np.eye(dim_x)  # Identity matrix of size dim_x

        self.mu = np.zeros((dim_x))  # Current state
        self.sigma = np.eye(dim_x)  # Current covariance

        self.Mt = [[0.1, 0.0], [0.0, 0.1]]  # Motion noise 

    def prediction(self, sigma_u):

        """
        Update the state prediction using the control input u and compute the relative uncertainty ellipse
        Parameters
        ----------

        u : np.array
            command for this step.

        sigma_u : np.array
            std dev for each component of the command signal


        Modified variables:
            self.mu: the state prediction
            self.Sigma: the covariance matrix of the state prediction
        """
        # Save previous state
        mu_prev = self.mu.copy()

        # Predict the state using the motion model
        self.mu = extended_motion_model(mu_prev, sigma_u, dt = 0.05)  # Update the state prediction using the motion model

        # Compute the Jacobian matrices Gt and Vt based on the motion model
        Gt, Vt = compute_ext_jacobian(mu_prev, dt = 0.05)

        # Update the covariance matrix of the state prediction
        self.sigma = Gt @ self.sigma @ Gt.T + Vt @ self.Mt @ Vt.T


    # ==========================================
    # Generic correction
    # ==========================================

    def update(self, z, z_hat, H, Q, angle_indices=None):

        if len(z) == 0:
            return

        z = np.asarray(z).flatten()
        z_hat = np.asarray(z_hat).flatten()

        innovation = z - z_hat

        # Normalize angular innovations
        if angle_indices is not None:

            for i in angle_indices:

                innovation[i] = np.arctan2(np.sin(innovation[i]),np.cos(innovation[i]))

        # Innovation covariance
        S = H @ self.sigma @ H.T + Q

        # Kalman gain
        K = np.linalg.solve(S,H @ self.sigma).T

        # State update
        self.mu = self.mu + K @ innovation

        # Normalize robot orientation
        self.mu[2] = np.arctan2(np.sin(self.mu[2]),np.cos(self.mu[2]))

        # Joseph covariance update
        A = self.I - K @ H

        self.sigma = (A @ self.sigma @ A.T+ K @ Q @ K.T)

    # ========================================================================
    # Landmark Correction
    # ========================================================================
    def correction(self, z, Qt, landmarks):
        
        """
        Update the state prediction using the measurement z and compute the relative uncertainty ellipse
        Parameters

        Works for multiple landmarks detection
        ----------

        z : np.array
            measurement for this step.

        Qt : np.array
            std dev for each component of the measurement signal

        landmark : np.array
            position of the landmark in the world frame

        Modified variables:
            self.mu: the state prediction
            self.Sigma: the covariance matrix of the state prediction
        """

        N = len(landmarks)

        if N == 0:
            return 

        z_hat = []
        H_list = []

        for landmark in landmarks:

            # Compute the predicted measurement using the landmark measurement model
            z_i_hat = landmark_measurement_model_ext(self.mu, landmark)

            # Compute the Jacobian of the measurement model with respect to the state
            H_i = compute_jacobian_H_ext(self.mu, landmark)

            z_hat.append(z_i_hat)
            H_list.append(H_i)

        # Stack  measurements and Jacobians 
        z_hat = np.concatenate(z_hat)
        H = np.vstack(H_list)

        # Measurement noise covariance
        R = np.kron(np.eye(N), Qt)

        # Bearing indices: 1, 3, 5, ...
        angle_indices = list(range(1, 2*N, 2))

        self.update(z, z_hat, H, R, angle_indices)
    
    # ==========================================
    # Wheel odometry correction
    # ==========================================

    def correction_odom(self, z, Q_odom):

        z_hat = h_odom(self.mu)

        H = compute_H_odom()

        self.update(z,z_hat,H,Q_odom)
    
    # ==========================================
    # IMU correction
    # ==========================================

    def correction_imu(self, z, Q_imu):

        z_hat = h_imu(self.mu)

        H = compute_H_imu()

        self.update(z, z_hat, H, Q_imu)
