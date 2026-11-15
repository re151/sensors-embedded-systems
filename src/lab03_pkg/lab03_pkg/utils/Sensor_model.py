# Sensor model 

import numpy as np

def landmark_measurement_model(xt, landmark):

    #input
    # xt: robot state [x, y, theta]
    # landmark: landmark real position [m_x, m_y]

    #output
    # r: range measurement
    # phi: bearing measurement

    x,y,theta = xt
    m_x, m_y = landmark


    r_hat = np.sqrt((m_x -x)**2 + (m_y - y)**2)
    phi_hat = np.arctan2((m_y - y), (m_x - x)) - theta 

    return np.array([r_hat, phi_hat])

def compute_jacobian_H(xt, landmark):

    # h(xt,m) = [r,phi] = [sqrt((mx-x)^2 + (my-y)^2), 
    #                      atan2(my-y, mx-x) - theta]

    # Robot pose
    x, y, theta = xt

    # Landmark position
    mx, my = landmark

    # Differences
    dx = mx - x
    dy = my - y

    q = dx**2 + dy**2

    # Jacobian H
    H = np.array([[-dx / np.sqrt(q), -dy / np.sqrt(q),  0,],
                  [dy / q,           -dx / q,          -1,]])

    return H


#------------------------------------------------------------------------------
# Extended Space Functions
# -----------------------------------------------------------------------------

def landmark_measurement_model_ext(xt, landmark):

    #input
    # xt: robot state [x, y, theta]
    # landmark: landmark real position [m_x, m_y]

    #output
    # r: range measurement
    # phi: bearing measurement

    x,y,theta,v,w = xt
    m_x, m_y = landmark


    r_hat = np.sqrt((m_x -x)**2 + (m_y - y)**2)
    phi_hat = np.arctan2((m_y - y), (m_x - x)) - theta 

    return np.array([r_hat, phi_hat])


def compute_jacobian_H_ext(xt, landmark):

    # h(xt,m) = [r,phi] = [sqrt((mx-x)^2 + (my-y)^2), 
    #                      atan2(my-y, mx-x) - theta]

    # Robot pose
    x, y, theta,v,w = xt

    # Landmark position
    mx, my = landmark

    # Differences
    dx = mx - x
    dy = my - y

    q = dx**2 + dy**2

    # Jacobian H
    H = np.array([[-dx / np.sqrt(q), -dy / np.sqrt(q),  0, 0, 0],
                  [dy / q,           -dx / q,          -1, 0, 0]])

    return H


# ---------------------------------------------------------------------------
# Functions for the extended state EKF 
# --------------------------------------------------------------------------

def h_odom(mu_):
    v_ = mu_[3]
    w_ = mu_[4]
    return np.array([v_,w_])

def compute_H_odom():

    H = np.array([[0, 0, 0, 1, 0],
                  [0, 0, 0, 0, 1]])

    return H

# ==========================================
# IMU measurement model
# ==========================================

def h_imu(mu):
    w = mu[4]
    return np.array([w])


def compute_H_imu():

    H = np.array([[0, 0, 0, 0, 1]])

    return H