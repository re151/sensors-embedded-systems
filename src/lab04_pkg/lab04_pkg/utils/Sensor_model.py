# Sensor model 

import numpy as np

def landmark_measurement_model(xt, landmark):

    #input
    # xt: robot state [x, y, theta]
    # zt: sensor measurement [r, phi]
    # std_dev: noise parameters

    #output
    # r: range measurement
    # phi: bearing measurement

    x,y,theta = xt
    m_x, m_y = landmark
    # sigma_r, sigma_phi = std_dev


    r_hat = np.sqrt((m_x -x)**2 + (m_y - y)**2)# + np.random.normal(0, sigma_r)
    phi_hat = np.arctan2((m_y - y), (m_x - x)) - theta #+  np.random.normal(0, sigma_phi) 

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
    H = np.array([[-dx / np.sqrt(q), -dy / np.sqrt(q),  0],
                  [dy / q,           -dx / q,          -1]])

    return H