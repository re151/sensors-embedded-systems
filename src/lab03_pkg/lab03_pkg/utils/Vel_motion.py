# Velocity-based motion model - computes the belief 

import numpy as np
import math 

import sympy
sympy.init_printing(use_latex='mathjax')
from sympy import symbols, Matrix, latex


def motion_model(x,u,alpha,dt):
    
    # Current state and control input 
    x,y,theta = x
    v,w = u

    # Noise parameters
    sigma_v, sigma_w, sigma_gamma = alpha

    # Add noise to the control inputs
    v_hat = v #+ np.random.normal(0, sigma_v)
    w_hat = w #+ np.random.normal(0, sigma_w)
    gamma_hat = sigma_gamma * np.random.normal(0, 1)

    # Update the state based on the motion model
    if abs(w_hat) > 1e-6:  # Avoid division by zero
        x_new = x - (v_hat / w_hat) * np.sin(theta) + (v_hat / w_hat) * np.sin(theta + w_hat * dt)
        y_new = y + (v_hat / w_hat) * np.cos(theta) - (v_hat / w_hat) * np.cos(theta + w_hat * dt)
        theta_new = theta + w_hat * dt + gamma_hat
    else:  # Straight line motion
        x_new = x + v_hat * dt * np.cos(theta)
        y_new = y + v_hat * dt * np.sin(theta)
        theta_new = theta + gamma_hat

    return np.array([x_new, y_new, theta_new])

def compute_jacobian(x0, u, dt):

    # Current state and control input
    x, y, theta = x0[0], x0[1], x0[2]
    v, w = u[0], u[1]

    # Compute the Jacobian matrices Gt and Vt based on the motion model
    if abs(w) > 1e-6:  # Avoid division by zero
        R = v / w
        beta = theta + w*dt

        Gt = np.array([[1,0, -v*np.cos(theta)/w + v*np.cos(beta)/w],
                       [0,1, -v*np.sin(theta)/w + v*np.sin(beta)/w],
                       [0,0,1]])

        Vt = np.array([[-np.sin(theta)/w + np.sin(beta)/w, dt*v*np.cos(beta)/w + v*np.sin(theta)/w**2 - v*np.sin(beta)/w**2],
                       [np.cos(theta)/w - np.cos(beta)/w, dt*v*np.sin(beta)/w - v*np.cos(theta)/w**2 + v*np.cos(beta)/w**2],
                       [0, dt]])

    else:  # Straight line motion

        Gt = np.array([[1, 0, -dt*v*np.sin(theta)],
                       [0, 1, dt*v*np.cos(theta)],
                       [0, 0, 1]])

        Vt = np.array([[dt*np.cos(theta), 0],
                       [dt*np.sin(theta), 0],
                       [0, dt]])

    # Use to compute the symbolic Jacobians if needed:

    #x_sym, y_sym, theta_sym, v_sym, w_sym, dt_sym = symbols('x y theta v w dt')

    # gux = Matrix([[x_sym + v_sym*dt_sym*sympy.cos(theta_sym)],
    #                   [y_sym + v_sym*dt_sym*sympy.sin(theta_sym)],
    #                   [theta_sym]])

    # Gt = gux.jacobian(Matrix([x_sym, y_sym, theta_sym]))
    # Vt = gux.jacobian(Matrix([v_sym, w_sym]))

    return Gt, Vt

# -------------------------------------------------------------------------------------
# Functions for the extended KF
# -------------------------------------------------------------------------------------

def extended_motion_model(x,alpha,dt):

    # Current state and control input 
    x,y,theta,v,w = x

    # Noise parameters
    sigma_v, sigma_w, sigma_gamma = alpha

    # Add noise to the control inputs
    v_hat = v #+ np.random.normal(0, sigma_v)
    w_hat = w #+ np.random.normal(0, sigma_w)
    gamma_hat = sigma_gamma * np.random.normal(0, 1)

    # Update the state based on the motion model
    if abs(w_hat) > 1e-6:  # Avoid division by zero
        x_new = x - (v_hat / w_hat) * np.sin(theta) + (v_hat / w_hat) * np.sin(theta + w_hat * dt)
        y_new = y + (v_hat / w_hat) * np.cos(theta) - (v_hat / w_hat) * np.cos(theta + w_hat * dt)
        theta_new = theta + w_hat * dt + gamma_hat
    else:  # Straight line motion
        x_new = x + v_hat * dt * np.cos(theta)
        y_new = y + v_hat * dt * np.sin(theta)
        theta_new = theta + gamma_hat

    return np.array([x_new, y_new, theta_new, v_hat, w_hat])

def compute_ext_jacobian(x0, dt):

    # Current state and control input
    x, y, theta,v,w = x0

    # Compute the Jacobian matrices Gt and Vt based on the motion model
    if abs(w) > 1e-6:  # Avoid division by zero
        R = v / w
        beta = theta + w*dt

        Gt = np.array([[1,0, -v*np.cos(theta)/w + v*np.cos(beta)/w, -np.sin(theta)/w + np.sin(dt*w + theta)/w, dt*v*np.cos(dt*w + theta)/w + (v*np.sin(theta) - v*np.sin(dt*w + theta))/w**2],
                        [0,1, -v*np.sin(theta)/w + v*np.sin(beta)/w,  np.cos(theta)/w - np.cos(dt*w + theta)/w, dt*v*np.sin(dt*w+theta)/w + (-v*np.cos(theta)+v*np.cos(dt*w+theta))/w**2],
                        [0,0,                    1                 ,                 0                        ,                            dt                                           ],
                        [0,0,                    0                 ,                 1                        ,                            0                                            ],
                        [0,0,                    0                 ,                 0                        ,                            1                                            ]])

        Vt = np.array([[-np.sin(theta)/w + np.sin(beta)/w, dt*v*np.cos(beta)/w + v*np.sin(theta)/w**2 - v*np.sin(beta)/w**2],
                        [np.cos(theta)/w - np.cos(beta)/w, dt*v*np.sin(beta)/w - v*np.cos(theta)/w**2 + v*np.cos(beta)/w**2],
                        [0, dt],
                        [1, 0],
                        [0, 1]])

    else:  # Straight line motion

        Gt = np.array([[1, 0, -dt*v*np.sin(theta), dt*np.cos(theta), -0.5*v*dt**2*np.sin(theta)],
                        [0, 1, dt*v*np.cos(theta) , dt*np.sin(theta), 0.5*v*dt**2*np.cos(theta)],
                        [0, 0, 1, 0, 0],
                        [0,0,0,1,0],
                        [0,0,0,0,1]])

        Vt = np.array([[dt*np.cos(theta), -0.5*v*dt**2*np.sin(theta)],
                        [dt*np.sin(theta), 0.5*v*dt**2*np.cos(theta)],
                        [0, 0],
                        [1, 0],
                        [0, 1]])
    return Gt, Vt
    # Use to compute the symbolic Jacobians if needed:

    #x_sym, y_sym, theta_sym, v_sym, w_sym, dt_sym = symbols('x y theta v w dt')

    # gux = Matrix([[x_sym + v_sym*dt_sym*sympy.cos(theta_sym)],
    #                   [y_sym + v_sym*dt_sym*sympy.sin(theta_sym)],
    #                   [theta_sym]])

    # Gt = gux.jacobian(Matrix([x_sym, y_sym, theta_sym]))
    # Vt = gux.jacobian(Matrix([v_sym, w_sym]))

  


