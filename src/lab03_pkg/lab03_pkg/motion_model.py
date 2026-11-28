import math
import numpy as np
import matplotlib.pyplot as plt

def sample_velocity_motion_model(x, u, a, dt):
    # x = [x, y, theta] u = [v, w] a = [alpha1, alpha2, alpha3, alpha4, alpha5, alpha6]  dt = time step
    v = u[0]
    w = u[1]
    # 1) aggiungo il rumore alle velocita'
    v_hat = v + np.random.normal(0, math.sqrt(a[0] * v**2 + a[1] * w**2))
    w_hat = w + np.random.normal(0, math.sqrt(a[2] * v**2 + a[3] * w**2))
    gamma_hat = np.random.normal(0, math.sqrt(a[4] * v**2 + a[5] * w**2))

    # 2) muovo il robot lungo l'arco di cerchio
    if abs(w_hat) < 1e-5:
        # robot quasi dritto: moto rettilineo
        x_new = x[0] + v_hat * dt * math.cos(x[2])
        y_new = x[1] + v_hat * dt * math.sin(x[2])
    else:
        r = v_hat / w_hat
        x_new = x[0] - r * math.sin(x[2]) + r * math.sin(x[2] + w_hat * dt)
        y_new = x[1] + r * math.cos(x[2]) - r * math.cos(x[2] + w_hat * dt)
    theta_new = x[2] + w_hat * dt + gamma_hat * dt
    return np.array([x_new, y_new, theta_new])

#PROVA
x0 = [0.0, 0.0, 0.0]  # stato iniziale
u = [1.0, 0.5]  # comandi di controllo (velocità lineare e angolare)    
dt = 1.0  # time step
a_angolare = [0.001, 0.001, 0.1, 0.1, 0.01, 0.01]
a_lineare = [0.1, 0.1, 0.001, 0.001, 0.001, 0.001]
campioni_ang = []
campioni_lin = []
np.random.seed(0)   # stessi campioni a ogni esecuzione

for i in range(500):
    campioni_ang.append(sample_velocity_motion_model(x0, u, a_angolare, dt))
    campioni_lin.append(sample_velocity_motion_model(x0, u, a_lineare, dt))

campioni_ang = np.array(campioni_ang)
campioni_lin = np.array(campioni_lin)

print('Angular mean:', campioni_ang.mean(axis=0))
print('Angular std: ', campioni_ang.std(axis=0))
print('Linear mean: ', campioni_lin.mean(axis=0))
print('Linear std:  ', campioni_lin.std(axis=0))

plt.subplot(1, 2, 1)
plt.scatter(campioni_ang[:, 0], campioni_ang[:, 1], s=3)
plt.plot(x0[0], x0[1], 'ro')
plt.title('Angular noise')
plt.xlabel('x [m]')
plt.ylabel('y [m]')
plt.axis('equal')
plt.grid()
plt.subplot(1, 2, 2)
plt.scatter(campioni_lin[:, 0], campioni_lin[:, 1], s=3)
plt.plot(x0[0], x0[1], 'ro')
plt.title('Linear noise')
plt.xlabel('x [m]')
plt.ylabel('y [m]')
plt.axis('equal')
plt.grid()
plt.tight_layout()
plt.savefig('motion_model.png')
plt.show()
