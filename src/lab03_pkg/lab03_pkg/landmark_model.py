import math
import numpy as np
import matplotlib.pyplot as plt
def landmark_range_bearing_model(x, m, std):
    # x = [x, y, theta] m = [m_x, m_y] std = [std_r, std_phi]

    # 1) calcolo la distanza e l'angolo tra il robot e il landmark
    dx = m[0] - x[0]
    dy = m[1] - x[1]
    r = math.sqrt(dx**2 + dy**2) + np.random.normal(0, std[0])
    phi = math.atan2(dy, dx) - x[2] + np.random.normal(0, std[1])
    phi = math.atan2(math.sin(phi), math.cos(phi))  # normalizzo l'angolo tra -pi e pi
    return np.array([r, phi])

def sample_pose_from_landmark(z, m, std):
    # z = [r, phi] m = [m_x, m_y] std = [std_r, std_phi]
    gamma = np.random.uniform(0, 2 * math.pi)
    r_hat = z[0] + np.random.normal(0, std[0])
    phi_hat = z[1] + np.random.normal(0, std[1])
    x = m[0] + r_hat * math.cos(gamma)
    y = m[1] + r_hat * math.sin(gamma)
    theta = gamma - math.pi - phi_hat
    return np.array([x, y, theta])
# ------------------ prova ------------------
x0 = [-2.0, -0.5, 0.0]
m = [0.0, 0.0]
z = landmark_range_bearing_model(x0, m, [0.0, 0.0])
print('misura z =', z)
std = [0.1, math.radians(5)]
pose = []
np.random.seed(0)   # stessi campioni a ogni esecuzione

for i in range(1000):
    pose.append(sample_pose_from_landmark(z, m, std))
pose = np.array(pose)

d = np.sqrt((pose[:, 0] - m[0])**2 + (pose[:, 1] - m[1])**2)   # distanza di ogni posa dal landmark
print('distance mean:', d.mean())
print('distance std: ', d.std())

plt.scatter(pose[:, 0], pose[:, 1], s=3, label='sampled poses')
plt.plot(m[0], m[1], 'gs', label='landmark')
plt.plot(x0[0], x0[1], 'r*', markersize=12, label='true pose')
plt.xlabel('x [m]')
plt.ylabel('y [m]')
plt.axis('equal')
plt.grid()
plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=3)
plt.tight_layout()
plt.savefig('landmark_model.png')
plt.show()
p = sample_pose_from_landmark(z, m, [0.0, 0.0])
print('posa campionata:', p)
print('misura da quella posa:', landmark_range_bearing_model(p, m, [0.0, 0.0]))
