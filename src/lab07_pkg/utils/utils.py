import numpy as np
import math


class Differential_drive_robot():
    def __init__(self, 
                init_pose,
                max_linear_acc = 3.0,
                max_ang_acc = 100 * math.pi /180,
                max_lin_vel = 0.6, # m/s
                min_lin_vel = 0.0, # m/s
                max_ang_vel = 2.0, # rad/s 
                min_ang_vel = -2.0, # rad/s 
                radius = 0.1, # radius for circular robot
                ):
        
        #initialization
        self.pose = init_pose
        self.vel = np.array([0.0, 0.0])
        
        # kinematic properties
        self.max_linear_acc = max_linear_acc
        self.max_ang_acc = max_ang_acc
        self.max_lin_vel = max_lin_vel
        self.min_lin_vel = min_lin_vel
        self.max_ang_vel = max_ang_vel
        self.min_ang_vel = min_ang_vel

        # size
        self.radius = radius # circular shape

        # trajectory initialization
        self.trajectory = np.array([init_pose[0], init_pose[1], init_pose[2], 0.0, 0.0]).reshape(1, -1)

    def update_state(self, u, dt):
        """
        Compute next pose of the robot according to differential drive kinematics rule (platform level equation).
        Save velocity and pose in the overall trajectory list of configurations.
        """

        if u is list:
            u = np.array(u)

        self.vel = u

        next_x = self.pose[0] + self.vel[0] * math.cos(self.pose[2]) * dt
        next_y = self.pose[1] + self.vel[0] * math.sin(self.pose[2]) * dt
        next_th = self.pose[2] + self.vel[1] * dt
        self.pose = np.array([next_x, next_y, next_th])

        traj_state = np.array([next_x, next_y, next_th, self.vel[0], self.vel[1]]).reshape(1, -1)
        self.trajectory = np.concatenate([self.trajectory, traj_state], axis=0)

        return self.pose

def calc_nearest_obs(robot_pose, obstacles, obstacle_max_dist=3.5):
    """
    Filter obstacles: find the ones in the local map considered for obstacle avoidance.
    """
    if obstacles is None or len(obstacles) == 0:
        return np.empty((0, 2)), np.array([])
    
    nearest_obs = []
    distances = []
    distances = np.linalg.norm(obstacles - robot_pose[0:2], axis=1)
    
    for obs in obstacles:
        temp_dist_to_obs = np.linalg.norm(robot_pose[0:2]-obs)

        if temp_dist_to_obs < obstacle_max_dist :
            nearest_obs.append(obs)

    return np.array(nearest_obs), distances 

def normalize_angle(theta):
    """
    Normalize angles between [-pi, pi)
    """
    theta = theta % (2 * np.pi)  # force in range [0, 2 pi)
    if np.isscalar(theta):
        if theta > np.pi:  # move to [-pi, pi)
            theta -= 2 * np.pi
    else:
        theta_ = theta.copy()
        theta_[theta>np.pi] -= 2 * np.pi
        return theta_
    
    return theta

def normalize(arr: np.ndarray):
    """ normalize array of values """
    if np.isclose(np.max(arr) - np.min(arr), 0.0):
        return np.zeros_like(arr)
    else:
        return (arr - np.min(arr)) / (np.max(arr) - np.min(arr))

def sigmoid(x: np.ndarray):
  """ compute sigmoid smoothing activation of a given array of values"""
  return 1/(1 + np.exp(-x)) 

#######################################################################################################
## DWA algorithm functions
#######################################################################################################

#---------------------------------------------------------------------------------------
# Global variables for DWA algorithm
#---------------------------------------------------------------------------------------

v_samples = 10 # Samples of linear velocity
w_samples = 20 # Samples of angular velocity

# J = w_h * heading + w_v * vel + w_o * obst_dist
weight_angle = 0.15 # w_h
weight_vel = 0.60 # w_v
weight_obs = 0.10 # w_o

goal_dist_tol = 0.2
collision_tol = 0.22

# DWA prediction parameters
sim_time = 2.0


def compute_cmd(robot, goal_pose, obstacles, timer_period):
        """
        Compute the next velocity command u=(v,w) according to the DWA algorithm.
        The velocity leading to the highest scored trajectory is selected.
        """

        rob = robot
        
        # create path
        paths, velocities = get_trajectories(rob, timer_period)

        # evaluate path
        opt_idx = evaluate_paths(paths, velocities, goal_pose, rob, obstacles)
        u = velocities[opt_idx]
        return u

def get_trajectories(robot, timer_period): 
    """
    Get all the reachable velocities inside the dynamic window
    Simulate all trajectory with velocity values u=(v,w)
    Return: 
    - simulated paths : np.ndarray,  shape: (n_paths, sim_step, state_dim)
    - velocities : np.ndarray, shape (n_paths, 2)
    """

    sim_step = int(round(sim_time / timer_period)) + 1 # Plus one to include the initial pose in the simulation
    
    # calculate reachable range of velocity and angular velocity in the dynamic window
    min_lin_vel, max_lin_vel, min_ang_vel, max_ang_vel = compute_dynamic_window(robot,timer_period)
    
    v_values = np.linspace(min_lin_vel, max_lin_vel, v_samples)
    w_values = np.linspace(min_ang_vel, max_ang_vel, w_samples)

    # list of all paths and velocities
    n_paths = w_values.shape[0]*v_values.shape[0]
    sim_paths = np.zeros((n_paths, sim_step, robot.pose.shape[0]))
    velocities = np.zeros((n_paths, 2))

    # evaluate all velocities and angular velocities combinations    
    vv, ww = np.meshgrid(v_values, w_values)
    velocities = np.dstack([vv,ww]).reshape(n_paths, 2)
    sim_paths = simulate_paths(n_paths, robot.pose, velocities, timer_period)

    return sim_paths, velocities

def simulate_paths(n_paths, pose, u, timer_period):
    """
    Simulate trajectory at constant velocity u=(v,w)
    """

    sim_step = int(round(sim_time / timer_period)) + 1 # Plus one to include the initial pose in the simulation
    sim_paths = np.zeros((n_paths, sim_step, pose.shape[0]))
    sim_paths[:, 0] = pose.copy()

    for i in range(1, sim_step):
        sim_paths[:, i, 0] = sim_paths[:, i - 1, 0] + u[:, 0] * np.cos(sim_paths[:, i - 1, 2]) * timer_period
        sim_paths[:, i, 1] = sim_paths[:, i - 1, 1] + u[:, 0] * np.sin(sim_paths[:, i - 1, 2]) * timer_period
        sim_paths[:, i, 2] = sim_paths[:, i - 1, 2] + u[:, 1] * timer_period

    return sim_paths

def compute_dynamic_window(robot,timer_period): 
    """
    Calculate the dynamic window composed of reachable linear velocity and angular velocity according to robot's kinematic limits.
    """
    # linear velocity
    min_vel = robot.vel[0] - timer_period * robot.max_linear_acc
    max_vel = robot.vel[0] + timer_period * robot.max_linear_acc
    # minimum
    if min_vel < robot.min_lin_vel:
        min_vel = robot.min_lin_vel
    # maximum
    if max_vel > robot.max_lin_vel:
        max_vel = robot.max_lin_vel

    # angular velocity
    min_ang_vel = robot.vel[1] - timer_period * robot.max_ang_acc
    max_ang_vel = robot.vel[1] + timer_period * robot.max_ang_acc
    # minimum
    if min_ang_vel < robot.min_ang_vel:
        min_ang_vel = robot.min_ang_vel
    # maximum
    if max_ang_vel > robot.max_ang_vel:
        max_ang_vel = robot.max_ang_vel

    return min_vel, max_vel, min_ang_vel, max_ang_vel


def evaluate_paths(paths, velocities, goal_pose, robot, obstacles):
    """
    Evaluate the simulated paths using the objective function.
    J = w_h * heading + w_v * vel + w_o * obst_dist
    """
    # detect nearest obstacle
    nearest_obs, _ = calc_nearest_obs(robot.pose, obstacles)

    # Compute the scores for the generated path
    # (1) heading_angle and goal distance
    score_heading_angles = score_heading_angle(paths, goal_pose)
    # (2) velocity
    sc_vel = score_vel(velocities, paths, goal_pose)
    # (3) obstacles
    sc_obstacles = score_obstacles(paths, nearest_obs, robot)

    # Scores Normalization
    score_heading_angles = normalize(score_heading_angles)
    sc_vel = normalize(sc_vel)
    sc_obstacles = normalize(sc_obstacles)

    # Compute the idx of the optimal path according to the overall score
    opt_idx = np.argmax(np.sum(
        np.array([score_heading_angles, sc_vel, sc_obstacles])
        * np.array([[weight_angle, weight_vel, weight_obs]]).T,
        axis=0,
    ))

    try:
        return opt_idx
    except:
        raise Exception("Not possible to find an optimal path")

def score_heading_angle(path, goal_pose):
    """
    Go towards the target objective: score trajectory according to the heading angle to the goal
    """
    last_x = path[:, -1, 0]
    last_y = path[:, -1, 1]
    last_th = path[:, -1, 2]

    # calculate angle
    angle_to_goal = np.arctan2(goal_pose[1] - last_y, goal_pose[0] - last_x)

    # calculate score
    score_angle = angle_to_goal - last_th
    score_angle = np.fabs(normalize_angle(score_angle))
    score_angle = np.pi - score_angle

    return score_angle

def score_vel( u, path, goal_pose):
    """
    Maximum velocity objective: score trajectory according to the forward velocity. When the robot is near the goal, slow down.
    """

    vel = u[:,0] # linear velocity value is the score itself (to maximize)

    # Task 2: Slow down when approaching the goal
    dist_to_goal = np.linalg.norm(path[:, -1, 0:2] - goal_pose, axis=-1)
    score = vel + np.exp(-dist_to_goal /goal_dist_tol)
    return score

    #return vel 

def score_obstacles(path, obstacles, robot):
    """
    Obstacle avoidance objective: score trajectory according to the distance to the nearest obstacle.
    """
    score_obstacle = 2.0*np.ones((path.shape[0]))

    for obs in obstacles:
        dx = path[:, :, 0] - obs[0]
        dy = path[:, :, 1] - obs[1]
        dist = np.hypot(dx, dy)

        min_dist = np.min(dist, axis=-1)
        score_obstacle[min_dist < score_obstacle] = min_dist[min_dist < score_obstacle]
    
        # collision with obstacle
        score_obstacle[score_obstacle < robot.radius + collision_tol] = -100 # heavy penalty for collision
            
    return score_obstacle