'''Dinamyc Window Approach node'''

import rclpy
from rclpy.node import Node

import numpy as np
import yaml

from geometry_msgs.msg import Twist, Point
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from landmark_msgs.msg import LandmarkArray

from utils.utils import (Differential_drive_robot, normalize_angle, normalize, calc_nearest_obs,compute_cmd)

class DWA_node(Node):

    def __init__(self):
        super().__init__('controller')

    #--------------------------------------------------
    # DWA variables
    #--------------------------------------------------
        self.max_steps = 500 # Maximum number of steps to reach the goal
        self.step_counter = 1 # Counter of steps to reach the goal
        self.step_flag = 0 # Flag to indicate if the simulation ended

        self.goal_dist_tol = 0.3
        self.collision_tol = 0.15

        self.robot = Differential_drive_robot(init_pose=np.array([0.0, 0.0, 0.0])) #Initial pose of the robot [x, y, theta]

        self.obstacle_max_dist = 3.5 # like a local costmap size
        self.feedback_rate = 50                        

    # --------------------------------------------------
    # Goal publisher/subscriber
    # --------------------------------------------------
        # with open('src/lab07_pkg/config/goals.yaml', 'r') as file:
        #     data = yaml.safe_load(file)
        
        # self.goals = data['goals'] 

        # # Dictionary: ID -> (x, y)
        # self.goal_map = {}

        # for i, goal_id in enumerate(self.goals['id']):

        #     self.goal_map[goal_id] = (self.goals['x'][i],
        #                               self.goals['y'][i])

        self.goal_publisher = self.create_publisher(Point, '/goal_pose',10)

        # Store goal coordinates
        self.goal_x = 0.0
        self.goal_y = 0.0 

        self.goal_pose = np.array([self.goal_x, self.goal_y])

        self.goal_received = False 

        # self.publish_goal(1)

        self.goal_subscriber = self.create_subscription(Odometry, '/dynamic_goal_pose', self.goal_callback, 10)

    # --------------------------------------------------
    # Lidar 
    # --------------------------------------------------
        self.Lidar_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        
        self.scan_received = False # Flag that indicates if the scan was read

        #Maximum distance considered by DWA
        self.obstacle_max_dist = 3.5

        #Number of angular sectors
        self.ang_sectors = 20

        #Filtered Measurements (minimum distance in each valid sector.)
        self.measurement = np.array([])

        # Corresponding angles 
        self.obstacles_angles = np.array([])

        # Cartesian coordinates of the obstacles
        self.obstacles = np.empty((0, 2))

        # Robot collision flag
        self.collision_detected = False

    # --------------------------------------------
    # cmd_publisher 
    # --------------------------------------------
        self.vel_publisher = self.create_publisher(Twist, '/cmd_vel', 10)

        # Publish mensages in 15Hz
        self.timer_period = 1/15 #seconds
        self.timer = self.create_timer(self.timer_period, self.timer_callback)

    # ---------------------------------------
    # Subscriber to the topic /landmarks
    # ---------------------------------------
        self.landmark_sub = self.create_subscription(LandmarkArray, '/camera/landmarks', self.landmark_callback,10)

        # Variables to save the landmark readings
        self.range = 0.0
        self.bearings = 0.0

        self.new_landmark_msg = False

    # ---------------------------------------
    # Subscriber to the topic /odom
    # ---------------------------------------
        self.odom_pose = np.zeros(3)
        self.odom_received = False

        self.odom_sub = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
    
    # --------------------------------------------
    # Robot variables 
    # --------------------------------------------
        self.lin_vel = 0 #Initial x velocity
        self.ang_vel = 0 #Initial angular

    def odom_callback(self, msg):

        self.odom_pose[0] = msg.pose.pose.position.x
        self.odom_pose[1] = msg.pose.pose.position.y

        q = msg.pose.pose.orientation

        self.odom_pose[2] = np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 
                                       1.0 - 2.0 * (q.y**2 + q.z**2))

        self.odom_received = True

    def landmark_callback(self, msg):

        # Wait until odometry is available
        if not self.odom_received:
            return

        # Check if any landmarks have been detected
        if len(msg.landmarks) == 0:
            return

        # Select the first valid landmark
        landmark = msg.landmarks[0]

        distance = float(landmark.range)
        bearing = float(landmark.bearing)

        # Validate measurements
        if not np.isfinite(distance) or not np.isfinite(bearing):
            return

        if distance <= 0.0:
            return

        # Get real robot pose in odom frame
        robot_x = self.odom_pose[0]
        robot_y = self.odom_pose[1]
        robot_theta = self.odom_pose[2]

        # Transform landmark coordinates into odom frame
        angle = robot_theta + bearing

        goal_x = robot_x + distance * np.cos(angle)
        goal_y = robot_y + distance * np.sin(angle)

        # Update navigation goal
        self.goal_pose = np.array([goal_x, goal_y])

        self.goal_x = goal_x
        self.goal_y = goal_y

        self.goal_received = True
        self.new_landmark_msg = True

        # Reset the navigation task state for the new goal
        self.step_counter = 1
        self.step_flag = 0

        self.get_logger().info(
            f'AprilTag detected: '
            f'range={distance:.2f} m, '
            f'bearing={bearing:.2f} rad, '
            f'goal_odom=({goal_x:.2f}, {goal_y:.2f})') 
        
        self.publish_goal(self.goal_pose)

        

    def stop_robot(self):

        msg = Twist()

        msg.linear.x = 0.0
        msg.angular.z = 0.0

        self.vel_publisher.publish(msg)

        self.lin_vel = 0.0
        self.ang_vel = 0.0

        self.get_logger().warn('SAFETY STOP: Robot stopped!')

    def goal_callback(self, msg):

        # Update the goal coordinates
        self.goal_x = msg.pose.pose.position.x
        self.goal_y = msg.pose.pose.position.y

        self.goal_pose = np.array([self.goal_x, self.goal_y])

        # Mark that a goal has been received
        self.goal_received = True

        # Reset the navigation task state for the new goal
        self.step_counter = 1
        self.step_flag = 0
        self.collision_detected = False

        self.get_logger().info(f'New goal received: x={self.goal_x:.2f}, y={self.goal_y:.2f}') 
        self.publish_goal(self.goal_pose)

        return 
    
    def publish_goal(self, goal_pose):
    
            msg = Point()
    
            msg.x = float(goal_pose[0])
            msg.y = float(goal_pose[1])
    
            # Store goal coordinates
            self.goal_x = msg.x
            self.goal_y = msg.y

            self.goal_pose = np.array([self.goal_x, self.goal_y])
            
            self.goal_publisher.publish(msg)
    
            self.get_logger().info(f'Goal published: x={msg.x}, y={msg.y}')

            self.goal_received = True # Flag that indicates that the goal was published
    
            return

    def scan_callback(self, msg):

        # 1. Read the LiDAR 
        scan_data = np.array(msg.ranges, dtype=float)

        # 2. Filter the scan data to remove invalid measurements (NaN, Inf, or None)

        # Maximum and minimum range values from the LiDAR
        range_min = msg.range_min # min value possible to measure 
        range_max = msg.range_max # max value possible to measure
        
        scan_data = np.nan_to_num(scan_data, nan=range_max,
                                  posinf=range_max,neginf=range_max)

        scan_data = np.clip(scan_data, range_min, range_max)
        
        # Selects the angles in a range of -15° to 15°, (0 is the head of the robot)
        # That considereing an range of 270, represents more or less 22 indices 
        n = len(scan_data)
        if n == 0:
            self.obstacles = np.empty((0, 2))
            self.measurement = np.array([])
            self.obstacle_angles = np.array([])
            self.velx = 0.0
            self.ang_velz = 0.0
            return


        angles = msg.angle_min + np.arange(n) * msg.angle_increment

        # 4. Divide the complete scan into 20 sectors
        sectors = np.array_split(np.arange(n),self.ang_sectors)

        measurements = []
        obstacle_angles = []
        obstacles = []

        if not self.odom_received:
            return

        # Robot pose
        robot_x = self.odom_pose[0]
        robot_y = self.odom_pose[1]
        robot_theta = self.odom_pose[2]

        # 5. Find the minimum distance in each sector
        for indices in sectors:

            if len(indices) == 0:
                continue

            sector_ranges = scan_data[indices]

            # Find the index of the minimum distance
            local_min_idx = np.argmin(sector_ranges)

            min_idx = indices[local_min_idx]

            min_distance = scan_data[min_idx]
            min_angle = angles[min_idx]

            #6. Consider only obstacles up to 3.5 meters 
            if min_distance > self.obstacle_max_dist:
                continue
            

            measurements.append(min_distance)
            obstacle_angles.append(min_angle)

            # 7. Convert LiDAR coordinates into world coordinates
            world_angle = robot_theta + min_angle

            obs_x = robot_x + min_distance * np.cos(world_angle)
            obs_y = robot_y + min_distance * np.sin(world_angle)

            obstacles.append([obs_x, obs_y])

        # 8. Save the filtered measurements
        self.measurement = np.array(measurements)
        self.obstacle_angles = np.array(obstacle_angles)
        self.obstacles = np.array(obstacles, dtype=float).reshape(-1, 2) # Ensures that self.obstacles always has the correct NumPy dimensions, even when no obstacles are detected 

        self.scan_received = True # Flag that indicates that the scan was read

        return 

    def timer_callback(self):

        if self.goal_received == False:

            # The goal pose was not published 
            self.get_logger().info(f'Goal pose not published')
            return

        # Wait until LiDAR data is available
        if not self.scan_received:
            return

        # If the task has already finished, do nothing
        if self.step_flag != 0:
            return

        if not self.odom_received:
            return

        # Synchronize the DWA robot model with real odometry
        self.robot.pose = self.odom_pose.copy()

        dist_to_goal = np.linalg.norm(self.robot.pose[0:2] - self.goal_pose)

        self.get_logger().info(f'Initial distance to goal: {dist_to_goal}')
        self.get_logger().info(f'Initial Robot pose: {self.robot.pose}')

        if self.step_counter > self.max_steps and self.step_flag == 0:

            self.get_logger().info(f'Timeout! Goal not reached.')

            self.stop_robot()

            self.step_counter = 1
            self.step_flag = 1 # Impossible to change velocity again, the simulation ended
            return 
        
       

        # 1. Check if Goal reached
        dist_to_goal = np.linalg.norm(self.robot.pose[0:2] - self.goal_pose)

        if dist_to_goal < self.goal_dist_tol:
            success = True
            self.get_logger().info(f'Goal reached!')

            self.stop_robot()

            self.step_counter = 1
            self.step_flag = 1 # Impossible to change velocity again, the simulation ended
            return

        if len(self.measurement) > 0:
            min_lidar_dist = np.min(self.measurement)

            safety_dist = self.robot.radius + self.collision_tol

            if min_lidar_dist < safety_dist:
                self.get_logger().warn(f'SAFETY STOP! LiDAR distance: {min_lidar_dist:.3f} m, '
                                       f'required distance: {safety_dist:.3f} m')

                self.stop_robot()

                self.collision_detected = True
                self.step_flag = 1
                return

        
        # 2. Get new observations for obstacles is needed

        # Function implemented in scan_callback() to filter the LiDAR data and convert it into world coordinates
        
        # 3. Compute command for the robot with DWA controller
        u = compute_cmd(self.robot, self.goal_pose, self.obstacles, self.timer_period)

        # 4. Send the command and/or update the robot pose
        pose = self.robot.pose.copy() # self.robot.update_state(u, self.timer_period) (used for simulation)

        # self.robot.pose = pose # Update the robot pose 

        # Check if the robot is in collision with obstacles
        nearest_obs, dist_to_obs = calc_nearest_obs(pose, self.obstacles) # nearest_obs = [x, y, distance] of the nearest obstacle
        
        min_dist_to_obs = np.min(dist_to_obs) if nearest_obs is not None else None
        
        if nearest_obs is not None and min_dist_to_obs < self.robot.radius + self.collision_tol:
            self.get_logger().info(f'Collision with obstacle at step {self.step_counter}, distance: {min_dist_to_obs}, Robot pose: {pose}')
            
            self.stop_robot()
            self.collision_detected = True
            self.step_flag = 1

            return 

        
        # 5. Provide intermediate task feedback
        if self.step_counter % self.feedback_rate == 0:
            dist_to_goal = np.linalg.norm(self.robot.pose[0:2] - self.goal_pose)
            self.get_logger().info(f'Current distance to goal: {dist_to_goal}, at step: {self.step_counter}')
            self.get_logger().info(f'Current Robot pose: {pose}')
            
        self.step_counter += 1

        self.lin_vel = u[0]
        self.ang_vel = u[1]

        msg = Twist()

        msg.linear.x = self.lin_vel
        msg.angular.z = self.ang_vel

        self.vel_publisher.publish(msg)
                

        return 

def main(args=None):

    rclpy.init(args=args)

    controller = DWA_node()

    rclpy.spin(controller)

    # Destroy the node explicitly
    controller.destroy_node()
    rclpy.shutdown() 

if __name__ == '__main__':
    main()


