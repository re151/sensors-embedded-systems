'''Dinamyc Window Approach node'''

import rclpy
from rclpy.node import Node

import numpy as np
import yaml

from geometry_msgs.msg import Twist, Point
from sensor_msgs.msg import LaserScan

class DWA(Node):

    def __init__(self):
        super().__init__('controller')

    # --------------------------------------------------
    # Goal publisher
    # --------------------------------------------------
        with open('src/lab07_pkg/config/goals.yaml', 'r') as file:
            data = yaml.safe_load(file)
        
        self.goals = data['goals'] 

        # Dictionary: ID -> (x, y)
        self.goal_map = {}

        for i, goal_id in enumerate(self.goals['id']):

            self.goal_map[goal_id] = (self.goals['x'][i],
                                      self.goals['y'][i])

        self.goal_publisher = self.create_publisher(Point, '/goal_pose',10)

        # Store goal coordinates
        self.goal_x = 0.0
        self.goal_y = 0.0
    
    def publish_goal(self, goal_id):

        msg = Point()

        msg.x = float(self.goal_map[goal_id][0])
        msg.y = float(self.goal_map[goal_id][1])

        # Store goal coordinates
        self.goal_x = msg.x
        self.goal_y = msg.y
        
        self.goal_publisher.publish(msg)

        self.get_logger().info(f'Goal published: x={msg.x}, y={msg.y}')

        return 

    # --------------------------------------------------
    # Lidar 
    # --------------------------------------------------
        self.Lidar_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        self.scan_received = False # Flag that indicates if the scan was read

        self.mesurement = [] # Variable to receive the filtered Lidar Measurement

    def scan_callback(self, msg):
        self.scan_received = True
        scan_data = np.array(msg.ranges)

        range_min = msg.range_min # min value possible to measure 
        range_max = msg.range_max # max value possible to measure
        
        for data in scan_data:
            if not np.isfinit(data):
                data = range_max
            elif data is None:
                data = range_min
        
        # Selects the angles in a range of -15° to 15°, (0 is the head of the robot)
        # That considereing an range of 270, represents more or less 22 indices 
        n = len(self.scan_data)
        if n == 0:
            self.velx = 0.0
            self.ang_velz = 0.0
            return
        
        angles = msg.angle_min + np.arange(n) * msg.angle_increment

        # Convert angles to degrees in [-180, 180).
        angles_deg = (np.degrees(angles) + 180) % 360 - 180

        # Select the frontal sector: -20° to +20°.
        front_mask = (angles_deg >= -15) & (angles_deg <= 15)
        front = self.scan_data[front_mask]

        self.mesurement = front # Saves the measurement to the global var

        return 


    # --------------------------------------------
    # cmd_publisher 
    # --------------------------------------------
        self.vel_publisher = self.create_publisher(Twist, '/cmd_vel', 10)

        # Publish mensages in 15Hz
        time = 1/15 #seconds
        self.timer = self.create_timer(time, self.timer_calback,10)
    
    # --------------------------------------------
    # Robot variables 
    # --------------------------------------------
        self.lin_vel = 0 #Initial x velocity
        self.ang_vel = 0 #Initial angular 

    def timer_callback(self,msg):

        if (self.goal_x == 0.0 and  self.goal_y == 0.0):

            # The goal pose was not published 
            self.get_logger().info(f'Goal pose not published')
            return

        return 

def main():

    rclpy.init(args=args)

    controller = DWA()

    rclpy.spin(controller)

    # Destroy the node explicitly
    controller.destroy_node()
    rclpy.shutdown() 

if __name__ ==' __main__':
    main()


