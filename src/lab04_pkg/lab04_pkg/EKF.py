import rclpy
from rclpy.node import Node

import numpy as np
import yaml

from lab03_pkg.utils.EKF import EKF

from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from landmark_msgs.msg import LandmarkArray

class Extend_KF(Node):

    def __init__(self):
        super().__init__('ekf')

    # --------------------------------------------
    # Landmarks position
    # --------------------------------------------
        with open('src/lab03_pkg/config/landmarks.yaml', 'r') as file:
            data = yaml.safe_load(file)

        self.landmarks = data['landmarks'] 
    
    # Dictionary: ID -> (x, y, z)
        self.landmark_map = {}

        for i, landmark_id in enumerate(self.landmarks['id']):

            self.landmark_map[landmark_id] = (self.landmarks['x'][i],
                                              self.landmarks['y'][i],
                                              self.landmarks['z'][i])
    # ---------------------------------------
    # EKF initialization
    # ---------------------------------------
        self.my_filter = EKF(3,2)

        self.mu = np.zeros(3) # Current state 
        self.sigma = np.eye(3) # Current cov

        # Noises 
        self.sigma_vel = [0.1, 0.1, 0.01] #[sigma_v, sigma_w]

        self.Qt = np.diag([0.1**2, 0.1**2]) #[[sigma_r,   0   ],
                                      # [  0,  sigma_phi]]

    # ---------------------------------------
    # Publisher to the topic /ekf
    # ---------------------------------------
        self.ekf_pub = self.create_publisher(Odometry, '/ekf', 10)

    # ---------------------------------------
    # Subscriber to the topic /odom (Prediction Step)
    # ---------------------------------------
        self.odom_sub = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)

        # Variables to save the velocities comming from the odom topic
        self.v = 0
        self.w = 0

        # Reads the velocities from /odom at a fixed rate of 20 Hz
        timer_period = 0.05  # seconds
        self.timer = self.create_timer(timer_period, self.timer_callback)

    # ---------------------------------------
    # Subscriber to the topic /landmarks
    # ---------------------------------------
        self.landmark_sub = self.create_subscription(LandmarkArray, '/landmarks', self.landmark_callback,10)

        # Variables to save the landmark readings
        self.ids = []
        self.ranges = []
        self.bearings = []
        self.new_landmark_msg = False

    # ==========================================================
    # Odometry callback
    # ==========================================================

    def odom_callback(self, msg):
        self.v = np.sqrt(msg.twist.twist.linear.x**2 + msg.twist.twist.linear.y**2)
        self.w = msg.twist.twist.angular.z
        return 
    
    # ==========================================================
    # Landmark callback
    # ==========================================================

    def landmark_callback(self, msg):

        # Reset all measurements
        self.ids = []
        self.ranges = []
        self.bearings = []

        # Store detected landmarks
        for landmark in msg.landmarks:

            self.ids.append(landmark.id)
            self.ranges.append(landmark.range)
            self.bearings.append(landmark.bearing)

        self.new_landmark_msg = True

        self.get_logger().info(f'Received {len(self.ids)} landmarks')

    # ==========================================================
    # Main loop
    # ==========================================================

    
    def timer_callback(self):
            
        # ----------------------------------------------
        # Prediction
        # ----------------------------------------------

        # Last velocities rad in the \odom topic
        u = [self.v, self.w]

        # Executing the prediction step 
        self.my_filter.prediction(u, self.sigma_vel)

        # Estimated state and cov
        self.mu = self.my_filter.mu
        self.sigma = self.my_filter.sigma

        # ---------------------------------------------------
        # Correction step
        # ---------------------------------------------------

        z_hat = []
        landmarks = []

        for i, id in enumerate(self.ids):
            r = self.ranges[i]
            bearing = self.bearings[i]
            z_hat.append([r, bearing])

            # Known world position
            mx, my, mz = self.landmark_map[id]
            landmarks.append([mx, my])

        if not (len(self.ids) == len(self.ranges) == len(self.bearings)):
            self.get_logger().error('Landmark measurement lists have different lengths!')
            return

        # Performing correction 
        z = np.array(z_hat).flatten()
            
        self.my_filter.correction(z,self.Qt, landmarks)

        # ---------------------------------------
        # Update estimated state
        # ---------------------------------------

        self.mu = self.my_filter.mu
        self.sigma = self.my_filter.sigma

        # ---------------------------------------
        # Publish estimated pose
        # ---------------------------------------

        self.publish_ekf()

        return 

    # ==========================================
    # Publish EKF odometry
    # ==========================================

    def publish_ekf(self):

        msg = Odometry()

        msg.header.stamp = self.get_clock().now().to_msg()

        msg.pose.pose.position.x = float(self.mu[0])
        msg.pose.pose.position.y = float(self.mu[1])
        msg.pose.pose.position.z = 0.0

        # Convert yaw to quaternion
        msg.pose.pose.orientation.x = 0.0
        msg.pose.pose.orientation.y = 0.0
        msg.pose.pose.orientation.z = float(np.sin(self.mu[2] / 2))
        msg.pose.pose.orientation.w = float(np.cos(self.mu[2] / 2))

        # Publish covariance
        msg.pose.covariance[0] = float(self.sigma[0, 0])
        msg.pose.covariance[1] = float(self.sigma[0, 1])
        msg.pose.covariance[5] = float(self.sigma[0, 2])

        msg.pose.covariance[6] = float(self.sigma[1, 0])
        msg.pose.covariance[7] = float(self.sigma[1, 1])
        msg.pose.covariance[11] = float(self.sigma[1, 2])

        msg.pose.covariance[30] = float(self.sigma[2, 0])
        msg.pose.covariance[31] = float(self.sigma[2, 1])
        msg.pose.covariance[35] = float(self.sigma[2, 2])

        self.ekf_pub.publish(msg)

def main(args=None):
    rclpy.init(args=args)

    controller = Extend_KF()

    rclpy.spin(controller)

    # Destroy the node explicitly
    controller.destroy_node()
    rclpy.shutdown()    

if __name__ == '__main__':
    main()







        

