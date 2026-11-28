import rclpy
from rclpy.node import Node

import numpy as np
import yaml

from lab03_pkg.utils.EKF import Extend_EKF

from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from landmark_msgs.msg import LandmarkArray
from sensor_msgs.msg import Imu

class Ext_EKF(Node):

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
        self.my_filter = Extend_EKF(5,2)

        self.mu = np.zeros(5) # Current state 
        self.sigma = np.eye(5) # Current cov

        # Noises 
        self.sigma_vel = [0.1, 0.1, 0.01] #[sigma_v, sigma_w]

        # Landmark
        self.Qt = np.diag([0.1**2, 0.1**2]) #[[sigma_r,   0   ],
                                            # [  0,  sigma_phi]]

        # Wheel odometry measurement noise
        self.std_odom = [0.1, 0.1]

        self.Q_odom = np.diag([self.std_odom[0]**2,
                              self.std_odom[1]**2])

        # IMU measurement noise
        self.std_imu = 0.01

        self.Q_imu = np.array([[self.std_imu**2]])
        
    # ---------------------------------------
    # Publisher to the topic /ekf
    # ---------------------------------------
        self.ekf_pub = self.create_publisher(Odometry, '/ekf_ext', 10)

    # ---------------------------------------
    # Subscriber to the topic /odom (Prediction Step)
    # ---------------------------------------
        self.odom_sub = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)

        # Variables to save the velocities comming from the odom topic
        self.v = 0
        self.w = 0

        # Reads the velocities from /odom at a fixed rate of 20 Hz
        self.timer_period = 0.05  # seconds
        self.timer = self.create_timer(self.timer_period, self.timer_callback)
        self.new_odom_msg = False

    # ---------------------------------------
    # Subscriber to the topic /landmarks
    # ---------------------------------------
        self.landmark_sub = self.create_subscription(LandmarkArray, '/landmarks', self.landmark_callback,10)

        # Variables to save the landmark readings
        self.ids = []
        self.ranges = []
        self.bearings = []
        self.new_landmark_msg = False
    
    # -------------------------------------------
    # IMU subscriber
    # -------------------------------------------
        self.imu_sub = self.create_subscription(Imu,'/imu', self.imu_callback, 10)

        self.imu_w = 0.0
        self.new_imu_msg = False

    # ==========================================================
    # Odometry callback
    # ==========================================================

    def odom_callback(self, msg):
        self.v = msg.twist.twist.linear.x
        self.w = msg.twist.twist.angular.z
        self.new_odom_msg = True
        return 

    # ===========================================================
    # IMU Callback
    # ===========================================================
    def imu_callback(self, msg):

        self.imu_w = msg.angular_velocity.z

        self.new_imu_msg = True
    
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

        # Executing the prediction step 
        self.my_filter.prediction(self.sigma_vel)

        # # Estimated state and cov
        # self.mu = self.my_filter.mu
        # self.sigma = self.my_filter.sigma

        # ---------------------------------------------------
        # Correction step
        # ---------------------------------------------------

        # ==========================================
        # 2. WHEEL ODOMETRY CORRECTION
        # ==========================================
        if self.new_odom_msg:
            z_odom = np.array([self.v, self.w])

            self.my_filter.correction_odom(z_odom,self.Q_odom)

            self.new_odom_msg = False

        # ==========================================
        # 3. IMU CORRECTION
        # ==========================================

        if self.new_imu_msg:

            z_imu = np.array([self.imu_w])

            self.my_filter.correction_imu(z_imu,self.Q_imu)
            self.new_imu_msg = False

        # ==========================================
        # 4. LANDMARK CORRECTION
        # ==========================================

        if self.new_landmark_msg:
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
                
            self.my_filter.correction(z, self.Qt, landmarks)

            self.new_landmark_msg = False 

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

        # Estimated linear velocity
        msg.twist.twist.linear.x = float(self.mu[3])

        # Estimated angular velocity
        msg.twist.twist.angular.z = float(self.mu[4])

        # Velocity covariance (ROS 6x6 twist covariance)
        msg.twist.covariance[0] = float(self.sigma[3, 3])
        msg.twist.covariance[5] = float(self.sigma[3, 4])

        msg.twist.covariance[30] = float(self.sigma[4, 3])
        msg.twist.covariance[35] = float(self.sigma[4, 4])

        self.ekf_pub.publish(msg)

def main(args=None):
    rclpy.init(args=args)

    controller = Ext_EKF()

    rclpy.spin(controller)

    # Destroy the node explicitly
    controller.destroy_node()
    rclpy.shutdown()    

if __name__ == '__main__':
    main()







        

