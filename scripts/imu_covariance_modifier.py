#!/usr/bin/env python3

# This script creates a ROS 1 node that subscribes to a sensor_msgs/Imu topic,
# modifies ONLY specific diagonal covariance values, and republishes it.
# This is useful if your IMU provides some valid covariances but leaves others as zero.

import rospy
from sensor_msgs.msg import Imu
import numpy as np

# Global variable for the publisher
imu_pub = None


def imu_callback(msg):
    """
    Callback function to process incoming IMU messages.
    """
    global imu_pub

    # Create a copy of the message to modify
    imu_with_covariance = msg

    # Convert the incoming tuple to a numpy array to make it mutable
    orientation_cov = np.array(imu_with_covariance.orientation_covariance)
    angular_velocity_cov = np.array(imu_with_covariance.angular_velocity_covariance)
    linear_acceleration_cov = np.array(imu_with_covariance.linear_acceleration_covariance)

    # orientation_cov[8] = 0.0025  # Variance for Yaw
    # angular_velocity_cov[8] = 2  # ONLY change V Yaw variance

    # --- Step 3: Assign the modified array back to the message ---
    imu_with_covariance.orientation_covariance = orientation_cov.tolist()
    imu_with_covariance.angular_velocity_covariance = angular_velocity_cov.tolist()

    # Publish the modified message
    if imu_pub is not None:
        imu_pub.publish(imu_with_covariance)


def main():
    """
    Main function to set up the ROS node.
    """
    global imu_pub

    rospy.init_node('imu_covariance_modifier')
    imu_pub = rospy.Publisher('/imu_corrected_with_covariances', Imu, queue_size=10)
    rospy.Subscriber('/imu_corrected', Imu, imu_callback)
    rospy.loginfo("IMU covariance modifier node started.")
    rospy.spin()


if __name__ == '__main__':
    main()