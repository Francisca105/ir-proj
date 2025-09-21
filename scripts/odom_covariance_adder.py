#!/usr/bin/env python3

# This script creates a ROS node that subscribes to a nav_msgs/Odometry topic,
# adds a non-zero covariance to it, and republishes the message on a new topic.
# This is useful when your robot's odometry source publishes zero covariances,
# which is not ideal for sensor fusion nodes like robot_localization.

import rospy
from nav_msgs.msg import Odometry
import numpy as np

# Global variable for the publisher
odom_pub = None

def odom_callback(msg):
    """
    Callback function to process incoming odometry messages.
    """
    global odom_pub

    # 1. Copy the original message
    # We create a new Odometry message to avoid modifying the original in-place
    odom_with_covariance = msg

    # 2. Define and set the pose covariance (for position and orientation)
    # This is a 6x6 matrix, stored as a flattened array of 36 elements.
    # The diagonal elements are the variances. We'll set variances for X, Y, and Yaw.
    # [Var(X), 0, 0, 0, 0, 0,
    #  0, Var(Y), 0, 0, 0, 0,
    #  0, 0, Var(Z), 0, 0, 0,
    #  0, 0, 0, Var(Roll), 0, 0,
    #  0, 0, 0, 0, Var(Pitch), 0,
    #  0, 0, 0, 0, 0, Var(Yaw)]
    C = 0.001
    pose_covariance = np.zeros(36)
    pose_covariance[0] = C  # Variance in X position
    pose_covariance[7] = C # Variance in Y position
    pose_covariance[35] = C # Variance in Yaw orientation

    odom_with_covariance.pose.covariance = pose_covariance.tolist()

    # 3. Define and set the twist covariance (for linear and angular velocities)
    # This is also a 6x6 matrix. We'll set variances for linear X velocity and angular Z (Yaw) velocity.
    twist_covariance = np.zeros(36)
    twist_covariance[0] = C   # Variance in linear X velocity
    twist_covariance[35] = C # Variance in angular Z (Yaw) velocity

    odom_with_covariance.twist.covariance = twist_covariance.tolist()

    # 4. Publish the modified message
    if odom_pub is not None:
        odom_pub.publish(odom_with_covariance)


def main():
    """
    Main function to set up the ROS node.
    """
    global odom_pub

    # Initialize the ROS node
    rospy.init_node('odom_covariance_adder')

    # Create a publisher for the new odometry topic
    odom_pub = rospy.Publisher('/odom_with_covariances', Odometry, queue_size=10)

    # Create a subscriber to the original odometry topic
    rospy.Subscriber('/odom', Odometry, odom_callback)

    rospy.loginfo("Odom covariance adder node started. Republishing /odom with added covariances to /odom_with_covariances.")

    # Keep the node running
    rospy.spin()


if __name__ == '__main__':
    main()