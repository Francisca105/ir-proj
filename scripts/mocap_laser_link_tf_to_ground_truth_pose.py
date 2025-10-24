#!/usr/bin/env python3
"""
Listen to the tf transform between 'map' and 'mocap_laser_link', and
publishes it as a PoseWithCovarianceStamped message on the
'/mocap_pose' topic.

This node accepts private ROS parameters to set the covariance:
~cov_x: Variance in X (meters^2)
~cov_y: Variance in Y (meters^2)
~cov_yaw: Variance in Yaw (radians^2)
"""

import rospy
import tf2_ros
from geometry_msgs.msg import PoseWithCovarianceStamped
import numpy as np


def main():
    rospy.init_node('laser_tf_to_pose_publisher')

    pose_publisher = rospy.Publisher('/mocap_pose', PoseWithCovarianceStamped, queue_size=10)

    tf_buffer = tf2_ros.Buffer()
    _listener = tf2_ros.TransformListener(tf_buffer)

    # --- Read Covariance Parameters ---
    # Get private parameters (~), with original values as defaults.
    cov_x = rospy.get_param('~cov_x', 0.0001)
    cov_y = rospy.get_param('~cov_y', 0.0001)
    cov_yaw = rospy.get_param('~cov_yaw', 0.0003)

    rospy.loginfo(f"Setting Mocap Covariance: [x: {cov_x}, y: {cov_y}, yaw: {cov_yaw}]")

    # Set the publishing rate to 1 Hz
    rate = rospy.Rate(1.0)
    rospy.loginfo("Starting Laser TF to Pose converter...")

    while not rospy.is_shutdown():
        try:
            # Get the latest available transform.
            trans = tf_buffer.lookup_transform('map', 'mocap_laser_link', rospy.Time(0))

            # Create the PoseWithCovarianceStamped message
            pose_msg = PoseWithCovarianceStamped()

            # header
            pose_msg.header.stamp = trans.header.stamp
            pose_msg.header.frame_id = 'map'  # The pose is expressed in the map frame

            # pose
            pose_msg.pose.pose.position.x = trans.transform.translation.x
            pose_msg.pose.pose.position.y = trans.transform.translation.y
            pose_msg.pose.pose.position.z = 0.0
            pose_msg.pose.pose.orientation = trans.transform.rotation

            # Use the covariance values read from the parameter server
            covariance = np.zeros(36)
            covariance[0] = cov_x  # Variance in X (meters^2)
            covariance[7] = cov_y  # Variance in Y (meters^2)
            covariance[35] = cov_yaw  # Variance in Yaw (radians^2)
            pose_msg.pose.covariance = covariance.tolist()

            # Publish the message
            pose_publisher.publish(pose_msg)

        except Exception as e:
            rospy.logwarn("Failed to get transform: %s", e)
            continue  # Don't try to publish, just wait for the next cycle

        # Wait for the next cycle to maintain the 1 Hz rate
        rate.sleep()


if __name__ == '__main__':
    main()