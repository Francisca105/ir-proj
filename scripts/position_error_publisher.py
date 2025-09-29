#!/usr/bin/env python3
import rospy
import message_filters
import numpy as np
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64


class PositionErrorPublisher:
    def __init__(self):
        rospy.init_node('position_error_publisher')

        # Publisher for the error value
        self.error_pub = rospy.Publisher('/position_error', Float64, queue_size=10)

        # Subscribers using message_filters to synchronize topics
        gt_pose_sub = message_filters.Subscriber('/mocap_pose', PoseWithCovarianceStamped)
        ekf_pose_sub = message_filters.Subscriber('/odometry/filtered/global', Odometry)

        # Synchronize the topics by their timestamps
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [gt_pose_sub, ekf_pose_sub],
            queue_size=10,
            slop=0.1  # Allow up to 0.1s difference in timestamps
        )

        # Register the callback
        self.ts.registerCallback(self.callback)

        rospy.loginfo("Position Error Publisher started, synchronizing topics.")

    def callback(self, gt_pose_msg, ekf_odom_msg):
        """
        This callback is triggered when matching messages are received.
        """
        # Extract ground truth position
        gt_x = gt_pose_msg.pose.pose.position.x
        gt_y = gt_pose_msg.pose.pose.position.y

        # Extract estimated position from the Odometry message
        ekf_x = ekf_odom_msg.pose.pose.position.x
        ekf_y = ekf_odom_msg.pose.pose.position.y

        # Calculate the Euclidean distance error
        error = np.sqrt((gt_x - ekf_x) ** 2 + (gt_y - ekf_y) ** 2)

        # Create and publish the error message
        error_msg = Float64()
        error_msg.data = error
        self.error_pub.publish(error_msg)


if __name__ == '__main__':
    try:
        PositionErrorPublisher()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass