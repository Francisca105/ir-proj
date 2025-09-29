#!/usr/bin/env python3
import rospy
from nav_msgs.msg import Path, Odometry
from geometry_msgs.msg import PoseStamped

class OdomToPath:
    def __init__(self):
        rospy.init_node('estimated_pose_to_path')
        self.path_pub = rospy.Publisher('/estimated_path', Path, queue_size=10)
        rospy.Subscriber('/odometry/filtered/global', Odometry, self.odom_callback)
        self.path = Path()
        self.path.header.frame_id = "map"

    def odom_callback(self, msg):
        pose = PoseStamped()
        pose.header = msg.header
        pose.pose = msg.pose.pose # The Odometry message has a PoseWithCovariance field
        self.path.poses.append(pose)
        self.path.header.stamp = rospy.Time.now()
        self.path_pub.publish(self.path)

if __name__ == '__main__':
    try:
        OdomToPath()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass