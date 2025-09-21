#!/usr/bin/env python3
import rospy
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseWithCovarianceStamped, PoseStamped

class PoseToPath:
    def __init__(self):
        rospy.init_node('ground_truth_to_path')
        self.path_pub = rospy.Publisher('/ground_truth_path', Path, queue_size=10)
        rospy.Subscriber('/mocap_pose', PoseWithCovarianceStamped, self.pose_callback)
        self.path = Path()
        self.path.header.frame_id = "odom"

    def pose_callback(self, msg):
        pose = PoseStamped()
        pose.header = msg.header
        pose.pose = msg.pose.pose
        self.path.poses.append(pose)
        self.path.header.stamp = rospy.Time.now()
        self.path_pub.publish(self.path)

if __name__ == '__main__':
    try:
        PoseToPath()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass